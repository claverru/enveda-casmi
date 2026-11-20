from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from enveda_casmi.flare.graphs import GraphStore

SPECTRA = 4
NEGATIVES = 15
NATURAL = 7
VALIDATION_MODULUS = 64
FORMS = "forms.npy"
INTENSITIES = "intensities.npy"
PARENTS = "parents.npy"
HARD = "hard.npy"
NATURAL_DECOYS = "natural.npy"
SPECTRA_TABLE = "spectra.parquet"
MOLECULES = "molecules.parquet"


def peak_batch(
    forms: np.ndarray,
    intensities: np.ndarray,
    adducts: np.ndarray,
    bands: np.ndarray,
    parents: np.ndarray,
) -> dict[str, torch.Tensor]:
    size, spectra, peaks, elements = forms.shape
    spread = np.ones((1, 1, peaks), np.int64)
    return {
        "forms": torch.from_numpy(forms.reshape(size, spectra * peaks, elements)),
        "intensities": torch.from_numpy(
            intensities.reshape(size, spectra * peaks).astype(np.float32)
        ),
        "adducts": torch.from_numpy(
            (adducts[:, :, None] * spread).reshape(size, spectra * peaks)
        ),
        "bands": torch.from_numpy(
            ((bands[:, :, None] + 1) * spread).reshape(size, spectra * peaks)
        ),
        "parents": torch.from_numpy(parents.astype(np.int16)),
    }


def graph_batch(store: GraphStore, candidates: np.ndarray) -> dict[str, torch.Tensor]:
    listed = candidates >= 0
    graph = store.batch(candidates[listed])
    graph["owners"] = torch.from_numpy(np.flatnonzero(listed.ravel()))[graph["owners"]]
    return {"graph": graph, "listed": torch.from_numpy(listed)}


class ListBatches(Dataset):
    def __init__(self, directory: Path, batches: np.ndarray, seed: int):
        self.directory = directory
        self.batches = batches
        self.seed = seed
        molecules = pl.read_parquet(directory / MOLECULES)
        self.firsts = molecules["first"].to_numpy()
        self.counts = molecules["count"].to_numpy()
        self.truths = molecules["truth"].to_numpy()
        self.weights = molecules["weight"].to_numpy().astype(np.float32)
        self.natural_truth = molecules["coconut"].to_numpy()
        table = pl.read_parquet(
            directory / SPECTRA_TABLE, columns=["adduct_id", "band"]
        )
        self.adducts = table["adduct_id"].to_numpy().astype(np.int64)
        self.bands = table["band"].to_numpy().astype(np.int64)
        self.parents = np.load(directory / PARENTS)
        self.hard = np.load(directory / HARD)
        self.natural = np.load(directory / NATURAL_DECOYS)
        self.store = GraphStore(directory)
        self.forms = None
        self.intensities = None

    def __len__(self) -> int:
        return len(self.batches)

    def positions(self, molecules: np.ndarray, generator) -> np.ndarray:
        found = np.full((len(molecules), SPECTRA), -1, np.int64)
        kept = generator.integers(1, SPECTRA + 1, len(molecules))
        for index, molecule in enumerate(molecules):
            count = int(self.counts[molecule])
            size = min(count, int(kept[index]))
            found[index, :size] = self.firsts[molecule] + generator.choice(
                count, size, replace=False
            )
        return found

    def candidates(self, molecules: np.ndarray, generator) -> np.ndarray:
        found = np.full((len(molecules), 1 + NEGATIVES), -1, np.int64)
        found[:, 0] = self.truths[molecules]
        for index, molecule in enumerate(molecules):
            natural = self.natural[molecule]
            natural = generator.permutation(natural[natural >= 0])
            hard = self.hard[molecule]
            hard = generator.permutation(hard[(hard >= 0) & ~np.isin(hard, natural)])
            first = natural[: max(NATURAL, NEGATIVES - len(hard))]
            chosen = np.concatenate([first, hard])[:NEGATIVES]
            found[index, 1 : 1 + len(chosen)] = chosen
        return found

    def __getitem__(self, index: int) -> dict:
        if self.forms is None:
            self.forms = np.load(self.directory / FORMS, mmap_mode="r")
            self.intensities = np.load(self.directory / INTENSITIES, mmap_mode="r")
        generator = np.random.default_rng((self.seed, index))
        molecules = self.batches[index]
        positions = self.positions(molecules, generator)
        rows, inverse = np.unique(positions.clip(0), return_inverse=True)
        inverse = inverse.reshape(positions.shape)
        intensities = np.asarray(self.intensities[rows])[inverse]
        intensities[positions < 0] = 0
        batch = peak_batch(
            np.asarray(self.forms[rows])[inverse],
            intensities,
            self.adducts[rows][inverse],
            self.bands[rows][inverse],
            self.parents[molecules],
        )
        batch |= graph_batch(self.store, self.candidates(molecules, generator))
        batch["weights"] = torch.from_numpy(self.weights[molecules])
        batch["natural"] = torch.from_numpy(self.natural_truth[molecules])
        return batch


def split(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    molecules = pl.read_parquet(directory / MOLECULES, columns=["structure"])
    held = (molecules["structure"] % VALIDATION_MODULUS == 0).to_numpy()
    listed = (np.load(directory / HARD) >= 0).any(axis=1)
    listed |= (np.load(directory / NATURAL_DECOYS) >= 0).any(axis=1)
    return np.flatnonzero(~held & listed), np.flatnonzero(held & listed)
