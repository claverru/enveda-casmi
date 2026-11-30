import itertools
import multiprocessing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger

from enveda_casmi.chemistry import ELEMENT_IDS, FORMULA_ELEMENTS, morgan_generator
from enveda_casmi.data.spectra import PEAK_COLUMNS, clean_peaks
from enveda_casmi.mist.annotation import ADDUCTS, FRAGMENTS, annotate, merged
from enveda_casmi.mist.model import FINAL_BITS, Mist, predict

WEIGHTS = "mist.pt"
CHUNK = 16384
POOLED = 4096


def candidate_bits(text: str) -> tuple[bytes | None, str | None]:
    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        return None, None
    counts = [0] * len(FORMULA_ELEMENTS)
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in ELEMENT_IDS:
            return None, None
        counts[ELEMENT_IDS[symbol] + 1] += 1
        counts[0] += atom.GetTotalNumHs()
    bits = morgan_generator(2, FINAL_BITS).GetFingerprintAsNumPy(molecule)
    return np.packbits(bits.astype(np.uint8)).tobytes(), ",".join(map(str, counts))


def cosine(probabilities: np.ndarray, packed: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(packed, axis=1).astype(np.float32)
    norms = np.sqrt(bits.sum(axis=1)) * np.linalg.norm(probabilities)
    return bits @ probabilities / np.maximum(norms, 1e-9)


def measured_spectra(
    data_root: Path, molecule_ids: list[str], config, adducts: tuple, limit: int
) -> list[list[tuple]]:
    rows = pl.read_parquet(
        data_root / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
    ).filter(pl.col("adduct").is_in(adducts))
    mzs, heights, counts = clean_peaks(rows, config.spectra)
    found = {name: [] for name in molecule_ids}
    for index, (name, adduct, precursor) in enumerate(
        zip(rows["molecule_id"], rows["adduct"], rows["precursor_mz"], strict=True)
    ):
        if counts[index] and name in found and len(found[name]) < limit:
            found[name].append(
                (
                    mzs[index],
                    heights[index],
                    int(counts[index]),
                    float(precursor),
                    ADDUCTS.index(adduct),
                )
            )
    return [found[name] for name in molecule_ids]


@dataclass
class MistFeatures:
    model: Mist
    batch: int
    device: torch.device

    @classmethod
    def load(cls, directory: Path, batch: int, device: torch.device) -> "MistFeatures":
        return cls(Mist.load(directory / WEIGHTS, device), batch, device)

    def features(
        self,
        probabilities: list[np.ndarray],
        spectra: list[list[tuple]],
        smiles: list[list[str]],
        workers: int,
    ) -> list[np.ndarray]:
        self.model.require_annotation_rule()
        texts = sorted({text for part in smiles for text in part})
        if workers > 1 and len(texts) > POOLED:
            with multiprocessing.get_context("spawn").Pool(workers) as pool:
                found = pool.map(candidate_bits, texts, chunksize=512)
        else:
            found = [candidate_bits(text) for text in texts]
        described = dict(zip(texts, found, strict=True))
        pairs = sorted(
            {
                (molecule, described[text][1])
                for molecule, part in enumerate(smiles)
                if spectra[molecule]
                for text in part
                if described[text][1] is not None
            }
        )
        jobs = [
            (place, formula, item)
            for place, (molecule, formula) in enumerate(pairs)
            for item in spectra[molecule]
        ]
        totals = np.zeros((len(pairs), FINAL_BITS), np.float32)
        settings = self.model.settings
        fragments = settings["merged_fragments"] if settings["merged"] else FRAGMENTS
        places = np.array([place for place, _, _ in jobs])
        bounds = np.flatnonzero(np.diff(np.concatenate([[-1], places])))
        cuts = [*bounds[:: max(1, len(bounds) * CHUNK // max(len(jobs), 1))], len(jobs)]
        for start, stop in itertools.pairwise(cuts):
            part = jobs[start:stop]
            adducts = np.array([item[4] for _, _, item in part])
            owners = places[start:stop]
            annotated = annotate(
                np.array([formula.split(",") for _, formula, _ in part], np.int16),
                adducts,
                np.stack([item[0] for _, _, item in part]),
                np.stack([item[1] for _, _, item in part]),
                np.array([item[2] for _, _, item in part]),
                np.array([item[3] for _, _, item in part]),
                fragments,
            )
            counts = np.ones(len(part), np.float32)
            if settings["merged"]:
                _, first, inputs = np.unique(
                    owners * len(ADDUCTS) + adducts,
                    return_index=True,
                    return_inverse=True,
                )
                inputs = inputs.reshape(-1)
                annotated = merged(*annotated, inputs, len(first), fragments)
                counts = np.bincount(inputs).astype(np.float32)
                owners, adducts = owners[first], adducts[first]
            values = predict(self.model, *annotated, adducts, self.batch, self.device)
            np.add.at(totals, owners, values * counts[:, None])
        sizes = np.array([len(spectra[molecule]) for molecule, _ in pairs])
        pooled = {
            pair: totals[place] / sizes[place] for place, pair in enumerate(pairs)
        }
        results = []
        for molecule, part in enumerate(smiles):
            values = np.zeros((len(part), 2))
            groups = {}
            for position, text in enumerate(part):
                if (molecule, described[text][1]) in pooled:
                    groups.setdefault(described[text][1], []).append(position)
            for formula, positions in groups.items():
                mist = pooled[(molecule, formula)]
                packed = np.frombuffer(
                    b"".join(described[part[position]][0] for position in positions),
                    np.uint8,
                ).reshape(len(positions), -1)
                values[positions, 0] = cosine(mist, packed)
                values[positions, 1] = cosine(
                    (mist + probabilities[molecule]) / 2, packed
                )
            results.append(values)
        return results
