import json
import multiprocessing as mp
import operator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolHash
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ADDUCTS,
    FORMULA_ELEMENTS,
    MULTIPLES,
    graph_hydrogens,
)
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.spectra import SpectrumArrays, mass_corrections
from enveda_casmi.formulas import EXACT_MASSES, candidate_formulas
from enveda_casmi.modeling.formula_chain import CHAINS, chain_masks

MZS = "mzs.npy"
INTENSITIES = "intensities.npy"
SPECTRA = "spectra.parquet"
STRUCTURES = "structures.parquet"
KEYS = "keys.parquet"
LABELS = "labels.parquet"
FINGERPRINTS = "fingerprints.npy"
ON_BITS = "fingerprint_on_bits.npy"
ON_BIT_OFFSETS = "fingerprint_on_bit_offsets.npy"
FORMULAS = "formulas.npy"
ATOMS = "graph_atoms.npy"
ATOM_OFFSETS = "graph_atom_offsets.npy"
BONDS = "graph_bonds.npy"
BOND_OFFSETS = "graph_bond_offsets.npy"
GRAPH_CODES = "graph_codes.npy"
GRAPH_EXTRAS = "graph_extras.npy"
ATOM_COUNTS = "graph_atom_counts.npy"
EXTRA_COUNTS = "graph_extra_counts.npy"
HYDROGENS = "hydrogens.npy"
BIT_GAPS = "fingerprint_gaps.npy"
BIT_GAP_COUNTS = "fingerprint_gap_counts.npy"
PEAK_HASHES = "peak_hashes.npy"
SIDE_STRUCTURES = "structures"
COMPACT = "compact"
BOND_KINDS = 3
PARENT_REACH = 9
PARENT_CODES = PARENT_REACH * BOND_KINDS + 1
INDEX_BITS = 7
INDEX_MASK = 2**INDEX_BITS - 1
GAP_STEP = 255
MANIFEST = "manifest.json"
SAMPLE_ROWS = "sample_rows.npy"
BENCHES = ("bench-main", "bench-ead-confirm")
BENCH_KEYS = ("metric_key", "metric_key_rdkit26", "raw_ik14")
FOLDS = (0, 1, 2, 3, 4)
MAX_SPECTRA = 16
SET_SIZE_SUCCESS = 0.25
BATCHES_PER_POOL = 50
MAX_BATCH_PAIRS = 150_000
MIN_BATCH = 2
MAX_FORMULA_CANDIDATES = 512
HASH_CHUNK = 100_000
HASH_SEED = 20261102
PEAK_INTENSITY_FLOOR = 0.005
GRASS_AUGMENT_HIGH = 0.015
PROTECTED_PEAKS = 5


class OnBits:
    def __init__(self, directory: Path, bits: int):
        self.indices = np.load(directory / ON_BITS, mmap_mode="r")
        self.offsets = np.load(directory / ON_BIT_OFFSETS)
        self.width = -(-bits // 8)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, structures: np.ndarray) -> np.ndarray:
        starts = self.offsets[structures]
        sizes = self.offsets[structures + 1] - starts
        positions = run_positions(starts, sizes)
        dense = np.zeros((len(structures), self.width * 8), dtype=np.uint8)
        dense[np.repeat(np.arange(len(structures)), sizes), self.indices[positions]] = 1
        return np.packbits(dense, axis=1)


def run_positions(starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    ends = np.cumsum(sizes)
    return np.repeat(starts - ends + sizes, sizes) + np.arange(int(sizes.sum()))


def run_places(sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    owners = np.repeat(np.arange(len(sizes)), sizes)
    places = np.arange(len(owners)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    return owners, places


def count_offsets(counts: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))


class BitGaps:
    def __init__(self, directory: Path, bits: int):
        self.gaps = np.load(directory / BIT_GAPS, mmap_mode="r")
        self.gap_offsets = count_offsets(np.load(directory / BIT_GAP_COUNTS))
        self.bits = bits

    def _fingerprints_dense(self, structures: np.ndarray, dtype) -> np.ndarray:
        starts = self.gap_offsets[structures]
        sizes = self.gap_offsets[structures + 1] - starts
        gaps = self.gaps[run_positions(starts, sizes)].astype(np.int64)
        totals = np.cumsum(np.where(gaps == 0, GAP_STEP, gaps))
        before = np.concatenate(([0], totals))[np.cumsum(sizes) - sizes]
        rows = np.repeat(np.arange(len(structures)), sizes)
        positions = totals - np.repeat(before, sizes) - 1
        dense = np.zeros((len(structures), self.bits), dtype=dtype)
        kept = gaps > 0
        dense[rows[kept], positions[kept]] = 1
        return dense

    def gap_slices(self, structures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(structures) == 0:
            return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int64)
        starts = self.gap_offsets[structures]
        sizes = self.gap_offsets[structures + 1] - starts
        gaps = np.array(
            self.gaps[run_positions(starts, sizes)], dtype=np.uint8, copy=True
        )
        return gaps, sizes.astype(np.int64, copy=False)

    def fingerprints(self, structures: np.ndarray) -> np.ndarray:
        return self._fingerprints_dense(structures, np.float32)

    def fingerprints_uint8(self, structures: np.ndarray) -> np.ndarray:
        return self._fingerprints_dense(structures, np.uint8)


def decode_gaps_gpu(
    gaps_u8: np.ndarray,
    sizes_i64: np.ndarray,
    bits: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    n = len(sizes_i64)
    dense = torch.zeros((n, bits), device=device, dtype=dtype)
    total_len = len(gaps_u8)
    if n == 0 or total_len == 0:
        return dense
    gaps = torch.from_numpy(np.ascontiguousarray(gaps_u8)).to(device)
    sizes = torch.from_numpy(np.ascontiguousarray(sizes_i64)).to(device)
    steps = torch.where(gaps == 0, GAP_STEP, gaps.to(torch.int64))
    totals = torch.cumsum(steps, dim=0)
    starts = torch.cumsum(sizes, dim=0) - sizes
    before = torch.cat([totals.new_zeros(1), totals])[starts]
    rows = torch.repeat_interleave(
        torch.arange(n, device=device), sizes, output_size=total_len
    )
    positions = (
        totals - torch.repeat_interleave(before, sizes, output_size=total_len) - 1
    )
    kept = gaps > 0
    dense[rows[kept], positions[kept]] = 1
    return dense


class CompactGraphs(BitGaps):
    def __init__(self, directory: Path, bits: int):
        super().__init__(directory, bits)
        self.codes = np.load(directory / GRAPH_CODES, mmap_mode="r")
        self.extras = np.load(directory / GRAPH_EXTRAS, mmap_mode="r")
        self.counts = np.load(directory / ATOM_COUNTS)
        self.hydrogens = np.load(directory / HYDROGENS)
        self.atom_offsets = count_offsets(self.counts)
        self.extra_offsets = count_offsets(np.load(directory / EXTRA_COUNTS))

    def __len__(self) -> int:
        return len(self.counts)

    def atom_counts(self) -> np.ndarray:
        return self.counts

    def arrays(
        self, structures: np.ndarray, width: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        count = len(structures)
        sizes = self.counts[structures].astype(np.int64)
        width = int(sizes.max()) if width is None else width
        owners, places = run_places(sizes)
        codes = self.codes[run_positions(self.atom_offsets[structures], sizes)]
        codes = codes.astype(np.int64)
        elements = codes // PARENT_CODES
        links = codes % PARENT_CODES
        atoms = np.zeros((count, width), dtype=np.int64)
        mask = np.zeros((count, width), dtype=bool)
        atoms[owners, places] = elements
        mask[owners, places] = True
        bonds = np.zeros((count, width, width), dtype=np.int64)
        linked = links > 0
        steps = links[linked] - 1
        rows, children = owners[linked], places[linked]
        parents = children - steps // BOND_KINDS - 1
        kinds = steps % BOND_KINDS + 1
        bonds[rows, children, parents] = kinds
        bonds[rows, parents, children] = kinds
        starts = self.extra_offsets[structures]
        extra_sizes = self.extra_offsets[structures + 1] - starts
        extras = self.extras[run_positions(starts, extra_sizes)].astype(np.int64)
        rows = np.repeat(np.arange(count), extra_sizes)
        low = extras & INDEX_MASK
        high = (extras >> INDEX_BITS) & INDEX_MASK
        kinds = extras >> (2 * INDEX_BITS)
        bonds[rows, low, high] = kinds
        bonds[rows, high, low] = kinds
        return atoms, mask, bonds

    def tensors(self, structures: np.ndarray) -> dict:
        count = len(structures)
        atoms, mask, bonds = self.arrays(structures)
        owners = np.nonzero(mask)[0]
        elements = atoms[mask]
        formulas = np.zeros((count, len(FORMULA_ELEMENTS)), dtype=np.float32)
        formulas[:, 0] = self.hydrogens[structures]
        formulas[:, 1:] = np.bincount(
            owners * (len(FORMULA_ELEMENTS) - 1) + elements,
            minlength=count * (len(FORMULA_ELEMENTS) - 1),
        ).reshape(count, -1)
        return {
            "atoms": torch.from_numpy(atoms),
            "atom_mask": torch.from_numpy(mask),
            "bonds": torch.from_numpy(bonds),
            "hydrogens": torch.from_numpy(
                graph_hydrogens(atoms, bonds, mask, self.hydrogens[structures])
            ),
            "formulas": torch.from_numpy(formulas),
            "fingerprints": torch.from_numpy(self.fingerprints(structures)),
        }


class OnBitGraphs:
    def __init__(self, directory: Path, bits: int):
        self.graphs = graph_store(directory, OnBits(directory, bits))
        self.bits = bits

    def __len__(self) -> int:
        return len(self.graphs.atom_offsets) - 1

    def atom_counts(self) -> np.ndarray:
        return np.diff(self.graphs.atom_offsets)

    def tensors(self, structures: np.ndarray) -> dict:
        atoms, mask, bonds = graph_arrays(self.graphs, structures)
        return graph_tensors(self.graphs, structures, atoms, mask, bonds, self.bits)


@dataclass(frozen=True)
class GraphStore:
    atoms: np.ndarray
    atom_offsets: np.ndarray
    bonds: np.ndarray
    bond_offsets: np.ndarray
    formulas: np.ndarray
    fingerprints: np.ndarray | OnBits


def graph_store(directory: Path, fingerprints: np.ndarray | OnBits) -> GraphStore:
    return GraphStore(
        atoms=np.load(directory / ATOMS, mmap_mode="r"),
        atom_offsets=np.load(directory / ATOM_OFFSETS),
        bonds=np.load(directory / BONDS, mmap_mode="r"),
        bond_offsets=np.load(directory / BOND_OFFSETS),
        formulas=np.load(directory / FORMULAS, mmap_mode="r"),
        fingerprints=fingerprints,
    )


def load_graphs(directory: Path) -> GraphStore:
    return graph_store(directory, np.load(directory / FINGERPRINTS, mmap_mode="r"))


class Stacked:
    def __init__(self, first: np.ndarray, second: np.ndarray):
        self.first, self.second = first, second
        self.split = len(first)
        self.shape = (self.split + len(second), *first.shape[1:])
        self.dtype = first.dtype

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key):
        index, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if (
            index is None
            or index is Ellipsis
            or isinstance(index, (bool, np.bool_))
            or (
                isinstance(index, np.ndarray)
                and index.ndim == 0
                and index.dtype.kind not in "iu"
            )
        ):
            raise IndexError(f"unsupported row index {index!r}")
        if isinstance(index, slice) and any(np.ndim(item) > 0 for item in rest):
            return np.asarray(self[index])[(slice(None), *rest)]
        if isinstance(index, slice) and index.step not in (None, 1):
            index = np.arange(*index.indices(len(self)))
        if isinstance(index, slice):
            start, stop, _ = index.indices(len(self))
            if stop <= self.split:
                return self.first[(slice(start, stop), *rest)]
            if start >= self.split:
                return self.second[
                    (slice(start - self.split, stop - self.split), *rest)
                ]
            return np.concatenate(
                [
                    np.asarray(self.first[(slice(start, self.split), *rest)]),
                    np.asarray(self.second[(slice(0, stop - self.split), *rest)]),
                ]
            )
        if np.ndim(index) == 0:
            index = operator.index(index)
            if not -len(self) <= index < len(self):
                raise IndexError(f"index {index} out of range for {len(self)} rows")
            if index < 0:
                index += len(self)
            if index < self.split:
                return self.first[(index, *rest)]
            return self.second[(index - self.split, *rest)]
        index = np.asarray(index)
        if index.size == 0 and index.dtype != bool:
            index = index.astype(np.int64)
        if index.dtype == bool:
            if index.shape != (len(self),):
                raise IndexError(f"mask of shape {index.shape} for {len(self)} rows")
            index = np.flatnonzero(index)
        if ((index < -len(self)) | (index >= len(self))).any():
            raise IndexError(f"index out of range for {len(self)} rows")
        index = np.where(index < 0, index + len(self), index)
        if index.ndim != 1 or any(np.ndim(item) > 0 for item in rest):
            unique, inverse = np.unique(index, return_inverse=True)
            return self[unique][(inverse.reshape(index.shape), *rest)]
        low = index < self.split
        part = np.asarray(self.first[(index[:0], *rest)])
        found = np.empty((len(index), *part.shape[1:]), dtype=part.dtype)
        found[low] = self.first[(index[low], *rest)]
        found[~low] = self.second[(index[~low] - self.split, *rest)]
        return found


def stacked_graphs(first: GraphStore, second: GraphStore) -> GraphStore:
    return GraphStore(
        atoms=Stacked(first.atoms, second.atoms),
        atom_offsets=np.concatenate(
            [first.atom_offsets, second.atom_offsets[1:] + first.atom_offsets[-1]]
        ),
        bonds=Stacked(first.bonds, second.bonds),
        bond_offsets=np.concatenate(
            [first.bond_offsets, second.bond_offsets[1:] + first.bond_offsets[-1]]
        ),
        formulas=Stacked(first.formulas, second.formulas),
        fingerprints=Stacked(first.fingerprints, second.fingerprints),
    )


def load_bond_marginals(directory: Path) -> torch.Tensor:
    manifest = json.loads((directory / MANIFEST).read_text())
    return torch.tensor(manifest["bond_marginals"])


def batch_to(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def peak_tokens(mzs: torch.Tensor, precursors: np.ndarray) -> int:
    return int((mzs > 0).sum()) + int((precursors > 0).sum())


def filter_grass(
    mzs: np.ndarray,
    intensities: np.ndarray,
    augment: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    valid = mzs > 0
    peak_max = np.maximum(intensities.max(axis=1, keepdims=True), np.float32(1e-9))
    relative = intensities / peak_max
    if augment:
        floor = np.random.uniform(
            PEAK_INTENSITY_FLOOR, GRASS_AUGMENT_HIGH, size=(len(mzs), 1)
        ).astype(np.float32)
    else:
        floor = np.float32(PEAK_INTENSITY_FLOOR)
    protected = np.arange(mzs.shape[1])[None, :] < PROTECTED_PEAKS
    keep = valid & (protected | (relative >= floor))
    mzs = np.where(keep, mzs, np.float32(0.0))
    intensities = np.where(keep, intensities, np.float32(0.0))
    active = np.flatnonzero(keep.any(axis=0))
    width = int(active[-1]) + 1 if len(active) else 1
    return mzs[:, :width], intensities[:, :width]


def spectrum_tensors(
    arrays: SpectrumArrays,
    indices: np.ndarray,
    positions: np.ndarray,
    augment: bool = False,
) -> dict:
    counts = arrays.counts[indices].astype(np.int64)
    width = max(int(counts.max()), 1)
    raw_mzs = np.array(arrays.mzs[positions, :width], dtype=np.float32)
    raw_intensities = np.array(arrays.intensities[positions, :width], dtype=np.float32)
    raw_mzs, raw_intensities = filter_grass(raw_mzs, raw_intensities, augment=augment)
    mzs = torch.from_numpy(raw_mzs)
    shifts = torch.from_numpy(arrays.peak_shifts[indices]).unsqueeze(1)
    mzs = mzs + shifts * (mzs > 0)
    return {
        "peak_tokens": peak_tokens(mzs, arrays.precursors[indices]),
        "precursors": torch.from_numpy(arrays.precursors[indices]),
        "energies": torch.from_numpy(arrays.energies[indices]),
        "energy_spans": torch.from_numpy(arrays.energy_spans[indices]),
        "signal_levels": torch.from_numpy(arrays.signal_levels[indices]),
        "timstof": torch.from_numpy(arrays.timstof[indices]),
        "adducts": torch.from_numpy(arrays.adducts[indices].astype(np.int64)),
        "mzs": mzs,
        "intensities": torch.from_numpy(raw_intensities),
    }


def token_layout(counts: np.ndarray, owners: np.ndarray, molecules: int) -> dict:
    tokens = np.bincount(owners, weights=counts + 1, minlength=molecules)
    return {"molecules": molecules, "token_width": int(tokens.max())}


def peak_hashes(directory: Path) -> np.ndarray:
    path = directory / PEAK_HASHES
    if path.exists():
        return np.load(path)
    hashes = hash_peaks(directory)
    staged = path.with_suffix(".partial.npy")
    np.save(staged, hashes)
    staged.rename(path)
    return hashes


def hash_peaks(directory: Path) -> np.ndarray:
    mzs = np.load(directory / MZS, mmap_mode="r")
    intensities = np.load(directory / INTENSITIES, mmap_mode="r")
    random = np.random.default_rng(HASH_SEED)
    weights = random.integers(1, 2**64, 2 * mzs.shape[1], dtype=np.uint64) | 1
    hashes = np.empty(len(mzs), dtype=np.uint64)
    for start in range(0, len(mzs), HASH_CHUNK):
        stop = start + HASH_CHUNK
        peaks = np.hstack([mzs[start:stop], intensities[start:stop]])
        words = np.asarray(peaks).view(np.uint32).astype(np.uint64)
        hashes[start:stop] = (words * weights).sum(axis=1)
    return hashes


class MoleculeDataset(Dataset):
    def __init__(
        self,
        rows: pl.DataFrame,
        config: ExperimentConfig,
        training: bool,
        side: bool = False,
    ):
        self.training = training
        self.tolerance = config.generation.mass_tolerance_ppm
        self.formula_cache = {}
        self.chain = CHAINS.get(config.model.formula_head, CHAINS["chain"])
        candidate_formulas(300.0, self.tolerance)
        self.bits = config.fingerprint.bits
        self.graphs = load_graphs(config.structures_dir)
        directory = config.spectra_dir
        mzs = np.load(directory / MZS, mmap_mode="r")
        intensities = np.load(directory / INTENSITIES, mmap_mode="r")
        if side:
            extra = config.multiplex_dir
            self.graphs = stacked_graphs(
                self.graphs, load_graphs(extra / SIDE_STRUCTURES)
            )
            mzs = Stacked(mzs, np.load(extra / MZS, mmap_mode="r"))
            intensities = Stacked(
                intensities, np.load(extra / INTENSITIES, mmap_mode="r")
            )
        if "certain" not in rows.columns:
            rows = rows.with_columns(certain=pl.lit(True))
        rows = mass_corrections(rows)
        self.row_positions = rows["row"].to_numpy()
        shifts = rows["precursor_shift"].to_numpy()
        multiples = np.array([*(MULTIPLES[name] for name in ADDUCTS), 1.0])
        adducts = rows["adduct_id"].to_numpy().astype(np.int64)
        self.neutral_masses = (
            rows["neutral_mass"].to_numpy()
            + shifts / multiples[np.minimum(adducts, len(ADDUCTS))]
        )
        self.arrays = SpectrumArrays(
            mzs=mzs,
            intensities=intensities,
            counts=rows["count"].to_numpy(),
            precursors=(rows["precursor_mz"].to_numpy() + shifts).astype(np.float32),
            energies=rows["energy"].to_numpy(),
            energy_spans=rows["energy_span"].to_numpy(),
            signal_levels=rows["signal_level"].to_numpy(),
            timstof=rows["timstof"].to_numpy(),
            adducts=rows["adduct_id"].to_numpy(),
            peak_shifts=rows["peak_shift"].to_numpy(),
        )
        groups = (
            rows.with_row_index("position")
            .group_by("structure", "ingest_lib")
            .agg(pl.col("position"), pl.col("certain").all())
            .sort("structure", "ingest_lib")
        )
        self.group_certain = groups["certain"].to_numpy()
        weights = config.trainer.library_weights
        self.group_structures = groups["structure"].to_numpy()
        self.group_libraries = groups["ingest_lib"].to_list()
        self.group_weights = np.array(
            [weights.get(library, 1.0) for library in self.group_libraries]
        )
        if training and config.trainer.np_weight != 1.0:
            roles_path = config.roles_dir / "roles.parquet"
            np_ids = (
                pl.read_parquet(
                    roles_path,
                    columns=["source", "structure", "coconut", "np_examples"],
                )
                .filter(
                    pl.col("source") == "labelled",
                    pl.col("coconut") | pl.col("np_examples"),
                )["structure"]
                .to_numpy()
            )
            is_np = np.isin(self.group_structures, np_ids)
            self.group_weights = np.where(
                is_np, self.group_weights * config.trainer.np_weight, self.group_weights
            )
        self.offsets = np.cumsum([0, *groups["position"].list.len().to_list()])
        self.positions = groups["position"].explode().to_numpy()
        if training:
            changes = np.flatnonzero(np.diff(self.group_structures)) + 1
            self.starts = np.concatenate([[0], changes, [groups.height]])
        else:
            self.starts = np.arange(groups.height + 1)

    def __len__(self) -> int:
        return len(self.starts) - 1

    def atom_counts(self) -> np.ndarray:
        structures = self.group_structures[self.starts[:-1]]
        return np.asarray(self.graphs.formulas[structures, 1:]).sum(axis=1)

    def sample_weights(self) -> np.ndarray:
        return np.array(
            [
                self.group_weights[first:last].max()
                for first, last in zip(self.starts[:-1], self.starts[1:], strict=True)
            ]
        )

    def __getitem__(self, index: int) -> dict:
        first, last = self.starts[index], self.starts[index + 1]
        weights = self.group_weights[first:last]
        group = first
        if last - first > 1:
            group = first + np.random.choice(last - first, p=weights / weights.sum())
        spectra = self.positions[self.offsets[group] : self.offsets[group + 1]]
        random = np.random if self.training else np.random.default_rng(group)
        limit = min(random.geometric(SET_SIZE_SUCCESS), MAX_SPECTRA)
        if len(spectra) > limit:
            spectra = random.choice(spectra, limit, replace=False)
        return {"group": group, "spectra": np.sort(spectra)}

    def formula_choices(self, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        key = truth.tobytes()
        cached = self.formula_cache.get(key)
        if cached is None:
            found = candidate_formulas(float(truth @ EXACT_MASSES), self.tolerance)
            masks = chain_masks(self.chain, found, truth)
            others = found[(found != truth).any(axis=1)]
            if len(others) > MAX_FORMULA_CANDIDATES:
                chosen = np.random.choice(len(others), MAX_FORMULA_CANDIDATES, False)
                others = others[chosen]
            cached = self.formula_cache[key] = (others, masks)
        others, masks = cached
        return np.concatenate([truth[None], others]).astype(np.float32), masks

    def collate(self, items: list[dict]) -> dict:
        spectra = np.concatenate([item["spectra"] for item in items])
        sizes = [len(item["spectra"]) for item in items]
        positions = self.row_positions[spectra]
        batch = spectrum_tensors(self.arrays, spectra, positions, augment=self.training)
        batch["spectrum_molecule"] = torch.from_numpy(
            np.repeat(np.arange(len(items)), sizes)
        )
        owners = batch["spectrum_molecule"].numpy()
        filtered_counts = (batch["mzs"] > 0).sum(dim=1).numpy()
        batch |= token_layout(filtered_counts, owners, len(items))
        batch["spectrum_rows"] = torch.from_numpy(positions.astype(np.int64))
        batch["neutral_masses"] = torch.tensor(
            [np.median(self.neutral_masses[item["spectra"]]) for item in items],
            dtype=torch.float64,
        )
        batch["groups"] = torch.tensor([item["group"] for item in items])
        certain = self.group_certain[[item["group"] for item in items]]
        batch["certain"] = torch.from_numpy(certain)
        batch["spectrum_certain"] = torch.from_numpy(certain[owners])
        structures = self.group_structures[[item["group"] for item in items]]
        graphs = self.graphs
        atoms, mask, bonds = graph_arrays(graphs, structures)
        batch |= graph_tensors(graphs, structures, atoms, mask, bonds, self.bits)
        formulas = np.array(graphs.formulas[structures])
        batch["spectrum_structures"] = torch.from_numpy(
            structures[owners].astype(np.int64)
        )
        choices, masks = zip(*[self.formula_choices(formula) for formula in formulas])
        batch["formula_chain_masks"] = torch.from_numpy(np.stack(masks))
        batch["formula_chain_truth"] = torch.from_numpy(self.chain.counts(formulas))
        batch["formula_choices"] = torch.from_numpy(np.concatenate(choices))
        batch["formula_sizes"] = torch.tensor([len(item) for item in choices])
        batch["formula_owners"] = torch.from_numpy(
            np.repeat(np.arange(len(choices)), [len(item) for item in choices])
        )
        return batch


def isomer_lists(folder: Path | None) -> tuple[dict, np.ndarray] | None:
    if folder is None:
        return None
    candidates = (
        pl.read_parquet(folder / "candidates.parquet", columns=["structure", "slot"])
        .with_row_index("position")
        .sort("structure", "slot")
        .group_by("structure", maintain_order=True)
        .agg("position")
        .filter(pl.col("position").list.len() > 1)
    )
    lists = dict(
        zip(
            candidates["structure"].to_list(),
            [np.asarray(item) for item in candidates["position"].to_list()],
            strict=True,
        )
    )
    return lists, np.load(folder / "fingerprints.npy", mmap_mode="r")


def pad_graphs(
    graphs: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width = max(len(elements) for elements, _ in graphs)
    atoms = np.zeros((len(graphs), width), dtype=np.int64)
    mask = np.zeros((len(graphs), width), dtype=bool)
    bonds = np.zeros((len(graphs), width, width), dtype=np.int64)
    for index, (elements, edges) in enumerate(graphs):
        atoms[index, : len(elements)] = elements
        mask[index, : len(elements)] = True
        first, second, kind = edges.T
        bonds[index, first, second] = kind
        bonds[index, second, first] = kind
    return atoms, mask, bonds


def graph_arrays(
    graphs: GraphStore, structures: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    atoms, bonds = graphs.atom_offsets, graphs.bond_offsets
    return pad_graphs(
        [
            (
                graphs.atoms[atoms[structure] : atoms[structure + 1]],
                np.array(graphs.bonds[bonds[structure] : bonds[structure + 1]]),
            )
            for structure in structures
        ]
    )


def graph_tensors(
    graphs: GraphStore,
    structures: np.ndarray,
    atoms: np.ndarray,
    mask: np.ndarray,
    bonds: np.ndarray,
    bits: int,
) -> dict:
    packed = np.array(graphs.fingerprints[structures])
    formulas = np.array(graphs.formulas[structures])
    return {
        "atoms": torch.from_numpy(atoms),
        "atom_mask": torch.from_numpy(mask),
        "bonds": torch.from_numpy(bonds),
        "hydrogens": torch.from_numpy(
            graph_hydrogens(atoms, bonds, mask, formulas[:, 0])
        ),
        "formulas": torch.from_numpy(formulas.astype(np.float32)),
        "fingerprints": torch.from_numpy(
            np.unpackbits(packed, axis=1)[:, :bits].astype(np.float32)
        ),
    }


class StructureDataset(Dataset):
    def __init__(
        self,
        directory: Path,
        bits: int,
        inpaint: bool = False,
        sample_rows: Path | None = None,
    ):
        manifest = json.loads((directory / MANIFEST).read_text())
        compact = manifest.get("format") == COMPACT
        self.graphs = (CompactGraphs if compact else OnBitGraphs)(directory, bits)
        self.inpaint = inpaint
        if sample_rows is not None and not sample_rows.exists():
            raise FileNotFoundError(sample_rows)
        rows = sample_rows or (directory / SAMPLE_ROWS)
        self.rows = np.load(rows) if rows.exists() else np.arange(len(self.graphs))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> int:
        return index

    def atom_counts(self) -> np.ndarray:
        return self.graphs.atom_counts()[self.rows]

    def sample_weights(self) -> np.ndarray:
        return np.ones(len(self))

    def collate(self, items: list[int]) -> dict:
        batch = self.graphs.tensors(self.rows[np.array(items)].astype(np.int64))
        if self.inpaint:
            batch["scaffold"] = torch.from_numpy(scaffold_atoms(batch["bonds"].numpy()))
        return batch


def sigmoid(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    pos = x >= 0
    out = np.empty_like(x)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def graph_hashes(smiles: str) -> list[str]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return []
    Chem.RemoveStereochemistry(molecule)
    text = Chem.MolToSmiles(molecule)
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        return []
    return [
        f"{rdMolHash.MolHash(part, rdMolHash.HashFunction.ElementGraph)}|{sum(a.GetTotalNumHs() for a in part.GetAtoms())}"
        for part in Chem.GetMolFrags(molecule, asMols=True)
    ]


def _hash_smiles_chunk(smiles_list: list[str]) -> tuple[list[str], list[str]]:
    RDLogger.DisableLog("rdApp.*")
    keys, hashes = [], []
    for text in smiles_list:
        hashes.extend(graph_hashes(text))
        molecule = Chem.MolFromSmiles(text)
        if molecule is not None:
            keys.append(Chem.MolToInchiKey(molecule)[:14])
    return keys, hashes


def _smiles_keys_and_hashes(
    smiles_list: list[str], workers: int, desc: str
) -> tuple[list[str], list[str]]:
    RDLogger.DisableLog("rdApp.*")
    chunk = 5_000
    if workers > 1 and len(smiles_list) > chunk:
        chunks = [smiles_list[i : i + chunk] for i in range(0, len(smiles_list), chunk)]
        keys, hashes = [], []
        with mp.get_context("fork").Pool(workers) as pool:
            for part_keys, part_hashes in tqdm(
                pool.imap(_hash_smiles_chunk, chunks, chunksize=1),
                total=len(chunks),
                desc=desc,
            ):
                keys.extend(part_keys)
                hashes.extend(part_hashes)
        return keys, hashes
    return _hash_smiles_chunk(smiles_list)


def _check_chunk_filter(job: tuple[list[str], set[str], set[str]]) -> list[bool]:
    RDLogger.DisableLog("rdApp.*")
    smiles_list, excluded_keys, excluded_graphs = job
    keep = []
    for text in smiles_list:
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            keep.append(False)
            continue
        ik14 = Chem.MolToInchiKey(molecule)[:14]
        hashes = graph_hashes(text)
        keep.append(
            ik14 not in excluded_keys and not any(h in excluded_graphs for h in hashes)
        )
    return keep


def fpmax_exclusions(
    structures: Path,
    fold: int,
    roles_dir: Path,
    team_dir: Path,
    benchmark_keys_path: Path,
    workers: int,
) -> tuple[set[str], set[str]]:
    if fold not in FOLDS:
        raise ValueError(f"invalid fold {fold}")
    role_zero = roles_dir / "roles.parquet"
    role_fold = roles_dir / (
        "roles.parquet" if fold == 0 else f"fold-{fold}/roles.parquet"
    )
    struct_table = pl.read_parquet(
        structures / STRUCTURES, columns=["structure", "smiles"]
    )
    benchmark = set(json.loads(benchmark_keys_path.read_text()))
    role_k = (
        pl.read_parquet(
            role_fold, columns=["structure", "metric_key", "source", "role"]
        )
        .filter((pl.col("source") == "labelled") & (pl.col("role") == "hold-out"))
        .join(struct_table, on="structure", how="left")
    )
    keys = set(role_k["metric_key"].drop_nulls())
    smiles = role_k["smiles"].drop_nulls().to_list()
    bench_struct = (
        pl.read_parquet(role_zero, columns=["structure", "metric_key", "source"])
        .filter(
            (pl.col("source") == "labelled")
            & pl.col("metric_key").is_in(list(benchmark))
        )
        .join(struct_table, on="structure", how="left")
    )
    keys |= set(bench_struct["metric_key"].drop_nulls())
    smiles.extend(bench_struct["smiles"].drop_nulls().to_list())
    for bench in BENCHES:
        table = pl.read_parquet(
            team_dir / bench / "metadata.parquet", columns=[*BENCH_KEYS, "smiles"]
        )
        for column in BENCH_KEYS:
            keys |= set(table[column].drop_nulls())
        smiles.extend(table["smiles"].drop_nulls().to_list())
    unique_smiles = list(dict.fromkeys(smiles))
    part_keys, part_hashes = _smiles_keys_and_hashes(
        unique_smiles, workers, f"excluded structures (fold {fold})"
    )
    keys.update(part_keys)
    hashes = set(part_hashes)
    if not benchmark <= keys:
        raise ValueError(f"{len(benchmark - keys)} benchmark keys have no structure")
    if len(keys) < 50_000:
        raise ValueError(f"only {len(keys)} excluded keys built")
    return keys, hashes


def scaffold_atoms(bonds: np.ndarray) -> np.ndarray:
    linked = bonds > 0
    kept = linked.any(axis=2)
    while True:
        leaves = kept & ((linked & kept[:, None, :]).sum(axis=2) <= 1)
        if not leaves.any():
            break
        kept &= ~leaves
    return kept | ((bonds == 2) & kept[:, None, :]).any(axis=2)


class PredictedStructureDataset(Dataset):
    def __init__(
        self,
        structures: Path,
        fpmax_root: Path,
        fold: int,
        roles_dir: Path,
        team_dir: Path,
        benchmark_keys_path: Path,
        bits: int,
        static_mix: float = 0.0,
        inpaint: bool = False,
        workers: int = 8,
    ):
        if fold not in FOLDS:
            raise ValueError(f"invalid fold {fold}")
        if not 0.0 <= static_mix <= 1.0:
            raise ValueError(f"invalid static_mix {static_mix}")
        self.graphs = load_graphs(structures)
        self.bits = bits
        self.inpaint = inpaint
        sizes = np.diff(self.graphs.atom_offsets)
        excluded_keys, excluded_graphs = fpmax_exclusions(
            structures, fold, roles_dir, team_dir, benchmark_keys_path, workers
        )
        struct_table = pl.read_parquet(
            structures / STRUCTURES, columns=["structure", "metric_key", "smiles"]
        )
        self.probabilities, owners, rows, members = [], [], [], []
        dropped_excluded = 0
        for other in FOLDS:
            if other == fold:
                continue
            folder = fpmax_root / f"fold{other}" / "oof-full"
            manifest = json.loads((folder / MANIFEST).read_text())
            if manifest.get("fold") != other:
                raise ValueError(
                    f"{folder} manifest fold {manifest.get('fold')} != {other}"
                )
            z = np.load(folder / "oof_full.npz", allow_pickle=True)
            meta = pl.read_parquet(folder / "meta.parquet", columns=["structure"])
            if not np.array_equal(z["structures"], meta["structure"].to_numpy()):
                raise ValueError(f"{folder} structures differ from meta.parquet")
            has_spectra = z["has_spectra"].astype(bool)
            cand = (
                pl.DataFrame(
                    {
                        "structure": z["structures"],
                        "npz_row": np.arange(len(has_spectra), dtype=np.int64),
                        "has_spectra": has_spectra,
                    }
                )
                .filter(pl.col("has_spectra"))
                .join(struct_table, on="structure", how="left", maintain_order="left")
                .filter(pl.col("smiles").is_not_null())
            )
            cand = cand.filter(pl.Series(sizes[cand["structure"].to_numpy()] > 0))
            before_key = cand.height
            cand = cand.filter(~pl.col("metric_key").is_in(list(excluded_keys)))
            dropped_excluded += before_key - cand.height
            cand_smiles = cand["smiles"].to_list()
            chunk = 5_000
            if workers > 1 and len(cand_smiles) > chunk:
                jobs = [
                    (cand_smiles[i : i + chunk], excluded_keys, excluded_graphs)
                    for i in range(0, len(cand_smiles), chunk)
                ]
                keep_flags = []
                with mp.get_context("fork").Pool(workers) as pool:
                    for flags in tqdm(
                        pool.imap(_check_chunk_filter, jobs, chunksize=1),
                        total=len(jobs),
                        desc=f"filter fold{other}",
                    ):
                        keep_flags.extend(flags)
            else:
                keep_flags = _check_chunk_filter(
                    (cand_smiles, excluded_keys, excluded_graphs)
                )
            keep_arr = np.asarray(keep_flags, dtype=bool)
            dropped_excluded += int((~keep_arr).sum())
            kept = cand.filter(pl.Series(keep_arr))
            selected = kept["npz_row"].to_numpy()
            logits = z["oof_refiner_logits"][selected].astype(np.float32)
            if static_mix > 0.0:
                logits = (1.0 - static_mix) * logits + static_mix * z["static_logits"][
                    selected
                ].astype(np.float32)
            if logits.shape[1] != bits:
                raise ValueError(f"{folder} logits width {logits.shape[1]} != {bits}")
            if not np.isfinite(logits).all():
                raise ValueError(f"{folder} contains non-finite logits")
            probs = sigmoid(logits).astype(np.float16)
            self.probabilities.append(probs)
            owners.append(
                np.full(kept.height, len(self.probabilities) - 1, dtype=np.int64)
            )
            rows.append(np.arange(kept.height, dtype=np.int64))
            members.append(kept["structure"].to_numpy())
        self.owners = np.concatenate(owners)
        self.rows = np.concatenate(rows).astype(np.int64)
        self.structures = np.concatenate(members).astype(np.int64)
        self.sizes = sizes[self.structures]
        kept_meta = struct_table.filter(
            pl.col("structure").is_in(self.structures.tolist())
        )
        key_overlap = int(kept_meta["metric_key"].is_in(list(excluded_keys)).sum())
        check_k, check_h = _smiles_keys_and_hashes(
            kept_meta["smiles"].drop_nulls().to_list(), workers, "verify 0 overlap"
        )
        ik14_overlap = sum(k in excluded_keys for k in check_k)
        graph_overlap = sum(h in excluded_graphs for h in check_h)
        if key_overlap or ik14_overlap or graph_overlap:
            raise ValueError(
                f"overlap detected: metric={key_overlap} ik14={ik14_overlap} graph={graph_overlap}"
            )
        self.stats = {
            "fold": fold,
            "static_mix": static_mix,
            "inpaint": inpaint,
            "molecules": len(self.rows),
            "excluded_keys": len(excluded_keys),
            "excluded_graphs": len(excluded_graphs),
            "dropped_excluded": int(dropped_excluded),
            "excluded_overlap": 0,
            "excluded_graph_overlap": 0,
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> int:
        return index

    def atom_counts(self) -> np.ndarray:
        return self.sizes

    def sample_weights(self) -> np.ndarray:
        return np.ones(len(self))

    def collate(self, items: list[int]) -> dict:
        items = np.array(items)
        structures = self.structures[items]
        batch = graph_tensors(
            self.graphs, structures, *graph_arrays(self.graphs, structures), self.bits
        )
        if self.inpaint:
            batch["scaffold"] = torch.from_numpy(scaffold_atoms(batch["bonds"].numpy()))
        batch["probabilities"] = torch.from_numpy(
            np.stack(
                [
                    self.probabilities[owner][row]
                    for owner, row in zip(
                        self.owners[items], self.rows[items], strict=True
                    )
                ]
            ).astype(np.float32)
        )
        return batch


class SizeBatchSampler(Sampler):
    def __init__(self, sizes: np.ndarray, weights: np.ndarray, batch_size: int):
        self.sizes = sizes
        self.cumulative = torch.cumsum(torch.from_numpy(weights).double(), 0)
        self.batch_size = batch_size
        self.length = len(self.batches()[1]) - 1

    def __len__(self) -> int:
        return self.length

    def draws(self) -> np.ndarray:
        values = torch.rand(len(self.sizes), dtype=torch.float64) * self.cumulative[-1]
        draws = torch.searchsorted(self.cumulative, values, right=True)
        return draws.clamp(max=len(self.sizes) - 1).numpy()

    def batches(self) -> tuple[np.ndarray, np.ndarray]:
        draws = self.draws()
        pool_size = BATCHES_PER_POOL * self.batch_size
        keys = np.arange(len(draws)) // pool_size * (int(self.sizes.max()) + 1)
        keys += self.sizes[draws]
        flat = draws[np.argsort(keys, kind="stable")]
        del keys, draws
        widths = self.sizes[flat].astype(np.int64)
        steps = np.arange(len(flat)) - np.clip(
            MAX_BATCH_PAIRS // widths**2, MIN_BATCH, self.batch_size
        )
        del widths
        bounds = [0]
        for start in range(0, len(flat), pool_size):
            end = min(start + pool_size, len(flat))
            pool = steps[start:end]
            while bounds[-1] < end:
                bounds.append(start + int(np.searchsorted(pool, bounds[-1])))
        for index in range(len(bounds) - 2, 0, -1):
            if bounds[index + 1] - bounds[index] < MIN_BATCH:
                if bounds[index] - bounds[index - 1] > MIN_BATCH:
                    bounds[index] -= 1
                else:
                    del bounds[index]
        return flat, np.array(bounds)

    def __iter__(self):
        flat, bounds = self.batches()
        count = len(bounds) - 1
        order = torch.randperm(count).tolist()
        for index in range(self.length):
            batch = order[index % count]
            yield flat[bounds[batch] : bounds[batch + 1]].tolist()


def data_loader(
    dataset: MoleculeDataset | StructureDataset | PredictedStructureDataset,
    config: ExperimentConfig,
    training: bool,
) -> DataLoader:
    settings = {
        "collate_fn": dataset.collate,
        "num_workers": config.trainer.num_workers,
        "persistent_workers": config.trainer.num_workers > 0,
        "pin_memory": True,
    }
    if training:
        sampler = SizeBatchSampler(
            dataset.atom_counts(), dataset.sample_weights(), config.trainer.batch_size
        )
        return DataLoader(dataset, batch_sampler=sampler, **settings)
    return DataLoader(dataset, batch_size=config.trainer.batch_size, **settings)
