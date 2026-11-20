import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from enveda_casmi.chemistry import FORMULA_ELEMENTS, graph_hydrogens
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.spectra import SpectrumArrays, mass_corrections
from enveda_casmi.formulas import EXACT_MASSES, candidate_formulas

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
PEAK_TARGET_SLOTS = 64
MANIFEST = "manifest.json"
MAX_SPECTRA = 16
SET_SIZE_SUCCESS = 0.25
BATCHES_PER_POOL = 50
MAX_BATCH_PAIRS = 150_000
MIN_BATCH = 2
MAX_FORMULA_CANDIDATES = 512
HASH_CHUNK = 100_000
HASH_SEED = 20261102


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

    def fingerprints(self, structures: np.ndarray) -> np.ndarray:
        starts = self.gap_offsets[structures]
        sizes = self.gap_offsets[structures + 1] - starts
        gaps = self.gaps[run_positions(starts, sizes)].astype(np.int64)
        totals = np.cumsum(np.where(gaps == 0, GAP_STEP, gaps))
        before = np.concatenate(([0], totals))[np.cumsum(sizes) - sizes]
        rows = np.repeat(np.arange(len(structures)), sizes)
        positions = totals - np.repeat(before, sizes) - 1
        dense = np.zeros((len(structures), self.bits), dtype=np.float32)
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

    def tensors(self, structures: np.ndarray) -> dict:
        count = len(structures)
        sizes = self.counts[structures].astype(np.int64)
        width = int(sizes.max())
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
            index = int(index)
            if index < self.split:
                return self.first[(index, *rest)]
            return self.second[(index - self.split, *rest)]
        index = np.asarray(index)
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


def spectrum_tensors(
    arrays: SpectrumArrays, indices: np.ndarray, positions: np.ndarray
) -> dict:
    counts = arrays.counts[indices].astype(np.int64)
    width = max(int(counts.max()), 1)
    mzs = torch.from_numpy(np.array(arrays.mzs[positions, :width]))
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
        "intensities": torch.from_numpy(
            np.array(arrays.intensities[positions, :width])
        ),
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


@dataclass(frozen=True)
class PeakTargets:
    structure_offsets: np.ndarray
    structure_bits: np.ndarray
    row_offsets: np.ndarray
    columns: np.ndarray
    masks: np.ndarray

    @staticmethod
    def load(directory: Path) -> "PeakTargets":
        return PeakTargets(
            *(
                np.load(directory / f"{name}.npy", mmap_mode="r")
                for name in (
                    "structure_offsets",
                    "structure_bits",
                    "row_offsets",
                    "columns",
                    "masks",
                )
            )
        )

    def batch(self, rows: np.ndarray, structures: np.ndarray) -> dict:
        starts, stops = self.row_offsets[rows], self.row_offsets[rows + 1]
        counts = stops - starts
        spectra = np.repeat(np.arange(len(rows)), counts)
        flat = np.concatenate(
            [np.arange(start, stop) for start, stop in zip(starts, stops, strict=True)]
            or [np.zeros(0, np.int64)]
        )
        owners = structures[spectra]
        first, last = self.structure_offsets[owners], self.structure_offsets[owners + 1]
        slots = np.arange(PEAK_TARGET_SLOTS)
        places = first[:, None] + slots[None]
        bits = np.where(
            places < last[:, None],
            np.asarray(self.structure_bits)[
                np.minimum(places, len(self.structure_bits) - 1)
            ],
            -1,
        )
        return {
            "peak_spectra": torch.from_numpy(spectra.astype(np.int64)),
            "peak_positions": torch.from_numpy(
                np.asarray(self.columns[flat]).astype(np.int64) + 1
            ),
            "peak_bits": torch.from_numpy(bits.astype(np.int64)),
            "peak_masks": torch.from_numpy(
                np.asarray(self.masks[flat]).view(np.int64).copy()
            ),
        }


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
        self.neutral_masses = rows["neutral_mass"].to_numpy() + shifts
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
        self.offsets = np.cumsum([0, *groups["position"].list.len().to_list()])
        self.positions = groups["position"].explode().to_numpy()
        self.peak_targets = None
        if training and config.paths.peak_targets is not None:
            self.peak_targets = PeakTargets.load(config.paths.peak_targets)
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

    def formula_choices(self, truth: np.ndarray) -> np.ndarray:
        key = truth.tobytes()
        others = self.formula_cache.get(key)
        if others is None:
            others = candidate_formulas(float(truth @ EXACT_MASSES), self.tolerance)
            others = others[(others != truth).any(axis=1)]
            if len(others) > MAX_FORMULA_CANDIDATES:
                chosen = np.random.choice(len(others), MAX_FORMULA_CANDIDATES, False)
                others = others[chosen]
            self.formula_cache[key] = others
        return np.concatenate([truth[None], others]).astype(np.float32)

    def collate(self, items: list[dict]) -> dict:
        spectra = np.concatenate([item["spectra"] for item in items])
        sizes = [len(item["spectra"]) for item in items]
        positions = self.row_positions[spectra]
        batch = spectrum_tensors(self.arrays, spectra, positions)
        batch["spectrum_molecule"] = torch.from_numpy(
            np.repeat(np.arange(len(items)), sizes)
        )
        owners = batch["spectrum_molecule"].numpy()
        batch |= token_layout(self.arrays.counts[spectra], owners, len(items))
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
        choices = [self.formula_choices(formula) for formula in formulas]
        batch["formula_choices"] = torch.from_numpy(np.concatenate(choices))
        batch["formula_sizes"] = torch.tensor([len(item) for item in choices])
        batch["formula_owners"] = torch.from_numpy(
            np.repeat(np.arange(len(choices)), [len(item) for item in choices])
        )
        if self.peak_targets is not None:
            batch |= self.peak_targets.batch(positions, structures[owners])
        return batch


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
    def __init__(self, directory: Path, bits: int):
        manifest = json.loads((directory / MANIFEST).read_text())
        compact = manifest.get("format") == COMPACT
        self.graphs = (CompactGraphs if compact else OnBitGraphs)(directory, bits)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int) -> int:
        return index

    def atom_counts(self) -> np.ndarray:
        return self.graphs.atom_counts()

    def sample_weights(self) -> np.ndarray:
        return np.ones(len(self))

    def collate(self, items: list[int]) -> dict:
        return self.graphs.tensors(np.array(items))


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
    dataset: MoleculeDataset | StructureDataset,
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
