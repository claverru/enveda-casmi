import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from enveda_casmi.chemistry import ELEMENTS, graph_hydrogens
from enveda_casmi.data.dataset import (
    ATOM_COUNTS,
    BIT_GAP_COUNTS,
    BIT_GAPS,
    GAP_STEP,
    GRAPH_CODES,
    HYDROGENS,
    PARENT_CODES,
    CompactGraphs,
    count_offsets,
    run_positions,
)

ELEMENT_BITS = 7
MIN_ATOMS = 6
CHUNK = 250_000
THREADS = 16
SKETCH_GAPS = 8
SKETCH_BITS = 4
BIT_WIDTH = 12
WIDTH_STEP = 8
MIN_WIDTH = 16
WIDE_FORMULAS = 4
WEIGHT_CAP = 256
HASH_SALT = 0x9E3779B97F4A7C15
EASY, HARD = 0.4, 0.7


def bucket_width(atoms: np.ndarray | int) -> np.ndarray | int:
    return np.maximum(MIN_WIDTH, -(-np.asarray(atoms) // WIDTH_STEP) * WIDTH_STEP)


def splitmix(values: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = values.astype(np.uint64) + np.uint64(HASH_SALT)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def excluded_rows(keys: Path, bench_keys: Path) -> np.ndarray:
    import polars as pl

    from enveda_casmi.data.structures import excluded_mask

    rows = pl.read_parquet(keys, columns=["k1", "k2"])
    excluded = set(pl.read_parquet(bench_keys, columns=["ik14"])["ik14"].to_list())
    return np.flatnonzero(excluded_mask(rows, excluded).to_numpy())


def heavy_formulas(directory: Path, counts: np.ndarray) -> np.ndarray:
    codes = np.load(directory / GRAPH_CODES, mmap_mode="r")
    offsets = count_offsets(counts)
    table = np.uint64(1) << (
        np.uint64(ELEMENT_BITS) * (np.arange(256, dtype=np.uint64) // PARENT_CODES)
    )
    table[len(ELEMENTS) * PARENT_CODES :] = 0
    found = np.empty(len(counts), dtype=np.uint64)

    def part(start: int) -> None:
        stop = min(start + CHUNK, len(counts))
        piece = table[np.asarray(codes[offsets[start] : offsets[stop]])]
        found[start:stop] = np.add.reduceat(piece, offsets[start:stop] - offsets[start])

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(part, range(0, len(counts), CHUNK)))
    return found


def sketches(directory: Path) -> np.ndarray:
    gaps = np.load(directory / BIT_GAPS, mmap_mode="r")
    sizes = np.load(directory / BIT_GAP_COUNTS).astype(np.int64)
    offsets = count_offsets(sizes)
    found = np.empty(len(sizes), dtype=np.uint64)
    steps = np.arange(SKETCH_GAPS)

    def part(start: int) -> None:
        stop = min(start + CHUNK, len(sizes))
        first = offsets[start:stop, None] + steps
        inside = steps < sizes[start:stop, None]
        window = np.asarray(gaps[np.minimum(first, len(gaps) - 1)]).astype(np.int64)
        window = np.where(inside, window, GAP_STEP)
        positions = np.cumsum(np.where(window == 0, GAP_STEP, window), axis=1) - 1
        positions = np.where(inside & (window > 0), positions, 2**BIT_WIDTH - 1)
        positions = np.sort(positions, axis=1)[:, :SKETCH_BITS].astype(np.uint64)
        packed = np.zeros(stop - start, dtype=np.uint64)
        for column in range(SKETCH_BITS):
            packed = (packed << np.uint64(BIT_WIDTH)) | positions[:, column]
        found[start:stop] = packed

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(part, range(0, len(sizes), CHUNK)))
    return found


@dataclass
class FormulaIndex:
    offsets: np.ndarray
    members: np.ndarray
    atoms: np.ndarray
    coconut: np.ndarray
    heavy: np.ndarray
    hydrogens: np.ndarray
    excluded: int

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.offsets)

    def subset(self, groups: np.ndarray) -> "FormulaIndex":
        sizes = self.sizes[groups]
        positions = run_positions(self.offsets[groups], sizes)
        return FormulaIndex(
            count_offsets(sizes),
            self.members[positions],
            self.atoms[groups],
            self.coconut[groups],
            self.heavy[groups],
            self.hydrogens[groups],
            self.excluded,
        )


def formula_index(
    directory: Path, coconut_mask: Path, bench_keys: Path, device: torch.device
) -> FormulaIndex:
    counts = np.load(directory / ATOM_COUNTS)
    if counts.min() < 1:
        raise ValueError("empty graphs in the structure store")
    hydrogens = np.load(directory / HYDROGENS)
    coconut = np.load(coconut_mask) > 0
    if len(coconut) != len(counts):
        raise ValueError("COCONUT mask length differs from the structure store")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        pending = pool.submit(excluded_rows, directory / "keys.parquet", bench_keys)
        heavy = heavy_formulas(directory, counts)
        sketch = sketches(directory)
        excluded = pending.result()
    keep = counts >= MIN_ATOMS
    keep[excluded] = False
    rows = np.flatnonzero(keep).astype(np.int32)

    def on(values: np.ndarray) -> torch.Tensor:
        picked = values[rows]
        if picked.dtype == np.uint64:
            picked = picked.view(np.int64)
        return torch.from_numpy(picked).to(device)

    distinct, heavy_ids = torch.unique(on(heavy), return_inverse=True)
    del heavy
    keys = (heavy_ids << 8) | on(hydrogens).to(torch.int64)
    del heavy_ids
    formulas, ids = torch.unique(keys, return_inverse=True)
    del keys
    id_bits = max(1, int(len(formulas) - 1).bit_length())
    sketch_bits = 62 - id_bits
    order = on(sketch) >> max(0, SKETCH_BITS * BIT_WIDTH - sketch_bits)
    order |= (~on(coconut).bool()).to(torch.int64) << sketch_bits
    order |= ids << (sketch_bits + 1)
    order = torch.argsort(order).cpu().numpy()
    del sketch
    members = rows[order]
    del order
    sizes = torch.bincount(ids, minlength=len(formulas))
    coconut_sizes = torch.bincount(ids[on(coconut).bool()], minlength=len(formulas))
    del ids
    sizes = sizes.cpu().numpy()
    formulas = formulas.cpu().numpy().view(np.uint64)
    offsets = count_offsets(sizes)
    index = FormulaIndex(
        offsets,
        members,
        counts[members[offsets[:-1]]].astype(np.uint8),
        coconut_sizes.cpu().numpy().astype(np.int32),
        distinct.cpu()
        .numpy()
        .view(np.uint64)[(formulas >> np.uint64(8)).astype(np.int64)],
        (formulas & np.uint64(255)).astype(np.uint8),
        len(excluded),
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return index.subset(np.flatnonzero(sizes >= 2))


def formula_hashes(index: FormulaIndex) -> np.ndarray:
    return splitmix(index.heavy ^ splitmix(index.hydrogens.astype(np.uint64)))


def validation_groups(
    index: FormulaIndex, per_kind: int, isomers: int, smallest: int
) -> np.ndarray:
    hashes = formula_hashes(index)
    chosen = []
    for bearing in (True, False):
        kind = (index.coconut > 0) == bearing
        for floor in (isomers, smallest):
            eligible = np.flatnonzero(kind & (index.sizes >= floor))
            if len(eligible) >= per_kind or floor == smallest:
                break
        picked = eligible[np.argsort(hashes[eligible], kind="stable")[:per_kind]]
        chosen.append(picked)
    return np.sort(np.concatenate(chosen))


def pick(start: int, size: int, count: int, random: np.random.Generator) -> np.ndarray:
    if size <= count:
        return np.arange(start, start + size)
    run = count // 2
    first = int(random.integers(size - run + 1))
    rest = random.choice(size - run, count - run, replace=False)
    rest = np.where(rest >= first, rest + run, rest)
    return start + np.concatenate([np.arange(first, first + run), rest])


def formula_members(
    index: FormulaIndex, group: int, isomers: int, random: np.random.Generator
) -> np.ndarray:
    start, size, bearing = (
        int(index.offsets[group]),
        int(index.sizes[group]),
        int(index.coconut[group]),
    )
    if bearing >= isomers:
        places = pick(start, bearing, isomers, random)
    else:
        places = np.concatenate(
            [
                np.arange(start, start + bearing),
                pick(start + bearing, size - bearing, isomers - bearing, random),
            ]
        )
    return index.members[places]


def formulas_per_batch(width: int, formulas: int, wide_from: int) -> int:
    return WIDE_FORMULAS if width >= wide_from else formulas


@dataclass
class BatchSpec:
    members: np.ndarray
    valid: np.ndarray
    coconut: np.ndarray
    width: int
    difficulty: np.ndarray | None = None


def batch_spec(
    index: FormulaIndex,
    groups: list[int],
    count: int,
    isomers: int,
    random: np.random.Generator,
) -> BatchSpec:
    members = np.zeros((count, isomers), dtype=np.int64)
    valid = np.zeros((count, isomers), dtype=bool)
    for slot, group in enumerate(groups):
        found = formula_members(index, group, isomers, random)
        members[slot] = found[0]
        members[slot, : len(found)] = found
        valid[slot, : len(found)] = True
    members[len(groups) :] = members[0]
    coconut = np.zeros(count, dtype=bool)
    coconut[: len(groups)] = index.coconut[groups] > 0
    width = int(bucket_width(int(index.atoms[groups[0]])))
    return BatchSpec(members.ravel(), valid.ravel(), coconut, width)


class FormulaBatchSampler(Sampler):
    def __init__(
        self,
        index: FormulaIndex,
        formulas: int,
        isomers: int,
        steps: int,
        seed: int,
        wide_from: int,
    ):
        self.index = index
        self.formulas = formulas
        self.wide_from = wide_from
        self.isomers = isomers
        self.steps = steps
        self.seed = seed
        widths = bucket_width(index.atoms.astype(np.int64))
        weights = np.minimum(index.sizes, WEIGHT_CAP) ** 0.5
        bearing = index.coconut > 0
        self.kinds = []
        for kind in (bearing, ~bearing & (index.sizes >= isomers)):
            groups = np.flatnonzero(kind)
            buckets = {}
            for width in np.unique(widths[groups]):
                inside = groups[widths[groups] == width]
                buckets[int(width)] = (inside, np.cumsum(weights[inside]))
            self.kinds.append((groups, np.cumsum(weights[groups]), buckets))

    def __len__(self) -> int:
        return self.steps

    @staticmethod
    def draw(groups: np.ndarray, cumulative: np.ndarray, random) -> int:
        place = np.searchsorted(cumulative, random.random() * cumulative[-1], "right")
        return int(groups[min(place, len(groups) - 1)])

    def __iter__(self):
        random = np.random.default_rng(self.seed)
        for _ in range(self.steps):
            groups, cumulative, _ = self.kinds[int(random.random() < 0.5)]
            first = self.draw(groups, cumulative, random)
            width = int(bucket_width(int(self.index.atoms[first])))
            count = formulas_per_batch(width, self.formulas, self.wide_from)
            available = sum(len(k[2][width][0]) for k in self.kinds if width in k[2])
            chosen = [first]
            while len(chosen) < min(count, available):
                kind = self.kinds[int(random.random() < 0.5)][2].get(width)
                if kind is None:
                    kind = next(k[2][width] for k in self.kinds if width in k[2])
                group = self.draw(*kind, random)
                if group not in chosen:
                    chosen.append(group)
            yield batch_spec(self.index, chosen, count, self.isomers, random)


def tanimoto_difficulty(graphs: CompactGraphs, spec: BatchSpec, isomers: int):
    fingerprints = graphs.fingerprints_uint8(spec.members).astype(np.float32)
    fingerprints = fingerprints.reshape(-1, isomers, fingerprints.shape[1])
    shared = fingerprints @ fingerprints.transpose(0, 2, 1)
    bits = fingerprints.sum(axis=-1)
    similarity = shared / np.maximum(bits[:, :, None] + bits[:, None, :] - shared, 1)
    valid = spec.valid.reshape(-1, isomers)
    similarity = np.where(
        valid[:, None, :] & ~np.eye(isomers, dtype=bool), similarity, -1
    )
    nearest = similarity.max(axis=-1).ravel()
    return np.digitize(nearest, [EASY, HARD]).astype(np.int64)


def validation_specs(
    index: FormulaIndex,
    graphs: CompactGraphs,
    formulas: int,
    isomers: int,
    seed: int,
    wide_from: int,
) -> list[BatchSpec]:
    random = np.random.default_rng(seed)
    widths = bucket_width(index.atoms.astype(np.int64))
    specs = []
    for width in np.unique(widths):
        groups = np.flatnonzero(widths == width)
        count = formulas_per_batch(int(width), formulas, wide_from)
        for start in range(0, len(groups), count):
            chosen = groups[start : start + count].tolist()
            spec = batch_spec(index, chosen, count, isomers, random)
            spec.difficulty = tanimoto_difficulty(graphs, spec, isomers)
            specs.append(spec)
    return specs


class FormulaBatches(Dataset):
    def __init__(self, directory: Path, bits: int):
        self.graphs = CompactGraphs(directory, bits)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, spec: BatchSpec) -> dict:
        atoms, mask, bonds = self.graphs.arrays(spec.members, spec.width)
        hydrogens = graph_hydrogens(
            atoms, bonds, mask, self.graphs.hydrogens[spec.members]
        )
        batch = {
            "atoms": torch.from_numpy(atoms.astype(np.uint8)),
            "atom_mask": torch.from_numpy(mask),
            "bonds": torch.from_numpy(bonds.astype(np.uint8)),
            "hydrogens": torch.from_numpy(hydrogens.astype(np.uint8)),
            "valid": torch.from_numpy(spec.valid),
            "coconut": torch.from_numpy(spec.coconut),
        }
        if spec.difficulty is not None:
            batch["difficulty"] = torch.from_numpy(spec.difficulty)
        return batch
