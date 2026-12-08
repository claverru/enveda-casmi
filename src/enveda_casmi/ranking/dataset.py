import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ELEMENTS,
    canonical_tautomer,
    molecule_from_graph,
    molecule_key,
    morgan_generator,
)
from enveda_casmi.config import SpectraConfig
from enveda_casmi.crossencoder.derivatives import TRANSFORMS
from enveda_casmi.data.dataset import CompactGraphs
from enveda_casmi.data.isomer_pretraining import ELEMENT_BITS, FormulaIndex
from enveda_casmi.data.spectra import clean_peaks, spectrum_features
from enveda_casmi.ranking.cleavage import (
    GRAPH_SCALARS,
    PEAKS,
    PHYSICS,
    Cleavage,
    cleavage_of,
    cut_endpoints,
    fragment_scalars,
    lability_set,
    list_physics,
    match,
    query_peaks,
    smiles_graph,
)

RDLogger.DisableLog("rdApp.*")

RUNS = Path("outputs/experiments/one-model-ranker")
TRAIN_ROOTS = tuple(RUNS / f"fold{fold}-definitive/holdout" for fold in range(1, 5))
VALIDATION_ROOT = RUNS / "fold0-definitive-v2/holdout"
PACK = Path("packs/definitive")
BENCHES = (
    Path("outputs/experiments/team-merge/bench-main/metadata.parquet"),
    Path("outputs/experiments/team-merge/bench-ead-confirm/metadata.parquet"),
)
BENCH_KEYS = Path("data/prepared/bench-ood-keys/keys.parquet")
STORE = Path("data/prepared/pretraining-v1.1-da70167cce11")
STORE_COCONUT = Path("data/prepared/retrieval-v1-62af54aa18f0/pool/coconut.npy")
SPECTRA = SpectraConfig(
    max_peaks=100, precursor_margin=2.0, min_peaks=1, max_precursor_error_ppm=20.0
)
CLASS_ORDER = (2, 1, 3)
KEY_LENGTH = 14
E180 = "enveda-180"
E180_WEIGHT = 0.2
COCONUT_WEIGHT = 2.0
RIVALS = 107
LIST_SIZE = 25
DECOYS = LIST_SIZE - 1
MIN_DECOYS = 5
TOP_RIVALS = 25
HARD_BUCKET = 8
DOCUMENTED_BUCKET = 8
DERIVATIVE_BUCKET = 4
DIVERSE_BUCKET = 4
DIVERSE_FROM = 39
DIVERSE_TANIMOTO = 0.4
FALLBACK_FROM = 25
TOPUPS = 16
DERIVATIVE_SEEDS = 2
DERIVATIVE_TRIES = 12
SINGLE_SHARE = 0.3
MAX_SPECTRA = 8
ENERGY_DROPOUT = 0.3
JITTER = 0.1
SHORT_SHARE = 0.15
SHORT_RANGE = (6, 24)
VALIDATION_PER_KIND = 1024
LABILITY = 64
CACHE_ENTRIES = 8_000
WIDE_FROM = 64
NARROW_BATCH = 4
WIDE_BATCH = 2
VALIDATION_SCALE = 2
MIN_WIDTH = 16
WIDTH_STEP = 8
MISSING_ENERGY = -1.0
FINGERPRINT = morgan_generator(2, 2048)
ITEMS = "items.parquet"
STRUCTURES = "structures.parquet"
MANIFEST = "manifest.json"
SPECTRUM_ARRAYS = ("mzs", "intensities", "precursors", "adducts", "energies", "spans")


def short_keys(column: pl.Expr) -> pl.Expr:
    return column.cast(pl.String).str.slice(0, KEY_LENGTH)


def bench_keys() -> set[str]:
    keys = set(pl.read_parquet(BENCH_KEYS, columns=["ik14"])["ik14"].to_list())
    for path in BENCHES:
        frame = pl.read_parquet(path)
        for column in ("metric_key", "metric_key_rdkit26", "raw_ik14"):
            if column in frame.columns:
                keys |= set(
                    frame.select(short_keys(pl.col(column))).to_series().drop_nulls()
                )
    return keys


def fold_keys(root: Path) -> set[str]:
    frame = pl.read_parquet(root / "molecules.parquet", columns=["metric_key"])
    return set(frame.select(short_keys(pl.col("metric_key"))).to_series().to_list())


def candidate_lists(root: Path) -> pl.LazyFrame:
    parts = [
        pl.scan_parquet(root / PACK / f"candidates-class{kind}.parquet")
        .select("molecule", "sid", "truth", "novo", "bernoulli")
        .with_columns(preference=pl.lit(place, pl.Int8))
        for place, kind in enumerate(CLASS_ORDER)
    ]
    frame = pl.concat(parts)
    chosen = (
        frame.filter(pl.col("truth"))
        .group_by("molecule")
        .agg(pl.col("preference").min())
    )
    return frame.join(chosen, on=["molecule", "preference"])


def fold_lists(root: Path, excluded: set[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    structures = pl.scan_parquet(root / "structures.parquet").select(
        "sid",
        key=short_keys(pl.col("key")),
        smiles="smiles",
        formula="formula",
        documented=(pl.col("coconut") > 0) | (pl.col("labelled") > 0),
    )
    frame = candidate_lists(root).join(structures, on="sid")
    truths = frame.filter(pl.col("truth")).select(
        "molecule",
        truth_key="key",
        truth_smiles="smiles",
        truth_formula="formula",
    )
    blocked = pl.Series(sorted(excluded), dtype=pl.String)
    rivals = (
        frame.join(truths, on="molecule")
        .filter(
            ~pl.col("truth")
            & ~pl.col("novo")
            & (pl.col("formula") == pl.col("truth_formula"))
            & (pl.col("key") != pl.col("truth_key"))
            & ~pl.col("key").is_in(blocked)
        )
        .sort(["molecule", "bernoulli"], descending=[False, True])
        .unique(["molecule", "key"], keep="first", maintain_order=True)
        .with_columns(rank=pl.int_range(pl.len()).over("molecule"))
        .filter(pl.col("rank") < RIVALS)
        .select("molecule", "rank", "key", "smiles", "documented")
        .collect()
    )
    return truths.collect(), rivals


def spectrum_tables(root: Path, output: Path) -> pl.DataFrame:
    frame = spectrum_features(
        pl.read_parquet(
            root / "test.parquet",
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "collision_energy_ev",
                "base_peak_intensity",
                "instrument_type",
            ],
        )
    )
    mzs, intensities, counts = clean_peaks(frame, SPECTRA)
    keep = counts > 0
    output.mkdir(parents=True, exist_ok=True)
    arrays = {
        "mzs": mzs[keep],
        "intensities": intensities[keep],
        "precursors": np.nan_to_num(
            frame["precursor_mz"].to_numpy().astype(np.float32)
        )[keep],
        "adducts": frame["adduct_id"].to_numpy().astype(np.int8)[keep],
        "energies": frame["energy"].to_numpy().astype(np.float32)[keep],
        "spans": frame["energy_span"].to_numpy().astype(np.float32)[keep],
    }
    for name, values in arrays.items():
        np.save(output / f"{name}.npy", values)
    ids = frame["molecule_id"].filter(pl.Series(keep))
    return (
        pl.DataFrame({"molecule_id": ids})
        .with_row_index("row")
        .group_by("molecule_id", maintain_order=True)
        .agg(spectra_start=pl.col("row").min(), spectra_count=pl.len())
        .with_columns(pl.col("spectra_start").cast(pl.Int64))
    )


def truth_atoms(smiles: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    atoms = np.zeros(len(smiles), np.int16)
    heavy = np.zeros(len(smiles), np.uint64)
    hydrogens = np.zeros(len(smiles), np.int16)
    for place, item in enumerate(smiles):
        found = cleavage_of(item)
        if found is None:
            continue
        graph = found.graph
        atoms[place] = len(graph.atoms)
        counts = np.bincount(graph.atoms, minlength=len(ELEMENTS)).astype(np.uint64)
        heavy[place] = int(
            (
                counts
                << (np.uint64(ELEMENT_BITS) * np.arange(len(ELEMENTS), dtype=np.uint64))
            ).sum()
        )
        hydrogens[place] = int(graph.hydrogens.sum())
    return atoms, heavy, hydrogens


def store_smiles(
    graphs: CompactGraphs, rows: np.ndarray
) -> list[tuple[str, str] | None]:
    found = []
    for row in rows.tolist():
        atoms, mask, bonds = graphs.arrays(np.array([row]))
        size = int(mask[0].sum())
        molecule = molecule_from_graph(atoms[0, :size], bonds[0, :size, :size])
        if molecule is None:
            found.append(None)
            continue
        hydrogens = sum(atom.GetTotalNumHs() for atom in molecule.GetAtoms())
        key = molecule_key(molecule)
        if key is None or hydrogens != int(graphs.hydrogens[row]):
            found.append(None)
            continue
        found.append((key, Chem.MolToSmiles(molecule)))
    return found


def topup_members(
    index: FormulaIndex, graphs: CompactGraphs, heavy: np.ndarray, hydrogens: np.ndarray
) -> list[list[tuple[str, str]]]:
    lookup = {
        (int(h), int(c)): g
        for g, (h, c) in enumerate(zip(index.heavy, index.hydrogens, strict=True))
    }
    found = []
    cached: dict[int, list[tuple[str, str]]] = {}
    for formula in tqdm(
        list(zip(heavy.tolist(), hydrogens.tolist(), strict=True)), desc="top-ups"
    ):
        group = lookup.get(formula)
        if group is None:
            found.append([])
            continue
        if group not in cached:
            start = int(index.offsets[group])
            size = min(int(index.coconut[group]), TOPUPS)
            rows = index.members[start : start + size]
            cached[group] = [item for item in store_smiles(graphs, rows) if item]
        found.append(cached[group])
    return found


def flat_lists(values: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.array([len(item) for item in values], np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    flat = np.array([v for item in values for v in item], np.int32)
    return offsets, flat


@dataclass
class StructureTable:
    keys: dict[str, int]
    smiles: list[str]
    documented: list[bool]

    def add(self, key: str, smiles: str, documented: bool) -> int:
        found = self.keys.get(key)
        if found is None:
            found = len(self.smiles)
            self.keys[key] = found
            self.smiles.append(smiles)
            self.documented.append(documented)
        elif documented:
            self.documented[found] = True
        return found


def fold_items(
    root: Path,
    source: int,
    output: Path,
    excluded: set[str],
    table: StructureTable,
) -> pl.DataFrame:
    truths, rivals = fold_lists(root, excluded)
    molecules = (
        pl.read_parquet(
            root / "molecules.parquet",
            columns=["molecule_id", "metric_key", "library", "coconut"],
        )
        .with_row_index("molecule")
        .with_columns(
            pl.col("molecule").cast(pl.Int32),
            metric_key=short_keys(pl.col("metric_key")),
        )
    )
    spectra = spectrum_tables(root, output / f"spectra-{source}")
    items = (
        molecules.join(truths, on="molecule")
        .join(spectra, on="molecule_id")
        .filter(
            ~pl.col("metric_key").is_in(pl.Series(sorted(excluded), dtype=pl.String))
        )
    )
    grouped = rivals.group_by("molecule", maintain_order=True).agg(
        "key", "smiles", "documented"
    )
    lists: dict[int, list[int]] = {}
    for molecule, keys, smiles, documented in grouped.iter_rows():
        lists[molecule] = [
            table.add(key, item, flag)
            for key, item, flag in zip(keys, smiles, documented, strict=True)
        ]
    truth_ids = [
        table.add(key, item, False)
        for key, item in zip(items["truth_key"], items["truth_smiles"], strict=True)
    ]
    atoms, heavy, hydrogens = truth_atoms([table.smiles[i] for i in truth_ids])
    return items.with_columns(
        truth=pl.Series(truth_ids, dtype=pl.Int32),
        rivals=pl.Series(
            [lists.get(m, []) for m in items["molecule"].to_list()],
            dtype=pl.List(pl.Int32),
        ),
        atoms=pl.Series(atoms),
        heavy=pl.Series(heavy),
        hydrogens=pl.Series(hydrogens),
        source=pl.lit(source, pl.Int8),
    ).filter(pl.col("atoms") > 0)


def item_weights(items: pl.DataFrame) -> pl.Series:
    return items.select(
        (1.0 / pl.len().over("metric_key"))
        * pl.when(pl.col("library") == E180).then(E180_WEIGHT).otherwise(1.0)
        * pl.when(pl.col("coconut")).then(COCONUT_WEIGHT).otherwise(1.0)
    ).to_series()


def validation_pick(items: pl.DataFrame, bench: set[str]) -> pl.DataFrame:
    eligible = (
        items.filter(
            (pl.col("library") != E180)
            & ~pl.col("metric_key").is_in(pl.Series(sorted(bench), dtype=pl.String))
            & (pl.col("rivals").list.len() >= DECOYS)
        )
        .with_columns(order=pl.col("metric_key").hash(VALIDATION_PER_KIND))
        .sort("order")
        .unique("metric_key", keep="first", maintain_order=True)
    )
    return pl.concat(
        [
            eligible.filter(pl.col("coconut")).head(VALIDATION_PER_KIND),
            eligible.filter(~pl.col("coconut")).head(VALIDATION_PER_KIND),
        ]
    ).drop("order")


def add_topups(
    items: pl.DataFrame, table: StructureTable, blocked: set[str], topups
) -> pl.DataFrame:
    documented = np.array(table.documented)
    needs = [
        int(documented[np.array(rivals, np.int64)].sum()) < DOCUMENTED_BUCKET
        if len(rivals)
        else True
        for rivals in items["rivals"].to_list()
    ]
    rows = np.flatnonzero(needs)
    members = topups(
        items["heavy"].to_numpy()[rows], items["hydrogens"].to_numpy()[rows]
    )
    extra: list[list[int]] = [[] for _ in range(items.height)]
    rival_lists = items["rivals"].to_list()
    truths = items["truth"].to_list()
    for row, found in zip(rows.tolist(), members, strict=True):
        own = set(rival_lists[row]) | {int(truths[row])}
        for key, smiles in found:
            if key in blocked:
                continue
            ident = table.add(key, smiles, True)
            if ident not in own:
                extra[row].append(ident)
                own.add(ident)
    return items.with_columns(topups=pl.Series(extra, dtype=pl.List(pl.Int32)))


def overlap_report(train_keys: set[str], held: dict[str, set[str]]) -> dict:
    return {
        name: {
            "self_check": len(keys & keys),
            "train_overlap": len(train_keys & keys),
        }
        for name, keys in held.items()
    }


def prepare(output: Path, device: torch.device) -> None:
    from enveda_casmi.data.isomer_pretraining import formula_index

    output.mkdir(parents=True, exist_ok=False)
    bench = bench_keys()
    held_fold = fold_keys(VALIDATION_ROOT)
    excluded = bench | held_fold
    table = StructureTable({}, [], [])
    parts = [
        fold_items(root, source, output, excluded, table)
        for source, root in enumerate(tqdm(TRAIN_ROOTS, desc="folds"))
    ]
    validation = validation_pick(
        fold_items(VALIDATION_ROOT, len(TRAIN_ROOTS), output, bench, table), bench
    )
    items = pl.concat(
        [
            *[part.with_columns(split=pl.lit("train")) for part in parts],
            validation.with_columns(split=pl.lit("validation")),
        ],
        how="vertical_relaxed",
    )
    index = formula_index(STORE, STORE_COCONUT, BENCH_KEYS, device)
    graphs = CompactGraphs(
        STORE, json.loads((STORE / "manifest.json").read_text())["fingerprint"]["bits"]
    )
    items = add_topups(
        items,
        table,
        excluded,
        lambda heavy, hydrogens: topup_members(index, graphs, heavy, hydrogens),
    ).filter(pl.col("rivals").list.len() + pl.col("topups").list.len() >= MIN_DECOYS)
    items = items.with_columns(
        weight=pl.when(pl.col("split") == "train")
        .then(item_weights(items))
        .otherwise(0.0)
    )
    train_keys = set(items.filter(pl.col("split") == "train")["metric_key"].to_list())
    bench_sets = {
        "fold0": held_fold,
        "bench-ood": set(
            pl.read_parquet(BENCH_KEYS, columns=["ik14"])["ik14"].to_list()
        ),
        **{
            path.parent.name: set(
                pl.read_parquet(path)
                .select(short_keys(pl.col("metric_key")))
                .to_series()
            )
            for path in BENCHES
        },
    }
    raw = set()
    for root in TRAIN_ROOTS:
        raw |= fold_keys(root)
    items.drop("truth_smiles", "truth_key", "truth_formula").write_parquet(
        output / ITEMS
    )
    pl.DataFrame(
        {
            "key": list(table.keys),
            "smiles": table.smiles,
            "documented": table.documented,
        }
    ).write_parquet(output / STRUCTURES)
    (output / MANIFEST).write_text(
        json.dumps(
            {
                "train_items": int((items["split"] == "train").sum()),
                "train_keys": len(train_keys),
                "validation_items": int((items["split"] == "validation").sum()),
                "structures": len(table.smiles),
                "overlap_before_exclusion": overlap_report(raw, bench_sets),
                "overlap": overlap_report(train_keys, bench_sets),
                "roots": [str(root) for root in (*TRAIN_ROOTS, VALIDATION_ROOT)],
            },
            indent=2,
        )
        + "\n"
    )


def transform_pairs() -> list[
    tuple[AllChem.ChemicalReaction, list[AllChem.ChemicalReaction]]
]:
    reactions = [AllChem.ReactionFromSmarts(smarts) for _, smarts, _ in TRANSFORMS]
    deltas = np.array([delta for _, _, delta in TRANSFORMS])
    pairs = []
    for place, delta in enumerate(deltas):
        if delta >= 0:
            continue
        partners = np.flatnonzero(np.abs(deltas + delta) < 1e-4)
        if len(partners):
            pairs.append((reactions[place], [reactions[p] for p in partners]))
    return pairs


def one_product(reaction, molecule: Chem.Mol, generator) -> Chem.Mol | None:
    products = reaction.RunReactants((molecule,))
    for choice in generator.permutation(len(products)).tolist():
        product = Chem.Mol(products[choice][0])
        try:
            Chem.SanitizeMol(product)
        except (ValueError, RuntimeError):
            continue
        return product
    return None


def heavy_signature(graph) -> tuple:
    return (
        *np.bincount(graph.atoms, minlength=len(ELEMENTS)).tolist(),
        int(graph.hydrogens.sum()),
    )


def regioisomers(
    smiles: str,
    pairs,
    signature: tuple,
    blocked: set[str],
    seen: set[str],
    count: int,
    generator,
) -> list[tuple[str, str]]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return []
    found: list[tuple[str, str]] = []
    tries = 0
    for choice in generator.permutation(len(pairs)).tolist():
        removal, additions = pairs[choice]
        stripped = one_product(removal, molecule, generator)
        if stripped is None:
            continue
        tries += 1
        addition = additions[int(generator.integers(len(additions)))]
        product = one_product(addition, stripped, generator)
        product = None if product is None else canonical_tautomer(product)
        if product is not None:
            text = Chem.MolToSmiles(product)
            graph = smiles_graph(text)
            key = None if graph is None else molecule_key(product)
            if (
                key is not None
                and key not in blocked
                and key not in seen
                and heavy_signature(graph) == signature
            ):
                seen.add(key)
                found.append((key, text))
        if len(found) >= count or tries >= DERIVATIVE_TRIES:
            break
    return found


def bucket_width(size: int) -> int:
    return max(MIN_WIDTH, -(-size // WIDTH_STEP) * WIDTH_STEP)


class TextColumn:
    def __init__(self, column: pl.Series):
        sizes = column.str.len_bytes().to_numpy().astype(np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.data = np.frombuffer(column.str.join("").item().encode(), np.uint8)

    def __getitem__(self, index: int) -> str:
        index = int(index)
        return (
            self.data[self.offsets[index] : self.offsets[index + 1]].tobytes().decode()
        )


class Structures:
    def __init__(self, directory: Path):
        frame = pl.read_parquet(directory / STRUCTURES)
        self.smiles = TextColumn(frame["smiles"])
        self.keys = TextColumn(frame["key"])
        self.documented = frame["documented"].to_numpy()


class Lists(Dataset):
    def __init__(
        self,
        directory: Path,
        split: str,
        structures: Structures,
        derivative_decoys: bool = True,
        swapped: bool = False,
    ):
        self.directory = directory
        frame = pl.read_parquet(directory / ITEMS).filter(pl.col("split") == split)
        self.items = frame.select(
            "source",
            "metric_key",
            "coconut",
            "weight",
            "truth",
            "atoms",
            "spectra_start",
            "spectra_count",
        ).to_dict(as_series=False)
        self.rival_offsets, self.rival_values = flat_lists(frame["rivals"].to_list())
        self.topup_offsets, self.topup_values = flat_lists(frame["topups"].to_list())
        self.smiles = structures.smiles
        self.keys = structures.keys
        self.documented = structures.documented
        self.training = split == "train"
        self.derivative_decoys = derivative_decoys and self.training
        self.swapped = swapped
        self.blocked: set[str] = (
            bench_keys() | fold_keys(VALIDATION_ROOT)
            if self.derivative_decoys
            else set()
        )
        self.spectra: dict[int, dict[str, np.ndarray]] = {}
        self.cache: OrderedDict = OrderedDict()
        self.fingerprints: OrderedDict = OrderedDict()
        self.pairs = None

    def __len__(self) -> int:
        return len(self.items["truth"])

    def widths(self) -> np.ndarray:
        return np.array(self.items["atoms"])

    def arrays(self, source: int) -> dict[str, np.ndarray]:
        if source not in self.spectra:
            folder = self.directory / f"spectra-{source}"
            self.spectra[source] = {
                name: np.load(folder / f"{name}.npy", mmap_mode="r")
                for name in SPECTRUM_ARRAYS
            }
        return self.spectra[source]

    def cleavage(self, ident: int | str) -> Cleavage | None:
        if ident in self.cache:
            self.cache.move_to_end(ident)
            return self.cache[ident]
        if isinstance(ident, str):
            return cleavage_of(ident)
        found = cleavage_of(self.smiles[ident])
        self.cache[ident] = found
        if len(self.cache) > CACHE_ENTRIES:
            self.cache.popitem(last=False)
        return found

    def fingerprint(self, ident: int):
        if ident not in self.fingerprints:
            molecule = Chem.MolFromSmiles(self.smiles[ident])
            self.fingerprints[ident] = (
                None if molecule is None else FINGERPRINT.GetFingerprint(molecule)
            )
            if len(self.fingerprints) > CACHE_ENTRIES:
                self.fingerprints.popitem(last=False)
        return self.fingerprints[ident]

    def rivals(self, index: int) -> np.ndarray:
        return self.rival_values[
            self.rival_offsets[index] : self.rival_offsets[index + 1]
        ]

    def topups(self, index: int) -> np.ndarray:
        return self.topup_values[
            self.topup_offsets[index] : self.topup_offsets[index + 1]
        ]

    def spectra_rows(self, index: int, generator) -> np.ndarray:
        start = self.items["spectra_start"][index]
        count = self.items["spectra_count"][index]
        rows = np.arange(start, start + count)
        if not self.training:
            return rows[:MAX_SPECTRA]
        if generator.random() < SINGLE_SHARE or count == 1:
            wanted = 1
        else:
            wanted = int(generator.integers(2, MAX_SPECTRA + 1))
        return np.sort(generator.choice(rows, min(wanted, count), replace=False))

    def spectra_of(self, index: int, generator) -> dict[str, np.ndarray]:
        arrays = self.arrays(self.items["source"][index])
        rows = self.spectra_rows(index, generator)
        found = {name: np.array(arrays[name][rows]) for name in SPECTRUM_ARRAYS}
        width = max(1, int((found["mzs"] > 0).sum(axis=1).max()))
        found["mzs"] = found["mzs"][:, :width]
        found["intensities"] = found["intensities"][:, :width]
        if self.training:
            jitter = generator.uniform(
                1 - JITTER, 1 + JITTER, found["intensities"].shape
            )
            found["intensities"] = (found["intensities"] * jitter).astype(np.float32)
            dropped = generator.random(len(rows)) < ENERGY_DROPOUT
            found["energies"] = np.where(
                dropped, MISSING_ENERGY, found["energies"]
            ).astype(np.float32)
            found["spans"] = np.where(dropped, 0.0, found["spans"]).astype(np.float32)
        return found

    def usable(self, pool, limit: int | None = None) -> list[int]:
        found = []
        for ident in pool:
            if limit is not None and len(found) >= limit:
                break
            if self.cleavage(int(ident)) is not None:
                found.append(int(ident))
        return found

    def decoys(self, index: int, generator) -> list[int | str]:
        rivals = self.rivals(index)
        truth = self.items["truth"][index]
        if not self.training:
            return self.usable(rivals, DECOYS)
        topups = self.topups(index)
        target = DECOYS
        if generator.random() < SHORT_SHARE:
            target = int(generator.integers(SHORT_RANGE[0], SHORT_RANGE[1] + 1)) - 1
        chosen: list[int | str] = []
        taken: set[int] = {truth}

        def take(pool, count: int) -> int:
            added = 0
            for ident in pool:
                if len(chosen) >= target or added >= count:
                    break
                ident = int(ident)
                if ident in taken or self.cleavage(ident) is None:
                    continue
                taken.add(ident)
                chosen.append(ident)
                added += 1
            return added

        derived, seeds = [], []
        if self.derivative_decoys and len(rivals):
            derived, seeds = self.derivatives(index, generator)
        hard = take(seeds, len(seeds))
        take(generator.permutation(rivals[:TOP_RIVALS]), HARD_BUCKET - hard)
        documented = rivals[self.documented[rivals]]
        found = take(
            [*generator.permutation(documented), *generator.permutation(topups)],
            DOCUMENTED_BUCKET,
        )
        take(generator.permutation(rivals[FALLBACK_FROM:]), DOCUMENTED_BUCKET - found)
        if len(derived) <= target - len(chosen):
            chosen.extend(derived)
        pool = [
            int(i)
            for i in generator.permutation(
                np.concatenate([rivals[DIVERSE_FROM:], topups])
            )
            if int(i) not in taken
        ]
        take(self.dissimilar(truth, pool, DIVERSE_BUCKET), DIVERSE_BUCKET)
        for pool in (generator.permutation(rivals[FALLBACK_FROM:]), rivals, topups):
            take(pool, target)
        return chosen

    def dissimilar(self, truth: int, pool: list[int], count: int) -> list[int]:
        reference = self.fingerprint(truth)
        found = []
        for ident in pool:
            if reference is None or len(found) >= count:
                break
            other = self.fingerprint(ident)
            if (
                other is not None
                and DataStructs.TanimotoSimilarity(reference, other) < DIVERSE_TANIMOTO
            ):
                found.append(ident)
        return found

    def derivatives(self, index: int, generator) -> tuple[list[str], list[int]]:
        if self.pairs is None:
            self.pairs = transform_pairs()
        truth = self.items["truth"][index]
        signature = heavy_signature(self.cleavage(truth).graph)
        rivals = self.usable(self.rivals(index)[:DERIVATIVE_SEEDS])
        seen = {self.keys[int(i)] for i in self.rivals(index)}
        seen |= {self.keys[int(i)] for i in self.topups(index)}
        seen.add(self.keys[truth])
        clusters = [
            regioisomers(
                self.smiles[seed],
                self.pairs,
                signature,
                self.blocked,
                seen,
                2,
                generator,
            )
            for seed in [truth, *rivals]
        ]
        filled = [place for place, found in enumerate(clusters) if found]
        if len(filled) < 2:
            return [], []
        share = min(
            min(len(clusters[p]) for p in filled), DERIVATIVE_BUCKET // len(filled)
        )
        texts = [
            text
            for p in filled
            for _, text in clusters[p][:share]
            if self.cleavage(text) is not None
        ]
        return texts, [rivals[p - 1] for p in filled if p > 0]

    def __getitem__(self, request: tuple[int, int]) -> dict:
        index, seed = request
        generator = np.random.default_rng(seed)
        truth = self.items["truth"][index]
        decoys = self.decoys(index, generator)
        candidates: list[int | str] = [truth, *decoys]
        shuffler = generator if self.training else np.random.default_rng(index)
        order = shuffler.permutation(len(candidates))
        candidates = [candidates[i] for i in order]
        label = int(np.flatnonzero(order == 0)[0])
        source = (index + 1) % len(self) if self.swapped else index
        spectra = self.spectra_of(source, generator)
        cleavages = [self.cleavage(c) for c in candidates]
        return assemble(
            cleavages, spectra, label, bool(self.items["coconut"][index]), generator
        )


def assemble(
    cleavages: list[Cleavage], spectra: dict, label: int, coconut: bool, generator
) -> dict:
    peaks = query_peaks(
        spectra["mzs"],
        spectra["intensities"],
        spectra["precursors"],
        spectra["adducts"],
    )
    matches = [match(c, peaks) for c in cleavages]
    physics = list_physics(cleavages, matches)
    size = len(cleavages[0].graph.atoms)
    count, found = len(cleavages), len(peaks.mzs)
    atoms = np.zeros((count, size), np.int8)
    hydrogens = np.zeros((count, size), np.int8)
    bonds = np.zeros((count, size, size), np.int8)
    members = np.zeros((count, PEAKS, size), bool)
    ends = np.full((count, PEAKS, 2, 2), -1, np.int16)
    scalars = np.zeros((count, PEAKS, GRAPH_SCALARS), np.float32)
    explained = np.zeros((count, PEAKS), bool)
    for slot, (cleavage, hit) in enumerate(zip(cleavages, matches, strict=True)):
        graph = cleavage.graph
        atoms[slot] = graph.atoms
        hydrogens[slot] = graph.hydrogens
        bonds[slot, graph.bonds[:, 0], graph.bonds[:, 1]] = graph.bonds[:, 2]
        bonds[slot, graph.bonds[:, 1], graph.bonds[:, 0]] = graph.bonds[:, 2]
        picked = np.where(hit.explained, hit.fragments, 0)
        members[slot, :found] = cleavage.members[picked] & hit.explained[:, None]
        ends[slot, :found] = cut_endpoints(cleavage, hit.fragments)
        scalars[slot, :found] = fragment_scalars(cleavage, hit.fragments)
        explained[slot, :found] = hit.explained
    padded = np.zeros((count, PEAKS, PHYSICS), np.float32)
    padded[:, :found] = physics
    truth_cleavage = cleavages[label]
    chosen, target, weight = lability_set(
        truth_cleavage, peaks, matches[label], LABILITY, generator
    )
    lab_members = np.zeros((LABILITY, size), bool)
    lab_members[: len(chosen)] = truth_cleavage.members[chosen]
    lab_ends = np.full((LABILITY, 2, 2), -1, np.int16)
    lab_ends[: len(chosen)] = cut_endpoints(truth_cleavage, chosen)
    lab_scalars = np.zeros((LABILITY, GRAPH_SCALARS), np.float32)
    lab_scalars[: len(chosen)] = fragment_scalars(truth_cleavage, chosen)
    lab_target = np.zeros(LABILITY, np.float32)
    lab_target[: len(chosen)] = target
    lab_weight = np.zeros(LABILITY, np.float32)
    lab_weight[: len(chosen)] = weight
    peak_spectrum = np.zeros(PEAKS, np.int64)
    peak_position = np.zeros(PEAKS, np.int64)
    peak_score = np.zeros(PEAKS, np.float32)
    peak_spectrum[:found] = peaks.spectra
    peak_position[:found] = peaks.positions
    peak_score[:found] = peaks.scores
    return {
        "spectra": spectra,
        "peak_spectrum": peak_spectrum,
        "peak_position": peak_position,
        "peak_score": peak_score,
        "peak_count": found,
        "atoms": atoms,
        "hydrogens": hydrogens,
        "bonds": bonds,
        "members": members,
        "ends": ends,
        "physics": padded,
        "scalars": scalars,
        "explained": explained,
        "lab_members": lab_members,
        "lab_ends": lab_ends,
        "lab_scalars": lab_scalars,
        "lab_target": lab_target,
        "lab_weight": lab_weight,
        "label": label,
        "coconut": coconut,
    }


def collate(items: list[dict]) -> dict:
    batch = len(items)
    size = bucket_width(max(item["atoms"].shape[1] for item in items))
    width = max(item["spectra"]["mzs"].shape[1] for item in items)
    counts = [len(item["spectra"]["precursors"]) for item in items]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    spectra = {}
    for name in SPECTRUM_ARRAYS:
        parts = [item["spectra"][name] for item in items]
        if name in ("mzs", "intensities"):
            parts = [np.pad(p, ((0, 0), (0, width - p.shape[1]))) for p in parts]
        spectra[name] = np.concatenate(parts)
    mzs = torch.from_numpy(spectra["mzs"])
    out = {
        "precursors": torch.from_numpy(spectra["precursors"]),
        "mzs": mzs,
        "intensities": torch.from_numpy(spectra["intensities"]),
        "energies": torch.from_numpy(spectra["energies"]),
        "energy_spans": torch.from_numpy(spectra["spans"]),
        "adducts": torch.from_numpy(spectra["adducts"].astype(np.int64)),
        "peak_tokens": int((mzs > 0).sum()) + int((spectra["precursors"] > 0).sum()),
        "owners": torch.from_numpy(np.repeat(np.arange(batch), counts)),
    }
    peak_valid = np.zeros((batch, PEAKS), bool)
    for slot, item in enumerate(items):
        peak_valid[slot, : max(1, item["peak_count"])] = True
    out["peak_valid"] = torch.from_numpy(peak_valid)
    out["peak_spectrum"] = torch.from_numpy(
        np.stack(
            [item["peak_spectrum"] + offsets[slot] for slot, item in enumerate(items)]
        )
    )
    out["peak_position"] = torch.from_numpy(
        np.stack([item["peak_position"] for item in items])
    )
    out["peak_score"] = torch.from_numpy(
        np.stack([item["peak_score"] for item in items])
    )
    shape = (batch, LIST_SIZE)
    candidate_valid = np.zeros(shape, bool)
    atoms = np.zeros((*shape, size), np.int64)
    hydrogens = np.zeros((*shape, size), np.int64)
    atom_mask = np.zeros((*shape, size), bool)
    bonds = np.zeros((*shape, size, size), np.int8)
    members = np.zeros((*shape, PEAKS, size), bool)
    ends = np.full((*shape, PEAKS, 2, 2), -1, np.int64)
    physics = np.zeros((*shape, PEAKS, PHYSICS), np.float32)
    scalars = np.zeros((*shape, PEAKS, GRAPH_SCALARS), np.float32)
    explained = np.zeros((*shape, PEAKS), bool)
    lab_members = np.zeros((batch, LABILITY, size), bool)
    for slot, item in enumerate(items):
        count, atoms_here = item["atoms"].shape
        candidate_valid[slot, :count] = True
        atoms[slot, :count, :atoms_here] = item["atoms"]
        hydrogens[slot, :count, :atoms_here] = item["hydrogens"]
        atom_mask[slot, :count, :atoms_here] = True
        bonds[slot, :count, :atoms_here, :atoms_here] = item["bonds"]
        members[slot, :count, :, :atoms_here] = item["members"]
        ends[slot, :count] = item["ends"]
        physics[slot, :count] = item["physics"]
        scalars[slot, :count] = item["scalars"]
        explained[slot, :count] = item["explained"]
        lab_members[slot, :, :atoms_here] = item["lab_members"]
    out |= {
        "candidate_valid": torch.from_numpy(candidate_valid),
        "atoms": torch.from_numpy(atoms),
        "hydrogens": torch.from_numpy(hydrogens),
        "atom_mask": torch.from_numpy(atom_mask),
        "bonds": torch.from_numpy(bonds),
        "members": torch.from_numpy(members),
        "ends": torch.from_numpy(ends),
        "physics": torch.from_numpy(physics),
        "scalars": torch.from_numpy(scalars),
        "explained": torch.from_numpy(explained),
        "lab_members": torch.from_numpy(lab_members),
        "lab_ends": torch.from_numpy(
            np.stack([i["lab_ends"] for i in items]).astype(np.int64)
        ),
        "lab_scalars": torch.from_numpy(np.stack([i["lab_scalars"] for i in items])),
        "lab_target": torch.from_numpy(np.stack([i["lab_target"] for i in items])),
        "lab_weight": torch.from_numpy(np.stack([i["lab_weight"] for i in items])),
        "label": torch.tensor([i["label"] for i in items]),
        "coconut": torch.tensor([i["coconut"] for i in items]),
    }
    return out


class ListSampler(Sampler):
    def __init__(self, dataset: Lists, seed: int, epochs: int | None = None):
        self.widths = dataset.widths()
        self.weights = np.array(dataset.items["weight"], np.float64)
        self.unique = len(set(dataset.items["metric_key"]))
        self.seed = seed
        self.epochs = epochs

    def __iter__(self):
        epoch = 0
        while self.epochs is None or epoch < self.epochs:
            generator = np.random.default_rng((self.seed, epoch))
            drawn = generator.choice(
                len(self.weights), self.unique, p=self.weights / self.weights.sum()
            )
            pending: dict[int, list[tuple[int, int]]] = {}
            for place, index in enumerate(drawn.tolist()):
                width = bucket_width(int(self.widths[index]))
                bucket = pending.setdefault(width, [])
                bucket.append((index, int(splitmix_seed(self.seed, epoch, place))))
                if len(bucket) == lists_per_batch(width):
                    yield bucket
                    pending[width] = []
            epoch += 1


def splitmix_seed(*values: int) -> int:
    return int(np.random.SeedSequence(list(values)).generate_state(1)[0])


def lists_per_batch(width: int) -> int:
    return WIDE_BATCH if width >= WIDE_FROM else NARROW_BATCH


def validation_batches(dataset: Lists) -> list[list[tuple[int, int]]]:
    widths = np.array([bucket_width(int(w)) for w in dataset.widths()])
    batches = []
    for width in np.unique(widths).tolist():
        rows = np.flatnonzero(widths == width)
        size = VALIDATION_SCALE * lists_per_batch(width)
        batches += [
            [(int(i), int(i)) for i in rows[start : start + size]]
            for start in range(0, len(rows), size)
        ]
    return batches


def epoch_items(dataset: Lists) -> int:
    return len(set(dataset.items["metric_key"]))


def steps_per_epoch(dataset: Lists, accumulate: int) -> int:
    return math.ceil(epoch_items(dataset) / NARROW_BATCH / accumulate)
