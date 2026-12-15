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
from rdkit.Chem.MolStandardize import rdMolStandardize
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ELEMENTS,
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
    FRAGMENTS,
    GRAPH_SCALARS,
    PEAKS,
    PHYSICS,
    Cleavage,
    cleavage_of,
    cut_endpoints,
    fragment_hits,
    fragment_scalars,
    list_physics,
    match,
    precursor_survival,
    query_peaks,
    smiles_graph,
)

RDLogger.DisableLog("rdApp.*")

RUNS = Path("outputs/experiments/one-model-ranker")
FOLD_ROOTS = (
    RUNS / "fold0-definitive-v2/holdout",
    RUNS / "fold1-definitive/holdout",
    RUNS / "fold2-definitive/holdout",
    RUNS / "fold3-definitive/holdout",
    RUNS / "fold4-definitive/holdout",
)
S98_OOF = Path("outputs/experiments/cleavage-ranker/s98-oof")
INNER_FOLDS = 5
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
KEY_LENGTH = 14
E180 = "enveda-180"
E180_WEIGHT = 0.4
COCONUT_WEIGHT = 2.0
RIVALS = 107
LIST_SIZE = 25
DECOYS = LIST_SIZE - 1
MIN_DECOYS = 5
TOP_RIVALS = 25
HARD_BUCKET = 12
DOCUMENTED_BUCKET = 4
BROADER_BUCKET = 4
DERIVATIVE_BUCKET = 4
TOPUPS = 16
DERIVATIVE_SEEDS = 2
DERIVATIVE_PER_SEED = 2
DERIVATIVE_TRIES = 12
NO_RANK = 10_000
SIMILARITY_ITEMS = 2_000
SINGLE_SHARE = 0.55
MAX_SPECTRA = 8
ENERGY_DROPOUT = 0.3
JITTER = 0.1
SHORT_SHARE = 0.15
SHORT_RANGE = (6, 24)
VALIDATION_PER_KIND = 1024
MODES = ("real", "swapped", "blind")
CACHE_ENTRIES = 2_000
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
BLOCKED = "blocked.parquet"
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


def s98_lists(fold: int) -> pl.LazyFrame:
    scores = pl.concat(
        [
            pl.scan_parquet(S98_OOF / f"f{fold}-i{inner}.parquet")
            for inner in range(INNER_FOLDS)
        ]
    ).with_columns(
        s98_rank=pl.col("score")
        .rank("ordinal", descending=True)
        .over("molecule")
        .cast(pl.Int32)
    )
    return scores.rename({"score": "s98_score"})


def fold_lists(
    root: Path, fold: int, excluded: set[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    structures = pl.scan_parquet(root / "structures.parquet").select(
        "sid",
        key=short_keys(pl.col("key")),
        smiles="smiles",
        formula="formula",
        documented=(pl.col("coconut") > 0) | (pl.col("labelled") > 0),
    )
    scores = s98_lists(fold).collect()
    novo = pl.concat(
        [
            pl.read_parquet(
                root / PACK / f"candidates-class{world + 1}.parquet",
                columns=["molecule", "sid", "novo"],
            ).with_columns(world=pl.lit(world, pl.Int8))
            for world in range(3)
        ]
    )
    frame = scores.join(novo, on=["molecule", "world", "sid"], how="left")
    assert frame.height == scores.height, "candidate join fanned out"
    assert frame["novo"].null_count() == 0, "scored rows missing from the pack"
    frame = frame.lazy().join(structures, on="sid")
    truths = (
        frame.filter(pl.col("truth"))
        .sort("s98_rank")
        .unique("molecule", keep="first")
        .select(
            "molecule",
            truth_key="key",
            truth_smiles="smiles",
            truth_formula="formula",
            truth_rank="s98_rank",
            truth_score="s98_score",
        )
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
        .sort(["molecule", "s98_rank"])
        .unique(["molecule", "key"], keep="first", maintain_order=True)
        .with_columns(rank=pl.int_range(pl.len()).over("molecule"))
        .filter(pl.col("rank") < RIVALS)
        .select(
            "molecule", "rank", "key", "smiles", "documented", "s98_rank", "s98_score"
        )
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
    fold: int,
    source: int,
    output: Path,
    excluded: set[str],
    table: StructureTable,
) -> pl.DataFrame:
    truths, rivals = fold_lists(root, fold, excluded)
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
        "key", "smiles", "documented", "s98_rank", "s98_score"
    )
    lists: dict[int, tuple[list[int], list[int], list[float]]] = {}
    for molecule, keys, smiles, documented, ranks, scores in grouped.iter_rows():
        lists[molecule] = (
            [
                table.add(key, item, flag)
                for key, item, flag in zip(keys, smiles, documented, strict=True)
            ],
            ranks,
            scores,
        )
    truth_ids = [
        table.add(key, item, False)
        for key, item in zip(items["truth_key"], items["truth_smiles"], strict=True)
    ]
    atoms, heavy, hydrogens = truth_atoms([table.smiles[i] for i in truth_ids])
    found = [lists.get(m, ([], [], [])) for m in items["molecule"].to_list()]
    return items.with_columns(
        truth=pl.Series(truth_ids, dtype=pl.Int32),
        rivals=pl.Series([f[0] for f in found], dtype=pl.List(pl.Int32)),
        rival_ranks=pl.Series([f[1] for f in found], dtype=pl.List(pl.Int32)),
        rival_scores=pl.Series([f[2] for f in found], dtype=pl.List(pl.Float32)),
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
        len(rivals) < DECOYS
        or int(documented[np.array(rivals, np.int64)].sum()) < DOCUMENTED_BUCKET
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


def rival_similarity(directory: Path) -> dict:
    items = pl.read_parquet(directory / ITEMS, columns=["split", "truth", "rivals"])
    items = items.filter(pl.col("split") == "train").sample(
        min(SIMILARITY_ITEMS, items.height), seed=0
    )
    smiles = TextColumn(
        pl.read_parquet(directory / STRUCTURES, columns=["smiles"])["smiles"]
    )

    def fingerprint(ident: int):
        molecule = Chem.MolFromSmiles(smiles[ident])
        return None if molecule is None else FINGERPRINT.GetFingerprint(molecule)

    highest, average = [], []
    for truth, rivals in items.select("truth", "rivals").iter_rows():
        reference = fingerprint(truth)
        others = [fingerprint(r) for r in rivals[:DECOYS]]
        others = [o for o in others if o is not None]
        if reference is None or not others:
            continue
        values = DataStructs.BulkTanimotoSimilarity(reference, others)
        highest.append(max(values))
        average.append(float(np.mean(values)))
    return {
        "items": len(highest),
        "rivals": DECOYS,
        "median_max_tanimoto": float(np.median(highest)),
        "median_mean_tanimoto": float(np.median(average)),
    }


def prepare(output: Path, device: torch.device, val_fold: int = 0) -> None:
    from enveda_casmi.data.isomer_pretraining import formula_index

    if not 0 <= val_fold < len(FOLD_ROOTS):
        raise ValueError(
            f"val_fold must be in 0..{len(FOLD_ROOTS) - 1}, got {val_fold}"
        )
    train_folds = tuple(fold for fold in range(len(FOLD_ROOTS)) if fold != val_fold)
    train_roots = tuple(FOLD_ROOTS[fold] for fold in train_folds)
    validation_root = FOLD_ROOTS[val_fold]
    output.mkdir(parents=True, exist_ok=False)
    bench = bench_keys()
    held_fold = fold_keys(validation_root)
    excluded = bench | held_fold
    table = StructureTable({}, [], [])
    parts = [
        fold_items(root, fold, source, output, excluded, table)
        for source, (fold, root) in enumerate(
            tqdm(list(zip(train_folds, train_roots, strict=True)), desc="folds")
        )
    ]
    validation = validation_pick(
        fold_items(validation_root, val_fold, len(train_roots), output, bench, table),
        bench,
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
        f"fold{val_fold}": held_fold,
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
    for root in train_roots:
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
    pl.DataFrame({"key": sorted(excluded)}).write_parquet(output / BLOCKED)
    checked = items.filter(pl.col("split") == "validation")
    wrong = checked.select(
        pl.col("rival_ranks").list.slice(0, DECOYS).list.min() < pl.col("truth_rank")
    ).to_series()
    (output / MANIFEST).write_text(
        json.dumps(
            {
                "val_fold": val_fold,
                "train_folds": list(train_folds),
                "train_items": int((items["split"] == "train").sum()),
                "train_keys": len(train_keys),
                "validation_items": int((items["split"] == "validation").sum()),
                "structures": len(table.smiles),
                "overlap_before_exclusion": overlap_report(raw, bench_sets),
                "overlap": overlap_report(train_keys, bench_sets),
                "roots": [str(root) for root in (*train_roots, validation_root)],
                "s98_oof": str(S98_OOF),
                "validation_s98_wrong": float(wrong.mean()),
                "rival_similarity": rival_similarity(output),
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


def molecule_spectra(
    test: Path, molecules: list[str] | None = None
) -> dict[str, dict[str, np.ndarray]]:
    frame = pl.scan_parquet(test)
    if molecules is not None:
        frame = frame.filter(pl.col("molecule_id").cast(pl.String).is_in(molecules))
    frame = spectrum_features(
        frame.collect().with_columns(pl.col("molecule_id").cast(pl.String))
    )
    mzs, intensities, counts = clean_peaks(frame, SPECTRA)
    arrays = {
        "mzs": mzs,
        "intensities": intensities,
        "precursors": np.nan_to_num(
            frame["precursor_mz"].to_numpy().astype(np.float32)
        ),
        "adducts": frame["adduct_id"].to_numpy().astype(np.int8),
        "energies": frame["energy"].to_numpy().astype(np.float32),
        "spans": frame["energy_span"].to_numpy().astype(np.float32),
    }
    found = {}
    ids = frame["molecule_id"].to_list()
    rows: dict[str, list[int]] = {}
    for row, molecule in enumerate(ids):
        if counts[row] > 0:
            rows.setdefault(molecule, []).append(row)
    for molecule, picked in rows.items():
        picked = np.array(picked[:MAX_SPECTRA])
        part = {name: values[picked] for name, values in arrays.items()}
        width = max(1, int((part["mzs"] > 0).sum(axis=1).max()))
        part["mzs"] = part["mzs"][:, :width]
        part["intensities"] = part["intensities"][:, :width]
        found[molecule] = part
    return found


def heavy_signature(graph) -> tuple:
    return (
        *np.bincount(graph.atoms, minlength=len(ELEMENTS)).tolist(),
        int(graph.hydrogens.sum()),
    )


def _fast_tautomers() -> rdMolStandardize.TautomerEnumerator:
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(32)
    te.SetMaxTransforms(64)
    return te


FAST_TAUTOMERS = _fast_tautomers()
TAUTOMER_COMPLETED = rdMolStandardize.TautomerEnumeratorStatus.Completed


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
        if product is not None:
            raw_key = molecule_key(product)
            if raw_key is not None and raw_key not in blocked and raw_key not in seen:
                try:
                    Chem.RemoveStereochemistry(product)
                    enum = FAST_TAUTOMERS.Enumerate(product)
                    if enum.status != TAUTOMER_COMPLETED:
                        product = None
                    else:
                        best_mol = max(
                            enum.tautomers, key=FAST_TAUTOMERS.ScoreTautomer
                        )
                        product = best_mol
                except (ValueError, RuntimeError, TypeError):
                    product = None
                if product is not None:
                    key = molecule_key(product)
                    if key is not None and key not in blocked and key not in seen:
                        text = Chem.MolToSmiles(product)
                        graph = smiles_graph(text)
                        if graph is not None and heavy_signature(graph) == signature:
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
        mode: str = "real",
    ):
        assert mode in MODES, mode
        self.directory = directory
        frame = pl.read_parquet(directory / ITEMS).filter(pl.col("split") == split)
        self.items = frame.select(
            "source",
            "metric_key",
            "coconut",
            "weight",
            "truth",
            "truth_rank",
            "atoms",
            "spectra_start",
            "spectra_count",
        ).to_dict(as_series=False)
        self.rival_offsets, self.rival_values = flat_lists(frame["rivals"].to_list())
        _, self.rival_ranks = flat_lists(frame["rival_ranks"].to_list())
        self.topup_offsets, self.topup_values = flat_lists(frame["topups"].to_list())
        self.smiles = structures.smiles
        self.keys = structures.keys
        self.documented = structures.documented
        self.training = split == "train"
        self.derivative_decoys = derivative_decoys and self.training
        self.mode = mode
        self.blocked: set[str] = (
            set(pl.read_parquet(directory / BLOCKED)["key"].to_list())
            if self.derivative_decoys
            else set()
        )
        self.spectra: dict[int, dict[str, np.ndarray]] = {}
        self.cache: OrderedDict = OrderedDict()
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

    def rivals(self, index: int) -> np.ndarray:
        return self.rival_values[
            self.rival_offsets[index] : self.rival_offsets[index + 1]
        ]

    def ranks(self, index: int) -> dict[int, int]:
        span = slice(self.rival_offsets[index], self.rival_offsets[index + 1])
        found = dict(
            zip(
                self.rival_values[span].tolist(),
                self.rival_ranks[span].tolist(),
                strict=True,
            )
        )
        found[self.items["truth"][index]] = self.items["truth_rank"][index]
        return found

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

        def take(pool, count: int, limit: int = target) -> int:
            added = 0
            for ident in pool:
                if len(chosen) >= limit or added >= count:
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
            if len(derived) + len(seeds) > target:
                derived, seeds = [], []
        room = target - len(derived)
        hard = take(seeds, len(seeds), room)
        take(generator.permutation(rivals[:TOP_RIVALS]), HARD_BUCKET - hard, room)
        documented = rivals[self.documented[rivals]]
        take(
            [*generator.permutation(documented), *generator.permutation(topups)],
            DOCUMENTED_BUCKET,
            room,
        )
        take(generator.permutation(rivals[TOP_RIVALS:]), BROADER_BUCKET, room)
        for pool in (generator.permutation(rivals), topups):
            take(pool, room, room)
        chosen.extend(derived)
        for pool in (rivals, topups):
            take(pool, target)
        return chosen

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
                DERIVATIVE_PER_SEED,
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
        known = self.ranks(index)
        s98_ranks = np.array(
            [
                known.get(c, NO_RANK) if isinstance(c, int) else NO_RANK
                for c in candidates
            ],
            np.int32,
        )
        source = (index + 1) % len(self) if self.mode == "swapped" else index
        spectra = self.spectra_of(source, generator)
        if self.mode == "blind":
            empty = np.zeros((len(spectra["precursors"]), 1), np.float32)
            spectra = spectra | {"mzs": empty, "intensities": empty}
        cleavages = [self.cleavage(c) for c in candidates]
        return assemble(
            cleavages, spectra, label, bool(self.items["coconut"][index]), s98_ranks
        )


def candidate_fragments(cleavage: Cleavage, peaks) -> dict[str, np.ndarray]:
    hits, observed = fragment_hits(cleavage, peaks)
    listed = min(len(hits), FRAGMENTS)
    chosen = np.arange(listed)
    return {
        "members": cleavage.members[:listed],
        "ends": cleavage.frag_ends_128
        if cleavage.frag_ends_128 is not None
        else cut_endpoints(cleavage, chosen),
        "scalars": cleavage.frag_scalars_128
        if cleavage.frag_scalars_128 is not None
        else fragment_scalars(cleavage, chosen),
        "hit": hits[:listed],
        "observed": observed[:listed],
    }


def assemble(
    cleavages: list[Cleavage],
    spectra: dict,
    label: int,
    coconut: bool,
    s98_ranks: np.ndarray,
) -> dict:
    survival = precursor_survival(
        spectra["mzs"], spectra["intensities"], spectra["precursors"]
    )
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
    frag_members = np.zeros((count, FRAGMENTS, size), bool)
    frag_ends = np.full((count, FRAGMENTS, 2, 2), -1, np.int16)
    frag_scalars = np.zeros((count, FRAGMENTS, GRAPH_SCALARS), np.float32)
    frag_valid = np.zeros((count, FRAGMENTS), bool)
    frag_hit = np.zeros((count, FRAGMENTS), bool)
    frag_obs = np.zeros((count, FRAGMENTS), np.float32)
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
        fragments = candidate_fragments(cleavage, peaks)
        listed = len(fragments["hit"])
        frag_members[slot, :listed] = fragments["members"]
        frag_ends[slot, :listed] = fragments["ends"]
        frag_scalars[slot, :listed] = fragments["scalars"]
        frag_valid[slot, :listed] = True
        frag_hit[slot, :listed] = fragments["hit"]
        frag_obs[slot, :listed] = fragments["observed"]
    padded = np.zeros((count, PEAKS, PHYSICS), np.float32)
    padded[:, :found] = physics
    peak_spectrum = np.zeros(PEAKS, np.int64)
    peak_position = np.zeros(PEAKS, np.int64)
    peak_score = np.zeros(PEAKS, np.float32)
    peak_spectrum[:found] = peaks.spectra
    peak_position[:found] = peaks.positions
    peak_score[:found] = peaks.scores
    return {
        "spectra": spectra,
        "survival": survival,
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
        "frag_members": frag_members,
        "frag_ends": frag_ends,
        "frag_scalars": frag_scalars,
        "frag_valid": frag_valid,
        "frag_hit": frag_hit,
        "frag_obs": frag_obs,
        "s98_rank": s98_ranks,
        "label": label,
        "coconut": coconut,
    }


CANDIDATE_FIELDS = {
    "members": (bool, False),
    "ends": (np.int16, -1),
    "physics": (np.float32, 0),
    "scalars": (np.float32, 0),
    "explained": (bool, False),
    "frag_ends": (np.int16, -1),
    "frag_scalars": (np.float32, 0),
    "frag_valid": (bool, False),
    "frag_hit": (bool, False),
    "frag_obs": (np.float32, 0),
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
        "survival": torch.from_numpy(np.stack([item["survival"] for item in items])),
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
    s98_rank = np.full(shape, NO_RANK, np.int32)
    atoms = np.zeros((*shape, size), np.int64)
    hydrogens = np.zeros((*shape, size), np.int64)
    atom_mask = np.zeros((*shape, size), bool)
    bonds = np.zeros((*shape, size, size), np.int8)
    frag_members = np.zeros((*shape, FRAGMENTS, size), bool)
    fields = {
        name: np.full((*shape, *items[0][name].shape[1:]), fill, dtype)
        for name, (dtype, fill) in CANDIDATE_FIELDS.items()
    }
    fields["members"] = np.zeros((*shape, PEAKS, size), bool)
    for slot, item in enumerate(items):
        count, atoms_here = item["atoms"].shape
        candidate_valid[slot, :count] = True
        s98_rank[slot, :count] = item["s98_rank"]
        atoms[slot, :count, :atoms_here] = item["atoms"]
        hydrogens[slot, :count, :atoms_here] = item["hydrogens"]
        atom_mask[slot, :count, :atoms_here] = True
        bonds[slot, :count, :atoms_here, :atoms_here] = item["bonds"]
        frag_members[slot, :count, :, :atoms_here] = item["frag_members"]
        fields["members"][slot, :count, :, :atoms_here] = item["members"]
        for name in CANDIDATE_FIELDS:
            if name != "members":
                fields[name][slot, :count] = item[name]
    out |= {name: torch.from_numpy(value) for name, value in fields.items()}
    out |= {
        "candidate_valid": torch.from_numpy(candidate_valid),
        "s98_rank": torch.from_numpy(s98_rank),
        "atoms": torch.from_numpy(atoms),
        "hydrogens": torch.from_numpy(hydrogens),
        "atom_mask": torch.from_numpy(atom_mask),
        "bonds": torch.from_numpy(bonds),
        "frag_members": torch.from_numpy(frag_members),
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
