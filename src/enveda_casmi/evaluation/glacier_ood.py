import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.crossencoder.peaks import strongest
from enveda_casmi.crossencoder.store import (
    CONDITIONS,
    ENERGIES,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MATCH_HEIGHT,
    MATCH_MZ,
    PREDICTED_EACH,
)
from enveda_casmi.glacier.model import MAX_PEAKS
from enveda_casmi.glacier.training import predict_conditioned
from enveda_casmi.inference.forward_rerank import match_statistics, merged
from enveda_casmi.training.splits import LABELLED_SOURCE, TRAINING_ROLE

PACK = "roles"
WORLD = 2
LIST_SIZE = 25
SEED = 20261101
E180_MOLECULES = 600
E180_CLASS = "class 2"
KEY_BLOCK = 14
ENTROPY, EXPLAINED = 0, 3
CANDIDATES = "packs/{pack}/candidates-class{world}.parquet"
PREPARED = Path("data/prepared")
E180 = Path("outputs/experiments/one-model-ranker/external/e180-replay-roles")
V14_HELD_OUT = Path(
    "outputs/experiments/forward-models/glacier-finetune-all-adducts-tail/held_out.parquet"
)
PROTONATED = "[M+H]+"
DEPROTONATED = "[M-H]-"
WEIGHTS = {"reframe_timstof": 0.45, "ext_np": 0.35, "e180_timstof": 0.20}
GROUPS = {
    "mh": lambda adduct: adduct == PROTONATED,
    "negative": lambda adduct: adduct.endswith("-"),
    "other_pos": lambda adduct: adduct.endswith("+") and adduct != PROTONATED,
}


class Entry(NamedTuple):
    metric_key: str
    strict: bool
    queries: list
    texts: list


def seen_keys(roles: pl.DataFrame, held_out: Path) -> pl.Series:
    held = pl.read_parquet(held_out, columns=["metric_key"]).unique()
    labelled = roles.select("metric_key", "raw_keys", "source", "role").filter(
        pl.col("source") == LABELLED_SOURCE
    )
    trained = pl.concat(
        [
            labelled.join(held, on="metric_key", how="anti"),
            labelled.filter(pl.col("role") == TRAINING_ROLE),
        ]
    )
    return (
        pl.concat(
            [
                trained["metric_key"].str.slice(0, KEY_BLOCK),
                trained["raw_keys"]
                .explode()
                .str.slice(0, KEY_BLOCK)
                .alias("metric_key"),
            ]
        )
        .drop_nulls()
        .unique()
    )


def load_entries(root: Path, mask: pl.Expr, pack: str, seen: pl.Series) -> list[Entry]:
    molecules = (
        pl.read_parquet(root / "molecules.parquet")
        .with_row_index("molecule")
        .with_columns(pl.col("molecule").cast(pl.Int32))
        .filter(mask, ~pl.col("massspecgym_train").cast(pl.Boolean))
        .with_columns(
            strict=~pl.col("metric_key").str.slice(0, KEY_BLOCK).is_in(seen.implode())
        )
    )
    structures = pl.read_parquet(
        root / "structures.parquet", columns=["sid", "smiles", "formula"]
    ).with_columns(pl.col("sid").cast(pl.Int64))
    candidates = (
        pl.read_parquet(
            root / CANDIDATES.format(pack=pack, world=WORLD),
            columns=["molecule", "sid", "truth", "bernoulli"],
        )
        .filter(pl.col("molecule").is_in(molecules["molecule"].implode()))
        .with_columns(pl.col("sid").cast(pl.Int64))
        .unique(["molecule", "sid"])
        .join(structures.select("sid", "formula"), on="sid")
    )
    truths = (
        candidates.filter("truth")
        .select("molecule", truth_formula="formula")
        .unique("molecule")
    )
    lists = dict(
        candidates.join(truths, on="molecule")
        .filter(pl.col("formula") == pl.col("truth_formula"))
        .sort(
            "molecule",
            "truth",
            "bernoulli",
            "sid",
            descending=[False, True, True, False],
        )
        .group_by("molecule", maintain_order=True)
        .head(LIST_SIZE)
        .group_by("molecule", maintain_order=True)
        .agg("sid")
        .filter(pl.col("sid").list.len() > 1)
        .iter_rows()
    )
    sids = {sid for items in lists.values() for sid in items}
    smiles = dict(
        structures.filter(pl.col("sid").is_in(list(sids)))
        .select("sid", "smiles")
        .iter_rows()
    )
    slots = np.load(root / "condition_slots.npy", mmap_mode="r")
    match_mz = np.load(root / MATCH_MZ, mmap_mode="r")
    match_height = np.load(root / MATCH_HEIGHT, mmap_mode="r")
    entries = []
    for molecule, metric_key, unseen in molecules.select(
        "molecule", "metric_key", "strict"
    ).iter_rows():
        if molecule not in lists:
            continue
        queries = []
        for place in range(CONDITIONS):
            adduct, instrument = (int(item) for item in slots[molecule, place])
            if adduct < 0:
                continue
            kept = match_height[molecule, place] > 0
            if not kept.any():
                continue
            queries.append(
                (
                    GLACIER_ADDUCTS[adduct],
                    INSTRUMENTS[instrument],
                    np.asarray(match_mz[molecule, place][kept], np.float64),
                    np.asarray(match_height[molecule, place][kept], np.float64),
                )
            )
        if queries:
            entries.append(
                Entry(
                    metric_key,
                    unseen,
                    queries,
                    [smiles[sid] for sid in lists[molecule]],
                )
            )
    return entries


def stratified(entries: list[Entry], count: int, seed: int) -> list[Entry]:
    adducts = [{query[0] for query in entry.queries} for entry in entries]
    first = [place for place, found in enumerate(adducts) if PROTONATED in found]
    second = [
        place
        for place, found in enumerate(adducts)
        if PROTONATED not in found and DEPROTONATED in found
    ]
    rng = np.random.default_rng(seed)
    take_second = min(len(second), max(count // 2, count - len(first)))
    take_first = min(len(first), count - take_second)
    chosen = np.concatenate(
        [
            rng.choice(first, take_first, replace=False),
            rng.choice(second, take_second, replace=False),
        ]
    ).astype(np.int64)
    return [entries[place] for place in sorted(chosen.tolist())]


def reciprocal_rank(scores: np.ndarray) -> float:
    return 1.0 / (1 + int((scores[1:] >= scores[0]).sum()))


class GlacierOODEvaluator:
    def __init__(
        self,
        roles: pl.DataFrame,
        pack: str = PACK,
        prepared_root: Path = PREPARED,
        e180_root: Path = E180,
        v14_held_out: Path = V14_HELD_OUT,
        e180_molecules: int = E180_MOLECULES,
        seed: int = SEED,
        batch: int = 256,
        workers: int = 8,
        peaks: int = PREDICTED_EACH,
        energies: tuple[float, ...] = ENERGIES,
        power: float = 1.0,
    ):
        if not 1 <= peaks <= MAX_PEAKS or not energies or power <= 0:
            raise ValueError(f"bad read budget {peaks}, {energies}, {power}")
        self.peaks = peaks
        self.energies = energies
        self.power = power
        self.pack = pack
        self.prepared_root = prepared_root
        self.batch = batch
        self.workers = workers
        self.seen = seen_keys(roles, v14_held_out)
        ext = prepared_root / "bench-ext"
        library = pl.col("library")
        everything = pl.lit(True)
        self.suites = {
            "reframe_timstof": load_entries(
                ext, library == "reframe-timstof", pack, self.seen
            ),
            "ext_np": load_entries(
                prepared_root / "bench-multims2", everything, pack, self.seen
            )
            + load_entries(
                ext, library.is_in(["massbank-2026-np", "casmi2022"]), pack, self.seen
            ),
            "e180_timstof": stratified(
                load_entries(e180_root, pl.col("class") == E180_CLASS, pack, self.seen),
                e180_molecules,
                seed,
            ),
        }
        empty = [name for name, items in self.suites.items() if not items]
        if empty:
            raise ValueError(f"no molecules in {empty}")
        self.ead = None

    def predicted(self, model, entries: list[Entry], device: torch.device) -> dict:
        pairs = sorted(
            {
                (text, adduct, instrument)
                for entry in entries
                for adduct, instrument, _, _ in entry.queries
                for text in entry.texts
            }
        )
        modes = {module: module.training for module in model.modules()}
        state = torch.get_rng_state()
        model.eval()
        try:
            with torch.no_grad():
                mzs, heights = predict_conditioned(
                    model,
                    [text for text, _, _ in pairs for _ in self.energies],
                    [energy for _ in pairs for energy in self.energies],
                    [adduct for _, adduct, _ in pairs for _ in self.energies],
                    [instrument for _, _, instrument in pairs for _ in self.energies],
                    self.batch,
                    device,
                    progress=lambda loader: tqdm(
                        loader, desc="glacier ood", leave=False
                    ),
                    workers=self.workers,
                )
        finally:
            for module, mode in modes.items():
                module.training = mode
            torch.set_rng_state(state)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        peaks, tops = strongest(mzs, heights, self.peaks)
        width = len(self.energies) * self.peaks
        peaks = peaks.reshape(len(pairs), width).astype(np.float32)
        tops = (tops**self.power).reshape(len(pairs), width).astype(np.float16)
        return {pair: (peaks[index], tops[index]) for index, pair in enumerate(pairs)}

    def molecule_read(self, entry: Entry, spectra: dict) -> list[tuple]:
        found = []
        for adduct, instrument, query_mz, query_height in entry.queries:
            scores = np.zeros(len(entry.texts))
            coverage = 0.0
            for position, text in enumerate(entry.texts):
                mzs, heights = merged(
                    *(
                        values.astype(np.float64)
                        for values in spectra[(text, adduct, instrument)]
                    )
                )
                statistics = match_statistics(query_mz, query_height, mzs, heights)
                scores[position] = statistics[ENTROPY]
                if position == 0:
                    coverage = statistics[EXPLAINED]
            found.append((adduct, scores, coverage))
        return found

    def suite_reads(self, suites: dict, model, device: torch.device) -> dict:
        entries = [entry for items in suites.values() for entry in items]
        spectra = self.predicted(model, entries, device)
        return {
            name: [
                (entry.strict, self.molecule_read(entry, spectra)) for entry in items
            ]
            for name, items in suites.items()
        }

    def evaluate(self, model, device: torch.device) -> dict:
        started = time.perf_counter()
        reads = self.suite_reads(self.suites, model, device)
        out = {}
        for prefix, strict in (("ood", False), ("ood/strict", True)):
            found = metrics(reads, strict)
            found["ood/glacier_score"] = float(
                sum(
                    weight * found[f"ood/{name}_mrr"]
                    for name, weight in WEIGHTS.items()
                )
            )
            out |= {
                key.replace("ood/", f"{prefix}/", 1): value
                for key, value in found.items()
            }
        out["ood/seconds"] = round(time.perf_counter() - started, 2)
        return out

    def evaluate_ead(self, model, device: torch.device) -> dict:
        started = time.perf_counter()
        if self.ead is None:
            self.ead = {
                "ead": load_entries(
                    self.prepared_root / "bench-ead",
                    pl.lit(True),
                    self.pack,
                    self.seen,
                )
            }
        reads = self.suite_reads(self.ead, model, device)
        out = {}
        for prefix, strict in (("ead", False), ("ead/strict", True)):
            out |= {
                key.replace("ood/", f"{prefix}/", 1): value
                for key, value in metrics(reads, strict).items()
            }
        out["ead/seconds"] = round(time.perf_counter() - started, 2)
        return out


def metrics(reads: dict, strict: bool) -> dict:
    out = {}
    groups = {name: [] for name in GROUPS}
    coverage = []
    for name, items in reads.items():
        ranks, covered, sizes = [], [], []
        for unseen, conditions in items:
            if strict and not unseen:
                continue
            ranks.append(reciprocal_rank(sum(scores for _, scores, _ in conditions)))
            sizes.append(len(conditions[0][1]))
            covered.append(float(np.mean([share for _, _, share in conditions])))
            for group, member in GROUPS.items():
                chosen = [scores for adduct, scores, _ in conditions if member(adduct)]
                if chosen:
                    groups[group].append(reciprocal_rank(sum(chosen)))
        coverage.extend(covered)
        out[f"ood/{name}_mrr"] = float(np.mean(ranks)) if ranks else float("nan")
        out[f"ood/{name}_coverage"] = (
            float(np.mean(covered)) if covered else float("nan")
        )
        out[f"ood/{name}_n"] = len(ranks)
        out[f"ood/{name}_list"] = float(np.mean(sizes)) if sizes else float("nan")
    for group, ranks in groups.items():
        out[f"ood/{group}_mrr"] = float(np.mean(ranks)) if ranks else float("nan")
        out[f"ood/{group}_n"] = len(ranks)
    out["ood/coverage"] = float(np.mean(coverage)) if coverage else float("nan")
    return out
