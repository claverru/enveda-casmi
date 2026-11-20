import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

import scripts.adhoc.mine_coconut_class2 as mine
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.candidates import NamedPool
from enveda_casmi.crossencoder.sets import LOCAL_CONFIG
from enveda_casmi.crossencoder.store import (
    MOLECULES,
    PROBABILITIES,
    STRUCTURES_DIR,
    candidate_file,
    fingerprint_file,
    pack_directory,
)
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.retrieval import (
    PoolIndex,
    Preranker,
    formula_masses,
    raw_priors,
    window,
)

WORLD = 1
CHUNK = 64
ROWS = Path("outputs/experiments/step5/sub21-shipped/work/rows.parquet")
SCORES = Path("outputs/experiments/joint-retrieval/v4blend/work/scores.parquet")
PRERANKER = Path("outputs/bundles/gate-512-b3-gated-full/preranker.json")
GROUPS = ("all novel", "COCONUT", "documented")


class CutsCLI(CLISettings):
    model_config = describe(
        "Check 1 of ranker-board-diagnosis.md for candidate cuts (CPU or GPU): on the "
        "validation set's eligible novel class-2 rows of sub 21 (349; joined on "
        "structure and library), the share of truths listed (by metric key) in the "
        "class-2 list when its fingerprint part is cut by: the Bernoulli score at "
        "250 (the pack's pool lists), the fast base's pre-ranker at 100 and 250, "
        "Bernoulli 250 plus pre-ranker 100, and Bernoulli 250 plus every COCONUT pool "
        "structure and every labelled structure of the mass window (a labelled entry "
        "of the truth's own key lists it only when its own COCONUT prior is set, since the class-2 truth stands in for a pool structure). The spectral and de novo parts are "
        "the pack's class-2 candidates. Prints the shares per row group (all novel, "
        "COCONUT, documented) beside sub 21's scored list and the mean fingerprint "
        "part per cut; writes the JSON"
    )

    validation: Path = Field(description="Validation set directory")
    pack: str = Field(
        default="v4", description="Joint pack with pool lists and candidates"
    )
    preranker: Path = Field(default=PRERANKER, description="Fast base preranker.json")
    rows: Path = Field(default=ROWS, description="Sub 21 rows.parquet")
    scores: Path = Field(default=SCORES, description="Sub 21 scored lists")
    config: Path = Field(default=LOCAL_CONFIG, description="Resolved local config")
    pool: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Structure pool",
    )
    retrieval_dir: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0"),
        description="Retrieval cache",
    )
    structures: Path = Field(default=STRUCTURES_DIR, description="Labelled structures")
    output: Path = Field(description="JSON report")
    device: str = Field(default="cpu", description="Torch device for the scoring")
    threads: int = Field(default=4, description="Torch threads")
    workers: int = Field(default=4, description="Pool decoding processes")
    limit: int | None = Field(default=None, description="First rows only (profiling)")

    def cli_cmd(self) -> None:
        run(self)


def novel_rows(cli: CutsCLI) -> pl.DataFrame:
    rows = pl.read_parquet(cli.rows).filter(
        pl.col("source") == "validation",
        pl.col("eligible"),
        pl.col("class") == "class 2",
        pl.col("novel"),
    )
    molecules = (
        pl.read_parquet(cli.validation / MOLECULES)
        .with_row_index("molecule")
        .select(
            pl.col("molecule").cast(pl.Int32),
            pl.col("structure").cast(pl.Int64),
            "library",
            "molecule_id",
            "metric_key",
            "mass",
        )
    )
    joined = (
        rows.drop("molecule")
        .with_columns(pl.col("structure").cast(pl.Int64))
        .join(molecules, on=["structure", "library"])
    )
    hit = (
        pl.read_parquet(cli.scores)
        .join(
            joined.select("row", "metric_key"),
            left_on=["row", "key"],
            right_on=["row", "metric_key"],
        )
        .select("row")
        .unique()
    )
    return joined.with_columns(sub21=pl.col("row").is_in(hit["row"].implode())).sort(
        "molecule"
    )


def distinct(ids: list[int], keys: dict, depth: int) -> list[str]:
    seen = []
    known = set()
    for item in ids:
        key = keys.get(item)
        if key is None or key in known:
            continue
        known.add(key)
        seen.append(key)
        if len(seen) >= depth:
            break
    return seen


def run(cli: CutsCLI) -> None:
    torch.set_num_threads(cli.threads)
    retrieval.DECODE_WORKERS = cli.workers
    device = torch.device(cli.device)
    local = load_config(cli.config)
    ppm = local.generation.mass_tolerance_ppm
    folder = pack_directory(cli.validation, cli.pack)
    rows = novel_rows(cli)
    if cli.limit is not None:
        rows = rows.head(cli.limit)
    chosen = rows["molecule"].to_numpy()
    masses = rows["mass"].to_numpy().astype(np.float64)
    path = cli.validation / "pool_masses.npy"
    retrieval.pool_masses = lambda directory, device: np.load(path)
    pool = NamedPool(cli.pool, cli.retrieval_dir, local.fingerprint.bits, device)
    holder = mine.structure_holder(local, local.fingerprint.bits)
    holder.fingerprints, holder.formulas, holder.shifts = (
        item.to(device)
        for item in (holder.fingerprints, holder.formulas, holder.shifts)
    )
    saved = np.load(folder / PROBABILITIES, mmap_mode="r")
    index = PoolIndex(pool, ppm, Preranker.load(cli.preranker, device), cli.structures)
    fetched = 375
    ranked = []
    for start in tqdm(range(0, len(chosen), CHUNK), desc="pre-ranker"):
        part = chosen[start : start + CHUNK]
        probabilities = torch.from_numpy(
            np.asarray(saved[part, WORLD]).astype(np.float32)
        ).to(device)
        ranked.extend(
            ids
            for ids, _ in index.lists(
                holder, probabilities, masses[start : start + CHUNK], fetched
            )
        )
    bernoulli = (
        pl.read_parquet(folder / fingerprint_file(WORLD))
        .join(rows.select("molecule_id", "molecule"), on="molecule_id")
        .sort("molecule")["fingerprint_ids"]
        .to_list()
    )
    labelled_masses = formula_masses(holder.formulas).cpu().numpy()
    labelled_order = np.argsort(labelled_masses, kind="stable")
    own_lows, own_highs = window(labelled_masses[labelled_order], masses, ppm)
    pool_lows, pool_highs = window(index.sorted_masses, masses, ppm)
    pool_order = index.order
    windowed = []
    for place in tqdm(range(len(chosen)), desc="window"):
        ids = pool_order[pool_lows[place] : pool_highs[place]]
        coconut = ids[pool.priors(ids)[:, 0] > 0]
        labelled = labelled_order[own_lows[place] : own_highs[place]]
        windowed.append(
            ([int(item) for item in labelled], [-1 - int(item) for item in coconut])
        )
    pooled = np.concatenate(
        [np.array([item for item in ids if item < 0], np.int64) for ids in ranked]
        + [np.array([item for item in ids if item < 0], np.int64) for ids in bernoulli]
        + [np.array(extra, np.int64) for _, extra in windowed]
    )
    pool.remember(
        cli.validation / f"pool-names-{cli.pool.name}-{cli.retrieval_dir.name}.parquet",
        -1 - pooled,
        None,
    )
    table = pl.read_parquet(
        cli.structures / "structures.parquet", columns=["metric_key"]
    )
    labelled_keys = table["metric_key"].to_list()

    def keys_of(ids: list[int]) -> dict:
        return {
            item: labelled_keys[item] if item >= 0 else pool.found[-1 - item][1]
            for item in ids
        }

    candidates = pl.read_parquet(folder / candidate_file(WORLD))
    other = (
        candidates.filter(
            pl.col("truth") & ((pl.col("spectral_rank") >= 0) | pl.col("novo"))
        )
        .select("molecule")
        .unique()
    )
    other_set = set(other["molecule"].to_list())
    truths = rows["metric_key"].to_list()
    coconut_truth = raw_priors(cli.structures, rows["structure"].to_numpy())[:, 0] > 0
    cuts = {
        name: []
        for name in (
            "bernoulli 250",
            "pre-ranker 100",
            "pre-ranker 250",
            "bernoulli 250 + pre-ranker 100",
            "bernoulli 250 + window labelled and COCONUT",
        )
    }
    sizes = {name: [] for name in cuts}
    for place, molecule in enumerate(chosen.tolist()):
        truth = truths[place]
        first = distinct(bernoulli[place], keys_of(bernoulli[place]), 250)
        second = ranked[place]
        second_keys = keys_of(second)
        hundred = distinct(second, second_keys, 100)
        two_fifty = distinct(second, second_keys, 250)
        labelled, coconut = windowed[place]
        extra_keys = keys_of(labelled + coconut)
        extra = {
            extra_keys[item]
            for item in labelled + coconut
            if extra_keys[item] is not None
            and not (
                item >= 0 and extra_keys[item] == truth and not coconut_truth[place]
            )
        }
        lists = {
            "bernoulli 250": set(first),
            "pre-ranker 100": set(hundred),
            "pre-ranker 250": set(two_fifty),
            "bernoulli 250 + pre-ranker 100": set(first) | set(hundred),
            "bernoulli 250 + window labelled and COCONUT": set(first) | extra,
        }
        for name, found in lists.items():
            cuts[name].append(molecule in other_set or truth in found)
            sizes[name].append(len(found))
    frame = rows.select("coconut", "documented", "sub21").with_columns(
        **{name: pl.Series(values) for name, values in cuts.items()}
    )
    masks = {
        "all novel": pl.lit(True),
        "COCONUT": pl.col("coconut"),
        "documented": pl.col("documented"),
    }
    report = {"rows": frame.height}
    for name in ("sub21", "pack list", *cuts):
        report[name] = {}
    ranker = candidates.group_by("molecule").agg(pl.col("truth").any())
    listed = set(ranker.filter("truth")["molecule"].to_list())
    frame = frame.with_columns(
        **{"pack list": pl.Series([molecule in listed for molecule in chosen.tolist()])}
    )
    for group, mask in masks.items():
        part = frame.filter(mask)
        for name in ("sub21", "pack list", *cuts):
            report[name][group] = float(part[name].mean())
    for name in cuts:
        report[name]["fingerprint part"] = float(np.mean(sizes[name]))
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    cli.output.write_text(text)


if __name__ == "__main__":
    CliApp.run(CutsCLI)
