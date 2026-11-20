import json
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.inference.challenge import RankOneJudge, challenged, pairs
from enveda_casmi.inference.formula_pool import FormulaPool
from enveda_casmi.inference.forward_rerank import (
    EMPTY,
    MIST_NAMES,
    STATISTICS,
    DatabaseMembers,
    ForwardReranker,
)
from enveda_casmi.inference.ranking import FEATURES

TABLES = Path(
    "outputs/experiments/modular-pipeline/joint-novo/tables-64/tables.parquet"
)
SCORES = Path("outputs/experiments/class2-coconut/scores.parquet")
GUESSES = 25


class CheckCLI(CLISettings):
    model_config = describe(
        "Check the rank-1 challenge judge inside a GLACIER bundle against the offline "
        "probe: on validation class-2 union lists, runs the bundle's "
        "ForwardReranker.reordered with the real formula pool, database members, "
        "candidate tables and scorer scores, with GLACIER statistics and MIST cosines "
        "looked up from the saved union table, and compares the top 25 and the swaps "
        "with the probe's union order plus judge; reports the time and memory of the "
        "judge step. Run with the bundle's code first on PYTHONPATH"
    )

    glacier: Path = Field(
        default=Path("outputs/kaggle/glacier-rerank-v11/dataset"),
        description="GLACIER bundle folder",
    )
    candidates: Path = Field(
        default=Path(
            "outputs/experiments/rank1-challenge/submission-17/check-candidates.parquet"
        ),
        description="check-candidates.parquet of probe_rank1_challenge.py --dump",
    )
    bundle: Path = Field(default=Path("outputs/bundles/gate-512-b3-gated-full"))
    pool: Path = Field(default=Path("data/prepared/pretraining-v1.1-da70167cce11"))
    retrieval: Path = Field(default=Path("data/prepared/retrieval-v1-62af54aa18f0"))
    rows: int = Field(default=30, description="Lists to check, half of them swapped")
    output: Path = Field(
        default=Path(
            "outputs/experiments/rank1-challenge/submission-17/bundle-check.json"
        ),
        description="Report to write",
    )

    def cli_cmd(self) -> None:
        main(self)


class LookupMist:
    def __init__(self, values: dict):
        self.values = values

    def features(self, probabilities, spectra, texts, workers):
        return [
            np.array(
                [self.values.get((int(marker[0]), text), (0.0, 0.0)) for text in group]
            )
            for marker, group in zip(probabilities, texts, strict=True)
        ]


def expected(frame: pl.DataFrame, judge: RankOneJudge) -> pl.DataFrame:
    found = pairs(frame, judge.groups, judge.depth)
    chosen = judge.choices(
        found,
        judge.probabilities(found.select(judge.names).to_numpy().astype(np.float64)),
    )
    return frame.select("row").unique().join(chosen, on="row", how="left")


def main(cli: CheckCLI) -> None:
    frame = pl.read_parquet(cli.candidates)
    judge = RankOneJudge.load(cli.glacier / "judge.json")
    settings = json.loads((cli.glacier / "rerank.json").read_text())
    value = sum(
        (w * pl.col(name) for name, w in settings["union_weights"].items()), pl.lit(0.0)
    )
    value_gap = frame.select((pl.col("value") - value).abs().max()).item()
    choices = expected(frame, judge).sort("row")
    swapped = choices.filter(pl.col("chosen").is_not_null())["row"].to_list()
    plain = choices.filter(pl.col("chosen").is_null())["row"].to_list()
    half = cli.rows // 2
    rows = sorted(swapped[:half] + plain[: cli.rows - min(half, len(swapped))])
    frame = frame.filter(pl.col("row").is_in(rows))
    tables = (
        pl.read_parquet(TABLES, columns=["row", "key", *FEATURES])
        .with_columns(pl.col("row").cast(pl.Int64))
        .filter(pl.col("row").is_in(rows))
        .join(
            pl.read_parquet(SCORES, columns=["row", "key", "new"]),
            on=["row", "key"],
            how="left",
        )
        .sort("row", maintain_order=True)
    )
    texts = {
        (row, key): text
        for row, key, text in frame.select("row", "key", "smiles").iter_rows()
    }
    statistics = {
        (row, text): values
        for row, text, *values in frame.select("row", "smiles", *STATISTICS).iter_rows()
    }
    mist = {
        (row, text): values
        for row, text, *values in frame.select("row", "smiles", *MIST_NAMES).iter_rows()
    }
    inputs = []
    for row in rows:
        part = tables.filter(pl.col("row") == row)
        keys = part["key"].to_list()
        inputs.append(
            (
                row,
                part["new"].fill_null(part["new"].min()).to_numpy(),
                (keys, part.select(FEATURES).to_numpy().astype(np.float64)),
                [texts.get((row, key), key) for key in keys],
            )
        )
    config = load_config(cli.bundle / "config.yaml")
    started = time.perf_counter()
    reranker = ForwardReranker(
        None,
        LookupMist(mist),
        FormulaPool.load(
            cli.bundle,
            cli.glacier,
            cli.pool,
            cli.retrieval,
            config.fingerprint.bits,
            settings["cap"],
        ),
        DatabaseMembers.load(cli.glacier / "members.parquet"),
        settings["depth"],
        settings["weights"],
        settings["union_weights"],
        settings["gate"],
        tuple(settings["adducts"]),
        tuple(settings["mist_adducts"]),
        settings["mist_spectra"],
        tuple(settings["energies"]),
        settings["batch"],
        torch.device("cpu"),
        judge,
    )
    loaded = time.perf_counter() - started
    reranker.statistics = lambda shortlists, queries, workers=0, progress=False: [
        np.array(
            [statistics.get((spectra[0][1], text), EMPTY) for text in shortlist]
            if spectra
            else np.zeros((0, len(EMPTY)))
        ).reshape(len(shortlist), len(EMPTY))
        for shortlist, spectra in zip(shortlists, queries, strict=True)
    ]
    timings = []
    inner = reranker.challenged

    def timed(*args):
        begun = time.perf_counter()
        found = inner(*args)
        timings.append(time.perf_counter() - begun)
        return found

    reranker.challenged = timed
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    started = time.perf_counter()
    ranked = reranker.reordered(
        [scores for _, scores, _, _ in inputs],
        [table for _, _, table, _ in inputs],
        [smiles for _, _, _, smiles in inputs],
        [True] * len(inputs),
        [[("row", row)] for row, _, _, _ in inputs],
        [np.array([row]) for row, _, _, _ in inputs],
        [[] for _ in inputs],
    )
    reordered_s = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    picks = dict(choices.iter_rows())
    results = []
    for (row, _, _, _), found in zip(inputs, ranked, strict=True):
        part = frame.filter(pl.col("row") == row).sort("place")
        order = part["smiles"].to_list()
        wanted = challenged(order, picks.get(row), judge.mode)[:GUESSES]
        results.append(
            {
                "row": row,
                "offline chosen": picks.get(row),
                "same top 25": found[:GUESSES] == wanted,
                "same top 25 without the judge": found[:GUESSES] == order[:GUESSES],
            }
        )
    report = {
        "lists": len(results),
        "swapped offline": sum(item["offline chosen"] is not None for item in results),
        "same top 25": sum(item["same top 25"] for item in results),
        "union value gap, all dumped lists": value_gap,
        "judge step ms per list, mean / max": [
            round(1000 * float(np.mean(timings)), 2),
            round(1000 * float(np.max(timings)), 2),
        ],
        "judge calls": len(timings),
        "reordered s (mocked GLACIER and MIST)": round(reordered_s, 1),
        "pool load s": round(loaded, 1),
        "peak RSS MB before, after reordered": [before // 1024, after // 1024],
        "rows": results,
    }
    cli.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)
    for item in results:
        if not item["same top 25"]:
            print("mismatch", item, flush=True)


if __name__ == "__main__":
    CliApp.run(CheckCLI)
