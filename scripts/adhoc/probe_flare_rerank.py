import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc import probe_bet4_mist_rerank as bet4
from scripts.adhoc import probe_board_split as split
from scripts.adhoc import probe_forward_rerank as rerank

BOARD_TRACKING = "new weights, class 2 novel undocumented COCONUT"
BOARD_LIKE = "old weights, board-like class 2"
DECISION_GROUPS = (
    "class 2, COCONUT",
    "class 2, novel, COCONUT",
    "class 2, novel undocumented, COCONUT",
    "class 2, novel undocumented",
    "class 2, not COCONUT",
)
GO_GAIN = 0.04


class FlareRerankCLI(CLISettings):
    model_config = describe(
        "First test of the FLARE scorer as a feature of the version-5 rerank fusion, "
        "CPU, levers code copy on PYTHONPATH (joint-novo/code): the open-regime "
        "conditional logit of probe_bet4_mist_rerank.py refitted 5-fold by structure "
        "with and without the row-standardised score of score_flare_candidates.py "
        "(--flare), and with the spectrum-blind control's score (--blind). Reports "
        "the group means and board-mimicking metrics of probe_board_split.py, the "
        "paired class-2 gains on COCONUT-truth rows with their bootstrap spread, the "
        "scores alone against a random order, and the go/no-go: +.04 class-2 MRR on "
        "COCONUT truths, the board-tracking metric not lower, the blind control at "
        "chance"
    )

    wide: Path = Field(description="Output folder of probe_formula_wide_rerank.py")
    bet4: Path = Field(description="Output folder of probe_bet4_mist_rerank.py")
    members: Path = Field(description="members.parquet of build_database_members.py")
    coconut: Path = Field(description="coconut.npy of the labelled retrieval priors")
    flare: Path = Field(description="flare_features.parquet of the trained scorer")
    blind: Path = Field(description="flare_features.parquet of the blind control")
    output: Path = Field(description="Directory to write")

    def cli_cmd(self) -> None:
        run(self)


def standardised(frame: pl.DataFrame, path: Path, name: str) -> pl.DataFrame:
    scores = pl.read_parquet(path).select(
        "structure", "library", "smiles", pl.col("flare").alias("raw")
    )
    centre = pl.col("raw").mean().over("row")
    width = pl.col("raw").std().over("row").fill_null(0.0)
    return (
        frame.join(scores, on=["structure", "library", "smiles"], how="left")
        .with_columns(
            ((pl.col("raw") - centre) / (width + 1e-6)).fill_null(0.0).alias(name)
        )
        .drop("raw")
    )


def paired(rows: pl.DataFrame, first: str, second: str) -> dict:
    generator = np.random.default_rng(0)
    found = {}
    for name in DECISION_GROUPS:
        part = rows.filter(split.groups(rows)[name])
        gaps = (part[second] - part[first]).to_numpy()
        structures, owner = np.unique(part["structure"].to_numpy(), return_inverse=True)
        totals = np.bincount(owner, weights=gaps, minlength=len(structures))
        sizes = np.bincount(owner, minlength=len(structures))
        draws = generator.integers(
            0, len(structures), (split.RESAMPLES, len(structures))
        )
        means = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        found[name] = {
            "rows": part.height,
            first: float(part[first].mean()),
            second: float(part[second].mean()),
            "gain": float(gaps.mean()),
            "bootstrap sd": float(means.std()),
            "rows up": int((gaps > 0).sum()),
            "rows down": int((gaps < 0).sum()),
        }
    return found


def run(cli: FlareRerankCLI) -> None:
    torch.set_num_threads(4)
    cli.output.mkdir(parents=True, exist_ok=True)
    members = pl.read_parquet(cli.members)
    found = pl.read_parquet(cli.wide / "reranked.parquet").with_columns(
        version_3=pl.when(pl.col("regime") == "matched")
        .then(pl.col("score"))
        .otherwise(pl.col("fused"))
    )
    extended = split.union(cli.bet4, members)
    extended = standardised(extended, cli.flare, "flare")
    extended = standardised(extended, cli.blind, "blind").with_columns(
        random=pl.Series(np.random.default_rng(0).random(extended.height))
    )
    kept = rerank.ranks(
        found.filter(~pl.col("row").is_in(extended["row"].unique().implode())),
        "version_3",
    )
    variants = {
        "version 3 + bet 4": bet4.UNION,
        "version 3 + bet 4 + flare": (*bet4.UNION, "flare"),
        "version 5": split.V5,
        "version 5 + flare": (*split.V5, "flare"),
        "version 5 + blind": (*split.V5, "blind"),
        "flare alone": ("flare",),
        "blind alone": ("blind",),
        "random": ("random",),
    }
    columns, weights = {}, {}
    for name, names in variants.items():
        ranked, weights[name] = bet4.held_out(extended, names)
        columns[name] = pl.concat([ranked, kept])
        print(name, json.dumps(rerank.summary(columns[name], "reciprocal")), flush=True)
    coconut = np.load(cli.coconut)
    rows = (
        columns["version 5"]
        .select("row", "structure", "class", "novel", "documented", "fold")
        .with_columns(
            coconut=pl.col("structure").map_batches(
                lambda values: pl.Series(coconut[values.to_numpy()] > 0)
            )
        )
    )
    for name, frame in columns.items():
        rows = rows.join(
            frame.select("row", pl.col("reciprocal").alias(name)), on="row", how="left"
        )
    rows = rows.sort("row")
    rows.write_parquet(cli.output / "rows.parquet")
    versions = list(columns)
    table = split.means(rows, versions)
    metrics = {version: split.metrics(table, version) for version in versions}
    gains = paired(rows, "version 5", "version 5 + flare")
    control = paired(rows, "blind alone", "random")
    tracking = (
        metrics["version 5 + flare"][BOARD_TRACKING]
        - metrics["version 5"][BOARD_TRACKING]
    )
    report = {
        "scored share of open candidates": float((extended["flare"] != 0).mean()),
        "groups": table,
        "metrics": metrics,
        "weights, all rows": weights,
        "version 5 + flare against version 5": gains,
        "version 3 + bet 4 + flare against version 3 + bet 4": paired(
            rows, "version 3 + bet 4", "version 3 + bet 4 + flare"
        ),
        "version 5 + blind against version 5": paired(
            rows, "version 5", "version 5 + blind"
        ),
        "random against blind alone": control,
        "decision": {
            "class-2 COCONUT gain": gains["class 2, COCONUT"]["gain"],
            "class-2 novel undocumented COCONUT gain (30 rows)": gains[
                "class 2, novel undocumented, COCONUT"
            ]["gain"],
            "board-tracking gain": tracking,
            "board-like gain": metrics["version 5 + flare"][BOARD_LIKE]
            - metrics["version 5"][BOARD_LIKE],
            "blind alone minus random, class-2 COCONUT": -control["class 2, COCONUT"][
                "gain"
            ],
            "go": bool(
                gains["class 2, COCONUT"]["gain"] >= GO_GAIN
                and tracking >= 0
                and abs(control["class 2, COCONUT"]["gain"])
                <= 2 * control["class 2, COCONUT"]["bootstrap sd"]
            ),
        },
    }
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["decision"], indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(FlareRerankCLI)
