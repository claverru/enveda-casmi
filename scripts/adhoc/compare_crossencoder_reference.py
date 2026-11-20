import json
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc import refit_coconut_class2 as refit
from scripts.adhoc.probe_visible_class2 import ARMS, scored

GUESSES = 25
WORLD = 1


class CompareCLI(CLISettings):
    model_config = describe(
        "Class-2 MRR@25 of the cross-encoder's held-out scores against the gated "
        "scorer (v8 and the class-2 refit) on the mined held-out molecules both sets "
        "share: per molecule, the truth's rank by score with ties counted against "
        "the truth, the cross-encoder over its whole list (de novo included), the "
        "scorer over its mined table; writes a JSON report"
    )

    root: Path = Field(description="Cross-encoder set directory")
    scores: Path = Field(
        description="scores-heldout.parquet of train_crossencoder score"
    )
    output: Path = Field(description="JSON report to write")

    def cli_cmd(self) -> None:
        run(self)


def head_ranks(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    truth = frame.filter(pl.col("truth")).select(
        "molecule", pl.col(column).alias("own")
    )
    return (
        frame.join(truth, on="molecule")
        .group_by("molecule")
        .agg(
            ((pl.col(column) >= pl.col("own")) & ~pl.col("truth")).sum().alias("above")
        )
        .with_columns(
            pl.when(pl.col("above") < GUESSES)
            .then(1 / (pl.col("above") + 1))
            .otherwise(0.0)
            .alias(column)
        )
        .select("molecule", column)
    )


def run(cli: CompareCLI) -> None:
    molecules = (
        pl.read_parquet(cli.root / "molecules.parquet")
        .with_row_index("molecule")
        .with_columns(pl.col("molecule").cast(pl.Int64))
    )
    held = molecules.filter(pl.col("split") == "heldout")
    candidates = pl.read_parquet(cli.root / "candidates-class2.parquet").with_columns(
        pl.col("molecule").cast(pl.Int64)
    )
    scores = pl.read_parquet(cli.scores).filter(pl.col("world") == WORLD)
    frame = candidates.join(
        scores.select(pl.col("molecule").cast(pl.Int64), "sid", "score", "rolled"),
        on=["molecule", "sid"],
    )
    found = head_ranks(frame, "score").join(head_ranks(frame, "rolled"), on="molecule")
    listed = frame.group_by("molecule").agg(pl.col("truth").any().alias("listed"))
    rows = (
        held.select("molecule", "structure", "library", "novel", "coconut")
        .join(listed, on="molecule", how="left")
        .join(found, on="molecule", how="left")
        .with_columns(pl.col("score", "rolled").fill_null(0.0))
    )
    queries = pl.read_parquet(refit.WORK / "queries" / "molecules.parquet").filter(
        pl.col("held_out")
    )
    mined = refit.mined_rows(refit.WORK, "mined").filter(pl.col("held_out"))
    reference = scored(mined)
    places = reference.with_columns(
        **{
            f"{arm}_place": pl.col(arm).rank("ordinal", descending=True).over("row")
            for arm in ARMS
        }
    )
    per_molecule = places.group_by("molecule").agg(
        *(
            pl.when(pl.col("truth") & (pl.col(f"{arm}_place") <= GUESSES))
            .then(1 / pl.col(f"{arm}_place"))
            .otherwise(0.0)
            .max()
            .alias(f"scorer {arm}")
            for arm in ARMS
        )
    )
    shared = (
        queries.select("molecule_id", "structure", "library")
        .join(per_molecule, left_on="molecule_id", right_on="molecule")
        .join(
            rows.select(
                "structure", "library", "novel", "score", "rolled", "listed"
            ).with_columns(pl.col("structure").cast(pl.Int32)),
            on=["structure", "library"],
        )
    )
    columns = ["score", "rolled", *(f"scorer {arm}" for arm in ARMS)]
    report = {
        "held out, class 2": {
            "molecules": rows.height,
            "listed": round(float(rows["listed"].fill_null(False).mean()), 4),
            "cross-encoder": round(float(rows["score"].mean()), 4),
            "rolled queries": round(float(rows["rolled"].mean()), 4),
        },
        "shared mined held out": {
            "molecules": shared.height,
            **{name: round(float(shared[name].mean()), 4) for name in columns},
        },
        "shared mined held out, novel": {
            "molecules": int(shared["novel"].sum()),
            **{
                name: round(float(shared.filter(pl.col("novel"))[name].mean()), 4)
                for name in columns
            },
        },
    }
    cli.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(CompareCLI)
