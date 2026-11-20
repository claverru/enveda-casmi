import json
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import STRUCTURES

GUESSES = 25
BAR = 0.02
SLICES = {
    "all": pl.lit(True),
    "novel": pl.col("novel"),
    "relative": ~pl.col("novel"),
    "outside MassSpecGym train": ~pl.col("msg_train"),
}


class CreditRoundsCLI(CLISettings):
    model_config = describe(
        "Two decoding rounds against one round of the same total samples, CPU: merges "
        "the round-1 and round-2 novo parquets of sample_joint_novo_lists.py (same "
        "rows; counts summed per key, ranked by count) and compares found, truth rate "
        "and MRR@25 by count with the control draw, over all, novel, relative and "
        "outside MassSpecGym train (novel and msg_train from the round-1 "
        "scored parquet). Writes the summary JSON with the novel found gain and the "
        "+.02 bar"
    )

    config: Path = Field(description="Experiment YAML file (structures)")
    first: Path = Field(description="Round-1 novo parquet")
    second: Path = Field(description="Round-2 novo parquet")
    control: Path = Field(
        description="Control novo parquet, one round of both rounds' samples"
    )
    scored: Path = Field(
        description="Round-1 scored parquet (molecule, novel, msg_train)"
    )
    output: Path = Field(description="Summary JSON to write")

    def cli_cmd(self) -> None:
        run(self)


def candidates(path: Path) -> pl.DataFrame:
    return (
        pl.read_parquet(path)
        .with_row_index("molecule")
        .with_columns(pl.col("molecule").cast(pl.Int64))
        .explode("novo_keys", "novo_counts")
        .select("molecule", key=pl.col("novo_keys"), count=pl.col("novo_counts"))
    )


def rows_of(
    frame: pl.DataFrame, samples: pl.Series, answers: pl.DataFrame
) -> pl.DataFrame:
    totals = pl.DataFrame(
        {"molecule": pl.int_range(len(samples), eager=True), "samples": samples}
    )
    ranked = (
        frame.filter(pl.col("key").is_not_null())
        .group_by("molecule", "key")
        .agg(pl.col("count").sum())
        .sort("molecule", "count", "key", descending=[False, True, False])
        .with_columns(place=pl.int_range(1, pl.len() + 1).over("molecule"))
    )
    truth = ranked.join(answers, on=["molecule", "key"]).select(
        "molecule", "place", truth_count="count"
    )
    unique = ranked.group_by("molecule").agg(unique=pl.len())
    return (
        answers.select("molecule", "novel", "msg_train")
        .join(totals, on="molecule", how="left")
        .join(truth, on="molecule", how="left")
        .join(unique, on="molecule", how="left")
        .with_columns(
            found=pl.col("place").is_not_null().cast(pl.Float64),
            truth_rate=pl.col("truth_count").fill_null(0) / pl.col("samples").clip(1),
            reciprocal_rank=pl.when(pl.col("place") <= GUESSES)
            .then(1 / pl.col("place"))
            .otherwise(0.0),
            unique=pl.col("unique").fill_null(0),
        )
    )


def means(rows: pl.DataFrame) -> dict:
    return {
        name: {
            "molecules": part.height,
            **{
                column: round(float(part[column].mean()), 4)
                for column in ("found", "truth_rate", "reciprocal_rank", "unique")
            },
        }
        for name, mask in SLICES.items()
        for part in [rows.filter(mask)]
    }


def run(cli: CreditRoundsCLI) -> None:
    config = load_config(cli.config)
    lists = {
        name: pl.read_parquet(path, columns=["structure", "library", "samples"])
        for name, path in (
            ("first", cli.first),
            ("second", cli.second),
            ("control", cli.control),
        )
    }
    for name in ("second", "control"):
        if (
            not lists[name]
            .select("structure", "library")
            .equals(lists["first"].select("structure", "library"))
        ):
            raise ValueError(f"{name} rows differ from the round-1 rows")
    total = lists["first"]["samples"] + lists["second"]["samples"]
    if not total.equals(lists["control"]["samples"]):
        raise ValueError("control samples differ from the two rounds' total")
    keys = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["metric_key"])[
        "metric_key"
    ]
    scored = pl.read_parquet(
        cli.scored, columns=["molecule", "structure", "novel", "msg_train"]
    )
    if not scored["structure"].equals(lists["first"]["structure"]):
        raise ValueError("scored rows differ from the round-1 rows")
    answers = scored.with_columns(key=keys.gather(scored["structure"]))
    first, second = candidates(cli.first), candidates(cli.second)
    reads = {
        "round 1": means(rows_of(first, lists["first"]["samples"], answers)),
        "round 2": means(rows_of(second, lists["second"]["samples"], answers)),
        "merged": means(rows_of(pl.concat([first, second]), total, answers)),
        "control": means(
            rows_of(candidates(cli.control), lists["control"]["samples"], answers)
        ),
    }
    gains = {
        name: {
            column: round(
                reads["merged"][name][column] - reads["control"][name][column], 4
            )
            for column in ("found", "truth_rate", "reciprocal_rank")
        }
        for name in SLICES
    }
    summary = {
        "reads": reads,
        "merged minus control": gains,
        "bar": {"novel found": BAR, "passes": gains["novel"]["found"] >= BAR},
    }
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    cli.output.write_text(json.dumps(summary, indent=2))
    for name in ("round 1", "round 2", "merged", "control"):
        read = reads[name]
        print(
            f"{name}: found {read['all']['found']:.3f}, novel found {read['novel']['found']:.3f}, "
            f"relatives found {read['relative']['found']:.3f}, MRR {read['all']['reciprocal_rank']:.3f}, "
            f"unique {read['all']['unique']:.1f}",
            flush=True,
        )
    print(
        f"merged minus control: found {gains['all']['found']:+.3f}, novel found "
        f"{gains['novel']['found']:+.3f} (bar +{BAR}), relatives found "
        f"{gains['relative']['found']:+.3f}: {'pass' if summary['bar']['passes'] else 'fail'}",
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(CreditRoundsCLI)
