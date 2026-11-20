import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc import probe_board_split as split
from scripts.adhoc import probe_gbdt_class2 as probe

TABLES = Path("outputs/experiments/gbdt-novo/table-plain.parquet")
GUESSES = 25
ROUNDS = 500
WORLDS = {"class 1": 0, "class 2": 1, "class 3": 2}
HEAD = ("head", "head_rank", "head_z", "head_gap")


class GbdtHeadCLI(CLISettings):
    model_config = describe(
        "Does the cross-encoder add over the GBDT ranker's full feature set? The "
        "plain-world validation rows of the GBDT tables, fitted on validation only "
        "(5 folds by structure, as the tables carry them) with and without the head's "
        "score (value, rank, z and gap to the best within the list; missing where "
        "the head did not list the candidate), read out of fold as board-like and "
        "COCONUT-metric MRR@25"
    )

    root: Path = Field(description="Cross-encoder validation set directory")
    scores: Path = Field(description="scores-validation.parquet of the head")
    tables_root: Path | None = Field(
        default=None,
        description="Set whose class-2 lists are the GBDT tables' candidates; its "
        "class-2 scores replace the head's for classes 2 and 3 (class 3 reads the "
        "class-2 bits)",
    )
    tables_scores: Path | None = Field(
        default=None, description="Scores of the head on --tables-root"
    )
    output: Path = Field(description="JSON report to write")

    def cli_cmd(self) -> None:
        run(self)


def head_frame(root: Path, scores: Path) -> pl.DataFrame:
    molecules = pl.read_parquet(root / "molecules.parquet").with_row_index("molecule")
    structures = pl.read_parquet(root / "structures.parquet").select("sid", "key")
    classes = pl.DataFrame(
        {"world": list(WORLDS.values()), "class": list(WORLDS)},
        schema={"world": pl.Int8, "class": pl.String},
    )
    return (
        pl.read_parquet(scores)
        .join(classes, on="world")
        .join(structures, on="sid")
        .join(
            molecules.select(
                pl.col("molecule").cast(pl.Int32),
                pl.col("structure").cast(pl.Int64),
                "library",
            ),
            on="molecule",
        )
        .select("structure", "library", "class", "key", pl.col("score").alias("head"))
    )


def table_head(root: Path, scores: Path) -> pl.DataFrame:
    second = head_frame(root, scores).filter(pl.col("class") == "class 2")
    return pl.concat([second, second.with_columns(pl.lit("class 3").alias("class"))])


def with_head(frame: pl.DataFrame, head: pl.DataFrame) -> pl.DataFrame:
    value = pl.col("head")
    return frame.join(
        head,
        on=["structure", "library", "class", "key"],
        how="left",
        maintain_order="left",
    ).with_columns(
        head_rank=value.rank("ordinal", descending=True).over("row")
        / pl.len().over("row"),
        head_z=(value - value.mean().over("row")) / value.std().over("row").clip(1e-6),
        head_gap=value - value.max().over("row"),
    )


def reciprocal(frame: pl.DataFrame, scores: np.ndarray) -> np.ndarray:
    ranked = frame.select("row", "truth").with_columns(score=pl.Series(scores))
    places = ranked.with_columns(
        place=pl.col("score").rank("ordinal", descending=True).over("row")
    )
    return (
        places.group_by("row", maintain_order=True)
        .agg(
            pl.when(pl.col("truth") & (pl.col("place") <= GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias("rr")
        )["rr"]
        .to_numpy()
    )


def run(cli: GbdtHeadCLI) -> None:
    frame = pl.read_parquet(TABLES).filter(pl.col("source") == "validation")
    head = head_frame(cli.root, cli.scores)
    if cli.tables_root is not None:
        head = pl.concat(
            [
                head.filter(pl.col("class") == "class 1"),
                table_head(cli.tables_root, cli.tables_scores),
            ]
        )
    frame = with_head(
        frame, head.unique(["structure", "library", "class", "key"])
    ).sort("row", maintain_order=True)
    base = probe.inputs_of(frame)
    extra = frame.select(HEAD).to_numpy().astype(np.float64)
    arms = {"gbdt": base, "gbdt + head": np.hstack([base, extra])}
    folds = frame["fold"].to_numpy()
    rows = frame["row"].to_numpy()
    labels = frame["truth"].to_numpy()
    per_row = frame.group_by("row", maintain_order=True).agg(
        pl.col("class", "novel", "documented", "eligible", "structure").first(),
        pl.col("truth_coconut").first().alias("coconut"),
    )
    for arm, inputs in arms.items():
        scores = np.full(frame.height, np.nan)
        for fold in np.unique(folds):
            train = folds != fold
            booster = probe.boosted_fit(
                inputs[train],
                rows[train],
                labels[train],
                probe.row_weights(frame.filter(pl.Series(train))),
                ROUNDS,
            )
            scores[~train] = booster.predict(inputs[~train], num_threads=4)
        per_row = per_row.with_columns(pl.Series(arm, reciprocal(frame, scores)))
        print(f"{arm} fitted", flush=True)
    eligible = per_row.filter("eligible")
    means = split.means(eligible, list(arms))
    report = {
        "head coverage, candidates with a head score": round(
            float(frame["head"].is_not_null().mean()), 4
        ),
        "rows": eligible.height,
    }
    for arm in arms:
        metrics = split.metrics(means, arm)
        report[arm] = {
            "board-like": round(metrics["old weights, board-like class 2"], 4),
            "COCONUT metric": round(
                metrics["new weights, class 2 novel undocumented COCONUT"], 4
            ),
            **{name: round(table[arm], 4) for name, table in means.items()},
        }
    sd = split.spread(eligible, "gbdt", "gbdt + head")
    report["bootstrap sd of the gap"] = {
        "board-like": round(sd["old weights, board-like class 2"], 4),
        "COCONUT metric": round(
            sd["new weights, class 2 novel undocumented COCONUT"], 4
        ),
    }
    cli.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(GbdtHeadCLI)
