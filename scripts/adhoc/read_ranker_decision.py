import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.store import GUESSES, WORLDS
from enveda_casmi.evaluation.metrics import board_like_mrr

BAR = {"board_like": 0.420, "class 1": 0.684, "class 2": 0.538, "class 3": 0.209}
COUNTS = {"class 1": 24, "class 2": 206, "class 3": 349}
ROWS = Path("outputs/experiments/step5/sub21-shipped/work/rows.parquet")
NOVEL_CLASS_TWO = 349


class DecisionCLI(CLISettings):
    model_config = describe(
        "Decision read of the one-model ranker against sub 21: joins the scores of the "
        "validation set (train_crossencoder.py score --split validation) to the "
        "validation rows of sub 21's rows.parquet that are eligible (the set's molecule "
        "index is joined on (structure, library); the rows' own molecule-id column is "
        "dropped first), asserts the novel class counts (24, 206 undocumented, 349), "
        "scores the reciprocal rank of the truth in the whole listed order (a row whose "
        "truth is not listed scores 0, ties counted against it) and reports "
        "board-like (the board's class weights .22 / .325 / .455, evaluation.metrics) "
        "and the three groups against the .420 bar, paired by row with sub 21's "
        "shipped column in points with better and worse counts; then check 3 of "
        "ranker-board-diagnosis.md: all 349 novel class-2 rows, COCONUT, documented "
        "and the four documented x COCONUT cells, paired against sub 21, with the "
        "share of rows whose truth is listed"
    )

    scores: Path = Field(description="scores-validation.parquet")
    validation: Path = Field(description="Validation set directory")
    rows: Path = Field(default=ROWS, description="Sub 21 rows.parquet")
    output: Path | None = Field(default=None, description="JSON report to write")

    def cli_cmd(self) -> None:
        rows = pl.read_parquet(self.rows).filter(
            pl.col("source") == "validation", pl.col("eligible")
        )
        found = {
            name: rows.filter(
                pl.col("novel")
                & ((pl.col("class") != WORLDS[1]) | ~pl.col("documented"))
                & (pl.col("class") == name)
            ).height
            for name in WORLDS
        }
        if found != COUNTS:
            raise ValueError(f"class counts {found} differ from {COUNTS}")
        molecules = (
            pl.read_parquet(self.validation / "molecules.parquet")
            .with_row_index("molecule")
            .select(
                pl.col("molecule").cast(pl.Int32),
                pl.col("structure").cast(pl.Int64),
                "library",
            )
        )
        scores = pl.read_parquet(self.scores)
        ranks = (
            scores.join(
                scores.filter("truth").select("molecule", "world", truth_score="score"),
                on=["molecule", "world"],
            )
            .group_by("molecule", "world")
            .agg(
                rank=1
                + ((pl.col("score") >= pl.col("truth_score")) & ~pl.col("truth")).sum()
            )
            .with_columns(
                rr=pl.when(pl.col("rank") <= GUESSES)
                .then(1 / pl.col("rank"))
                .otherwise(0.0)
            )
        )
        joined = (
            rows.drop("molecule")
            .with_columns(
                world=pl.col("class").replace_strict(
                    {name: place for place, name in enumerate(WORLDS)},
                    return_dtype=pl.Int8,
                ),
                structure=pl.col("structure").cast(pl.Int64),
            )
            .join(molecules, on=["structure", "library"], how="left")
            .join(ranks, on=["molecule", "world"], how="left")
        )
        unmatched = joined.filter(pl.col("molecule").is_null()).height
        if unmatched:
            raise ValueError(f"{unmatched} rows have no molecule in the validation set")
        unscored = joined.filter(pl.col("rr").is_null()).height
        joined = joined.with_columns(
            listed=pl.col("rr").is_not_null(), rr=pl.col("rr").fill_null(0.0)
        )
        if joined.height != rows.height:
            raise ValueError("the join changed the row count")
        report = {
            "rows": joined.height,
            "rows_without_listed_truth": unscored,
            "board_like": board_like_mrr(joined, "rr"),
            "board_like_sub21": board_like_mrr(joined, "shipped"),
        }
        for name in WORLDS:
            kept = joined.filter(
                pl.col("novel")
                & ((pl.col("class") != WORLDS[1]) | ~pl.col("documented"))
                & (pl.col("class") == name)
            )
            gain = kept["rr"].to_numpy() - kept["shipped"].to_numpy()
            report[name] = {
                "rows": kept.height,
                "mrr": float(kept["rr"].mean()),
                "sub21": float(kept["shipped"].mean()),
                "bar": BAR[name],
                "points": float(100 * gain.mean()),
                "better": int((gain > 0).sum()),
                "worse": int((gain < 0).sum()),
            }
        novel = joined.filter(pl.col("novel"), pl.col("class") == WORLDS[1])
        if novel.height != NOVEL_CLASS_TWO:
            raise ValueError(
                f"{novel.height} novel class-2 rows, not {NOVEL_CLASS_TWO}"
            )
        cells = {
            "all novel": pl.lit(True),
            "COCONUT": pl.col("coconut"),
            "documented": pl.col("documented"),
            "undocumented, not COCONUT": ~pl.col("documented") & ~pl.col("coconut"),
            "undocumented, COCONUT": ~pl.col("documented") & pl.col("coconut"),
            "documented, not COCONUT": pl.col("documented") & ~pl.col("coconut"),
            "documented, COCONUT": pl.col("documented") & pl.col("coconut"),
        }
        check = {}
        for name, mask in cells.items():
            part = novel.filter(mask)
            gain = part["rr"].to_numpy() - part["shipped"].to_numpy()
            check[name] = {
                "rows": part.height,
                "mrr": float(part["rr"].mean()),
                "sub21": float(part["shipped"].mean()),
                "points": float(100 * gain.mean()),
                "better": int((gain > 0).sum()),
                "worse": int((gain < 0).sum()),
                "listed": float(part["listed"].mean()),
            }
        report["check 3"] = check
        report["bar"] = BAR["board_like"]
        report["points_against_bar"] = 100 * (report["board_like"] - BAR["board_like"])
        text = json.dumps(report, indent=2)
        print(text, flush=True)
        if self.output is not None:
            self.output.write_text(text)
        np.testing.assert_allclose(
            report["board_like_sub21"], BAR["board_like"], atol=2e-3
        )


if __name__ == "__main__":
    CliApp.run(DecisionCLI)
