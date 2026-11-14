from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import STRUCTURES
from enveda_casmi.inference.ranking import FEATURES
from scripts.tools.fit_candidate_scorer import (
    BOARD_WEIGHT,
    CLASSES,
    GUESSES,
    THREADS,
    cross_validated,
)

MIXES = {
    "assumed .22/.325/.455": (0.22, 0.325, 0.455),
    "community .16/.45/.39": (0.16, 0.45, 0.39),
    "class-2 heavy .20/.50/.30": (0.20, 0.50, 0.30),
}
LOCKS = (0.7, 0.8, 0.85, 0.9, 0.95)
META = ("row", "structure", "library", "novel", "documented", "class", "key", "truth")
BOARD = pl.col("novel") & ((pl.col("class") != "class 2") | ~pl.col("documented"))
DRAWS = 2000
SEED = 0


class ProbeCLI(CLISettings):
    model_config = describe(
        "Where is the gap to the top of the board, on tables alone? CPU only, on a "
        "probe_failure_analysis.py scores.parquet (out-of-fold scorer scores): "
        "board-like class MRR@25 under three class mixes; class 2 by the truth's "
        "COCONUT membership, with the candidates cut to COCONUT and labelled "
        "structures (the public notebooks' pool); a rank-1 lock of the spectral "
        "leader above a cosine threshold. With --tables, the linear scorer refitted "
        "under each class mix. With --analogue-tables (and --documented, tables "
        "that carry the documented flag for the same structures), the scorer with "
        "and without the analogue features, board rows weighted. Prints markdown "
        "tables; about 20 s per fit"
    )

    scores: Path = Field(description="scores.parquet of probe_failure_analysis.py")
    outcomes: Path = Field(description="outcomes.parquet of the same run")
    structures: Path = Field(description="Labelled structures cache folder")
    tables: Path | None = Field(
        default=None, description="tables.parquet with the current features"
    )
    analogue_tables: Path | None = Field(
        default=None, description="tables.parquet with analogue_* columns"
    )
    documented: Path | None = Field(
        default=None,
        description="tables.parquet whose documented flag the analogue tables take",
    )

    def cli_cmd(self) -> None:
        run(self)


def ranked(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    return (
        frame.with_columns(
            place=pl.col(column).rank("ordinal", descending=True).over("row")
        )
        .group_by("row")
        .agg(
            pl.col("class", "novel", "documented").first(),
            pl.when(pl.col("truth") & (pl.col("place") <= GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias("reciprocal"),
        )
    )


def board_means(ranks: pl.DataFrame) -> list[float]:
    kept = ranks.filter(BOARD)
    return [
        kept.filter(pl.col("class") == name)["reciprocal"].mean() for name in CLASSES
    ]


def line(label: str, means: list[float]) -> str:
    mixes = " | ".join(f"{np.dot(mix, means):.3f}" for mix in MIXES.values())
    return (
        f"| {label} | "
        + " | ".join(f"{value:.3f}" for value in means)
        + f" | {mixes} |"
    )


def header(first: str) -> str:
    names = [first, "class 1 ↑", "class 2 ↑", "class 3 ↑", *MIXES]
    return "| " + " | ".join(names) + " |\n|" + "---|" * len(names)


def coconut_split(scores: pl.DataFrame, outcomes: Path, structures: Path) -> None:
    labelled = (
        pl.read_parquet(structures / STRUCTURES, columns=["metric_key"])
        .unique()
        .with_columns(labelled=pl.lit(True))
    )
    second = (
        scores.filter(pl.col("class") == "class 2")
        .join(labelled, left_on="key", right_on="metric_key", how="left")
        .with_columns(
            tier=(pl.col("coconut") > 0) | pl.col("labelled").fill_null(False)
        )
    )
    truths = second.filter(pl.col("truth")).select("row", truth_score="score")
    above = (
        second.join(truths, on="row")
        .group_by("row")
        .agg(
            pool=pl.col("tier").sum(),
            tiered=((pl.col("score") > pl.col("truth_score")) & pl.col("tier")).sum(),
        )
    )
    joined = (
        pl.read_parquet(
            outcomes, columns=["row", "class", "board", "truth_coconut", "reciprocal"]
        )
        .filter(pl.col("class") == "class 2")
        .join(above, on="row", how="left")
        .with_columns(
            coconut=pl.col("truth_coconut") > 0,
            cut=pl.when(pl.col("tiered") < GUESSES)
            .then(1 / (pl.col("tiered") + 1))
            .otherwise(0.0)
            .fill_null(0.0),
        )
    )
    print(
        "\n| class 2 rows | truth in COCONUT | rows | truth listed ↑ | MRR@25 ↑ | "
        "COCONUT and labelled candidates only ↑ | such candidates, median |"
    )
    print("|---|---|---|---|---|---|---|")
    for (board, coconut), part in sorted(
        joined.group_by(["board", "coconut"]), key=lambda item: item[0]
    ):
        print(
            f"| {'board' if board else 'other'} | {'yes' if coconut else 'no'} | "
            f"{len(part)} | {part['pool'].is_not_null().mean():.3f} | "
            f"{part['reciprocal'].mean():.3f} | {part['cut'].mean():.3f} | "
            f"{part['pool'].median():.0f} |"
        )


def leader_lock(scores: pl.DataFrame) -> None:
    print("\n" + header("Rank-1 policy"))
    print(line("scorer", board_means(ranked(scores, "score"))))
    for threshold in LOCKS:
        locked = scores.with_columns(
            locked=pl.when(
                (pl.col("spectral_leader") > 0) & (pl.col("leader_cosine") >= threshold)
            )
            .then(1e6)
            .otherwise(pl.col("score"))
        )
        print(
            line(
                f"leader first at cosine ≥ {threshold}",
                board_means(ranked(locked, "locked")),
            )
        )
    print(
        line("spectral list alone", board_means(ranked(scores, "spectral_reciprocal")))
    )
    print(
        line(
            "fingerprint list alone",
            board_means(ranked(scores, "fingerprint_reciprocal")),
        )
    )


def prior_refits(tables: Path) -> None:
    frame = pl.read_parquet(tables).sort("row")
    inputs = frame.select(FEATURES).to_numpy().astype(np.float64)
    print("\n" + header("Scorer fitted with class prior"))
    for name, mix in MIXES.items():
        print(
            line(name, board_means(cross_validated(frame, inputs, mix, BOARD_WEIGHT)))
        )


def analogue_refits(tables: Path, documented: Path) -> None:
    flags = (
        pl.read_parquet(documented, columns=["structure", "documented"])
        .group_by("structure")
        .agg(pl.col("documented").first())
    )
    frame = (
        pl.read_parquet(tables)
        .join(flags, on="structure", how="left")
        .with_columns(pl.col("documented").fill_null(True))
        .sort("row")
    )
    features = [name for name in frame.columns if name not in META]
    analogue = [name for name in features if name.startswith("analogue")]
    base = [name for name in features if "_above_" not in name and name not in analogue]
    mix = MIXES["assumed .22/.325/.455"]
    fits = {
        label: cross_validated(
            frame, frame.select(names).to_numpy().astype(np.float64), mix, BOARD_WEIGHT
        )
        for label, names in (
            ("without", base),
            ("with analogue features", base + analogue),
        )
    }
    print("\n" + header("Linear scorer, analogue tables"))
    for label, ranks in fits.items():
        print(line(label, board_means(ranks)))
    paired = (
        fits["without"]
        .join(fits["with analogue features"], on="row", suffix="_analogue")
        .filter(BOARD & (pl.col("class") == "class 2"))
    )
    delta = (paired["reciprocal_analogue"] - paired["reciprocal"]).to_numpy()
    generator = np.random.default_rng(SEED)
    draws = [generator.choice(delta, len(delta)).mean() for _ in range(DRAWS)]
    low, high = np.percentile(draws, [2.5, 97.5])
    print(
        f"\nclass 2 board rows, paired gain {delta.mean():+.3f} [{low:+.3f}, {high:+.3f}]"
    )


def run(cli: ProbeCLI) -> None:
    torch.set_num_threads(THREADS)
    scores = pl.read_parquet(cli.scores)
    coconut_split(scores, cli.outcomes, cli.structures)
    leader_lock(scores)
    if cli.tables is not None:
        prior_refits(cli.tables)
    if cli.analogue_tables is not None and cli.documented is not None:
        analogue_refits(cli.analogue_tables, cli.documented)


if __name__ == "__main__":
    CliApp.run(ProbeCLI)
