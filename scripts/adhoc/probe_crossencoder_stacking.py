import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

GUESSES = 25
FOLDS = 5
WORLDS = {"class 2": 1}
SCORED = Path(
    "outputs/experiments/modular-pipeline/joint-novo/v4-64/rerank/scored.parquet"
)


class StackingCLI(CLISettings):
    model_config = describe(
        "Does the cross-encoder add signal over the gated scorer on the same "
        "candidates? Validation class 2: the head's scores joined to the v4-64 "
        "gated scores by molecule and metric key, MRR@25 of each on the per-molecule "
        "intersection (rows whose truth is in both), and a two-feature listwise "
        "combination of the per-list standardised scores, fitted 5-fold by "
        "structure and read out of fold; writes a JSON report"
    )

    root: Path = Field(description="Cross-encoder validation set directory")
    scores: Path = Field(description="scores-validation.parquet of the head")
    output: Path = Field(description="JSON report to write")

    def cli_cmd(self) -> None:
        run(self)


def standardised(column: str) -> pl.Expr:
    value = pl.col(column)
    return (
        (value - value.mean().over("row")) / value.std().over("row").clip(1e-6)
    ).fill_null(0.0)


def reciprocal(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    truth = frame.filter(pl.col("truth")).select("row", pl.col(column).alias("own"))
    return (
        frame.join(truth, on="row")
        .group_by("row")
        .agg(
            ((pl.col(column) >= pl.col("own")) & ~pl.col("truth")).sum().alias("above")
        )
        .select(
            "row",
            pl.when(pl.col("above") < GUESSES)
            .then(1 / (pl.col("above") + 1))
            .otherwise(0.0)
            .alias(column),
        )
    )


def fit_weights(frame: pl.DataFrame) -> np.ndarray:
    rows = frame["row"].to_numpy()
    _, groups = np.unique(rows, return_inverse=True)
    inputs = torch.from_numpy(frame.select("gated_z", "head_z").to_numpy()).double()
    truth = torch.from_numpy(frame["truth"].to_numpy())
    groups = torch.from_numpy(groups)
    count = int(groups.max()) + 1
    weights = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [weights], max_iter=200, line_search_fn="strong_wolfe"
    )

    def closure():
        optimiser.zero_grad()
        logits = inputs @ weights
        top = torch.zeros(count, dtype=torch.float64).scatter_reduce(
            0, groups, logits, "amax", include_self=False
        )
        total = torch.zeros(count, dtype=torch.float64).index_add_(
            0, groups, (logits - top[groups]).exp()
        )
        loss = -(logits[truth] - top[groups[truth]] - total[groups[truth]].log()).mean()
        loss.backward()
        return loss

    optimiser.step(closure)
    return weights.detach().numpy()


def run(cli: StackingCLI) -> None:
    molecules = pl.read_parquet(cli.root / "molecules.parquet").with_row_index(
        "molecule"
    )
    structures = pl.read_parquet(cli.root / "structures.parquet").select("sid", "key")
    head = (
        pl.read_parquet(cli.scores)
        .filter(pl.col("world") == WORLDS["class 2"])
        .join(structures, on="sid")
        .join(
            molecules.select(
                pl.col("molecule").cast(pl.Int32), "structure", "library", "novel"
            ),
            on="molecule",
        )
        .select("structure", "library", "key", pl.col("score").alias("head"))
    )
    gated = pl.read_parquet(SCORED).filter(pl.col("class") == "class 2")
    joined = gated.join(head, on=["structure", "library", "key"])
    complete = (
        joined.group_by("row")
        .agg(pl.col("truth").any().alias("listed"))
        .filter("listed")
        .select("row")
    )
    frame = (
        joined.join(complete, on="row")
        .rename({"score": "gated"})
        .with_columns(gated_z=standardised("gated"), head_z=standardised("head"))
        .sort("row", maintain_order=True)
    )
    structure_ids = np.unique(frame["structure"].to_numpy())
    folds = dict(
        zip(
            structure_ids.tolist(),
            (np.arange(len(structure_ids)) % FOLDS).tolist(),
            strict=True,
        )
    )
    frame = frame.with_columns(
        fold=pl.col("structure").replace_strict(folds, return_dtype=pl.Int64)
    )
    combined = np.full(frame.height, np.nan)
    weights = []
    for fold in range(FOLDS):
        train = frame["fold"].to_numpy() != fold
        found = fit_weights(frame.filter(pl.Series(train)))
        weights.append(found.tolist())
        held = ~train
        combined[held] = (
            frame.filter(pl.Series(held)).select("gated_z", "head_z").to_numpy() @ found
        )
    frame = frame.with_columns(combined=pl.Series(combined))
    per_row = (
        reciprocal(frame, "gated")
        .join(reciprocal(frame, "head"), on="row")
        .join(reciprocal(frame, "combined"), on="row")
        .join(
            frame.group_by("row").agg(pl.col("novel", "documented").first()), on="row"
        )
    )
    gated_rows = gated.select("row").unique().height
    report = {
        "validation class 2 rows": gated_rows,
        "rows in the intersection with the truth in both lists": per_row.height,
        "candidates per row, median": float(
            frame.group_by("row").len()["len"].median()
        ),
        "fold weights (gated, head)": weights,
    }
    for name, mask in (
        ("all", pl.lit(True)),
        ("novel", pl.col("novel")),
        ("novel undocumented", pl.col("novel") & ~pl.col("documented")),
    ):
        part = per_row.filter(mask)
        report[name] = {
            "rows": part.height,
            **{
                arm: round(float(part[arm].mean()), 4)
                for arm in ("gated", "head", "combined")
            },
        }
    cli.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    CliApp.run(StackingCLI)
