import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import board_like_mrr
from enveda_casmi.inference.ranking import FEATURES, CandidateScorer

EPOCHS = 300
RATE = 3e-3
DECAY = 1e-4
SEED = 0
THREADS = 4
FOLDS = 5
GUESSES = 25
CLASSES = ("class 1", "class 2", "class 3")
BOARD_WEIGHT = 10.0


class FitCLI(CLISettings):
    model_config = describe(
        "Fit the candidate scorer used by predict.py: a linear score per candidate, "
        "trained as a conditional logit over each row's candidates and a 'none of "
        "these' option, on the tables.parquet of "
        "probe_candidate_tables.py, rows weighted to an expected class prior, board-like "
        "rows (novel, class-2 truths undocumented) ten times the others within a class; "
        "prints its "
        "5-fold (by structure) MRR@25 per simulated class, weighted and board-like "
        "(novel molecules, class 2 with undocumented truths), and writes the "
        "weights and standardisation as JSON"
    )

    tables: Path = Field(description="tables.parquet of probe_candidate_tables.py")
    output: Path = Field(description="JSON file to write")
    class_prior: tuple[float, float, float] = Field(
        default=(0.22, 0.325, 0.455),
        description="Expected test share of classes 1, 2 and 3",
    )
    excluded: tuple[str, ...] = Field(
        default=(), description="Features held at zero, to measure their contribution"
    )

    def cli_cmd(self) -> None:
        run(self)


def standardise(inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return inputs.mean(axis=0), inputs.std(axis=0) + 1e-9


def fit(inputs, rows, labels, row_weights) -> torch.nn.Module:
    torch.manual_seed(SEED)
    network = torch.nn.Linear(inputs.shape[1], 1, bias=False)
    null = torch.nn.Parameter(torch.zeros(()))
    optimiser = torch.optim.AdamW(
        [*network.parameters(), null], lr=RATE, weight_decay=DECAY
    )
    features = torch.from_numpy(inputs).float()
    groups = torch.from_numpy(np.unique(rows, return_inverse=True)[1]).long()
    count = int(groups.max()) + 1
    target = torch.from_numpy(labels).float()
    found = torch.zeros(count).index_add_(0, groups, target)
    weights = torch.from_numpy(row_weights).float()
    for _ in range(EPOCHS):
        scores = network(features).squeeze(1)
        peaks = torch.full((count,), -1e9).scatter_reduce(
            0, groups, scores.detach(), "amax"
        )
        peaks = torch.maximum(peaks, null.detach())
        exps = (scores - peaks[groups]).exp()
        totals = torch.zeros(count).index_add(0, groups, exps) + (null - peaks).exp()
        picked = torch.zeros(count).index_add(0, groups, scores * target)
        chosen = torch.where(found > 0, picked, null)
        loss = ((totals.log() + peaks - chosen) * weights).sum() / weights.sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return network


def network_scores(network: torch.nn.Module, inputs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return network(torch.from_numpy(inputs).float()).squeeze(1).numpy()


def reciprocal_ranks(frame: pl.DataFrame, scores: np.ndarray) -> pl.DataFrame:
    return (
        frame.with_columns(score=pl.Series(scores))
        .with_columns(
            place=pl.col("score").rank("ordinal", descending=True).over("row")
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


def row_weights(
    frame: pl.DataFrame, class_prior, board_weight: float = BOARD_WEIGHT
) -> np.ndarray:
    per_row = frame.group_by("row", maintain_order=True).agg(
        pl.col("class", "novel", "documented").first()
    )
    classes = np.array([CLASSES.index(name) for name in per_row["class"]])
    board = (
        per_row["novel"] & ((per_row["class"] != "class 2") | ~per_row["documented"])
    ).to_numpy()
    emphasis = np.where(board, board_weight, 1.0)
    totals = np.bincount(classes, weights=emphasis, minlength=len(CLASSES))
    return np.array(class_prior)[classes] * len(classes) * emphasis / totals[classes]


def cross_validated(
    frame: pl.DataFrame,
    inputs: np.ndarray,
    class_prior,
    board_weight: float = BOARD_WEIGHT,
) -> pl.DataFrame:
    rows = frame["row"].to_numpy()
    labels = frame["truth"].to_numpy().astype(np.float64)
    per_row = frame.group_by("row", maintain_order=True).agg(
        pl.col("structure").first()
    )
    weights = row_weights(frame, class_prior, board_weight)
    row_folds = (
        np.unique(per_row["structure"].to_numpy(), return_inverse=True)[1] % FOLDS
    )
    position = {row: index for index, row in enumerate(per_row["row"].to_list())}
    candidate_folds = row_folds[[position[row] for row in rows.tolist()]]
    scores = np.zeros(len(inputs))
    for fold in range(FOLDS):
        train, held = candidate_folds != fold, candidate_folds == fold
        mean, scale = standardise(inputs[train])
        network = fit(
            (inputs[train] - mean) / scale,
            rows[train],
            labels[train],
            weights[row_folds != fold],
        )
        scores[held] = network_scores(network, (inputs[held] - mean) / scale)
    return reciprocal_ranks(frame, scores)


def run(cli: FitCLI) -> None:
    torch.set_num_threads(THREADS)
    frame = pl.read_parquet(cli.tables).sort("row")
    inputs = frame.select(FEATURES).to_numpy().astype(np.float64)
    for name in cli.excluded:
        inputs[:, FEATURES.index(name)] = 0.0
    rows = frame["row"].to_numpy()
    labels = frame["truth"].to_numpy().astype(np.float64)
    ranks = cross_validated(frame, inputs, cli.class_prior)
    means = [
        ranks.filter(pl.col("class") == name)["reciprocal"].mean() for name in CLASSES
    ]
    print(
        json.dumps(
            {
                "cross_validated_mrr25": dict(zip(CLASSES, means, strict=True)),
                "weighted": float(np.dot(cli.class_prior, means)),
                "board_like": board_like_mrr(ranks, "reciprocal"),
            }
        )
    )
    mean, scale = standardise(inputs)
    network = fit(
        (inputs - mean) / scale, rows, labels, row_weights(frame, cli.class_prior)
    )
    values = {
        "features": list(FEATURES),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": network.weight.detach()[0].tolist(),
        "class_prior": list(cli.class_prior),
        "excluded": list(cli.excluded),
    }
    CandidateScorer.from_values(values)
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    cli.output.write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    CliApp.run(FitCLI)
