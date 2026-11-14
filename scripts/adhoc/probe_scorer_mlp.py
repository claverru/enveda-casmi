from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments
from scripts.tools.fit_candidate_scorer import CLASSES, FOLDS, GUESSES, fit

HIDDEN = 64
EPOCHS = 300
RATE = 3e-3
DECAY = 1e-4
THREADS = 4


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Linear against non-linear candidate scorer, CPU only, on "
            "the tables of probe_candidate_tables.py: the same conditional logit with a "
            "'none' option and class-prior row weights, fitted 5-fold by structure "
            "either linearly (fit_candidate_scorer) or as a one-hidden-layer MLP in "
            "torch (full-batch Adam); MRR@25 per simulated class and weighted"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    tables: Path = Field(description="tables.parquet of probe_candidate_tables.py")


def mlp_fit(inputs, rows, labels, row_weights) -> torch.nn.Module:
    torch.manual_seed(0)
    network = torch.nn.Sequential(
        torch.nn.Linear(inputs.shape[1], HIDDEN),
        torch.nn.GELU(),
        torch.nn.Linear(HIDDEN, 1),
    )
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
        log_totals = totals.log() + peaks
        picked = torch.zeros(count).index_add(0, groups, scores * target)
        chosen = torch.where(found > 0, picked, null)
        loss = ((log_totals - chosen) * weights).sum() / weights.sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return network


def reciprocal_means(frame, scores) -> list[float]:
    ranked = (
        frame.with_columns(score=pl.Series(scores))
        .with_columns(
            place=pl.col("score").rank("ordinal", descending=True).over("row")
        )
        .group_by("row")
        .agg(
            pl.col("class").first(),
            pl.when(pl.col("truth") & (pl.col("place") <= GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias("reciprocal"),
        )
    )
    return [
        ranked.filter(pl.col("class") == name)["reciprocal"].mean() for name in CLASSES
    ]


def main() -> None:
    from enveda_casmi.inference.ranking import FEATURES
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    frame = pl.read_parquet(args.tables).sort("row")
    names = [name for name in FEATURES if name in frame.columns]
    inputs = frame.select(names).to_numpy().astype(np.float64)
    rows = frame["row"].to_numpy()
    labels = frame["truth"].to_numpy().astype(np.float64)
    per_row = frame.group_by("row", maintain_order=True).agg(
        pl.col("class").first(), pl.col("structure").first()
    )
    classes = np.array([CLASSES.index(name) for name in per_row["class"]])
    prior = np.array([0.22, 0.325, 0.455])
    shares = np.bincount(classes, minlength=len(CLASSES)) / len(classes)
    row_weights = (prior / shares)[classes]
    row_folds = (
        np.unique(per_row["structure"].to_numpy(), return_inverse=True)[1] % FOLDS
    )
    position = {row: index for index, row in enumerate(per_row["row"].to_list())}
    folds = row_folds[[position[row] for row in rows.tolist()]]
    linear, nonlinear = np.zeros(len(inputs)), np.zeros(len(inputs))
    for fold in range(FOLDS):
        train, held = folds != fold, folds == fold
        mean, scale = inputs[train].mean(0), inputs[train].std(0) + 1e-9
        scaled_train, scaled_held = (
            (inputs[train] - mean) / scale,
            (inputs[held] - mean) / scale,
        )
        weights, _ = fit(
            scaled_train, rows[train], labels[train], row_weights[row_folds != fold]
        )
        linear[held] = scaled_held @ weights
        network = mlp_fit(
            scaled_train, rows[train], labels[train], row_weights[row_folds != fold]
        )
        with torch.no_grad():
            nonlinear[held] = (
                network(torch.from_numpy(scaled_held).float()).squeeze(1).numpy()
            )
    lines = [
        "# Linear against MLP candidate scorer",
        "",
        f"tables {args.tables}; {len(names)} features; prior {prior.tolist()}",
        "",
        "| Scorer | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ |",
        "|---|---|---|---|---|",
    ]
    for name, scores in (("linear", linear), ("MLP", nonlinear)):
        means = reciprocal_means(frame, scores)
        lines.append(
            f"| {name} | "
            + " | ".join(f"{value:.4f}" for value in means)
            + f" | **{float(np.dot(prior, means)):.4f}** |"
        )
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
