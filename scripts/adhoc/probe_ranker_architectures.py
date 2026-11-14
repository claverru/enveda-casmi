from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from torch import nn

from enveda_casmi.config import load_config, parse_experiment_arguments

CLASSES = ("class 1", "class 2", "class 3")
PRIOR = np.array([0.22, 0.325, 0.455])
FOLDS = 5
GUESSES = 25
EPOCHS = 300
RATE = 3e-3
DECAY = 1e-4
THREADS = 4
DEVICE = torch.device("cuda")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Linear against MLP 64 rankers, on the GPU: fits listwise rankers "
            "(softmax over a molecule's candidates and a 'none' option, class-prior row "
            "weights) on validation tables of probe_candidate_tables.py, optionally with "
            "training-molecule tables added to the fit, and scores them 5-fold by structure "
            "on validation and on an evaluation set's tables (probe_eval_tables.py). The "
            "cross network, two-tower and larger MLPs were measured and dropped on "
            "2026-11-11"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    tables: Path = Field(description="Validation tables.parquet")
    masked: tuple[str, ...] = Field(
        default=(),
        description="Features set to their validation mean on the training-molecule "
        "rows, so only validation rows teach them",
    )
    extra: Path | None = Field(
        default=None,
        description="Training-molecule tables.parquet added to the fit (not to the "
        "cross-validated score)",
    )
    evaluation: Path = Field(description="Evaluation tables.parquet")


def mlp(width: int, hidden: int, depth: int) -> nn.Module:
    layers, size = [], width
    for _ in range(depth):
        layers += [nn.Linear(size, hidden), nn.GELU()]
        size = hidden
    layers.append(nn.Linear(size, 1, bias=False))
    return nn.Sequential(*layers)


def train(network, inputs, rows, labels, row_weights):
    torch.manual_seed(0)
    network = network.to(DEVICE)
    for parameter in network.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)
    null = nn.Parameter(torch.zeros((), device=DEVICE))
    optimiser = torch.optim.AdamW(
        [*network.parameters(), null], lr=RATE, weight_decay=DECAY
    )
    features = torch.from_numpy(inputs).float().to(DEVICE)
    groups = torch.from_numpy(np.unique(rows, return_inverse=True)[1]).long().to(DEVICE)
    count = int(groups.max()) + 1
    target = torch.from_numpy(labels).float().to(DEVICE)
    found = torch.zeros(count, device=DEVICE).index_add_(0, groups, target)
    weights = torch.from_numpy(row_weights).float().to(DEVICE)
    for _ in range(EPOCHS):
        scores = network(features).squeeze(1)
        peaks = torch.full((count,), -1e9, device=DEVICE).scatter_reduce(
            0, groups, scores.detach(), "amax"
        )
        peaks = torch.maximum(peaks, null.detach())
        exps = (scores - peaks[groups]).exp()
        totals = (
            torch.zeros(count, device=DEVICE).index_add(0, groups, exps)
            + (null - peaks).exp()
        )
        picked = torch.zeros(count, device=DEVICE).index_add(0, groups, scores * target)
        chosen = torch.where(found > 0, picked, null)
        loss = ((totals.log() + peaks - chosen) * weights).sum() / weights.sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return network


def scored(network, inputs) -> np.ndarray:
    with torch.no_grad():
        return (
            network(torch.from_numpy(inputs).float().to(DEVICE))
            .squeeze(1)
            .cpu()
            .numpy()
        )


def reciprocal(frame: pl.DataFrame, scores: np.ndarray, group: str) -> pl.DataFrame:
    return (
        frame.with_columns(score=pl.Series(scores))
        .with_columns(
            place=pl.col("score").rank("ordinal", descending=True).over(group)
        )
        .group_by(group)
        .agg(
            pl.all().exclude("score", "place").first(),
            pl.when(pl.col("truth") & (pl.col("place") <= GUESSES))
            .then(1 / pl.col("place"))
            .otherwise(0.0)
            .max()
            .alias("rr"),
        )
    )


def main() -> None:
    from enveda_casmi.inference.ranking import FEATURES
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    validation = pl.read_parquet(args.tables).sort("row")
    evaluation = pl.read_parquet(args.evaluation).sort("molecule_id")
    per_row = validation.group_by("row", maintain_order=True).agg(
        pl.col("class").first(), pl.col("structure").first()
    )
    classes = np.array([CLASSES.index(name) for name in per_row["class"]])
    extra = (
        None
        if args.extra is None
        else pl.read_parquet(args.extra)
        .with_columns(row=pl.col("row") + int(validation["row"].max()) + 1)
        .sort("row")
    )
    extra_classes = (
        np.zeros(0, dtype=np.int64)
        if extra is None
        else np.array(
            [
                CLASSES.index(name)
                for name in extra.group_by("row", maintain_order=True).agg(
                    pl.col("class").first()
                )["class"]
            ]
        )
    )
    every = np.concatenate([classes, extra_classes])
    shares = np.bincount(every, minlength=3) / len(every)
    row_weights = (PRIOR / shares)[classes]
    extra_weights = (PRIOR / shares)[extra_classes]
    row_folds = (
        np.unique(per_row["structure"].to_numpy(), return_inverse=True)[1] % FOLDS
    )
    position = {row: index for index, row in enumerate(per_row["row"].to_list())}
    rows = validation["row"].to_numpy()
    folds = row_folds[[position[row] for row in rows.tolist()]]
    labels = validation["truth"].to_numpy().astype(np.float64)
    feature_sets = {"inference": list(FEATURES)}
    lines = [
        "# Ranker architectures",
        "",
        (
            f"validation {args.tables}; extra {args.extra}; evaluation "
            f"{args.evaluation}; masked {list(args.masked)}; prior {PRIOR.tolist()}"
        ),
        "",
        "| Features | ranker | validation class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | evaluation all ↑ | evaluation by group |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for set_name, names in feature_sets.items():
        width = len(names)
        builders = {
            "linear": (mlp, (width, 0, 0)),
            "MLP 64": (mlp, (width, 64, 1)),
        }
        inputs = validation.select(names).to_numpy().astype(np.float64)
        tested = evaluation.select(names).to_numpy().astype(np.float64)
        extra_inputs = (
            np.zeros((0, len(names)))
            if extra is None
            else extra.select(names).to_numpy().astype(np.float64)
        )
        for name in args.masked:
            extra_inputs[:, names.index(name)] = inputs[:, names.index(name)].mean()
        extra_rows = (
            np.zeros(0, dtype=np.int64) if extra is None else extra["row"].to_numpy()
        )
        extra_labels = (
            np.zeros(0)
            if extra is None
            else extra["truth"].to_numpy().astype(np.float64)
        )
        for ranker, (build, settings) in builders.items():
            scores = np.zeros(len(inputs))
            for fold in range(FOLDS):
                fitted, held = folds != fold, folds == fold
                fit_inputs = np.concatenate([inputs[fitted], extra_inputs])
                mean, scale = fit_inputs.mean(0), fit_inputs.std(0) + 1e-9
                network = train(
                    build(*settings),
                    (fit_inputs - mean) / scale,
                    np.concatenate([rows[fitted], extra_rows]),
                    np.concatenate([labels[fitted], extra_labels]),
                    np.concatenate([row_weights[row_folds != fold], extra_weights]),
                )
                scores[held] = scored(network, (inputs[held] - mean) / scale)
            ranks = reciprocal(validation, scores, "row")
            means = [
                ranks.filter(pl.col("class") == name)["rr"].mean() for name in CLASSES
            ]
            fit_inputs = np.concatenate([inputs, extra_inputs])
            mean, scale = fit_inputs.mean(0), fit_inputs.std(0) + 1e-9
            network = train(
                build(*settings),
                (fit_inputs - mean) / scale,
                np.concatenate([rows, extra_rows]),
                np.concatenate([labels, extra_labels]),
                np.concatenate([row_weights, extra_weights]),
            )
            tested_ranks = reciprocal(
                evaluation, scored(network, (tested - mean) / scale), "molecule_id"
            )
            groups = (
                tested_ranks.group_by("source", "group")
                .agg(pl.col("rr").mean())
                .sort("source", "group")
            )
            detail = ", ".join(
                f"{a.split(',')[0]} {b.split(' ')[0]} {value:.2f}"
                for a, b, value in groups.iter_rows()
            )
            lines.append(
                f"| {set_name} | {ranker} | "
                + " | ".join(f"{value:.3f}" for value in means)
                + f" | {float(np.dot(PRIOR, means)):.3f} | **{tested_ranks['rr'].mean():.3f}** | {detail} |"
            )
            print(lines[-1], flush=True)
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)


if __name__ == "__main__":
    main()
