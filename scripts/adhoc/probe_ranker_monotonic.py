from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg
from torch import nn

from enveda_casmi.config import load_config, parse_experiment_arguments
from scripts.adhoc.probe_ranker_architectures import (
    CLASSES,
    PRIOR,
    THREADS,
    mlp,
    reciprocal,
    scored,
    train,
)

MONOTONE = ("spectral_cosine", "leader_cosine")


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Monotonic spectral evidence in the candidate ranker, on the "
            "GPU: fits on validation tables (probe_candidate_tables.py) and scores on "
            "evaluation tables (probe_eval_tables.py, several): the MLP 64 ranker, the "
            "linear ranker, an MLP 64 whose spectral cosines enter only through a "
            "non-negative linear term (monotone), and the MLP 64 trained with class-1 "
            "rows duplicated at a perfect spectral match (augmented)"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    tables: Path = Field(description="Validation tables.parquet")
    evaluations: tuple[Path, ...] = Field(description="Evaluation tables.parquet files")


class Monotone(nn.Module):
    def __init__(self, width: int, monotone: list[int]):
        super().__init__()
        self.monotone = monotone
        self.free = [index for index in range(width) if index not in monotone]
        self.network = mlp(len(self.free), 64, 1)
        self.weights = nn.Parameter(torch.zeros(len(monotone)))

    def forward(self, inputs):
        positive = nn.functional.softplus(self.weights)
        return self.network(inputs[:, self.free]) + (
            inputs[:, self.monotone] * positive
        ).sum(1, keepdim=True)


def augmented(frame: pl.DataFrame) -> pl.DataFrame:
    copies = frame.filter(pl.col("class") == "class 1").with_columns(
        row=pl.col("row") + int(frame["row"].max()) + 1
    )
    truth = pl.col("truth")
    copies = copies.with_columns(
        spectral_cosine=pl.when(truth).then(1.0).otherwise(pl.col("spectral_cosine")),
        spectral_top=pl.lit(1.0),
        spectral_leader=truth.cast(pl.Float64),
        leader_cosine=truth.cast(pl.Float64),
        in_spectral=pl.when(truth).then(1.0).otherwise(pl.col("in_spectral")),
        spectral_reciprocal=pl.when(truth)
        .then(1.0)
        .otherwise(pl.col("spectral_reciprocal")),
    )
    copies = copies.with_columns(
        spectral_gap=pl.when(pl.col("in_spectral") > 0)
        .then(pl.col("spectral_cosine") - 1.0)
        .otherwise(-2.0),
        leader_margin=pl.when(truth)
        .then(1.0 - pl.col("spectral_cosine").filter(~truth).max().over("row"))
        .otherwise(0.0),
    )
    return pl.concat([frame, copies.select(frame.columns)])


def main() -> None:
    from enveda_casmi.inference.ranking import FEATURES
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    names = list(FEATURES)
    monotone = [names.index(name) for name in MONOTONE]
    base = pl.read_parquet(args.tables).sort("row")
    evaluations = {
        path.parent.name: pl.read_parquet(path).sort("molecule_id")
        for path in args.evaluations
    }
    variants = {
        "MLP 64": (base, lambda: mlp(len(names), 64, 1)),
        "linear": (base, lambda: mlp(len(names), 0, 0)),
        "monotone MLP 64": (base, lambda: Monotone(len(names), monotone)),
        "augmented MLP 64": (
            augmented(base).sort("row"),
            lambda: mlp(len(names), 64, 1),
        ),
    }
    lines = [
        "# Monotonic spectral evidence",
        "",
        f"validation {args.tables}",
        "",
        "| Ranker | " + " | ".join(f"{name} ↑" for name in evaluations) + " |",
        "|---|" + "---|" * len(evaluations),
    ]
    for label, (frame, build) in variants.items():
        classes = np.array(
            [
                CLASSES.index(name)
                for name in frame.group_by("row", maintain_order=True).agg(
                    pl.col("class").first()
                )["class"]
            ]
        )
        weights = (PRIOR / (np.bincount(classes, minlength=3) / len(classes)))[classes]
        inputs = frame.select(names).to_numpy().astype(np.float64)
        mean, scale = inputs.mean(0), inputs.std(0) + 1e-9
        network = train(
            build(),
            (inputs - mean) / scale,
            frame["row"].to_numpy(),
            frame["truth"].to_numpy().astype(np.float64),
            weights,
        )
        values = []
        for evaluation in evaluations.values():
            tested = evaluation.select(names).to_numpy().astype(np.float64)
            ranks = reciprocal(
                evaluation, scored(network, (tested - mean) / scale), "molecule_id"
            )
            values.append(f"{ranks['rr'].mean():.3f}")
        lines.append(f"| {label} | " + " | ".join(values) + " |")
        print(lines[-1], flush=True)
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
