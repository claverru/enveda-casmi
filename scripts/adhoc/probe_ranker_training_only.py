from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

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


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Ranker fitted on training molecules only, so validation stays "
            "held out: linear and MLP 64 listwise rankers fitted on the training-molecule "
            "tables of probe_candidate_tables.py --queries (no de novo features in "
            "them), scored on the whole fold-0 validation tables (per simulated class "
            "and mix-weighted) and on an evaluation set's tables"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    training: Path = Field(description="Training-molecule tables.parquet")
    validation_tables: Path = Field(description="Validation tables.parquet")
    evaluation: Path = Field(description="Evaluation tables.parquet")


def main() -> None:
    from enveda_casmi.inference.ranking import FEATURES
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    training = pl.read_parquet(args.training).sort("row")
    validation = pl.read_parquet(args.validation_tables).sort("row")
    evaluation = pl.read_parquet(args.evaluation).sort("molecule_id")
    names = list(FEATURES)
    classes = np.array(
        [
            CLASSES.index(name)
            for name in training.group_by("row", maintain_order=True).agg(
                pl.col("class").first()
            )["class"]
        ]
    )
    weights = (PRIOR / (np.bincount(classes, minlength=3) / len(classes)))[classes]
    inputs = training.select(names).to_numpy().astype(np.float64)
    mean, scale = inputs.mean(0), inputs.std(0) + 1e-9
    lines = [
        "# Ranker fitted on training molecules only",
        "",
        (
            f"training {args.training}; validation {args.validation_tables}; evaluation "
            f"{args.evaluation}"
        ),
        "",
        "| Ranker | validation class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | evaluation all ↑ | evaluation by group |",
        "|---|---|---|---|---|---|---|",
    ]
    for ranker, settings in (
        ("linear", (len(names), 0, 0)),
        ("MLP 64", (len(names), 64, 1)),
    ):
        network = train(
            mlp(*settings),
            (inputs - mean) / scale,
            training["row"].to_numpy(),
            training["truth"].to_numpy().astype(np.float64),
            weights,
        )
        held = validation.select(names).to_numpy().astype(np.float64)
        ranks = reciprocal(validation, scored(network, (held - mean) / scale), "row")
        means = [ranks.filter(pl.col("class") == name)["rr"].mean() for name in CLASSES]
        tested = evaluation.select(names).to_numpy().astype(np.float64)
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
            f"| {ranker} | "
            + " | ".join(f"{value:.3f}" for value in means)
            + f" | {float(np.dot(PRIOR, means)):.3f} | **{tested_ranks['rr'].mean():.3f}** | {detail} |"
        )
        print(lines[-1], flush=True)
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
