from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import ATOM_OFFSETS, STRUCTURES
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES, board_like_mrr
from enveda_casmi.inference.ranking import FEATURES
from enveda_casmi.inference.retrieval import RETRIEVAL
from scripts.tools.fit_candidate_scorer import THREADS, cross_validated


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "What the graphless retrieval rows add to the candidate "
            "scorer, CPU only: on validation tables of probe_candidate_tables.py, the "
            "5-fold cross-validated linear scorer with every candidate against the same "
            "tables without the candidates whose key is a graphless labelled structure "
            "or a pool retrieval row (their truths become misses); MRR@25 per simulated "
            "class, weighted and board-like, and how many truths are new keys"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    tables: Path = Field(description="Validation tables.parquet")


def new_keys(config) -> pl.Series:
    labelled = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key"]
    )["metric_key"]
    graphless = np.diff(np.load(config.structures_dir / ATOM_OFFSETS)) == 0
    extension = pl.read_parquet(
        config.pretraining_dir / RETRIEVAL / STRUCTURES, columns=["metric_key"]
    )["metric_key"]
    return pl.concat([labelled.filter(pl.Series(graphless)), extension]).unique()


def summary(ranks: pl.DataFrame) -> list[float]:
    means = [
        ranks.filter(pl.col("class") == name)["reciprocal"].mean() for name in CLASSES
    ]
    return [
        *means,
        float(np.dot(CLASS_PRIOR, means)),
        board_like_mrr(ranks, "reciprocal"),
    ]


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    frame = pl.read_parquet(args.tables).sort("row")
    fresh = frame["key"].is_in(new_keys(config).implode())
    truths = frame.filter(pl.col("truth") & fresh).group_by("class").len().sort("class")
    every = frame.select("row", "class", "novel", "documented", "structure").unique(
        "row"
    )
    lines = [
        "# Graphless retrieval rows",
        "",
        f"tables {args.tables}; candidates with a new key {int(fresh.sum()):,} of "
        f"{frame.height:,}; truths that are new keys: "
        + ", ".join(f"{name} {count}" for name, count in truths.iter_rows()),
        "",
        "| Candidates | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |",
        "|---|---|---|---|---|---|",
    ]
    for label, part in (
        ("with retrieval rows", frame),
        ("without", frame.filter(~fresh)),
    ):
        inputs = part.select(FEATURES).to_numpy().astype(np.float64)
        ranks = cross_validated(part, inputs, CLASS_PRIOR)
        ranks = every.join(
            ranks.select("row", "reciprocal"), on="row", how="left"
        ).with_columns(pl.col("reciprocal").fill_null(0.0))
        lines.append(
            f"| {label} | "
            + " | ".join(f"{value:.3f}" for value in summary(ranks))
            + " |"
        )
        print(lines[-1], flush=True)
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
