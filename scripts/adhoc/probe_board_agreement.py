from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import STRUCTURES
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES, board_like_mrr
from enveda_casmi.inference.ranking import FEATURES, GAP_BASES
from scripts.adhoc.probe_candidate_tables import realistic_priors
from scripts.tools.fit_candidate_scorer import BOARD_WEIGHT, THREADS, cross_validated

RECIPES = {
    "plain": ([name for name in FEATURES if not name.endswith("_gap")], 1.0),
    "board": (list(FEATURES), BOARD_WEIGHT),
}


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Local score of each submission on one footing, CPU only: for "
            "each pair of validation tables and scorer recipe (plain: the features "
            "before the gap-to-best columns, no board weighting; board: the current "
            "fit), the 5-fold cross-validated linear scorer's MRR@25 per class, "
            "weighted and board-like, with de novo-only truths of classes 2 and 3 given "
            "the unknown priors they have at test (realistic_priors)"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    labels: tuple[str, ...] = Field(description="One label per submission")
    tables: tuple[Path, ...] = Field(description="tables.parquet per submission")
    recipes: tuple[str, ...] = Field(description="plain or board, per submission")
    restrict: Path | None = Field(
        default=None,
        description="held.parquet (metric_key, ingest_lib): score only rows of these "
        "molecules",
    )
    structure_caches: tuple[Path, ...] = Field(
        default=(),
        description="With --restrict: the structures cache each table's structure ids "
        "refer to",
    )


def with_gaps(frame: pl.DataFrame) -> pl.DataFrame:
    missing = [name for name in GAP_BASES if f"{name}_gap" not in frame.columns]
    return frame.with_columns(
        (pl.col(name) - pl.col(name).max().over("row")).alias(f"{name}_gap")
        for name in missing
    )


def kept_rows(frame: pl.DataFrame, cache: Path, restrict: Path) -> pl.DataFrame:
    keys = pl.read_parquet(cache / STRUCTURES, columns=["metric_key"]).with_row_index(
        "structure"
    )
    return (
        frame.select("row", "structure", "library")
        .unique("row")
        .with_columns(pl.col("structure").cast(pl.UInt32))
        .join(keys, on="structure")
        .join(
            pl.read_parquet(restrict),
            left_on=["metric_key", "library"],
            right_on=["metric_key", "ingest_lib"],
        )
        .select("row")
    )


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    lines = [
        "# Local score per submission",
        "",
        "| Submission | tables | recipe | rows | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    caches = args.structure_caches or (config.structures_dir,) * len(args.tables)
    for label, path, recipe, cache in zip(
        args.labels, args.tables, args.recipes, caches, strict=True
    ):
        names, weight = RECIPES[recipe]
        frame = with_gaps(realistic_priors(pl.read_parquet(path))).sort("row")
        inputs = frame.select(names).to_numpy().astype(np.float64)
        ranks = cross_validated(frame, inputs, CLASS_PRIOR, weight)
        if args.restrict is not None:
            ranks = ranks.join(kept_rows(frame, cache, args.restrict), on="row")
        means = [
            ranks.filter(pl.col("class") == name)["reciprocal"].mean()
            for name in CLASSES
        ]
        values = [
            *means,
            float(np.dot(CLASS_PRIOR, means)),
            board_like_mrr(ranks, "reciprocal"),
        ]
        lines.append(
            f"| {label} | `{path.parent.name}` | {recipe} | {ranks.height} | "
            + " | ".join(f"{value:.3f}" for value in values)
            + " |"
        )
        print(lines[-1], flush=True)
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
