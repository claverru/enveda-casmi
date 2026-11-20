import os
from pathlib import Path

import numpy as np
import polars as pl

from scripts.adhoc import probe_gbdt_class2 as probe

SOURCE = Path("outputs/experiments/gbdt-class2")
OUTPUT = Path("outputs/experiments/gbdt-iceberg")
ICEBERG = (
    "iceberg_entropy",
    "iceberg_cosine",
    "iceberg_predicted_matched",
    "iceberg_measured_explained",
    "iceberg_strong_absent",
)
ARMS = ("s15", "gbdt_all", "gbdt_iceberg")


def rank_fraction(values: pl.Expr) -> pl.Expr:
    return (values.rank("ordinal", descending=True).over("row") - 1) / (
        pl.len().over("row") - 1
    ).clip(1)


def iceberg_columns(frame: pl.DataFrame, iceberg: pl.DataFrame) -> np.ndarray:
    joined = frame.select("row", "key").join(
        iceberg, on=["row", "key"], how="left", maintain_order="left"
    )
    present = pl.col("iceberg_entropy").is_not_null()
    expressions = [present.cast(pl.Float32).alias("iceberg_present")]
    for name in ICEBERG:
        value = pl.col(name).fill_null(0.0)
        expressions.append(value.alias(name))
    entropy = pl.col("iceberg_entropy").fill_null(0.0)
    expressions += [
        rank_fraction(entropy).alias("iceberg_entropy_rank"),
        (entropy - entropy.max().over("row")).alias("iceberg_entropy_gap"),
    ]
    return joined.select(expressions).to_numpy().astype(np.float32)


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    for name in ("table-plain.parquet", "table-pool.parquet"):
        target = OUTPUT / name
        if not target.exists():
            os.link(SOURCE / name, target)
    keys = pl.read_parquet(
        SOURCE / "table-candidates.parquet",
        columns=["row", "molecule", "key", "smiles"],
    )
    iceberg = (
        keys.join(
            pl.read_parquet("outputs/experiments/iceberg-heads/heads-pool.parquet"),
            on=["molecule", "smiles"],
        )
        .select("row", "key", *ICEBERG)
        .unique(["row", "key"])
    )
    original = probe.inputs_of

    def extended(frame: pl.DataFrame) -> np.ndarray:
        return np.hstack([original(frame), iceberg_columns(frame, iceberg)])

    probe.inputs_of = extended
    fit = probe.open_scores

    def open_scores(cli, worlds, arm):
        if arm == "gbdt_all":
            width = len(probe.INPUTS)
            trimmed = {
                name: world | {"inputs": world["inputs"][:, :width]}
                for name, world in worlds.items()
            }
            return fit(cli, trimmed, arm)
        return fit(cli, worlds, "gbdt_all")

    probe.open_scores = open_scores
    probe.ARMS = ARMS
    cli = probe.GbdtCLI.model_construct(
        **(
            probe.GbdtCLI.model_construct().model_dump()
            | {"stage": "scorer", "output": OUTPUT, "workers": 4}
        )
    )
    probe.scorer_stage(cli)


if __name__ == "__main__":
    main()
