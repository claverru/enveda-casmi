import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc.probe_forward_rerank import (
    DEPTH,
    FOLDS,
    combined,
    fit_linear,
    fused,
    ranks,
    summary,
)
from scripts.tools.fit_candidate_scorer import THREADS

PINNED = 1e9


class GuardsCLI(CLISettings):
    model_config = describe(
        "Does guarding the spectral-library leader recover the GLACIER rerank's "
        "losses? CPU, levers code copy on PYTHONPATH, from the cached output of "
        "probe_forward_rerank.py (same molecules outside MassSpecGym's training "
        "fold, same 5 folds, depth 25, all its adducts): (a) the rerank as fitted; "
        "(b) matched-regime rows (best spectral cosine at the gate or above) kept in "
        "scorer order; (c) the scorer's top-1 pinned on matched-regime rows, the rest "
        "reranked. Prints board-like, per-class and all-row weighted MRR@25 and the "
        "matched-regime rows and molecules whose top-1 changes; writes guards.json"
    )

    run: Path = Field(description="Output folder of probe_forward_rerank.py")
    adducts: tuple[str, ...] = Field(
        default=("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"),
        description="Adduct subset of the fused statistics",
    )

    def cli_cmd(self) -> None:
        run(self)


def guarded(frame: pl.DataFrame, weights: dict, variant: str) -> pl.DataFrame:
    found = fused(frame, DEPTH, weights)
    matched = pl.col("regime") == "matched"
    if variant == "matched kept":
        return found.with_columns(
            fused=pl.when(matched).then(pl.col("score")).otherwise(pl.col("fused"))
        )
    if variant == "top-1 pinned":
        return found.with_columns(
            fused=pl.when(matched & (pl.col("place") == 1))
            .then(pl.lit(PINNED))
            .otherwise(pl.col("fused"))
        )
    return found


def top_changes(frame: pl.DataFrame) -> dict:
    tops = (
        frame.filter(pl.col("regime") == "matched")
        .with_columns(new=pl.col("fused").rank("ordinal", descending=True).over("row"))
        .group_by("row")
        .agg(
            pl.col("structure", "library").first(),
            changed=(pl.col("place") == 1).arg_max() != (pl.col("new") == 1).arg_max(),
        )
    )
    return {
        "matched_rows": tops.height,
        "matched_rows_top1_changed": int(tops["changed"].sum()),
        "matched_molecules": tops.select("structure", "library").unique().height,
        "matched_molecules_top1_changed": tops.filter(pl.col("changed"))
        .select("structure", "library")
        .unique()
        .height,
    }


def run(cli: GuardsCLI) -> None:
    torch.set_num_threads(THREADS)
    scored = pl.read_parquet(cli.run / "scored.parquet")
    outside = pl.read_parquet(cli.run / "molecules.parquet").filter(
        ~pl.col("msg_train").fill_null(False)
    )
    candidates = pl.read_parquet(cli.run / "candidates.parquet")
    structures = scored["structure"].unique().sort().to_numpy()
    fold_of = dict(
        zip(
            structures.tolist(),
            (np.arange(len(structures)) % FOLDS).tolist(),
            strict=True,
        )
    )
    frame = (
        scored.join(outside.select("structure", "library"), on=["structure", "library"])
        .with_columns(
            place=pl.col("score").rank("ordinal", descending=True).over("row"),
            fold=pl.col("structure").replace_strict(fold_of, return_dtype=pl.Int64),
        )
        .join(combined(candidates, list(cli.adducts)), on=["row", "key"], how="left")
    )
    molecules = frame.group_by("structure", "library").agg(
        matched=(pl.col("regime") == "matched").any()
    )
    report = {
        "molecules": molecules.height,
        "matched_molecules": int(molecules["matched"].sum()),
        "before": summary(ranks(frame, "score"), "reciprocal"),
    }
    weights = [
        fit_linear(frame.filter(pl.col("fold") != fold), DEPTH) for fold in range(FOLDS)
    ]
    for variant in ("as fitted", "matched kept", "top-1 pinned"):
        held = [
            guarded(frame.filter(pl.col("fold") == fold), weights[fold], variant)
            for fold in range(FOLDS)
        ]
        joined = pl.concat(held)
        report[variant] = summary(ranks(joined, "fused"), "reciprocal") | top_changes(
            joined
        )
        print(variant, json.dumps(report[variant]), flush=True)
    (cli.run / "guards.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    CliApp.run(GuardsCLI)
