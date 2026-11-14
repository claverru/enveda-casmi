import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES, board_like_mrr
from enveda_casmi.inference.ranking import FEATURES, GATE, MATCHED_NAMES
from scripts.adhoc.probe_board_agreement import with_gaps
from scripts.adhoc.probe_locked_ranker import fit_mlp, folded_scores
from scripts.tools.fit_candidate_scorer import (
    THREADS,
    fit,
    network_scores,
    reciprocal_ranks,
    row_weights,
    standardise,
)

EVIDENCE = "evidence_gap"
DRAWS = 2000
GUESSES = 25


class GateCLI(CLISettings):
    model_config = describe(
        "Does the fragment scorer's evidence add to the two-regime candidate scorer? "
        "CPU only, with the levers code copy on PYTHONPATH: joins scores.parquet of "
        "probe_fragment_scorer.py to validation tables with analogue columns as one "
        "feature (each candidate's score minus its row's best, unscored candidates at "
        "the row's lowest), and fits the scorer of fit_gated_scorer.py 5-fold by "
        "structure with and without it in the open regime (the matched regime "
        "unchanged). Prints per-class and board-like MRR@25 for both and the paired "
        "difference on board class-2 rows with a bootstrap interval over structures; "
        "with --reference also a third fit with a reference evidence (such as entropy "
        "similarity) in its place and the paired difference evidence minus reference; "
        "with --membership only the molecules outside MassSpecGym's training fold; "
        "with --evaluations and --evaluation-scores also the MRR@25 of both scorers, "
        "fitted on every validation row, on probe_eval_tables.py tables; writes "
        "report.json and ranks.parquet under --output"
    )

    tables: Path = Field(description="tables.parquet with the analogue columns")
    scores: Path = Field(description="scores.parquet of probe_fragment_scorer.py")
    output: Path = Field(description="Folder to write")
    reference: Path | None = Field(
        default=None,
        description="scores.parquet of a reference evidence, fitted as a third variant",
    )
    membership: Path | None = Field(
        default=None,
        description="Parquet of structure, library and msg_train; keeps the molecules "
        "outside MassSpecGym's training fold",
    )
    evaluations: tuple[Path, ...] = Field(
        default=(), description="Run folders of probe_eval_tables.py"
    )
    evaluation_scores: tuple[Path, ...] = Field(
        default=(),
        description="scores.parquet of probe_fragment_scorer.py per evaluation set",
    )
    seed: int = Field(default=20261101, description="Bootstrap seed")

    def cli_cmd(self) -> None:
        run(self)


def summary(ranks: pl.DataFrame) -> dict:
    means = [
        ranks.filter(pl.col("class") == name)["reciprocal"].mean() for name in CLASSES
    ]
    board = ranks.filter(
        pl.col("novel") & ((pl.col("class") != "class 2") | ~pl.col("documented"))
    )
    return {
        "classes": dict(zip(CLASSES, means, strict=True)),
        "weighted": float(np.dot(CLASS_PRIOR, means)),
        "board_like": board_like_mrr(ranks, "reciprocal"),
        "board_classes": {
            name: board.filter(pl.col("class") == name)["reciprocal"].mean()
            for name in CLASSES
        },
    }


def with_evidence(
    frame: pl.DataFrame, scores: pl.DataFrame, on, over, name: str = "evidence"
) -> pl.DataFrame:
    gap = f"{name}_gap"
    return (
        frame.join(scores.rename({"evidence": name}), on=on, how="left")
        .with_columns((pl.col(name) - pl.col(name).max().over(over)).alias(gap))
        .with_columns(
            pl.col(gap).fill_null(pl.col(gap).min().over(over)).fill_null(0.0)
        )
    )


def paired(first, second, structures, generator) -> dict:
    found = (
        first.join(second.select("row", other="reciprocal"), on="row")
        .join(structures, on="row")
        .filter(pl.col("class") == "class 2", pl.col("novel"), ~pl.col("documented"))
        .with_columns(difference=pl.col("other") - pl.col("reciprocal"))
    )
    by_structure = found.group_by("structure").agg(pl.col("difference").sum(), pl.len())
    differences = by_structure["difference"].to_numpy()
    counts = by_structure["len"].to_numpy()
    draws = generator.integers(0, len(differences), (DRAWS, len(differences)))
    boot = differences[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "rows": found.height,
        "difference": float(found["difference"].mean()),
        "interval": [float(value) for value in np.quantile(boot, [0.025, 0.975])],
    }


def fitted(frame: pl.DataFrame, names: list[str], fitter):
    inputs = frame.select(names).to_numpy().astype(np.float64)
    mean, scale = standardise(inputs)
    network = fitter(
        (inputs - mean) / scale,
        frame["row"].to_numpy(),
        frame["truth"].to_numpy().astype(np.float64),
        row_weights(frame, CLASS_PRIOR),
    )
    return lambda part: network_scores(
        network, (part.select(names).to_numpy().astype(np.float64) - mean) / scale
    )


def evaluation_mrr(frame: pl.DataFrame, molecules: int, matched, opened) -> dict:
    scores = np.where(
        frame["spectral_top"].to_numpy() >= GATE, matched(frame), opened(frame)
    )
    ranked = (
        frame.with_columns(score=pl.Series(scores))
        .with_columns(
            place=pl.col("score").rank("ordinal", descending=True).over("molecule_id")
        )
        .filter(pl.col("truth") & (pl.col("place") <= GUESSES))
        .group_by("molecule_id", "source")
        .agg((1 / pl.col("place")).max().alias("reciprocal"))
    )
    sizes = frame.select("molecule_id", "source").unique().group_by("source").len()
    by_source = (
        ranked.group_by("source")
        .agg(pl.col("reciprocal").sum())
        .join(sizes, on="source", how="right")
    )
    return {
        "mrr25": float(ranked["reciprocal"].sum() / molecules),
        "first": int((ranked["reciprocal"] == 1).sum()),
        "listed_by_source": {
            source: (total or 0.0) / count
            for source, total, count in zip(
                by_source["source"],
                by_source["reciprocal"],
                by_source["len"],
                strict=True,
            )
        },
    }


def run(cli: GateCLI) -> None:
    torch.set_num_threads(THREADS)
    cli.output.mkdir(parents=True, exist_ok=False)
    scores = pl.read_parquet(cli.scores).with_columns(
        pl.col("structure").cast(pl.Int32)
    )
    tables = with_gaps(pl.read_parquet(cli.tables))
    if cli.membership is not None:
        outside = pl.read_parquet(cli.membership).filter(~pl.col("msg_train"))
        tables = tables.join(
            outside.select(
                pl.col("structure").cast(tables["structure"].dtype), "library"
            ),
            on=["structure", "library"],
        )
    on = ["structure", "library", "key"]
    frame = with_evidence(tables, scores, on, "row")
    variants = [
        ("gated scorer", list(FEATURES)),
        ("gated scorer with evidence", [*FEATURES, EVIDENCE]),
    ]
    if cli.reference is not None:
        reference = pl.read_parquet(cli.reference).with_columns(
            pl.col("structure").cast(pl.Int32)
        )
        frame = with_evidence(frame, reference, on, "row", "reference")
        variants.insert(
            1, ("gated scorer with reference", [*FEATURES, "reference_gap"])
        )
    frame = frame.sort("row")
    unscored = float(frame["evidence"].is_null().mean())
    top = frame["spectral_top"].to_numpy()
    matched = folded_scores(
        frame, frame.select(MATCHED_NAMES).to_numpy().astype(np.float64), fit
    )
    found = {}
    for name, names in variants:
        opened = folded_scores(
            frame, frame.select(names).to_numpy().astype(np.float64), fit_mlp
        )
        found[name] = reciprocal_ranks(frame, np.where(top >= GATE, matched, opened))
    first = found["gated scorer"].sort("row")
    second = found["gated scorer with evidence"].sort("row")
    structures = frame.group_by("row").agg(pl.col("structure").first())
    generator = np.random.default_rng(cli.seed)
    report = {
        "unscored_candidates": unscored,
        **{name: summary(ranks) for name, ranks in found.items()},
        "board_class_2_paired": paired(first, second, structures, generator),
    }
    if cli.reference is not None:
        reference = found["gated scorer with reference"].sort("row")
        report["unscored_reference_candidates"] = float(
            frame["reference"].is_null().mean()
        )
        report["board_class_2_paired_reference"] = paired(
            first, reference, structures, generator
        )
        report["board_class_2_paired_over_reference"] = paired(
            reference, second, structures, generator
        )
    if cli.evaluations:
        matched_all = fitted(frame, MATCHED_NAMES, fit)
        opened_all = {
            "gated scorer": fitted(frame, list(FEATURES), fit_mlp),
            "gated scorer with evidence": fitted(frame, [*FEATURES, EVIDENCE], fit_mlp),
        }
    for directory, path in zip(cli.evaluations, cli.evaluation_scores, strict=True):
        tables = pl.read_parquet(directory / "tables.parquet")
        molecules = pl.read_parquet(directory / "reach.parquet").height
        listed = pl.read_parquet(path).select(
            molecule_id="structure", key="key", evidence="evidence"
        )
        part = with_evidence(tables, listed, ["molecule_id", "key"], "molecule_id")
        report[directory.name] = {
            "unscored_candidates": float(part["evidence"].is_null().mean()),
            **{
                name: evaluation_mrr(part, molecules, matched_all, opened)
                for name, opened in opened_all.items()
            },
        }
    first.join(
        second.select("row", with_evidence="reciprocal"), on="row"
    ).write_parquet(cli.output / "ranks.parquet")
    (cli.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(GateCLI)
