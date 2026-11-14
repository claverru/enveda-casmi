import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES, board_like_mrr
from enveda_casmi.inference.ranking import (
    FEATURES,
    GATE,
    MATCHED_NAMES,
    CandidateScorer,
)
from scripts.adhoc.probe_board_agreement import with_gaps
from scripts.adhoc.probe_locked_ranker import fit_mlp, folded_scores
from scripts.tools.fit_candidate_scorer import (
    THREADS,
    fit,
    reciprocal_ranks,
    row_weights,
    standardise,
)

GUESSES = 25


class GatedCLI(CLISettings):
    model_config = describe(
        "Fit the two-regime candidate scorer of the levers code copy on validation "
        "tables with analogue columns (probe_analogue_tables.py): a linear scorer over "
        "the features without analogue columns for molecules whose best spectral match "
        "reaches the gate, and a one-hidden-layer MLP over every feature for the others; "
        "both fitted on every row (conditional logit with none, class prior, board rows "
        "×10). Prints the 5-fold MRR@25 per class and board-like, and with --evaluations "
        "the MRR@25 of the written scorer on probe_eval_tables.py tables; writes the JSON"
    )

    tables: Path = Field(description="tables.parquet with the analogue columns")
    output: Path = Field(description="Scorer JSON to write")
    evaluations: tuple[Path, ...] = Field(
        default=(), description="Run folders of probe_eval_tables.py"
    )

    def cli_cmd(self) -> None:
        run(self)


def fitted(frame: pl.DataFrame, names: list[str], fitter):
    inputs = frame.select(names).to_numpy().astype(np.float64)
    mean, scale = standardise(inputs)
    network = fitter(
        (inputs - mean) / scale,
        frame["row"].to_numpy(),
        frame["truth"].to_numpy().astype(np.float64),
        row_weights(frame, CLASS_PRIOR),
    )
    return mean, scale, network


def evaluation_mrr(directory: Path, scorer: CandidateScorer) -> float:
    frame = pl.read_parquet(directory / "tables.parquet")
    molecules = pl.read_parquet(directory / "reach.parquet").height
    total = 0.0
    for _, part in frame.group_by("molecule_id"):
        scores = scorer.scores(part.select(FEATURES).to_numpy().astype(np.float64))
        order = np.argsort(-scores, kind="stable")[:GUESSES]
        truth = part["truth"].to_numpy()[order]
        if truth.any():
            total += 1 / (int(np.argmax(truth)) + 1)
    return total / molecules


def run(cli: GatedCLI) -> None:
    torch.set_num_threads(THREADS)
    frame = with_gaps(pl.read_parquet(cli.tables)).sort("row")
    top = frame["spectral_top"].to_numpy()
    matched = folded_scores(
        frame, frame.select(MATCHED_NAMES).to_numpy().astype(np.float64), fit
    )
    opened = folded_scores(
        frame, frame.select(FEATURES).to_numpy().astype(np.float64), fit_mlp
    )
    ranks = reciprocal_ranks(frame, np.where(top >= GATE, matched, opened))
    means = [
        ranks.filter(pl.col("class") == name)["reciprocal"].mean() for name in CLASSES
    ]
    report = {
        "cross_validated_mrr25": dict(zip(CLASSES, means, strict=True)),
        "weighted": float(np.dot(CLASS_PRIOR, means)),
        "board_like": board_like_mrr(ranks, "reciprocal"),
    }
    mean, scale, linear = fitted(frame, MATCHED_NAMES, fit)
    open_mean, open_scale, network = fitted(frame, list(FEATURES), fit_mlp)
    values = {
        "features": list(FEATURES),
        "gate": GATE,
        "class_prior": list(CLASS_PRIOR),
        "matched": {
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "weights": linear.weight.detach()[0].tolist(),
        },
        "open": {
            "mean": open_mean.tolist(),
            "scale": open_scale.tolist(),
            "weights": network.linear.weight.detach()[0].tolist(),
            "hidden_weight": network.hidden[0].weight.detach().tolist(),
            "hidden_bias": network.hidden[0].bias.detach().tolist(),
            "output_weight": network.hidden[2].weight.detach()[0].tolist(),
        },
    }
    scorer = CandidateScorer.from_values(values)
    for directory in cli.evaluations:
        report[directory.name] = evaluation_mrr(directory, scorer)
    print(json.dumps(report), flush=True)
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    cli.output.write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    CliApp.run(GatedCLI)
