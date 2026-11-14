from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.evaluation.metrics import CLASS_PRIOR, CLASSES, board_like_mrr
from enveda_casmi.inference.ranking import FEATURES
from scripts.adhoc.probe_board_agreement import with_gaps
from scripts.tools.fit_candidate_scorer import (
    DECAY,
    EPOCHS,
    FOLDS,
    RATE,
    SEED,
    THREADS,
    fit,
    network_scores,
    reciprocal_ranks,
    row_weights,
    standardise,
)

HIDDEN = 64
LOCKS = (None, 0.85, 0.88, 0.9)
LOCKED = 1e6


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Rank-1 lock and ranker form, CPU only: on candidate tables, "
            "5-fold (by structure) linear and one-hidden-layer MLP scorers (conditional "
            "logit with a none option, class-prior rows, board rows ×10), each "
            "without and with the spectral leader locked first when its cosine reaches "
            "a threshold; MRR@25 per class, weighted and board-like, and with "
            "--evaluations on evaluation sets' tables from scorers fitted on every "
            "validation row. With --analogues the tables' analogue_* columns join the "
            "features"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    tables: Path = Field(description="tables.parquet")
    analogues: bool = Field(default=False, description="Add the analogue_* columns")
    evaluations: tuple[Path, ...] = Field(
        default=(),
        description="Run folders of probe_eval_tables.py (tables.parquet, "
        "reach.parquet): MRR@25 of scorers fitted on all validation rows",
    )


class Ranker(torch.nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.linear = torch.nn.Linear(features, 1, bias=False)
        self.hidden = torch.nn.Sequential(
            torch.nn.Linear(features, HIDDEN),
            torch.nn.GELU(),
            torch.nn.Linear(HIDDEN, 1, bias=False),
        )
        torch.nn.init.zeros_(self.hidden[2].weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs) + self.hidden(inputs)


def fit_mlp(inputs, rows, labels, weights) -> torch.nn.Module:
    torch.manual_seed(SEED)
    network = Ranker(inputs.shape[1])
    null = torch.nn.Parameter(torch.zeros(()))
    optimiser = torch.optim.AdamW(
        [*network.parameters(), null], lr=RATE, weight_decay=DECAY
    )
    features = torch.from_numpy(inputs).float()
    groups = torch.from_numpy(np.unique(rows, return_inverse=True)[1]).long()
    count = int(groups.max()) + 1
    target = torch.from_numpy(labels).float()
    found = torch.zeros(count).index_add_(0, groups, target)
    weight = torch.from_numpy(weights).float()
    for _ in range(EPOCHS):
        scores = network(features).squeeze(1)
        peaks = torch.full((count,), -1e9).scatter_reduce(
            0, groups, scores.detach(), "amax"
        )
        peaks = torch.maximum(peaks, null.detach())
        exps = (scores - peaks[groups]).exp()
        totals = torch.zeros(count).index_add(0, groups, exps) + (null - peaks).exp()
        picked = torch.zeros(count).index_add(0, groups, scores * target)
        chosen = torch.where(found > 0, picked, null)
        loss = ((totals.log() + peaks - chosen) * weight).sum() / weight.sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return network


def folded_scores(frame, inputs, fitter) -> np.ndarray:
    rows = frame["row"].to_numpy()
    labels = frame["truth"].to_numpy().astype(np.float64)
    per_row = frame.group_by("row", maintain_order=True).agg(
        pl.col("structure").first()
    )
    weights = row_weights(frame, CLASS_PRIOR)
    row_folds = (
        np.unique(per_row["structure"].to_numpy(), return_inverse=True)[1] % FOLDS
    )
    position = {row: index for index, row in enumerate(per_row["row"].to_list())}
    folds = row_folds[[position[row] for row in rows.tolist()]]
    scores = np.zeros(len(inputs))
    for fold in range(FOLDS):
        train, held = folds != fold, folds == fold
        mean, scale = standardise(inputs[train])
        network = fitter(
            (inputs[train] - mean) / scale,
            rows[train],
            labels[train],
            weights[row_folds != fold],
        )
        scores[held] = network_scores(network, (inputs[held] - mean) / scale)
    return scores


def locked(frame: pl.DataFrame, scores: np.ndarray, threshold) -> np.ndarray:
    if threshold is None:
        return scores
    lead = (
        (frame["spectral_leader"] == 1) & (frame["leader_cosine"] >= threshold)
    ).to_numpy()
    return scores + LOCKED * lead


def evaluation_mrr(directory: Path, network, mean, scale, names, threshold) -> float:
    frame = pl.read_parquet(directory / "tables.parquet")
    molecules = pl.read_parquet(directory / "reach.parquet").height
    inputs = frame.select(names).to_numpy().astype(np.float64)
    scores = locked(frame, network_scores(network, (inputs - mean) / scale), threshold)
    found = (
        frame.with_columns(score=pl.Series(scores))
        .with_columns(
            place=pl.col("score").rank("ordinal", descending=True).over("molecule_id")
        )
        .filter(pl.col("truth") & (pl.col("place") <= 25))
    )
    return float((1 / found["place"]).sum() / molecules)


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    frame = with_gaps(pl.read_parquet(args.tables)).sort("row")
    names = list(FEATURES)
    if args.analogues:
        names += [name for name in frame.columns if name.startswith("analogue_")]
    inputs = frame.select(names).to_numpy().astype(np.float64)
    lines = [
        "# Rank-1 lock and ranker form",
        "",
        f"tables {args.tables}; {len(names)} features; rows {frame['row'].n_unique()}",
        "",
        "| Ranker | lock | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, fitter in (("linear", fit), ("MLP 64", fit_mlp)):
        scores = folded_scores(frame, inputs, fitter)
        for threshold in LOCKS:
            ranks = reciprocal_ranks(frame, locked(frame, scores, threshold))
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
                f"| {label} | {threshold or '—'} | "
                + " | ".join(f"{value:.3f}" for value in values)
                + " |"
            )
            print(lines[-1], flush=True)
    if args.evaluations:
        labels = [path.name for path in args.evaluations]
        lines += [
            "",
            "Scorers fitted on every validation row, MRR@25 on evaluation sets",
            "",
            "| Ranker | lock | " + " | ".join(f"{name} ↑" for name in labels) + " |",
            "|---|---|" + "---|" * len(labels),
        ]
        rows = frame["row"].to_numpy()
        labels_truth = frame["truth"].to_numpy().astype(np.float64)
        mean, scale = standardise(inputs)
        for label, fitter in (("linear", fit), ("MLP 64", fit_mlp)):
            network = fitter(
                (inputs - mean) / scale,
                rows,
                labels_truth,
                row_weights(frame, CLASS_PRIOR),
            )
            for threshold in LOCKS:
                values = [
                    evaluation_mrr(path, network, mean, scale, names, threshold)
                    for path in args.evaluations
                ]
                lines.append(
                    f"| {label} | {threshold or '—'} | "
                    + " | ".join(f"{value:.3f}" for value in values)
                    + " |"
                )
                print(lines[-1], flush=True)
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
