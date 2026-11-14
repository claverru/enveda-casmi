from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments

LISTED = 25
FOLDS = 5
STEPS = 3000
RATE = 0.2
PENALTY = 1e-3
CLASSES = ("class 1", "class 2", "class 3")
MIXES = {"16/45/39": (0.16, 0.45, 0.39), "28/20/52": (0.28, 0.20, 0.52)}
FEATURES = (
    "in_spectral",
    "spectral_cosine",
    "spectral_gap",
    "spectral_reciprocal",
    "in_fingerprint",
    "fingerprint_score",
    "fingerprint_gap",
    "fingerprint_reciprocal",
    "in_novo",
    "novo_share",
    "novo_reciprocal",
    "novo_cosine",
    "spectral_top",
    "fingerprint_top",
    "novo_top_share",
)
NULL = len(FEATURES)
EMPTY = (0.0, -1.0, -2.0, 0.0, 0.0, -1.0, -2.0, 0.0, 0.0, 0.0, 0.0, -1.0)


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "One candidate posterior instead of a class classifier and "
            "list fusion, CPU only, from saved per-class lists: every candidate of the "
            "spectral, fingerprint and de novo lists (merged by key) gets features from "
            "each list it is in plus the molecule's list tops; a conditional logit over a "
            "molecule's candidates and a 'none of these' option is fitted 5-fold by "
            "structure, rows weighted to a class mix; candidates are ranked by their "
            "score. MRR@25 per class and mix against the class-classifier fusion"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    rows: Path = Field(description="rows.parquet with per-class lists")


def entry(table: dict, key: str) -> list[float]:
    return table.setdefault(key, list(EMPTY))


def candidate_table(
    rows: list[dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    inputs, groups, labels, keys = [], [], [], []
    for group, row in enumerate(rows):
        table = {}
        spectral, fingerprint = row["spectral_cosines"], row["fingerprint_scores"]
        counts, samples = row["novo_counts"], max(row["samples"], 1)
        spectral_top = spectral[0] if spectral else -1.0
        fingerprint_top = fingerprint[0] if fingerprint else -1.0
        tops = [spectral_top, fingerprint_top, (counts[0] if counts else 0) / samples]

        for rank, (key, value) in enumerate(
            zip(row["spectral_keys"][:LISTED], spectral[:LISTED], strict=True)
        ):
            entry(table, key)[0:4] = [1.0, value, value - spectral_top, 1 / (rank + 1)]
        for rank, (key, value) in enumerate(
            zip(row["fingerprint_keys"][:LISTED], fingerprint[:LISTED], strict=True)
        ):
            entry(table, key)[4:8] = [
                1.0,
                value,
                value - fingerprint_top,
                1 / (rank + 1),
            ]
        for rank, (key, count, value) in enumerate(
            zip(
                row["novo_keys"][:LISTED],
                counts[:LISTED],
                row["novo_fingerprint"][:LISTED],
                strict=True,
            )
        ):
            entry(table, key)[8:12] = [1.0, count / samples, 1 / (rank + 1), value]
        for key, values in table.items():
            inputs.append(values + tops + [0.0])
            groups.append(group)
            labels.append(float(key == row["answer"]))
            keys.append(key)
        found = any(key == row["answer"] for key in table)
        inputs.append([0.0] * len(FEATURES) + [1.0])
        groups.append(group)
        labels.append(float(not found))
        keys.append(None)
    return np.array(inputs), np.array(groups), np.array(labels), keys


def segments(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = np.flatnonzero(np.diff(groups, prepend=-1))
    return starts, np.diff(np.append(starts, len(groups)))


def softmax(scores: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    peaks = np.repeat(np.maximum.reduceat(scores, starts), sizes)
    exps = np.exp(scores - peaks)
    return exps / np.repeat(np.add.reduceat(exps, starts), sizes)


def fit(inputs, groups, labels, row_weights) -> np.ndarray:
    starts, sizes = segments(groups)
    weights = np.zeros(inputs.shape[1])
    per_candidate = np.repeat(row_weights, sizes)
    total = row_weights.sum()
    for _ in range(STEPS):
        probabilities = softmax(inputs @ weights, starts, sizes)
        gradient = inputs.T @ ((probabilities - labels) * per_candidate) / total
        weights -= RATE * (gradient + PENALTY * weights)
    return weights


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    frame = pl.read_parquet(args.rows)
    rows = list(frame.iter_rows(named=True))
    classes = np.array([CLASSES.index(row["class"]) for row in rows])
    inputs, groups, labels, keys = candidate_table(rows)
    folds_by_row = (
        np.unique(frame["structure"].to_numpy(), return_inverse=True)[1] % FOLDS
    )
    folds = folds_by_row[groups]
    real = inputs[:, NULL] == 0
    mean = np.where(real[:, None], inputs, np.nan)
    centre, scale = np.nanmean(mean, axis=0), np.nanstd(mean, axis=0) + 1e-9
    centre[NULL], scale[NULL] = 0.0, 1.0
    scaled = np.where(real[:, None], (inputs - centre) / scale, inputs)
    shares = np.bincount(classes, minlength=len(CLASSES)) / len(classes)
    lines = [
        "# Candidate posterior",
        "",
        f"lists {args.rows}; {len(rows)} rows, {int(real.sum())} candidates",
        "",
        "| Mix | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ |",
        "|---|---|---|---|---|",
    ]
    for mix, prior in MIXES.items():
        row_weights = (np.array(prior) / shares)[classes]
        scores = np.zeros(len(inputs))
        for fold in range(FOLDS):
            train, held = folds != fold, folds == fold
            weights = fit(
                scaled[train],
                groups[train],
                labels[train],
                row_weights[folds_by_row != fold],
            )
            scores[held] = scaled[held] @ weights
        reciprocal = np.zeros(len(rows))
        order = np.lexsort((-scores, groups))
        position = np.zeros(len(rows), dtype=int)
        for index in order:
            group = groups[index]
            if keys[index] is None or position[group] >= LISTED:
                continue
            position[group] += 1
            if labels[index] == 1.0 and reciprocal[group] == 0:
                reciprocal[group] = 1 / position[group]
        means = [reciprocal[classes == index].mean() for index in range(len(CLASSES))]
        lines.append(
            f"| {mix} | "
            + " | ".join(f"{value:.4f}" for value in means)
            + f" | **{float(np.dot(prior, means)):.4f}** |"
        )
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
