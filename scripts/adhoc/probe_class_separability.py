from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments

LISTED = 25
FOLDS = 5
STEPS = 2000
RATE = 0.1
PENALTY = 1e-3
CLASSES = ("class 1", "class 2", "class 3")
LISTS = ("spectral", "fingerprint", "novo")
MIXES = {"16/45/39": (0.16, 0.45, 0.39), "28/20/52": (0.28, 0.20, 0.52)}
FEATURES = (
    "spectral_top",
    "spectral_gap",
    "fingerprint_top",
    "fingerprint_gap",
    "novo_share",
    "novo_distinct",
    "novo_fingerprint_top",
    "fingerprint_over_novo",
    "spectral_fingerprint_agree",
    "fingerprint_in_novo",
    "spectral_empty",
)


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Class separability, CPU only, from the per-class lists that "
            "probe_unified_list.py saved: per-row features of the three lists (best and "
            "runner-up spectral cosine, best and runner-up fingerprint cosine, de novo vote "
            "share and spread, agreement between lists), each feature's AUC for class 1 "
            "against the rest and class 2 against class 3, and a multinomial logistic "
            "regression cross-validated by structure whose class probabilities, adjusted "
            "to each class mix, order the lists: by probability-weighted reciprocal-rank "
            "fusion, by round-robin in probability order, or the most probable list first. "
            "MRR@25 per simulated class and per mix against the fixed merges and the "
            "true-class oracle"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    unified: Path = Field(description="Run folder of probe_unified_list.py")


def top(values: list[float], position: int) -> float:
    return values[position] if len(values) > position else -1.0


def features(frame: pl.DataFrame) -> np.ndarray:
    rows = []
    for row in frame.iter_rows(named=True):
        spectral = row["spectral_cosines"]
        fingerprint = row["fingerprint_scores"]
        counts = row["novo_counts"]
        samples = max(row["samples"], 1)
        novo_top = max(row["novo_fingerprint"], default=-1.0)
        rows.append(
            [
                top(spectral, 0),
                top(spectral, 0) - top(spectral, 1),
                top(fingerprint, 0),
                top(fingerprint, 0) - top(fingerprint, 1),
                (counts[0] if counts else 0) / samples,
                len(counts) / samples,
                novo_top,
                top(fingerprint, 0) - novo_top,
                float(
                    bool(row["spectral_keys"])
                    and bool(row["fingerprint_keys"])
                    and row["spectral_keys"][0] == row["fingerprint_keys"][0]
                ),
                float(
                    bool(row["fingerprint_keys"])
                    and row["fingerprint_keys"][0] in row["novo_keys"]
                ),
                float(not spectral),
            ]
        )
    return np.array(rows, dtype=np.float64)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positives, negatives = scores[labels], scores[~labels]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([positives, negatives]), kind="stable")
    values = np.concatenate([positives, negatives])[order]
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = np.empty(len(values))
    ranks[order] = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    wins = ranks[: len(positives)].sum() - len(positives) * (len(positives) + 1) / 2
    return float(wins / (len(positives) * len(negatives)))


def fit(inputs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights = np.zeros((inputs.shape[1], len(CLASSES)))
    bias = np.zeros(len(CLASSES))
    targets = np.eye(len(CLASSES))[labels]
    for _ in range(STEPS):
        logits = inputs @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        error = (probabilities - targets) / len(inputs)
        weights -= RATE * (inputs.T @ error + PENALTY * weights)
        bias -= RATE * error.sum(axis=0)
    return weights, bias


def predict(inputs, weights, bias) -> np.ndarray:
    logits = inputs @ weights + bias
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def cross_validated(inputs: np.ndarray, labels: np.ndarray, structures: np.ndarray):
    folds = np.unique(structures, return_inverse=True)[1] % FOLDS
    probabilities = np.zeros((len(inputs), len(CLASSES)))
    for fold in range(FOLDS):
        train, held = folds != fold, folds == fold
        mean = inputs[train].mean(axis=0)
        scale = inputs[train].std(axis=0) + 1e-9
        weights, bias = fit((inputs[train] - mean) / scale, labels[train])
        probabilities[held] = predict((inputs[held] - mean) / scale, weights, bias)
    return probabilities


def interleave(lists: list[list[str]]) -> list[str]:
    merged, seen = [], set()
    for position in range(max((len(items) for items in lists), default=0)):
        for items in lists:
            if position < len(items) and items[position] not in seen:
                seen.add(items[position])
                merged.append(items[position])
    return merged[:LISTED]


def fused(lists: list[list[str]], weights: np.ndarray) -> list[str]:
    scores = {}
    for items, weight in zip(lists, weights, strict=True):
        for position, key in enumerate(items[:LISTED]):
            scores[key] = scores.get(key, 0.0) + weight / (position + 1)
    return [key for key, _ in sorted(scores.items(), key=lambda item: -item[1])][
        :LISTED
    ]


def reciprocal(keys: list[str], answer: str) -> float:
    for position, key in enumerate(keys[:LISTED]):
        if key == answer:
            return 1 / (position + 1)
    return 0.0


def merged_scores(frame: pl.DataFrame, probabilities: np.ndarray) -> dict:
    results = {
        "fusion": [],
        "round-robin by probability": [],
        "most probable first": [],
    }
    for row, weights in zip(frame.iter_rows(named=True), probabilities, strict=True):
        lists = [row["spectral_keys"], row["fingerprint_keys"], row["novo_keys"]]
        order = np.argsort(-weights, kind="stable")
        ordered = [lists[index] for index in order]
        answer = row["answer"]
        results["fusion"].append(reciprocal(fused(lists, weights), answer))
        results["round-robin by probability"].append(
            reciprocal(interleave(ordered), answer)
        )
        results["most probable first"].append(
            reciprocal(
                interleave([ordered[0][:LISTED]]) + interleave(ordered[1:]), answer
            )
        )
    return {name: np.array(values) for name, values in results.items()}


def adjusted(probabilities: np.ndarray, labels: np.ndarray, mix: tuple) -> np.ndarray:
    prior = np.bincount(labels, minlength=len(CLASSES)) / len(labels)
    scaled = probabilities * np.array(mix) / prior
    return scaled / scaled.sum(axis=1, keepdims=True)


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    frame = pl.read_parquet(args.unified / "rows.parquet")
    labels = (
        frame["class"]
        .replace_strict({name: index for index, name in enumerate(CLASSES)})
        .to_numpy()
    )
    inputs = features(frame)
    structures = frame["structure"].to_numpy()
    lines = [
        "# Class separability",
        "",
        f"lists from {args.unified}; {frame.height} rows (molecule × simulated class)",
        "",
        "| Feature | AUC, class 1 against the rest ↑ | AUC, class 2 against class 3 ↑ |",
        "|---|---|---|",
    ]
    two = labels > 0
    for index, name in enumerate(FEATURES):
        lines.append(
            f"| {name} | {auc(inputs[:, index], labels == 0):.3f} | "
            f"{auc(inputs[two, index], labels[two] == 1):.3f} |"
        )
    probabilities = cross_validated(inputs, labels, structures)
    predicted = probabilities.argmax(axis=1)
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (labels, predicted), 1)
    lines += [
        "",
        (
            f"Multinomial logistic regression on the {len(FEATURES)} standardised "
            f"features, {FOLDS}-fold cross-validated by structure; rows true class, "
            "columns predicted (training prior):"
        ),
        "",
        "| true \\ predicted | " + " | ".join(CLASSES) + " |",
        "|---|---|---|---|",
        *[
            f"| {name} | " + " | ".join(str(value) for value in confusion[index]) + " |"
            for index, name in enumerate(CLASSES)
        ],
    ]
    fixed = ["interleave S, F, D", "interleave F, S, D", "fingerprint cosine"]
    oracle = np.where(
        labels == 0,
        frame["spectral"].to_numpy(),
        np.where(
            labels == 1, frame["fingerprint"].to_numpy(), frame["de novo"].to_numpy()
        ),
    )
    header = [
        "de novo",
        *fixed,
        "fusion",
        "round-robin by probability",
        "most probable first",
        "true-class list",
    ]
    lines += [
        "",
        (
            "MRR@25 per simulated class and weighted by class mix; learned orderings use "
            "the cross-validated probabilities adjusted to the mix's class prior:"
        ),
        "",
        "| Mix | class | " + " | ".join(f"{name} ↑" for name in header) + " |",
        "|---|---|" + "---|" * len(header),
    ]
    for mix, weights in MIXES.items():
        learned = merged_scores(frame, adjusted(probabilities, labels, weights))
        columns = {name: frame[name].to_numpy() for name in ["de novo", *fixed]}
        columns |= learned
        columns["true-class list"] = oracle
        totals = dict.fromkeys(header, 0.0)
        for index, name in enumerate(CLASSES):
            keep = labels == index
            values = [columns[column][keep].mean() for column in header]
            for column, value, weight in zip(
                header, values, [weights[index]] * len(header), strict=True
            ):
                totals[column] += weight * value
            lines.append(
                f"| {mix} | {name} | "
                + " | ".join(f"{value:.4f}" for value in values)
                + " |"
            )
        lines.append(
            f"| {mix} | **weighted** | "
            + " | ".join(f"**{totals[column]:.4f}**" for column in header)
            + " |"
        )
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
