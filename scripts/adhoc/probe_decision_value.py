from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.inference.retrieval import (
    FEATURES,
    ListOrdering,
    fused,
    list_features,
)
from scripts.tools.fit_list_ordering import (
    CLASS_NAMES,
    FOLDS,
    GUESSES,
    fit,
    ranked_lists,
)

MIXES = {"16/45/39": (0.16, 0.45, 0.39), "28/20/52": (0.28, 0.20, 0.52)}


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Decision value, CPU only, from saved per-class lists "
            "(probe_unified_list.py rows, or a re-ranked copy): MRR@25 of today's "
            "cross-validated list ordering against oracles that know only whether the "
            "fingerprint list's top candidate is the truth, or whether the truth is in "
            "its top 5 or top 25 (then the fingerprint list goes first, else the "
            "ordering's list), and against the true-class oracle, per class and by mix"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    rows: Path = Field(description="rows.parquet with per-class lists")


def reciprocal(names: list[str], answer: str) -> float:
    for position, name in enumerate(names[:GUESSES]):
        if name == answer:
            return 1 / (position + 1)
    return 0.0


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    frame = pl.read_parquet(args.rows)
    rows = list(frame.iter_rows(named=True))
    lists = [ranked_lists(row) for row in rows]
    inputs = np.array(
        [
            list_features(*items, row["novo_counts"], row["samples"])
            for items, row in zip(lists, rows, strict=True)
        ]
    )
    labels = np.array([CLASS_NAMES.index(row["class"]) for row in rows])
    folds = np.unique(frame["structure"].to_numpy(), return_inverse=True)[1] % FOLDS
    prior = np.mean([weights for weights in MIXES.values()], axis=0)
    merged = [None] * len(rows)
    for fold in range(FOLDS):
        ordering = ListOrdering.from_values(
            fit(inputs[folds != fold], labels[folds != fold])
            | {"features": list(FEATURES), "class_prior": list(prior)}
        )
        held = np.flatnonzero(folds == fold)
        for index, weights in zip(
            held, ordering.probabilities(inputs[held]), strict=True
        ):
            merged[index] = fused(lists[index], weights, GUESSES)
    policies = {
        "ordering": [],
        "fingerprint top 1 known": [],
        "truth in fingerprint top 5 known": [],
    }
    policies |= {"truth in fingerprint top 25 known": [], "true class known": []}
    for row, items, names in zip(rows, lists, merged, strict=True):
        answer = row["answer"]
        fingerprint = items[1].keys
        own = {0: items[0].keys, 1: fingerprint, 2: items[2].keys}[
            CLASS_NAMES.index(row["class"])
        ]
        policies["ordering"].append(reciprocal(names, answer))
        for name, depth in (
            ("fingerprint top 1 known", 1),
            ("truth in fingerprint top 5 known", 5),
            ("truth in fingerprint top 25 known", 25),
        ):
            first = answer in fingerprint[:depth]
            policies[name].append(reciprocal(fingerprint if first else names, answer))
        policies["true class known"].append(reciprocal(own, answer))
    header = list(policies)
    lines = [
        "# Decision value",
        "",
        f"lists {args.rows}; ordering cross-validated by structure, class prior {np.round(prior, 3).tolist()}",
        "",
        "| Mix | class | " + " | ".join(f"{name} ↑" for name in header) + " |",
        "|---|---|" + "---|" * len(header),
    ]
    values = {name: np.array(scores) for name, scores in policies.items()}
    for mix, weights in MIXES.items():
        totals = dict.fromkeys(header, 0.0)
        for index, name in enumerate(CLASS_NAMES):
            keep = labels == index
            means = [values[column][keep].mean() for column in header]
            for column, value in zip(header, means, strict=True):
                totals[column] += weights[index] * value
            if mix == next(iter(MIXES)):
                lines.append(
                    f"| | {name} | "
                    + " | ".join(f"{value:.4f}" for value in means)
                    + " |"
                )
        lines.append(
            f"| {mix} | weighted | "
            + " | ".join(f"**{totals[column]:.4f}**" for column in header)
            + " |"
        )
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
