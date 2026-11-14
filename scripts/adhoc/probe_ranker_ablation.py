from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.evaluation.metrics import board_like_mrr
from scripts.adhoc.probe_ranker_architectures import (
    CLASSES,
    FOLDS,
    PRIOR,
    THREADS,
    mlp,
    reciprocal,
    scored,
    train,
)

SEED = 0
MASS = "mass_error_ppm"
MEMBERSHIP = ("in_spectral", "in_fingerprint", "in_novo")
NOVO = ("in_novo", "novo_share", "novo_reciprocal", "novo_top_share")
BITS = ("cosine", "bernoulli", "on_bit_log_p", "unexplained_mass", "tanimoto_top_bits")
PRIORS = ("coconut", "log_cid", "substances", "articles")
ABLATIONS = {
    "all": ((), None, 0.0),
    "no-novo-list": (NOVO, "in_novo", 0.0),
    "no-bit-match": (BITS, None, 0.0),
    "no-formula-density": (("formula_density",), None, 0.0),
    "no-mass-error": ((MASS,), None, 0.0),
    "mass-jitter-1ppm": ((), None, 1.0),
    "mass-jitter-2ppm": ((), None, 2.0),
    "no-fragmentation": (("explained",), None, 0.0),
    "no-priors": (PRIORS, None, 0.0),
}
RANKERS = {"linear": (0, 0), "MLP 64": (64, 1)}


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "What each part of the candidate ranker contributes, on the "
            "GPU: fits the linear and MLP 64 listwise rankers on validation tables "
            "(probe_candidate_tables.py) with one feature group removed, the de novo "
            "list removed (its features and the candidates only it proposed), or the "
            "mass error of the fitted rows jittered to a test-like spread; scores them "
            "5-fold by structure on validation and, fitted without the evaluation "
            "sets' structures, on evaluation tables (probe_eval_tables.py, several). "
            "Tables of other molecules (--extras, no de novo features) can be added to "
            "every fit"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    tables: Path = Field(description="Validation tables.parquet")
    extras: tuple[Path, ...] = Field(
        default=(),
        description="tables.parquet of molecules outside the validation tables, added "
        "to every fit with the de novo features at the validation mean",
    )
    evaluations: tuple[Path, ...] = Field(description="Evaluation tables.parquet files")
    ablations: tuple[str, ...] = Field(
        default=tuple(ABLATIONS), description="Ablations to run, by name"
    )


def without_list(frame: pl.DataFrame, removed: str | None) -> pl.DataFrame:
    if removed is None:
        return frame
    others = [name for name in MEMBERSHIP if name != removed]
    return frame.filter(pl.sum_horizontal(others) > 0)


def jittered(inputs: np.ndarray, column: int | None, sigma: float) -> np.ndarray:
    if column is None or sigma == 0:
        return inputs
    random = np.random.default_rng(SEED)
    moved = inputs.copy()
    moved[:, column] = np.abs(moved[:, column] + random.normal(0, sigma, len(moved)))
    return moved


def fitted(settings, inputs, rows, labels, weight_of):
    mean, scale = inputs.mean(0), inputs.std(0) + 1e-9
    network = train(
        mlp(inputs.shape[1], *settings),
        (inputs - mean) / scale,
        rows,
        labels,
        weight_of[np.unique(rows)],
    )
    return network, mean, scale


def completed(ranks: pl.DataFrame, every: pl.DataFrame, group: str) -> pl.DataFrame:
    return every.join(ranks.select(group, "rr"), on=group, how="left").with_columns(
        pl.col("rr").fill_null(0.0)
    )


def main() -> None:
    from enveda_casmi.data.dataset import STRUCTURES
    from enveda_casmi.inference.ranking import FEATURES
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    unknown = [name for name in args.ablations if name not in ABLATIONS]
    if unknown:
        raise ValueError(f"unknown ablations {unknown}")
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    keys = pl.read_parquet(config.structures_dir / STRUCTURES, columns=["metric_key"])[
        "metric_key"
    ].to_numpy()
    validation = pl.read_parquet(args.tables).sort("row")
    evaluations = {
        path.parent.name: pl.read_parquet(path).sort("molecule_id")
        for path in args.evaluations
    }
    answers = {
        key
        for evaluation in evaluations.values()
        for key in evaluation.filter("truth")["key"].to_list()
    }
    tested = np.isin(keys, list(answers))
    offset = int(validation["row"].max()) + 1
    known = validation["structure"].unique()
    parts = []
    for path in args.extras:
        extra = pl.read_parquet(path).filter(~pl.col("structure").is_in(known))
        extra = extra.filter(~pl.Series(tested[extra["structure"].to_numpy()]))
        parts.append(extra.with_columns(row=pl.col("row") + offset))
        offset = int(parts[-1]["row"].max()) + 1
        known = pl.concat([known, extra["structure"].unique()])
    means = {name: float(validation[name].mean()) for name in NOVO}
    extra = (
        pl.concat(parts)
        .with_columns([pl.lit(value).alias(name) for name, value in means.items()])
        .sort("row")
        if parts
        else validation.clear()
    )
    per_row = validation.group_by("row", maintain_order=True).agg(
        pl.col("class", "structure", "novel", "documented").first()
    )
    extra_rows = extra.group_by("row", maintain_order=True).agg(pl.col("class").first())
    classes = np.array(
        [CLASSES.index(name) for name in [*per_row["class"], *extra_rows["class"]]]
    )
    shares = np.bincount(classes, minlength=3) / len(classes)
    weight_of = np.zeros(offset)
    listed = np.concatenate([per_row["row"].to_numpy(), extra_rows["row"].to_numpy()])
    weight_of[listed] = (PRIOR / shares)[classes]
    held_back = int(tested[per_row["structure"].to_numpy()].sum())
    fold_of = np.zeros(offset, dtype=np.int64)
    fold_of[per_row["row"].to_numpy()] = (
        np.unique(per_row["structure"].to_numpy(), return_inverse=True)[1] % FOLDS
    )
    every = {
        name: evaluation.select("molecule_id", "source").unique(maintain_order=True)
        for name, evaluation in evaluations.items()
    }
    lines = [
        "# Ranker ablations",
        "",
        (
            f"validation {args.tables}; extras {[str(path) for path in args.extras]} "
            f"({extra_rows.height} rows); {held_back} "
            "validation rows of evaluation structures left out of the evaluation fits"
        ),
        "",
        "| Ablation | ranker | validation board-like ↑ | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | "
        + " | ".join(f"{name} ↑ | by source" for name in evaluations)
        + " |",
        "|---|---|---|---|---|---|---|" + "---|---|" * len(evaluations),
    ]
    for label in args.ablations:
        dropped, removed, sigma = ABLATIONS[label]
        names = [name for name in FEATURES if name not in dropped]
        mass = names.index(MASS) if MASS in names else None
        kept = without_list(validation, removed)
        added = without_list(extra, removed)
        inputs = kept.select(names).to_numpy().astype(np.float64)
        rows = kept["row"].to_numpy()
        labels = kept["truth"].to_numpy().astype(np.float64)
        folds = fold_of[rows]
        outside = ~tested[kept["structure"].to_numpy()]
        extra_inputs = jittered(
            added.select(names).to_numpy().astype(np.float64), mass, sigma
        )
        extra_rows_kept = added["row"].to_numpy()
        extra_labels = added["truth"].to_numpy().astype(np.float64)
        noisy = jittered(inputs, mass, sigma)
        for ranker, settings in RANKERS.items():
            scores = np.zeros(len(inputs))
            for fold in range(FOLDS):
                held = folds == fold
                network, mean, scale = fitted(
                    settings,
                    np.concatenate([noisy[~held], extra_inputs]),
                    np.concatenate([rows[~held], extra_rows_kept]),
                    np.concatenate([labels[~held], extra_labels]),
                    weight_of,
                )
                scores[held] = scored(network, (inputs[held] - mean) / scale)
            ranks = completed(reciprocal(kept, scores, "row"), per_row, "row")
            by_class = [
                ranks.filter(pl.col("class") == name)["rr"].mean() for name in CLASSES
            ]
            network, mean, scale = fitted(
                settings,
                np.concatenate([noisy[outside], extra_inputs]),
                np.concatenate([rows[outside], extra_rows_kept]),
                np.concatenate([labels[outside], extra_labels]),
                weight_of,
            )
            cells = []
            for name, evaluation in evaluations.items():
                part = without_list(evaluation, removed)
                values = part.select(names).to_numpy().astype(np.float64)
                found = completed(
                    reciprocal(
                        part, scored(network, (values - mean) / scale), "molecule_id"
                    ),
                    every[name],
                    "molecule_id",
                )
                sources = (
                    found.group_by("source").agg(pl.col("rr").mean()).sort("source")
                )
                cells.append(f"**{found['rr'].mean():.3f}**")
                cells.append(
                    ", ".join(f"{a} {value:.2f}" for a, value in sources.iter_rows())
                )
            lines.append(
                f"| {label} | {ranker} | **{board_like_mrr(ranks, 'rr'):.3f}** | "
                + " | ".join(f"{value:.3f}" for value in by_class)
                + f" | {float(np.dot(PRIOR, by_class)):.3f} | "
                + " | ".join(cells)
                + " |"
            )
            print(lines[-1], flush=True)
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
