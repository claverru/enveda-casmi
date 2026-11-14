import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

import scripts.adhoc.probe_ranker_architectures as architectures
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

NOVO = ("in_novo", "novo_share", "novo_reciprocal", "novo_top_share")
BIT_MATCH = (
    "cosine",
    "bernoulli",
    "on_bit_log_p",
    "unexplained_mass",
    "tanimoto_top_bits",
)
FINGERPRINT_LIST = ("in_fingerprint", "fingerprint_reciprocal", "fingerprint_top")
PRIORS = ("coconut", "log_cid", "substances", "articles")
TABLE_FEATURES = (
    "in_spectral",
    "spectral_cosine",
    "spectral_gap",
    "in_fingerprint",
    "fingerprint_reciprocal",
    *NOVO[:3],
    *BIT_MATCH,
    "formula_density",
    "mass_error_ppm",
    "spectral_neighbour_tanimoto",
    *PRIORS,
    "explained",
    "spectral_top",
    "fingerprint_top",
    NOVO[3],
    "spectral_reciprocal",
    "spectral_leader",
    "leader_cosine",
    "leader_margin",
)
RANKED = (*BIT_MATCH, "formula_density", "explained", "spectral_neighbour_tanimoto")
RANKERS = {"linear": (0, 0), "MLP 64": (64, 1)}
FLOOR = 1e-9
SEED = 0


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Audit of stage-4a (rankers fitted on training-molecule "
            "tables collapsed on held-out data), CPU only: feature distributions of the "
            "truth against other candidates on training, cross-fitted and validation "
            "tables; then linear and MLP 64 listwise rankers fitted on sampled "
            "training molecules as "
            "run (zero-variance de novo columns kept), with those columns dropped, with "
            "bit-match, fingerprint-list or prior features dropped, with bit features "
            "rank-normalised within a molecule, on every training molecule of the "
            "validation libraries, on the "
            "cross-fitted rows, on validation 5-fold, and a two-stage fit (training-row "
            "score plus de novo features fitted on validation); scored on validation "
            "per class, weighted and board-like, and on evaluation tables"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    training: Path = Field(description="Training-molecule tables.parquet")
    heldout: Path = Field(
        description="Cross-fitted (held-out fine-tune) tables.parquet"
    )
    validation_tables: Path = Field(description="Validation tables.parquet")
    evaluations: tuple[Path, ...] = Field(description="Evaluation tables.parquet files")
    molecules: int = Field(
        default=8648,
        description="Training structures sampled for the fits (the cross-fitted "
        "tables' molecule count by default)",
    )


def load(path: Path, group: str) -> pl.DataFrame:
    return (
        pl.read_parquet(path)
        .with_columns(pl.col(TABLE_FEATURES).cast(pl.Float32))
        .sort(group)
    )


def ranked(frame: pl.DataFrame, group: str) -> pl.DataFrame:
    return frame.with_columns(
        (pl.col(name).rank("average").over(group) / pl.len().over(group)).alias(name)
        for name in RANKED
    )


def matrix(frame: pl.DataFrame, names: list[str]) -> np.ndarray:
    return frame.select(names).to_numpy().astype(np.float32)


def class_weights(frame: pl.DataFrame) -> np.ndarray:
    classes = np.array(
        [
            CLASSES.index(name)
            for name in frame.group_by("row", maintain_order=True).agg(
                pl.col("class").first()
            )["class"]
        ]
    )
    return (PRIOR / (np.bincount(classes, minlength=3) / len(classes)))[classes]


def fit(inputs, rows, labels, weights, shape):
    mean, scale = inputs.mean(0), inputs.std(0) + FLOOR
    network = train(
        mlp(inputs.shape[1], *shape),
        (inputs - mean) / scale,
        rows,
        labels.astype(np.float64),
        weights,
    )
    return lambda held: scored(network, ((held - mean) / scale).astype(np.float32))


def fit_frame(frame: pl.DataFrame, names: list[str], shape):
    return fit(
        matrix(frame, names),
        frame["row"].to_numpy(),
        frame["truth"].to_numpy(),
        class_weights(frame),
        shape,
    )


def crossfit(validation: pl.DataFrame, inputs: np.ndarray, shape) -> np.ndarray:
    structures = validation["structure"].to_numpy()
    folds = np.unique(structures, return_inverse=True)[1] % FOLDS
    scores = np.zeros(len(inputs), dtype=np.float32)
    for fold in range(FOLDS):
        inside = folds != fold
        part = validation.filter(pl.Series(inside))
        model = fit(
            inputs[inside],
            part["row"].to_numpy(),
            part["truth"].to_numpy(),
            class_weights(part),
            shape,
        )
        scores[~inside] = model(inputs[~inside])
    return scores


def validation_cells(validation: pl.DataFrame, scores: np.ndarray) -> list[str]:
    ranks = reciprocal(validation, scores, "row")
    means = [ranks.filter(pl.col("class") == name)["rr"].mean() for name in CLASSES]
    novel = ranks.filter((pl.col("class") == "class 2") & pl.col("novel"))["rr"].mean()
    return [
        f"{means[0]:.3f}",
        f"{means[1]:.3f}",
        f"{novel:.3f}",
        f"{means[2]:.3f}",
        f"{float(np.dot(PRIOR, means)):.3f}",
        f"{board_like_mrr(ranks, 'rr'):.3f}",
    ]


def evaluation_cells(evaluation: pl.DataFrame, scores: np.ndarray) -> list[str]:
    ranks = reciprocal(evaluation, scores, "molecule_id")
    groups = ranks.group_by("source").agg(pl.col("rr").mean()).sort("source")
    detail = ", ".join(
        f"{source.split(',')[0]} {value:.2f}" for source, value in groups.iter_rows()
    )
    return [f"**{ranks['rr'].mean():.3f}**", detail]


def distributions(sets: dict[str, pl.DataFrame]) -> list[str]:
    lines = []
    for name in ("class 1", "class 2"):
        columns = {}
        for label, frame in sets.items():
            part = frame.filter(
                (pl.col("class") == name)
                & ~(
                    (pl.col("in_novo") > 0)
                    & (pl.col("in_spectral") == 0)
                    & (pl.col("in_fingerprint") == 0)
                )
            ).filter(pl.col("truth").any().over("row"))
            truth = part.filter("truth")
            others = part.filter(~pl.col("truth"))
            places = part.with_columns(
                pl.col(feature).rank("min", descending=True).over("row")
                for feature in TABLE_FEATURES
            ).filter("truth")
            columns[label] = {
                feature: (
                    truth[feature].mean(),
                    others[feature].mean(),
                    others[feature].std(),
                    (places[feature] == 1).mean(),
                )
                for feature in TABLE_FEATURES
            }
        lines += [
            "",
            f"## {name}: truth mean / others mean / others sd / truth first by the feature",
            "",
            "| Feature | " + " | ".join(sets) + " |",
            "|---|" + "---|" * len(sets),
        ]
        for feature in TABLE_FEATURES:
            if feature in NOVO:
                continue
            lines.append(
                f"| {feature} | "
                + " | ".join(
                    " / ".join(f"{value:.3f}" for value in columns[label][feature])
                    for label in sets
                )
                + " |"
            )
    return lines


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    torch.set_num_threads(THREADS)
    architectures.DEVICE = torch.device("cpu")
    torch.set_flush_denormal(True)
    training = load(args.training, "row")
    heldout = load(args.heldout, "row")
    validation = load(args.validation_tables, "row")
    evaluations = {
        path.parent.name: load(path, "molecule_id") for path in args.evaluations
    }
    (run_dir / "distributions.md").write_text(
        "\n".join(
            [
                "# Stage-4a audit: feature distributions",
                *distributions(
                    {
                        "training": training,
                        "cross-fitted": heldout,
                        "validation": validation,
                    }
                ),
            ]
        )
        + "\n"
    )
    sampled = training["structure"].unique().sort().sample(args.molecules, seed=SEED)
    full = training
    training = full.filter(pl.col("structure").is_in(sampled.to_list()))
    answers = {
        key
        for evaluation in evaluations.values()
        for key in evaluation.filter("truth")["key"].to_list()
    }
    tested = validation.filter(pl.col("truth") & pl.col("key").is_in(list(answers)))[
        "structure"
    ].unique()
    untested = ~validation["structure"].is_in(tested.to_list())
    every = list(TABLE_FEATURES)
    fixed = [name for name in every if name not in NOVO]
    libraries = validation["library"].unique().to_list()
    local = full.filter(pl.col("library").is_in(libraries))
    variants = {
        "training, as run (28 features)": (training, every, False),
        "training, de novo columns dropped": (training, fixed, False),
        "training, no formula density": (
            training,
            [name for name in fixed if name != "formula_density"],
            False,
        ),
        "training, bit features ranked within molecule": (training, fixed, True),
        "training, validation libraries only": (local, fixed, False),
        "cross-fitted, de novo columns dropped": (heldout, fixed, False),
        "training, no bit match": (
            training,
            [name for name in fixed if name not in BIT_MATCH],
            False,
        ),
        "training, no bit match, no fingerprint list": (
            training,
            [name for name in fixed if name not in BIT_MATCH + FINGERPRINT_LIST],
            False,
        ),
        "training, no priors": (
            training,
            [name for name in fixed if name not in PRIORS],
            False,
        ),
    }
    header = (
        "| Fitted on | ranker | validation class 1 ↑ | class 2 ↑ | class 2 novel ↑ | "
        "class 3 ↑ | weighted ↑ | board-like ↑ | "
        + " | ".join(f"{name} ↑ | by source" for name in evaluations)
        + " |"
    )
    lines = [
        "# Stage-4a audit: refits",
        "",
        (
            f"training {args.training}; cross-fitted {args.heldout}; validation "
            f"{args.validation_tables}; {untested.not_().sum()} validation candidates "
            "of evaluation structures left out of validation fits scored on evaluations"
        ),
        "",
        header,
        "|---|---|---|---|---|---|---|---|" + "---|---|" * len(evaluations),
    ]

    def report(label, ranker, scores, evaluation_scores):
        cells = validation_cells(validation, scores)
        for name, evaluation in evaluations.items():
            cells += evaluation_cells(evaluation, evaluation_scores[name])
        lines.append(f"| {label} | {ranker} | " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)
        (run_dir / "summary.md").write_text("\n".join(lines) + "\n")

    ranked_frames = {}

    def prepared(frame, group, rank):
        if not rank:
            return frame
        key = id(frame)
        if key not in ranked_frames:
            ranked_frames[key] = ranked(frame, group)
        return ranked_frames[key]

    staged = {}
    for label, (frame, names, rank) in variants.items():
        for ranker, shape in RANKERS.items():
            started = time.time()
            model = fit_frame(prepared(frame, "row", rank), names, shape)
            scores = model(matrix(prepared(validation, "row", rank), names))
            tested_scores = {
                name: model(matrix(prepared(evaluation, "molecule_id", rank), names))
                for name, evaluation in evaluations.items()
            }
            report(label, ranker, scores, tested_scores)
            if label == "training, de novo columns dropped":
                staged[ranker] = (scores, tested_scores)
            print(f"{time.time() - started:.0f} s", flush=True)
    part = validation.filter(untested)
    for label, names in (
        ("validation 5-fold, 28 features", every),
        ("validation 5-fold, de novo columns dropped", fixed),
    ):
        for ranker, shape in RANKERS.items():
            inputs = matrix(validation, names)
            scores = crossfit(validation, inputs, shape)
            model = fit_frame(part, names, shape)
            report(
                label,
                ranker,
                scores,
                {
                    name: model(matrix(evaluation, names))
                    for name, evaluation in evaluations.items()
                },
            )
    novo = list(NOVO)
    for ranker, (scores, tested_scores) in staged.items():
        inputs = np.column_stack([scores, matrix(validation, novo)])
        stacked = crossfit(validation, inputs, RANKERS["linear"])
        model = fit(
            inputs[untested.to_numpy()],
            part["row"].to_numpy(),
            part["truth"].to_numpy(),
            class_weights(part),
            RANKERS["linear"],
        )
        report(
            "training (de novo dropped), then de novo weights on validation 5-fold",
            ranker,
            stacked,
            {
                name: model(
                    np.column_stack([tested_scores[name], matrix(evaluation, novo)])
                )
                for name, evaluation in evaluations.items()
            },
        )


if __name__ == "__main__":
    main()
