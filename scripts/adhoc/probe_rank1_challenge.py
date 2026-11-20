import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.inference.challenge import (
    GUESSES,
    RankOneJudge,
    design_names,
    moved,
    pairs,
)
from enveda_casmi.inference.formula_pool import smiles_key
from scripts.adhoc import probe_class2_pool_priors as priors
from scripts.adhoc import refit_coconut_class2 as refit

MERGED = Path("outputs/experiments/class2-merged-mist/union-new.parquet")
FRAGMENTS = Path(
    "outputs/experiments/class2-merged-mist/fragment-scores/scores.parquet"
)
FLARE = Path("outputs/experiments/flare/scores/flare_features.parquet")
SHIPPED = Path("outputs/experiments/class2-coconut/weights/submission-15/rerank.json")
STAGES = Path("outputs/experiments/class2-board-gap/stages.parquet")
DEPTHS = (2, 3, 4, 5, 7, 10)
THRESHOLDS = (1.0, *np.round(np.arange(0.95, 0.29, -0.025), 3).tolist())
COCONUT_SHARE = 0.8
FOLDS = 5
RESAMPLES = 1000
INFERENCE = ("order", "flags", "priors", "glacier", "mist", "merged")
FULL = (*INFERENCE, "fragment", "flare")
CONFIGS = {
    "inference": (INFERENCE, "all"),
    "inference, shipped MIST only": (
        ("order", "flags", "priors", "glacier", "mist"),
        "all",
    ),
    "inference - priors": (("order", "flags", "glacier", "mist", "merged"), "all"),
    "inference - priors, shipped MIST only": (
        ("order", "flags", "glacier", "mist"),
        "all",
    ),
    "evidence only": (("flags", "glacier", "mist", "merged"), "all"),
    "union logit inputs only": (("order", "flags", "priors"), "all"),
    "inference, validation fit": (INFERENCE, "validation"),
    "full, validation fit": (FULL, "validation"),
    **{
        f"full - {group}": (
            tuple(name for name in FULL if name != group),
            "validation",
        )
        for group in ("glacier", "mist", "merged", "fragment", "flare")
    },
}


class ChallengeCLI(CLISettings):
    model_config = describe(
        "Rank-1 challenge judge on the class-2 union lists of the submission-15 "
        "order: per list, rank 1 against each challenger at ranks 2..K, a pairwise "
        "logistic or GBDT on challenger-minus-rank-1 evidence (union logit inputs, "
        "GLACIER, shipped and merged MIST, fragment scorer, FLARE) plus list gate "
        "features, fitted 5-fold by structure on pool-row truths (validation plus "
        "full-list mined rows, mined held out never fitted, class 2 80% COCONUT); "
        "threshold and depth chosen inside each training split. Writes rows.parquet, "
        "report.json and the judges"
    )

    output: Path = Field(
        default=Path("outputs/experiments/rank1-challenge"),
        description="Directory to write",
    )
    kinds: list[str] = Field(
        default=["logistic", "gbdt"], description="Judge models to fit"
    )
    configs: list[str] = Field(
        default=list(CONFIGS), description="Evidence configurations to run"
    )
    dump: bool = Field(
        default=False,
        description="With --order refitted, also write check-candidates.parquet: "
        "validation class-2 union candidates (shipped truths) ordered by the all-row "
        "refitted union weights, for check_rank1_bundle.py",
    )
    modes: list[str] = Field(
        default=["swap", "insert"], description="swap to rank 1, or insert at rank 2"
    )
    order: str = Field(
        default="shipped",
        description="Base order: shipped (submission-15 union logit) or refitted "
        "(union logit refitted 5-fold on pool-row truths)",
    )

    def cli_cmd(self) -> None:
        main(self)


def row_meta() -> pl.DataFrame:
    return pl.read_parquet(refit.WORK / "rows-hybrid.parquet").select(
        "row",
        "source",
        "structure",
        "library",
        "class",
        "novel",
        "documented",
        "coconut",
        "held_out",
        "fold",
        "eligible",
        "spectral_top",
    )


def candidate_flags() -> pl.DataFrame:
    validation = pl.read_parquet(
        refit.JOINT / "tables-64" / "tables.parquet",
        columns=["row", "key", "in_spectral", "spectral_cosine", "coconut"],
    ).with_columns(pl.col("row").cast(pl.Int64))
    index = pl.read_parquet(
        refit.WORK / "queries" / "molecules.parquet", columns=["molecule_id"]
    ).with_row_index("index")
    mined = (
        pl.read_parquet(
            refit.WORK / "mined" / "tables.parquet",
            columns=["molecule_id", "key", "in_spectral", "spectral_cosine", "coconut"],
        )
        .join(index, on="molecule_id")
        .select(
            row=refit.OFFSETS["mined"] + pl.col("index").cast(pl.Int64),
            key="key",
            in_spectral="in_spectral",
            spectral_cosine="spectral_cosine",
            coconut="coconut",
        )
    )
    return (
        pl.concat([validation, mined], how="vertical_relaxed")
        .unique(["row", "key"], keep="first")
        .select(
            "row",
            "key",
            table_spectral=pl.col("in_spectral").cast(pl.Float64),
            table_cosine=pl.col("spectral_cosine").cast(pl.Float64),
            table_coconut=(pl.col("coconut") > 0).cast(pl.Float64),
        )
    )


def member_coconut() -> pl.DataFrame:
    members = pl.read_parquet(
        refit.JOINT / "v4-64" / "wide" / "members-2000.parquet",
        columns=["source", "id", "key"],
    ).filter(pl.col("key").is_not_null())
    labelled = np.load(refit.BUNDLE / "coconut.npy")
    inside = np.load(priors.POOL / "coconut.npy", mmap_mode="r")
    extra = np.load(priors.POOL.parent / "rows" / "coconut.npy")
    ids = members["id"].to_numpy()
    size = len(inside)
    pool = members["source"].to_numpy() == "pool"
    flags = np.where(
        pool,
        np.where(
            ids < size,
            np.asarray(inside[np.clip(ids, 0, size - 1)]),
            extra[np.clip(ids - size, 0, len(extra) - 1)],
        ),
        labelled[np.clip(ids, 0, len(labelled) - 1)],
    )
    return (
        members.with_columns(member_coconut=pl.Series((flags > 0).astype(np.float64)))
        .select("key", "member_coconut")
        .unique("key", keep="first")
    )


def head_formulas(union: pl.DataFrame) -> pl.DataFrame:
    texts = union.filter("head")["smiles"].unique().to_list()
    return pl.DataFrame(
        {
            "smiles": texts,
            "head_formula": [
                smiles_key(text)
                for text in tqdm(texts, desc="formulas", mininterval=10)
            ],
        },
        schema={"smiles": pl.String, "head_formula": pl.Int64},
    )


def candidates(meta: pl.DataFrame) -> pl.DataFrame:
    kept = meta.filter(
        pl.col("eligible"), pl.col("source").is_in(["validation", "mined"])
    ).select("row")
    union = (
        pl.scan_parquet(refit.WORK / "union-new.parquet")
        .select(
            pl.col("row").cast(pl.Int64),
            "key",
            "smiles",
            "head",
            "offset",
            *refit.UNION_NAMES,
        )
        .join(kept.lazy(), on="row")
        .join(
            pl.scan_parquet(MERGED).select(
                pl.col("row").cast(pl.Int64),
                "key",
                merged_mist_cosine="mist_cosine",
                merged_blend_cosine="blend_cosine",
            ),
            on=["row", "key"],
            how="left",
        )
        .collect()
    )
    answers = refit.true_keys(refit.WORK)
    leaders = pl.read_parquet(refit.WORK / "leaders-new.parquet").select(
        "row", member_formula="formula"
    )
    union = (
        union.join(answers, on="row", how="left")
        .join(
            meta.select("row", "class", "structure", "library", "spectral_top"),
            on="row",
        )
        .with_columns(truth=pl.col("key") == pl.col("answer").fill_null(""))
        .filter(~((pl.col("class") == "class 3") & pl.col("truth") & ~pl.col("head")))
        .drop("answer", "class")
        .join(candidate_flags(), on=["row", "key"], how="left")
        .join(member_coconut(), on="key", how="left")
        .join(leaders, on="row", how="left")
    )
    union = union.join(head_formulas(union), on="smiles", how="left").with_columns(
        spectral=pl.col("table_spectral").fill_null(0.0),
        spectral_cosine=pl.col("table_cosine").fill_null(0.0),
        coconut=pl.col("table_coconut").fill_null(pl.col("member_coconut")),
        formula=pl.when("head")
        .then(pl.col("head_formula"))
        .otherwise(pl.col("member_formula")),
    )
    fragments = pl.read_parquet(FRAGMENTS)
    flare = pl.read_parquet(FLARE, columns=["structure", "library", "smiles", "flare"])
    return (
        union.join(fragments, on=["structure", "library", "key"], how="left")
        .join(
            flare.with_columns(pl.col("structure").cast(pl.Int64)).unique(
                ["structure", "library", "smiles"]
            ),
            on=["structure", "library", "smiles"],
            how="left",
        )
        .drop(
            "table_spectral",
            "table_cosine",
            "table_coconut",
            "member_coconut",
            "member_formula",
            "head_formula",
            "structure",
            "library",
        )
    )


def ordered(union: pl.DataFrame, weights: dict) -> pl.DataFrame:
    value = sum((w * pl.col(name) for name, w in weights.items()), pl.lit(0.0))
    return union.with_columns(value=value).with_columns(
        place=pl.col("value").rank("ordinal", descending=True).over("row"),
        size=pl.len().over("row"),
    )


def refitted_weights(pooled: pl.DataFrame, meta: pl.DataFrame) -> pl.DataFrame:
    rows = meta.select("row", "source", "class", "novel", "documented", "coconut")
    fitting = (
        pooled.select("row", "truth", "offset", *refit.UNION_NAMES)
        .join(meta.select("row", "fold", "held_out", "source"), on="row")
        .filter((pl.col("source") == "validation") | ~pl.col("held_out"))
        .sort("row", maintain_order=True)
    )
    found = []
    for fold in [*range(FOLDS), -1]:
        part = fitting.filter(pl.col("fold") != fold) if fold >= 0 else fitting
        weights = refit.union_fit(part, rows, COCONUT_SHARE)
        found.append({"model": fold, **{f"w_{k}": v for k, v in weights.items()}})
        print(
            "union refit",
            fold,
            json.dumps({k: round(v, 3) for k, v in weights.items()}),
            flush=True,
        )
    table = pl.DataFrame(found)
    return (
        meta.select(
            "row", model=pl.when(pl.col("fold") >= 0).then("fold").otherwise(-1)
        )
        .join(table, on="model")
        .drop("model")
    )


def ordered_by(union: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    value = sum(
        (pl.col(name) * pl.col(f"w_{name}") for name in refit.UNION_NAMES), pl.lit(0.0)
    )
    return (
        union.drop("value", "place", "size")
        .join(table, on="row")
        .with_columns(value=value)
        .drop(table.columns[1:])
        .with_columns(
            place=pl.col("value").rank("ordinal", descending=True).over("row"),
            size=pl.len().over("row"),
        )
    )


def final_weights(folder: Path) -> dict:
    return json.loads((folder / "union-weights.json").read_text())


def pool_rows(union: pl.DataFrame, changes: list) -> pl.DataFrame:
    kept = [(row, values) for row, values in changes if values is not None]
    lost = sorted(row for row, values in changes if values is None)
    patch = pl.DataFrame(
        {
            "row": [row for row, _ in kept],
            **{
                f"p_{name}": [float(values[name]) for _, values in kept]
                for name in refit.UNION_NAMES
            },
        },
        schema={
            "row": pl.Int64,
            **{f"p_{name}": pl.Float64 for name in refit.UNION_NAMES},
        },
    )
    return (
        union.filter(~(pl.col("truth") & pl.col("row").is_in(lost)))
        .join(patch, on="row", how="left")
        .with_columns(
            pl.when(pl.col("truth") & pl.col("p_score").is_not_null())
            .then(pl.col(f"p_{name}"))
            .otherwise(pl.col(name))
            .alias(name)
            for name in refit.UNION_NAMES
        )
        .drop(*(f"p_{name}" for name in refit.UNION_NAMES))
    )


def truth_places(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.group_by("row").agg(
        truth_place=pl.col("place").filter("truth").first(),
        sampled=(pl.col("offset") != 0).any(),
    )


def labelled_pairs(frame: pl.DataFrame, groups, depth: int) -> pl.DataFrame:
    found = pairs(frame, groups, depth)
    truths = frame.filter("truth").select("row", truth_place="place")
    return found.join(truths, on="row", how="left").with_columns(
        label=pl.when(pl.col("truth_place") == pl.col("place"))
        .then(1.0)
        .when(pl.col("truth_place") == 1)
        .then(0.0)
        .otherwise(None)
    )


def row_weights(rows: pl.DataFrame) -> np.ndarray:
    coconut = rows["coconut"].to_numpy()
    others = int((~coconut).sum())
    share = COCONUT_SHARE if others else 1.0
    weights = np.where(
        coconut, share / max(int(coconut.sum()), 1), (1 - share) / max(others, 1)
    )
    return weights / weights.mean()


def best_choice(found: pl.DataFrame, probabilities: np.ndarray, depth: int):
    return (
        found.select("row", "place")
        .with_columns(probability=pl.Series(probabilities))
        .filter(pl.col("place") <= depth)
        .sort("row", "probability", descending=[False, True])
        .group_by("row", maintain_order=True)
        .agg(pl.col("place", "probability").first())
    )


def reciprocal(places: pl.Expr) -> pl.Expr:
    return pl.when(places <= GUESSES).then(1.0 / places).otherwise(0.0).fill_null(0.0)


def judged(
    places: pl.DataFrame,
    found: pl.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    depth: int,
    mode: str,
) -> pl.DataFrame:
    chosen = (
        best_choice(found, probabilities, depth)
        .filter(pl.col("probability") > threshold)
        .select("row", chosen="place")
    )
    return (
        places.join(chosen, on="row", how="left")
        .with_columns(judged_place=moved(pl.col("truth_place"), pl.col("chosen"), mode))
        .with_columns(
            before=reciprocal(pl.col("truth_place")),
            after=reciprocal(pl.col("judged_place")),
        )
    )


def select(
    places: pl.DataFrame,
    found: pl.DataFrame,
    probabilities: np.ndarray,
    weights: pl.DataFrame,
    mode: str,
) -> tuple[float, int, float]:
    base = places.join(weights, on="row")
    best = (None, None, -np.inf)
    for depth in DEPTHS:
        top = best_choice(found, probabilities, depth)
        frame = base.join(top, on="row", how="left")
        truth = frame["truth_place"].to_numpy().astype(np.float64)
        chosen = frame["place"].to_numpy().astype(np.float64)
        probability = frame["probability"].fill_null(-1.0).to_numpy()
        weight = frame["weight"].to_numpy()
        target = 1 if mode == "swap" else 2
        for threshold in THRESHOLDS:
            swap = probability > threshold
            after = truth.copy()
            valid = swap & ~np.isnan(truth)
            after[valid & (truth == chosen)] = target
            shift = valid & (truth >= target) & (truth < chosen)
            after[shift] = truth[shift] + 1
            gains = np.where(after <= GUESSES, 1 / after, 0.0)
            gains = np.nan_to_num(gains)
            value = float((gains * weight).sum() / weight.sum())
            if value > best[2] + 1e-9:
                best = (threshold, depth, value)
    return best


def fitted(found: pl.DataFrame, names: list[str], weights: pl.DataFrame, kind: str):
    usable = found.filter(pl.col("label").is_not_null()).join(weights, on="row")
    count = usable.group_by("row").agg(pl.len().alias("pairs"))
    usable = usable.join(count, on="row")
    return RankOneJudge.fit(
        usable.select(names).to_numpy().astype(np.float64),
        usable["label"].to_numpy(),
        (usable["weight"] / usable["pairs"]).to_numpy(),
        names,
        kind,
        max(DEPTHS),
    )


def crossfit(
    pool: pl.DataFrame,
    pool_places: pl.DataFrame,
    fit_rows: pl.DataFrame,
    names: list[str],
    kind: str,
    mode: str,
):
    weights = fit_rows.select("row", weight=pl.Series(row_weights(fit_rows)))
    folds = dict(fit_rows.select("row", "fold").iter_rows())
    fold_of = pool.select(pl.col("row").replace_strict(folds, default=-1)).to_series()
    out_of_fold = np.full(pool.height, np.nan)
    chosen = {}
    models = {}
    for fold in tqdm(range(FOLDS), desc=f"{kind} {mode}", mininterval=10):
        train = [f for f in range(FOLDS) if f != fold]
        inner = np.full(pool.height, np.nan)
        for held in train:
            subset = weights.filter(
                pl.col("row").replace_strict(folds, default=-1).is_in(train),
                pl.col("row").replace_strict(folds, default=-1) != held,
            )
            judge = fitted(
                pool.filter(pl.col("row").is_in(subset["row"].implode())),
                names,
                subset,
                kind,
            )
            mask = (fold_of == held).to_numpy()
            inner[mask] = judge.probabilities(
                pool.filter(fold_of == held).select(names).to_numpy().astype(np.float64)
            )
        mask = fold_of.is_in(train).to_numpy()
        threshold, depth, _ = select(
            pool_places.filter(pl.col("row").is_in(weights["row"].implode())).join(
                weights.filter(
                    pl.col("row").replace_strict(folds, default=-1).is_in(train)
                ).select("row"),
                on="row",
            ),
            pool.filter(mask),
            inner[mask],
            weights,
            mode,
        )
        subset = weights.filter(
            pl.col("row").replace_strict(folds, default=-1).is_in(train)
        )
        judge = fitted(
            pool.filter(pl.col("row").is_in(subset["row"].implode())),
            names,
            subset,
            kind,
        )
        judge.threshold, judge.depth, judge.mode = threshold, depth, mode
        models[fold] = judge
        chosen[fold] = (threshold, depth)
        mask = (fold_of == fold).to_numpy()
        out_of_fold[mask] = judge.probabilities(
            pool.filter(mask).select(names).to_numpy().astype(np.float64)
        )
    mask = ~np.isnan(out_of_fold)
    threshold, depth, _ = select(
        pool_places.join(weights.select("row"), on="row"),
        pool.filter(mask),
        out_of_fold[mask],
        weights,
        mode,
    )
    judge = fitted(
        pool.filter(pl.col("row").is_in(weights["row"].implode())), names, weights, kind
    )
    judge.threshold, judge.depth, judge.mode = threshold, depth, mode
    models["all"] = judge
    chosen["all"] = (threshold, depth)
    return models, chosen


def applied(
    models, frame: pl.DataFrame, places: pl.DataFrame, meta: pl.DataFrame, names
):
    owner = meta.select(
        "row",
        model=pl.when(pl.col("source") == "validation")
        .then(pl.col("fold").cast(pl.String))
        .when(pl.col("held_out"))
        .then(pl.lit("all"))
        .otherwise(pl.lit(None)),
    )
    parts = []
    for key, judge in models.items():
        rows = owner.filter(pl.col("model") == str(key)).select("row")
        found = frame.join(rows, on="row")
        if not found.height:
            continue
        probabilities = judge.probabilities(
            found.select(names).to_numpy().astype(np.float64)
        )
        parts.append(
            judged(
                places.join(rows, on="row"),
                found,
                probabilities,
                judge.threshold,
                judge.depth,
                judge.mode,
            )
        )
    return pl.concat(parts, how="diagonal_relaxed")


def clustered(values: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    mean = values.mean()
    _, owner = np.unique(groups, return_inverse=True)
    sums = np.bincount(owner, weights=values - mean)
    return float(mean), float(np.sqrt((sums**2).sum()) / len(values))


def mixed(frame: pl.DataFrame, column: str) -> dict:
    parts = {}
    for flag in (True, False):
        part = frame.filter(pl.col("coconut") == flag)
        parts[flag] = clustered(part[column].to_numpy(), part["structure"].to_numpy())
    mean = COCONUT_SHARE * parts[True][0] + (1 - COCONUT_SHARE) * parts[False][0]
    error = np.sqrt(
        (COCONUT_SHARE * parts[True][1]) ** 2
        + ((1 - COCONUT_SHARE) * parts[False][1]) ** 2
    )
    return {
        "mix": round(100 * mean, 2),
        "se": round(100 * float(error), 2),
        "coconut": round(100 * parts[True][0], 2),
        "other": round(100 * parts[False][0], 2),
    }


def summary(result: pl.DataFrame, levels: pl.DataFrame) -> dict:
    frame = levels.join(
        result.select("row", "after", "chosen"), on="row", how="left"
    ).with_columns(
        after=pl.col("after").fill_null(pl.col("before")),
        gain=pl.col("after").fill_null(pl.col("before")) - pl.col("before"),
    )
    validation = frame.filter(
        pl.col("source") == "validation", pl.col("class") == "class 2"
    )
    held = frame.filter(pl.col("source") == "mined", pl.col("held_out"))
    found = {
        "validation 80/20": mixed(validation, "gain"),
        "validation novel 80/20": mixed(validation.filter("novel"), "gain"),
        "validation 80/20 vs shipped order": mixed(
            validation.with_columns(total=pl.col("after") - pl.col("reference")),
            "total",
        ),
        "mined held out vs shipped order": round(
            100 * float((held["after"] - held["reference"]).mean()), 2
        ),
        "validation level before, after": [
            mixed(validation, "before")["mix"],
            mixed(validation, "after")["mix"],
        ],
        "mined held out": dict(
            zip(
                ("gain", "se"),
                (
                    round(100 * v, 2)
                    for v in clustered(
                        held["gain"].to_numpy(), held["structure"].to_numpy()
                    )
                ),
            )
        )
        | {
            "before": round(100 * held["before"].mean(), 2),
            "after": round(100 * held["after"].mean(), 2),
        },
    }
    for name, part in (("validation class 2", validation), ("mined held out", held)):
        moved_rows = part.filter(pl.col("chosen").is_not_null())
        found[f"swaps, {name}"] = {
            "lists": moved_rows.height,
            "right": int((moved_rows["truth_place"] == moved_rows["chosen"]).sum()),
            "wrong": int((moved_rows["truth_place"] == 1).sum()),
            "neutral": int(
                (
                    (moved_rows["truth_place"] != moved_rows["chosen"])
                    & (moved_rows["truth_place"] != 1)
                )
                .fill_null(True)
                .sum()
            ),
            "of union lists": part.filter(pl.col("in_union")).height,
        }
    for name in ("class 1", "class 3"):
        part = frame.filter(
            pl.col("source") == "validation",
            pl.col("class") == name,
            pl.col("in_union"),
        )
        found[f"guard {name}"] = {
            "rows": part.height,
            "before": round(part["before"].mean(), 4),
            "after": round(part["after"].mean(), 4),
            "swaps": int(part["chosen"].is_not_null().sum()),
        }
    return found


def main(cli: ChallengeCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=True)
    meta = row_meta()
    settings = priors.PriorsCLI.model_construct(
        output=cli.output, work=refit.WORK, arm="new", refit=False, stages=STAGES
    )
    counterfactual, _, changes = priors.counterfactual(settings)
    weights = json.loads(SHIPPED.read_text())["union_weights"]
    union = candidates(meta)
    shipped = ordered(union, weights)
    pooled = ordered(pool_rows(union, changes), weights)
    del union
    if cli.order == "refitted":
        table = refitted_weights(pooled, meta)
        final = table.join(meta.filter(pl.col("fold") < 0).select("row"), on="row").row(
            0, named=True
        )
        (cli.output / "union-weights.json").write_text(
            json.dumps(
                {name: final[f"w_{name}"] for name in refit.UNION_NAMES}, indent=1
            )
            + "\n"
        )
        if cli.dump:
            ordered(shipped, final_weights(cli.output)).join(
                meta.filter(
                    pl.col("source") == "validation", pl.col("class") == "class 2"
                ).select("row"),
                on="row",
            ).select(
                "row",
                "key",
                "smiles",
                "head",
                "truth",
                *refit.UNION_NAMES,
                "value",
                "place",
                "size",
                "spectral",
                "spectral_cosine",
                "coconut",
                "formula",
                "spectral_top",
            ).write_parquet(cli.output / "check-candidates.parquet")
        shipped, pooled = ordered_by(shipped, table), ordered_by(pooled, table)
    print(
        "coverage in the final top 10 (truth, other):",
        shipped.filter(pl.col("place") <= 10)
        .group_by("truth")
        .agg(
            pl.len(),
            pl.col("coconut").is_not_null().mean(),
            pl.col("formula").is_not_null().mean(),
            pl.col("evidence").is_not_null().mean(),
            pl.col("flare").is_not_null().mean(),
            pl.col("merged_mist_cosine").is_not_null().mean(),
        ),
        sep="\n",
        flush=True,
    )
    places = {
        "pool": truth_places(pooled),
        "shipped": truth_places(shipped),
    }
    unions = set(places["shipped"]["row"].to_list())
    levels = {}
    for name, column in (("pool", "pool row"), ("shipped", "baseline")):
        level = (
            meta.filter(
                pl.col("eligible"), pl.col("source").is_in(["validation", "mined"])
            )
            .join(
                counterfactual.select("row", reference=pl.col(column)),
                on="row",
                how="left",
            )
            .join(places[name].select("row", "truth_place"), on="row", how="left")
            .with_columns(
                in_union=pl.col("row").is_in(sorted(unions)),
                own=reciprocal(pl.col("truth_place")),
            )
            .with_columns(
                before=pl.when("in_union").then("own").otherwise(pl.col("reference"))
            )
        )
        check = level.filter("in_union", pl.col("reference").is_not_null())
        print(
            name,
            "reconstruction against the pool-prior probe:",
            check.select(
                pl.len(),
                (pl.col("own") - pl.col("reference")).abs().max().alias("max gap"),
                pl.col("own").mean(),
                pl.col("reference").mean(),
            ),
            sep="\n",
            flush=True,
        )
        levels[name] = level.filter(
            (pl.col("class") != "class 2") | pl.col("reference").is_not_null()
        ).with_columns(pl.col("before").fill_null(0.0))
    report = {}
    rows_out = []
    fit_pool = meta.join(places["pool"].select("row", "sampled"), on="row").filter(
        pl.col("class") == "class 2",
        pl.col("eligible"),
        ~pl.col("sampled"),
        (pl.col("source") == "validation")
        | ((pl.col("source") == "mined") & ~pl.col("held_out")),
    )
    for config in cli.configs:
        groups, fit_set = CONFIGS[config]
        names = design_names(groups)
        frames = {
            name: labelled_pairs(frame, groups, max(DEPTHS))
            for name, frame in (("pool", pooled), ("shipped", shipped))
        }
        fit_rows = (
            fit_pool
            if fit_set == "all"
            else fit_pool.filter(pl.col("source") == "validation")
        )
        for kind in cli.kinds:
            for mode in cli.modes:
                label = f"{config} | {kind} | {mode}"
                models, chosen = crossfit(
                    frames["pool"], places["pool"], fit_rows, names, kind, mode
                )
                found = {
                    "threshold, depth by fold": {str(k): v for k, v in chosen.items()}
                }
                for name in ("pool", "shipped"):
                    result = applied(models, frames[name], places[name], meta, names)
                    found[name] = summary(result, levels[name])
                    rows_out.append(
                        result.select(
                            "row", "chosen", "truth_place", "judged_place"
                        ).with_columns(arm=pl.lit(label), truths=pl.lit(name))
                    )
                if kind == "logistic" and mode == "swap":
                    judge = models["all"]
                    judge.groups = groups
                    found["coefficients"] = dict(
                        zip(names + ["bias"], np.round(judge.coefficients, 3).tolist())
                    )
                    judge.save(
                        cli.output
                        / f"judge-{config.replace(' ', '-').replace(',', '')}.json"
                    )
                report[label] = found
                print(
                    label,
                    json.dumps({k: v for k, v in found.items() if k != "coefficients"}),
                    flush=True,
                )
    pl.concat(rows_out, how="diagonal_relaxed").write_parquet(
        cli.output / "rows.parquet"
    )
    (cli.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    CliApp.run(ChallengeCLI)
