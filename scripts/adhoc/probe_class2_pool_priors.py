import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.inference.ranking import FEATURES, MATCHED_NAMES, CandidateScorer
from enveda_casmi.inference.retrieval import prior_features, raw_priors
from scripts.adhoc import refit_coconut_class2 as refit
from scripts.adhoc.probe_class2_board_gap import mass_frame

GUESSES = 25
GATE = 0.9
CAP = 2000
PRIOR_NAMES = ("coconut", "log_cid", "substances", "articles")
PRIOR_FILES = ("coconut", "cids", "substances", "articles")
DATABASES = ("chebi", "pubchemlite", "annotations")
POOL = Path("data/prepared/retrieval-v1-62af54aa18f0/pool")
OTHER_STRIDE = 25
COCONUT_WINDOW = 5.0
OTHER_WINDOW = 1.0
SEED = 0
FINALS = {"new": "new | old matched", "old": "old"}


class PriorsCLI(CLISettings):
    model_config = describe(
        "Class-2 truths as ordinary pool rows: each validation and held-out mined "
        "class-2 truth gets the priors (COCONUT, lowest CID, substances, articles) of a "
        "random pool row of its mass (COCONUT rows for COCONUT truths, other rows "
        "otherwise), propagated through the pre-ranker list, the submission-15 hybrid "
        "scorer, the same-formula member cap and the version 5 union logit; arm "
        "'pool priors, no memberships' also zeroes ChEBI, PubChemLite and annotations. "
        "Writes priors.parquet and priors.json"
    )

    output: Path = Field(description="Directory to write")
    work: Path = Field(default=refit.WORK, description="class2-coconut folder")
    arm: str = Field(
        default="new", description="new (submission 15) or old (shipped v8)"
    )
    refit: bool = Field(
        default=False, description="Refit the union logit on pool-row truths"
    )
    stages: Path = Field(
        default=Path("outputs/experiments/class2-board-gap/stages.parquet"),
        description="stages.parquet of probe_class2_board_gap.py",
    )

    def cli_cmd(self) -> None:
        main(self)


def selected_rows(work: Path) -> pl.DataFrame:
    return pl.read_parquet(work / "rows-hybrid.parquet").filter(
        pl.col("class") == "class 2",
        pl.col("eligible"),
        (pl.col("source") == "validation") | (pl.col("source") == "mined"),
    )


def truth_features(work: Path, rows: pl.DataFrame) -> pl.DataFrame:
    wanted = rows.select("row")
    validation = refit.validation_rows().filter("truth").join(wanted, on="row")
    mined = refit.mined_rows(work, "mined").filter("truth").join(wanted, on="row")
    columns = ["row", *FEATURES]
    return pl.concat(
        [validation.select(columns), mined.select(columns)], how="vertical_relaxed"
    )


def list_scores(work: Path, rows: pl.DataFrame) -> pl.DataFrame:
    validation = (
        pl.read_parquet(
            refit.JOINT / "tables-64" / "rows.parquet",
            columns=["structure", "library", "class", "fingerprint_scores"],
        )
        .filter(pl.col("class") == "class 2")
        .join(
            rows.filter(pl.col("source") == "validation").select(
                "row", "structure", "library"
            ),
            on=["structure", "library"],
        )
        .select("row", scores="fingerprint_scores")
    )
    index = (
        pl.read_parquet(work / "queries" / "molecules.parquet", columns=["molecule_id"])
        .with_row_index("index")
        .select(
            "molecule_id",
            row=refit.OFFSETS["mined"] + pl.col("index").cast(pl.Int64),
        )
    )
    mined = (
        pl.read_parquet(
            work / "mined" / "lists.parquet",
            columns=["molecule_id", "fingerprint_scores"],
        )
        .join(index, on="molecule_id")
        .join(rows.select("row"), on="row")
        .select("row", scores="fingerprint_scores")
    )
    return pl.concat([validation, mined])


class PoolDraws:
    def __init__(self, work: Path):
        size = len(np.load(POOL / "coconut.npy", mmap_mode="r"))
        masses = np.load(work / "pool_masses.npy", mmap_mode="r")
        coconut = np.load(POOL / "coconut.npy")
        inside = np.flatnonzero(coconut > 0)
        others = np.flatnonzero(coconut[::OTHER_STRIDE] == 0) * OTHER_STRIDE
        del coconut
        self.groups = {}
        for flag, ids in ((True, inside), (False, others)):
            values = np.asarray(masses[ids])
            order = np.argsort(values)
            self.groups[flag] = (values[order], ids[order])
        self.size = size

    def draw(self, masses: np.ndarray, coconut: np.ndarray) -> np.ndarray:
        generator = np.random.default_rng(SEED)
        chosen = np.zeros(len(masses), dtype=np.int64)
        for index, (mass, flag) in enumerate(zip(masses, coconut, strict=True)):
            values, ids = self.groups[bool(flag)]
            width = COCONUT_WINDOW if flag else OTHER_WINDOW
            low, high = np.searchsorted(values, [mass - width, mass + width])
            chosen[index] = ids[generator.integers(low, max(high, low + 1))]
        return raw_priors(POOL, chosen)


def scorers(work: Path, arm: str) -> tuple[CandidateScorer, CandidateScorer]:
    old = CandidateScorer.load(refit.GLACIER / "scorer.json")
    return old, CandidateScorer.load(work / "scorer-new.json") if arm == "new" else old


def hybrid(
    old: CandidateScorer, new: CandidateScorer, features: np.ndarray
) -> np.ndarray:
    columns = [FEATURES.index(name) for name in MATCHED_NAMES]
    matched = old.matched.scores(features[:, columns])
    opened = new.open.scores(features)
    return np.where(
        features[:, FEATURES.index("spectral_top")] >= GATE, matched, opened
    )


def preranker_terms() -> tuple[np.ndarray, np.ndarray]:
    values = json.loads((refit.BUNDLE / "preranker.json").read_text())
    places = [values["features"].index(name) for name in PRIOR_NAMES]
    return (
        np.array(values["scale"])[places],
        np.array(values["weights"])[places],
    )


def other_scores(
    work: Path, rows: pl.DataFrame, answers: pl.DataFrame, arm: str
) -> pl.DataFrame:
    return (
        pl.scan_parquet(work / "scores.parquet")
        .join(rows.select("row").lazy(), on="row")
        .join(answers.lazy(), on="row")
        .select(
            "row",
            truth=pl.col("key") == pl.col("answer"),
            hybrid=pl.when(pl.col("spectral_top") >= GATE)
            .then(pl.col("old"))
            .otherwise(pl.col(arm)),
        )
        .group_by("row")
        .agg(
            pl.col("hybrid")
            .filter(~pl.col("truth"))
            .sort(descending=True)
            .alias("others"),
            pl.col("hybrid").filter("truth").first().alias("truth_hybrid"),
        )
        .collect()
    )


def union_frames(
    work: Path, rows: pl.DataFrame, answers: pl.DataFrame, weights: dict, arm: str
):
    value = sum((w * pl.col(name) for name, w in weights.items()), pl.lit(0.0))
    union = (
        pl.scan_parquet(work / f"union-{arm}.parquet")
        .select(
            pl.col("row").cast(pl.Int64), "key", "head", *refit.UNION_NAMES, value=value
        )
        .join(rows.select("row").lazy(), on="row")
        .join(answers.lazy(), on="row")
        .with_columns(truth=pl.col("key") == pl.col("answer"))
        .collect()
    )
    others = (
        union.filter(~pl.col("truth"))
        .group_by("row")
        .agg(
            pl.col("value").sort(descending=True).alias("union_others"),
            pl.col("score").filter("head").min().alias("head_floor"),
            (~pl.col("head")).sum().alias("members"),
            pl.col("prior").filter(~pl.col("head")).min().alias("member_floor"),
        )
    )
    truths = union.filter("truth").select(
        "row", union_head="head", **{f"u_{name}": name for name in refit.UNION_NAMES}
    )
    return others.join(truths, on="row", how="left")


def fused_frames(work: Path, rows: pl.DataFrame, arm: str) -> pl.DataFrame:
    leaders = pl.read_parquet(work / f"leaders-{arm}.parquet").filter(
        pl.col("formula") < 0
    )
    head = (
        pl.read_parquet(work / f"head-{arm}.parquet", columns=["row", "truth", "fused"])
        .join(leaders.select("row"), on="row")
        .join(rows.select("row"), on="row")
    )
    return head.group_by("row").agg(
        pl.col("fused")
        .filter(~pl.col("truth"))
        .sort(descending=True)
        .alias("fused_others"),
        pl.col("fused").filter("truth").first().alias("fused_truth"),
    )


def leader_truths(cli: PriorsCLI, rows: pl.DataFrame) -> pl.DataFrame:
    truths = pl.read_parquet(cli.stages, columns=["row", "truth_formula"])
    return (
        pl.read_parquet(cli.work / f"leaders-{cli.arm}.parquet")
        .join(truths, on="row")
        .select("row", leader_formula_true=pl.col("formula") == pl.col("truth_formula"))
    )


def place(value: float, others: np.ndarray | None) -> int:
    if others is None or len(others) == 0:
        return 1
    return 1 + int(np.sum(np.asarray(others) > value))


def counterfactual(cli: PriorsCLI) -> tuple[pl.DataFrame, pl.DataFrame, list]:
    rows = selected_rows(cli.work)
    answers = refit.true_keys(cli.work).join(rows.select("row"), on="row")
    union_weights = json.loads((cli.work / "report.json").read_text())[cli.arm][
        "union weights, all rows"
    ]
    fused_weight = json.loads((refit.GLACIER / "rerank.json").read_text())["weights"][
        "score"
    ]
    features = truth_features(cli.work, rows)
    frame = (
        rows.select(
            "row",
            "source",
            "structure",
            "novel",
            "documented",
            "held_out",
            final=pl.col(FINALS[cli.arm]),
            truth_coconut=pl.col("coconut"),
            row_top=pl.col("spectral_top"),
        )
        .join(features, on="row", how="left")
        .join(list_scores(cli.work, rows), on="row", how="left")
        .join(mass_frame(cli.work), on="row", how="left")
        .join(other_scores(cli.work, rows, answers, cli.arm), on="row", how="left")
        .join(
            union_frames(cli.work, rows, answers, union_weights, cli.arm),
            on="row",
            how="left",
        )
        .join(fused_frames(cli.work, rows, cli.arm), on="row", how="left")
        .join(leader_truths(cli, rows), on="row", how="left")
        .sort("row")
    )
    labelled = np.stack(
        [np.load(refit.BUNDLE / f"{name}.npy") for name in PRIOR_FILES], axis=1
    ).astype(np.float64)
    old_raw = labelled[frame["structure"].to_numpy()]
    draws = PoolDraws(cli.work)
    new_raw = draws.draw(frame["mass"].to_numpy(), frame["truth_coconut"].to_numpy())
    del draws
    old_terms, new_terms = prior_features(old_raw), prior_features(new_raw)
    scale, weights = preranker_terms()
    shift = ((new_terms - old_terms) / scale) @ weights
    old_scorer, new_scorer = scorers(cli.work, cli.arm)
    listed = frame["in_fingerprint"].is_not_null().to_numpy()
    base = np.nan_to_num(frame.select(FEATURES).to_numpy().astype(np.float64))
    changed = base.copy()
    prior_columns = [FEATURES.index(name) for name in PRIOR_NAMES]
    changed[:, prior_columns] = new_terms
    reciprocal = base[:, FEATURES.index("fingerprint_reciprocal")]
    in_list = reciprocal > 0
    positions = np.where(
        in_list, np.round(1 / np.maximum(reciprocal, 1e-9)) - 1, -1
    ).astype(int)
    kept = np.ones(len(frame), dtype=bool)
    for index, scores in enumerate(frame["scores"].to_list()):
        if not in_list[index] or scores is None:
            continue
        scores = np.asarray(scores)
        position = min(positions[index], len(scores) - 1)
        moved = scores[position] + shift[index]
        rest = np.delete(scores, position)
        new_position = int(np.sum(rest > moved))
        full = len(scores) >= 100
        if full and moved < rest.min():
            kept[index] = False
            changed[index, FEATURES.index("in_fingerprint")] = 0.0
            changed[index, FEATURES.index("fingerprint_reciprocal")] = 0.0
        else:
            changed[index, FEATURES.index("fingerprint_reciprocal")] = 1 / (
                new_position + 1
            )
    in_table = listed & (
        kept
        | (base[:, FEATURES.index("in_novo")] > 0)
        | (base[:, FEATURES.index("in_spectral")] > 0)
    )
    delta = hybrid(old_scorer, new_scorer, changed) - hybrid(
        old_scorer, new_scorer, base
    )
    delta = np.where(listed, delta, 0.0)
    drawn = membership_draws(cli.work, frame["truth_coconut"].to_numpy())
    records = frame.to_dicts()
    settings = {
        "baseline": None,
        "pool priors": "kept",
        "pool row": "drawn",
        "pool priors, no memberships": "zero",
    }
    results = {arm: [] for arm in settings}
    truth_values = {"baseline": [], "pool row": []}
    truth_kinds = {"baseline": [], "pool row": []}
    changes = []
    for index, record in enumerate(records):
        for arm, members in settings.items():
            if members is None:
                found, values = final_place(
                    record,
                    0.0,
                    0.0,
                    listed[index],
                    None,
                    union_weights,
                    fused_weight,
                    listed[index],
                    True,
                )
            else:
                memberships = {
                    "kept": None,
                    "zero": (0.0, 0.0, 0.0),
                    "drawn": tuple(drawn[index]),
                }[members]
                found, values = final_place(
                    record,
                    float(delta[index]),
                    float(shift[index]),
                    bool(in_table[index]),
                    memberships,
                    union_weights,
                    fused_weight,
                    listed[index],
                    False,
                )
                if arm == "pool row" and record["union_others"] is not None:
                    changes.append(
                        (
                            record["row"],
                            values
                            if values is None or values["kind"] == "union"
                            else None,
                        )
                    )
            results[arm].append(found)
            if arm in ("baseline", "pool row"):
                truth_values[arm].append(None if values is None else values["value"])
                truth_kinds[arm].append(None if values is None else values["kind"])
    output = frame.select(
        "row",
        "source",
        "structure",
        "novel",
        "documented",
        "held_out",
        "final",
        "mass",
        coconut=pl.col("truth_coconut"),
        spectral_top=pl.col("row_top"),
    ).with_columns(
        shift=pl.Series(shift),
        dropped_from_list=pl.Series(listed & ~kept),
        old_substances=pl.Series(old_raw[:, 2]),
        new_substances=pl.Series(new_raw[:, 2]),
        new_documented=pl.Series(new_raw[:, 3] > 0),
        fingerprint_25_before=pl.Series(
            listed
            & (base[:, FEATURES.index("fingerprint_reciprocal")] >= 1 / GUESSES - 1e-9)
        ),
        fingerprint_25_after=pl.Series(
            in_table
            & (
                changed[:, FEATURES.index("fingerprint_reciprocal")]
                >= 1 / GUESSES - 1e-9
            )
        ),
        scorer_place_before=pl.Series(
            [
                place(r["truth_hybrid"], r["others"]) if flag else 10**6
                for r, flag in zip(records, listed, strict=True)
            ]
        ),
        scorer_place_after=pl.Series(
            [
                place(r["truth_hybrid"] + d, r["others"]) if flag else 10**6
                for r, d, flag in zip(records, delta, in_table, strict=True)
            ]
        ),
        **{
            arm: pl.Series([1 / p if p <= GUESSES else 0.0 for p in places])
            for arm, places in results.items()
        },
        **{
            f"truth_value, {arm}": pl.Series(values, dtype=pl.Float64)
            for arm, values in truth_values.items()
        },
        **{
            f"order, {arm}": pl.Series(values, dtype=pl.String)
            for arm, values in truth_kinds.items()
        },
    )
    del records, frame, base, changed
    return output, answers, changes


def main(cli: PriorsCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=True)
    output, answers, changes = counterfactual(cli)
    if cli.refit:
        output = output.join(
            union_refit(cli, answers, changes), on="row", how="left"
        ).with_columns(
            pl.col(
                "pool row, control union refit", "pool row, refitted union"
            ).fill_null(pl.col("pool row"))
        )
    output.write_parquet(cli.output / f"priors-{cli.arm}.parquet")
    report(output, cli.output, cli.arm)


def membership_draws(work: Path, coconut: np.ndarray) -> np.ndarray:
    members = pl.read_parquet(
        refit.JOINT / "v4-64" / "wide" / "members-2000.parquet",
        columns=["source", "id", "key"],
    ).filter(pl.col("source") == "pool")
    inside = np.load(POOL / "coconut.npy", mmap_mode="r")
    extra = np.load(POOL.parent / "rows" / "coconut.npy")
    ids = members["id"].to_numpy()
    size = len(inside)
    flags = (
        np.where(
            ids < size,
            np.asarray(inside[np.minimum(ids, size - 1)]),
            extra[np.maximum(ids - size, 0)],
        )
        > 0
    )
    union = (
        pl.scan_parquet(work / "union-new.parquet")
        .filter(~pl.col("head"))
        .select("key", *DATABASES)
        .unique("key", maintain_order=True)
        .collect()
        .join(
            members.with_columns(coconut=pl.Series(flags))
            .select("key", "coconut")
            .unique("key", maintain_order=True),
            on="key",
        )
        .sort("key")
    )
    generator = np.random.default_rng(SEED + 1)
    pools = {
        flag: union.filter(pl.col("coconut") == flag).select(DATABASES).to_numpy()
        for flag in (True, False)
    }
    return np.stack(
        [
            pools[bool(flag)][generator.integers(len(pools[bool(flag)]))]
            for flag in coconut
        ]
    )


def final_place(
    record, delta, shift, in_table, memberships, weights, fused_weight, listed, baseline
):
    lost = 10**6, None
    if not listed and record["u_score"] is None:
        return lost
    matched = record["row_top"] >= GATE
    scorer_place = None
    if listed and in_table:
        scorer_place = place(record["truth_hybrid"] + delta, record["others"])
    scored = (
        {"kind": "scorer", "value": record["truth_hybrid"] + delta}
        if scorer_place is not None
        else None
    )
    if matched:
        return (scorer_place if scorer_place is not None else 10**6), scored
    if record["union_others"] is not None:
        if record["u_score"] is None:
            return lost
        head = scorer_place is not None and scorer_place <= GUESSES
        if not head and not baseline:
            if record["union_head"] and not record["leader_formula_true"]:
                return lost
            if (
                record["members"] >= CAP - 10
                and record["u_prior"] + shift < record["member_floor"]
            ):
                return lost
        values = {name: record[f"u_{name}"] for name in refit.UNION_NAMES}
        if record["union_head"] and not head and not in_table:
            values["score"], values["unscored"] = record["head_floor"], 1.0
        elif in_table:
            values["score"] = values["score"] + delta
        values["prior"] = values["prior"] + shift
        if memberships is not None:
            values.update(zip(DATABASES, memberships, strict=True))
        value = sum(weights[name] * values[name] for name in weights)
        return place(value, record["union_others"]), values | {
            "kind": "union",
            "value": value,
        }
    if record["fused_others"] is not None:
        if (
            record["fused_truth"] is None
            or scorer_place is None
            or scorer_place > GUESSES
        ):
            return lost
        value = record["fused_truth"] + fused_weight * delta
        return place(value, record["fused_others"]), {"kind": "fused", "value": value}
    return (scorer_place if scorer_place is not None else 10**6), scored


def union_refit(cli: PriorsCLI, answers: pl.DataFrame, changes: list) -> pl.DataFrame:
    meta = (
        pl.read_parquet(cli.work / "rows-hybrid.parquet")
        .filter(pl.col("eligible"))
        .select(
            "row",
            "source",
            "class",
            "novel",
            "documented",
            "coconut",
            "fold",
            "held_out",
        )
    )
    every = refit.true_keys(cli.work)
    union = (
        pl.scan_parquet(cli.work / f"union-{cli.arm}.parquet")
        .select(
            pl.col("row").cast(pl.Int64), "key", "head", "offset", *refit.UNION_NAMES
        )
        .join(every.lazy(), on="row", how="left")
        .join(meta.lazy(), on="row")
        .with_columns(truth=pl.col("key") == pl.col("answer").fill_null(""))
        .filter(~((pl.col("class") == "class 3") & pl.col("truth") & ~pl.col("head")))
        .filter(pl.col("source").is_in(["validation", "mined"]))
        .drop("answer")
        .collect()
    )
    kept = [(row, values) for row, values in changes if values is not None]
    lost = {row for row, values in changes if values is None}
    patch = pl.DataFrame(
        {
            "row": [row for row, _ in kept],
            **{
                f"p_{name}": [values[name] for _, values in kept]
                for name in refit.UNION_NAMES
            },
        },
        schema={
            "row": pl.Int64,
            **{f"p_{name}": pl.Float64 for name in refit.UNION_NAMES},
        },
    )
    modified = (
        union.filter(~(pl.col("truth") & pl.col("row").is_in(sorted(lost))))
        .join(patch, on="row", how="left")
        .with_columns(
            pl.when(pl.col("truth") & pl.col("p_score").is_not_null())
            .then(pl.col(f"p_{name}"))
            .otherwise(pl.col(name))
            .alias(name)
            for name in refit.UNION_NAMES
        )
        .drop(*(f"p_{name}" for name in refit.UNION_NAMES))
        .sort("row", maintain_order=True)
    )
    training = (pl.col("source") == "validation") | (
        (pl.col("source") == "mined") & ~pl.col("held_out")
    )
    found = {}
    for label, fitted_on in (
        ("pool row, control union refit", union),
        ("pool row, refitted union", modified),
    ):
        fitting = fitted_on.filter(training)
        parts = []
        for fold in range(refit.FOLDS):
            weights = refit.union_fit(
                fitting.filter(pl.col("fold") != fold), meta, refit.COCONUT_SHARE
            )
            parts.append(
                refit.union_ranks(modified.filter(pl.col("fold") == fold), weights)
            )
        weights = refit.union_fit(fitting, meta, refit.COCONUT_SHARE)
        parts.append(refit.union_ranks(modified.filter(pl.col("fold") < 0), weights))
        found[label] = (
            pl.concat(parts)
            .rename({"reciprocal": label})
            .with_columns(pl.col("row").cast(pl.Int64))
        )
        print(
            label, json.dumps({k: round(v, 3) for k, v in weights.items()}), flush=True
        )
    joined = found["pool row, control union refit"].join(
        found["pool row, refitted union"], on="row"
    )
    with pl.Config(tbl_cols=20, tbl_width_chars=300):
        print(
            joined.join(meta, on="row")
            .filter(pl.col("source") == "validation")
            .group_by("class", "coconut")
            .agg(
                pl.len(),
                pl.col("pool row, control union refit").mean(),
                pl.col("pool row, refitted union").mean(),
            )
            .sort("class", "coconut"),
            flush=True,
        )
    return joined


def report(output: pl.DataFrame, folder: Path, arm_name: str) -> None:
    arms = [
        name
        for name in (
            "final",
            "baseline",
            "pool priors",
            "pool row",
            "pool priors, no memberships",
            "pool row, control union refit",
            "pool row, refitted union",
        )
        if name in output.columns
    ]
    found = {}
    views = {
        "validation by COCONUT, novel, documented": (
            output.filter(pl.col("source") == "validation"),
            ["coconut", "novel", "documented"],
        ),
        "validation by COCONUT": (
            output.filter(pl.col("source") == "validation"),
            ["coconut"],
        ),
        "validation by regime": (
            output.filter(pl.col("source") == "validation").with_columns(
                matched=pl.col("spectral_top") >= GATE
            ),
            ["matched"],
        ),
        "mined held out by novel, documented": (
            output.filter(pl.col("source") == "mined", pl.col("held_out")),
            ["novel", "documented"],
        ),
        "mined held out": (
            output.filter(pl.col("source") == "mined", pl.col("held_out")),
            ["source"],
        ),
    }
    with pl.Config(tbl_rows=40, tbl_cols=30, tbl_width_chars=300):
        for name, (part, by) in views.items():
            table = (
                part.group_by(by)
                .agg(
                    pl.len().alias("rows"),
                    *(pl.col(arm).mean().round(3).alias(arm) for arm in arms),
                    *(
                        (pl.col(arm) >= 1).mean().round(3).alias(f"{arm} top 1")
                        for arm in arms[2:]
                    ),
                    *(
                        (pl.col(arm) > 0).mean().round(3).alias(f"{arm} top 25")
                        for arm in arms[2:]
                    ),
                    pl.col("dropped_from_list").mean().round(3),
                    pl.col("shift").median().round(2).alias("median shift"),
                    pl.col("old_substances").median().alias("old substances"),
                    pl.col("new_substances").median().alias("new substances"),
                    pl.col("new_documented").mean().round(3),
                )
                .sort(by)
            )
            print(name, table, sep="\n", flush=True)
            found[name] = table.with_columns(pl.col(by).cast(pl.String)).to_dicts()
    validation = output.filter(pl.col("source") == "validation")
    mix = {}
    for arm in arms:
        parts = validation.group_by("coconut").agg(pl.col(arm).mean())
        values = dict(parts.iter_rows())
        mix[arm] = 0.8 * values[True] + 0.2 * values[False]
    found["validation, 80% COCONUT mix"] = mix
    print(json.dumps(mix), flush=True)
    (folder / f"priors-{arm_name}.json").write_text(
        json.dumps(found, indent=1, default=str) + "\n"
    )


if __name__ == "__main__":
    CliApp.run(PriorsCLI)
