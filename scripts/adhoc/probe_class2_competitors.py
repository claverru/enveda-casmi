import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.inference.retrieval import formula_masses
from scripts.adhoc import refit_coconut_class2 as refit

GUESSES = 25
GATE = 0.9
PPM = 10.0
POOL = Path("data/prepared/retrieval-v1-62af54aa18f0")
CONFIG = Path("outputs/kaggle/joint-list-refits/dataset/inputs/config.yaml")
ARMS = ("baseline", "pool row")
ATTRIBUTES = ("in_spectral", "in_fingerprint", "in_novo", "coconut", "mass_error_ppm")


class CompetitorsCLI(CLISettings):
    model_config = describe(
        "What outranks COCONUT class-2 truths under the submission-15 path, shipped and "
        "as pool rows (priors-new.parquet of probe_class2_pool_priors.py): COCONUT or "
        "not, labelled or pool, same formula or not, and from which list; the truth's "
        "rank when the candidates are cut to labelled structures and COCONUT (the public "
        "line's main pool); window sizes of that pool against ours. Writes "
        "competitors.parquet and competitors.json"
    )

    output: Path = Field(description="Directory to write")
    work: Path = Field(default=refit.WORK, description="class2-coconut folder")
    priors: Path = Field(
        default=Path("outputs/experiments/class2-board-gap/priors-new.parquet"),
        description="priors-new.parquet",
    )
    stages: Path = Field(
        default=Path("outputs/experiments/class2-board-gap/stages.parquet"),
        description="stages.parquet",
    )

    def cli_cmd(self) -> None:
        main(self)


def table_attributes(work: Path, rows: pl.DataFrame) -> pl.DataFrame:
    validation = (
        pl.scan_parquet(refit.JOINT / "tables-64" / "tables.parquet")
        .select(pl.col("row").cast(pl.Int64), "key", *ATTRIBUTES)
        .join(rows.lazy().select("row"), on="row")
        .collect()
    )
    index = (
        pl.read_parquet(work / "queries" / "molecules.parquet", columns=["molecule_id"])
        .with_row_index("index")
        .select(
            "molecule_id", row=refit.OFFSETS["mined"] + pl.col("index").cast(pl.Int64)
        )
    )
    mined = (
        pl.scan_parquet(work / "mined" / "tables.parquet")
        .select("molecule_id", "key", *ATTRIBUTES)
        .collect()
        .join(index, on="molecule_id")
        .join(rows.select("row"), on="row")
        .select("row", "key", *ATTRIBUTES)
    )
    return pl.concat([validation, mined], how="vertical_relaxed")


def candidate_values(work: Path, rows: pl.DataFrame) -> pl.DataFrame:
    weights = json.loads((work / "report.json").read_text())["new"][
        "union weights, all rows"
    ]
    value = sum((w * pl.col(name) for name, w in weights.items()), pl.lit(0.0))
    kinds = rows.select("row", kind="order, baseline")
    scorer = (
        pl.scan_parquet(work / "scores.parquet")
        .join(kinds.lazy().filter(pl.col("kind") == "scorer"), on="row")
        .select(
            "row",
            "key",
            value=pl.when(pl.col("spectral_top") >= GATE)
            .then(pl.col("old"))
            .otherwise(pl.col("new")),
            member=pl.lit(False),
        )
        .collect()
    )
    union = (
        pl.scan_parquet(work / "union-new.parquet")
        .select(
            pl.col("row").cast(pl.Int64), "key", value=value, member=~pl.col("head")
        )
        .join(kinds.lazy().filter(pl.col("kind") == "union"), on="row")
        .drop("kind")
        .collect()
    )
    fused = (
        pl.read_parquet(work / "head-new.parquet", columns=["row", "key", "fused"])
        .join(kinds.filter(pl.col("kind") == "fused"), on="row")
        .select("row", "key", value="fused", member=pl.lit(False))
    )
    return pl.concat([scorer, union, fused], how="vertical_relaxed")


def member_coconut() -> pl.DataFrame:
    members = pl.read_parquet(
        refit.JOINT / "v4-64" / "wide" / "members-2000.parquet",
        columns=["source", "id", "key"],
    ).unique("key", maintain_order=True)
    inside = np.load(POOL / "pool" / "coconut.npy", mmap_mode="r")
    extra = np.load(POOL / "rows" / "coconut.npy")
    labelled = np.load(refit.BUNDLE / "coconut.npy")
    ids = members["id"].to_numpy()
    pooled = (members["source"] == "pool").to_numpy()
    size = len(inside)
    flags = np.where(
        pooled,
        np.where(
            ids < size,
            np.asarray(inside[np.clip(ids, 0, size - 1)]),
            extra[np.clip(ids - size, 0, len(extra) - 1)],
        ),
        labelled[np.clip(ids, 0, len(labelled) - 1)],
    )
    return members.select("key", member_coconut=pl.Series(flags > 0))


def window_sizes(masses: np.ndarray) -> pl.DataFrame:
    pool = np.load(refit.WORK / "pool_masses.npy", mmap_mode="r")
    size = len(pool)
    coconut = np.load(POOL / "pool" / "coconut.npy")
    coconut_masses = np.sort(np.asarray(pool[np.flatnonzero(coconut > 0)]))
    del coconut
    extra = np.load(POOL / "rows" / "masses.npy")
    extra_coconut = np.load(POOL / "rows" / "coconut.npy") > 0
    labelled = np.sort(
        formula_masses(
            torch.from_numpy(
                np.load(load_config(CONFIG).structures_dir / "formulas.npy").astype(
                    np.int64
                )
            )
        ).numpy()
    )
    found = {"labelled": [], "coconut": [], "all": []}
    everything = np.concatenate([np.asarray(pool[:size]), extra])
    everything.sort()
    coconut_all = np.sort(np.concatenate([coconut_masses, extra[extra_coconut]]))
    for name, values in (
        ("labelled", labelled),
        ("coconut", coconut_all),
        ("all", everything),
    ):
        low = np.searchsorted(values, masses * (1 - PPM * 1e-6))
        high = np.searchsorted(values, masses * (1 + PPM * 1e-6), side="right")
        found[name] = high - low
    return found


def main(cli: CompetitorsCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=True)
    rows = pl.read_parquet(cli.priors).filter(
        pl.col("coconut"),
        (pl.col("source") == "validation") | pl.col("held_out"),
    )
    answers = refit.true_keys(cli.work).join(rows.select("row"), on="row")
    labelled_keys = pl.read_parquet(
        refit.BUNDLE / "structures.parquet", columns=["metric_key"]
    )
    candidates = (
        candidate_values(cli.work, rows)
        .join(answers, on="row")
        .filter(pl.col("key") != pl.col("answer"))
        .join(table_attributes(cli.work, rows), on=["row", "key"], how="left")
        .join(member_coconut(), on="key", how="left")
        .join(
            pl.read_parquet(cli.stages, columns=["row", "leader_formula_true"]),
            on="row",
            how="left",
        )
        .with_columns(
            labelled=pl.col("key").is_in(labelled_keys["metric_key"].implode()),
            in_table=pl.col("mass_error_ppm").is_not_null(),
        )
    )
    truth_error = (
        table_attributes(cli.work, rows)
        .join(answers, on="row")
        .filter(pl.col("key") == pl.col("answer"))
        .select("row", truth_error="mass_error_ppm")
    )
    candidates = (
        candidates.join(truth_error, on="row", how="left")
        .with_columns(
            is_coconut=pl.when(pl.col("in_table"))
            .then(pl.col("coconut") > 0)
            .otherwise(pl.col("member_coconut").fill_null(False)),
            same_formula=pl.when(
                pl.col("in_table") & pl.col("truth_error").is_not_null()
            )
            .then((pl.col("mass_error_ppm") - pl.col("truth_error")).abs() < 1e-3)
            .when(pl.col("member"))
            .then(pl.col("leader_formula_true").fill_null(False)),
            channel=pl.when(pl.col("in_spectral") > 0)
            .then(pl.lit("spectral"))
            .when(pl.col("in_fingerprint") > 0)
            .then(pl.lit("fingerprint"))
            .when(pl.col("in_novo") > 0)
            .then(pl.lit("de novo"))
            .otherwise(pl.lit("same-formula member")),
        )
        .with_columns(public_pool=pl.col("labelled") | pl.col("is_coconut"))
        .select(
            "row",
            "key",
            "value",
            "labelled",
            "is_coconut",
            "same_formula",
            "channel",
            "public_pool",
        )
    )
    sizes = window_sizes(rows["mass"].to_numpy())
    rows = rows.with_columns(
        window_labelled=pl.Series(sizes["labelled"]),
        window_coconut=pl.Series(sizes["coconut"]),
        window_all=pl.Series(sizes["all"]),
    )
    parts = []
    for arm in ARMS:
        truth = rows.select("row", truth=f"truth_value, {arm}", reciprocal=pl.col(arm))
        above = candidates.join(truth, on="row").filter(
            pl.col("truth").is_not_null() & (pl.col("value") > pl.col("truth"))
        )
        counts = above.group_by("row").agg(
            pl.len().alias("above"),
            pl.col("public_pool").sum().alias("above_public"),
            pl.col("is_coconut").sum().alias("above_coconut"),
            pl.col("labelled").sum().alias("above_labelled"),
            pl.col("same_formula").fill_null(False).sum().alias("above_same_formula"),
        )
        leader = (
            above.sort("value", descending=True)
            .group_by("row", maintain_order=True)
            .first()
            .select(
                "row",
                leader_coconut="is_coconut",
                leader_labelled="labelled",
                leader_same_formula="same_formula",
                leader_channel="channel",
            )
        )
        parts.append(
            truth.join(counts, on="row", how="left")
            .join(leader, on="row", how="left")
            .with_columns(
                pl.col(
                    "above",
                    "above_public",
                    "above_coconut",
                    "above_labelled",
                    "above_same_formula",
                ).fill_null(0)
            )
            .with_columns(
                found=pl.col("truth").is_not_null(),
                public_reciprocal=pl.when(
                    pl.col("truth").is_not_null() & (pl.col("above_public") < GUESSES)
                )
                .then(1 / (pl.col("above_public") + 1))
                .otherwise(0.0),
                arm=pl.lit(arm),
            )
        )
    found = pl.concat(parts).join(
        rows.select(
            "row",
            "source",
            "novel",
            "documented",
            "window_labelled",
            "window_coconut",
            "window_all",
        ),
        on="row",
    )
    found.write_parquet(cli.output / "competitors.parquet")
    report(found, cli.output)


def report(found: pl.DataFrame, folder: Path) -> None:
    result = {}
    with pl.Config(tbl_rows=40, tbl_cols=30, tbl_width_chars=300):
        overall = (
            found.group_by("arm", "source")
            .agg(
                pl.len().alias("rows"),
                pl.col("reciprocal").mean().round(3).alias("MRR"),
                pl.col("public_reciprocal").mean().round(3).alias("MRR, public pool"),
                (pl.col("reciprocal") >= 1).mean().round(3).alias("top 1"),
                (pl.col("public_reciprocal") >= 1)
                .mean()
                .round(3)
                .alias("top 1, public pool"),
                pl.col("found").mean().round(3),
                (pl.col("window_labelled") + pl.col("window_coconut"))
                .median()
                .alias("public window, median"),
                pl.col("window_all").median().alias("our window, median"),
            )
            .sort("arm", "source")
        )
        print(overall, flush=True)
        result["overall"] = overall.to_dicts()
        beaten = found.filter(pl.col("found"), pl.col("above") > 0)
        leaders = (
            beaten.group_by(
                "arm",
                "source",
                "leader_coconut",
                "leader_labelled",
                "leader_same_formula",
                "leader_channel",
            )
            .agg(pl.len().alias("rows"))
            .with_columns(
                (pl.col("rows") / pl.col("rows").sum().over("arm", "source"))
                .round(3)
                .alias("share")
            )
            .sort("arm", "source", "rows", descending=[False, False, True])
        )
        print(leaders, flush=True)
        result["rank-1 candidate above the truth"] = leaders.to_dicts()
        for name in (
            "leader_coconut",
            "leader_labelled",
            "leader_same_formula",
            "leader_channel",
        ):
            table = (
                beaten.group_by("arm", "source", name)
                .agg(pl.len().alias("rows"))
                .with_columns(
                    (pl.col("rows") / pl.col("rows").sum().over("arm", "source"))
                    .round(3)
                    .alias("share")
                )
                .sort("arm", "source", name)
            )
            print(table, flush=True)
            result[name] = table.with_columns(pl.col(name).cast(pl.String)).to_dicts()
        above = (
            beaten.group_by("arm", "source")
            .agg(
                pl.len().alias("rows"),
                pl.col("above").median().alias("above, median"),
                pl.col("above").mean().round(2).alias("above, mean"),
                (pl.col("above_coconut") / pl.col("above"))
                .mean()
                .round(3)
                .alias("COCONUT share"),
                (pl.col("above_labelled") / pl.col("above"))
                .mean()
                .round(3)
                .alias("labelled share"),
                (pl.col("above_same_formula") / pl.col("above"))
                .mean()
                .round(3)
                .alias("same-formula share"),
                (pl.col("above_public") / pl.col("above"))
                .mean()
                .round(3)
                .alias("public-pool share"),
                (pl.col("above_public") == 0)
                .mean()
                .round(3)
                .alias("rank 1 in public pool"),
            )
            .sort("arm", "source")
        )
        print(above, flush=True)
        result["all candidates above the truth"] = above.to_dicts()
    (folder / "competitors.json").write_text(
        json.dumps(result, indent=1, default=str) + "\n"
    )


if __name__ == "__main__":
    CliApp.run(CompetitorsCLI)
