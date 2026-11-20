import json
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.inference.formula_pool import smiles_key
from scripts.adhoc import refit_coconut_class2 as refit

WORK = refit.WORK
FINAL = "new | old matched"
GUESSES = 25
MASS_BINS = (300.0, 450.0)
TRUTH_COLUMNS = (
    "in_spectral",
    "in_fingerprint",
    "fingerprint_reciprocal",
    "in_novo",
    "coconut",
    "articles",
    "substances",
)


class GapCLI(CLISettings):
    model_config = describe(
        "Stage-by-stage loss of class-2 truths under the submission-15 path "
        "(open regime: class-2 COCONUT refit scorer and union logit; matched regime: "
        "shipped scorer) on the saved class-2 COCONUT refit rows: validation, mined "
        "COCONUT and E180 replay. Reads rows-hybrid.parquet, the candidate tables, "
        "scores.parquet, head-new / union-new and leaders-new; writes stages.parquet "
        "and report.json"
    )

    output: Path = Field(description="Directory to write")
    work: Path = Field(default=WORK, description="class2-coconut folder")

    def cli_cmd(self) -> None:
        main(self)


def table_truths(work: Path) -> pl.DataFrame:
    parts = [
        pl.scan_parquet(refit.JOINT / "tables-64" / "tables.parquet")
        .filter("truth")
        .select(pl.col("row").cast(pl.Int64), *TRUTH_COLUMNS)
        .collect()
    ]
    for source in ("mined", "e180"):
        folder = {"mined": work / "queries", "e180": Path("data/prepared/e180-replay")}
        index = (
            pl.read_parquet(
                folder[source] / "molecules.parquet", columns=["molecule_id"]
            )
            .with_row_index("index")
            .select(
                "molecule_id",
                row=refit.OFFSETS[source] + pl.col("index").cast(pl.Int64),
            )
        )
        parts.append(
            pl.scan_parquet(work / source / "tables.parquet")
            .filter("truth")
            .select("molecule_id", *TRUTH_COLUMNS)
            .collect()
            .join(index, on="molecule_id")
            .select("row", *TRUTH_COLUMNS)
        )
    return pl.concat(parts, how="vertical_relaxed").unique("row")


def scorer_places(work: Path, answers: pl.DataFrame) -> pl.DataFrame:
    return (
        pl.scan_parquet(work / "scores.parquet")
        .select(
            "row",
            "key",
            hybrid=pl.when(pl.col("spectral_top") >= 0.9)
            .then(pl.col("old"))
            .otherwise(pl.col("new")),
        )
        .with_columns(
            place=pl.col("hybrid").rank("ordinal", descending=True).over("row")
        )
        .join(answers.lazy(), on="row")
        .filter(pl.col("key") == pl.col("answer"))
        .select("row", scorer_place="place")
        .collect()
    )


def union_places(work: Path, answers: pl.DataFrame, weights: dict) -> pl.DataFrame:
    value = sum((w * pl.col(name) for name, w in weights.items()), pl.lit(0.0))
    union = (
        pl.scan_parquet(work / "union-new.parquet")
        .select(pl.col("row").cast(pl.Int64), "key", "head", value=value)
        .with_columns(
            place=pl.col("value").rank("ordinal", descending=True).over("row")
        )
        .join(answers.lazy(), on="row")
    )
    present = union.select("row").unique().with_columns(in_union_rows=pl.lit(True))
    truth = union.filter(pl.col("key") == pl.col("answer")).select(
        "row", union_member=~pl.col("head"), union_place="place"
    )
    return present.join(truth, on="row", how="left").collect()


def truth_formulas(work: Path, answers: pl.DataFrame) -> pl.DataFrame:
    keys = pl.read_parquet(
        refit.BUNDLE / "structures.parquet", columns=["metric_key", "smiles"]
    )
    e180 = pl.read_parquet("data/prepared/e180-replay/molecules.parquet")
    texts = dict(zip(keys["metric_key"], keys["smiles"], strict=True))
    if "smiles" in e180.columns:
        texts |= dict(zip(e180["metric_key"], e180["smiles"], strict=True))
    mined = pl.read_parquet(
        work / "mined" / "tables.parquet", columns=["key", "smiles", "truth"]
    )
    texts |= dict(mined.filter("truth").select("key", "smiles").iter_rows())
    formulas = {}
    for key in answers["answer"].unique().to_list():
        smiles = texts.get(key)
        formulas[key] = None if smiles is None else smiles_key(smiles)
    return answers.with_columns(
        truth_formula=pl.col("answer").replace_strict(
            formulas, default=None, return_dtype=pl.Int64
        )
    )


def stage_frame(work: Path) -> pl.DataFrame:
    rows = pl.read_parquet(work / "rows-hybrid.parquet").filter(
        pl.col("class") == "class 2", pl.col("eligible")
    )
    answers = refit.true_keys(work).join(rows.select("row"), on="row")
    weights = json.loads((work / "report.json").read_text())["new"][
        "union weights, all rows"
    ]
    leaders = pl.read_parquet(work / "leaders-new.parquet").select(
        "row", leader_formula="formula"
    )
    masses = mass_frame(work)
    frame = (
        rows.select(
            "row",
            "source",
            "structure",
            "library",
            "novel",
            "documented",
            "coconut",
            "held_out",
            "spectral_top",
            final=pl.col(FINAL),
            old=pl.col("old"),
        )
        .join(table_truths(work), on="row", how="left")
        .join(scorer_places(work, answers), on="row", how="left")
        .join(union_places(work, answers, weights), on="row", how="left")
        .join(leaders, on="row", how="left")
        .join(
            truth_formulas(work, answers).select("row", "truth_formula"),
            on="row",
            how="left",
        )
        .join(masses, on="row", how="left")
    )
    return frame.with_columns(
        matched=pl.col("spectral_top") >= 0.9,
        listed=pl.col("in_fingerprint").is_not_null(),
        fingerprint_25=pl.col("fingerprint_reciprocal").fill_null(0)
        >= 1 / GUESSES - 1e-9,
        fingerprint_1=pl.col("fingerprint_reciprocal").fill_null(0) >= 1 - 1e-9,
        spectral=pl.col("in_spectral").fill_null(0) > 0,
        novo=pl.col("in_novo").fill_null(0) > 0,
        union_rows=pl.col("in_union_rows").fill_null(False),
        union_member=pl.col("union_member").fill_null(False),
        leader_formula_true=pl.when(pl.col("leader_formula") >= 0).then(
            pl.col("leader_formula") == pl.col("truth_formula")
        ),
        head_25=pl.col("scorer_place").fill_null(10**6) <= GUESSES,
        final_25=pl.col("final") > 0,
        final_1=pl.col("final") >= 1 - 1e-9,
    ).with_columns(
        reached=pl.col("listed") | pl.col("union_member"),
        recall_loss=~(pl.col("listed") | pl.col("union_member")),
        ranked_out_loss=(pl.col("listed") | pl.col("union_member"))
        & ~pl.col("final_25"),
        in25_loss=pl.when(pl.col("final_25")).then(1 - pl.col("final")).otherwise(0.0),
        mass_bin=pl.col("mass").cut(
            list(MASS_BINS), labels=["< 300", "300-450", "> 450"]
        ),
    )


def mass_frame(work: Path) -> pl.DataFrame:
    parts = []
    saved = np.load(refit.JOINT / "encoder-outputs.npz")
    validation = pl.DataFrame(
        {
            "structure": saved["structures"].astype(np.int64),
            "library": saved["libraries"].astype(str),
            "mass": saved["masses"].astype(np.float64),
        }
    )
    rows = (
        pl.read_parquet(
            work / "rows-hybrid.parquet",
            columns=["row", "source", "structure", "library"],
        )
        .filter(pl.col("source") == "validation")
        .join(validation, on=["structure", "library"])
        .select("row", "mass")
    )
    parts.append(rows)
    for source in ("mined", "e180"):
        encoder = np.load(work / source / "encoder.npz")
        parts.append(
            pl.DataFrame(
                {
                    "row": refit.OFFSETS[source]
                    + np.arange(len(encoder["masses"]), dtype=np.int64),
                    "mass": encoder["masses"].astype(np.float64),
                }
            )
        )
    return pl.concat(parts)


STAGES = (
    ("rows", pl.len()),
    ("MRR@25 ↑", pl.col("final").mean()),
    ("old MRR@25 ↑", pl.col("old").mean()),
    ("top 1 ↑", pl.col("final_1").mean()),
    ("final top 25 ↑", pl.col("final_25").mean()),
    ("matched regime", pl.col("matched").mean()),
    ("fingerprint top 100 ↑", pl.col("listed").mean()),
    ("fingerprint top 25 ↑", pl.col("fingerprint_25").mean()),
    ("fingerprint top 1 ↑", pl.col("fingerprint_1").mean()),
    ("spectral list", pl.col("spectral").mean()),
    ("de novo list ↑", pl.col("novo").mean()),
    ("union built", pl.col("union_rows").mean()),
    ("leader formula true ↑", pl.col("leader_formula_true").mean()),
    ("truth only via union ↑", (pl.col("union_member") & ~pl.col("listed")).mean()),
    ("reached any channel ↑", pl.col("reached").mean()),
    ("scorer top 25 ↑", pl.col("head_25").mean()),
    ("recall loss ↓", pl.col("recall_loss").mean()),
    ("ranked out of 25 ↓", pl.col("ranked_out_loss").mean()),
    ("rank loss inside 25 ↓", pl.col("in25_loss").mean()),
    (
        "of which rank 2-3 ↓",
        pl.when(pl.col("final").is_between(1 / 3 - 1e-9, 0.5 + 1e-9))
        .then(1 - pl.col("final"))
        .otherwise(0.0)
        .mean(),
    ),
    ("truth documented", pl.col("documented").mean()),
    ("median mass", pl.col("mass").median()),
)


def summary(frame: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    return (
        frame.group_by(by)
        .agg(*(expression.alias(name) for name, expression in STAGES))
        .sort(by)
        .with_columns(pl.selectors.float().round(3))
    )


def main(cli: GapCLI) -> None:
    cli.output.mkdir(parents=True, exist_ok=True)
    frame = stage_frame(cli.work)
    frame.write_parquet(cli.output / "stages.parquet")
    found = {}
    views = {
        "validation by COCONUT, novel, documented": (
            frame.filter(pl.col("source") == "validation"),
            ["coconut", "novel", "documented"],
        ),
        "validation by documented": (
            frame.filter(pl.col("source") == "validation"),
            ["documented"],
        ),
        "validation undocumented by mass": (
            frame.filter(pl.col("source") == "validation", ~pl.col("documented")),
            ["mass_bin"],
        ),
        "validation undocumented by regime": (
            frame.filter(pl.col("source") == "validation", ~pl.col("documented")),
            ["matched"],
        ),
        "mined by novel, documented": (
            frame.filter(pl.col("source") == "mined"),
            ["novel", "documented"],
        ),
        "e180 by novel": (frame.filter(pl.col("source") == "e180"), ["novel"]),
    }
    with pl.Config(tbl_rows=60, tbl_cols=40, tbl_width_chars=400):
        for name, (part, by) in views.items():
            table = summary(part, by)
            print(name, table, sep="\n", flush=True)
            found[name] = table.with_columns(pl.col(by).cast(pl.String)).to_dicts()
    (cli.output / "report.json").write_text(
        json.dumps(found, indent=1, default=str) + "\n"
    )


if __name__ == "__main__":
    CliApp.run(GapCLI)
