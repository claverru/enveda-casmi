import json

import polars as pl

from enveda_casmi.inference.ranking import CandidateScorer
from scripts.adhoc import refit_coconut_class2 as refit

WORK = refit.WORK
ARMS = {"old": refit.GLACIER / "scorer.json", "new": WORK / "scorer-new.json"}


def scored(tables: pl.DataFrame) -> pl.DataFrame:
    return tables.with_columns(
        **{
            arm: pl.Series(refit.gated_scores(CandidateScorer.load(path), tables))
            for arm, path in ARMS.items()
        }
    )


def summary(frame: pl.DataFrame, label: str) -> dict:
    places = frame.with_columns(
        **{
            f"{arm}_place": pl.col(arm).rank("ordinal", descending=True).over("row")
            for arm in ARMS
        }
    )
    rows = places.group_by("row").agg(
        pl.col("truth").any().alias("listed"),
        pl.len().alias("candidates"),
        pl.col("spectral_top").first().alias("spectral_top"),
        *(
            pl.when(pl.col("truth") & (pl.col(f"{arm}_place") <= refit.GUESSES))
            .then(1 / pl.col(f"{arm}_place"))
            .otherwise(0.0)
            .max()
            .alias(arm)
            for arm in ARMS
        ),
        *(
            pl.col(f"{arm}_place").filter(pl.col("truth")).min().alias(f"{arm}_rank")
            for arm in ARMS
        ),
    )
    listed = rows.filter(pl.col("listed"))
    return {
        "set": label,
        "rows": rows.height,
        "truth listed": round(rows["listed"].mean(), 3),
        "matched regime": round((rows["spectral_top"] >= refit.GATE).mean(), 3),
        **{f"MRR {arm}": round(rows[arm].mean(), 3) for arm in ARMS},
        **{f"MRR {arm} | listed": round(listed[arm].mean(), 3) for arm in ARMS},
        "new top 25 | listed": round((listed["new_rank"] <= 25).mean(), 3),
        "median candidates": int(rows["candidates"].median()),
    }


def main() -> None:
    reports = []
    for name in ("visible-excluded", "visible"):
        tables = pl.read_parquet(WORK / name / "tables.parquet")
        tables = tables.with_columns(
            row=pl.col("molecule_id").rank("dense").cast(pl.Int64)
        )
        reports.append(summary(scored(tables), name))
    mined = refit.mined_rows(WORK, "mined").filter(pl.col("held_out"))
    reports.append(summary(scored(mined), "mined held out"))
    novel = mined.filter(pl.col("novel") & ~pl.col("documented"))
    reports.append(summary(scored(novel), "mined held out, novel undocumented"))
    table = pl.DataFrame(reports)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(250)
    print(table, flush=True)
    (WORK / "visible-excluded-report.json").write_text(
        json.dumps(reports, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
