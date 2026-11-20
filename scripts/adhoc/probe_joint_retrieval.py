import json
from pathlib import Path

import polars as pl

from scripts.adhoc import refit_coconut_class2 as refit
from scripts.adhoc.probe_visible_class2 import scored, summary

OLD = refit.WORK
NEW = Path("outputs/experiments/joint-retrieval")
SETS = {
    "visible, own structure excluded": "visible-excluded",
    "visible, class 1": "visible",
    "mined held out": "mined",
}


def frame(folder: Path, name: str) -> pl.DataFrame | None:
    path = folder / name / "tables.parquet"
    if not path.exists():
        return None
    if name.startswith("mined"):
        queries = pl.read_parquet(refit.WORK / "queries" / "molecules.parquet")
        held = queries.filter(pl.col("held_out"))["molecule_id"]
        tables = pl.read_parquet(path).filter(pl.col("molecule_id").is_in(held))
    else:
        tables = pl.read_parquet(path)
    return tables.with_columns(row=pl.col("molecule_id").rank("dense").cast(pl.Int64))


def main() -> None:
    reports = []
    for label, name in SETS.items():
        for encoder, folder in (("ft-512-b3", OLD), ("joint merged-64", NEW)):
            tables = frame(folder, name)
            if tables is not None:
                reports.append(summary(scored(tables), f"{label}: {encoder}"))
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(250)
    pl.Config.set_fmt_str_lengths(60)
    print(pl.DataFrame(reports), flush=True)
    (NEW / "report.json").write_text(json.dumps(reports, indent=1) + "\n")


if __name__ == "__main__":
    main()
