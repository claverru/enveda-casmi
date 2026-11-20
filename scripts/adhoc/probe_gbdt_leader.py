import json
import os
from pathlib import Path

import polars as pl

from scripts.adhoc import probe_gbdt_class2 as probe

SOURCE = Path("outputs/experiments/gbdt-class2")
OUTPUT = Path("outputs/experiments/gbdt-leader")
LEADER = (
    "score",
    "entropy",
    "cosine",
    "predicted_matched",
    "measured_explained",
    "strong_absent",
)


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    for path in SOURCE.glob("*.parquet"):
        target = OUTPUT / path.name
        if not target.exists():
            os.link(path, target)
    refit = probe.refit
    rows = refit.per_row_flags(refit.all_rows(refit.WORK, light=True))
    folds = rows.select("row", "fold", "source", "held_out")
    heads = (
        pl.read_parquet(SOURCE / "unions" / "pool-gbdt_all.parquet")
        .filter(pl.col("head"))
        .join(folds, on="row")
        .filter(
            (pl.col("source") == "validation")
            | ((pl.col("source") == "mined") & ~pl.col("held_out"))
        )
        .with_columns(offset=pl.lit(0.0))
    )
    saved = refit.UNION_NAMES
    refit.UNION_NAMES = LEADER
    try:
        weights = refit.union_fit(heads, rows, refit.COCONUT_SHARE)
    finally:
        refit.UNION_NAMES = saved
    print("leader weights", json.dumps(weights), flush=True)
    glacier = OUTPUT / "glacier"
    glacier.mkdir(exist_ok=True)
    for path in refit.GLACIER.iterdir():
        target = glacier / path.name
        if path.name != "rerank.json" and not target.exists():
            target.symlink_to(path.resolve())
    settings = json.loads((refit.GLACIER / "rerank.json").read_text())
    shipped = settings["weights"]
    settings["weights"] = weights
    (glacier / "rerank.json").write_text(json.dumps(settings, indent=1) + "\n")
    (OUTPUT / "leader-weights.json").write_text(
        json.dumps({"shipped": shipped, "pool rows": weights}, indent=1) + "\n"
    )
    refit.GLACIER = glacier
    probe.ARMS = ("s15", "gbdt_all")
    cli = probe.GbdtCLI.model_construct(
        **(
            probe.GbdtCLI.model_construct().model_dump()
            | {"stage": "union", "output": OUTPUT, "workers": 4}
        )
    )
    probe.union_stage(cli)
    probe.final_stage(cli)


if __name__ == "__main__":
    main()
