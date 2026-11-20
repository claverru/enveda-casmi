import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from scripts.adhoc import probe_gbdt_class2 as probe
from scripts.adhoc.probe_gbdt_mist import MIST, mist_columns

SOURCE = Path("outputs/experiments/gbdt-class2")
FINAL = Path(os.environ.get("GBDT_FINAL", "outputs/experiments/gbdt-plain-final"))
TABLES = Path(os.environ.get("GBDT_TABLES", str(SOURCE)))
FOLDER = FINAL / "weights" / "gbdt-plain-mist"
MIST_INPUTS = tuple(
    f"{name}{suffix}" for name in MIST for suffix in ("", "_rank", "_z", "_gap")
)


def main() -> None:
    plain = pl.read_parquet(TABLES / "table-plain.parquet")
    plain = plain.filter(
        (pl.col("source") == "validation")
        | ((pl.col("source") == "mined") & ~pl.col("held_out"))
    )
    mist = pl.read_parquet(
        SOURCE / "table-mist.parquet", columns=["row", "key", *MIST]
    ).unique(["row", "key"])
    inputs = np.hstack([probe.inputs_of(plain), mist_columns(plain, mist)])
    booster = probe.boosted_fit(
        inputs,
        plain["row"].to_numpy(),
        plain["truth"].to_numpy(),
        probe.row_weights(plain),
        500,
    )
    shipped = json.loads(
        (probe.refit.WORK / "weights" / "submission-15" / "scorer.json").read_text()
    )
    FOLDER.mkdir(parents=True, exist_ok=True)
    scorer = {
        "features": list(probe.FEATURES),
        "gate": probe.GATE,
        "class_prior": shipped["class_prior"],
        "matched": shipped["matched"] | {"features": list(probe.MATCHED_NAMES)},
        "open": {
            "inputs": [*probe.INPUTS, *MIST_INPUTS],
            "mist": list(MIST),
            "booster": booster.model_to_string(),
        },
    }
    (FOLDER / "scorer.json").write_text(json.dumps(scorer) + "\n")
    report = json.loads((FINAL / "final-report.json").read_text())
    settings = json.loads(
        (probe.refit.WORK / "weights" / "submission-15" / "rerank.json").read_text()
    )
    settings["union_weights"] = report["union weights, all rows"]["gbdt_plain_mist"]
    (FOLDER / "rerank.json").write_text(json.dumps(settings, indent=1) + "\n")
    importance = sorted(
        zip(scorer["open"]["inputs"], booster.feature_importance("gain").tolist()),
        key=lambda item: -item[1],
    )[:25]
    manifest = {
        name: hashlib.sha256((FOLDER / name).read_bytes()).hexdigest()
        for name in ("scorer.json", "rerank.json")
    } | {"rounds": 500, "inputs": len(scorer["open"]["inputs"]), "top": importance}
    (FOLDER / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(importance[:12]), flush=True)


if __name__ == "__main__":
    main()
