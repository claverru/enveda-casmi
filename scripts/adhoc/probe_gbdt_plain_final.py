import os
import shutil
from pathlib import Path

import numpy as np
import polars as pl

from scripts.adhoc import probe_gbdt_class2 as probe
from scripts.adhoc import probe_gbdt_plain as plain
from scripts.adhoc.probe_gbdt_mist import MIST, mist_columns

SOURCE = Path("outputs/experiments/gbdt-class2")
OUTPUT = Path(os.environ.get("GBDT_OUTPUT", "outputs/experiments/gbdt-plain-final"))
TABLES = Path(os.environ.get("GBDT_TABLES", str(SOURCE)))
COPY_FROM = Path(os.environ.get("GBDT_COPY_FROM", str(SOURCE)))
LINKED = (
    "table-plain.parquet",
    "table-pool.parquet",
    "members.parquet",
    "pool-truths.parquet",
)
COPIED = ("statistics.parquet", "mist.parquet", "glacier-computed.parquet")
ARMS = {"gbdt_plain": ("plain", None, False), "gbdt_plain_mist": ("plain", None, True)}


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    for name in LINKED:
        origin = TABLES / name if name.startswith("table-") else SOURCE / name
        if not (OUTPUT / name).exists():
            os.link(origin, OUTPUT / name)
    for name in COPIED:
        if (COPY_FROM / name).exists() and not (OUTPUT / name).exists():
            shutil.copy(COPY_FROM / name, OUTPUT / name)
    mist = pl.read_parquet(
        SOURCE / "table-mist.parquet", columns=["row", "key", *MIST]
    ).unique(["row", "key"])
    original = probe.inputs_of
    width = len(probe.INPUTS)

    def extended(frame: pl.DataFrame) -> np.ndarray:
        return np.hstack([original(frame), mist_columns(frame, mist)])

    probe.inputs_of = extended

    def open_scores(cli, worlds, arm):
        world, _, with_mist = ARMS[arm]
        plain.ARMS[arm] = (world, None if with_mist else width)
        return plain.open_scores(cli, worlds, arm)

    probe.open_scores = open_scores
    probe.ARMS = ("s15", *ARMS)
    cli = probe.GbdtCLI.model_construct(
        **(
            probe.GbdtCLI.model_construct().model_dump()
            | {"stage": "scorer", "output": OUTPUT, "workers": 4}
        )
    )
    if not (OUTPUT / "scores-plain.parquet").exists():
        probe.scorer_stage(cli)
    if not (OUTPUT / "unions" / "plain-gbdt_plain_mist.parquet").exists():
        probe.fill_stage(cli)
        probe.union_stage(cli)
    probe.FINAL_PLANS = {arm: (arm, "plain") for arm in probe.ARMS}
    probe.FINAL_ARMS = probe.ARMS
    probe.final_stage(cli)


if __name__ == "__main__":
    main()
