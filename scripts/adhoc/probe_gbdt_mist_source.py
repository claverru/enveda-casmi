import os
from pathlib import Path

import numpy as np
import polars as pl

from scripts.adhoc import probe_gbdt_class2 as probe
from scripts.adhoc import probe_gbdt_plain as plain
from scripts.adhoc.probe_gbdt_mist import MIST, mist_columns

TABLES = Path("outputs/experiments/gbdt-novo")
SOURCES = {
    "merged64": Path("outputs/experiments/gbdt-class2/table-mist.parquet"),
    "merged32_17k": Path("outputs/experiments/mist-sources/merged32_17k.parquet"),
    "contrastive": Path("outputs/experiments/mist-sources/contrastive.parquet"),
    "merged20_66k": Path("outputs/experiments/mist-sources/merged20_66k.parquet"),
}
OUTPUT = Path("outputs/experiments/mist-sources/scorer")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in ("table-plain.parquet", "table-pool.parquet"):
        if not (OUTPUT / name).exists():
            os.link(TABLES / name, OUTPUT / name)
    available = {
        label: pl.read_parquet(path, columns=["row", "key", *MIST]).unique(
            ["row", "key"]
        )
        for label, path in SOURCES.items()
        if path.exists()
    }
    original = probe.inputs_of
    width = len(probe.INPUTS)

    def extended(frame: pl.DataFrame) -> np.ndarray:
        return np.hstack(
            [
                original(frame),
                *(mist_columns(frame, table) for table in available.values()),
            ]
        )

    probe.inputs_of = extended
    arms = {}
    for index, label in enumerate(available):
        start = width + index * 2 * len(MIST) * 2
        arms[f"gbdt_{label}"] = (start, start + 2 * len(MIST) * 2)

    def open_scores(cli, worlds, arm):
        start, stop = arms[arm]
        columns = np.r_[0:width, start:stop]
        trimmed = {
            name: world | {"inputs": world["inputs"][:, columns]}
            for name, world in worlds.items()
        }
        plain.ARMS[arm] = ("plain", None)
        return plain.open_scores(cli, trimmed, arm)

    probe.open_scores = open_scores
    probe.ARMS = ("s15", *arms)
    cli = probe.GbdtCLI.model_construct(
        **(
            probe.GbdtCLI.model_construct().model_dump()
            | {"stage": "scorer", "output": OUTPUT, "workers": 4}
        )
    )
    probe.scorer_stage(cli)


if __name__ == "__main__":
    main()
