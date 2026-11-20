import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from scripts.adhoc import probe_gbdt_class2 as probe

SOURCE = Path("outputs/experiments/gbdt-class2")
OUTPUT = Path("outputs/experiments/gbdt-plain")
ARMS = {
    "gbdt_all": ("pool", None),
    "gbdt_plain": ("plain", None),
    "gbdt_plain_ours": ("plain", len(probe.FEATURES)),
}


def open_scores(cli, worlds: dict, arm: str) -> dict[str, np.ndarray]:
    world_name, width = ARMS[arm]
    fitting = worlds[world_name]["frame"]
    inputs = worlds[world_name]["inputs"]
    if width is not None:
        inputs = inputs[:, :width]
    train = (
        fitting.select(
            (pl.col("source") == "validation")
            | ((pl.col("source") == "mined") & ~pl.col("held_out"))
        )
        .to_series()
        .to_numpy()
    )
    folds = fitting["fold"].to_numpy()
    found = {
        name: np.full(world["frame"].height, np.nan) for name, world in worlds.items()
    }
    for fold in [*range(probe.refit.FOLDS), None]:
        started = time.time()
        part = train & (folds != fold) if fold is not None else train
        frame = fitting.filter(pl.Series(part))
        booster = probe.boosted_fit(
            inputs[part],
            frame["row"].to_numpy(),
            frame["truth"].to_numpy(),
            probe.row_weights(frame),
            cli.rounds,
        )
        for name, world in worlds.items():
            source = world["frame"]
            trained = (
                source.select(
                    (pl.col("source") == "validation")
                    | ((pl.col("source") == "mined") & ~pl.col("held_out"))
                )
                .to_series()
                .to_numpy()
            )
            held = (
                trained & (source["fold"].to_numpy() == fold)
                if fold is not None
                else ~trained
            )
            if held.any():
                values = world["inputs"][held]
                if width is not None:
                    values = values[:, :width]
                found[name][held] = booster.predict(values, num_threads=4)
        print(f"{arm} fold {fold}: {time.time() - started:.0f} s", flush=True)
    return found


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    for name in ("table-plain.parquet", "table-pool.parquet"):
        target = OUTPUT / name
        if not target.exists():
            os.link(SOURCE / name, target)
    probe.open_scores = open_scores
    probe.ARMS = ("s15", *ARMS)
    cli = probe.GbdtCLI.model_construct(
        **(
            probe.GbdtCLI.model_construct().model_dump()
            | {"stage": "scorer", "output": OUTPUT, "workers": 4}
        )
    )
    probe.scorer_stage(cli)


if __name__ == "__main__":
    main()
