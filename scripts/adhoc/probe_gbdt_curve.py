import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from scripts.adhoc import probe_gbdt_class2 as probe

SOURCE = Path("outputs/experiments/gbdt-class2")
OUTPUT = Path("outputs/experiments/gbdt-curve")
SHARES = {"gbdt_all": 1.0, "gbdt_half": 0.5, "gbdt_quarter": 0.25}
SEED = 20261101


def kept_structures(frame: pl.DataFrame, share: float) -> np.ndarray:
    structures = frame["structure"].unique().sort().to_numpy()
    generator = np.random.default_rng(SEED)
    chosen = generator.permutation(structures)[: round(share * len(structures))]
    return frame["structure"].is_in(chosen.tolist()).to_numpy()


def open_scores(cli, worlds: dict, arm: str) -> dict[str, np.ndarray]:
    fitting = worlds["pool"]["frame"]
    train = (
        fitting.select(
            (pl.col("source") == "validation")
            | ((pl.col("source") == "mined") & ~pl.col("held_out"))
        )
        .to_series()
        .to_numpy()
    )
    subset = kept_structures(fitting, SHARES[arm])
    folds = fitting["fold"].to_numpy()
    found = {
        name: np.full(world["frame"].height, np.nan) for name, world in worlds.items()
    }
    for fold in [*range(probe.refit.FOLDS), None]:
        started = time.time()
        part = train & subset & (folds != fold) if fold is not None else train & subset
        frame = fitting.filter(pl.Series(part))
        booster = probe.boosted_fit(
            worlds["pool"]["inputs"][part],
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
                found[name][held] = booster.predict(
                    world["inputs"][held], num_threads=4
                )
        print(f"{arm} fold {fold}: {time.time() - started:.0f} s", flush=True)
    return found


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    for name in ("table-plain.parquet", "table-pool.parquet"):
        target = OUTPUT / name
        if not target.exists():
            os.link(SOURCE / name, target)
    probe.open_scores = open_scores
    probe.ARMS = ("s15", *SHARES)
    cli = probe.GbdtCLI.model_construct(
        **(
            probe.GbdtCLI.model_construct().model_dump()
            | {"stage": "scorer", "output": OUTPUT, "workers": 4}
        )
    )
    probe.scorer_stage(cli)


if __name__ == "__main__":
    main()
