from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.store import (
    CONDITION_CLASSES,
    CONDITION_SLOTS,
    CONDITIONS,
    FORWARD_DIRS,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MOLECULES,
    PAIR_ROWS,
    PREDICTED_HEIGHT,
    PREDICTED_MZ,
    STRUCTURES,
    WORLDS,
    candidate_file,
    pack_directory,
)

PACK = "joint"


class RankerKernelDiagnosticsCLI(CLISettings):
    model_config = describe(
        "Write cheap diagnostics of a predict_ranker.py work folder: per test "
        "molecule and forward model, the (candidate, condition class) pairs the "
        "candidates request, how many the assembled store holds and how many of "
        "those are empty; requested pairs per condition class; and a sample of "
        "ICEBERG and GLACIER tokens (structure key, SMILES, condition class, 32 "
        "m/z and heights) to predict again elsewhere and compare"
    )

    work: Path = Field(description="predict_ranker.py --work folder")
    output: Path = Field(description="Folder for the diagnostics files")
    sample: int = Field(default=200, description="Sampled ICEBERG pairs")
    seed: int = Field(default=0, description="Sampling seed")

    def cli_cmd(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        pairs = requested(self.work)
        names = pl.read_parquet(self.work / MOLECULES)["molecule_id"]
        structures = pl.read_parquet(self.work / STRUCTURES, columns=["key", "smiles"])
        stores = {
            name: load_store(self.work / folder)
            for name, folder in FORWARD_DIRS.items()
            if (self.work / folder / PAIR_ROWS).exists()
        }
        counts = []
        for name, (rows, mz, height) in stores.items():
            place = rows[pairs["sid"], pairs["class"]]
            found = place >= 0
            empty = np.zeros(len(place), bool)
            empty[found] = (np.asarray(height[place[found]]) <= 0).all(
                axis=1
            ) | ~np.isfinite(np.asarray(mz[place[found]])).all(axis=1)
            counts.append(
                pl.DataFrame(
                    {"molecule": pairs["molecule"], "found": found, "empty": empty}
                )
                .group_by("molecule")
                .agg(
                    requested=pl.len(),
                    found=pl.col("found").sum(),
                    empty=pl.col("empty").sum(),
                )
                .with_columns(forward=pl.lit(name))
            )
        table = pl.concat(counts)
        table = table.with_columns(
            molecule_id=pl.Series(names.to_numpy()[table["molecule"].to_numpy()])
        )
        table.sort("forward", "molecule").write_parquet(
            self.output / "pair-counts.parquet"
        )
        pl.DataFrame({"class": pairs["class"]}).group_by("class").agg(
            requested=pl.len()
        ).with_columns(
            adduct=pl.col("class").map_elements(
                lambda item: GLACIER_ADDUCTS[item // len(INSTRUMENTS)], pl.String
            ),
            instrument=pl.col("class").map_elements(
                lambda item: INSTRUMENTS[item % len(INSTRUMENTS)], pl.String
            ),
        ).sort("class").write_parquet(self.output / "class-counts.parquet")
        print(
            table.group_by("forward").agg(pl.col("requested", "found", "empty").sum()),
            flush=True,
        )
        if "iceberg" not in stores:
            return
        unique = np.unique(pairs["sid"] * CONDITION_CLASSES + pairs["class"])
        rows, mz, height = stores["iceberg"]
        held = unique[
            rows[unique // CONDITION_CLASSES, unique % CONDITION_CLASSES] >= 0
        ]
        rng = np.random.default_rng(self.seed)
        chosen = np.sort(rng.choice(held, min(self.sample, len(held)), replace=False))
        sids, classes = chosen // CONDITION_CLASSES, chosen % CONDITION_CLASSES
        frame = pl.DataFrame(
            {
                "key": structures["key"].gather(sids),
                "smiles": structures["smiles"].gather(sids),
                "class": classes,
                "adduct": [
                    GLACIER_ADDUCTS[item // len(INSTRUMENTS)] for item in classes
                ],
                "instrument": [
                    INSTRUMENTS[item % len(INSTRUMENTS)] for item in classes
                ],
            }
        )
        for name, (rows, mz, height) in stores.items():
            place = rows[sids, classes]
            safe = place.clip(0)
            frame = frame.with_columns(
                pl.Series(
                    f"{name}_mz", np.where(place[:, None] >= 0, mz[safe], np.nan)
                ),
                pl.Series(
                    f"{name}_height",
                    np.where(
                        place[:, None] >= 0, height[safe].astype(np.float32), np.nan
                    ),
                ),
            )
        frame.write_parquet(self.output / "token-sample.parquet")


def requested(work: Path) -> dict[str, np.ndarray]:
    frame = pl.concat(
        [
            pl.read_parquet(
                pack_directory(work, PACK) / candidate_file(world),
                columns=["molecule", "sid"],
            )
            for world in range(len(WORLDS))
        ]
    ).unique()
    molecules = frame["molecule"].to_numpy()
    sids = frame["sid"].to_numpy().astype(np.int64)
    slots = np.load(work / CONDITION_SLOTS)
    parts = []
    for place in range(CONDITIONS):
        chosen = slots[molecules, place, 0] >= 0
        adduct = slots[molecules[chosen], place, 0].astype(np.int64)
        instrument = slots[molecules[chosen], place, 1].astype(np.int64)
        parts.append(
            pl.DataFrame(
                {
                    "molecule": molecules[chosen],
                    "sid": sids[chosen],
                    "class": adduct * len(INSTRUMENTS) + instrument,
                }
            )
        )
    found = pl.concat(parts).unique()
    return {name: found[name].to_numpy() for name in ("molecule", "sid", "class")}


def load_store(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.load(folder / PAIR_ROWS),
        np.load(folder / PREDICTED_MZ, mmap_mode="r"),
        np.load(folder / PREDICTED_HEIGHT, mmap_mode="r"),
    )


if __name__ == "__main__":
    CliApp.run(RankerKernelDiagnosticsCLI)
