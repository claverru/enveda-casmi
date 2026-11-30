import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.sets import LOCAL_CONFIG, spectrum_polarity
from enveda_casmi.crossencoder.worlds import BANNED
from enveda_casmi.data.dataset import STRUCTURES as LABELLED_STRUCTURES
from enveda_casmi.training.lightning import LABELLED_SOURCE, role_table

SEED = 0
EXTERNAL_LIBRARIES = {"e180-replay": "enveda-180"}


class Common(BaseModel):
    output: Path = Field(description="Set directory")
    config: Path = Field(
        default=LOCAL_CONFIG, description="Config with local data paths"
    )
    threads: int = Field(default=4, description="Torch threads")


class External(Common):
    model_config = describe(
        "External-replay set of the one-model ranker in the layout of "
        "build_crossencoder_lists.py holdout, from a replay set of data/prepared "
        "(e180-replay: the Enveda-180 replay): molecules.parquet (structure = the "
        "truth's labelled id or -1, library, metric_key, mass, polarity bitmask, "
        "documented, coconut, novel, nearest and `class` as in the replay (its pool "
        "class), massspecgym_train from the role table by metric key, split = the "
        "source name), test.parquet as in the replay, and an empty banned.npz (no "
        "molecule has a class-1 world). --molecules draws a seeded subset (e180: 500). "
        "The set then runs the shared stages (set, encode, pool, "
        "sample_crossencoder_novo --world masked, candidates, predicted)"
    )

    source: str = Field(description=f"Replay name ({', '.join(EXTERNAL_LIBRARIES)})")
    molecules: int = Field(default=0, description="Molecules to draw (0 = all)")
    seed: int = Field(default=SEED, description="Random seed")

    def cli_cmd(self) -> None:
        torch.set_num_threads(self.threads)
        config = load_config(self.config)
        data = Path("data/prepared") / self.source
        frame = pl.read_parquet(data / "molecules.parquet")
        if self.molecules and frame.height > self.molecules:
            chosen = np.random.default_rng(self.seed).choice(
                frame.height, self.molecules, replace=False
            )
            frame = frame.select(pl.all().gather(np.sort(chosen)))
        spectra = pl.read_parquet(data / "test.parquet").filter(
            pl.col("molecule_id").is_in(frame["molecule_id"].implode())
        )
        keys = pl.read_parquet(
            config.structures_dir / LABELLED_STRUCTURES, columns=["metric_key"]
        )["metric_key"]
        place = {key: index for index, key in enumerate(keys)}
        structures = np.array(
            [place.get(key, -1) for key in frame["metric_key"]], np.int64
        )
        flagged = role_table(config).filter(
            pl.col("source") == LABELLED_SOURCE, "massspecgym_train"
        )["metric_key"]
        molecules = (
            frame.drop("polarity")
            .with_columns(structure=pl.Series(structures))
            .join(spectrum_polarity(spectra), on="molecule_id", maintain_order="left")
            .select(
                "molecule_id",
                pl.col("structure").cast(pl.Int32),
                pl.lit(EXTERNAL_LIBRARIES[self.source]).alias("library"),
                "metric_key",
                "mass",
                "polarity",
                "documented",
                "coconut",
                "novel",
                pl.col("nearest").cast(pl.Float64),
                pl.col("metric_key")
                .is_in(flagged.implode())
                .alias("massspecgym_train"),
                "class",
                pl.lit(self.source).alias("split"),
                pl.lit(False).alias("exact_copy"),
            )
        )
        self.output.mkdir(parents=True, exist_ok=True)
        molecules.write_parquet(self.output / "molecules.parquet")
        spectra.write_parquet(self.output / "test.parquet")
        np.savez(
            self.output / BANNED,
            lengths=np.zeros(molecules.height, np.int64),
            rows=np.zeros(0, np.int64),
        )
        report = {
            "molecules": molecules.height,
            "spectra": spectra.height,
            "in_labelled_bank": int((structures >= 0).sum()),
            "by_class": dict(molecules.group_by("class").len().iter_rows()),
            "documented": int(molecules["documented"].sum()),
            "novel": int(molecules["novel"].sum()),
            "massspecgym_train": int(molecules["massspecgym_train"].sum()),
        }
        self.output.joinpath("external.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)


class SetsCLI(CLISettings):
    model_config = describe(
        "External-replay sets of the one-model ranker (stage external) in the layout "
        "of build_crossencoder_lists.py holdout, so every later stage runs on them "
        "unchanged; the natural-product replay, the 332 timsTOF held-out and the "
        "Multiplex replay are inside the role table's hold-out since 2026-11-20"
    )

    external: CliSubCommand[External] = command(External)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(SetsCLI)
