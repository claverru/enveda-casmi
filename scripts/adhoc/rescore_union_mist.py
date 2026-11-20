from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.inference.forward_rerank import MIST_NAMES
from enveda_casmi.inference.mist_features import MistFeatures
from enveda_casmi.mist.model import Mist
from scripts.adhoc import refit_coconut_class2 as refit

PREFIXES = {"v": "validation", "m": "mined", "e": "e180"}


class RescoreCLI(CLISettings):
    model_config = describe(
        "Recompute the MIST cosine columns of a class-2 union table with another MIST "
        "checkpoint (merged inputs follow the checkpoint's settings); every other "
        "column is copied"
    )

    union: Path = Field(description="union-<arm>.parquet of refit_coconut_class2")
    mist: Path = Field(description="MIST checkpoint (a 'mist' entry with settings)")
    output: Path = Field(description="Parquet to write")
    work: Path = Field(
        default=Path("outputs/experiments/class2-coconut"),
        description="refit_coconut_class2 work folder (queries, encoder.npz)",
    )
    device: str = Field(default="cuda", description="Torch device")
    batch: int = Field(default=256, description="MIST batch")
    workers: int = Field(default=4, description="Processes for candidate bits")
    limit: int | None = Field(default=None, description="Molecules, for checks")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: RescoreCLI) -> None:
    config = load_config(
        Path("outputs/kaggle/joint-list-refits/dataset/inputs/config.yaml")
    )
    frame = pl.read_parquet(cli.union)
    names = frame["molecule"].unique().sort().to_list()
    if cli.limit:
        names = names[:: max(1, len(names) // cli.limit)][: cli.limit]
        frame = frame.filter(pl.col("molecule").is_in(names))
    molecules = {
        source: [name for name in names if PREFIXES[name[0]] == source]
        for source in PREFIXES.values()
    }
    refit_cli = SimpleNamespace(work=cli.work)
    spectra, probabilities = refit.mist_inputs(refit_cli, config, molecules)
    mist = MistFeatures(
        Mist.load(cli.mist, torch.device(cli.device)),
        cli.batch,
        torch.device(cli.device),
    )
    grouped = frame.group_by("molecule", maintain_order=True).agg(
        pl.col("smiles").unique()
    )
    order = grouped["molecule"].to_list()
    found = mist.features(
        [probabilities.get(name, np.zeros(4096, np.float32)) for name in order],
        [spectra.get(name, []) for name in order],
        grouped["smiles"].to_list(),
        cli.workers,
    )
    values = pl.DataFrame(
        {
            "molecule": [
                name
                for name, smiles in zip(order, grouped["smiles"].to_list(), strict=True)
                for _ in smiles
            ],
            "smiles": [
                text for smiles in grouped["smiles"].to_list() for text in smiles
            ],
            **{
                column: np.concatenate([part[:, index] for part in found])
                for index, column in enumerate(MIST_NAMES)
            },
        }
    )
    frame.drop(MIST_NAMES).join(values, on=["molecule", "smiles"], how="left").select(
        frame.columns
    ).write_parquet(cli.output)
    print(
        f"{frame.height} candidates, {len(order)} molecules -> {cli.output}", flush=True
    )


if __name__ == "__main__":
    CliApp.run(RescoreCLI)
