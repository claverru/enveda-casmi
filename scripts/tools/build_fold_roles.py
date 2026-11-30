from pathlib import Path
from typing import Annotated

import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger
from tqdm import tqdm

import scripts.tools.build_e180_replay as e180_replay
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import RULE_VERSIONS, load_config
from enveda_casmi.provenance import write_manifest
from enveda_casmi.training.splits import ROLES, fold_roles, fold_roles_dir, role_table
from scripts.tools.build_e180_replay import structure_table
from scripts.tools.build_roles import WORKERS, with_novelty, with_read_order

FOLD_COLUMNS = ("nearest", "novel", "multiplex", "read", "read_order")


class FoldRolesCLI(CLISettings):
    model_config = describe(
        "Write the role table of each hash fold k (roles_dir/fold-k/roles.parquet): "
        "the role assignment of fold_roles for fold k with the hold-out columns of "
        "build_roles.py recomputed against fold k's training rows (nearest training "
        "Tanimoto, novel, read and read_order; inner_fold as stored). The Multiplex "
        "fingerprints are described once for all folds. Read by fold_role_table and "
        "build_crossencoder_lists.py --fold"
    )

    config: Path = Field(description="Experiment YAML file, for the prepared data")
    folds: list[Annotated[int, Field(ge=1)]] = Field(
        [1, 2, 3, 4], description="Hash folds held out"
    )
    device: str = Field(
        "cuda", description="Device for the nearest-training similarity"
    )

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        e180_replay.WORKERS = WORKERS
        config = load_config(self.config)
        wrong = [fold for fold in self.folds if fold >= config.validation.fold_count]
        if wrong:
            raise ValueError(
                f"folds {wrong} outside 1..{config.validation.fold_count - 1}"
            )
        fingerprints = multiplex_fingerprints(config)
        for fold in tqdm(self.folds, desc="folds"):
            roles = fold_table(config, fold, fingerprints, torch.device(self.device))
            output = fold_roles_dir(config, fold)
            output.mkdir(parents=True, exist_ok=True)
            roles.write_parquet(output / ROLES)
            held = roles.filter(pl.col("role") == "hold-out")
            counts = {
                "hold_out": held.height,
                "hold_out_labelled": held.filter(pl.col("source") == "labelled").height,
                "training": roles.filter(pl.col("role") == "training").height,
                "cut": roles.filter(pl.col("role") == "cut").height,
                "read_fold": roles.filter("read").height,
                "novel": held.filter("novel").height,
            }
            print(fold, counts, flush=True)
            write_manifest(
                output,
                "fold-roles",
                {"roles": config.roles_dir.name, "fold": fold, "counts": counts},
                inputs=[str(config.roles_dir / ROLES)],
                rule_version=RULE_VERSIONS["roles"],
            )


def multiplex_fingerprints(config) -> pl.DataFrame:
    smiles = role_table(config).filter(pl.col("source") == "multiplex")["smiles"]
    fingerprints = structure_table(smiles, config.fingerprint).select(
        "metric_key", "fingerprint"
    )
    if (
        fingerprints.height != smiles.len()
        or fingerprints["metric_key"].n_unique() != smiles.len()
    ):
        raise ValueError(
            f"{smiles.len()} Multiplex SMILES gave {fingerprints.height} fingerprints "
            f"({fingerprints['metric_key'].n_unique()} distinct keys)"
        )
    return fingerprints


def fold_inputs(config, fold: int, fingerprints: pl.DataFrame) -> pl.DataFrame:
    return (
        fold_roles(config, fold)
        .drop(*FOLD_COLUMNS)
        .join(fingerprints, on="metric_key", how="left", maintain_order="left")
    )


def fold_table(
    config, fold: int, fingerprints: pl.DataFrame, device: torch.device
) -> pl.DataFrame:
    inputs = fold_inputs(config, fold, fingerprints)
    return with_read_order(with_novelty(config, inputs, device))


if __name__ == "__main__":
    CliApp.run(FoldRolesCLI)
