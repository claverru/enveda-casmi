import shutil
from pathlib import Path

import polars as pl
import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import STRUCTURES
from enveda_casmi.inference.ranking import PRIORS
from enveda_casmi.inference.retrieval import LABELLED_PRIORS, PRERANKER
from enveda_casmi.kaggle import copy_package, download_wheels
from enveda_casmi.provenance import sha256_file, write_manifest

ROOT = Path(__file__).resolve().parents[2]
MODEL = "model.pt"
SCORER = "scorer.json"
PREFIX = "model."


def copy_code(directory: Path) -> None:
    copy_package(directory)
    pipeline = directory / "scripts" / "pipeline"
    pipeline.mkdir(parents=True)
    for name in ("__init__.py", "predict.py"):
        shutil.copy2(ROOT / "scripts" / "pipeline" / name, pipeline / name)
    shutil.copy2(ROOT / "scripts" / "__init__.py", pipeline.parent / "__init__.py")


class ExportCLI(CLISettings):
    model_config = describe(
        "Package a checkpoint with its config, database pre-ranker, candidate scorer, "
        "labelled structures "
        "and their database priors, code, wheels and notebook into a bundle for offline "
        "inference"
    )

    checkpoint: Path = Field(description="Lightning checkpoint to export")
    scorer: Path = Field(
        description="Candidate scorer JSON from scripts.tools.fit_candidate_scorer"
    )
    preranker: Path = Field(
        description="Database pre-ranker JSON (cheap features of every candidate in "
        "the mass window)"
    )
    output: Path = Field(description="New bundle directory")

    def cli_cmd(self) -> None:
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        resolved = checkpoint["hyper_parameters"]["config"]
        self.output.mkdir(parents=True)
        torch.save(
            {
                key.removeprefix(PREFIX): value
                for key, value in checkpoint["state_dict"].items()
                if key.startswith(PREFIX)
            },
            self.output / MODEL,
        )
        (self.output / "config.yaml").write_text(
            yaml.safe_dump(resolved, sort_keys=False)
        )
        shutil.copy2(ROOT / "scripts" / "pipeline" / "inference.ipynb", self.output)
        shutil.copy2(self.scorer, self.output / SCORER)
        shutil.copy2(self.preranker, self.output / PRERANKER)
        config = ExperimentConfig.model_validate(resolved)
        pl.read_parquet(
            config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
        ).write_parquet(self.output / STRUCTURES)
        for name in PRIORS:
            shutil.copy2(
                config.retrieval_dir / LABELLED_PRIORS / name, self.output / name
            )
        copy_code(self.output / "code")
        download_wheels(self.output / "wheels")
        write_manifest(
            self.output,
            "bundle",
            {
                "checkpoint_sha256": sha256_file(self.checkpoint),
                "model_sha256": sha256_file(self.output / MODEL),
                "structures": config.structures_dir.name,
                "retrieval": config.retrieval_dir.name,
            },
            [
                str(self.checkpoint.expanduser().resolve()),
                str(self.scorer),
                str(self.preranker),
            ],
        )


if __name__ == "__main__":
    CliApp.run(ExportCLI)
