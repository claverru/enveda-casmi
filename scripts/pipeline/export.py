import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.kaggle import KAGGLE_PLATFORM, KAGGLE_PYTHON, OFFLINE_WHEELS
from enveda_casmi.provenance import git_revision, sha256_file

ROOT = Path(__file__).resolve().parents[2]
MODEL = "model.pt"
PREFIX = "model."


def download_wheels(directory: Path) -> None:
    directory.mkdir()
    subprocess.run(
        [
            "uvx",
            "pip",
            "download",
            "--no-deps",
            "--only-binary",
            ":all:",
            "--python-version",
            KAGGLE_PYTHON,
            "--platform",
            KAGGLE_PLATFORM,
            "--dest",
            str(directory),
            *OFFLINE_WHEELS,
        ],
        check=True,
        stdout=sys.stderr,
    )


def copy_code(directory: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info")
    shutil.copytree(
        ROOT / "src" / "enveda_casmi", directory / "enveda_casmi", ignore=ignore
    )
    pipeline = directory / "scripts" / "pipeline"
    pipeline.mkdir(parents=True)
    for name in ("__init__.py", "predict.py"):
        shutil.copy2(ROOT / "scripts" / "pipeline" / name, pipeline / name)
    shutil.copy2(ROOT / "scripts" / "__init__.py", pipeline.parent / "__init__.py")


class ExportCLI(CLISettings):
    model_config = describe(
        "Package a checkpoint with its config, code, wheels and notebook into a "
        "bundle for offline inference"
    )

    checkpoint: Path = Field(description="Lightning checkpoint to export")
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
        copy_code(self.output / "code")
        download_wheels(self.output / "wheels")
        (self.output / "manifest.json").write_text(
            json.dumps(
                {
                    "checkpoint": str(self.checkpoint.expanduser().resolve()),
                    "checkpoint_sha256": sha256_file(self.checkpoint),
                    "model_sha256": sha256_file(self.output / MODEL),
                    "git_revision": git_revision(),
                    "created": datetime.now(UTC).isoformat(),
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    CliApp.run(ExportCLI)
