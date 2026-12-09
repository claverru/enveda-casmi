import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = (
    "scripts/__init__.py",
    "scripts/pipeline/__init__.py",
    "scripts/pipeline/cleavage_rerank.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class StageCleavageRankerDataset(CLISettings):
    model_config = describe(
        "Stage the private Kaggle dataset of a CleavageRanker: cleavage-ranker.pt re-saved weights-only with its "
        "model settings and the GraphEncoder config embedded, config/baseline.yaml, a code/ snapshot of "
        "enveda_casmi plus scripts/pipeline/cleavage_rerank.py and REVISION, manifest.json with SHA-256 values and "
        "dataset-metadata.json"
    )

    weights: Path = Field(
        description="Exported cleavage-ranker.pt (settings + state_dict)"
    )
    output: Path = Field(description="Dataset folder to create")
    dataset_id: str = Field(
        default="claverru/casmi-cleavage-ranker-v2", description="Kaggle dataset id"
    )
    title: str = Field(
        default="casmi-cleavage-ranker-v2", description="Kaggle dataset title"
    )

    def cli_cmd(self) -> None:
        if self.output.exists():
            raise FileExistsError(self.output)
        saved = torch.load(self.weights, map_location="cpu", weights_only=False)
        model = saved["settings"]["model"]
        graph = torch.load(
            ROOT / model["graph_weights"], map_location="cpu", weights_only=True
        )["config"]
        (self.output / "config").mkdir(parents=True)
        bundle = self.output / "cleavage-ranker.pt"
        torch.save(
            {
                "settings": model,
                "graph_config": graph,
                "state_dict": saved["state_dict"],
            },
            bundle,
        )
        shutil.copyfile(
            ROOT / model["experiment"], self.output / "config" / "baseline.yaml"
        )
        code = self.output / "code"
        shutil.copytree(
            ROOT / "src/enveda_casmi",
            code / "enveda_casmi",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        for name in SCRIPTS:
            (code / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, code / name)
        revision = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            [
                "git",
                "-C",
                str(ROOT),
                "status",
                "--porcelain",
                "src",
                "scripts/pipeline/cleavage_rerank.py",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        (code / "REVISION").write_text(f"{revision}{' dirty' if dirty else ''}\n")
        files = sorted(p for p in self.output.rglob("*") if p.is_file())
        (self.output / "manifest.json").write_text(
            json.dumps(
                {
                    "kind": "cleavage-ranker",
                    "source": str(self.weights),
                    "source_sha256": sha256(self.weights),
                    "weights_sha256": sha256(bundle),
                    "files": {
                        str(p.relative_to(self.output)): sha256(p) for p in files
                    },
                },
                indent=1,
            )
        )
        (self.output / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": self.title,
                    "id": self.dataset_id,
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                },
                indent=1,
            )
        )
        size = sum(p.stat().st_size for p in self.output.rglob("*") if p.is_file())
        print(f"staged {self.output}: {size / 2**20:.1f} MiB, weights {sha256(bundle)}")


if __name__ == "__main__":
    CliApp.run(StageCleavageRankerDataset)
