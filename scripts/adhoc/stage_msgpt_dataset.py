import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = (
    "scripts/__init__.py",
    "scripts/pipeline/__init__.py",
    "scripts/pipeline/msgpt_novo.py",
)
OVERLAY = ("enveda_casmi/modeling/msgpt.py", "scripts/pipeline/msgpt_novo.py")
EXTERNAL = ROOT / "data/external/msgpt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class StageMsGptDataset(CLISettings):
    model_config = describe(
        "Stage the private Kaggle dataset of an MS-GPT de novo model: msgpt.pt (hard link), "
        "msgpt_tokenizer.json, the MS-GPT licence, a code/ snapshot of enveda_casmi plus "
        "scripts/pipeline/msgpt_novo.py and REVISION, manifest.json (kind msgpt-novo, weight, "
        "tokenizer and overlay SHA-256 values) and dataset-metadata.json"
    )

    weights: Path = Field(
        default=Path("outputs/experiments/msgpt-np/run-oof/msgpt.pt"),
        description="MS-GPT checkpoint to ship",
    )
    output: Path = Field(
        default=Path("outputs/kaggle/msgpt-np-v1/dataset"),
        description="Dataset folder to create",
    )
    dataset_id: str = Field(
        default="claverru/casmi-msgpt-np-v1", description="Kaggle dataset id"
    )
    title: str = Field(default="casmi-msgpt-np-v1", description="Kaggle dataset title")

    def cli_cmd(self) -> None:
        if self.output.exists():
            raise FileExistsError(self.output)
        self.output.mkdir(parents=True)
        weights = self.output / "msgpt.pt"
        os.link(self.weights, weights)
        tokenizer = self.output / "msgpt_tokenizer.json"
        shutil.copyfile(EXTERNAL / "msgpt_tokenizer.json", tokenizer)
        shutil.copyfile(
            EXTERNAL / "LICENSE_MS-GPT.txt", self.output / "LICENSE_MS-GPT.txt"
        )
        code = self.output / "code"
        shutil.copytree(
            ROOT / "src/enveda_casmi",
            code / "enveda_casmi",
            ignore=shutil.ignore_patterns("__pycache__", ".ruff_cache"),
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
            ["git", "-C", str(ROOT), "status", "--porcelain", "src", *SCRIPTS],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        revision = f"{revision}{' dirty' if dirty else ''}"
        (code / "REVISION").write_text(f"{revision}\n")
        files = sorted(p for p in self.output.rglob("*") if p.is_file())
        (self.output / "manifest.json").write_text(
            json.dumps(
                {
                    "kind": "msgpt-novo",
                    "source": str(self.weights),
                    "git_revision": revision,
                    "weights_sha256": sha256(weights),
                    "tokenizer_sha256": sha256(tokenizer),
                    "overlay_sha256": {name: sha256(code / name) for name in OVERLAY},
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
                    "licenses": [{"name": "Apache 2.0"}],
                    "isPrivate": True,
                },
                indent=1,
            )
        )
        size = sum(p.stat().st_size for p in self.output.rglob("*") if p.is_file())
        print(
            f"staged {self.output}: {size / 2**20:.1f} MiB, weights {sha256(weights)}"
        )


if __name__ == "__main__":
    CliApp.run(StageMsGptDataset)
