import json
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.kaggle import KAGGLE_PLATFORM, KAGGLE_PYTHON
from enveda_casmi.provenance import sha256_file, write_manifest

DEFAULT_OUT = Path("outputs/kaggle/forward-rerank-v2/dataset")
DEFAULT_ICE_REL = Path("outputs/experiments/forward-models/glacier-iceberg-released-blend/iceberg-released.pt")
DEFAULT_ICE_FT = Path("/tmp/iceberg_03d0610e/iceberg.pt")
DEFAULT_FIORA_REPO = Path("outputs/experiments/forward-rerank-v2/fiora-repo")
WHEELS = ("torch-geometric==2.6.1", "treelib==1.8.0", "dill==0.4.1")


def _ignore_fiora(dirpath: str, names: list[str]) -> set[str]:
    p = Path(dirpath)
    ignored = {n for n in names if n == "__pycache__" or n.endswith(".pyc")}
    if p.name == "fiora":
        ignored.update(n for n in names if n == "visualization")
    if p.name == "models" and p.parent.name == "resources":
        ignored.update(n for n in names if n.endswith((".pt", ".json")))
    return ignored


class StageForwardRerankCLI(CLISettings):
    model_config = describe(
        "Stage offline Kaggle dataset claverru/casmi-forward-rerank-v2 (ICEBERG + FIORA OS v1.0.0 + wheels)"
    )

    output: Path = Field(default=DEFAULT_OUT)
    ice_released: Path = Field(default=DEFAULT_ICE_REL)
    ice_finetuned: Path = Field(default=DEFAULT_ICE_FT)
    fiora_repo: Path = Field(default=DEFAULT_FIORA_REPO)
    slug: str = Field(default="claverru/casmi-forward-rerank-v2")
    title: str = Field(default="CASMI26 Forward Rerank v2 (ICEBERG + FIORA OS)")

    def cli_cmd(self) -> None:
        if self.output.exists():
            shutil.rmtree(self.output)
        self.output.mkdir(parents=True, exist_ok=True)

        models_src = self.fiora_repo / "fiora" / "resources" / "models"
        rel_dst = self.output / "iceberg-released.pt"
        ft_dst = self.output / "iceberg-finetuned.pt"
        fiora_state_dst = self.output / "fiora_OS_v1.0.0_state.pt"
        fiora_params_dst = self.output / "fiora_OS_v1.0.0_params.json"
        shutil.copy2(self.ice_released, rel_dst)
        shutil.copy2(self.ice_finetuned, ft_dst)
        shutil.copy2(models_src / "fiora_OS_v1.0.0_state.pt", fiora_state_dst)
        shutil.copy2(models_src / "fiora_OS_v1.0.0_params.json", fiora_params_dst)

        fiora_pkg_dst = self.output / "fiora_pkg" / "fiora"
        shutil.copytree(self.fiora_repo / "fiora", fiora_pkg_dst, ignore=_ignore_fiora)

        wheels_dir = self.output / "wheels"
        wheels_dir.mkdir(parents=True, exist_ok=True)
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
                str(wheels_dir),
                *WHEELS,
            ],
            check=True,
            stdout=sys.stderr,
        )
        wheel_files = sorted(wheels_dir.glob("*.whl"))
        if len(wheel_files) != len(WHEELS):
            raise RuntimeError(f"Expected {len(WHEELS)} wheels, found {wheel_files}")
        for wf in wheel_files:
            if not wf.name.endswith("-py3-none-any.whl"):
                raise RuntimeError(f"Non-pure-Python wheel downloaded: {wf.name}")

        meta = {
            "title": self.title,
            "id": self.slug,
            "licenses": [{"name": "MIT"}],
        }
        (self.output / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
        write_manifest(
            self.output,
            "forward-rerank-v2",
            {
                "ice_released_sha256": sha256_file(rel_dst),
                "ice_finetuned_sha256": sha256_file(ft_dst),
                "fiora_state_sha256": sha256_file(fiora_state_dst),
                "fiora_params_sha256": sha256_file(fiora_params_dst),
                "wheel_sha256": {wf.name: sha256_file(wf) for wf in wheel_files},
            },
        )
        total_mb = sum(p.stat().st_size for p in self.output.rglob("*") if p.is_file()) / 1024**2
        print(f"Staged {self.output} ({total_mb:.1f} MiB, {len(wheel_files)} pure-Python wheels)")


if __name__ == "__main__":
    CliApp.run(StageForwardRerankCLI)
