import json
import os
import shutil
from pathlib import Path

from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe

ROOT = Path(__file__).resolve().parents[2]

NEEDED_FAST_FILES = [
    "enveda_casmi/__init__.py",
    "enveda_casmi/chemistry.py",
    "enveda_casmi/config.py",
    "enveda_casmi/formulas.py",
    "enveda_casmi/crossencoder/__init__.py",
    "enveda_casmi/crossencoder/peaks.py",
    "enveda_casmi/crossencoder/store.py",
    "enveda_casmi/crossencoder/wide_match_gpu.py",
    "enveda_casmi/data/__init__.py",
    "enveda_casmi/data/spectra.py",
    "enveda_casmi/glacier/__init__.py",
    "enveda_casmi/glacier/features.py",
    "enveda_casmi/glacier/graphormer.py",
    "enveda_casmi/glacier/model.py",
    "enveda_casmi/glacier/training.py",
    "enveda_casmi/inference/__init__.py",
    "enveda_casmi/inference/forward_rerank.py",
]


class StageM3bDatasetCLI(CLISettings):
    model_config = describe("Stage self-contained 290MB s98-glacier-5fold Kaggle dataset locally")

    output: Path = ROOT / "outputs/kaggle/s98-glacier-5fold/dataset"

    def cli_cmd(self) -> None:
        out = self.output.resolve()
        if out.exists():
            shutil.rmtree(out)
        code_dir = out / "code"
        code_dir.mkdir(parents=True, exist_ok=True)

        shutil.copytree(
            ROOT / "src/enveda_casmi",
            code_dir / "enveda_casmi",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (code_dir / "enveda_casmi/cli.py").write_text(
            "def describe(description: str) -> dict:\n    return {'description': description}\n"
        )
        cfg_p = code_dir / "enveda_casmi/config.py"
        cfg_src = cfg_p.read_text()
        cfg_src = cfg_src.replace(
            "from pydantic_settings import (\n"
            "    BaseSettings,\n"
            "    CliPositionalArg,\n"
            "    CliSettingsSource,\n"
            "    SettingsConfigDict,\n"
            ")\n",
            "",
        )
        if "def parse_experiment_arguments" in cfg_src:
            cfg_src = cfg_src[: cfg_src.index("def parse_experiment_arguments")]
        cfg_p.write_text(cfg_src)

        (code_dir / "scripts").mkdir(parents=True, exist_ok=True)
        (code_dir / "scripts/__init__.py").write_text("")
        (code_dir / "scripts/pipeline").mkdir(parents=True, exist_ok=True)
        (code_dir / "scripts/pipeline/__init__.py").write_text("")
        gl5_src = (ROOT / "scripts/pipeline/glacier5_rerank.py").read_text()
        gl5_clean = gl5_src.replace(
            "from pydantic import Field\nfrom pydantic_settings import CliApp\n", ""
        ).replace("from enveda_casmi.cli import CLISettings, describe\n", "")
        cut = gl5_clean.index("class Glacier5RerankCLI")
        (code_dir / "scripts/pipeline/glacier5_rerank.py").write_text(gl5_clean[:cut])
        shutil.copy2(
            ROOT / "scripts/pipeline/m3b_gl5_cli.py",
            code_dir / "scripts/pipeline/m3b_gl5_cli.py",
        )

        weights_dir = out / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        total_bytes = 0
        for fold in range(5):
            src_w = ROOT / f"outputs/kaggle/glacier-fold{fold}-fixed/dataset/glacier.pt"
            dst_w = weights_dir / f"glacier_fold{fold}.pt"
            try:
                os.link(src_w, dst_w)
            except OSError:
                shutil.copy2(src_w, dst_w)
            total_bytes += dst_w.stat().st_size

        meta = {
            "title": "CASMI26 S98 5-Fold ConditionedGlacier M3b",
            "id": "claverru/casmi-s98-glacier-5fold",
            "licenses": [{"name": "CC0-1.0"}],
        }
        (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
        print(
            json.dumps(
                {
                    "output": str(out),
                    "n_code_files": len(NEEDED_FAST_FILES) + 2,
                    "n_weights": 5,
                    "weights_mb": round(total_bytes / (1024 * 1024), 2),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    CliApp.run(StageM3bDatasetCLI)
