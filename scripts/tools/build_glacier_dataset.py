import json
import pathlib
import shutil
from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.inference.forward_rerank import SETTINGS, WEIGHTS
from enveda_casmi.provenance import sha256_file, write_manifest

ROOT = Path(__file__).resolve().parents[2]
OVERLAY = (
    "src/enveda_casmi/glacier/__init__.py",
    "src/enveda_casmi/glacier/LICENSE",
    "src/enveda_casmi/glacier/features.py",
    "src/enveda_casmi/glacier/graphormer.py",
    "src/enveda_casmi/glacier/model.py",
    "src/enveda_casmi/glacier/training.py",
    "src/enveda_casmi/inference/forward_rerank.py",
    "scripts/pipeline/predict.py",
)


class BuildCLI(CLISettings):
    model_config = describe(
        "Build the GLACIER folder for predict.py --glacier and its Kaggle dataset: "
        "the fine-tuned GLACIER weights with the released hyperparameters "
        "(glacier.pt), the rerank settings (rerank.json: shortlist depth, fused-score "
        "weights, gate, adducts, grid energies, batch) and a code overlay "
        "(code/: the plain-torch port, the rerank module and predict.py) that the "
        "notebook copies over the bundle's code"
    )

    checkpoint: Path = Field(
        description="Released GLACIER best.ckpt from ms-pred (hyperparameters)"
    )
    finetuned: Path = Field(
        description="Lightning checkpoint of finetune_glacier.py (model weights)"
    )
    output: Path = Field(description="New directory")
    depth: int = Field(description="Candidates reranked per molecule")
    weights: dict[str, float] = Field(
        description="The fused score's weights on "
        "the scorer score and the match statistics, as JSON"
    )
    gate: float = Field(
        default=0.9,
        description="Best spectral cosine from which a molecule keeps the scorer's "
        "order (the candidate scorer's gate)",
    )
    energies: tuple[float, ...] = Field(
        default=(20.0, 40.0), description="Collision energies predicted"
    )
    adducts: tuple[str, ...] = Field(
        description="Adducts of the measured spectra to compare against"
    )
    batch: int = Field(default=64, description="Spectra per forward pass")

    def cli_cmd(self) -> None:
        torch.serialization.add_safe_globals([pathlib.PosixPath])
        saved = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.output.mkdir(parents=True)
        tuned = torch.load(self.finetuned, map_location="cpu", weights_only=True)
        torch.save(
            {
                "state_dict": {
                    name.removeprefix("model."): value
                    for name, value in tuned["state_dict"].items()
                    if name.startswith("model.")
                },
                "hyper_parameters": dict(saved["hyper_parameters"]),
                "training_metadata": saved["training_metadata"],
            },
            self.output / WEIGHTS,
        )
        settings = {
            "depth": self.depth,
            "weights": self.weights,
            "gate": self.gate,
            "energies": list(self.energies),
            "adducts": list(self.adducts),
            "batch": self.batch,
        }
        (self.output / SETTINGS).write_text(json.dumps(settings, indent=2) + "\n")
        for name in OVERLAY:
            target = self.output / "code" / name.removeprefix("src/")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        write_manifest(
            self.output,
            "glacier",
            {
                "checkpoint_sha256": sha256_file(self.checkpoint),
                "finetuned_sha256": sha256_file(self.finetuned),
                **settings,
            },
            [str(self.checkpoint.resolve()), str(self.finetuned.resolve())],
            rule_version=3,
        )


if __name__ == "__main__":
    CliApp.run(BuildCLI)
