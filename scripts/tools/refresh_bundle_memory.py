import json
import shutil
from pathlib import Path

import polars as pl
import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig, load_config
from enveda_casmi.data.dataset import MANIFEST, STRUCTURES, MoleculeDataset
from enveda_casmi.inference.ranking import PRIORS
from enveda_casmi.inference.retrieval import LABELLED_PRIORS
from enveda_casmi.modeling.memory import (
    STRUCTURE_BUFFERS,
    refresh_memory,
    without_structures,
)
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.training.lightning import bank_rows, fold_rows

MODEL = "model.pt"
CONFIG = "config.yaml"


def replace(path: Path, write) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    write(temporary)
    temporary.replace(path)


class RefreshCLI(CLISettings):
    model_config = describe(
        "Attach a bundle to the current labelled structure cache and refill its kNN "
        "bank by the bank rule (every spectrum of every labelled structure, any "
        "adduct, precursor error or peak count); nothing is held out unless "
        "--evaluation; rewrites the "
        "bundle's model.pt, config.yaml (memory_structures), structures.parquet and "
        "database priors in place, replacing hard links"
    )

    bundle: Path = Field(description="Bundle directory to update")
    evaluation: bool = Field(
        default=False,
        description="Hold out the validation fold's enveda-np-examples structures, "
        "for scoring on the timsTOF evaluation set",
    )

    def cli_cmd(self) -> None:
        config = load_config(self.bundle / CONFIG)
        structures = pl.read_parquet(
            config.structures_dir / STRUCTURES, columns=["metric_key", "smiles"]
        )
        resolved = config.model_dump(mode="json")
        resolved["model"]["memory_structures"] = structures.height
        config = ExperimentConfig.model_validate(resolved)
        model = MoleculeModel(config)
        state = torch.load(self.bundle / MODEL, map_location="cpu", weights_only=True)
        loaded = model.load_state_dict(without_structures(state), strict=False)
        missing = [
            key for key in loaded.missing_keys if not key.endswith(STRUCTURE_BUFFERS)
        ]
        if missing or loaded.unexpected_keys:
            raise ValueError(
                f"weights differ: {missing[:5]} {loaded.unexpected_keys[:5]}"
            )
        model.encoder.memory.load_structures(config.structures_dir)
        model.to(torch.device("cuda")).eval()
        held = pl.DataFrame(schema={"structure": pl.Int32})
        if self.evaluation:
            settings = {"validation": {"held_out": 1, "molecules": 1}}
            _, _, held = fold_rows(
                load_config(self.bundle / CONFIG, overrides=settings), 0
            )
        dataset = MoleculeDataset(bank_rows(config, held), config, training=False)
        with torch.inference_mode():
            refresh_memory(model.encoder, dataset)
        filled = int((model.encoder.memory.owners >= 0).sum())
        print(f"structures {structures.height:,}, bank rows {filled:,}", flush=True)
        weights = {key: value.cpu() for key, value in model.state_dict().items()}
        replace(self.bundle / MODEL, lambda path: torch.save(weights, path))
        replace(
            self.bundle / CONFIG,
            lambda path: path.write_text(yaml.safe_dump(resolved, sort_keys=False)),
        )
        replace(self.bundle / STRUCTURES, structures.write_parquet)
        recorded = json.loads((self.bundle / MANIFEST).read_text()) | {
            "kind": "bundle",
            "structures": config.structures_dir.name,
            "retrieval": config.retrieval_dir.name,
            "bank": "evaluation" if self.evaluation else "full",
        }
        replace(
            self.bundle / MANIFEST,
            lambda path: path.write_text(json.dumps(recorded, indent=2) + "\n"),
        )
        for name in PRIORS:
            replace(
                self.bundle / name,
                lambda path, name=name: shutil.copyfile(
                    config.retrieval_dir / LABELLED_PRIORS / name, path
                ),
            )


if __name__ == "__main__":
    CliApp.run(RefreshCLI)
