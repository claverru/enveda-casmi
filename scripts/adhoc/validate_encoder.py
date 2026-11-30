from pathlib import Path

import pytorch_lightning as L
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import SIDE_STRUCTURES
from enveda_casmi.modular.joint import REBUILT_BUFFERS, strip_removed_config
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule
from enveda_casmi.training.runs import LOADER_THREADS, configure_process, run_trainer

ISOMER_LISTS = Path("outputs/experiments/mist-read-fold")


class ValidationModule(MoleculeModule):
    def on_validation_start(self) -> None:
        memory = self.model.encoder.memory
        memory.owners.fill_(-1)
        memory.embeddings.zero_()
        memory.load_structures(self.config.structures_dir)
        memory.load_side(
            self.config.multiplex_dir / SIDE_STRUCTURES,
            self.trainer.datamodule.spare_row,
        )
        super().on_validation_start()


class ValidateEncoderCLI(CLISettings):
    model_config = describe(
        "One encoder-only validation pass of a train.py checkpoint with today's reads "
        "(isomer RR on the read-fold lists, top-4 formula NLL, calibrated bit reads), "
        "so a run that predates the reads gets a paired control; fields removed "
        "from ModelConfig since are dropped from the saved config. Writes "
        "validation/epoch-0.parquet and metrics under the output folder"
    )

    checkpoint: Path = Field(
        description="train.py checkpoint (epoch or cooldown final)"
    )
    output: Path = Field(description="Folder to write")
    save: Path | None = Field(
        default=None,
        description="Also write the checkpoint with the kNN bank rebuilt by this "
        "read's refresh (an averaged checkpoint's bank is a blend of its members')",
    )

    def cli_cmd(self) -> None:
        run(self)


def run(cli: ValidateEncoderCLI) -> None:
    configure_process(LOADER_THREADS)
    state = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    resolved = strip_removed_config(state["hyper_parameters"]["config"])
    resolved["paths"] = resolved["paths"] | {
        "isomer_lists": str(ISOMER_LISTS.resolve())
    }
    resolved["trainer"] = resolved["trainer"] | {"encoder_only": True}
    config = ExperimentConfig.model_validate(resolved)
    L.seed_everything(config.seed, workers=True)
    module = ValidationModule(resolved)
    loaded = module.load_state_dict(state["state_dict"], strict=False)
    missing = [
        name for name in loaded.missing_keys if not name.endswith(REBUILT_BUFFERS)
    ]
    if missing or loaded.unexpected_keys:
        raise ValueError(f"weights differ: {missing[:5]} {loaded.unexpected_keys[:5]}")
    cli.output.mkdir(parents=True, exist_ok=False)
    trainer = run_trainer(
        cli.output, config.trainer.precision, 1, [], num_sanity_val_steps=0
    )
    trainer.validate(module, MoleculeDataModule(config))
    if cli.save is not None:
        torch.save(state | {"state_dict": module.state_dict()}, cli.save)


if __name__ == "__main__":
    CliApp.run(ValidateEncoderCLI)
