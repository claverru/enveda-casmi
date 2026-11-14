from pathlib import Path

import pytorch_lightning as L
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule
from enveda_casmi.training.runs import run_trainer


class BaselineCLI(CLISettings):
    model_config = describe(
        "Validates a finished encoder-only screen once through the rank-loss code copy "
        "(PYTHONPATH=outputs/experiments/rank-loss/code), so its final checkpoint gets "
        "the isomer metrics of docs/ongoing/rank-loss-screen.md: the truth's "
        "reciprocal rank among its mined candidates by the cosine of the predicted "
        "fingerprint (val/fingerprint_rr); the ranker is untrained, so val/rank_rr is "
        "meaningless here. Writes metrics and validation rows under the output folder"
    )

    run: Path = Field(description="Run folder of the screen")
    candidates: Path = Field(description="Folder of build_rank_candidates.py")
    output: Path = Field(description="Folder to write")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: BaselineCLI) -> None:
    config = load_config(cli.run / "config.yaml")
    resolved = config.model_dump(mode="json")
    resolved["paths"]["encoder_weights"] = None
    resolved["paths"]["decoder_weights"] = None
    resolved["paths"]["rank_candidates"] = str(cli.candidates.resolve())
    L.seed_everything(config.seed, workers=True)
    module = MoleculeModule(resolved)
    state = torch.load(
        cli.run / "fold-0" / "checkpoints" / "last.ckpt",
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    loaded = module.load_state_dict(state, strict=False)
    if loaded.unexpected_keys or any(
        not key.startswith("ranker.") for key in loaded.missing_keys
    ):
        raise ValueError(f"checkpoint mismatch: {loaded}")
    module.model.encoder.memory.load_structures(config.structures_dir)
    trainer = run_trainer(cli.output, config.trainer.precision, 1, [])
    trainer.validate(module, MoleculeDataModule(module.config, 0))


if __name__ == "__main__":
    CliApp.run(BaselineCLI)
