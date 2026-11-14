from pathlib import Path

import pytorch_lightning as L
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.modeling.encoder import PRIOR_RANGE
from enveda_casmi.training.lightning import MoleculeDataModule, MoleculeModule
from enveda_casmi.training.runs import run_trainer


class WeightCLI(CLISettings):
    model_config = describe(
        "Validates a finished encoder-only screen once per prior weight w: the kNN "
        "neighbour prior's logit is replaced by w × prior logit + (1 − w) × marginal "
        "logit before the bit predictor adds the encoder's own reading (w = 1 is the "
        "trained model, w = 0 the direct path alone). Writes one validation run per "
        "weight under the output folder"
    )

    run: Path = Field(description="Run folder of the screen")
    weights: tuple[float, ...] = Field(description="Prior weights to validate")
    output: Path = Field(description="Folder to write")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: WeightCLI) -> None:
    config = load_config(cli.run / "config.yaml")
    resolved = config.model_dump(mode="json")
    resolved["paths"]["encoder_weights"] = None
    resolved["paths"]["decoder_weights"] = None
    L.seed_everything(config.seed, workers=True)
    module = MoleculeModule(resolved)
    state = torch.load(
        cli.run / "fold-0" / "checkpoints" / "last.ckpt",
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    loaded = module.load_state_dict(state, strict=False)
    if loaded.unexpected_keys or loaded.missing_keys:
        raise ValueError(f"checkpoint mismatch: {loaded}")
    module.model.encoder.memory.load_structures(config.structures_dir)
    encoder = module.model.encoder
    neighbour_prior = encoder.neighbour_prior
    data = MoleculeDataModule(module.config, 0)
    for weight in cli.weights:

        def weighted_prior(batch: dict, precursor: torch.Tensor, weight=weight):
            probabilities, *rest = neighbour_prior(batch, precursor)
            marginal = encoder.memory.marginal().to(probabilities.dtype)
            logits = weight * torch.logit(probabilities.clamp(*PRIOR_RANGE)) + (
                1 - weight
            ) * torch.logit(marginal.clamp(*PRIOR_RANGE))
            return (torch.sigmoid(logits), *rest)

        encoder.neighbour_prior = weighted_prior
        trainer = run_trainer(
            cli.output / f"weight-{weight}", config.trainer.precision, 1, []
        )
        trainer.validate(module, data)


if __name__ == "__main__":
    CliApp.run(WeightCLI)
