import torch

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import StructureDataset, data_loader, load_bond_marginals
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modeling.tokens import SpectrumTokens
from enveda_casmi.training.losses import graph_losses
from enveda_casmi.training.runs import (
    LOG_STEPS,
    ClippedModule,
    compile_denoiser,
    linear_cooldown,
    save_pass,
    step_schedule,
    warmed_pass_decay,
)

DECODER_PREFIXES = (
    "denoiser.",
    "encoder.predictor.embedding.",
    "encoder.predictor.strength.",
)


def bit_tokens(model: MoleculeModel, fingerprints: torch.Tensor) -> SpectrumTokens:
    predictor = model.encoder.predictor
    ranked = fingerprints.topk(TOP_BITS, dim=1)
    padding = ranked.values == 0
    padding[:, 0] = False
    values = predictor.embedding(ranked.indices)
    values = values + predictor.strength(ranked.values.unsqueeze(-1))
    return SpectrumTokens(values * (~padding).unsqueeze(-1), padding)


def pretraining_losses(
    model: MoleculeModel, config: ExperimentConfig, batch: dict
) -> tuple[dict, torch.Tensor]:
    tokens = bit_tokens(model, batch["fingerprints"])
    losses = graph_losses(model, config, batch, tokens)
    return losses, sum(losses.values())


class DecoderPretraining(ClippedModule):
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = ExperimentConfig.model_validate(config)
        self.model = MoleculeModel(self.config)
        self.model.diffusion.marginals.copy_(
            load_bond_marginals(self.config.pretraining_dir)
        )
        self.cooldown: tuple[int, float] | None = None

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        saved = checkpoint["state_dict"]
        checkpoint["state_dict"] = {
            key: saved[key]
            if key.removeprefix("model.").startswith(DECODER_PREFIXES)
            else value
            for key, value in self.state_dict().items()
        }

    def on_fit_start(self) -> None:
        compile_denoiser(self.model)
        self.pretraining_losses = torch.compile(
            pretraining_losses, dynamic=True, mode="reduce-overhead"
        )

    def train_dataloader(self):
        dataset = StructureDataset(
            self.config.pretraining_dir, self.config.fingerprint.bits
        )
        return data_loader(dataset, self.config, training=True)

    def training_step(self, batch: dict, batch_index: int) -> torch.Tensor:
        torch.compiler.cudagraph_mark_step_begin()
        losses, total = self.pretraining_losses(self.model, self.config, batch)
        if batch_index % LOG_STEPS == 0:
            for name, value in losses.items():
                self.log(
                    f"train/{name}",
                    value.detach().clone(),
                    on_step=True,
                    on_epoch=False,
                )
            self.log(
                "train/loss",
                total.detach().clone(),
                prog_bar=True,
                on_step=True,
                on_epoch=False,
            )
        return total

    def on_train_epoch_end(self) -> None:
        save_pass(self.trainer, self.decoder_state(), "decoder")

    def configure_optimizers(self):
        parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if name.startswith(DECODER_PREFIXES)
        ]
        steps, rate = self.cooldown or (0, self.config.pretraining.learning_rate)
        optimizer = torch.optim.AdamW(
            parameters,
            lr=rate,
            weight_decay=self.config.trainer.weight_decay,
            fused=True,
        )
        if self.cooldown:
            return step_schedule(optimizer, linear_cooldown(optimizer, steps))
        scheduler = warmed_pass_decay(
            optimizer,
            self.config.pretraining.warmup_steps,
            self.trainer.estimated_stepping_batches // self.trainer.max_epochs,
            self.config.pretraining.pass_decay,
        )
        return step_schedule(optimizer, scheduler)

    def decoder_state(self) -> dict:
        return {
            name: value
            for name, value in self.model.state_dict().items()
            if name.startswith(DECODER_PREFIXES)
        }
