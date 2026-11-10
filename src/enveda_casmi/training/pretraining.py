from pathlib import Path

import pytorch_lightning as L
import torch

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import StructureDataset, data_loader, load_bond_marginals
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modeling.tokens import SpectrumTokens
from enveda_casmi.training.losses import graph_losses
from enveda_casmi.training.runs import (
    LOG_STEPS,
    RECOMPILE_LIMIT,
    clip_gradients,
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


class DecoderPretraining(L.LightningModule):
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = ExperimentConfig.model_validate(config)
        self.model = MoleculeModel(self.config)
        self.model.diffusion.marginals.copy_(
            load_bond_marginals(self.config.pretraining_dir)
        )

    def on_fit_start(self) -> None:
        torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
        torch._dynamo.config.specialize_float = True
        denoiser = self.model.denoiser
        denoiser.forward = torch.compile(denoiser.forward, dynamic=True)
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
        directory = Path(self.trainer.default_root_dir)
        self.trainer.save_checkpoint(directory / "checkpoints" / "last.ckpt")
        torch.save(
            self.decoder_state(),
            directory / f"decoder-pass-{self.current_epoch + 1}.pt",
        )

    def configure_optimizers(self):
        parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if name.startswith(DECODER_PREFIXES)
        ]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.config.pretraining.learning_rate,
            weight_decay=self.config.trainer.weight_decay,
            fused=True,
        )
        scheduler = warmed_pass_decay(
            optimizer,
            self.config.pretraining.warmup_steps,
            self.trainer.estimated_stepping_batches // self.trainer.max_epochs,
            self.config.pretraining.pass_decay,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ) -> None:
        clip_gradients(optimizer, gradient_clip_val)

    def decoder_state(self) -> dict:
        return {
            name: value
            for name, value in self.model.state_dict().items()
            if name.startswith(DECODER_PREFIXES)
        }
