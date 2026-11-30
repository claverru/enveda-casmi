import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.encoder import SpectrumBackbone
from enveda_casmi.training.runs import (
    LOG_STEPS,
    ClippedModule,
    configure_compiler,
    linear_cooldown,
    save_pass,
    step_schedule,
    warmed_pass_decay,
)

DONOR_TOLERANCE = 0.01
ENCODER_PREFIX = "encoder."


def masked_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / weights.sum().clamp(min=1)


class EncoderPretrainingModule(ClippedModule):
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = ExperimentConfig.model_validate(config)
        self.backbone = SpectrumBackbone(self.config)
        self.detector = nn.Linear(self.config.model.dim, 1)
        self.cooldown: tuple[int, float] | None = None

    def setup(self, stage: str) -> None:
        configure_compiler()
        self.compiled_losses = torch.compile(self.losses, dynamic=True)

    def detection(
        self, batch: dict, corrupted: torch.Tensor, replaced: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        changed = dict(batch)
        changed["mzs"] = corrupted
        tokens, _, _, _ = self.backbone.backbone_tokens(changed)
        logits = self.detector(tokens[:, 1:]).squeeze(-1).float()
        targets = replaced.float()
        weights = (batch["mzs"] > 0).float()
        loss = masked_mean(
            F.binary_cross_entropy_with_logits(logits, targets, reduction="none"),
            weights,
        )
        accuracy = masked_mean(((logits > 0).float() == targets).float(), weights)
        return loss, accuracy

    def donors(self, precursors: torch.Tensor) -> torch.Tensor:
        size = len(precursors)
        device = precursors.device
        order = precursors.argsort()
        rank = torch.empty_like(order)
        rank[order] = torch.arange(size, device=device)
        window = self.config.encoder_pretraining.donor_window
        steps = torch.randint(1, window + 1, (size,), device=device)
        signs = torch.randint(0, 2, (size,), device=device) * 2 - 1
        place = rank + steps * signs
        outside = (place < 0) | (place >= size)
        place = torch.where(outside, rank - steps * signs, place)
        return order[place.clamp(0, size - 1)]

    def clean_masses(
        self, mzs: torch.Tensor, precursors: torch.Tensor, chosen: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mzs > 0
        donors = self.donors(precursors)
        pool = mzs[donors]
        shuffled = pool.gather(
            1, torch.rand_like(pool).masked_fill(pool == 0, 2.0).argsort(dim=1)
        )
        slots = (
            torch.rand_like(mzs).masked_fill(~chosen, 2.0).argsort(dim=1).argsort(dim=1)
        )
        drawn = shuffled.gather(1, slots)
        collide = (
            ((drawn.unsqueeze(2) - mzs.unsqueeze(1)).abs() < DONOR_TOLERANCE)
            & valid.unsqueeze(1)
        ).any(dim=2)
        distinct = (precursors[donors] - precursors).abs() > DONOR_TOLERANCE
        usable = (
            chosen
            & (drawn > 0)
            & (drawn <= precursors[:, None] + self.config.spectra.precursor_margin)
            & ~collide
            & distinct[:, None]
        )
        return drawn, usable

    def losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        fraction = self.config.encoder_pretraining.replace_fraction
        chosen = (torch.rand_like(mzs) < fraction) & (mzs > 0)
        drawn, replaced = self.clean_masses(mzs, batch["precursors"], chosen)
        loss, accuracy = self.detection(
            batch, torch.where(replaced, drawn, mzs), replaced
        )
        return {
            "loss": loss,
            "accuracy": accuracy,
            "replaced": masked_mean(replaced.float(), (mzs > 0).float()),
        }

    def training_step(self, batch: dict, batch_index: int) -> torch.Tensor:
        values = self.compiled_losses(batch)
        if batch_index % LOG_STEPS == 0:
            for name, value in values.items():
                self.log(
                    f"train/{name}",
                    value,
                    prog_bar=name == "loss",
                    on_step=True,
                    on_epoch=False,
                )
        return values["loss"]

    def encoder_state(self) -> dict:
        return {
            ENCODER_PREFIX + key: value
            for key, value in self.backbone.state_dict().items()
        }

    def on_train_epoch_end(self) -> None:
        save_pass(self.trainer, self.encoder_state(), "encoder")

    def configure_optimizers(self):
        settings = self.config.encoder_pretraining
        steps, rate = self.cooldown or (0, settings.learning_rate)
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=rate,
            weight_decay=self.config.trainer.weight_decay,
            fused=True,
        )
        if self.cooldown:
            return step_schedule(optimizer, linear_cooldown(optimizer, steps))
        scheduler = warmed_pass_decay(
            optimizer,
            settings.warmup_steps,
            self.trainer.estimated_stepping_batches // self.trainer.max_epochs,
            settings.pass_decay,
        )
        return step_schedule(optimizer, scheduler)
