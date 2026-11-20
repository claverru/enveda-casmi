import json
import math
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.flare.data import ListBatches, split
from enveda_casmi.flare.model import FlareScorer

GRADIENT_CLIP = 1.0
SPEED_INTERVAL = 200
SPECTRUM_KEYS = ("forms", "intensities", "adducts", "bands", "parents")


class TrainCLI(CLISettings):
    model_config = describe(
        "Trains the FLARE-form spectrum-structure scorer (enveda_casmi.flare) on the "
        "cache of build_flare_cache.py: per molecule 1-4 of its spectra as "
        "subformula peak tokens against the atoms of the truth and 15 same-formula "
        "decoys (COCONUT members first, then Tanimoto-hard pool isomers), peak-atom "
        "max alignment, listwise softmax with the truth as target, COCONUT truths "
        "weighted 3. Structures with id divisible by 64 are held out and read after "
        "every epoch: truth reciprocal rank and first rate among the 16, the same on "
        "COCONUT truths, and both with the spectra rolled to the next molecule of the "
        "batch (spectrum-blind read, chance = 1/candidates). --blind trains on "
        "rolled spectra (the control). AdamW, warm-up then cosine, bf16. Writes "
        "data.json, epochs.jsonl, speed.txt (step, steps/s every 200 steps), "
        "metrics/, a weights-only checkpoint per epoch and final.ckpt"
    )

    cache: Path = Field(description="Folder of build_flare_cache.py")
    output: Path = Field(description="Run directory to write")
    epochs: int = Field(default=30, description="Passes over the training molecules")
    steps: int | None = Field(default=None, description="Stop after these steps")
    batch_size: int = Field(default=256, description="Molecules per step")
    learning_rate: float = Field(default=3e-4, description="Peak learning rate")
    warmup: int = Field(default=1000, description="Linear warm-up steps")
    weight_decay: float = Field(default=0.01, description="AdamW weight decay")
    blind: bool = Field(default=False, description="Train on rolled spectra")
    workers: int = Field(default=4, description="Loader workers")
    seed: int = Field(default=20261101, description="Seed")
    device: str = Field(default="gpu", description="Lightning accelerator")
    precision: str = Field(default="bf16-mixed", description="Lightning precision")
    threads: int = Field(default=4, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def rolled(batch: dict) -> dict:
    return batch | {name: batch[name].roll(1, dims=0) for name in SPECTRUM_KEYS}


def reads(scores: torch.Tensor, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    listed = batch["listed"]
    above = ((scores > scores[:, :1]) & listed).sum(dim=1)
    level = ((scores == scores[:, :1]) & listed).sum(dim=1) - 1
    return 1 / (1 + above + level / 2), 1 / listed.sum(dim=1)


class FlareModule(L.LightningModule):
    def __init__(self, cli: TrainCLI, total: int):
        super().__init__()
        self.cli = cli
        self.total = total
        self.model = FlareScorer()
        self.held = []
        self.mark = None

    def loss(self, batch: dict) -> torch.Tensor:
        scores = self.model(batch)
        target = torch.zeros(len(scores), dtype=torch.long, device=scores.device)
        losses = F.cross_entropy(scores, target, reduction="none")
        return (losses * batch["weights"]).sum() / batch["weights"].sum()

    def training_step(self, batch: dict, index: int) -> torch.Tensor:
        loss = self.loss(rolled(batch) if self.cli.blind else batch)
        self.log("train/loss", loss, batch_size=len(batch["listed"]))
        return loss

    def on_train_batch_end(self, outputs, batch, index: int) -> None:
        step = self.trainer.global_step
        if self.mark is None:
            self.mark = (step, time.time())
        elif step - self.mark[0] >= SPEED_INTERVAL:
            speed = (step - self.mark[0]) / (time.time() - self.mark[1])
            with (self.cli.output / "speed.txt").open("a") as stream:
                stream.write(f"{step} {speed:.2f}\n")
            self.mark = (step, time.time())

    def validation_step(self, batch: dict, index: int) -> None:
        reciprocal, chance = reads(self.model(batch), batch)
        blind, _ = reads(self.model(rolled(batch)), batch)
        self.held.append(
            torch.stack(
                [reciprocal, blind, chance, batch["natural"].float()], dim=1
            ).cpu()
        )

    def on_validation_epoch_end(self) -> None:
        values = torch.cat(self.held).double()
        self.held.clear()
        self.mark = None
        natural = values[:, 3] > 0
        found = {
            "step": self.trainer.global_step,
            "molecules": len(values),
            "coconut molecules": int(natural.sum()),
            "reciprocal rank": values[:, 0].mean().item(),
            "truth first": (values[:, 0] == 1).double().mean().item(),
            "coconut reciprocal rank": values[natural, 0].mean().item(),
            "coconut truth first": (values[natural, 0] == 1).double().mean().item(),
            "blind reciprocal rank": values[:, 1].mean().item(),
            "blind truth first": (values[:, 1] == 1).double().mean().item(),
            "coconut blind truth first": (values[natural, 1] == 1)
            .double()
            .mean()
            .item(),
            "chance truth first": values[:, 2].mean().item(),
        }
        self.log_dict(
            {f"val/{name}": value for name, value in found.items() if name != "step"}
        )
        with (self.cli.output / "epochs.jsonl").open("a") as stream:
            stream.write(json.dumps(found) + "\n")
        print(json.dumps(found), flush=True)

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ) -> None:
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRADIENT_CLIP)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["flare"] = self.model.state_dict()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cli.learning_rate,
            weight_decay=self.cli.weight_decay,
            fused=self.cli.device == "gpu",
        )
        warmup, total = self.cli.warmup, self.total

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def batches(molecules: np.ndarray, size: int, generator) -> np.ndarray:
    drawn = generator.permutation(molecules)
    return drawn[: len(drawn) // size * size].reshape(-1, size)


def loader(dataset: ListBatches, cli: TrainCLI) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=cli.workers,
        persistent_workers=cli.workers > 0,
        prefetch_factor=8 if cli.workers else None,
        pin_memory=cli.device == "gpu",
    )


def run(cli: TrainCLI) -> None:
    torch.set_num_threads(cli.threads)
    torch.set_float32_matmul_precision("high")
    L.seed_everything(cli.seed, workers=True)
    training, held = split(cli.cache)
    generator = np.random.default_rng(cli.seed)
    passes = [batches(training, cli.batch_size, generator) for _ in range(cli.epochs)]
    per_epoch = len(passes[0])
    plan = np.concatenate(passes)
    total = len(plan) if cli.steps is None else min(cli.steps, len(plan))
    held_plan = np.sort(held)[: len(held) // cli.batch_size * cli.batch_size]
    cli.output.mkdir(parents=True, exist_ok=False)
    stats = {
        "training_molecules": len(training),
        "held_molecules": len(held_plan),
        "steps_per_epoch": per_epoch,
        "steps": total,
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}), flush=True)
    module = FlareModule(cli, total)
    checkpoints = ModelCheckpoint(
        dirpath=cli.output / "checkpoints",
        filename="step-{step}",
        every_n_train_steps=per_epoch,
        save_top_k=-1,
        save_last=True,
        save_weights_only=True,
        auto_insert_metric_name=False,
    )
    trainer = L.Trainer(
        accelerator=cli.device,
        devices=1,
        precision=cli.precision,
        max_steps=total,
        max_epochs=1,
        val_check_interval=min(per_epoch, total),
        check_val_every_n_epoch=None,
        logger=CSVLogger(cli.output, name="metrics", version=""),
        callbacks=[checkpoints, LearningRateMonitor("step")],
        log_every_n_steps=100,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(
        module,
        loader(ListBatches(cli.cache, plan[:total], cli.seed), cli),
        loader(
            ListBatches(cli.cache, held_plan.reshape(-1, cli.batch_size), cli.seed + 1),
            cli,
        ),
    )
    trainer.save_checkpoint(
        cli.output / "checkpoints" / "final.ckpt", weights_only=True
    )


if __name__ == "__main__":
    CliApp.run(TrainCLI)
