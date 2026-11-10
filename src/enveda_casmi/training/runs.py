import json
from datetime import UTC, datetime
from pathlib import Path

import pytorch_lightning as L
import torch
import yaml
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger

from enveda_casmi.provenance import git_revision

LOG_STEPS = 10
PROGRESS_STEPS = 10
GRADIENT_CLIP = 1.0
RECOMPILE_LIMIT = 32
WARMUP_START = 0.01


def cosine_schedule(
    optimizer: torch.optim.Optimizer, steps: int, warmup_fraction: float
) -> torch.optim.lr_scheduler.LRScheduler:
    warmup = max(int(steps * warmup_fraction), 1)
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [
            torch.optim.lr_scheduler.LinearLR(
                optimizer, WARMUP_START, total_iters=warmup
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(steps - warmup, 1)
            ),
        ],
        milestones=[warmup],
    )


def warmed_pass_decay(
    optimizer: torch.optim.Optimizer, warmup: int, steps_per_pass: int, decay: float
) -> torch.optim.lr_scheduler.LRScheduler:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, WARMUP_START + (1 - WARMUP_START) * step / warmup)
            * decay ** (step / steps_per_pass)
        ),
    )


def scheduled(
    optimizer: torch.optim.Optimizer, trainer: L.Trainer, warmup_fraction: float
) -> dict:
    scheduler = cosine_schedule(
        optimizer, int(trainer.estimated_stepping_batches), warmup_fraction
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
    }


def clip_gradients(optimizer: torch.optim.Optimizer, value: float) -> None:
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    torch.nn.utils.clip_grad_norm_(parameters, value)


def write_run(
    run_dir: Path, config_file: Path, overrides: dict, resolved: dict
) -> None:
    (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "config_file": str(config_file.expanduser().resolve()),
                "overrides": overrides,
                "git_revision": git_revision(),
                "started": datetime.now(UTC).isoformat(),
            },
            indent=2,
        )
        + "\n"
    )


def keep_metrics(run_dir: Path) -> None:
    metrics = run_dir / "metrics" / "metrics.csv"
    if metrics.exists():
        parts = len(list(metrics.parent.glob("metrics-part-*.csv")))
        metrics.rename(metrics.with_name(f"metrics-part-{parts + 1}.csv"))


def run_trainer(
    run_dir: Path,
    precision: str,
    epochs: int,
    callbacks: list[Callback],
    **settings,
) -> L.Trainer:
    return L.Trainer(
        default_root_dir=run_dir,
        max_epochs=epochs,
        precision=precision,
        log_every_n_steps=LOG_STEPS,
        gradient_clip_val=GRADIENT_CLIP,
        logger=CSVLogger(run_dir, name="metrics", version=""),
        callbacks=[
            *callbacks,
            LearningRateMonitor(logging_interval="step"),
            TQDMProgressBar(refresh_rate=PROGRESS_STEPS),
        ],
        **settings,
    )
