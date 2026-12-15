import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytorch_lightning as L
import torch
import yaml
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger
from torch import nn

from enveda_casmi.provenance import git_revision

LOG_STEPS = 10
TEMPORARY = Path.home() / ".cache/enveda-tmp"
INDUCTOR_CACHE = Path.home() / ".cache/torchinductor"
COOLDOWN_SEED = 1000
LOADER_THREADS = 1
PROGRESS_STEPS = 10
GRADIENT_CLIP = 1.0
RECOMPILE_LIMIT = 32
WARMUP_START = 0.01
COOLDOWN_WARMUP = 256


def configure_process(threads: int) -> None:
    os.environ.setdefault("TMPDIR", str(TEMPORARY))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(INDUCTOR_CACHE))
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = None
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")


def cooldown_start(module: L.LightningModule, path: Path) -> tuple[dict, int]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    module.on_load_checkpoint(saved)
    module.load_state_dict(saved["state_dict"])
    return saved["optimizer_states"][0], int(saved["global_step"])


def resumed_optimizer(optimizer: torch.optim.Optimizer, state: dict) -> None:
    configured = [
        (group["lr"], group["weight_decay"]) for group in optimizer.param_groups
    ]
    optimizer.load_state_dict(state)
    for group, (rate, decay) in zip(optimizer.param_groups, configured, strict=True):
        group["lr"] = group["initial_lr"] = rate
        group["weight_decay"] = decay


def cooldown_steps(per_epoch: int, fraction: float) -> int:
    return max(1, round(per_epoch * fraction))


def constant_schedule(
    optimizer: torch.optim.Optimizer, warmup: int
) -> torch.optim.lr_scheduler.LRScheduler:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup)
    )


def linear_decay(
    optimizer: torch.optim.Optimizer, steps: int
) -> torch.optim.lr_scheduler.LRScheduler:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0.0, 1 - step / steps)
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


def linear_cooldown(
    optimizer: torch.optim.Optimizer, steps: int
) -> torch.optim.lr_scheduler.LRScheduler:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / COOLDOWN_WARMUP) * max(0.0, 1 - step / steps)
        ),
    )


def step_schedule(
    optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler
) -> dict:
    return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
    }


def configure_compiler() -> None:
    torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
    torch._dynamo.config.specialize_float = True
    torch.fx.experimental._config.use_duck_shape = False
    torch._inductor.config.shape_padding = False
    torch._inductor.config.triton.coalesce_tiling_analysis = False
    torch._inductor.config.triton.mix_order_reduction = False


def compile_denoiser(model: nn.Module) -> None:
    configure_compiler()
    denoiser = model.denoiser
    denoiser.forward = torch.compile(denoiser.forward, dynamic=True)
    if hasattr(model, "diffusion"):
        model.diffusion._step_previous_tensors = torch.compile(
            model.diffusion._step_previous_tensors, dynamic=True
        )


class ClippedModule(L.LightningModule):
    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ) -> None:
        if gradient_clip_val is None:
            return
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        torch.nn.utils.clip_grad_norm_(parameters, gradient_clip_val)


def save_pass(trainer: L.Trainer, state: dict, name: str) -> None:
    directory = Path(trainer.default_root_dir)
    trainer.save_checkpoint(directory / "checkpoints" / "last.ckpt")
    trainer.save_checkpoint(
        directory / "checkpoints" / f"pass-{trainer.current_epoch + 1}.ckpt"
    )
    torch.save(state, directory / f"{name}-pass-{trainer.current_epoch + 1}.pt")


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


def resumed_step(checkpoint: Path) -> int:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    return int(state["global_step"])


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
