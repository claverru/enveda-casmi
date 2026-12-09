import itertools
import json
import math
import statistics
import time
from pathlib import Path

import psutil
import pytorch_lightning as L
import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import Callback, ModelCheckpoint

import enveda_casmi
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.crossencoder.queries import CHECKPOINT, CONFIG
from enveda_casmi.data.dataset import PredictedStructureDataset, StructureDataset
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modular.joint import strip_removed_config
from enveda_casmi.training.pretraining import DECODER_PREFIXES, DecoderPretraining
from enveda_casmi.training.runs import keep_metrics, resumed_step, run_trainer
from scripts.adhoc.build_np_decoder_cache import excluded_keys

WEIGHTS = "decoder.pt"
CHECKPOINT_STEPS = 20_000
CHECKED_STEPS = 50
MEMORY_STEPS = 250
RESIDENT = ("Pss_Anon", "Pss_File", "Pss_Shmem")
JOINT_PREFIX = "joint.model."
KEPT_PREFIXES = (*DECODER_PREFIXES, "diffusion.")


def joint_state(path: Path) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    return {
        name.removeprefix(JOINT_PREFIX): value
        for name, value in saved.items()
        if name.removeprefix(JOINT_PREFIX).startswith(KEPT_PREFIXES)
        and name.startswith(JOINT_PREFIX)
    }


def load_exact(module: DecoderPretraining, state: dict, prefixes: tuple) -> int:
    own = {
        name: value
        for name, value in module.model.state_dict().items()
        if name.startswith(prefixes)
    }
    if set(own) != set(state):
        raise ValueError(
            f"keys differ: {sorted(set(own) ^ set(state))[:5]} of {len(own)}"
        )
    for name, value in own.items():
        if value.shape != state[name].shape:
            raise ValueError(
                f"{name}: {tuple(value.shape)} != {tuple(state[name].shape)}"
            )
    module.model.load_state_dict(state, strict=False)
    return len(own)


def resident(pid: int) -> dict[str, int]:
    try:
        lines = Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()
    except OSError:
        return dict.fromkeys(RESIDENT, 0)
    found = {line.split(":")[0]: int(line.split()[1]) for line in lines[1:]}
    return {kind: found[kind] for kind in RESIDENT}


class Smoke(Callback):
    def __init__(self, path: Path):
        self.path = path
        self.times: list[float] = []
        self.losses: list[float] = []
        self.gradients: dict[str, dict] = {}
        self.memory = dict.fromkeys(RESIDENT, 0)
        self.unused: set[str] = set()
        self.process = psutil.Process()

    def decoder(self, module) -> list[tuple[str, torch.nn.Parameter]]:
        return [
            (name, parameter)
            for name, parameter in module.model.named_parameters()
            if name.startswith(DECODER_PREFIXES)
        ]

    def on_fit_start(self, trainer, module) -> None:
        self.initial = {n: p.detach().clone() for n, p in self.decoder(module)}
        torch.cuda.reset_peak_memory_stats()

    def on_after_backward(self, trainer, module) -> None:
        if trainer.global_step >= CHECKED_STEPS:
            return
        for name, parameter in self.decoder(module):
            prefix = next(p for p in DECODER_PREFIXES if name.startswith(p))
            entry = self.gradients.setdefault(
                prefix, {"missing": 0, "nonfinite": 0, "largest": 0.0}
            )
            if parameter.grad is None:
                entry["missing"] += 1
                self.unused.add(name)
                continue
            entry["nonfinite"] += int(not torch.isfinite(parameter.grad).all())
            entry["largest"] = max(entry["largest"], float(parameter.grad.norm()))

    def on_train_batch_end(self, trainer, module, outputs, batch, index) -> None:
        self.times.append(time.perf_counter())
        self.losses.append(float(outputs["loss"]))
        if index % MEMORY_STEPS == 0:
            family = [self.process, *self.process.children(recursive=True)]
            used = [resident(member.pid) for member in family]
            total = {kind: sum(one[kind] for one in used) for kind in used[0]}
            if sum(total.values()) > sum(self.memory.values()):
                self.memory = total

    def on_fit_end(self, trainer, module) -> None:
        moved = {}
        for name, parameter in self.decoder(module):
            prefix = next(p for p in DECODER_PREFIXES if name.startswith(p))
            initial = self.initial[name].to(parameter.device)
            change = float((parameter.detach() - initial).norm())
            moved[prefix] = moved.get(prefix, 0.0) + change
        late = self.times[len(self.times) * 2 // 3 :]
        report = {
            "code": enveda_casmi.__file__,
            "top_bits": TOP_BITS,
            "steps": len(self.losses),
            "nonfinite_losses": sum(not math.isfinite(loss) for loss in self.losses),
            "first_loss": self.losses[0],
            "last_losses_mean": sum(self.losses[-20:]) / len(self.losses[-20:]),
            "gradients_first_steps": self.gradients,
            "without_gradient": sorted(self.unused),
            "weight_change": moved,
            "steps_per_second_last_third": (len(late) - 1) / (late[-1] - late[0]),
            "steps_per_second_median_step": 1
            / statistics.median(
                later - earlier for earlier, later in itertools.pairwise(late)
            ),
            "steps_per_second_by_100": [
                round(99 / (self.times[start + 99] - self.times[start]), 2)
                for start in range(0, len(self.times) - 99, 100)
            ],
            "steps_per_pass": trainer.num_training_batches,
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "peak_resident_with_workers_gib": {
                kind: round(value / 2**20, 2) for kind, value in self.memory.items()
            },
        }
        report["pass_hours"] = (
            report["steps_per_pass"] / report["steps_per_second_last_third"] / 3600
        )
        self.path.write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1), flush=True)


class PretrainDecoderInpaint(CLISettings):
    model_config = describe(
        "Adapt the fold-0 joint's graph decoder to 128 condition bits, encoder-like bit noise and scaffold "
        "inpainting. Without --predicted: one pass over a natural-product cache at a constant rate after "
        "warmup. With --predicted: a linear cooldown on the bank-masked out-of-fold fingerprints of the "
        "given ranker hold-outs. Starts from the joint's decoder, or from --decoder"
    )
    run_id: str = Field(description="Run name under the output root")
    joint: Path = Field(
        default=Path("outputs/kaggle/joint-definitive-fold0/dataset"),
        description="Joint folder whose config and decoder weights start the run",
    )
    cache: Path | None = Field(
        default=None, description="Compact structure cache of the natural-product pass"
    )
    decoder: Path | None = Field(
        default=None, description="decoder.pt loaded over the joint's decoder"
    )
    predicted: list[Path] = Field(
        default=[], description="Ranker hold-out folders with out-of-fold fingerprints"
    )
    cooldown_steps: int = Field(default=20_000, gt=0, description="Cooldown steps")
    learning_rate: float = Field(default=2e-4, gt=0, description="Learning rate")
    warmup_steps: int = Field(
        default=2_000, gt=0, description="Warmup steps of the pass"
    )
    workers: int = Field(default=8, le=8, description="DataLoader workers")
    smoke_steps: int | None = Field(
        default=None,
        description="Stop after this many steps and write smoke.json: losses, gradients, "
        "weight change, steps per second, memory",
    )
    resume: bool = Field(default=False, description="Continue from the last checkpoint")

    def cli_cmd(self) -> None:
        if (self.cache is None) == (not self.predicted):
            raise ValueError(
                "give --cache for the pass or --predicted for the cooldown"
            )
        raw = strip_removed_config(yaml.safe_load((self.joint / CONFIG).read_text()))
        raw["trainer"]["num_workers"] = self.workers
        raw["pretraining"] |= {
            "epochs": 1,
            "learning_rate": self.learning_rate,
            "warmup_steps": self.warmup_steps,
            "pass_decay": 1.0,
        }
        config = ExperimentConfig.model_validate(raw)
        run_dir = config.paths.output_root / self.run_id
        last = run_dir / "checkpoints" / "last.ckpt"
        if self.resume:
            keep_metrics(run_dir)
        else:
            run_dir.mkdir(parents=True, exist_ok=False)
            (run_dir / "config.yaml").write_text(
                yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
            )
            (run_dir / "options.json").write_text(self.model_dump_json(indent=1) + "\n")
        seed = config.seed + bool(self.predicted)
        if self.resume:
            seed += resumed_step(last) + 1
        L.seed_everything(seed, workers=True)
        module = DecoderPretraining(config.model_dump(mode="json"))
        marginals = module.model.diffusion.marginals.clone()
        loaded = load_exact(module, joint_state(self.joint / CHECKPOINT), KEPT_PREFIXES)
        if not torch.allclose(marginals, module.model.diffusion.marginals, atol=1e-6):
            raise ValueError("the joint's bond marginals differ from the pool's")
        print(
            f"code {enveda_casmi.__file__} top bits {TOP_BITS}: "
            f"{loaded} decoder and diffusion tensors loaded from {self.joint}",
            flush=True,
        )
        if self.decoder is not None:
            state = torch.load(self.decoder, map_location="cpu", weights_only=True)
            print(f"{load_exact(module, state, DECODER_PREFIXES)} from {self.decoder}")
        limits = {}
        if self.predicted:
            module.dataset = PredictedStructureDataset(
                config.structures_dir,
                self.predicted,
                excluded_keys(),
                config.fingerprint.bits,
            )
            module.cooldown = (self.cooldown_steps, self.learning_rate)
            limits["max_steps"] = self.cooldown_steps
        else:
            module.dataset = StructureDataset(self.cache, config.fingerprint.bits)
        print(f"{len(module.dataset)} sample rows", flush=True)
        callbacks = [
            ModelCheckpoint(
                dirpath=last.parent,
                filename="last",
                every_n_train_steps=CHECKPOINT_STEPS,
                enable_version_counter=False,
            )
        ]
        if self.smoke_steps is not None:
            callbacks = [Smoke(run_dir / "smoke.json")]
            limits["max_steps"] = self.smoke_steps
            limits["enable_checkpointing"] = False
        trainer = run_trainer(
            run_dir,
            config.trainer.precision,
            -1 if self.predicted else 1,
            callbacks,
            **limits,
        )
        trainer.fit(module, ckpt_path=last if self.resume else None)
        if self.smoke_steps is None:
            torch.save(module.decoder_state(), run_dir / WEIGHTS)


if __name__ == "__main__":
    CliApp.run(PretrainDecoderInpaint)
