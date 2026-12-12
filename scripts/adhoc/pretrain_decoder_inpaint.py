import hashlib
import itertools
import json
import math
import statistics
import time
from datetime import UTC, datetime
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
from enveda_casmi.data.dataset import StructureDataset, load_bond_marginals
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modular.joint import strip_removed_config
from enveda_casmi.training.pretraining import DECODER_PREFIXES, DecoderPretraining
from enveda_casmi.training.runs import keep_metrics, resumed_step, run_trainer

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
        "Adapt a fold joint's graph decoder to 128 condition bits and encoder-like bit noise: "
        "one pass over a natural-product cache at a constant rate after warmup. Starts from the fold's "
        "joint decoder, or from --decoder"
    )
    fold: int = Field(
        default=0,
        ge=0,
        le=4,
        description="Hold-out fold whose joint starts the pass",
    )
    output: Path | None = Field(
        default=None,
        description="Run output directory",
    )
    run_id: str | None = Field(
        default=None,
        description="Run name under output_root when --output is omitted",
    )
    joint: Path | None = Field(
        default=None,
        description="Joint folder whose config and decoder weights start the run (defaults to joint-definitive-fold{fold}/dataset)",
    )
    cache: Path = Field(
        description="Compact structure cache of the natural-product pass"
    )
    sample_rows: Path | None = Field(
        default=None,
        description="Optional filtered sample_rows.npy excluding all folds",
    )
    inpaint: bool = Field(
        default=False,
        description="Enable Murcko-scaffold inpainting and bond refinement",
    )
    data_root: Path = Field(
        default=Path("data"),
        description="Repository data root",
    )
    decoder: Path | None = Field(
        default=None, description="decoder.pt loaded over the joint's decoder"
    )
    seed: int | None = Field(
        default=None,
        description="Random seed (defaults to config.seed + fold)",
    )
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
        if TOP_BITS != 128:
            raise ValueError(f"expected TOP_BITS=128, got {TOP_BITS}")
        joint_dir = self.joint or Path(
            f"outputs/kaggle/joint-definitive-fold{self.fold}/dataset"
        )
        raw = strip_removed_config(yaml.safe_load((joint_dir / CONFIG).read_text()))
        cfg_fold = raw.get("validation", {}).get("fold")
        if cfg_fold not in (None, self.fold):
            raise ValueError(f"{joint_dir} config fold {cfg_fold} != {self.fold}")
        raw["paths"]["data_root"] = str(self.data_root)
        raw["trainer"]["num_workers"] = self.workers
        raw["pretraining"] |= {
            "epochs": 1,
            "learning_rate": self.learning_rate,
            "warmup_steps": self.warmup_steps,
            "pass_decay": 1.0,
        }
        config = ExperimentConfig.model_validate(raw)
        if self.output is not None:
            run_dir = self.output
        elif self.run_id is not None:
            run_dir = config.paths.output_root / self.run_id
        else:
            raise ValueError("either --output or --run-id must be set")
        last = run_dir / "checkpoints" / "last.ckpt"
        if self.resume:
            keep_metrics(run_dir)
        else:
            run_dir.mkdir(parents=True, exist_ok=False)
            (run_dir / "config.yaml").write_text(
                yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
            )
            (run_dir / "options.json").write_text(self.model_dump_json(indent=1) + "\n")
        seed = (config.seed + self.fold) if self.seed is None else self.seed
        if self.resume:
            seed += resumed_step(last) + 1
        L.seed_everything(seed, workers=True)
        module = DecoderPretraining(config.model_dump(mode="json"))
        marginals_manifest = config.pretraining_dir / "manifest.json"
        marginals = (
            load_bond_marginals(config.pretraining_dir)
            if marginals_manifest.exists()
            else None
        )
        loaded = load_exact(module, joint_state(joint_dir / CHECKPOINT), KEPT_PREFIXES)
        if marginals is not None and not torch.allclose(
            marginals, module.model.diffusion.marginals, atol=1e-6
        ):
            raise ValueError("the joint's bond marginals differ from the pool's")
        if (
            not torch.isfinite(module.model.diffusion.marginals).all()
            or float(module.model.diffusion.marginals.sum()) <= 0
        ):
            raise ValueError("invalid diffusion bond marginals")
        print(
            f"code {enveda_casmi.__file__} top bits {TOP_BITS}: "
            f"{loaded} decoder and diffusion tensors loaded from {joint_dir}",
            flush=True,
        )
        if self.decoder is not None:
            state = torch.load(self.decoder, map_location="cpu", weights_only=True)
            print(f"{load_exact(module, state, DECODER_PREFIXES)} from {self.decoder}")
        limits = {}
        module.dataset = StructureDataset(
            self.cache,
            config.fingerprint.bits,
            inpaint=self.inpaint,
            sample_rows=self.sample_rows,
        )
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
            1,
            callbacks,
            **limits,
        )
        trainer.fit(module, ckpt_path=last if self.resume else None)
        if self.smoke_steps is None:
            weights_path = run_dir / WEIGHTS
            torch.save(module.decoder_state(), weights_path)
            sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()
            manifest = {
                "fold": self.fold,
                "joint": str(joint_dir),
                "cache": str(self.cache),
                "sample_rows": None
                if self.sample_rows is None
                else str(self.sample_rows),
                "inpaint": self.inpaint,
                "seed": seed,
                "top_bits": TOP_BITS,
                "sample_row_count": len(module.dataset),
                "decoder_sha256": sha256,
                "finished": datetime.now(UTC).isoformat(),
            }
            (run_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
            print(f"saved {weights_path} sha256={sha256}", flush=True)


if __name__ == "__main__":
    CliApp.run(PretrainDecoderInpaint)
