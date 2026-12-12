import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pytorch_lightning as L
import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import ModelCheckpoint

import enveda_casmi
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.crossencoder.queries import CHECKPOINT, CONFIG
from enveda_casmi.data.dataset import PredictedStructureDataset, load_bond_marginals
from enveda_casmi.modeling.bits import TOP_BITS
from enveda_casmi.modular.joint import strip_removed_config
from enveda_casmi.provenance import git_revision
from enveda_casmi.training.pretraining import DECODER_PREFIXES, DecoderPretraining
from enveda_casmi.training.runs import (
    configure_process,
    keep_metrics,
    resumed_step,
    run_trainer,
)
from scripts.adhoc.pretrain_decoder_inpaint import (
    KEPT_PREFIXES,
    WEIGHTS,
    Smoke,
    joint_state,
    load_exact,
)

CHECKPOINT_STEPS = 5_000


class TrainDigressFpMax(CLISettings):
    model_config = describe(
        "Fine-tune the 128-bit flat DiGress graph decoder FP-only on FP-Max v4 OOF predictions for "
        "one hold-out fold, starting from that fold's pretrained joint decoder weights"
    )
    fold: int = Field(default=0, ge=0, le=4, description="Hold-out fold to exclude")
    output: Path = Field(description="Run output directory")
    joint: Path | None = Field(
        default=None,
        description="Joint folder starting the run (defaults to joint-definitive-fold{fold}/dataset)",
    )
    decoder: Path | None = Field(
        default=None,
        description="Optional decoder.pt override loaded on top of joint decoder weights",
    )
    fpmax_oof_root: Path = Field(
        default=Path("outputs/experiments/fp-max"),
        description="FP-Max root containing fold{0..4}/oof-full/oof_full.npz",
    )
    roles_dir: Path | None = Field(
        default=None,
        description="Folder of roles-v2 parquets (defaults to config.roles_dir under data_root)",
    )
    team_dir: Path = Field(
        default=Path("outputs/experiments/team-merge"),
        description="Folder of bench-main and bench-ead-confirm",
    )
    benchmark_keys: Path = Field(
        default=Path("outputs/experiments/decoder-inpaint/reference/excluded.json"),
        description="133-molecule gate exclusion keys",
    )
    data_root: Path = Field(default=Path("data"), description="Repository data root")
    static_mix: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional logit blend weight on static_logits vs oof_refiner_logits",
    )
    inpaint: bool = Field(
        default=False,
        description="Enable Murcko-scaffold inpainting and bond refinement during training",
    )
    steps: int = Field(default=20_000, gt=0, description="Cooldown training steps")
    learning_rate: float = Field(default=2e-4, gt=0, description="Peak learning rate")
    workers: int = Field(default=8, le=16, description="DataLoader workers")
    hash_workers: int = Field(
        default=16, le=64, description="Worker processes for dual-key/graph exclusions"
    )
    seed: int | None = Field(
        default=None, description="Random seed (defaults to config.seed + fold)"
    )
    smoke_steps: int | None = Field(
        default=None, description="Stop early and write smoke.json"
    )
    resume: bool = Field(default=False, description="Resume from checkpoints/last.ckpt")

    def cli_cmd(self) -> None:
        if TOP_BITS != 128:
            raise ValueError(f"expected TOP_BITS=128, got {TOP_BITS}")
        configure_process(2)
        joint_dir = self.joint or Path(
            f"outputs/kaggle/joint-definitive-fold{self.fold}/dataset"
        )
        raw = strip_removed_config(yaml.safe_load((joint_dir / CONFIG).read_text()))
        cfg_fold = raw.get("validation", {}).get("fold")
        if cfg_fold not in (None, self.fold):
            raise ValueError(f"{joint_dir} config fold {cfg_fold} != {self.fold}")
        raw["paths"]["data_root"] = str(self.data_root)
        raw["paths"]["output_root"] = str(self.output.parent)
        raw["trainer"]["num_workers"] = self.workers
        raw["pretraining"] |= {
            "epochs": 1,
            "learning_rate": self.learning_rate,
            "warmup_steps": 256,
            "pass_decay": 1.0,
        }
        config = ExperimentConfig.model_validate(raw)
        run_dir = self.output
        last = run_dir / "checkpoints" / "last.ckpt"
        if self.resume:
            keep_metrics(run_dir)
        else:
            run_dir.mkdir(parents=True, exist_ok=False)
            (run_dir / "config.yaml").write_text(
                yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
            )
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
            raise ValueError("joint bond marginals differ from pretraining_dir")
        if (
            not torch.isfinite(module.model.diffusion.marginals).all()
            or float(module.model.diffusion.marginals.sum()) <= 0
        ):
            raise ValueError("invalid diffusion bond marginals")
        if self.decoder is not None:
            override = torch.load(self.decoder, map_location="cpu", weights_only=True)
            load_exact(module, override, DECODER_PREFIXES)
        roles_dir = self.roles_dir or config.roles_dir
        module.dataset = PredictedStructureDataset(
            config.structures_dir,
            self.fpmax_oof_root,
            self.fold,
            roles_dir,
            self.team_dir,
            self.benchmark_keys,
            config.fingerprint.bits,
            static_mix=self.static_mix,
            inpaint=self.inpaint,
            workers=self.hash_workers,
        )
        module.cooldown = (self.steps, self.learning_rate)
        manifest = {
            "settings": self.model_dump(mode="json"),
            "joint": str(joint_dir),
            "decoder_override": None if self.decoder is None else str(self.decoder),
            "seed": seed,
            "top_bits": TOP_BITS,
            "loaded_tensors": loaded,
            "dataset_stats": module.dataset.stats,
            "git_revision": git_revision(),
            "started": datetime.now(UTC).isoformat(),
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(
            f"code {enveda_casmi.__file__} top_bits={TOP_BITS} fold={self.fold} "
            f"dataset={module.dataset.stats}",
            flush=True,
        )
        callbacks = [
            ModelCheckpoint(
                dirpath=last.parent,
                filename="last",
                every_n_train_steps=CHECKPOINT_STEPS,
                save_top_k=1,
                enable_version_counter=False,
            )
        ]
        max_steps = self.steps
        ckpt_enable = True
        if self.smoke_steps is not None:
            callbacks = [Smoke(run_dir / "smoke.json")]
            max_steps = self.smoke_steps
            ckpt_enable = False
        trainer = run_trainer(
            run_dir,
            config.trainer.precision,
            -1,
            callbacks,
            max_steps=max_steps,
            enable_checkpointing=ckpt_enable,
            num_sanity_val_steps=0,
        )
        started = time.perf_counter()
        trainer.fit(module, ckpt_path=last if self.resume else None)
        seconds = time.perf_counter() - started
        if self.smoke_steps is None:
            out_path = run_dir / WEIGHTS
            torch.save(module.decoder_state(), out_path)
            sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
            manifest |= {
                "decoder_sha256": sha256,
                "steps_completed": trainer.global_step,
                "seconds": round(seconds, 1),
                "finished": datetime.now(UTC).isoformat(),
            }
            (run_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
            print(f"saved {out_path} sha256={sha256}", flush=True)


if __name__ == "__main__":
    CliApp.run(TrainDigressFpMax)
