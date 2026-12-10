import json
from pathlib import Path

import numpy as np
import pytorch_lightning as L
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.specflux.chemistry import ChannelCVocab
from enveda_casmi.specflux.data import (
    BucketedBundleSampler,
    Stage1BundleDataset,
    Stage2ListDataset,
    collate_stage1,
    collate_stage2,
    load_channel_c_vocab,
    load_fold_training_bundles,
    load_stage2_lists,
    mine_channel_c_vocab,
    mine_stage2_hard_isomers,
    save_channel_c_vocab,
    save_stage2_lists,
)
from enveda_casmi.specflux.inference import SpecFluxPredictor
from enveda_casmi.specflux.model import EnergyDepthClassifier, SpecFluxConfig
from enveda_casmi.specflux.scoring import fit_energy_depth_classifier
from enveda_casmi.specflux.trainer import (
    SpecFluxLightningModule,
    SpecFluxTrainSettings,
)
from enveda_casmi.training.runs import configure_process, run_trainer


def _load_energy_clf(path: Path) -> EnergyDepthClassifier:
    clf = EnergyDepthClassifier()
    if path.exists():
        clf.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return clf


def _default_precision() -> str:
    if not torch.cuda.is_available():
        return "32-true"
    major, _ = torch.cuda.get_device_capability(0)
    return "bf16-mixed" if major >= 8 else "16-mixed"


class Prepare(BaseModel):
    model_config = describe(
        "Mine fold-k Channel C subformula vocabulary, fit query-only energy-depth classifier, and verify zero-leak fold bundles"
    )

    fold: int = Field(default=0, ge=0, le=4, description="Validation fold")
    data_root: Path = Field(default=Path("data"), description="Data root")
    output_dir: Path = Field(
        default=Path("outputs/experiments/specflux-v2/prep-fold0"),
        description="Output directory for Channel C vocab and energy classifier",
    )
    max_vocab_spectra: int = Field(
        default=12_000, gt=0, description="Spectra to mine Channel C vocab"
    )
    seed: int = Field(default=42, description="Random seed")

    def cli_cmd(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        vocab_c = mine_channel_c_vocab(
            self.fold,
            self.data_root,
            max_spectra=self.max_vocab_spectra,
            seed=self.seed,
        )
        save_channel_c_vocab(vocab_c, self.output_dir / "vocab_c.npz")

        store = load_fold_training_bundles(self.fold, self.data_root)
        clf = fit_energy_depth_classifier(store, seed=self.seed)
        torch.save(clf.state_dict(), self.output_dir / "energy_clf.pt")

        e180_share = float(
            store.weights[
                [b["ingest_lib"] == "enveda-180" for b in store.bundles]
            ].sum()
        )
        manifest = {
            "fold": self.fold,
            "num_bundles": len(store.bundles),
            "num_banned_keys": len(store.banned_keys),
            "e180_weight_share": round(e180_share, 6),
            "vocab_c_frags": vocab_c.num_frags,
            "vocab_c_nls": vocab_c.num_nls,
        }
        (self.output_dir / "prep_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        print(json.dumps(manifest, indent=2))


class TrainStage1(BaseModel):
    model_config = describe("Train SpecFlux v2 Stage 1 on fold-k multi-CE bundles")

    fold: int = Field(default=0, ge=0, le=4, description="Validation fold")
    run_id: str = Field(
        default="specflux-v2-f0-s1", description="Run name under output_root"
    )
    data_root: Path = Field(default=Path("data"), description="Data root")
    output_root: Path = Field(
        default=Path("outputs/training"), description="Training output root"
    )
    prep_dir: Path = Field(
        default=Path("outputs/experiments/specflux-v2/prep-fold0"),
        description="Prep dir from prepare subcommand",
    )
    graph_weights: Path = Field(
        default=Path(
            "outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt"
        ),
        description="Pretrained GraphEncoder checkpoint",
    )
    epochs: int = Field(default=4, gt=0, description="Training epochs")
    batch_size: int = Field(default=96, gt=0, description="Bundles per batch")
    epoch_bundles: int = Field(
        default=250_000, gt=0, description="Bundles sampled per epoch"
    )
    workers: int = Field(default=8, ge=0, description="DataLoader worker processes")
    grad_checkpointing: bool = Field(
        default=True, description="Enable activation checkpointing"
    )
    seed: int = Field(default=42, description="Random seed")

    def cli_cmd(self) -> None:
        configure_process(4)
        L.seed_everything(self.seed, workers=True)
        run_dir = self.output_root / self.run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        vocab_c = load_channel_c_vocab(self.prep_dir / "vocab_c.npz")
        energy_clf = _load_energy_clf(self.prep_dir / "energy_clf.pt")
        store = load_fold_training_bundles(self.fold, self.data_root)
        dataset = Stage1BundleDataset(
            store, vocab_c=vocab_c, dropout_rate=0.15, seed=self.seed
        )
        sampler = BucketedBundleSampler(
            store,
            batch_size=self.batch_size,
            epoch_bundles=self.epoch_bundles,
            seed=self.seed,
        )
        steps_per_epoch = len(sampler)
        total_steps = steps_per_epoch * self.epochs

        model_cfg = SpecFluxConfig(
            graph_weights=self.graph_weights,
            vocab_c_size=max(1, vocab_c.total_vocab),
            grad_checkpointing=self.grad_checkpointing,
        )
        train_cfg = SpecFluxTrainSettings(
            model=model_cfg,
            stage=1,
            total_steps=total_steps,
            freeze_c_steps=max(1, steps_per_epoch // 2),
        )
        module = SpecFluxLightningModule(
            train_cfg, pretrained=True, energy_clf=energy_clf
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=self.workers,
            collate_fn=collate_stage1,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.workers > 0,
        )
        ckpt_cb = ModelCheckpoint(
            dirpath=run_dir / "checkpoints",
            filename="stage1-{epoch:02d}",
            save_last=True,
            save_top_k=-1,
        )
        trainer = run_trainer(
            run_dir,
            _default_precision(),
            self.epochs,
            [ckpt_cb],
            num_sanity_val_steps=0,
        )
        trainer.fit(module, loader)
        torch.save(
            {
                "config": model_cfg.model_dump(mode="json"),
                "state_dict": module.model.state_dict(),
                "energy_clf": energy_clf.state_dict(),
                "vocab_c": {
                    "frag_formulas": vocab_c.frag_formulas,
                    "nl_formulas": vocab_c.nl_formulas,
                    "frag_masses": vocab_c.frag_masses,
                    "nl_masses": vocab_c.nl_masses,
                },
            },
            run_dir / "stage1.pt",
        )


class MineStage2(BaseModel):
    model_config = describe(
        "Self-mine K<=8 hard same-formula isomers per fold-k training bundle using Stage-1 SpecFlux"
    )

    fold: int = Field(default=0, ge=0, le=4, description="Validation fold")
    stage1_bundle: Path = Field(description="Stage-1 exported stage1.pt path")
    data_root: Path = Field(default=Path("data"), description="Data root")
    output: Path = Field(
        default=Path("outputs/experiments/specflux-v2/stage2-fold0.json"),
        description="Output JSON path for Stage-2 isomer lists",
    )
    max_bundles: int = Field(
        default=60_000, gt=0, description="Training bundles to mine"
    )
    keep_k: int = Field(
        default=8, gt=0, le=16, description="Hard isomers kept per bundle"
    )
    seed: int = Field(default=42, description="Random seed")

    def cli_cmd(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor = SpecFluxPredictor.load(
            [self.stage1_bundle], device=device, use_fp16=(device == "cuda")
        )
        store = load_fold_training_bundles(self.fold, self.data_root)
        lists = mine_stage2_hard_isomers(
            store,
            self.data_root,
            predictor=predictor,
            max_bundles=self.max_bundles,
            keep_k=self.keep_k,
            seed=self.seed,
        )
        save_stage2_lists(lists, self.output)
        print(f"Mined {len(lists):,} Stage-2 isomer lists -> {self.output}")


class TrainStage2(BaseModel):
    model_config = describe(
        "Fine-tune SpecFlux v2 Stage 2 end-to-end with listwise CE on self-mined K<=8 hard isomers"
    )

    fold: int = Field(default=0, ge=0, le=4, description="Validation fold")
    run_id: str = Field(
        default="specflux-v2-f0-s2", description="Run name under output_root"
    )
    stage1_bundle: Path = Field(description="Stage-1 stage1.pt path")
    stage2_lists: Path = Field(description="Mined Stage-2 lists JSON path")
    data_root: Path = Field(default=Path("data"), description="Data root")
    output_root: Path = Field(
        default=Path("outputs/training"), description="Training output root"
    )
    prep_dir: Path = Field(
        default=Path("outputs/experiments/specflux-v2/prep-fold0"),
        description="Prep dir from prepare subcommand",
    )
    epochs: int = Field(default=1, gt=0, description="Stage-2 epochs")
    batch_size: int = Field(default=16, gt=0, description="Queries per Stage-2 batch")
    workers: int = Field(default=8, ge=0, description="DataLoader worker processes")
    seed: int = Field(default=42, description="Random seed")

    def cli_cmd(self) -> None:
        configure_process(4)
        L.seed_everything(self.seed, workers=True)
        run_dir = self.output_root / self.run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        payload = torch.load(self.stage1_bundle, map_location="cpu", weights_only=False)
        model_cfg = SpecFluxConfig.model_validate(payload["config"])
        vc_raw = payload.get("vocab_c")
        if vc_raw is not None:
            vocab_c = ChannelCVocab(
                frag_formulas=np.asarray(vc_raw["frag_formulas"], dtype=np.int16),
                nl_formulas=np.asarray(vc_raw["nl_formulas"], dtype=np.int16),
                frag_masses=np.asarray(vc_raw["frag_masses"], dtype=np.float64),
                nl_masses=np.asarray(vc_raw["nl_masses"], dtype=np.float64),
            )
        else:
            vocab_c = load_channel_c_vocab(self.prep_dir / "vocab_c.npz")
            vc_raw = {
                "frag_formulas": vocab_c.frag_formulas,
                "nl_formulas": vocab_c.nl_formulas,
                "frag_masses": vocab_c.frag_masses,
                "nl_masses": vocab_c.nl_masses,
            }
        if payload.get("energy_clf") is not None:
            energy_clf = EnergyDepthClassifier()
            energy_clf.load_state_dict(payload["energy_clf"], strict=True)
        else:
            energy_clf = _load_energy_clf(self.prep_dir / "energy_clf.pt")

        store = load_fold_training_bundles(self.fold, self.data_root)
        lists = load_stage2_lists(self.stage2_lists)
        dataset = Stage2ListDataset(
            store, lists, vocab_c=vocab_c, dropout_rate=0.15, seed=self.seed
        )
        steps_per_epoch = max(
            1, (len(dataset) + self.batch_size - 1) // self.batch_size
        )

        train_cfg = SpecFluxTrainSettings(
            model=model_cfg,
            stage=2,
            backbone_lr=2e-5,
            head_lr=1e-4,
            warmup_steps=max(1, min(200, steps_per_epoch // 10)),
            total_steps=steps_per_epoch * self.epochs,
            freeze_c_steps=0,
        )
        module = SpecFluxLightningModule(
            train_cfg, pretrained=False, energy_clf=energy_clf
        )
        module.model.load_state_dict(payload["state_dict"], strict=True)

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.workers,
            collate_fn=collate_stage2,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.workers > 0,
        )
        ckpt_cb = ModelCheckpoint(
            dirpath=run_dir / "checkpoints",
            filename="stage2-{epoch:02d}",
            save_last=True,
            save_top_k=-1,
        )
        trainer = run_trainer(
            run_dir,
            _default_precision(),
            self.epochs,
            [ckpt_cb],
            num_sanity_val_steps=0,
        )
        trainer.fit(module, loader)
        torch.save(
            {
                "config": model_cfg.model_dump(mode="json"),
                "state_dict": module.model.state_dict(),
                "energy_clf": energy_clf.state_dict(),
                "vocab_c": vc_raw,
                "tau_learn": float(module.current_tau().item()),
            },
            run_dir / "stage2.pt",
        )


class TrainSpecFluxCLI(CLISettings):
    model_config = describe(
        "Train SpecFlux v2 clean-sheet 5-fold pure-2D forward MS/MS model (subcommands: prepare, train-stage1, mine-stage2, train-stage2)"
    )

    prepare: CliSubCommand[Prepare] = command(Prepare)
    train_stage1: CliSubCommand[TrainStage1] = command(TrainStage1)
    mine_stage2: CliSubCommand[MineStage2] = command(MineStage2)
    train_stage2: CliSubCommand[TrainStage2] = command(TrainStage2)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(TrainSpecFluxCLI)
