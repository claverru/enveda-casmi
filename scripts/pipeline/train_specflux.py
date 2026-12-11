import gc
import json
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as L
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from enveda_casmi.chemistry import split_hash
from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.modeling.graph_encoder import GraphEncoderConfig
from enveda_casmi.specflux.chemistry import ChannelCVocab
from enveda_casmi.specflux.data import (
    BucketedBundleSampler,
    Stage1BundleDataset,
    Stage2BucketedSampler,
    Stage2ListDataset,
    banned_keys_for_fold,
    collate_stage1,
    collate_stage2,
    load_channel_c_vocab,
    load_fold_training_bundles,
    load_stage2_lists,
    mine_channel_c_vocab,
    mine_stage2_hard_isomers,
    save_channel_c_vocab,
    save_stage2_lists,
    split_val_bundles,
)
from enveda_casmi.specflux.inference import SpecFluxPredictor, _decode_vocab
from enveda_casmi.specflux.model import EnergyDepthClassifier, SpecFluxConfig
from enveda_casmi.specflux.scoring import fit_energy_depth_classifier
from enveda_casmi.specflux.trainer import (
    SpecFluxLightningModule,
    SpecFluxTrainSettings,
)
from enveda_casmi.training.runs import configure_process, run_trainer
from scripts.pipeline.eval_specflux import (
    evaluate_specflux_report,
    load_eval_suites,
    load_glacier_ref,
)


def _default_prep_dir(fold: int) -> Path:
    return Path(f"outputs/experiments/specflux-v2/prep-fold{fold}")


def _default_stage2_lists(fold: int) -> Path:
    return Path(f"outputs/experiments/specflux-v2/stage2-fold{fold}.json")


def _vocab_to_tensors(vocab_c: ChannelCVocab) -> dict[str, torch.Tensor]:
    return {
        "frag_formulas": torch.from_numpy(
            np.asarray(vocab_c.frag_formulas, dtype=np.int16)
        ),
        "nl_formulas": torch.from_numpy(
            np.asarray(vocab_c.nl_formulas, dtype=np.int16)
        ),
        "frag_masses": torch.from_numpy(
            np.asarray(vocab_c.frag_masses, dtype=np.float64)
        ),
        "nl_masses": torch.from_numpy(np.asarray(vocab_c.nl_masses, dtype=np.float64)),
    }


def _load_energy_clf(path: Path) -> EnergyDepthClassifier | None:
    if not path.exists():
        return None
    clf = EnergyDepthClassifier()
    clf.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return clf


def _default_precision() -> str:
    if not torch.cuda.is_available():
        return "32-true"
    major, _ = torch.cuda.get_device_capability(0)
    return "bf16-mixed" if major >= 8 else "16-mixed"


def _host_mem_gb() -> tuple[float, float]:
    info: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            info[parts[0].rstrip(":")] = int(parts[1])
    avail = float(info.get("MemAvailable", 0)) / (1024**2)
    swap_used = float(info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / (1024**2)
    return avail, swap_used


class SpecFluxOODCallback(L.Callback):
    def __init__(
        self,
        run_dir: Path,
        vocab_c: ChannelCVocab,
        suites: dict[str, list],
        ead_suites: dict[str, list],
        glacier_ref_data: tuple[dict, dict, dict] | None,
        every_epochs: int,
        max_epochs: int,
    ):
        super().__init__()
        self.run_dir = run_dir
        self.vocab_c = vocab_c
        self.suites = suites
        self.ead_suites = ead_suites
        self.glacier_ref_data = glacier_ref_data
        self.every_epochs = every_epochs
        self.max_epochs = max_epochs
        self.parsed_ood: dict | None = None
        self.parsed_ead: dict | None = None
        self.best_ckpt_path = run_dir / "best_ood.pt"
        self.history_path = run_dir / "ood_history.jsonl"
        self.best_strict_ood = -1.0
        if self.history_path.exists():
            for line in self.history_path.read_text().splitlines():
                if line.strip():
                    prev = json.loads(line)
                    val = prev.get("gl_ent_sqrt/ood/strict/glacier_score")
                    if val is not None:
                        self.best_strict_ood = max(self.best_strict_ood, float(val))

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        if trainer.sanity_checking or self.every_epochs <= 0:
            return
        epoch = int(trainer.current_epoch) + 1
        if (epoch % self.every_epochs != 0) and (epoch != self.max_epochs):
            return

        t0 = time.perf_counter()
        was_training = pl_module.model.training
        try:
            pl_module.model.eval()
            predictor = SpecFluxPredictor(
                [pl_module.model],
                [pl_module.energy_clf],
                [self.vocab_c],
                device=pl_module.device,
                use_fp16=False,
            )
            if self.parsed_ood is None:
                self.parsed_ood = predictor.parse_unique_smiles(
                    [
                        t
                        for items in self.suites.values()
                        for e in items
                        for t in e.texts
                    ]
                )
            if self.parsed_ead is None and self.ead_suites:
                self.parsed_ead = predictor.parse_unique_smiles(
                    [
                        t
                        for items in self.ead_suites.values()
                        for e in items
                        for t in e.texts
                    ]
                )
            with torch.inference_mode():
                report = evaluate_specflux_report(
                    predictor,
                    self.suites,
                    ead_suites=self.ead_suites,
                    batch_size=64,
                    entry_chunk_size=120,
                    swapped=False,
                    check_batch_invariance=False,
                    glacier_ref_data=self.glacier_ref_data,
                    parsed_ood=self.parsed_ood,
                    parsed_ead=self.parsed_ead,
                )
        finally:
            pl_module.model.train(was_training)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        avail_ram_gb, swap_used_gb = _host_mem_gb()
        vram_peak_gb = (
            float(torch.cuda.max_memory_allocated(pl_module.device)) / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        val_metrics = {
            k: float(v)
            for k, v in trainer.callback_metrics.items()
            if k.startswith("val/") and torch.is_tensor(v)
        }
        entry = {
            "epoch": epoch,
            "global_step": int(trainer.global_step),
            "eval_s": round(time.perf_counter() - t0, 2),
            "avail_ram_gb": round(avail_ram_gb, 2),
            "swap_used_gb": round(swap_used_gb, 2),
            "vram_peak_gb": round(vram_peak_gb, 2),
            **val_metrics,
            **report,
        }
        with self.history_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

        strict_gl = float(report.get("gl_ent_sqrt/ood/strict/glacier_score", 0.0))
        if strict_gl > self.best_strict_ood:
            self.best_strict_ood = strict_gl
            state_cpu = {
                k: v.detach().cpu() for k, v in pl_module.model.state_dict().items()
            }
            e_clf = (
                None
                if pl_module.energy_clf is None
                else {
                    k: v.detach().cpu()
                    for k, v in pl_module.energy_clf.state_dict().items()
                }
            )
            torch.save(
                {
                    "config": pl_module.model.config.model_dump(mode="json"),
                    "graph_config": pl_module.model.backbone.encoder.config.model_dump(
                        mode="json"
                    ),
                    "state_dict": state_cpu,
                    "energy_clf": e_clf,
                    "vocab_c": _vocab_to_tensors(self.vocab_c),
                },
                self.best_ckpt_path,
            )

        b_ood = report.get("blend/gl_ent_sqrt/best_ood")
        b_strict = report.get("blend/gl_ent_sqrt/best_strict_ood")
        b_w = report.get("blend/gl_ent_sqrt/best_w")
        b_str = (
            f" | blend(w={b_w})={b_ood:.4f}/{b_strict:.4f}" if b_ood is not None else ""
        )
        print(
            f"[OOD ep={epoch} step={trainer.global_step} {entry['eval_s']:.1f}s] "
            f"nat={report['ood/glacier_score']:.4f}/{report['ood/strict/glacier_score']:.4f} | "
            f"gl_sqrt={report['gl_ent_sqrt/ood/glacier_score']:.4f}/{strict_gl:.4f} | "
            f"ead={report.get('ead/ead_mrr', 0.0):.4f}/{report.get('ead/strict/ead_mrr', 0.0):.4f}"
            f"{b_str} | top100_cov={report['telemetry/top100_cov']:.3f} "
            f"top100_mass={report['telemetry/p_sqrt_top100_mass']:.3f} "
            f"c_sqrt={report['telemetry/c_sqrt_mass']:.3f} "
            f"eff={report['telemetry/eff_peaks']:.1f} | "
            f"availRAM={avail_ram_gb:.1f}G vramPeak={vram_peak_gb:.2f}G",
            flush=True,
        )


class Prepare(BaseModel):
    model_config = describe(
        "Mine fold-k Channel C subformula vocabulary, fit query-only energy-depth classifier, and verify zero-leak fold bundles"
    )

    fold: int = Field(default=0, ge=0, le=4, description="Validation fold")
    data_root: Path = Field(default=Path("data"), description="Data root")
    outputs_root: Path = Field(default=Path("outputs"), description="Outputs root")
    output_dir: Path | None = Field(
        default=None,
        description="Output directory (defaults to outputs/experiments/specflux-v2/prep-fold{fold})",
    )
    max_vocab_spectra: int = Field(
        default=12_000, gt=0, description="Spectra to mine Channel C vocab"
    )
    seed: int = Field(default=42, description="Random seed")

    def cli_cmd(self) -> None:
        out_dir = self.output_dir or _default_prep_dir(self.fold)
        out_dir.mkdir(parents=True, exist_ok=True)
        banned = banned_keys_for_fold(
            self.fold, self.data_root, outputs_root=self.outputs_root
        )
        vocab_c = mine_channel_c_vocab(
            self.fold,
            self.data_root,
            max_spectra=self.max_vocab_spectra,
            seed=self.seed,
            outputs_root=self.outputs_root,
            banned=banned,
        )
        save_channel_c_vocab(vocab_c, out_dir / "vocab_c.npz")

        store = load_fold_training_bundles(
            self.fold,
            self.data_root,
            outputs_root=self.outputs_root,
            banned=banned,
        )
        train_store, val_store = split_val_bundles(store)
        clf = fit_energy_depth_classifier(train_store, seed=self.seed)
        torch.save(clf.state_dict(), out_dir / "energy_clf.pt")

        e180_share = float(
            train_store.weights[
                [b["ingest_lib"] == "enveda-180" for b in train_store.bundles]
            ].sum()
        )
        manifest = {
            "fold": self.fold,
            "num_bundles": len(store.bundles),
            "num_train_bundles": len(train_store.bundles),
            "num_val_bundles": len(val_store.bundles),
            "num_banned_keys": len(store.banned_keys),
            "e180_weight_share": round(e180_share, 6),
            "vocab_c_frags": vocab_c.num_frags,
            "vocab_c_nls": vocab_c.num_nls,
        }
        (out_dir / "prep_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        print(json.dumps(manifest, indent=2))


class TrainStage1(BaseModel):
    model_config = describe("Train SpecFlux v2 Stage 1 on fold-k multi-CE bundles")

    fold: int = Field(default=0, ge=0, le=4, description="Validation fold")
    run_id: str | None = Field(
        default=None,
        description="Run name under output_root (defaults to specflux-v2-f{fold}-s1)",
    )
    data_root: Path = Field(default=Path("data"), description="Data root")
    outputs_root: Path = Field(
        default=Path("outputs"), description="Outputs root for team-merge OOD metadata"
    )
    output_root: Path = Field(
        default=Path("outputs/training"), description="Training output root"
    )
    prep_dir: Path | None = Field(
        default=None, description="Prep dir from prepare subcommand"
    )
    graph_weights: Path = Field(
        default=Path(
            "outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt"
        ),
        description="Pretrained GraphEncoder checkpoint",
    )
    epochs: int = Field(default=10, gt=0, description="Training epochs")
    batch_size: int = Field(
        default=96, gt=0, description="Base bundles per batch (N<=32)"
    )
    epoch_bundles: int = Field(
        default=250_000, gt=0, description="Bundles sampled per epoch"
    )
    workers: int = Field(default=6, ge=0, description="DataLoader worker processes")
    ood_every_epochs: int = Field(
        default=2, ge=0, description="Run chunked fp32 OOD+EAD eval every N epochs"
    )
    glacier_ref: Path | None = Field(
        default=Path("outputs/experiments/specflux-v2/glacier_f0_ref.npz"),
        description="Cached GLACIER ref .npz for mid-training blend eval",
    )
    v14_held_out: Path = Field(
        default=Path(
            "outputs/experiments/forward-models/glacier-finetune-all-adducts-tail/held_out.parquet"
        ),
        description="Glacier v14 held_out.parquet for strict OOD filtering",
    )
    e180_root: Path = Field(
        default=Path("outputs/experiments/one-model-ranker/external/e180-replay-roles"),
        description="e180 replay directory",
    )
    grad_checkpointing: bool = Field(
        default=False, description="Enable activation checkpointing"
    )
    resume: Path | None = Field(
        default=None, description="Optional Lightning checkpoint to resume from"
    )
    seed: int = Field(default=42, description="Random seed")

    def cli_cmd(self) -> None:
        configure_process(4)
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.88, 0)
        L.seed_everything(self.seed, workers=True)
        run_id = self.run_id or f"specflux-v2-f{self.fold}-s1"
        prep_dir = self.prep_dir or _default_prep_dir(self.fold)
        run_dir = self.output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        vocab_c = load_channel_c_vocab(prep_dir / "vocab_c.npz")
        energy_clf = _load_energy_clf(prep_dir / "energy_clf.pt")
        store = load_fold_training_bundles(
            self.fold, self.data_root, outputs_root=self.outputs_root
        )
        train_store, val_store = split_val_bundles(store)

        train_ds = Stage1BundleDataset(
            train_store, vocab_c=vocab_c, dropout_rate=0.15, seed=self.seed
        )
        val_ds = Stage1BundleDataset(
            val_store, vocab_c=vocab_c, dropout_rate=0.0, seed=self.seed + 1
        )
        sampler = BucketedBundleSampler(
            train_store,
            batch_size=self.batch_size,
            epoch_bundles=self.epoch_bundles,
            seed=self.seed,
        )
        val_sampler = BucketedBundleSampler(
            val_store,
            batch_size=self.batch_size,
            epoch_bundles=-1,
            seed=self.seed,
            deterministic=True,
        )
        steps_per_epoch = len(sampler)
        total_steps = steps_per_epoch * self.epochs
        precision = _default_precision()

        model_cfg = SpecFluxConfig(
            graph_weights=self.graph_weights,
            vocab_c_size=max(1, vocab_c.total_vocab),
            grad_checkpointing=self.grad_checkpointing,
        )
        train_cfg = SpecFluxTrainSettings(
            model=model_cfg,
            stage=1,
            warmup_steps=min(1000, max(1, total_steps // 10)),
            total_steps=total_steps,
            freeze_c_steps=max(1, steps_per_epoch // 2),
            precision=precision,
        )
        module = SpecFluxLightningModule(
            train_cfg, pretrained=True, energy_clf=energy_clf
        )
        if self.resume is not None and self.resume.exists():
            saved_ckpt = torch.load(self.resume, map_location="cpu", weights_only=False)
            if saved_ckpt.get("sampler_epoch") is not None:
                sampler.set_epoch(int(saved_ckpt["sampler_epoch"]))

        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=self.workers,
            collate_fn=collate_stage1,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.workers > 0,
        )
        val_loader = DataLoader(
            val_ds,
            batch_sampler=val_sampler,
            num_workers=min(2, self.workers),
            collate_fn=collate_stage1,
            pin_memory=torch.cuda.is_available(),
        )
        ckpt_cb = ModelCheckpoint(
            dirpath=run_dir / "checkpoints",
            filename="best",
            monitor="val/loss",
            mode="min",
            save_last=True,
            save_top_k=1,
            auto_insert_metric_name=False,
            enable_version_counter=False,
        )
        callbacks: list[L.Callback] = [ckpt_cb]
        ood_cb: SpecFluxOODCallback | None = None
        if self.ood_every_epochs > 0:
            if self.resume is None:
                for p in (run_dir / "ood_history.jsonl", run_dir / "best_ood.pt"):
                    if p.exists():
                        p.unlink()
            ood_suites, ead_suites = load_eval_suites(
                self.data_root,
                self.fold,
                self.v14_held_out,
                self.e180_root,
                include_ead=True,
            )
            glacier_ref_data = None
            default_ref = Path("outputs/experiments/specflux-v2/glacier_f0_ref.npz")
            if self.glacier_ref is not None and not (
                self.fold != 0 and self.glacier_ref == default_ref
            ):
                if not self.glacier_ref.exists():
                    raise FileNotFoundError(f"Missing glacier_ref {self.glacier_ref}")
                glacier_ref_data = load_glacier_ref(self.glacier_ref)
                ref_meta = glacier_ref_data[2]
                for s_name, entries in {**ood_suites, **ead_suites}.items():
                    rm_list = ref_meta[s_name]
                    assert len(entries) == len(rm_list), (
                        f"GLACIER ref suite {s_name} len mismatch: {len(entries)} vs {len(rm_list)}"
                    )
                    for e, rm in zip(entries, rm_list, strict=True):
                        assert str(e.metric_key) == str(rm["metric_key"])
                        assert bool(e.strict) == bool(rm["strict"])
            ood_cb = SpecFluxOODCallback(
                run_dir=run_dir,
                vocab_c=vocab_c,
                suites=ood_suites,
                ead_suites=ead_suites,
                glacier_ref_data=glacier_ref_data,
                every_epochs=self.ood_every_epochs,
                max_epochs=self.epochs,
            )
            callbacks.append(ood_cb)

        trainer = run_trainer(
            run_dir,
            precision,
            self.epochs,
            callbacks,
            num_sanity_val_steps=0,
        )
        trainer.fit(module, loader, val_loader, ckpt_path=self.resume)
        final_payload = {
            "config": model_cfg.model_dump(mode="json"),
            "graph_config": module.model.backbone.encoder.config.model_dump(
                mode="json"
            ),
            "state_dict": module.model.state_dict(),
            "energy_clf": None if energy_clf is None else energy_clf.state_dict(),
            "vocab_c": _vocab_to_tensors(vocab_c),
        }
        torch.save(final_payload, run_dir / "final.pt")
        if ood_cb is not None and ood_cb.best_ckpt_path.exists():
            best_ood = torch.load(
                ood_cb.best_ckpt_path, map_location="cpu", weights_only=True
            )
            torch.save(best_ood, run_dir / "stage1.pt")
        else:
            best_path = run_dir / "checkpoints" / "best.ckpt"
            if best_path.exists():
                best_ckpt = torch.load(
                    best_path, map_location="cpu", weights_only=False
                )
                module.load_state_dict(best_ckpt["state_dict"], strict=True)
            torch.save(
                {
                    "config": model_cfg.model_dump(mode="json"),
                    "graph_config": module.model.backbone.encoder.config.model_dump(
                        mode="json"
                    ),
                    "state_dict": module.model.state_dict(),
                    "energy_clf": None
                    if energy_clf is None
                    else energy_clf.state_dict(),
                    "vocab_c": _vocab_to_tensors(vocab_c),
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
    outputs_root: Path = Field(default=Path("outputs"), description="Outputs root")
    output: Path | None = Field(
        default=None, description="Output JSON path for Stage-2 isomer lists"
    )
    max_bundles: int = Field(
        default=60_000, gt=0, description="Training bundles to mine"
    )
    keep_k: int = Field(
        default=8, gt=0, le=16, description="Hard isomers kept per bundle"
    )
    workers: int = Field(
        default=12, ge=0, description="CPU worker processes for Stage-2 mining"
    )
    seed: int = Field(default=42, description="Random seed")

    def cli_cmd(self) -> None:
        out_path = self.output or _default_stage2_lists(self.fold)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor = SpecFluxPredictor.load(
            [self.stage1_bundle], device=device, use_fp16=(device == "cuda")
        )
        store = load_fold_training_bundles(
            self.fold, self.data_root, outputs_root=self.outputs_root
        )
        train_store, _ = split_val_bundles(store)
        lists = mine_stage2_hard_isomers(
            train_store,
            self.data_root,
            predictor=predictor,
            max_bundles=self.max_bundles,
            keep_k=self.keep_k,
            seed=self.seed,
            workers=self.workers,
        )
        save_stage2_lists(lists, out_path)
        print(f"Mined {len(lists):,} Stage-2 isomer lists -> {out_path}")


class TrainStage2(BaseModel):
    model_config = describe(
        "Fine-tune SpecFlux v2 Stage 2 end-to-end with listwise CE on self-mined K<=8 hard isomers"
    )

    fold: int = Field(default=0, ge=0, le=4, description="Validation fold")
    run_id: str | None = Field(
        default=None,
        description="Run name under output_root (defaults to specflux-v2-f{fold}-s2)",
    )
    stage1_bundle: Path = Field(description="Stage-1 stage1.pt path")
    stage2_lists: Path | None = Field(
        default=None, description="Mined Stage-2 lists JSON path"
    )
    data_root: Path = Field(default=Path("data"), description="Data root")
    outputs_root: Path = Field(
        default=Path("outputs"), description="Outputs root for team-merge OOD metadata"
    )
    output_root: Path = Field(
        default=Path("outputs/training"), description="Training output root"
    )
    prep_dir: Path | None = Field(
        default=None,
        description="Fallback prep dir if stage1_bundle lacks vocab_c/energy_clf",
    )
    epochs: int = Field(default=1, gt=0, description="Stage-2 epochs")
    batch_size: int = Field(
        default=16, gt=0, description="Base queries per Stage-2 batch"
    )
    accumulate: int = Field(default=2, gt=0, description="Gradient accumulation steps")
    workers: int = Field(default=8, ge=0, description="DataLoader worker processes")
    grad_checkpointing: bool = Field(
        default=True, description="Enable activation checkpointing"
    )
    resume: Path | None = Field(
        default=None, description="Optional Lightning checkpoint to resume from"
    )
    seed: int = Field(default=42, description="Random seed")

    def cli_cmd(self) -> None:
        configure_process(4)
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.88, 0)
        L.seed_everything(self.seed, workers=True)
        run_id = self.run_id or f"specflux-v2-f{self.fold}-s2"
        prep_dir = self.prep_dir or _default_prep_dir(self.fold)
        lists_path = self.stage2_lists or _default_stage2_lists(self.fold)
        run_dir = self.output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        payload = torch.load(self.stage1_bundle, map_location="cpu", weights_only=True)
        model_cfg = SpecFluxConfig.model_validate(payload["config"]).model_copy(
            update={"grad_checkpointing": self.grad_checkpointing}
        )
        vocab_c = _decode_vocab(payload.get("vocab_c"))
        if vocab_c is None:
            vocab_c = load_channel_c_vocab(prep_dir / "vocab_c.npz")

        if payload.get("energy_clf") is not None:
            energy_clf = EnergyDepthClassifier()
            energy_clf.load_state_dict(payload["energy_clf"], strict=True)
        else:
            energy_clf = _load_energy_clf(prep_dir / "energy_clf.pt")

        store = load_fold_training_bundles(
            self.fold, self.data_root, outputs_root=self.outputs_root
        )
        train_store, _ = split_val_bundles(store)
        all_lists = load_stage2_lists(lists_path)
        all_mks = sorted({bkey.split("|", 1)[0] for bkey, _ in all_lists})
        val_mks = {mk for mk in all_mks if (split_hash(mk) % 1000) < 50}
        if len(val_mks) > 512:
            val_mks = set(sorted(val_mks, key=split_hash)[:512])
        if not val_mks and len(all_mks) >= 2:
            val_mks = {min(all_mks, key=split_hash)}
        train_lists = [
            item for item in all_lists if item[0].split("|", 1)[0] not in val_mks
        ]
        val_lists = [item for item in all_lists if item[0].split("|", 1)[0] in val_mks]
        assert len(train_lists) > 0 and len(val_lists) > 0, (
            f"Empty Stage-2 split: train={len(train_lists)}, val={len(val_lists)}"
        )
        assert not (
            {x[0].split("|", 1)[0] for x in train_lists}
            & {x[0].split("|", 1)[0] for x in val_lists}
        )

        train_ds = Stage2ListDataset(
            train_store, train_lists, vocab_c=vocab_c, dropout_rate=0.15, seed=self.seed
        )
        val_ds = Stage2ListDataset(
            train_store,
            val_lists,
            vocab_c=vocab_c,
            dropout_rate=0.0,
            seed=self.seed + 1,
        )
        train_sampler = Stage2BucketedSampler(
            train_ds, base_batch_size=self.batch_size, seed=self.seed
        )
        val_sampler = Stage2BucketedSampler(
            val_ds,
            base_batch_size=self.batch_size,
            seed=self.seed,
            deterministic=True,
        )
        steps_per_epoch = max(1, len(train_sampler) // self.accumulate)
        total_steps = steps_per_epoch * self.epochs
        precision = _default_precision()

        train_cfg = SpecFluxTrainSettings(
            model=model_cfg,
            stage=2,
            backbone_lr=2e-5,
            upper_backbone_lr=5e-5,
            head_lr=1e-4,
            warmup_steps=min(200, max(1, total_steps // 10)),
            total_steps=total_steps,
            freeze_c_steps=0,
            precision=precision,
        )
        g_cfg = (
            GraphEncoderConfig.model_validate(payload["graph_config"])
            if payload.get("graph_config") is not None
            else None
        )
        module = SpecFluxLightningModule(
            train_cfg, pretrained=False, energy_clf=energy_clf, graph_config=g_cfg
        )
        module.model.load_state_dict(payload["state_dict"], strict=True)
        if self.resume is not None and self.resume.exists():
            saved_ckpt = torch.load(self.resume, map_location="cpu", weights_only=False)
            if saved_ckpt.get("sampler_epoch") is not None:
                train_sampler.set_epoch(int(saved_ckpt["sampler_epoch"]))

        loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=self.workers,
            collate_fn=collate_stage2,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.workers > 0,
        )
        val_loader = DataLoader(
            val_ds,
            batch_sampler=val_sampler,
            num_workers=min(2, self.workers),
            collate_fn=collate_stage2,
            pin_memory=torch.cuda.is_available(),
        )
        ckpt_cb = ModelCheckpoint(
            dirpath=run_dir / "checkpoints",
            filename="best",
            monitor="val/loss",
            mode="min",
            save_last=True,
            save_top_k=1,
            auto_insert_metric_name=False,
            enable_version_counter=False,
        )
        trainer = run_trainer(
            run_dir,
            precision,
            self.epochs,
            [ckpt_cb],
            accumulate_grad_batches=self.accumulate,
            num_sanity_val_steps=0,
        )
        trainer.fit(module, loader, val_loader, ckpt_path=self.resume)
        best_path = run_dir / "checkpoints" / "best.ckpt"
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
            module.load_state_dict(best_ckpt["state_dict"], strict=True)
        torch.save(
            {
                "config": model_cfg.model_dump(mode="json"),
                "graph_config": module.model.backbone.encoder.config.model_dump(
                    mode="json"
                ),
                "state_dict": module.model.state_dict(),
                "energy_clf": None if energy_clf is None else energy_clf.state_dict(),
                "vocab_c": _vocab_to_tensors(vocab_c),
                "tau_learn": float(module.current_tau().item()),
            },
            run_dir / "stage2.pt",
        )


class TrainSpecFluxCLI(CLISettings):
    model_config = describe(
        "Train SpecFlux v2 clean-sheet 5-fold pure-2D forward MS/MS model"
    )

    prepare: CliSubCommand[Prepare] = command(Prepare)
    train_stage1: CliSubCommand[TrainStage1] = command(TrainStage1)
    mine_stage2: CliSubCommand[MineStage2] = command(MineStage2)
    train_stage2: CliSubCommand[TrainStage2] = command(TrainStage2)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(TrainSpecFluxCLI)
