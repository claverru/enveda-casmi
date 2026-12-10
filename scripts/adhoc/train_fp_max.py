import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    SIDE_STRUCTURES,
    MoleculeDataset,
    data_loader,
    peak_tokens,
    token_layout,
)
from enveda_casmi.mist.model import PREDICT_PAIRS, Mist
from enveda_casmi.modeling.memory import refresh_memory
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modular.fp_union import (
    DROP_MIST,
    FULL_UNION,
    base_logits,
    encoder_pass,
    fingerprint_terms,
    fragment_dropped,
    mixed_mist,
)
from enveda_casmi.modular.joint import REBUILT_BUFFERS, JointModel
from enveda_casmi.provenance import require_inputs
from enveda_casmi.training.lightning import (
    bank_rows,
    natural_product_structures,
    role_rows,
    spare_row,
)
from enveda_casmi.training.runs import (
    COOLDOWN_SEED,
    LOADER_THREADS,
    LOG_STEPS,
    ClippedModule,
    configure_compiler,
    configure_process,
    constant_schedule,
    cooldown_start,
    cooldown_steps,
    linear_decay,
    resumed_optimizer,
    run_trainer,
)
from enveda_casmi.training.splits import fold_blocks, fold_roles

sys.path.insert(0, str(Path(__file__).parent))
from eval_fp_max import SUITES, FpSuites, checkpoint_config
from finetune_mist import augmented
from train_joint_pipeline import (
    EpochSampler,
    JointDataset,
    training_rows,
)

JOINT = Path("outputs/kaggle/joint-definitive-fold0/dataset")
CHECKPOINT = "joint.pt"
DECODER_PARTS = ("model.denoiser.", "model.diffusion.")
ENCODER_LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.0
L2_SP = 1.0
GRADIENT_CLIP = 2.0
WARMUP_STEPS = 300
MAX_EPOCHS = 6
PATIENCE = 3
COOLDOWN_FRACTION = 0.5
BASE_WEIGHT = 1.0
ENCODER_WEIGHT = 0.5
FORMULA_WEIGHT = 0.15
FRAGMENT_DROP_SHARE = 0.35
FRAGMENT_DROP_RANGE = (0.50, 0.85)
SPECTRA_PER_MOLECULE = 16
KNN_DROPOUT = 0.25
DROP_MIST_SHARE = 0.15
HIDDEN_DROPOUT = 0.15
EMA_DECAY = 0.998
PEAK_AUG_PROB = 0.50
PEAK_DROP_PROB = 0.10
PEAK_JITTER_STD = 0.15
PROTECTED_PEAKS = 5
E180_WEIGHT = 0.35
NP_WEIGHT = 3.0
N_FREE_FACTOR = 2.0
NON_PROTONATED_FACTOR = 1.5
HEAVY_FACTOR = 1.5
HEAVY_MASS = 450.0
WEIGHT_RANGE = (0.35, 6.0)
NITROGEN = 2
PROTONATED = 0
E180 = "enveda-180"
TIMING_START = 50
SPEED_STEPS = 100
READS = "fp-reads.jsonl"
FLAGS = ("is_np", "n_free", "non_protonated", "heavy", "e180_only")
READ_ARMS = ("base", "blend", "enc", "mist")
STATE = "fp_max_state"
EMA = "fp_max_ema"
BANK_SKIP_ROW = np.iinfo(np.int64).max


class FpMaxCLI(CLISettings):
    model_config = describe(
        "FP-Max v6 Stage A, fold-0: pure-fingerprint fine-tune of the joint-definitive "
        "encoder in its native cross_own=False architecture (OwnBitHead hidden dropout "
        "0.15, decoupled L2-SP 1.0 toward joint.pt multi-dim weights, EMA 0.998, light "
        "encoder peak augmentation with BANK_SKIP_ROW guard) against a frozen merged-64 "
        "MIST (--mist standalone checkpoint or joint.pt MIST, eval mode, no_grad), no "
        "decoder. Loss: 1.0 L_fp(base) + 0.5 L_fp(enc) + 0.15 formula NLL + retrieval; "
        "kNN dropout 0.25, MIST modality dropout 0.15, MIST fragment drop 0.35 in "
        "[0.50, 0.85]. Rebalanced draws (e180 0.35, NP 3.0, N-free x2.0, non-MH x1.5, "
        "heavy x1.5, clamped [0.35, 6.0]) with strict leak-free filtering against "
        "fold-0 hold-out, bench-main, bench-ead-confirm and bench133. AdamW (encoder "
        "3e-5, wd 0.0 + L2-SP 1.0, 300-step warmup). Evaluates EMA weights on freshly "
        "rebuilt strict bank every epoch into fp-reads.jsonl, selecting best.ckpt and "
        "best_ema.ckpt on 0.50*base.novel_coconut + 0.30*base.bench133 + "
        "0.20*base.novel_other (patience 3, up to 6 epochs); --cooldown-from best.ckpt "
        "writes EMA weights into final_cooldown.ckpt"
    )

    joint: Path = Field(
        default=JOINT, description="export_joint.py folder to start from"
    )
    annotations: Path = Field(description="Folder of build_joint_annotations.py")
    mist: Path | None = Field(
        default=None,
        description="Standalone Mist.load checkpoint to replace joint.fingerprint",
    )
    output: Path = Field(description="Run directory to write")
    steps: int | None = Field(
        default=None, description="Stop after this many steps (profiling)"
    )
    epoch_reads: bool = Field(
        default=True, description="Fingerprint reads at the start and every epoch end"
    )
    resume: Path | None = Field(
        default=None,
        description="Full checkpoint (last.ckpt or step-*.ckpt) to continue from",
    )
    cooldown_from: Path | None = Field(
        default=None, description="best.ckpt to branch the linear cooldown from"
    )
    workers: int = Field(default=4, description="Loader workers")
    seed: int = Field(default=20261209, description="Seed")
    threads: int = Field(default=LOADER_THREADS, description="Torch CPU threads")

    def cli_cmd(self) -> None:
        run(self)


def leak_free(
    rows: pl.DataFrame, config: ExperimentConfig, banned: set[str]
) -> tuple[pl.DataFrame, dict]:
    listed = pl.Series(sorted(banned)).implode()
    roles = fold_roles(config).select("metric_key", "raw_keys")
    blocks = pl.concat_list(pl.col("metric_key").str.slice(0, 14), "raw_keys")
    tainted = roles.filter(
        blocks.list.eval(pl.element().is_in(listed)).list.any().fill_null(False)
    )["metric_key"].unique()
    if rows["metric_key"].null_count():
        raise ValueError(f"null metric_key on {rows['metric_key'].null_count()} rows")
    hit = pl.col("metric_key").str.slice(0, 14).is_in(listed) | pl.col(
        "metric_key"
    ).is_in(tainted.implode())
    dropped = rows.filter(hit)
    kept = rows.filter(~hit)
    kept_blocks = pl.concat(
        [
            fold_blocks(
                roles.join(kept.select("metric_key").unique(), on="metric_key")
            ),
            kept["metric_key"].drop_nulls().str.slice(0, 14).unique(),
        ]
    )
    return kept, {
        "dropped_spectra": dropped.height,
        "dropped_structures": int(dropped["structure"].n_unique()),
        "kept_spectra": kept.height,
        "kept_structures": int(kept["structure"].n_unique()),
        "null_key_spectra": rows["metric_key"].null_count(),
        "remaining_overlap": int(kept_blocks.is_in(banned).sum()),
    }


def structure_table(
    rows: pl.DataFrame, config: ExperimentConfig, formulas
) -> pl.DataFrame:
    natural = natural_product_structures(config).cast(pl.Int64).implode()
    table = (
        rows.with_columns(pl.col("structure").cast(pl.Int64))
        .group_by("structure")
        .agg(
            e180_only=(pl.col("ingest_lib") == E180).all(),
            non_protonated=(pl.col("adduct_id") != PROTONATED).any(),
            heavy=pl.col("mass").max() > HEAVY_MASS,
        )
        .with_columns(is_np=pl.col("structure").is_in(natural))
        .sort("structure")
    )
    nitrogen = np.asarray(formulas[table["structure"].to_numpy()])[:, NITROGEN]
    return table.with_columns(n_free=pl.Series(nitrogen == 0))


def structure_weights(table: pl.DataFrame) -> np.ndarray:
    base = np.where(
        table["is_np"].to_numpy(),
        NP_WEIGHT,
        np.where(table["e180_only"].to_numpy(), E180_WEIGHT, 1.0),
    )
    factors = (
        np.where(table["n_free"].to_numpy(), N_FREE_FACTOR, 1.0)
        * np.where(table["non_protonated"].to_numpy(), NON_PROTONATED_FACTOR, 1.0)
        * np.where(table["heavy"].to_numpy(), HEAVY_FACTOR, 1.0)
    )
    return np.clip(base * factors, *WEIGHT_RANGE)


def augment_peaks(
    mzs: torch.Tensor, intensities: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    n, width = mzs.shape
    aug = np.random.random(n) < PEAK_AUG_PROB
    if not aug.any():
        return mzs, intensities, aug
    mzs_np = mzs.numpy().copy()
    int_np = intensities.numpy().copy()
    valid = (mzs_np > 0) & aug[:, None]
    jitter = np.exp(np.random.normal(0.0, PEAK_JITTER_STD, size=(n, width))).astype(
        np.float32
    )
    int_np = np.where(valid, int_np * jitter, int_np)
    droppable = valid & (np.arange(width)[None, :] >= PROTECTED_PEAKS)
    dropped = droppable & (np.random.random((n, width)) < PEAK_DROP_PROB)
    mzs_np = np.where(dropped, np.float32(0.0), mzs_np)
    int_np = np.where(dropped, np.float32(0.0), int_np)
    return torch.from_numpy(mzs_np), torch.from_numpy(int_np), aug


class FpMaxDataset(JointDataset):
    def __init__(self, rows: pl.DataFrame, config: ExperimentConfig, annotations: Path):
        super().__init__(rows, config, annotations, SPECTRA_PER_MOLECULE, False, 64)
        self.table = structure_table(rows, config, self.graphs.formulas)
        structures = self.group_structures[self.starts[:-1]]
        places = np.searchsorted(self.table["structure"].to_numpy(), structures)
        self.weights = structure_weights(self.table)[places]
        self.flags = {name: self.table[name].to_numpy()[places] for name in FLAGS}

    def sample_weights(self) -> np.ndarray:
        return self.weights

    def collate(self, items: list[dict]) -> dict:
        batch = super().collate(items)
        spectra = np.concatenate([item["spectra"] for item in items])
        batch["mzs"], batch["intensities"], aug = augment_peaks(
            batch["mzs"], batch["intensities"]
        )
        if aug.any():
            batch["peak_tokens"] = peak_tokens(
                batch["mzs"], self.arrays.precursors[spectra]
            )
            filtered_counts = (batch["mzs"] > 0).sum(dim=1).numpy()
            batch |= token_layout(
                filtered_counts, batch["spectrum_molecule"].numpy(), len(items)
            )
            rows_arr = batch["spectrum_rows"].numpy().copy()
            rows_arr[aug] = BANK_SKIP_ROW
            batch["spectrum_rows"] = torch.from_numpy(rows_arr)
        return batch


def drawn_shares(dataset: FpMaxDataset, sampler) -> dict:
    draws = sampler.draws()
    return {
        "steps_per_epoch": len(sampler),
        "weighted": {
            name: round(float(values[draws].mean()), 4)
            for name, values in dataset.flags.items()
        },
        "uniform": {
            name: round(float(values.mean()), 4)
            for name, values in dataset.flags.items()
        },
    }


def load_base_joint(
    joint_dir: Path, config: ExperimentConfig, mist_path: Path | None
) -> tuple[JointModel, dict]:
    path = joint_dir / CHECKPOINT
    saved = torch.load(path, map_location="cpu", weights_only=False)
    mist = (
        Mist.load(mist_path, torch.device("cpu"))
        if mist_path is not None
        else Mist(**saved["fingerprint_settings"])
    )
    joint = JointModel(MoleculeModel(config), mist, False, False)
    joint.model.denoiser = None
    joint.model.diffusion = None
    state = {
        name.removeprefix("joint."): value
        for name, value in saved["state_dict"].items()
        if not name.removeprefix("joint.").startswith(DECODER_PARTS)
        and (
            mist_path is None
            or not name.removeprefix("joint.").startswith("fingerprint.")
        )
    }
    loaded = joint.load_state_dict(state, strict=False)
    missing = [
        name
        for name in loaded.missing_keys
        if not name.endswith(REBUILT_BUFFERS)
        and (mist_path is None or not name.startswith("fingerprint."))
    ]
    if missing or loaded.unexpected_keys:
        raise ValueError(f"weights differ: {missing[:5]} {loaded.unexpected_keys[:5]}")
    joint.model.encoder.memory.load_structures(config.structures_dir)
    joint.fingerprint.require_annotation_rule()
    if (
        not joint.fingerprint.settings.get("merged")
        or joint.fingerprint.settings.get("merged_fragments") != 64
    ):
        raise ValueError(
            f"train_fp_max.py requires merged-64 MIST, got {joint.fingerprint.settings}"
        )
    joint.fingerprint.requires_grad_(False)
    joint.fingerprint.eval()
    joint.model.encoder.predictor.own.hidden_dropout = HIDDEN_DROPOUT
    report = {
        "loaded": len(state),
        "unmatched": len(missing) + len(loaded.unexpected_keys),
    }
    return joint, report


class FpMaxModule(ClippedModule):
    def __init__(
        self, cli: FpMaxCLI, config: ExperimentConfig, steps: int, per_epoch: int
    ):
        super().__init__()
        self.cli = cli
        self.config = config
        self.steps = steps
        self.per_epoch = per_epoch
        self.joint, self.load_report = load_base_joint(cli.joint, config, cli.mist)
        self.anchor = {
            name: param.detach().float().clone()
            for name, param in self.joint.model.named_parameters()
            if param.requires_grad
            and param.ndim >= 2
            and not name.startswith(
                ("encoder.predictor.embedding.", "encoder.predictor.strength.")
            )
        }
        self.ema = {
            name: param.detach().float().clone()
            for name, param in self.joint.model.named_parameters()
            if param.requires_grad
        }
        self.suites = None
        self.bank = None
        self.refreshed_at = None
        self.read_at = None
        self.best = -1.0
        self.stale = 0
        self.cooling = cli.cooldown_from is not None
        self.cooldown_state = None
        self.branch_step = None
        self.refresh_seconds = 0.0
        self.read_seconds = 0.0
        self.paused = 0.0
        self.marks = {}
        self.speed_mark = None

    def train(self, mode: bool = True) -> "FpMaxModule":
        super().train(mode)
        self.joint.fingerprint.eval()
        return self

    def sync_reads(self) -> None:
        if self.cli.resume is None or self.cooling:
            return
        reads_path = self.cli.output / READS
        if not reads_path.exists():
            return
        records = [
            json.loads(line)
            for line in reads_path.read_text().splitlines()
            if line.strip()
        ]
        past = [r for r in records if r["step"] <= self.global_step]
        if not past:
            return
        last = past[-1]
        if self.read_at is None or last["step"] > self.read_at:
            self.best = max(self.best, float(last["best"]))
            self.stale = int(last["stale"])
            self.read_at = int(last["step"])

    @torch.no_grad()
    def update_ema(self) -> None:
        step = self.global_step + (self.branch_step or 0)
        decay = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
        for name, param in self.joint.model.named_parameters():
            if name in self.ema:
                target = self.ema[name]
                if target.device != param.device:
                    target = self.ema[name] = target.to(param.device)
                target.mul_(decay).add_(param.detach().float(), alpha=1.0 - decay)

    @torch.no_grad()
    def swap_ema(self) -> dict:
        backup = {}
        for name, param in self.joint.model.named_parameters():
            if name in self.ema:
                backup[name] = param.detach().clone()
                param.copy_(self.ema[name].to(device=param.device, dtype=param.dtype))
        return backup

    @torch.no_grad()
    def restore_raw(self, backup: dict) -> None:
        for name, param in self.joint.model.named_parameters():
            if name in backup:
                param.copy_(backup[name])

    def on_fit_start(self) -> None:
        _, val_rows, _ = role_rows(self.config)
        memory = self.joint.model.encoder.memory
        memory.reset()
        memory.load_side(
            self.config.multiplex_dir / SIDE_STRUCTURES, spare_row(val_rows)
        )
        self.bank = MoleculeDataset(
            bank_rows(self.config, self.suites.excluded), self.config, training=False
        )
        configure_compiler()
        self.joint.fingerprint.compile(dynamic=True)
        self.compiled_losses = torch.compile(self.losses, dynamic=True)

    def on_train_start(self) -> None:
        self.sync_reads()
        self.fingerprint_read()
        self.refreshed_bank()

    def on_train_epoch_start(self) -> None:
        self.trainer.train_dataloader.batch_sampler.set_epoch(self.current_epoch)
        self.refreshed_bank()

    def refreshed_bank(self) -> None:
        if self.refreshed_at == self.global_step:
            return
        started = time.perf_counter()
        refresh_memory(self.joint.model.encoder, self.bank)
        self.refreshed_at = self.global_step
        seconds = time.perf_counter() - started
        self.refresh_seconds += seconds
        self.paused += seconds
        self.speed_mark = None
        print(
            json.dumps(
                {"step": self.global_step, "refresh_seconds": round(seconds, 1)}
            ),
            flush=True,
        )

    @torch.no_grad()
    def frozen_mist(self, batch: dict, draws: torch.Tensor) -> torch.Tensor:
        low, high = FRAGMENT_DROP_RANGE
        intensities = augmented(batch["mist_intensities"].flatten(0, 1)).view_as(
            batch["mist_intensities"]
        )
        intensities = fragment_dropped(
            intensities,
            batch["mist_owners"],
            draws[:, 2] < FRAGMENT_DROP_SHARE,
            low + (high - low) * draws[:, 3],
        )
        size, count, width = batch["mist_tokens"].shape[:3]
        flat = (
            batch["mist_tokens"].flatten(0, 1),
            intensities.flatten(0, 1),
            batch["mist_adducts"].repeat_interleave(count),
        )
        rows = max(1, PREDICT_PAIRS // width**2)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return torch.cat(
                [
                    self.joint.fingerprint(*(v[start : start + rows] for v in flat))[-1]
                    for start in range(0, len(flat[0]), rows)
                ]
            ).view(size, count, -1)

    def losses(
        self, batch: dict, draws: torch.Tensor, mist_final: torch.Tensor
    ) -> dict:
        knn_dropped = draws[:, 0] < KNN_DROPOUT
        modes = torch.where(draws[:, 1] < DROP_MIST_SHARE, DROP_MIST, FULL_UNION)
        encoded = encoder_pass(
            self.joint.model, batch, self.joint.tolerance_ppm, knn_dropped
        )
        scores = encoded.formula.scores(
            batch["candidates"], batch["candidate_valid"], batch["neutral_masses"]
        )
        weights = scores.softmax(dim=1)
        mixed = mixed_mist(
            [mist_final], weights, batch["mist_owners"], batch["mist_shares"]
        )[0]
        has_mist = torch.ones_like(knn_dropped)
        base = base_logits(encoded.logits, mixed, has_mist, modes)
        target = batch["fingerprints"]
        return {
            "base": BASE_WEIGHT * fingerprint_terms(base.sigmoid(), base, target),
            "encoder": ENCODER_WEIGHT
            * fingerprint_terms(encoded.logits.sigmoid(), encoded.logits, target),
            "formula": FORMULA_WEIGHT * encoded.formula.loss(batch, jitter=True),
            "retrieval": self.config.trainer.retrieval_weight * encoded.retrieval,
        }

    def training_step(self, batch: dict, index: int) -> torch.Tensor:
        step = self.global_step
        if step in (TIMING_START, self.steps - 1):
            torch.cuda.synchronize()
            self.marks[step] = (time.perf_counter(), self.paused)
        if step >= TIMING_START and step % SPEED_STEPS == 0:
            now = time.perf_counter()
            if self.speed_mark is not None:
                with (self.cli.output / "speed.txt").open("a") as stream:
                    stream.write(
                        f"{step} {SPEED_STEPS / (now - self.speed_mark):.3f}\n"
                    )
            self.speed_mark = now
        draws = torch.rand(batch["molecules"], 4, device=self.device)
        mist_final = self.frozen_mist(batch, draws)
        losses = self.compiled_losses(batch, draws, mist_final)
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise RuntimeError(
                f"non-finite loss at step {step}: "
                + json.dumps({name: value.item() for name, value in losses.items()})
            )
        if index % LOG_STEPS == 0:
            for name, value in losses.items():
                self.log(f"train/{name}", value.detach(), on_step=True, on_epoch=False)
            self.log(
                "train/loss",
                total.detach(),
                prog_bar=True,
                on_step=True,
                on_epoch=False,
            )
        return total

    @torch.no_grad()
    def apply_l2_sp(self) -> None:
        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        for name, param in self.joint.model.named_parameters():
            if name in self.anchor:
                anchor = self.anchor[name]
                if anchor.device != param.device:
                    anchor = self.anchor[name] = anchor.to(param.device)
                param.add_(anchor.to(dtype=param.dtype) - param, alpha=lr * L2_SP)

    @torch.no_grad()
    def anchor_rms(self) -> float:
        sq, n = 0.0, 0
        for name, param in self.joint.model.named_parameters():
            if name in self.anchor:
                anchor = self.anchor[name].to(device=param.device, dtype=torch.float32)
                sq += float((param.detach().float() - anchor).pow(2).sum())
                n += param.numel()
        return round(math.sqrt(sq / max(n, 1)), 5)

    def optimizer_step(self, *args, **kwargs) -> None:
        super().optimizer_step(*args, **kwargs)
        self.apply_l2_sp()
        self.update_ema()

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ) -> None:
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        norm = torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_CLIP)
        if not torch.isfinite(norm):
            raise RuntimeError(f"non-finite gradient norm at step {self.global_step}")

    def fingerprint_read(self) -> None:
        if not self.cli.epoch_reads or self.cooling or self.read_at == self.global_step:
            return
        started = time.perf_counter()
        backup = self.swap_ema()
        try:
            drift = self.anchor_rms()
            refresh_memory(self.joint.model.encoder, self.bank)
            report, _, _, masked = self.suites.measure(
                self.joint, self.device, READ_ARMS
            )
            fusion = self.joint.model.encoder.predictor.fusion
            fusion_params = {
                "raw_knn": round(float(fusion.raw_knn.detach()), 4),
                "raw_smooth": round(float(fusion.raw_smooth.detach()), 4),
            }
        finally:
            self.restore_raw(backup)
        self.refreshed_at = 0 if self.global_step == 0 else None
        seconds = time.perf_counter() - started
        self.read_seconds += seconds
        self.paused += seconds
        self.speed_mark = None
        b = report["base"]
        score = (
            0.50 * b["novel_coconut"]["cos"]
            + 0.30 * b["bench133"]["cos"]
            + 0.20 * b["novel_other"]["cos"]
        )
        improved = score > self.best
        self.best = max(self.best, score)
        self.stale = 0 if improved else self.stale + 1
        self.read_at = self.global_step
        record = {
            "step": self.global_step,
            "epoch": self.global_step / self.per_epoch,
            "seconds": round(seconds, 1),
            "bank_spectra_masked": masked,
            "score": round(score, 5),
            "best": round(self.best, 5),
            "stale": self.stale,
            "anchor_rms": drift,
            "fusion": fusion_params,
            "arms": report,
        }
        with (self.cli.output / READS).open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        for name in READ_ARMS:
            for part in SUITES:
                print(
                    f"read step {self.global_step} {name:5s} {part:13s} "
                    + json.dumps(report[name][part]),
                    flush=True,
                )
        print(
            json.dumps(
                {
                    "step": self.global_step,
                    "score": round(score, 5),
                    "anchor_rms": drift,
                    "fusion": fusion_params,
                }
            ),
            flush=True,
        )
        if improved:
            self.trainer.save_checkpoint(self.cli.output / "checkpoints" / "best.ckpt")
            backup_save = self.swap_ema()
            try:
                self.trainer.save_checkpoint(
                    self.cli.output / "checkpoints" / "best_ema.ckpt",
                    weights_only=True,
                )
            finally:
                self.restore_raw(backup_save)
            print(
                json.dumps({"best_step": self.global_step, "score": round(score, 5)}),
                flush=True,
            )
        elif self.stale >= PATIENCE:
            self.trainer.should_stop = True
            print(json.dumps({"early_stop": self.global_step}), flush=True)

    def on_train_epoch_end(self) -> None:
        self.fingerprint_read()

    def on_train_end(self) -> None:
        self.fingerprint_read()
        start, stop = self.marks.get(TIMING_START), self.marks.get(self.steps - 1)
        timing = {
            "steps": self.trainer.global_step,
            "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
            "refresh_seconds": self.refresh_seconds,
            "read_seconds": self.read_seconds,
        }
        if start is not None and stop is not None:
            timing["ms_per_step_after_warmup"] = (
                1000
                * (stop[0] - start[0] - (stop[1] - start[1]))
                / (self.steps - 1 - TIMING_START)
            )
        (self.cli.output / "timing.json").write_text(json.dumps(timing, indent=2))
        print(json.dumps(timing, indent=2), flush=True)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        state = checkpoint["state_dict"]
        checkpoint["state_dict"] = {
            name: value
            for name, value in state.items()
            if not name.endswith(REBUILT_BUFFERS)
        }
        checkpoint["fingerprint_settings"] = self.joint.fingerprint.settings
        checkpoint["hyper_parameters"] = {"config": self.config.model_dump(mode="json")}
        checkpoint["retrieval_only"] = True
        checkpoint[STATE] = {
            "best": self.best,
            "stale": self.stale,
            "read_at": self.read_at,
        }
        checkpoint[EMA] = {name: val.cpu() for name, val in self.ema.items()}

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        if (
            "fingerprint_settings" in checkpoint
            and checkpoint["fingerprint_settings"] != self.joint.fingerprint.settings
        ):
            raise ValueError("checkpoint fingerprint_settings differ from loaded MIST")
        if self.cli.mist is not None:
            for name in list(checkpoint["state_dict"]):
                if name.startswith("joint.fingerprint."):
                    del checkpoint["state_dict"][name]
            for name, value in self.state_dict().items():
                if name.startswith("joint.fingerprint."):
                    checkpoint["state_dict"][name] = value
        if not self.cooling and STATE in checkpoint:
            state = checkpoint[STATE]
            self.best, self.stale, self.read_at = (
                state["best"],
                state["stale"],
                state["read_at"],
            )
        if EMA not in checkpoint:
            raise ValueError("checkpoint missing EMA state")
        self.ema = {name: val.float().clone() for name, val in checkpoint[EMA].items()}
        checkpoint["state_dict"] |= {
            name: value
            for name, value in self.state_dict().items()
            if name.endswith(REBUILT_BUFFERS)
        }

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            [p for p in self.joint.model.parameters() if p.requires_grad],
            lr=ENCODER_LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            fused=True,
        )
        if self.cooldown_state is not None:
            resumed_optimizer(optimizer, self.cooldown_state)
            scheduler = linear_decay(optimizer, self.steps)
        else:
            scheduler = constant_schedule(optimizer, WARMUP_STEPS)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def run(cli: FpMaxCLI) -> None:
    configure_process(cli.threads)
    L.seed_everything(cli.seed, workers=True)
    config = checkpoint_config(cli.joint / CHECKPOINT)
    if config.validation.fold != 0:
        raise ValueError(
            f"train_fp_max.py requires fold 0, got {config.validation.fold}"
        )
    if config.model.cross_own:
        raise ValueError("train_fp_max.py requires native cross_own=False checkpoint")
    config = config.model_copy(
        update={
            "trainer": config.trainer.model_copy(update={"num_workers": cli.workers})
        }
    )
    require_inputs(
        cli.annotations, config.spectra_dir, config.roles_dir, config.multiplex_dir
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    cooling = cli.cooldown_from is not None
    if cooling and cli.resume is not None:
        raise ValueError("--cooldown-from does not mix with --resume")
    suites = FpSuites(config)
    rows, leaks = leak_free(
        training_rows(config, cli.annotations), config, suites.banned
    )
    dataset = FpMaxDataset(rows, config, cli.annotations)
    loader = data_loader(dataset, config, training=True)
    per_epoch = len(loader)
    planned = (
        cooldown_steps(per_epoch, COOLDOWN_FRACTION)
        if cooling
        else MAX_EPOCHS * per_epoch
    )
    steps = min(cli.steps or planned, planned)
    shares = drawn_shares(dataset, loader.batch_sampler)
    stats = {
        "leak_check": leaks
        | {
            "banned_blocks": len(suites.banned),
            "bank_excluded_structures": suites.excluded.height,
        },
        "shares": shares,
        "batches_per_pass": per_epoch,
        "planned_steps": planned,
        "steps": steps,
        "settings": cli.model_dump(mode="json"),
    }
    module = FpMaxModule(cli, config, steps, per_epoch)
    if getattr(module.joint.model, "formula_chain", None) is None:
        raise ValueError("train_fp_max.py requires a FormulaChain encoder")
    module.suites = suites
    stats["load_report"] = module.load_report
    if module.load_report["unmatched"] or stats["leak_check"]["remaining_overlap"]:
        raise ValueError("unmatched weights or leaked rows")
    done = 0
    if cooling:
        module.cooldown_state, module.branch_step = cooldown_start(
            module, cli.cooldown_from
        )
        stats["cooldown_from"] = {
            "path": str(cli.cooldown_from),
            "step": module.branch_step,
        }
    if cli.resume is not None:
        if cli.resume.name == "best.ckpt":
            raise ValueError("resume from last.ckpt or step-*.ckpt, not best.ckpt")
        saved = torch.load(
            cli.resume, map_location="cpu", weights_only=False, mmap=True
        )
        if "optimizer_states" not in saved:
            raise ValueError("--resume needs a full checkpoint")
        done = int(saved["global_step"])
        del saved
        stats["resumed_at"] = done
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}), flush=True)
    loader = DataLoader(
        dataset,
        batch_sampler=EpochSampler(
            loader.batch_sampler,
            cli.seed + COOLDOWN_SEED if cooling else cli.seed,
            done // per_epoch,
            done % per_epoch,
        ),
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
        persistent_workers=loader.persistent_workers,
        pin_memory=loader.pin_memory,
    )
    checkpoints = ModelCheckpoint(
        dirpath=cli.output / "checkpoints",
        filename="step-{step}",
        every_n_train_steps=per_epoch,
        save_top_k=-1,
        save_last="link",
        auto_insert_metric_name=False,
    )
    trainer = run_trainer(
        cli.output,
        config.trainer.precision,
        -(-steps // per_epoch),
        [checkpoints],
        max_steps=steps,
        accelerator="gpu",
        devices=1,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
    )
    trainer.fit(module, loader, ckpt_path=cli.resume)
    if cli.steps is not None:
        backup = module.swap_ema()
        try:
            trainer.save_checkpoint(
                cli.output / "checkpoints" / f"step-{steps}-ema.ckpt", weights_only=True
            )
        finally:
            module.restore_raw(backup)
    if cooling:
        backup = module.swap_ema()
        try:
            trainer.save_checkpoint(
                cli.output / "checkpoints" / "final_cooldown.ckpt", weights_only=True
            )
        finally:
            module.restore_raw(backup)


if __name__ == "__main__":
    CliApp.run(FpMaxCLI)
