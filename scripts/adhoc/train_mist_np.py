import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
from enveda_casmi.modular.fp_union import (
    base_logits,
    dual_space,
    mist_states,
    molecule_slice,
)
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Sampler

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import RULE_VERSIONS, load_config
from enveda_casmi.data.dataset import FINGERPRINTS, SIDE_STRUCTURES
from enveda_casmi.mist.model import Mist
from enveda_casmi.modular.joint import JointModel, load_memory
from enveda_casmi.provenance import manifest_rule_version, require_inputs
from enveda_casmi.training.lightning import (
    HOLD_OUT_ROLE,
    LABELLED_SOURCE,
    natural_product_structures,
)
from enveda_casmi.training.runs import configure_process
from enveda_casmi.training.splits import fold_blocks, fold_role_table

sys.path.insert(0, str(Path(__file__).parent))
from eval_fp_max import (
    MIST_BATCH,
    MIST_BLOCK,
    SUITES,
    Encoded,
    FpSuites,
    checkpoint_config,
    static_arm,
)
from finetune_mist import (
    AnnotatedBatches,
    cosine_distance,
    unpacked,
    validate_manifest_fold,
)

RELEASED = Path("data/external/mist/mist_msg_aug.ckpt")
JOINT = Path("outputs/kaggle/joint-definitive-fold0/dataset")
ANNOTATIONS = Path("outputs/experiments/fp-max/caches/mist-annot-f0-64")
MERGED = 16
FRAGMENTS = 64
PER_GROUP = 4
BATCH_SIZE = 256
MICRO_BATCH = 128
LEARNING_RATE = 8e-5
MIN_LR_RATIO = 0.05
WARMUP = 500
WEIGHT_DECAY = 0.0
L2_SP_BACKBONE = 1.0
L2_SP_HEAD = 0.15
BACKBONE_PREFIXES = ("tokens.", "pairs.", "layers.", "kinds.")
DROPOUT = 0.15
EMA_DECAY = 0.998
GRADIENT_CLIP = 5.0
MAX_PASSES = 12
PATIENCE = 5
NP_LOSS_WEIGHT = 1.30
E180_LOSS_WEIGHT = 1.0
N_FREE_LOSS_FACTOR = 1.20
LOSS_WEIGHT_RANGE = (1.0, 1.56)
SINGLE_SPECTRUM_SHARE = 0.30
SPECTRUM_PROBABILITY = 0.70
INTENSITY_JITTER = 0.20
PEAK_DROP = 0.20
COSINE_WEIGHT = 1.0
TANIMOTO_WEIGHT = 0.25
BCE_WEIGHT = 0.75
ITERATIVE_WEIGHT = 0.4
BCE_LOW = 1e-15
BCE_HIGH = 1.0 - 1e-7
NITROGEN = 2
E180 = "enveda-180"
READS = "mist-reads.jsonl"
STATE = "mist_np_state"
EMA = "mist_np_ema"


class MistNpCLI(CLISettings):
    model_config = describe(
        "Fresh fold-0 standalone MIST fine-tune from released mist_msg_aug.ckpt "
        "upgraded via Mist.with_cross_residuals() (43k DepthMixer params, merged-64, "
        "rule v2, dropout 0.15, decoupled L2-SP toward init at 1.0 backbone / 0.15 "
        "head+mixers, EMA 0.998, cosine LR 8e-5 -> 4e-6 over 12 passes) with "
        "leak-free filtering against fold-0 hold-out, bench-main, bench-ead-confirm "
        "and bench133 across labelled and multiplex side structures. Uniform 1.0x "
        "structure passes with balanced per-sample loss weighting (NP 1.30, N-free "
        "x1.20, e180 1.0, clamped [1.0, 1.56]), 30% stochastic single-spectrum "
        "subsampling + 70% merged-16, peak drop 0.20 on 70% of inputs, and calibrated "
        "fp32 loss (1.0 cosine + 0.25 soft Tanimoto + 0.75 probability BCE + 0.4 "
        "iterative). Evaluates EMA weights on strict-bank eval_fp_max suites every "
        "pass into mist-reads.jsonl, saving best.ckpt and Mist.load-ready "
        "best_ema.ckpt on 0.45*novel_coconut + 0.30*bench133 + 0.25*novel_other MIST "
        "cosine"
    )

    released: Path = Field(
        default=RELEASED, description="Released MIST checkpoint (mist_msg_aug.ckpt)"
    )
    annotations: Path = Field(
        default=ANNOTATIONS, description="Fold-0 64-fragment MIST annotation cache"
    )
    joint: Path = Field(
        default=JOINT, description="Exported fold-0 joint folder for cached eval lists"
    )
    output: Path = Field(description="Run directory to write")
    config: Path = Field(
        default=Path("configs/baseline.yaml"), description="Experiment YAML config"
    )
    passes: int = Field(default=MAX_PASSES, description="Maximum passes")
    steps: int | None = Field(
        default=None, description="Stop after this many steps (smoke/profiling)"
    )
    resume: Path | None = Field(
        default=None, description="Full checkpoint to resume from"
    )
    workers: int = Field(default=4, description="Loader workers")
    seed: int = Field(default=20261209, description="Seed")
    threads: int = Field(default=4, description="Torch CPU threads")
    fold: int = Field(
        default=0, ge=0, description="Validation fold held out (0..fold_count-1)"
    )

    def cli_cmd(self) -> None:
        run(self)


def augment_strong(intensities: torch.Tensor) -> torch.Tensor:
    fragments = intensities > 0
    fragments[:, 0] = False
    chosen = torch.rand(len(intensities), 1, device=intensities.device)
    chosen = fragments & (chosen < SPECTRUM_PROBABILITY)
    jitter = torch.exp(torch.randn_like(intensities) * INTENSITY_JITTER)
    values = torch.where(chosen, intensities * jitter, intensities)
    top = torch.where(fragments, values, 0.0).amax(dim=1, keepdim=True)
    values = torch.where(chosen, values / top.clamp_min(1e-8), values)
    dropped = chosen & (torch.rand_like(intensities) < PEAK_DROP)
    return torch.where(dropped, 0.0, values)


def weighted_calibrated_loss(
    outputs: list[torch.Tensor],
    target: torch.Tensor,
    sample_weight: torch.Tensor,
    w_sum: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    final = outputs[-1].float()
    cos = cosine_distance(final, target)
    intersection = (final * target).sum(dim=-1)
    union = (final + target - final * target).sum(dim=-1)
    tanimoto = 1 - intersection / union.clamp_min(1e-8)
    clipped = final.clamp(BCE_LOW, BCE_HIGH)
    bce_row = -(target * clipped.log() + (1.0 - target) * (1.0 - clipped).log()).mean(
        dim=-1
    )
    iterative = sum(
        cosine_distance(
            part.float(),
            target.view(len(target), -1, part.shape[-1]).amax(dim=1),
        )
        for part in outputs[:-1]
    )
    per_row = (
        COSINE_WEIGHT * cos
        + TANIMOTO_WEIGHT * tanimoto
        + BCE_WEIGHT * bce_row
        + ITERATIVE_WEIGHT * iterative
    )
    w = sample_weight.float()
    denom = w.sum().clamp_min(1e-8) if w_sum is None else w_sum
    total = (per_row * w).sum() / denom
    return total, bce_row.mean()


def leak_free_rows(
    annotations: Path, config, suites: FpSuites, fold: int
) -> tuple[pl.DataFrame, dict]:
    rows = pl.read_parquet(annotations / "rows.parquet")
    roles_all = fold_role_table(config, fold)
    roles = roles_all.filter(pl.col("source") == LABELLED_SOURCE)
    labelled_count = roles.height
    held_ids = roles.filter(pl.col("role") == HOLD_OUT_ROLE)["structure"]
    held_overlap = rows.filter(
        pl.col("structure").is_in(held_ids.cast(rows["structure"].dtype).implode())
    ).height
    if held_overlap:
        raise ValueError(f"{annotations} overlaps fold-{fold} hold-out on {held_overlap}")
    side_table = pl.read_parquet(
        config.multiplex_dir / SIDE_STRUCTURES / "structures.parquet",
        columns=["structure", "metric_key"],
    ).with_columns(
        (pl.col("structure").cast(rows["structure"].dtype) + labelled_count).alias(
            "structure"
        )
    )
    banned_series = pl.Series(sorted(suites.banned)).implode()
    side_excluded = side_table.filter(
        pl.col("metric_key").str.slice(0, 14).is_in(banned_series)
    )["structure"]
    excluded = pl.concat(
        [
            suites.excluded["structure"].cast(rows["structure"].dtype),
            side_excluded,
        ]
    ).unique()
    dropped = rows.filter(pl.col("structure").is_in(excluded.implode()))
    kept = rows.filter(~pl.col("structure").is_in(excluded.implode()))
    kept_structs = kept.select("structure").unique()
    kept_roles = roles.join(
        kept_structs.cast({"structure": roles["structure"].dtype}), on="structure"
    )
    kept_side = side_table.join(kept_structs, on="structure")
    fold_held_blocks = set(
        fold_blocks(roles_all.filter(pl.col("role") == HOLD_OUT_ROLE)).to_list()
    )
    fold_block_overlap = int(fold_blocks(kept_roles).is_in(fold_held_blocks).sum()) + int(
        kept_side["metric_key"].str.slice(0, 14).is_in(fold_held_blocks).sum()
    )
    if fold_block_overlap:
        raise ValueError(
            f"leaked {fold_block_overlap} fold-{fold} hold-out blocks after filtering"
        )
    remaining_blocks = int(fold_blocks(kept_roles).is_in(suites.banned).sum()) + int(
        kept_side["metric_key"].str.slice(0, 14).is_in(suites.banned).sum()
    )
    if remaining_blocks:
        raise ValueError(f"leaked {remaining_blocks} banned blocks after filtering")
    tokens = np.load(annotations / "tokens.npy", mmap_mode="r")
    n_free = tokens[kept["position"].to_numpy(), 0, NITROGEN] == 0
    np_ids = natural_product_structures(config).cast(kept["structure"].dtype).implode()
    kept = kept.with_columns(
        is_np=pl.col("structure").is_in(np_ids),
        n_free=pl.Series(n_free),
    )
    stats = {
        "dropped_spectra": dropped.height,
        "dropped_structures": int(dropped["structure"].n_unique()),
        "kept_spectra": kept.height,
        "kept_structures": int(kept["structure"].n_unique()),
        "side_structures_checked": int(kept_side.height),
        "remaining_block_overlap": remaining_blocks,
    }
    return kept, stats


def build_weight_lut(rows: pl.DataFrame) -> np.ndarray:
    table = (
        rows.group_by("structure")
        .agg(
            is_np=pl.col("is_np").first(),
            n_free=pl.col("n_free").first(),
            e180_only=(pl.col("ingest_lib") == E180).all(),
        )
        .sort("structure")
    )
    ids = table["structure"].to_numpy()
    is_np = table["is_np"].to_numpy()
    n_free = table["n_free"].to_numpy()
    e180 = table["e180_only"].to_numpy()
    base = np.where(is_np, NP_LOSS_WEIGHT, np.where(e180, E180_LOSS_WEIGHT, 1.0))
    weights = np.clip(
        base * np.where(n_free, N_FREE_LOSS_FACTOR, 1.0), *LOSS_WEIGHT_RANGE
    ).astype(np.float32)
    lut = np.ones(int(ids.max()) + 1, dtype=np.float32)
    lut[ids] = weights
    return lut


def pass_batches(
    rows: pl.DataFrame, weight_lut: np.ndarray, seed: int
) -> tuple[list[np.ndarray], dict]:
    capped = rows.filter(
        pl.int_range(pl.len()).shuffle(seed=seed).over("structure", "adduct_id", "band")
        < PER_GROUP
    )
    random = np.random.default_rng(seed)
    shuffled = capped.select(
        "position", "structure", "adduct_id", "is_np", "n_free", "ingest_lib"
    ).with_columns(order=pl.Series(random.permutation(capped.height)))
    grouped = (
        shuffled.sort("order")
        .with_columns(
            slot=pl.int_range(pl.len()).over("structure", "adduct_id") // MERGED
        )
        .group_by("structure", "adduct_id", "slot")
        .agg(
            pl.col("position"),
            is_np=pl.col("is_np").first(),
            n_free=pl.col("n_free").first(),
            is_e180=(pl.col("ingest_lib") == E180).all(),
        )
        .sort("structure", "adduct_id", "slot")
    )
    groups = grouped["position"].to_list()
    single_flags = random.random(len(groups)) < SINGLE_SPECTRUM_SHARE
    selected = []
    single_count = 0
    for group, single in zip(groups, single_flags, strict=True):
        if single and len(group) > 1:
            selected.append([group[int(random.integers(len(group)))]])
            single_count += 1
        else:
            if len(group) == 1:
                single_count += 1
            selected.append(group)
    perm = random.permutation(len(selected))
    selected = [selected[i] for i in perm]
    batches = []
    for start in range(0, len(selected) - BATCH_SIZE + 1, BATCH_SIZE):
        chosen = selected[start : start + BATCH_SIZE]
        batches.append(
            np.stack(
                [
                    np.concatenate(chosen),
                    np.repeat(np.arange(BATCH_SIZE), [len(g) for g in chosen]),
                ]
            )
        )
    total = max(grouped.height, 1)
    is_np_arr = grouped["is_np"].to_numpy()
    n_free_arr = grouped["n_free"].to_numpy()
    is_e180_arr = grouped["is_e180"].to_numpy()
    w = weight_lut[grouped["structure"].to_numpy()]
    wsum = float(w.sum())
    shares = {
        "units": grouped.height,
        "batches": len(batches),
        "raw_np_share": round(float(is_np_arr.mean()), 4),
        "raw_n_free_share": round(float(n_free_arr.mean()), 4),
        "weighted_np_share": round(float(w[is_np_arr].sum() / wsum), 4),
        "weighted_n_free_share": round(float(w[n_free_arr].sum() / wsum), 4),
        "weighted_e180_non_np_share": round(
            float(w[~is_np_arr & is_e180_arr].sum() / wsum), 4
        ),
        "single_spectrum_share": round(single_count / total, 4),
    }
    return batches, shares


class WeightedMistBatches(AnnotatedBatches):
    def __init__(self, batches: list[np.ndarray], sources, merge: int, weight_lut):
        super().__init__(batches, sources, merge, None, None, None)
        self.weight_lut = weight_lut

    def __getitem__(self, index: int) -> dict:
        found = super().__getitem__(index)
        positions, owners = self.batches[index]
        order = np.argsort(positions, kind="stable")
        chosen = positions[order]
        first = np.unique(owners[order], return_index=True)[1]
        found["weight"] = torch.from_numpy(
            self.weight_lut[self.structures[0][chosen[first]]].copy()
        )
        return found


class PassSampler(Sampler[int]):
    def __init__(self, per_pass: int, total: int, start_epoch: int = 0):
        self.per_pass = per_pass
        self.total = total
        self.epoch = start_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        start = self.epoch * self.per_pass
        return max(0, min(self.per_pass, self.total - start))

    def __iter__(self):
        start = self.epoch * self.per_pass
        stop = min(start + self.per_pass, self.total)
        return iter(range(start, stop))


def cosine_warmup_schedule(
    optimizer: torch.optim.Optimizer, warmup: int, total: int
) -> torch.optim.lr_scheduler.LRScheduler:
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        progress = min(1.0, (step - warmup) / max(total - warmup, 1))
        return MIN_LR_RATIO + 0.5 * (1.0 - MIN_LR_RATIO) * (
            1.0 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def cached_encoder_eval(
    joint_dir: Path, suites: FpSuites, device: torch.device
) -> tuple[Encoded, int]:
    path = joint_dir / "joint.pt"
    config = checkpoint_config(path)
    joint = JointModel.load(path, config, False)
    joint.model.denoiser = None
    joint.model.diffusion = None
    joint.to(device).eval()
    load_memory(joint, joint_dir, path, device)
    encoded, masked = suites.masked_encoded(joint, device)
    encoded = Encoded(
        encoded.lists,
        encoded.encoder_logits.cpu(),
        encoded.mist.cpu(),
        encoded.has_mist.cpu(),
        encoded.context.cpu(),
        encoded.formula.cpu(),
    )
    del joint
    torch.cuda.empty_cache()
    return encoded, masked


def sp_rate(name: str) -> float:
    return L2_SP_BACKBONE if name.startswith(BACKBONE_PREFIXES) else L2_SP_HEAD


class MistNpModule(L.LightningModule):
    def __init__(self, cli: MistNpCLI, steps: int, per_pass: int):
        super().__init__()
        self.automatic_optimization = False
        self.cli = cli
        self.steps = steps
        self.per_pass = per_pass
        base = Mist.released(
            cli.released,
            torch.device("cpu"),
            merged=True,
            merged_fragments=FRAGMENTS,
            annotation_rule_version=manifest_rule_version(cli.annotations),
        )
        base.settings["dropout"] = DROPOUT
        self.model = base.with_cross_residuals().train()
        self.anchor = {
            name: (
                torch.zeros_like(param, dtype=torch.float32)
                if name.startswith("mixers.") and param.ndim == 1
                else param.detach().float().clone()
            )
            for name, param in self.model.named_parameters()
            if param.requires_grad and (param.ndim >= 2 or name.startswith("mixers."))
        }
        self.ema = {
            name: param.detach().float().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        self.suites = None
        self.cached = None
        self.masked = 0
        self.best = -1.0
        self.stale = 0
        self.read_at = None
        self.started = None
        self.read_seconds = 0.0

    def sync_reads(self) -> None:
        if self.cli.resume is None:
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
        decay = min(EMA_DECAY, (1.0 + self.global_step) / (10.0 + self.global_step))
        for name, param in self.model.named_parameters():
            if name in self.ema:
                target = self.ema[name]
                if target.device != param.device:
                    target = self.ema[name] = target.to(param.device)
                target.mul_(decay).add_(param.detach().float(), alpha=1.0 - decay)

    @torch.no_grad()
    def swap_ema(self) -> dict:
        backup = {}
        for name, param in self.model.named_parameters():
            if name in self.ema:
                backup[name] = param.detach().clone()
                param.copy_(self.ema[name].to(device=param.device, dtype=param.dtype))
        return backup

    @torch.no_grad()
    def restore_raw(self, backup: dict) -> None:
        for name, param in self.model.named_parameters():
            if name in backup:
                param.copy_(backup[name])

    def on_train_start(self) -> None:
        self.started = time.perf_counter()
        self.sync_reads()
        self.cached, self.masked = cached_encoder_eval(
            self.cli.joint, self.suites, self.device
        )
        self.mist_read()

    def on_train_epoch_start(self) -> None:
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)

    def training_step(self, batch: dict, index: int) -> None:
        opt = self.optimizers()
        sched = self.lr_schedulers()
        opt.zero_grad(set_to_none=True)
        forms = batch["forms"]
        intensities = batch["intensities"]
        adducts = batch["adducts"]
        targets = unpacked(batch["targets"])
        weights = batch["weight"]
        w_sum = weights.float().sum().clamp_min(1e-8)
        total_loss = 0.0
        total_bce = 0.0
        n = len(forms)
        for start in range(0, n, MICRO_BATCH):
            stop = min(start + MICRO_BATCH, n)
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                outputs = self.model(
                    forms[start:stop],
                    augment_strong(intensities[start:stop]),
                    adducts[start:stop],
                )
                part_loss, part_bce = weighted_calibrated_loss(
                    outputs, targets[start:stop], weights[start:stop], w_sum
                )
            if not torch.isfinite(part_loss):
                raise RuntimeError(f"non-finite loss at step {self.global_step}")
            self.manual_backward(part_loss)
            total_loss += float(part_loss.detach())
            total_bce += float(part_bce.detach()) * (stop - start) / n
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRADIENT_CLIP)
        if not torch.isfinite(norm):
            raise RuntimeError(f"non-finite gradient norm at step {self.global_step}")
        opt.step()
        self.apply_l2_sp()
        sched.step()
        self.update_ema()
        if index % 50 == 0:
            self.log("train/loss", total_loss, prog_bar=True)
            self.log("train/bce", total_bce)

    @torch.no_grad()
    def apply_l2_sp(self) -> None:
        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        for name, param in self.model.named_parameters():
            if name in self.anchor:
                anchor = self.anchor[name]
                if anchor.device != param.device:
                    anchor = self.anchor[name] = anchor.to(param.device)
                param.add_(
                    anchor.to(dtype=param.dtype) - param, alpha=lr * sp_rate(name)
                )

    @torch.no_grad()
    def anchor_rms(self) -> dict[str, float]:
        bb_sq, bb_n, hd_sq, hd_n, mx_sq, mx_n = 0.0, 0, 0.0, 0, 0.0, 0
        for name, param in self.model.named_parameters():
            if name in self.anchor:
                anchor = self.anchor[name].to(device=param.device, dtype=torch.float32)
                sq = float((param.detach().float() - anchor).pow(2).sum())
                if name.startswith(BACKBONE_PREFIXES):
                    bb_sq += sq
                    bb_n += param.numel()
                elif name.startswith("mixers."):
                    mx_sq += sq
                    mx_n += param.numel()
                else:
                    hd_sq += sq
                    hd_n += param.numel()
        return {
            "backbone": round(math.sqrt(bb_sq / max(bb_n, 1)), 5),
            "head": round(math.sqrt(hd_sq / max(hd_n, 1)), 5),
            "mixers": round(math.sqrt(mx_sq / max(mx_n, 1)), 5),
        }

    def optimizer_step(self, *args, **kwargs) -> None:
        super().optimizer_step(*args, **kwargs)
        self.apply_l2_sp()
        self.update_ema()

    def on_train_epoch_end(self) -> None:
        self.mist_read()

    @torch.no_grad()
    def mist_read(self) -> None:
        if self.read_at == self.global_step:
            return
        started = time.perf_counter()
        was_training = self.model.training
        backup = self.swap_ema()
        self.model.eval()
        try:
            drift = self.anchor_rms()
            parts = []
            for start in range(0, len(self.suites.positions), MIST_BLOCK):
                stop = min(start + MIST_BLOCK, len(self.suites.positions))
                parts.append(
                    mist_states(
                        self.model,
                        molecule_slice(self.suites.grouped, start, stop),
                        self.cached.lists[start:stop],
                        MIST_BATCH,
                        self.device,
                    )
                )
            mist_probs = torch.from_numpy(
                np.concatenate([part.probabilities for part in parts])
            ).to(self.device)
            has_mist = torch.from_numpy(
                np.concatenate([part.has_mist for part in parts])
            ).to(self.device)
            enc_logits = self.cached.encoder_logits.to(self.device)
            enc_probs = enc_logits.float().sigmoid()
            mist_filled = torch.where(has_mist[:, None], mist_probs.float(), enc_probs)
            blend = torch.where(
                has_mist[:, None], 0.5 * enc_probs + 0.5 * mist_probs.float(), enc_probs
            )
            base = base_logits(enc_logits, mist_probs, has_mist).sigmoid()
            raw_dual = torch.where(
                has_mist[:, None],
                dual_space(
                    enc_logits.float(),
                    torch.logit(mist_probs.float().clamp(1e-4, 1 - 1e-4)),
                    0.60,
                    0.25,
                ).sigmoid(),
                enc_probs,
            )
            encoded_now = Encoded(
                self.cached.lists,
                enc_logits,
                mist_probs,
                has_mist,
                self.cached.context.to(self.device),
                self.cached.formula.to(self.device),
            )
            static, static_params = static_arm(self.suites, encoded_now)
            arms = {
                "mist": self.suites.report(mist_filled, self.cached.lists),
                "blend": self.suites.report(blend, self.cached.lists),
                "base": self.suites.report(base, self.cached.lists),
                "raw_dual": self.suites.report(raw_dual, self.cached.lists),
                "static": self.suites.report(static, self.cached.lists),
            }
        finally:
            self.restore_raw(backup)
            self.model.train(was_training)
            torch.cuda.empty_cache()
        seconds = time.perf_counter() - started
        self.read_seconds += seconds
        self.read_at = self.global_step
        m = arms["mist"]
        score = (
            0.45 * m["novel_coconut"]["cos"]
            + 0.30 * m["bench133"]["cos"]
            + 0.25 * m["novel_other"]["cos"]
        )
        improved = score > self.best
        self.best = max(self.best, score)
        self.stale = 0 if improved else self.stale + 1
        record = {
            "step": self.global_step,
            "pass": round(self.global_step / self.per_pass, 2),
            "seconds": round(seconds, 1),
            "score": round(score, 5),
            "best": round(self.best, 5),
            "stale": self.stale,
            "anchor_rms": drift,
            "static_params": static_params["full"],
            "arms": arms,
        }
        with (self.cli.output / READS).open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        for name in ("mist", "raw_dual", "static"):
            for part in SUITES:
                print(
                    f"read step {self.global_step} {name:8s} {part:13s} "
                    + json.dumps(arms[name][part]),
                    flush=True,
                )
        print(
            json.dumps(
                {
                    "step": self.global_step,
                    "score": round(score, 5),
                    "mist_out86": m["bench133/out86_tz"]["cos"],
                    "mist_nfree": m["novel_coconut/N_free"]["cos"],
                    "static_full": [round(x, 4) for x in static_params["full"]],
                }
            ),
            flush=True,
        )
        if improved and self.global_step > 0:
            self.trainer.save_checkpoint(
                self.cli.output / "checkpoints" / "best.ckpt",
                weights_only=True,
            )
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
        elif self.global_step > 0 and self.stale >= PATIENCE:
            self.trainer.should_stop = True
            print(json.dumps({"early_stop": self.global_step}), flush=True)

    def on_train_end(self) -> None:
        self.mist_read()
        backup = self.swap_ema()
        try:
            self.trainer.save_checkpoint(
                self.cli.output / "checkpoints" / "final_ema.ckpt",
                weights_only=True,
            )
        finally:
            self.restore_raw(backup)
        elapsed = time.perf_counter() - self.started
        steps = self.trainer.global_step
        train_seconds = max(elapsed - self.read_seconds, 1e-3)
        timing = {
            "steps": steps,
            "seconds": round(elapsed, 2),
            "read_seconds": round(self.read_seconds, 2),
            "ms_per_step": round(1000 * train_seconds / max(steps, 1), 1),
            "peak_cuda_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        (self.cli.output / "timing.json").write_text(json.dumps(timing, indent=2))
        print(json.dumps(timing, indent=2), flush=True)

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ) -> None:
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRADIENT_CLIP)
        if not torch.isfinite(norm):
            raise RuntimeError(f"non-finite gradient norm at step {self.global_step}")

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["mist"] = self.model.checkpoint()
        checkpoint[STATE] = {
            "best": self.best,
            "stale": self.stale,
            "read_at": self.read_at,
        }
        checkpoint[EMA] = {name: val.cpu() for name, val in self.ema.items()}

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        settings = checkpoint["mist"]["settings"]
        trained = settings.get("annotation_rule_version", 1)
        if trained != self.model.settings["annotation_rule_version"]:
            raise ValueError(
                f"annotation rule mismatch: {trained} vs "
                f"{self.model.settings['annotation_rule_version']}"
            )
        if (
            settings.get("cross_residuals", False)
            != self.model.settings["cross_residuals"]
        ):
            raise ValueError("checkpoint cross_residuals differs from model")
        if STATE in checkpoint:
            state = checkpoint[STATE]
            self.best = state["best"]
            self.stale = state["stale"]
            self.read_at = state["read_at"]
        if EMA not in checkpoint:
            raise ValueError("checkpoint missing EMA state")
        self.ema = {name: val.float().clone() for name, val in checkpoint[EMA].items()}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            fused=True,
        )
        scheduler = cosine_warmup_schedule(optimizer, WARMUP, self.steps)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def run(cli: MistNpCLI) -> None:
    configure_process(cli.threads)
    L.seed_everything(cli.seed, workers=True)
    config = load_config(cli.config)
    joint_cfg = checkpoint_config(cli.joint / "joint.pt")
    if joint_cfg.validation.fold != cli.fold:
        raise ValueError(
            f"{cli.joint} was trained for fold {joint_cfg.validation.fold}, not {cli.fold}"
        )
    validate_manifest_fold(cli.annotations, cli.fold)
    if manifest_rule_version(cli.annotations) != RULE_VERSIONS["mist-annotations"]:
        raise ValueError("annotation cache rule version mismatch")
    require_inputs(cli.annotations, config.roles_dir, config.multiplex_dir)
    cli.output.mkdir(parents=True, exist_ok=True)
    suites = FpSuites(config, fold=cli.fold)
    rows, leak_stats = leak_free_rows(cli.annotations, config, suites, cli.fold)
    weight_lut = build_weight_lut(rows)
    pass_list = []
    shares = None
    for index in range(cli.passes):
        found, current_shares = pass_batches(rows, weight_lut, cli.seed + index)
        pass_list.append(found)
        if shares is None:
            shares = current_shares
    per_pass = min(len(part) for part in pass_list)
    planned = cli.passes * per_pass
    steps = min(cli.steps or planned, planned)
    batches = [batch for part in pass_list for batch in part[:per_pass]][:steps]
    done = 0
    if cli.resume is not None:
        saved = torch.load(
            cli.resume, map_location="cpu", weights_only=False, mmap=True
        )
        if "optimizer_states" not in saved:
            raise ValueError("--resume needs a full checkpoint")
        done = int(saved["global_step"])
        del saved
    stats = {
        "fold": cli.fold,
        "leak_check": leak_stats,
        "shares": shares,
        "batches_per_pass": per_pass,
        "planned_steps": planned,
        "steps": steps,
        "resumed_at": done,
        "recipe": {
            "cross_residuals": True,
            "dropout": DROPOUT,
            "lr": LEARNING_RATE,
            "l2_sp_backbone": L2_SP_BACKBONE,
            "l2_sp_head": L2_SP_HEAD,
            "ema_decay": EMA_DECAY,
            "np_loss_weight": NP_LOSS_WEIGHT,
            "e180_loss_weight": E180_LOSS_WEIGHT,
            "n_free_loss_factor": N_FREE_LOSS_FACTOR,
            "loss_weight_range": list(LOSS_WEIGHT_RANGE),
            "bce_weight": BCE_WEIGHT,
            "patience": PATIENCE,
        },
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}), flush=True)
    module = MistNpModule(cli, steps, per_pass)
    module.suites = suites
    dataset = WeightedMistBatches(
        batches,
        [(cli.annotations, cli.annotations / FINGERPRINTS)],
        FRAGMENTS,
        weight_lut,
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        sampler=PassSampler(per_pass, len(batches), done // per_pass),
        num_workers=cli.workers,
        persistent_workers=cli.workers > 0,
        prefetch_factor=2 if cli.workers else None,
        pin_memory=True,
    )
    checkpoints = ModelCheckpoint(
        dirpath=cli.output / "checkpoints",
        filename="step-{step}",
        every_n_train_steps=per_pass,
        save_top_k=-1,
        save_last="link",
        auto_insert_metric_name=False,
    )
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        max_steps=steps,
        max_epochs=-(-steps // per_pass),
        logger=CSVLogger(cli.output, name="metrics", version=""),
        callbacks=[checkpoints, LearningRateMonitor("step")],
        log_every_n_steps=50,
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


if __name__ == "__main__":
    CliApp.run(MistNpCLI)
