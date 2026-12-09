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
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Sampler

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import RULE_VERSIONS, load_config
from enveda_casmi.data.dataset import FINGERPRINTS, SIDE_STRUCTURES
from enveda_casmi.mist.model import Mist
from enveda_casmi.modular.fp_union import (
    base_logits,
    dual_space,
    mist_states,
    molecule_slice,
)
from enveda_casmi.modular.joint import JointModel, load_memory
from enveda_casmi.provenance import manifest_rule_version, require_inputs
from enveda_casmi.training.lightning import (
    HOLD_OUT_ROLE,
    LABELLED_SOURCE,
    natural_product_structures,
)
from enveda_casmi.training.runs import (
    COOLDOWN_SEED,
    configure_process,
    constant_schedule,
    cooldown_start,
    cooldown_steps,
    linear_decay,
    resumed_optimizer,
)
from enveda_casmi.training.splits import fold_blocks, fold_roles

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
    COPY_SEED_STEP,
    AnnotatedBatches,
    cosine_distance,
    iterative_loss,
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
LEARNING_RATE = 1e-4
WARMUP = 500
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 5.0
MAX_PASSES = 12
PATIENCE = 3
COOLDOWN_FRACTION = 0.5
NP_WEIGHT = 2.0
E180_WEIGHT = 0.45
N_FREE_FACTOR = 1.6
WEIGHT_RANGE = (0.45, 3.2)
SINGLE_SPECTRUM_SHARE = 0.30
SPECTRUM_PROBABILITY = 0.70
INTENSITY_JITTER = 0.20
PEAK_DROP = 0.20
COSINE_WEIGHT = 1.0
TANIMOTO_WEIGHT = 0.25
BCE_WEIGHT = 0.5
ITERATIVE_WEIGHT = 0.4
BCE_LOW = 1e-15
BCE_HIGH = 1.0 - 1e-7
NITROGEN = 2
E180 = "enveda-180"
READS = "mist-reads.jsonl"
STATE = "mist_np_state"


class MistNpCLI(CLISettings):
    model_config = describe(
        "Fresh fold-0 standalone MIST fine-tune from released mist_msg_aug.ckpt "
        "(merged-64, rule v2, real dropout on, compiled train forward) with leak-free "
        "filtering against fold-0 hold-out, bench-main, bench-ead-confirm and bench133 "
        "across both labelled and multiplex side structures (0 block overlap asserted). "
        "Balanced NP / N-free / non-e180 reweighting (NP 2.0, N-free x1.6, e180 non-NP "
        "0.45, clamped [0.45, 3.2]), 30% stochastic single-spectrum subsampling + 70% "
        "merged-16, stronger fragment drop (0.20 on 70% of inputs), and calibrated fp32 "
        "loss (1.0 cosine + 0.25 soft Tanimoto + 0.5 probability BCE clamped "
        "[1e-15, 1-1e-7] + 0.4 iterative). Evaluates strict-bank eval_fp_max suites "
        "after every pass (caching joint.pt encoder once) into mist-reads.jsonl, saves "
        "full resumable best.ckpt on mist novel_coconut cosine with patience 3, and "
        "supports --cooldown-from best.ckpt (0.5 pass linear decay) into "
        "checkpoints/final_cooldown.ckpt"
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
    cooldown_from: Path | None = Field(
        default=None, description="best.ckpt to branch linear cooldown from"
    )
    workers: int = Field(default=4, description="Loader workers")
    seed: int = Field(default=20261209, description="Seed")
    threads: int = Field(default=4, description="Torch CPU threads")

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


augmented_strong = torch.compile(augment_strong)


@torch.compile
def calibrated_mist_loss(
    outputs: list[torch.Tensor], target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    final = outputs[-1].float()
    intersection = (final * target).sum(dim=-1)
    union = (final + target - final * target).sum(dim=-1)
    tanimoto = 1 - intersection / union.clamp_min(1e-8)
    clipped = final.clamp(BCE_LOW, BCE_HIGH)
    bce = -(target * clipped.log() + (1.0 - target) * (1.0 - clipped).log()).mean()
    total = (
        COSINE_WEIGHT * cosine_distance(final, target).mean()
        + TANIMOTO_WEIGHT * tanimoto.mean()
        + BCE_WEIGHT * bce
        + ITERATIVE_WEIGHT * iterative_loss(outputs, target)
    )
    return total, bce


def leak_free_rows(
    annotations: Path, config, suites: FpSuites
) -> tuple[pl.DataFrame, dict]:
    rows = pl.read_parquet(annotations / "rows.parquet")
    roles = fold_roles(config, 0).filter(pl.col("source") == LABELLED_SOURCE)
    labelled_count = roles.height
    held_ids = roles.filter(pl.col("role") == HOLD_OUT_ROLE)["structure"]
    held_overlap = rows.filter(
        pl.col("structure").is_in(held_ids.cast(rows["structure"].dtype).implode())
    ).height
    if held_overlap:
        raise ValueError(f"{annotations} overlaps fold-0 hold-out on {held_overlap}")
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


def structure_weights(rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    table = (
        rows.group_by("structure")
        .agg(
            is_np=pl.col("is_np").first(),
            n_free=pl.col("n_free").first(),
            e180_only=(pl.col("ingest_lib") == E180).all(),
        )
        .sort("structure")
    )
    is_np = table["is_np"].to_numpy()
    n_free = table["n_free"].to_numpy()
    e180 = table["e180_only"].to_numpy()
    base = np.where(is_np, NP_WEIGHT, np.where(e180, E180_WEIGHT, 1.0))
    weights = np.clip(base * np.where(n_free, N_FREE_FACTOR, 1.0), *WEIGHT_RANGE)
    return table["structure"].to_numpy(), weights


def pass_batches(
    rows: pl.DataFrame, ids: np.ndarray, weights: np.ndarray, seed: int
) -> tuple[list[np.ndarray], dict]:
    copies = math.ceil(float(weights.max()))
    parts = []
    for copy_index in range(copies):
        copy_seed = seed + COPY_SEED_STEP * copy_index
        probs = np.clip(weights - copy_index, 0.0, 1.0)
        rng = np.random.default_rng(copy_seed)
        chosen_ids = ids[(probs >= 1.0) | (rng.random(len(ids)) < probs)]
        if not len(chosen_ids):
            continue
        part = (
            rows.filter(pl.col("structure").is_in(pl.Series(chosen_ids).implode()))
            .filter(
                pl.int_range(pl.len())
                .shuffle(seed=copy_seed)
                .over("structure", "adduct_id", "band")
                < PER_GROUP
            )
            .with_columns(copy=pl.lit(copy_index, pl.Int32))
        )
        parts.append(part)
    capped = pl.concat(parts)
    random = np.random.default_rng(seed)
    shuffled = capped.select(
        "position", "structure", "adduct_id", "copy", "is_np", "n_free", "ingest_lib"
    ).with_columns(order=pl.Series(random.permutation(capped.height)))
    grouped = (
        shuffled.sort("order")
        .with_columns(
            slot=pl.int_range(pl.len()).over("structure", "adduct_id", "copy") // MERGED
        )
        .group_by("structure", "adduct_id", "copy", "slot")
        .agg(
            pl.col("position"),
            is_np=pl.col("is_np").first(),
            n_free=pl.col("n_free").first(),
            is_e180=(pl.col("ingest_lib") == E180).all(),
        )
        .sort("structure", "adduct_id", "copy", "slot")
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
    shares = {
        "units": grouped.height,
        "batches": len(batches),
        "np_share": round(float(is_np_arr.mean()), 4),
        "n_free_share": round(float(n_free_arr.mean()), 4),
        "e180_non_np_share": round(float((~is_np_arr & is_e180_arr).mean()), 4),
        "other_non_np_share": round(float((~is_np_arr & ~is_e180_arr).mean()), 4),
        "single_spectrum_share": round(single_count / total, 4),
    }
    return batches, shares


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


class MistNpModule(L.LightningModule):
    def __init__(self, cli: MistNpCLI, steps: int, per_pass: int):
        super().__init__()
        self.cli = cli
        self.steps = steps
        self.per_pass = per_pass
        self.cooling = cli.cooldown_from is not None
        self.cooldown_state = None
        self.model = Mist.released(
            cli.released,
            torch.device("cpu"),
            merged=True,
            merged_fragments=FRAGMENTS,
            annotation_rule_version=manifest_rule_version(cli.annotations),
        ).train()
        self._compiled = None
        self.suites = None
        self.cached = None
        self.masked = 0
        self.best = -1.0
        self.stale = 0
        self.read_at = None
        self.started = None
        self.read_seconds = 0.0

    def sync_reads(self) -> None:
        reads_path = self.cli.output / READS
        if not reads_path.exists():
            return
        lines = [line for line in reads_path.read_text().splitlines() if line.strip()]
        if not lines:
            return
        last = json.loads(lines[-1])
        if self.read_at is None or last["step"] > self.read_at:
            self.best = max(self.best, float(last["best"]))
            self.stale = int(last["stale"])
            self.read_at = int(last["step"])

    def on_fit_start(self) -> None:
        self._compiled = [torch.compile(self.model)]

    def on_train_start(self) -> None:
        self.started = time.perf_counter()
        if not self.cooling:
            self.sync_reads()
            self.cached, self.masked = cached_encoder_eval(
                self.cli.joint, self.suites, self.device
            )
            self.mist_read()

    def on_train_epoch_start(self) -> None:
        self.trainer.train_dataloader.sampler.set_epoch(self.current_epoch)

    def training_step(self, batch: dict, index: int) -> torch.Tensor:
        outputs = self._compiled[0](
            batch["forms"],
            augmented_strong(batch["intensities"]),
            batch["adducts"],
        )
        targets = unpacked(batch["targets"])
        loss, bce = calibrated_mist_loss(outputs, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {self.global_step}")
        if index % 50 == 0:
            self.log("train/loss", loss.detach(), prog_bar=True)
            self.log("train/bce", bce.detach())
        return loss

    def on_train_epoch_end(self) -> None:
        if not self.cooling:
            self.mist_read()

    @torch.no_grad()
    def mist_read(self) -> None:
        if self.cooling or self.read_at == self.global_step:
            return
        started = time.perf_counter()
        was_training = self.model.training
        self.model.eval()
        try:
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
            self.model.train(was_training)
            torch.cuda.empty_cache()
        seconds = time.perf_counter() - started
        self.read_seconds += seconds
        self.read_at = self.global_step
        value = arms["mist"]["novel_coconut"]["cos"]
        improved = value > self.best
        self.best = max(self.best, value)
        self.stale = 0 if improved else self.stale + 1
        record = {
            "step": self.global_step,
            "pass": round(self.global_step / self.per_pass, 2),
            "seconds": round(seconds, 1),
            "best": self.best,
            "stale": self.stale,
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
                    "mist_out86": arms["mist"]["bench133/out86_tz"]["cos"],
                    "mist_nfree": arms["mist"]["novel_coconut/N_free"]["cos"],
                    "static_full": [round(x, 4) for x in static_params["full"]],
                }
            ),
            flush=True,
        )
        if improved and self.global_step > 0:
            self.trainer.save_checkpoint(self.cli.output / "checkpoints" / "best.ckpt")
            print(json.dumps({"best_step": self.global_step, "cos": value}), flush=True)
        elif self.global_step > 0 and self.stale >= PATIENCE:
            self.trainer.should_stop = True
            print(json.dumps({"early_stop": self.global_step}), flush=True)

    def on_train_end(self) -> None:
        if not self.cooling:
            self.mist_read()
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

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        trained = checkpoint["mist"]["settings"].get("annotation_rule_version", 1)
        if trained != self.model.settings["annotation_rule_version"]:
            raise ValueError(
                f"annotation rule mismatch: {trained} vs "
                f"{self.model.settings['annotation_rule_version']}"
            )
        if not self.cooling and STATE in checkpoint:
            state = checkpoint[STATE]
            self.best = state["best"]
            self.stale = state["stale"]
            self.read_at = state["read_at"]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            fused=True,
        )
        if self.cooldown_state is not None:
            resumed_optimizer(optimizer, self.cooldown_state)
            scheduler = linear_decay(optimizer, self.steps)
        else:
            scheduler = constant_schedule(optimizer, WARMUP)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def run(cli: MistNpCLI) -> None:
    configure_process(cli.threads)
    L.seed_everything(cli.seed, workers=True)
    config = load_config(cli.config)
    validate_manifest_fold(cli.annotations, 0)
    if manifest_rule_version(cli.annotations) != RULE_VERSIONS["mist-annotations"]:
        raise ValueError("annotation cache rule version mismatch")
    require_inputs(cli.annotations, config.roles_dir, config.multiplex_dir)
    if cli.cooldown_from is not None and cli.resume is not None:
        raise ValueError("--cooldown-from does not mix with --resume")
    cli.output.mkdir(parents=True, exist_ok=True)
    suites = FpSuites(config)
    rows, leak_stats = leak_free_rows(cli.annotations, config, suites)
    ids, weights = structure_weights(rows)
    cooling = cli.cooldown_from is not None
    seed = cli.seed + COOLDOWN_SEED if cooling else cli.seed
    n_passes = 1 if cooling else cli.passes
    pass_list = []
    shares = None
    for index in range(n_passes):
        found, current_shares = pass_batches(rows, ids, weights, seed + index)
        pass_list.append(found)
        if shares is None:
            shares = current_shares
    per_pass = min(len(part) for part in pass_list)
    planned = (
        cooldown_steps(per_pass, COOLDOWN_FRACTION) if cooling else n_passes * per_pass
    )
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
        "leak_check": leak_stats,
        "shares": shares,
        "batches_per_pass": per_pass,
        "planned_steps": planned,
        "steps": steps,
        "resumed_at": done,
        "cooldown_from": None if cli.cooldown_from is None else str(cli.cooldown_from),
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}), flush=True)
    module = MistNpModule(cli, steps, per_pass)
    module.suites = suites
    if cooling:
        module.cooldown_state, _ = cooldown_start(module, cli.cooldown_from)
    dataset = AnnotatedBatches(
        batches,
        [(cli.annotations, cli.annotations / FINGERPRINTS)],
        FRAGMENTS,
        None,
        None,
        None,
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
        trainer.save_checkpoint(
            cli.output / "checkpoints" / f"step-{steps}.ckpt", weights_only=True
        )
    if cooling:
        trainer.save_checkpoint(
            cli.output / "checkpoints" / "final_cooldown.ckpt", weights_only=True
        )


if __name__ == "__main__":
    CliApp.run(MistNpCLI)
