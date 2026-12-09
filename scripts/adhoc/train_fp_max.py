import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
from enveda_casmi.modular.fp_union import (
    BRANCH_WEIGHT,
    DROP_ENCODER,
    DROP_MIST,
    FULL_UNION,
    UNION_WEIGHT,
    CalibratedUnionHead,
    candidate_diagnostics,
    context_features,
    encoder_pass,
    fingerprint_terms,
    mist_terms,
    mixed_mist,
    spectrum_context,
    spectrum_totals,
)
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import SIDE_STRUCTURES, MoleculeDataset, data_loader
from enveda_casmi.modeling.memory import refresh_memory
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
from eval_fp_max import SUITES, UNION_HEAD, FpSuites, checkpoint_config
from finetune_mist import augmented
from train_joint_pipeline import (
    EpochSampler,
    JointDataset,
    drawn_spectra,
    merged_inputs,
    training_rows,
)

JOINT = Path("outputs/kaggle/joint-definitive-fold0/dataset")
CHECKPOINT = "joint.pt"
DECODER_PARTS = ("model.denoiser.", "model.diffusion.")
BACKBONE_LEARNING_RATE = 3e-5
HEAD_LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 2.0
WARMUP_STEPS = 300
MAX_EPOCHS = 8
PATIENCE = 2
COOLDOWN_FRACTION = 0.5
FORMULA_WEIGHT = 0.1
SPECTRA_PER_MOLECULE = 16
KNN_DROPOUT = 0.25
DROP_MIST_SHARE = 0.15
DROP_ENCODER_SHARE = 0.15
E180_WEIGHT = 0.25
NP_WEIGHT = 4.0
N_FREE_FACTOR = 2.5
NON_PROTONATED_FACTOR = 1.5
HEAVY_FACTOR = 1.5
HEAVY_MASS = 450.0
WEIGHT_RANGE = (0.25, 10.0)
NITROGEN = 2
PROTONATED = 0
E180 = "enveda-180"
TIMING_START = 50
SPEED_STEPS = 100
READS = "fp-reads.jsonl"
FLAGS = ("is_np", "n_free", "non_protonated", "heavy", "e180_only")
SELECTION = ("union", "novel_coconut", "cos")
READ_ARMS = ("union", "enc", "mist", "blend")
STATE = "fp_max_state"


class FpMaxCLI(CLISettings):
    model_config = describe(
        "FP-Max fold-0 pilot: joint pure-fingerprint fine-tune of the joint-definitive "
        "encoder (formula chain and kNN memory included) and merged-64 MIST with a "
        "CalibratedUnionHead, no decoder. Encoder logits and formula-mixed MIST "
        "probabilities are calibrated per branch (scalar + per-bit scale, shift) and "
        "mixed in logit space by a context gate (adduct shares, mass, peaks, MIST "
        "explained intensity and fragments, kNN top-1 similarity, formula top-1 and "
        "entropy) with a rank-16 per-bit term, plus a per-bit bias. Loss: union "
        "fingerprint loss (cosine + .25 soft Tanimoto + .5 BCE) + .35 x the encoder's + "
        ".35 x MIST's (+ .4 folded cosine) + .1 formula NLL + the config's retrieval "
        "weight. kNN dropout .25 per molecule; modality dropout .15 MIST / .15 encoder. "
        "Rebalanced fresh per-structure draws (enveda-180 non-NP .25, NP 4, N-free x2.5, "
        "non-[M+H]+ x1.5, mass > 450 x1.5, clamped to [.25, 10]); training structures "
        "whose InChIKey block is in the fold-0 hold-out, bench-main, bench-ead-confirm "
        "or the 133 cohort (their metric key or raw-key blocks) are dropped. AdamW "
        "(backbones 3e-5, head 3e-4, decay 1e-4), bf16, clip 2, 300 warm-up steps, then "
        "a constant rate for up to 8 epochs. The kNN memory is rebuilt at the start of "
        "every epoch from a bank without the fold-0 hold-out and banned-block structures; "
        "eval_fp_max.py's read (union, enc, mist, blend) runs on it at the start and at "
        "every epoch end (fp-reads.jsonl): a new best union novel COCONUT cosine (the "
        "start read seeds it) saves a full resumable checkpoints/best.ckpt, and two "
        "reads without one stop the run. --cooldown-from branches a 0.5-epoch linear "
        "decay to zero from best.ckpt (sampler seed + 1000, no reads) into "
        "checkpoints/final_cooldown.ckpt. Writes data.json, speed.txt, timing.json, "
        "metrics/, checkpoints/"
    )

    joint: Path = Field(
        default=JOINT, description="export_joint.py folder to start from"
    )
    annotations: Path = Field(description="Folder of build_joint_annotations.py")
    output: Path = Field(description="Run directory to write")
    steps: int | None = Field(
        default=None, description="Stop after this many steps (profiling)"
    )
    epoch_reads: bool = Field(
        default=True, description="Fingerprint reads at the start and every epoch end"
    )
    resume: Path | None = Field(
        default=None,
        description="Full checkpoint of this run to continue from at its saved step",
    )
    cooldown_from: Path | None = Field(
        default=None, description="best.ckpt to branch the linear cooldown from"
    )
    workers: int = Field(default=8, description="Loader workers")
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
    hit = (
        pl.col("metric_key").str.slice(0, 14).is_in(listed)
        | pl.col("metric_key").is_in(tainted.implode())
    ).fill_null(False)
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
        if self.mist is None:
            self.mist = {
                name: np.load(self.annotations / f"{name}.npy", mmap_mode="r")
                for name in ("mist_tokens", "mist_intensities")
            }
        batch = MoleculeDataset.collate(self, items)
        drawn = [drawn_spectra(item["spectra"], self.count) for item in items]
        spectra = np.concatenate(drawn)
        sizes = np.array([len(part) for part in drawn])
        tokens, values = self.annotated(spectra)
        owners = np.repeat(np.arange(len(items)), sizes)
        rows = self.row_positions[spectra]
        mzs = (
            np.asarray(self.arrays.mzs[rows])
            + self.arrays.peak_shifts[spectra][:, None]
        )
        totals = spectrum_totals(
            mzs,
            np.asarray(self.arrays.intensities[rows]),
            self.arrays.counts[spectra],
            self.arrays.precursors[spectra],
        )
        explained, fragments = candidate_diagnostics(values, totals, owners, len(items))
        adducts = self.arrays.adducts[spectra].astype(np.int64)
        tokens, values, owners, adducts, shares = merged_inputs(
            tokens, values, owners, adducts, np.repeat(1 / sizes, sizes), self.merge
        )
        structures = self.group_structures[[item["group"] for item in items]]
        slots = np.searchsorted(self.candidate_structures, structures)
        return batch | {
            "mist_tokens": torch.from_numpy(tokens),
            "mist_intensities": torch.from_numpy(values),
            "mist_adducts": torch.from_numpy(adducts),
            "mist_owners": torch.from_numpy(owners),
            "mist_shares": torch.from_numpy(shares.astype(np.float32)),
            "mist_explained": torch.from_numpy(explained),
            "mist_fragments": torch.from_numpy(fragments),
            "candidates": torch.from_numpy(self.candidates[slots].astype(np.float32)),
            "candidate_valid": torch.from_numpy(self.valid[slots]),
        }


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


class FpMaxModule(ClippedModule):
    def __init__(
        self, cli: FpMaxCLI, config: ExperimentConfig, steps: int, per_epoch: int
    ):
        super().__init__()
        self.cli = cli
        self.config = config
        self.steps = steps
        self.per_epoch = per_epoch
        path = cli.joint / CHECKPOINT
        saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        names = [name.removeprefix("joint.") for name in saved["state_dict"]]
        del saved
        self.joint = JointModel.load(path, config, False)
        self.joint.model.denoiser = None
        self.joint.model.diffusion = None
        self.joint.fingerprint.require_annotation_rule()
        self.joint.fingerprint.eval()
        self.head = CalibratedUnionHead()
        kept = set(self.joint.state_dict())
        self.load_report = {
            "loaded": sum(name in kept for name in names),
            "skipped": sum(name.startswith(DECODER_PARTS) for name in names),
            "unmatched": sum(
                name not in kept and not name.startswith(DECODER_PARTS)
                for name in names
            ),
            "new_head_tensors": len(self.head.state_dict()),
            "new_head_parameters": sum(p.numel() for p in self.head.parameters()),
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

    def losses(self, batch: dict, draws: torch.Tensor) -> tuple[dict, torch.Tensor]:
        batch["mist_intensities"] = augmented(
            batch["mist_intensities"].flatten(0, 1)
        ).view_as(batch["mist_intensities"])
        knn_dropped = draws[:, 0] < KNN_DROPOUT
        modes = torch.where(
            draws[:, 1] < DROP_MIST_SHARE,
            DROP_MIST,
            torch.where(
                draws[:, 1] < DROP_MIST_SHARE + DROP_ENCODER_SHARE,
                DROP_ENCODER,
                FULL_UNION,
            ),
        )
        encoded = encoder_pass(
            self.joint.model, batch, self.joint.tolerance_ppm, knn_dropped
        )
        scores = encoded.formula.scores(
            batch["candidates"], batch["candidate_valid"], batch["neutral_masses"]
        )
        weights = scores.softmax(dim=1)
        outputs = self.joint.candidate_fingerprints(
            batch["mist_tokens"], batch["mist_intensities"], batch["mist_adducts"]
        )
        levels = mixed_mist(
            outputs, weights, batch["mist_owners"], batch["mist_shares"]
        )
        shares, peaks = spectrum_context(batch)
        context = context_features(
            shares,
            batch["neutral_masses"],
            peaks,
            batch["mist_explained"],
            batch["mist_fragments"],
            encoded.similarity,
            weights.detach(),
        )
        has_mist = torch.ones_like(knn_dropped)
        union = self.head(encoded.logits, levels[-1], context, has_mist, modes)
        target = batch["fingerprints"]
        losses = {
            "union": UNION_WEIGHT
            * fingerprint_terms(union.logits.sigmoid(), union.logits, target),
            "encoder": BRANCH_WEIGHT
            * fingerprint_terms(encoded.logits.sigmoid(), encoded.logits, target),
            "mist": BRANCH_WEIGHT * mist_terms(levels, target),
            "formula": FORMULA_WEIGHT * encoded.formula.loss(batch, jitter=True),
            "retrieval": self.config.trainer.retrieval_weight * encoded.retrieval,
        }
        full = (modes == FULL_UNION).float()
        alpha = (union.alpha.float().mean(dim=1) * full).sum() / full.sum().clamp(min=1)
        return losses, alpha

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
        draws = torch.rand(batch["molecules"], 2, device=self.device)
        losses, alpha = self.compiled_losses(batch, draws)
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise RuntimeError(
                f"non-finite loss at step {step}: "
                + json.dumps({name: value.item() for name, value in losses.items()})
            )
        if index % LOG_STEPS == 0:
            for name, value in losses.items():
                self.log(f"train/{name}", value.detach(), on_step=True, on_epoch=False)
            self.log("train/alpha", alpha.detach(), on_step=True, on_epoch=False)
            self.log(
                "train/loss",
                total.detach(),
                prog_bar=True,
                on_step=True,
                on_epoch=False,
            )
        return total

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
        self.refreshed_bank()
        started = time.perf_counter()
        report, _, _, masked = self.suites.measure(
            self.joint, self.head, self.device, READ_ARMS
        )
        seconds = time.perf_counter() - started
        self.read_seconds += seconds
        self.paused += seconds
        self.speed_mark = None
        arm, suite, metric = SELECTION
        value = report[arm][suite][metric]
        improved = value > self.best
        self.best = max(self.best, value)
        self.stale = 0 if improved else self.stale + 1
        self.read_at = self.global_step
        record = {
            "step": self.global_step,
            "epoch": self.global_step / self.per_epoch,
            "seconds": round(seconds, 1),
            "bank_spectra_masked": masked,
            "best": self.best,
            "stale": self.stale,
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
        if improved:
            self.trainer.save_checkpoint(self.cli.output / "checkpoints" / "best.ckpt")
            print(
                json.dumps({"best_step": self.global_step, metric: value}), flush=True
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
        checkpoint[UNION_HEAD] = {
            name.removeprefix("head."): value
            for name, value in state.items()
            if name.startswith("head.")
        }
        checkpoint["state_dict"] = {
            name: value
            for name, value in state.items()
            if not name.startswith("head.") and not name.endswith(REBUILT_BUFFERS)
        }
        checkpoint["fingerprint_settings"] = self.joint.fingerprint.settings
        checkpoint["hyper_parameters"] = {"config": self.config.model_dump(mode="json")}
        checkpoint["retrieval_only"] = True
        checkpoint[STATE] = {
            "best": self.best,
            "stale": self.stale,
            "read_at": self.read_at,
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        if not self.cooling:
            state = checkpoint[STATE]
            self.best, self.stale, self.read_at = (
                state["best"],
                state["stale"],
                state["read_at"],
            )
        checkpoint["state_dict"] |= {
            f"head.{name}": value for name, value in checkpoint[UNION_HEAD].items()
        } | {
            name: value
            for name, value in self.state_dict().items()
            if name.endswith(REBUILT_BUFFERS)
        }

    def configure_optimizers(self):
        backbone = [
            parameter
            for parameter in self.joint.parameters()
            if parameter.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone, "lr": BACKBONE_LEARNING_RATE},
                {"params": list(self.head.parameters()), "lr": HEAD_LEARNING_RATE},
            ],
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
        trainer.save_checkpoint(
            cli.output / "checkpoints" / f"step-{steps}.ckpt", weights_only=True
        )
    if cooling:
        trainer.save_checkpoint(
            cli.output / "checkpoints" / "final_cooldown.ckpt", weights_only=True
        )


if __name__ == "__main__":
    CliApp.run(FpMaxCLI)
