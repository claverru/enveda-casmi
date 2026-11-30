import json
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from pytorch_lightning.callbacks import Callback, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.config import load_config
from enveda_casmi.evaluation.glacier_ood import GlacierOODEvaluator
from enveda_casmi.glacier.joint_training import (
    ADDUCT_NAMES,
    GRAPHORMER_DROPOUT,
    JointBatches,
    MagmaCache,
    combined,
    export_glacier,
    graphormer_dropout,
    joint_losses,
    linear_decay,
    magma_weight,
    pass_plan,
    scratch_model,
    warmup_constant,
)
from enveda_casmi.glacier.model import single_thread
from enveda_casmi.glacier.training import load_finetuned
from enveda_casmi.training.splits import LABELLED_SOURCE, TRAINING_ROLE, fold_roles

CHUNK_BATCHES = 64
PATIENCE = 2
SCORE = "ood/strict/glacier_score"
READS = "reads.jsonl"
PROFILE_STEPS = 200
PROFILE_WARM = 20
PROFILE_LOSS_STEPS = 50
GRADIENT_CLIP = 5.0
LOG_EVERY = 100
PREFETCH = 4
SMI_PERIOD_MS = 200
SKIP_LIMIT = 10
INHERITED = ("cache", "fold", "batch_size", "learning_rate", "warmup", "seed")


class Common(BaseModel):
    config: Path = Field(
        description="Experiment YAML file (role table and spectra cache)"
    )
    cache: Path = Field(description="build_glacier_magma_cache.py directory")
    released: Path = Field(
        description="glacier-msg best.ckpt: hyperparameters, shapes and the four constant "
        "condition tables only, never its weights"
    )
    output: Path = Field(description="Run directory")
    fold: int = Field(
        default=0, ge=0, description="Role-table fold whose training rows train"
    )
    batch_size: int = Field(default=64, description="Spectra per step")
    learning_rate: float = Field(default=4e-4, description="Peak learning rate")
    warmup: int = Field(default=2000, description="Linear warm-up steps")
    workers: int = Field(default=14, description="Loader workers")
    read_batch: int = Field(
        default=256, description="GlacierOODEvaluator prediction batch"
    )
    read_workers: int = Field(
        default=8, description="GlacierOODEvaluator featurisation workers"
    )
    seed: int = Field(
        default=20261128, description="Initialisation and batch-plan seed"
    )
    device: str = Field(default="gpu", description="Lightning accelerator")
    precision: str = Field(default="bf16-mixed", description="Lightning precision")


class TrainRun(Common):
    model_config = describe(
        "Constant run (length recipe): ConditionedGlacier from scratch (Graphormer "
        "init on the graph encoder, orthogonal .02 slots, abs-sine formula table, "
        "Graphormer dropout .1 by hooks; fragment decoder, card and formula mappers "
        "trained), every spectrum of the fold's training structures in the cache a pass "
        "in atom-sorted chunks, ms-pred's joint loss (4-layer Hungarian frag loss x "
        ".1, MAGMa-fragment and end-to-end cosine intensity losses, MAGMa weight 1 "
        "until step 2,500 then x.9 every 2,500 steps down to .10), AdamW, linear "
        "warm-up then the constant rate, clip 5, bf16. Every --read-every passes a full "
        "checkpoint (weights, AdamW, step) and the GlacierOODEvaluator read, appended to "
        "reads.jsonl; after --min-passes, stops once two reads in a row fall below the "
        "best ood/strict/glacier_score; at --passes stops unless the latest read is the best, "
        "then continues to --max-passes. --resume continues from a full checkpoint. "
        "Writes data.json, checkpoints/, metrics/, reads.jsonl and constant.json (the two "
        "best checkpoints to cool down)"
    )

    passes: float = Field(default=4.0, description="Pass budget of the constant run")
    min_passes: float = Field(default=1.5, description="Burn-in before the stop rule")
    max_passes: float = Field(
        default=8.0, description="Ceiling when the best read keeps landing on the last"
    )
    read_every: float = Field(
        default=0.5, description="Passes between checkpoints and reads"
    )
    resume: Path | None = Field(
        default=None, description="Full checkpoint of this run to continue from"
    )

    def cli_cmd(self) -> None:
        constant(self)


class CooldownRun(Common):
    model_config = describe(
        "Cooldown branch: from a full checkpoint of the constant run, linear decay of the "
        "rate to zero over --passes, continuing the same batch plan and MAGMa-weight "
        "step; writes cooldown/<checkpoint>-<passes>/ with final.ckpt, glacier.pt and "
        "its GlacierOODEvaluator read in reads.jsonl"
    )

    checkpoint: Path = Field(description="Full checkpoint of the constant run")
    passes: float = Field(default=0.5, description="Cooldown length in passes")

    def cli_cmd(self) -> None:
        cooldown(self)


class ProfileRun(Common):
    model_config = describe(
        "200 steps from scratch at --batch-size and --learning-rate, no reads or "
        "checkpoints: step rate after 20 warm steps, loader wait share, Hungarian time "
        "a step, GPU busy and memory sampled by nvidia-smi, torch peak memory, mean "
        "losses over the last 50 steps and hours a pass; writes profile-b<batch>-lr<lr>.json"
    )

    def cli_cmd(self) -> None:
        profile(self)


class ReadRun(BaseModel):
    model_config = describe(
        "GlacierOODEvaluator read of a checkpoint of this script (or any "
        "finetune_glacier.py checkpoint), optionally with the held-out bench-ead "
        "confirmation; writes <output>/read-<checkpoint>.json"
    )

    config: Path = Field(
        default=Path("configs/baseline.yaml"),
        description="Experiment YAML file (role table)",
    )
    fold: int = Field(
        default=0, ge=0, description="Role-table fold whose training rows were seen"
    )
    checkpoint: Path = Field(description="Lightning checkpoint with model.* weights")
    released: Path = Field(description="glacier-msg best.ckpt (hyperparameters)")
    output: Path = Field(description="Directory to write")
    ead: bool = Field(default=False, description="Also read bench-ead")
    read_batch: int = Field(default=256, description="Prediction batch")
    read_workers: int = Field(default=8, description="Featurisation workers")

    def cli_cmd(self) -> None:
        device = torch.device("cuda")
        model = load_finetuned(self.checkpoint, self.released, device)
        evaluator = GlacierOODEvaluator(
            fold_roles(load_config(self.config), self.fold),
            batch=self.read_batch,
            workers=self.read_workers,
        )
        found = evaluator.evaluate(model, device)
        if self.ead:
            found |= evaluator.evaluate_ead(model, device)
        self.output.mkdir(parents=True, exist_ok=True)
        target = self.output / f"read-{self.checkpoint.stem}.json"
        target.write_text(json.dumps(found, indent=2))
        print(json.dumps(found, indent=2), flush=True)


class ExportRun(BaseModel):
    model_config = describe(
        "glacier.pt in ConditionedGlacier.load's format (unprefixed state_dict, the "
        "released hyperparameters, this run's training metadata) from a checkpoint"
    )

    checkpoint: Path = Field(description="Lightning checkpoint with model.* weights")
    released: Path = Field(description="glacier-msg best.ckpt (hyperparameters)")
    target: Path = Field(description="glacier.pt to write")

    def cli_cmd(self) -> None:
        export_glacier(self.checkpoint, self.released, self.target)


class CleanGlacierCLI(CLISettings):
    model_config = describe(
        "glacier-clean: from-scratch ten-adduct joint MAGMa + intensity GLACIER on a "
        "role-table fold (Step 2.5b). Order: profile, train, cooldown (top two "
        "constant checkpoints over .5 pass, the top one also over .25), read --ead on "
        "the pick, export"
    )

    profile: CliSubCommand[ProfileRun] = command(ProfileRun)
    train: CliSubCommand[TrainRun] = command(TrainRun)
    cooldown: CliSubCommand[CooldownRun] = command(CooldownRun)
    read: CliSubCommand[ReadRun] = command(ReadRun)
    export: CliSubCommand[ExportRun] = command(ExportRun)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


def fold_spectra(cli: Common, cache: MagmaCache) -> pl.DataFrame:
    config = load_config(cli.config)
    training = (
        fold_roles(config, cli.fold)
        .filter(pl.col("source") == LABELLED_SOURCE, pl.col("role") == TRAINING_ROLE)
        .select(pl.col("structure").cast(pl.Int64))
    )
    return cache.spectra.join(training, on="structure", maintain_order="left")


def batch_plan(spectra: pl.DataFrame, cli: Common, end: int) -> np.ndarray:
    atoms = spectra["atoms"].to_numpy()
    batches = []
    draw = 0
    while len(batches) < end:
        batches.extend(pass_plan(atoms, cli.batch_size, CHUNK_BATCHES, cli.seed + draw))
        draw += 1
    return np.stack(batches[:end]).astype(np.int32)


def steps_per_pass(spectra: pl.DataFrame, cli: Common) -> int:
    return spectra.height // cli.batch_size


class CleanModule(L.LightningModule):
    def __init__(self, cli: Common, offset: int, start: Path | None, factor):
        super().__init__()
        self.cli = cli
        self.offset = offset
        self.step = offset
        self.factor = factor
        self.start = start
        self.model = scratch_model(cli.released)
        self.hooks = graphormer_dropout(self.model, GRAPHORMER_DROPOUT)
        if start is not None:
            saved = torch.load(start, map_location="cpu", weights_only=True)
            self.load_state_dict(saved["state_dict"])
            self.model.embedder.int_to_feat_matrix.requires_grad_(False)
        self.hungarian = 0.0
        self.skipped = 0
        self.sums = None

    def training_step(self, batch: dict, index: int):
        self.step = self.offset + index
        try:
            terms = joint_losses(self.model, batch)
        except ValueError as error:
            self.skipped += 1
            print(
                json.dumps({"skipped_step": self.step, "error": str(error)}), flush=True
            )
            if self.skipped > SKIP_LIMIT:
                raise
            return None
        weight = magma_weight(self.step)
        loss = combined(terms, weight)
        self.hungarian += terms["hungarian_seconds"]
        values = {
            "train/loss": loss,
            "train/frag": terms["frag"],
            "train/magma": terms["magma"],
            "train/end_to_end": terms["end_to_end"],
        }
        if self.sums is not None and index >= PROFILE_STEPS - PROFILE_LOSS_STEPS:
            for name, value in values.items():
                self.sums[name] = self.sums.get(name, 0.0) + value.detach()
        self.log_dict(values, batch_size=terms["size"])
        self.log("train/magma_weight", weight, batch_size=terms["size"])
        return loss

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["absolute_step"] = self.step

    def configure_optimizers(self):
        parameters = [item for item in self.model.parameters() if item.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters, lr=self.cli.learning_rate, weight_decay=0.0
        )
        if self.start is not None:
            saved = torch.load(self.start, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(saved["optimizer_states"][0])
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] = self.cli.learning_rate
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self.factor)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


class Reads(Callback):
    def __init__(self, cli: TrainRun, offset: int, per_pass: int, folder: Path):
        self.cli = cli
        self.folder = folder
        self.per_pass = per_pass
        self.every = round(cli.read_every * per_pass)
        self.budget = self.every * round(cli.passes / cli.read_every)
        self.burn_in = round(cli.min_passes * per_pass)
        self.evaluator = None
        self.history = []
        if (folder / READS).exists():
            for line in (folder / READS).read_text().splitlines():
                item = json.loads(line)
                if item["step"] <= offset:
                    self.history.append((item["step"], item[SCORE]))
        self.reason = None

    def read(self, module, step: int) -> dict:
        if self.evaluator is None:
            self.evaluator = GlacierOODEvaluator(
                fold_roles(load_config(self.cli.config), self.cli.fold),
                batch=self.cli.read_batch,
                workers=self.cli.read_workers,
            )
        found = self.evaluator.evaluate(module.model, module.device)
        line = {"step": step, "passes": round(step / self.per_pass, 3), **found}
        with (self.folder / READS).open("a") as handle:
            handle.write(json.dumps(line) + "\n")
        print(
            json.dumps({key: line[key] for key in ("step", "passes", SCORE)}),
            flush=True,
        )
        return found

    def on_train_batch_end(self, trainer, module, outputs, batch, index) -> None:
        step = module.offset + index + 1
        module.step = step
        if step % self.every:
            return
        trainer.save_checkpoint(self.folder / "checkpoints" / f"step-{step}.ckpt")
        self.history.append((step, self.read(module, step)[SCORE]))
        scores = [score for _, score in self.history]
        best = max(scores)
        if (
            step >= self.burn_in
            and len(scores) > PATIENCE
            and all(score < best for score in scores[-PATIENCE:])
        ):
            self.reason = "two reads below the best"
        elif step >= self.budget and scores[-1] < best:
            self.reason = "pass budget, best read not the latest"
        if self.reason is not None:
            print(
                json.dumps({"stop": step, "reason": self.reason, "best": best}),
                flush=True,
            )
            trainer.should_stop = True

    def summary(self) -> dict:
        ranked = sorted(self.history, key=lambda item: -item[1])
        return {
            "reason": self.reason or "max passes",
            "reads": [{"step": step, SCORE: score} for step, score in self.history],
            "cooldown_from": [
                str(self.folder / "checkpoints" / f"step-{step}.ckpt")
                for step, _ in ranked[:2]
            ],
        }


class Profile(Callback):
    def __init__(self, cli: ProfileRun, per_pass: int):
        self.cli = cli
        self.per_pass = per_pass
        self.wait = 0.0
        self.ended = None
        self.begun = None
        self.done = 0
        self.smi = None

    def on_train_batch_start(self, trainer, module, batch, index) -> None:
        now = time.perf_counter()
        if index > PROFILE_WARM and self.ended is not None:
            self.wait += now - self.ended
        if index == PROFILE_WARM:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            module.hungarian = 0.0
            self.begun = time.perf_counter()
            self.smi = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    f"--loop-ms={SMI_PERIOD_MS}",
                    f"--id=GPU-{torch.cuda.get_device_properties(torch.cuda.current_device()).uuid}",
                ],
                stdout=subprocess.PIPE,
                text=True,
            )

    def on_train_batch_end(self, trainer, module, outputs, batch, index) -> None:
        if index >= PROFILE_WARM:
            self.done += 1
        self.ended = time.perf_counter()

    def on_train_end(self, trainer, module) -> None:
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.begun
        self.smi.terminate()
        samples = [
            [float(value) for value in line.split(",")]
            for line in self.smi.communicate()[0].splitlines()
            if line.strip()
        ]
        rate = self.done / elapsed
        found = {
            "batch_size": self.cli.batch_size,
            "learning_rate": self.cli.learning_rate,
            "timed_steps": self.done,
            "steps_per_second": round(rate, 3),
            "spectra_per_second": round(rate * self.cli.batch_size, 1),
            "loader_wait_share": round(self.wait / elapsed, 3),
            "hungarian_ms_per_step": round(1000 * module.hungarian / self.done, 2),
            "gpu_busy_mean": round(float(np.mean([item[0] for item in samples])), 1)
            if samples
            else None,
            "gpu_memory_used_max_mb": max(item[1] for item in samples)
            if samples
            else None,
            "torch_max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "torch_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
            "steps_per_pass": self.per_pass,
            "hours_per_pass": round(self.per_pass / rate / 3600, 2),
            "mean_last_losses": {
                name: round(float(value) / PROFILE_LOSS_STEPS, 4)
                for name, value in (module.sums or {}).items()
            },
        }
        target = (
            self.cli.output
            / f"profile-b{self.cli.batch_size}-lr{self.cli.learning_rate:g}.json"
        )
        target.write_text(json.dumps(found, indent=2))
        print(json.dumps(found, indent=2), flush=True)


def loader(
    cli: Common, cache: MagmaCache, spectra: pl.DataFrame, batches: np.ndarray, model
):
    dataset = JointBatches(
        cache,
        spectra,
        batches,
        load_config(cli.config).spectra_dir,
        model.walk_steps,
        model.max_hops,
    )
    return DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=cli.workers,
        persistent_workers=cli.workers > 0,
        prefetch_factor=PREFETCH if cli.workers else None,
        pin_memory=cli.device == "gpu",
        worker_init_fn=single_thread if cli.workers else None,
        multiprocessing_context="fork" if cli.workers else None,
    )


def trainer(cli: Common, folder: Path, callbacks: list, max_steps: int) -> L.Trainer:
    return L.Trainer(
        accelerator=cli.device,
        devices=1,
        precision=cli.precision,
        max_epochs=1,
        max_steps=max_steps,
        gradient_clip_val=GRADIENT_CLIP,
        logger=CSVLogger(folder, name="metrics", version=""),
        callbacks=[*callbacks, LearningRateMonitor("step")],
        log_every_n_steps=LOG_EVERY,
        enable_model_summary=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
        num_sanity_val_steps=0,
        limit_val_batches=0,
    )


def check_settings(cli: Common) -> None:
    saved = json.loads((cli.output / "data.json").read_text())["settings"]
    current = cli.model_dump(mode="json")
    changed = {
        key: (saved[key], current[key])
        for key in INHERITED
        if saved[key] != current[key]
    }
    if changed:
        raise ValueError(f"settings differ from the constant run: {changed}")


def start_step(path: Path | None) -> int:
    if path is None:
        return 0
    return torch.load(path, map_location="cpu", weights_only=False)["absolute_step"]


def data_stats(cli: Common, spectra: pl.DataFrame, per_pass: int) -> dict:
    return {
        "fold": cli.fold,
        "spectra": spectra.height,
        "structures": spectra["structure"].n_unique(),
        "graphs": spectra["graph"].n_unique(),
        "steps_per_pass": per_pass,
        "mean_fragments": spectra["fragment_count"].mean(),
        "mean_boundary_targets": spectra["boundary_count"].mean(),
        "np_share": round(spectra["is_np"].mean(), 4),
        "rows_per_adduct": {
            ADDUCT_NAMES[code]: count
            for code, count in spectra.group_by("adduct_code")
            .len()
            .sort("len")
            .iter_rows()
        },
        "settings": cli.model_dump(mode="json"),
    }


def constant(cli: TrainRun) -> None:
    L.seed_everything(cli.seed, workers=True)
    if cli.resume is not None:
        check_settings(cli)
    cache = MagmaCache(cli.cache)
    spectra = fold_spectra(cli, cache)
    per_pass = steps_per_pass(spectra, cli)
    offset = start_step(cli.resume)
    end = round(cli.max_passes * per_pass)
    batches = batch_plan(spectra, cli, end)[offset:]
    (cli.output / "checkpoints").mkdir(parents=True, exist_ok=cli.resume is not None)
    if offset == 0:
        stats = data_stats(cli, spectra, per_pass)
        (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps({k: v for k, v in stats.items() if k != "settings"}, indent=2))
    module = CleanModule(
        cli, offset, cli.resume, lambda step: warmup_constant(offset + step, cli.warmup)
    )
    reads = Reads(cli, offset, per_pass, cli.output)
    print(
        json.dumps(
            {
                "from_step": offset,
                "every": reads.every,
                "budget": reads.budget,
                "ceiling": end,
            }
        ),
        flush=True,
    )
    fit = trainer(cli, cli.output, [reads], len(batches))
    fit.fit(module, loader(cli, cache, spectra, batches, module.model))
    summary = reads.summary()
    (cli.output / "constant.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def cooldown(cli: CooldownRun) -> None:
    L.seed_everything(cli.seed, workers=True)
    check_settings(cli)
    cache = MagmaCache(cli.cache)
    spectra = fold_spectra(cli, cache)
    per_pass = steps_per_pass(spectra, cli)
    offset = start_step(cli.checkpoint)
    steps = round(cli.passes * per_pass)
    batches = batch_plan(spectra, cli, offset + steps)[offset:]
    folder = cli.output / "cooldown" / f"{cli.checkpoint.stem}-{cli.passes:g}"
    folder.mkdir(parents=True)
    module = CleanModule(
        cli, offset, cli.checkpoint, lambda step: linear_decay(step, steps)
    )
    print(json.dumps({"from_step": offset, "steps": steps}), flush=True)
    fit = trainer(cli, folder, [], steps)
    fit.fit(module, loader(cli, cache, spectra, batches, module.model))
    module.step = offset + steps
    fit.save_checkpoint(folder / "final.ckpt")
    export_glacier(folder / "final.ckpt", cli.released, folder / "glacier.pt")
    module.to(torch.device("cuda" if cli.device == "gpu" else "cpu"))
    found = GlacierOODEvaluator(
        fold_roles(load_config(cli.config), cli.fold),
        batch=cli.read_batch,
        workers=cli.read_workers,
    ).evaluate(module.model, module.device)
    line = {
        "step": offset + steps,
        "passes": round((offset + steps) / per_pass, 3),
        **found,
    }
    (folder / READS).write_text(json.dumps(line) + "\n")
    print(json.dumps({key: line[key] for key in ("step", "passes", SCORE)}), flush=True)


def profile(cli: ProfileRun) -> None:
    L.seed_everything(cli.seed, workers=True)
    cache = MagmaCache(cli.cache)
    spectra = fold_spectra(cli, cache)
    per_pass = steps_per_pass(spectra, cli)
    batches = batch_plan(spectra, cli, PROFILE_STEPS)
    cli.output.mkdir(parents=True, exist_ok=True)
    module = CleanModule(cli, 0, None, lambda step: warmup_constant(step, cli.warmup))
    module.sums = {}
    fit = trainer(cli, cli.output / "profile", [Profile(cli, per_pass)], PROFILE_STEPS)
    fit.fit(module, loader(cli, cache, spectra, batches, module.model))


if __name__ == "__main__":
    CliApp.run(CleanGlacierCLI)
