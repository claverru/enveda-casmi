import json
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np
import pytorch_lightning as L
import torch
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import CliApp, CliSubCommand
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

from enveda_casmi.cli import CLISettings, command, describe
from enveda_casmi.provenance import git_revision
from enveda_casmi.ranking.cleavage import match, query_peaks
from enveda_casmi.ranking.dataset import (
    MODES,
    Lists,
    ListSampler,
    Structures,
    bucket_width,
    collate,
    lists_per_batch,
    prepare,
    validation_batches,
)
from enveda_casmi.ranking.model import (
    CleavageRankerModule,
    RankerSettings,
    list_losses,
    ranks,
)
from enveda_casmi.training.runs import (
    configure_compiler,
    configure_process,
    cooldown_start,
    keep_metrics,
    resumed_step,
    run_trainer,
)

DATA = Path("outputs/experiments/cleavage-ranker/data-v4")
WEIGHTS = "cleavage-ranker.pt"
SMOKE_WEIGHTS = "smoke-ranker.pt"
COOLDOWN_SHARE = 0.15
COOLDOWN_RANGE = (1_000, 4_000)
PREFETCH = 4
VALIDATION_WORKERS = 8
TIMED_BATCHES = 6
THREADS = 4


@cache
def structures(data: Path) -> Structures:
    return Structures(data)


class Prebuilt(Dataset):
    def __init__(self, batches: list[dict]):
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> dict:
        return self.batches[index]


@cache
def validation_loaders(data: Path) -> tuple[DataLoader, ...]:
    loaders = []
    for mode in MODES:
        dataset = Lists(data, "validation", structures(data), mode=mode)
        built = DataLoader(
            dataset,
            batch_sampler=validation_batches(dataset),
            num_workers=VALIDATION_WORKERS,
            collate_fn=collate,
        )
        batches = [
            {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
            for batch in built
        ]
        loaders.append(DataLoader(Prebuilt(batches), batch_size=None, pin_memory=True))
    return tuple(loaders)


def batch_to(batch: dict, device: torch.device) -> dict:
    return {
        name: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for name, value in batch.items()
    }


class Fit(BaseModel):
    model_config = describe(
        "Train to early stopping on val/loss at constant rates (WSD), then a linear "
        "cooldown from the best constant checkpoint with its AdamW state; writes "
        "cleavage-ranker.pt"
    )

    run_id: str = Field(description="Run name under the output root")
    output_root: Path = Field(
        default=Path("outputs/training"), description="Directory of training runs"
    )
    data: Path = Field(default=DATA, description="Cache built by prepare")
    model: RankerSettings = Field(
        default_factory=RankerSettings, description="Model and optimizer settings"
    )
    derivative_decoys: bool = Field(
        default=True, description="Derivative bucket: symmetric regioisomer decoys"
    )
    accumulate: int = Field(default=8, gt=0, description="Micro-batches per step")
    val_interval: int = Field(
        default=2_000, gt=0, description="Optimizer steps between validations"
    )
    patience: int = Field(default=2, gt=0, description="Validations without gain")
    min_delta: float = Field(default=0.002, ge=0, description="Early-stopping margin")
    cooldown_from: Path | None = Field(
        default=None, description="constant-best.ckpt of a run; run only the cooldown"
    )
    resume_from: Path | None = Field(
        default=None, description="last.ckpt of a constant run; resume constant phase"
    )
    workers: int = Field(default=24, gt=0, description="List-building processes")
    seed: int = Field(default=0, description="Sampler and initialisation seed")

    def settings(self) -> dict:
        return self.model_dump(mode="json")

    def loaders(self, seed: int) -> tuple[DataLoader, list[DataLoader]]:
        train = Lists(self.data, "train", structures(self.data), self.derivative_decoys)
        return (
            DataLoader(
                train,
                batch_sampler=ListSampler(train, seed),
                num_workers=self.workers,
                persistent_workers=True,
                in_order=False,
                collate_fn=collate,
                pin_memory=True,
                prefetch_factor=PREFETCH,
            ),
            list(validation_loaders(self.data)),
        )

    def trainer(self, run_dir: Path, steps: int, callbacks: list) -> L.Trainer:
        interval = self.val_interval if steps < 0 else min(self.val_interval, steps)
        return run_trainer(
            run_dir,
            "bf16-mixed",
            1,
            callbacks,
            max_steps=steps,
            accumulate_grad_batches=self.accumulate,
            val_check_interval=interval * self.accumulate,
            check_val_every_n_epoch=None,
            num_sanity_val_steps=0,
        )

    def checkpoint(self, run_dir: Path, name: str) -> ModelCheckpoint:
        return ModelCheckpoint(
            dirpath=run_dir / "checkpoints",
            filename=name,
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
            auto_insert_metric_name=False,
            enable_version_counter=False,
        )

    def constant(self, run_dir: Path, module: CleavageRankerModule) -> Path:
        seed = (
            self.seed + resumed_step(self.resume_from)
            if self.resume_from
            else self.seed
        )
        train, validation = self.loaders(seed)
        stop = EarlyStopping(
            monitor="val/loss",
            mode="min",
            min_delta=self.min_delta,
            patience=self.patience,
            check_on_train_epoch_end=False,
        )
        trainer = self.trainer(
            run_dir, -1, [self.checkpoint(run_dir, "constant-best"), stop]
        )
        trainer.fit(
            module,
            train,
            validation,
            ckpt_path=str(self.resume_from) if self.resume_from else None,
        )
        return run_dir / "checkpoints" / "constant-best.ckpt"

    def cooldown(self, run_dir: Path, module, source: Path) -> Path:
        keep_metrics(run_dir)
        module.val_loss = None
        state, step = cooldown_start(module, source)
        steps = int(np.clip(round(COOLDOWN_SHARE * step), *COOLDOWN_RANGE))
        interval = min(self.val_interval, steps)
        steps = -(-steps // interval) * interval
        module.cooldown = (steps, state)
        train, validation = self.loaders(self.seed + step + 1)
        trainer = self.trainer(
            run_dir, steps, [self.checkpoint(run_dir, "cooldown-best")]
        )
        trainer.fit(module, train, validation)
        return run_dir / "checkpoints" / "cooldown-best.ckpt"

    def export(self, run_dir: Path, candidates: list[Path]) -> None:
        saved = [
            torch.load(path, map_location="cpu", weights_only=False)
            for path in candidates
        ]
        best = min(range(len(saved)), key=lambda i: saved[i]["val_loss"])
        module = CleavageRankerModule(self.settings(), pretrained=False)
        module.load_state_dict(saved[best]["state_dict"])
        torch.save(
            {"settings": self.settings(), "state_dict": module.model.state_dict()},
            run_dir / WEIGHTS,
        )
        (run_dir / "export.json").write_text(
            json.dumps(
                {
                    "source": str(candidates[best]),
                    "val_loss": saved[best]["val_loss"],
                    "global_step": int(saved[best]["global_step"]),
                    "candidates": {
                        str(path): item["val_loss"]
                        for path, item in zip(candidates, saved, strict=True)
                    },
                },
                indent=2,
            )
            + "\n"
        )

    def cli_cmd(self) -> None:
        configure_process(THREADS)
        L.seed_everything(self.seed, workers=True)
        run_dir = self.output_root / self.run_id
        run_dir.mkdir(
            parents=True,
            exist_ok=self.cooldown_from is not None or self.resume_from is not None,
        )
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(self.settings(), sort_keys=False)
        )
        (run_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "command": sys.argv,
                    "git_revision": git_revision(),
                    "started": datetime.now(UTC).isoformat(),
                    "data": json.loads((self.data / "manifest.json").read_text()),
                },
                indent=2,
            )
            + "\n"
        )
        configure_compiler()
        module = CleavageRankerModule(self.settings())
        module.model.compile_graph()
        if self.resume_from is not None:
            keep_metrics(run_dir)
        source = self.cooldown_from or self.constant(run_dir, module)
        cooled = self.cooldown(run_dir, module, source)
        self.export(run_dir, [source, cooled])


class Prepare(BaseModel):
    model_config = describe(
        "Build the list cache: spectra arrays, same-formula rivals ranked by S98's "
        "strictly out-of-fold scores (score_s98_oof.py), FormulaIndex COCONUT "
        "top-ups, held-out fold validation lists on S98's top same-formula rivals, "
        "rival similarity and the leak report"
    )

    output: Path = Field(default=DATA, description="New cache directory")
    val_fold: int = Field(
        default=0, ge=0, le=4, description="Held-out fold for validation"
    )
    device: str = Field(default="cpu", description="Device for FormulaIndex build")

    def cli_cmd(self) -> None:
        prepare(self.output, torch.device(self.device), val_fold=self.val_fold)


class Profile(BaseModel):
    model_config = describe(
        "Smoke and profile without training a run: loader and enumeration "
        "throughput, a short optimisation with every parameter group live (finite "
        "losses, gradients on every parameter), step time, peak VRAM at the widest "
        "batch, the engine-level swapped-spectrum check, the model's swapped and "
        "blind top-1 and peak RSS; writes profile.json"
    )

    data: Path = Field(default=DATA, description="Cache built by prepare")
    output: Path = Field(description="profile.json path")
    model: RankerSettings = Field(
        default_factory=RankerSettings, description="Model and optimizer settings"
    )
    batches: int = Field(default=50, gt=0, description="Smoke batches")
    loader_batches: int = Field(
        default=200, gt=0, description="Batches timed through the parallel loader"
    )
    workers: int = Field(default=24, gt=0, description="Loader processes")
    engine_items: int = Field(
        default=512, gt=0, description="Validation items in the engine-level check"
    )

    def engine_check(self) -> dict:
        lists = Lists(self.data, "validation", structures(self.data))
        shares = {"real": [], "swapped": []}
        generator = np.random.default_rng(0)
        for index in range(min(self.engine_items, len(lists))):
            truth = lists.cleavage(lists.items["truth"][index])
            for name, source in (
                ("real", index),
                ("swapped", (index + 1) % len(lists)),
            ):
                spectra = lists.spectra_of(source, generator)
                peaks = query_peaks(
                    spectra["mzs"],
                    spectra["intensities"],
                    spectra["precursors"],
                    spectra["adducts"],
                )
                if not len(peaks.mzs):
                    continue
                found = match(truth, peaks)
                weights = peaks.scores**2
                shares[name].append(
                    float((weights * found.explained).sum() / weights.sum())
                )
        return {
            name: {"mean": float(np.mean(values)), "items": len(values)}
            for name, values in shares.items()
        }

    def item_timing(self) -> dict:
        timings = {}
        for name, derivative in (("with_derivatives", True), ("without", False)):
            lists = Lists(self.data, "train", structures(self.data), derivative)
            rows = np.random.default_rng(1).choice(len(lists), 64, replace=False)
            started = time.perf_counter()
            for row in rows.tolist():
                lists[(row, row)]
            timings[name] = (time.perf_counter() - started) / len(rows)
        return {"seconds_per_item": timings}

    def loader_timing(self) -> dict:
        train = Lists(self.data, "train", structures(self.data))
        loader = DataLoader(
            train,
            batch_sampler=ListSampler(train, 0),
            num_workers=self.workers,
            collate_fn=collate,
            pin_memory=True,
            prefetch_factor=PREFETCH,
            in_order=False,
        )
        batches = iter(loader)
        next(batches)
        started = time.perf_counter()
        items = 0
        for _ in range(self.loader_batches):
            items += len(next(batches)["label"])
        elapsed = time.perf_counter() - started
        return {
            "batches_per_second": self.loader_batches / elapsed,
            "items_per_second": items / elapsed,
        }

    def smoke(self, device: torch.device) -> dict:
        options = self.model.model_copy(
            update={"graph_frozen_steps": 0, "warmup_steps": 1}
        )
        module = CleavageRankerModule({"model": options.model_dump(mode="json")}).to(
            device
        )
        module.model.compile_graph()
        optimizer = module.configure_optimizers()["optimizer"]
        train = Lists(self.data, "train", structures(self.data))
        loader = DataLoader(
            train,
            batch_sampler=ListSampler(train, 0),
            num_workers=self.workers,
            collate_fn=collate,
            pin_memory=True,
            prefetch_factor=PREFETCH,
            in_order=False,
        )
        before = {n: p.detach().clone() for n, p in module.named_parameters()}
        missing, losses = set(), []
        batches = iter(loader)
        for step in range(self.batches):
            batch = batch_to(next(batches), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = module.training_step(batch, step)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if step == 0:
                missing = {
                    n
                    for n, p in module.named_parameters()
                    if p.grad is None or not torch.isfinite(p.grad).all()
                }
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss))
        unmoved = [n for n, p in module.named_parameters() if torch.equal(p, before[n])]
        result = {
            "losses_first_last": [losses[0], losses[-1]],
            "nan_losses": int(sum(not np.isfinite(v) for v in losses)),
            "parameters_without_gradient": sorted(missing),
            "parameters_unmoved": unmoved,
        }
        print("width timing", time.strftime("%H:%M:%S"), flush=True)
        result["widths"] = self.width_timing(module, optimizer, train, device)
        torch.save(
            {
                "settings": {"model": options.model_dump(mode="json")},
                "state_dict": module.model.state_dict(),
            },
            self.output.with_name(SMOKE_WEIGHTS),
        )
        print("validation read", time.strftime("%H:%M:%S"), flush=True)
        result |= self.validation_read(module, device)
        return result

    def width_timing(self, module, optimizer, train: Lists, device) -> dict:
        buckets = np.array([bucket_width(int(w)) for w in train.widths()])
        weights = np.array(train.items["weight"], np.float64)
        generator = np.random.default_rng(0)
        rows, seconds_per_list = {}, 0.0
        for width in np.unique(buckets).tolist():
            size = lists_per_batch(width)
            pool = np.flatnonzero(buckets == width)
            chosen = generator.choice(pool, size * (TIMED_BATCHES + 2), replace=True)
            batches = [
                batch_to(
                    collate([train[(int(r), int(r))] for r in chosen[i : i + size]]),
                    device,
                )
                for i in range(0, len(chosen), size)
            ]
            torch.cuda.reset_peak_memory_stats()
            for index, batch in enumerate(batches):
                if index == 2:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = module.training_step(batch, 0)
                loss.backward()
                optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) / TIMED_BATCHES
            share = float(weights[pool].sum() / weights.sum())
            seconds_per_list += share * elapsed / size
            rows[width] = {
                "list_share": share,
                "lists_per_batch": size,
                "seconds_per_micro_batch": elapsed,
                "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
            }
        return {"by_width": rows, "seconds_per_list": seconds_per_list}

    def validation_read(self, module, device) -> dict:
        started = time.perf_counter()
        loaders = validation_loaders(self.data)
        read = {"build_seconds": time.perf_counter() - started}
        module.eval()
        names = ("", "swapped_", "blind_")
        for name, loader in zip(names, loaders, strict=True):
            tops, kinds, losses = [], [], []
            started = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for batch in loader:
                    batch = batch_to(batch, device)
                    logits, _ = module.model(batch)
                    tops.append(ranks(logits, batch["label"]) == 1)
                    kinds.append(batch["coconut"])
                    losses.append(
                        list_losses(
                            logits, batch["candidate_valid"], batch["label"], 0.0
                        )
                    )
            top, coconut = torch.cat(tops).float(), torch.cat(kinds)
            read[f"{name}top1"] = float(top.mean())
            read[f"{name}coconut_top1"] = float(top[coconut].mean())
            read[f"{name}other_top1"] = float(top[~coconut].mean())
            read[f"{name}seconds"] = time.perf_counter() - started
            if not name:
                read["loss"] = float(torch.cat(losses).mean())
        module.train()
        return {"validation_after_smoke": read}

    def cli_cmd(self) -> None:
        configure_process(THREADS)
        configure_compiler()
        device = torch.device("cuda")
        report = {
            "gpu_before": subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip(),
            "git_revision": git_revision(),
        }
        print("engine check", time.strftime("%H:%M:%S"), flush=True)
        report["engine_explained_share"] = self.engine_check()
        print("item timing", time.strftime("%H:%M:%S"), flush=True)
        report |= self.item_timing()
        print("loader timing", time.strftime("%H:%M:%S"), flush=True)
        report["loader"] = self.loader_timing()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        print("GPU smoke", time.strftime("%H:%M:%S"), flush=True)
        report["smoke"] = self.smoke(device)
        report["peak_rss_gb"] = {
            "main": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            "largest_worker": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            / 2**20,
        }
        self.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


class TrainCleavageRankerCLI(CLISettings):
    model_config = describe(
        "Peak-indexed cleavage-grounded top-25 isomer ranker on the pretrained "
        "GraphEncoder and GeMS-A spectrum backbone: prepare builds the same-formula "
        "list cache for any held-out fold (--val-fold 0..4), profile runs "
        "the smoke and timings, fit trains and exports cleavage-ranker.pt"
    )

    prepare: CliSubCommand[Prepare] = command(Prepare)
    profile: CliSubCommand[Profile] = command(Profile)
    fit: CliSubCommand[Fit] = command(Fit)

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(TrainCleavageRankerCLI)
