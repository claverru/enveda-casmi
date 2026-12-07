import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytorch_lightning as L
import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.isomer_pretraining import (
    FormulaBatches,
    FormulaBatchSampler,
    formula_index,
    validation_groups,
    validation_specs,
)
from enveda_casmi.modeling.graph_encoder import GraphEncoderConfig, encoder_state
from enveda_casmi.provenance import git_revision
from enveda_casmi.training.graph_pretraining import GraphIsomerPretraining
from enveda_casmi.training.runs import (
    configure_compiler,
    configure_process,
    cooldown_start,
    keep_metrics,
    run_trainer,
)

WEIGHTS = "graph-encoder.pt"
COOLDOWN_SHARE = 0.15
COOLDOWN_RANGE = (4_000, 20_000)
SMALLEST_VALIDATION = 8
VALIDATION_SAMPLING_SEED = 7
PREFETCH = 4
UNBOUNDED = 10**12
VALIDATION_WORKERS = 2
RECOMPILE_LIMIT = 64
THREADS = 4


class PretrainGraphEncoderCLI(CLISettings):
    model_config = describe(
        "Pretrain the compact pair-aware GraphEncoder by within-formula isomer "
        "InfoNCE: a GPU bond-cleaved, H-saturated subgraph (45-75% of heavy atoms) "
        "must find its parent among 16 same-formula isomers (COCONUT first, half a "
        "MinHash-sorted slice, half uniform), structures of the bench keys excluded "
        "and 2,048 formulas reserved for validation; constant rate to early "
        "stopping on val/loss (no step cap), then a linear cooldown from the best checkpoint; "
        "writes graph-encoder.pt"
    )

    run_id: str = Field(description="Run name under the output root")
    output_root: Path = Field(
        default=Path("outputs/training"), description="Directory of training runs"
    )
    structures: Path = Field(
        default=Path("data/prepared/pretraining-v1.1-da70167cce11"),
        description="Compact pretraining structure store",
    )
    coconut: Path = Field(
        default=Path("data/prepared/retrieval-v1-62af54aa18f0/pool/coconut.npy"),
        description="COCONUT mask aligned with the structure store",
    )
    bench_keys: Path = Field(
        default=Path("data/prepared/bench-ood-keys/keys.parquet"),
        description="ik14 keys whose structures are never trained on",
    )
    encoder: GraphEncoderConfig = Field(
        default_factory=GraphEncoderConfig, description="GraphEncoder size"
    )
    formulas: int = Field(default=8, gt=0, description="Formulas per batch")
    isomers: int = Field(default=16, gt=1, description="Isomers per formula")
    wide_from: int = Field(
        default=72,
        gt=0,
        description="Heavy-atom width from which a batch holds 4 formulas",
    )
    validation_formulas: int = Field(
        default=1024, gt=0, description="Held-out formulas per kind (COCONUT, PubChem)"
    )
    learning_rate: float = Field(default=4e-4, gt=0, description="AdamW rate")
    weight_decay: float = Field(default=0.01, ge=0, description="AdamW weight decay")
    warmup_steps: int = Field(default=1000, gt=0, description="Linear warmup steps")
    smoothing: float = Field(default=0.05, ge=0, lt=1, description="Label smoothing")
    val_interval: int = Field(
        default=2000, gt=0, description="Steps between validations"
    )
    patience: int = Field(
        default=10, gt=0, description="Validations without improvement"
    )
    min_delta: float = Field(default=0.001, ge=0, description="Early-stopping margin")
    cooldown_steps: int | None = Field(
        default=None,
        gt=0,
        description="Cooldown length; default 15% of the best step within 4k-20k",
    )
    cooldown_from: Path | None = Field(
        default=None,
        description="constant-best.ckpt of a run; run only the cooldown from it",
    )
    workers: int = Field(default=8, gt=0, description="Batch-building processes")
    seed: int = Field(default=0, description="Sampler and initialisation seed")

    def bits(self) -> int:
        manifest = json.loads((self.structures / "manifest.json").read_text())
        return manifest["fingerprint"]["bits"]

    def settings(self) -> dict:
        return self.model_dump(mode="json")

    def loaders(self, train, validation, steps: int, seed: int):
        dataset = FormulaBatches(self.structures, self.bits())
        common = {
            "batch_size": None,
            "pin_memory": True,
            "persistent_workers": True,
            "prefetch_factor": PREFETCH,
        }
        sampler = FormulaBatchSampler(
            train, self.formulas, self.isomers, steps, seed, self.wide_from
        )
        return (
            DataLoader(dataset, sampler=sampler, num_workers=self.workers, **common),
            DataLoader(
                dataset, sampler=validation, num_workers=VALIDATION_WORKERS, **common
            ),
        )

    def trainer(self, run_dir: Path, steps: int, callbacks: list) -> L.Trainer:
        return run_trainer(
            run_dir,
            "bf16-mixed",
            1,
            callbacks,
            max_steps=steps,
            val_check_interval=self.val_interval
            if steps < 0
            else min(self.val_interval, steps),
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

    def module(self) -> GraphIsomerPretraining:
        module = GraphIsomerPretraining(self.settings())
        module.compile_encoder()
        return module

    def constant(self, run_dir: Path, module, train, validation) -> Path:
        train_loader, val_loader = self.loaders(train, validation, UNBOUNDED, self.seed)
        stop = EarlyStopping(
            monitor="val/loss",
            mode="min",
            min_delta=self.min_delta,
            patience=self.patience,
            check_on_train_epoch_end=False,
        )
        trainer = self.trainer(
            run_dir,
            -1,
            [self.checkpoint(run_dir, "constant-best"), stop],
        )
        trainer.fit(module, train_loader, val_loader)
        return run_dir / "checkpoints" / "constant-best.ckpt"

    def cooldown(self, run_dir: Path, module, source: Path, train, validation) -> Path:
        keep_metrics(run_dir)
        module.val_loss = None
        state, step = cooldown_start(module, source)
        steps = self.cooldown_steps or int(
            np.clip(round(COOLDOWN_SHARE * step), *COOLDOWN_RANGE)
        )
        interval = min(self.val_interval, steps)
        steps = -(-steps // interval) * interval
        module.cooldown = (steps, state)
        train_loader, val_loader = self.loaders(
            train, validation, steps, self.seed + step + 1
        )
        trainer = self.trainer(
            run_dir, steps, [self.checkpoint(run_dir, "cooldown-best")]
        )
        trainer.fit(module, train_loader, val_loader)
        return run_dir / "checkpoints" / "cooldown-best.ckpt"

    def export(self, run_dir: Path, candidates: list[Path]) -> None:
        saved = [
            torch.load(path, map_location="cpu", weights_only=False)
            for path in candidates
        ]
        best = min(range(len(saved)), key=lambda i: saved[i]["val_loss"])
        module = GraphIsomerPretraining(self.settings())
        module.load_state_dict(saved[best]["state_dict"])
        torch.save(encoder_state(module.encoder), run_dir / WEIGHTS)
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
        configure_compiler()
        torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
        L.seed_everything(self.seed, workers=True)
        run_dir = self.output_root / self.run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(self.settings(), sort_keys=False)
        )
        (run_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "command": sys.argv,
                    "git_revision": git_revision(),
                    "started": datetime.now(UTC).isoformat(),
                },
                indent=2,
            )
            + "\n"
        )
        device = torch.device("cuda")
        index = formula_index(self.structures, self.coconut, self.bench_keys, device)
        held = validation_groups(
            index, self.validation_formulas, self.isomers, SMALLEST_VALIDATION
        )
        train = index.subset(np.setdiff1d(np.arange(len(index.sizes)), held))
        validation = validation_specs(
            index.subset(held),
            FormulaBatches(self.structures, self.bits()).graphs,
            self.formulas,
            self.isomers,
            VALIDATION_SAMPLING_SEED,
            self.wide_from,
        )
        (run_dir / "split.json").write_text(
            json.dumps(
                {
                    "excluded_rows": index.excluded,
                    "train_formulas": len(train.sizes),
                    "train_molecules": int(train.sizes.sum()),
                    "validation_formulas": len(held),
                    "validation_molecules": int(
                        sum(int(spec.valid.sum()) for spec in validation)
                    ),
                    "validation_batches": len(validation),
                },
                indent=2,
            )
            + "\n"
        )
        module = self.module()
        if self.cooldown_from is None:
            source = self.constant(run_dir, module, train, validation)
        else:
            source = self.cooldown_from
        cooled = self.cooldown(run_dir, module, source, train, validation)
        self.export(run_dir, [source, cooled])


if __name__ == "__main__":
    CliApp.run(PretrainGraphEncoderCLI)
