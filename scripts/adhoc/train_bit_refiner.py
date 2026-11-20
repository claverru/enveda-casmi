import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as L
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.mist.model import FINAL_BITS, Mist
from enveda_casmi.modular.fingerprints import FRAGMENT_SPECTRA
from enveda_casmi.modular.refiner import BitRefiner

sys.path.insert(0, str(Path(__file__).parent))
from finetune_mist import CROSS_FOLDS

PRECISION_BITS = 64


class RefinerCLI(CLISettings):
    model_config = describe(
        "Trains the bit refiner (enveda_casmi.modular.refiner) on the frozen "
        "cross-fit inputs of build_refiner_inputs.py: the top --candidates bits of "
        "the mean of the encoder's and MIST's fingerprints, each a token of its bit "
        "embedding, the three logits and the bit's radius 0-1 share "
        "(build_bit_radii.py shares.npy), plus a formula token, through a small "
        "pre-norm transformer whose bit tokens also cross-attend to MIST's token "
        "states of up to 4 of the molecule's cached spectra (drawn each step), "
        "computed on the fly by the --fold checkpoint that held the structure out; "
        "refined logit = the mean's logit + a zero-initialised head. BCE on the "
        "candidates against the truth (--radius-weight W: 1 + W on radius 0-1 "
        "on-bits, 1 + W x share on off-bits). --validation of the structures held "
        "out; per epoch val/bce, top-64 recall (all, radius 0-1) and false bits of "
        "the refined and the mean fingerprint. AdamW, warm-up then cosine, bf16. "
        "Writes data.json, timing.json, metrics/ and refiner.pt"
    )

    inputs: Path = Field(description="Folder of build_refiner_inputs.py")
    annotations: Path = Field(description="Folder of build_mist_annotations.py")
    mists: tuple[Path, Path] = Field(
        description="finetune_mist.py --fold 0 and --fold 1 checkpoints"
    )
    shares: Path = Field(description="shares.npy of build_bit_radii.py")
    output: Path = Field(description="Run directory to write")
    candidates: int = Field(default=512, description="Candidate bits per molecule")
    steps: int = Field(default=6000, description="Optimizer steps")
    batch_size: int = Field(default=128, description="Molecules per step")
    learning_rate: float = Field(default=3e-4, description="Peak learning rate")
    warmup: int = Field(default=300, description="Linear warm-up steps")
    weight_decay: float = Field(default=0.01, description="AdamW weight decay")
    radius_weight: float = Field(default=0.0, description="Extra weight on radius 0-1")
    validation: float = Field(default=0.05, description="Share of structures held out")
    workers: int = Field(default=4, description="Loader workers")
    seed: int = Field(default=20261115, description="Seed")
    device: str = Field(default="gpu", description="Lightning accelerator")
    precision: str = Field(default="bf16-mixed", description="Lightning precision")

    def cli_cmd(self) -> None:
        run(self)


class RefinerInputs(Dataset):
    def __init__(self, cli: RefinerCLI, indexes: np.ndarray, training: bool):
        self.cli = cli
        self.indexes = indexes
        self.training = training
        saved = np.load(cli.inputs / "arrays.npz")
        self.small = {
            name: saved[name]
            for name in ("structures", "formulas", "fingerprints", "inner")
        }
        rows = pl.read_parquet(
            cli.annotations / "rows.parquet", columns=["position", "structure"]
        ).sort("structure", "position")
        structures = rows["structure"].to_numpy()
        self.positions = rows["position"].to_numpy()
        self.starts = np.searchsorted(structures, self.small["structures"])
        self.stops = np.searchsorted(structures, self.small["structures"], "right")
        self.arrays = None

    def __len__(self) -> int:
        return len(self.indexes)

    def __getitem__(self, index: int) -> int:
        return int(self.indexes[index])

    def collate(self, chosen: list[int]) -> dict:
        if self.arrays is None:
            self.arrays = {
                name: np.load(self.cli.inputs / f"{name}.npy", mmap_mode="r")
                for name in ("encoder", "mist")
            } | {
                name: np.load(self.cli.annotations / f"{name}.npy", mmap_mode="r")
                for name in ("tokens", "intensities", "adducts")
            }
        chosen = np.sort(np.array(chosen))
        random = np.random if self.training else np.random.default_rng(0)
        spectra, owners, slots = [], [], []
        for owner, index in enumerate(chosen):
            mine = self.positions[self.starts[index] : self.stops[index]]
            if len(mine) > FRAGMENT_SPECTRA:
                mine = np.sort(random.choice(mine, FRAGMENT_SPECTRA, replace=False))
            spectra.append(mine)
            owners.append(np.full(len(mine), owner))
            slots.append(np.arange(len(mine)))
        spectra = np.concatenate(spectra)
        order = np.argsort(spectra)
        tokens = np.empty((len(spectra), *self.arrays["tokens"].shape[1:]), np.uint8)
        intensities = np.empty((len(spectra), self.arrays["intensities"].shape[1]))
        tokens[order] = self.arrays["tokens"][spectra[order]]
        intensities[order] = self.arrays["intensities"][spectra[order]]
        owners = np.concatenate(owners)
        found = {
            "encoder": np.asarray(self.arrays["encoder"][chosen]),
            "mist": np.asarray(self.arrays["mist"][chosen]),
            "formulas": self.small["formulas"][chosen].astype(np.int64),
            "fingerprints": self.small["fingerprints"][chosen],
            "inner": self.small["inner"][chosen],
            "tokens": tokens,
            "intensities": intensities.astype(np.float32),
            "adducts": np.asarray(self.arrays["adducts"][spectra]).astype(np.int64),
            "owners": owners.astype(np.int64),
            "slots": np.concatenate(slots).astype(np.int64),
            "folds": (self.small["structures"][chosen][owners] % CROSS_FOLDS).astype(
                np.int64
            ),
        }
        return {name: torch.from_numpy(value) for name, value in found.items()}


def unpacked(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=packed.device)
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, :FINAL_BITS].float()


def top_counts(probabilities: torch.Tensor, truth: torch.Tensor, inner: torch.Tensor):
    top = probabilities.topk(PRECISION_BITS, dim=1).indices
    hits = truth.gather(1, top)
    return hits.sum(), inner.gather(1, top).sum(), (1 - hits).sum()


class RefinerModule(L.LightningModule):
    def __init__(self, cli: RefinerCLI):
        super().__init__()
        self.cli = cli
        self.mists = [Mist.load(path, torch.device("cpu")) for path in cli.mists]
        self.refiner = BitRefiner(
            torch.from_numpy(np.load(cli.shares)),
            candidates=cli.candidates,
            fragments=self.mists[0].settings["hidden"],
        )
        self.started = None
        self.sums = None

    def on_fit_start(self) -> None:
        for model in self.mists:
            model.to(self.device).eval().requires_grad_(False)

    def fragments(self, batch: dict) -> tuple:
        tokens = batch["tokens"]
        states = torch.zeros(
            *tokens.shape[:2], self.mists[0].settings["hidden"], device=tokens.device
        )
        with torch.no_grad():
            for fold, model in enumerate(self.mists):
                mine = batch["folds"] == fold
                if mine.any():
                    states[mine] = model.encode(
                        tokens[mine], batch["intensities"][mine], batch["adducts"][mine]
                    )[1].float()
        return states, batch["intensities"], batch["owners"], batch["slots"]

    def losses(self, batch: dict) -> tuple:
        truth, inner = unpacked(batch["fingerprints"]), unpacked(batch["inner"])
        top, logits = self.refiner(
            batch["encoder"], batch["mist"], batch["formulas"], self.fragments(batch)
        )
        labels = truth.gather(1, top)
        weights = 1 + self.cli.radius_weight * (
            inner.gather(1, top) + (1 - labels) * self.refiner.shares[top]
        )
        bce = F.binary_cross_entropy_with_logits(logits.float(), labels, weights)
        return bce, top, logits, truth, inner

    def training_step(self, batch: dict, index: int) -> torch.Tensor:
        bce = self.losses(batch)[0]
        self.log("train/bce", bce, batch_size=len(batch["encoder"]))
        return bce

    def on_validation_epoch_start(self) -> None:
        self.sums = torch.zeros(10, device=self.device)

    def validation_step(self, batch: dict, index: int) -> None:
        bce, top, logits, truth, inner = self.losses(batch)
        mean = (batch["encoder"].float() + batch["mist"].float()) / 2
        refined = mean.scatter(1, top, logits.float().sigmoid())
        self.sums += torch.stack(
            [
                bce * len(truth),
                torch.tensor(len(truth), device=self.device, dtype=torch.float32),
                truth.sum(),
                inner.sum(),
                *top_counts(refined, truth, inner),
                *top_counts(mean, truth, inner),
            ]
        )

    def on_validation_epoch_end(self) -> None:
        bce, count, truth, inner, *counts = self.sums
        hits, inner_hits, false, mean_hits, mean_inner_hits, mean_false = counts
        self.log_dict(
            {
                "val/bce": bce / count,
                "val/recall": hits / truth,
                "val/inner_recall": inner_hits / inner,
                "val/false_bits": false / count,
                "val/mean_recall": mean_hits / truth,
                "val/mean_inner_recall": mean_inner_hits / inner,
                "val/mean_false_bits": mean_false / count,
            }
        )

    def on_train_start(self) -> None:
        self.started = time.time()

    def on_train_end(self) -> None:
        elapsed = time.time() - self.started
        steps = self.trainer.global_step
        (self.cli.output / "timing.json").write_text(
            json.dumps(
                {
                    "steps": steps,
                    "seconds": round(elapsed, 2),
                    "seconds_per_step": elapsed / max(steps, 1),
                },
                indent=2,
            )
        )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.refiner.parameters(),
            lr=self.cli.learning_rate,
            weight_decay=self.cli.weight_decay,
        )
        warmup, total = self.cli.warmup, self.cli.steps

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def run(cli: RefinerCLI) -> None:
    L.seed_everything(cli.seed, workers=True)
    structures = np.load(cli.inputs / "arrays.npz")["structures"]
    order = np.random.default_rng(cli.seed).permutation(len(structures))
    held = round(cli.validation * len(order))
    datasets = {
        "validation": RefinerInputs(cli, np.sort(order[:held]), False),
        "training": RefinerInputs(cli, order[held:], True),
    }
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=cli.batch_size,
            shuffle=name == "training",
            drop_last=name == "training",
            collate_fn=dataset.collate,
            num_workers=cli.workers,
            persistent_workers=cli.workers > 0,
        )
        for name, dataset in datasets.items()
    }
    cli.output.mkdir(parents=True, exist_ok=True)
    stats = {
        "structures": len(order),
        "training": len(order) - held,
        "validation": held,
        "batches_per_pass": len(loaders["training"]),
        "passes": round(cli.steps / len(loaders["training"]), 2),
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    np.save(cli.output / "validation_structures.npy", structures[np.sort(order[:held])])
    print(
        json.dumps({key: value for key, value in stats.items() if key != "settings"}),
        flush=True,
    )
    module = RefinerModule(cli)
    trainer = L.Trainer(
        accelerator=cli.device,
        devices=1,
        precision=cli.precision,
        max_steps=cli.steps,
        max_epochs=-1,
        logger=CSVLogger(cli.output, name="metrics", version=""),
        log_every_n_steps=50,
        enable_checkpointing=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, loaders["training"], loaders["validation"])
    trainer.validate(module, loaders["validation"])
    torch.save({"refiner": module.refiner.checkpoint()}, cli.output / "refiner.pt")


if __name__ == "__main__":
    CliApp.run(RefinerCLI)
