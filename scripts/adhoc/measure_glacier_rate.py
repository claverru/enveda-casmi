import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.store import (
    CONDITION_CLASSES,
    ENERGIES,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    STRUCTURES,
)
from enveda_casmi.glacier.training import load_finetuned, predict_conditioned

WARMUP_PAIRS = 1000


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


class RateCLI(CLISettings):
    model_config = describe(
        "Stage 0b of the one-model ranker (GPU): the GLACIER prediction rate of the "
        "fine-tuned ten-adduct weights on --pairs random (registry structure, "
        "condition) pairs, each predicted at the two energies; the conditions are "
        "drawn from the molecules' own condition slots. Reports pairs/s and "
        "spectra/s (a pair is two spectra) after a warm-up of 1,000 pairs, with the "
        "batch, workers, device and CPU model, to settle the 110 against 566 "
        "spectra-per-second estimates of the iteration loop. Writes the report as JSON"
    )

    root: Path = Field(
        description="Set directory with structures.parquet and the query caches"
    )
    released: Path = Field(description="Released GLACIER best.ckpt")
    checkpoint: Path = Field(description="Fine-tuned GLACIER checkpoint")
    output: Path = Field(description="JSON report to write")
    pairs: int = Field(default=20_000, description="Timed pairs")
    batch: int = Field(default=64, description="GLACIER batch")
    workers: int = Field(default=8, description="Featurization processes")
    device: str = Field(default="cuda", description="Torch device")
    seed: int = Field(default=0, description="Random seed")

    def cli_cmd(self) -> None:
        generator = np.random.default_rng(self.seed)
        smiles = pl.read_parquet(self.root / STRUCTURES, columns=["smiles"])["smiles"]
        slots = np.load(self.root / "condition_slots.npy")
        slots = slots[slots[:, 0, 0] >= 0][:, 0]
        total = self.pairs + WARMUP_PAIRS
        texts = smiles.gather(
            generator.choice(smiles.len(), total, replace=total > smiles.len())
        ).to_list()
        chosen = slots[generator.integers(len(slots), size=total)]
        adducts = [GLACIER_ADDUCTS[int(item)] for item in chosen[:, 0]]
        instruments = [INSTRUMENTS[int(item)] for item in chosen[:, 1]]
        device = torch.device(self.device)
        model = load_finetuned(self.checkpoint, self.released, device)

        def run(start: int, stop: int) -> float:
            rows = range(start, stop)
            begin = time.perf_counter()
            predict_conditioned(
                model,
                [texts[item] for item in rows for _ in ENERGIES],
                [energy for _ in rows for energy in ENERGIES],
                [adducts[item] for item in rows for _ in ENERGIES],
                [instruments[item] for item in rows for _ in ENERGIES],
                self.batch,
                device,
                workers=self.workers,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            return time.perf_counter() - begin

        run(0, WARMUP_PAIRS)
        seconds = run(WARMUP_PAIRS, total)
        report = {
            "pairs": self.pairs,
            "spectra": self.pairs * len(ENERGIES),
            "seconds": seconds,
            "pairs_per_second": self.pairs / seconds,
            "spectra_per_second": self.pairs * len(ENERGIES) / seconds,
            "condition_classes": CONDITION_CLASSES,
            "batch": self.batch,
            "workers": self.workers,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
            "cpu": cpu_model(),
        }
        text = json.dumps(report, indent=2)
        print(text, flush=True)
        self.output.write_text(text)


if __name__ == "__main__":
    CliApp.run(RateCLI)
