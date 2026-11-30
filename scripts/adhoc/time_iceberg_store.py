import time
from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.peaks import (
    STORES,
    iceberg_predictor,
    keyed_pairs,
    stored_index,
)
from enveda_casmi.crossencoder.store import ENERGIES, GLACIER_ADDUCTS, INSTRUMENTS
from enveda_casmi.training.runs import configure_process


class TimeIcebergStore(CLISettings):
    model_config = describe(
        "Measured ETA of build_crossencoder_caches.py iceberg-predicted on a set (GPU): counts the "
        "store's missing pairs and the distinct ICEBERG inputs (instrument classes that map to one "
        "input predicted once), times iceberg_predictor on --pairs evenly spaced missing pairs and "
        "prints spectra a second and the build's ETA"
    )

    output: Path = Field(description="Set directory")
    packs: tuple[str, ...] = Field(description="Pack names whose candidates are read")
    weights: Path = Field(description="iceberg.pt of the port")
    store: Path = Field(default=STORES / "iceberg", description="Shared ICEBERG store")
    batch: int = Field(default=128, description="Structures per ICEBERG forward pass")
    pairs: int = Field(default=2000, description="Missing pairs timed")
    threads: int = Field(default=4, description="Torch threads")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        from enveda_casmi.iceberg.model import Iceberg
        from scripts.adhoc.build_crossencoder_caches import store_keys

        configure_process(self.threads)
        table, pairs = store_keys(self.output, self.packs)
        missing = keyed_pairs(table["key"], pairs).unique(["key", "class"])
        if self.store.exists():
            stored, _ = stored_index(self.store)
            if stored.height:
                missing = missing.join(
                    stored.select("key", "class"), on=["key", "class"], how="anti"
                )
        missing = missing.sort("key", "class")
        classes = missing["class"].to_numpy()
        adducts = [GLACIER_ADDUCTS[item // len(INSTRUMENTS)] for item in classes]
        instruments = [INSTRUMENTS[item % len(INSTRUMENTS)] for item in classes]
        mapped = ["QTOF" if name == "QTOF" else "Orbitrap" for name in instruments]
        inputs = len(set(zip(missing["key"].to_list(), adducts, mapped, strict=True)))
        print(
            f"{missing.height:,} missing pairs, {inputs:,} distinct ICEBERG inputs per energy "
            f"({1 - inputs / max(missing.height, 1):.1%} duplicates)",
            flush=True,
        )
        if not missing.height:
            return
        rows = np.linspace(
            0, missing.height - 1, min(self.pairs, missing.height)
        ).astype(np.int64)
        smiles = table["smiles"].gather(missing[rows]["sid"]).to_list()
        request = (
            [text for text in smiles for _ in ENERGIES],
            [energy for _ in smiles for energy in ENERGIES],
            [adducts[row] for row in rows for _ in ENERGIES],
            [instruments[row] for row in rows for _ in ENERGIES],
        )
        timed = len(
            set(
                zip(
                    request[0],
                    request[1],
                    request[2],
                    ["QTOF" if name == "QTOF" else "Orbitrap" for name in request[3]],
                    strict=True,
                )
            )
        )
        device = torch.device(self.device)
        predict = iceberg_predictor(Iceberg.load(self.weights, device), self.batch)
        predict(*(part[:256] for part in request))
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        predict(*request)
        if device.type == "cuda":
            torch.cuda.synchronize()
        rate = timed / (time.perf_counter() - started)
        print(
            f"{rate:.0f} spectra/s, ETA {inputs * len(ENERGIES) / rate / 3600:.1f} h",
            flush=True,
        )


def main() -> None:
    CliApp.run(TimeIcebergStore)


if __name__ == "__main__":
    main()
