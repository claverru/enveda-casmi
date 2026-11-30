import importlib
import json
import shutil
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.bits import CLASS_TWO_BITS
from enveda_casmi.data.dataset import load_bond_marginals
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.training.pretraining import DECODER_PREFIXES

JOINT_PREFIX = "joint.model."
SUITES = {
    "bench-multims2": "bench-multims2",
    "reframe-timstof": "bench-ext",
    "massbank-2026-np": "bench-ext",
}


class ReadDecoderBaselineCLI(CLISettings):
    model_config = describe(
        "Read a decoder on the standalone decoder's OOD set (the cache's ood_meta and "
        "true formulas) through finetune_decoder_standalone's evaluate_decoder_ood: "
        "an exported joint's decoder or a standalone decoder.pt, fed the joint's own "
        "class-2 bit probabilities from the bench packs or the cache's calibrated "
        "blend, so the baseline and its cross reads use one reader"
    )

    joint: Path = Field(description="export_joint.py dataset folder (joint.pt)")
    decoder: Path | None = Field(
        default=None,
        description="Standalone decoder.pt read in place of the joint's decoder",
    )
    bits: Literal["bench", "cache"] = Field(
        default="bench",
        description="Bit probabilities: the joint's from the bench packs, or the "
        "cache's ood_probs.npy",
    )
    cache_dir: Path = Field(description="finetune_decoder_standalone.py cache folder")
    pack: str = Field(default="roles", description="Bench pack the joint encoded")
    samples: int = Field(default=64, description="Decoder samples per molecule")
    output: Path = Field(description="JSON file to write")
    config: Path = Field(
        default=Path("configs/baseline.yaml"), description="Experiment config"
    )
    prepared_root: Path = Field(
        default=Path("data/prepared"), description="Folder of the benches"
    )
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        run(self)


def bench_probabilities(
    cli: ReadDecoderBaselineCLI, meta: pl.DataFrame, bits: int
) -> np.ndarray:
    found = np.zeros((meta.height, bits), np.float16)
    done = np.zeros(meta.height, bool)
    for folder in sorted(set(SUITES.values())):
        molecules = pl.read_parquet(
            cli.prepared_root / folder / "molecules.parquet"
        ).with_row_index("row")
        saved = np.load(
            cli.prepared_root / folder / "packs" / cli.pack / "probabilities.npy",
            mmap_mode="r",
        )
        wanted = meta.with_row_index("position").filter(
            pl.col("subset").replace_strict(SUITES) == folder
        )
        joined = wanted.join(
            molecules.select("molecule_id", "row"), on="molecule_id", how="left"
        )
        if joined["row"].null_count():
            raise ValueError(f"{folder}: molecules missing from the bench")
        positions = joined["position"].to_numpy()
        found[positions] = np.asarray(saved[joined["row"].to_numpy(), CLASS_TWO_BITS])
        done[positions] = True
    if not done.all():
        raise ValueError("molecules without bench probabilities")
    return found


def run(cli: ReadDecoderBaselineCLI) -> None:
    import sys

    here = str(Path(__file__).parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    evaluate_decoder_ood = importlib.import_module(
        "finetune_decoder_standalone"
    ).evaluate_decoder_ood
    config = load_config(cli.config)
    meta = pl.read_parquet(cli.cache_dir / "ood_meta.parquet")
    scratch = cli.output.with_name(f"{cli.output.name}.cache")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    try:
        shutil.copy(cli.cache_dir / "ood_meta.parquet", scratch / "ood_meta.parquet")
        shutil.copy(cli.cache_dir / "ood_formulas.npy", scratch / "ood_formulas.npy")
        if cli.bits == "cache":
            shutil.copy(cli.cache_dir / "ood_probs.npy", scratch / "ood_probs.npy")
        else:
            np.save(
                scratch / "ood_probs.npy",
                bench_probabilities(cli, meta, config.fingerprint.bits),
            )
        if cli.decoder is not None:
            decoder = torch.load(cli.decoder, map_location="cpu", weights_only=True)
        else:
            state = torch.load(
                cli.joint / "joint.pt", map_location="cpu", weights_only=False
            )["state_dict"]
            decoder = {
                name.removeprefix(JOINT_PREFIX): value
                for name, value in state.items()
                if name.startswith(JOINT_PREFIX)
                and name.removeprefix(JOINT_PREFIX).startswith(DECODER_PREFIXES)
            }
        device = torch.device(cli.device)
        model = MoleculeModel(config)
        model.diffusion.marginals.copy_(load_bond_marginals(config.pretraining_dir))
        loaded = model.load_state_dict(decoder, strict=False)
        absent = [
            name for name in loaded.missing_keys if name.startswith(DECODER_PREFIXES)
        ]
        if absent or loaded.unexpected_keys:
            raise ValueError(
                f"decoder weights differ: {absent[:5]} {loaded.unexpected_keys[:5]}"
            )
        model.to(device)
        metrics = evaluate_decoder_ood(model, config, scratch, device, cli.samples)
        record = {
            "joint": str(cli.joint),
            "decoder": None if cli.decoder is None else str(cli.decoder),
            "bits": cli.bits,
            "pack": cli.pack,
            "decoder_tensors": len(decoder),
        } | metrics
        cli.output.parent.mkdir(parents=True, exist_ok=True)
        cli.output.write_text(json.dumps(record, indent=2))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(ReadDecoderBaselineCLI)
