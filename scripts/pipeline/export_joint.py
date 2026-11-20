import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    INTENSITIES,
    MZS,
    MoleculeDataset,
    batch_to,
    spectrum_tensors,
)
from enveda_casmi.kaggle import copy_package
from enveda_casmi.modular.joint import MEMORY_EMBEDDINGS, MEMORY_OWNERS, JointModel
from enveda_casmi.provenance import sha256_file, write_manifest
from enveda_casmi.training.lightning import bank_rows, labelled_spectra
from scripts.pipeline.joint_novo import CHECKPOINT, CONFIG

ROOT = Path(__file__).resolve().parents[2]
PREPARED = "prepared"
BATCH_TOKENS = 262144
BATCH_SPECTRA = 32768


class ExportJointCLI(CLISettings):
    model_config = describe(
        "Package a joint checkpoint for scripts.pipeline.joint_novo: the checkpoint "
        "(hard link), the encoder screen's resolved config, the bank's kNN memory "
        "(every labelled spectrum embedded by the joint encoder in float16, with its "
        "owners), the structures cache (hard links) and the code"
    )

    checkpoint: Path = Field(description="Joint checkpoint (final.ckpt)")
    encoder: Path = Field(description="Encoder screen checkpoint (config)")
    output: Path = Field(description="New dataset directory")
    device: str = Field(default="cuda", description="Torch device")

    def cli_cmd(self) -> None:
        saved = torch.load(
            self.encoder, map_location="cpu", weights_only=False, mmap=True
        )
        resolved = saved["hyper_parameters"]["config"]
        config = ExperimentConfig.model_validate(
            resolved | {"trainer": resolved["trainer"] | {"num_workers": 0}}
        )
        device = torch.device(self.device)
        joint = JointModel.load(self.checkpoint, config, False)
        joint.to(device).eval()
        bank_memory(joint, config, device)
        self.output.mkdir(parents=True)
        memory = joint.model.encoder.memory
        np.save(self.output / MEMORY_EMBEDDINGS, memory.embeddings.cpu().numpy())
        np.save(self.output / MEMORY_OWNERS, memory.owners.cpu().numpy())
        os.link(self.checkpoint, self.output / CHECKPOINT)
        (self.output / CONFIG).write_text(yaml.safe_dump(resolved, sort_keys=False))
        structures = self.output / PREPARED / config.structures_dir.name
        structures.mkdir(parents=True)
        for path in sorted(config.structures_dir.iterdir()):
            os.link(path, structures / path.name)
        copy_code(self.output / "code")
        write_manifest(
            self.output,
            "joint",
            {
                "checkpoint_sha256": sha256_file(self.checkpoint),
                "structures": config.structures_dir.name,
                "spectra": config.spectra_dir.name,
                "bank_spectra": int((memory.owners >= 0).sum()),
            },
            [
                str(self.checkpoint.expanduser().resolve()),
                str(self.encoder.expanduser().resolve()),
            ],
        )


def copy_code(directory: Path) -> None:
    copy_package(directory)
    pipeline = directory / "scripts" / "pipeline"
    pipeline.mkdir(parents=True)
    for name in ("__init__.py", "joint_novo.py"):
        shutil.copy2(ROOT / "scripts" / "pipeline" / name, pipeline / name)
    shutil.copy2(ROOT / "scripts" / "__init__.py", pipeline.parent / "__init__.py")


def token_batches(tokens: np.ndarray) -> list[tuple[int, int]]:
    cumulative = np.concatenate(([0], np.cumsum(tokens)))
    bounds, start = [], 0
    while start < len(tokens):
        end = int(
            np.searchsorted(cumulative, cumulative[start] + BATCH_TOKENS, "right")
        )
        end = min(max(end - 1, start + 1), start + BATCH_SPECTRA)
        bounds.append((start, end))
        start = end
    return bounds


def bank_memory(joint: JointModel, config: ExperimentConfig, device) -> None:
    bank = MoleculeDataset(
        bank_rows(config, labelled_spectra(config).head(0)), config, training=False
    )
    arrays = replace(
        bank.arrays,
        mzs=np.load(config.spectra_dir / MZS),
        intensities=np.load(config.spectra_dir / INTENSITIES),
    )
    encoder = joint.model.encoder
    order = np.argsort(arrays.counts[bank.positions], kind="stable")
    positions = bank.positions[order]
    owners = np.repeat(bank.group_structures, np.diff(bank.offsets))[order]
    bounds = token_batches(arrays.counts[positions].astype(np.int64) + 1)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
        for start, end in tqdm(bounds, desc="memory", mininterval=30):
            spectra = positions[start:end]
            rows = bank.row_positions[spectra]
            batch = batch_to(spectrum_tensors(arrays, spectra, rows), device)
            queries = encoder.memory.encode(encoder.backbone_tokens(batch)[3])
            encoder.memory.update(
                torch.from_numpy(rows.astype(np.int64)).to(device),
                queries,
                torch.from_numpy(owners[start:end].astype(np.int64)).to(device),
            )
    encoder.memory.embeddings = encoder.memory.embeddings.half()


if __name__ == "__main__":
    CliApp.run(ExportJointCLI)
