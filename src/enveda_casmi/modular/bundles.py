import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    INTENSITIES,
    MZS,
    MoleculeDataset,
    batch_to,
    spectrum_tensors,
)
from enveda_casmi.kaggle import copy_package
from enveda_casmi.modeling.memory import EmbeddingMemory
from enveda_casmi.modular.joint import MEMORY_EMBEDDINGS, MEMORY_OWNERS, JointModel
from enveda_casmi.training.splits import bank_rows, labelled_spectra

ROOT = Path(__file__).resolve().parents[3]
PREPARED = "prepared"
BATCH_TOKENS = 262144
BATCH_SPECTRA = 32768


def copy_code(
    target: Path,
    pipeline_scripts: tuple[str, ...] = ("joint_novo.py",),
) -> None:
    copy_package(target)
    pipeline = target / "scripts" / "pipeline"
    pipeline.mkdir(parents=True)
    for name in ("__init__.py", *pipeline_scripts):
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


def bank_memory(
    joint: JointModel,
    config: ExperimentConfig,
    device,
    held: pl.DataFrame | None = None,
) -> None:
    excluded = labelled_spectra(config).head(0) if held is None else held
    bank = MoleculeDataset(bank_rows(config, excluded), config, training=False)
    arrays = replace(
        bank.arrays,
        mzs=np.load(config.spectra_dir / MZS),
        intensities=np.load(config.spectra_dir / INTENSITIES),
    )
    encoder = joint.model.encoder
    encoder.memory.reset()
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


def link_structures(config: ExperimentConfig, output: Path) -> None:
    structures = output / PREPARED / config.structures_dir.name
    structures.mkdir(parents=True)
    for path in sorted(config.structures_dir.iterdir()):
        os.link(path, structures / path.name)


def save_memory_arrays(memory: EmbeddingMemory, output: Path) -> None:
    np.save(output / MEMORY_EMBEDDINGS, memory.embeddings.cpu().numpy())
    np.save(output / MEMORY_OWNERS, memory.owners.cpu().numpy())
