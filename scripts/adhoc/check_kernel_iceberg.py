import json
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp
from torch import nn

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.peaks import STORES, iceberg_predictor, stored_index
from enveda_casmi.crossencoder.store import (
    CONDITION_SLOTS,
    CONDITIONS,
    ENERGIES,
    INSTRUMENTS,
    MOLECULES,
    PAIR_ROWS,
    PREDICTED_EACH,
    PREDICTED_HEIGHT,
    PREDICTED_MZ,
    STRUCTURES,
    WORLDS,
    candidate_file,
    pack_directory,
)

TOLERANCE = 0.005
LINEAR = F.linear
MATMUL = torch.Tensor.__matmul__


class CheckKernelIceberg(CLISettings):
    model_config = describe(
        "CPU check of predict_ranker.py's ICEBERG stage against the shared store: picks "
        "--per-class stored (structure key, condition class) pairs of every class whose "
        "structure is in --registry, builds a scratch set with one molecule per pair, runs "
        "the kernel's predicted_peaks on it and compares each energy block's 16 peaks with "
        "the store's (peaks matched within .005 Da: cosine, match rate, height error); "
        "--tf32 rounds matrix-product inputs to TF32 to mimic the store's GPU precision, "
        "--control compares against the store's other instrument (QTOF and Orbitrap "
        "swapped) as a negative control"
    )

    work: Path = Field(description="Scratch set directory, replaced")
    registry: Path = Field(
        default=Path("outputs/experiments/one-model-ranker/fold0/holdout"),
        description="Set whose structures.parquet maps store keys to SMILES",
    )
    weights: Path = Field(
        default=Path(
            "outputs/experiments/forward-models/iceberg-gen/inten/export/iceberg.pt"
        ),
        description="iceberg.pt the store was built with",
    )
    store: Path = Field(default=STORES / "iceberg", description="Shared ICEBERG store")
    per_class: int = Field(default=3, description="Stored pairs picked per class")
    batch: int = Field(default=128, description="Structures per ICEBERG forward pass")
    tf32: bool = Field(default=False, description="Round matmul inputs to TF32")
    control: bool = Field(default=False, description="Compare the other instrument")
    threads: int = Field(default=4, description="Torch threads")

    def cli_cmd(self) -> None:
        from scripts.pipeline.predict_ranker import (
            PACK,
            predicted_folder,
            predicted_peaks,
        )

        torch.set_num_threads(self.threads)
        if self.tf32:
            emulate_tf32()
        index, chunks = stored_index(self.store)
        index = index.join(
            pl.read_parquet(self.registry / STRUCTURES, columns=["key", "smiles"]),
            on="key",
        )
        picked = (
            index.sort(pl.col("key").hash(7))
            .group_by("class", maintain_order=True)
            .head(self.per_class)
            .sort("class", "key")
        )
        table = picked.unique("key", keep="first", maintain_order=True).select(
            "key", "smiles"
        )
        sid = {key: number for number, key in enumerate(table["key"])}
        scratch_set(self.work, table, picked, sid, PACK)
        started = time.perf_counter()
        predicted_peaks(
            self.work,
            "iceberg",
            iceberg_predictor(cpu_iceberg(self.weights), self.batch),
        )
        seconds = time.perf_counter() - started
        spectra = len(ENERGIES) * picked.height
        if self.control:
            picked = (
                picked.select("key", "class")
                .with_columns(
                    asked=pl.col("class"),
                    swapped=(
                        pl.col("class") // len(INSTRUMENTS) * len(INSTRUMENTS)
                        + pl.when(
                            pl.col("class") % len(INSTRUMENTS)
                            == INSTRUMENTS.index("QTOF")
                        )
                        .then(INSTRUMENTS.index("Orbitrap"))
                        .otherwise(INSTRUMENTS.index("QTOF"))
                    ).cast(pl.Int16),
                )
                .drop("class")
                .rename({"swapped": "class"})
                .join(index, on=["key", "class"])
            )
        else:
            picked = picked.with_columns(asked=pl.col("class"))
        folder = predicted_folder(self.work, "iceberg")
        found = compared(
            picked,
            chunks,
            sid,
            np.load(folder / PAIR_ROWS),
            np.load(folder / PREDICTED_MZ),
            np.load(folder / PREDICTED_HEIGHT).astype(np.float64),
        )
        found |= {
            "classes": picked["asked"].n_unique(),
            "structures": table.height,
            "cpu_seconds": round(seconds, 1),
            "cpu_spectra_per_second": round(spectra / seconds, 2)
            if not self.control
            else None,
        }
        print(json.dumps(found, indent=1))


def cpu_iceberg(weights: Path):
    from enveda_casmi.iceberg.model import Iceberg

    return Iceberg.load(weights, torch.device("cpu"))


def rounded(value):
    if value is None or value.dtype != torch.float32:
        return value
    bits = value.contiguous().view(torch.int32)
    return ((bits + 0x1000) & ~0x1FFF).view(torch.float32)


def gru_cell(self, values, hidden):
    gates_in = F.linear(values, self.weight_ih, self.bias_ih)
    gates_hidden = F.linear(hidden, self.weight_hh, self.bias_hh)
    in_r, in_z, in_n = gates_in.chunk(3, 1)
    hidden_r, hidden_z, hidden_n = gates_hidden.chunk(3, 1)
    reset = torch.sigmoid(in_r + hidden_r)
    update = torch.sigmoid(in_z + hidden_z)
    new = torch.tanh(in_n + reset * hidden_n)
    return (1 - update) * new + update * hidden


def emulate_tf32() -> None:
    F.linear = lambda values, weight, bias=None: LINEAR(
        rounded(values), rounded(weight), bias
    )
    torch.Tensor.__matmul__ = lambda left, right: MATMUL(rounded(left), rounded(right))
    nn.GRUCell.forward = gru_cell


def scratch_set(
    work: Path, table: pl.DataFrame, picked: pl.DataFrame, sid: dict, name: str
) -> None:
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    table.write_parquet(work / STRUCTURES)
    size = picked.height
    pl.DataFrame({"molecule_id": [f"m{item}" for item in range(size)]}).write_parquet(
        work / MOLECULES
    )
    slots = np.full((size, CONDITIONS, 2), -1, np.int8)
    classes = picked["class"].to_numpy()
    slots[:, 0, 0] = classes // len(INSTRUMENTS)
    slots[:, 0, 1] = classes % len(INSTRUMENTS)
    np.save(work / CONDITION_SLOTS, slots)
    pack = pack_directory(work, name)
    pack.mkdir(parents=True)
    frame = pl.DataFrame(
        {
            "molecule": np.arange(size, dtype=np.int32),
            "sid": np.array([sid[key] for key in picked["key"]], np.int32),
        }
    )
    for world in range(len(WORLDS)):
        (frame if world == 0 else frame.head(0)).write_parquet(
            pack / candidate_file(world)
        )


def grouped(mzs: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = heights > 0
    order = np.argsort(mzs[keep])
    mzs, heights = mzs[keep][order].astype(np.float64), heights[keep][order]
    if not len(mzs):
        return mzs, heights
    group = np.cumsum(np.concatenate([[True], np.diff(mzs) > TOLERANCE])) - 1
    return (
        np.bincount(group, weights=mzs) / np.bincount(group),
        np.bincount(group, weights=heights),
    )


def aligned(first, second) -> tuple[np.ndarray, np.ndarray]:
    both = np.sort(np.concatenate([first[0], second[0]]))
    centres = both[np.concatenate([[True], np.diff(both) > TOLERANCE])]
    vectors = []
    for mzs, heights in (first, second):
        vector = np.zeros(len(centres))
        np.add.at(
            vector, np.abs(centres[None, :] - mzs[:, None]).argmin(axis=1), heights
        )
        vectors.append(vector)
    return vectors[0], vectors[1]


def compared(picked, chunks, sid, rows, mz, height) -> dict:
    cosines, matched, errors, same = [], [], [], 0
    for key, asked, chunk, row in picked.select(
        "key", "asked", "chunk", "row"
    ).iter_rows():
        ours = rows[sid[key], asked]
        stored_mz = np.load(chunks[chunk] / "mz.npy", mmap_mode="r")[row]
        stored_height = np.load(chunks[chunk] / "height.npy", mmap_mode="r")[row]
        same += bool(np.allclose(mz[ours], stored_mz, atol=TOLERANCE))
        for energy in range(len(ENERGIES)):
            block = slice(energy * PREDICTED_EACH, (energy + 1) * PREDICTED_EACH)
            predicted = grouped(mz[ours, block], height[ours, block])
            stored = grouped(stored_mz[block], stored_height[block].astype(np.float64))
            if not len(predicted[0]) and not len(stored[0]):
                continue
            first, second = aligned(predicted, stored)
            both = (first > 0) & (second > 0)
            matched.append(both.sum() / max((second > 0).sum(), 1))
            errors.extend(np.abs(first[both] - second[both]))
            cosines.append(
                float(
                    first
                    @ second
                    / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-12)
                )
            )
    return {
        "pairs": picked.height,
        "same_peaks_same_order": same,
        "cosine_mean": round(float(np.mean(cosines)), 4),
        "cosine_p01": round(float(np.quantile(cosines, 0.01)), 4),
        "cosine_min": round(float(np.min(cosines)), 4),
        "peaks_matched": round(float(np.mean(matched)), 4),
        "height_error_mean": round(float(np.mean(errors)), 4),
    }


if __name__ == "__main__":
    CliApp.run(CheckKernelIceberg)
