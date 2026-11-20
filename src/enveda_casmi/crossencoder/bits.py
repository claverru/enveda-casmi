from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from enveda_casmi.crossencoder.store import BITS, MOLECULES, PROBABILITIES, TOP_BITS
from enveda_casmi.modular.joint import noised_bits

CLASS_TWO_BITS = 1
CONFIDENT = 0.5
BATCH = 32
STATISTICS = ("recall", "false_mass", "confident_false")
STRATA = {"novel": True, "relative": False}


@dataclass
class BitSet:
    name: str
    members: np.ndarray
    probabilities: torch.Tensor
    truth: torch.Tensor
    novel: np.ndarray


def noised(probabilities: torch.Tensor, truth: torch.Tensor, bit_noise: float):
    size = len(probabilities)
    draw = torch.rand(size, 1, device=probabilities.device)
    return noised_bits(probabilities, truth, bit_noise * (0.5 + 0.5 * draw))


def load_bits(
    root: Path, pack: Path, labelled: np.ndarray, limit: int, seed: int
) -> BitSet:
    molecules = pl.read_parquet(root / MOLECULES)
    chosen = np.random.default_rng(seed).permutation(molecules.height)[:limit]
    members = np.sort(chosen)
    saved = np.load(pack / PROBABILITIES, mmap_mode="r")
    structures = molecules["structure"].to_numpy()[members]
    truth = np.unpackbits(np.asarray(labelled[structures]), axis=1)[:, :BITS]
    return BitSet(
        root.name,
        members,
        torch.from_numpy(np.asarray(saved[members, CLASS_TWO_BITS]).astype(np.float32)),
        torch.from_numpy(truth.astype(bool)),
        molecules["novel"].to_numpy()[members],
    )


def noised_batches(
    probabilities: torch.Tensor,
    truth: torch.Tensor,
    bit_noise: float,
    draws: int,
    seed: int,
):
    torch.manual_seed(seed)
    for _ in range(draws if bit_noise > 0 else 1):
        order = (truth.sum(1) + torch.rand(len(truth))).argsort()
        starts = torch.randperm(-(-len(order) // BATCH)) * BATCH
        for start in starts.tolist():
            index = order[start : start + BATCH]
            found = probabilities[index]
            if bit_noise > 0:
                found = noised(found, truth[index].float(), bit_noise)
            yield index, found


def top_statistics(probabilities: torch.Tensor, truth: torch.Tensor) -> dict:
    top = probabilities.topk(TOP_BITS, dim=1)
    hit = truth.gather(1, top.indices)
    return {
        "recall": hit.sum(1).float() / truth.sum(1).clamp(min=1),
        "false_mass": (top.values * ~hit).sum(1),
        "confident_false": ((top.values >= CONFIDENT) & ~hit).sum(1).float(),
    }


def molecule_statistics(bits: BitSet, bit_noise: float, draws: int, seed: int) -> dict:
    sums = {name: torch.zeros(len(bits.members)) for name in STATISTICS}
    for index, found in noised_batches(
        bits.probabilities, bits.truth, bit_noise, draws, seed
    ):
        for name, value in top_statistics(found, bits.truth[index]).items():
            sums[name][index] += value
    runs = draws if bit_noise > 0 else 1
    return {name: (value / runs).numpy() for name, value in sums.items()}


def stratum_means(statistics: dict, novel: np.ndarray) -> dict:
    found = {}
    for name, flag in STRATA.items():
        chosen = novel == flag
        if chosen.any():
            found[name] = {
                "rows": int(chosen.sum()),
                **{
                    key: float(value[chosen].mean())
                    for key, value in statistics.items()
                },
            }
    return found
