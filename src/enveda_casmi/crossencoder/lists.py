from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.crossencoder.store import GUESSES
from enveda_casmi.crossencoder.worlds import ExcludingSpectralIndex
from enveda_casmi.inference.retrieval import PoolIndex, SpectralIndex

CHUNK = 256
WORLDS_LISTED = 2


def spectral_frame(
    memory,
    tolerance: float,
    queries: torch.Tensor,
    owners: torch.Tensor,
    masses: np.ndarray,
    molecule_ids: list[str],
    structures: np.ndarray,
    banned: list[np.ndarray] | None,
) -> pl.DataFrame:
    with torch.inference_mode():
        if banned is None:
            found = SpectralIndex(memory, tolerance).lists(
                queries, owners, masses, GUESSES + 1
            )
        else:
            found = ExcludingSpectralIndex(memory, tolerance).excluding(
                queries, owners, masses, GUESSES, banned
            )
    kept = [
        [
            (item, score)
            for item, score in zip(ids, scores, strict=True)
            if banned is not None or item != structures[place]
        ][:GUESSES]
        for place, (ids, scores) in enumerate(found)
    ]
    return pl.DataFrame(
        {
            "molecule_id": molecule_ids,
            "spectral_ids": [[item for item, _ in part] for part in kept],
            "spectral_scores": [[float(score) for _, score in part] for part in kept],
        },
        schema={
            "molecule_id": pl.String,
            "spectral_ids": pl.List(pl.Int64),
            "spectral_scores": pl.List(pl.Float64),
        },
    )


def pool_shards(
    index: PoolIndex,
    holder,
    saved: np.ndarray,
    masses: np.ndarray,
    molecule_ids: list[str],
    depth: int,
    folder: Path,
    device: torch.device,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    order = np.argsort(masses, kind="stable")
    chunks = [order[start : start + CHUNK] for start in range(0, len(order), CHUNK)]
    for number, chosen in enumerate(tqdm(chunks, desc="pool")):
        path = folder / f"chunk-{number:05d}.parquet"
        if path.exists():
            continue
        both = [
            torch.from_numpy(np.asarray(saved[chosen, world]).astype(np.float32))
            for world in range(WORLDS_LISTED)
        ]
        found = index.lists(
            holder,
            torch.cat(both).to(device),
            np.tile(masses[chosen], WORLDS_LISTED),
            depth,
        )
        frame = pl.DataFrame(
            {
                "molecule_id": [molecule_ids[item] for item in chosen] * WORLDS_LISTED,
                "world": np.repeat(np.arange(WORLDS_LISTED), len(chosen)),
                "fingerprint_ids": [ids for ids, _ in found],
                "fingerprint_scores": [
                    [float(value) for value in scores] for _, scores in found
                ],
            },
            schema={
                "molecule_id": pl.String,
                "world": pl.Int64,
                "fingerprint_ids": pl.List(pl.Int64),
                "fingerprint_scores": pl.List(pl.Float64),
            },
        )
        frame.write_parquet(path.with_suffix(".partial"))
        path.with_suffix(".partial").rename(path)


def pool_frame(folder: Path, world: int) -> pl.DataFrame:
    return (
        pl.concat(
            [pl.read_parquet(path) for path in sorted(folder.glob("chunk-*.parquet"))]
        )
        .filter(pl.col("world") == world)
        .drop("world")
    )
