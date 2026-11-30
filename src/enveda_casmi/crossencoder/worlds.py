from contextlib import contextmanager
from pathlib import Path

import numpy as np
import polars as pl
import torch

from enveda_casmi.crossencoder.store import POLARITIES, ROLL_SIMILARITY
from enveda_casmi.data.spectra import spectrum_features, spectrum_polarity
from enveda_casmi.inference.retrieval import SpectralIndex, window
from enveda_casmi.modeling.memory import (
    EXCLUDED_SCORE,
    FETCHED,
    NEIGHBOURS,
    SEARCH_CHUNK,
)
from enveda_casmi.modeling.search import top_scores
from enveda_casmi.training.lightning import labelled_spectra

LOOSE_PEAKS = 5
LOOSE_DIGITS = 2
ROLL_ROUNDS = 200
BANNED = "banned.npz"
FIRST_MOLECULE_ID = -3


def query_frame(directory: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    molecules = pl.read_parquet(directory / "molecules.parquet")
    spectra = spectrum_features(pl.read_parquet(directory / "test.parquet"))
    order = {name: index for index, name in enumerate(molecules["molecule_id"])}
    spectra = spectra.sort(
        pl.col("molecule_id").replace_strict(order, return_dtype=pl.Int64),
        maintain_order=True,
    )
    return molecules, spectra


def load_banned(path: Path) -> list[np.ndarray]:
    saved = np.load(path)
    return np.split(saved["rows"], np.cumsum(saved["lengths"])[:-1])


def query_rows(directory: Path) -> dict[str, np.ndarray]:
    grouped = (
        pl.read_parquet(
            directory / "test.parquet", columns=["molecule_id", "source_row"]
        )
        .group_by("molecule_id")
        .agg(pl.col("source_row"))
    )
    return {
        name: np.array(rows, np.int64)
        for name, rows in zip(
            grouped["molecule_id"], grouped["source_row"], strict=True
        )
    }


def _with_polarity(config, frame: pl.DataFrame) -> pl.DataFrame:
    train_path = config.raw_dir / "train.parquet"
    modes = None
    if (
        frame.height
        and train_path.exists()
        and "ionization_mode" in pl.read_parquet_schema(train_path)
    ):
        modes = (
            pl.scan_parquet(train_path)
            .select("ionization_mode")
            .collect()["ionization_mode"]
            .gather(frame["row"])
        )
    positive = spectrum_polarity(frame["adduct_id"].to_numpy(), modes)
    return frame.with_columns(positive=pl.Series(positive))


def banked_spectra(config, bank: np.ndarray, structures: pl.Series) -> pl.DataFrame:
    frame = (
        labelled_spectra(config)
        .filter(
            pl.col("row").is_in(bank.tolist()),
            pl.col("structure").is_in(structures.implode()),
        )
        .sort("row")
    )
    return _with_polarity(config, frame)


def ban_pool(
    config, banked: pl.DataFrame, queries: dict[str, np.ndarray]
) -> pl.DataFrame:
    rows = np.unique(np.concatenate(list(queries.values())))
    extra = _with_polarity(
        config,
        labelled_spectra(config).filter(pl.col("row").is_in(rows.tolist())),
    )
    return pl.concat([banked, extra]).unique("row").sort("row")


def loose_keys(arrays, positions: np.ndarray, rows: np.ndarray) -> list[str]:
    keys = []
    for position, row in zip(positions, rows, strict=True):
        count = int(arrays.counts[position])
        mzs = np.asarray(arrays.mzs[row, :count])
        intensities = np.asarray(arrays.intensities[row, :count])
        top = np.sort(
            np.round(mzs[np.argsort(-intensities)[:LOOSE_PEAKS]], LOOSE_DIGITS)
        )
        precursor = round(float(arrays.precursors[position]), LOOSE_DIGITS)
        keys.append(f"{precursor}|" + ",".join(f"{value:.2f}" for value in top))
    return keys


def banned_rows(
    banked: pl.DataFrame,
    pool: pl.DataFrame,
    arrays,
    molecules: pl.DataFrame,
    queries: dict[str, np.ndarray],
) -> list[np.ndarray]:
    keys = dict(
        zip(
            pool["row"].to_list(),
            loose_keys(arrays, np.arange(pool.height), pool["row"].to_numpy()),
            strict=True,
        )
    )
    grouped = {key[0]: frame for key, frame in banked.group_by("structure")}
    found = []
    for row in molecules.iter_rows(named=True):
        own = queries[row["molecule_id"]]
        frame = grouped.get(row["structure"])
        copies = []
        if frame is not None:
            queried = {keys[item] for item in own.tolist() if item in keys}
            copies = [item for item in frame["row"].to_list() if keys[item] in queried]
        found.append(np.unique(np.concatenate([own, np.array(copies, np.int64)])))
    return found


def own_references(frame: pl.DataFrame | None, banned: np.ndarray) -> np.ndarray:
    found = np.full(POLARITIES, -1, np.int64)
    if frame is None:
        return found
    kept = frame.filter(~pl.col("row").is_in(banned.tolist())).sort(
        ["timstof", "count", "row"], descending=[True, True, False]
    )
    for side, flag in enumerate((True, False)):
        chosen = kept.filter(pl.col("positive") == flag)
        if chosen.height:
            found[side] = chosen["row"][0]
    return found


@torch.no_grad()
def masked_search(
    memory, queries: torch.Tensor, structures: torch.Tensor, excluded: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    found, scores, fetched, fetched_owners = [], [], [], []
    for start in range(0, len(queries), SEARCH_CHUNK):
        stop = start + SEARCH_CHUNK
        part = queries[start:stop].to(memory.embeddings.dtype)
        values, slots = top_scores(part, memory.embeddings, FETCHED)
        values = values.float()
        owners = memory.owners[slots].long()
        banned = (slots.unsqueeze(2) == excluded[start:stop].unsqueeze(1)).any(2)
        earlier = torch.ones(FETCHED, FETCHED, dtype=torch.bool, device=owners.device)
        same = owners.unsqueeze(2) == owners.unsqueeze(1)
        repeated = (same & earlier.tril(-1) & ~banned.unsqueeze(1)).any(2)
        out = (owners == structures[start:stop].unsqueeze(1)) | (owners < 0)
        out = out | repeated | banned
        values = values.masked_fill(out, EXCLUDED_SCORE)
        fetched.append(slots)
        fetched_owners.append(owners.masked_fill(out, -1))
        order = values.argsort(dim=1, descending=True)[:, :NEIGHBOURS]
        kept = values.gather(1, order)
        found.append(owners.gather(1, order).masked_fill(kept == EXCLUDED_SCORE, -1))
        scores.append(kept)
    return (
        torch.cat(found),
        torch.cat(scores),
        torch.cat(fetched),
        torch.cat(fetched_owners),
    )


class Exclusion:
    def __init__(self, banned: list[np.ndarray], device: torch.device):
        width = max(max(map(len, banned), default=0), 1)
        matrix = np.full((len(banned), width), -1, np.int64)
        for place, item in enumerate(banned):
            matrix[place, : len(item)] = item
        self.matrix = torch.from_numpy(matrix).to(device)
        self.count = len(banned)
        self.first = FIRST_MOLECULE_ID

    def ids(self) -> np.ndarray:
        return self.first - np.arange(self.count, dtype=np.int64)

    def rows(self, structures: torch.Tensor) -> torch.Tensor:
        return self.matrix[self.first - structures]

    def search(self, memory):
        return lambda queries, structures: masked_search(
            memory, queries, structures, self.rows(structures)
        )

    @contextmanager
    def installed(self, memory):
        memory.search = self.search(memory)
        try:
            yield
        finally:
            del memory.search


class ExcludingSpectralIndex(SpectralIndex):
    @torch.inference_mode()
    def excluding(self, queries, molecules, masses, listed, banned):
        lows, highs = window(self.sorted_masses, masses, self.ppm)
        device = queries.device
        found = []
        for index in range(len(masses)):
            structures = torch.from_numpy(self.order[lows[index] : highs[index]]).to(
                device
            )
            sizes = self.starts[structures + 1] - self.starts[structures]
            keep = sizes > 0
            structures, sizes = structures[keep], sizes[keep]
            if len(structures) == 0:
                found.append(([], []))
                continue
            total = int(sizes.sum())
            segment = torch.repeat_interleave(
                torch.arange(len(structures), device=device), sizes, output_size=total
            )
            offsets = torch.arange(total, device=device) - torch.repeat_interleave(
                sizes.cumsum(0) - sizes, sizes, output_size=total
            )
            rows = self.rows[self.starts[structures][segment] + offsets]
            own = queries[molecules == index]
            if len(own) == 0:
                found.append(([], []))
                continue
            scores = (own @ self.embeddings[rows].float().T).max(dim=0).values
            gone = torch.from_numpy(banned[index]).to(device)
            scores = scores.masked_fill(torch.isin(rows, gone), -torch.inf)
            best = torch.full((len(structures),), -torch.inf, device=device)
            best = best.scatter_reduce(0, segment, scores, "amax")
            top = best.topk(min(listed, len(best)))
            alive = torch.isfinite(top.values)
            found.append(
                (
                    structures[top.indices][alive].tolist(),
                    top.values[alive].tolist(),
                )
            )
        return found


def roll_partners(
    fingerprints: np.ndarray, structures: np.ndarray, seed: int
) -> np.ndarray:
    count = len(fingerprints)
    generator = np.random.default_rng(seed)
    order = generator.permutation(count)
    partners = np.empty(count, np.int64)
    partners[order] = np.roll(order, -1)
    bits = fingerprints.astype(np.float32)
    sizes = bits.sum(axis=1)

    def valid(first: int, second: int) -> bool:
        shared = float(bits[first] @ bits[second])
        union = sizes[first] + sizes[second] - shared
        return (
            structures[first] != structures[second]
            and shared / max(union, 1.0) < ROLL_SIMILARITY
        )

    for _ in range(ROLL_ROUNDS):
        invalid = [item for item in range(count) if not valid(item, partners[item])]
        if not invalid:
            return partners
        for item in invalid:
            other = int(generator.integers(count))
            partners[item], partners[other] = partners[other], partners[item]
    raise ValueError("no valid rolled partners")
