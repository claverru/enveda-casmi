import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.data.dataset import SPECTRA

TOLERANCE = 0.01
WINDOW = 200.0
ANALOGUES = 80
POWER = 3.0
FLOOR = 0.002
QUERIES = 32
OFFSET = 100.0
SAME = 0.999
WORKERS = 4
POSITIVE = np.array([name.endswith("+") for name in ADDUCTS] + [True])
FEATURES = ("strong", "linear", "best", "weighted", "top")
SHARED = {}


def clean(intensities: np.ndarray) -> np.ndarray:
    intensities = np.atleast_2d(intensities)
    peak = intensities.max(axis=1, keepdims=True)
    kept = (intensities > 0) & (intensities >= FLOOR * peak)
    shares = np.where(kept, intensities, 0).astype(np.float64)
    shares /= shares.sum(axis=1, keepdims=True).clip(min=1e-12)
    logs = np.log(np.where(shares > 0, shares, 1.0))
    entropy = -(shares * logs).sum(axis=1)
    weight = np.where(entropy < 3.0, 0.25 + 0.25 * entropy, 1.0)
    shares = np.where(kept, np.exp(logs * weight[:, None]), 0.0)
    return shares / shares.sum(axis=1, keepdims=True).clip(min=1e-12)


def xlogx(values: np.ndarray) -> np.ndarray:
    return values * np.log(np.where(values > 0, values, 1.0))


def build_index(coordinates: np.ndarray, shares: np.ndarray) -> dict:
    owners, places = np.nonzero(shares > 0)
    values = coordinates[owners, places].astype(np.float64)
    bins = np.floor((values + OFFSET) / TOLERANCE).astype(np.int64)
    order = np.argsort(bins, kind="stable")
    bins = bins[order]
    weights = shares[owners, places][order]
    return {
        "starts": np.searchsorted(bins, np.arange(int(bins[-1]) + 3)),
        "values": values[order],
        "weights": weights,
        "entropy": xlogx(weights),
        "owners": owners[order].astype(np.int32),
    }


def matched(
    index: dict, values: np.ndarray, weights: np.ndarray, allowed
) -> np.ndarray:
    starts = index["starts"]
    bins = np.floor((values + OFFSET) / TOLERANCE).astype(np.int64)
    low = starts[np.clip(bins - 1, 0, len(starts) - 1)]
    high = starts[np.clip(bins + 2, 0, len(starts) - 1)]
    lengths = high - low
    total = int(lengths.sum())
    reach = len(allowed)
    if total == 0:
        return np.zeros(reach)
    peaks = np.repeat(np.arange(len(values)), lengths)
    positions = np.repeat(low - np.cumsum(lengths) + lengths, lengths) + np.arange(
        total
    )
    owners = index["owners"][positions]
    keep = allowed[owners] & (
        np.abs(index["values"][positions] - values[peaks]) <= TOLERANCE
    )
    peaks, positions, owners = peaks[keep], positions[keep], owners[keep]
    first = weights[peaks]
    second = index["weights"][positions]
    gain = xlogx(first + second) - xlogx(first) - index["entropy"][positions]
    for side in range(2):
        key = positions if side == 0 else owners.astype(np.int64) * len(values) + peaks
        order = np.lexsort((-gain, key))
        key, gain, owners, peaks, positions = (
            item[order] for item in (key, gain, owners, peaks, positions)
        )
        single = np.ones(len(key), dtype=bool)
        single[1:] = key[1:] != key[:-1]
        gain, owners, peaks, positions = (
            item[single] for item in (gain, owners, peaks, positions)
        )
    return np.bincount(owners, weights=gain, minlength=reach) / np.log(4.0)


def molecule_analogues(item: tuple) -> tuple[np.ndarray, np.ndarray]:
    target, spectra, excluded = item
    masses = SHARED["masses"]
    window = (np.abs(masses - target) <= WINDOW) & (SHARED["groups"] != excluded)
    best = np.zeros(len(masses))
    for mzs, shares, positive in spectra:
        allowed = window & (SHARED["positive"] == positive)
        direct = matched(SHARED["direct"], mzs, shares, allowed)
        shifted = matched(SHARED["loss"], target - mzs, shares, allowed)
        np.maximum(best, np.maximum(direct, shifted), out=best)
    found = np.flatnonzero(best > 0)
    found = found[np.argsort(-best[found], kind="stable")]
    structures = SHARED["structures"][found]
    _, first = np.unique(structures, return_index=True)
    first = np.sort(first)[:ANALOGUES]
    return structures[first], best[found][first].clip(max=1.0)


def query_spectra(arrays, positions: np.ndarray, rows: np.ndarray) -> list[tuple]:
    order = np.argsort(-arrays.counts[positions], kind="stable")[:QUERIES]
    positions, rows = positions[order], rows[order]
    sorted_rows = np.argsort(rows, kind="stable")
    mzs = np.asarray(arrays.mzs[rows[sorted_rows]])[np.argsort(sorted_rows)]
    shares = clean(np.asarray(arrays.intensities[rows[sorted_rows]]))[
        np.argsort(sorted_rows)
    ]
    found = []
    for index, position in enumerate(positions):
        keep = shares[index] > 0
        if keep.any():
            found.append(
                (
                    mzs[index][keep].astype(np.float64),
                    shares[index][keep],
                    bool(POSITIVE[arrays.adducts[position]]),
                )
            )
    return found


REFERENCES = "analogues"
REFERENCE_FILES = ("mzs.npy", "intensities.npy", "structures.npy", "positive.npy")


def reference_rows(
    spectra_dir: Path, rows: np.ndarray, structures: np.ndarray, groups: np.ndarray
) -> pl.DataFrame:
    meta = pl.read_parquet(
        spectra_dir / SPECTRA, columns=["row", "count", "timstof", "adduct_id"]
    )
    positive = pl.col("adduct_id").is_in(np.flatnonzero(POSITIVE).tolist())
    return (
        pl.DataFrame(
            {"row": rows.astype(np.int32), "structure": structures, "group": groups}
        )
        .join(meta, on="row")
        .with_columns(positive=positive)
        .sort(
            ["structure", "group", "positive", "timstof", "count", "row"],
            descending=[False, False, False, True, True, False],
        )
        .unique(["structure", "group", "positive"], keep="first", maintain_order=True)
        .sort("row")
    )


def write_references(directory: Path, spectra_dir: Path, owners: np.ndarray) -> None:
    rows = np.flatnonzero(owners >= 0)
    chosen = reference_rows(
        spectra_dir, rows, owners[rows].astype(np.int64), np.full(len(rows), -1)
    )
    picked = chosen["row"].to_numpy()
    target = directory / REFERENCES
    target.mkdir(parents=True, exist_ok=True)
    for name, store in (("mzs.npy", "mzs.npy"), ("intensities.npy", "intensities.npy")):
        values = np.load(spectra_dir / store, mmap_mode="r")
        np.save(target / name, np.asarray(values[picked]))
    np.save(target / "structures.npy", chosen["structure"].to_numpy().astype(np.int32))
    np.save(target / "positive.npy", chosen["positive"].to_numpy())


class AnalogueIndex:
    def __init__(
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        structures: np.ndarray,
        groups: np.ndarray,
        positive: np.ndarray,
        structure_masses: np.ndarray,
    ):
        shares = clean(intensities)
        owners = structures.astype(np.int64)
        masses = structure_masses[owners]
        self.state = {
            "masses": masses,
            "positive": positive,
            "structures": owners,
            "groups": groups,
            "direct": build_index(mzs, shares),
            "loss": build_index(masses[:, None] - mzs, shares),
        }

    @classmethod
    def from_rows(
        cls,
        spectra_dir: Path,
        rows: np.ndarray,
        structures: np.ndarray,
        groups: np.ndarray,
        structure_masses: np.ndarray,
    ) -> "AnalogueIndex":
        chosen = reference_rows(spectra_dir, rows, structures, groups)
        picked = chosen["row"].to_numpy()
        return cls(
            np.asarray(np.load(spectra_dir / "mzs.npy", mmap_mode="r")[picked]),
            np.asarray(np.load(spectra_dir / "intensities.npy", mmap_mode="r")[picked]),
            chosen["structure"].to_numpy(),
            chosen["group"].to_numpy(),
            chosen["positive"].to_numpy(),
            structure_masses,
        )

    @classmethod
    def load(cls, directory: Path, structure_masses: np.ndarray) -> "AnalogueIndex":
        mzs, intensities, structures, positive = (
            np.load(directory / REFERENCES / name) for name in REFERENCE_FILES
        )
        return cls(
            mzs,
            intensities,
            structures,
            np.full(len(structures), -1),
            positive,
            structure_masses,
        )

    def search(self, items: list[tuple]) -> list[tuple[np.ndarray, np.ndarray]]:
        SHARED.update(self.state)
        with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
            return pool.map(molecule_analogues, items, chunksize=4)


def analogue_features(similarity: np.ndarray, sims: np.ndarray) -> np.ndarray:
    if similarity.shape[1] == 0:
        return np.zeros((similarity.shape[0], len(FEATURES)))
    strong = sims**POWER
    return np.column_stack(
        [
            (similarity * strong).max(1),
            (similarity * sims).max(1),
            similarity.max(1),
            (similarity * strong).sum(1) / max(strong.sum(), 1e-12),
            similarity[:, 0],
        ]
    )
