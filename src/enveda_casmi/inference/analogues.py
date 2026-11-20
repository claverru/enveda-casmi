from pathlib import Path

import numpy as np
import polars as pl
import torch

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
POSITIVE = np.array([name.endswith("+") for name in ADDUCTS] + [True])
FEATURES = ("strong", "linear", "best", "weighted", "top")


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


def build_index(coordinates: np.ndarray, shares: np.ndarray, device) -> dict:
    owners, places = np.nonzero(shares > 0)
    values = coordinates[owners, places].astype(np.float64)
    bins = np.floor((values + OFFSET) / TOLERANCE).astype(np.int64)
    order = np.argsort(bins, kind="stable")
    bins = bins[order]
    weights = shares[owners, places][order]
    found = {
        "starts": np.searchsorted(bins, np.arange(int(bins[-1]) + 3)),
        "values": values[order],
        "weights": weights,
        "entropy": xlogx(weights),
        "owners": owners[order].astype(np.int64),
    }
    return {name: torch.from_numpy(value).to(device) for name, value in found.items()}


def gains(values: torch.Tensor) -> torch.Tensor:
    return values * torch.log(torch.where(values > 0, values, 1.0))


def lexsorted(primary: torch.Tensor, secondary: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(secondary, stable=True)
    return order[torch.argsort(primary[order], stable=True)]


def matched(
    index: dict, values: torch.Tensor, weights: torch.Tensor, allowed: torch.Tensor
) -> torch.Tensor:
    starts = index["starts"]
    last = len(starts) - 1
    bins = torch.floor((values + OFFSET) / TOLERANCE).long()
    low = starts[(bins - 1).clamp(0, last)]
    lengths = starts[(bins + 2).clamp(0, last)] - low
    total = int(lengths.sum())
    reach = len(allowed)
    found = torch.zeros(reach, dtype=torch.float64, device=values.device)
    if total == 0:
        return found
    spans = torch.arange(len(values), device=values.device)
    peaks = torch.repeat_interleave(spans, lengths, output_size=total)
    positions = torch.repeat_interleave(
        low - torch.cumsum(lengths, 0) + lengths, lengths, output_size=total
    ) + torch.arange(total, device=values.device)
    owners = index["owners"][positions]
    keep = allowed[owners] & (
        (index["values"][positions] - values[peaks]).abs() <= TOLERANCE
    )
    peaks, positions, owners = peaks[keep], positions[keep], owners[keep]
    first = weights[peaks]
    gain = gains(first + index["weights"][positions]) - gains(first)
    gain = gain - index["entropy"][positions]
    for side in range(2):
        key = positions if side == 0 else owners * len(values) + peaks
        order = lexsorted(key, -gain)
        key, gain, owners, peaks, positions = (
            item[order] for item in (key, gain, owners, peaks, positions)
        )
        single = torch.ones(len(key), dtype=torch.bool, device=values.device)
        single[1:] = key[1:] != key[:-1]
        gain, owners, peaks, positions = (
            item[single] for item in (gain, owners, peaks, positions)
        )
    return found.index_add_(0, owners, gain) / np.log(4.0)


def analogue_worlds(
    state: dict, target: float, spectra: list, blocked: list
) -> list[tuple[np.ndarray, np.ndarray]]:
    masses = state["masses"]
    device = masses.device
    window = (masses - target).abs() <= WINDOW
    kept = [~mask for mask in blocked]
    best = [torch.zeros(len(masses), dtype=torch.float64, device=device) for _ in kept]
    for mzs, shares, positive in spectra:
        allowed = window & (state["positive"] == positive)
        mzs = torch.from_numpy(mzs).to(device)
        shares = torch.from_numpy(shares).to(device)
        direct = matched(state["direct"], mzs, shares, allowed)
        shifted = matched(state["loss"], target - mzs, shares, allowed)
        both = torch.maximum(direct, shifted)
        for found, keep in zip(best, kept, strict=True):
            torch.maximum(found, both * keep, out=found)
    results = []
    for found in best:
        found = found.cpu().numpy()
        ranked = np.flatnonzero(found > 0)
        ranked = ranked[np.argsort(-found[ranked], kind="stable")]
        structures = state["structures"][ranked]
        _, first = np.unique(structures, return_index=True)
        first = np.sort(first)[:ANALOGUES]
        results.append((structures[first], found[ranked][first].clip(max=1.0)))
    return results


def molecule_analogues(state: dict, item: tuple) -> tuple[np.ndarray, np.ndarray]:
    target, spectra, excluded = item
    return analogue_worlds(state, target, spectra, [state["groups"] == excluded])[0]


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
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        shares = clean(intensities)
        owners = structures.astype(np.int64)
        masses = structure_masses[owners]
        self.state = {
            "masses": torch.from_numpy(masses).to(device),
            "positive": torch.from_numpy(positive).to(device),
            "structures": owners,
            "groups": torch.from_numpy(groups.astype(np.int64)).to(device),
            "direct": build_index(mzs, shares, device),
            "loss": build_index(masses[:, None] - mzs, shares, device),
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
        with torch.inference_mode():
            return [molecule_analogues(self.state, item) for item in items]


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
