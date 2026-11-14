import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.data.spectra import PEAK_COLUMNS, clean_peaks, spectrum_features
from enveda_casmi.glacier.features import canonical_smiles
from enveda_casmi.glacier.training import (
    ConditionedGlacier,
    instrument_class,
    predict_conditioned,
)
from enveda_casmi.inference.ranking import FEATURES

TOLERANCE = 0.01
DECIMALS = 4
STRONG = 16
WEIGHTS = "glacier.pt"
SETTINGS = "rerank.json"
FEATURE_WORKERS = 4
CHUNK = 65536
STATISTICS = (
    "entropy",
    "cosine",
    "predicted_matched",
    "measured_explained",
    "strong_absent",
)
EMPTY = (0.0, 0.0, 0.0, 0.0, 1.0)


def weighted(values: np.ndarray) -> np.ndarray:
    total = values.sum()
    if total <= 0:
        return values
    share = values / total
    kept = share[share > 0]
    entropy = -(kept * np.log(kept)).sum()
    if entropy < 3:
        share = share ** (0.25 + 0.25 * entropy)
        share = share / share.sum()
    return share


def nearest_hits(
    sorted_mzs: np.ndarray, mzs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    grid = np.append(sorted_mzs, np.inf)
    place = np.searchsorted(grid, mzs).clip(1, len(grid) - 1)
    near = np.where(
        np.abs(mzs - grid[place - 1]) <= np.abs(mzs - grid[place]), place - 1, place
    )
    return near, np.abs(mzs - grid[near]) <= TOLERANCE


def match_statistics(
    query_mzs: np.ndarray,
    query_heights: np.ndarray,
    mzs: np.ndarray,
    heights: np.ndarray,
) -> tuple[float, ...]:
    if not len(query_mzs) or not len(mzs):
        return EMPTY
    near, hit = nearest_hits(query_mzs, mzs)
    matched = np.bincount(near[hit], weights=heights[hit], minlength=len(query_mzs) + 1)
    matched = matched[:-1]
    rest = heights[~hit]
    norm = np.sqrt((query_heights**2).sum() * ((matched**2).sum() + (rest**2).sum()))
    cosine = float((query_heights * matched).sum() / norm) if norm > 0 else 0.0
    left = weighted(query_heights)
    right = weighted(np.concatenate([matched, rest]))[: len(matched)]
    both = (left > 0) & (right > 0)
    left, right = left[both], right[both]
    total = left + right
    entropy = float(
        (total * np.log2(total) - left * np.log2(left) - right * np.log2(right)).sum()
        / 2
    )
    predicted_matched = float(heights[hit].sum() / max(heights.sum(), 1e-12))
    _, explained = nearest_hits(np.sort(mzs), query_mzs)
    measured_explained = float(
        query_heights[explained].sum() / max(query_heights.sum(), 1e-12)
    )
    strong_absent = float((~hit[np.argsort(-heights)[:STRONG]]).mean())
    return entropy, cosine, predicted_matched, measured_explained, strong_absent


def entropy_similarity(
    query_mzs: np.ndarray,
    query_heights: np.ndarray,
    mzs: np.ndarray,
    heights: np.ndarray,
) -> float:
    return match_statistics(query_mzs, query_heights, mzs, heights)[0]


def merged(mzs: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kept = heights > 0
    keys, inverse = np.unique(np.round(mzs[kept], DECIMALS), return_inverse=True)
    return keys, np.bincount(inverse, weights=heights[kept], minlength=len(keys))


def query_spectrum(
    mzs: np.ndarray, heights: np.ndarray, energy: float, adduct: str, instrument: str
) -> tuple:
    order = np.argsort(mzs)
    return (
        mzs[order].astype(np.float64),
        heights[order].astype(np.float64),
        float(energy),
        adduct,
        instrument,
    )


def measured_queries(
    data_root: Path, molecule_ids: list[str], config, adducts: tuple[str, ...]
) -> list[list[tuple]]:
    rows = spectrum_features(
        pl.read_parquet(
            data_root / "test.parquet", columns=["molecule_id", *PEAK_COLUMNS]
        ).filter(pl.col("adduct").is_in(adducts))
    )
    mzs, heights, counts = clean_peaks(rows, config.spectra)
    found = {name: [] for name in molecule_ids}
    for index, (name, energy, adduct, instrument, timstof) in enumerate(
        zip(
            rows["molecule_id"],
            rows["energy"],
            rows["adduct"],
            rows["instrument_type"],
            rows["timstof"],
            strict=True,
        )
    ):
        if counts[index] and name in found:
            found[name].append(
                query_spectrum(
                    mzs[index, : counts[index]],
                    heights[index, : counts[index]],
                    energy,
                    adduct,
                    instrument_class(instrument, bool(timstof)),
                )
            )
    return [found[name] for name in molecule_ids]


def predicted_spectra(
    model: ConditionedGlacier,
    requests: list[tuple[str, str, str]],
    energies: tuple[float, ...],
    batch: int,
    device: torch.device,
    workers: int = FEATURE_WORKERS,
    progress: bool = False,
) -> dict[tuple[str, str, str], list[tuple[np.ndarray, np.ndarray]]]:
    order = sorted(set(requests))
    texts = sorted({text for text, _, _ in order})
    found = {}
    bar = tqdm(total=len(order), desc="glacier", disable=not progress)
    for start in range(0, len(texts), CHUNK):
        chunk = set(texts[start : start + CHUNK])
        part = [item for item in order if item[0] in chunk]
        rows = [(*item, energy) for item in part for energy in energies]
        mzs, heights = predict_conditioned(
            model,
            [text for text, _, _, _ in rows],
            [energy for _, _, _, energy in rows],
            [adduct for _, adduct, _, _ in rows],
            [instrument for _, _, instrument, _ in rows],
            batch,
            device,
            workers=workers,
        )
        for position, item in enumerate(part):
            spectra = []
            for offset in range(len(energies)):
                index = position * len(energies) + offset
                count = int((heights[index] > 0).sum())
                spectra.append(
                    (
                        mzs[index, :count].astype(np.float64),
                        heights[index, :count].astype(np.float64),
                    )
                )
            found[item] = spectra
        bar.update(len(part))
    bar.close()
    return found


def candidate_statistics(
    queries: list[tuple], predictions: dict, canonical: str, grid: np.ndarray
) -> np.ndarray:
    total = np.zeros(len(STATISTICS))
    for query_mzs, query_heights, energy, adduct, instrument in queries:
        spectra = predictions[(canonical, adduct, instrument)]
        if energy > 0:
            chosen = spectra[int(np.abs(grid - energy).argmin())]
        else:
            chosen = merged(
                np.concatenate([item[0] for item in spectra]),
                np.concatenate([item[1] for item in spectra]),
            )
        total += match_statistics(query_mzs, query_heights, *chosen)
    return total / len(queries)


@dataclass
class ForwardReranker:
    model: ConditionedGlacier
    depth: int
    weights: dict[str, float]
    gate: float
    adducts: tuple[str, ...]
    energies: tuple[float, ...]
    batch: int
    device: torch.device

    @classmethod
    def load(cls, directory: Path, device: torch.device) -> "ForwardReranker":
        settings = json.loads((directory / SETTINGS).read_text())
        return cls(
            ConditionedGlacier.load(directory / WEIGHTS, device),
            settings["depth"],
            settings["weights"],
            settings["gate"],
            tuple(settings["adducts"]),
            tuple(settings["energies"]),
            settings["batch"],
            device,
        )

    def reranks(self, features: np.ndarray) -> bool:
        return bool(len(features)) and (
            features[0, FEATURES.index("spectral_top")] < self.gate
        )

    def statistics(
        self,
        shortlists: list[list[str]],
        queries: list[list[tuple]],
        workers: int = FEATURE_WORKERS,
        progress: bool = False,
    ) -> list[np.ndarray]:
        texts = {
            text: canonical_smiles(text)
            for shortlist, spectra in zip(shortlists, queries, strict=True)
            if spectra
            for text in shortlist
        }
        requests = [
            (texts[text], query[3], query[4])
            for shortlist, spectra in zip(shortlists, queries, strict=True)
            for text in shortlist
            if spectra and texts[text] is not None
            for query in spectra
        ]
        predictions = predicted_spectra(
            self.model,
            requests,
            self.energies,
            self.batch,
            self.device,
            workers,
            progress,
        )
        grid = np.array(self.energies)
        found = []
        for shortlist, spectra in zip(shortlists, queries, strict=True):
            values = np.tile(np.array(EMPTY), (len(shortlist), 1))
            for position, text in enumerate(shortlist):
                if spectra and texts[text] is not None:
                    values[position] = candidate_statistics(
                        spectra, predictions, texts[text], grid
                    )
            found.append(values)
        return found

    def fused(self, scores: np.ndarray, statistics: np.ndarray) -> np.ndarray:
        return self.weights["score"] * scores + statistics @ np.array(
            [self.weights[name] for name in STATISTICS]
        )

    def reordered(
        self,
        scores: list[np.ndarray],
        smiles: list[list[str]],
        chosen: list[bool],
        queries: list[list[tuple]],
        progress: bool = False,
    ) -> list[np.ndarray]:
        orders = [np.argsort(-values, kind="stable") for values in scores]
        heads = [order[: self.depth] for order in orders]
        queries = [
            spectra if flag else []
            for spectra, flag in zip(queries, chosen, strict=True)
        ]
        statistics = self.statistics(
            [
                [texts[index] for index in head]
                for texts, head in zip(smiles, heads, strict=True)
            ],
            queries,
            progress=progress,
        )
        found = []
        for values, order, head, close, spectra in zip(
            scores, orders, heads, statistics, queries, strict=True
        ):
            if not spectra:
                found.append(order)
                continue
            fused = self.fused(values[head], close)
            found.append(
                np.concatenate(
                    [head[np.argsort(-fused, kind="stable")], order[self.depth :]]
                )
            )
        return found
