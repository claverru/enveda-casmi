from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCT_SHIFTS, ADDUCTS
from enveda_casmi.formulas import candidate_formulas, formula_keys
from enveda_casmi.mist.annotation import ION_MASSES
from enveda_casmi.mist_cf.annotation import assigned_tokens, heavy_rows, prepared_peaks
from enveda_casmi.mist_cf.model import (
    FastFilter,
    MistCF,
    released_filter,
    released_scorer,
)

SHORTLIST = 256
TOLERANCE_PPM = 10.0
FILTER_BATCH = 65536
SCORER_BATCH = 512
SHIFTS = np.array([ADDUCT_SHIFTS.get(name, np.nan) for name in ADDUCTS])
UNBOUNDED = np.iinfo(np.int16).max
RELEASED_LIMITS = np.array(
    [UNBOUNDED, UNBOUNDED, UNBOUNDED, UNBOUNDED, 1, 3, 5, 1, 1, 1]
)


@dataclass(frozen=True)
class FormulaModels:
    scorer: MistCF
    fast_filter: FastFilter
    device: torch.device


@dataclass(frozen=True)
class FormulaRanking:
    formulas: np.ndarray
    probabilities: np.ndarray
    filtered: np.ndarray
    candidates: int


def mist_cf_candidates(
    mass: float, tolerance_ppm: float, limits: np.ndarray | None
) -> np.ndarray:
    candidates = candidate_formulas(mass, tolerance_ppm)
    if limits is None:
        return candidates
    return candidates[(candidates <= limits).all(axis=1)]


def load_models(scorer: Path, fast_filter: Path, device: torch.device) -> FormulaModels:
    return FormulaModels(
        scorer=released_scorer(scorer, device),
        fast_filter=released_filter(fast_filter, device),
        device=device,
    )


@torch.inference_mode()
def filter_logits(models: FormulaModels, formulas: np.ndarray) -> np.ndarray:
    logits = [
        models.fast_filter(
            torch.from_numpy(
                formulas[start : start + FILTER_BATCH].astype(np.int64)
            ).to(models.device)
        )
        .float()
        .cpu()
        .numpy()
        for start in range(0, len(formulas), FILTER_BATCH)
    ]
    return np.concatenate(logits) if logits else np.zeros(0, np.float32)


@torch.inference_mode()
def spectrum_log_probabilities(
    models: FormulaModels,
    formulas: np.ndarray,
    mzs: np.ndarray,
    intensities: np.ndarray,
    adduct: int,
) -> np.ndarray:
    tokens = assigned_tokens(
        formulas, heavy_rows(formulas), mzs, intensities, float(ION_MASSES[adduct])
    )
    scores = []
    for start in range(0, len(formulas), SCORER_BATCH):
        part = slice(start, start + SCORER_BATCH)
        size = len(tokens.lengths[part])
        scores.append(
            models.scorer(
                torch.from_numpy(tokens.forms[part]).to(models.device),
                torch.full((size,), adduct, device=models.device),
                torch.from_numpy(tokens.intensities[part]).to(models.device),
                torch.from_numpy(tokens.errors[part]).to(models.device),
                torch.from_numpy(tokens.lengths[part]).to(models.device),
            )
            .float()
            .cpu()
        )
    return torch.cat(scores).log_softmax(0).numpy()


def rank_formulas(
    models: FormulaModels,
    mzs: np.ndarray,
    heights: np.ndarray,
    counts: np.ndarray,
    precursors: np.ndarray,
    adducts: np.ndarray,
    groups: np.ndarray,
    top_k: int | None = 10,
    tolerance_ppm: float = TOLERANCE_PPM,
    limits: np.ndarray | None = RELEASED_LIMITS,
    extra: dict[int, np.ndarray] | None = None,
) -> dict[int, FormulaRanking]:
    if np.isnan(SHIFTS[adducts]).any():
        raise ValueError("MIST-CF scores the ten test adducts only")
    rankings = {}
    names, inverse = np.unique(groups, return_inverse=True)
    for index, name in enumerate(tqdm(names, desc="MIST-CF", leave=False)):
        members = np.flatnonzero(inverse == index)
        mass = float(np.median(precursors[members] - SHIFTS[adducts[members]]))
        candidates = mist_cf_candidates(mass, tolerance_ppm, limits)
        logits = filter_logits(models, candidates)
        chosen = candidates[np.argsort(-logits, kind="stable")[:SHORTLIST]]
        filtered = np.ones(len(chosen), bool)
        added = None if extra is None else extra.get(int(name))
        if added is not None and len(added):
            added = added[~np.isin(formula_keys(added), formula_keys(chosen))]
            chosen = np.concatenate([chosen, added.astype(chosen.dtype)])
            filtered = np.concatenate([filtered, np.zeros(len(added), bool)])
        pooled = np.zeros(len(chosen))
        for member in members:
            peaks, values = prepared_peaks(
                mzs[member], heights[member], int(counts[member]), precursors[member]
            )
            if len(chosen):
                pooled += spectrum_log_probabilities(
                    models, chosen, peaks, values, int(adducts[member])
                )
        order = np.argsort(-pooled, kind="stable")[:top_k]
        probabilities = np.exp(pooled - pooled.max()) if len(chosen) else pooled
        probabilities = probabilities / max(probabilities.sum(), 1e-300)
        rankings[int(name)] = FormulaRanking(
            formulas=chosen[order],
            probabilities=probabilities[order],
            filtered=filtered[order],
            candidates=len(candidates),
        )
    return rankings
