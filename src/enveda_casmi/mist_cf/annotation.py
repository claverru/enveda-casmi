from dataclasses import dataclass

import numpy as np

from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.mist.annotation import ION_MASSES

MAX_PEAKS = 20
INTENSITY_FLOOR = 0.003
PRECURSOR_MARGIN = 1.0
ROUNDING = 4
TOLERANCE_PPM = 15.0
PPM_FLOOR_MZ = 200.0
ERROR_SCALE = 10.0
HYDROGEN = EXACT_MASSES[0]
RDBE_TERMS = np.array([0, 2, 1, 0, -1, 1, 0, -1, -1, -1], dtype=np.int64)
KEY_SPAN = 4096.0


@dataclass(frozen=True)
class HeavyRows:
    keys: np.ndarray
    masses: np.ndarray
    heavy: np.ndarray
    ceilings: np.ndarray
    hydrogens: np.ndarray


@dataclass(frozen=True)
class Tokens:
    forms: np.ndarray
    intensities: np.ndarray
    errors: np.ndarray
    lengths: np.ndarray


def prepared_peaks(
    mzs: np.ndarray, heights: np.ndarray, count: int, precursor: float
) -> tuple[np.ndarray, np.ndarray]:
    mzs = mzs[:count].astype(np.float64)
    heights = heights[:count].astype(np.float64)
    rounded = np.round(mzs, ROUNDING)
    order = np.lexsort((-heights, rounded))
    first = np.ones(len(order), bool)
    first[1:] = rounded[order][1:] != rounded[order][:-1]
    mzs, heights = mzs[order][first], heights[order][first]
    kept = mzs <= precursor + PRECURSOR_MARGIN
    mzs, heights = mzs[kept], heights[kept]
    if not len(mzs) or heights.max() <= 0:
        return np.zeros(0), np.zeros(0)
    heights = heights / heights.max()
    order = np.argsort(-heights, kind="stable")[:MAX_PEAKS]
    mzs, heights = mzs[order], heights[order]
    kept = heights > INTENSITY_FLOOR
    return mzs[kept], heights[kept]


def heavy_rows(formulas: np.ndarray) -> HeavyRows:
    owners, combinations = [], []
    for index, formula in enumerate(formulas.astype(np.int64)):
        present = np.flatnonzero(formula[1:] > 0) + 1
        grid = np.indices(tuple(formula[present] + 1)).reshape(len(present), -1).T
        heavy = np.zeros((len(grid), len(formula)), np.int64)
        heavy[:, present] = grid
        combinations.append(heavy)
        owners.append(np.full(len(grid), index))
    heavy = np.concatenate(combinations)
    owners = np.concatenate(owners)
    hydrogens = formulas[:, 0].astype(np.int64)
    ceilings = np.minimum(hydrogens[owners], 2 + heavy @ RDBE_TERMS)
    kept = ceilings >= 0
    heavy, owners, ceilings = heavy[kept], owners[kept], ceilings[kept]
    masses = heavy @ EXACT_MASSES
    keys = owners * KEY_SPAN + masses
    order = np.argsort(keys, kind="stable")
    return HeavyRows(
        keys=keys[order],
        masses=masses[order],
        heavy=heavy[order],
        ceilings=ceilings[order],
        hydrogens=hydrogens,
    )


def assigned_tokens(
    formulas: np.ndarray,
    rows: HeavyRows,
    mzs: np.ndarray,
    intensities: np.ndarray,
    ion_mass: float,
) -> Tokens:
    count, peaks = len(formulas), len(mzs)
    targets = mzs - ion_mass
    tolerances = TOLERANCE_PPM * 1e-6 * np.maximum(mzs, PPM_FLOOR_MZ)
    offsets = np.arange(count)[:, None] * KEY_SPAN
    low = offsets + targets - tolerances - HYDROGEN * rows.hydrogens[:, None]
    high = offsets + targets + tolerances
    starts = np.searchsorted(rows.keys, low.ravel())
    sizes = np.searchsorted(rows.keys, high.ravel(), side="right") - starts
    pairs = np.repeat(np.arange(count * peaks), sizes)
    found = (
        starts[pairs]
        + np.arange(sizes.sum())
        - np.repeat(np.cumsum(sizes) - sizes, sizes)
    )
    peak = pairs % peaks
    residual = targets[peak] - rows.masses[found]
    hydrogen = np.clip(np.rint(residual / HYDROGEN), 0, rows.ceilings[found])
    error = np.abs(residual - hydrogen * HYDROGEN)
    good = error < tolerances[peak]
    pairs, found, peak, hydrogen, error = (
        values[good] for values in (pairs, found, peak, hydrogen, error)
    )
    order = np.lexsort((error, pairs))
    pairs, found, peak, hydrogen, error = (
        values[order] for values in (pairs, found, peak, hydrogen, error)
    )
    first = np.ones(len(pairs), bool)
    first[1:] = pairs[1:] != pairs[:-1]
    pairs, found, peak, hydrogen, error = (
        values[first] for values in (pairs, found, peak, hydrogen, error)
    )
    owner = pairs // peaks
    slot = np.zeros(len(pairs), np.int64)
    if len(pairs):
        starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
        slot = np.arange(len(pairs)) - np.repeat(
            starts, np.diff(np.r_[starts, len(pairs)])
        )
    lengths = 1 + np.bincount(owner, minlength=count)
    width = int(lengths.max()) if count else 1
    forms = np.zeros((count, width, formulas.shape[1]), np.int64)
    values = np.zeros((count, width), np.float32)
    errors = np.zeros((count, width), np.float32)
    forms[:, 0] = formulas
    values[:, 0] = 1.0
    fragment = rows.heavy[found]
    fragment[:, 0] = hydrogen
    forms[owner, slot + 1] = fragment
    values[owner, slot + 1] = intensities[peak]
    floor = np.maximum(mzs[peak], PPM_FLOOR_MZ)
    errors[owner, slot + 1] = error / floor * 1e6 / ERROR_SCALE
    return Tokens(forms=forms, intensities=values, errors=errors, lengths=lengths)


def candidate_tokens(
    mzs: list[np.ndarray],
    intensities: list[np.ndarray],
    formulas: np.ndarray,
    adducts: np.ndarray,
) -> Tokens:
    parts = [
        assigned_tokens(
            formulas[index],
            heavy_rows(formulas[index]),
            mzs[index],
            intensities[index],
            float(ION_MASSES[adducts[index]]),
        )
        for index in range(len(formulas))
    ]
    width = max(part.forms.shape[1] for part in parts)
    batch, candidates, elements = formulas.shape
    forms = np.zeros((batch, candidates, width, elements), np.int64)
    values = np.zeros((batch, candidates, width), np.float32)
    errors = np.zeros((batch, candidates, width), np.float32)
    for index, part in enumerate(parts):
        size = part.forms.shape[1]
        forms[index, :, :size] = part.forms
        values[index, :, :size] = part.intensities
        errors[index, :, :size] = part.errors
    lengths = np.stack([part.lengths for part in parts])
    return Tokens(forms=forms, intensities=values, errors=errors, lengths=lengths)
