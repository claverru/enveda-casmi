import math
from functools import lru_cache
from itertools import pairwise

import numpy as np
from rdkit import Chem

from enveda_casmi.chemistry import ADDUCT_SHIFTS, FORMULA_ELEMENTS

ELECTRON = 0.00054858
TOKENS = 11
FRAGMENTS = TOKENS - 1
MERGED_FRAGMENTS = 20
CANDIDATE_PEAKS = 50
INTENSITY_FLOOR = 0.001
PPM = 20.0
PPM_FLOOR_MZ = 200.0
PRECURSOR_MARGIN = 1.0
TABLE_CACHE = 8
HEAVY_CAP = 250_000
ROWS_CAP = 10_000_000
MASSES = np.array(
    [
        Chem.GetPeriodicTable().GetMostCommonIsotopeMass(name)
        for name in FORMULA_ELEMENTS
    ]
)
HYDROGEN = MASSES[0]
RDBE = np.array([-1, 2, 1, 0, -1, 1, 0, -1, -1, -1], dtype=np.float64)
ION_CHANGES = {
    "[M+H]+": ({"H": 1}, 1),
    "[M+NH4]+": ({"N": 1, "H": 4}, 1),
    "[M-H2O+H]+": ({"O": -1, "H": -1}, 1),
    "[M-2H2O+H]+": ({"O": -2, "H": -3}, 1),
    "[M+Na]+": ({"Na": 1}, 1),
    "[M+K]+": ({"K": 1}, 1),
    "[M-H]-": ({"H": -1}, -1),
    "[M-H2O-H]-": ({"O": -1, "H": -3}, -1),
    "[M+CH2O2-H]-": ({"C": 1, "H": 1, "O": 2}, -1),
    "[M+Cl]-": ({"Cl": 1}, -1),
}
ADDUCTS = tuple(ADDUCT_SHIFTS)
CARRIER_LOSS = {
    "[M+NH4]+": "[M+H]+",
    "[M+Na]+": "[M+H]+",
    "[M+K]+": "[M+H]+",
    "[M+CH2O2-H]-": "[M-H]-",
    "[M+Cl]-": "[M-H]-",
}
WATER_LOSS = {
    "[M-H2O+H]+": ("[M+H]+", 1),
    "[M-2H2O+H]+": ("[M+H]+", 2),
    "[M-H2O-H]-": ("[M-H]-", 1),
}
OXYGEN = FORMULA_ELEMENTS.index("O")


def ion_mass(adduct: str) -> float:
    change, charge = ION_CHANGES[adduct]
    table = Chem.GetPeriodicTable()
    return (
        sum(
            count * table.GetMostCommonIsotopeMass(name)
            for name, count in change.items()
        )
        - charge * ELECTRON
    )


ION_MASSES = np.array([ion_mass(name) for name in ADDUCTS])


@lru_cache(maxsize=TABLE_CACHE)
def subformula_table(formula: bytes) -> tuple[np.ndarray, np.ndarray]:
    counts = np.frombuffer(formula, dtype=np.int16)
    present = np.flatnonzero(counts[1:] > 0) + 1
    shape = tuple(int(counts[index]) + 1 for index in present)
    if math.prod(shape) > HEAVY_CAP:
        return np.zeros(0), np.zeros((0, len(counts)), np.int16)
    combinations = math.prod(shape)
    heavy = np.zeros((combinations, len(counts)), np.int16)
    if len(present):
        heavy[:, present] = np.indices(shape).reshape(len(present), combinations).T
    heavy_masses = heavy @ MASSES
    ceiling = np.floor(2.0 * (1.0 + 0.5 * (heavy @ RDBE)) + 1e-12).astype(np.int64)
    ceiling = np.minimum(ceiling, int(counts[0]))
    kept = ceiling >= 0
    heavy, heavy_masses, ceiling = heavy[kept], heavy_masses[kept], ceiling[kept]
    sizes = ceiling + 1
    if int(sizes.sum()) > ROWS_CAP:
        return np.zeros(0), np.zeros((0, len(counts)), np.int16)
    owners = np.repeat(np.arange(len(heavy)), sizes)
    hydrogens = np.arange(owners.size) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    masses = heavy_masses[owners] + hydrogens * HYDROGEN
    order = np.argsort(masses, kind="stable")
    forms = heavy[owners[order]]
    forms[:, 0] = hydrogens[order]
    return masses[order], forms


def nearest_subformulas(
    masses: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    place = np.searchsorted(masses, targets)
    lower = np.maximum(place - 1, 0)
    upper = np.minimum(place, len(masses) - 1)
    nearest = np.where(targets - masses[lower] <= masses[upper] - targets, lower, upper)
    return nearest, np.abs(targets - masses[nearest])


def unmatched(mzs: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(mzs.shape, bool), np.zeros((*mzs.shape, width), np.int16)


def assign(
    formula: np.ndarray, adduct: int, mzs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.array(formula, np.int16)
    name, waters = WATER_LOSS.get(ADDUCTS[adduct], (ADDUCTS[adduct], 0))
    counts[0] -= 2 * waters
    counts[OXYGEN] -= waters
    if counts[0] < 0 or counts[OXYGEN] < 0 or not counts[1:].any():
        return unmatched(mzs, len(counts))
    masses, forms = subformula_table(counts.tobytes())
    if not len(masses):
        return unmatched(mzs, len(counts))
    values = mzs.astype(np.float64)
    nearest, errors = nearest_subformulas(
        masses, values - ION_MASSES[ADDUCTS.index(name)]
    )
    lost = CARRIER_LOSS.get(name)
    if lost is not None:
        bare, bare_errors = nearest_subformulas(
            masses, values - ION_MASSES[ADDUCTS.index(lost)]
        )
        closer = bare_errors < errors
        nearest = np.where(closer, bare, nearest)
        errors = np.where(closer, bare_errors, errors)
    matched = errors / np.maximum(mzs, PPM_FLOOR_MZ) * 1e6 < PPM
    return matched, forms[nearest]


def prepared_peaks(
    mzs: np.ndarray, heights: np.ndarray, counts: np.ndarray, precursors: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.arange(mzs.shape[1])
    kept = (
        (positions < counts[:, None])
        & (heights > 0)
        & (mzs <= precursors[:, None] + PRECURSOR_MARGIN)
    )
    heights = np.where(kept, heights.astype(np.float64), 0.0)
    peak = heights.max(axis=1, keepdims=True)
    heights = np.sqrt(heights / np.where(peak > 0, peak, 1.0))
    order = np.argsort(-heights, axis=1, kind="stable")[:, :CANDIDATE_PEAKS]
    heights = np.take_along_axis(heights, order, axis=1)
    mzs = np.take_along_axis(mzs.astype(np.float64), order, axis=1)
    return mzs, np.where(heights > INTENSITY_FLOOR, heights, 0.0)


def annotate(
    formulas: np.ndarray,
    adducts: np.ndarray,
    mzs: np.ndarray,
    heights: np.ndarray,
    counts: np.ndarray,
    precursors: np.ndarray,
    fragments: int = FRAGMENTS,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(formulas)
    width = len(FORMULA_ELEMENTS)
    mzs, heights = prepared_peaks(mzs, heights, counts, precursors)
    matched = np.zeros(mzs.shape, bool)
    assigned = np.zeros((*mzs.shape, width), np.uint8)
    keys = np.concatenate(
        [np.asarray(formulas, np.int16), np.asarray(adducts, np.int16)[:, None]], axis=1
    )
    groups, inverse = np.unique(keys, axis=0, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(groups) + 1))
    for group, (start, stop) in enumerate(pairwise(bounds)):
        members = order[start:stop]
        found, forms = assign(
            groups[group, :width], int(groups[group, width]), mzs[members]
        )
        matched[members] = found & (heights[members] > 0)
        assigned[members] = forms
    places = np.cumsum(matched, axis=1)
    chosen = matched & (places <= fragments)
    row, column = np.nonzero(chosen)
    slot = places[row, column]
    tokens = np.zeros((rows, fragments + 1, width), np.uint8)
    intensities = np.zeros((rows, fragments + 1), np.float16)
    tokens[:, 0] = formulas
    intensities[:, 0] = 1.0
    tokens[row, slot] = assigned[row, column]
    intensities[row, slot] = heights[row, column]
    return tokens, intensities


def merged(
    tokens: np.ndarray,
    intensities: np.ndarray,
    owners: np.ndarray,
    groups: int,
    fragments: int = MERGED_FRAGMENTS,
) -> tuple[np.ndarray, np.ndarray]:
    width = tokens.shape[-1]
    spectrum, slot = np.nonzero(intensities[:, 1:] > 0)
    slot += 1
    keys = np.concatenate(
        [owners[spectrum, None].astype(np.int64), tokens[spectrum, slot]], axis=1
    )
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    best = np.zeros(len(unique), np.float32)
    np.maximum.at(best, inverse.reshape(-1), intensities[spectrum, slot])
    order = np.lexsort((-best, unique[:, 0]))
    places = np.arange(len(order)) - np.searchsorted(unique[order, 0], unique[order, 0])
    kept = order[places < fragments]
    places = places[places < fragments]
    found = np.zeros((groups, fragments + 1, width), np.uint8)
    values = np.zeros((groups, fragments + 1), np.float32)
    first = np.unique(owners, return_index=True)
    found[first[0], 0] = tokens[first[1], 0]
    values[first[0], 0] = 1.0
    found[unique[kept, 0], places + 1] = unique[kept, 1:]
    values[unique[kept, 0], places + 1] = best[kept]
    return found, values
