from functools import cache

import numpy as np

EXACT_MASSES = np.array(
    [
        1.00782503207,
        12.0,
        14.0030740048,
        15.99491461956,
        18.99840322,
        30.97376163,
        31.972071,
        34.96885268,
        78.9183371,
        126.904473,
    ]
)
HETERO_LIMITS = (16, 40, 9, 3, 4, 6, 3, 3)
MAX_MASS = 1300.0
MAX_CARBONS = 110
FORMULA_SCALE = 10.0
KEY_WIDTHS = np.array([256, 128, 32, 64, 16, 4, 8, 8, 4, 4])
KEY_STRIDES = np.cumprod([1, *KEY_WIDTHS[:-1]])


@cache
def hetero_table() -> tuple[np.ndarray, np.ndarray]:
    grids = np.meshgrid(
        *[np.arange(limit + 1, dtype=np.int16) for limit in HETERO_LIMITS],
        indexing="ij",
    )
    counts = np.stack([grid.ravel() for grid in grids], axis=1)
    masses = counts @ EXACT_MASSES[2:]
    keep = np.flatnonzero(masses <= MAX_MASS)
    order = keep[np.argsort(masses[keep])]
    return masses[order], counts[order]


@cache
def carbon_hydrogen_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    carbons = np.arange(1, MAX_CARBONS + 1, dtype=np.int16)
    pairs = [(c, h) for c in carbons for h in range(2 * c + 20)]
    counts = np.array(pairs, dtype=np.int16)
    return counts[:, 0], counts[:, 1], counts @ EXACT_MASSES[[1, 0]]


def candidate_rows(mass: float, tolerance_ppm: float) -> tuple[np.ndarray, np.ndarray]:
    tolerance = mass * tolerance_ppm * 1e-6
    masses, _ = hetero_table()
    _, _, base = carbon_hydrogen_table()
    starts = np.searchsorted(masses, mass - tolerance - base)
    stops = np.searchsorted(masses, mass + tolerance - base, side="right")
    sizes = stops - starts
    pairs = np.repeat(np.arange(len(base)), sizes)
    offsets = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    rows = starts[pairs] + offsets
    keep = unsaturation_table()[1][pairs] + unsaturation_table()[0][rows]
    keep = (keep >= 0) & (keep % 2 == 0)
    return pairs[keep], rows[keep]


@cache
def unsaturation_table() -> tuple[np.ndarray, np.ndarray]:
    _, hetero = hetero_table()
    carbons, hydrogens, _ = carbon_hydrogen_table()
    n, _, f, p, _, cl, br, i = hetero.T.astype(np.int32)
    return n + p - f - cl - br - i, 2 * carbons.astype(np.int32) + 2 - hydrogens


def candidate_formulas(mass: float, tolerance_ppm: float) -> np.ndarray:
    return candidate_masses(mass, tolerance_ppm)[0]


def candidate_masses(
    mass: float, tolerance_ppm: float
) -> tuple[np.ndarray, np.ndarray]:
    pairs, rows = candidate_rows(mass, tolerance_ppm)
    masses, hetero = hetero_table()
    carbons, hydrogens, base = carbon_hydrogen_table()
    formulas = np.column_stack([hydrogens[pairs], carbons[pairs], hetero[rows]])
    return formulas, masses[rows] + base[pairs]


def formula_scores(
    formulas: np.ndarray, mean: np.ndarray, log_variance: np.ndarray
) -> np.ndarray:
    residual = formulas / FORMULA_SCALE - mean
    return -0.5 * (residual**2 * np.exp(-log_variance) + log_variance).sum(axis=1)


def formula_keys(formulas: np.ndarray) -> np.ndarray:
    counts = formulas.astype(np.int64)
    inside = ((counts >= 0) & (counts < KEY_WIDTHS)).all(axis=1)
    return np.where(inside, counts @ KEY_STRIDES, -1)
