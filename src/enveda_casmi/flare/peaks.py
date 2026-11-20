from itertools import pairwise

import numpy as np

from enveda_casmi.chemistry import FORMULA_ELEMENTS
from enveda_casmi.mist.annotation import assign, prepared_peaks

PEAKS = 32


def annotate_peaks(
    formulas: np.ndarray,
    adducts: np.ndarray,
    mzs: np.ndarray,
    heights: np.ndarray,
    counts: np.ndarray,
    precursors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    width = len(FORMULA_ELEMENTS)
    mzs, heights = prepared_peaks(mzs, heights, counts, precursors)
    matched = np.zeros(mzs.shape, bool)
    assigned = np.zeros((*mzs.shape, width), np.uint8)
    keys = np.concatenate(
        [np.asarray(formulas, np.int16), np.asarray(adducts, np.int16)[:, None]], axis=1
    )
    groups, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(groups) + 1))
    for group, (start, stop) in enumerate(pairwise(bounds)):
        members = order[start:stop]
        found, forms = assign(
            groups[group, :width], int(groups[group, width]), mzs[members]
        )
        matched[members] = found & (heights[members] > 0)
        assigned[members] = forms.clip(0, 255)
    places = np.cumsum(matched, axis=1)
    row, column = np.nonzero(matched & (places <= PEAKS))
    slot = places[row, column] - 1
    forms = np.zeros((len(mzs), PEAKS, width), np.uint8)
    intensities = np.zeros((len(mzs), PEAKS), np.float16)
    forms[row, slot] = assigned[row, column]
    intensities[row, slot] = heights[row, column]
    return forms, intensities
