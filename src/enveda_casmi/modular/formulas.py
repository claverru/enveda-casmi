from dataclasses import dataclass

import numpy as np
import torch

from enveda_casmi.formulas import EXACT_MASSES, FORMULA_SCALE
from enveda_casmi.inference.generation import MASS_ERROR_PPM, ranked_formulas

FORMULA_TOP = 4


@dataclass(frozen=True)
class FormulaList:
    formulas: np.ndarray
    probabilities: np.ndarray

    def draw(self, samples: int, random: np.random.Generator) -> np.ndarray:
        return self.formulas[
            random.choice(len(self.formulas), samples, p=self.probabilities)
        ]


def true_formulas(truths: np.ndarray) -> list[FormulaList]:
    return [FormulaList(truth[None].astype(np.int64), np.ones(1)) for truth in truths]


def top_list(formulas: np.ndarray, scores: np.ndarray, top: int) -> FormulaList:
    formulas, scores = formulas[:top], scores[:top]
    weights = np.exp(scores - scores.max()) if len(scores) else scores
    return FormulaList(formulas.astype(np.int64), weights / max(weights.sum(), 1e-300))


def encoder_formulas(
    means: np.ndarray,
    log_variances: np.ndarray,
    masses: np.ndarray,
    votes: list,
    tolerance_ppm: float,
    top: int = FORMULA_TOP,
) -> list[FormulaList]:
    return [
        top_list(
            *ranked_formulas(
                means[index],
                log_variances[index],
                masses[index],
                tolerance_ppm,
                votes[index],
            ),
            top,
        )
        for index in range(len(masses))
    ]


def candidate_scores(
    candidates: torch.Tensor,
    valid: torch.Tensor,
    mean: torch.Tensor,
    log_variance: torch.Tensor,
    masses: torch.Tensor,
) -> torch.Tensor:
    mean, log_variance = mean.float().unsqueeze(1), log_variance.float().unsqueeze(1)
    residual = candidates / FORMULA_SCALE - mean
    scores = -0.5 * (residual**2 * (-log_variance).exp() + log_variance).sum(dim=-1)
    exact = candidates.double() @ torch.from_numpy(EXACT_MASSES).to(candidates.device)
    errors = (exact - masses.unsqueeze(1)) / masses.unsqueeze(1) * 1e6
    scores = scores - 0.5 * (errors / MASS_ERROR_PPM).float() ** 2
    return scores.masked_fill(~valid, -torch.inf)
