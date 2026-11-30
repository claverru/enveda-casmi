from dataclasses import dataclass

import numpy as np
import torch

from enveda_casmi.formulas import EXACT_MASSES, FORMULA_SCALE
from enveda_casmi.inference.generation import (
    VOTE_FLOOR,
    VOTE_WEIGHT,
    ranked_formulas,
    vote_shares,
)
from enveda_casmi.modeling.formula_chain import (
    DEAD,
    FormulaChain,
    candidate_keys,
    chain_counts,
    jittered_masks,
    mass_log_prob,
)
from enveda_casmi.modeling.model import LOG_VARIANCE_RANGE
from enveda_casmi.training.losses import chosen_nll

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
    scores = scores + mass_log_prob(errors)
    return scores.masked_fill(~valid, -torch.inf)


def decoded_ranked(
    formulas: np.ndarray, scores: np.ndarray, votes: tuple | None
) -> tuple[np.ndarray, np.ndarray]:
    if votes is not None:
        scores = scores + VOTE_WEIGHT * np.log(
            vote_shares(formulas, *votes) + VOTE_FLOOR
        )
    order = np.argsort(-scores, kind="stable")
    return formulas[order], scores[order]


@dataclass(frozen=True)
class FormulaState:
    tolerance_ppm: float
    mean: torch.Tensor | None = None
    log_variance: torch.Tensor | None = None
    chain: FormulaChain | None = None
    summary: torch.Tensor | None = None
    values: torch.Tensor | None = None
    padding: torch.Tensor | None = None

    def scores(
        self, candidates: torch.Tensor, valid: torch.Tensor, masses: torch.Tensor
    ) -> torch.Tensor:
        if self.chain is None:
            return candidate_scores(
                candidates, valid, self.mean, self.log_variance, masses
            )
        keys, _, _ = candidate_keys(self.chain.spec, masses, self.tolerance_ppm)
        scores = self.chain.candidate_log_probs(
            self.summary, self.values, self.padding, candidates, keys
        )
        exact = candidates.double() @ torch.from_numpy(EXACT_MASSES).to(
            candidates.device
        )
        errors = (exact - masses.unsqueeze(1)) / masses.unsqueeze(1) * 1e6
        scores = scores + mass_log_prob(errors)
        return scores.masked_fill(~valid, -torch.inf)

    def ranked(
        self, masses: torch.Tensor, votes: list | None
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        votes = votes if votes is not None else [None] * len(masses)
        if self.chain is None:
            means = self.mean.float().cpu().numpy()
            variances = self.log_variance.float().cpu().numpy()
            return [
                ranked_formulas(
                    means[index],
                    variances[index],
                    float(mass),
                    self.tolerance_ppm,
                    votes[index],
                )
                for index, mass in enumerate(masses.tolist())
            ]
        device = self.summary.device
        keys, errors, rest = candidate_keys(
            self.chain.spec, masses.to(device), self.tolerance_ppm
        )
        decoded, totals = self.chain.decode(
            self.summary, self.values, self.padding, keys, errors, rest
        )
        decoded, totals = decoded.cpu().numpy(), totals.float().cpu().numpy()
        alive = totals > DEAD / 2
        return [
            decoded_ranked(
                decoded[index][alive[index]], totals[index][alive[index]], vote
            )
            for index, vote in enumerate(votes)
        ]

    def lists(
        self, masses: torch.Tensor, votes: list | None, top: int = FORMULA_TOP
    ) -> list[FormulaList]:
        return [top_list(*item, top) for item in self.ranked(masses, votes)]

    def loss(self, batch: dict, jitter: bool) -> torch.Tensor:
        owners, sizes = batch["formula_owners"], batch["formula_sizes"]
        choices = batch["formula_choices"]
        if self.chain is None:
            residual = choices / FORMULA_SCALE - self.mean[owners]
            variance = self.log_variance[owners]
            scores = -0.5 * (residual**2 * (-variance).exp() + variance).sum(dim=-1)
            return chosen_nll(scores.float(), owners, sizes)
        truths = choices[sizes.cumsum(0) - sizes]
        spec = self.chain.spec
        masks = jittered_masks(spec, truths, self.tolerance_ppm, jitter)
        return self.chain.loss(
            self.summary, self.values, self.padding, chain_counts(spec, truths), masks
        )


def formula_state(model, spectrum, tolerance_ppm: float) -> FormulaState:
    chain = getattr(model, "formula_chain", None)
    if chain is not None:
        return FormulaState(
            tolerance_ppm,
            chain=chain,
            summary=spectrum.summary(),
            values=spectrum.values,
            padding=spectrum.padding,
        )
    mean, log_variance = model.formula(spectrum.summary()).chunk(2, dim=-1)
    return FormulaState(
        tolerance_ppm, mean=mean, log_variance=log_variance.clamp(*LOG_VARIANCE_RANGE)
    )
