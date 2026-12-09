import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.chemistry import TEST_ADDUCT_IDS
from enveda_casmi.mist.annotation import prepared_peaks
from enveda_casmi.mist.model import FINAL_BITS
from enveda_casmi.modular.formulas import FormulaState, formula_state

PROBABILITY_CLIP = 1e-4
ENCODER_SCALE = 1.0
ENCODER_SHIFT = 0.0
MIST_SCALE = 0.55
MIST_SHIFT = -0.60
ALPHA_INIT = 0.70
GATE_HIDDEN = 64
GATE_RANK = 16
ADDUCT_SHARES = len(TEST_ADDUCT_IDS)
CONTEXT_FEATURES = ADDUCT_SHARES + 7
MASS_SCALE = 500.0
COSINE_WEIGHT = 1.0
TANIMOTO_WEIGHT = 0.25
BCE_WEIGHT = 0.5
ITERATIVE_WEIGHT = 0.4
UNION_WEIGHT = 1.0
BRANCH_WEIGHT = 0.35
FULL_UNION = 0
DROP_MIST = 1
DROP_ENCODER = 2


@dataclass(frozen=True)
class EncoderPass:
    formula: FormulaState
    logits: torch.Tensor
    votes: list | None
    retrieval: torch.Tensor
    similarity: torch.Tensor


@dataclass(frozen=True)
class UnionOutputs:
    logits: torch.Tensor
    alpha: torch.Tensor
    encoder_logits: torch.Tensor
    mist_logits: torch.Tensor


def encoder_pass(
    model: nn.Module,
    batch: dict,
    tolerance_ppm: float,
    knn_dropped: torch.Tensor | None = None,
) -> EncoderPass:
    encoder = model.encoder
    tokens, padding, strengths, precursor = encoder.backbone_tokens(batch)
    owners = batch["spectrum_molecule"]
    molecules = batch["molecules"]
    spectrum = encoder.spectrum_memory(
        tokens, padding, strengths, owners, molecules, batch["token_width"]
    )
    prior, cos_max, empty, votes, retrieval = encoder.neighbour_state(batch, precursor)
    if knn_dropped is not None:
        empty = empty | knn_dropped[owners]
    own = encoder.predictor.own.molecule_logits(tokens, padding, owners, molecules)
    if encoder.predictor.cross_own is not None:
        own = own + encoder.predictor.cross_own(spectrum.values, spectrum.padding)
    logits = encoder.predictor.fusion(
        own, prior, empty, owners, molecules, encoder.memory.marginal(), cos_max
    )
    valid = (~empty).float()
    counts = valid.new_zeros(molecules).index_add(0, owners, valid)
    similarity = valid.new_zeros(molecules).index_add(
        0, owners, valid * cos_max.float()
    ) / counts.clamp(min=1.0)
    return EncoderPass(
        formula_state(model, spectrum, tolerance_ppm),
        logits.float(),
        votes,
        retrieval,
        similarity,
    )


def mixed_mist(
    outputs: list[torch.Tensor],
    weights: torch.Tensor,
    owners: torch.Tensor,
    shares: torch.Tensor,
) -> list[torch.Tensor]:
    mixing = weights[owners] * shares.unsqueeze(-1)
    return [
        weights.new_zeros(
            len(weights), level.shape[-1], dtype=torch.float32
        ).index_add_(0, owners, (mixing.unsqueeze(-1) * level.float()).sum(dim=1))
        for level in outputs
    ]


def spectrum_totals(
    mzs: np.ndarray, heights: np.ndarray, counts: np.ndarray, precursors: np.ndarray
) -> np.ndarray:
    return prepared_peaks(mzs, heights, counts, precursors)[1].sum(axis=1)


def candidate_diagnostics(
    intensities: np.ndarray, totals: np.ndarray, owners: np.ndarray, molecules: int
) -> tuple[np.ndarray, np.ndarray]:
    fragments = np.asarray(intensities[..., 1:], dtype=np.float32)
    assigned = fragments.sum(axis=-1)
    explained = assigned / np.maximum(totals, 1e-6)[:, None]
    counted = (fragments > 0).sum(axis=-1).astype(np.float32)
    sizes = np.maximum(np.bincount(owners, minlength=molecules), 1)[:, None]
    width = intensities.shape[1]
    explained_mean = np.zeros((molecules, width), np.float32)
    counted_mean = np.zeros((molecules, width), np.float32)
    np.add.at(explained_mean, owners, explained)
    np.add.at(counted_mean, owners, counted)
    return explained_mean / sizes, counted_mean / sizes


def spectrum_context(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    owners = batch["spectrum_molecule"]
    molecules = batch["molecules"]
    adducts = batch["adducts"].long()
    peaks = (batch["mzs"] > 0).sum(dim=1).float()
    ones = peaks.new_ones(len(owners))
    sizes = peaks.new_zeros(molecules).index_add(0, owners, ones).clamp(min=1.0)
    known = (adducts < ADDUCT_SHARES).float()
    shares = peaks.new_zeros(molecules, ADDUCT_SHARES).index_put(
        (owners, adducts.clamp(max=ADDUCT_SHARES - 1)), known, accumulate=True
    )
    mean_peaks = peaks.new_zeros(molecules).index_add(0, owners, peaks)
    return shares / sizes.unsqueeze(1), mean_peaks / sizes


def context_features(
    adduct_shares: torch.Tensor,
    masses: torch.Tensor,
    peaks: torch.Tensor,
    explained: torch.Tensor,
    fragments: torch.Tensor,
    similarity: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    weights = weights.float()
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=1)
    scalars = torch.stack(
        [
            (masses.float() / MASS_SCALE).log(),
            peaks.float().log1p(),
            (weights * explained.float()).sum(dim=1),
            (weights * fragments.float()).sum(dim=1).log1p(),
            similarity.float(),
            weights.max(dim=1).values,
            entropy,
        ],
        dim=1,
    )
    return torch.cat([adduct_shares.float(), scalars], dim=1)


def clipped_logit(probabilities: torch.Tensor) -> torch.Tensor:
    return torch.logit(
        probabilities.float().clamp(PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    )


class CalibratedUnionHead(nn.Module):
    def __init__(self, bits: int = FINAL_BITS):
        super().__init__()
        self.encoder_scale = nn.Parameter(torch.tensor(ENCODER_SCALE))
        self.encoder_shift = nn.Parameter(torch.tensor(ENCODER_SHIFT))
        self.encoder_bits = nn.Parameter(torch.zeros(bits))
        self.mist_scale = nn.Parameter(torch.tensor(MIST_SCALE))
        self.mist_shift = nn.Parameter(torch.tensor(MIST_SHIFT))
        self.mist_bits = nn.Parameter(torch.zeros(bits))
        self.union_bias = nn.Parameter(torch.zeros(bits))
        self.gate = nn.Sequential(
            nn.Linear(CONTEXT_FEATURES, GATE_HIDDEN),
            nn.GELU(),
            nn.Linear(GATE_HIDDEN, 1 + GATE_RANK),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        with torch.no_grad():
            self.gate[-1].bias[0] = math.log(ALPHA_INIT / (1 - ALPHA_INIT))
        self.basis = nn.Parameter(torch.randn(GATE_RANK, bits) / math.sqrt(GATE_RANK))

    def forward(
        self,
        encoder_logits: torch.Tensor,
        mist_probabilities: torch.Tensor,
        context: torch.Tensor,
        has_mist: torch.Tensor,
        modes: torch.Tensor | None = None,
    ) -> UnionOutputs:
        encoder = (
            self.encoder_scale + self.encoder_bits
        ) * encoder_logits.float() + self.encoder_shift
        mist = (self.mist_scale + self.mist_bits) * clipped_logit(
            mist_probabilities
        ) + self.mist_shift
        gated = self.gate(context.float()).float()
        alpha = torch.sigmoid(gated[:, :1] + gated[:, 1:] @ self.basis.float())
        drop_mist = ~has_mist
        if modes is not None:
            drop_mist = drop_mist | (modes == DROP_MIST)
            alpha = alpha.masked_fill(
                (has_mist & (modes == DROP_ENCODER)).unsqueeze(1), 1.0
            )
        alpha = alpha.masked_fill(drop_mist.unsqueeze(1), 0.0)
        logits = (1 - alpha) * encoder + alpha * mist + self.union_bias
        return UnionOutputs(logits, alpha, encoder, mist)


def fingerprint_terms(
    probabilities: torch.Tensor, logits: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    probabilities = probabilities.float()
    cosine = 1 - F.cosine_similarity(probabilities, target, dim=-1, eps=1e-8)
    intersection = (probabilities * target).sum(dim=-1)
    union = (probabilities + target - probabilities * target).sum(dim=-1)
    tanimoto = 1 - intersection / union.clamp_min(1e-8)
    bce = F.binary_cross_entropy_with_logits(
        logits.float(), target, reduction="none"
    ).mean(dim=-1)
    return (
        COSINE_WEIGHT * cosine + TANIMOTO_WEIGHT * tanimoto + BCE_WEIGHT * bce
    ).mean()


def folded_cosine(levels: list[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    return sum(
        (
            1
            - F.cosine_similarity(
                level.float(),
                target.view(len(target), -1, level.shape[-1]).amax(dim=1),
                dim=-1,
                eps=1e-8,
            )
        ).mean()
        for level in levels[:-1]
    )


def mist_terms(levels: list[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    final = levels[-1]
    return fingerprint_terms(
        final, clipped_logit(final), target
    ) + ITERATIVE_WEIGHT * folded_cosine(levels, target)
