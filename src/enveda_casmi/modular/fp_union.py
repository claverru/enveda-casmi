import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.chemistry import TEST_ADDUCT_IDS
from enveda_casmi.mist.annotation import prepared_peaks
from enveda_casmi.mist.model import FINAL_BITS, PREDICT_PAIRS
from enveda_casmi.modeling.tokens import SpectrumTokens
from enveda_casmi.modular.fingerprints import (
    MoleculeSpectra,
    filter_mist_spectra,
    mist_rows,
    molecule_sums,
)
from enveda_casmi.modular.formulas import FORMULA_TOP, FormulaState, formula_state

PROBABILITY_CLIP = 1e-4
ENCODER_SCALE = 1.0
ENCODER_SHIFT = 0.0
MIST_SCALE = 0.642
MIST_SHIFT = -0.417
ALPHA = 0.60
GAMMA = 0.25
ADDUCT_SHARES = len(TEST_ADDUCT_IDS)
CONTEXT_FEATURES = ADDUCT_SHARES + 7
BRIDGE_SCALARS = 3
MASS_SCALE = 500.0
COSINE_WEIGHT = 1.0
TANIMOTO_WEIGHT = 0.25
BCE_WEIGHT = 0.5
ITERATIVE_WEIGHT = 0.4
FULL_UNION = 0
DROP_MIST = 1
DROP_ENCODER = 2
MIST_HIDDEN = 1024
SPECTRUM_WIDTH = 512
FORMULA_WIDTH = 10
BRIDGE_WIDTH = 256
BRIDGE_SLOTS = 8
BRIDGE_HEADS = 4
BRIDGE_DROPOUT = 0.2
BRIDGE_FEED = 512
BRIDGE_HIDDEN = 128
BRIDGE_HEAD_DROPOUT = 0.25
GATE_HIDDEN = 32
GATE_ALPHA = 0.65
GATE_GAMMA = 0.25
GATE_BETA_MAX = 2.0
CONTEXT_CLIP = 5.0
REFINED_BITS = 256
REFINER_WIDTH = 256
REFINER_HEADS = 4
REFINER_LAYERS = 2
REFINER_DROPOUT = 0.2
REFINER_FEATURES = 6


@dataclass(frozen=True)
class EncoderPass:
    formula: FormulaState
    logits: torch.Tensor
    votes: list | None
    retrieval: torch.Tensor
    similarity: torch.Tensor
    spectrum: SpectrumTokens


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
        spectrum,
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


@dataclass(frozen=True)
class MistStates:
    probabilities: np.ndarray
    hidden: np.ndarray
    has_mist: np.ndarray
    explained: np.ndarray
    fragments: np.ndarray


def molecule_slice(spectra: MoleculeSpectra, start: int, stop: int) -> MoleculeSpectra:
    kept = (spectra.owners >= start) & (spectra.owners < stop)
    return MoleculeSpectra(
        owners=spectra.owners[kept] - start,
        mzs=spectra.mzs[kept],
        heights=spectra.heights[kept],
        counts=spectra.counts[kept],
        precursors=spectra.precursors[kept],
        adducts=spectra.adducts[kept],
    )


@torch.inference_mode()
def mist_states(
    model: nn.Module,
    spectra: MoleculeSpectra,
    lists: list,
    batch: int,
    device: torch.device,
) -> MistStates:
    molecules = len(lists)
    filtered = filter_mist_spectra(spectra)
    has_adduct = (
        np.bincount(filtered.owners.astype(np.int64, copy=False), minlength=molecules)
        > 0
    )
    has_formulas = np.array([len(item.formulas) > 0 for item in lists], dtype=bool)
    rows = mist_rows(model, filtered, lists)
    if rows is None:
        return MistStates(
            np.zeros((molecules, FINAL_BITS), np.float32),
            np.zeros((molecules, MIST_HIDDEN), np.float32),
            has_adduct & has_formulas,
            np.zeros((molecules, FORMULA_TOP), np.float32),
            np.zeros((molecules, FORMULA_TOP), np.float32),
        )
    size = min(batch, max(1, PREDICT_PAIRS // rows.forms.shape[1] ** 2))
    finals, hidden = [], []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for start in range(0, len(rows.forms), size):
            part = slice(start, start + size)
            outputs = model.states(
                torch.from_numpy(rows.forms[part]).to(device),
                torch.from_numpy(rows.intensities[part].astype(np.float32)).to(device),
                torch.from_numpy(rows.adducts[part].astype(np.int64)).to(device),
            )
            finals.append(outputs[-2].float().cpu().numpy())
            hidden.append(outputs[-1].float().cpu().numpy())
    annotated = np.zeros(
        (len(filtered.owners), FORMULA_TOP, rows.annotated.shape[-1]), np.float32
    )
    annotated[rows.spectra, rows.slots] = rows.annotated
    totals = spectrum_totals(
        filtered.mzs, filtered.heights, filtered.counts, filtered.precursors
    )
    explained, fragments = candidate_diagnostics(
        annotated, totals, filtered.owners, molecules
    )
    return MistStates(
        molecule_sums(np.concatenate(finals), rows, molecules),
        molecule_sums(np.concatenate(hidden), rows, molecules),
        has_adduct & has_formulas,
        explained,
        fragments,
    )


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


def bridge_scalars(similarity: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.float()
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=1)
    return torch.stack([similarity.float(), weights.max(dim=1).values, entropy], dim=1)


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
    scalars = torch.stack(
        [
            (masses.float() / MASS_SCALE).log(),
            peaks.float().log1p(),
            (weights * explained.float()).sum(dim=1),
            (weights * fragments.float()).sum(dim=1).log1p(),
        ],
        dim=1,
    )
    return torch.cat(
        [adduct_shares.float(), scalars, bridge_scalars(similarity, weights)], dim=1
    )


def clipped_logit(probabilities: torch.Tensor) -> torch.Tensor:
    return torch.logit(
        probabilities.float().clamp(PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    )


def formula_mixture(weights: torch.Tensor, formulas: torch.Tensor) -> torch.Tensor:
    return (weights.float().unsqueeze(-1) * formulas.float()).sum(dim=1)


def fragment_dropped(
    intensities: torch.Tensor,
    owners: torch.Tensor,
    chosen: torch.Tensor,
    rates: torch.Tensor,
) -> torch.Tensor:
    rate = torch.where(chosen, rates, torch.zeros_like(rates))[owners]
    fragments = intensities[..., 1:]
    dropped = torch.rand_like(fragments) < rate[:, None, None]
    return torch.cat(
        [intensities[..., :1], fragments.masked_fill(dropped, 0.0)], dim=-1
    )


def dual_space(
    encoder: torch.Tensor,
    mist: torch.Tensor,
    alpha: torch.Tensor | float,
    gamma: torch.Tensor | float,
) -> torch.Tensor:
    probability = clipped_logit(
        (1 - alpha) * torch.sigmoid(encoder) + alpha * torch.sigmoid(mist)
    )
    logit = (1 - alpha) * encoder + alpha * mist
    return (1 - gamma) * probability + gamma * logit


def base_logits(
    encoder_logits: torch.Tensor,
    mist_probabilities: torch.Tensor,
    has_mist: torch.Tensor,
    modes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoder = ENCODER_SCALE * encoder_logits.float() + ENCODER_SHIFT
    mist = MIST_SCALE * clipped_logit(mist_probabilities) + MIST_SHIFT
    union = dual_space(encoder, mist, ALPHA, GAMMA)
    only_encoder = ~has_mist
    only_mist = torch.zeros_like(has_mist)
    if modes is not None:
        only_encoder = only_encoder | (modes == DROP_MIST)
        only_mist = has_mist & (modes == DROP_ENCODER)
    logits = torch.where(
        only_encoder[:, None],
        encoder,
        torch.where(only_mist[:, None], mist, union),
    )
    return logits, ~(only_encoder | only_mist)


class CrossModalBridge(nn.Module):
    def __init__(self, bits: int = FINAL_BITS):
        super().__init__()
        self.hidden_norm = nn.LayerNorm(MIST_HIDDEN)
        self.condition = nn.Linear(MIST_HIDDEN + FORMULA_WIDTH, BRIDGE_WIDTH)
        self.queries = nn.Parameter(torch.randn(1, BRIDGE_SLOTS, BRIDGE_WIDTH) * 0.02)
        self.memory_norm = nn.LayerNorm(SPECTRUM_WIDTH)
        self.memory = nn.Linear(SPECTRUM_WIDTH, 2 * BRIDGE_WIDTH)
        self.query_norm = nn.LayerNorm(BRIDGE_WIDTH)
        self.query = nn.Linear(BRIDGE_WIDTH, BRIDGE_WIDTH)
        self.attended = nn.Linear(BRIDGE_WIDTH, BRIDGE_WIDTH)
        self.feed_norm = nn.LayerNorm(BRIDGE_WIDTH)
        self.feed = nn.Sequential(
            nn.Linear(BRIDGE_WIDTH, BRIDGE_FEED),
            nn.GELU(),
            nn.Dropout(BRIDGE_DROPOUT),
            nn.Linear(BRIDGE_FEED, BRIDGE_WIDTH),
        )
        self.dropout = nn.Dropout(BRIDGE_DROPOUT)
        self.head = nn.Sequential(
            nn.LayerNorm(BRIDGE_WIDTH + BRIDGE_SCALARS),
            nn.Linear(BRIDGE_WIDTH + BRIDGE_SCALARS, BRIDGE_HIDDEN),
            nn.GELU(),
            nn.Dropout(BRIDGE_HEAD_DROPOUT),
            nn.Linear(BRIDGE_HIDDEN, bits),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def split(self, values: torch.Tensor) -> torch.Tensor:
        return values.unflatten(-1, (BRIDGE_HEADS, -1)).transpose(1, 2)

    def forward(
        self,
        hidden: torch.Tensor,
        formula: torch.Tensor,
        spectrum: SpectrumTokens,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        condition = self.condition(
            torch.cat(
                [self.hidden_norm(hidden.float()), formula.float().log1p()], dim=1
            )
        )
        slots = self.queries + condition[:, None]
        keys, values = self.memory(self.memory_norm(spectrum.values.float())).chunk(
            2, dim=-1
        )
        queries = self.query(self.query_norm(slots))
        attended = F.scaled_dot_product_attention(
            self.split(queries),
            self.split(keys),
            self.split(values),
            attn_mask=~spectrum.padding[:, None, None, :],
            dropout_p=BRIDGE_DROPOUT if self.training else 0.0,
        )
        slots = slots + self.dropout(self.attended(attended.transpose(1, 2).flatten(2)))
        slots = slots + self.dropout(self.feed(self.feed_norm(slots)))
        pooled = torch.cat([slots.mean(dim=1), scalars.float()], dim=1)
        return self.head(pooled).float()


class ContextGate(nn.Module):
    def __init__(self, mean: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("scale", scale.float())
        self.encoder_scale = nn.Parameter(torch.tensor(ENCODER_SCALE))
        self.encoder_shift = nn.Parameter(torch.tensor(ENCODER_SHIFT))
        self.mist_scale = nn.Parameter(torch.tensor(MIST_SCALE))
        self.mist_shift = nn.Parameter(torch.tensor(MIST_SHIFT))
        self.gate = nn.Sequential(
            nn.Linear(CONTEXT_FEATURES, GATE_HIDDEN),
            nn.GELU(),
            nn.Linear(GATE_HIDDEN, 3),
        )
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(
                torch.tensor(
                    [
                        math.log(GATE_ALPHA / (1 - GATE_ALPHA)),
                        math.log(GATE_GAMMA / (1 - GATE_GAMMA)),
                        0.0,
                    ]
                )
            )

    def normalized(self, context: torch.Tensor) -> torch.Tensor:
        return ((context.float() - self.mean) / self.scale).clamp(
            -CONTEXT_CLIP, CONTEXT_CLIP
        )

    def forward(
        self,
        encoder_logits: torch.Tensor,
        mist_probabilities: torch.Tensor,
        delta: torch.Tensor,
        context: torch.Tensor,
        has_mist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoder = self.encoder_scale * encoder_logits.float() + self.encoder_shift
        mist = self.mist_scale * clipped_logit(mist_probabilities) + self.mist_shift
        gated = self.gate(self.normalized(context))
        alpha = torch.sigmoid(gated[:, :1])
        gamma = torch.sigmoid(gated[:, 1:2])
        beta = GATE_BETA_MAX * torch.sigmoid(gated[:, 2:])
        present = has_mist[:, None]
        union = dual_space(encoder, mist, alpha, gamma) + beta * delta.float()
        return (
            torch.where(present, union, encoder),
            encoder,
            torch.where(present, mist, encoder),
        )


class BitRefiner(nn.Module):
    def __init__(
        self, shares: torch.Tensor, marginal: torch.Tensor, bits: int = FINAL_BITS
    ):
        super().__init__()
        self.register_buffer("shares", shares.float())
        self.register_buffer("marginal", clipped_logit(marginal))
        self.bits = nn.Embedding(bits, REFINER_WIDTH)
        self.values = nn.Linear(REFINER_FEATURES, REFINER_WIDTH)
        self.formula = nn.Linear(FORMULA_WIDTH, REFINER_WIDTH)
        self.context = nn.Linear(CONTEXT_FEATURES, REFINER_WIDTH)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                REFINER_WIDTH,
                REFINER_HEADS,
                4 * REFINER_WIDTH,
                REFINER_DROPOUT,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            REFINER_LAYERS,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(REFINER_WIDTH)
        self.out = nn.Linear(REFINER_WIDTH, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        logits: torch.Tensor,
        encoder: torch.Tensor,
        mist: torch.Tensor,
        delta: torch.Tensor,
        formula: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        index = logits.topk(REFINED_BITS, dim=1).indices
        features = torch.stack(
            [
                encoder.float().gather(1, index),
                mist.float().gather(1, index),
                logits.float().gather(1, index),
                delta.float().gather(1, index),
                self.shares[index],
                self.marginal[index],
            ],
            dim=-1,
        )
        tokens = torch.cat(
            [
                self.bits(index) + self.values(features),
                self.formula(formula.float().log1p())[:, None],
                self.context(context.float())[:, None],
            ],
            dim=1,
        )
        refined = self.out(self.norm(self.blocks(tokens)[:, :REFINED_BITS])).squeeze(-1)
        return logits.float().scatter_add(1, index, refined.float())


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
