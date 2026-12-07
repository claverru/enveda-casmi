import torch
from torch import nn

from enveda_casmi.chemistry import OTHER_ADDUCT
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.attention import encoder_layer
from enveda_casmi.modeling.bits import BitPredictor
from enveda_casmi.modeling.memory import EmbeddingMemory
from enveda_casmi.modeling.peaks import MZ_FREQUENCIES, LightPeakEncoder, encode_mz
from enveda_casmi.modeling.tokens import ConditionedTokens, SpectrumTokens

ENERGY_SCALE = 100.0
MAX_TOKENS = 128
CONTEXT_SCALARS = 2
LEGACY_CONTEXT_SCALARS = 4
LEGACY_SIGNAL_LEVEL = -1.0
LEGACY_SIGNAL_SCALE = 10.0


def adapt_pretrained_context(state: dict) -> dict:
    weight_key = "encoder.context.0.weight"
    bias_key = "encoder.context.0.bias"
    weight = state.get(weight_key)
    expected = 2 * MZ_FREQUENCIES + CONTEXT_SCALARS
    legacy = 2 * MZ_FREQUENCIES + LEGACY_CONTEXT_SCALARS
    if weight is None or weight.shape[1] != legacy:
        return state
    adapted = dict(state)
    adapted[weight_key] = weight[:, :expected].contiguous()
    if bias_key in state:
        adapted[bias_key] = (
            state[bias_key]
            + weight[:, expected] * (LEGACY_SIGNAL_LEVEL / LEGACY_SIGNAL_SCALE)
        ).contiguous()
    return adapted


class SpectrumBackbone(nn.Module):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        dim = config.model.dim
        self.peaks = LightPeakEncoder(config)
        self.context = nn.Sequential(
            nn.Linear(2 * MZ_FREQUENCIES + CONTEXT_SCALARS, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.adduct = nn.Embedding(OTHER_ADDUCT + 1, dim)

    def spectrum_context(self, batch: dict) -> torch.Tensor:
        context = self.context(
            torch.cat(
                [
                    encode_mz(batch["precursors"]),
                    torch.stack(
                        [
                            batch["energies"] / ENERGY_SCALE,
                            batch["energy_spans"] / ENERGY_SCALE,
                        ],
                        dim=1,
                    ),
                ],
                dim=-1,
            )
        )
        return (context + self.adduct(batch["adducts"])).unsqueeze(1)

    def backbone_tokens(
        self, batch: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        peaks, padding, strengths = self.peaks(batch, self.spectrum_context(batch))
        return peaks, padding, strengths, peaks[:, 0]


class SpectrumEncoder(SpectrumBackbone):
    def __init__(self, config: ExperimentConfig, with_memory: bool = True):
        super().__init__(config)
        dim = config.model.dim
        head = dim // config.model.heads
        self.mixing = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=config.model.heads,
            dim_feedforward=4 * dim,
            dropout=config.model.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.mixing_query_norm = nn.LayerNorm(head)
        self.mixing_key_norm = nn.LayerNorm(head)
        self.norm = nn.LayerNorm(dim)
        self.predictor = BitPredictor(
            config.fingerprint.bits,
            dim,
            config.model.heads,
            cross_own=config.model.cross_own,
        )
        self.memory = EmbeddingMemory(config) if with_memory else None

    def spectrum_memory(
        self,
        tokens: torch.Tensor,
        padding: torch.Tensor,
        strengths: torch.Tensor,
        owners: torch.Tensor,
        molecules: int,
        width: int,
    ) -> SpectrumTokens:
        memory, memory_padding, _ = self.assemble(
            tokens, padding, owners, molecules, width
        )
        if width > MAX_TOKENS:
            packed, _, _ = self.assemble(
                strengths.unsqueeze(-1), padding, owners, molecules, width
            )
            kept = packed[..., 0].masked_fill(memory_padding, -1.0)
            kept = kept.topk(MAX_TOKENS, dim=1).indices
            kept = kept.unsqueeze(-1).expand(-1, -1, memory.shape[-1])
            memory = memory.gather(1, kept)
            memory_padding = memory_padding.gather(1, kept[..., 0])
        mixed = encoder_layer(
            self.mixing,
            memory,
            memory_padding,
            (self.mixing_query_norm, self.mixing_key_norm),
        )
        return SpectrumTokens(self.norm(mixed), memory_padding)

    def neighbour_state(
        self, batch: dict, precursor: torch.Tensor, return_queries: bool = False
    ) -> tuple:
        owners = batch["spectrum_molecule"]
        structures = batch["spectrum_structures"]
        queries = self.memory.encode(precursor)
        found, scores, fetched, fetched_owners = self.memory.search(
            queries.detach(), structures
        )
        molecules = batch["molecules"]
        spectrum_prior, cos_max, empty = self.memory.spectrum_prior(found, scores)
        if self.training:
            retrieval = self.memory.retrieval_loss(
                queries,
                fetched,
                fetched_owners,
                structures,
                batch.get("spectrum_certain"),
            )
            self.memory.update(batch["spectrum_rows"], queries.detach(), structures)
            out = (spectrum_prior, cos_max, empty, None, retrieval)
            return (*out, queries) if return_queries else out
        votes = self.memory.formula_votes(found, scores, owners, molecules)
        retrieval = (
            self.memory.retrieval_loss(
                queries,
                fetched,
                fetched_owners,
                structures,
                batch.get("spectrum_certain"),
            )
            if (structures >= 0).all()
            else precursor.new_zeros(())
        )
        out = (spectrum_prior, cos_max, empty, votes, retrieval)
        return (*out, queries) if return_queries else out

    def encode_molecule(
        self,
        batch: dict,
        prior_only: bool = False,
        return_queries: bool = False,
    ) -> tuple:
        tokens, padding, strengths, precursor = self.backbone_tokens(batch)
        owners = batch["spectrum_molecule"]
        molecules = batch["molecules"]
        spectrum = self.spectrum_memory(
            tokens, padding, strengths, owners, molecules, batch["token_width"]
        )
        if return_queries:
            spectrum_prior, cos_max, empty, votes, retrieval, queries = self.neighbour_state(
                batch, precursor, return_queries=True
            )
        else:
            spectrum_prior, cos_max, empty, votes, retrieval = self.neighbour_state(
                batch, precursor
            )
        if prior_only:
            total = spectrum_prior.new_zeros(
                molecules, spectrum_prior.shape[-1]
            ).index_add(0, owners, spectrum_prior)
            ones = spectrum_prior.new_ones(len(owners))
            sizes = spectrum_prior.new_zeros(molecules).index_add(0, owners, ones)
            out = (
                spectrum,
                None,
                total / sizes.clamp(min=1).unsqueeze(1),
                votes,
                retrieval,
            )
            return (*out, queries) if return_queries else out
        own_logits = self.predictor.own.molecule_logits(
            tokens, padding, owners, molecules
        )
        if self.predictor.cross_own is not None:
            own_logits = own_logits + self.predictor.cross_own(
                spectrum.values, spectrum.padding
            )
        fused_logits = self.predictor.fusion(
            own_logits,
            spectrum_prior,
            empty,
            owners,
            molecules,
            self.memory.marginal(),
            cos_max,
        )
        out = (spectrum, own_logits, fused_logits, votes, retrieval)
        return (*out, queries) if return_queries else out

    def forward(self, batch: dict) -> ConditionedTokens:
        spectrum, own_logits, logits, votes, retrieval = self.encode_molecule(batch)
        bits, bit_padding, detection, chosen = self.predictor.tokens(
            logits, batch, spectrum
        )
        return ConditionedTokens(
            torch.cat([spectrum.values, bits], dim=1),
            torch.cat([spectrum.padding, bit_padding], dim=1),
            spectrum,
            logits,
            votes,
            retrieval,
            detection,
            chosen,
            own_logits,
        )

    @staticmethod
    def assemble(
        tokens: torch.Tensor,
        padding: torch.Tensor,
        owners: torch.Tensor,
        molecules: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = ~padding
        counts = valid.sum(dim=1)
        totals = counts.new_zeros(molecules).index_add(0, owners, counts)
        starts = totals.cumsum(0) - totals
        ranks = valid.flatten().cumsum(0).view_as(valid) - 1
        slots = (ranks - starts[owners].unsqueeze(1)).masked_fill(padding, width)
        rows = owners.unsqueeze(1).expand_as(slots)
        memory = tokens.new_zeros(molecules, width + 1, tokens.shape[-1])
        memory[rows, slots] = tokens
        memory_padding = torch.ones(
            memory.shape[:2], dtype=torch.bool, device=memory.device
        )
        memory_padding[rows, slots] = padding
        return (
            memory[:, :width].contiguous(),
            memory_padding[:, :width].contiguous(),
            slots,
        )
