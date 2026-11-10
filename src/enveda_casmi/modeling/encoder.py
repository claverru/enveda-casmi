import torch
from torch import nn

from enveda_casmi.chemistry import OTHER_ADDUCT
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.bits import BitPredictor
from enveda_casmi.modeling.memory import EmbeddingMemory
from enveda_casmi.modeling.peaks import MZ_FREQUENCIES, LightPeakEncoder, encode_mz
from enveda_casmi.modeling.tokens import ConditionedTokens, SpectrumTokens

ENERGY_SCALE = 100.0
SIGNAL_SCALE = 10.0
MAX_TOKENS = 128
PRIOR_RANGE = (0.01, 0.99)


class SpectrumBackbone(nn.Module):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        dim = config.model.dim
        self.peaks = LightPeakEncoder(config)
        self.context = nn.Sequential(
            nn.Linear(2 * MZ_FREQUENCIES + 4, dim), nn.GELU(), nn.Linear(dim, dim)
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
                            batch["signal_levels"] / SIGNAL_SCALE,
                            batch["timstof"],
                        ],
                        dim=1,
                    ),
                ],
                dim=-1,
            )
        )
        return (context + self.adduct(batch["adducts"])).unsqueeze(1)

    def backbone_tokens(
        self,
        batch: dict,
        hidden: torch.Tensor | None = None,
        blank: torch.Tensor | None = None,
        quiet: torch.Tensor | None = None,
        hush: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        context = self.spectrum_context(batch)
        peaks, padding, strengths = self.peaks(
            batch, context, hidden, blank, quiet, hush
        )
        return peaks, padding, strengths, peaks[:, 0]


class SpectrumEncoder(SpectrumBackbone):
    def __init__(self, config: ExperimentConfig):
        super().__init__(config)
        dim = config.model.dim
        self.mixing = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=config.model.heads,
            dim_feedforward=4 * dim,
            dropout=config.model.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(dim)
        self.predictor = BitPredictor(config.fingerprint.bits, dim, config.model.heads)
        self.memory = EmbeddingMemory(config)

    def spectrum_memory(
        self,
        tokens: torch.Tensor,
        padding: torch.Tensor,
        strengths: torch.Tensor,
        owners: torch.Tensor,
        molecules: int,
        width: int,
    ) -> SpectrumTokens:
        memory, memory_padding = self.assemble(
            tokens, padding, owners, molecules, width
        )
        if width > MAX_TOKENS:
            packed, _ = self.assemble(
                strengths.unsqueeze(-1), padding, owners, molecules, width
            )
            kept = packed[..., 0].masked_fill(memory_padding, -1.0)
            kept = kept.topk(MAX_TOKENS, dim=1).indices
            memory = memory.gather(
                1, kept.unsqueeze(-1).expand(-1, -1, memory.shape[-1])
            )
            memory_padding = memory_padding.gather(1, kept)
        mixed = self.mixing(memory, src_key_padding_mask=memory_padding)
        return SpectrumTokens(self.norm(mixed), memory_padding)

    def neighbour_prior(
        self, batch: dict, precursor: torch.Tensor
    ) -> tuple[torch.Tensor, list | None, torch.Tensor]:
        owners = batch["spectrum_molecule"]
        structures = batch["spectrum_structures"]
        queries = self.memory.encode(precursor)
        found, scores, fetched, fetched_owners = self.memory.search(
            queries.detach(), structures
        )
        molecules = batch["molecules"]
        prior = self.memory.prior(found, scores, owners, molecules)
        retrieval = self.memory.retrieval_loss(
            queries, fetched, fetched_owners, structures
        )
        if self.training:
            self.memory.update(batch["spectrum_rows"], queries.detach(), structures)
            return prior, None, retrieval
        votes = self.memory.formula_votes(found, scores, owners, molecules)
        return prior, votes, retrieval

    def forward(self, batch: dict) -> ConditionedTokens:
        tokens, padding, strengths, precursor = self.backbone_tokens(batch)
        owners = batch["spectrum_molecule"]
        spectrum = self.spectrum_memory(
            tokens, padding, strengths, owners, batch["molecules"], batch["token_width"]
        )
        probabilities, votes, retrieval = self.neighbour_prior(batch, precursor)
        prior = torch.logit(probabilities.clamp(*PRIOR_RANGE))
        logits = self.predictor.logits(tokens, padding, owners, prior)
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
        )

    @staticmethod
    def assemble(
        tokens: torch.Tensor,
        padding: torch.Tensor,
        owners: torch.Tensor,
        molecules: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        return memory[:, :width].contiguous(), memory_padding[:, :width].contiguous()
