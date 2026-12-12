import math

import torch
import torch.nn.functional as F
from torch import nn

TOP_BITS = 128
OWN_SLOTS = 8
OWN_SLOT_DIM = 128
OWN_BIAS_INIT = -4.5
FUSION_KNN_INIT = 0.25
FUSION_SMOOTH_INIT = -1.4
FUSION_EPS = 1e-5


class OwnBitHead(nn.Module):
    def __init__(self, bits: int, dim: int, heads: int, hidden_dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.hidden_dropout = hidden_dropout
        head_dim = dim // heads
        self.norm_kv = nn.LayerNorm(dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.seed_queries = nn.Parameter(
            torch.randn(1, heads, OWN_SLOTS, head_dim) * 0.02
        )
        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)
        bound = 1.0 / math.sqrt(dim)
        self.slot_weight = nn.Parameter(
            torch.empty(OWN_SLOTS, dim, OWN_SLOT_DIM).uniform_(-bound, bound)
        )
        self.slot_bias = nn.Parameter(torch.zeros(OWN_SLOTS, OWN_SLOT_DIM))
        self.mid_norm = nn.LayerNorm(OWN_SLOTS * OWN_SLOT_DIM)
        self.head = nn.Linear(OWN_SLOTS * OWN_SLOT_DIM, bits)
        nn.init.constant_(self.head.bias, OWN_BIAS_INIT)

    def forward(self, peaks: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        batch, length, dim = peaks.shape
        head_dim = dim // self.heads
        kv = self.kv_proj(self.norm_kv(peaks)).view(
            batch, length, 2, self.heads, head_dim
        )
        keys, values = kv.permute(2, 0, 3, 1, 4).unbind(0)
        queries = (
            self.q_norm(self.seed_queries).expand(batch, -1, -1, -1).to(values.dtype)
        )
        keys = self.k_norm(keys).to(values.dtype)
        mask = (~padding)[:, None, None, :]
        attended = F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask)
        slots = attended.permute(0, 2, 1, 3).reshape(batch, OWN_SLOTS, dim)
        compressed = (
            torch.bmm(
                slots.transpose(0, 1), self.slot_weight.to(slots.dtype)
            ).transpose(0, 1)
            + self.slot_bias.to(slots.dtype)
        ).reshape(batch, OWN_SLOTS * OWN_SLOT_DIM)
        hidden = F.gelu(self.mid_norm(compressed))
        if self.hidden_dropout > 0.0:
            hidden = F.dropout(hidden, p=self.hidden_dropout, training=self.training)
        return self.head(hidden).float()

    def molecule_logits(
        self,
        peaks: torch.Tensor,
        padding: torch.Tensor,
        owners: torch.Tensor,
        molecules: int,
    ) -> torch.Tensor:
        spectrum_logits = self(peaks, padding)
        total = spectrum_logits.new_zeros(
            molecules, spectrum_logits.shape[-1]
        ).index_add(0, owners, spectrum_logits)
        ones = spectrum_logits.new_ones(len(owners))
        sizes = spectrum_logits.new_zeros(molecules).index_add(0, owners, ones)
        return total / sizes.clamp(min=1).unsqueeze(1)


class BitFusion(nn.Module):
    def __init__(self, cos_gate: bool = False):
        super().__init__()
        self.raw_knn = nn.Parameter(torch.tensor(FUSION_KNN_INIT))
        self.raw_smooth = nn.Parameter(torch.tensor(FUSION_SMOOTH_INIT))
        self.cos_gate = cos_gate
        if cos_gate:
            self.cos_scale = nn.Parameter(torch.tensor(0.0))
            self.smooth_cos_scale = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        own_logits: torch.Tensor,
        spectrum_prior: torch.Tensor,
        empty: torch.Tensor,
        owners: torch.Tensor,
        molecules: int,
        marginal: torch.Tensor,
        cos_max: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid = (~empty).float()
        prior_f = spectrum_prior.float()
        weighted = prior_f.new_zeros(molecules, prior_f.shape[-1]).index_add(
            0, owners, valid.unsqueeze(-1) * prior_f
        )
        counts = valid.new_zeros(molecules).index_add(0, owners, valid)
        has_knn = (counts > 0).float()
        knn_raw = weighted / counts.clamp(min=1.0).unsqueeze(-1)
        marg = marginal.float().clamp(FUSION_EPS, 1.0 - FUSION_EPS)[None, :]
        if self.cos_gate and cos_max is not None:
            cos_sum = valid.new_zeros(molecules).index_add(
                0, owners, valid * cos_max.float()
            )
            mol_cos = cos_sum / counts.clamp(min=1.0)
            centered = mol_cos - 0.5
            tau = torch.sigmoid(
                self.raw_smooth.float() + self.smooth_cos_scale.float() * centered
            ).unsqueeze(-1)
            w_knn = (
                F.softplus(self.raw_knn.float() + self.cos_scale.float() * centered)
                * has_knn
            )
        else:
            tau = torch.sigmoid(self.raw_smooth.float())
            w_knn = F.softplus(self.raw_knn.float()) * has_knn
        knn_prob = ((1.0 - tau) * knn_raw + tau * marg).clamp(
            FUSION_EPS, 1.0 - FUSION_EPS
        )
        delta = torch.logit(knn_prob) - torch.logit(marg)
        return own_logits.float() + w_knn.unsqueeze(-1) * delta


class BitPredictor(nn.Module):
    def __init__(self, bits: int, dim: int, heads: int, cross_own: bool = False):
        super().__init__()
        self.own = OwnBitHead(bits, dim, heads)
        self.cross_own = OwnBitHead(bits, dim, heads) if cross_own else None
        if self.cross_own is not None:
            nn.init.zeros_(self.cross_own.head.weight)
            nn.init.zeros_(self.cross_own.head.bias)
        self.fusion = BitFusion(cos_gate=cross_own)
        self.embedding = nn.Embedding(bits, dim)
        self.strength = nn.Linear(1, dim)
        self.register_buffer("teacher", torch.zeros(()), persistent=False)

    def tokens(
        self, logits: torch.Tensor, batch: dict, spectrum
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = logits.detach().sigmoid()
        if self.training:
            true = batch["fingerprints"].to(scores.dtype)
            scores = self.teacher * true + (1 - self.teacher) * scores
        chosen = scores.topk(TOP_BITS, dim=1)
        dtype = spectrum.values.dtype
        values = self.embedding(chosen.indices)
        values = values + self.strength(chosen.values.unsqueeze(-1).to(dtype))
        detection = logits.gather(1, chosen.indices)
        values = values * torch.sigmoid(detection).unsqueeze(-1).to(values.dtype)
        padding = torch.zeros_like(chosen.indices, dtype=torch.bool)
        return values, padding, detection, chosen.indices
