import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from enveda_casmi.config import load_config
from enveda_casmi.modeling.attention import encoder_layer
from enveda_casmi.modeling.encoder import SpectrumBackbone, adapt_pretrained_context
from enveda_casmi.modeling.graph_encoder import (
    GraphEncoder,
    GraphEncoderConfig,
    load_graph_encoder,
)
from enveda_casmi.ranking.cleavage import (
    GRAPH_SCALARS,
    POINTWISE_PHYSICS,
    PPM_CLIP,
    TOP_K,
)
from enveda_casmi.ranking.model import (
    DROPOUT,
    ENCODER_PREFIX,
    EPS,
    MASKED,
    MIN_SCORE,
    SUMMARY,
    SURVIVAL,
    TOP_MISSING,
    UNMATCHED,
    VALIDATION_SETS,
    WIDTH,
    cosine,
    entropy_similarity,
    layer,
    list_losses,
    listed,
    mlp,
    owner_mean,
    ranks,
)
from enveda_casmi.training.runs import ClippedModule, resumed_optimizer, step_schedule

BI_DIM = 384
PROD_DIM = 64
CONSISTENCY_SCALARS = 11
HEAD_IN = 3 * WIDTH + SUMMARY + CONSISTENCY_SCALARS + 1 + PROD_DIM
CAL_SCALE_MIN = -1.5
CAL_SCALE_MAX = 1.5
BI_SCALE_MAX = math.log(30.0)
BI_SCALE_INIT = math.log(10.0)
XAUC_QUEUE = 256


class ContrastiveSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    graph_weights: Path = Field(
        default=Path(
            "outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt"
        ),
        description="Pretrained GraphEncoder (graph-encoder.pt)",
    )
    spectrum_weights: Path = Field(
        default=Path(
            "outputs/experiments/data-fixes/pre-wide512-qk-2p-cool-encoder-dimers.pt"
        ),
        description="GeMS-A pretrained spectrum encoder state dict",
    )
    experiment: Path = Field(
        default=Path("configs/baseline.yaml"),
        description="Experiment config giving the spectrum backbone shape",
    )
    head_rate: float = Field(default=3e-4, gt=0, description="Head learning rate")
    spectrum_rate: float = Field(
        default=1e-4, gt=0, description="Spectrum backbone learning rate"
    )
    graph_rate: float = Field(default=3e-5, gt=0, description="GraphEncoder rate")
    warmup_steps: int = Field(default=500, gt=0, description="Linear warmup steps")
    graph_frozen_steps: int = Field(
        default=250, ge=0, description="Optimizer steps with the GraphEncoder at rate 0"
    )
    weight_decay: float = Field(default=0.01, ge=0, description="AdamW weight decay")
    smoothing: float = Field(default=0.02, ge=0, lt=1, description="Label smoothing")
    cal_weight: float = Field(
        default=1.0, ge=0, description="Weight of the calibrated SigLIP BCE loss"
    )
    bi_weight: float = Field(
        default=0.5, ge=0, description="Weight of the dual-encoder InfoNCE loss"
    )
    forward_weight: float = Field(
        default=0.5, ge=0, description="Weight of the truth forward-fragment loss"
    )
    tau_neg: float = Field(
        default=0.5, gt=0, description="Temperature for hard-decoy SigLIP weighting"
    )


@dataclass(frozen=True)
class SpectrumCache:
    query: torch.Tensor
    ctx: torch.Tensor
    peak_tokens: torch.Tensor
    peak_valid: torch.Tensor
    peak_score: torch.Tensor
    z_s: torch.Tensor


def load_spectrum_backbone(settings: ContrastiveSettings) -> SpectrumBackbone:
    backbone = SpectrumBackbone(load_config(settings.experiment))
    state = adapt_pretrained_context(
        torch.load(settings.spectrum_weights, map_location="cpu", weights_only=True)
    )
    backbone.load_state_dict(
        {
            name.removeprefix(ENCODER_PREFIX): value
            for name, value in state.items()
            if name.startswith(ENCODER_PREFIX)
        }
    )
    return backbone


def residual_block() -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(WIDTH),
        nn.Linear(WIDTH, WIDTH),
        nn.GELU(),
        nn.Dropout(DROPOUT),
        nn.Linear(WIDTH, WIDTH),
    )


def binary_auroc(positives: torch.Tensor, negatives: torch.Tensor) -> float:
    pos = positives.detach().float().reshape(-1)
    neg = negatives.detach().float().reshape(-1)
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    values = torch.cat([pos, neg])
    order = torch.argsort(values)
    sorted_vals = values[order]
    n = values.numel()
    ranks_avg = torch.arange(1, n + 1, device=values.device, dtype=torch.float64)
    diff = torch.cat(
        [
            torch.ones(1, device=values.device, dtype=torch.bool),
            sorted_vals[1:] != sorted_vals[:-1],
            torch.ones(1, device=values.device, dtype=torch.bool),
        ]
    )
    edges = diff.nonzero().squeeze(1)
    for start, end in zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True):
        if end - start > 1:
            ranks_avg[start:end] = 0.5 * (start + 1 + end)
    inv = torch.empty_like(ranks_avg)
    inv[order] = ranks_avg
    pos_count = float(pos.numel())
    neg_count = float(neg.numel())
    pos_rank_sum = float(inv[: pos.numel()].sum())
    return (pos_rank_sum - pos_count * (pos_count + 1.0) / 2.0) / (
        pos_count * neg_count
    )


class PointwiseCleavageScorer(nn.Module):
    def __init__(
        self,
        settings: ContrastiveSettings,
        pretrained: bool = True,
        graph_config: dict | None = None,
    ):
        super().__init__()
        if pretrained:
            self.spectrum = load_spectrum_backbone(settings)
            self.graph = load_graph_encoder(settings.graph_weights)
        else:
            self.spectrum = SpectrumBackbone(load_config(settings.experiment))
            cfg = (
                graph_config
                if graph_config is not None
                else torch.load(
                    settings.graph_weights, map_location="cpu", weights_only=False
                )["config"]
            )
            self.graph = GraphEncoder(GraphEncoderConfig.model_validate(cfg))
        self.graph_frozen = False
        self.encode = self.graph.forward
        spectrum_dim = self.spectrum.adduct.embedding_dim
        graph_dim = self.graph.config.dim
        edge_dim = self.graph.config.edge_dim
        self.peak_in = nn.Linear(spectrum_dim, WIDTH)
        self.query_in = nn.Linear(spectrum_dim, graph_dim)
        self.peak_query_pool = nn.Linear(WIDTH, 1)
        self.peak_query_in = nn.Linear(WIDTH, graph_dim)
        self.ctx_in = mlp(spectrum_dim + SURVIVAL, WIDTH)
        self.ctx_to_frag = nn.Linear(WIDTH, WIDTH)
        self.fragment_atoms = nn.Linear(graph_dim, WIDTH)
        self.fragment_edges = nn.Linear(2 * edge_dim, WIDTH)
        self.fragment_scalars = nn.Linear(GRAPH_SCALARS, WIDTH)
        self.forward_head = nn.Sequential(nn.LayerNorm(WIDTH), mlp(WIDTH, 2))
        self.frag_match = nn.Linear(WIDTH, WIDTH, bias=False)
        self.cross_in = nn.Linear(WIDTH, WIDTH)
        self.forward_in = nn.Linear(6, WIDTH)
        self.topk_attn = nn.Sequential(
            nn.Linear(2 * WIDTH, WIDTH // 2),
            nn.GELU(),
            nn.Linear(WIDTH // 2, 1),
        )
        self.topk_fwd_scale = nn.Parameter(torch.tensor(0.5))
        self.unmatched_in = nn.Linear(3, WIDTH)
        self.unmatched_emb = nn.Parameter(torch.zeros(WIDTH))
        self.physics_in = nn.Linear(POINTWISE_PHYSICS, WIDTH)
        self.unexplained = nn.Parameter(torch.zeros(WIDTH))
        self.token_norm = nn.LayerNorm(WIDTH)
        self.peak_first = layer()
        self.peak_second = layer()
        self.pool_exp = nn.Linear(WIDTH, 1)
        self.pool_unexp = nn.Linear(WIDTH, 1)
        self.pool_unm = nn.Linear(WIDTH, 1)
        self.proj_s = nn.Sequential(
            nn.LayerNorm(graph_dim),
            nn.Linear(graph_dim, BI_DIM),
            nn.GELU(),
            nn.Linear(BI_DIM, BI_DIM, bias=False),
        )
        self.proj_m = nn.Sequential(
            nn.LayerNorm(graph_dim),
            nn.Linear(graph_dim, BI_DIM),
            nn.GELU(),
            nn.Linear(BI_DIM, BI_DIM, bias=False),
        )
        self.proj_prod = nn.Linear(BI_DIM, PROD_DIM)
        self.score_in = nn.Linear(HEAD_IN, WIDTH)
        self.score_block1 = residual_block()
        self.score_block2 = residual_block()
        self.score_out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))
        self.cal_log_scale = nn.Parameter(torch.zeros(()))
        self.cal_bias = nn.Parameter(torch.zeros(()))
        self.bi_logit_scale = nn.Parameter(torch.tensor(BI_SCALE_INIT))
        self.register_buffer(
            "unexp_phys_vec",
            torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, float(PPM_CLIP), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            ),
            persistent=False,
        )
        self._score_compiled = None

    def compile_graph(self) -> None:
        self.encode = torch.compile(self.graph.forward, dynamic=None)
        self._score_compiled = torch.compile(self._score_body, dynamic=True)

    def calibrated(self, scores: torch.Tensor) -> torch.Tensor:
        scale = self.cal_log_scale.clamp(CAL_SCALE_MIN, CAL_SCALE_MAX).exp()
        return scale * scores.float() + self.cal_bias

    def encode_spectra(self, batch: dict) -> SpectrumCache:
        spectrum_context = self.spectrum.spectrum_context(batch)
        tokens, _, _ = self.spectrum.peaks(batch, spectrum_context)
        items = batch["survival"].shape[0]
        owners = batch["owners"]
        context = spectrum_context.squeeze(1).float()
        ctx = self.ctx_in(
            torch.cat([owner_mean(context, owners, items), batch["survival"]], dim=-1)
        )
        peak_tokens = self.peak_in(
            tokens[batch["peak_spectrum"], batch["peak_position"] + 1]
        )
        real_pv = batch["peak_valid"] & (batch["peak_score"] > 0)
        has_obs = real_pv.any(dim=-1).float().unsqueeze(-1)
        peak_prior = batch["peak_score"].clamp(min=MIN_SCORE).log()
        peak_summary = self.masked_pool(
            peak_tokens,
            self.peak_query_pool(peak_tokens).squeeze(-1).float() + peak_prior,
            real_pv,
        )
        query = owner_mean(
            self.query_in(tokens[:, 0]).float(), owners, items
        ) + self.peak_query_in(peak_summary.to(peak_tokens.dtype)).float()
        z_s = F.normalize(self.proj_s(query).float(), dim=-1, eps=1e-6) * has_obs
        return SpectrumCache(
            query=query,
            ctx=ctx,
            peak_tokens=peak_tokens,
            peak_valid=batch["peak_valid"],
            peak_score=batch["peak_score"],
            z_s=z_s,
        )

    def encode_graphs(
        self,
        atoms: torch.Tensor,
        bonds: torch.Tensor,
        hydrogens: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bonds_l = bonds.long()
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.graph_frozen):
            if torch.is_grad_enabled():
                if atoms.shape[0] >= 2:
                    torch._dynamo.mark_dynamic(atoms, 0)
                    torch._dynamo.mark_dynamic(bonds_l, 0)
                    torch._dynamo.mark_dynamic(hydrogens, 0)
                    torch._dynamo.mark_dynamic(atom_mask, 0)
                molecule, atom_emb, edge_emb = self.encode(
                    atoms, bonds_l, hydrogens, atom_mask
                )
            else:
                molecule, atom_emb, edge_emb = self.graph(
                    atoms, bonds_l, hydrogens, atom_mask
                )
        z_m = F.normalize(self.proj_m(molecule.float()).float(), dim=-1)
        return molecule, atom_emb, edge_emb, z_m

    def bi_embed(self, item: dict) -> torch.Tensor:
        if "mzs" in item:
            return self.encode_spectra(item).z_s
        _, _, _, z_m = self.encode_graphs(
            item["atoms"], item["bonds"], item["hydrogens"], item["atom_mask"]
        )
        return z_m

    def fragments_projected(
        self,
        members: torch.Tensor,
        ends: torch.Tensor,
        scalars: torch.Tensor,
        atoms_w: torch.Tensor,
        edges: torch.Tensor,
    ) -> torch.Tensor:
        weights = members.to(atoms_w.dtype)
        pooled = (
            torch.einsum("mpn,mnd->mpd", weights, atoms_w)
            / weights.sum(dim=-1, keepdim=True).clamp(min=1)
            + self.fragment_atoms.bias.to(atoms_w.dtype)
        )
        m, w, _, d = edges.shape
        pad_idx = m * w * w
        edges_flat = torch.cat(
            [edges.reshape(pad_idx, d), edges.new_zeros(1, d)], dim=0
        )
        ends_l = ends.long()
        cut = ends_l[..., 0] >= 0
        rows = torch.arange(m, device=edges.device)[:, None, None]
        flat_idx = torch.where(
            cut,
            (rows * w + ends_l[..., 0].clamp(min=0)) * w + ends_l[..., 1].clamp(min=0),
            pad_idx,
        )
        picked = F.embedding(flat_idx, edges_flat, padding_idx=pad_idx)
        first, second = picked.unbind(dim=2)
        picked = torch.cat([first + second, (first - second).abs()], dim=-1)
        return pooled + self.fragment_edges(picked) + self.fragment_scalars(scalars)

    def predict(self, fragment: torch.Tensor):
        exist, strength = self.forward_head(fragment).float().unbind(dim=-1)
        return exist, torch.sigmoid(exist), torch.sigmoid(strength)

    def summary(self, explained, physics, score, chance, valid) -> torch.Tensor:
        valid = valid.float()
        hit = explained.float() * valid
        count = valid.sum(dim=-1).clamp(min=1)
        hits = hit.sum(dim=-1).clamp(min=1)
        weighted = (hit * score).sum(dim=-1) / (score * valid).sum(dim=-1).clamp(
            min=MIN_SCORE
        )
        error = torch.where(
            hit.sum(dim=-1) > 0,
            (hit * physics[..., 5].abs()).sum(dim=-1) / hits,
            PPM_CLIP,
        )
        kinds = (hit.unsqueeze(-1) * physics[..., 1:4]).sum(dim=1) / hits.unsqueeze(-1)
        labile = (hit * chance).sum(dim=-1) / hits
        return torch.cat(
            [
                torch.stack([hit.sum(dim=-1) / count, weighted, error], dim=-1),
                kinds,
                labile.unsqueeze(-1),
            ],
            dim=-1,
        )

    def consistency(
        self,
        frag_exist,
        chance,
        strength,
        frag_valid,
        frag_hit,
        observed,
        peak_chance,
        peak_strength,
        peak_frag_cos,
        score,
        peak_valid,
    ) -> torch.Tensor:
        valid = frag_valid.float()
        hit_f = frag_hit.float()
        absent = (1 - hit_f) * valid
        predicted = strength * valid
        likely = chance * valid
        observed = observed * valid
        seen = (observed.sum(dim=-1) > 0).float()
        total = predicted.sum(dim=-1) + EPS
        missing = strength * absent
        score = score * peak_valid.float()
        score_denom = score.sum(dim=-1).clamp(min=MIN_SCORE)
        nll = (
            F.binary_cross_entropy_with_logits(
                frag_exist.float(), hit_f, reduction="none"
            ).clamp(max=10.0)
            * valid
        ).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1)
        obs_l1 = torch.where(
            seen > 0,
            (observed * (strength - observed).abs()).sum(dim=-1)
            / observed.sum(dim=-1).clamp(min=EPS),
            1.0,
        )
        has_obs = peak_valid.any(dim=-1).float()
        return torch.stack(
            [
                cosine(predicted, observed) * has_obs,
                entropy_similarity(predicted, observed) * seen * has_obs,
                (missing.sum(dim=-1) / total) * has_obs,
                ((chance * absent).sum(dim=-1) / (likely.sum(dim=-1) + EPS)) * has_obs,
                (chance * absent).amax(dim=-1) * has_obs,
                missing.topk(TOP_MISSING, dim=-1).values.mean(dim=-1) * has_obs,
                (score * peak_strength).sum(dim=-1) / score_denom,
                nll * has_obs,
                obs_l1 * has_obs,
                (score * peak_chance).sum(dim=-1) / score_denom,
                (score * peak_frag_cos).sum(dim=-1) / score_denom,
            ],
            dim=-1,
        )

    @staticmethod
    def masked_pool(
        hidden: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        has = mask.any(dim=-1)
        safe = mask.clone()
        safe[:, 0] = safe[:, 0] | ~has
        weights = logits.masked_fill(~safe, MASKED).softmax(dim=-1) * has.float().unsqueeze(
            -1
        )
        return (weights.unsqueeze(-1) * hidden.float()).sum(dim=1)

    def _score_body(
        self,
        spec_ctx: torch.Tensor,
        spec_peak_tokens: torch.Tensor,
        spec_peak_valid: torch.Tensor,
        spec_peak_score: torch.Tensor,
        spec_z_s: torch.Tensor,
        spec_idx: torch.Tensor,
        u_members: torch.Tensor,
        u_ends: torch.Tensor,
        u_scalars: torch.Tensor,
        exp_pair: torch.Tensor,
        exp_peak: torch.Tensor,
        exp_k: torch.Tensor,
        exp_u: torch.Tensor,
        exp_phys: torch.Tensor,
        frag_valid: torch.Tensor,
        frag_hit: torch.Tensor,
        frag_obs: torch.Tensor,
        f_exist_s: torch.Tensor,
        f_chance_s: torch.Tensor,
        f_strength_s: torch.Tensor,
        atoms_w: torch.Tensor,
        edges: torch.Tensor,
        z_m: torch.Tensor,
    ) -> torch.Tensor:
        n_pairs = spec_idx.shape[0]
        n_peaks = spec_peak_score.shape[1]
        score = spec_peak_score[spec_idx]
        peak_tok = spec_peak_tokens[spec_idx]
        unexp_phys = self.physics_in(self.unexp_phys_vec.to(peak_tok.dtype))
        base_unexp = self.unexplained + unexp_phys
        if exp_pair.shape[0] > 0:
            conditioned = self.ctx_to_frag(spec_ctx)[spec_idx]
            u_base = self.fragments_projected(
                u_members, u_ends, u_scalars, atoms_w, edges
            )
            e_frag = u_base[exp_pair, exp_u] + conditioned[exp_pair]
            with torch.no_grad():
                exist_e, chance_e, strength_e = self.predict(e_frag)
            p_hat = F.normalize(spec_peak_tokens.float(), dim=-1, eps=1e-6)[spec_idx]
            f_hat_e = F.normalize(self.frag_match(e_frag).float(), dim=-1, eps=1e-6)
            cross_e = p_hat[exp_pair, exp_peak] * f_hat_e
            cos_e = cross_e.sum(dim=-1)
            res_e = score[exp_pair, exp_peak] - strength_e
            fwd_feats_e = torch.stack(
                [exist_e, chance_e, strength_e, cos_e, res_e, res_e.abs()], dim=-1
            ).to(e_frag.dtype)
            pair_e = (
                e_frag
                + self.physics_in(exp_phys.to(e_frag.dtype))
                + self.cross_in((cross_e * WIDTH).to(e_frag.dtype))
                + self.forward_in(fwd_feats_e)
            )
            w_attn = self.topk_attn[0].weight
            b_attn = self.topk_attn[0].bias
            peak_proj = F.linear(peak_tok, w_attn[:, :WIDTH], b_attn)
            h_attn = peak_proj[exp_pair, exp_peak] + F.linear(pair_e, w_attn[:, WIDTH:])
            attn_logit_e = (
                self.topk_attn[2](self.topk_attn[1](h_attn)).squeeze(-1).float()
                + self.topk_fwd_scale.float() * exist_e
            )
            flat_slot = (exp_pair * n_peaks + exp_peak) * TOP_K + exp_k
            total_slots = n_pairs * n_peaks * TOP_K
            valid_k_flat = torch.zeros(
                total_slots, dtype=torch.bool, device=peak_tok.device
            )
            valid_k_flat.scatter_(0, flat_slot, True)
            valid_k = valid_k_flat.view(n_pairs, n_peaks, TOP_K)
            has_k = valid_k.any(dim=-1)
            attn_grid = (
                torch.full(
                    (total_slots,), MASKED, dtype=torch.float32, device=peak_tok.device
                )
                .scatter(0, flat_slot, attn_logit_e)
                .view(n_pairs, n_peaks, TOP_K)
            )
            safe_k = valid_k.clone()
            safe_k[..., 0] = safe_k[..., 0] | ~has_k
            w_k = attn_grid.masked_fill(~safe_k, MASKED).softmax(
                dim=-1
            ) * has_k.float().unsqueeze(-1)
            w_e = w_k.view(-1)[flat_slot]
            chance_grid = torch.zeros(
                total_slots, dtype=torch.float32, device=peak_tok.device
            )
            chance_grid.scatter_(0, flat_slot, chance_e)
            p_noisy_or = (
                1.0 - (1.0 - chance_grid.view(n_pairs, n_peaks, TOP_K)).prod(dim=-1)
            ) * has_k.float()
            flat_pk = exp_pair * n_peaks + exp_peak
            pooled_match = (
                torch.zeros(
                    (n_pairs * n_peaks, WIDTH),
                    dtype=pair_e.dtype,
                    device=peak_tok.device,
                )
                .index_add(0, flat_pk, w_e.unsqueeze(-1).to(pair_e.dtype) * pair_e)
                .view(n_pairs, n_peaks, WIDTH)
            )
            hit = has_k.float().unsqueeze(-1).to(pair_e.dtype)
            token = peak_tok + hit * pooled_match + (1 - hit) * base_unexp
            strength_w = (
                torch.zeros(
                    n_pairs * n_peaks, dtype=torch.float32, device=peak_tok.device
                )
                .index_add(0, flat_pk, w_e * strength_e)
                .view(n_pairs, n_peaks)
            )
            cos_w = (
                torch.zeros(
                    n_pairs * n_peaks, dtype=torch.float32, device=peak_tok.device
                )
                .index_add(0, flat_pk, w_e * cos_e)
                .view(n_pairs, n_peaks)
            )
            phys_w = (
                torch.zeros(
                    (n_pairs * n_peaks, POINTWISE_PHYSICS),
                    dtype=torch.float32,
                    device=peak_tok.device,
                )
                .index_add(0, flat_pk, w_e.unsqueeze(-1) * exp_phys.float())
                .view(n_pairs, n_peaks, POINTWISE_PHYSICS)
            )
            phys_w = torch.where(
                has_k.unsqueeze(-1),
                phys_w,
                self.unexp_phys_vec.float().view(1, 1, -1),
            )
        else:
            has_k = torch.zeros(
                (n_pairs, n_peaks), dtype=torch.bool, device=peak_tok.device
            )
            token = peak_tok + base_unexp
            p_noisy_or = torch.zeros(
                (n_pairs, n_peaks), dtype=torch.float32, device=peak_tok.device
            )
            strength_w = torch.zeros(
                (n_pairs, n_peaks), dtype=torch.float32, device=peak_tok.device
            )
            cos_w = torch.zeros(
                (n_pairs, n_peaks), dtype=torch.float32, device=peak_tok.device
            )
            phys_w = (
                self.unexp_phys_vec.float()
                .view(1, 1, -1)
                .expand(n_pairs, n_peaks, POINTWISE_PHYSICS)
            )
        peak_valid = spec_peak_valid[spec_idx]
        real_peak_valid = peak_valid & (score > 0)
        has_obs_peaks = real_peak_valid.any(dim=-1)
        missing = frag_valid & ~frag_hit
        _, picked = f_exist_s.masked_fill(~missing, -torch.inf).topk(UNMATCHED, dim=-1)
        unmatched_valid = missing.gather(1, picked) & has_obs_peaks.unsqueeze(1)
        gathered = torch.stack([f_exist_s, f_chance_s, f_strength_s], dim=-1).gather(
            1, picked.unsqueeze(-1).expand(-1, -1, 3)
        )
        unmatched = (
            self.unmatched_in(gathered.to(token.dtype)) + self.unmatched_emb
        ) * unmatched_valid.unsqueeze(-1).to(token.dtype)
        token_valid = torch.cat([real_peak_valid, unmatched_valid], dim=1)
        safe_tv = token_valid.clone()
        safe_tv[:, 0] = safe_tv[:, 0] | ~token_valid.any(dim=-1)
        hidden = self.token_norm(torch.cat([token, unmatched], dim=1))
        hidden = encoder_layer(self.peak_first, hidden, ~safe_tv)
        hidden = encoder_layer(self.peak_second, hidden, ~safe_tv)
        h_peaks = hidden[:, :n_peaks]
        h_unm = hidden[:, n_peaks:]
        peak_prior = score.clamp(min=MIN_SCORE).log()
        unm_prior = gathered[..., 2].float().clamp(min=MIN_SCORE).log()
        cleaved_exp = self.masked_pool(
            h_peaks,
            self.pool_exp(h_peaks).squeeze(-1).float() + peak_prior,
            real_peak_valid & has_k,
        )
        cleaved_unexp = self.masked_pool(
            h_peaks,
            self.pool_unexp(h_peaks).squeeze(-1).float() + peak_prior,
            real_peak_valid & ~has_k,
        )
        cleaved_unm = self.masked_pool(
            h_unm,
            self.pool_unm(h_unm).squeeze(-1).float() + unm_prior,
            unmatched_valid,
        )
        summary = self.summary(has_k, phys_w, score, p_noisy_or, real_peak_valid)
        consistency = self.consistency(
            f_exist_s,
            f_chance_s,
            f_strength_s,
            frag_valid,
            frag_hit,
            frag_obs,
            p_noisy_or,
            strength_w,
            cos_w,
            score,
            real_peak_valid,
        )
        z_s = spec_z_s[spec_idx]
        prod_raw = z_s * z_m
        cos_global = prod_raw.sum(dim=-1, keepdim=True)
        prod = self.proj_prod(prod_raw)
        feats = torch.cat(
            [
                cleaved_exp,
                cleaved_unexp,
                cleaved_unm,
                summary,
                consistency,
                cos_global,
                prod,
            ],
            dim=-1,
        )
        h = self.score_in(feats)
        h = h + self.score_block1(h)
        h = h + self.score_block2(h)
        return self.score_out(h).squeeze(-1).float()

    def score_from_encoded(
        self,
        spec: SpectrumCache,
        spec_idx: torch.Tensor,
        pair: dict[str, torch.Tensor],
        atoms: torch.Tensor,
        edges: torch.Tensor,
        z_m: torch.Tensor,
        atoms_w: torch.Tensor | None = None,
        frag_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if atoms_w is None:
            atoms_w = F.linear(atoms, self.fragment_atoms.weight)
        with torch.no_grad():
            if frag_base is None:
                frag_base = self.fragments_projected(
                    pair["frag_members"],
                    pair["frag_ends"],
                    pair["frag_scalars"],
                    atoms_w.detach(),
                    edges.detach(),
                )
            conditioned_ng = self.ctx_to_frag(spec.ctx.detach())[spec_idx].unsqueeze(1)
            f_exist_s, f_chance_s, f_strength_s = self.predict(
                frag_base + conditioned_ng
            )
        body = (
            self._score_compiled
            if (
                torch.is_grad_enabled()
                and self._score_compiled is not None
                and pair["exp_pair"].shape[0] > 0
            )
            else self._score_body
        )
        out = body(
            spec.ctx,
            spec.peak_tokens,
            spec.peak_valid,
            spec.peak_score,
            spec.z_s,
            spec_idx,
            pair["u_members"],
            pair["u_ends"],
            pair["u_scalars"],
            pair["exp_pair"],
            pair["exp_peak"],
            pair["exp_k"],
            pair["exp_u"],
            pair["exp_phys"],
            pair["frag_valid"],
            pair["frag_hit"],
            pair["frag_obs"],
            f_exist_s,
            f_chance_s,
            f_strength_s,
            atoms_w,
            edges,
            z_m,
        )
        return out, f_exist_s, f_strength_s

    def score_pair(
        self,
        spectrum: SpectrumCache | dict,
        candidate: dict,
        spec_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        spec = (
            spectrum
            if isinstance(spectrum, SpectrumCache)
            else self.encode_spectra(spectrum)
        )
        _, atoms, edges, z_m = self.encode_graphs(
            candidate["atoms"],
            candidate["bonds"],
            candidate["hydrogens"],
            candidate["atom_mask"],
        )
        if spec_idx is None:
            spec_idx = torch.zeros(
                atoms.shape[0], dtype=torch.long, device=atoms.device
            )
        scores, _, _ = self.score_from_encoded(spec, spec_idx, candidate, atoms, edges, z_m)
        return scores

    def forward_loss(
        self,
        exist: torch.Tensor,
        strength: torch.Tensor,
        frag_valid: torch.Tensor,
        frag_hit: torch.Tensor,
        observed: torch.Tensor,
    ) -> dict:
        valid = frag_valid.float()
        target = frag_hit.float()
        positive = target * valid
        negative = (1 - target) * valid
        losses = F.binary_cross_entropy_with_logits(exist, target, reduction="none")
        bce = 0.5 * (losses * positive).sum(dim=-1) / positive.sum(dim=-1).clamp(
            min=1
        ) + 0.5 * (losses * negative).sum(dim=-1) / negative.sum(dim=-1).clamp(min=1)
        error = F.smooth_l1_loss(strength, observed, beta=0.1, reduction="none")
        intensity = 0.5 * (error * positive).sum(dim=-1) / positive.sum(dim=-1).clamp(
            min=1
        ) + 0.5 * (error * negative).sum(dim=-1) / negative.sum(dim=-1).clamp(min=1)
        seen = positive.sum(dim=-1) > 0
        similar = cosine(strength * valid, observed * valid)
        agreement = torch.where(seen, 1 - similar, 0.0).sum() / seen.sum().clamp(min=1)
        return {
            "loss": bce.mean() + intensity.mean() + agreement,
            "bce": bce,
            "intensity": intensity,
            "cosine": similar,
            "seen": seen,
        }

    def forward_with_graphs(
        self,
        batch: dict,
        atoms: torch.Tensor,
        edges: torch.Tensor,
        z_m: torch.Tensor,
    ) -> dict:
        spec = self.encode_spectra(batch)
        candidate_valid = batch["candidate_valid"]
        items, slots = candidate_valid.shape
        rows = batch["valid_rows"]
        owner = batch["valid_owner"]
        truth_pos = batch["truth_pos"]
        atoms_w = F.linear(atoms, self.fragment_atoms.weight)
        with torch.no_grad():
            frag_base = self.fragments_projected(
                batch["frag_members"],
                batch["frag_ends"],
                batch["frag_scalars"],
                atoms_w.detach(),
                edges.detach(),
            )
        has_swap = "swap_spec" in batch and batch["swap_spec"].numel() > 0
        if has_swap:
            n_cand = len(rows)
            swap_truth_pos = truth_pos[batch["swap_truth_item"]]
            u1 = batch["u_members"].shape[1]
            u2 = batch["swap_u_members"].shape[1]
            u_pad1 = max(0, u2 - u1)
            u_pad2 = max(0, u1 - u2)
            u_members = torch.cat(
                [
                    F.pad(batch["u_members"], (0, 0, 0, u_pad1)),
                    F.pad(batch["swap_u_members"], (0, 0, 0, u_pad2)),
                ],
                dim=0,
            )
            u_ends = torch.cat(
                [
                    F.pad(batch["u_ends"], (0, 0, 0, 0, 0, u_pad1), value=-1),
                    F.pad(batch["swap_u_ends"], (0, 0, 0, 0, 0, u_pad2), value=-1),
                ],
                dim=0,
            )
            u_scalars = torch.cat(
                [
                    F.pad(batch["u_scalars"], (0, 0, 0, u_pad1)),
                    F.pad(batch["swap_u_scalars"], (0, 0, 0, u_pad2)),
                ],
                dim=0,
            )
            merged_pair = {
                "u_members": u_members,
                "u_ends": u_ends,
                "u_scalars": u_scalars,
                "exp_pair": torch.cat(
                    [batch["exp_pair"], batch["swap_exp_pair"] + n_cand], dim=0
                ),
                "exp_peak": torch.cat(
                    [batch["exp_peak"], batch["swap_exp_peak"]], dim=0
                ),
                "exp_k": torch.cat([batch["exp_k"], batch["swap_exp_k"]], dim=0),
                "exp_u": torch.cat([batch["exp_u"], batch["swap_exp_u"]], dim=0),
                "exp_phys": torch.cat(
                    [batch["exp_phys"], batch["swap_exp_phys"]], dim=0
                ),
                "frag_valid": torch.cat(
                    [batch["frag_valid"], batch["frag_valid"][swap_truth_pos]], dim=0
                ),
                "frag_hit": torch.cat(
                    [batch["frag_hit"], batch["swap_frag_hit"]], dim=0
                ),
                "frag_obs": torch.cat(
                    [batch["frag_obs"], batch["swap_frag_obs"]], dim=0
                ),
            }
            all_scores, all_exist, all_strength = self.score_from_encoded(
                spec,
                torch.cat([owner, batch["swap_spec"]], dim=0),
                merged_pair,
                atoms,
                torch.cat([edges, edges[swap_truth_pos]], dim=0),
                torch.cat([z_m, z_m[swap_truth_pos]], dim=0),
                atoms_w=torch.cat([atoms_w, atoms_w[swap_truth_pos]], dim=0),
                frag_base=torch.cat([frag_base, frag_base[swap_truth_pos]], dim=0),
            )
            flat_scores = all_scores[:n_cand]
            swap_scores = all_scores[n_cand:]
            frag_exist = all_exist[:n_cand]
            frag_strength = all_strength[:n_cand]
        else:
            flat_scores, frag_exist, frag_strength = self.score_from_encoded(
                spec,
                owner,
                batch,
                atoms,
                edges,
                z_m,
                atoms_w=atoms_w,
                frag_base=frag_base,
            )
            swap_scores = None
        if torch.is_grad_enabled():
            truth_frag = (
                self.fragments_projected(
                    batch["frag_members"][truth_pos],
                    batch["frag_ends"][truth_pos],
                    batch["frag_scalars"][truth_pos],
                    atoms_w[truth_pos],
                    edges[truth_pos],
                )
                + self.ctx_to_frag(spec.ctx).unsqueeze(1)
            )
            exist_t, _, strength_t = self.predict(truth_frag)
        else:
            exist_t = frag_exist[truth_pos]
            strength_t = frag_strength[truth_pos]
        scores = listed(flat_scores, rows, items, slots).float()
        scores = scores.masked_fill(~candidate_valid, MASKED)
        z_m_grid = listed(z_m, rows, items, slots)
        return {
            "scores": scores,
            "z_s": spec.z_s,
            "z_m": z_m_grid,
            "swap_scores": swap_scores,
            "forward": self.forward_loss(
                exist_t,
                strength_t,
                batch["frag_valid"][truth_pos],
                batch["frag_hit"][truth_pos],
                batch["frag_obs"][truth_pos],
            ),
        }

    def forward(self, batch: dict) -> dict:
        _, atoms, edges, z_m = self.encode_graphs(
            batch["atoms"],
            batch["bonds"],
            batch["hydrogens"],
            batch["atom_mask"],
        )
        return self.forward_with_graphs(batch, atoms, edges, z_m)


class PointwiseCleavageModule(ClippedModule):
    def __init__(self, settings: dict, pretrained: bool = True):
        super().__init__()
        self.settings = settings
        self.options = ContrastiveSettings.model_validate(settings["model"])
        self.model = PointwiseCleavageScorer(self.options, pretrained)
        self.cooldown: tuple[int, dict] | None = None
        self.val_loss: float | None = None
        self.sums: dict[str, torch.Tensor] = {}
        self.real_pos_z: list[torch.Tensor] = []
        self.real_hard_z: list[torch.Tensor] = []
        self.swap_pos_z: list[torch.Tensor] = []
        self.register_buffer("q_pos", torch.zeros(XAUC_QUEUE), persistent=False)
        self.register_buffer("q_neg", torch.zeros(XAUC_QUEUE, 2), persistent=False)
        self.register_buffer(
            "q_valid", torch.zeros(XAUC_QUEUE, dtype=torch.bool), persistent=False
        )
        self.q_ptr = 0

    def cal_loss(
        self,
        scores: torch.Tensor,
        swap_scores: torch.Tensor | None,
        batch: dict,
    ) -> torch.Tensor:
        valid = batch["candidate_valid"]
        label = batch["label"]
        items, slots = valid.shape
        raw = scores.float()
        truth_mask = F.one_hot(label, slots).bool()
        decoy_mask = valid & ~truth_mask
        has_decoy = decoy_mask.any(dim=-1)
        decoy_f = has_decoy.float()
        pos_s = raw.gather(1, label[:, None]).squeeze(1)
        neg_s = raw.masked_fill(~decoy_mask, 0.0)
        hard_logits = (raw.detach() / self.options.tau_neg).masked_fill(
            ~decoy_mask, -1e9
        )
        hard_w = torch.softmax(hard_logits, dim=-1) * decoy_mask.float()
        argmax_idx = raw.detach().masked_fill(~decoy_mask, -1e9).argmax(dim=-1)
        argmax_oh = F.one_hot(argmax_idx, slots).float() * decoy_f[:, None]
        xauc_w = 0.5 * argmax_oh + 0.5 * hard_w
        neg_max = raw.detach().gather(1, argmax_idx[:, None]).squeeze(1)
        safe_w = torch.where(has_decoy[:, None], hard_w, truth_mask.float())
        samp_idx = torch.multinomial(safe_w, 1).squeeze(1)
        neg_samp = raw.detach().gather(1, samp_idx[:, None]).squeeze(1)
        cur_pos = pos_s.detach()
        cur_neg = torch.stack([neg_max, neg_samp], dim=-1)
        pool_pos = torch.cat([cur_pos, self.q_pos], dim=0)
        pool_neg = torch.cat([cur_neg, self.q_neg], dim=0)
        pool_valid = torch.cat([has_decoy.detach(), self.q_valid], dim=0).float()
        pool_denom = pool_valid.sum().clamp(min=1.0)
        term_pos_per_q = (
            F.softplus(-(pos_s[:, None, None] - pool_neg[None, :, :])).mean(dim=-1)
            * pool_valid[None, :]
        ).sum(dim=-1) / pool_denom
        term_pos = (term_pos_per_q * decoy_f).sum() / decoy_f.sum().clamp(min=1.0)
        term_neg_pair = (
            xauc_w[:, None, :] * F.softplus(-(pool_pos[None, :, None] - neg_s[:, None, :]))
        ).sum(dim=-1)
        term_neg_per_q = (term_neg_pair * pool_valid[None, :]).sum(dim=-1) / pool_denom
        term_neg = (term_neg_per_q * decoy_f).sum() / decoy_f.sum().clamp(min=1.0)
        cross_xauc = 0.5 * (term_pos + term_neg)
        if self.training:
            idx = (
                torch.arange(items, device=raw.device) + self.q_ptr
            ) % XAUC_QUEUE
            self.q_pos.index_copy_(0, idx, cur_pos)
            self.q_neg.index_copy_(0, idx, cur_neg)
            self.q_valid.index_copy_(0, idx, has_decoy.detach())
            self.q_ptr = (self.q_ptr + items) % XAUC_QUEUE
        z = self.model.calibrated(raw)
        pos_z = z.gather(1, label[:, None]).squeeze(1)
        pos_loss = F.softplus(-pos_z)
        z_safe = z.masked_fill(~decoy_mask, 0.0)
        hard_neg_bce = (xauc_w * F.softplus(z_safe)).sum(dim=-1)
        iso_bce = torch.where(
            has_decoy, 0.5 * (pos_loss + hard_neg_bce), pos_loss
        ).mean()
        if swap_scores is not None and swap_scores.numel() > 0:
            swap_z = self.model.calibrated(swap_scores.float())
            swap_losses = F.softplus(swap_z).float()
            truth_item = batch["swap_truth_item"]
            totals = torch.zeros(items, device=scores.device, dtype=torch.float32)
            counts = torch.zeros(items, device=scores.device, dtype=torch.float32)
            totals.index_add_(0, truth_item, swap_losses)
            counts.index_add_(0, truth_item, torch.ones_like(swap_losses))
            has_swap = (counts > 0).float()
            swap_loss = totals / counts.clamp(min=1)
            swap_bce = (
                0.25 * (swap_loss * has_swap).sum() / has_swap.sum().clamp(min=1.0)
            )
        else:
            swap_bce = raw.new_tensor(0.0)
        return cross_xauc + iso_bce + swap_bce

    def bi_loss(
        self, z_s: torch.Tensor, z_m: torch.Tensor, batch: dict
    ) -> torch.Tensor:
        valid = batch["candidate_valid"]
        label = batch["label"]
        items = valid.shape[0]
        with torch.amp.autocast(device_type=z_s.device.type, enabled=False):
            scale = (
                self.model.bi_logit_scale.clamp(min=0.0, max=BI_SCALE_MAX)
                .exp()
                .float()
            )
            z_s = z_s.float()
            z_m = z_m.float()
            iso_logits = (scale * (z_s[:, None, :] * z_m).sum(dim=-1)).masked_fill(
                ~valid, MASKED
            )
            loss_iso = list_losses(iso_logits, valid, label, 0.0).mean()
            if items >= 2:
                idx = torch.arange(items, device=z_s.device)
                z_m_pos = z_m[idx, label]
                sim = scale * (z_s @ z_m_pos.T)
                truth_ids = batch["truth_id"]
                dup = (truth_ids[:, None] == truth_ids[None, :]) & ~torch.eye(
                    items, dtype=torch.bool, device=z_s.device
                )
                sim = sim.masked_fill(dup, -1e9)
                loss_sym = 0.5 * (
                    F.cross_entropy(sim, idx) + F.cross_entropy(sim.T, idx)
                )
                return 0.5 * loss_iso + 0.5 * loss_sym
            return loss_iso

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        self.model.graph_frozen = (
            self.cooldown is None and self.global_step < self.options.graph_frozen_steps
        )
        out = self.model(batch)
        l_iso = list_losses(
            out["scores"], batch["candidate_valid"], batch["label"], self.options.smoothing
        ).mean()
        l_cal = self.cal_loss(out["scores"], out["swap_scores"], batch)
        l_bi = self.bi_loss(out["z_s"], out["z_m"], batch)
        l_fwd = out["forward"]["loss"]
        loss = (
            l_iso
            + self.options.cal_weight * l_cal
            + self.options.bi_weight * l_bi
            + self.options.forward_weight * l_fwd
        )
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/iso", l_iso)
        self.log("train/cal", l_cal)
        self.log("train/bi", l_bi)
        self.log("train/fwd", l_fwd)
        return loss

    def on_validation_epoch_start(self) -> None:
        self.sums = {}
        self.real_pos_z = []
        self.real_hard_z = []
        self.swap_pos_z = []

    def add(self, name: str, values: torch.Tensor, where: torch.Tensor) -> None:
        where = where.float()
        total = torch.stack([(values.float() * where).sum(), where.sum()]).double()
        self.sums[name] = self.sums.get(name, 0) + total

    def validation_step(self, batch: dict, batch_idx: int):
        real = batch["real"]
        _, atoms, edges, z_m = self.model.encode_graphs(
            real["atoms"], real["bonds"], real["hydrogens"], real["atom_mask"]
        )
        for prefix, key in zip(VALIDATION_SETS, ("real", "swapped", "blind"), strict=True):
            sub = batch[key]
            out = self.model.forward_with_graphs(sub, atoms, edges, z_m)
            scores = out["scores"]
            forward = out["forward"]
            everyone = torch.ones_like(sub["label"], dtype=torch.bool)
            rank = ranks(scores, sub["label"])
            top = (rank == 1).float()
            self.add(f"{prefix}top1", top, everyone)
            z = self.model.calibrated(scores)
            pos_z = z.gather(1, sub["label"][:, None]).squeeze(1)
            if prefix == "swapped_":
                self.swap_pos_z.append(pos_z.detach().cpu())
            if prefix:
                self.add(f"{prefix}coconut_top1", top, sub["coconut"])
                self.add(f"{prefix}other_top1", top, ~sub["coconut"])
                continue
            losses = list_losses(scores, sub["candidate_valid"], sub["label"], 0.0)
            self.add("loss", losses, everyone)
            self.add("fwd_bce", forward["bce"], everyone)
            self.add("fwd_int", forward["intensity"], everyone)
            self.add("fwd_cos", forward["cosine"], forward["seen"])
            self.add("coconut_top1", top, sub["coconut"])
            self.add("mrr25", 1.0 / rank.float(), everyone)
            bi_sim = (out["z_s"][:, None, :] * out["z_m"]).sum(dim=-1)
            bi_sim_masked = bi_sim.masked_fill(~sub["candidate_valid"], MASKED)
            bi_top = (ranks(bi_sim_masked, sub["label"]) == 1).float()
            self.add("bi_top1", bi_top, everyone)
            slots = scores.shape[1]
            decoy_mask = sub["candidate_valid"] & ~F.one_hot(sub["label"], slots).bool()
            bi_pos = bi_sim.gather(1, sub["label"][:, None]).squeeze(1)
            bi_neg = (bi_sim * decoy_mask.float()).sum(dim=1) / decoy_mask.float().sum(
                dim=1
            ).clamp(min=1)
            self.add("bi_cos_pos", bi_pos, everyone)
            self.add("bi_cos_neg", bi_neg, everyone)
            hard_z = z.masked_fill(~decoy_mask, -1e9).amax(dim=1)
            self.add("z_pos", pos_z, everyone)
            self.add("z_hard_neg", hard_z, everyone)
            self.real_pos_z.append(pos_z.detach().cpu())
            self.real_hard_z.append(hard_z.detach().cpu())

    def on_validation_epoch_end(self) -> None:
        for name, (total, count) in self.sums.items():
            self.log(f"val/{name}", (total / count.clamp(min=1)).float())
        if self.real_pos_z:
            pos = torch.cat(self.real_pos_z)
            hard = torch.cat(self.real_hard_z)
            iso_auroc = binary_auroc(pos, hard)
            self.log("val/cal_auroc_iso", iso_auroc)
            if self.swap_pos_z:
                swap = torch.cat(self.swap_pos_z)
                swap_auroc = binary_auroc(pos, swap)
                self.log("val/cal_auroc_swap", swap_auroc)
                self.log("val/cal_auroc", 0.5 * (iso_auroc + swap_auroc))
            else:
                self.log("val/cal_auroc", iso_auroc)
        if "loss" in self.sums:
            self.val_loss = float(self.sums["loss"][0] / self.sums["loss"][1])

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["val_loss"] = self.val_loss

    def groups(self) -> list[dict]:
        options = self.options
        parts = (
            (self.model.graph.parameters(), options.graph_rate),
            (self.model.spectrum.parameters(), options.spectrum_rate),
        )
        owned = {
            id(p)
            for module in (self.model.graph, self.model.spectrum)
            for p in module.parameters()
        }
        heads = [p for p in self.model.parameters() if id(p) not in owned]
        groups = []
        for parameters, rate in (*parts, (heads, options.head_rate)):
            parameters = list(parameters)
            groups.append(
                {
                    "params": [p for p in parameters if p.ndim >= 2],
                    "lr": rate,
                    "weight_decay": options.weight_decay,
                }
            )
            groups.append(
                {
                    "params": [p for p in parameters if p.ndim < 2],
                    "lr": rate,
                    "weight_decay": 0.0,
                }
            )
        return groups

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.groups(), betas=(0.9, 0.95), fused=torch.cuda.is_available()
        )
        if self.cooldown is None:
            warmup = self.options.warmup_steps
            frozen = self.options.graph_frozen_steps

            def warm(step: int) -> float:
                return min(1.0, (step + 1) / warmup)

            def graph(step: int) -> float:
                return 0.0 if step < frozen else min(1.0, (step - frozen + 1) / warmup)

            lambdas = [graph, graph, warm, warm, warm, warm]
            return step_schedule(
                optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
            )
        steps, state = self.cooldown
        resumed_optimizer(optimizer, state)
        return step_schedule(
            optimizer,
            torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda step: max(0.0, 1 - step / steps)
            ),
        )
