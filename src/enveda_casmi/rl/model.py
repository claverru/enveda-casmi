import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.modeling.attention import encoder_layer
from enveda_casmi.modeling.graph import (
    EDGE_FEED,
    GraphLayer,
)
from enveda_casmi.ranking.cleavage import POINTWISE_PHYSICS, TOP_K
from enveda_casmi.ranking.contrastive import (
    ContrastiveSettings,
    PointwiseCleavageScorer,
    SpectrumCache,
)
from enveda_casmi.ranking.model import MASKED, MIN_SCORE, UNMATCHED, WIDTH
from enveda_casmi.rl.env import (
    BRANCH_HYPER,
    BRANCH_STOP,
    BRANCH_SWITCH,
    BRANCH_TRANSFER,
    BRANCH_UNIT,
    BRANCH_WAVESWAP,
    BRANCH_XFORM,
    HYP_OX_INSERT,
    HYP_VAL_INC,
    NUM_BRANCHES,
    NUM_XF_SUBS,
    UNIT_INSERT,
    UNIT_SLIDE,
    WS_ATOM_SWAP,
    WS_CONJ_SHIFT,
    WS_DBL_TRANSFER,
    XF_ADD_INSERT,
    XF_ADD_LEAF,
    XF_ADD_MOTIF,
    XF_BOND_DEC,
    XF_BOND_INC,
    XF_DEL_CONTRACT,
    XF_DEL_LEAF,
    XF_DEL_MOTIF,
    XF_MUTATE,
    XFORM_GLOBAL_DIM,
    XFORM_MS2_ATOM_DIM,
)
from enveda_casmi.rl.fp import (
    FP_ATOM_DIM,
    FP_BITS,
    FP_EDGE_DIM,
    FP_GLOBAL_DIM,
    FP_MOTIF_DIM,
)
from enveda_casmi.rl.motifs import MOTIF_F_HEAVY, MOTIF_IHD, NUM_MOTIFS, V0_HEAVY

PAIR_DIM = 128
POLICY_LAYERS = 4
LOGIT_CAP = 30.0
NEG_INF = -1e9
ANOM_DIM = 8
_FROZEN_SCORER_PREFIXES = (
    "spectrum.",
    "peak_in.",
    "query_in.",
    "peak_query_pool.",
    "peak_query_in.",
    "ctx_in.",
    "proj_s.",
    "forward_head.",
    "bi_logit_scale",
)


def amp_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if os.environ.get("ENVEDA_RL_FORCE_FP16") == "1":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _softcap_fp32(logits: torch.Tensor, cap: float = LOGIT_CAP) -> torch.Tensor:
    return cap * torch.tanh(logits.float() / cap)


def segment_log_softmax(
    logits: torch.Tensor, seg_ids: torch.Tensor, num_segments: int
) -> torch.Tensor:
    if logits.numel() == 0:
        return logits
    max_per = torch.full(
        (num_segments,), -torch.inf, device=logits.device, dtype=logits.dtype
    )
    max_per.scatter_reduce_(0, seg_ids, logits, reduce="amax", include_self=True)
    shifted = logits - max_per[seg_ids]
    exp_sum = torch.zeros(num_segments, device=logits.device, dtype=logits.dtype)
    exp_sum.index_add_(0, seg_ids, shifted.exp())
    return shifted - exp_sum.clamp(min=1e-30).log()[seg_ids]


def segment_logsumexp(
    values: torch.Tensor, seg_ids: torch.Tensor, num_segments: int
) -> tuple[torch.Tensor, torch.Tensor]:
    has = torch.zeros(num_segments, device=values.device, dtype=torch.bool)
    if values.numel() == 0:
        return (
            torch.zeros(num_segments, device=values.device, dtype=values.dtype),
            has,
        )
    has.scatter_(0, seg_ids, True)
    max_per = torch.full(
        (num_segments,), -torch.inf, device=values.device, dtype=values.dtype
    )
    max_per.scatter_reduce_(0, seg_ids, values, reduce="amax", include_self=True)
    shifted = values - max_per[seg_ids]
    exp_sum = torch.zeros(num_segments, device=values.device, dtype=values.dtype)
    exp_sum.index_add_(0, seg_ids, shifted.exp())
    out = max_per + exp_sum.clamp(min=1e-30).log()
    return torch.where(has, out, torch.zeros_like(out)), has


def segment_kl(
    log_p: torch.Tensor,
    log_q: torch.Tensor,
    seg_ids: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    out = torch.zeros(num_segments, device=log_p.device, dtype=torch.float32)
    if log_p.numel() == 0:
        return out
    terms = log_p.exp() * (log_p.clamp(min=-30.0) - log_q.clamp(min=-30.0))
    out.index_add_(0, seg_ids, terms.float())
    return out.clamp(min=0.0)


def segment_entropy(
    log_p: torch.Tensor, seg_ids: torch.Tensor, num_segments: int
) -> torch.Tensor:
    out = torch.zeros(num_segments, device=log_p.device, dtype=torch.float32)
    if log_p.numel() == 0:
        return out
    terms = -log_p.exp() * log_p.clamp(min=-30.0)
    out.index_add_(0, seg_ids, terms.float())
    return out.clamp(min=0.0)


@dataclass(frozen=True)
class ScorerEvidence:
    score: torch.Tensor
    cal_z: torch.Tensor
    h: torch.Tensor
    cos_global: torch.Tensor
    prod: torch.Tensor
    hidden: torch.Tensor
    token_valid: torch.Tensor
    picked: torch.Tensor
    unmatched_valid: torch.Tensor
    f_chance_s: torch.Tensor
    w_e: torch.Tensor
    exp_pair: torch.Tensor
    exp_peak: torch.Tensor
    exp_u: torch.Tensor


@dataclass(frozen=True)
class PolicyOutput:
    score: torch.Tensor
    cal_z: torch.Tensor
    prox: torch.Tensor
    value: torch.Tensor
    value_logit: torch.Tensor
    exact_logit: torch.Tensor
    branch_logits: torch.Tensor
    branch_log_probs: torch.Tensor
    dec_logits: torch.Tensor
    dec_log_probs: torch.Tensor
    sw_logits: torch.Tensor
    sw_log_probs: torch.Tensor
    hyp_logits: torch.Tensor
    hyp_log_probs: torch.Tensor
    unit_logits: torch.Tensor
    unit_log_probs: torch.Tensor
    ws_logits: torch.Tensor
    ws_log_probs: torch.Tensor
    xf_logits: torch.Tensor
    xf_log_probs: torch.Tensor
    psi: torch.Tensor
    psi_e: torch.Tensor
    g_pol: torch.Tensor


def load_pointwise_v7(
    checkpoint_path: Path, device: torch.device | str = "cpu"
) -> tuple[PointwiseCleavageScorer, dict]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = ContrastiveSettings.model_validate(ckpt["settings"]["model"])
    scorer = PointwiseCleavageScorer(
        model_cfg, pretrained=False, graph_config=ckpt["graph_config"]
    )
    scorer.load_state_dict(ckpt["state_dict"], strict=True)
    return scorer.to(device), ckpt


def run_scorer_with_evidence(
    scorer: PointwiseCleavageScorer,
    spec: SpectrumCache,
    spec_idx: torch.Tensor,
    batch: dict[str, torch.Tensor],
    atoms: torch.Tensor,
    edges: torch.Tensor,
    z_m: torch.Tensor,
) -> ScorerEvidence:
    atoms_w = F.linear(atoms, scorer.fragment_atoms.weight)
    with torch.no_grad():
        frag_base = scorer.fragments_projected(
            batch["frag_members"],
            batch["frag_ends"],
            batch["frag_scalars"],
            atoms_w.detach(),
            edges.detach(),
        )
        conditioned_ng = scorer.ctx_to_frag(spec.ctx.detach())[spec_idx].unsqueeze(1)
        f_exist_s, f_chance_s, f_strength_s = scorer.predict(
            frag_base + conditioned_ng
        )
    n_pairs = spec_idx.shape[0]
    n_peaks = spec.peak_score.shape[1]
    score = spec.peak_score[spec_idx]
    peak_tok = spec.peak_tokens[spec_idx]
    unexp_phys = scorer.physics_in(scorer.unexp_phys_vec.to(peak_tok.dtype))
    base_unexp = scorer.unexplained + unexp_phys
    exp_pair = batch["exp_pair"]
    exp_peak = batch["exp_peak"]
    exp_k = batch["exp_k"]
    exp_u = batch["exp_u"]
    exp_phys = batch["exp_phys"]
    if exp_pair.shape[0] > 0:
        conditioned = scorer.ctx_to_frag(spec.ctx)[spec_idx]
        u_base = scorer.fragments_projected(
            batch["u_members"],
            batch["u_ends"],
            batch["u_scalars"],
            atoms_w,
            edges,
        )
        e_frag = u_base[exp_pair, exp_u] + conditioned[exp_pair]
        with torch.no_grad():
            exist_e, chance_e, strength_e = scorer.predict(e_frag)
        p_hat = F.normalize(spec.peak_tokens.float(), dim=-1, eps=1e-6)[spec_idx]
        f_hat_e = F.normalize(scorer.frag_match(e_frag).float(), dim=-1, eps=1e-6)
        cross_e = p_hat[exp_pair, exp_peak] * f_hat_e
        cos_e = cross_e.sum(dim=-1)
        res_e = score[exp_pair, exp_peak] - strength_e
        fwd_feats_e = torch.stack(
            [exist_e, chance_e, strength_e, cos_e, res_e, res_e.abs()], dim=-1
        ).to(e_frag.dtype)
        pair_e = (
            e_frag
            + scorer.physics_in(exp_phys.to(e_frag.dtype))
            + scorer.cross_in((cross_e * WIDTH).to(e_frag.dtype))
            + scorer.forward_in(fwd_feats_e)
        )
        w_attn = scorer.topk_attn[0].weight
        b_attn = scorer.topk_attn[0].bias
        peak_proj = F.linear(peak_tok, w_attn[:, :WIDTH], b_attn)
        h_attn = peak_proj[exp_pair, exp_peak] + F.linear(pair_e, w_attn[:, WIDTH:])
        attn_logit_e = (
            scorer.topk_attn[2](scorer.topk_attn[1](h_attn)).squeeze(-1).float()
            + scorer.topk_fwd_scale.float() * exist_e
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
            scorer.unexp_phys_vec.float().view(1, 1, -1),
        )
    else:
        has_k = torch.zeros(
            (n_pairs, n_peaks), dtype=torch.bool, device=peak_tok.device
        )
        token = peak_tok + base_unexp
        w_e = torch.zeros(0, dtype=torch.float32, device=peak_tok.device)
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
            scorer.unexp_phys_vec.float()
            .view(1, 1, -1)
            .expand(n_pairs, n_peaks, POINTWISE_PHYSICS)
        )
    peak_valid = spec.peak_valid[spec_idx]
    real_peak_valid = peak_valid & (score > 0)
    has_obs_peaks = real_peak_valid.any(dim=-1)
    frag_valid = batch["frag_valid"]
    frag_hit = batch["frag_hit"]
    frag_obs = batch["frag_obs"]
    missing = frag_valid & ~frag_hit
    _, picked = f_exist_s.masked_fill(~missing, -torch.inf).topk(UNMATCHED, dim=-1)
    unmatched_valid = missing.gather(1, picked) & has_obs_peaks.unsqueeze(1)
    gathered = torch.stack([f_exist_s, f_chance_s, f_strength_s], dim=-1).gather(
        1, picked.unsqueeze(-1).expand(-1, -1, 3)
    )
    unmatched = (
        scorer.unmatched_in(gathered.to(token.dtype)) + scorer.unmatched_emb
    ) * unmatched_valid.unsqueeze(-1).to(token.dtype)
    token_valid = torch.cat([real_peak_valid, unmatched_valid], dim=1)
    safe_tv = token_valid.clone()
    safe_tv[:, 0] = safe_tv[:, 0] | ~token_valid.any(dim=-1)
    hidden = scorer.token_norm(torch.cat([token, unmatched], dim=1))
    hidden = encoder_layer(scorer.peak_first, hidden, ~safe_tv)
    hidden = encoder_layer(scorer.peak_second, hidden, ~safe_tv)
    h_peaks = hidden[:, :n_peaks]
    h_unm = hidden[:, n_peaks:]
    peak_prior = score.clamp(min=MIN_SCORE).log()
    unm_prior = gathered[..., 2].float().clamp(min=MIN_SCORE).log()
    cleaved_exp = scorer.masked_pool(
        h_peaks,
        scorer.pool_exp(h_peaks).squeeze(-1).float() + peak_prior,
        real_peak_valid & has_k,
    )
    cleaved_unexp = scorer.masked_pool(
        h_peaks,
        scorer.pool_unexp(h_peaks).squeeze(-1).float() + peak_prior,
        real_peak_valid & ~has_k,
    )
    cleaved_unm = scorer.masked_pool(
        h_unm,
        scorer.pool_unm(h_unm).squeeze(-1).float() + unm_prior,
        unmatched_valid,
    )
    summary = scorer.summary(has_k, phys_w, score, p_noisy_or, real_peak_valid)
    consistency = scorer.consistency(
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
    z_s = spec.z_s[spec_idx]
    prod_raw = z_s * z_m
    cos_global = prod_raw.sum(dim=-1, keepdim=True)
    prod = scorer.proj_prod(prod_raw)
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
    h = scorer.score_in(feats)
    h = h + scorer.score_block1(h)
    h = h + scorer.score_block2(h)
    out_score = scorer.score_out(h).squeeze(-1).float()
    cal_z = scorer.calibrated(out_score)
    return ScorerEvidence(
        score=out_score,
        cal_z=cal_z,
        h=h,
        cos_global=cos_global,
        prod=prod,
        hidden=hidden,
        token_valid=token_valid,
        picked=picked,
        unmatched_valid=unmatched_valid,
        f_chance_s=f_chance_s,
        w_e=w_e,
        exp_pair=exp_pair,
        exp_peak=exp_peak,
        exp_u=exp_u,
    )


class PolicyGraphLayer(nn.Module):
    split = GraphLayer.split
    attend = GraphLayer.attend

    def __init__(
        self,
        dim: int,
        token_dim: int,
        edge_dim: int,
        heads: int,
        ffn_mult: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.cross_node_norm = nn.LayerNorm(dim)
        self.cross_tok_norm = nn.LayerNorm(token_dim)
        self.cross_q = nn.Linear(dim, dim)
        self.cross_k = nn.Linear(token_dim, dim)
        self.cross_v = nn.Linear(token_dim, dim)
        self.cross_out = nn.Linear(dim, dim)
        nn.init.zeros_(self.cross_out.weight)
        nn.init.zeros_(self.cross_out.bias)

        self.pre_node_norm = nn.LayerNorm(dim)
        self.pre_edge_norm = nn.LayerNorm(edge_dim)
        self.pre_global_norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.edge_multiply = nn.Linear(edge_dim, dim)
        self.edge_add = nn.Linear(edge_dim, dim)
        self.global_edge_multiply = nn.Linear(dim, dim)
        self.global_edge_add = nn.Linear(dim, dim)
        self.global_node_multiply = nn.Linear(dim, dim)
        self.global_node_add = nn.Linear(dim, dim)
        self.node_out = nn.Linear(dim, dim)
        self.edge_out = nn.Linear(dim, edge_dim)
        self.endpoint_sum = nn.Linear(dim, edge_dim)
        self.endpoint_product = nn.Linear(dim, edge_dim)
        self.global_nodes = nn.Linear(2 * dim, dim)
        self.global_edges = nn.Linear(2 * edge_dim, dim)
        self.global_self = nn.Linear(dim, dim)
        self.global_out = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.attn_node_scale = nn.Parameter(torch.full((dim,), 0.1))
        self.attn_edge_scale = nn.Parameter(torch.full((edge_dim,), 0.1))
        self.attn_global_scale = nn.Parameter(torch.full((dim,), 0.1))

        hidden = ffn_mult * dim
        self.node_feed_norm = nn.LayerNorm(dim)
        self.node_feed = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.edge_feed_norm = nn.LayerNorm(edge_dim)
        self.edge_feed = nn.Sequential(
            nn.Linear(edge_dim, EDGE_FEED),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(EDGE_FEED, edge_dim),
        )
        self.global_feed_norm = nn.LayerNorm(dim)
        self.global_feed = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        nn.init.zeros_(self.node_feed[-1].weight)
        nn.init.zeros_(self.node_feed[-1].bias)
        nn.init.zeros_(self.edge_feed[-1].weight)
        nn.init.zeros_(self.edge_feed[-1].bias)
        nn.init.zeros_(self.global_feed[-1].weight)
        nn.init.zeros_(self.global_feed[-1].bias)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        globals_: torch.Tensor,
        tokens: torch.Tensor,
        token_valid: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_mask = mask.unsqueeze(-1)
        pairs = (mask.unsqueeze(1) & mask.unsqueeze(2)).unsqueeze(-1)
        has_ctx = token_valid.any(dim=-1)
        safe_tv = token_valid.clone()
        safe_tv[:, 0] = safe_tv[:, 0] | ~has_ctx
        q = (
            self.cross_q(self.cross_node_norm(nodes))
            .view(nodes.shape[0], nodes.shape[1], self.heads, self.head_dim)
            .transpose(1, 2)
        )
        t_norm = self.cross_tok_norm(tokens)
        k = (
            self.cross_k(t_norm)
            .view(tokens.shape[0], tokens.shape[1], self.heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.cross_v(t_norm)
            .view(tokens.shape[0], tokens.shape[1], self.heads, self.head_dim)
            .transpose(1, 2)
        )
        attn_mask = safe_tv[:, None, None, :]
        ctx = (
            F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            .transpose(1, 2)
            .reshape(nodes.shape[0], nodes.shape[1], self.dim)
        )
        nodes = (
            nodes
            + self.dropout(self.cross_out(ctx))
            * has_ctx.to(nodes.dtype)[:, None, None]
            * node_mask
        )

        nn_in = self.pre_node_norm(nodes) * node_mask
        ee_in = self.pre_edge_norm(edges) * pairs
        gg_in = self.pre_global_norm(globals_)
        dn, de, dg = self.attend(nn_in, ee_in, gg_in, mask)
        nodes = (nodes + self.dropout(dn * self.attn_node_scale)) * node_mask
        edges = (edges + self.dropout(de * self.attn_edge_scale)) * pairs
        globals_ = globals_ + self.dropout(dg * self.attn_global_scale)

        nodes = (
            nodes + self.dropout(self.node_feed(self.node_feed_norm(nodes)))
        ) * node_mask
        edges = (
            edges + self.dropout(self.edge_feed(self.edge_feed_norm(edges)))
        ) * pairs
        globals_ = globals_ + self.dropout(
            self.global_feed(self.global_feed_norm(globals_))
        )
        return nodes, edges, globals_


class CleavageRLModel(nn.Module):
    def __init__(
        self,
        scorer: PointwiseCleavageScorer,
        freeze_scorer: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.scorer = scorer
        self.freeze_scorer = freeze_scorer
        self.scorer_modified = not freeze_scorer
        if freeze_scorer:
            for p in self.scorer.parameters():
                p.requires_grad_(False)
        else:
            self.set_scorer_graph_trainable(True)
        self.scorer.eval()
        graph_dim = scorer.graph.config.dim
        edge_dim = scorer.graph.config.edge_dim
        self.graph_dim = graph_dim
        self.edge_dim = edge_dim

        self.w_h2a = nn.Linear(WIDTH, WIDTH)
        self.w_h2e = nn.Linear(WIDTH, edge_dim)
        self.w_am = nn.Linear(WIDTH, graph_dim)
        self.w_au = nn.Linear(WIDTH, graph_dim)
        self.w_as = nn.Linear(4, graph_dim)
        self.w_fp_atom = nn.Linear(FP_ATOM_DIM, graph_dim)
        self.w_fp_edge = nn.Linear(FP_EDGE_DIM, edge_dim)
        self.fp_bit_emb = nn.Embedding(FP_BITS, WIDTH)
        self.fp_bit_prob = nn.Linear(1, WIDTH)
        self.fp_tok_norm = nn.LayerNorm(WIDTH)
        self.w_em = nn.Linear(edge_dim, edge_dim)
        self.w_eu = nn.Linear(edge_dim, edge_dim)
        self.w_es = nn.Linear(4, edge_dim)
        self.w_g = nn.Linear(WIDTH, graph_dim)
        self.w_prod_g = nn.Linear(scorer.proj_prod.out_features, graph_dim, bias=False)
        nn.init.zeros_(self.w_prod_g.weight)
        self.w_df_g = nn.Linear(XFORM_GLOBAL_DIM, graph_dim)
        self.w_xf_ms2 = nn.Linear(XFORM_MS2_ATOM_DIM, graph_dim)
        self.anom_to_g = nn.Linear(ANOM_DIM, graph_dim, bias=False)
        nn.init.zeros_(self.anom_to_g.weight)

        self.policy_layers = nn.ModuleList(
            PolicyGraphLayer(
                graph_dim, WIDTH, edge_dim, heads=8, ffn_mult=2, dropout=dropout
            )
            for _ in range(POLICY_LAYERS)
        )
        self.node_final_norm = nn.LayerNorm(graph_dim)
        self.edge_final_norm = nn.LayerNorm(edge_dim)
        self.global_final_norm = nn.LayerNorm(graph_dim)

        self.pair_in = nn.Linear(edge_dim + 2 * graph_dim, PAIR_DIM)
        self.pair_g = nn.Linear(graph_dim, PAIR_DIM, bias=False)
        self.pair_out = nn.Sequential(
            nn.LayerNorm(PAIR_DIM),
            nn.GELU(),
            nn.Linear(PAIR_DIM, PAIR_DIM),
        )

        fp_g_dim = FP_GLOBAL_DIM + 1
        df_dim = XFORM_GLOBAL_DIM
        self.branch_head_in = nn.Sequential(
            nn.Linear(graph_dim + WIDTH + 2 + fp_g_dim + df_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.branch_head_out = nn.Linear(256, NUM_BRANCHES)
        self.transfer_dec_in = nn.Sequential(
            nn.Linear(PAIR_DIM, PAIR_DIM),
            nn.LayerNorm(PAIR_DIM),
            nn.GELU(),
        )
        self.transfer_dec_out = nn.Linear(PAIR_DIM, 1)
        self.tr_gamma = nn.Linear(PAIR_DIM, PAIR_DIM)
        self.transfer_inc_in = nn.Sequential(
            nn.Linear(2 * PAIR_DIM + 11, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )
        self.transfer_inc_out = nn.Linear(192, 1)

        self.sw_in = nn.Linear(4 * PAIR_DIM + 6, 256)
        self.sw_g = nn.Linear(graph_dim, 256, bias=False)
        self.sw_norm = nn.LayerNorm(256)
        self.sw_out = nn.Linear(256, 1)

        self.hyp_val_in = nn.Linear(2 * graph_dim + PAIR_DIM + 1, 192)
        self.hyp_val_g = nn.Linear(graph_dim, 192, bias=False)
        self.hyp_val_norm = nn.LayerNorm(192)
        self.hyp_val_out = nn.Linear(192, 1)

        self.hyp_ox_in = nn.Linear(graph_dim + 3 * PAIR_DIM + 1, 192)
        self.hyp_ox_g = nn.Linear(graph_dim, 192, bias=False)
        self.hyp_ox_norm = nn.LayerNorm(192)
        self.hyp_ox_out = nn.Linear(192, 1)

        self.unit_slide_in = nn.Linear(graph_dim + 4 * PAIR_DIM + 4, 256)
        self.unit_slide_g = nn.Linear(graph_dim, 256, bias=False)
        self.unit_slide_norm = nn.LayerNorm(256)
        self.unit_slide_out = nn.Linear(256, 1)

        self.unit_ie_in = nn.Linear(2 * graph_dim + 4 * PAIR_DIM + 5, 256)
        self.unit_ie_g = nn.Linear(graph_dim, 256, bias=False)
        self.unit_ie_norm = nn.LayerNorm(256)
        self.unit_ie_out = nn.Linear(256, 1)

        self.ws_swap_in = nn.Linear(2 * graph_dim + PAIR_DIM + 4, 192)
        self.ws_swap_g = nn.Linear(graph_dim, 192, bias=False)
        self.ws_swap_norm = nn.LayerNorm(192)
        self.ws_swap_out = nn.Linear(192, 1)

        self.ws_conj_in = nn.Linear(2 * graph_dim + 3 * PAIR_DIM + 7, 192)
        self.ws_conj_g = nn.Linear(graph_dim, 192, bias=False)
        self.ws_conj_norm = nn.LayerNorm(192)
        self.ws_conj_out = nn.Linear(192, 1)

        self.ws_dbl_in = nn.Linear(3 * graph_dim + 3 * PAIR_DIM + 4, 192)
        self.ws_dbl_g = nn.Linear(graph_dim, 192, bias=False)
        self.ws_dbl_norm = nn.LayerNorm(192)
        self.ws_dbl_out = nn.Linear(192, 1)

        self.xf_elem_emb = nn.Embedding(9, 64)
        self.xf_motif_emb = nn.Embedding(NUM_MOTIFS, 64)
        self.xf_sub_emb = nn.Embedding(NUM_XF_SUBS, 32)
        self.xf_df_proj = nn.Linear(df_dim, 64)

        self.xf_atom_in = nn.Linear(
            2 * graph_dim + 64 + 64 + 32 + 1 + FP_MOTIF_DIM + 64, 256
        )
        self.xf_atom_g = nn.Linear(graph_dim, 256, bias=False)
        self.xf_post_atom = nn.Linear(3, 256, bias=False)
        nn.init.zeros_(self.xf_post_atom.weight)
        self.xf_atom_norm = nn.LayerNorm(256)
        self.xf_atom_out = nn.Linear(256, 1)

        self.xf_pair_in = nn.Linear(PAIR_DIM + 2 * graph_dim + 64 + 32 + 64 + 10, 256)
        self.xf_pair_g = nn.Linear(graph_dim, 256, bias=False)
        self.xf_post_pair = nn.Linear(3, 256, bias=False)
        nn.init.zeros_(self.xf_post_pair.weight)
        self.xf_pair_norm = nn.LayerNorm(256)
        self.xf_pair_out = nn.Linear(256, 1)

        self.xf_dmot_in = nn.Linear(
            2 * graph_dim + PAIR_DIM + 64 + FP_MOTIF_DIM + 64, 192
        )
        self.xf_dmot_g = nn.Linear(graph_dim, 192, bias=False)
        self.xf_post_dmot = nn.Linear(3, 192, bias=False)
        nn.init.zeros_(self.xf_post_dmot.weight)
        self.xf_dmot_sub = nn.Linear(graph_dim, 192, bias=False)
        nn.init.zeros_(self.xf_dmot_sub.weight)
        self.xf_dmot_norm = nn.LayerNorm(192)
        self.xf_dmot_out = nn.Linear(192, 1)

        self.prox_head = nn.Sequential(
            nn.Linear(graph_dim + WIDTH + fp_g_dim + df_dim, 192),
            nn.GELU(),
            nn.Linear(192, 1),
        )
        self.anom_to_prox = nn.Sequential(
            nn.Linear(ANOM_DIM, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.anom_to_prox[-1].weight)
        nn.init.zeros_(self.anom_to_prox[-1].bias)
        self.value_head = nn.Sequential(
            nn.Linear(graph_dim + WIDTH + 1 + fp_g_dim + df_dim, 192),
            nn.GELU(),
            nn.Linear(192, 1),
        )
        self.anom_to_val = nn.Sequential(
            nn.Linear(ANOM_DIM, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.anom_to_val[-1].weight)
        nn.init.zeros_(self.anom_to_val[-1].bias)
        self.exact_head = nn.Sequential(
            nn.Linear(graph_dim + WIDTH + 2 + fp_g_dim + df_dim, 192),
            nn.GELU(),
            nn.Linear(192, 1),
        )
        self.anom_to_exact = nn.Sequential(
            nn.Linear(ANOM_DIM, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.anom_to_exact[-1].weight)
        nn.init.zeros_(self.anom_to_exact[-1].bias)
        self.register_buffer(
            "motif_f_heavy_t",
            torch.as_tensor(MOTIF_F_HEAVY, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "motif_ihd_t",
            torch.as_tensor(MOTIF_IHD, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "v0_heavy_t",
            torch.as_tensor(V0_HEAVY, dtype=torch.long),
            persistent=False,
        )
        self._triu_cache: dict[
            tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.scorer.eval()
        return self

    def set_scorer_graph_trainable(self, trainable: bool) -> None:
        self.freeze_scorer = not trainable
        if trainable:
            self.scorer_modified = True
        for name, p in self.scorer.named_parameters():
            if trainable and not name.startswith(_FROZEN_SCORER_PREFIXES):
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
        self.scorer.eval()

    def _pair_gpu_tables(
        self, size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (size, device)
        cached = self._triu_cache.get(key)
        if cached is not None:
            return cached
        xs, ys = torch.triu_indices(size, size, offset=1, device=device)
        lut = torch.zeros((size, size), dtype=torch.long, device=device)
        idx = torch.arange(xs.shape[0], dtype=torch.long, device=device)
        lut[xs, ys] = idx
        lut[ys, xs] = idx
        self._triu_cache[key] = (xs, ys, lut)
        return xs, ys, lut

    def encode_spectra(self, spec_batch: dict[str, torch.Tensor]) -> SpectrumCache:
        with torch.no_grad():
            return self.scorer.encode_spectra(spec_batch)

    def _inject_evidence(
        self,
        ev: ScorerEvidence,
        spec: SpectrumCache,
        spec_idx: torch.Tensor,
        batch: dict[str, torch.Tensor],
        atom_emb: torch.Tensor,
        edge_emb: torch.Tensor,
        molecule: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = atom_emb.shape
        device = atom_emb.device
        dtype = atom_emb.dtype
        n_peaks = spec.peak_score.shape[1]
        h_atom = self.w_h2a(ev.hidden.to(dtype))
        h_edge = self.w_h2e(ev.hidden.to(dtype))
        h_atom_p = h_atom[:, :n_peaks]
        h_atom_u = h_atom[:, n_peaks:]
        h_edge_p = h_edge[:, :n_peaks]
        h_edge_u = h_edge[:, n_peaks:]

        u_members = batch["u_members"]
        u_max = u_members.shape[1]
        if ev.exp_pair.numel() > 0:
            pk_score = spec.peak_score[spec_idx[ev.exp_pair], ev.exp_peak].float()
            ev_w = (ev.w_e * pk_score).clamp(min=0.0)
            flat_u = ev.exp_pair * u_max + ev.exp_u
            u_ha = torch.zeros((b * u_max, WIDTH), device=device, dtype=dtype)
            u_ha.index_add_(
                0,
                flat_u,
                (ev_w.unsqueeze(-1).to(dtype) * h_atom_p[ev.exp_pair, ev.exp_peak]),
            )
            u_he = torch.zeros((b * u_max, self.edge_dim), device=device, dtype=dtype)
            u_he.index_add_(
                0,
                flat_u,
                (ev_w.unsqueeze(-1).to(dtype) * h_edge_p[ev.exp_pair, ev.exp_peak]),
            )
            u_w = torch.zeros(b * u_max, device=device, dtype=torch.float32)
            u_w.index_add_(0, flat_u, ev_w)
            u_cnt = torch.zeros(b * u_max, device=device, dtype=torch.float32)
            u_cnt.index_add_(0, flat_u, (ev_w > 0).float())
            u_ha = u_ha.view(b, u_max, WIDTH)
            u_he = u_he.view(b, u_max, self.edge_dim)
            u_w = u_w.view(b, u_max)
            u_cnt = u_cnt.view(b, u_max)
            um_f = u_members.to(dtype)
            atom_matched_sum = torch.einsum("bun,bud->bnd", um_f, u_ha)
            atom_matched_w = torch.einsum("bun,bu->bn", u_members.float(), u_w)
            atom_matched_cnt = torch.einsum("bun,bu->bn", u_members.float(), u_cnt)
            atom_matched = (
                atom_matched_sum
                / atom_matched_w.clamp(min=1e-6).unsqueeze(-1).to(dtype)
            ) * (atom_matched_w > 0).unsqueeze(-1).to(dtype)

            u_ends = batch["u_ends"].long()
            cut_ok = (u_ends[..., 0] >= 0) & (u_w.unsqueeze(-1) > 0)
            cb, cu, cc = torch.nonzero(cut_ok, as_tuple=True)
            edge_matched_sum = torch.zeros(
                (b * n * n, self.edge_dim), device=device, dtype=dtype
            )
            edge_matched_w = torch.zeros(b * n * n, device=device, dtype=torch.float32)
            if cb.numel() > 0:
                ea = u_ends[cb, cu, cc, 0]
                eb = u_ends[cb, cu, cc, 1]
                flat_e = (cb * n + ea) * n + eb
                edge_matched_sum.index_add_(0, flat_e, u_he[cb, cu])
                edge_matched_w.index_add_(0, flat_e, u_w[cb, cu])
            edge_matched_w = edge_matched_w.view(b, n, n)
            edge_matched = (
                edge_matched_sum.view(b, n, n, self.edge_dim)
                / edge_matched_w.clamp(min=1e-6).unsqueeze(-1).to(dtype)
            ) * (edge_matched_w > 0).unsqueeze(-1).to(dtype)
        else:
            atom_matched = torch.zeros((b, n, WIDTH), device=device, dtype=dtype)
            atom_matched_w = torch.zeros((b, n), device=device, dtype=torch.float32)
            atom_matched_cnt = torch.zeros((b, n), device=device, dtype=torch.float32)
            edge_matched = torch.zeros(
                (b, n, n, self.edge_dim), device=device, dtype=dtype
            )
            edge_matched_w = torch.zeros((b, n, n), device=device, dtype=torch.float32)

        picked = ev.picked
        unm_valid = ev.unmatched_valid
        unm_w = ev.f_chance_s.gather(1, picked) * unm_valid.float()
        unm_mem = batch["frag_members"].gather(
            1, picked.unsqueeze(-1).expand(-1, -1, n)
        )
        unm_w_d = unm_w.unsqueeze(-1).to(dtype)
        atom_missed_sum = torch.einsum(
            "bun,bud->bnd", unm_mem.to(dtype), unm_w_d * h_atom_u
        )
        atom_missed_w = torch.einsum("bun,bu->bn", unm_mem.float(), unm_w)
        atom_missed_max = (unm_mem.float() * unm_w.unsqueeze(-1)).amax(dim=1)
        atom_missed = (
            atom_missed_sum / atom_missed_w.clamp(min=1e-6).unsqueeze(-1).to(dtype)
        ) * (atom_missed_w > 0).unsqueeze(-1).to(dtype)

        unm_ends = batch["frag_ends"].long().gather(
            1, picked[:, :, None, None].expand(-1, -1, 2, 2)
        )
        ucut_ok = (
            (unm_ends[..., 0] >= 0)
            & unm_valid.unsqueeze(-1)
            & (unm_w.unsqueeze(-1) > 0)
        )
        ub, uu, uc = torch.nonzero(ucut_ok, as_tuple=True)
        edge_missed_sum = torch.zeros(
            (b * n * n, self.edge_dim), device=device, dtype=dtype
        )
        edge_missed_w = torch.zeros(b * n * n, device=device, dtype=torch.float32)
        if ub.numel() > 0:
            ea = unm_ends[ub, uu, uc, 0]
            eb = unm_ends[ub, uu, uc, 1]
            flat_e = (ub * n + ea) * n + eb
            edge_missed_sum.index_add_(
                0, flat_e, unm_w[ub, uu].unsqueeze(-1).to(dtype) * h_edge_u[ub, uu]
            )
            edge_missed_w.index_add_(0, flat_e, unm_w[ub, uu])
        edge_missed_w = edge_missed_w.view(b, n, n)
        edge_missed = (
            edge_missed_sum.view(b, n, n, self.edge_dim)
            / edge_missed_w.clamp(min=1e-6).unsqueeze(-1).to(dtype)
        ) * (edge_missed_w > 0).unsqueeze(-1).to(dtype)

        atom_scalars = torch.stack(
            [
                torch.log1p(atom_matched_w),
                torch.log1p(atom_missed_w),
                torch.log1p(atom_matched_cnt),
                atom_missed_max,
            ],
            dim=-1,
        ).to(dtype)

        is_bridge_mat = torch.zeros((b, n, n), device=device, dtype=torch.float32)
        in_ring_mat = torch.zeros((b, n, n), device=device, dtype=torch.float32)
        fp_edge_mat = torch.zeros(
            (b, n, n, FP_EDGE_DIM), device=device, dtype=torch.float32
        )
        ev_valid = batch["edge_valid"]
        eb_idx, ee_idx = torch.nonzero(ev_valid, as_tuple=True)
        if eb_idx.numel() > 0:
            eu = batch["edge_u"][eb_idx, ee_idx]
            evv = batch["edge_v"][eb_idx, ee_idx]
            br = batch["edge_bridge"][eb_idx, ee_idx].float()
            rg = 1.0 - br
            is_bridge_mat[eb_idx, eu, evv] = br
            is_bridge_mat[eb_idx, evv, eu] = br
            in_ring_mat[eb_idx, eu, evv] = rg
            in_ring_mat[eb_idx, evv, eu] = rg
            fpe = batch["fp_edge"][eb_idx, ee_idx].float()
            fp_edge_mat[eb_idx, eu, evv] = fpe
            fp_edge_mat[eb_idx, evv, eu] = fpe

        edge_scalars = torch.stack(
            [
                torch.log1p(edge_matched_w),
                torch.log1p(edge_missed_w),
                is_bridge_mat,
                in_ring_mat,
            ],
            dim=-1,
        ).to(dtype)

        atom_mask = batch["atom_mask"]
        node_mask = atom_mask.unsqueeze(-1).to(dtype)
        pairs = (
            (atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2)).unsqueeze(-1).to(dtype)
        )
        fp_valid_m = batch["fp_valid"].to(dtype)[:, None, None]
        fp_atom_proj = self.w_fp_atom(batch["fp_atom"].to(dtype)) * fp_valid_m
        fp_edge_proj = self.w_fp_edge(fp_edge_mat.to(dtype)) * fp_valid_m.unsqueeze(-1)
        n_0 = (
            atom_emb
            + self.w_am(atom_matched)
            + self.w_au(atom_missed)
            + self.w_as(atom_scalars)
            + fp_atom_proj
            + self.w_xf_ms2(batch["xform_atom_ms2"].to(dtype))
        ) * node_mask
        e_0 = (
            edge_emb
            + self.w_em(edge_matched)
            + self.w_eu(edge_missed)
            + self.w_es(edge_scalars)
            + fp_edge_proj
        ) * pairs
        is_ex_g = batch["delta_f"][:, 10:11].to(dtype)
        prod_feat = ev.prod.detach() if self.freeze_scorer else ev.prod
        g_0 = (
            molecule
            + self.w_g(ev.h.to(dtype)) * is_ex_g
            + self.w_prod_g(prod_feat.to(dtype))
            + self.w_df_g(batch["delta_f"].to(dtype))
        )
        return n_0, e_0, g_0, atom_missed_max

    def _xf_post_feats(
        self,
        df_cur: torch.Tensor,
        dihd_cur: torch.Tensor,
        cur_l1: torch.Tensor,
        b_idx: torch.Tensor,
        d_fh: torch.Tensor,
        d_ihd: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        new_df = df_cur[b_idx] - d_fh
        new_dihd = dihd_cur[b_idx] - d_ihd
        post_l1 = new_df.abs().sum(dim=-1) + new_dihd.abs()
        delta_l1 = cur_l1[b_idx] - post_l1
        reaches_exact = (post_l1 < 0.5).float()
        return torch.stack(
            [
                reaches_exact,
                (delta_l1 * 0.25).clamp(-2.0, 4.0),
                (post_l1 * 0.125).clamp(0.0, 4.0),
            ],
            dim=-1,
        ).to(dtype)

    def forward_trunk(
        self,
        spec: SpectrumCache,
        batch: dict[str, torch.Tensor],
        score_only: bool = False,
    ) -> PolicyOutput:
        spec_idx = batch["spec_idx"]
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self.freeze_scorer
        ):
            molecule, atom_emb, edge_emb, z_m = self.scorer.encode_graphs(
                batch["atoms"],
                batch["bonds"],
                batch["hydrogens"],
                batch["atom_mask"],
            )
            ev = run_scorer_with_evidence(
                self.scorer, spec, spec_idx, batch, atom_emb, edge_emb, z_m
            )
        if self.freeze_scorer:
            molecule = molecule.detach()
            atom_emb = atom_emb.detach()
            edge_emb = edge_emb.detach()

        n_pol, e_pol, g_pol, atom_missed_max = self._inject_evidence(
            ev, spec, spec_idx, batch, atom_emb, edge_emb, molecule
        )
        atom_mask = batch["atom_mask"]
        spec_tokens = ev.hidden.detach() if self.freeze_scorer else ev.hidden
        fp_valid_b = batch["fp_valid"]
        fp_tok_valid = batch["fp_miss_valid"] & fp_valid_b.unsqueeze(1)
        fp_tok_raw = self.fp_bit_emb(batch["fp_miss_bits"]) + self.fp_bit_prob(
            batch["fp_miss_probs"].unsqueeze(-1).to(n_pol.dtype)
        )
        fp_tokens = self.fp_tok_norm(fp_tok_raw) * fp_tok_valid.unsqueeze(-1).to(
            n_pol.dtype
        )
        tokens = torch.cat(
            [spec_tokens.to(n_pol.dtype), fp_tokens.to(n_pol.dtype)], dim=1
        )
        all_token_valid = torch.cat([ev.token_valid, fp_tok_valid], dim=1)
        for layer in self.policy_layers:
            n_pol, e_pol, g_pol = layer(
                n_pol, e_pol, g_pol, tokens, all_token_valid, atom_mask
            )
        n_valid = atom_mask.float().sum(dim=-1).clamp(min=1.0)
        fp_vf = fp_valid_b.float()
        fp_r12_lo = batch["fp_atom"][:, :, 3].float()
        fp_bad_a = batch["fp_atom"][:, :, 5].float()
        fp_lo_min = (
            torch.where(atom_mask, fp_r12_lo, torch.full_like(fp_r12_lo, 2.0)).amin(
                dim=-1
            )
            * fp_vf
        )
        fp_lo_sorted = torch.where(
            atom_mask, fp_r12_lo, torch.full_like(fp_r12_lo, 3.0)
        ).sort(dim=-1).values
        idx10 = (
            ((n_valid - 1.0) * 0.10)
            .long()
            .clamp(min=0, max=fp_r12_lo.shape[1] - 1)
        )
        fp_lo_p10 = fp_lo_sorted.gather(1, idx10.unsqueeze(1)).squeeze(1) * fp_vf
        fp_bad_max = (
            torch.where(atom_mask, fp_bad_a, torch.zeros_like(fp_bad_a)).amax(dim=-1)
            * fp_vf
        )
        fp_bad_frac = (
            ((fp_bad_a > 0.35) & atom_mask).float().sum(dim=-1) / n_valid * fp_vf
        )
        miss_mass = (
            (batch["fp_miss_probs"].float() * batch["fp_miss_valid"].float()).sum(
                dim=-1
            )
            * 0.125
            * fp_vf
        )
        max_unm_a = torch.log1p(
            torch.where(
                atom_mask, atom_missed_max, torch.zeros_like(atom_missed_max)
            ).amax(dim=-1)
        )
        xf_c_mean = (
            (batch["xform_atom_ms2"][:, :, 2].float() * atom_mask.float()).sum(dim=-1)
            / n_valid
        )
        cos_g = (
            (ev.cos_global.detach() if self.freeze_scorer else ev.cos_global)
            .float()
            .squeeze(-1)
        )
        anom_d = torch.stack(
            [
                cos_g,
                fp_lo_min,
                fp_lo_p10,
                fp_bad_max,
                fp_bad_frac,
                miss_mass,
                max_unm_a,
                xf_c_mean,
            ],
            dim=-1,
        )
        g_pol = self.global_final_norm(g_pol) + self.anom_to_g(anom_d.to(g_pol.dtype))

        b, size, _ = n_pol.shape
        device = n_pol.device
        dtype = g_pol.dtype

        h_feat = ev.h.detach() if self.freeze_scorer else ev.h
        score_f = ev.score.detach() if self.freeze_scorer else ev.score
        cal_z_f = ev.cal_z.detach() if self.freeze_scorer else ev.cal_z
        h_d = h_feat.to(dtype)
        s_d = score_f.unsqueeze(-1).to(dtype)
        cz_d = cal_z_f.unsqueeze(-1).to(dtype)
        fp_v_d = fp_valid_b.to(dtype).unsqueeze(-1)
        fp_g_d = torch.cat(
            [batch["fp_global"].to(dtype) * fp_v_d, fp_v_d], dim=-1
        )
        df_d = batch["delta_f"].to(dtype)
        is_ex_f = df_d[:, 10:11]
        h_g = h_d * is_ex_f
        s_g = s_d * is_ex_f
        cz_g = cz_d * is_ex_f

        branch_in = torch.cat([g_pol, h_g, s_g, cz_g, fp_g_d, df_d], dim=-1)
        gh_in = torch.cat([g_pol, h_g, fp_g_d, df_d], dim=-1)
        prox = torch.sigmoid(
            self.prox_head(gh_in).squeeze(-1).float()
            + self.anom_to_prox(anom_d.to(dtype)).squeeze(-1).float()
        )
        with torch.amp.autocast(device_type=device.type, enabled=False):
            value_logit = _softcap_fp32(
                self.value_head(
                    torch.cat([g_pol, h_g, s_g, fp_g_d, df_d], dim=-1).float()
                ).squeeze(-1)
                + self.anom_to_val(anom_d).squeeze(-1),
                15.0,
            )
        value = torch.sigmoid(value_logit)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            exact_logit = _softcap_fp32(
                self.exact_head(branch_in.float()).squeeze(-1)
                + self.anom_to_exact(anom_d).squeeze(-1),
                15.0,
            )

        if score_only:
            empty_f = torch.zeros(0, device=device, dtype=torch.float32)
            empty_t = torch.zeros((0,), device=device, dtype=dtype)
            return PolicyOutput(
                score=ev.score,
                cal_z=ev.cal_z,
                prox=prox,
                value=value,
                value_logit=value_logit,
                exact_logit=exact_logit,
                branch_logits=empty_f,
                branch_log_probs=empty_f,
                dec_logits=empty_f,
                dec_log_probs=empty_f,
                sw_logits=empty_f,
                sw_log_probs=empty_f,
                hyp_logits=empty_f,
                hyp_log_probs=empty_f,
                unit_logits=empty_f,
                unit_log_probs=empty_f,
                ws_logits=empty_f,
                ws_log_probs=empty_f,
                xf_logits=empty_f,
                xf_log_probs=empty_f,
                psi=empty_t,
                psi_e=empty_t,
                g_pol=g_pol,
            )

        node_mask = atom_mask.unsqueeze(-1).to(n_pol.dtype)
        pairs = (
            (atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2))
            .unsqueeze(-1)
            .to(e_pol.dtype)
        )
        n_pol = self.node_final_norm(n_pol) * node_mask
        e_pol = self.edge_final_norm(e_pol) * pairs

        xs, ys, plut = self._pair_gpu_tables(size, device)
        e_sym = 0.5 * (e_pol[:, xs, ys] + e_pol[:, ys, xs])
        nx = n_pol[:, xs]
        ny = n_pol[:, ys]
        pair_raw = torch.cat([e_sym, nx + ny, (nx - ny).abs()], dim=-1)
        psi = self.pair_out(
            self.pair_in(pair_raw) + self.pair_g(g_pol).unsqueeze(1)
        )

        edge_pidx = plut[batch["edge_u"], batch["edge_v"]]
        b_arange = torch.arange(b, device=device).unsqueeze(1)
        psi_e = psi[b_arange, edge_pidx]

        br_h = self.branch_head_in(branch_in)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            branch_raw = _softcap_fp32(self.branch_head_out(br_h.float()))
        branch_mask = batch["branch_mask"]
        branch_logits = branch_raw.masked_fill(~branch_mask, NEG_INF)
        branch_log_probs = F.log_softmax(branch_logits, dim=-1)

        dec_h = self.transfer_dec_in(psi_e)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            dec_raw = _softcap_fp32(
                self.transfer_dec_out(dec_h.float()).squeeze(-1)
            )
        dec_valid = batch["transfer_dec_valid"]
        has_dec = dec_valid.any(dim=-1)
        safe_dec = dec_valid.clone()
        safe_dec[:, 0] = safe_dec[:, 0] | ~has_dec
        dec_logits = dec_raw.masked_fill(~safe_dec, NEG_INF)
        dec_log_probs = F.log_softmax(dec_logits, dim=-1)

        dists_t = batch["dists"]
        bonds_t = batch["bonds"]
        atoms_t = batch["atoms"]
        hyd_t = batch["hydrogens"]
        fp_motif_g = batch["fp_motif"].to(dtype) * fp_v_d.unsqueeze(-1)

        switches = batch["switches"]
        if switches.shape[0] > 0:
            sw_b, sw_e1, sw_e2, a1u, a1v, a2u, a2v = switches.unbind(dim=-1)
            pr1 = psi_e[sw_b, sw_e1]
            pr2 = psi_e[sw_b, sw_e2]
            pa1 = psi[sw_b, plut[a1u, a1v]]
            pa2 = psi[sw_b, plut[a2u, a2v]]
            sw_d1 = dists_t[sw_b, a1u, a1v].float() * 0.125
            sw_d2 = dists_t[sw_b, a2u, a2v].float() * 0.125
            sw_br1 = batch["edge_bridge"][sw_b, sw_e1].float()
            sw_br2 = batch["edge_bridge"][sw_b, sw_e2].float()
            sw_geom = torch.stack(
                [
                    torch.minimum(sw_d1, sw_d2),
                    torch.maximum(sw_d1, sw_d2),
                    0.5 * (sw_br1 + sw_br2),
                    (sw_br1 - sw_br2).abs(),
                    (
                        batch["edge_ord"][sw_b, sw_e1].float()
                        + batch["edge_ord"][sw_b, sw_e2].float()
                    )
                    / 6.0,
                    (
                        bonds_t[sw_b, a1u, a1v].float()
                        + bonds_t[sw_b, a2u, a2v].float()
                    )
                    / 6.0,
                ],
                dim=-1,
            ).to(dtype)
            sw_feat = torch.cat(
                [pr1 + pr2, (pr1 - pr2).abs(), pa1 + pa2, (pa1 - pa2).abs(), sw_geom],
                dim=-1,
            )
            sw_h = F.gelu(
                self.sw_norm(self.sw_in(sw_feat) + self.sw_g(g_pol)[sw_b])
            )
            with torch.amp.autocast(device_type=device.type, enabled=False):
                sw_logits = _softcap_fp32(self.sw_out(sw_h.float()).squeeze(-1))
            sw_log_probs = segment_log_softmax(sw_logits, sw_b, b)
        else:
            sw_logits = torch.zeros(0, device=device, dtype=torch.float32)
            sw_log_probs = torch.zeros(0, device=device, dtype=torch.float32)

        hypers = batch["hypers"]
        if hypers.shape[0] > 0:
            h_b, h_sub, h_p, h_x, h_y = hypers.unbind(dim=-1)
            hyp_logits = torch.zeros(
                hypers.shape[0], device=device, dtype=torch.float32
            )
            is_val = h_sub <= 1
            if is_val.any():
                vb = h_b[is_val]
                vp = h_p[is_val]
                vx = h_x[is_val]
                vsign = (h_sub[is_val] == HYP_VAL_INC).to(dtype).unsqueeze(-1)
                vfeat = torch.cat(
                    [n_pol[vb, vp], n_pol[vb, vx], psi[vb, plut[vp, vx]], vsign],
                    dim=-1,
                )
                vh = F.gelu(
                    self.hyp_val_norm(
                        self.hyp_val_in(vfeat) + self.hyp_val_g(g_pol)[vb]
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    hyp_logits[is_val] = _softcap_fp32(
                        self.hyp_val_out(vh.float()).squeeze(-1)
                    )
            is_ox = ~is_val
            if is_ox.any():
                ob = h_b[is_ox]
                op = h_p[is_ox]
                ox = h_x[is_ox]
                oy = h_y[is_ox]
                osign = (h_sub[is_ox] == HYP_OX_INSERT).to(dtype).unsqueeze(-1)
                ppx = psi[ob, plut[op, ox]]
                ppy = psi[ob, plut[op, oy]]
                ofeat = torch.cat(
                    [
                        n_pol[ob, op],
                        psi[ob, plut[ox, oy]],
                        ppx + ppy,
                        (ppx - ppy).abs(),
                        osign,
                    ],
                    dim=-1,
                )
                oh = F.gelu(
                    self.hyp_ox_norm(
                        self.hyp_ox_in(ofeat) + self.hyp_ox_g(g_pol)[ob]
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    hyp_logits[is_ox] = _softcap_fp32(
                        self.hyp_ox_out(oh.float()).squeeze(-1)
                    )
            hyp_log_probs = segment_log_softmax(hyp_logits, h_b, b)
        else:
            hyp_logits = torch.zeros(0, device=device, dtype=torch.float32)
            hyp_log_probs = torch.zeros(0, device=device, dtype=torch.float32)

        units = batch["units"]
        if units.shape[0] > 0:
            u_b, u_sub, u_u, u_p1, u_p2, u_q1, u_q2 = units.unbind(dim=-1)
            unit_logits = torch.zeros(
                units.shape[0], device=device, dtype=torch.float32
            )
            is_sl = u_sub == UNIT_SLIDE
            if is_sl.any():
                sb = u_b[is_sl]
                su = u_u[is_sl]
                sa = u_p1[is_sl]
                sb2 = u_p2[is_sl]
                sc = u_q1[is_sl]
                sd = u_q2[is_sl]
                duc = dists_t[sb, su, sc].float() * 0.125
                dud = dists_t[sb, su, sd].float() * 0.125
                d_end = torch.minimum(
                    torch.minimum(
                        dists_t[sb, sa, sc].float(), dists_t[sb, sa, sd].float()
                    ),
                    torch.minimum(
                        dists_t[sb, sb2, sc].float(), dists_t[sb, sb2, sd].float()
                    ),
                ) * 0.125
                sl_geom = torch.stack(
                    [
                        torch.minimum(duc, dud),
                        torch.maximum(duc, dud),
                        d_end,
                        (atoms_t[sb, su] == 2).float(),
                    ],
                    dim=-1,
                ).to(dtype)
                sfeat = torch.cat(
                    [
                        n_pol[sb, su],
                        psi[sb, plut[sa, sb2]],
                        psi[sb, plut[sc, sd]],
                        psi[sb, plut[su, sa]] + psi[sb, plut[su, sb2]],
                        psi[sb, plut[su, sc]] + psi[sb, plut[su, sd]],
                        sl_geom,
                    ],
                    dim=-1,
                )
                sh = F.gelu(
                    self.unit_slide_norm(
                        self.unit_slide_in(sfeat) + self.unit_slide_g(g_pol)[sb]
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    unit_logits[is_sl] = _softcap_fp32(
                        self.unit_slide_out(sh.float()).squeeze(-1)
                    )
            is_ie = ~is_sl
            if is_ie.any():
                ib = u_b[is_ie]
                iu = u_u[is_ie]
                isub = u_sub[is_ie]
                is_ins = isub == UNIT_INSERT
                pend = torch.where(is_ins, u_p1[is_ie], u_q1[is_ie])
                ix = torch.where(is_ins, u_q1[is_ie], u_p1[is_ie])
                iy = torch.where(is_ins, u_q2[is_ie], u_p2[is_ie])
                isign = is_ins.to(dtype).unsqueeze(-1)
                pux = psi[ib, plut[iu, ix]]
                puy = psi[ib, plut[iu, iy]]
                ie_geom = torch.stack(
                    [
                        dists_t[ib, iu, pend].float() * 0.125,
                        torch.minimum(
                            dists_t[ib, iu, ix].float(), dists_t[ib, iu, iy].float()
                        )
                        * 0.125,
                        hyd_t[ib, pend].float() * 0.25,
                        (atoms_t[ib, iu] == 2).float(),
                    ],
                    dim=-1,
                ).to(dtype)
                ifeat = torch.cat(
                    [
                        n_pol[ib, iu],
                        n_pol[ib, pend],
                        psi[ib, plut[ix, iy]],
                        psi[ib, plut[iu, pend]],
                        pux + puy,
                        (pux - puy).abs(),
                        isign,
                        ie_geom,
                    ],
                    dim=-1,
                )
                ih = F.gelu(
                    self.unit_ie_norm(
                        self.unit_ie_in(ifeat) + self.unit_ie_g(g_pol)[ib]
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    unit_logits[is_ie] = _softcap_fp32(
                        self.unit_ie_out(ih.float()).squeeze(-1)
                    )
            unit_log_probs = segment_log_softmax(unit_logits, u_b, b)
        else:
            unit_logits = torch.zeros(0, device=device, dtype=torch.float32)
            unit_log_probs = torch.zeros(0, device=device, dtype=torch.float32)

        waveswaps = batch["waveswaps"]
        if waveswaps.shape[0] > 0:
            ws_b = waveswaps[:, 0]
            ws_sub = waveswaps[:, 1]
            ws_logits = torch.zeros(
                waveswaps.shape[0], device=device, dtype=torch.float32
            )
            is_as = ws_sub == WS_ATOM_SWAP
            if is_as.any():
                ab = ws_b[is_as]
                au = waveswaps[is_as, 2]
                av = waveswaps[is_as, 3]
                nu = n_pol[ab, au]
                nv = n_pol[ab, av]
                as_d = dists_t[ab, au, av].float()
                as_geom = torch.stack(
                    [
                        as_d * 0.125,
                        (as_d <= 2.0).float(),
                        (hyd_t[ab, au].float() + hyd_t[ab, av].float()) * 0.25,
                        (bonds_t[ab, au, av] > 0).float(),
                    ],
                    dim=-1,
                ).to(dtype)
                afeat = torch.cat(
                    [nu + nv, (nu - nv).abs(), psi[ab, plut[au, av]], as_geom], dim=-1
                )
                ah = F.gelu(
                    self.ws_swap_norm(
                        self.ws_swap_in(afeat) + self.ws_swap_g(g_pol)[ab]
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    ws_logits[is_as] = _softcap_fp32(
                        self.ws_swap_out(ah.float()).squeeze(-1)
                    )
            is_cs = ws_sub == WS_CONJ_SHIFT
            if is_cs.any():
                cb = ws_b[is_cs]
                ck = waveswaps[is_cs, 2]
                pts = waveswaps[is_cs, 3:12]
                p0 = pts[:, 0]
                pend = pts.gather(1, (2 * ck).unsqueeze(1)).squeeze(1)
                dec_sum = torch.zeros(
                    (cb.shape[0], PAIR_DIM), device=device, dtype=dtype
                )
                inc_sum = torch.zeros(
                    (cb.shape[0], PAIR_DIM), device=device, dtype=dtype
                )
                for j in range(4):
                    vj = (ck > j).to(dtype).unsqueeze(-1)
                    du = pts[:, 2 * j].clamp(min=0)
                    dv = pts[:, 2 * j + 1].clamp(min=0)
                    iu = pts[:, 2 * j + 1].clamp(min=0)
                    iv = pts[:, 2 * j + 2].clamp(min=0)
                    dec_sum = dec_sum + psi[cb, plut[du, dv]] * vj
                    inc_sum = inc_sum + psi[cb, plut[iu, iv]] * vj
                inv_k = (1.0 / ck.float().clamp(min=1.0)).to(dtype).unsqueeze(-1)
                cs_chem = torch.stack(
                    [
                        dists_t[cb, p0, pend].float() * 0.125,
                        hyd_t[cb, p0].float() * 0.25,
                        hyd_t[cb, pend].float() * 0.25,
                        (atoms_t[cb, p0] == 2).float(),
                        (atoms_t[cb, pend] == 2).float(),
                        ((atoms_t[cb, p0] == 1) | (atoms_t[cb, pend] == 1)).float(),
                    ],
                    dim=-1,
                ).to(dtype)
                cfeat = torch.cat(
                    [
                        n_pol[cb, p0],
                        n_pol[cb, pend],
                        psi[cb, plut[p0, pend]],
                        dec_sum * inv_k,
                        inc_sum * inv_k,
                        (ck.float() * 0.25).to(dtype).unsqueeze(-1),
                        cs_chem,
                    ],
                    dim=-1,
                )
                ch = F.gelu(
                    self.ws_conj_norm(
                        self.ws_conj_in(cfeat) + self.ws_conj_g(g_pol)[cb]
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    ws_logits[is_cs] = _softcap_fp32(
                        self.ws_conj_out(ch.float()).squeeze(-1)
                    )
            is_dt = ws_sub == WS_DBL_TRANSFER
            if is_dt.any():
                db = ws_b[is_dt]
                dx = waveswaps[is_dt, 2]
                da = waveswaps[is_dt, 3]
                dc = waveswaps[is_dt, 4]
                dt_chem = torch.stack(
                    [
                        dists_t[db, da, dc].float() * 0.125,
                        hyd_t[db, da].float() * 0.25,
                        hyd_t[db, dc].float() * 0.25,
                        (atoms_t[db, dx] == 2).float(),
                    ],
                    dim=-1,
                ).to(dtype)
                dfeat = torch.cat(
                    [
                        n_pol[db, dx],
                        n_pol[db, da],
                        n_pol[db, dc],
                        psi[db, plut[da, dx]],
                        psi[db, plut[dc, dx]],
                        psi[db, plut[da, dc]],
                        dt_chem,
                    ],
                    dim=-1,
                )
                dh = F.gelu(
                    self.ws_dbl_norm(
                        self.ws_dbl_in(dfeat) + self.ws_dbl_g(g_pol)[db]
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    ws_logits[is_dt] = _softcap_fp32(
                        self.ws_dbl_out(dh.float()).squeeze(-1)
                    )
            ws_log_probs = segment_log_softmax(ws_logits, ws_b, b)
        else:
            ws_logits = torch.zeros(0, device=device, dtype=torch.float32)
            ws_log_probs = torch.zeros(0, device=device, dtype=torch.float32)

        xforms = batch["xforms"]
        if xforms.shape[0] > 0:
            xf_b, xf_sub, xa0, xa1, xa2, xa3 = xforms.unbind(dim=-1)
            xf_logits = torch.zeros(
                xforms.shape[0], device=device, dtype=torch.float32
            )
            df_proj_all = self.xf_df_proj(df_d)
            df_cur = (df_d[:, :9].float() * 4.0).round()
            dihd_cur = (df_d[:, 9].float() * 4.0).round()
            cur_l1 = df_cur.abs().sum(dim=-1) + dihd_cur.abs()
            is_atom = (
                (xf_sub == XF_ADD_LEAF)
                | (xf_sub == XF_DEL_LEAF)
                | (xf_sub == XF_DEL_CONTRACT)
                | (xf_sub == XF_MUTATE)
                | (xf_sub == XF_ADD_MOTIF)
            )
            if is_atom.any():
                ab = xf_b[is_atom]
                asub = xf_sub[is_atom]
                au = xa0[is_atom]
                a1 = xa1[is_atom]
                a2 = xa2[is_atom]
                a3 = xa3[is_atom]
                na = n_pol[ab, au]
                aux_n = torch.zeros_like(na)
                is_al = asub == XF_ADD_LEAF
                is_dl = asub == XF_DEL_LEAF
                if is_dl.any():
                    aux_n[is_dl] = n_pol[ab[is_dl], a1[is_dl]]
                is_dc = asub == XF_DEL_CONTRACT
                if is_dc.any():
                    aux_n[is_dc] = 0.5 * (
                        n_pol[ab[is_dc], a1[is_dc]] + n_pol[ab[is_dc], a2[is_dc]]
                    )
                is_am = asub == XF_ADD_MOTIF
                is_mut = asub == XF_MUTATE
                el_idx = torch.where(
                    is_al | is_mut,
                    a1,
                    torch.where(is_dl, a2, torch.where(is_dc, a3, torch.zeros_like(a1))),
                ).clamp(min=0, max=8)
                em_emb = self.xf_elem_emb(el_idx).to(dtype)
                if is_am.any():
                    em_emb[is_am] = self.xf_motif_emb(
                        a1[is_am].clamp(min=0, max=NUM_MOTIFS - 1)
                    ).to(dtype)
                old_em_emb = torch.zeros_like(em_emb)
                if is_mut.any():
                    old_em_emb[is_mut] = self.xf_elem_emb(
                        a2[is_mut].clamp(min=0, max=8)
                    ).to(dtype)
                mot_fp = torch.zeros(
                    (ab.shape[0], FP_MOTIF_DIM), device=device, dtype=dtype
                )
                if is_am.any():
                    mot_fp[is_am] = fp_motif_g[
                        ab[is_am], a1[is_am].clamp(min=0, max=NUM_MOTIFS - 1)
                    ]
                bo_raw = torch.where(
                    is_al,
                    a2.float(),
                    torch.where(is_dl, a3.float(), torch.zeros_like(a2, dtype=torch.float32)),
                )
                bo_s = (bo_raw / 3.0).to(dtype).unsqueeze(-1)
                d_fh_a = torch.zeros(
                    (ab.shape[0], 9), device=device, dtype=torch.float32
                )
                d_ihd_a = torch.zeros(
                    ab.shape[0], device=device, dtype=torch.float32
                )
                if is_al.any():
                    al_idx = torch.nonzero(is_al, as_tuple=True)[0]
                    d_fh_a[al_idx, a1[al_idx].clamp(min=0, max=8)] = 1.0
                    bo_al = a2[al_idx].float()
                    h_al = hyd_t[ab[al_idx], au[al_idx]].float()
                    de_hyp_al = torch.where(
                        (a2[al_idx] == 2) & (h_al < 2.0),
                        torch.full_like(bo_al, 2.0),
                        torch.zeros_like(bo_al),
                    )
                    d_ihd_a[al_idx] = (bo_al - 1.0) - 0.5 * de_hyp_al
                if is_dl.any():
                    dl_idx = torch.nonzero(is_dl, as_tuple=True)[0]
                    d_fh_a[dl_idx, a2[dl_idx].clamp(min=0, max=8)] = -1.0
                    bo_dl = a3[dl_idx].float()
                    u_dl = a1[dl_idx]
                    bsum_u = bonds_t[ab[dl_idx], u_dl].sum(dim=-1)
                    v_cur_u = bsum_u + hyd_t[ab[dl_idx], u_dl].long()
                    v0_u = self.v0_heavy_t[
                        atoms_t[ab[dl_idx], u_dl].long().clamp(min=0, max=8)
                    ]
                    de_hyp_dl = torch.where(
                        (a3[dl_idx] == 2)
                        & (v_cur_u > v0_u)
                        & (bsum_u - 2 <= v_cur_u - 2),
                        torch.full_like(bo_dl, -2.0),
                        torch.zeros_like(bo_dl),
                    )
                    d_ihd_a[dl_idx] = (1.0 - bo_dl) - 0.5 * de_hyp_dl
                if is_dc.any():
                    dc_idx = torch.nonzero(is_dc, as_tuple=True)[0]
                    d_fh_a[dc_idx, a3[dc_idx].clamp(min=0, max=8)] = -1.0
                if is_mut.any():
                    mut_idx = torch.nonzero(is_mut, as_tuple=True)[0]
                    e_new_m = a1[mut_idx].clamp(min=0, max=8)
                    e_old_m = a2[mut_idx].clamp(min=0, max=8)
                    d_fh_a[mut_idx, e_new_m] = 1.0
                    d_fh_a[mut_idx, e_old_m] = -1.0
                    bsum_m = bonds_t[ab[mut_idx], au[mut_idx]].sum(dim=-1)
                    v_old_m = bsum_m + hyd_t[ab[mut_idx], au[mut_idx]].long()
                    eh_old_m = v_old_m - self.v0_heavy_t[e_old_m.long()]
                    v0_new_m = self.v0_heavy_t[e_new_m.long()]
                    eh_new_m = ((bsum_m - v0_new_m).clamp(min=0) + 1) // 2 * 2
                    d_ihd_a[mut_idx] = -0.5 * (eh_new_m - eh_old_m).float()
                if is_am.any():
                    am_idx = torch.nonzero(is_am, as_tuple=True)[0]
                    mid_am = a1[am_idx].clamp(min=0, max=NUM_MOTIFS - 1)
                    d_fh_a[am_idx] = self.motif_f_heavy_t[mid_am]
                    d_ihd_a[am_idx] = self.motif_ihd_t[mid_am]
                post_a = self._xf_post_feats(
                    df_cur, dihd_cur, cur_l1, ab, d_fh_a, d_ihd_a, dtype
                )
                afeat = torch.cat(
                    [
                        na,
                        aux_n,
                        em_emb,
                        old_em_emb,
                        self.xf_sub_emb(asub).to(dtype),
                        bo_s,
                        mot_fp,
                        df_proj_all[ab],
                    ],
                    dim=-1,
                )
                ah = F.gelu(
                    self.xf_atom_norm(
                        self.xf_atom_in(afeat)
                        + self.xf_atom_g(g_pol)[ab]
                        + self.xf_post_atom(post_a)
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    xf_logits[is_atom] = _softcap_fp32(
                        self.xf_atom_out(ah.float()).squeeze(-1)
                    )
            is_pair = (
                (xf_sub == XF_ADD_INSERT)
                | (xf_sub == XF_BOND_INC)
                | (xf_sub == XF_BOND_DEC)
            )
            if is_pair.any():
                pb = xf_b[is_pair]
                psub = xf_sub[is_pair]
                pu = xa0[is_pair]
                pv = xa1[is_pair]
                pa2 = xa2[is_pair]
                is_ai = psub == XF_ADD_INSERT
                pem = self.xf_elem_emb(pa2.clamp(min=0, max=8)).to(
                    dtype
                ) * is_ai.to(dtype).unsqueeze(-1)
                pnu = n_pol[pb, pu]
                pnv = n_pol[pb, pv]
                pd = dists_t[pb, pu, pv]
                pair_topo = torch.stack(
                    [
                        (pd == 1).float(),
                        (pd == 2).float(),
                        (pd == 3).float(),
                        (pd == 4).float(),
                        (pd == 5).float(),
                        (pd == 6).float(),
                        (pd >= 7).float(),
                        bonds_t[pb, pu, pv].float() / 3.0,
                        (hyd_t[pb, pu].float() + hyd_t[pb, pv].float()) * 0.25,
                        df_d[pb, 9].float(),
                    ],
                    dim=-1,
                ).to(dtype)
                d_fh_p = torch.zeros(
                    (pb.shape[0], 9), device=device, dtype=torch.float32
                )
                if is_ai.any():
                    ai_idx = torch.nonzero(is_ai, as_tuple=True)[0]
                    d_fh_p[ai_idx, pa2[ai_idx].clamp(min=0, max=8)] = 1.0
                d_ihd_p = torch.where(
                    psub == XF_BOND_INC,
                    torch.ones(pb.shape[0], device=device, dtype=torch.float32),
                    torch.where(
                        psub == XF_BOND_DEC,
                        torch.full(
                            (pb.shape[0],), -1.0, device=device, dtype=torch.float32
                        ),
                        torch.zeros(pb.shape[0], device=device, dtype=torch.float32),
                    ),
                )
                post_p = self._xf_post_feats(
                    df_cur, dihd_cur, cur_l1, pb, d_fh_p, d_ihd_p, dtype
                )
                pfeat = torch.cat(
                    [
                        psi[pb, plut[pu, pv]],
                        pnu + pnv,
                        (pnu - pnv).abs(),
                        pem,
                        self.xf_sub_emb(psub).to(dtype),
                        df_proj_all[pb],
                        pair_topo,
                    ],
                    dim=-1,
                )
                ph = F.gelu(
                    self.xf_pair_norm(
                        self.xf_pair_in(pfeat)
                        + self.xf_pair_g(g_pol)[pb]
                        + self.xf_post_pair(post_p)
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    xf_logits[is_pair] = _softcap_fp32(
                        self.xf_pair_out(ph.float()).squeeze(-1)
                    )
            is_dm = xf_sub == XF_DEL_MOTIF
            if is_dm.any():
                mb = xf_b[is_dm]
                mroot = xa0[is_dm]
                manc = xa1[is_dm]
                mmid = xa2[is_dm].clamp(min=0, max=NUM_MOTIFS - 1)
                post_m = self._xf_post_feats(
                    df_cur,
                    dihd_cur,
                    cur_l1,
                    mb,
                    -self.motif_f_heavy_t[mmid],
                    -self.motif_ihd_t[mmid],
                    dtype,
                )
                in_sub = (dists_t[mb, mroot, :] < dists_t[mb, manc, :]) & atom_mask[mb]
                sub_w = in_sub.to(dtype).unsqueeze(-1)
                sub_pool = (n_pol[mb] * sub_w).sum(dim=1) / sub_w.sum(dim=1).clamp(
                    min=1.0
                )
                mfeat = torch.cat(
                    [
                        n_pol[mb, manc],
                        n_pol[mb, mroot],
                        psi[mb, plut[manc, mroot]],
                        self.xf_motif_emb(mmid).to(dtype),
                        fp_motif_g[mb, mmid],
                        df_proj_all[mb],
                    ],
                    dim=-1,
                )
                mh = F.gelu(
                    self.xf_dmot_norm(
                        self.xf_dmot_in(mfeat)
                        + self.xf_dmot_g(g_pol)[mb]
                        + self.xf_post_dmot(post_m)
                        + self.xf_dmot_sub(sub_pool)
                    )
                )
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    xf_logits[is_dm] = _softcap_fp32(
                        self.xf_dmot_out(mh.float()).squeeze(-1)
                    )
            xf_log_probs = segment_log_softmax(xf_logits, xf_b, b)
        else:
            xf_logits = torch.zeros(0, device=device, dtype=torch.float32)
            xf_log_probs = torch.zeros(0, device=device, dtype=torch.float32)

        return PolicyOutput(
            score=ev.score,
            cal_z=ev.cal_z,
            prox=prox,
            value=value,
            value_logit=value_logit,
            exact_logit=exact_logit,
            branch_logits=branch_logits,
            branch_log_probs=branch_log_probs,
            dec_logits=dec_logits,
            dec_log_probs=dec_log_probs,
            sw_logits=sw_logits,
            sw_log_probs=sw_log_probs,
            hyp_logits=hyp_logits,
            hyp_log_probs=hyp_log_probs,
            unit_logits=unit_logits,
            unit_log_probs=unit_log_probs,
            ws_logits=ws_logits,
            ws_log_probs=ws_log_probs,
            xf_logits=xf_logits,
            xf_log_probs=xf_log_probs,
            psi=psi,
            psi_e=psi_e,
            g_pol=g_pol,
        )

    def transfer_inc_logits(
        self,
        out: PolicyOutput,
        batch: dict[str, torch.Tensor],
        q_b: torch.Tensor,
        q_e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = out.psi.device
        dtype = out.psi.dtype
        size = batch["atoms"].shape[1]
        xs, ys, _ = self._pair_gpu_tables(size, device)
        p_cnt = xs.shape[0]
        n_q = int(q_b.numel())
        if n_q == 0:
            empty = torch.zeros((0, p_cnt), device=device, dtype=torch.float32)
            return empty, empty

        inc_mask = batch["transfer_inc_mask"][q_b, q_e]
        has_inc = inc_mask.any(dim=-1)
        safe = inc_mask.clone()
        safe[:, 0] = safe[:, 0] | ~has_inc
        qi, pi = torch.nonzero(safe, as_tuple=True)

        u = batch["edge_u"][q_b, q_e]
        v = batch["edge_v"][q_b, q_e]
        psi_uv = out.psi_e[q_b, q_e]
        psi_src = out.psi
        if not torch.is_autocast_enabled(device.type):
            w_dtype = self.tr_gamma.weight.dtype
            psi_uv = psi_uv.to(w_dtype)
            psi_src = psi_src.to(w_dtype)
            dtype = w_dtype

        gamma_q = self.tr_gamma(psi_uv)
        qb_m = q_b[qi]
        qe_m = q_e[qi]
        u_m = u[qi]
        v_m = v[qi]
        x_m = xs[pi]
        y_m = ys[pi]

        touches = (
            (x_m == u_m) | (y_m == u_m) | (x_m == v_m) | (y_m == v_m)
        ).to(dtype)
        br_e = batch["edge_bridge"][qb_m, qe_m]
        sx = batch["edge_sides"][qb_m, qe_m, x_m]
        sy = batch["edge_sides"][qb_m, qe_m, y_m]
        straddles = (br_e & (sx ^ sy)).to(dtype)

        dists = batch["dists"]
        dxu = dists[qb_m, u_m, x_m].float() * 0.125
        dxv = dists[qb_m, v_m, x_m].float() * 0.125
        dyu = dists[qb_m, u_m, y_m].float() * 0.125
        dyv = dists[qb_m, v_m, y_m].float() * 0.125
        d_min = torch.minimum(torch.minimum(dxu, dxv), torch.minimum(dyu, dyv)).to(
            dtype
        )
        d_max = torch.maximum(torch.maximum(dxu, dxv), torch.maximum(dyu, dyv)).to(
            dtype
        )
        s1 = (dxu + dyv) * 0.5
        s2 = (dxv + dyu) * 0.5
        d_pmin = torch.minimum(s1, s2).to(dtype)
        d_pmax = torch.maximum(s1, s2).to(dtype)

        b_xy = (batch["bonds"][qb_m, x_m, y_m].float() / 3.0).to(dtype)
        hx = batch["hydrogens"][qb_m, x_m].float() * 0.25
        hy = batch["hydrogens"][qb_m, y_m].float() * 0.25
        h_sum = (hx + hy).to(dtype)
        h_diff = (hx - hy).abs().to(dtype)
        e_bo = (batch["edge_ord"][qb_m, qe_m].float() / 3.0).to(dtype)
        e_br = br_e.to(dtype)

        sym_rel = torch.stack(
            [
                touches,
                straddles,
                d_min,
                d_max,
                d_pmin,
                d_pmax,
                b_xy,
                h_sum,
                h_diff,
                e_bo,
                e_br,
            ],
            dim=-1,
        )
        psi_m = psi_src[qb_m, pi]
        gamma_m = gamma_q[qi]
        inc_in = torch.cat([psi_m, psi_m * gamma_m, sym_rel], dim=-1)
        inc_h = self.transfer_inc_in(inc_in)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            raw_m = _softcap_fp32(self.transfer_inc_out(inc_h.float()).squeeze(-1))
            lp_m = segment_log_softmax(raw_m, qi, n_q)

        logits = torch.full((n_q, p_cnt), NEG_INF, device=device, dtype=torch.float32)
        log_probs = torch.full(
            (n_q, p_cnt), NEG_INF, device=device, dtype=torch.float32
        )
        logits[qi, pi] = raw_m
        log_probs[qi, pi] = lp_m
        return logits, log_probs

    def compute_sft_loss(
        self,
        out: PolicyOutput,
        batch: dict[str, torch.Tensor],
        prox_weight: float = 0.5,
        exact_weight: float = 0.5,
        value_weight: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        b = batch["atoms"].shape[0]
        device = out.branch_logits.device
        t_b = batch["target_b"]
        t_br = batch["target_branch"]
        t_i1 = batch["target_idx1"]
        t_i2 = batch["target_idx2"]

        t_logp = out.branch_log_probs[t_b, t_br].clone()

        is_tr = t_br == BRANCH_TRANSFER
        if is_tr.any():
            tr_b = t_b[is_tr]
            tr_e = t_i1[is_tr]
            tr_p = t_i2[is_tr]
            max_e = batch["edge_u"].shape[1]
            keys = tr_b * max_e + tr_e
            uniq_keys, inv = torch.unique(keys, return_inverse=True)
            q_b = uniq_keys // max_e
            q_e = uniq_keys % max_e
            _, inc_lp = self.transfer_inc_logits(out, batch, q_b, q_e)
            t_logp[is_tr] = (
                t_logp[is_tr]
                + out.dec_log_probs[tr_b, tr_e]
                + inc_lp[inv, tr_p]
            )

        is_sw = t_br == BRANCH_SWITCH
        if is_sw.any():
            t_logp[is_sw] = t_logp[is_sw] + out.sw_log_probs[t_i1[is_sw]]

        is_hy = t_br == BRANCH_HYPER
        if is_hy.any():
            t_logp[is_hy] = t_logp[is_hy] + out.hyp_log_probs[t_i1[is_hy]]

        is_u = t_br == BRANCH_UNIT
        if is_u.any():
            t_logp[is_u] = t_logp[is_u] + out.unit_log_probs[t_i1[is_u]]

        is_ws = t_br == BRANCH_WAVESWAP
        if is_ws.any():
            t_logp[is_ws] = t_logp[is_ws] + out.ws_log_probs[t_i1[is_ws]]

        is_xf = t_br == BRANCH_XFORM
        if is_xf.any():
            t_logp[is_xf] = t_logp[is_xf] + out.xf_log_probs[t_i1[is_xf]]

        marg_lp, has_t = segment_logsumexp(t_logp, t_b, b)
        bc_loss = (
            -marg_lp[has_t].mean() if has_t.any() else torch.zeros((), device=device)
        )
        rival_neg = (
            (~has_t)
            & (batch["target_exact"] < 0.5)
            & batch["branch_mask"][:, BRANCH_STOP]
            & batch["branch_mask"][:, 1:].any(dim=-1)
        )
        if rival_neg.any():
            bl = out.branch_logits[rival_neg]
            log_non_stop = torch.logsumexp(bl[:, 1:], dim=-1) - torch.logsumexp(
                bl, dim=-1
            )
            non_stop_loss = -log_non_stop.sum() / float(b)
        else:
            non_stop_loss = torch.zeros((), device=device)
        prox_loss = F.smooth_l1_loss(out.prox, batch["target_prox"], beta=0.1) * 4.0
        ex_mask = batch["delta_f"][:, 10] > 0.5
        if ex_mask.any():
            exact_loss = F.binary_cross_entropy_with_logits(
                out.exact_logit[ex_mask], batch["target_exact"][ex_mask]
            )
        else:
            exact_loss = torch.zeros((), device=device)
        if "target_value" in batch:
            if "value_mask" in batch:
                vm = batch["value_mask"]
                val_loss = (
                    F.binary_cross_entropy_with_logits(
                        out.value_logit[vm], batch["target_value"][vm]
                    )
                    if vm.any()
                    else torch.zeros((), device=device)
                )
            else:
                val_loss = F.binary_cross_entropy_with_logits(
                    out.value_logit, batch["target_value"]
                )
        else:
            val_loss = torch.zeros((), device=device)
        total = (
            bc_loss
            + 2.0 * non_stop_loss
            + prox_weight * prox_loss
            + exact_weight * exact_loss
            + value_weight * val_loss
        )
        return {
            "loss": total,
            "bc_loss": bc_loss.detach(),
            "non_stop_loss": non_stop_loss.detach(),
            "prox_loss": prox_loss.detach(),
            "exact_loss": exact_loss.detach(),
            "val_loss": val_loss.detach(),
            "marg_lp": marg_lp.detach(),
            "has_t": has_t.detach(),
        }

    def compute_listwise_exact_loss(
        self,
        out: PolicyOutput,
        group_ids: torch.Tensor,
        is_pos: torch.Tensor,
        num_groups: int,
        bce_weight: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        device = out.exact_logit.device
        lse, valid_g = segment_logsumexp(out.exact_logit, group_ids, num_groups)
        pos_mask = is_pos > 0.5
        if pos_mask.any() and valid_g.any():
            pos_g = group_ids[pos_mask]
            list_loss = -(out.exact_logit[pos_mask] - lse[pos_g]).mean()
        else:
            list_loss = torch.zeros((), device=device)
        if pos_mask.any():
            n_pos = pos_mask.float().sum().clamp(min=1.0)
            n_neg = (~pos_mask).float().sum().clamp(min=1.0)
            pos_w = (n_neg / n_pos).clamp(min=1.0, max=8.0)
            bce_loss = F.binary_cross_entropy_with_logits(
                out.exact_logit, is_pos, pos_weight=pos_w
            )
        else:
            bce_loss = F.binary_cross_entropy_with_logits(out.exact_logit, is_pos)
        total = list_loss + bce_weight * bce_loss
        return {
            "loss": total,
            "list_loss": list_loss.detach(),
            "bce_loss": bce_loss.detach(),
        }

    @torch.no_grad()
    def topk_actions(
        self,
        out: PolicyOutput,
        batch: dict[str, torch.Tensor],
        k: int = 16,
        top_dec_edges: int | None = None,
        min_sw: int = 0,
        min_hyp: int = 0,
        min_unit: int = 0,
        min_ws: int = 0,
        min_xf: int = 0,
        min_tr: int = 2,
        mask_stop: bool = False,
        cpu_batch: dict[str, np.ndarray] | None = None,
    ) -> list[list[tuple[float, int, int, int]]]:
        b = batch["atoms"].shape[0]
        device = out.branch_logits.device
        if mask_stop:
            br_l = out.branch_logits.clone()
            has_edit = batch["branch_mask"][:, 1:].any(dim=-1)
            br_l[has_edit, BRANCH_STOP] = NEG_INF
            br_lp = F.log_softmax(br_l, dim=-1)
            br_mask_eff = batch["branch_mask"].clone()
            br_mask_eff[has_edit, BRANCH_STOP] = False
        else:
            br_lp = out.branch_log_probs
            br_mask_eff = batch["branch_mask"]

        dec_lp = out.dec_log_probs
        dec_valid = batch["transfer_dec_valid"]
        max_e = dec_lp.shape[1]
        eff_dec_edges = (
            min(36, max(12, max_e // 2)) if top_dec_edges is None else top_dec_edges
        )
        k_e = min(eff_dec_edges, max_e)
        top_e_vals, top_e_idx = dec_lp.topk(k_e, dim=-1)
        is_xf_t = batch["delta_f"][:, 10] < 0.5
        xf_tr_fallback = is_xf_t & (
            (~br_mask_eff[:, BRANCH_XFORM]) | (br_lp[:, BRANCH_TRANSFER] >= -2.5)
        )
        ex_tr_ok = (~is_xf_t) & (
            (br_lp[:, BRANCH_TRANSFER] >= -6.0)
            if min_tr <= 0
            else torch.ones_like(is_xf_t)
        )
        tr_row_ok = br_mask_eff[:, BRANCH_TRANSFER] & (ex_tr_ok | xf_tr_fallback)
        top_e_valid = torch.gather(dec_valid, 1, top_e_idx)
        keep_e = (
            tr_row_ok.unsqueeze(1)
            & top_e_valid
            & (
                (torch.arange(k_e, device=device).unsqueeze(0) == 0)
                | (top_e_vals >= top_e_vals[:, :1] - 6.0)
            )
        )
        q_b_all, q_j_all = torch.nonzero(keep_e, as_tuple=True)
        q_e_all = top_e_idx[q_b_all, q_j_all]
        q_dlp_all = top_e_vals[q_b_all, q_j_all]

        n_q_tot = int(q_b_all.numel())
        p_cnt = int(out.psi.shape[1])
        kp = min(k, p_cnt)
        tr_chunks_cpu: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        if n_q_tot > 0:
            q_chunk = max(128, 1_500_000 // max(1, p_cnt))
            for s0 in range(0, n_q_tot, q_chunk):
                s1 = min(n_q_tot, s0 + q_chunk)
                q_b = q_b_all[s0:s1]
                q_e = q_e_all[s0:s1]
                _, inc_lp = self.transfer_inc_logits(out, batch, q_b, q_e)
                inc_mask = batch["transfer_inc_mask"][q_b, q_e]
                p_vals, p_idx = inc_lp.topk(kp, dim=-1)
                p_valid = torch.gather(inc_mask, 1, p_idx)
                tr_chunks_cpu.append(
                    (
                        q_b.cpu().numpy(),
                        q_e.cpu().numpy(),
                        q_dlp_all[s0:s1].cpu().numpy(),
                        p_vals.cpu().numpy(),
                        p_idx.cpu().numpy(),
                        p_valid.cpu().numpy(),
                    )
                )

        br_lp_np = br_lp.cpu().numpy()
        if cpu_batch is not None:
            br_mask_np = (
                cpu_batch["branch_mask"].copy()
                if mask_stop
                else cpu_batch["branch_mask"]
            )
            if mask_stop:
                has_edit_np = br_mask_np[:, 1:].any(axis=-1)
                br_mask_np[has_edit_np, BRANCH_STOP] = False
            sw_offsets = cpu_batch["sw_offsets"]
            hyp_offsets = cpu_batch["hyp_offsets"]
            unit_offsets = cpu_batch["unit_offsets"]
            ws_offsets = cpu_batch["ws_offsets"]
            xf_offsets = cpu_batch["xf_offsets"]
            is_xf_np = cpu_batch["delta_f"][:, 10] < 0.5
        else:
            br_mask_np = br_mask_eff.cpu().numpy()
            sw_offsets = batch["sw_offsets"].cpu().numpy()
            hyp_offsets = batch["hyp_offsets"].cpu().numpy()
            unit_offsets = batch["unit_offsets"].cpu().numpy()
            ws_offsets = batch["ws_offsets"].cpu().numpy()
            xf_offsets = batch["xf_offsets"].cpu().numpy()
            is_xf_np = is_xf_t.cpu().numpy()

        sw_lp_np = out.sw_log_probs.cpu().numpy()
        hyp_lp_np = out.hyp_log_probs.cpu().numpy()
        unit_lp_np = out.unit_log_probs.cpu().numpy()
        ws_lp_np = out.ws_log_probs.cpu().numpy()
        xf_lp_np = out.xf_log_probs.cpu().numpy()

        tr_cands: list[list[tuple[float, int, int, int]]] = [[] for _ in range(b)]
        for qb_c, qe_c, qdlp_c, pv_c, pi_c, pval_c in tr_chunks_cpu:
            n_r = len(qb_c)
            for r_i in range(n_r):
                bi = int(qb_c[r_i])
                ei = int(qe_c[r_i])
                base = float(br_lp_np[bi, BRANCH_TRANSFER]) + float(qdlp_c[r_i])
                row_v = pv_c[r_i]
                row_i = pi_c[r_i]
                row_ok = pval_c[r_i]
                dst = tr_cands[bi]
                for j in range(kp):
                    if row_ok[j]:
                        dst.append(
                            (base + float(row_v[j]), BRANCH_TRANSFER, ei, int(row_i[j]))
                        )

        def _collect_flat(
            bi: int,
            br_id: int,
            offsets: np.ndarray,
            seg_all: np.ndarray,
            min_q: int,
        ) -> list[tuple[float, int, int, int]]:
            if not br_mask_np[bi, br_id]:
                return []
            s0 = int(offsets[bi])
            s1 = int(offsets[bi + 1])
            n_seg = s1 - s0
            if n_seg <= 0:
                return []
            seg = seg_all[s0:s1]
            ks = min(max(k, min_q), n_seg)
            if ks < n_seg:
                part = np.argpartition(-seg, ks - 1)[:ks]
                order = part[np.argsort(-seg[part], kind="mergesort")]
            else:
                order = np.argsort(-seg, kind="mergesort")
            base_b = float(br_lp_np[bi, br_id])
            return [
                (base_b + float(seg[li]), br_id, int(li), 0) for li in order.tolist()
            ]

        has_quotas = (min_sw + min_hyp + min_unit + min_ws + min_xf + min_tr) > 0
        results: list[list[tuple[float, int, int, int]]] = []
        for i in range(b):
            cands: list[tuple[float, int, int, int]] = []
            if br_mask_np[i, BRANCH_STOP]:
                cands.append((float(br_lp_np[i, BRANCH_STOP]), BRANCH_STOP, 0, 0))
            xf_only = bool(is_xf_np[i])
            xf_c = _collect_flat(
                i,
                BRANCH_XFORM,
                xf_offsets,
                xf_lp_np,
                max(k, min_xf) if xf_only else min_xf,
            )
            ws_c = _collect_flat(i, BRANCH_WAVESWAP, ws_offsets, ws_lp_np, min_ws)
            tr_i = tr_cands[i]
            if len(tr_i) > 1:
                tr_i.sort(key=lambda x: x[0], reverse=True)
            if xf_only:
                cands.extend(xf_c)
                if ws_c:
                    cands.extend(ws_c[:2])
                u_fb = (
                    _collect_flat(i, BRANCH_UNIT, unit_offsets, unit_lp_np, 2)
                    if (len(xf_c) < k or float(br_lp_np[i, BRANCH_UNIT]) >= -2.5)
                    else []
                )
                if tr_i:
                    cands.extend(tr_i[: (k if len(xf_c) == 0 else 2)])
                if u_fb:
                    cands.extend(u_fb[: (k if len(xf_c) == 0 else 1)])
                cands.sort(key=lambda x: x[0], reverse=True)
                picked = cands[:k]
                if has_quotas:
                    present = {(x[1], x[2], x[3]) for x in picked}
                    extras = (
                        xf_c[: max(k, min_xf)]
                        + (ws_c[:1] if min_ws > 0 else [])
                        + tr_i[: (2 if len(xf_c) < k else 1)]
                        + u_fb[:1]
                    )
                    for item in extras:
                        key = (item[1], item[2], item[3])
                        if key not in present:
                            picked.append(item)
                            present.add(key)
                results.append(picked)
                continue
            cands.extend(tr_i)
            sw_c = _collect_flat(i, BRANCH_SWITCH, sw_offsets, sw_lp_np, min_sw)
            hy_c = _collect_flat(i, BRANCH_HYPER, hyp_offsets, hyp_lp_np, min_hyp)
            u_c = _collect_flat(i, BRANCH_UNIT, unit_offsets, unit_lp_np, min_unit)
            cands.extend(sw_c)
            cands.extend(hy_c)
            cands.extend(u_c)
            cands.extend(ws_c)
            cands.extend(xf_c)
            cands.sort(key=lambda x: x[0], reverse=True)
            picked = cands[:k]
            if has_quotas:
                present = {(x[1], x[2], x[3]) for x in picked}
                extras = (
                    tr_i[:min_tr]
                    + sw_c[:min_sw]
                    + hy_c[:min_hyp]
                    + u_c[:min_unit]
                    + ws_c[:min_ws]
                    + xf_c[:min_xf]
                )
                for item in extras:
                    key = (item[1], item[2], item[3])
                    if key not in present:
                        picked.append(item)
                        present.add(key)
            results.append(picked)
        return results

    @torch.no_grad()
    def sample_actions(
        self,
        out: PolicyOutput,
        batch: dict[str, torch.Tensor],
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = batch["atoms"].shape[0]
        device = out.branch_logits.device
        tempered = abs(temperature - 1.0) > 1e-6
        inv_t = 1.0 / max(temperature, 1e-4)
        br_l = out.branch_logits * inv_t if tempered else out.branch_logits
        br_lp = F.log_softmax(br_l, dim=-1) if tempered else out.branch_log_probs
        if greedy:
            br = br_l.argmax(dim=-1)
        else:
            br = torch.distributions.Categorical(logits=br_l).sample()
        i1 = torch.zeros(b, dtype=torch.long, device=device)
        i2 = torch.zeros(b, dtype=torch.long, device=device)
        logp = br_lp[torch.arange(b, device=device), br].clone()

        is_tr = br == BRANCH_TRANSFER
        if is_tr.any():
            tr_b = torch.nonzero(is_tr, as_tuple=True)[0]
            dl = out.dec_logits[tr_b] * inv_t if tempered else out.dec_logits[tr_b]
            dlp = F.log_softmax(dl, dim=-1) if tempered else out.dec_log_probs[tr_b]
            e_pick = (
                dl.argmax(dim=-1)
                if greedy
                else torch.distributions.Categorical(logits=dl).sample()
            )
            inc_l, inc_lp_raw = self.transfer_inc_logits(out, batch, tr_b, e_pick)
            il = inc_l * inv_t if tempered else inc_l
            ilp = F.log_softmax(il, dim=-1) if tempered else inc_lp_raw
            p_pick = (
                il.argmax(dim=-1)
                if greedy
                else torch.distributions.Categorical(logits=il).sample()
            )
            ar_tr = torch.arange(len(tr_b), device=device)
            i1[tr_b] = e_pick
            i2[tr_b] = p_pick
            logp[tr_b] = logp[tr_b] + dlp[ar_tr, e_pick] + ilp[ar_tr, p_pick]

        flat_specs = (
            (BRANCH_SWITCH, batch["sw_offsets"], out.sw_logits, out.sw_log_probs),
            (BRANCH_HYPER, batch["hyp_offsets"], out.hyp_logits, out.hyp_log_probs),
            (BRANCH_UNIT, batch["unit_offsets"], out.unit_logits, out.unit_log_probs),
            (BRANCH_WAVESWAP, batch["ws_offsets"], out.ws_logits, out.ws_log_probs),
            (BRANCH_XFORM, batch["xf_offsets"], out.xf_logits, out.xf_log_probs),
        )
        for br_id, offsets, logits_all, lp_all in flat_specs:
            mask_br = br == br_id
            if not mask_br.any():
                continue
            for bi in torch.nonzero(mask_br, as_tuple=True)[0].tolist():
                s0, s1 = int(offsets[bi]), int(offsets[bi + 1])
                seg = logits_all[s0:s1] * inv_t if tempered else logits_all[s0:s1]
                seg_lp = F.log_softmax(seg, dim=-1) if tempered else lp_all[s0:s1]
                li = (
                    int(seg.argmax())
                    if greedy
                    else int(torch.distributions.Categorical(logits=seg).sample())
                )
                i1[bi] = li
                logp[bi] = logp[bi] + seg_lp[li]

        return br, i1, i2, logp

    def evaluate_actions(
        self,
        out: PolicyOutput,
        batch: dict[str, torch.Tensor],
        br: torch.Tensor,
        i1: torch.Tensor,
        i2: torch.Tensor,
        ref_out: PolicyOutput | None = None,
        ref_model: "CleavageRLModel | None" = None,
        ref_inc_lp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = batch["atoms"].shape[0]
        device = out.branch_logits.device
        ar = torch.arange(b, device=device)
        logp = out.branch_log_probs[ar, br].clone()

        br_probs = out.branch_log_probs.exp()
        br_probs_d = br_probs.detach()
        ent = -(br_probs * out.branch_log_probs.clamp(min=-30.0)).sum(dim=-1)
        dec_p = out.dec_log_probs.exp()
        dec_ent = -(dec_p * out.dec_log_probs.clamp(min=-30.0)).sum(dim=-1)
        ent = ent + br_probs_d[:, BRANCH_TRANSFER] * dec_ent

        flat_specs = (
            (
                BRANCH_SWITCH,
                batch["switches"],
                batch["sw_offsets"],
                out.sw_log_probs,
                None if ref_out is None else ref_out.sw_log_probs,
            ),
            (
                BRANCH_HYPER,
                batch["hypers"],
                batch["hyp_offsets"],
                out.hyp_log_probs,
                None if ref_out is None else ref_out.hyp_log_probs,
            ),
            (
                BRANCH_UNIT,
                batch["units"],
                batch["unit_offsets"],
                out.unit_log_probs,
                None if ref_out is None else ref_out.unit_log_probs,
            ),
            (
                BRANCH_WAVESWAP,
                batch["waveswaps"],
                batch["ws_offsets"],
                out.ws_log_probs,
                None if ref_out is None else ref_out.ws_log_probs,
            ),
            (
                BRANCH_XFORM,
                batch["xforms"],
                batch["xf_offsets"],
                out.xf_log_probs,
                None if ref_out is None else ref_out.xf_log_probs,
            ),
        )

        kl = torch.zeros(b, device=device, dtype=torch.float32)
        if ref_out is not None:
            kl = (
                kl
                + (
                    br_probs
                    * (
                        out.branch_log_probs.clamp(min=-30.0)
                        - ref_out.branch_log_probs.clamp(min=-30.0)
                    )
                )
                .sum(dim=-1)
                .clamp(min=0.0)
            )
            dec_kl = (
                (
                    dec_p
                    * (
                        out.dec_log_probs.clamp(min=-30.0)
                        - ref_out.dec_log_probs.clamp(min=-30.0)
                    )
                )
                .sum(dim=-1)
                .clamp(min=0.0)
            )
            kl = kl + br_probs_d[:, BRANCH_TRANSFER] * dec_kl

        for br_id, tbl, _, cur_lp, ref_lp in flat_specs:
            if tbl.shape[0] > 0:
                seg_ids = tbl[:, 0]
                ent = ent + br_probs_d[:, br_id] * segment_entropy(cur_lp, seg_ids, b)
                if ref_lp is not None:
                    kl = kl + br_probs_d[:, br_id] * segment_kl(
                        cur_lp, ref_lp, seg_ids, b
                    )

        is_tr = br == BRANCH_TRANSFER
        if is_tr.any():
            tr_b = torch.nonzero(is_tr, as_tuple=True)[0]
            tr_e = i1[tr_b]
            tr_p = i2[tr_b]
            _, inc_lp = self.transfer_inc_logits(out, batch, tr_b, tr_e)
            logp[tr_b] = (
                logp[tr_b]
                + out.dec_log_probs[tr_b, tr_e]
                + inc_lp[torch.arange(len(tr_b), device=device), tr_p]
            )
            inc_p = inc_lp.exp()
            inc_ent = -(inc_p * inc_lp.clamp(min=-30.0)).sum(dim=-1)
            ent[tr_b] = ent[tr_b] + inc_ent
            if ref_inc_lp is not None:
                inc_kl = (
                    (
                        inc_p
                        * (inc_lp.clamp(min=-30.0) - ref_inc_lp.clamp(min=-30.0))
                    )
                    .sum(dim=-1)
                    .clamp(min=0.0)
                )
                kl[tr_b] = kl[tr_b] + inc_kl
            elif ref_out is not None and ref_model is not None:
                with torch.no_grad():
                    _, computed_ref_inc = ref_model.transfer_inc_logits(
                        ref_out, batch, tr_b, tr_e
                    )
                inc_kl = (
                    (
                        inc_p
                        * (
                            inc_lp.clamp(min=-30.0)
                            - computed_ref_inc.clamp(min=-30.0)
                        )
                    )
                    .sum(dim=-1)
                    .clamp(min=0.0)
                )
                kl[tr_b] = kl[tr_b] + inc_kl

        for br_id, _, offsets, cur_lp, _ in flat_specs:
            mask_br = br == br_id
            if mask_br.any():
                mb = torch.nonzero(mask_br, as_tuple=True)[0]
                mg = offsets[mb] + i1[mb]
                logp[mb] = logp[mb] + cur_lp[mg]

        return logp, ent, kl
