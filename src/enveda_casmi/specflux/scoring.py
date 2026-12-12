import numpy as np
import torch
import torch.nn.functional as F

from enveda_casmi.specflux.losses import (
    SQRT_EPS,
    SQRT_SHIFT,
    gaussian_route_2neighbor,
    soft_js_loss,
)
from enveda_casmi.specflux.model import (
    MISSING_CE_GRID_CID,
    MISSING_CE_GRID_EAD,
)


def resolve_batch_energies(
    ce_vals: torch.Tensor,
    ce_mask: torch.Tensor,
    activation_id: torch.Tensor,
    has_missing_ce: bool | None = None,
    use_missing_token: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, s, e_steps = ce_vals.shape
    device = ce_vals.device
    has_known = ce_mask & (ce_vals >= 0.0)
    known_cnt = has_known.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    known_weights = torch.where(
        has_known, 1.0 / known_cnt, torch.zeros_like(ce_vals, dtype=torch.float32)
    )
    known_vals = torch.where(
        has_known, ce_vals.float(), torch.zeros_like(ce_vals, dtype=torch.float32)
    )
    if has_missing_ce is False:
        return known_vals, known_weights

    spec_has_known = has_known.any(dim=-1)
    if use_missing_token:
        miss_vals = torch.zeros_like(known_vals)
        miss_vals[..., 0] = -1.0
        miss_weights = torch.zeros_like(known_weights)
        miss_weights[..., 0] = 1.0
        resolved_vals = torch.where(spec_has_known.unsqueeze(-1), known_vals, miss_vals)
        resolved_weights = torch.where(
            spec_has_known.unsqueeze(-1), known_weights, miss_weights
        )
        return resolved_vals, resolved_weights

    n_cid = len(MISSING_CE_GRID_CID)
    n_ead = len(MISSING_CE_GRID_EAD)
    out_steps = max(e_steps, n_cid, n_ead)
    if e_steps < out_steps:
        pad = out_steps - e_steps
        known_vals = F.pad(known_vals, (0, pad), value=0.0)
        known_weights = F.pad(known_weights, (0, pad), value=0.0)

    cid_vals = F.pad(
        torch.tensor(MISSING_CE_GRID_CID, dtype=torch.float32, device=device),
        (0, out_steps - n_cid),
        value=0.0,
    ).view(1, 1, out_steps)
    ead_vals = F.pad(
        torch.tensor(MISSING_CE_GRID_EAD, dtype=torch.float32, device=device),
        (0, out_steps - n_ead),
        value=0.0,
    ).view(1, 1, out_steps)
    cid_w = F.pad(
        torch.full((n_cid,), 1.0 / n_cid, dtype=torch.float32, device=device),
        (0, out_steps - n_cid),
        value=0.0,
    ).view(1, 1, out_steps)
    ead_w = F.pad(
        torch.full((n_ead,), 1.0 / n_ead, dtype=torch.float32, device=device),
        (0, out_steps - n_ead),
        value=0.0,
    ).view(1, 1, out_steps)

    is_ead = (activation_id == 1).view(b, 1, 1)
    grid_vals = torch.where(is_ead, ead_vals, cid_vals).expand(b, s, out_steps)
    probs = torch.where(is_ead, ead_w, cid_w).expand(b, s, out_steps)

    resolved_vals = torch.where(spec_has_known.unsqueeze(-1), known_vals, grid_vals)
    resolved_weights = torch.where(spec_has_known.unsqueeze(-1), known_weights, probs)
    return resolved_vals, resolved_weights


def score_spectrum_pair(
    p_lin: torch.Tensor,
    p_sqrt: torch.Tensor,
    pred_mz: torch.Tensor,
    pred_valid: torch.Tensor,
    obs_mz: torch.Tensor,
    obs_prob: torch.Tensor,
    obs_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx_l, idx_r, w_l, w_r, w_tot = gaussian_route_2neighbor(
        pred_mz, pred_valid, obs_mz, obs_mask
    )
    js_lin, q_hat_lin = soft_js_loss(
        p_lin, pred_valid, obs_prob, obs_mask, idx_l, idx_r, w_l, w_r, w_tot
    )
    obs_sqrt_raw = (torch.sqrt(obs_prob.float() + SQRT_EPS) - SQRT_SHIFT).clamp(
        min=0.0
    ) * obs_mask.float()
    obs_sqrt = obs_sqrt_raw / (obs_sqrt_raw.sum(dim=-1, keepdim=True) + SQRT_EPS)
    js_sqrt, _ = soft_js_loss(
        p_sqrt, pred_valid, obs_sqrt, obs_mask, idx_l, idx_r, w_l, w_r, w_tot
    )

    ent_lin = (1.0 - js_lin).clamp(0.0, 1.0)
    ent_sqrt = (1.0 - js_sqrt).clamp(0.0, 1.0)
    return ent_sqrt + 0.5 * ent_lin, q_hat_lin


def flux_corr_de(
    p_0: torch.Tensor,
    obs_prec_share: torch.Tensor,
    q_hat_lin: torch.Tensor,
    obs_mz: torch.Tensor,
    obs_prob: torch.Tensor,
    obs_mask: torch.Tensor,
    precursor_mz: torch.Tensor,
    ce_vals: torch.Tensor,
    ce_mask: torch.Tensor,
    spec_mask: torch.Tensor,
    has_multi_ce: bool | None = None,
) -> torch.Tensor:
    b, s = p_0.shape
    if s < 2 or has_multi_ce is False:
        return torch.zeros(b, dtype=torch.float32, device=p_0.device)

    has_ce = (ce_mask & (ce_vals >= 0.0)).any(dim=-1)
    ce_clean = torch.where(ce_mask & (ce_vals >= 0.0), ce_vals, 0.0)
    ce_cnt = (ce_mask & (ce_vals >= 0.0)).float().sum(dim=-1).clamp(min=1.0)
    mean_ce = ce_clean.sum(dim=-1) / ce_cnt

    pair_valid = (
        spec_mask[:, 1:]
        & spec_mask[:, :-1]
        & has_ce[:, 1:]
        & has_ce[:, :-1]
        & (mean_ce[:, 1:] > mean_ce[:, :-1] + 1.0)
    )
    if has_multi_ce is None and not pair_valid.any():
        return torch.zeros(b, dtype=torch.float32, device=p_0.device)

    dp_pred = p_0[:, 1:].float() - p_0[:, :-1].float()
    dp_obs = obs_prec_share[:, 1:].float() - obs_prec_share[:, :-1].float()
    prec_agree = torch.where(
        pair_valid,
        1.0 - (dp_pred - dp_obs).abs().clamp(max=1.0),
        torch.zeros_like(dp_pred),
    )
    prec_corr = prec_agree.sum(dim=-1) / pair_valid.float().sum(dim=-1).clamp(min=1.0)

    frag_mask = obs_mask & ((obs_mz.float() - precursor_mz.view(b, 1, 1)).abs() > 0.015)
    q_frag = (q_hat_lin.float() * frag_mask.float()).sum(dim=-1)
    y_frag = (obs_prob.float() * frag_mask.float()).sum(dim=-1)
    dq_pred = q_frag[:, 1:] - q_frag[:, :-1]
    dq_obs = y_frag[:, 1:] - y_frag[:, :-1]
    match_gate = (0.5 * (q_frag[:, 1:] + q_frag[:, :-1])).clamp(0.0, 1.0)
    frag_agree = torch.where(
        pair_valid,
        match_gate * (1.0 - (dq_pred - dq_obs).abs().clamp(max=1.0)),
        torch.zeros_like(dq_pred),
    )
    frag_corr = frag_agree.sum(dim=-1) / pair_valid.float().sum(dim=-1).clamp(min=1.0)

    has_multi = pair_valid.any(dim=-1).float()
    return 0.5 * (prec_corr + frag_corr) * has_multi


def score_candidate_bundle(
    preds: dict[str, torch.Tensor],
    bin_mz: torch.Tensor,
    bin_valid: torch.Tensor,
    obs_mz: torch.Tensor,
    obs_prob: torch.Tensor,
    obs_mask: torch.Tensor,
    prec_surv: torch.Tensor,
    ce_vals: torch.Tensor,
    ce_mask: torch.Tensor,
    spec_mask: torch.Tensor,
    precursor_mz: torch.Tensor | None = None,
    has_multi_ce: bool | None = None,
) -> torch.Tensor:
    p_lin = preds["p_lin"]
    p_sqrt = preds["p_sqrt"]
    p_0 = preds["p_0"]

    b, s, p_pred = p_lin.shape
    _, _, p_obs = obs_mz.shape
    n_spec = b * s

    pair_scores, q_hat_flat = score_spectrum_pair(
        p_lin.reshape(n_spec, p_pred),
        p_sqrt.reshape(n_spec, p_pred),
        bin_mz.unsqueeze(1).expand(b, s, p_pred).reshape(n_spec, p_pred),
        bin_valid.unsqueeze(1).expand(b, s, p_pred).reshape(n_spec, p_pred),
        obs_mz.reshape(n_spec, p_obs),
        obs_prob.reshape(n_spec, p_obs),
        obs_mask.reshape(n_spec, p_obs),
    )
    pair_scores = pair_scores.view(b, s) * spec_mask.float()
    spec_mean = pair_scores.sum(dim=-1) / spec_mask.float().sum(dim=-1).clamp(min=1.0)
    q_hat = q_hat_flat.view(b, s, p_obs)
    pmz = (
        precursor_mz.float()
        if precursor_mz is not None
        else obs_mz.amax(dim=(-1, -2)).float()
    )
    f_corr = flux_corr_de(
        p_0,
        prec_surv,
        q_hat,
        obs_mz,
        obs_prob,
        obs_mask,
        pmz,
        ce_vals,
        ce_mask,
        spec_mask,
        has_multi_ce=has_multi_ce,
    )
    return spec_mean + 0.25 * f_corr


def standardize_query_scores(
    scores: np.ndarray, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if valid_mask is None:
        mean = float(arr.mean())
        std = float(arr.std())
        return (arr - mean) / max(std, 1e-6)
    mask = np.asarray(valid_mask, dtype=bool)
    if not mask.any():
        return np.full_like(arr, -10.0)
    vals = arr[mask]
    mean = float(vals.mean())
    std = float(vals.std())
    z_vals = (vals - mean) / max(std, 1e-6)
    out = np.empty_like(arr)
    out[mask] = z_vals
    out[~mask] = float(z_vals.min()) - 1.0
    return out
