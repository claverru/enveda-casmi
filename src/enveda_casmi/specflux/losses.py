import math

import torch
import torch.nn.functional as F

EPS = 1e-8
SQRT_EPS = 1e-12
SQRT_SHIFT = 1e-6
LN2 = math.log(2.0)


def gaussian_route_2neighbor(
    pred_mz: torch.Tensor,
    pred_valid: torch.Tensor,
    obs_mz: torch.Tensor,
    obs_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, p_obs = obs_mz.shape
    obs_safe = torch.where(
        obs_valid, obs_mz.float(), torch.full_like(obs_mz, 1e9, dtype=torch.float32)
    ).contiguous()
    pmz = pred_mz.float().contiguous()

    n_valid = obs_valid.sum(dim=-1, keepdim=True)
    max_valid_idx = (n_valid - 1).clamp(min=0)
    idx_r = torch.minimum(
        torch.searchsorted(obs_safe, pmz).clamp(0, max(p_obs - 1, 0)),
        max_valid_idx,
    )
    idx_l = (idx_r - 1).clamp(min=0)

    mz_l = obs_safe.gather(-1, idx_l)
    mz_r = obs_safe.gather(-1, idx_r)
    v_l = obs_valid.gather(-1, idx_l) & pred_valid
    v_r = obs_valid.gather(-1, idx_r) & pred_valid & (idx_r != idx_l)

    sigma = torch.maximum(15e-6 * pmz, torch.full_like(pmz, 0.010))
    w_l = torch.exp(-0.5 * ((pmz - mz_l) / sigma).square()) * v_l.float()
    w_r = torch.exp(-0.5 * ((pmz - mz_r) / sigma).square()) * v_r.float()

    w_sum = w_l + w_r
    scale = torch.where(w_sum > 1.0, 1.0 / w_sum.clamp(min=EPS), torch.ones_like(w_sum))
    w_l = w_l * scale
    w_r = w_r * scale
    return idx_l, idx_r, w_l, w_r, (w_l + w_r).clamp(max=1.0)


def soft_js_loss(
    p_pred: torch.Tensor,
    pred_valid: torch.Tensor,
    obs_prob: torch.Tensor,
    obs_valid: torch.Tensor,
    idx_l: torch.Tensor,
    idx_r: torch.Tensor,
    w_l: torch.Tensor,
    w_r: torch.Tensor,
    w_tot: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    p = p_pred.float() * pred_valid.float()
    y = obs_prob.float() * obs_valid.float()

    q_hat = torch.zeros_like(y)
    q_hat.scatter_add_(-1, idx_l, w_l * p)
    q_hat.scatter_add_(-1, idx_r, w_r * p)

    m = 0.5 * (q_hat + y)
    term_q = torch.where(q_hat > EPS, q_hat * torch.log((q_hat + EPS) / (m + EPS)), 0.0)
    term_y = torch.where(y > EPS, y * torch.log((y + EPS) / (m + EPS)), 0.0)
    matched_js = 0.5 * ((term_q + term_y) * obs_valid.float()).sum(dim=-1) / LN2
    unmatched_js = 0.5 * ((1.0 - w_tot) * p * pred_valid.float()).sum(dim=-1)
    return (matched_js + unmatched_js).clamp(min=0.0), q_hat


def ramp_loss(
    p_0: torch.Tensor,
    obs_prec_share: torch.Tensor,
    ce_vals: torch.Tensor,
    ce_mask: torch.Tensor,
    spec_mask: torch.Tensor,
) -> torch.Tensor:
    abs_err = (
        F.smooth_l1_loss(
            p_0.float(), obs_prec_share.float(), beta=0.05, reduction="none"
        )
        * spec_mask.float()
    )
    loss_abs = abs_err.sum(dim=-1) / spec_mask.float().sum(dim=-1).clamp(min=1.0)

    if p_0.shape[1] < 2:
        return loss_abs

    ce_clean = torch.where(ce_mask & (ce_vals >= 0), ce_vals, 0.0)
    ce_cnt = (ce_mask & (ce_vals >= 0)).float().sum(dim=-1).clamp(min=1.0)
    mean_ce = ce_clean.sum(dim=-1) / ce_cnt
    has_ce = (ce_mask & (ce_vals >= 0)).any(dim=-1)
    pair_valid = (
        spec_mask[:, 1:]
        & spec_mask[:, :-1]
        & has_ce[:, 1:]
        & has_ce[:, :-1]
        & (mean_ce[:, 1:] > mean_ce[:, :-1] + 1.0)
    )
    dp_pred = p_0[:, 1:].float() - p_0[:, :-1].float()
    dp_obs = obs_prec_share[:, 1:].float() - obs_prec_share[:, :-1].float()
    delta_err = (
        F.smooth_l1_loss(dp_pred, dp_obs, beta=0.05, reduction="none")
        * pair_valid.float()
    )
    loss_delta = delta_err.sum(dim=-1) / pair_valid.float().sum(dim=-1).clamp(min=1.0)
    return loss_abs + loss_delta


def stage1_loss(
    preds: dict[str, torch.Tensor],
    batch: dict,
    c_mass_weight: float = 0.02,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    p_lin = preds["p_lin"]
    p_sqrt = preds["p_sqrt"]
    p_0 = preds["p_0"]

    b, s, p_pred = p_lin.shape
    _, _, p_obs = batch["obs_mz"].shape
    spec_mask = batch["spec_mask"]
    n_spec = b * s

    pred_mz = batch["bin_mz"].unsqueeze(1).expand(b, s, p_pred).reshape(n_spec, p_pred)
    pred_valid = (
        batch["bin_valid"].unsqueeze(1).expand(b, s, p_pred).reshape(n_spec, p_pred)
    )
    obs_mz = batch["obs_mz"].reshape(n_spec, p_obs)
    obs_prob = batch["obs_prob"].reshape(n_spec, p_obs)
    obs_valid = batch["obs_mask"].reshape(n_spec, p_obs)

    idx_l, idx_r, w_l, w_r, w_tot = gaussian_route_2neighbor(
        pred_mz, pred_valid, obs_mz, obs_valid
    )

    l_js_lin, _ = soft_js_loss(
        p_lin.reshape(n_spec, p_pred),
        pred_valid,
        obs_prob,
        obs_valid,
        idx_l,
        idx_r,
        w_l,
        w_r,
        w_tot,
    )
    obs_sqrt_raw = (torch.sqrt(obs_prob + SQRT_EPS) - SQRT_SHIFT).clamp(
        min=0.0
    ) * obs_valid.float()
    obs_sqrt = obs_sqrt_raw / (obs_sqrt_raw.sum(dim=-1, keepdim=True) + SQRT_EPS)
    l_js_sqrt, q_hat_sqrt = soft_js_loss(
        p_sqrt.reshape(n_spec, p_pred),
        pred_valid,
        obs_sqrt,
        obs_valid,
        idx_l,
        idx_r,
        w_l,
        w_r,
        w_tot,
    )

    p_sqrt_flat = p_sqrt.reshape(n_spec, p_pred)
    matched_l1 = (
        F.smooth_l1_loss(q_hat_sqrt, obs_sqrt, beta=0.05, reduction="none")
        * obs_valid.float()
    ).sum(dim=-1)
    unmatched_l1 = (
        F.smooth_l1_loss(
            (1.0 - w_tot) * p_sqrt_flat,
            torch.zeros_like(p_sqrt_flat),
            beta=0.05,
            reduction="none",
        )
        * pred_valid.float()
    ).sum(dim=-1)
    l_smooth_l1 = matched_l1 + unmatched_l1

    spec_w = spec_mask.reshape(n_spec).float()
    denom = spec_w.sum().clamp(min=1.0)
    m_js_sqrt = (l_js_sqrt * spec_w).sum() / denom
    m_js_lin = (l_js_lin * spec_w).sum() / denom
    m_smooth = (l_smooth_l1 * spec_w).sum() / denom

    m_ramp = ramp_loss(
        p_0,
        batch["prec_surv"],
        batch["ce_vals"],
        batch["ce_mask"],
        spec_mask,
    ).mean()

    spec_w_2d = spec_mask.float()
    m_c_sqrt = (preds["c_sqrt_mass"].float() * spec_w_2d).sum() / denom

    with torch.no_grad():
        m_c_lin = (preds["c_lin_mass"].float() * spec_w_2d).sum() / denom
        top_k = min(100, p_pred)
        top100_mass = torch.topk(p_sqrt.float(), k=top_k, dim=-1).values.sum(dim=-1)
        m_top100 = (top100_mass * spec_w_2d).sum() / denom
        pl = p_lin.float()
        pl_safe = pl.clamp(min=1e-12)
        entropy = -(
            pl * torch.log(pl_safe) * batch["bin_valid"].unsqueeze(1).float()
        ).sum(dim=-1)
        m_eff_peaks = (torch.exp(entropy) * spec_w_2d).sum() / denom

    total = (
        m_js_sqrt
        + 0.5 * m_js_lin
        + 0.5 * m_smooth
        + 0.2 * m_ramp
        + c_mass_weight * m_c_sqrt
    )
    metrics = {
        "loss": total.detach(),
        "js_sqrt": m_js_sqrt.detach(),
        "js_lin": m_js_lin.detach(),
        "smooth_l1": m_smooth.detach(),
        "ramp": m_ramp.detach(),
        "c_sqrt_mass": m_c_sqrt.detach(),
        "c_lin_mass": m_c_lin.detach(),
        "p_sqrt_top100_mass": m_top100.detach(),
        "eff_peaks": m_eff_peaks.detach(),
    }
    return total, metrics


def stage2_loss(
    scores: torch.Tensor,
    cand_valid: torch.Tensor,
    tau_learn: torch.Tensor,
    truth_stage1_loss: torch.Tensor,
    smoothing: float = 0.02,
    stage1_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    logits = (scores.float() / tau_learn).masked_fill(~cand_valid, -1e4)
    logp = torch.log_softmax(logits, dim=-1)
    n_valid = cand_valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    target = cand_valid.float() * (smoothing / n_valid)
    target[:, 0] += 1.0 - smoothing
    list_ce = -(target * logp * cand_valid.float()).sum(dim=-1).mean()
    total = list_ce + stage1_weight * truth_stage1_loss
    return total, {
        "loss": total.detach(),
        "list_ce": list_ce.detach(),
        "stage1": truth_stage1_loss.detach(),
        "tau": tau_learn.detach(),
    }
