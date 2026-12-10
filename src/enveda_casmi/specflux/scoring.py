import numpy as np
import torch
import torch.nn.functional as F

from enveda_casmi.specflux.losses import EPS, gaussian_route_2neighbor, soft_js_loss
from enveda_casmi.specflux.model import (
    MISSING_CE_GRID_CID,
    MISSING_CE_GRID_EAD,
    EnergyDepthClassifier,
)

LLR_PRIOR = 0.05


def query_ce_features(
    obs_mz: torch.Tensor,
    obs_prob: torch.Tensor,
    obs_mask: torch.Tensor,
    precursor_mz: torch.Tensor,
    prec_share: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    p = obs_prob.float() * obs_mask.float()
    p_sum = p.sum(dim=-1).clamp(min=EPS)
    weighted_mz = (obs_mz.float() * p).sum(dim=-1) / p_sum
    mz_ratio = (weighted_mz / precursor_mz.clamp(min=50.0)).clamp(0.0, 2.0)
    log_peaks = torch.log1p(obs_mask.float().sum(dim=-1))
    return mz_ratio, log_peaks


def resolve_batch_energies(
    ce_vals: torch.Tensor,
    ce_mask: torch.Tensor,
    instrument_id: torch.Tensor,
    activation_id: torch.Tensor,
    obs_mz: torch.Tensor,
    obs_prob: torch.Tensor,
    obs_mask: torch.Tensor,
    precursor_mz: torch.Tensor,
    prec_share: torch.Tensor,
    energy_clf: EnergyDepthClassifier | None = None,
    has_missing_ce: bool | None = None,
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
    n_grid = len(MISSING_CE_GRID_CID)
    if e_steps < n_grid:
        pad = n_grid - e_steps
        known_vals = F.pad(known_vals, (0, pad), value=0.0)
        known_weights = F.pad(known_weights, (0, pad), value=0.0)
        out_steps = n_grid
    else:
        out_steps = e_steps

    grid_cid = torch.tensor(
        MISSING_CE_GRID_CID, dtype=torch.float32, device=device
    ).view(1, 1, n_grid)
    grid_ead = torch.tensor(
        MISSING_CE_GRID_EAD, dtype=torch.float32, device=device
    ).view(1, 1, n_grid)
    is_ead = (activation_id == 1).view(b, 1, 1)
    grid_vals = torch.where(is_ead, grid_ead, grid_cid).expand(b, s, n_grid)

    if energy_clf is not None:
        mz_ratio, log_peaks = query_ce_features(
            obs_mz,
            obs_prob,
            obs_mask,
            precursor_mz.unsqueeze(-1).expand(b, s),
            prec_share,
        )
        inst_exp = instrument_id.unsqueeze(-1).expand(b, s).reshape(-1)
        act_exp = activation_id.unsqueeze(-1).expand(b, s).reshape(-1)
        probs = energy_clf(
            inst_exp,
            act_exp,
            prec_share.reshape(-1),
            mz_ratio.reshape(-1),
            log_peaks.reshape(-1),
        ).view(b, s, n_grid)
    else:
        probs = torch.full(
            (b, s, n_grid), 1.0 / n_grid, dtype=torch.float32, device=device
        )

    if out_steps > n_grid:
        grid_vals = F.pad(grid_vals, (0, out_steps - n_grid), value=0.0)
        probs = F.pad(probs, (0, out_steps - n_grid), value=0.0)

    resolved_vals = torch.where(spec_has_known.unsqueeze(-1), known_vals, grid_vals)
    resolved_weights = torch.where(spec_has_known.unsqueeze(-1), known_weights, probs)
    return resolved_vals, resolved_weights


def score_spectrum_pair(
    p_lin: torch.Tensor,
    p_sqrt: torch.Tensor,
    p_exist: torch.Tensor,
    pred_mz: torch.Tensor,
    pred_valid: torch.Tensor,
    obs_mz: torch.Tensor,
    obs_prob: torch.Tensor,
    obs_mask: torch.Tensor,
    tau_m: torch.Tensor,
    llr_weight: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx_l, idx_r, w_l, w_r, w_tot = gaussian_route_2neighbor(
        pred_mz, pred_valid, obs_mz, obs_mask
    )
    js_lin, q_hat_lin = soft_js_loss(
        p_lin, pred_valid, obs_prob, obs_mask, idx_l, idx_r, w_l, w_r, w_tot
    )
    obs_sqrt_raw = (torch.sqrt(obs_prob.float() + EPS) - 1e-4).clamp(
        min=0.0
    ) * obs_mask.float()
    obs_sqrt = obs_sqrt_raw / (obs_sqrt_raw.sum(dim=-1, keepdim=True) + EPS)
    js_sqrt, _ = soft_js_loss(
        p_sqrt, pred_valid, obs_sqrt, obs_mask, idx_l, idx_r, w_l, w_r, w_tot
    )

    ent_lin = (1.0 - js_lin).clamp(0.0, 1.0)
    ent_sqrt = (1.0 - js_sqrt).clamp(0.0, 1.0)

    best_w = torch.maximum(w_l, w_r)
    y_hit = best_w >= 0.135
    rel_int = p_lin.float() / p_lin.float().amax(dim=-1, keepdim=True).clamp(min=EPS)
    floor_thresh = torch.maximum(
        torch.full_like(rel_int, 0.03), 2.5 * tau_m.unsqueeze(-1)
    )
    active_llr = pred_valid & (rel_int > floor_thresh)

    pe = p_exist.float().clamp(1e-5, 1.0 - 1e-5)
    llr_hit = torch.log((pe / LLR_PRIOR).clamp(min=1.0)).clamp(0.0, 3.0)
    llr_miss = torch.log(((1.0 - pe) / (1.0 - LLR_PRIOR)).clamp(max=1.0)).clamp(
        -3.0, 0.0
    )
    llr_bin = torch.where(y_hit, llr_hit, llr_miss)
    llr_mean = (llr_bin * active_llr.float()).sum(dim=-1) / active_llr.float().sum(
        dim=-1
    ).clamp(min=1.0)

    return ent_sqrt + ent_lin + llr_weight * llr_mean, q_hat_lin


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
    tau_m: torch.Tensor,
    prec_surv: torch.Tensor,
    ce_vals: torch.Tensor,
    ce_mask: torch.Tensor,
    spec_mask: torch.Tensor,
    precursor_mz: torch.Tensor | None = None,
    has_multi_ce: bool | None = None,
) -> torch.Tensor:
    p_lin = preds["p_lin"]
    p_sqrt = preds["p_sqrt"]
    p_exist = preds["p_exist"]
    p_0 = preds["p_0"]

    b, s, p_pred = p_lin.shape
    _, _, p_obs = obs_mz.shape
    n_spec = b * s

    pair_scores, q_hat_flat = score_spectrum_pair(
        p_lin.reshape(n_spec, p_pred),
        p_sqrt.reshape(n_spec, p_pred),
        p_exist.reshape(n_spec, p_pred),
        bin_mz.unsqueeze(1).expand(b, s, p_pred).reshape(n_spec, p_pred),
        bin_valid.unsqueeze(1).expand(b, s, p_pred).reshape(n_spec, p_pred),
        obs_mz.reshape(n_spec, p_obs),
        obs_prob.reshape(n_spec, p_obs),
        obs_mask.reshape(n_spec, p_obs),
        tau_m.reshape(n_spec),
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


def fit_energy_depth_classifier(
    store,
    max_samples: int = 40_000,
    epochs: int = 15,
    seed: int = 42,
) -> EnergyDepthClassifier:
    from enveda_casmi.specflux.data import _filter_peaks_arr

    rng = np.random.default_rng(seed)
    grid_cid = np.array(MISSING_CE_GRID_CID, dtype=np.float64)
    grid_ead = np.array(MISSING_CE_GRID_EAD, dtype=np.float64)

    feats_inst = []
    feats_act = []
    feats_ps = []
    feats_mzr = []
    feats_lp = []
    targets = []

    indices = np.arange(len(store.bundles))
    rng.shuffle(indices)
    for idx in indices:
        b = store.bundles[int(idx)]
        act_id = int(b["activation_id"])
        grid = grid_ead if act_id == 1 else grid_cid
        for sp in b["spectra"]:
            ce = float(np.mean([c for c in sp["ce_steps"] if c >= 0] or [-1.0]))
            if ce < 0:
                continue
            raw_m, raw_i = store.get_spectrum_peaks(
                sp["source"], sp["row"], sp.get("peak_shift", 0.0)
            )
            fm, fp, ps, _ = _filter_peaks_arr(raw_m, raw_i, sp["precursor_mz"])
            if len(fm) == 0:
                continue
            wmz = float(
                (fm.astype(np.float64) * fp.astype(np.float64)).sum()
                / max(float(fp.sum()), 1e-8)
            )
            mzr = float(np.clip(wmz / max(sp["precursor_mz"], 50.0), 0.0, 2.0))
            lp = float(np.log1p(len(fm)))
            tgt = int(np.abs(grid - ce).argmin())
            feats_inst.append(b["instrument_id"])
            feats_act.append(act_id)
            feats_ps.append(ps)
            feats_mzr.append(mzr)
            feats_lp.append(lp)
            targets.append(tgt)
            if len(targets) >= max_samples:
                break
        if len(targets) >= max_samples:
            break

    clf = EnergyDepthClassifier()
    if not targets:
        return clf

    inst_t = torch.tensor(feats_inst, dtype=torch.long)
    act_t = torch.tensor(feats_act, dtype=torch.long)
    ps_t = torch.tensor(feats_ps, dtype=torch.float32)
    mzr_t = torch.tensor(feats_mzr, dtype=torch.float32)
    lp_t = torch.tensor(feats_lp, dtype=torch.float32)
    y_t = torch.tensor(targets, dtype=torch.long)

    opt = torch.optim.AdamW(clf.parameters(), lr=5e-3, weight_decay=1e-4)
    clf.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y_t))
        for s in range(0, len(y_t), 1024):
            sl = perm[s : s + 1024]
            probs = clf(inst_t[sl], act_t[sl], ps_t[sl], mzr_t[sl], lp_t[sl])
            loss = F.nll_loss(torch.log(probs.clamp(min=1e-7)), y_t[sl])
            opt.zero_grad()
            loss.backward()
            opt.step()
    clf.eval()
    return clf
