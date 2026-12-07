import math

import torch

from enveda_casmi.crossencoder.store import WIDE_EACH, WIDE_ENERGIES
from enveda_casmi.inference.forward_rerank import DECIMALS, STRONG, TOLERANCE

WIDE_POWER = 0.5
INF_MZ = 1e12


def _merged_gpu(
    mzs: torch.Tensor, heights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = heights > 0
    keys_in = torch.where(
        valid, torch.round(mzs, decimals=DECIMALS), torch.full_like(mzs, math.inf)
    )
    keys_sorted, order = torch.sort(keys_in, dim=1, stable=True)
    h_sorted = torch.gather(torch.where(valid, heights, 0.0), 1, order)
    v_sorted = torch.isfinite(keys_sorted)
    fresh = torch.ones_like(v_sorted)
    fresh[:, 1:] = keys_sorted[:, 1:] != keys_sorted[:, :-1]
    slot = torch.cumsum(fresh.to(torch.int64), dim=1) - 1
    u_h = torch.zeros_like(h_sorted).scatter_add_(1, slot, h_sorted)
    u_mz = torch.full_like(keys_sorted, math.inf).scatter_(
        1, slot, torch.where(v_sorted, keys_sorted, math.inf)
    )
    u_valid = torch.isfinite(u_mz)
    return torch.where(u_valid, u_mz, -INF_MZ), torch.where(u_valid, u_h, 0.0), u_valid


def _weighted_gpu(vals: torch.Tensor) -> torch.Tensor:
    total = vals.sum(dim=1, keepdim=True)
    share = torch.where(total > 0, vals / total.clamp(min=1e-30), vals)
    pos = share > 0
    log_s = torch.where(pos, torch.log(share.clamp(min=1e-300)), 0.0)
    entropy = -(share * log_s).sum(dim=1, keepdim=True)
    power = torch.where(entropy < 3.0, 0.25 + 0.25 * entropy, 1.0)
    adj = torch.where(pos, share.clamp(min=1e-300) ** power, 0.0)
    adj_sum = adj.sum(dim=1, keepdim=True)
    scaled = torch.where(
        total > 0,
        torch.where(adj_sum > 0, adj / adj_sum.clamp(min=1e-300), adj),
        vals,
    )
    return torch.where(entropy < 3.0, scaled, share)


def _match_stats_gpu(
    q_mz: torch.Tensor,
    q_h: torch.Tensor,
    q_valid: torch.Tensor,
    q_len: torch.Tensor,
    left: torch.Tensor,
    p_mz: torch.Tensor,
    p_h: torch.Tensor,
    p_valid: torch.Tensor,
    need_full: bool,
) -> torch.Tensor:
    has_both = (q_len > 0) & p_valid.any(dim=1)
    q_size = q_mz.shape[1]
    dist = torch.abs(p_mz.unsqueeze(2) - q_mz.unsqueeze(1))
    min_dist, near = dist.min(dim=2)
    hit = (min_dist <= TOLERANCE) & p_valid
    matched = torch.zeros_like(q_h).scatter_add_(1, near, torch.where(hit, p_h, 0.0))
    rest = torch.where(~hit & p_valid, p_h, 0.0)
    right_full = _weighted_gpu(torch.cat([matched, rest], dim=1))
    right = right_full[:, :q_size]
    both = (left > 0) & (right > 0)
    total = left + right
    t_log = torch.where(both, total * torch.log2(total.clamp(min=1e-300)), 0.0)
    l_log = torch.where(both, left * torch.log2(left.clamp(min=1e-300)), 0.0)
    r_log = torch.where(both, right * torch.log2(right.clamp(min=1e-300)), 0.0)
    entropy = torch.where(has_both, (t_log - l_log - r_log).sum(dim=1) * 0.5, 0.0)
    if not need_full:
        return entropy.unsqueeze(1)
    norm = torch.sqrt(
        (q_h**2).sum(dim=1) * ((matched**2).sum(dim=1) + (rest**2).sum(dim=1))
    )
    cosine = torch.where(
        has_both & (norm > 0), (q_h * matched).sum(dim=1) / norm.clamp(min=1e-300), 0.0
    )
    p_sum = p_h.sum(dim=1).clamp(min=1e-12)
    predicted_matched = torch.where(
        has_both, torch.where(hit, p_h, 0.0).sum(dim=1) / p_sum, 0.0
    )
    min_dist_q = dist.min(dim=1).values
    explained = (min_dist_q <= TOLERANCE) & q_valid
    q_sum = q_h.sum(dim=1).clamp(min=1e-12)
    measured_explained = torch.where(
        has_both, torch.where(explained, q_h, 0.0).sum(dim=1) / q_sum, 0.0
    )
    k_strong = min(STRONG, p_h.shape[1])
    top_order = torch.argsort(
        -torch.where(p_valid, p_h, -1.0), dim=1, stable=True
    )[:, :k_strong]
    top_valid = torch.gather(p_valid, 1, top_order)
    top_hit = torch.gather(hit, 1, top_order) & top_valid
    strong_absent = torch.where(
        has_both,
        ((~top_hit) & top_valid).sum(dim=1).double()
        / top_valid.sum(dim=1).clamp(min=1).double(),
        1.0,
    )
    return torch.stack(
        [entropy, cosine, predicted_matched, measured_explained, strong_absent], dim=1
    )


@torch.inference_mode()
def condition_features_gpu(
    q_mzs: torch.Tensor,
    q_heights: torch.Tensor,
    q_lens: torch.Tensor,
    pred_mzs: torch.Tensor,
    pred_heights: torch.Tensor,
) -> torch.Tensor:
    bsz = pred_mzs.shape[0]
    if bsz == 0:
        return torch.zeros((0, 5 + len(WIDE_ENERGIES)), dtype=torch.float32, device=pred_mzs.device)
    q_size = q_mzs.shape[1]
    if q_size == 0:
        out = torch.zeros((bsz, 5 + len(WIDE_ENERGIES)), dtype=torch.float32, device=pred_mzs.device)
        out[:, 4] = 1.0
        return out
    q_valid = torch.arange(q_size, device=pred_mzs.device).unsqueeze(0) < q_lens.unsqueeze(1)
    q_mz = torch.where(q_valid, q_mzs.double(), INF_MZ)
    q_h = torch.where(q_valid, q_heights.double(), 0.0)
    left = _weighted_gpu(q_h)

    mz = pred_mzs.float().double()
    height = pred_heights.to(torch.float16).double().clamp(min=0) ** WIDE_POWER

    whole = _match_stats_gpu(
        q_mz, q_h, q_valid, q_lens, left, *_merged_gpu(mz, height), need_full=True
    )
    blocks = [
        _match_stats_gpu(
            q_mz,
            q_h,
            q_valid,
            q_lens,
            left,
            *_merged_gpu(
                mz[:, band * WIDE_EACH : (band + 1) * WIDE_EACH],
                height[:, band * WIDE_EACH : (band + 1) * WIDE_EACH],
            ),
            need_full=False,
        )
        for band in range(len(WIDE_ENERGIES))
    ]
    return torch.cat([whole, *blocks], dim=1).float()
