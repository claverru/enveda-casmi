import torch
import triton
import triton.language as tl

from enveda_casmi.modeling.attention import fused_kernels

SAMPLE_STRIDE = 16
CAPACITY = 16384
MARGIN = 1 / 256
BLOCK_QUERIES = 64
BLOCK_ROWS = 64
BLOCK_DEPTH = 64


@triton.jit
def filtered_scores(
    queries,
    bank,
    thresholds,
    kept_scores,
    kept_rows,
    counts,
    query_count,
    row_count,
    DEPTH: tl.constexpr,
    CAP: tl.constexpr,
    BQ: tl.constexpr,
    BR: tl.constexpr,
    BK: tl.constexpr,
):
    query_blocks = tl.cdiv(query_count, BQ)
    asked = (tl.program_id(0) % query_blocks * BQ + tl.arange(0, BQ)).to(tl.int64)
    rows = (tl.program_id(0) // query_blocks * BR + tl.arange(0, BR)).to(tl.int64)
    depth = tl.arange(0, BK)
    live_queries = asked < query_count
    live_rows = rows < row_count
    total = tl.zeros((BQ, BR), dtype=tl.float32)
    for start in range(0, DEPTH, BK):
        live_depth = (start + depth) < DEPTH
        left = tl.load(
            queries + asked[:, None] * DEPTH + (start + depth)[None, :],
            mask=live_queries[:, None] & live_depth[None, :],
            other=0.0,
        )
        right = tl.load(
            bank + rows[None, :] * DEPTH + (start + depth)[:, None],
            mask=live_rows[None, :] & live_depth[:, None],
            other=0.0,
        )
        total = tl.dot(left, right, total)
    scores = total.to(tl.bfloat16).to(tl.float32)
    floor = tl.load(thresholds + asked, mask=live_queries, other=float("inf"))
    keep = (scores >= floor[:, None]) & live_rows[None, :] & live_queries[:, None]
    flags = keep.to(tl.int32)
    base = tl.atomic_add(counts + asked, tl.sum(flags, axis=1), mask=live_queries)
    slots = base[:, None] + tl.cumsum(flags, axis=1) - 1
    stored = keep & (slots < CAP)
    tl.store(kept_scores + asked[:, None] * CAP + slots, scores, mask=stored)
    tl.store(
        kept_rows + asked[:, None] * CAP + slots,
        tl.broadcast_to(rows[None, :], (BQ, BR)),
        mask=stored,
    )


def fused_top_scores(
    queries: torch.Tensor, bank: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    count, depth = queries.shape
    if len(bank) < SAMPLE_STRIDE * k:
        return None
    sampled = (queries @ bank[::SAMPLE_STRIDE].T).topk(k, dim=1).values
    thresholds = sampled[:, -1].float() - MARGIN
    kept_scores = queries.new_full((count, CAPACITY), -torch.inf, dtype=torch.float32)
    kept_rows = queries.new_full((count, CAPACITY), len(bank), dtype=torch.int64)
    counts = queries.new_zeros(count, dtype=torch.int32)
    grid = (triton.cdiv(len(bank), BLOCK_ROWS) * triton.cdiv(count, BLOCK_QUERIES),)
    filtered_scores[grid](
        queries.contiguous(),
        bank.contiguous(),
        thresholds,
        kept_scores,
        kept_rows,
        counts,
        count,
        len(bank),
        DEPTH=depth,
        CAP=CAPACITY,
        BQ=BLOCK_QUERIES,
        BR=BLOCK_ROWS,
        BK=BLOCK_DEPTH,
        num_warps=4,
        num_stages=3,
    )
    if not ((counts >= k) & (counts <= CAPACITY)).all().item():
        return None
    kept_rows, order = kept_rows.sort(dim=1)
    best = kept_scores.gather(1, order).topk(k, dim=1)
    return best.values.to(bank.dtype), kept_rows.gather(1, best.indices)


def top_scores(
    queries: torch.Tensor, bank: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    fused = (
        bank.dtype == torch.bfloat16
        and fused_kernels(bank.device)
        and fused_top_scores(queries, bank, k)
    )
    return fused or (queries @ bank.T).topk(k, dim=1)
