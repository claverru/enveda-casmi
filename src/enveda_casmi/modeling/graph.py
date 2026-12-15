import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from enveda_casmi.chemistry import (
    ALLOWED_VALENCES,
    BOND_ORDERS,
    ELEMENTS,
    HYDROGEN_CLASSES,
    MAX_VALENCES,
    VALENCES,
)
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.attention import (
    DepthMixer,
    attend,
    projected_heads,
    projection_weights,
)
from enveda_casmi.modeling.tokens import SpectrumTokens

TIME_FREQUENCIES = 32
ATOM_SCALE = 50.0
UNSATURATION_SCALE = 20.0
MASKED_SCORE = -1e4
EDGE_FEED = 128
CYCLE_FEATURES = 4
CYCLE_SCALE = 10.0
WALK_SCALE = 10.0
MAX_DISTANCE = 8
PAIR_FEATURES = 8 + MAX_DISTANCE + 1
NEIGHBOUR_FEATURES = len(ELEMENTS) * (len(BOND_ORDERS) - 1)
NEIGHBOUR_SCALE = 4.0
PAIR_SCALE = 3.0
BUDGET_SCALE = 5.0
FRAGMENT_SCALE = 3.0
CAPACITY_SCALE = 4.0
NO_VALENCE = 99


def encode_time(time: torch.Tensor) -> torch.Tensor:
    frequencies = torch.logspace(0, 3, TIME_FREQUENCIES, device=time.device)
    phases = 2 * math.pi * time.unsqueeze(-1) * frequencies
    return torch.cat([phases.sin(), phases.cos()], dim=-1)


def small_rings(bonds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    adjacency = (bonds > 0).float()
    degree = adjacency.sum(dim=-1)
    square = adjacency @ adjacency
    cube = square @ adjacency
    through = cube - degree.unsqueeze(1) - degree.unsqueeze(2) + 1
    return (square > 0) & (bonds > 0), (through > 0) & (bonds > 0)


def graph_features(
    bonds: torch.Tensor, atoms: torch.Tensor, mask: torch.Tensor
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    size = bonds.shape[1]
    adjacency = (bonds > 0).float()
    degree = adjacency.sum(dim=-1)
    square = adjacency @ adjacency
    cube = square @ adjacency
    fourth = cube @ adjacency
    fifth = fourth @ adjacency
    closed_three = cube.diagonal(dim1=1, dim2=2)
    closed_four = fourth.diagonal(dim1=1, dim2=2)
    closed_five = fifth.diagonal(dim1=1, dim2=2)
    closed_six = (cube * cube).sum(dim=-1)
    neighbour_degree = (adjacency @ degree.unsqueeze(-1)).squeeze(-1)
    neighbour_three = (adjacency @ closed_three.unsqueeze(-1)).squeeze(-1)
    three = closed_three / 2
    four = (closed_four - degree * (degree - 1) - neighbour_degree) / 2
    five = (
        closed_five - 2 * closed_three * degree - neighbour_three + closed_three
    ) / 2
    counts = torch.stack([three, four, five], dim=-1).clamp(min=0)
    walks = closed_six.log1p() * CYCLE_SCALE / WALK_SCALE
    counts = torch.cat([counts, walks.unsqueeze(-1)], dim=-1) * mask.unsqueeze(-1)
    sums = counts.sum(dim=1)
    totals = torch.cat(
        [sums[:, :3] / torch.arange(3, 6, device=bonds.device), sums[:, 3:] / 50.0],
        dim=1,
    )
    pairs = torch.stack([square, cube, fourth, fifth], dim=-1).log1p() / PAIR_SCALE
    through = cube - degree.unsqueeze(1) - degree.unsqueeze(2) + 1
    three_rings = (square > 0) & (bonds > 0)
    four_rings = (through > 0) & (bonds > 0)
    strain = torch.stack(
        [
            three_rings & (bonds == 2),
            four_rings & (bonds == 2),
            three_rings & (bonds == 3),
            four_rings & (bonds == 3),
        ],
        dim=-1,
    )
    binary_dtype = torch.float16 if bonds.is_cuda else torch.float32
    adj_bin = adjacency.to(binary_dtype)
    r0 = torch.eye(size, device=bonds.device, dtype=torch.bool).unsqueeze(0).expand_as(
        bonds
    )
    r1 = r0 | (adjacency > 0)
    r2 = r1 | (square > 0)
    r3 = r2 | (cube > 0)
    r4 = r3 | (fourth > 0)
    r5 = r4 | (fifth > 0)
    bins = [
        (r1 & ~r0).to(binary_dtype),
        (r2 & ~r1).to(binary_dtype),
        (r3 & ~r2).to(binary_dtype),
        (r4 & ~r3).to(binary_dtype),
        (r5 & ~r4).to(binary_dtype),
    ]
    reached = r5.to(binary_dtype)
    for _ in range(MAX_DISTANCE - 5):
        grown = (reached + reached @ adj_bin).clamp(max=1)
        bins.append(grown - reached)
        reached = grown
    bins.append(1 - reached)
    distances = torch.stack(bins, dim=-1).float()
    pairs = torch.cat([pairs, strain.float(), distances], dim=-1)
    reach = reached
    for _ in range(4):
        reach = (reach @ reach).clamp(max=1)
    sizes = reach.float().sum(dim=-1)
    atom_totals = mask.sum(dim=1, keepdim=True)
    fragments = (mask / sizes).sum(dim=1, keepdim=True)
    node_fragments = (sizes / atom_totals * mask).unsqueeze(-1)
    total_fragments = (fragments - 1).clamp(min=0).log1p() / FRAGMENT_SCALE
    elements = F.one_hot(atoms, len(ELEMENTS)).to(binary_dtype) * mask.unsqueeze(-1)
    neighbours = (
        torch.cat(
            [
                (bonds == order).to(binary_dtype) @ elements
                for order in range(1, len(BOND_ORDERS))
            ],
            dim=-1,
        ).float()
        / NEIGHBOUR_SCALE
    )
    return (
        (counts / CYCLE_SCALE).clamp(max=1),
        (totals / CYCLE_SCALE).clamp(max=1),
        pairs,
        node_fragments,
        total_fragments,
        neighbours,
    )


@triton.jit
def _fused_edge_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    m_ptr,
    a_ptr,
    scale_ptr,
    shift_ptr,
    mask_ptr,
    out_e_ptr,
    out_n_ptr,
    lse_ptr,
    batch_size,
    size,
    dim: tl.constexpr,
    inv_sqrt_hd: tl.constexpr,
    masked_val: tl.constexpr,
    block_d: tl.constexpr,
):
    pid_bi = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    b = pid_bi // size
    i = pid_bi % size
    d = pid_d * block_d + tl.arange(0, block_d)
    d_mask = d < dim
    mi = tl.load(mask_ptr + b * size + i).to(tl.int1)
    q = (
        tl.load(q_ptr + (b * size + i) * dim + d, mask=d_mask, other=0.0).to(tl.float32)
        * inv_sqrt_hd
    )
    sc = tl.load(scale_ptr + b * dim + d, mask=d_mask, other=0.0).to(tl.float32) + 1.0
    sh = tl.load(shift_ptr + b * dim + d, mask=d_mask, other=0.0).to(tl.float32)
    m_max = tl.full([block_d], -1e9, dtype=tl.float32)
    l_sum = tl.zeros([block_d], dtype=tl.float32)
    acc = tl.zeros([block_d], dtype=tl.float32)
    base_bi = (b * size + i) * size * dim
    base_b = b * size * dim
    for j in range(size):
        mj = tl.load(mask_ptr + b * size + j).to(tl.int1)
        pair = mi & mj
        k = tl.load(k_ptr + base_b + j * dim + d, mask=d_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base_b + j * dim + d, mask=d_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + base_bi + j * dim + d, mask=d_mask, other=0.0).to(
            tl.float32
        )
        a = tl.load(a_ptr + base_bi + j * dim + d, mask=d_mask, other=0.0).to(
            tl.float32
        )
        m = tl.where(pair, m, 0.0)
        a = tl.where(pair, a, 0.0)
        s = (q * k) * (m + 1.0) + a
        ne = sh + sc * s
        tl.store(
            out_e_ptr + base_bi + j * dim + d,
            ne.to(out_e_ptr.dtype.element_ty),
            mask=d_mask,
        )
        s_m = tl.where(mj, s, masked_val)
        new_max = tl.maximum(m_max, s_m)
        alpha = tl.exp(m_max - new_max)
        p = tl.exp(s_m - new_max)
        l_sum = l_sum * alpha + p
        acc = acc * alpha + p * v
        m_max = new_max
    out_n = acc / l_sum
    lse = m_max + tl.log(l_sum)
    tl.store(
        out_n_ptr + (b * size + i) * dim + d,
        out_n.to(out_n_ptr.dtype.element_ty),
        mask=d_mask,
    )
    tl.store(
        lse_ptr + (b * size + i) * dim + d,
        lse,
        mask=d_mask,
    )


@triton.jit
def _fused_edge_attn_bwd_dqma_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    m_ptr,
    a_ptr,
    scale_ptr,
    mask_ptr,
    out_n_ptr,
    lse_ptr,
    d_out_e_ptr,
    d_out_n_ptr,
    d_q_ptr,
    d_m_ptr,
    d_a_ptr,
    d_scale_part_ptr,
    d_shift_part_ptr,
    size,
    dim: tl.constexpr,
    inv_sqrt_hd: tl.constexpr,
    masked_val: tl.constexpr,
    block_d: tl.constexpr,
):
    pid_bi = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    b = pid_bi // size
    i = pid_bi % size
    d = pid_d * block_d + tl.arange(0, block_d)
    d_mask = d < dim
    mi = tl.load(mask_ptr + b * size + i).to(tl.int1)
    q_raw = tl.load(q_ptr + (b * size + i) * dim + d, mask=d_mask, other=0.0).to(
        tl.float32
    )
    q_s = q_raw * inv_sqrt_hd
    sc = tl.load(scale_ptr + b * dim + d, mask=d_mask, other=0.0).to(tl.float32) + 1.0
    out_n = tl.load(out_n_ptr + (b * size + i) * dim + d, mask=d_mask, other=0.0).to(
        tl.float32
    )
    d_out_n = tl.load(
        d_out_n_ptr + (b * size + i) * dim + d, mask=d_mask, other=0.0
    ).to(tl.float32)
    lse = tl.load(lse_ptr + (b * size + i) * dim + d, mask=d_mask, other=0.0)
    dot_i = d_out_n * out_n
    d_q_acc = tl.zeros([block_d], dtype=tl.float32)
    d_sc_acc = tl.zeros([block_d], dtype=tl.float32)
    d_sh_acc = tl.zeros([block_d], dtype=tl.float32)
    base_bi = (b * size + i) * size * dim
    base_b = b * size * dim
    for j in range(size):
        mj = tl.load(mask_ptr + b * size + j).to(tl.int1)
        pair = mi & mj
        k = tl.load(k_ptr + base_b + j * dim + d, mask=d_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base_b + j * dim + d, mask=d_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + base_bi + j * dim + d, mask=d_mask, other=0.0).to(
            tl.float32
        )
        a = tl.load(a_ptr + base_bi + j * dim + d, mask=d_mask, other=0.0).to(
            tl.float32
        )
        d_oe = tl.load(d_out_e_ptr + base_bi + j * dim + d, mask=d_mask, other=0.0).to(
            tl.float32
        )
        m_eff = tl.where(pair, m, 0.0)
        a_eff = tl.where(pair, a, 0.0)
        qk = q_s * k
        s = qk * (m_eff + 1.0) + a_eff
        s_m = tl.where(mj, s, masked_val)
        p = tl.exp(s_m - lse)
        d_s_attn = tl.where(mj, p * (d_out_n * v - dot_i), 0.0)
        d_s = d_s_attn + sc * d_oe
        d_sc_acc += d_oe * s
        d_sh_acc += d_oe
        d_q_acc += d_s * k * (m_eff + 1.0)
        d_m_val = tl.where(pair, d_s * qk, 0.0)
        d_a_val = tl.where(pair, d_s, 0.0)
        tl.store(
            d_m_ptr + base_bi + j * dim + d,
            d_m_val.to(d_m_ptr.dtype.element_ty),
            mask=d_mask,
        )
        tl.store(
            d_a_ptr + base_bi + j * dim + d,
            d_a_val.to(d_a_ptr.dtype.element_ty),
            mask=d_mask,
        )
    d_q_val = d_q_acc * inv_sqrt_hd
    tl.store(
        d_q_ptr + (b * size + i) * dim + d,
        d_q_val.to(d_q_ptr.dtype.element_ty),
        mask=d_mask,
    )
    tl.store(
        d_scale_part_ptr + (b * size + i) * dim + d,
        d_sc_acc,
        mask=d_mask,
    )
    tl.store(
        d_shift_part_ptr + (b * size + i) * dim + d,
        d_sh_acc,
        mask=d_mask,
    )


@triton.jit
def _fused_edge_attn_bwd_dkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    m_ptr,
    a_ptr,
    scale_ptr,
    mask_ptr,
    out_n_ptr,
    lse_ptr,
    d_out_e_ptr,
    d_out_n_ptr,
    d_k_ptr,
    d_v_ptr,
    size,
    dim: tl.constexpr,
    inv_sqrt_hd: tl.constexpr,
    masked_val: tl.constexpr,
    block_d: tl.constexpr,
):
    pid_bj = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    b = pid_bj // size
    j = pid_bj % size
    d = pid_d * block_d + tl.arange(0, block_d)
    d_mask = d < dim
    mj = tl.load(mask_ptr + b * size + j).to(tl.int1)
    k = tl.load(k_ptr + (b * size + j) * dim + d, mask=d_mask, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + (b * size + j) * dim + d, mask=d_mask, other=0.0).to(tl.float32)
    sc = tl.load(scale_ptr + b * dim + d, mask=d_mask, other=0.0).to(tl.float32) + 1.0
    d_k_acc = tl.zeros([block_d], dtype=tl.float32)
    d_v_acc = tl.zeros([block_d], dtype=tl.float32)
    base_b = b * size * dim
    base_be = b * size * size * dim
    for i in range(size):
        mi = tl.load(mask_ptr + b * size + i).to(tl.int1)
        pair = mi & mj
        q_s = (
            tl.load(q_ptr + base_b + i * dim + d, mask=d_mask, other=0.0).to(tl.float32)
            * inv_sqrt_hd
        )
        out_n = tl.load(out_n_ptr + base_b + i * dim + d, mask=d_mask, other=0.0).to(
            tl.float32
        )
        d_out_n = tl.load(
            d_out_n_ptr + base_b + i * dim + d, mask=d_mask, other=0.0
        ).to(tl.float32)
        lse = tl.load(lse_ptr + base_b + i * dim + d, mask=d_mask, other=0.0)
        off_ij = base_be + (i * size + j) * dim + d
        m = tl.load(m_ptr + off_ij, mask=d_mask, other=0.0).to(tl.float32)
        a = tl.load(a_ptr + off_ij, mask=d_mask, other=0.0).to(tl.float32)
        d_oe = tl.load(d_out_e_ptr + off_ij, mask=d_mask, other=0.0).to(tl.float32)
        m_eff = tl.where(pair, m, 0.0)
        a_eff = tl.where(pair, a, 0.0)
        s = (q_s * k) * (m_eff + 1.0) + a_eff
        s_m = tl.where(mj, s, masked_val)
        p = tl.exp(s_m - lse)
        dot_i = d_out_n * out_n
        d_s_attn = tl.where(mj, p * (d_out_n * v - dot_i), 0.0)
        d_s = d_s_attn + sc * d_oe
        d_k_acc += d_s * q_s * (m_eff + 1.0)
        d_v_acc += p * d_out_n
    tl.store(
        d_k_ptr + (b * size + j) * dim + d,
        d_k_acc.to(d_k_ptr.dtype.element_ty),
        mask=d_mask,
    )
    tl.store(
        d_v_ptr + (b * size + j) * dim + d,
        d_v_acc.to(d_v_ptr.dtype.element_ty),
        mask=d_mask,
    )


@torch.library.custom_op("enveda::fused_edge_attn", mutates_args=())
def fused_edge_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    m: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    mask: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, size, dim = q.shape
    out_e = torch.empty((batch_size, size, size, dim), device=q.device, dtype=q.dtype)
    out_n = torch.empty((batch_size, size, dim), device=q.device, dtype=q.dtype)
    lse = torch.empty((batch_size, size, dim), device=q.device, dtype=torch.float32)
    block_d = 128
    grid = (batch_size * size, triton.cdiv(dim, block_d))
    _fused_edge_attn_kernel[grid](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        m.contiguous(),
        a.contiguous(),
        scale.contiguous(),
        shift.contiguous(),
        mask.contiguous(),
        out_e,
        out_n,
        lse,
        batch_size,
        size,
        dim,
        1.0 / math.sqrt(head_dim),
        float(MASKED_SCORE),
        block_d=block_d,
        num_warps=4,
    )
    return out_e, out_n, lse


@fused_edge_attn.register_fake
def _(q, k, v, m, a, scale, shift, mask, head_dim):
    batch_size, size, dim = q.shape
    return (
        torch.empty((batch_size, size, size, dim), device=q.device, dtype=q.dtype),
        torch.empty((batch_size, size, dim), device=q.device, dtype=q.dtype),
        torch.empty((batch_size, size, dim), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("enveda::fused_edge_attn_bwd", mutates_args=())
def fused_edge_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    m: torch.Tensor,
    a: torch.Tensor,
    scale: torch.Tensor,
    mask: torch.Tensor,
    out_n: torch.Tensor,
    lse: torch.Tensor,
    d_out_e: torch.Tensor,
    d_out_n: torch.Tensor,
    head_dim: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    batch_size, size, dim = q.shape
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    mc = m.contiguous()
    ac = a.contiguous()
    scc = scale.contiguous()
    maskc = mask.contiguous()
    out_nc = out_n.contiguous()
    lsec = lse.contiguous()
    d_oec = d_out_e.contiguous()
    d_onc = d_out_n.contiguous()
    d_q = torch.empty_like(qc)
    d_k = torch.empty_like(kc)
    d_v = torch.empty_like(vc)
    d_m = torch.empty_like(mc)
    d_a = torch.empty_like(ac)
    d_scale_part = torch.empty(
        (batch_size, size, dim), device=q.device, dtype=torch.float32
    )
    d_shift_part = torch.empty(
        (batch_size, size, dim), device=q.device, dtype=torch.float32
    )
    block_d = 128
    grid = (batch_size * size, triton.cdiv(dim, block_d))
    inv_sqrt_hd = 1.0 / math.sqrt(head_dim)
    _fused_edge_attn_bwd_dqma_kernel[grid](
        qc,
        kc,
        vc,
        mc,
        ac,
        scc,
        maskc,
        out_nc,
        lsec,
        d_oec,
        d_onc,
        d_q,
        d_m,
        d_a,
        d_scale_part,
        d_shift_part,
        size,
        dim,
        inv_sqrt_hd,
        float(MASKED_SCORE),
        block_d=block_d,
        num_warps=4,
    )
    _fused_edge_attn_bwd_dkv_kernel[grid](
        qc,
        kc,
        vc,
        mc,
        ac,
        scc,
        maskc,
        out_nc,
        lsec,
        d_oec,
        d_onc,
        d_k,
        d_v,
        size,
        dim,
        inv_sqrt_hd,
        float(MASKED_SCORE),
        block_d=block_d,
        num_warps=4,
    )
    d_scale = d_scale_part.sum(dim=1).to(scale.dtype)
    d_shift = d_shift_part.sum(dim=1).to(scale.dtype)
    return d_q, d_k, d_v, d_m, d_a, d_scale, d_shift


@fused_edge_attn_bwd.register_fake
def _(q, k, v, m, a, scale, mask, out_n, lse, d_out_e, d_out_n, head_dim):
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(m),
        torch.empty_like(a),
        torch.empty_like(scale),
        torch.empty_like(scale),
    )


def _fused_edge_attn_setup(ctx, inputs, output):
    q, k, v, m, a, scale, _, mask, head_dim = inputs
    _, out_n, lse = output
    ctx.save_for_backward(q, k, v, m, a, scale, mask, out_n, lse)
    ctx.head_dim = head_dim


def _fused_edge_attn_backward(ctx, d_out_e, d_out_n, _d_lse):
    q, k, v, m, a, scale, mask, out_n, lse = ctx.saved_tensors
    if d_out_e is None:
        d_out_e = torch.zeros_like(m)
    if d_out_n is None:
        d_out_n = torch.zeros_like(out_n)
    d_q, d_k, d_v, d_m, d_a, d_scale, d_shift = fused_edge_attn_bwd(
        q, k, v, m, a, scale, mask, out_n, lse, d_out_e, d_out_n, ctx.head_dim
    )
    return d_q, d_k, d_v, d_m, d_a, d_scale, d_shift, None, None


fused_edge_attn.register_autograd(
    _fused_edge_attn_backward, setup_context=_fused_edge_attn_setup
)


def summarise(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(1, values.dim() - 1))
    total = (values * mask).sum(dim=dims)
    mean = total / mask.sum(dim=dims).clamp(min=1)
    peak = values.masked_fill(~mask.bool(), -1e4).amax(dim=dims)
    return torch.cat([mean, peak], dim=-1)


@dataclass(frozen=True)
class CrossCondition:
    keys: tuple[torch.Tensor, ...]
    values: tuple[torch.Tensor, ...]
    padding: torch.Tensor
    summary: torch.Tensor
    dtype: torch.dtype


class GraphLayer(nn.Module):
    def __init__(
        self, dim: int, token_dim: int, edge_dim: int, heads: int, dropout: float
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.cross_norm = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(
            dim,
            heads,
            dropout=dropout,
            batch_first=True,
            kdim=token_dim,
            vdim=token_dim,
        )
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
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)
        )
        self.node_norm = nn.LayerNorm(dim)
        self.edge_norm = nn.LayerNorm(edge_dim)
        self.global_norm = nn.LayerNorm(dim)
        self.node_feed = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )
        self.edge_feed = nn.Sequential(
            nn.Linear(edge_dim, EDGE_FEED),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(EDGE_FEED, edge_dim),
        )
        self.global_feed = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )
        self.node_feed_norm = nn.LayerNorm(dim)
        self.edge_feed_norm = nn.LayerNorm(edge_dim)
        self.global_feed_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def split(self, values: torch.Tensor) -> torch.Tensor:
        return values.view(*values.shape[:2], self.heads, self.head_dim)

    def attend(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        globals_: torch.Tensor,
        mask: torch.Tensor,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_mask = mask.unsqueeze(-1)
        pairs = (mask.unsqueeze(1) & mask.unsqueeze(2)).unsqueeze(-1)
        query_in, key_in, value_in = (nodes, nodes, nodes) if inputs is None else inputs
        q_proj = self.query(query_in) * node_mask
        k_proj = self.key(key_in) * node_mask
        v_proj = self.value(value_in) * node_mask
        if (
            q_proj.is_cuda
            and q_proj.dtype in (torch.float16, torch.bfloat16)
        ):
            dtype = q_proj.dtype
            new_edges, attended, _ = fused_edge_attn(
                q_proj,
                k_proj.to(dtype),
                v_proj.to(dtype),
                self.edge_multiply(edges).to(dtype),
                self.edge_add(edges).to(dtype),
                self.global_edge_multiply(globals_).to(dtype),
                self.global_edge_add(globals_).to(dtype),
                mask,
                self.head_dim,
            )
            ends = self.endpoint_sum(nodes)
            products = self.endpoint_product(nodes)
            new_edges = (
                self.edge_out(new_edges)
                + ends.unsqueeze(1)
                + ends.unsqueeze(2)
                + products.unsqueeze(1) * products.unsqueeze(2)
            ) * pairs
        else:
            queries = self.split(q_proj).unsqueeze(2)
            keys = self.split(k_proj).unsqueeze(1)
            scores = queries * keys / self.head_dim**0.5
            size = (*edges.shape[:3], self.heads, self.head_dim)
            multiply = (self.edge_multiply(edges) * pairs).view(size)
            add = (self.edge_add(edges) * pairs).view(size)
            scores = scores * (multiply + 1) + add
            scale = self.global_edge_multiply(globals_)[:, None, None]
            shift = self.global_edge_add(globals_)[:, None, None]
            new_edges = shift + (scale + 1) * scores.flatten(3)
            ends = self.endpoint_sum(nodes)
            products = self.endpoint_product(nodes)
            new_edges = (
                self.edge_out(new_edges)
                + ends.unsqueeze(1)
                + ends.unsqueeze(2)
                + products.unsqueeze(1) * products.unsqueeze(2)
            ) * pairs
            attention = scores.masked_fill(
                ~mask[:, None, :, None, None], MASKED_SCORE
            ).softmax(dim=2)
            values = self.split(v_proj).unsqueeze(1)
            attended = (attention * values).sum(dim=2).flatten(2)
        scale = self.global_node_multiply(globals_).unsqueeze(1)
        shift = self.global_node_add(globals_).unsqueeze(1)
        new_nodes = self.node_out(shift + (scale + 1) * attended) * node_mask
        new_globals = (
            self.global_self(globals_)
            + self.global_nodes(summarise(nodes, node_mask))
            + self.global_edges(summarise(edges, pairs))
        )
        return new_nodes, new_edges, self.global_out(new_globals)

    def project(self, tokens: SpectrumTokens) -> tuple[torch.Tensor, torch.Tensor]:
        _, key_weight, value_weight = projection_weights(self.cross)
        _, key_bias, value_bias = self.cross.in_proj_bias.chunk(3)
        return (
            projected_heads(tokens.values, key_weight, key_bias, self.heads),
            projected_heads(tokens.values, value_weight, value_bias, self.heads),
        )

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        globals_: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        padding: torch.Tensor,
        mask: torch.Tensor,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cross = self.cross
        queries = projected_heads(
            self.cross_norm(nodes),
            projection_weights(cross)[0],
            cross.in_proj_bias.chunk(3)[0],
            self.heads,
        )
        crossed = self.dropout(attend(cross, queries, keys, values, padding))
        nodes = nodes + crossed
        if inputs is not None:
            inputs = tuple(part + crossed for part in inputs)
        new_nodes, new_edges, new_globals = self.attend(
            nodes, edges, globals_, mask, inputs
        )
        nodes = self.node_norm(nodes + self.dropout(new_nodes))
        nodes = self.node_feed_norm(nodes + self.dropout(self.node_feed(nodes)))
        edges = self.edge_norm(edges + self.dropout(new_edges))
        edges = self.edge_feed_norm(edges + self.dropout(self.edge_feed(edges)))
        globals_ = self.global_norm(globals_ + self.dropout(new_globals))
        globals_ = self.global_feed_norm(
            globals_ + self.dropout(self.global_feed(globals_))
        )
        pairs = (mask.unsqueeze(1) & mask.unsqueeze(2)).unsqueeze(-1)
        return nodes * mask.unsqueeze(-1), edges * pairs, globals_


class GraphDenoiser(nn.Module):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        dim = config.model.graph_dim
        token_dim = config.model.dim
        edge_dim = config.model.edge_dim
        self.atom = nn.Embedding(len(ELEMENTS), dim)
        self.valence_gap = nn.Linear(1, dim)
        self.cycles = nn.Linear(CYCLE_FEATURES, dim)
        self.fragments = nn.Linear(1, dim)
        self.neighbours = nn.Linear(NEIGHBOUR_FEATURES, dim)
        self.bond = nn.Embedding(len(BOND_ORDERS), edge_dim)
        self.pairs = nn.Linear(PAIR_FEATURES, edge_dim)
        self.globals = nn.Sequential(
            nn.Linear(2 * TIME_FREQUENCIES + 5 + CYCLE_FEATURES, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.condition = nn.Linear(token_dim, dim)
        self.layers = nn.ModuleList(
            GraphLayer(
                dim, token_dim, edge_dim, config.model.heads, config.model.dropout
            )
            for _ in range(config.model.graph_depth)
        )
        self.mixers = None
        if config.model.cross_residuals:
            self.mixers = nn.ModuleList(
                nn.ModuleList(DepthMixer(depth + 1, dim, latest=True) for _ in range(3))
                for depth in range(config.model.graph_depth)
            )
        self.output = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.ReLU(),
            nn.Linear(edge_dim, len(BOND_ORDERS)),
        )
        self.hydrogens = nn.Linear(dim, HYDROGEN_CLASSES)
        self.hydrogen_input = nn.Embedding(HYDROGEN_CLASSES, dim)
        self.capacity = nn.Linear(1, dim)
        self.deficit = nn.Linear(1, dim)
        for module in (self.hydrogen_input, self.capacity, self.deficit):
            for parameter in module.parameters():
                nn.init.zeros_(parameter)
        self.register_buffer("orders", torch.tensor(BOND_ORDERS), persistent=False)
        self.register_buffer("valences", torch.tensor(VALENCES), persistent=False)
        allowed = [
            [*options, *[NO_VALENCE] * (3 - len(options))]
            for options in ALLOWED_VALENCES
        ]
        self.register_buffer("allowed", torch.tensor(allowed), persistent=False)
        self.register_buffer(
            "maxima", torch.from_numpy(MAX_VALENCES).long(), persistent=False
        )

    def prepare(self, tokens: SpectrumTokens) -> CrossCondition:
        projected = [layer.project(tokens) for layer in self.layers]
        return CrossCondition(
            tuple(keys for keys, _ in projected),
            tuple(values for _, values in projected),
            tokens.padding,
            self.condition(tokens.summary()),
            tokens.values.dtype,
        )

    def forward(
        self,
        atoms: torch.Tensor,
        bonds: torch.Tensor,
        hydrogens: torch.Tensor,
        time: torch.Tensor,
        formulas: torch.Tensor,
        condition: CrossCondition,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        used = self.orders[bonds].sum(dim=-1)
        free = (self.valences[atoms] - used) * mask
        gap = free.unsqueeze(-1) / 4
        filled = used + hydrogens
        options = self.allowed[atoms]
        nearest = torch.where(options >= filled.unsqueeze(-1), options, NO_VALENCE)
        nearest = nearest.min(dim=-1).values
        nearest = torch.where(nearest == NO_VALENCE, self.maxima[atoms], nearest)
        capacity = ((nearest - filled) * mask).unsqueeze(-1) / CAPACITY_SCALE
        with torch.autocast(bonds.device.type, enabled=False):
            (
                node_cycles,
                total_cycles,
                pair_walks,
                node_fragments,
                total_fragments,
                node_neighbours,
            ) = graph_features(bonds, atoms, mask)
        dtype = condition.dtype
        nodes = (
            self.atom(atoms)
            + self.valence_gap(gap.to(dtype))
            + self.cycles(node_cycles.to(dtype))
            + self.fragments(node_fragments.to(dtype))
            + self.neighbours(node_neighbours.to(dtype))
            + self.hydrogen_input(hydrogens)
            + self.capacity(capacity.to(dtype))
        )
        nodes = nodes * mask.unsqueeze(-1)
        pairs = (mask.unsqueeze(1) & mask.unsqueeze(2)).unsqueeze(-1)
        edges = (self.bond(bonds) + self.pairs(pair_walks.to(dtype))) * pairs
        total = formulas[:, 0]
        heavy = formulas[:, 1:].sum(dim=1)
        unsaturation = (
            2 * formulas[:, 1]
            + 2
            + formulas[:, 2]
            + formulas[:, 5]
            - total
            - formulas[:, 4]
            - formulas[:, 7:].sum(dim=1)
        ) / 2
        budget = free.sum(dim=1) - total
        budget = budget.sign() * budget.abs().log1p() / BUDGET_SCALE
        deficit = total - (hydrogens * mask).sum(dim=1)
        deficit = deficit.sign() * deficit.abs().log1p() / BUDGET_SCALE
        globals_ = self.globals(
            torch.cat(
                [
                    encode_time(time).to(condition.dtype),
                    torch.stack(
                        [
                            total / ATOM_SCALE,
                            heavy / ATOM_SCALE,
                            unsaturation / UNSATURATION_SCALE,
                            budget,
                        ],
                        dim=1,
                    ).to(condition.dtype),
                    total_fragments.to(condition.dtype),
                    total_cycles.to(condition.dtype),
                ],
                dim=-1,
            )
        )
        globals_ = globals_ + condition.summary
        globals_ = globals_ + self.deficit(deficit.unsqueeze(-1).to(globals_.dtype))
        stack = [nodes]
        for depth, (layer, keys, values) in enumerate(
            zip(self.layers, condition.keys, condition.values, strict=True)
        ):
            inputs = (
                None
                if self.mixers is None
                else tuple(mixer(stack) for mixer in self.mixers[depth])
            )
            nodes, edges, globals_ = layer(
                nodes, edges, globals_, keys, values, condition.padding, mask, inputs
            )
            if self.mixers is not None:
                stack.append(nodes)
        logits = self.output(edges) + F.one_hot(bonds, len(BOND_ORDERS)).to(edges.dtype)
        logits = (logits + logits.transpose(1, 2)) / 2
        return logits * pairs, self.hydrogens(nodes)
