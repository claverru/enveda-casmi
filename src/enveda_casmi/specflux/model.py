from pathlib import Path

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.utils.checkpoint import checkpoint

from enveda_casmi.chemistry import BOND_ORDERS, ELEMENTS
from enveda_casmi.modeling.graph import (
    CYCLE_SCALE,
    FRAGMENT_SCALE,
    MAX_DISTANCE,
    NEIGHBOUR_SCALE,
    PAIR_SCALE,
    summarise,
)
from enveda_casmi.modeling.graph_encoder import (
    ATOM_SCALE,
    HYDROGEN_MASS,
    MASS_SCALE,
    MOLECULE_MASS_SCALE,
    GraphEncoder,
    GraphEncoderConfig,
    random_walks,
)
from enveda_casmi.specflux.chemistry import (
    FRAG_SCALARS_DIM,
    MAX_CARRIERS,
    NUM_ACTIVATIONS,
    NUM_ADDUCTS,
    NUM_CHARGES,
    NUM_DH,
    NUM_ELEMENTS,
    NUM_INSTRUMENTS,
    NUM_NL_SLOTS,
)

TOP_C_FRAGS_DEFAULT = 2048
TOP_C_NLS_DEFAULT = 1024
MISSING_CE_GRID_CID = (15.0, 25.0, 35.0, 50.0, 65.0)
MISSING_CE_GRID_EAD = (12.0, 16.0, 20.0, 24.0, 30.0)
ATTN_MASK_VAL = -1e4


class SpecFluxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    graph_weights: Path = Field(
        default=Path(
            "outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt"
        ),
        description="Pretrained GraphEncoder checkpoint",
    )
    charge_layers: int = Field(default=2, gt=0)
    charge_heads: int = Field(default=8, gt=0)
    charge_ffn_dim: int = Field(default=256, gt=0)
    frag_dim: int = Field(default=256, gt=0)
    frag_layers: int = Field(default=2, gt=0)
    frag_heads: int = Field(default=8, gt=0)
    frag_ffn_dim: int = Field(default=384, gt=0)
    vocab_c_size: int = Field(default=TOP_C_FRAGS_DEFAULT + TOP_C_NLS_DEFAULT, gt=0)
    vocab_c_dim: int = Field(default=36, gt=0)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    grad_checkpointing: bool = Field(default=True)


def _specflux_graph_features(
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
    walks = closed_six.log1p() * CYCLE_SCALE / 10.0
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
    r0 = (
        torch.eye(size, device=bonds.device, dtype=torch.bool)
        .unsqueeze(0)
        .expand_as(bonds)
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
    atom_totals = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    fragments = (mask / sizes.clamp(min=1.0)).sum(dim=1, keepdim=True)
    node_fragments = (sizes / atom_totals * mask).unsqueeze(-1)
    total_fragments = (fragments - 1).clamp(min=0).log1p() / FRAGMENT_SCALE
    n_std = len(ELEMENTS)
    std_mask = (atoms < n_std) & mask
    elements = F.one_hot(atoms.clamp(max=n_std - 1), n_std).to(
        binary_dtype
    ) * std_mask.unsqueeze(-1).to(binary_dtype)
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


class SpecFluxBackbone(nn.Module):
    def __init__(self, graph_cfg: GraphEncoderConfig, grad_checkpointing: bool = True):
        super().__init__()
        self.encoder = GraphEncoder(graph_cfg)
        dim = graph_cfg.dim
        self.atom_ext = nn.Embedding(NUM_ELEMENTS, dim)
        self.charge_emb = nn.Embedding(NUM_CHARGES, dim)
        nn.init.zeros_(self.charge_emb.weight)
        self.grad_checkpointing = grad_checkpointing

    @classmethod
    def from_pretrained(
        cls, path: Path, grad_checkpointing: bool = True
    ) -> "SpecFluxBackbone":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        cfg = GraphEncoderConfig.model_validate(saved["config"])
        backbone = cls(cfg, grad_checkpointing=grad_checkpointing)
        backbone.encoder.load_state_dict(saved["state_dict"])
        with torch.no_grad():
            old_w = backbone.encoder.atom.weight
            backbone.atom_ext.weight[: len(ELEMENTS)].copy_(old_w)
            backbone.atom_ext.weight[len(ELEMENTS)].copy_(old_w.mean(dim=0))
            nn.init.zeros_(backbone.charge_emb.weight)
        del backbone.encoder.atom
        return backbone

    def forward(
        self,
        atoms: torch.Tensor,
        charges: torch.Tensor,
        bonds: torch.Tensor,
        hydrogens: torch.Tensor,
        atom_exact_masses: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = self.encoder
        mask = atom_mask
        with torch.autocast(bonds.device.type, enabled=False):
            (
                node_cycles,
                total_cycles,
                pair_walks,
                node_fragments,
                total_fragments,
                node_neighbours,
            ) = _specflux_graph_features(bonds, atoms, mask)
            walks = random_walks(bonds, mask, enc.config.rrwp_steps)
            masses = (
                atom_exact_masses.float() + hydrogens.float() * HYDROGEN_MASS
            ) * mask
            node_features = torch.cat(
                [
                    node_cycles,
                    node_fragments,
                    node_neighbours,
                    (masses / MASS_SCALE).unsqueeze(-1),
                    walks.diagonal(dim1=1, dim2=2).transpose(1, 2),
                ],
                dim=-1,
            )
            pair_features = torch.cat([pair_walks, walks], dim=-1)
            global_features = torch.cat(
                [
                    total_cycles,
                    total_fragments,
                    masses.sum(dim=1, keepdim=True) / MOLECULE_MASS_SCALE,
                    mask.sum(dim=1, keepdim=True) / ATOM_SCALE,
                ],
                dim=-1,
            )

        target_dtype = self.atom_ext.weight.dtype
        node_features = node_features.to(target_dtype)
        pair_features = pair_features.to(target_dtype)
        global_features = global_features.to(target_dtype)

        node_mask = mask.unsqueeze(-1)
        pairs = (mask.unsqueeze(1) & mask.unsqueeze(2)).unsqueeze(-1)
        nodes = (
            self.atom_ext(atoms)
            + self.charge_emb(charges)
            + enc.hydrogen(hydrogens)
            + enc.node_in(node_features)
        ) * node_mask
        edges = (enc.bond(bonds) + enc.pair_in(pair_features)) * pairs
        globals_ = enc.global_in(global_features)

        for layer in enc.layers:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                nodes, edges, globals_ = checkpoint(
                    layer, nodes, edges, globals_, mask, use_reentrant=False
                )
            else:
                nodes, edges, globals_ = layer(nodes, edges, globals_, mask)

        node_sum = summarise(nodes.float(), node_mask).to(globals_.dtype)
        edge_sum = summarise(edges.float(), pairs).to(globals_.dtype)
        molecule = enc.readout_norm(
            enc.readout(torch.cat([globals_, node_sum, edge_sum], dim=-1))
        )
        return molecule, nodes, edges


class ChargeFieldLayer(nn.Module):
    def __init__(
        self, dim: int, edge_dim: int, heads: int, ffn_dim: int, dropout: float
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.edge_bias = nn.Linear(edge_dim, heads)
        self.out_proj = nn.Linear(dim, dim)
        self.film = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        b, n, d = nodes.shape
        h_in = self.norm1(nodes)
        q, k, v = self.qkv(h_in).view(b, n, 3, self.heads, self.head_dim).unbind(dim=2)
        scores = torch.einsum("bnhd,bmhd->bhnm", q, k) / (self.head_dim**0.5)
        scores = scores + self.edge_bias(edges).permute(0, 3, 1, 2)
        key_valid = mask.unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(~key_valid, ATTN_MASK_VAL)
        attn = torch.softmax(scores, dim=-1) * key_valid.to(scores.dtype)
        attended = torch.einsum("bhnm,bmhd->bnhd", attn, v).reshape(b, n, d)
        scale, shift = self.film(cond).unsqueeze(1).chunk(2, dim=-1)
        nodes = nodes + self.dropout(self.out_proj(attended * (1.0 + scale) + shift))
        nodes = nodes + self.dropout(self.ffn(self.norm2(nodes)))
        return nodes * mask.unsqueeze(-1)


class ChargeField(nn.Module):
    def __init__(
        self,
        dim: int,
        edge_dim: int,
        layers: int,
        heads: int,
        ffn_dim: int,
        dropout: float,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        cond_in = NUM_ADDUCTS + NUM_ACTIVATIONS + NUM_INSTRUMENTS
        self.cond_proj = nn.Linear(cond_in, dim)
        self.layers = nn.ModuleList(
            ChargeFieldLayer(dim, edge_dim, heads, ffn_dim, dropout)
            for _ in range(layers)
        )
        self.alpha_head = nn.Linear(dim, 1, bias=False)
        self.global_proj = nn.Linear(3 * dim, dim)
        self.grad_checkpointing = grad_checkpointing

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        mol_global: torch.Tensor,
        adduct_id: torch.Tensor,
        activation_id: torch.Tensor,
        instrument_id: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cond_vec = torch.cat(
            [
                F.one_hot(adduct_id, NUM_ADDUCTS),
                F.one_hot(activation_id, NUM_ACTIVATIONS),
                F.one_hot(instrument_id, NUM_INSTRUMENTS),
            ],
            dim=-1,
        ).to(nodes.dtype)
        cond = self.cond_proj(cond_vec)
        h = nodes
        for layer in self.layers:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                h = checkpoint(layer, h, edges, cond, atom_mask, use_reentrant=False)
            else:
                h = layer(h, edges, cond, atom_mask)

        alpha_logits = self.alpha_head(h).squeeze(-1).float()
        alpha_logits = alpha_logits.masked_fill(~atom_mask, ATTN_MASK_VAL)
        alpha = torch.softmax(alpha_logits, dim=-1) * atom_mask.float()
        h_charge = (h * alpha.unsqueeze(-1).to(h.dtype)).sum(dim=1)
        g_cf = self.global_proj(torch.cat([mol_global, h_charge, cond], dim=-1))
        return h, alpha, h_charge, g_cf, cond


class FragSetTransformerLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, f, d = x.shape
        h_in = self.norm1(x)
        q, k, v = self.qkv(h_in).view(b, f, 3, self.heads, self.head_dim).unbind(dim=2)
        scores = torch.einsum("bfhd,bghd->bhfg", q, k) / (self.head_dim**0.5)
        key_valid = mask.unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(~key_valid, ATTN_MASK_VAL)
        attn = torch.softmax(scores, dim=-1) * key_valid.to(scores.dtype)
        attended = torch.einsum("bhfg,bghd->bfhd", attn, v).reshape(b, f, d)
        x = x + self.dropout(self.out_proj(attended))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x * mask.unsqueeze(-1)


class LinearSubgraphPool(nn.Module):
    def __init__(self, graph_dim: int, edge_dim: int, frag_dim: int):
        super().__init__()
        in_dim = 3 * graph_dim + 2 * edge_dim + FRAG_SCALARS_DIM
        self.proj = nn.Sequential(
            nn.Linear(in_dim, frag_dim),
            nn.LayerNorm(frag_dim),
        )

    def forward(
        self,
        h_cf: torch.Tensor,
        alpha: torch.Tensor,
        edges: torch.Tensor,
        frag_members: torch.Tensor,
        frag_cuts: torch.Tensor,
        frag_scalars: torch.Tensor,
        atom_mask: torch.Tensor,
        frag_mask: torch.Tensor,
    ) -> torch.Tensor:
        dtype = h_cf.dtype
        mem = frag_members.to(dtype)
        n_s = mem.sum(dim=-1, keepdim=True).clamp(min=1.0)
        comp = (atom_mask.unsqueeze(1).to(dtype) - mem).clamp(min=0.0)
        n_c = comp.sum(dim=-1, keepdim=True).clamp(min=1.0)

        mean_s = torch.bmm(mem, h_cf) / n_s
        h_alpha = h_cf * alpha.unsqueeze(-1).to(dtype)
        charge_s = torch.bmm(mem, h_alpha)
        mean_c = torch.bmm(comp, h_cf) / n_c

        b_idx = torch.arange(edges.shape[0], device=edges.device)[:, None, None]
        cut_valid = (frag_cuts[..., 0] >= 0) & (frag_cuts[..., 1] >= 0)
        c0 = frag_cuts[..., 0].clamp(min=0)
        c1 = frag_cuts[..., 1].clamp(min=0)
        cut_edges = edges[b_idx, c0, c1] * cut_valid.unsqueeze(-1).to(dtype)
        e0, e1 = cut_edges.unbind(dim=2)
        edge_feats = torch.cat([e0 + e1, (e0 - e1).abs()], dim=-1)

        combined = torch.cat(
            [mean_s, charge_s, mean_c, edge_feats, frag_scalars.to(dtype)], dim=-1
        )
        return self.proj(combined) * frag_mask.unsqueeze(-1)


class ChannelABHead(nn.Module):
    def __init__(self, graph_dim: int, frag_dim: int):
        super().__init__()
        self.nl_emb = nn.Embedding(NUM_NL_SLOTS, frag_dim)
        self.cond_proj = nn.Linear(graph_dim, frag_dim)
        self.prec_head = nn.Sequential(
            nn.Linear(frag_dim + graph_dim, 128),
            nn.GELU(),
            nn.Linear(128, 4),
        )
        self.frag_mlp = nn.Sequential(
            nn.Linear(frag_dim, 192),
            nn.GELU(),
            nn.Linear(192, 6 + MAX_CARRIERS + NUM_DH),
        )

    def forward(
        self,
        frag_states: torch.Tensor,
        g_cf: torch.Tensor,
        cond: torch.Tensor,
        active_frag_idx: torch.Tensor,
        active_nl_idx: torch.Tensor,
        active_mask: torch.Tensor,
        ab_valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, k_act = active_frag_idx.shape
        gathered = frag_states.gather(
            1, active_frag_idx.unsqueeze(-1).expand(-1, -1, frag_states.shape[-1])
        )
        h = gathered + self.nl_emb(active_nl_idx) + self.cond_proj(cond).unsqueeze(1)

        prec_raw = self.prec_head(torch.cat([frag_states[:, 0], g_cf], dim=-1)).float()
        a0 = F.softplus(prec_raw[:, 0])
        u50_0 = 1.2 * torch.sigmoid(prec_raw[:, 1])
        beta0 = 2.0 + 18.0 * torch.sigmoid(prec_raw[:, 2])
        b_exist0 = prec_raw[:, 3].clamp(-10.0, 6.0)

        out = self.frag_mlp(h).float()
        curve_raw = out[..., :6]
        car_logits = out[..., 6 : 6 + MAX_CARRIERS]
        dh_logits = out[..., 6 + MAX_CARRIERS :]

        amp = F.softplus(curve_raw[..., 0]) * active_mask.float()
        u_on = 1.2 * torch.sigmoid(curve_raw[..., 1])
        d_u = 0.05 + 1.0 * torch.sigmoid(curve_raw[..., 2])
        beta_on = 2.0 + 18.0 * torch.sigmoid(curve_raw[..., 3])
        beta_dec = 1.0 + 14.0 * torch.sigmoid(curve_raw[..., 4])
        b_exist = curve_raw[..., 5].clamp(-10.0, 6.0)

        car_valid = ab_valid_mask.any(dim=-1)
        car_logits = car_logits.masked_fill(~car_valid, ATTN_MASK_VAL)
        p_car = torch.softmax(car_logits, dim=-1) * car_valid.float()

        dh_logits = dh_logits.unsqueeze(2).expand(b, k_act, MAX_CARRIERS, NUM_DH)
        dh_logits = dh_logits.masked_fill(~ab_valid_mask, ATTN_MASK_VAL)
        p_dh = torch.softmax(dh_logits, dim=-1) * ab_valid_mask.float()

        return {
            "a0": a0,
            "u50_0": u50_0,
            "beta0": beta0,
            "b_exist0": b_exist0,
            "amp": amp,
            "u_on": u_on,
            "d_u": d_u,
            "beta_on": beta_on,
            "beta_dec": beta_dec,
            "b_exist": b_exist,
            "p_car": p_car,
            "p_dh": p_dh,
        }


class ChannelCHead(nn.Module):
    def __init__(self, graph_dim: int, vocab_size: int, vocab_dim: int):
        super().__init__()
        self.query_proj = nn.Sequential(
            nn.Linear(3 * graph_dim, vocab_dim * 2),
            nn.GELU(),
            nn.Linear(vocab_dim * 2, vocab_dim),
        )
        self.vocab_emb = nn.Embedding(vocab_size, vocab_dim)
        self.vocab_curve_bias = nn.Embedding(vocab_size, 6)
        nn.init.normal_(self.vocab_emb.weight, std=0.02)
        nn.init.zeros_(self.vocab_curve_bias.weight)
        self.curve_scale = nn.Linear(vocab_dim, 6)

    def forward(
        self,
        g_cf: torch.Tensor,
        h_charge: torch.Tensor,
        cond: torch.Tensor,
        c_vocab_idx: torch.Tensor,
        c_valid_mask: torch.Tensor,
        freeze_channel_c: bool = False,
    ) -> dict[str, torch.Tensor]:
        q = self.query_proj(torch.cat([g_cf, h_charge, cond], dim=-1))
        v_emb = self.vocab_emb(c_vocab_idx)
        v_bias = self.vocab_curve_bias(c_vocab_idx)
        amp_dot = (q.unsqueeze(1) * v_emb).sum(dim=-1)
        curve_mod = self.curve_scale(q).unsqueeze(1)
        raw = (v_bias + curve_mod).float()
        raw_amp = (amp_dot.float() + raw[..., 0]) * 0.5
        if freeze_channel_c:
            amp = torch.zeros_like(raw_amp)
        else:
            amp = F.softplus(raw_amp) * c_valid_mask.float()
        return {
            "amp": amp,
            "u_on": 1.2 * torch.sigmoid(raw[..., 1]),
            "d_u": 0.05 + 1.0 * torch.sigmoid(raw[..., 2]),
            "beta_on": 2.0 + 18.0 * torch.sigmoid(raw[..., 3]),
            "beta_dec": 1.0 + 14.0 * torch.sigmoid(raw[..., 4]),
            "b_exist": raw[..., 5].clamp(-10.0, 6.0),
        }


class EnergyDepthClassifier(nn.Module):
    def __init__(
        self,
        grid_cid: tuple[float, ...] = MISSING_CE_GRID_CID,
        grid_ead: tuple[float, ...] = MISSING_CE_GRID_EAD,
    ):
        super().__init__()
        self.register_buffer(
            "ce_grid_cid", torch.tensor(grid_cid, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "ce_grid_ead", torch.tensor(grid_ead, dtype=torch.float32), persistent=True
        )
        self.net = nn.Sequential(
            nn.Linear(NUM_INSTRUMENTS + NUM_ACTIVATIONS + 3, 16),
            nn.GELU(),
            nn.Linear(16, len(grid_cid)),
        )

    def forward(
        self,
        instrument_id: torch.Tensor,
        activation_id: torch.Tensor,
        prec_share: torch.Tensor,
        weighted_mz_over_prec: torch.Tensor,
        log1p_peaks: torch.Tensor,
    ) -> torch.Tensor:
        inst_oh = F.one_hot(instrument_id.long(), NUM_INSTRUMENTS).float()
        act_oh = F.one_hot(activation_id.long(), NUM_ACTIVATIONS).float()
        feats = torch.cat(
            [
                inst_oh,
                act_oh,
                torch.stack(
                    [prec_share, weighted_mz_over_prec, log1p_peaks], dim=-1
                ).float(),
            ],
            dim=-1,
        )
        return torch.softmax(self.net(feats), dim=-1)


def normalize_collision_energy(
    ce_ev: torch.Tensor, activation_id: torch.Tensor
) -> torch.Tensor:
    is_ead = (activation_id == 1).view(-1, *([1] * (ce_ev.dim() - 1)))
    u_cid = ce_ev.clamp(0.0, 120.0) / 100.0
    u_ead = ce_ev.clamp(0.0, 40.0) / 30.0
    return torch.where(is_ead, u_ead, u_cid)


def _eval_fragment_curve(
    u: torch.Tensor,
    amp: torch.Tensor,
    u_on: torch.Tensor,
    d_u: torch.Tensor,
    beta_on: torch.Tensor,
    beta_dec: torch.Tensor,
) -> torch.Tensor:
    s_peak = (
        torch.sigmoid(0.5 * beta_on * d_u) * torch.sigmoid(0.5 * beta_dec * d_u)
    ).clamp(min=0.05)
    u_exp = u.unsqueeze(-1)
    rise = torch.sigmoid(
        beta_on.unsqueeze(1).unsqueeze(2) * (u_exp - u_on.unsqueeze(1).unsqueeze(2))
    )
    fall = torch.sigmoid(
        -beta_dec.unsqueeze(1).unsqueeze(2)
        * (u_exp - (u_on + d_u).unsqueeze(1).unsqueeze(2))
    )
    return (
        amp.unsqueeze(1).unsqueeze(2) * rise * fall / s_peak.unsqueeze(1).unsqueeze(2)
    )


class SpecFluxModel(nn.Module):
    def __init__(
        self,
        config: SpecFluxConfig,
        pretrained: bool = True,
        graph_config: GraphEncoderConfig | None = None,
    ):
        super().__init__()
        self.config = config
        if pretrained and config.graph_weights.exists():
            self.backbone = SpecFluxBackbone.from_pretrained(
                config.graph_weights, grad_checkpointing=config.grad_checkpointing
            )
        else:
            if graph_config is not None:
                g_cfg = graph_config
            else:
                saved = (
                    torch.load(
                        config.graph_weights, map_location="cpu", weights_only=True
                    )
                    if config.graph_weights.exists()
                    else None
                )
                g_cfg = (
                    GraphEncoderConfig.model_validate(saved["config"])
                    if saved is not None
                    else GraphEncoderConfig(
                        dim=384, edge_dim=64, depth=6, heads=8, ffn_mult=2, rrwp_steps=8
                    )
                )
            self.backbone = SpecFluxBackbone(
                g_cfg, grad_checkpointing=config.grad_checkpointing
            )
            del self.backbone.encoder.atom
        g_dim = self.backbone.encoder.config.dim
        e_dim = self.backbone.encoder.config.edge_dim

        self.charge_field = ChargeField(
            dim=g_dim,
            edge_dim=e_dim,
            layers=config.charge_layers,
            heads=config.charge_heads,
            ffn_dim=config.charge_ffn_dim,
            dropout=config.dropout,
            grad_checkpointing=config.grad_checkpointing,
        )
        self.subgraph_pool = LinearSubgraphPool(g_dim, e_dim, config.frag_dim)
        self.frag_transformer = nn.ModuleList(
            FragSetTransformerLayer(
                config.frag_dim, config.frag_heads, config.frag_ffn_dim, config.dropout
            )
            for _ in range(config.frag_layers)
        )
        self.channel_ab = ChannelABHead(g_dim, config.frag_dim)
        self.channel_c = ChannelCHead(g_dim, config.vocab_c_size, config.vocab_c_dim)

    def encode_candidates(
        self,
        atoms: torch.Tensor,
        charges: torch.Tensor,
        bonds: torch.Tensor,
        hydrogens: torch.Tensor,
        atom_exact_masses: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.backbone(
            atoms, charges, bonds, hydrogens, atom_exact_masses, atom_mask
        )

    def predict_condition_params(
        self,
        mol_global: torch.Tensor,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        batch: dict,
        freeze_channel_c: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        h_cf, alpha, h_charge, g_cf, cond = self.charge_field(
            nodes,
            edges,
            mol_global,
            batch["adduct_id"],
            batch["activation_id"],
            batch["instrument_id"],
            batch["atom_mask"],
        )
        frag_states = self.subgraph_pool(
            h_cf,
            alpha,
            edges,
            batch["frag_members"],
            batch["frag_cuts"],
            batch["frag_scalars"],
            batch["atom_mask"],
            batch["frag_mask"],
        )
        for layer in self.frag_transformer:
            if (
                self.config.grad_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                frag_states = checkpoint(
                    layer, frag_states, batch["frag_mask"], use_reentrant=False
                )
            else:
                frag_states = layer(frag_states, batch["frag_mask"])

        ab_params = self.channel_ab(
            frag_states,
            g_cf,
            cond,
            batch["active_frag_idx"],
            batch["active_nl_idx"],
            batch["active_mask"],
            batch["ab_valid_mask"],
        )
        if freeze_channel_c:
            z = torch.zeros(
                batch["c_vocab_idx"].shape,
                dtype=torch.float32,
                device=frag_states.device,
            )
            c_params = {
                "amp": z,
                "u_on": z,
                "d_u": torch.ones_like(z),
                "beta_on": torch.full_like(z, 2.0),
                "beta_dec": torch.ones_like(z),
                "b_exist": z,
            }
        else:
            c_params = self.channel_c(
                g_cf,
                h_charge,
                cond,
                batch["c_vocab_idx"],
                batch["c_valid_mask"],
                freeze_channel_c=False,
            )
        return ab_params, c_params

    def evaluate_energies(
        self,
        ab_params: dict[str, torch.Tensor],
        c_params: dict[str, torch.Tensor],
        batch: dict,
        ce_vals: torch.Tensor,
        ce_weights: torch.Tensor,
        use_channel_c: bool = True,
    ) -> dict[str, torch.Tensor]:
        b, s, e_steps = ce_vals.shape
        max_p = int(batch["max_p"])
        device = ce_vals.device
        u = normalize_collision_energy(ce_vals.float(), batch["activation_id"])

        p_ion = (ab_params["p_car"].unsqueeze(-1) * ab_params["p_dh"]).float()
        b_exist_ab = ab_params["b_exist"].clone()
        b_exist_ab[:, 0] = ab_params["b_exist0"]
        exp_exist_ab = torch.exp(b_exist_ab.clamp(-10.0, 6.0)).view(b, 1, -1, 1, 1)
        idx_ab = batch["ab_scatter_idx"].reshape(b, 1, -1).expand(b, s, -1)

        s_peak_ab = (
            torch.sigmoid(0.5 * ab_params["beta_on"] * ab_params["d_u"])
            * torch.sigmoid(0.5 * ab_params["beta_dec"] * ab_params["d_u"])
        ).clamp(min=0.05)

        if use_channel_c:
            exp_exist_c = torch.exp(c_params["b_exist"].clamp(-10.0, 6.0)).unsqueeze(1)
            idx_c = batch["c_scatter_idx"].view(b, 1, -1).expand(b, s, -1)
            s_peak_c = (
                torch.sigmoid(0.5 * c_params["beta_on"] * c_params["d_u"])
                * torch.sigmoid(0.5 * c_params["beta_dec"] * c_params["d_u"])
            ).clamp(min=0.05)

        p_lin = torch.zeros((b, s, max_p), dtype=torch.float32, device=device)
        log_1m_p_exist = torch.zeros((b, s, max_p), dtype=torch.float32, device=device)

        for e_idx in range(e_steps):
            u_e = u[:, :, e_idx]
            g0_e = ab_params["a0"].view(b, 1) * torch.sigmoid(
                -ab_params["beta0"].view(b, 1) * (u_e - ab_params["u50_0"].view(b, 1))
            )
            u_exp = u_e.unsqueeze(-1)
            rise_ab = torch.sigmoid(
                ab_params["beta_on"].unsqueeze(1)
                * (u_exp - ab_params["u_on"].unsqueeze(1))
            )
            fall_ab = torch.sigmoid(
                -ab_params["beta_dec"].unsqueeze(1)
                * (u_exp - (ab_params["u_on"] + ab_params["d_u"]).unsqueeze(1))
            )
            g_ab_e = (
                ab_params["amp"].unsqueeze(1)
                * rise_ab
                * fall_ab
                / s_peak_ab.unsqueeze(1)
            )
            g_ab_e = g_ab_e.clone()
            g_ab_e[..., 0] = g0_e

            ion_flux_e = g_ab_e.unsqueeze(-1).unsqueeze(-1) * p_ion.unsqueeze(1)
            rate_ab_e = ion_flux_e * exp_exist_ab

            buf_g = torch.zeros((b, s, max_p + 1), dtype=torch.float32, device=device)
            buf_r = torch.zeros((b, s, max_p + 1), dtype=torch.float32, device=device)
            buf_g.scatter_add_(2, idx_ab, ion_flux_e.reshape(b, s, -1).float())
            buf_r.scatter_add_(2, idx_ab, rate_ab_e.reshape(b, s, -1).float())

            if use_channel_c:
                rise_c = torch.sigmoid(
                    c_params["beta_on"].unsqueeze(1)
                    * (u_exp - c_params["u_on"].unsqueeze(1))
                )
                fall_c = torch.sigmoid(
                    -c_params["beta_dec"].unsqueeze(1)
                    * (u_exp - (c_params["u_on"] + c_params["d_u"]).unsqueeze(1))
                )
                g_c_e = (
                    c_params["amp"].unsqueeze(1)
                    * rise_c
                    * fall_c
                    / s_peak_c.unsqueeze(1)
                )
                rate_c_e = g_c_e * exp_exist_c
                buf_g.scatter_add_(2, idx_c, g_c_e.float())
                buf_r.scatter_add_(2, idx_c, rate_c_e.float())

            g_bin_e = buf_g[..., :max_p]
            r_bin_e = buf_r[..., :max_p]
            w_e = ce_weights[:, :, e_idx].float().unsqueeze(-1)
            p_lin_e = g_bin_e / (g_bin_e.sum(dim=-1, keepdim=True) + 1e-8)
            p_lin = p_lin + p_lin_e * w_e
            log_1m_p_exist = log_1m_p_exist - r_bin_e * w_e

        bin_valid = batch["bin_valid"].unsqueeze(1)
        p_lin = p_lin * bin_valid
        p_lin = p_lin / (p_lin.sum(dim=-1, keepdim=True) + 1e-8) * bin_valid

        sqrt_raw = (torch.sqrt(p_lin + 1e-8) - 1e-4).clamp(min=0.0) * bin_valid
        p_sqrt = sqrt_raw / (sqrt_raw.sum(dim=-1, keepdim=True) + 1e-8) * bin_valid

        p_exist = (-torch.expm1(log_1m_p_exist.clamp(min=-30.0))).clamp(
            0.0, 1.0 - 1e-7
        ) * bin_valid

        prec_idx = (
            batch["prec_bin_idx"].clamp(0, max_p - 1).view(b, 1, 1).expand(b, s, 1)
        )
        p_0 = p_lin.gather(2, prec_idx).squeeze(-1)

        return {
            "p_lin": p_lin,
            "p_sqrt": p_sqrt,
            "p_exist": p_exist,
            "log_1m_p_exist": log_1m_p_exist,
            "p_0": p_0,
        }

    def forward(
        self,
        batch: dict,
        ce_vals: torch.Tensor,
        ce_weights: torch.Tensor,
        freeze_channel_c: bool = False,
    ) -> dict[str, torch.Tensor]:
        mol_global, nodes, edges = self.encode_candidates(
            batch["atoms"],
            batch["charges"],
            batch["bonds"],
            batch["hydrogens"],
            batch["atom_exact_masses"],
            batch["atom_mask"],
        )
        ab_params, c_params = self.predict_condition_params(
            mol_global, nodes, edges, batch, freeze_channel_c=freeze_channel_c
        )
        out = self.evaluate_energies(
            ab_params,
            c_params,
            batch,
            ce_vals,
            ce_weights,
            use_channel_c=not freeze_channel_c,
        )
        out["c_amp"] = c_params["amp"]
        return out
