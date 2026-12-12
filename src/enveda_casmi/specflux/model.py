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
    ChannelCVocab,
)

TOP_C_FRAGS_DEFAULT = 2048
TOP_C_NLS_DEFAULT = 1024
MISSING_CE_GRID_CID = (15.0, 25.0, 35.0, 50.0, 65.0)
MISSING_CE_GRID_EAD = (12.0, 16.0, 24.0)
ATTN_MASK_VAL = -1e4


class SpecFluxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    graph_weights: Path = Field(
        default=Path(
            "outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt"
        ),
        description="Pretrained GraphEncoder checkpoint",
    )
    split_layer: int = Field(default=4, gt=0, lt=6)
    xattn_layers: int = Field(default=3, gt=0)
    frag_dim: int = Field(default=256, gt=0)
    frag_layers: int = Field(default=3, gt=0)
    frag_heads: int = Field(default=8, gt=0)
    frag_ffn_dim: int = Field(default=512, gt=0)
    ce_dim: int = Field(default=128, gt=0)
    ce_basis_rank: int = Field(default=6, gt=0)
    ce_frag_dim: int = Field(default=64, gt=0)
    vocab_c_size: int = Field(default=TOP_C_FRAGS_DEFAULT + TOP_C_NLS_DEFAULT, gt=0)
    c_pre_dim: int = Field(default=64, gt=0)
    c_dim: int = Field(default=128, gt=0)
    c_top_k: int = Field(default=256, gt=0)
    c_heads: int = Field(default=4, gt=0)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    grad_checkpointing: bool = Field(default=False)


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
    def __init__(
        self,
        graph_cfg: GraphEncoderConfig,
        split_layer: int = 4,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        self.encoder = GraphEncoder(graph_cfg)
        self.split_layer = int(split_layer)
        dim = graph_cfg.dim
        edge_dim = graph_cfg.edge_dim
        n_upper = max(1, len(self.encoder.layers) - self.split_layer)
        self.atom_ext = nn.Embedding(NUM_ELEMENTS, dim)
        self.charge_emb = nn.Embedding(NUM_CHARGES, dim)
        nn.init.zeros_(self.charge_emb.weight)

        cond_in = NUM_ADDUCTS + NUM_ACTIVATIONS + NUM_INSTRUMENTS
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_in, 128),
            nn.SiLU(),
            nn.Linear(128, dim),
            nn.SiLU(),
        )
        self.cond_node_mod = nn.ModuleList(
            nn.Linear(dim, 2 * dim) for _ in range(n_upper)
        )
        self.cond_edge_mod = nn.ModuleList(
            nn.Linear(dim, 2 * edge_dim) for _ in range(n_upper)
        )
        self.cond_glob_mod = nn.ModuleList(
            nn.Linear(dim, 2 * dim) for _ in range(n_upper)
        )
        for mod_list in (self.cond_node_mod, self.cond_edge_mod, self.cond_glob_mod):
            for mod in mod_list:
                nn.init.zeros_(mod.weight)
                nn.init.zeros_(mod.bias)
        self.alpha_head = nn.Linear(dim, 1, bias=False)
        self.global_proj = nn.Linear(3 * dim, dim)
        self.grad_checkpointing = grad_checkpointing

    @classmethod
    def from_pretrained(
        cls, path: Path, split_layer: int = 4, grad_checkpointing: bool = True
    ) -> "SpecFluxBackbone":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        cfg = GraphEncoderConfig.model_validate(saved["config"])
        backbone = cls(
            cfg, split_layer=split_layer, grad_checkpointing=grad_checkpointing
        )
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

        for layer in enc.layers[: self.split_layer]:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                nodes, edges, globals_ = checkpoint(
                    layer, nodes, edges, globals_, mask, use_reentrant=False
                )
            else:
                nodes, edges, globals_ = layer(nodes, edges, globals_, mask)
        return globals_, nodes, edges

    def encode_conditioned(
        self,
        globals_lower: torch.Tensor,
        nodes_lower: torch.Tensor,
        edges_lower: torch.Tensor,
        adduct_id: torch.Tensor,
        activation_id: torch.Tensor,
        instrument_id: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        enc = self.encoder
        mask = atom_mask
        node_mask = mask.unsqueeze(-1)
        pairs = (mask.unsqueeze(1) & mask.unsqueeze(2)).unsqueeze(-1)
        cond_vec = torch.cat(
            [
                F.one_hot(adduct_id, NUM_ADDUCTS),
                F.one_hot(activation_id, NUM_ACTIVATIONS),
                F.one_hot(instrument_id, NUM_INSTRUMENTS),
            ],
            dim=-1,
        ).to(nodes_lower.dtype)
        cond = self.cond_proj(cond_vec)

        nodes = nodes_lower * node_mask
        edges = edges_lower * pairs
        globals_ = globals_lower
        for idx, layer in enumerate(enc.layers[self.split_layer :]):
            n_sc, n_sh = self.cond_node_mod[idx](cond).unsqueeze(1).chunk(2, dim=-1)
            e_sc, e_sh = self.cond_edge_mod[idx](cond)[:, None, None, :].chunk(
                2, dim=-1
            )
            g_sc, g_sh = self.cond_glob_mod[idx](cond).chunk(2, dim=-1)
            nodes = (nodes * (1.0 + n_sc) + n_sh) * node_mask
            edges = (edges * (1.0 + e_sc) + e_sh) * pairs
            globals_ = globals_ * (1.0 + g_sc) + g_sh
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                nodes, edges, globals_ = checkpoint(
                    layer, nodes, edges, globals_, mask, use_reentrant=False
                )
            else:
                nodes, edges, globals_ = layer(nodes, edges, globals_, mask)

        node_sum = summarise(nodes.float(), node_mask).to(globals_.dtype)
        edge_sum = summarise(edges.float(), pairs).to(globals_.dtype)
        mol_global = enc.readout_norm(
            enc.readout(torch.cat([globals_, node_sum, edge_sum], dim=-1))
        )
        alpha_logits = self.alpha_head(nodes).squeeze(-1).float()
        alpha_logits = alpha_logits.masked_fill(~mask, ATTN_MASK_VAL)
        alpha = torch.softmax(alpha_logits, dim=-1) * mask.float()
        h_charge = (nodes * alpha.unsqueeze(-1).to(nodes.dtype)).sum(dim=1)
        g_cf = self.global_proj(torch.cat([mol_global, h_charge, cond], dim=-1))
        return mol_global, nodes, edges, alpha, h_charge, g_cf, cond


class FormulaEmbedder(nn.Module):
    def __init__(self, frag_dim: int):
        super().__init__()
        self.register_buffer(
            "scales",
            torch.tensor(
                [60.0, 40.0, 10.0, 20.0, 6.0, 4.0, 4.0, 4.0, 4.0, 4.0],
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.net = nn.Sequential(
            nn.Linear(83, frag_dim),
            nn.GELU(),
            nn.Linear(frag_dim, frag_dim),
        )

    def _encode_counts(self, counts: torch.Tensor) -> torch.Tensor:
        c = counts.float()
        non_empty = (c.sum(dim=-1) > 0.0).float()
        dbe = (
            (
                2.0 * c[..., 1]
                + 2.0
                + c[..., 2]
                + c[..., 5]
                - c[..., 0]
                - c[..., 4]
                - c[..., 7]
                - c[..., 8]
                - c[..., 9]
            )
            / 20.0
            * non_empty
        )
        return torch.cat(
            [
                torch.log1p(c.clamp(min=0.0)),
                c / self.scales,
                (c == 0.0).float(),
                torch.remainder(c.round(), 2.0),
                dbe.unsqueeze(-1),
            ],
            dim=-1,
        )

    def forward(
        self,
        frag_formula: torch.Tensor,
        comp_formula: torch.Tensor,
        frag_has_other: torch.Tensor,
    ) -> torch.Tensor:
        dtype = self.net[0].weight.dtype
        feats = torch.cat(
            [
                self._encode_counts(frag_formula),
                self._encode_counts(comp_formula),
                frag_has_other.float().unsqueeze(-1),
            ],
            dim=-1,
        ).to(dtype)
        return self.net(feats)


class FragInit(nn.Module):
    def __init__(self, graph_dim: int, edge_dim: int, frag_dim: int):
        super().__init__()
        self.formula_embedder = FormulaEmbedder(frag_dim)
        in_dim = 4 * graph_dim + 2 * edge_dim + FRAG_SCALARS_DIM + frag_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, frag_dim),
            nn.LayerNorm(frag_dim),
        )

    def forward(
        self,
        nodes: torch.Tensor,
        alpha: torch.Tensor,
        edges: torch.Tensor,
        g_cf: torch.Tensor,
        frag_members: torch.Tensor,
        frag_cuts: torch.Tensor,
        frag_scalars: torch.Tensor,
        frag_formula: torch.Tensor,
        comp_formula: torch.Tensor,
        frag_has_other: torch.Tensor,
        atom_mask: torch.Tensor,
        frag_mask: torch.Tensor,
    ) -> torch.Tensor:
        dtype = nodes.dtype
        mem = frag_members.to(dtype)
        n_s = mem.sum(dim=-1, keepdim=True).clamp(min=1.0)
        comp = (atom_mask.unsqueeze(1).to(dtype) - mem).clamp(min=0.0)
        n_c = comp.sum(dim=-1, keepdim=True).clamp(min=1.0)

        mean_s = torch.bmm(mem, nodes) / n_s
        h_alpha = nodes * alpha.unsqueeze(-1).to(dtype)
        charge_s = torch.bmm(mem, h_alpha)
        mean_c = torch.bmm(comp, nodes) / n_c

        b_idx = torch.arange(edges.shape[0], device=edges.device)[:, None, None]
        cut_valid = (frag_cuts[..., 0] >= 0) & (frag_cuts[..., 1] >= 0)
        c0 = frag_cuts[..., 0].clamp(min=0)
        c1 = frag_cuts[..., 1].clamp(min=0)
        cut_edges = edges[b_idx, c0, c1] * cut_valid.unsqueeze(-1).to(dtype)
        e_sum = cut_edges.sum(dim=2)
        n_cuts = cut_valid.sum(dim=2, keepdim=True).clamp(min=1).to(dtype)
        e_mean = e_sum / n_cuts
        e_disp = (
            (cut_edges - e_mean.unsqueeze(2)).abs() * cut_valid.unsqueeze(-1).to(dtype)
        ).sum(dim=2) / n_cuts
        edge_feats = torch.cat([e_sum, e_disp], dim=-1)

        form_emb = self.formula_embedder(frag_formula, comp_formula, frag_has_other)
        g_exp = g_cf.unsqueeze(1).expand(-1, frag_members.shape[1], -1)
        combined = torch.cat(
            [
                mean_s,
                charge_s,
                mean_c,
                edge_feats,
                frag_scalars.to(dtype),
                g_exp,
                form_emb,
            ],
            dim=-1,
        )
        return self.proj(combined) * frag_mask.unsqueeze(-1)


class DualMaskFragCrossAttnLayer(nn.Module):
    def __init__(
        self,
        frag_dim: int,
        graph_dim: int,
        heads: int,
        ffn_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = frag_dim // heads
        self.norm_q = nn.LayerNorm(frag_dim)
        self.norm_kv = nn.LayerNorm(graph_dim)
        self.q_proj = nn.Linear(frag_dim, frag_dim)
        self.k_proj = nn.Linear(graph_dim, frag_dim)
        self.v_proj = nn.Linear(graph_dim, frag_dim)
        self.out_proj = nn.Linear(frag_dim, frag_dim)
        self.norm2 = nn.LayerNorm(frag_dim)
        self.ffn = nn.Sequential(
            nn.Linear(frag_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, frag_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        nodes: torch.Tensor,
        dual_mask: torch.Tensor,
        frag_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, f, d = x.shape
        n = nodes.shape[1]
        q = (
            self.q_proj(self.norm_q(x))
            .view(b, f, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        kv_in = self.norm_kv(nodes)
        k = self.k_proj(kv_in).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        attended = (
            F.scaled_dot_product_attention(q, k, v, attn_mask=dual_mask, dropout_p=0.0)
            .transpose(1, 2)
            .reshape(b, f, d)
        )
        x = x + self.dropout(self.out_proj(attended))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x * frag_mask.unsqueeze(-1)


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
        q, k, v = (
            self.qkv(h_in)
            .view(b, f, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(dim=0)
        )
        attn_mask = torch.zeros(
            (b, 1, 1, f), dtype=q.dtype, device=q.device
        ).masked_fill(~mask.view(b, 1, 1, f), ATTN_MASK_VAL)
        attended = (
            F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
            .transpose(1, 2)
            .reshape(b, f, d)
        )
        x = x + self.dropout(self.out_proj(attended))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x * mask.unsqueeze(-1)


class ChannelABHead(nn.Module):
    def __init__(
        self,
        graph_dim: int,
        frag_dim: int,
        ce_basis_rank: int = 6,
        ce_frag_dim: int = 64,
    ):
        super().__init__()
        self.ce_basis_rank = int(ce_basis_rank)
        self.ce_frag_dim = int(ce_frag_dim)
        self.nl_emb = nn.Embedding(NUM_NL_SLOTS, frag_dim)
        self.cond_proj = nn.Linear(graph_dim, frag_dim)
        self.nl_gate = nn.Linear(frag_dim, 1)
        self.nl_comp_in = nn.Linear(2 * frag_dim, 128)
        self.nl_comp_out = nn.Linear(128, frag_dim)
        nn.init.normal_(self.nl_comp_out.weight, std=0.01)
        nn.init.zeros_(self.nl_comp_out.bias)
        self.prec_head = nn.Sequential(
            nn.Linear(2 * frag_dim + graph_dim, 128),
            nn.GELU(),
            nn.Linear(128, 4),
        )
        self.base_mlp = nn.Sequential(
            nn.Linear(frag_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1 + MAX_CARRIERS + NUM_DH),
        )
        self.basis_proj = nn.Linear(frag_dim, self.ce_basis_rank * self.ce_frag_dim)
        with torch.no_grad():
            self.prec_head[-1].bias[0] = 1.0
            self.prec_head[-1].bias[3] = 0.0
            self.base_mlp[-1].bias[0] = 0.0

    def forward(
        self,
        frag_states: torch.Tensor,
        g_cf: torch.Tensor,
        cond: torch.Tensor,
        active_frag_idx: torch.Tensor,
        active_nl_idx: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, k_act = active_frag_idx.shape
        num_frags = frag_states.shape[1]
        gathered = frag_states.gather(
            1, active_frag_idx.unsqueeze(-1).expand(-1, -1, frag_states.shape[-1])
        )
        h = gathered + self.nl_emb(active_nl_idx) + self.cond_proj(cond).unsqueeze(1)
        act_m = active_mask.unsqueeze(-1).to(h.dtype)
        gate = torch.sigmoid(self.nl_gate(h)) * act_m
        idx_exp = active_frag_idx.unsqueeze(-1).expand_as(h)
        pool_num = torch.zeros(
            (b, num_frags, h.shape[-1]), dtype=torch.float32, device=h.device
        )
        pool_den = torch.zeros((b, num_frags, 1), dtype=torch.float32, device=h.device)
        pool_num.scatter_add_(1, idx_exp, (gate * h).float())
        pool_den.scatter_add_(1, active_frag_idx.unsqueeze(-1), gate.float())
        pool = (pool_num / pool_den.clamp(min=1e-6)).to(h.dtype)
        ctx = pool.gather(1, idx_exp)
        h = (
            h
            + self.nl_comp_out(F.gelu(self.nl_comp_in(torch.cat([h, ctx], dim=-1))))
            * act_m
        )

        prec_raw = self.prec_head(
            torch.cat([frag_states[:, 0], pool[:, 0], g_cf], dim=-1)
        ).float()
        a0 = prec_raw[:, 0].clamp(-6.0, 6.0)
        u50_0 = 1.2 * torch.sigmoid(prec_raw[:, 1])
        beta0 = 2.0 + 18.0 * torch.sigmoid(prec_raw[:, 2])
        a0_miss = prec_raw[:, 3].clamp(-6.0, 6.0)

        base_out = self.base_mlp(h).float()
        h_basis = self.basis_proj(h).view(
            b, k_act, self.ce_basis_rank, self.ce_frag_dim
        )
        return {
            "a0": a0,
            "u50_0": u50_0,
            "beta0": beta0,
            "a0_miss": a0_miss,
            "log_amp_base": base_out[..., 0],
            "car_base": base_out[..., 1 : 1 + MAX_CARRIERS],
            "dh_base": base_out[..., 1 + MAX_CARRIERS :],
            "h_basis": h_basis,
        }


class ChannelCHead(nn.Module):
    def __init__(
        self,
        graph_dim: int,
        vocab_size: int,
        c_pre_dim: int = 64,
        c_dim: int = 128,
        c_top_k: int = 256,
        c_heads: int = 4,
        dropout: float = 0.05,
        ce_basis_rank: int = 6,
    ):
        super().__init__()
        self.c_dim = int(c_dim)
        self.c_top_k = int(c_top_k)
        self.c_heads = int(c_heads)
        self.head_dim = self.c_dim // self.c_heads
        self.ce_basis_rank = int(ce_basis_rank)

        self.register_buffer(
            "vocab_formulas",
            torch.zeros(vocab_size, 10, dtype=torch.float32),
        )
        self.register_buffer(
            "vocab_is_nl",
            torch.zeros(vocab_size, dtype=torch.bool),
        )

        self.pre_query = nn.Sequential(
            nn.Linear(3 * graph_dim, c_pre_dim * 2),
            nn.GELU(),
            nn.Linear(c_pre_dim * 2, c_pre_dim),
        )
        self.vocab_emb = nn.Embedding(vocab_size, c_pre_dim)
        self.vocab_bias = nn.Embedding(vocab_size, 1)

        self.c_formula_embedder = FormulaEmbedder(c_dim)
        self.c_id_emb = nn.Embedding(vocab_size, c_dim)
        self.c_cond_proj = nn.Linear(3 * graph_dim, c_dim)

        self.norm_q = nn.LayerNorm(c_dim)
        self.norm_kv = nn.LayerNorm(graph_dim)
        self.q_proj = nn.Linear(c_dim, c_dim)
        self.k_proj = nn.Linear(graph_dim, c_dim)
        self.v_proj = nn.Linear(graph_dim, c_dim)
        self.out_proj = nn.Linear(c_dim, c_dim)
        self.norm2 = nn.LayerNorm(c_dim)
        self.ffn = nn.Sequential(
            nn.Linear(c_dim, 2 * c_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * c_dim, c_dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.delta_head = nn.Linear(c_dim, 1)
        self.basis_head = nn.Linear(c_dim, ce_basis_rank)

        nn.init.normal_(self.vocab_emb.weight, std=0.02)
        nn.init.constant_(self.vocab_bias.weight, -3.5)
        nn.init.normal_(self.c_id_emb.weight, std=0.02)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.normal_(self.basis_head.weight, std=0.02)
        nn.init.zeros_(self.basis_head.bias)

    def set_vocab(self, vocab_c: ChannelCVocab) -> None:
        v_max = self.vocab_formulas.shape[0]
        n_f = min(vocab_c.num_frags, v_max)
        n_n = min(vocab_c.num_nls, max(0, v_max - n_f))
        with torch.no_grad():
            self.vocab_formulas.zero_()
            self.vocab_is_nl.zero_()
            if n_f > 0:
                self.vocab_formulas[:n_f].copy_(
                    torch.from_numpy(vocab_c.frag_formulas[:n_f]).float()
                )
            if n_n > 0:
                self.vocab_formulas[n_f : n_f + n_n].copy_(
                    torch.from_numpy(vocab_c.nl_formulas[:n_n]).float()
                )
                self.vocab_is_nl[n_f : n_f + n_n] = True

    def forward(
        self,
        nodes: torch.Tensor,
        atom_mask: torch.Tensor,
        g_cf: torch.Tensor,
        h_charge: torch.Tensor,
        cond: torch.Tensor,
        c_vocab_idx: torch.Tensor,
        c_scatter_idx: torch.Tensor,
        c_valid_mask: torch.Tensor,
        eff_parent_formula: torch.Tensor,
        parent_has_other: torch.Tensor,
        gt_c_hit: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, c_max = c_vocab_idx.shape
        cond_all = torch.cat([g_cf, h_charge, cond], dim=-1)
        q_pre = self.pre_query(cond_all)
        v_pre = self.vocab_emb(c_vocab_idx)
        b_pre = self.vocab_bias(c_vocab_idx).squeeze(-1)
        s_pre = (
            (q_pre.unsqueeze(1) * v_pre).sum(dim=-1).float() + b_pre.float()
        ).masked_fill(~c_valid_mask, -60.0)

        k_sel = min(self.c_top_k, c_max)
        sel_score = torch.where(c_valid_mask, s_pre.detach(), -1e9)
        if gt_c_hit is not None:
            sel_score = torch.where(c_valid_mask & gt_c_hit, sel_score + 1e3, sel_score)
        sel_pos = torch.topk(sel_score, k=k_sel, dim=-1).indices
        sel_vocab = c_vocab_idx.gather(1, sel_pos)
        sel_scatter = c_scatter_idx.gather(1, sel_pos)
        sel_valid = c_valid_mask.gather(1, sel_pos)
        sel_s_pre = s_pre.gather(1, sel_pos)

        v_form = self.vocab_formulas[sel_vocab]
        is_nl = self.vocab_is_nl[sel_vocab].unsqueeze(-1)
        ep = eff_parent_formula.unsqueeze(1).float()
        ep_minus_v = (ep - v_form).clamp(min=0.0)
        c_form = torch.where(is_nl, ep_minus_v, v_form)
        c_comp = torch.where(is_nl, v_form, ep_minus_v)
        m_sel_f = sel_valid.unsqueeze(-1).float()
        c_form = c_form * m_sel_f
        c_comp = c_comp * m_sel_f
        p_other = parent_has_other.view(b, 1).expand(b, k_sel) * sel_valid.float()

        c_tok = (
            self.c_formula_embedder(c_form, c_comp, p_other).to(nodes.dtype)
            + self.c_id_emb(sel_vocab).to(nodes.dtype)
            + self.c_cond_proj(cond_all).to(nodes.dtype).unsqueeze(1)
        )

        n_atoms = nodes.shape[1]
        q_in = self.norm_q(c_tok)
        kv_in = self.norm_kv(nodes)
        q = (
            self.q_proj(q_in)
            .view(b, k_sel, self.c_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(kv_in)
            .view(b, n_atoms, self.c_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kv_in)
            .view(b, n_atoms, self.c_heads, self.head_dim)
            .transpose(1, 2)
        )
        attn_mask = torch.zeros(
            (b, 1, 1, n_atoms), dtype=q.dtype, device=nodes.device
        ).masked_fill(~atom_mask.view(b, 1, 1, n_atoms), ATTN_MASK_VAL)
        attended = (
            F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
            .transpose(1, 2)
            .reshape(b, k_sel, self.c_dim)
        )
        c_tok = c_tok + self.dropout(self.out_proj(attended))
        c_tok = c_tok + self.dropout(self.ffn(self.norm2(c_tok)))
        c_tok = c_tok * sel_valid.unsqueeze(-1).to(c_tok.dtype)

        log_amp_base = (
            sel_s_pre + self.delta_head(c_tok).squeeze(-1).float()
        ).masked_fill(~sel_valid, -60.0)
        c_basis = self.basis_head(c_tok) * sel_valid.unsqueeze(-1).to(c_tok.dtype)
        return {
            "log_amp_base": log_amp_base,
            "c_basis": c_basis,
            "c_scatter_idx": sel_scatter,
            "c_valid_mask": sel_valid,
            "pre_logits": s_pre,
        }


class EnergyEncoder(nn.Module):
    def __init__(
        self,
        ce_dim: int = 128,
        ce_basis_rank: int = 6,
        ce_frag_dim: int = 64,
    ):
        super().__init__()
        self.register_buffer(
            "freqs",
            torch.tensor([0.5, 1.0, 2.0, 4.0, 6.0, 8.0], dtype=torch.float32),
            persistent=False,
        )
        in_dim = 14 + NUM_ACTIVATIONS + NUM_INSTRUMENTS
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, ce_dim),
            nn.SiLU(),
            nn.Linear(ce_dim, ce_dim),
            nn.SiLU(),
        )
        self.missing_mlp = nn.Sequential(
            nn.Linear(NUM_ACTIVATIONS + NUM_INSTRUMENTS, ce_dim),
            nn.SiLU(),
            nn.Linear(ce_dim, ce_dim),
            nn.SiLU(),
        )
        self.ab_weights = nn.Linear(ce_dim, ce_basis_rank)
        self.ab_film = nn.Linear(ce_dim, 2 * ce_frag_dim)
        self.ab_head = nn.Linear(ce_frag_dim, 1 + MAX_CARRIERS + NUM_DH)
        self.c_weights = nn.Linear(ce_dim, ce_basis_rank)
        nn.init.zeros_(self.ab_film.weight)
        nn.init.zeros_(self.ab_film.bias)
        nn.init.normal_(self.ab_head.weight, std=0.01)
        nn.init.zeros_(self.ab_head.bias)
        nn.init.normal_(self.c_weights.weight, std=0.02)
        nn.init.zeros_(self.c_weights.bias)

    def forward(
        self,
        ce_vals: torch.Tensor,
        activation_id: torch.Tensor,
        instrument_id: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        b, s, e_steps = ce_vals.shape
        ce_is_missing = ce_vals < 0.0
        u_base = normalize_collision_energy(
            ce_vals.float().clamp(min=0.0), activation_id
        )
        phases = u_base.unsqueeze(-1) * self.freqs
        act_oh = (
            F.one_hot(activation_id.long(), NUM_ACTIVATIONS)
            .float()
            .view(b, 1, 1, NUM_ACTIVATIONS)
            .expand(b, s, e_steps, NUM_ACTIVATIONS)
        )
        inst_oh = (
            F.one_hot(instrument_id.long(), NUM_INSTRUMENTS)
            .float()
            .view(b, 1, 1, NUM_INSTRUMENTS)
            .expand(b, s, e_steps, NUM_INSTRUMENTS)
        )
        dtype = self.mlp[0].weight.dtype
        feats = torch.cat(
            [
                torch.sin(phases),
                torch.cos(phases),
                u_base.unsqueeze(-1),
                (u_base * u_base).unsqueeze(-1),
                act_oh,
                inst_oh,
            ],
            dim=-1,
        ).to(dtype)
        miss_feats = torch.cat([act_oh, inst_oh], dim=-1).to(dtype)
        z_known = self.mlp(feats)
        z_miss = self.missing_mlp(miss_feats)
        z = torch.where(ce_is_missing.unsqueeze(-1), z_miss, z_known)
        w_ab = self.ab_weights(z)
        gamma_ab, beta_ab = self.ab_film(z).chunk(2, dim=-1)
        w_c = self.c_weights(z)
        return u_base, ce_is_missing, w_ab, gamma_ab, beta_ab, w_c


def normalize_collision_energy(
    ce_ev: torch.Tensor, activation_id: torch.Tensor
) -> torch.Tensor:
    is_ead = (activation_id == 1).view(-1, *([1] * (ce_ev.dim() - 1)))
    u_cid = ce_ev.clamp(0.0, 120.0) / 100.0
    u_ead = ce_ev.clamp(0.0, 40.0) / 30.0
    return torch.where(is_ead, u_ead, u_cid)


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
                config.graph_weights,
                split_layer=config.split_layer,
                grad_checkpointing=config.grad_checkpointing,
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
                g_cfg,
                split_layer=config.split_layer,
                grad_checkpointing=config.grad_checkpointing,
            )
            del self.backbone.encoder.atom
        g_dim = self.backbone.encoder.config.dim
        e_dim = self.backbone.encoder.config.edge_dim

        self.frag_init = FragInit(g_dim, e_dim, config.frag_dim)
        self.cut_in_bias = nn.Parameter(torch.zeros(config.frag_heads))
        self.cut_out_bias = nn.Parameter(
            torch.zeros(config.frag_heads - config.frag_heads // 2)
        )
        self.frag_xattn = nn.ModuleList(
            DualMaskFragCrossAttnLayer(
                config.frag_dim,
                g_dim,
                config.frag_heads,
                config.frag_ffn_dim,
                config.dropout,
            )
            for _ in range(config.xattn_layers)
        )
        self.frag_transformer = nn.ModuleList(
            FragSetTransformerLayer(
                config.frag_dim, config.frag_heads, config.frag_ffn_dim, config.dropout
            )
            for _ in range(config.frag_layers)
        )
        self.channel_ab = ChannelABHead(
            g_dim, config.frag_dim, config.ce_basis_rank, config.ce_frag_dim
        )
        self.channel_c = ChannelCHead(
            g_dim,
            config.vocab_c_size,
            config.c_pre_dim,
            config.c_dim,
            config.c_top_k,
            config.c_heads,
            config.dropout,
            config.ce_basis_rank,
        )
        self.energy_enc = EnergyEncoder(
            config.ce_dim, config.ce_basis_rank, config.ce_frag_dim
        )

    def set_channel_c_vocab(self, vocab_c: ChannelCVocab | None) -> None:
        if vocab_c is not None:
            self.channel_c.set_vocab(vocab_c)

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

    def _build_dual_mask(
        self,
        frag_members: torch.Tensor,
        frag_cuts: torch.Tensor,
        atom_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        b_sz, f_sz, n_sz = frag_members.shape
        atom_valid = atom_mask.unsqueeze(1)
        mem_b = (frag_members > 0.5) & atom_valid
        has_mem = mem_b.any(dim=-1, keepdim=True)
        mask_s = torch.where(has_mem, mem_b, atom_valid.expand(-1, f_sz, -1))

        c_atoms = frag_cuts.reshape(b_sz, f_sz, -1)
        buf = torch.zeros(
            (b_sz, f_sz, n_sz + 1), dtype=torch.bool, device=frag_members.device
        )
        idx = torch.where(c_atoms >= 0, c_atoms, n_sz)
        buf.scatter_(2, idx, True)
        cut_mask = buf[..., :n_sz] & atom_valid

        comp_b = ((~mem_b) | cut_mask) & atom_valid
        has_comp = comp_b.any(dim=-1, keepdim=True)
        mask_c = torch.where(has_comp, comp_b, atom_valid.expand(-1, f_sz, -1))

        h_s = self.config.frag_heads // 2
        h_c = self.config.frag_heads - h_s
        allow = torch.cat(
            [
                mask_s.unsqueeze(1).expand(-1, h_s, -1, -1),
                mask_c.unsqueeze(1).expand(-1, h_c, -1, -1),
            ],
            dim=1,
        )
        cut_in_s = (cut_mask & mem_b).unsqueeze(1)
        cut_out_c = (cut_mask & (~mem_b)).unsqueeze(1)
        out_bias = torch.cat(
            [
                torch.zeros(h_s, dtype=dtype, device=frag_members.device),
                self.cut_out_bias.to(dtype),
            ],
            dim=0,
        )
        bias = self.cut_in_bias.to(dtype).view(1, -1, 1, 1) * cut_in_s.to(
            dtype
        ) + out_bias.view(1, -1, 1, 1) * cut_out_c.to(dtype)
        return bias.masked_fill(~allow, ATTN_MASK_VAL)

    def predict_condition_params(
        self,
        globals_lower: torch.Tensor,
        nodes_lower: torch.Tensor,
        edges_lower: torch.Tensor,
        batch: dict,
        freeze_channel_c: bool = False,
        gt_c_hit: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        _, nodes, edges, alpha, h_charge, g_cf, cond = self.backbone.encode_conditioned(
            globals_lower,
            nodes_lower,
            edges_lower,
            batch["adduct_id"],
            batch["activation_id"],
            batch["instrument_id"],
            batch["atom_mask"],
        )
        frag_states = self.frag_init(
            nodes,
            alpha,
            edges,
            g_cf,
            batch["frag_members"],
            batch["frag_cuts"],
            batch["frag_scalars"],
            batch["frag_formula"],
            batch["comp_formula"],
            batch["frag_has_other"],
            batch["atom_mask"],
            batch["frag_mask"],
        )
        dual_mask = self._build_dual_mask(
            batch["frag_members"], batch["frag_cuts"], batch["atom_mask"], g_cf.dtype
        )
        for layer in self.frag_xattn:
            if (
                self.config.grad_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                frag_states = checkpoint(
                    layer,
                    frag_states,
                    nodes,
                    dual_mask,
                    batch["frag_mask"],
                    use_reentrant=False,
                )
            else:
                frag_states = layer(frag_states, nodes, dual_mask, batch["frag_mask"])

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
        )
        if freeze_channel_c:
            c_idx = batch["c_vocab_idx"]
            k_sel = min(self.config.c_top_k, c_idx.shape[1])
            c_params = {
                "log_amp_base": torch.full(
                    (c_idx.shape[0], k_sel),
                    -60.0,
                    dtype=torch.float32,
                    device=frag_states.device,
                ),
                "c_basis": torch.zeros(
                    (c_idx.shape[0], k_sel, self.config.ce_basis_rank),
                    dtype=frag_states.dtype,
                    device=frag_states.device,
                ),
                "c_scatter_idx": batch["c_scatter_idx"][:, :k_sel],
                "c_valid_mask": torch.zeros(
                    (c_idx.shape[0], k_sel),
                    dtype=torch.bool,
                    device=frag_states.device,
                ),
                "pre_logits": None,
            }
        else:
            c_params = self.channel_c(
                nodes,
                batch["atom_mask"],
                g_cf,
                h_charge,
                cond,
                batch["c_vocab_idx"],
                batch["c_scatter_idx"],
                batch["c_valid_mask"],
                batch["eff_parent_formula"],
                batch["parent_has_other"],
                gt_c_hit=gt_c_hit,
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
        k_act = ab_params["log_amp_base"].shape[1]
        max_p = int(batch["max_p"])
        device = ce_vals.device
        u_base, ce_is_missing, w_ab, gamma_ab, beta_ab, w_c = self.energy_enc(
            ce_vals, batch["activation_id"], batch["instrument_id"]
        )
        w_all = ce_weights.float()

        active_mask = batch["active_mask"]
        frag_active = active_mask & (~batch["active_is_prec"])
        ab_valid_mask = batch["ab_valid_mask"]
        frag_ab_valid = ab_valid_mask & (~batch["active_is_prec"][..., None, None])
        frag_ab_valid_exp = frag_ab_valid.unsqueeze(1)
        car_valid_exp = frag_ab_valid.any(dim=-1).unsqueeze(1)
        idx_ab = batch["ab_scatter_idx"].reshape(b, 1, -1).expand(b, s, -1)
        prec_idx_e = (
            batch["prec_bin_idx"].clamp(0, max_p - 1).view(b, 1, 1).expand(b, s, 1)
        )

        p0_known = torch.sigmoid(
            ab_params["a0"].view(b, 1, 1)
            - ab_params["beta0"].view(b, 1, 1)
            * (u_base - ab_params["u50_0"].view(b, 1, 1))
        )
        p0_miss = torch.sigmoid(ab_params["a0_miss"]).view(b, 1, 1).expand_as(u_base)
        p0_all = torch.where(ce_is_missing, p0_miss, p0_known)

        h_basis = ab_params["h_basis"]
        r_ce = self.config.ce_basis_rank
        d_ce = self.config.ce_frag_dim
        h_basis_t = h_basis.permute(0, 2, 1, 3).contiguous().view(b, r_ce, k_act * d_ce)
        log_amp_base = ab_params["log_amp_base"]
        car_base = ab_params["car_base"]
        dh_base = ab_params["dh_base"]

        if use_channel_c:
            c_valid = c_params["c_valid_mask"]
            idx_c = c_params["c_scatter_idx"].view(b, 1, -1).expand(b, s, -1)
            c_log_base = c_params["log_amp_base"]
            c_basis_t = c_params["c_basis"].transpose(1, 2).contiguous()

        p_lin = torch.zeros((b, s, max_p), dtype=torch.float32, device=device)
        p_lin_c = torch.zeros((b, s, max_p), dtype=torch.float32, device=device)
        for e_idx in range(e_steps):
            w_ab_e = w_ab[:, :, e_idx].to(h_basis_t.dtype)
            gamma_e = gamma_ab[:, :, e_idx].to(h_basis_t.dtype).unsqueeze(2)
            beta_e = beta_ab[:, :, e_idx].to(h_basis_t.dtype).unsqueeze(2)
            h_e = torch.bmm(w_ab_e, h_basis_t).view(b, s, k_act, d_ce)
            h_e = F.silu(h_e * (1.0 + gamma_e) + beta_e)
            ce_out = self.energy_enc.ab_head(h_e).float()

            log_amp_e = (
                log_amp_base.unsqueeze(1) + 3.0 * torch.tanh(ce_out[..., 0])
            ).clamp(-12.0, 6.0)
            log_g_ab_e = (2.0 * log_amp_e).masked_fill(~frag_active.unsqueeze(1), -60.0)

            car_logits_e = (
                car_base.unsqueeze(1) + ce_out[..., 1 : 1 + MAX_CARRIERS]
            ).masked_fill(~car_valid_exp, ATTN_MASK_VAL)
            log_p_car_e = F.log_softmax(car_logits_e, dim=-1)

            dh_logits_e = (
                (dh_base.unsqueeze(1) + ce_out[..., 1 + MAX_CARRIERS :])
                .unsqueeze(3)
                .expand(b, s, k_act, MAX_CARRIERS, NUM_DH)
                .masked_fill(~frag_ab_valid_exp, ATTN_MASK_VAL)
            )
            log_p_dh_e = F.log_softmax(dh_logits_e, dim=-1)

            log_ion_e = (
                log_g_ab_e[:, :, :, None, None] + log_p_car_e.unsqueeze(-1) + log_p_dh_e
            ).masked_fill(~frag_ab_valid_exp, -60.0)
            max_log_e = log_ion_e.reshape(b, s, -1).amax(dim=-1, keepdim=True)
            if use_channel_c:
                w_c_e = w_c[:, :, e_idx].to(c_basis_t.dtype)
                c_delta_e = torch.bmm(w_c_e, c_basis_t).float()
                log_amp_c_e = (
                    c_log_base.unsqueeze(1) + 2.0 * torch.tanh(c_delta_e)
                ).clamp(-12.0, 6.0)
                log_g_c_e = (2.0 * log_amp_c_e).masked_fill(
                    ~c_valid.unsqueeze(1), -60.0
                )
                max_log_e = torch.maximum(
                    max_log_e, log_g_c_e.amax(dim=-1, keepdim=True)
                )
            max_log_e = max_log_e.detach().clamp(min=-30.0)

            flux_ab_e = (
                torch.exp(
                    (log_ion_e - max_log_e.view(b, s, 1, 1, 1)).clamp(
                        min=-40.0, max=0.0
                    )
                )
                * frag_ab_valid_exp.float()
            )
            buf_ab = torch.zeros((b, s, max_p + 1), dtype=torch.float32, device=device)
            buf_ab.scatter_add_(2, idx_ab, flux_ab_e.reshape(b, s, -1))
            g_ab_frag_e = buf_ab[..., :max_p].scatter(2, prec_idx_e, 0.0)

            w_e = w_all[:, :, e_idx]
            if use_channel_c:
                flux_c_e = (
                    torch.exp((log_g_c_e - max_log_e).clamp(min=-40.0, max=0.0))
                    * c_valid.unsqueeze(1).float()
                )
                buf_c = torch.zeros(
                    (b, s, max_p + 1), dtype=torch.float32, device=device
                )
                buf_c.scatter_add_(2, idx_c, flux_c_e)
                g_c_e = buf_c[..., :max_p].scatter(2, prec_idx_e, 0.0)
                g_frag_e = g_ab_frag_e + g_c_e
            else:
                g_frag_e = g_ab_frag_e

            sum_g_frag_e = g_frag_e.sum(dim=-1, keepdim=True)
            has_frag = sum_g_frag_e > 1e-11
            p_frag_e = g_frag_e / (sum_g_frag_e + 1e-12)
            p0_e_s = torch.where(
                has_frag,
                p0_all[:, :, e_idx : e_idx + 1],
                torch.ones_like(sum_g_frag_e),
            )
            p_lin_e = ((1.0 - p0_e_s) * p_frag_e).scatter_add(2, prec_idx_e, p0_e_s)
            p_lin = p_lin + p_lin_e * w_e.unsqueeze(-1)
            if use_channel_c:
                sum_g_c_safe = (
                    g_ab_frag_e.detach().sum(dim=-1, keepdim=True)
                    + g_c_e.sum(dim=-1, keepdim=True)
                    + 1e-12
                )
                p_c_e = (1.0 - p0_e_s.detach()) * (g_c_e / sum_g_c_safe)
                p_lin_c = p_lin_c + p_c_e * w_e.unsqueeze(-1)

        bin_valid = batch["bin_valid"].unsqueeze(1)
        p_lin = p_lin * bin_valid
        tot_lin = p_lin.sum(dim=-1, keepdim=True) + 1e-12
        p_lin = (p_lin / tot_lin) * bin_valid

        sqrt_raw = (torch.sqrt(p_lin + 1e-12) - 1e-6).clamp(min=0.0) * bin_valid
        sqrt_denom = sqrt_raw.sum(dim=-1, keepdim=True) + 1e-12
        p_sqrt = (sqrt_raw / sqrt_denom) * bin_valid

        if use_channel_c:
            c_bin_lin = (p_lin_c * bin_valid) / tot_lin.detach()
            c_lin_mass = c_bin_lin.sum(dim=-1)
            ab_lin_det = (p_lin.detach() - c_bin_lin.detach()).clamp(min=0.0)
            p_c_tot = ab_lin_det + c_bin_lin
            c_frac = c_bin_lin / p_c_tot.clamp(min=1e-12)
            c_sqrt_bin = (
                (torch.sqrt(p_c_tot + 1e-12) - 1e-6).clamp(min=0.0) * bin_valid * c_frac
            )
            c_sqrt_mass = (c_sqrt_bin / sqrt_denom.detach()).sum(dim=-1)
        else:
            c_lin_mass = torch.zeros((b, s), dtype=torch.float32, device=device)
            c_sqrt_mass = torch.zeros((b, s), dtype=torch.float32, device=device)

        prec_idx = (
            batch["prec_bin_idx"].clamp(0, max_p - 1).view(b, 1, 1).expand(b, s, 1)
        )
        p_0 = p_lin.gather(2, prec_idx).squeeze(-1)

        return {
            "p_lin": p_lin,
            "p_sqrt": p_sqrt,
            "p_0": p_0,
            "c_lin_mass": c_lin_mass,
            "c_sqrt_mass": c_sqrt_mass,
            "c_pre_logits": c_params.get("pre_logits") if use_channel_c else None,
        }

    def forward(
        self,
        batch: dict,
        ce_vals: torch.Tensor,
        ce_weights: torch.Tensor,
        freeze_channel_c: bool = False,
        gt_c_hit: torch.Tensor | None = None,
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
            mol_global,
            nodes,
            edges,
            batch,
            freeze_channel_c=freeze_channel_c,
            gt_c_hit=gt_c_hit,
        )
        return self.evaluate_energies(
            ab_params,
            c_params,
            batch,
            ce_vals,
            ce_weights,
            use_channel_c=not freeze_channel_c,
        )
