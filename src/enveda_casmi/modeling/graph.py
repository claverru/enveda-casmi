import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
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
REACH_SQUARINGS = 7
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


def neighbour_features(
    bonds: torch.Tensor, atoms: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    elements = F.one_hot(atoms, len(ELEMENTS)).float() * mask.unsqueeze(-1)
    counts = [
        (bonds == order).float() @ elements for order in range(1, len(BOND_ORDERS))
    ]
    return torch.cat(counts, dim=-1) / NEIGHBOUR_SCALE


def cycle_features(
    bonds: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    adjacency = (bonds > 0).float()
    degree = adjacency.sum(dim=-1)
    square = adjacency @ adjacency
    cube = square @ adjacency
    fourth = cube @ adjacency
    fifth = fourth @ adjacency
    sixth = fifth @ adjacency
    closed_three = cube.diagonal(dim1=1, dim2=2)
    closed_four = fourth.diagonal(dim1=1, dim2=2)
    closed_five = fifth.diagonal(dim1=1, dim2=2)
    neighbour_degree = (adjacency @ degree.unsqueeze(-1)).squeeze(-1)
    neighbour_three = (adjacency @ closed_three.unsqueeze(-1)).squeeze(-1)
    three = closed_three / 2
    four = (closed_four - degree * (degree - 1) - neighbour_degree) / 2
    five = (
        closed_five - 2 * closed_three * degree - neighbour_three + closed_three
    ) / 2
    counts = torch.stack([three, four, five], dim=-1).clamp(min=0)
    walks = sixth.diagonal(dim1=1, dim2=2).log1p() * CYCLE_SCALE / WALK_SCALE
    counts = torch.cat([counts, walks.unsqueeze(-1)], dim=-1) * mask.unsqueeze(-1)
    sums = counts.sum(dim=1)
    totals = torch.cat(
        [sums[:, :3] / torch.arange(3, 6, device=bonds.device), sums[:, 3:] / 50.0],
        dim=1,
    )
    pairs = torch.stack([square, cube, fourth, fifth], dim=-1).log1p() / PAIR_SCALE
    three_rings, four_rings = small_rings(bonds)
    strain = torch.stack(
        [
            three_rings & (bonds == 2),
            four_rings & (bonds == 2),
            three_rings & (bonds == 3),
            four_rings & (bonds == 3),
        ],
        dim=-1,
    )
    pairs = torch.cat([pairs, strain.float(), distance_features(bonds)], dim=-1)
    return (
        (counts / CYCLE_SCALE).clamp(max=1),
        (totals / CYCLE_SCALE).clamp(max=1),
        pairs,
    )


def distance_features(bonds: torch.Tensor) -> torch.Tensor:
    size = bonds.shape[1]
    adjacency = (bonds > 0).float()
    reached = torch.eye(size, device=bonds.device).expand_as(adjacency)
    bins = []
    for _ in range(MAX_DISTANCE):
        grown = (reached + reached @ adjacency).clamp(max=1)
        bins.append(grown - reached)
        reached = grown
    bins.append(1 - reached)
    return torch.stack(bins, dim=-1)


def fragment_features(
    bonds: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    size = bonds.shape[1]
    reach = (bonds > 0).float() + torch.eye(size, device=bonds.device)
    for _ in range(REACH_SQUARINGS):
        reach = (reach @ reach).clamp(max=1)
    sizes = reach.sum(dim=-1)
    atoms = mask.sum(dim=1, keepdim=True)
    fragments = (mask / sizes).sum(dim=1, keepdim=True)
    return (
        (sizes / atoms * mask).unsqueeze(-1),
        (fragments - 1).clamp(min=0).log1p() / FRAGMENT_SCALE,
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_mask = mask.unsqueeze(-1)
        pairs = (mask.unsqueeze(1) & mask.unsqueeze(2)).unsqueeze(-1)
        queries = self.split(self.query(nodes) * node_mask).unsqueeze(2)
        keys = self.split(self.key(nodes) * node_mask).unsqueeze(1)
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
        values = self.split(self.value(nodes) * node_mask).unsqueeze(1)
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cross = self.cross
        queries = projected_heads(
            self.cross_norm(nodes),
            projection_weights(cross)[0],
            cross.in_proj_bias.chunk(3)[0],
            self.heads,
        )
        crossed = attend(cross, queries, keys, values, padding)
        nodes = nodes + self.dropout(crossed)
        new_nodes, new_edges, new_globals = self.attend(nodes, edges, globals_, mask)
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
            node_cycles, total_cycles, pair_walks = cycle_features(bonds, mask)
            node_fragments, total_fragments = fragment_features(bonds, mask)
            node_neighbours = neighbour_features(bonds, atoms, mask)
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
        for layer, keys, values in zip(
            self.layers, condition.keys, condition.values, strict=True
        ):
            nodes, edges, globals_ = layer(
                nodes, edges, globals_, keys, values, condition.padding, mask
            )
        logits = self.output(edges) + F.one_hot(bonds, len(BOND_ORDERS)).to(edges.dtype)
        logits = (logits + logits.transpose(1, 2)) / 2
        return logits * pairs, self.hydrogens(nodes)
