from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.utils.checkpoint import checkpoint

from enveda_casmi.chemistry import BOND_ORDERS, ELEMENTS, HYDROGEN_CLASSES
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.modeling.graph import (
    CYCLE_FEATURES,
    EDGE_FEED,
    NEIGHBOUR_FEATURES,
    PAIR_FEATURES,
    GraphLayer,
    graph_features,
    summarise,
)

HYDROGEN_MASS = float(EXACT_MASSES[0])
MASS_SCALE = 50.0
MOLECULE_MASS_SCALE = 500.0
ATOM_SCALE = 50.0
NODE_FEATURES = CYCLE_FEATURES + 1 + NEIGHBOUR_FEATURES + 1
GLOBAL_FEATURES = CYCLE_FEATURES + 1 + 2


class GraphEncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    depth: int = Field(default=6, gt=0, description="Encoder layers")
    dim: int = Field(default=256, gt=0, description="Node and global width")
    edge_dim: int = Field(default=64, gt=0, description="Pair width")
    heads: int = Field(default=8, gt=0, description="Attention heads")
    ffn_mult: int = Field(default=2, gt=0, description="Node and global FFN multiple")
    rrwp_steps: int = Field(
        default=8, gt=1, description="Random-walk powers I..P^(k-1)"
    )
    dropout: float = Field(default=0.0, ge=0, lt=1, description="Dropout")


class GraphEncoderLayer(nn.Module):
    split = GraphLayer.split
    attend = GraphLayer.attend

    def __init__(
        self, dim: int, edge_dim: int, heads: int, ffn_mult: int, dropout: float
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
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
        hidden = ffn_mult * dim
        self.node_feed = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.edge_feed = nn.Sequential(
            nn.Linear(edge_dim, EDGE_FEED),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(EDGE_FEED, edge_dim),
        )
        self.global_feed = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.node_feed_norm = nn.LayerNorm(dim)
        self.edge_feed_norm = nn.LayerNorm(edge_dim)
        self.global_feed_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        globals_: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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


def random_walks(bonds: torch.Tensor, mask: torch.Tensor, steps: int) -> torch.Tensor:
    adjacency = (bonds > 0).float()
    walk = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp(min=1)
    eye = torch.eye(bonds.shape[1], device=bonds.device).expand_as(walk)
    powers = [eye * mask.unsqueeze(-1)]
    for _ in range(steps - 1):
        powers.append(powers[-1] @ walk)
    return torch.stack(powers, dim=-1)


class GraphEncoder(nn.Module):
    def __init__(self, config: GraphEncoderConfig):
        super().__init__()
        self.config = config
        dim, edge_dim, steps = config.dim, config.edge_dim, config.rrwp_steps
        self.atom = nn.Embedding(len(ELEMENTS), dim)
        self.hydrogen = nn.Embedding(HYDROGEN_CLASSES, dim)
        self.node_in = nn.Linear(NODE_FEATURES + steps, dim)
        self.bond = nn.Embedding(len(BOND_ORDERS), edge_dim)
        self.pair_in = nn.Linear(PAIR_FEATURES + steps, edge_dim)
        self.global_in = nn.Sequential(
            nn.Linear(GLOBAL_FEATURES, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.layers = nn.ModuleList(
            GraphEncoderLayer(
                dim, edge_dim, config.heads, config.ffn_mult, config.dropout
            )
            for _ in range(config.depth)
        )
        self.readout = nn.Linear(3 * dim + 2 * edge_dim, dim)
        self.readout_norm = nn.LayerNorm(dim)
        self.checkpointing = False
        self.register_buffer(
            "masses",
            torch.tensor(EXACT_MASSES[1:], dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        atoms: torch.Tensor,
        bonds: torch.Tensor,
        hydrogens: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = atom_mask
        with torch.autocast(bonds.device.type, enabled=False):
            (
                node_cycles,
                total_cycles,
                pair_walks,
                node_fragments,
                total_fragments,
                node_neighbours,
            ) = graph_features(bonds, atoms, mask)
            walks = random_walks(bonds, mask, self.config.rrwp_steps)
            masses = (self.masses[atoms] + hydrogens * HYDROGEN_MASS) * mask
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
        node_mask = mask.unsqueeze(-1)
        pairs = (mask.unsqueeze(1) & mask.unsqueeze(2)).unsqueeze(-1)
        nodes = (
            self.atom(atoms) + self.hydrogen(hydrogens) + self.node_in(node_features)
        ) * node_mask
        edges = (self.bond(bonds) + self.pair_in(pair_features)) * pairs
        globals_ = self.global_in(global_features)
        for layer in self.layers:
            if self.checkpointing and torch.is_grad_enabled():
                nodes, edges, globals_ = checkpoint(
                    layer, nodes, edges, globals_, mask, use_reentrant=False
                )
            else:
                nodes, edges, globals_ = layer(nodes, edges, globals_, mask)
        molecule = self.readout_norm(
            self.readout(
                torch.cat(
                    [globals_, summarise(nodes, node_mask), summarise(edges, pairs)],
                    dim=-1,
                )
            )
        )
        return molecule, nodes, edges


def encoder_state(encoder: GraphEncoder) -> dict:
    return {"config": encoder.config.model_dump(), "state_dict": encoder.state_dict()}


def load_graph_encoder(path: Path, device: torch.device | str = "cpu") -> GraphEncoder:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    encoder = GraphEncoder(GraphEncoderConfig.model_validate(saved["config"]))
    encoder.load_state_dict(saved["state_dict"])
    return encoder.to(device)
