import math

import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.chemistry import ADDUCT_SHIFTS, FORMULA_ELEMENTS
from enveda_casmi.flare.graphs import ATOM_SIZES, BOND_KINDS

WIDTH = 256
HEADS = 4
PEAK_LAYERS = 2
ATOM_LAYERS = 4
DROPOUT = 0.1
BANDS = 10
COUNT_SCALE = 8.0
TEMPERATURE = 0.05
MASKED = -1e4


class PeakEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        elements = len(FORMULA_ELEMENTS)
        self.inputs = nn.Sequential(
            nn.Linear(4 * elements + 1, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH)
        )
        self.adducts = nn.Embedding(len(ADDUCT_SHIFTS), WIDTH)
        self.bands = nn.Embedding(BANDS, WIDTH)
        layer = nn.TransformerEncoderLayer(
            WIDTH,
            HEADS,
            4 * WIDTH,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, PEAK_LAYERS, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False
        )
        self.head = nn.Linear(WIDTH, WIDTH)

    def forward(self, batch: dict) -> torch.Tensor:
        forms = batch["forms"].float()
        losses = (batch["parents"].float().unsqueeze(1) - forms).clamp_min(0)
        values = torch.cat(
            [
                forms / COUNT_SCALE,
                losses / COUNT_SCALE,
                torch.log1p(forms),
                torch.log1p(losses),
                batch["intensities"].float().unsqueeze(-1),
            ],
            dim=-1,
        )
        hidden = (
            self.inputs(values)
            + self.adducts(batch["adducts"])
            + self.bands(batch["bands"])
        )
        hidden = self.blocks(hidden, src_key_padding_mask=batch["intensities"] <= 0)
        return self.head(hidden)


class AtomLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.bonds = nn.Embedding(BOND_KINDS, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.update = nn.Sequential(
            nn.Linear(2 * WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH)
        )

    def forward(self, hidden: torch.Tensor, graph: dict) -> torch.Tensor:
        messages = hidden[graph["sources"]] + self.bonds(graph["kinds"]).to(
            hidden.dtype
        )
        gathered = torch.zeros_like(hidden).index_add_(0, graph["targets"], messages)
        return hidden + self.update(torch.cat([self.norm(hidden), gathered], dim=-1))


class AtomEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.ModuleList(nn.Embedding(size, WIDTH) for size in ATOM_SIZES)
        self.layers = nn.ModuleList(AtomLayer() for _ in range(ATOM_LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, WIDTH)

    def forward(self, graph: dict) -> torch.Tensor:
        hidden = sum(
            table(graph["atoms"][:, index]) for index, table in enumerate(self.features)
        )
        for layer in self.layers:
            hidden = layer(hidden, graph)
        return self.head(self.norm(hidden))


class FlareScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.peaks = PeakEncoder()
        self.atoms = AtomEncoder()
        self.scale = nn.Parameter(torch.tensor(math.log(1 / TEMPERATURE)))

    def peak_embeddings(self, batch: dict) -> torch.Tensor:
        return F.normalize(self.peaks(batch).float(), dim=-1)

    def atom_embeddings(
        self, graph: dict, graphs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = F.normalize(self.atoms(graph).float(), dim=-1)
        width = int(graph["slots"].max()) + 1
        dense = hidden.new_zeros(graphs, width, hidden.shape[-1])
        dense[graph["owners"], graph["slots"]] = hidden
        present = torch.zeros(graphs, width, dtype=torch.bool, device=hidden.device)
        present[graph["owners"], graph["slots"]] = True
        return dense, present

    def alignment(
        self,
        peaks: torch.Tensor,
        intensities: torch.Tensor,
        atoms: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        similarity = torch.einsum("btd,bcad->bcta", peaks, atoms)
        measured = intensities.float().clamp_min(0)
        shares = measured / measured.sum(dim=1, keepdim=True).clamp_min(1e-6)
        explained = similarity.masked_fill(~present.unsqueeze(2), MASKED).amax(dim=3)
        explained = (explained * shares.unsqueeze(1)).sum(dim=2)
        covered = similarity.masked_fill(
            (measured <= 0)[:, None, :, None], MASKED
        ).amax(dim=2)
        covered = (covered * present).sum(dim=2) / present.sum(dim=2).clamp_min(1)
        return self.scale.exp() * (explained + covered) / 2

    def forward(self, batch: dict) -> torch.Tensor:
        size, candidates = batch["listed"].shape
        peaks = self.peak_embeddings(batch)
        atoms, present = self.atom_embeddings(batch["graph"], size * candidates)
        scores = self.alignment(
            peaks,
            batch["intensities"],
            atoms.view(size, candidates, *atoms.shape[1:]),
            present.view(size, candidates, -1),
        )
        return scores.masked_fill(~batch["listed"], MASKED)
