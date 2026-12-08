from pathlib import Path

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from enveda_casmi.config import load_config
from enveda_casmi.modeling.encoder import SpectrumBackbone, adapt_pretrained_context
from enveda_casmi.modeling.graph_encoder import (
    GraphEncoder,
    GraphEncoderConfig,
    load_graph_encoder,
)
from enveda_casmi.ranking.cleavage import GRAPH_SCALARS, PHYSICS, PPM_CLIP
from enveda_casmi.training.runs import ClippedModule, resumed_optimizer, step_schedule

WIDTH = 256
HEADS = 8
FEED = 512
LAYERS = 2
DROPOUT = 0.1
SUMMARY = 7
MASKED = -1e4
MIN_SCORE = 1e-3
ENCODER_PREFIX = "encoder."
VALIDATION_SETS = ("", "swapped_")


class RankerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    graph_weights: Path = Field(
        default=Path(
            "outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt"
        ),
        description="Pretrained GraphEncoder (graph-encoder.pt)",
    )
    spectrum_weights: Path = Field(
        default=Path(
            "outputs/experiments/data-fixes/pre-wide512-qk-2p-cool-encoder-dimers.pt"
        ),
        description="GeMS-A pretrained spectrum encoder state dict",
    )
    experiment: Path = Field(
        default=Path("configs/baseline.yaml"),
        description="Experiment config giving the spectrum backbone shape",
    )
    head_rate: float = Field(default=3e-4, gt=0, description="Head learning rate")
    spectrum_rate: float = Field(
        default=1e-4, gt=0, description="Spectrum backbone learning rate"
    )
    graph_rate: float = Field(default=3e-5, gt=0, description="GraphEncoder rate")
    warmup_steps: int = Field(default=500, gt=0, description="Linear warmup steps")
    graph_frozen_steps: int = Field(
        default=250, ge=0, description="Optimizer steps with the GraphEncoder at rate 0"
    )
    weight_decay: float = Field(default=0.01, ge=0, description="AdamW weight decay")
    smoothing: float = Field(default=0.02, ge=0, lt=1, description="Label smoothing")
    lability_weight: float = Field(
        default=0.25, ge=0, description="Weight of the cleavage-lability BCE"
    )


def mlp(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, WIDTH), nn.GELU(), nn.Linear(WIDTH, outputs))


def transformer() -> nn.TransformerEncoder:
    return nn.TransformerEncoder(
        nn.TransformerEncoderLayer(
            d_model=WIDTH,
            nhead=HEADS,
            dim_feedforward=FEED,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        ),
        LAYERS,
        enable_nested_tensor=False,
    )


def spectrum_backbone(settings: RankerSettings) -> SpectrumBackbone:
    backbone = SpectrumBackbone(load_config(settings.experiment))
    state = adapt_pretrained_context(
        torch.load(settings.spectrum_weights, map_location="cpu", weights_only=True)
    )
    backbone.load_state_dict(
        {
            name.removeprefix(ENCODER_PREFIX): value
            for name, value in state.items()
            if name.startswith(ENCODER_PREFIX)
        }
    )
    return backbone


class CleavageRanker(nn.Module):
    def __init__(self, settings: RankerSettings, pretrained: bool = True):
        super().__init__()
        if pretrained:
            self.spectrum = spectrum_backbone(settings)
            self.graph = load_graph_encoder(settings.graph_weights)
        else:
            self.spectrum = SpectrumBackbone(load_config(settings.experiment))
            saved = torch.load(
                settings.graph_weights, map_location="cpu", weights_only=True
            )
            self.graph = GraphEncoder(
                GraphEncoderConfig.model_validate(saved["config"])
            )
        self.graph_frozen = False
        self.encode = self.graph.forward
        spectrum_dim = self.spectrum.adduct.embedding_dim
        graph_dim = self.graph.config.dim
        edge_dim = self.graph.config.edge_dim
        self.peak_in = nn.Linear(spectrum_dim, WIDTH)
        self.query_in = nn.Linear(spectrum_dim, graph_dim)
        self.fragment_atoms = nn.Linear(graph_dim, WIDTH)
        self.fragment_edges = nn.Linear(2 * edge_dim, WIDTH)
        self.fragment_scalars = nn.Linear(GRAPH_SCALARS, WIDTH)
        self.lability = nn.Sequential(nn.LayerNorm(WIDTH), mlp(WIDTH, 1))
        self.lability_in = nn.Linear(2, WIDTH)
        self.physics_in = nn.Linear(PHYSICS, WIDTH)
        self.unexplained = nn.Parameter(torch.zeros(WIDTH))
        self.token_norm = nn.LayerNorm(WIDTH)
        self.peaks = transformer()
        self.pool = nn.Linear(WIDTH, 1)
        self.global_in = mlp(3 * graph_dim + 1, WIDTH)
        self.candidate_in = nn.Linear(2 * WIDTH + SUMMARY, WIDTH)
        self.candidates = transformer()
        self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))

    def compile_graph(self) -> None:
        self.encode = torch.compile(self.graph.forward, dynamic=False)

    def fragments(
        self,
        members: torch.Tensor,
        ends: torch.Tensor,
        scalars: torch.Tensor,
        atoms: torch.Tensor,
        edges: torch.Tensor,
    ) -> torch.Tensor:
        weights = members.to(atoms.dtype)
        pooled = torch.einsum("mpn,mnd->mpd", weights, atoms)
        pooled = pooled / weights.sum(dim=-1, keepdim=True).clamp(min=1)
        cut = ends[..., 0] >= 0
        rows = torch.arange(len(edges), device=edges.device)[:, None, None]
        picked = edges[rows, ends[..., 0].clamp(min=0), ends[..., 1].clamp(min=0)]
        picked = picked * cut.unsqueeze(-1)
        first, second = picked.unbind(dim=2)
        picked = torch.cat([first + second, (first - second).abs()], dim=-1)
        return (
            self.fragment_atoms(pooled)
            + self.fragment_edges(picked)
            + self.fragment_scalars(scalars)
        )

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, _, _, precursor = self.spectrum.backbone_tokens(batch)
        items, slots = batch["candidate_valid"].shape
        owners = batch["owners"]
        query = torch.zeros(
            items, self.graph.config.dim, device=tokens.device, dtype=tokens.dtype
        )
        query = query.index_add(0, owners, self.query_in(precursor).to(tokens.dtype))
        query = query / torch.bincount(owners, minlength=items).clamp(min=1)[:, None]
        peak_tokens = self.peak_in(
            tokens[batch["peak_spectrum"], batch["peak_position"] + 1]
        )
        valid = batch["candidate_valid"].view(-1)
        rows = valid.nonzero().squeeze(1)
        owner = rows // slots
        flat = {
            name: batch[name].flatten(0, 1)[rows]
            for name in ("members", "ends", "physics", "scalars", "explained")
        }
        atom_mask = batch["atom_mask"].flatten(0, 1).clone()
        atom_mask[:, 0] |= ~valid
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.graph_frozen):
            encode = self.encode if torch.is_grad_enabled() else self.graph
            molecule, atoms, edges = encode(
                batch["atoms"].flatten(0, 1),
                batch["bonds"].flatten(0, 1).long(),
                batch["hydrogens"].flatten(0, 1),
                atom_mask,
            )
        molecule, atoms, edges = molecule[rows], atoms[rows], edges[rows]
        fragment = self.fragments(
            flat["members"], flat["ends"], flat["scalars"], atoms, edges
        )
        lability = self.lability(fragment).squeeze(-1)
        chance = torch.sigmoid(lability.float())
        explained = flat["explained"].unsqueeze(-1).to(fragment.dtype)
        token = (
            peak_tokens[owner]
            + explained
            * (
                fragment
                + self.lability_in(torch.stack([lability.float(), chance], dim=-1))
            )
            + (1 - explained) * self.unexplained
            + self.physics_in(flat["physics"])
        )
        peak_valid = batch["peak_valid"][owner]
        hidden = self.peaks(self.token_norm(token), src_key_padding_mask=~peak_valid)
        score = batch["peak_score"][owner]
        weights = (
            self.pool(hidden).squeeze(-1).float() + score.clamp(min=MIN_SCORE).log()
        ).masked_fill(~peak_valid, MASKED)
        cleaved = (weights.softmax(dim=-1).unsqueeze(-1) * hidden.float()).sum(dim=1)
        summary = self.summary(
            flat["explained"], flat["physics"], score, chance, peak_valid
        )
        spectrum = query[owner].float()
        molecule = molecule.float()
        cosine = F.cosine_similarity(molecule, spectrum, dim=-1).unsqueeze(-1)
        overall = self.global_in(
            torch.cat([molecule, spectrum, molecule * spectrum, cosine], dim=-1)
        )
        candidate = self.candidate_in(torch.cat([cleaved, overall, summary], dim=-1))
        listed = candidate.new_zeros(items * slots, WIDTH)
        listed = listed.index_copy(0, rows, candidate).view(items, slots, WIDTH)
        mask = batch["candidate_valid"]
        logits = self.out(self.candidates(listed, src_key_padding_mask=~mask)).squeeze(
            -1
        )
        logits = logits.float().masked_fill(~mask, MASKED)
        return logits, self.lability_loss(batch, rows, slots, atoms, edges)

    def summary(self, explained, physics, score, chance, valid) -> torch.Tensor:
        valid = valid.float()
        hit = explained.float() * valid
        count = valid.sum(dim=-1).clamp(min=1)
        hits = hit.sum(dim=-1).clamp(min=1)
        weighted = (hit * score).sum(dim=-1) / (score * valid).sum(dim=-1).clamp(
            min=MIN_SCORE
        )
        error = torch.where(
            hit.sum(dim=-1) > 0,
            (hit * physics[..., 5].abs()).sum(dim=-1) / hits,
            PPM_CLIP,
        )
        kinds = (hit.unsqueeze(-1) * physics[..., 1:4]).sum(dim=1) / hits.unsqueeze(-1)
        labile = (hit * chance).sum(dim=-1) / hits
        return torch.cat(
            [
                torch.stack([hit.sum(dim=-1) / count, weighted, error], dim=-1),
                kinds,
                labile.unsqueeze(-1),
            ],
            dim=-1,
        )

    def lability_loss(self, batch, rows, slots, atoms, edges) -> torch.Tensor:
        items = batch["label"].shape[0]
        inverse = torch.full((items * slots,), -1, dtype=torch.long, device=rows.device)
        inverse[rows] = torch.arange(len(rows), device=rows.device)
        truth = inverse[
            torch.arange(items, device=rows.device) * slots + batch["label"]
        ]
        fragment = self.fragments(
            batch["lab_members"],
            batch["lab_ends"],
            batch["lab_scalars"],
            atoms[truth],
            edges[truth],
        )
        logits = self.lability(fragment).squeeze(-1).float()
        losses = F.binary_cross_entropy_with_logits(
            logits, batch["lab_target"], reduction="none"
        )
        return (losses * batch["lab_weight"]).sum(dim=-1).mean()


def list_losses(
    logits: torch.Tensor, valid: torch.Tensor, label: torch.Tensor, smoothing: float
) -> torch.Tensor:
    logp = torch.log_softmax(logits.float(), dim=-1).masked_fill(~valid, 0.0)
    target = valid.float() * (smoothing / valid.sum(dim=-1, keepdim=True))
    target = target.scatter_add(
        1, label[:, None], torch.full_like(target[:, :1], 1 - smoothing)
    )
    return -(target * logp).sum(dim=-1)


def ranks(logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    truth = logits.gather(1, label[:, None])
    return (logits >= truth).sum(dim=1)


class CleavageRankerModule(ClippedModule):
    def __init__(self, settings: dict, pretrained: bool = True):
        super().__init__()
        self.settings = settings
        self.options = RankerSettings.model_validate(settings["model"])
        self.model = CleavageRanker(self.options, pretrained)
        self.cooldown: tuple[int, dict] | None = None
        self.val_loss: float | None = None
        self.sums: dict[str, torch.Tensor] = {}

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        self.model.graph_frozen = (
            self.cooldown is None and self.global_step < self.options.graph_frozen_steps
        )
        logits, lability = self.model(batch)
        listed = list_losses(
            logits, batch["candidate_valid"], batch["label"], self.options.smoothing
        ).mean()
        loss = listed + self.options.lability_weight * lability
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/list", listed)
        self.log("train/lability", lability)
        return loss

    def on_validation_epoch_start(self) -> None:
        self.sums = {}

    def add(self, name: str, values: torch.Tensor, where: torch.Tensor) -> None:
        where = where.float()
        total = torch.stack([(values.float() * where).sum(), where.sum()]).double()
        self.sums[name] = self.sums.get(name, 0) + total

    def validation_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0):
        logits, lability = self.model(batch)
        prefix = VALIDATION_SETS[dataloader_idx]
        everyone = torch.ones_like(batch["label"], dtype=torch.bool)
        rank = ranks(logits, batch["label"])
        top = (rank == 1).float()
        self.add(f"{prefix}top1", top, everyone)
        if prefix:
            return
        losses = list_losses(logits, batch["candidate_valid"], batch["label"], 0.0)
        self.add("loss", losses, everyone)
        self.add("lability", lability.expand_as(losses), everyone)
        self.add("coconut_top1", top, batch["coconut"])
        self.add("mrr25", 1.0 / rank.float(), everyone)

    def on_validation_epoch_end(self) -> None:
        for name, (total, count) in self.sums.items():
            self.log(f"val/{name}", (total / count.clamp(min=1)).float())
        if "loss" in self.sums:
            self.val_loss = float(self.sums["loss"][0] / self.sums["loss"][1])

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["val_loss"] = self.val_loss

    def groups(self) -> list[dict]:
        options = self.options
        parts = (
            (self.model.graph.parameters(), options.graph_rate),
            (self.model.spectrum.parameters(), options.spectrum_rate),
        )
        owned = {
            id(p)
            for module in (self.model.graph, self.model.spectrum)
            for p in module.parameters()
        }
        heads = [p for p in self.model.parameters() if id(p) not in owned]
        groups = []
        for parameters, rate in (*parts, (heads, options.head_rate)):
            parameters = list(parameters)
            groups.append(
                {
                    "params": [p for p in parameters if p.ndim >= 2],
                    "lr": rate,
                    "weight_decay": options.weight_decay,
                }
            )
            groups.append(
                {
                    "params": [p for p in parameters if p.ndim < 2],
                    "lr": rate,
                    "weight_decay": 0.0,
                }
            )
        return groups

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.groups(), betas=(0.9, 0.95), fused=torch.cuda.is_available()
        )
        if self.cooldown is None:
            warmup = self.options.warmup_steps
            frozen = self.options.graph_frozen_steps

            def warm(step: int) -> float:
                return min(1.0, (step + 1) / warmup)

            def graph(step: int) -> float:
                return 0.0 if step < frozen else min(1.0, (step - frozen + 1) / warmup)

            lambdas = [graph, graph, warm, warm, warm, warm]
            return step_schedule(
                optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
            )
        steps, state = self.cooldown
        resumed_optimizer(optimizer, state)
        return step_schedule(
            optimizer,
            torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda step: max(0.0, 1 - step / steps)
            ),
        )
