import math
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
from enveda_casmi.ranking.cleavage import GRAPH_SCALARS, PEAKS, PHYSICS, PPM_CLIP
from enveda_casmi.training.runs import ClippedModule, resumed_optimizer, step_schedule

WIDTH = 256
HEADS = 8
FEED = 512
LAYERS = 2
DROPOUT = 0.1
SUMMARY = 7
SURVIVAL = 3
CONTRAST = 4
FORWARD_SCALARS = 7
UNMATCHED = 16
MASKED = -1e4
MIN_SCORE = 1e-3
EPS = 1e-6
TOP_MISSING = 3
ENCODER_PREFIX = "encoder."
VALIDATION_SETS = ("", "swapped_", "blind_")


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
    forward_weight: float = Field(
        default=0.5, ge=0, description="Weight of the truth forward-fragment loss"
    )


def mlp(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, WIDTH), nn.GELU(), nn.Linear(WIDTH, outputs))


def layer() -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        d_model=WIDTH,
        nhead=HEADS,
        dim_feedforward=FEED,
        dropout=DROPOUT,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


def transformer() -> nn.TransformerEncoder:
    return nn.TransformerEncoder(layer(), LAYERS, enable_nested_tensor=False)


def owner_mean(values: torch.Tensor, owners: torch.Tensor, items: int) -> torch.Tensor:
    total = values.new_zeros(items, values.shape[-1]).index_add(0, owners, values)
    counts = torch.bincount(owners, minlength=items).clamp(min=1)
    return total / counts[:, None].to(values.dtype)


def listed(values: torch.Tensor, rows: torch.Tensor, items: int, slots: int):
    shape = (items * slots, *values.shape[1:])
    grid = values.new_zeros(shape).index_copy(0, rows, values)
    return grid.view(items, slots, *values.shape[1:])


def list_centred(values, rows, valid, items, slots) -> torch.Tensor:
    grid = listed(values, rows, items, slots)
    weights = valid.to(values.dtype).view(items, slots, *([1] * (values.dim() - 1)))
    total = weights.sum(dim=1, keepdim=True).clamp(min=1)
    mean = (grid * weights).sum(dim=1, keepdim=True) / total
    return (grid - mean).flatten(0, 1)[rows]


def list_maximum(values, rows, valid, items, slots) -> torch.Tensor:
    grid = listed(values, rows, items, slots)
    weights = valid.view(items, slots, *([1] * (values.dim() - 1)))
    top = grid.masked_fill(~weights, -1.0).amax(dim=1, keepdim=True)
    return top.expand_as(grid).flatten(0, 1)[rows]


def entropy(values: torch.Tensor) -> torch.Tensor:
    return -(values * values.clamp(min=EPS).log()).sum(dim=-1)


def entropy_similarity(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first = first / first.sum(dim=-1, keepdim=True).clamp(min=EPS)
    second = second / second.sum(dim=-1, keepdim=True).clamp(min=EPS)
    mixed = entropy((first + second) / 2)
    return 1 - (2 * mixed - entropy(first) - entropy(second)) / math.log(4)


def cosine(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    norms = first.norm(dim=-1) * second.norm(dim=-1)
    return (first * second).sum(dim=-1) / norms.clamp(min=EPS)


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
        self.ctx_in = mlp(spectrum_dim + SURVIVAL, WIDTH)
        self.ctx_to_frag = nn.Linear(WIDTH, WIDTH)
        self.fragment_atoms = nn.Linear(graph_dim, WIDTH)
        self.fragment_edges = nn.Linear(2 * edge_dim, WIDTH)
        self.fragment_scalars = nn.Linear(GRAPH_SCALARS, WIDTH)
        self.forward_head = nn.Sequential(nn.LayerNorm(WIDTH), mlp(WIDTH, 2))
        self.forward_in = nn.Linear(3, WIDTH)
        self.contrast_in = nn.Linear(CONTRAST, WIDTH)
        self.unmatched_in = nn.Linear(3, WIDTH)
        self.unmatched_emb = nn.Parameter(torch.zeros(WIDTH))
        self.physics_in = nn.Linear(PHYSICS, WIDTH)
        self.unexplained = nn.Parameter(torch.zeros(WIDTH))
        self.token_norm = nn.LayerNorm(WIDTH)
        self.peak_first = layer()
        self.axial = layer()
        self.axial_contrast = nn.Linear(WIDTH, WIDTH)
        self.peak_second = layer()
        self.pool = nn.Linear(WIDTH, 1)
        self.global_in = mlp(3 * graph_dim + 1, WIDTH)
        self.candidate_in = nn.Linear(2 * WIDTH + SUMMARY + 2 * FORWARD_SCALARS, WIDTH)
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
        ends = ends.long()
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

    def predict(self, fragment: torch.Tensor):
        exist, strength = self.forward_head(fragment).float().unbind(dim=-1)
        return exist, torch.sigmoid(exist), torch.sigmoid(strength)

    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        spectrum_context = self.spectrum.spectrum_context(batch)
        tokens, _, _ = self.spectrum.peaks(batch, spectrum_context)
        items, slots = batch["candidate_valid"].shape
        owners = batch["owners"]
        query = owner_mean(self.query_in(tokens[:, 0]).float(), owners, items)
        context = spectrum_context.squeeze(1).float()
        ctx = self.ctx_in(
            torch.cat([owner_mean(context, owners, items), batch["survival"]], dim=-1)
        )
        peak_tokens = self.peak_in(
            tokens[batch["peak_spectrum"], batch["peak_position"] + 1]
        )
        candidate_valid = batch["candidate_valid"]
        valid = candidate_valid.view(-1)
        rows = valid.nonzero().squeeze(1)
        owner = rows // slots
        flat = {
            name: batch[name].flatten(0, 1)[rows]
            for name in (
                "members",
                "ends",
                "physics",
                "scalars",
                "explained",
                "frag_members",
                "frag_ends",
                "frag_scalars",
                "frag_valid",
                "frag_hit",
                "frag_obs",
            )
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
        conditioned = self.ctx_to_frag(ctx)[owner].unsqueeze(1)
        fragment = (
            self.fragments(flat["members"], flat["ends"], flat["scalars"], atoms, edges)
            + conditioned
        )
        explained = flat["explained"].float()
        exist, chance, strength = self.predict(fragment)
        exist, chance, strength = (
            exist * explained,
            chance * explained,
            strength * explained,
        )
        contrast = torch.stack(
            [
                list_centred(chance, rows, candidate_valid, items, slots),
                chance - list_maximum(chance, rows, candidate_valid, items, slots),
                list_centred(strength, rows, candidate_valid, items, slots),
                strength - list_maximum(strength, rows, candidate_valid, items, slots),
            ],
            dim=-1,
        )
        hit = explained.unsqueeze(-1).to(fragment.dtype)
        token = (
            peak_tokens[owner]
            + hit
            * (
                fragment
                + self.forward_in(torch.stack([exist, chance, strength], dim=-1))
            )
            + (1 - hit) * self.unexplained
            + self.physics_in(flat["physics"])
            + self.contrast_in(contrast)
        )
        frag = (
            self.fragments(
                flat["frag_members"],
                flat["frag_ends"],
                flat["frag_scalars"],
                atoms,
                edges,
            )
            + conditioned
        )
        frag_exist, frag_chance, frag_strength = self.predict(frag)
        frag_valid = flat["frag_valid"]
        missing = frag_valid & ~flat["frag_hit"]
        _, picked = frag_exist.masked_fill(~missing, -torch.inf).topk(UNMATCHED, dim=-1)
        unmatched_valid = missing.gather(1, picked)
        gathered = torch.stack([frag_exist, frag_chance, frag_strength], dim=-1).gather(
            1, picked.unsqueeze(-1).expand(-1, -1, 3)
        )
        unmatched = (
            frag.gather(1, picked.unsqueeze(-1).expand(-1, -1, frag.shape[-1]))
            + self.unmatched_in(gathered)
            + self.unmatched_emb
        ) * unmatched_valid.unsqueeze(-1).to(frag.dtype)
        peak_valid = batch["peak_valid"][owner]
        token_valid = torch.cat([peak_valid, unmatched_valid], dim=1)
        hidden = self.token_norm(torch.cat([token, unmatched], dim=1))
        hidden = self.peak_first(hidden, src_key_padding_mask=~token_valid)
        hidden = torch.cat(
            [self.across(hidden[:, :PEAKS], rows, candidate_valid), hidden[:, PEAKS:]],
            dim=1,
        )
        hidden = self.peak_second(hidden, src_key_padding_mask=~token_valid)
        score = batch["peak_score"][owner]
        prior = torch.cat([score, gathered[..., 2]], dim=1).clamp(min=MIN_SCORE).log()
        weights = (self.pool(hidden).squeeze(-1).float() + prior).masked_fill(
            ~token_valid, MASKED
        )
        cleaved = (weights.softmax(dim=-1).unsqueeze(-1) * hidden.float()).sum(dim=1)
        summary = self.summary(
            flat["explained"], flat["physics"], score, chance, peak_valid
        )
        consistency = self.consistency(
            frag_chance,
            frag_strength,
            frag_valid,
            flat["frag_hit"],
            flat["frag_obs"],
            strength,
            score,
            peak_valid,
        )
        consistency = torch.cat(
            [
                consistency,
                list_centred(consistency, rows, candidate_valid, items, slots),
            ],
            dim=-1,
        )
        spectrum = query[owner]
        molecule = molecule.float()
        similarity = F.cosine_similarity(molecule, spectrum, dim=-1).unsqueeze(-1)
        overall = self.global_in(
            torch.cat([molecule, spectrum, molecule * spectrum, similarity], dim=-1)
        )
        candidate = self.candidate_in(
            torch.cat([cleaved, overall, summary, consistency], dim=-1)
        )
        grid = listed(candidate, rows, items, slots)
        logits = self.out(
            self.candidates(grid, src_key_padding_mask=~candidate_valid)
        ).squeeze(-1)
        logits = logits.float().masked_fill(~candidate_valid, MASKED)
        return logits, self.forward_loss(
            batch, rows, slots, frag_exist, frag_strength, flat
        )

    def across(
        self, hidden: torch.Tensor, rows: torch.Tensor, candidate_valid: torch.Tensor
    ) -> torch.Tensor:
        items, slots = candidate_valid.shape
        grid = listed(hidden, rows, items, slots)
        grid = grid.permute(0, 2, 1, 3).reshape(items * PEAKS, slots, WIDTH)
        mask = candidate_valid.unsqueeze(1).expand(items, PEAKS, slots)
        mask = mask.reshape(items * PEAKS, slots)
        mixed = self.axial(grid, src_key_padding_mask=~mask)
        weights = mask.unsqueeze(-1).to(mixed.dtype)
        mean = (mixed * weights).sum(dim=1, keepdim=True) / weights.sum(
            dim=1, keepdim=True
        )
        mixed = mixed + self.axial_contrast(mixed - mean)
        mixed = mixed.view(items, PEAKS, slots, WIDTH).permute(0, 2, 1, 3)
        return mixed.reshape(items * slots, PEAKS, WIDTH)[rows]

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

    def consistency(
        self,
        chance,
        strength,
        frag_valid,
        frag_hit,
        observed,
        peak_strength,
        score,
        peak_valid,
    ) -> torch.Tensor:
        valid = frag_valid.float()
        absent = (1 - frag_hit.float()) * valid
        predicted = strength * valid
        likely = chance * valid
        observed = observed * valid
        seen = (observed.sum(dim=-1) > 0).float()
        total = predicted.sum(dim=-1) + EPS
        missing = strength * absent
        score = score * peak_valid.float()
        return torch.stack(
            [
                cosine(predicted, observed),
                entropy_similarity(predicted, observed) * seen,
                missing.sum(dim=-1) / total,
                (chance * absent).sum(dim=-1) / (likely.sum(dim=-1) + EPS),
                (chance * absent).amax(dim=-1),
                missing.topk(TOP_MISSING, dim=-1).values.mean(dim=-1),
                (score * peak_strength).sum(dim=-1)
                / score.sum(dim=-1).clamp(min=MIN_SCORE),
            ],
            dim=-1,
        )

    def forward_loss(self, batch, rows, slots, exist, strength, flat) -> dict:
        items = batch["label"].shape[0]
        inverse = torch.full((items * slots,), -1, dtype=torch.long, device=rows.device)
        inverse[rows] = torch.arange(len(rows), device=rows.device)
        truth = inverse[
            torch.arange(items, device=rows.device) * slots + batch["label"]
        ]
        exist, strength = exist[truth], strength[truth]
        valid = flat["frag_valid"][truth].float()
        target = flat["frag_hit"][truth].float()
        observed = flat["frag_obs"][truth]
        positive = target * valid
        negative = (1 - target) * valid
        losses = F.binary_cross_entropy_with_logits(exist, target, reduction="none")
        bce = 0.5 * (losses * positive).sum(dim=-1) / positive.sum(dim=-1).clamp(
            min=1
        ) + 0.5 * (losses * negative).sum(dim=-1) / negative.sum(dim=-1).clamp(min=1)
        error = F.smooth_l1_loss(strength, observed, beta=0.1, reduction="none")
        intensity = 0.5 * (error * positive).sum(dim=-1) / positive.sum(dim=-1).clamp(
            min=1
        ) + 0.5 * (error * negative).sum(dim=-1) / negative.sum(dim=-1).clamp(min=1)
        seen = positive.sum(dim=-1) > 0
        similar = cosine(strength * valid, observed * valid)
        agreement = torch.where(seen, 1 - similar, 0.0).sum() / seen.sum().clamp(min=1)
        return {
            "loss": bce.mean() + intensity.mean() + agreement,
            "bce": bce,
            "intensity": intensity,
            "cosine": similar,
            "seen": seen,
        }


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


def s98_preference(logits: torch.Tensor, batch: dict) -> tuple[torch.Tensor, ...]:
    label = batch["label"][:, None]
    order = batch["s98_rank"].long()
    truth = order.gather(1, label).squeeze(1)
    rivals = order.masked_fill(~batch["candidate_valid"], torch.iinfo(order.dtype).max)
    rivals = rivals.scatter(1, label, torch.iinfo(order.dtype).max)
    best = rivals.argmin(dim=1, keepdim=True)
    wrong = rivals.gather(1, best).squeeze(1) < truth
    prefers = logits.gather(1, label) > logits.gather(1, best)
    return wrong, prefers.squeeze(1).float()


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
        logits, forward = self.model(batch)
        listwise = list_losses(
            logits, batch["candidate_valid"], batch["label"], self.options.smoothing
        ).mean()
        loss = listwise + self.options.forward_weight * forward["loss"]
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/list", listwise)
        self.log("train/fwd_loss", forward["loss"])
        return loss

    def on_validation_epoch_start(self) -> None:
        self.sums = {}

    def add(self, name: str, values: torch.Tensor, where: torch.Tensor) -> None:
        where = where.float()
        total = torch.stack([(values.float() * where).sum(), where.sum()]).double()
        self.sums[name] = self.sums.get(name, 0) + total

    def validation_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0):
        logits, forward = self.model(batch)
        prefix = VALIDATION_SETS[dataloader_idx]
        everyone = torch.ones_like(batch["label"], dtype=torch.bool)
        rank = ranks(logits, batch["label"])
        top = (rank == 1).float()
        self.add(f"{prefix}top1", top, everyone)
        if prefix:
            self.add(f"{prefix}coconut_top1", top, batch["coconut"])
            self.add(f"{prefix}other_top1", top, ~batch["coconut"])
            return
        losses = list_losses(logits, batch["candidate_valid"], batch["label"], 0.0)
        self.add("loss", losses, everyone)
        self.add("fwd_bce", forward["bce"], everyone)
        self.add("fwd_int", forward["intensity"], everyone)
        self.add("fwd_cos", forward["cosine"], forward["seen"])
        self.add("coconut_top1", top, batch["coconut"])
        self.add("mrr25", 1.0 / rank.float(), everyone)
        wrong, prefers = s98_preference(logits, batch)
        self.add("s98_wrong_pref", prefers, wrong)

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
