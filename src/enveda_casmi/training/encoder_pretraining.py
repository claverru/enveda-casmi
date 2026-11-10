import copy
import math
from pathlib import Path

import pytorch_lightning as L
import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.encoder import SpectrumBackbone
from enveda_casmi.modeling.peaks import MZ_FREQUENCIES, PEAK_INPUTS, encode_mz
from enveda_casmi.training.runs import (
    LOG_STEPS,
    RECOMPILE_LIMIT,
    clip_gradients,
    warmed_pass_decay,
)

DONOR_TOLERANCE = 0.01
ENCODER_PREFIX = "encoder."
NOMINAL_MASSES = 2048
DEFECT_WEIGHT = 10.0
DETECTION_WEIGHT = 50.0
GENERATOR_HEADS = 4
TEACHER_DECAY = 0.999
ISOTOPE_SPACING = 1.00336
ISOTOPE_TOLERANCE = 0.005
HELDOUT_DONORS = 3
SHARPNESS = 40.0
RESCAN_PPM = 10.0
RESCAN_SECONDS = 30.0
RESCAN_TEMPERATURE = 0.05
RESCAN_PRECURSOR = 1000.0
DINO_PROTOTYPES = 4096
DINO_HIDDEN = 1024
DINO_BOTTLENECK = 128
DINO_STUDENT_TEMPERATURE = 0.1
DINO_TEACHER_TEMPERATURE = 0.04
DINO_CENTRE_MOMENTUM = 0.9
DINO_TEACHER_START = 0.996
DINO_GLOBAL_PEAKS = 32
DINO_LOCAL_PEAKS = 16
DINO_WINDOW = 0.4
DINO_GAMMA = 0.3
DINO_REGION = 1.5
KOLEO_WEIGHT = 0.1
SWAP_FRACTION = 0.3
SWAP_TOLERANCE = 0.1
SINKHORN_ITERATIONS = 3
SINKHORN_PROTOTYPES = 1024
NOMINAL_DONORS = 4
NOMINAL_SHARE = 0.5


def masked_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / weights.sum().clamp(min=1)


def isotope_partners(mzs: torch.Tensor) -> torch.Tensor:
    valid = mzs > 0
    gaps = (mzs.unsqueeze(1) - mzs.unsqueeze(2)).abs()
    return ((gaps - ISOTOPE_SPACING).abs() < ISOTOPE_TOLERANCE) & (
        valid.unsqueeze(1) & valid.unsqueeze(2)
    )


def isotope_closed(mzs: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    return chosen | (isotope_partners(mzs) & chosen.unsqueeze(1)).any(dim=2)


def isotope_draws(mzs: torch.Tensor) -> torch.Tensor:
    valid = mzs > 0
    gaps = mzs.unsqueeze(2) - mzs.unsqueeze(1)
    lighter = ((gaps - ISOTOPE_SPACING).abs() < ISOTOPE_TOLERANCE) & (
        valid.unsqueeze(1) & valid.unsqueeze(2)
    )
    has = lighter.any(dim=2)
    source = lighter.float().argmax(dim=2)
    draws = torch.rand_like(mzs)
    for _ in range(2):
        draws = torch.where(has, draws.gather(1, source), draws)
    return draws


class PrototypeHead(nn.Module):
    def __init__(self, dim: int, prototypes: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, DINO_HIDDEN),
            nn.GELU(),
            nn.Linear(DINO_HIDDEN, DINO_HIDDEN),
            nn.GELU(),
            nn.Linear(DINO_HIDDEN, DINO_BOTTLENECK),
        )
        self.prototypes = nn.Parameter(torch.randn(prototypes, DINO_BOTTLENECK))

    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        points = self.layers(queries)
        with torch.autocast(points.device.type, enabled=False):
            return (
                F.normalize(points.float(), dim=-1)
                @ F.normalize(self.prototypes.float(), dim=-1).T
            )


def balanced_assignments(logits: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    scores = logits.float() / DINO_TEACHER_TEMPERATURE
    plan = torch.exp(scores - scores.max()).T * present
    plan = plan / plan.sum().clamp(min=1e-12)
    prototypes = plan.shape[0]
    count = present.sum().clamp(min=1)
    for _ in range(SINKHORN_ITERATIONS):
        plan = plan / plan.sum(dim=1, keepdim=True).clamp(min=1e-12) / prototypes
        plan = plan / plan.sum(dim=0, keepdim=True).clamp(min=1e-12) / count
        plan = plan * present
    return (plan * count).T


def mass_targets(mzs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nominal = mzs.round()
    return nominal.long().clamp(0, NOMINAL_MASSES - 1), mzs - nominal


class MassHead(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.nominal = nn.Linear(dim, NOMINAL_MASSES)
        self.defect = nn.Linear(dim, 1)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.nominal(tokens).float(), self.defect(tokens).squeeze(-1).float()

    def loss(
        self, tokens: torch.Tensor, mzs: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        index = hidden.nonzero(as_tuple=True)
        logits, defects = self(tokens[index])
        nominal, defect = mass_targets(mzs[index])
        loss = F.cross_entropy(logits, nominal) + DEFECT_WEIGHT * F.mse_loss(
            defects, defect
        )
        accuracy = (logits.argmax(-1) == nominal).float().mean()
        return loss, accuracy, logits, defects, index


class Generator(nn.Module):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        width = config.encoder_pretraining.generator_dim
        self.inputs = nn.Linear(PEAK_INPUTS, width)
        self.signals = nn.Linear(2, width)
        self.context = nn.Linear(2 * MZ_FREQUENCIES, width)
        self.blank = nn.Parameter(torch.zeros(width))
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=width,
                nhead=GENERATOR_HEADS,
                dim_feedforward=4 * width,
                dropout=config.model.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            config.encoder_pretraining.generator_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(width)
        self.head = MassHead(width)

    def forward(self, batch: dict, hidden: torch.Tensor) -> torch.Tensor:
        precursors = batch["precursors"].unsqueeze(1)
        mzs = batch["mzs"]
        intensities = batch["intensities"]
        strengths = intensities / intensities.max(dim=1, keepdim=True).values.clamp(
            min=1e-9
        )
        masses = self.inputs(
            torch.cat([encode_mz(mzs), encode_mz(precursors - mzs)], dim=-1)
        )
        masses = torch.where(hidden.unsqueeze(-1), self.blank.to(masses.dtype), masses)
        signals = self.signals(torch.stack([strengths, strengths.sqrt()], dim=-1))
        context = self.context(encode_mz(batch["precursors"])).unsqueeze(1)
        tokens = self.layers(masses + signals + context, src_key_padding_mask=mzs == 0)
        return self.norm(tokens)


class EncoderPretrainingModule(L.LightningModule):
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = ExperimentConfig.model_validate(config)
        self.objective = self.config.encoder_pretraining.objective
        dim = self.config.model.dim
        self.backbone = SpectrumBackbone(self.config)
        if self.objective in ("replaced", "generator", "samerun", "graded"):
            self.detector = nn.Linear(dim, 1)
        if self.objective == "generator":
            self.generator = Generator(self.config)
        if self.objective in ("masked", "latent"):
            self.blank = nn.Parameter(torch.zeros(dim))
        if self.objective == "masked":
            self.head = MassHead(dim)
        if self.objective == "latent":
            self.regressor = nn.Linear(dim, dim)
            self.teacher = copy.deepcopy(self.backbone).requires_grad_(False)
        if self.objective == "intensity":
            self.hush = nn.Parameter(torch.zeros(dim))
            self.ranker = nn.Linear(dim, 1)
        if self.objective == "mixed":
            self.detector = nn.Linear(dim, 3)
        if self.objective == "gauge":
            self.detector = nn.Linear(dim, 1)
            self.gauge = nn.Linear(dim, 1)
        if self.objective in ("dino", "sinkhorn"):
            prototypes = (
                SINKHORN_PROTOTYPES if self.objective == "sinkhorn" else DINO_PROTOTYPES
            )
            self.projector = PrototypeHead(dim, prototypes)
            self.teacher = copy.deepcopy(self.backbone).requires_grad_(False)
            self.teacher_projector = copy.deepcopy(self.projector).requires_grad_(False)
            self.register_buffer("centre", torch.zeros(prototypes))
        if self.objective == "heldout":
            self.candidates = nn.Sequential(
                nn.Linear(PEAK_INPUTS, dim), nn.GELU(), nn.Linear(dim, dim)
            )

    def setup(self, stage: str) -> None:
        torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
        torch._dynamo.config.specialize_float = True
        torch.fx.experimental._config.use_duck_shape = False
        torch._inductor.config.shape_padding = False
        torch._inductor.config.triton.coalesce_tiling_analysis = False
        self.compiled_losses = torch.compile(self.losses, dynamic=True)

    def sampled(self, mzs: torch.Tensor, fraction: float) -> torch.Tensor:
        return (torch.rand_like(mzs) < fraction) & (mzs > 0)

    def detection(
        self, batch: dict, corrupted: torch.Tensor, replaced: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        changed = dict(batch)
        changed["mzs"] = corrupted
        tokens, _, _, _ = self.backbone.backbone_tokens(changed)
        logits = self.detector(tokens[:, 1:]).squeeze(-1).float()
        targets = replaced.float()
        weights = (batch["mzs"] > 0).float()
        loss = masked_mean(
            F.binary_cross_entropy_with_logits(logits, targets, reduction="none"),
            weights,
        )
        accuracy = masked_mean(((logits > 0).float() == targets).float(), weights)
        return loss, accuracy

    def donors(self, precursors: torch.Tensor) -> torch.Tensor:
        size = len(precursors)
        device = precursors.device
        order = precursors.argsort()
        rank = torch.empty_like(order)
        rank[order] = torch.arange(size, device=device)
        window = self.config.encoder_pretraining.donor_window
        steps = torch.randint(1, window + 1, (size,), device=device)
        signs = torch.randint(0, 2, (size,), device=device) * 2 - 1
        return order[(rank + steps * signs) % size]

    def clean_masses(
        self, mzs: torch.Tensor, precursors: torch.Tensor, chosen: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mzs > 0
        donors = self.donors(precursors)
        pool = mzs[donors]
        shuffled = pool.gather(
            1, torch.rand_like(pool).masked_fill(pool == 0, 2.0).argsort(dim=1)
        )
        slots = (
            torch.rand_like(mzs).masked_fill(~chosen, 2.0).argsort(dim=1).argsort(dim=1)
        )
        drawn = shuffled.gather(1, slots)
        collide = (
            ((drawn.unsqueeze(2) - mzs.unsqueeze(1)).abs() < DONOR_TOLERANCE)
            & valid.unsqueeze(1)
        ).any(dim=2)
        distinct = (precursors[donors] - precursors).abs() > DONOR_TOLERANCE
        usable = (
            chosen
            & (drawn > 0)
            & (drawn < precursors[:, None])
            & ~collide
            & distinct[:, None]
        )
        return drawn, usable

    def replaced_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        chosen = self.sampled(mzs, self.config.encoder_pretraining.replace_fraction)
        drawn, replaced = self.clean_masses(mzs, batch["precursors"], chosen)
        loss, accuracy = self.detection(
            batch, torch.where(replaced, drawn, mzs), replaced
        )
        return {
            "loss": loss,
            "accuracy": accuracy,
            "replaced": masked_mean(replaced.float(), (mzs > 0).float()),
        }

    def graded_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        precursors = batch["precursors"]
        valid = mzs > 0
        size, width = mzs.shape
        chosen = self.sampled(mzs, self.config.encoder_pretraining.replace_fraction)
        drawn, usable = self.clean_masses(mzs, precursors, chosen)
        donors = torch.stack(
            [self.donors(precursors) for _ in range(NOMINAL_DONORS)], dim=1
        )
        distinct = (precursors[donors] - precursors[:, None]).abs() > DONOR_TOLERANCE
        pool = (mzs[donors] * distinct.unsqueeze(2)).flatten(1)
        clash = (
            ((pool.unsqueeze(2) - mzs.unsqueeze(1)).abs() < DONOR_TOLERANCE)
            & valid.unsqueeze(1)
        ).any(dim=2)
        pool = pool.masked_fill(clash | (pool >= precursors[:, None]), 0.0)
        match = (pool.unsqueeze(1).round() == mzs.unsqueeze(2).round()) & (
            pool.unsqueeze(1) > 0
        )
        picks = (
            torch.rand(size, width, pool.shape[1], device=mzs.device)
            .masked_fill(~match, -1.0)
            .argmax(dim=2)
        )
        exact = chosen & match.any(dim=2) & (torch.rand_like(mzs) < NOMINAL_SHARE)
        drawn = torch.where(exact, pool.gather(1, picks), drawn)
        replaced = exact | usable
        earlier = torch.ones(width, width, dtype=torch.bool, device=mzs.device).tril(-1)
        repeated = (
            (drawn.unsqueeze(2) == drawn.unsqueeze(1)) & replaced.unsqueeze(1) & earlier
        ).any(dim=2)
        replaced = replaced & ~repeated
        loss, accuracy = self.detection(
            batch, torch.where(replaced, drawn, mzs), replaced
        )
        return {
            "loss": loss,
            "accuracy": accuracy,
            "replaced": masked_mean(replaced.float(), valid.float()),
            "exact": masked_mean((exact & replaced).float(), replaced.float()),
        }

    def generator_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        hidden = self.sampled(mzs, self.config.encoder_pretraining.replace_fraction)
        generated, generated_accuracy, logits, defects, index = (
            self.generator.head.loss(self.generator(batch, hidden), mzs, hidden)
        )
        with torch.no_grad():
            limit = batch["precursors"][index[0]].round().clamp(max=NOMINAL_MASSES - 1)
            masses = torch.arange(NOMINAL_MASSES, device=mzs.device)
            allowed = (masses >= 1) & (masses <= limit.unsqueeze(-1))
            noise = -torch.log(-torch.log(torch.rand_like(logits).clamp(min=1e-9)))
            drawn = (logits + noise).masked_fill(~allowed, -torch.inf).argmax(-1)
            fakes = mzs.index_put(index, drawn.float() + defects.clamp(-0.5, 0.5))
            replaced = hidden & ((fakes - mzs).abs() > DONOR_TOLERANCE)
        detection, accuracy = self.detection(batch, fakes, replaced)
        return {
            "loss": generated + DETECTION_WEIGHT * detection,
            "accuracy": accuracy,
            "generator": generated,
            "generator_accuracy": generated_accuracy,
        }

    def masked_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        hidden = self.sampled(mzs, self.config.encoder_pretraining.mask_fraction)
        tokens, _, _, _ = self.backbone.backbone_tokens(batch, hidden, self.blank)
        loss, accuracy, _, _, _ = self.head.loss(tokens[:, 1:], mzs, hidden)
        return {"loss": loss, "accuracy": accuracy}

    def latent_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        hidden = self.sampled(mzs, self.config.encoder_pretraining.mask_fraction)
        with torch.no_grad():
            targets, padding, _, _ = self.teacher.backbone_tokens(batch)
            valid = (~padding).float().unsqueeze(-1)
            count = valid.sum(dim=1, keepdim=True).clamp(min=1)
            mean = (targets.float() * valid).sum(dim=1, keepdim=True) / count
            spread = (((targets.float() - mean) ** 2) * valid).sum(
                dim=1, keepdim=True
            ) / count
            targets = (targets.float() - mean) / (spread + 1e-5).sqrt()
        tokens, _, _, _ = self.backbone.backbone_tokens(batch, hidden, self.blank)
        predictions = self.regressor(tokens).float()
        weights = torch.cat([torch.ones_like(hidden[:, :1]), hidden], dim=1).float()
        errors = F.smooth_l1_loss(predictions, targets, reduction="none").mean(-1)
        return {"loss": masked_mean(errors, weights)}

    def samerun_losses(self, batch: dict) -> dict:
        return self.replaced_losses(batch)

    def intensity_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        chosen = self.sampled(mzs, self.config.encoder_pretraining.mask_fraction)
        quiet = isotope_closed(mzs, chosen)
        quiet[:, 0] = False
        tokens, _, _, _ = self.backbone.backbone_tokens(
            batch, quiet=quiet, hush=self.hush
        )
        scores = self.ranker(tokens[:, 1:]).squeeze(-1).float()
        scores = scores.masked_fill(~quiet, -torch.inf)
        rows = quiet.any(dim=1)
        logs = torch.log_softmax(scores.masked_fill(~rows.unsqueeze(1), 0.0), dim=1)
        shares = batch["intensities"].float() * quiet
        shares = shares / shares.sum(dim=1, keepdim=True).clamp(min=1e-9)
        losses = -(shares * logs.masked_fill(~quiet, 0.0)).sum(dim=1)
        return {"loss": masked_mean(losses, rows.float())}

    def heldout_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        precursors = batch["precursors"]
        intensities = batch["intensities"]
        valid = mzs > 0
        chosen = self.sampled(mzs, self.config.encoder_pretraining.mask_fraction)
        held = isotope_closed(mzs, chosen) & valid
        kept = dict(batch)
        kept["mzs"] = mzs.masked_fill(held, 0.0)
        kept["intensities"] = intensities.masked_fill(held, 0.0)
        tokens, _, _, _ = self.backbone.backbone_tokens(kept)
        queries = F.normalize(tokens[:, 0].float(), dim=-1)
        own = mzs.masked_fill(~held, 0.0)
        others = [own[self.donors(precursors)] for _ in range(HELDOUT_DONORS)]
        foreign = torch.cat(others, dim=1)
        gaps = (foreign.unsqueeze(2) - mzs.unsqueeze(1)).abs()
        near = (gaps < DONOR_TOLERANCE) & valid.unsqueeze(1)
        foreign_valid = (
            (foreign > 0) & (foreign < precursors.unsqueeze(1)) & ~near.any(dim=2)
        )
        candidates = torch.cat([own, foreign], dim=1)
        usable = torch.cat([held, foreign_valid], dim=1)
        features = torch.cat(
            [
                encode_mz(candidates),
                encode_mz(precursors.unsqueeze(1) - candidates),
            ],
            dim=-1,
        )
        keys = F.normalize(self.candidates(features).float(), dim=-1)
        logits = SHARPNESS * (keys * queries.unsqueeze(1)).sum(dim=-1)
        rows = held.any(dim=1)
        logits = logits.masked_fill(~usable, -torch.inf).masked_fill(
            ~rows.unsqueeze(1), 0.0
        )
        logs = torch.log_softmax(logits, dim=1)[:, : mzs.shape[1]]
        strengths = intensities / intensities.max(dim=1, keepdim=True).values.clamp(
            min=1e-9
        )
        weights = strengths.sqrt() * held
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-9)
        losses = -(weights * logs.masked_fill(~held, 0.0)).sum(dim=1)
        top = logits.argmax(dim=1)
        hit = top < mzs.shape[1]
        return {
            "loss": masked_mean(losses, rows.float()),
            "accuracy": masked_mean(hit.float(), rows.float()),
        }

    def rescan_losses(self, batch: dict) -> dict:
        precursors = batch["precursors"]
        times = batch["times"]
        blind = dict(batch)
        blind["precursors"] = torch.full_like(precursors, RESCAN_PRECURSOR)
        mzs = batch["mzs"]
        dropped = self.sampled(mzs, self.config.encoder_pretraining.mask_fraction)
        dropped[:, 0] = False
        removed = dropped | (mzs >= RESCAN_PRECURSOR)
        blind["mzs"] = mzs.masked_fill(removed, 0.0)
        blind["intensities"] = batch["intensities"].masked_fill(removed, 0.0)
        tokens, _, _, _ = self.backbone.backbone_tokens(blind)
        queries = F.normalize(tokens[:, 0].float(), dim=-1)
        size = len(precursors)
        ppm = (
            (precursors.unsqueeze(0) - precursors.unsqueeze(1)).abs()
            / (precursors.unsqueeze(1))
            * 1e6
        )
        seconds = (times.unsqueeze(0) - times.unsqueeze(1)).abs()
        itself = torch.eye(size, dtype=torch.bool, device=precursors.device)
        positive = (ppm < RESCAN_PPM) & (seconds < RESCAN_SECONDS) & ~itself
        logits = (queries @ queries.T) / RESCAN_TEMPERATURE
        logits = logits.masked_fill(itself, -torch.inf)
        rows = positive.any(dim=1)
        everything = torch.logsumexp(logits, dim=1)
        matched = torch.logsumexp(logits.masked_fill(~positive, -torch.inf), dim=1)
        losses = (everything - matched).masked_fill(~rows, 0.0)
        best = logits.argmax(dim=1)
        hit = positive.gather(1, best.unsqueeze(1)).squeeze(1)
        return {
            "loss": masked_mean(losses, rows.float()),
            "accuracy": masked_mean(hit.float(), rows.float()),
            "paired": rows.float().mean(),
        }

    def dino_view(
        self, batch: dict, keep: torch.Tensor, budget: int
    ) -> tuple[dict, torch.Tensor]:
        order = (~keep).float().argsort(dim=1, stable=True)[:, :budget]
        kept = keep.gather(1, order)
        intensities = batch["intensities"]
        strengths = intensities / intensities.amax(dim=1, keepdim=True).clamp(min=1e-9)
        gamma = torch.exp(DINO_GAMMA * (2 * torch.rand_like(strengths[:, :1]) - 1))
        view = dict(batch)
        view["precursors"] = torch.full_like(batch["precursors"], RESCAN_PRECURSOR)
        view["mzs"] = batch["mzs"].gather(1, order).masked_fill(~kept, 0.0)
        view["intensities"] = (strengths.gather(1, order) ** gamma).masked_fill(
            ~kept, 0.0
        )
        return view, kept.any(dim=1)

    def sinkhorn_losses(self, batch: dict) -> dict:
        return self.dino_losses(batch, balanced=True)

    def dino_losses(self, batch: dict, balanced: bool = False) -> dict:
        size = len(batch["precursors"])
        doubled = {key: torch.cat([value, value]) for key, value in batch.items()}
        mzs = doubled["mzs"]
        precursors = doubled["precursors"].unsqueeze(1)
        draws = isotope_draws(batch["mzs"])
        halves = torch.cat([draws < 0.5, draws >= 0.5])
        allowed = halves & (mzs > 0) & (mzs < precursors - DINO_REGION)
        starts = torch.rand_like(precursors) * (1 - DINO_WINDOW) * precursors
        window = (mzs >= starts) & (mzs < starts + DINO_WINDOW * precursors)
        wholes, whole_rows = self.dino_view(doubled, allowed, DINO_GLOBAL_PEAKS)
        crops, crop_rows = self.dino_view(doubled, allowed & window, DINO_LOCAL_PEAKS)
        present = whole_rows.float()
        with torch.no_grad():
            _, _, _, anchors = self.teacher.backbone_tokens(wholes)
            logits = self.teacher_projector(anchors)
            if balanced:
                targets = balanced_assignments(logits, present)
            else:
                targets = torch.softmax(
                    (logits - self.centre) / DINO_TEACHER_TEMPERATURE, dim=-1
                )
            share = present.unsqueeze(1) / present.sum().clamp(min=1)
            centre = (logits * share).sum(0)
            entropy = masked_mean(
                -(targets * targets.clamp(min=1e-12).log()).sum(-1), present
            )
            usage = (targets * share).sum(0)
            used = torch.exp(-(usage * usage.clamp(min=1e-12).log()).sum())
            targets = targets.roll(size, dims=0)
            paired = whole_rows.roll(size, dims=0)
        _, _, _, queries = self.backbone.backbone_tokens(wholes)
        _, _, _, glimpses = self.backbone.backbone_tokens(crops)
        scores = self.projector(queries) / DINO_STUDENT_TEMPERATURE
        glances = self.projector(glimpses) / DINO_STUDENT_TEMPERATURE
        terms = [
            masked_mean(
                -(targets * torch.log_softmax(values, dim=-1)).sum(-1),
                (rows & paired).float(),
            )
            for values, rows in ((scores, whole_rows), (glances, crop_rows))
        ]
        with torch.autocast(queries.device.type, enabled=False):
            points = F.normalize(queries.float(), dim=-1).view(2, size, -1)
            halved = whole_rows.view(2, size)
            similar = points @ points.transpose(1, 2)
            itself = torch.eye(size, dtype=torch.bool, device=similar.device)
            similar = similar.masked_fill(itself | ~halved.unsqueeze(1), -1.0)
            distance = (2 - 2 * similar.amax(dim=2)).clamp(min=0).sqrt()
            koleo = masked_mean(-torch.log(distance + 1e-6), halved.float())
        agreement = masked_mean(
            (scores.argmax(-1) == targets.argmax(-1)).float(),
            (whole_rows & paired).float(),
        )
        values = {
            "loss": (terms[0] + terms[1]) / 2 + KOLEO_WEIGHT * koleo,
            "global": terms[0],
            "local": terms[1],
            "entropy": entropy,
            "used": used,
            "agreement": agreement,
            "koleo": koleo,
        }
        if not balanced:
            values["centre"] = centre
        return values

    def gauge_losses(self, batch: dict) -> dict:
        settings = self.config.encoder_pretraining
        mzs = batch["mzs"]
        precursors = batch["precursors"]
        valid = mzs > 0
        rates = torch.rand_like(precursors).unsqueeze(1) * 2 * settings.replace_fraction
        drawn, replaced = self.clean_masses(
            mzs, precursors, valid & (torch.rand_like(mzs) < rates)
        )
        changed = dict(batch)
        changed["mzs"] = torch.where(replaced, drawn, mzs)
        tokens, _, _, _ = self.backbone.backbone_tokens(changed)
        logits = self.detector(tokens[:, 1:]).squeeze(-1).float()
        targets = replaced.float()
        weights = valid.float()
        detection = masked_mean(
            F.binary_cross_entropy_with_logits(logits, targets, reduction="none"),
            weights,
        )
        accuracy = masked_mean(((logits > 0).float() == targets).float(), weights)
        shares = targets.sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        estimates = self.gauge(tokens[:, 0]).squeeze(-1).float()
        gauged = F.binary_cross_entropy_with_logits(estimates, shares)
        error = (torch.sigmoid(estimates) - shares).abs().mean()
        return {
            "loss": detection + gauged,
            "accuracy": accuracy,
            "gauge": gauged,
            "gauge_error": error,
        }

    def mixed_losses(self, batch: dict) -> dict:
        settings = self.config.encoder_pretraining
        mzs = batch["mzs"]
        precursors = batch["precursors"]
        intensities = batch["intensities"]
        valid = mzs > 0
        width = mzs.shape[1]
        draws = torch.rand_like(mzs)
        drawn, replaced = self.clean_masses(
            mzs, precursors, valid & (draws < settings.replace_fraction)
        )
        open_peaks = valid & ~isotope_partners(mzs).any(dim=2)
        open_peaks[:, 0] = False
        chosen = (
            open_peaks
            & (draws >= settings.replace_fraction)
            & (draws < settings.replace_fraction + SWAP_FRACTION)
        )
        order = torch.rand_like(mzs).masked_fill(~chosen, 2.0).argsort(dim=1)
        mate_ranks = order.argsort(dim=1) ^ 1
        paired = chosen & (mate_ranks < chosen.sum(dim=1, keepdim=True))
        mates = order.gather(1, mate_ranks.clamp(max=width - 1))
        roots = (
            intensities / intensities.amax(dim=1, keepdim=True).clamp(min=1e-9)
        ).sqrt()
        swapped = paired & ((roots - roots.gather(1, mates)).abs() > SWAP_TOLERANCE)
        changed = dict(batch)
        changed["mzs"] = torch.where(replaced, drawn, mzs)
        changed["intensities"] = torch.where(
            swapped, intensities.gather(1, mates), intensities
        )
        tokens, _, _, _ = self.backbone.backbone_tokens(changed)
        logits = self.detector(tokens[:, 1:]).float()
        targets = replaced.long() + 2 * swapped.long()
        weights = valid.float()
        losses = F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="none"
        ).view_as(weights)
        hits = (logits.argmax(dim=-1) == targets).float()
        return {
            "loss": masked_mean(losses, weights),
            "accuracy": masked_mean(hits, weights),
            "mass_recall": masked_mean(hits, replaced.float()),
            "swap_recall": masked_mean(hits, swapped.float()),
            "swapped": masked_mean(swapped.float(), weights),
        }

    def losses(self, batch: dict) -> dict:
        return getattr(self, f"{self.objective}_losses")(batch)

    def training_step(self, batch: dict, batch_index: int) -> torch.Tensor:
        values = dict(self.compiled_losses(batch))
        self.pending_centre = values.pop("centre", None)
        if batch_index % LOG_STEPS == 0:
            for name, value in values.items():
                self.log(
                    f"train/{name}",
                    value,
                    prog_bar=name == "loss",
                    on_step=True,
                    on_epoch=False,
                )
        return values["loss"]

    @torch.no_grad()
    def on_train_batch_end(self, outputs, batch: dict, batch_index: int) -> None:
        if self.objective == "latent":
            torch._foreach_lerp_(
                list(self.teacher.parameters()),
                list(self.backbone.parameters()),
                1 - TEACHER_DECAY,
            )
        if self.objective in ("dino", "sinkhorn"):
            if self.pending_centre is not None:
                self.centre.lerp_(
                    self.pending_centre.detach(), 1 - DINO_CENTRE_MOMENTUM
                )
            progress = self.global_step / self.trainer.estimated_stepping_batches
            rate = (1 - DINO_TEACHER_START) * (1 + math.cos(math.pi * progress)) / 2
            torch._foreach_lerp_(
                [*self.teacher.parameters(), *self.teacher_projector.parameters()],
                [*self.backbone.parameters(), *self.projector.parameters()],
                rate,
            )

    def encoder_state(self) -> dict:
        return {
            ENCODER_PREFIX + key: value
            for key, value in self.backbone.state_dict().items()
        }

    def on_train_epoch_end(self) -> None:
        directory = Path(self.trainer.default_root_dir)
        self.trainer.save_checkpoint(directory / "checkpoints" / "last.ckpt")
        torch.save(
            self.encoder_state(),
            directory / f"encoder-pass-{self.current_epoch + 1}.pt",
        )

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ) -> None:
        clip_gradients(optimizer, gradient_clip_val)

    def configure_optimizers(self):
        parameters = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.config.encoder_pretraining.learning_rate,
            weight_decay=self.config.trainer.weight_decay,
            fused=True,
        )
        settings = self.config.encoder_pretraining
        scheduler = warmed_pass_decay(
            optimizer,
            settings.warmup_steps,
            self.trainer.estimated_stepping_batches // self.trainer.max_epochs,
            settings.pass_decay,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
