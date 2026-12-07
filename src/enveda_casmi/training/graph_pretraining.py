import math

import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.chemistry import HYDROGEN_CLASSES
from enveda_casmi.data.isomer_pretraining import MIN_WIDTH, WIDTH_STEP
from enveda_casmi.modeling.graph_encoder import GraphEncoder, GraphEncoderConfig
from enveda_casmi.training.runs import (
    ClippedModule,
    constant_schedule,
    linear_decay,
    resumed_optimizer,
    step_schedule,
)

LOW, HIGH = 0.45, 0.75
MIN_KEPT, MIN_DROPPED = 3, 2
CUT_CANDIDATES = 16
PROJECTION = 256
INITIAL_TEMPERATURE = 0.07
MAX_SCALE = math.log(100.0)
MASKED = -1e4
VALIDATION_SEED = 20261207
DIFFICULTIES = ("easy", "mid", "hard")


def doublings(adjacency: torch.Tensor) -> list[torch.Tensor]:
    powers = [adjacency]
    for _ in range(max(1, math.ceil(math.log2(max(adjacency.shape[-1] - 1, 2))))):
        powers.append((powers[-1] @ powers[-1]).clamp(max=1))
    return powers


def closure(adjacency: torch.Tensor) -> torch.Tensor:
    return doublings(adjacency)[-1] > 0


def random_pick(options: torch.Tensor, generator) -> tuple[torch.Tensor, torch.Tensor]:
    flat = options.flatten(1)
    noise = torch.rand(flat.shape, device=flat.device, generator=generator)
    choice = torch.where(flat, noise, -1.0).argmax(dim=1)
    return choice, flat.any(dim=1)


def cut_components(
    base: torch.Tensor, cuts: list[tuple[torch.Tensor, torch.Tensor]]
) -> torch.Tensor:
    rows, count = cuts[0][0].shape
    size = base.shape[-1]
    cut = base.unsqueeze(1).repeat(1, count, 1, 1)
    owner = torch.arange(rows, device=base.device)[:, None].expand(rows, count)
    slot = torch.arange(count, device=base.device)[None].expand(rows, count)
    for start, end in cuts:
        cut[owner, slot, start, end] = 0
        cut[owner, slot, end, start] = 0
    reach = closure(cut.view(rows * count, size, size)).view(rows, count, size, size)
    return torch.stack(
        [reach[owner, slot, atom] for pair in cuts for atom in pair], dim=2
    )


def in_range(options: torch.Tensor, low: torch.Tensor, high: torch.Tensor):
    sizes = options.sum(dim=-1)
    shape = (-1,) + (1,) * (sizes.dim() - 1)
    return (sizes >= low.view(shape)) & (sizes <= high.view(shape))


def grown(
    base: torch.Tensor, mask: torch.Tensor, target: torch.Tensor, generator
) -> torch.Tensor:
    seed = torch.multinomial(mask.float(), 1, generator=generator).squeeze(1)
    inner = F.one_hot(seed, mask.shape[1]).half().unsqueeze(1)
    powers = doublings(base)
    for power in reversed(powers):
        candidate = (inner @ power).clamp(max=1)
        smaller = candidate.sum(dim=-1, keepdim=True) < target.view(-1, 1, 1)
        inner = torch.where(smaller, candidate, inner)
    outer = (inner @ powers[0]).squeeze(1) > 0
    inner = inner.squeeze(1) > 0
    shell = outer & ~inner
    need = target - inner.sum(dim=1)
    noise = torch.rand(shell.shape, device=shell.device, generator=generator)
    rank = (
        torch.where(shell, noise, -1.0).argsort(dim=1, descending=True).argsort(dim=1)
    )
    return inner | (shell & (rank < need.unsqueeze(1)))


def single_stage(
    base: torch.Tensor,
    linked: torch.Tensor,
    bond_noise: torch.Tensor,
    choice_noise: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
):
    rows, size = linked.shape[:2]
    noise = torch.where(torch.triu(linked, 1), bond_noise, -1.0)
    scores, picks = noise.flatten(1).topk(CUT_CANDIDATES, dim=1)
    usable = scores >= 0
    starts, ends = picks // size, picks % size
    options = cut_components(base, [(starts, ends)])
    allowed = (usable.unsqueeze(-1) & in_range(options, low, high)).flatten(1)
    choice = torch.where(allowed, choice_noise, -1.0).argmax(dim=1)
    owner = torch.arange(rows, device=base.device)
    keep = options.flatten(1, 2)[owner, choice]
    bridge = ~options[:, :, 0].gather(2, ends.unsqueeze(-1)).squeeze(-1)
    return keep, allowed.any(dim=1), starts, ends, usable, bridge


@torch.no_grad()
def cleave(
    atoms: torch.Tensor,
    bonds: torch.Tensor,
    hydrogens: torch.Tensor,
    mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    with torch.autocast(bonds.device.type, enabled=False):
        rows, size = mask.shape
        device = bonds.device
        atoms_in = mask.sum(dim=1)
        low = torch.clamp(torch.ceil(LOW * atoms_in), min=MIN_KEPT)
        high = torch.minimum(torch.floor(HIGH * atoms_in), atoms_in - MIN_DROPPED)
        linked = bonds > 0
        eye = torch.eye(size, device=device, dtype=torch.bool)
        base = (linked | (eye & mask.unsqueeze(-1))).half()
        bond_noise = torch.rand((rows, size, size), device=device, generator=generator)
        choice_noise = torch.rand(
            (rows, 2 * CUT_CANDIDATES), device=device, generator=generator
        )
        keep, found, starts, ends, usable, bridge = single_stage(
            base, linked, bond_noise, choice_noise, low, high
        )
        stage = torch.where(found, 0, 2)
        missing = torch.nonzero(~found).squeeze(1)
        if len(missing):
            first, second = torch.triu_indices(
                CUT_CANDIDATES, CUT_CANDIDATES, 1, device=device
            )

            def pick(values: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
                return values[missing][:, slots]

            pair_options = cut_components(
                base[missing],
                [
                    (pick(starts, first), pick(ends, first)),
                    (pick(starts, second), pick(ends, second)),
                ],
            )
            pair_usable = (
                pick(usable, first)
                & pick(usable, second)
                & (pick(bridge, first) == pick(bridge, second))
            )
            pair_allowed = pair_usable.unsqueeze(-1) & in_range(
                pair_options, low[missing], high[missing]
            )
            pair_choice, pair_found = random_pick(pair_allowed, generator)
            place = torch.arange(len(missing), device=device)
            chosen = pair_options.flatten(1, 2)[place, pair_choice]
            keep[missing] = torch.where(pair_found.unsqueeze(1), chosen, keep[missing])
            stage[missing] = torch.where(pair_found, 1, 2)
        rest = torch.nonzero(stage == 2).squeeze(1)
        if len(rest):
            fraction = LOW + (HIGH - LOW) * torch.rand(
                len(rest), device=device, generator=generator
            )
            target = torch.clamp(
                torch.round(fraction * atoms_in[rest]), low[rest], high[rest]
            )
            keep[rest] = grown(base[rest], mask[rest], target, generator)
        keep = keep & mask
        kept_pairs = keep.unsqueeze(2) & keep.unsqueeze(1)
        broken = (bonds * (keep.unsqueeze(2) & ~keep.unsqueeze(1))).sum(dim=-1)
        sub_bonds = bonds * kept_pairs
        sub_hydrogens = (hydrogens + broken).clamp(max=HYDROGEN_CLASSES - 1) * keep
        order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)
        width = int(keep.sum(dim=1).max())
        width = max(MIN_WIDTH, -(-width // WIDTH_STEP) * WIDTH_STEP)
        order = order[:, :width]
        sub_bonds = sub_bonds.gather(1, order.unsqueeze(-1).expand(rows, width, size))
        sub_bonds = sub_bonds.gather(2, order.unsqueeze(1).expand(rows, width, width))
        return (
            atoms.gather(1, order) * keep.gather(1, order),
            sub_bonds,
            sub_hydrogens.gather(1, order),
            keep.gather(1, order),
        ), stage


def query_losses(
    logits: torch.Tensor, valid: torch.Tensor, smoothing: float
) -> torch.Tensor:
    keys = valid.unsqueeze(1)
    logp = logits.masked_fill(~keys, MASKED).log_softmax(dim=-1).masked_fill(~keys, 0)
    count = valid.sum(dim=-1).clamp(min=1).view(-1, 1, 1)
    eye = torch.eye(logits.shape[-1], device=logits.device)
    target = (1 - smoothing) * eye + smoothing * keys / count
    return -(target * logp).sum(dim=-1)


def contrastive(
    queries: torch.Tensor,
    keys: torch.Tensor,
    valid: torch.Tensor,
    scale: torch.Tensor,
    smoothing: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = scale * queries @ keys.transpose(1, 2)
    losses = 0.5 * (
        query_losses(logits, valid, smoothing)
        + query_losses(logits.transpose(1, 2), valid, smoothing)
    )
    hits = logits.masked_fill(~valid.unsqueeze(1), MASKED).argmax(dim=-1)
    correct = hits == torch.arange(logits.shape[-1], device=logits.device)
    return losses, correct


class GraphIsomerPretraining(ClippedModule):
    def __init__(self, settings: dict):
        super().__init__()
        self.save_hyperparameters(settings)
        self.settings = settings
        self.encoder = GraphEncoder(
            GraphEncoderConfig.model_validate(settings["encoder"])
        )
        dim = self.encoder.config.dim
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
            nn.Linear(dim, PROJECTION),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / INITIAL_TEMPERATURE)))
        self.isomers = settings["isomers"]
        self.smoothing = settings["smoothing"]
        self.cooldown: tuple[int, dict] | None = None
        self.val_loss: float | None = None
        self.sums: dict[str, torch.Tensor] = {}

    def compile_encoder(self) -> None:
        self.encoder.forward = torch.compile(self.encoder.forward, dynamic=False)

    def embed(self, atoms, bonds, hydrogens, mask) -> torch.Tensor:
        molecule = self.encoder(atoms.long(), bonds.long(), hydrogens.long(), mask)[0]
        return F.normalize(self.head(molecule).float(), dim=-1)

    def scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(max=MAX_SCALE).exp()

    def views(self, batch: dict, generator=None):
        graph = (batch["atoms"], batch["bonds"], batch["hydrogens"], batch["atom_mask"])
        sub, stage = cleave(*(part.long() for part in graph[:3]), graph[3], generator)
        shape = (-1, self.isomers, PROJECTION)
        full = self.embed(*graph).view(shape)
        cleaved = self.embed(*sub).view(shape)
        valid = batch["valid"].view(-1, self.isomers)
        with torch.autocast(self.device.type, enabled=False):
            losses, correct = contrastive(
                cleaved, full, valid, self.scale(), self.smoothing
            )
        return losses, correct, valid, stage

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        losses, _, valid, _ = self.views(batch)
        loss = (losses * valid).sum() / valid.sum()
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/scale", self.logit_scale.detach().exp())
        return loss

    def on_validation_epoch_start(self) -> None:
        self.sums = {}

    def add(self, name: str, values: torch.Tensor, where: torch.Tensor) -> None:
        total = torch.stack([(values * where).sum(), where.sum()]).double()
        self.sums[name] = self.sums.get(name, 0) + total

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(VALIDATION_SEED + batch_idx)
        losses, correct, valid, _ = self.views(batch, generator)
        coconut = batch["coconut"].unsqueeze(1).expand_as(valid)
        difficulty = batch["difficulty"].view_as(valid)
        correct = correct.float()
        self.add("loss", losses, valid)
        self.add("coconut_loss", losses, valid & coconut)
        self.add("pubchem_loss", losses, valid & ~coconut)
        self.add("top1", correct, valid)
        self.add("top1_coconut", correct, valid & coconut)
        self.add("top1_pubchem", correct, valid & ~coconut)
        for level, name in enumerate(DIFFICULTIES):
            self.add(f"top1_{name}", correct, valid & (difficulty == level))

    def on_validation_epoch_end(self) -> None:
        for name, (total, count) in self.sums.items():
            self.log(f"val/{name}", (total / count.clamp(min=1)).float())
        self.val_loss = float(self.sums["loss"][0] / self.sums["loss"][1])

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["val_loss"] = self.val_loss

    def configure_optimizers(self):
        decay = [p for p in self.parameters() if p.ndim >= 2]
        other = [p for p in self.parameters() if p.ndim < 2]
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.settings["weight_decay"]},
                {"params": other, "weight_decay": 0.0},
            ],
            lr=self.settings["learning_rate"],
            betas=(0.9, 0.95),
            fused=True,
        )
        if self.cooldown is None:
            return step_schedule(
                optimizer, constant_schedule(optimizer, self.settings["warmup_steps"])
            )
        steps, state = self.cooldown
        resumed_optimizer(optimizer, state)
        return step_schedule(optimizer, linear_decay(optimizer, steps))
