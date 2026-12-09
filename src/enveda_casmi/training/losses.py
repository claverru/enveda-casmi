import torch
import torch.nn.functional as F

from enveda_casmi.chemistry import HYDROGEN_CLASSES
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.graph import small_rings
from enveda_casmi.modeling.model import MoleculeModel
from enveda_casmi.modeling.tokens import SpectrumTokens

FOCUS_STEPS = (5, 26)
REWIRE_FRACTION = 0.5
REWIRE_SWAPS = 2
INPAINT_FRACTION = 0.5
REFINE_FRACTION = 0.5
REFINE_FLIP = 0.1
RELEASE_STEP = 10


def chosen_nll(
    scores: torch.Tensor, owners: torch.Tensor, sizes: torch.Tensor
) -> torch.Tensor:
    peaks = scores.new_zeros(len(sizes)).scatter_reduce(
        0, owners, scores.detach(), "amax", include_self=False
    )
    shifted = scores - peaks[owners]
    totals = scores.new_zeros(len(sizes)).index_add(0, owners, shifted.exp())
    firsts = sizes.cumsum(0) - sizes
    return (totals.log() - shifted[firsts]).log1p().mean()


def rewired(bonds: torch.Tensor) -> torch.Tensor:
    size = bonds.shape[1]
    if size * size < 2:
        return bonds
    rows = torch.arange(len(bonds), device=bonds.device)
    chosen = torch.rand(len(bonds), device=bonds.device) < REWIRE_FRACTION
    for _ in range(REWIRE_SWAPS):
        single = (bonds == 1).triu(1).flatten(1).float()
        enough = single.sum(dim=1) >= 2
        picks = (torch.rand_like(single) * single).topk(2, dim=1).indices
        first, first_end = picks[:, 0] // size, picks[:, 0] % size
        second, second_end = picks[:, 1] // size, picks[:, 1] % size
        flipped = torch.rand(len(bonds), device=bonds.device) < 0.5
        second, second_end = (
            torch.where(flipped, second_end, second),
            torch.where(flipped, second, second_end),
        )
        distinct = (
            (first != second)
            & (first != second_end)
            & (first_end != second)
            & (first_end != second_end)
        )
        free = (bonds[rows, first, second_end] == 0) & (
            bonds[rows, second, first_end] == 0
        )
        applied = chosen & enough & distinct & free
        for left, right, value in (
            (first, first_end, 0),
            (second, second_end, 0),
            (first, second_end, 1),
            (second, first_end, 1),
        ):
            updated = torch.where(applied, value, bonds[rows, left, right])
            bonds[rows, left, right] = updated
            bonds[rows, right, left] = updated
    return bonds


def inpainting(
    bonds: torch.Tensor, scaffold: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    draw = torch.rand(len(bonds), device=bonds.device)
    refined = draw < INPAINT_FRACTION * REFINE_FRACTION
    locked = (
        (draw < INPAINT_FRACTION)[:, None, None]
        & scaffold[:, :, None]
        & scaffold[:, None, :]
    )
    flips = (torch.rand(bonds.shape, device=bonds.device) < REFINE_FLIP).triu(1)
    flips = (
        (flips | flips.transpose(1, 2))
        & refined[:, None, None]
        & ((bonds == 1) | (bonds == 2))
    )
    return locked, torch.where(flips, 3 - bonds, bonds), refined


GRAPH_KEYS = ("atoms", "atom_mask", "bonds", "hydrogens", "formulas")


def graph_losses(
    model: MoleculeModel,
    config: ExperimentConfig,
    batch: dict,
    tokens: SpectrumTokens,
    every_graph: bool = False,
) -> dict:
    keys = GRAPH_KEYS + ("scaffold",) if "scaffold" in batch else GRAPH_KEYS
    if every_graph:
        batch = {key: batch[key] for key in keys}
    else:
        kept = batch["atom_mask"].any(dim=1).nonzero().squeeze(1)
        if len(kept) == 0:
            zero = tokens.values.sum() * 0.0
            return dict.fromkeys(
                ("graph", "hydrogens", "valence", "hydrogen_total"), zero
            )
        batch = {key: batch[key][kept] for key in keys}
        tokens = tokens.select(kept)
    mask = batch["atom_mask"]
    steps = torch.randint(
        1, model.diffusion.steps + 1, (len(mask),), device=mask.device
    )
    focused = torch.randint(*FOCUS_STEPS, (len(mask),), device=mask.device)
    chosen = torch.rand(len(mask), device=mask.device)
    steps = torch.where(chosen < config.diffusion.focus_fraction, focused, steps)
    if "scaffold" in batch:
        locked, anchors, refined = inpainting(batch["bonds"], batch["scaffold"])
        held = torch.randint(
            RELEASE_STEP, model.diffusion.steps + 1, (len(mask),), device=mask.device
        )
        steps = torch.where(locked.any(dim=2).any(dim=1) & ~refined, held, steps)
    noisy = rewired(model.diffusion.noise(batch["bonds"], steps, mask))
    if "scaffold" in batch:
        noisy = torch.where(locked, anchors, noisy)
    noisy_hydrogens = model.diffusion.noise_hydrogens(
        batch["hydrogens"], batch["atoms"], steps, mask
    )
    logits, hydrogen_logits = model.denoiser(
        batch["atoms"],
        noisy,
        noisy_hydrogens,
        steps / model.diffusion.steps,
        batch["formulas"],
        model.denoiser.prepare(tokens),
        mask,
    )
    pairs = model.diffusion.pair_mask(mask).triu(1)
    graph = F.cross_entropy(
        logits.flatten(0, 2), batch["bonds"].flatten(), reduction="none"
    ).view_as(pairs)
    three_rings, four_rings = small_rings(noisy)
    ring_pairs = (three_rings | four_rings).to(graph.dtype)
    weights = (1 + (config.trainer.ring_weight - 1) * ring_pairs) * pairs
    graph = (graph.masked_fill(~pairs, 0.0) * weights).sum() / weights.sum().clamp(
        min=1
    )
    orders = model.denoiser.orders
    symmetric = pairs | pairs.transpose(1, 2)
    classes = torch.arange(HYDROGEN_CLASSES, device=mask.device, dtype=orders.dtype)
    expected_hydrogens = hydrogen_logits.float().softmax(-1) @ classes
    expected = ((logits.float().softmax(-1) @ orders) * symmetric).sum(dim=2)
    target = orders[batch["bonds"]].sum(dim=2) + batch["hydrogens"]
    atoms = mask.sum().clamp(min=1)
    valence = ((expected + expected_hydrogens - target) ** 2 * mask).sum() / atoms
    graphs = mask.any(dim=1).float()
    hydrogen_total = (
        F.huber_loss(
            (expected_hydrogens * mask).sum(dim=1),
            batch["formulas"][:, 0].float(),
            reduction="none",
        )
        * graphs
    ).sum() / graphs.sum().clamp(min=1)
    hydrogens = F.cross_entropy(
        hydrogen_logits.float().flatten(0, 1),
        batch["hydrogens"].flatten(),
        reduction="none",
    ).view_as(mask)
    hydrogens = (hydrogens * mask).sum() / atoms
    return {
        "graph": graph,
        "hydrogens": config.trainer.hydrogen_weight * hydrogens,
        "valence": config.trainer.valence_weight * valence,
        "hydrogen_total": config.trainer.hydrogen_total_weight * hydrogen_total,
    }
