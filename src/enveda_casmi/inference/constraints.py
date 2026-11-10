import torch

from enveda_casmi.chemistry import (
    ALLOWED_VALENCES,
    HYDROGEN_CLASSES,
    MAX_VALENCES,
    VALENCES,
)

FLOOR = 1e-9
BLOCKED = -1e9
MAX_ORDER = 3
ROW_LIMIT = 8


def pick(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = scores.flatten(1)
    best = flat.argmax(dim=1)
    return best, flat.gather(1, best.unsqueeze(1))[:, 0] > BLOCKED / 2


def choose_hydrogens(
    scores: torch.Tensor, atoms: torch.Tensor, mask: torch.Tensor, totals: torch.Tensor
) -> torch.Tensor:
    standard = torch.tensor(VALENCES, device=atoms.device).long()[atoms]
    bonded = (mask.sum(dim=1, keepdim=True) > 1).long()
    ceiling = (standard - bonded).clamp(0, HYDROGEN_CLASSES - 1) * mask
    classes = torch.arange(HYDROGEN_CLASSES, device=atoms.device)
    scores = scores.masked_fill(classes > ceiling.unsqueeze(-1), BLOCKED)
    counts = scores.argmax(dim=-1) * mask
    for _ in range(mask.shape[1] * (HYDROGEN_CLASSES - 1)):
        gap = totals - counts.sum(dim=1)
        if not gap.any():
            break
        now = scores.gather(-1, counts.unsqueeze(-1))[..., 0]
        up = scores.gather(
            -1, (counts + 1).clamp(max=HYDROGEN_CLASSES - 1).unsqueeze(-1)
        )
        down = scores.gather(-1, (counts - 1).clamp(min=0).unsqueeze(-1))
        raise_ = torch.where((counts < ceiling) & mask, up[..., 0] - now, BLOCKED)
        lower = torch.where((counts > 0) & mask, down[..., 0] - now, BLOCKED)
        gains = torch.where((gap > 0).unsqueeze(1), raise_, lower)
        best, feasible = pick(gains)
        change = gap.sign() * feasible
        counts = counts.scatter_add(1, best.unsqueeze(1), change.unsqueeze(1))
    return counts


def row_distribution(clean: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    rows, size = mask.shape
    eye = torch.eye(size, dtype=torch.bool, device=mask.device)
    valid = (mask.unsqueeze(1) & mask.unsqueeze(2) & ~eye).unsqueeze(-1)
    empty = torch.zeros(MAX_ORDER + 1, device=mask.device)
    empty[0] = 1
    pairs = torch.where(valid, clean.float(), empty)
    totals = torch.zeros(rows, size, ROW_LIMIT + 1, device=mask.device)
    totals[..., 0] = 1
    for other in range(size):
        probabilities = pairs[:, :, other, :]
        shifted = totals * probabilities[..., :1]
        for order in range(1, MAX_ORDER + 1):
            moved = torch.zeros_like(totals)
            moved[..., order:] = totals[..., : ROW_LIMIT + 1 - order]
            moved[..., -1] += totals[..., ROW_LIMIT + 1 - order :].sum(dim=-1)
            shifted = shifted + moved * probabilities[..., order : order + 1]
        totals = shifted
    return totals


def joint_hydrogens(
    clean: torch.Tensor,
    hydrogen_logits: torch.Tensor,
    atoms: torch.Tensor,
    mask: torch.Tensor,
    totals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = row_distribution(clean, mask).clamp(min=FLOOR).log()
    heads = hydrogen_logits.float().log_softmax(dim=-1)
    scores = torch.full_like(heads, BLOCKED)
    states = torch.zeros_like(heads, dtype=torch.long)
    for element, allowed in enumerate(ALLOWED_VALENCES):
        chosen = atoms == element
        for valence in allowed:
            for count in range(HYDROGEN_CLASSES):
                need = valence - count
                if not 0 <= need <= ROW_LIMIT:
                    continue
                score = heads[..., count] + rows[..., need]
                better = chosen & (score > scores[..., count])
                scores[..., count] = torch.where(better, score, scores[..., count])
                states[..., count] = torch.where(better, valence, states[..., count])
    hydrogens = choose_hydrogens(scores, atoms, mask, totals)
    states = states.gather(-1, hydrogens.unsqueeze(-1))[..., 0]
    standard = torch.tensor(VALENCES, device=atoms.device).long()[atoms]
    return hydrogens, torch.where(mask, states, standard)


def fit_bonds(
    clean: torch.Tensor, target: torch.Tensor, extra: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, size = mask.shape
    device = mask.device
    scores = clean.float().clamp(min=FLOOR).log()
    eye = torch.eye(size, dtype=torch.bool, device=device)
    pairs = mask.unsqueeze(2) & mask.unsqueeze(1) & ~eye
    bonds = torch.zeros(rows, size, size, dtype=torch.long, device=device)
    used = torch.zeros(rows, size, dtype=torch.long, device=device)
    batch = torch.arange(rows, device=device)

    def add(best: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
        first, second = best // size, best % size
        step = chosen.long()
        bonds[batch, first, second] += step
        bonds[batch, second, first] += step
        used[batch, first] += step
        used[batch, second] += step
        return second

    joined = torch.zeros(rows, size, dtype=torch.bool, device=device)
    joined[:, 0] = True
    single = scores[..., 1] - scores[..., 0]
    for _ in range(size - 1):
        room = used < target + extra
        allowed = (
            pairs & (joined & room).unsqueeze(2) & (~joined & mask & room).unsqueeze(1)
        )
        best, chosen = pick(torch.where(allowed, single, BLOCKED))
        if not chosen.any():
            break
        second = add(best, chosen)
        joined[batch, second] |= chosen
    for _ in range(size * MAX_ORDER):
        need = (target - used) > 0
        spare = (target + extra - used > 0) & (extra > 0)
        now = scores.gather(-1, bonds.unsqueeze(-1))[..., 0]
        upgraded = scores.gather(-1, (bonds + 1).clamp(max=MAX_ORDER).unsqueeze(-1))[
            ..., 0
        ]
        allowed = (
            pairs
            & (bonds < MAX_ORDER)
            & (
                (need.unsqueeze(2) & need.unsqueeze(1))
                | (need.unsqueeze(2) & spare.unsqueeze(1))
                | (spare.unsqueeze(2) & need.unsqueeze(1))
            )
        )
        best, chosen = pick(torch.where(allowed, upgraded - now, BLOCKED))
        if not chosen.any():
            break
        add(best, chosen)
    short = ((used < target) & mask).any(dim=1)
    return bonds, short


def solve_bonds(
    clean: torch.Tensor,
    hydrogen_logits: torch.Tensor,
    atoms: torch.Tensor,
    mask: torch.Tensor,
    totals: torch.Tensor,
) -> torch.Tensor:
    device = atoms.device
    hydrogens, states = joint_hydrogens(clean, hydrogen_logits, atoms, mask, totals)
    exact, short = fit_bonds(
        clean, (states - hydrogens) * mask, torch.zeros_like(states), mask
    )
    if not short.any():
        return exact
    heads = hydrogen_logits.float().log_softmax(dim=-1)
    fallback = choose_hydrogens(heads, atoms, mask, totals)
    standard = torch.tensor(VALENCES, device=device).long()[atoms]
    maximum = torch.from_numpy(MAX_VALENCES).to(device)[atoms]
    slack, _ = fit_bonds(
        clean, (standard - fallback) * mask, (maximum - standard) * mask, mask
    )
    return torch.where(short.view(-1, 1, 1), slack, exact)
