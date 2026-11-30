import math

import torch
from torch import nn

from enveda_casmi.chemistry import BOND_ORDERS, HYDROGEN_MARGINALS

COSINE_OFFSET = 0.008
MINIMUM_ALPHA = 0.001
MINIMUM_DENSITY = 1e-12


class BondDiffusion(nn.Module):
    def __init__(self, steps: int):
        super().__init__()
        self.steps = steps
        grid = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        phases = (grid + COSINE_OFFSET) / (1 + COSINE_OFFSET) * math.pi / 2
        cumulative = phases.cos() ** 2
        alphas = (cumulative[1:] / cumulative[:-1]).clamp(min=MINIMUM_ALPHA)
        alphas = torch.cat([torch.ones(1, dtype=torch.float64), alphas])
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alpha_bars", alphas.cumprod(0).float())
        classes = len(BOND_ORDERS)
        self.register_buffer("marginals", torch.full((classes,), 1 / classes))
        self.register_buffer(
            "hydrogen_marginals", torch.tensor(HYDROGEN_MARGINALS), persistent=False
        )

    def transition(self, alpha: torch.Tensor) -> torch.Tensor:
        identity = torch.eye(len(self.marginals), device=alpha.device)
        return alpha * identity + (1 - alpha) * self.marginals

    def sample(self, probabilities: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        cumulative = probabilities.cumsum(dim=-1)
        draws = torch.rand_like(cumulative[..., :1]) * cumulative[..., -1:]
        classes = probabilities.shape[-1]
        upper = (draws >= cumulative).sum(dim=-1).clamp(max=classes - 1).triu(1)
        return (upper + upper.transpose(1, 2)) * self.pair_mask(mask)

    @staticmethod
    def pair_mask(mask: torch.Tensor) -> torch.Tensor:
        return mask.unsqueeze(1) & mask.unsqueeze(2)

    def noise(
        self, bonds: torch.Tensor, steps: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        identity = torch.eye(len(self.marginals), device=bonds.device)
        alpha_bars = self.alpha_bars[steps].view(-1, 1, 1, 1)
        probabilities = alpha_bars * identity[bonds] + (1 - alpha_bars) * self.marginals
        return self.sample(probabilities, mask)

    def prior(self, mask: torch.Tensor) -> torch.Tensor:
        size = mask.shape[1]
        probabilities = self.marginals.expand(mask.shape[0], size, size, -1)
        return self.sample(probabilities, mask)

    def previous(
        self,
        bonds: torch.Tensor,
        clean: torch.Tensor,
        step: int,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        single = self.transition(self.alphas[step])
        cumulative = self.transition(self.alpha_bars[step])
        earlier = self.transition(self.alpha_bars[step - 1])
        joint = earlier * single[:, bonds].movedim(0, -1).unsqueeze(-2)
        weights = clean / cumulative[:, bonds].movedim(0, -1).clamp(min=MINIMUM_DENSITY)
        probabilities = (weights.unsqueeze(-1) * joint).sum(dim=-2)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
        return self.sample(probabilities, mask)

    def hydrogen_transition(
        self, alpha: torch.Tensor, marginals: torch.Tensor
    ) -> torch.Tensor:
        identity = torch.eye(marginals.shape[-1], device=marginals.device)
        return alpha * identity + (1 - alpha) * marginals.unsqueeze(-2)

    def sample_hydrogens(
        self, probabilities: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        cumulative = probabilities.cumsum(dim=-1)
        draws = torch.rand_like(cumulative[..., :1]) * cumulative[..., -1:]
        classes = probabilities.shape[-1]
        return (draws >= cumulative).sum(dim=-1).clamp(max=classes - 1) * mask

    def noise_hydrogens(
        self,
        hydrogens: torch.Tensor,
        atoms: torch.Tensor,
        steps: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        marginals = self.hydrogen_marginals[atoms]
        identity = torch.eye(marginals.shape[-1], device=hydrogens.device)
        alpha_bars = self.alpha_bars[steps].view(-1, 1, 1)
        probabilities = alpha_bars * identity[hydrogens] + (1 - alpha_bars) * marginals
        return self.sample_hydrogens(probabilities, mask)

    def prior_hydrogens(self, atoms: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.sample_hydrogens(self.hydrogen_marginals[atoms], mask)

    def previous_hydrogens(
        self,
        hydrogens: torch.Tensor,
        clean: torch.Tensor,
        atoms: torch.Tensor,
        step: int,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        marginals = self.hydrogen_marginals[atoms]
        index = hydrogens.unsqueeze(-1).unsqueeze(-1).expand(*marginals.shape, 1)
        single = self.hydrogen_transition(self.alphas[step], marginals)
        cumulative = self.hydrogen_transition(self.alpha_bars[step], marginals)
        earlier = self.hydrogen_transition(self.alpha_bars[step - 1], marginals)
        forward = single.gather(-1, index)[..., 0]
        reached = cumulative.gather(-1, index)[..., 0].clamp(min=MINIMUM_DENSITY)
        weights = (clean / reached).unsqueeze(-1)
        probabilities = forward * (weights * earlier).sum(dim=-2)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp(
            min=MINIMUM_DENSITY
        )
        return self.sample_hydrogens(probabilities, mask)

    def _step_previous_tensors(
        self,
        bonds: torch.Tensor,
        clean: torch.Tensor,
        hydrogens: torch.Tensor,
        hydrogen_logits: torch.Tensor,
        atoms: torch.Tensor,
        mask: torch.Tensor,
        alpha: torch.Tensor,
        alpha_bar: torch.Tensor,
        earlier_bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        single = self.transition(alpha)
        cumulative = self.transition(alpha_bar)
        earlier = self.transition(earlier_bar)
        joint = earlier * single[:, bonds].movedim(0, -1).unsqueeze(-2)
        weights = clean / cumulative[:, bonds].movedim(0, -1).clamp(min=MINIMUM_DENSITY)
        probabilities = (weights.unsqueeze(-1) * joint).sum(dim=-2)
        c0 = probabilities[..., 0]
        c1 = c0 + probabilities[..., 1]
        c2 = c1 + probabilities[..., 2]
        total = c2 + probabilities[..., 3]
        draws = torch.rand_like(total) * total
        upper = (
            (draws >= c0).to(torch.int64)
            + (draws >= c1).to(torch.int64)
            + (draws >= c2).to(torch.int64)
        ).triu(1)
        next_bonds = (upper + upper.transpose(1, 2)) * self.pair_mask(mask)
        marginals = self.hydrogen_marginals[atoms]
        index = hydrogens.unsqueeze(-1).unsqueeze(-1).expand(*marginals.shape, 1)
        h_single = self.hydrogen_transition(alpha, marginals)
        h_cumulative = self.hydrogen_transition(alpha_bar, marginals)
        h_earlier = self.hydrogen_transition(earlier_bar, marginals)
        forward = h_single.gather(-1, index)[..., 0]
        reached = h_cumulative.gather(-1, index)[..., 0].clamp(min=MINIMUM_DENSITY)
        h_weights = (hydrogen_logits.float().softmax(-1) / reached).unsqueeze(-1)
        h_probabilities = forward * (h_weights * h_earlier).sum(dim=-2)
        next_hydrogens = self.sample_hydrogens(h_probabilities, mask)
        return next_bonds, next_hydrogens

    def step_previous(
        self,
        bonds: torch.Tensor,
        clean: torch.Tensor,
        hydrogens: torch.Tensor,
        hydrogen_logits: torch.Tensor,
        atoms: torch.Tensor,
        step: int,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._step_previous_tensors(
            bonds,
            clean,
            hydrogens,
            hydrogen_logits,
            atoms,
            mask,
            self.alphas[step],
            self.alpha_bars[step],
            self.alpha_bars[step - 1],
        )
