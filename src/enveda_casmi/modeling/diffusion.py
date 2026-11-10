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
