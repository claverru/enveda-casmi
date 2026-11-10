import torch
from torch import nn

from enveda_casmi.chemistry import FORMULA_ELEMENTS
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.diffusion import BondDiffusion
from enveda_casmi.modeling.encoder import SpectrumEncoder
from enveda_casmi.modeling.graph import GraphDenoiser
from enveda_casmi.modeling.tokens import ConditionedTokens

LOG_VARIANCE_RANGE = (-8.0, 4.0)


class MoleculeModel(nn.Module):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        self.encoder = SpectrumEncoder(config)
        self.denoiser = GraphDenoiser(config)
        self.diffusion = BondDiffusion(config.diffusion.steps)
        self.formula = nn.Linear(config.model.dim, 2 * len(FORMULA_ELEMENTS))

    def predict_formula(
        self, tokens: ConditionedTokens
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_variance = self.formula(tokens.spectrum.summary()).chunk(2, dim=-1)
        return mean, log_variance.clamp(*LOG_VARIANCE_RANGE)

    def predict_fingerprint(self, tokens: ConditionedTokens) -> torch.Tensor:
        return tokens.logits
