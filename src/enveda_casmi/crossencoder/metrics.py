import numpy as np
import torch

from enveda_casmi.crossencoder.store import GUESSES

MISSING_RANK = 10**9


def listwise_loss(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    valid = truth >= 0
    if not valid.any():
        return scores.masked_fill(~torch.isfinite(scores), 0.0).sum() * 0.0
    return (
        -scores[valid]
        .log_softmax(dim=1)
        .gather(1, truth[valid].unsqueeze(1))
        .mean()
    )


def truth_ranks(
    scores: torch.Tensor, truth: torch.Tensor, among: torch.Tensor | None = None
) -> torch.Tensor:
    scores = scores.float()
    own = scores.gather(1, truth.clamp(min=0).unsqueeze(1))
    places = torch.arange(scores.shape[1], device=scores.device)
    ahead = (scores >= own) & (places != truth.unsqueeze(1))
    if among is not None:
        ahead = ahead & among
    ranks = 1 + ahead.sum(dim=1)
    return ranks.masked_fill(truth < 0, MISSING_RANK)


def reciprocal(ranks: np.ndarray) -> np.ndarray:
    return np.where(ranks <= GUESSES, 1 / np.maximum(ranks, 1), 0.0)
