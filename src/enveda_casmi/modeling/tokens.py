from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SpectrumTokens:
    values: torch.Tensor
    padding: torch.Tensor

    def __len__(self) -> int:
        return len(self.values)

    def select(self, index) -> "SpectrumTokens":
        return SpectrumTokens(self.values[index], self.padding[index])

    def summary(self) -> torch.Tensor:
        keep = (~self.padding).unsqueeze(-1)
        return (self.values * keep).sum(dim=1) / keep.sum(dim=1)


@dataclass(frozen=True)
class ConditionedTokens(SpectrumTokens):
    spectrum: SpectrumTokens
    logits: torch.Tensor
    votes: list | None = None
    retrieval: torch.Tensor | None = None
    detection: torch.Tensor | None = None
    chosen: torch.Tensor | None = None

    def select(self, index) -> "ConditionedTokens":
        return ConditionedTokens(
            self.values[index],
            self.padding[index],
            self.spectrum.select(index),
            self.logits[index],
        )
