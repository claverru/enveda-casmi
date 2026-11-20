from dataclasses import dataclass

import torch
import torch.nn.functional as F


def padded(parts: list[torch.Tensor], fill) -> torch.Tensor:
    width = max(part.shape[1] for part in parts)
    return torch.cat(
        [
            F.pad(
                part, (0, 0) * (part.dim() - 2) + (0, width - part.shape[1]), value=fill
            )
            for part in parts
        ]
    )


@dataclass(frozen=True)
class SpectrumTokens:
    values: torch.Tensor
    padding: torch.Tensor

    def __len__(self) -> int:
        return len(self.values)

    def select(self, index) -> "SpectrumTokens":
        return SpectrumTokens(self.values[index], self.padding[index])

    @staticmethod
    def concatenate(parts: list["SpectrumTokens"]) -> "SpectrumTokens":
        return SpectrumTokens(
            padded([part.values for part in parts], 0.0),
            padded([part.padding for part in parts], True),
        )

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
    peak_logits: tuple[torch.Tensor, torch.Tensor] | None = None

    def select(self, index) -> "ConditionedTokens":
        return ConditionedTokens(
            self.values[index],
            self.padding[index],
            self.spectrum.select(index),
            self.logits[index],
        )

    @staticmethod
    def concatenate(parts: list["ConditionedTokens"]) -> "ConditionedTokens":
        joined = SpectrumTokens.concatenate(parts)
        return ConditionedTokens(
            joined.values,
            joined.padding,
            SpectrumTokens.concatenate([part.spectrum for part in parts]),
            torch.cat([part.logits for part in parts]),
            None
            if parts[0].votes is None
            else [vote for part in parts for vote in part.votes],
        )
