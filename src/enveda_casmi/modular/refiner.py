from pathlib import Path

import numpy as np
import torch
from torch import nn

from enveda_casmi.chemistry import FORMULA_ELEMENTS
from enveda_casmi.formulas import FORMULA_SCALE
from enveda_casmi.mist.model import FINAL_BITS
from enveda_casmi.modular.fingerprints import FRAGMENT_SPECTRA

PROBABILITY_RANGE = (1e-4, 1 - 1e-4)
FEATURES = 4


def logit(probabilities: torch.Tensor) -> torch.Tensor:
    return torch.logit(probabilities.float().clamp(*PROBABILITY_RANGE))


class BitRefiner(nn.Module):
    def __init__(
        self,
        shares: torch.Tensor,
        width: int = 256,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.1,
        candidates: int = 256,
        fragments: int = 0,
    ):
        super().__init__()
        self.settings = {
            "width": width,
            "layers": layers,
            "heads": heads,
            "dropout": dropout,
            "candidates": candidates,
            "fragments": fragments,
        }
        self.register_buffer("shares", shares.float())
        self.bits = nn.Embedding(FINAL_BITS, width)
        self.values = nn.Linear(FEATURES, width)
        self.formula = nn.Linear(len(FORMULA_ELEMENTS), width)
        if fragments:
            self.states = nn.Linear(fragments, width)
            self.empty = nn.Parameter(torch.zeros(1, 1, width))
            layer = nn.TransformerDecoderLayer(
                width, heads, 4 * width, dropout, batch_first=True, norm_first=True
            )
            self.blocks = nn.TransformerDecoder(layer, layers)
        else:
            layer = nn.TransformerEncoderLayer(
                width, heads, 4 * width, dropout, batch_first=True, norm_first=True
            )
            self.blocks = nn.TransformerEncoder(
                layer, layers, enable_nested_tensor=False
            )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def memory(self, fragments: tuple, molecules: int) -> tuple:
        states, intensities, owners, slots = fragments
        projected = self.states(states.to(self.empty.dtype))
        width = projected.shape[1]
        values = projected.new_zeros(
            molecules, FRAGMENT_SPECTRA, width, projected.shape[-1]
        ).index_put((owners, slots), projected)
        padding = torch.ones(
            molecules, FRAGMENT_SPECTRA, width, dtype=torch.bool, device=states.device
        ).index_put((owners, slots), intensities <= 0)
        values = torch.cat(
            [self.empty.expand(molecules, -1, -1), values.flatten(1, 2)], 1
        )
        padding = torch.cat([padding.new_zeros(molecules, 1), padding.flatten(1)], 1)
        return values, padding

    def forward(
        self,
        encoder: torch.Tensor,
        mist: torch.Tensor,
        formulas: torch.Tensor,
        fragments: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = (encoder.float() + mist.float()) / 2
        top = mean.topk(self.settings["candidates"], dim=1).indices
        base = logit(mean.gather(1, top))
        features = torch.stack(
            [
                logit(encoder.gather(1, top)),
                logit(mist.gather(1, top)),
                base,
                self.shares[top],
            ],
            dim=-1,
        )
        tokens = self.bits(top) + self.values(features)
        context = self.formula(formulas.float() / FORMULA_SCALE).unsqueeze(1)
        tokens = torch.cat([context, tokens], dim=1)
        if self.settings["fragments"]:
            memory, padding = self.memory(fragments, len(tokens))
            states = self.blocks(tokens, memory, memory_key_padding_mask=padding)
        else:
            states = self.blocks(tokens)
        states = states[:, 1:]
        return top, base + self.head(self.norm(states)).squeeze(-1)

    @torch.inference_mode()
    def refined(
        self,
        encoder: torch.Tensor,
        mist: torch.Tensor,
        formulas: torch.Tensor,
        fragments: tuple | None = None,
    ) -> torch.Tensor:
        top, logits = self(encoder, mist, formulas, fragments)
        mean = (encoder.float() + mist.float()) / 2
        return mean.scatter(1, top, logits.float().sigmoid())

    def checkpoint(self) -> dict:
        return {"settings": self.settings, "state_dict": self.state_dict()}

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "BitRefiner":
        saved = torch.load(path, map_location="cpu", weights_only=False)["refiner"]
        model = cls(saved["state_dict"]["shares"], **saved["settings"])
        model.load_state_dict(saved["state_dict"])
        return model.to(device).eval()


def refined_fingerprints(
    refiner: BitRefiner,
    bits: torch.Tensor,
    mist: torch.Tensor,
    lists: list,
    fragments: tuple | None = None,
) -> torch.Tensor:
    formulas = np.stack(
        [
            item.formulas[0] if len(item.formulas) else np.zeros(len(FORMULA_ELEMENTS))
            for item in lists
        ]
    ).astype(np.int64)
    return refiner.refined(
        bits,
        mist.to(bits.device),
        torch.from_numpy(formulas).to(bits.device),
        fragments,
    )
