import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.config import RULE_VERSIONS
from enveda_casmi.mist.annotation import ADDUCTS, MERGED_FRAGMENTS
from enveda_casmi.modeling.attention import DepthMixer

JOINT_PREFIX = "joint.fingerprint."
COUNTS = 256
FREQUENCIES = 9
RELEASED_ELEMENTS = (1, 0, 11, 13, 7, 14, 15, 5, 4, 9)
RELEASED_ELEMENT_COUNT = 18
RELEASED_TYPES = (0, 3)
RELEASED_ADDUCTS = {
    "[M+H]+": 0,
    "[M+Na]+": 1,
    "[M+K]+": 2,
    "[M-H2O+H]+": 3,
    "[M+NH4]+": 4,
    "[M-2H2O+H]+": 6,
}
RELEASED_DEFAULT_ADDUCT = 0
FINAL_BITS = 4096


def count_features() -> torch.Tensor:
    top = int(np.ceil(np.log2(COUNTS))) + 1
    frequencies = torch.from_numpy(2 * np.pi * 0.5 ** np.linspace(1, top, FREQUENCIES))
    values = torch.arange(COUNTS, dtype=torch.float32)[:, None] * frequencies.float()
    return 1 - torch.cos(values)


class Block(nn.Module):
    def __init__(self, inputs: int, hidden: int, dropout: float):
        super().__init__()
        self.input_layer = nn.Linear(inputs, hidden)
        self.middle_layer = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = F.relu(self.dropout(self.input_layer(values)))
        return F.relu(self.dropout(self.middle_layer(values)))


class PairAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.in_proj = nn.Linear(hidden, 3 * hidden)
        self.out_proj = nn.Linear(hidden, hidden)
        self.bias_u = nn.Parameter(torch.zeros(heads, hidden // heads))
        self.bias_v = nn.Parameter(torch.zeros(heads, hidden // heads))
        self.linear1 = nn.Linear(hidden, 4 * hidden)
        self.linear2 = nn.Linear(4 * hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def attend(
        self,
        values: torch.Tensor,
        pairs: torch.Tensor,
        padding: torch.Tensor,
        rows: int,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch, tokens, hidden = values.shape
        width = hidden // self.heads
        if inputs is None:
            projected = self.in_proj(values).chunk(3, dim=-1)
        else:
            projected = tuple(
                F.linear(part, weight, bias)
                for part, weight, bias in zip(
                    inputs,
                    self.in_proj.weight.chunk(3),
                    self.in_proj.bias.chunk(3),
                    strict=True,
                )
            )
        query, key, value = (
            part.view(batch, tokens, self.heads, width).transpose(1, 2)
            for part in projected
        )
        query = query[:, :, :rows] / math.sqrt(width)
        pairs = pairs[:, :rows].view(batch, rows, tokens, self.heads, width)
        scores = torch.einsum(
            "bhld,bhwd->bhlw", query + self.bias_u[:, None], key
        ) + torch.einsum("bhld,blwhd->bhlw", query + self.bias_v[:, None], pairs)
        scores = scores.masked_fill(padding[:, None, None], float("-inf"))
        weights = self.dropout(scores.softmax(dim=-1))
        mixed = (weights @ value).transpose(1, 2).reshape(batch, rows, hidden)
        return self.out_proj(mixed)

    def forward(
        self,
        values: torch.Tensor,
        pairs: torch.Tensor,
        padding: torch.Tensor,
        rows: int,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        mixed = self.attend(values, pairs, padding, rows, inputs)
        values = self.norm1(values[:, :rows] + self.dropout(mixed))
        feed = self.linear2(self.dropout(F.relu(self.linear1(values))))
        return self.norm2(values + self.dropout(feed))


class Mist(nn.Module):
    def __init__(
        self,
        hidden: int,
        layers: int,
        heads: int,
        refinements: int,
        dropout: float,
        elements: int,
        merged: bool = False,
        merged_fragments: int = MERGED_FRAGMENTS,
        cross_residuals: bool = False,
        annotation_rule_version: int = 1,
    ):
        super().__init__()
        self.settings = {
            "hidden": hidden,
            "layers": layers,
            "heads": heads,
            "refinements": refinements,
            "dropout": dropout,
            "elements": elements,
            "merged": merged,
            "merged_fragments": merged_fragments,
            "cross_residuals": cross_residuals,
            "annotation_rule_version": annotation_rule_version,
        }
        self.register_buffer("count_features", count_features(), persistent=False)
        width = elements * FREQUENCIES
        self.tokens = Block(width + 1, hidden, dropout)
        self.kinds = nn.Embedding(2, hidden)
        self.adducts = nn.Embedding(len(ADDUCTS), hidden)
        self.pairs = Block(width, hidden, dropout)
        self.layers = nn.ModuleList(
            PairAttention(hidden, heads, dropout) for _ in range(layers)
        )
        self.mixers = None
        if cross_residuals:
            self.mixers = nn.ModuleList(
                nn.ModuleList(
                    DepthMixer(depth + 1, hidden, latest=True) for _ in range(3)
                )
                for depth in range(layers)
            )
        sizes = [FINAL_BITS // 2**step for step in range(refinements, -1, -1)]
        self.sizes = sizes
        self.with_hidden = False
        self.initial_predict = nn.Linear(hidden, sizes[0])
        self.predict_bricks = nn.ModuleList(
            nn.Linear(small, large) for small, large in pairwise(sizes)
        )
        self.gate_bricks = nn.ModuleList(
            nn.Linear(hidden, large) for large in sizes[1:]
        )

    def require_annotation_rule(self) -> None:
        trained = self.settings["annotation_rule_version"]
        current = RULE_VERSIONS["mist-annotations"]
        if trained != current:
            raise ValueError(
                f"MIST was trained on annotation rule {trained}, the code builds "
                f"tokens under rule {current}; retrain it on the current annotation cache"
            )

    def embed_counts(self, counts: torch.Tensor) -> torch.Tensor:
        found = self.count_features[counts.long()]
        return found.flatten(-2)

    def encode(
        self, forms: torch.Tensor, intensities: torch.Tensor, adducts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(forms.shape[1], device=forms.device)
        padding = intensities <= 0
        kinds = (positions == 0).long().expand(len(forms), -1)
        inputs = torch.cat(
            [self.embed_counts(forms), intensities.unsqueeze(-1).float()], dim=-1
        )
        first = self.tokens.input_layer(inputs) + self.kinds(kinds)
        first = first + self.adducts(adducts)[:, None]
        values = F.relu(self.tokens.dropout(first))
        values = F.relu(self.tokens.dropout(self.tokens.middle_layer(values)))
        pairs = self.pair_features(forms, padding)
        tokens = forms.shape[1]
        if self.mixers is None:
            for layer in self.layers[:-1]:
                values = layer(values, pairs, padding, tokens)
            return self.layers[-1](values, pairs, padding, 1)[:, 0], values
        stack = [values]
        for layer, mixers in zip(self.layers[:-1], self.mixers[:-1], strict=True):
            values = layer(
                values, pairs, padding, tokens, tuple(mixer(stack) for mixer in mixers)
            )
            stack.append(values)
        inputs = tuple(mixer(stack) for mixer in self.mixers[-1])
        return self.layers[-1](values, pairs, padding, 1, inputs)[:, 0], values

    def with_cross_residuals(self) -> "Mist":
        model = type(self)(**(self.settings | {"cross_residuals": True}))
        loaded = model.load_state_dict(self.state_dict(), strict=False)
        if loaded.unexpected_keys or any(
            ".mixers." not in f".{name}" for name in loaded.missing_keys
        ):
            raise ValueError(f"weights differ: {loaded.missing_keys[:5]}")
        return model.to(next(self.parameters()).device).train(self.training)

    def pair_features(self, forms: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        batch, tokens = forms.shape[:2]
        signed = forms.short()
        if self.training and self.pairs.dropout.p > 0:
            positions = torch.arange(tokens, device=forms.device)
            first, second = (
                positions.repeat_interleave(tokens),
                positions.repeat(tokens),
            )
            differences = signed[:, first] - signed[:, second]
            nested = (differences >= 0).all(-1) | (differences <= 0).all(-1)
            differences = torch.where(nested[..., None], differences.abs(), 0)
            pairs = self.pairs(self.embed_counts(differences))
            return pairs.view(batch, tokens, tokens, -1)
        first, second = torch.triu_indices(tokens, tokens, 1, device=forms.device)
        differences = signed[:, first] - signed[:, second]
        nested = (differences >= 0).all(-1) | (differences <= 0).all(-1)
        used = nested & ~padding[:, first] & ~padding[:, second]
        rows, slots = used.nonzero(as_tuple=True)
        computed = self.pairs(self.embed_counts(differences[rows, slots].abs()))
        constant = self.pairs(self.embed_counts(forms.new_zeros(1, forms.shape[-1])))
        index = (
            torch.cat([rows, rows]),
            torch.cat([first[slots], second[slots]]),
            torch.cat([second[slots], first[slots]]),
        )
        values = computed.new_zeros(batch, tokens, tokens, computed.shape[-1])
        values = values.index_put(index, torch.cat([computed, computed]))
        filled = torch.zeros(
            batch, tokens, tokens, 1, dtype=torch.bool, device=forms.device
        )
        filled = filled.index_put(index, filled.new_ones(len(index[0]), 1))
        return torch.where(filled, values, constant.view(1, 1, 1, -1))

    def forward(
        self, forms: torch.Tensor, intensities: torch.Tensor, adducts: torch.Tensor
    ) -> list[torch.Tensor]:
        hidden = self.encode(forms, intensities, adducts)[0]
        outputs = self.predicted(hidden)
        return [*outputs, hidden] if self.with_hidden else outputs

    def states(
        self, forms: torch.Tensor, intensities: torch.Tensor, adducts: torch.Tensor
    ) -> list[torch.Tensor]:
        hidden = self.encode(forms, intensities, adducts)[0]
        return [*self.predicted(hidden), hidden]

    def predicted(self, hidden: torch.Tensor) -> list[torch.Tensor]:
        current = torch.sigmoid(self.initial_predict(hidden).float())
        outputs = [current]
        for predict, gate in zip(self.predict_bricks, self.gate_bricks, strict=True):
            current = torch.sigmoid(gate(hidden).float()) * torch.sigmoid(
                predict(current.to(hidden.dtype)).float()
            )
            outputs.append(current)
        return outputs

    def checkpoint(self) -> dict:
        return {"settings": self.settings, "state_dict": self.state_dict()}

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "Mist":
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if "fingerprint_settings" in saved:
            model = cls(**saved["fingerprint_settings"])
            model.load_state_dict(
                {
                    name.removeprefix(JOINT_PREFIX): value
                    for name, value in saved["state_dict"].items()
                    if name.startswith(JOINT_PREFIX)
                }
            )
        else:
            model = cls(**saved["mist"]["settings"])
            model.load_state_dict(saved["mist"]["state_dict"])
        return model.to(device).eval()

    @classmethod
    def released(
        cls,
        path: Path,
        device: torch.device,
        merged: bool = False,
        merged_fragments: int = MERGED_FRAGMENTS,
        annotation_rule_version: int = RULE_VERSIONS["mist-annotations"],
    ) -> "Mist":
        saved = torch.load(path, map_location="cpu", weights_only=False)
        settings = saved["config"]["model"]
        model = cls(
            hidden=settings["hidden_size"],
            layers=settings["peak_attn_layers"],
            heads=settings["num_heads"],
            refinements=settings["refine_layers"],
            dropout=settings["spectra_dropout"],
            elements=len(RELEASED_ELEMENTS),
            merged=merged,
            merged_fragments=merged_fragments,
            annotation_rule_version=annotation_rule_version,
        )
        model.load_state_dict(released_state(saved["ema_model"], model))
        return model.to(device).eval()


def element_columns() -> torch.Tensor:
    return torch.tensor(
        [
            element * FREQUENCIES + frequency
            for element in RELEASED_ELEMENTS
            for frequency in range(FREQUENCIES)
        ]
    )


def released_state(source: dict, model: Mist) -> dict:
    columns = element_columns()
    width = RELEASED_ELEMENT_COUNT * FREQUENCIES
    types = 2 * width
    adducts = types + 4
    intensity = adducts + 8
    first = source["encoder.intermediate_layer.input_layer.weight"]
    rows = [RELEASED_ADDUCTS.get(name, RELEASED_DEFAULT_ADDUCT) for name in ADDUCTS]
    state = {
        "tokens.input_layer.weight": torch.cat(
            [first[:, columns], first[:, intensity : intensity + 1]], dim=1
        ),
        "tokens.input_layer.bias": source[
            "encoder.intermediate_layer.input_layer.bias"
        ],
        "tokens.middle_layer.weight": source[
            "encoder.intermediate_layer.layers.0.weight"
        ],
        "tokens.middle_layer.bias": source["encoder.intermediate_layer.layers.0.bias"],
        "kinds.weight": first[
            :, [types + kind for kind in RELEASED_TYPES]
        ].T.contiguous(),
        "adducts.weight": first[:, [adducts + row for row in rows]].T.contiguous(),
        "pairs.input_layer.weight": source[
            "encoder.pairwise_featurizer.input_layer.weight"
        ][:, columns],
        "pairs.input_layer.bias": source[
            "encoder.pairwise_featurizer.input_layer.bias"
        ],
        "pairs.middle_layer.weight": source[
            "encoder.pairwise_featurizer.layers.0.weight"
        ],
        "pairs.middle_layer.bias": source["encoder.pairwise_featurizer.layers.0.bias"],
    }
    for index in range(len(model.layers)):
        prefix = f"encoder.peak_attn_layers.{index}."
        renamed = {
            "in_proj.weight": "self_attn.in_proj_weight",
            "in_proj.bias": "self_attn.in_proj_bias",
            "out_proj.weight": "self_attn.out_proj.weight",
            "out_proj.bias": "self_attn.out_proj.bias",
            "bias_u": "self_attn.bias_u",
            "bias_v": "self_attn.bias_v",
        }
        for name in ("linear1", "linear2", "norm1", "norm2"):
            for kind in ("weight", "bias"):
                renamed[f"{name}.{kind}"] = f"{name}.{kind}"
        for target, origin in renamed.items():
            state[f"layers.{index}.{target}"] = source[prefix + origin]
    for kind in ("weight", "bias"):
        state[f"initial_predict.{kind}"] = source[f"decoder.initial_predict.0.{kind}"]
        for index in range(len(model.predict_bricks)):
            state[f"predict_bricks.{index}.{kind}"] = source[
                f"decoder.predict_bricks.{index}.0.{kind}"
            ]
            state[f"gate_bricks.{index}.{kind}"] = source[
                f"decoder.gate_bricks.{index}.0.{kind}"
            ]
    return state


PREDICT_PAIRS = 300_000


@torch.inference_mode()
def predict(
    model: Mist,
    forms: np.ndarray,
    intensities: np.ndarray,
    adducts: np.ndarray,
    batch: int,
    device: torch.device,
) -> np.ndarray:
    found = np.zeros((len(forms), FINAL_BITS), np.float32)
    batch = min(batch, max(1, PREDICT_PAIRS // forms.shape[1] ** 2))
    for start in range(0, len(forms), batch):
        part = slice(start, start + batch)
        outputs = model(
            torch.from_numpy(forms[part]).to(device),
            torch.from_numpy(intensities[part].astype(np.float32)).to(device),
            torch.from_numpy(adducts[part].astype(np.int64)).to(device),
        )
        found[part] = outputs[-1].float().cpu().numpy()
    return found
