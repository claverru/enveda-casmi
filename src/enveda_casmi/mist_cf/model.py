import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.chemistry import ADDUCT_SHIFTS

COUNTS = 255
FEATURES = 8
SLOTS = 18
ELEMENT_SLOTS = (7, 0, 1, 3, 9, 2, 4, 8, 10, 6)
RELEASED_IONS = (
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M+NH4]+",
    "[M]+",
    "[M-2H2O+H]+",
)
ADDUCTS = tuple(ADDUCT_SHIFTS)
NEGATIVE_START = "[M+H]+"
RELEASED_INSTRUMENTS = 6
UNKNOWN_INSTRUMENT = 4
TRAINED_IONS = ("[M+H]+", "[M+Na]+")
HEADS = 8
SCALARS = 3


def count_features() -> torch.Tensor:
    frequencies = 0.5 ** torch.arange(math.ceil(math.log2(COUNTS)) + 2)[2:]
    values = torch.arange(COUNTS, dtype=torch.float32)[:, None] * frequencies[None]
    return torch.sin(2 * math.pi * values).abs()


def slotted(formulas: torch.Tensor) -> torch.Tensor:
    full = formulas.new_zeros((*formulas.shape[:-1], SLOTS))
    full[..., list(ELEMENT_SLOTS)] = formulas
    return full


class Embedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("table", count_features())

    def forward(self, formulas: torch.Tensor) -> torch.Tensor:
        return self.table[slotted(formulas)].flatten(-2)


class PairLayer(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.in_proj = nn.Linear(hidden, 3 * hidden)
        self.out_proj = nn.Linear(hidden, hidden)
        self.bias_u = nn.Parameter(torch.zeros(HEADS, hidden // HEADS))
        self.bias_v = nn.Parameter(torch.zeros(HEADS, hidden // HEADS))
        self.linear1 = nn.Linear(hidden, 4 * hidden)
        self.linear2 = nn.Linear(4 * hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, values: torch.Tensor, pairs: torch.Tensor, padding: torch.Tensor
    ) -> torch.Tensor:
        batch, length, _ = values.shape
        query, key, value = (
            self.in_proj(values)
            .view(batch, length, 3, HEADS, -1)
            .permute(2, 0, 3, 1, 4)
        )
        query = query / math.sqrt(query.shape[-1])
        scores = (
            (query + self.bias_u[:, None]) @ key.transpose(-1, -2)
            + torch.einsum("bhle,bhlwe->bhlw", query + self.bias_v[:, None], pairs)
            + padding[:, None, None, :]
        )
        weights = self.dropout(scores.softmax(-1))
        attended = (weights @ value).transpose(1, 2).reshape(values.shape)
        values = self.norm1(values + self.dropout(self.out_proj(attended)))
        update = self.linear2(self.dropout(F.relu(self.linear1(values))))
        return self.norm2(values + self.dropout(update))


class MistCF(nn.Module):
    def __init__(self, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.embedding = Embedding()
        self.input_layer = nn.Linear(2 * SLOTS * FEATURES + 1 + SCALARS, hidden)
        self.adduct_embedding = nn.Embedding(len(ADDUCTS), hidden)
        self.pair_layer = nn.Linear(SLOTS * FEATURES, hidden)
        self.layers = nn.ModuleList(PairLayer(hidden, dropout) for _ in range(layers))
        self.output_layer = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        forms: torch.Tensor,
        adducts: torch.Tensor,
        intensities: torch.Tensor,
        errors: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        leading = lengths.shape
        length = forms.shape[-2]
        forms = forms.reshape(-1, length, forms.shape[-1])
        intensities = intensities.reshape(-1, length)
        errors = errors.reshape(-1, length)
        lengths = lengths.reshape(-1)
        adducts = adducts.expand(leading).reshape(-1)
        batch = len(forms)
        real = (
            torch.arange(length, device=forms.device)[None] < lengths[:, None]
        ).float()
        first = torch.zeros(batch, length, 1, device=forms.device)
        first[:, 0] = 1.0
        tokens = torch.cat(
            [
                self.embedding(forms),
                self.embedding(forms[:, :1] - forms),
                first,
                intensities[..., None],
                (lengths[:, None, None] / 10).expand(batch, length, 1),
                errors[..., None],
            ],
            dim=-1,
        )
        values = (
            self.input_layer(tokens)
            + real[..., None] * self.adduct_embedding(adducts)[:, None]
        )
        values = F.relu(self.dropout(values))
        differences = (forms[:, None] - forms[:, :, None]).abs()
        pairs = F.relu(self.dropout(self.pair_layer(self.embedding(differences))))
        pairs = pairs.view(batch, length, length, HEADS, -1).permute(0, 3, 1, 2, 4)
        for layer in self.layers:
            values = layer(values, pairs, 1.0 - real)
        return self.output_layer(values[:, 0]).reshape(leading)


class FastFilter(nn.Module):
    def __init__(self, hidden: int, layers: int):
        super().__init__()
        self.embedding = Embedding()
        self.input_layer = nn.Linear(SLOTS * FEATURES, hidden)
        self.layers = nn.ModuleList(
            nn.Linear(hidden, hidden) for _ in range(layers - 1)
        )
        self.output_layer = nn.Linear(hidden, 1)

    def forward(self, formulas: torch.Tensor) -> torch.Tensor:
        values = F.relu(self.input_layer(self.embedding(formulas)))
        for layer in self.layers:
            values = F.relu(layer(values)) + values
        return self.output_layer(values).squeeze(-1)


def released_state(path: Path) -> tuple[dict, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint["state_dict"], checkpoint["hyper_parameters"]


def released_scorer(path: Path, device: torch.device) -> MistCF:
    state, settings = released_state(path)
    expected = {
        "ion_info": True,
        "instrument_info": True,
        "cls_mass_diff": False,
        "form_encoder": "abs-sines",
    }
    if any(settings[key] != value for key, value in expected.items()):
        raise ValueError(f"unsupported MIST-CF settings: {settings}")
    model = MistCF(settings["hidden_size"], settings["layers"], settings["dropout"])
    weight = state["xformer.formula_encoder.input_layer.weight"]
    formulas = 2 * SLOTS * FEATURES + 1
    ions = weight[:, formulas : formulas + len(RELEASED_IONS)]
    instruments = weight[:, formulas + len(RELEASED_IONS) :][:, :RELEASED_INSTRUMENTS]
    unknown = instruments[:, UNKNOWN_INSTRUMENT]
    rows = [
        ions[:, RELEASED_IONS.index(name if name in RELEASED_IONS else NEGATIVE_START)]
        for name in ADDUCTS
    ]
    renamed = {
        "embedding.table": state["xformer.form_encoder.int_to_feat_matrix"],
        "input_layer.weight": torch.cat(
            [weight[:, :formulas], weight[:, -SCALARS:]], dim=1
        ),
        "input_layer.bias": state["xformer.formula_encoder.input_layer.bias"],
        "adduct_embedding.weight": torch.stack(rows) + unknown[None],
        "output_layer.weight": state["output_layer.weight"],
        "output_layer.bias": state["output_layer.bias"],
    }
    for kind in ("weight", "bias"):
        renamed[f"pair_layer.{kind}"] = state[
            f"xformer.pairwise_featurizer.input_layer.{kind}"
        ]
    for index in range(settings["layers"]):
        source = f"xformer.peak_attn_layers.{index}."
        target = f"layers.{index}."
        renamed[target + "in_proj.weight"] = state[source + "self_attn.in_proj_weight"]
        renamed[target + "in_proj.bias"] = state[source + "self_attn.in_proj_bias"]
        for name in ("bias_u", "bias_v", "out_proj.weight", "out_proj.bias"):
            renamed[target + name] = state[source + "self_attn." + name]
        for name in ("linear1", "linear2", "norm1", "norm2"):
            for kind in ("weight", "bias"):
                renamed[f"{target}{name}.{kind}"] = state[f"{source}{name}.{kind}"]
    model.load_state_dict(renamed)
    return model.to(device).eval()


def released_filter(path: Path, device: torch.device) -> FastFilter:
    state, settings = released_state(path)
    if settings["form_encoder"] != "abs-sines":
        raise ValueError(f"unsupported fast-filter settings: {settings}")
    model = FastFilter(settings["hidden_size"], settings["layers"])
    renamed = {"embedding.table": state["form_embedder.int_to_feat_matrix"]}
    for name in ("output_layer", "input_layer"):
        source = name if name == "output_layer" else f"mlp.{name}"
        for kind in ("weight", "bias"):
            renamed[f"{name}.{kind}"] = state[f"{source}.{kind}"]
    for index in range(settings["layers"] - 1):
        for kind in ("weight", "bias"):
            renamed[f"layers.{index}.{kind}"] = state[f"mlp.layers.{index}.{kind}"]
    model.load_state_dict(renamed)
    return model.to(device).eval()
