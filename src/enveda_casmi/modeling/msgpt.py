import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional

from enveda_casmi.chemistry import ELEMENT_IDS, FORMULA_ELEMENTS

ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se", "As")
FINGERPRINT_BITS = 4096
MAX_ACTIVE_BITS = 256
MAX_LENGTH = 256
MAX_HEAVY = 75
MIN_PROBABILITY = 0.02
PROJECTIONS = ("q_proj", "k_proj", "v_proj")


class FingerprintEncoder(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.width = width
        self.bit_embedding = nn.Embedding(FINGERPRINT_BITS, width)
        self.value_proj = nn.Linear(1, width)
        self.combine = nn.Linear(width * 2, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_attn = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, bits: torch.Tensor, values: torch.Tensor, mask: torch.Tensor):
        tokens = self.combine(
            torch.cat(
                [self.bit_embedding(bits), self.value_proj(values.unsqueeze(-1))],
                dim=-1,
            )
        )
        tokens = tokens * mask.unsqueeze(-1)
        return self.norm(self.self_attn(tokens, src_key_padding_mask=~mask))


class FormulaEncoder(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.element_embedding = nn.Embedding(len(ELEMENTS), width)
        self.count_proj = nn.Sequential(
            nn.Linear(1, width), nn.GELU(), nn.Linear(width, width)
        )
        self.combine = nn.Linear(width * 2, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, formulas: torch.Tensor) -> torch.Tensor:
        elements = torch.arange(len(ELEMENTS), device=formulas.device)
        elements = self.element_embedding(elements).expand(len(formulas), -1, -1)
        counts = self.count_proj(formulas.unsqueeze(-1))
        return self.norm(self.combine(torch.cat([elements, counts], dim=-1)))


class CrossAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, queries, context, context_mask):
        batch, length, width = queries.shape

        def split(values):
            return values.view(batch, -1, self.heads, width // self.heads).transpose(
                1, 2
            )

        mixed = functional.scaled_dot_product_attention(
            split(self.q_proj(queries)),
            split(self.k_proj(context)),
            split(self.v_proj(context)),
            attn_mask=context_mask[:, None, None, :],
        )
        return self.out_proj(mixed.transpose(1, 2).reshape(batch, length, width))


class Conditioner(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.cross_attn = CrossAttention(width, heads)
        self.norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 4),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(width * 4, width),
            nn.Dropout(0.0),
        )
        self.norm2 = nn.LayerNorm(width)

    def forward(self, tokens, context, context_mask):
        tokens = tokens + self.cross_attn(self.norm(tokens), context, context_mask)
        return tokens + self.ffn(self.norm2(tokens))


class Conv1D(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(inputs, outputs))
        self.bias = nn.Parameter(torch.zeros(outputs))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return functional.linear(values, self.weight.t(), self.bias)


class Block(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.ln_1 = nn.LayerNorm(width, eps=1e-5)
        self.ln_2 = nn.LayerNorm(width, eps=1e-5)
        self.attn = nn.ModuleDict(
            {"c_attn": Conv1D(width, 3 * width), "c_proj": Conv1D(width, width)}
        )
        self.mlp = nn.ModuleDict(
            {"c_fc": Conv1D(width, 4 * width), "c_proj": Conv1D(4 * width, width)}
        )

    def forward(self, tokens, cache=None, filled=0):
        batch, length, width = tokens.shape
        queries, keys, values = (
            part.view(batch, length, self.heads, width // self.heads).transpose(1, 2)
            for part in self.attn["c_attn"](self.ln_1(tokens)).split(width, dim=2)
        )
        if cache is not None:
            if not cache:
                shape = (batch, self.heads, MAX_LENGTH, width // self.heads)
                cache.extend(keys.new_empty(shape) for _ in range(2))
            end = filled + length
            cache[0][:, :, filled:end] = keys
            cache[1][:, :, filled:end] = values
            keys, values = cache[0][:, :, :end], cache[1][:, :, :end]
        mixed = functional.scaled_dot_product_attention(
            queries, keys, values, is_causal=filled == 0 and length > 1
        )
        tokens = tokens + self.attn["c_proj"](
            mixed.transpose(1, 2).reshape(batch, length, width)
        )
        hidden = functional.gelu(
            self.mlp["c_fc"](self.ln_2(tokens)), approximate="tanh"
        )
        return tokens + self.mlp["c_proj"](hidden)


class MsGpt(nn.Module):
    def __init__(
        self, vocabulary: int, width: int = 768, layers: int = 12, heads: int = 12
    ) -> None:
        super().__init__()
        self.wte = nn.Embedding(vocabulary, width)
        self.wpe = nn.Embedding(MAX_LENGTH, width)
        self.h = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(width, eps=1e-5)
        self.fp_encoder = FingerprintEncoder(width, heads)
        self.formula_encoder = FormulaEncoder(width)
        self.cross_attn_layers = nn.ModuleDict(
            {str(i): Conditioner(width, heads) for i in range(1, layers, 2)}
        )
        self.context_proj = nn.Linear(width, width)

    @classmethod
    def from_checkpoint(cls, path: Path, vocabulary: int) -> "MsGpt":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        state = {}
        for name, value in saved.items():
            if (
                name.startswith("transformer.")
                or name.endswith((".attn.bias", ".attn.masked_bias"))
                or name == "gpt2.lm_head.weight"
            ):
                continue
            name = name.removeprefix("gpt2.transformer.")
            for suffix, kind in (
                ("in_proj_weight", "weight"),
                ("in_proj_bias", "bias"),
            ):
                if name.endswith(f"cross_attn.{suffix}"):
                    parts = value.chunk(3, dim=0)
                    for part, target in zip(parts, PROJECTIONS, strict=True):
                        state[f"{name.removesuffix(suffix)}{target}.{kind}"] = (
                            part.contiguous()
                        )
                    break
            else:
                state[name] = value
        model = cls(vocabulary)
        model.load_state_dict(state, strict=True)
        return model

    def condition(self, bits, values, bit_mask, formulas):
        fingerprint = self.fp_encoder(bits, values, bit_mask)
        formula = self.formula_encoder(formulas)
        context = self.context_proj(torch.cat([fingerprint, formula], dim=1))
        mask = torch.cat(
            [
                bit_mask,
                torch.ones(formula.shape[:2], dtype=torch.bool, device=bits.device),
            ],
            dim=1,
        )
        return context, mask

    def forward(self, tokens, bits, values, bit_mask, formulas):
        context, mask = self.condition(bits, values, bit_mask, formulas)
        places = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.wte(tokens) + self.wpe(places)
        for index, block in enumerate(self.h):
            hidden = block(hidden)
            if str(index) in self.cross_attn_layers:
                hidden = self.cross_attn_layers[str(index)](hidden, context, mask)
        return functional.linear(self.ln_f(hidden), self.wte.weight)

    @torch.inference_mode()
    def generate(
        self,
        bits,
        values,
        bit_mask,
        formulas,
        prefix: torch.Tensor,
        end: int,
        top_k: int = 50,
        top_p: float = 0.95,
    ) -> torch.Tensor:
        device = bits.device
        with torch.autocast(device.type, enabled=False):
            context, mask = self.condition(
                bits, values.float(), bit_mask, formulas.float()
            )
        tokens = prefix
        unfinished = torch.ones(len(tokens), dtype=torch.bool, device=device)
        self.nonfinite = torch.zeros((), dtype=torch.int64, device=device)
        caches = [[] for _ in self.h]
        fed = 0
        while tokens.shape[1] < MAX_LENGTH and unfinished.any():
            new = tokens[:, fed:]
            places = torch.arange(fed, tokens.shape[1], device=device)
            hidden = self.wte(new) + self.wpe(places)
            for index, block in enumerate(self.h):
                hidden = block(hidden, caches[index], fed)
                if str(index) in self.cross_attn_layers:
                    hidden = self.cross_attn_layers[str(index)](hidden, context, mask)
            fed = tokens.shape[1]
            logits = functional.linear(
                self.ln_f(hidden[:, -1]), self.wte.weight
            ).float()
            self.nonfinite += (~torch.isfinite(logits)).sum()
            logits[logits < logits.topk(top_k).values[:, -1:]] = -torch.inf
            ordered, order = logits.sort(descending=True)
            drop = ordered.softmax(-1).cumsum(-1) > top_p
            drop[:, 1:] = drop[:, :-1].clone()
            drop[:, 0] = False
            logits[drop.scatter(1, order, drop)] = -torch.inf
            chosen = torch.multinomial(logits.softmax(-1), 1)
            tokens = torch.cat([tokens, chosen], dim=1)
            unfinished &= chosen.squeeze(1) != end
        return tokens


def active_bits(fingerprints: torch.Tensor):
    ranked = fingerprints.sort(dim=1, descending=True, stable=True)
    values = ranked.values[:, :MAX_ACTIVE_BITS]
    mask = values > 0
    mask[:, 0] = True
    return ranked.indices[:, :MAX_ACTIVE_BITS] * mask, values * mask, mask


def save_checkpoint(model: MsGpt, path: Path) -> None:
    state = {}
    for name, value in model.state_dict().items():
        if name.startswith(("wte.", "wpe.", "h.", "ln_f.")):
            state[f"gpt2.transformer.{name}"] = value
        elif ".cross_attn.q_proj." in name:
            stem, kind = name.split("q_proj.")
            state[f"{stem}in_proj_{kind}"] = torch.cat(
                [model.state_dict()[f"{stem}{part}.{kind}"] for part in PROJECTIONS]
            )
        elif ".cross_attn.k_proj." not in name and ".cross_attn.v_proj." not in name:
            state[name] = value
    torch.save(state, path)


class Tokenizer:
    def __init__(self, path: Path) -> None:
        saved = json.loads(path.read_text())
        vocabulary = dict(saved["model"]["vocab"])
        for extra in ("<", ">"):
            vocabulary.setdefault(extra, len(vocabulary))
        self.vocabulary = vocabulary
        self.tokens = {index: token for token, index in vocabulary.items()}
        self.special = {
            vocabulary[t["content"]] for t in saved["added_tokens"] if t.get("special")
        }
        self.start, self.end = vocabulary["[CLS]"], vocabulary["[SEP]"]
        self.size = len(vocabulary)

    def decode(self, tokens: list[int]) -> str:
        out = []
        for token in tokens:
            if token == self.end:
                break
            if token not in self.special:
                out.append(self.tokens.get(int(token), ""))
        return "".join(out).replace("</w>", "")


def formula_vectors(formulas: np.ndarray) -> np.ndarray:
    out = np.zeros((len(formulas), len(ELEMENTS)), dtype=np.float32)
    for place, element in enumerate(FORMULA_ELEMENTS):
        out[:, ELEMENTS.index(element)] = formulas[:, place]
    return out


def soft_queries(probabilities: np.ndarray, draws: int) -> np.ndarray:
    kept = np.where(probabilities >= MIN_PROBABILITY, probabilities, 0.0)
    return np.repeat(kept.astype(np.float32)[:, None], draws, axis=1)


def allowed(molecule: Chem.Mol) -> bool:
    if molecule.GetNumHeavyAtoms() > MAX_HEAVY or len(Chem.GetMolFrags(molecule)) != 1:
        return False
    return not any(
        a.GetSymbol() not in ELEMENT_IDS
        or a.GetFormalCharge()
        or a.GetNumRadicalElectrons()
        or a.GetIsotope()
        for a in molecule.GetAtoms()
    )


def formula_vector(counts: dict[str, int]) -> np.ndarray:
    return np.array([counts.get(e, 0) for e in ELEMENTS], dtype=np.float32)


def branch_numbers(text: str) -> list[int]:
    text = re.sub(r"\[.*?\]", "", text)
    found = []
    for double, single in re.findall(r"((?<=%)\d{2})|((?<!%)\d+)(?![^\[]*\])", text):
        if double:
            found.append(int(double))
        else:
            found.extend(int(digit) for digit in single)
    return found


def safe_molecule(text: str) -> Chem.Mol | None:
    if not text:
        return None
    try:
        parts = [text]
        for index, (number, count) in enumerate(Counter(branch_numbers(text)).items()):
            if count % 2:
                closure = str(number) if number < 10 else f"%{number}"
                parts.append(f"[*:{index + 1}]{closure}")
        molecule = Chem.MolFromSmiles(".".join(parts))
        if molecule is None:
            return None
        if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
            editable = Chem.RWMol(molecule)
            dropped = []
            for atom in editable.GetAtoms():
                if atom.GetAtomicNum() != 0:
                    continue
                bonds = list(atom.GetBonds())
                if len(bonds) == 1 and bonds[0].GetBondType() not in (
                    Chem.BondType.SINGLE,
                    Chem.BondType.AROMATIC,
                ):
                    atom.SetAtomicNum(6)
                    atom.SetAtomMapNum(0)
                    atom.SetIsotope(0)
                else:
                    dropped.append(atom.GetIdx())
            for index in sorted(dropped, reverse=True):
                editable.RemoveAtom(index)
            molecule = editable.GetMol()
            Chem.SanitizeMol(molecule)
        Chem.RemoveStereochemistry(molecule)
        molecule = Chem.MolFromSmiles(Chem.MolToSmiles(molecule))
        if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
            return None
        return molecule
    except (RuntimeError, ValueError):
        return None
