import math

import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.config import ExperimentConfig

MZ_WAVELENGTHS = (
    [1000.0 ** (index / 23) for index in range(24)]
    + [1 / harmonic for harmonic in range(2, 9)]
    + [0.005 * 20.0 ** (index / 16) for index in range(17)]
)
MZ_FREQUENCIES = len(MZ_WAVELENGTHS)
MZ_INVERSES = [1 / wavelength for wavelength in MZ_WAVELENGTHS]
PEAK_LAYERS = 3
PEAK_INPUTS = 4 * MZ_FREQUENCIES
SIGNAL_INPUTS = 2
PRECURSOR_STRENGTH = 1.1


def encode_mz(values: torch.Tensor) -> torch.Tensor:
    inverses = torch.tensor(MZ_INVERSES, device=values.device, dtype=torch.float64)
    turns = values.double().unsqueeze(-1) * inverses
    phases = (2 * math.pi) * (turns - turns.floor()).float()
    return torch.cat([phases.sin(), phases.cos()], dim=-1).to(values.dtype)


class LightPeakEncoder(nn.Module):
    def __init__(self, config: ExperimentConfig):
        super().__init__()
        dim = config.model.dim
        self.inputs = nn.Sequential(nn.Linear(PEAK_INPUTS, dim), nn.GELU())
        self.signals = nn.Sequential(nn.Linear(SIGNAL_INPUTS, dim), nn.GELU())
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=config.model.heads,
                dim_feedforward=4 * dim,
                dropout=config.model.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            PEAK_LAYERS,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(dim)
        torch.backends.mha.set_fastpath_enabled(False)

    def forward(
        self,
        batch: dict,
        context: torch.Tensor,
        hidden: torch.Tensor | None = None,
        blank: torch.Tensor | None = None,
        quiet: torch.Tensor | None = None,
        hush: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        precursors = batch["precursors"].unsqueeze(1)
        mzs = torch.cat([precursors, batch["mzs"]], dim=1)
        intensities = batch["intensities"]
        strengths = intensities / intensities.max(dim=1, keepdim=True).values.clamp(
            min=1e-9
        )
        strengths = torch.cat(
            [torch.full_like(precursors, PRECURSOR_STRENGTH), strengths], dim=1
        )
        losses = precursors - mzs
        masses = self.inputs(torch.cat([encode_mz(mzs), encode_mz(losses)], dim=-1))
        if hidden is not None:
            hidden = torch.cat([torch.zeros_like(hidden[:, :1]), hidden], dim=1)
            masses = torch.where(hidden.unsqueeze(-1), blank.to(masses.dtype), masses)
        signals = self.signals(torch.stack([strengths, strengths.sqrt()], dim=-1))
        if quiet is not None:
            quiet = torch.cat([torch.zeros_like(quiet[:, :1]), quiet], dim=1)
            signals = torch.where(quiet.unsqueeze(-1), hush.to(signals.dtype), signals)
        padding = mzs == 0
        tokens = masses + signals + context
        for layer in self.layers.layers:
            tokens = encoder_layer(layer, tokens, padding)
        return self.norm(tokens), padding, strengths


def encoder_layer(
    layer: nn.TransformerEncoderLayer, tokens: torch.Tensor, padding: torch.Tensor
) -> torch.Tensor:
    attention = layer.self_attn
    batch, width, dim = tokens.shape
    heads = attention.num_heads
    drop = attention.dropout if layer.training else 0.0
    projected = F.linear(
        layer.norm1(tokens), attention.in_proj_weight, attention.in_proj_bias
    )
    queries, keys, values = (
        projected.view(batch, width, 3, heads, dim // heads)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    mixed = F.scaled_dot_product_attention(
        queries, keys, values, attn_mask=(~padding)[:, None, None, :], dropout_p=drop
    )
    mixed = attention.out_proj(mixed.transpose(1, 2).reshape(batch, width, dim))
    tokens = tokens + layer.dropout1(mixed)
    hidden = layer.dropout(layer.activation(layer.linear1(layer.norm2(tokens))))
    return tokens + layer.dropout2(layer.linear2(hidden))
