import math

import torch
from torch import nn

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.modeling.attention import DepthMixer, PackedLayout, packed_layer

MZ_WAVELENGTHS = (
    [1000.0 ** (index / 23) for index in range(24)]
    + [1 / harmonic for harmonic in range(2, 9)]
    + [0.005 * 20.0 ** (index / 16) for index in range(17)]
)
MZ_FREQUENCIES = len(MZ_WAVELENGTHS)
MZ_INVERSES = [1 / wavelength for wavelength in MZ_WAVELENGTHS]
PEAK_INPUTS = 4 * MZ_FREQUENCIES
SIGNAL_INPUTS = 2
PRECURSOR_STRENGTH = 1.1


_MZ_INVERSES_CACHE: dict[torch.device, torch.Tensor] = {}


def encode_mz(values: torch.Tensor) -> torch.Tensor:
    inverses = _MZ_INVERSES_CACHE.get(values.device)
    if inverses is None:
        inverses = torch.tensor(MZ_INVERSES, device=values.device, dtype=torch.float64)
        _MZ_INVERSES_CACHE[values.device] = inverses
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
            config.model.peak_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(dim)
        head = dim // config.model.heads
        layers = config.model.peak_layers
        self.query_norms = nn.ModuleList(nn.LayerNorm(head) for _ in range(layers))
        self.key_norms = nn.ModuleList(nn.LayerNorm(head) for _ in range(layers))
        self.mixers = None
        if config.model.cross_residuals:
            self.mixers = nn.ModuleList(
                nn.ModuleList(
                    DepthMixer(depth + 1, dim, latest=False) for _ in range(3)
                )
                for depth in range(layers)
            )
        torch.backends.mha.set_fastpath_enabled(False)

    def forward(
        self, batch: dict, context: torch.Tensor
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
        padding = ~(mzs > 0)
        layout = PackedLayout.of(~padding, batch["peak_tokens"])
        packed = mzs.flatten()[layout.flat]
        losses = precursors.squeeze(1)[layout.rows] - packed
        powers = strengths.flatten()[layout.flat]
        masses = self.inputs(torch.cat([encode_mz(packed), encode_mz(losses)], dim=-1))
        signals = self.signals(torch.stack([powers, powers.sqrt()], dim=-1))
        tokens = masses + signals + context.squeeze(1)[layout.rows]
        if self.mixers is None:
            for layer, query_norm, key_norm in zip(
                self.layers.layers, self.query_norms, self.key_norms, strict=True
            ):
                tokens = packed_layer(layer, tokens, layout, (query_norm, key_norm))
            return layout.unpack(self.norm(tokens)), padding, strengths
        stack = [tokens]
        for layer, query_norm, key_norm, mixers in zip(
            self.layers.layers,
            self.query_norms,
            self.key_norms,
            self.mixers,
            strict=True,
        ):
            inputs = tuple(mixer(stack) for mixer in mixers)
            updated = packed_layer(
                layer, tokens, layout, (query_norm, key_norm), inputs
            )
            stack.append(updated - tokens)
            tokens = updated
        return layout.unpack(self.norm(tokens)), padding, strengths
