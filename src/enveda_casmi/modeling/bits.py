import torch
from torch import nn

from enveda_casmi.modeling.attention import decoder_layer

TOP_BITS = 64
GATE_SLOPE = 10.0
GATE_CENTRE = 0.3
DETECTOR_LAYERS = 2


class BitPredictor(nn.Module):
    def __init__(self, bits: int, dim: int, heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, bits)
        self.embedding = nn.Embedding(bits, dim)
        self.strength = nn.Linear(1, dim)
        self.gate_slope = nn.Parameter(torch.tensor(GATE_SLOPE))
        self.gate_centre = nn.Parameter(torch.tensor(GATE_CENTRE))
        self.detector = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=4 * dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            DETECTOR_LAYERS,
        )
        self.detection = nn.Linear(dim, 1)
        nn.init.zeros_(self.detection.weight)
        nn.init.zeros_(self.detection.bias)
        self.register_buffer("teacher", torch.zeros(()), persistent=False)

    def logits(
        self,
        peaks: torch.Tensor,
        padding: torch.Tensor,
        owners: torch.Tensor,
        prior: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.norm(peaks.to(self.head.weight.dtype))
        ones = normed.new_ones(len(owners))
        sizes = normed.new_zeros(len(prior)).index_add(0, owners, ones).unsqueeze(1)
        keep = ~padding
        peak_scores = self.head(normed).float()
        peak_scores = peak_scores.masked_fill(~keep.unsqueeze(-1), -torch.inf)
        counts = keep.sum(dim=1, keepdim=True).clamp(min=1)
        spectrum_scores = peak_scores.logsumexp(dim=1) - counts.log()
        molecule_scores = spectrum_scores.new_zeros(prior.shape).index_add(
            0, owners, spectrum_scores
        )
        return molecule_scores / sizes + prior

    def tokens(
        self, logits: torch.Tensor, batch: dict, spectrum
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = logits.detach().sigmoid()
        if self.training:
            true = batch["fingerprints"].to(scores.dtype)
            scores = self.teacher * true + (1 - self.teacher) * scores
        chosen = scores.topk(TOP_BITS, dim=1)
        dtype = spectrum.values.dtype
        values = self.embedding(chosen.indices)
        strengths = chosen.values.unsqueeze(-1)
        values = values + self.strength(strengths.to(dtype))
        context = values
        for layer in self.detector.layers:
            context = decoder_layer(layer, context, spectrum.values, spectrum.padding)
        detection = self.detection(context).squeeze(-1).float() + self.gate_slope * (
            chosen.values - self.gate_centre
        )
        values = values * torch.sigmoid(detection).unsqueeze(-1).to(values.dtype)
        padding = torch.zeros_like(chosen.indices, dtype=torch.bool)
        return values, padding, detection, chosen.indices
