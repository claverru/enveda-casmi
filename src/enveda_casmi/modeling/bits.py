import torch
from torch import nn

from enveda_casmi.modeling.attention import PackedLayout, decoder_layer

TOP_BITS = 64
LOSS_SIDE_BIAS = -10.0
OBSOLETE = ("gate_slope", "gate_centre", "detection.weight", "detection.bias")


class BitPredictor(nn.Module):
    def __init__(
        self,
        bits: int,
        dim: int,
        heads: int,
        candidates: int,
        layers: int,
        queries: int,
        loss_side: bool,
    ):
        super().__init__()
        self.candidates = candidates
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, bits)
        self.loss_head = None
        if loss_side:
            self.loss_head = nn.Linear(dim, bits)
            nn.init.zeros_(self.loss_head.weight)
            nn.init.constant_(self.loss_head.bias, LOSS_SIDE_BIAS)
        self.embedding = nn.Embedding(bits, dim)
        self.strength = nn.Linear(1, dim)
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
            layers,
        )
        if queries:
            self.queries = nn.Embedding(queries, dim)
            self.block_inputs = nn.Linear(bits // queries, dim)
            self.residual = nn.Linear(dim, bits // queries)
        else:
            self.queries = None
            self.residual = nn.Linear(dim, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.register_buffer("teacher", torch.zeros(()), persistent=False)

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args) -> None:
        for name in OBSOLETE:
            state_dict.pop(prefix + name, None)
        if prefix + "head.weight" in state_dict:
            for name, value in self.residual.state_dict().items():
                state_dict.setdefault(
                    prefix + "residual." + name, torch.zeros_like(value)
                )
        super()._load_from_state_dict(state_dict, prefix, *args)

    def logits(
        self,
        peaks: torch.Tensor,
        padding: torch.Tensor,
        owners: torch.Tensor,
        prior: torch.Tensor,
        total: int,
        spectrum,
    ) -> torch.Tensor:
        return self.refined(
            self.base_logits(peaks, padding, owners, prior, total), spectrum
        )

    def base_logits(
        self,
        peaks: torch.Tensor,
        padding: torch.Tensor,
        owners: torch.Tensor,
        prior: torch.Tensor,
        total: int,
    ) -> torch.Tensor:
        keep = ~padding
        layout = PackedLayout.of(keep, total)
        packed = peaks.flatten(0, 1)[layout.flat]
        normed = self.norm(packed.to(self.head.weight.dtype))
        ones = normed.new_ones(len(owners))
        sizes = normed.new_zeros(len(prior)).index_add(0, owners, ones).unsqueeze(1)
        counts = keep.sum(dim=1, keepdim=True).clamp(min=1)
        spectrum_scores = self.pooled(self.head, normed, layout, keep, counts)
        if self.loss_head is not None:
            spectrum_scores = torch.logaddexp(
                spectrum_scores,
                self.pooled(self.loss_head, normed, layout, keep, counts),
            )
        molecule_scores = spectrum_scores.new_zeros(prior.shape).index_add(
            0, owners, spectrum_scores
        )
        return molecule_scores / sizes + prior

    @staticmethod
    def pooled(head, normed, layout, keep, counts) -> torch.Tensor:
        scores = layout.unpack(head(normed)).float()
        scores = scores.masked_fill(~keep.unsqueeze(-1), -torch.inf)
        return scores.logsumexp(dim=1) - counts.log()

    def peak_logits(
        self, peaks: torch.Tensor, spectra: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self.norm(peaks[spectra, positions].to(self.head.weight.dtype))
        return self.head(normed).float(), self.loss_head(normed).float()

    def refined(self, base: torch.Tensor, spectrum) -> torch.Tensor:
        if self.queries is not None:
            return self.grouped(base, spectrum)
        candidates = base.detach().topk(self.candidates, dim=1).indices
        dtype = spectrum.values.dtype
        strengths = base.detach().gather(1, candidates).sigmoid().unsqueeze(-1)
        context = self.embedding(candidates) + self.strength(strengths.to(dtype))
        for layer in self.detector.layers:
            context = decoder_layer(layer, context, spectrum.values, spectrum.padding)
        residual = self.residual(context).squeeze(-1).float()
        return base.float().scatter_add(1, candidates, residual)

    def grouped(self, base: torch.Tensor, spectrum) -> torch.Tensor:
        dtype = spectrum.values.dtype
        blocks = base.detach().sigmoid().view(len(base), len(self.queries.weight), -1)
        context = self.queries.weight + self.block_inputs(blocks.to(dtype))
        for layer in self.detector.layers:
            context = decoder_layer(layer, context, spectrum.values, spectrum.padding)
        return base.float() + self.residual(context).flatten(1).float()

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
        values = values + self.strength(chosen.values.unsqueeze(-1).to(dtype))
        detection = logits.gather(1, chosen.indices)
        values = values * torch.sigmoid(detection).unsqueeze(-1).to(values.dtype)
        padding = torch.zeros_like(chosen.indices, dtype=torch.bool)
        return values, padding, detection, chosen.indices
