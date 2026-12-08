import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.crossencoder.analogue_match import ANALOGUE_MATCH_WIDTH
from enveda_casmi.crossencoder.bits import noised
from enveda_casmi.crossencoder.derivatives import DERIV_WIDTH
from enveda_casmi.crossencoder.library_match import LIBRARY_MATCH_WIDTH
from enveda_casmi.crossencoder.matching import (
    EPSILON,
    FIRST_PERIOD,
    MATCH_FEATURES,
    MZ_BANDS,
    PERIOD_RATIO,
    PERIODS,
    SHIFTS,
    bernoulli_scores,
    bit_flags,
    entropy,
    explained_tokens,
    fourier,
    list_frequency,
    match_features,
    match_statistics,
    peak_matches,
    predicted_match_features,
    reference_similarity,
    unpacked,
)
from enveda_casmi.crossencoder.store import (
    ANALOGUE_BANDS,
    ANALOGUES,
    ANALOGUES_FAMILY,
    BITS,
    BLINDED_FEATURES,
    CONDITION_FEATURES,
    DEFAULT_PRIOR_WIDTH,
    ENCODER_FAMILY,
    ENCODER_WIDTH,
    ENERGIES,
    FAMILIES,
    FLAGS_FAMILY,
    FORWARD_SOURCES,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    PREDICTED_EACH,
    PREDICTED_FAMILY,
    PREDICTED_PEAKS,
    PRIORS_FAMILY,
    RAW_PEAKS_EACH,
    RAW_SPECTRA,
    SCALARS,
    TOP_BITS,
    WIDE_ENERGIES,
    WIDE_MATCH_WIDTH,
    WIDE_TOKEN_PEAKS,
    channel_enabled,
    condition_class,
    validate_exclude,
    validate_prior_width,
)
from enveda_casmi.inference.analogues import SAME

__all__ = [
    "ANALOGUES_FAMILY",
    "ANALOGUE_EDGES",
    "BASE_SCALE",
    "BERNOULLI_RANGE",
    "DROPOUT",
    "EPSILON",
    "FAMILIES",
    "FIRST_PERIOD",
    "HEADS",
    "KIND_CONDITION",
    "KIND_ENCODER",
    "KIND_PREDICTED",
    "KIND_RAW",
    "KIND_READOUT",
    "KIND_SCALAR",
    "LAYERS",
    "MATCH_FEATURES",
    "MZ_BANDS",
    "PERIODS",
    "PERIOD_RATIO",
    "READER_LAYERS",
    "SHIFTS",
    "WIDTH",
    "Attention",
    "Block",
    "Ranker",
    "Reader",
    "ReaderBlock",
    "bernoulli_scores",
    "bit_flags",
    "entropy",
    "explained_tokens",
    "feed_forward",
    "fourier",
    "list_frequency",
    "match_features",
    "match_statistics",
    "peak_matches",
    "reference_similarity",
    "small_mlp",
    "unpacked",
]

WIDTH = 256
HEADS = 4
LAYERS = 4
READER_LAYERS = 2
DROPOUT = 0.1
BASE_SCALE = 0.05
BERNOULLI_RANGE = 100.0
ANALOGUE_EDGES = torch.tensor([0.2, 0.35, 0.5, 0.65, 0.8])
KIND_READOUT, KIND_SCALAR, KIND_PREDICTED, KIND_RAW, KIND_ENCODER, KIND_CONDITION = (
    range(6)
)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.keys = nn.Linear(WIDTH, 2 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.temperature = 1.0

    def split(self, found: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        size, length = found.shape[:2]
        found = found.view(size, length, 2, HEADS, WIDTH // HEADS)
        return found[:, :, 0].transpose(1, 2), found[:, :, 1].transpose(1, 2)

    def project(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.split(self.keys(memory))

    def project_memory(
        self,
        memory: torch.Tensor,
        base: torch.Tensor,
        table: torch.Tensor | None,
        keep: torch.Tensor,
        extra: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        own = self.keys(base)
        if table is None:
            flagged = [own]
        else:
            shifts = F.linear(table, self.keys.weight)
            gate = keep.view(-1, 1, 1).to(own.dtype)
            flagged = [own + shifts[flag] * gate for flag in range(2)]
        if extra is not None:
            banded = F.linear(extra[1], self.keys.weight)
            analogue = self.keys(extra[0])
            flagged += [analogue + banded[band] for band in range(len(banded))]
        return self.split(torch.cat([self.keys(memory), *flagged], dim=1))

    def attend(self, stream, keys, values, mask) -> torch.Tensor:
        size, length = stream.shape[:2]
        queries = self.query(stream).view(size, length, HEADS, -1).transpose(1, 2)
        scale = (
            None
            if self.temperature == 1.0
            else (queries.shape[-1] ** -0.5) / self.temperature
        )
        out = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=mask,
            dropout_p=DROPOUT if self.training else 0.0,
            scale=scale,
        )
        return self.out(out.transpose(1, 2).reshape(size, length, WIDTH))

    def forward(self, stream, memory, allowed) -> torch.Tensor:
        return self.attend(stream, *self.project(memory), allowed[:, None, None, :])


def feed_forward() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(WIDTH, 4 * WIDTH),
        nn.GELU(),
        nn.Dropout(DROPOUT),
        nn.Linear(4 * WIDTH, WIDTH),
    )


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))
        self.own = Attention()
        self.cross = Attention()
        self.feed = feed_forward()

    def forward(self, stream, allowed, shared, bits, cross_mask, size, readout_only):
        normed = self.norms[0](stream)
        if readout_only:
            stream = stream[:, :1] + self.own(normed[:, :1], normed, allowed)
        else:
            stream = stream + self.own(normed, normed, allowed)
        keys, values = self.cross.project_memory(shared, *bits)
        queries = self.norms[1](stream).view(size, -1, WIDTH)
        stream = stream + self.cross.attend(queries, keys, values, cross_mask).view(
            stream.shape
        )
        return stream + self.feed(self.norms[2](stream))


class ReaderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(2))
        self.attention = Attention()
        self.feed = feed_forward()

    def forward(self, readout: torch.Tensor, listed: torch.Tensor) -> torch.Tensor:
        normed = self.norms[0](readout)
        readout = readout + self.attention(normed, normed, listed)
        return readout + self.feed(self.norms[1](readout))


class Reader(nn.Module):
    def __init__(self, world_head: bool = False, leader_inputs: bool = False):
        super().__init__()
        self.world_head = world_head
        self.blocks = nn.ModuleList(ReaderBlock() for _ in range(READER_LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.logit = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.logit.weight)
        nn.init.zeros_(self.logit.bias)
        if world_head:
            self.world_mlp = nn.Sequential(
                nn.Linear(WIDTH + 2 * leader_inputs, WIDTH),
                nn.GELU(),
                nn.Linear(WIDTH, 1),
            )
            self.world_token = nn.Linear(1, WIDTH)

    def forward(
        self, readout: torch.Tensor, listed: torch.Tensor, leader=None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        world = None
        if self.world_head:
            weight = listed.unsqueeze(-1).to(readout.dtype)
            pooled = (readout * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1)
            if leader is not None:
                pooled = torch.cat([pooled, leader.to(pooled.dtype)], dim=-1)
            world = self.world_mlp(pooled).squeeze(-1).float()
            token = self.world_token(world.sigmoid().unsqueeze(-1).to(readout.dtype))
            readout = torch.cat([readout, token.unsqueeze(1)], dim=1)
            listed = torch.cat([listed, listed.new_ones(listed.shape[0], 1)], dim=1)
        for block in self.blocks:
            readout = block(readout, listed)
        with torch.autocast(readout.device.type, enabled=False):
            logits = self.logit(self.norm(readout.float())).squeeze(-1)
        if self.world_head:
            logits = logits[:, :-1]
        return logits, world


CANDIDATE_KEYS = (
    "fingerprints",
    "listed",
    "scalars",
    "priors",
    "predicted_mz",
    "predicted_height",
    "formulas",
    "novo",
    "library_match",
    "analogue_match",
    "derivatives",
    "wide_match",
    "graph",
    "graph_known",
    "measured",
    "measured_instrument",
)


def candidate_subset(batch: dict, top: torch.Tensor) -> dict:
    subset = dict(batch)
    for key in CANDIDATE_KEYS:
        if key in batch:
            value = batch[key]
            index = top.view(*top.shape, *([1] * (value.dim() - 2)))
            subset[key] = value.gather(1, index.expand(*top.shape, *value.shape[2:]))
    truth = batch["truth"]
    found = (top == truth.unsqueeze(1)) & (truth >= 0).unsqueeze(1)
    subset["truth"] = torch.where(found.any(dim=1), found.int().argmax(dim=1), -1)
    return subset


def small_mlp(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))


def _optional_batch(batch: dict, key: str, zeroed: bool) -> torch.Tensor:
    return torch.zeros_like(batch[key]) if zeroed else batch[key]


class Ranker(nn.Module):
    def __init__(
        self,
        exclude: tuple[str, ...] = (),
        peak_frequency: bool = False,
        analogues: bool = False,
        spectral_margin: bool = False,
        discriminative_bits: bool = False,
        spectral_additive: bool = False,
        world_head: bool = False,
        world_leader: bool = False,
        own_reference: bool = False,
        reference_peaks: bool = False,
        forward_sources: tuple[int, ...] = (0,),
        reference_match: bool = False,
        statistics: bool = False,
        energy_bands: bool = False,
        library_match: bool = False,
        analogue_match: bool = False,
        derivatives: bool = False,
        decoupled_priors: bool = False,
        prior_width: int = DEFAULT_PRIOR_WIDTH,
        two_stage: int = 0,
        second_weight: float = 1.0,
        second_residual: bool = False,
        residual_detach: bool = False,
        train_tops: tuple[int, ...] = (),
        wide_match: bool = False,
        blind_instrument: bool = False,
        wide_tokens: bool = False,
        graph_width: int = 0,
    ):
        super().__init__()
        if blind_instrument and reference_peaks:
            raise ValueError("blind_instrument cannot combine with reference_peaks")
        if wide_tokens and (
            reference_peaks
            or energy_bands
            or tuple(forward_sources) != (0,)
            or "predicted" in validate_exclude(exclude)
        ):
            raise ValueError(
                "wide_tokens needs GLACIER peaks alone, without reference_peaks or energy_bands"
            )
        self.blind_instrument = blind_instrument
        self.predicted_peaks = WIDE_TOKEN_PEAKS if wide_tokens else PREDICTED_PEAKS
        self.two_stage = two_stage
        self.second_weight = second_weight
        self.second_residual = second_residual
        self.residual_detach = residual_detach
        self.train_tops = tuple(train_tops)
        if two_stage:
            self.register_buffer("two_stage_top", torch.tensor(two_stage))
        exclude = validate_exclude(exclude)
        self.library_match = channel_enabled(library_match, "library_match", exclude)
        self.analogue_match = channel_enabled(analogue_match, "analogue_match", exclude)
        self.derivatives = channel_enabled(derivatives, "derivatives", exclude)
        self.decoupled_priors = decoupled_priors
        self.prior_width = prior_width
        self.energy_bands = energy_bands
        if statistics and "predicted" in exclude:
            raise ValueError("statistics needs predicted peaks")
        if wide_match and "predicted" in exclude:
            raise ValueError("wide_match needs predicted peaks")
        self.wide_match = wide_match
        self.statistics = statistics
        if reference_match and not reference_peaks:
            raise ValueError("reference_match needs reference_peaks")
        if reference_match and "predicted" in exclude:
            raise ValueError("reference_match needs predicted peaks")
        self.reference_match = reference_match
        self.predicted_family = "predicted" not in exclude or reference_peaks
        if not forward_sources and "predicted" not in exclude:
            raise ValueError(
                "forward_sources is empty but predicted peaks are not excluded"
            )
        if reference_peaks and "predicted" in exclude:
            forward_sources = (0,)
        if reference_peaks and 0 not in forward_sources:
            raise ValueError("reference_peaks needs GLACIER peaks")
        self.glacier_start = (
            list(forward_sources).index(0) * PREDICTED_PEAKS if reference_peaks else 0
        )
        self.reference_peaks = reference_peaks
        self.register_buffer(
            "forward_sources", torch.tensor(forward_sources), persistent=False
        )
        self.source_embedding = (
            None
            if tuple(forward_sources) == (0,)
            else nn.Embedding(len(FORWARD_SOURCES), WIDTH)
        )
        if own_reference and analogues:
            raise ValueError("own_reference cannot combine with analogues")
        self.own_reference = own_reference
        self.world_head = world_head
        self.exclude = exclude
        self.discriminative_bits = discriminative_bits
        if spectral_additive and not spectral_margin:
            raise ValueError("spectral_additive needs spectral_margin")
        self.spectral_additive = spectral_additive
        self.analogues = analogues
        self.peak_frequency = peak_frequency
        self.register_buffer("bit_table", torch.zeros(BITS, ENCODER_WIDTH))
        self.register_buffer("strength_weight", torch.zeros(ENCODER_WIDTH))
        self.register_buffer("strength_bias", torch.zeros(ENCODER_WIDTH))
        self.bit_in = nn.Linear(ENCODER_WIDTH, WIDTH)
        self.bit_norm = nn.LayerNorm(WIDTH)
        self.flag_embedding = nn.Embedding(2, WIDTH)
        self.encoder_in = nn.Linear(ENCODER_WIDTH, WIDTH)
        self.encoder_norm = nn.LayerNorm(WIDTH)
        self.mz_in = nn.Linear(2 * MZ_BANDS, WIDTH)
        self.height_in = small_mlp(1)
        self.match_in = small_mlp(2 + peak_frequency + 2 * statistics)
        self.rank_embedding = nn.Embedding(RAW_PEAKS_EACH, WIDTH)
        self.slot_embedding = nn.Embedding(RAW_SPECTRA, WIDTH)
        self.adduct_embedding = nn.Embedding(len(GLACIER_ADDUCTS) + 1, WIDTH)
        self.instrument_embedding = (
            None if blind_instrument else nn.Embedding(len(INSTRUMENTS) + 1, WIDTH)
        )
        self.energy_embedding = nn.Embedding(
            (len(WIDE_ENERGIES) if wide_tokens else len(ENERGIES)) + reference_peaks,
            WIDTH,
        )
        self.condition_in = small_mlp(CONDITION_FEATURES)
        self.memory_norm = nn.LayerNorm(WIDTH)
        self.scalar_in = small_mlp(
            MATCH_FEATURES + 1 + len(SCALARS) + 2 * spectral_margin
        )
        if decoupled_priors:
            self.prior_head = nn.Sequential(
                nn.Linear(prior_width, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.prior_head[-1].weight)
            nn.init.zeros_(self.prior_head[-1].bias)
        else:
            self.prior_in = small_mlp(prior_width)
            self.unknown = nn.Parameter(torch.zeros(WIDTH))
        self.readout = nn.Parameter(torch.zeros(WIDTH))
        self.kinds = nn.Embedding(6, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.final = nn.LayerNorm(WIDTH)
        self.world_leader = world_leader
        self.reader = Reader(world_head, world_leader)
        self.base_scale = nn.Parameter(torch.tensor(BASE_SCALE))
        if spectral_additive:
            self.margin_scale = nn.Parameter(torch.tensor(BASE_SCALE))
        nn.init.normal_(self.readout, std=0.02)
        if not decoupled_priors:
            nn.init.normal_(self.unknown, std=0.02)
        if peak_frequency:
            self.raw_share_in = small_mlp(1)
        if analogues or own_reference:
            self.analogue_in = small_mlp(2)
            self.analogue_shift = nn.Linear(2 * MZ_BANDS, WIDTH)
            self.analogue_polarity = nn.Embedding(2, WIDTH)
            self.analogue_rank = nn.Embedding(ANALOGUES, WIDTH)
            self.analogue_band = nn.Embedding(
                1 if own_reference else ANALOGUE_BANDS, WIDTH
            )
            self.analogue_norm = nn.LayerNorm(WIDTH)
            self.analogue_kind = nn.Parameter(torch.zeros(WIDTH))
            nn.init.normal_(self.analogue_kind, std=0.02)
        if reference_match:
            self.reference_match_in = small_mlp(2)
        if statistics:
            self.statistics_in = small_mlp(6)
        if wide_match:
            self.wide_match_in = small_mlp(WIDE_MATCH_WIDTH)
        if self.library_match:
            self.library_match_in = small_mlp(LIBRARY_MATCH_WIDTH)
        if self.analogue_match:
            self.analogue_match_in = small_mlp(ANALOGUE_MATCH_WIDTH)
        if self.derivatives:
            self.derivatives_in = small_mlp(DERIV_WIDTH)
        self.graph_width = graph_width
        if graph_width:
            self.graph_in = small_mlp(graph_width)
            nn.init.zeros_(self.graph_in[-1].weight)
            nn.init.zeros_(self.graph_in[-1].bias)
            self.graph_unknown = nn.Parameter(torch.zeros(WIDTH))

    def prior_inputs(self, priors: torch.Tensor) -> torch.Tensor:
        width = priors.shape[-1]
        validate_prior_width(width, self.prior_width)
        if width > self.prior_width:
            return priors[..., : self.prior_width]
        return priors

    def load_bit_embedding(self, path) -> None:
        saved = np.load(path)
        self.bit_table.copy_(torch.from_numpy(saved["weight"]))
        self.strength_weight.copy_(torch.from_numpy(saved["strength_weight"]))
        self.strength_bias.copy_(torch.from_numpy(saved["strength_bias"]))

    def raw_tokens(self, batch: dict, prefix: str, raw_share=None) -> torch.Tensor:
        height = batch[prefix + "raw_height"].float().clamp(min=0).sqrt().unsqueeze(-1)
        rank = batch[prefix + "raw_rank"].long().clamp(min=0)
        slot = batch[prefix + "raw_slot"].long().clamp(min=0)
        tokens = (
            self.mz_in(fourier(batch[prefix + "raw_mz"]))
            + self.height_in(height)
            + self.rank_embedding(rank)
            + self.slot_embedding(slot)
        )
        if raw_share is not None:
            tokens = tokens + self.raw_share_in(raw_share.unsqueeze(-1))
        return tokens + self.kinds.weight[KIND_RAW]

    def query_memory(self, batch: dict, prefix: str, peak_drop: float, raw_share=None):
        size = batch["listed"].shape[0]
        raw = self.raw_tokens(batch, prefix, raw_share)
        vector = batch[prefix + "condition"]
        if self.blind_instrument:
            vector = vector.clone()
            vector[:, BLINDED_FEATURES] = 0.0
        condition = self.condition_in(vector).unsqueeze(1)
        condition = condition + self.kinds.weight[KIND_CONDITION]
        parts, allowed = [raw], [batch[prefix + "raw_slot"] >= 0]
        if "encoder" not in self.exclude:
            encoder = self.encoder_norm(
                self.encoder_in(batch[prefix + "peaks"].to(raw.dtype))
            )
            parts.append(encoder + self.kinds.weight[KIND_ENCODER])
            allowed.append(
                ~batch[prefix + "peak_pad"]
                & ~batch["drops"][:, ENCODER_FAMILY : ENCODER_FAMILY + 1]
            )
        if peak_drop > 0 and self.training:
            allowed = [
                item & (torch.rand(item.shape, device=item.device) >= peak_drop)
                for item in allowed
            ]
        tokens = self.memory_norm(torch.cat([*parts, condition], dim=1))
        allowed.append(torch.ones(size, 1, dtype=torch.bool, device=raw.device))
        return tokens, torch.cat(allowed, dim=1)

    def predicted_tokens(self, batch: dict, prefix: str):
        mz, height = batch["predicted_mz"], batch["predicted_height"]
        size, count, conditions, peaks = mz.shape
        if peaks != self.predicted_peaks * len(self.forward_sources):
            raise ValueError(
                f"batch has {peaks} predicted peaks, the model expects {self.predicted_peaks * len(self.forward_sources)}"
            )
        slots = batch["slots"].long()
        classes = torch.where(
            slots[..., 0] >= 0, condition_class(slots[..., 0], slots[..., 1]), -1
        )
        places = torch.arange(peaks, device=mz.device)
        within = places % self.predicted_peaks
        matched, raw_share, similarity, summary, measured_glacier = (
            predicted_match_features(
                batch,
                prefix,
                slots,
                classes,
                places,
                within,
                self.glacier_start,
                self.forward_sources,
                self.energy_bands,
                self.reference_peaks,
                self.statistics,
                self.reference_match,
                self.peak_frequency,
            )
        )
        adduct = self.adduct_embedding(
            torch.where(slots[..., 0] >= 0, slots[..., 0], len(GLACIER_ADDUCTS))
        )
        instrument = (
            torch.zeros_like(adduct)
            if self.blind_instrument
            else self.instrument_embedding(
                torch.where(slots[..., 1] >= 0, slots[..., 1], len(INSTRUMENTS))
            )
        )
        energy = self.energy_embedding(within // PREDICTED_EACH)
        rank = self.rank_embedding(within % PREDICTED_EACH)
        if self.source_embedding is not None:
            rank = rank + self.source_embedding(
                self.forward_sources[places // self.predicted_peaks]
            )
        fixed = (adduct + instrument).unsqueeze(2) + (energy + rank)
        tokens = (
            self.mz_in(fourier(mz))
            + self.height_in(height.float().sqrt().unsqueeze(-1))
            + self.match_in(matched)
            + fixed.unsqueeze(1)
            + self.kinds.weight[KIND_PREDICTED]
        )
        if self.reference_peaks:
            own = self.instrument_embedding(batch["measured_instrument"].long())
            shift = (
                own[:, :, :, within // PREDICTED_EACH] - instrument[:, None, :, None]
            ) + (self.energy_embedding.weight[len(ENERGIES)] - energy)
            tokens = tokens + measured_glacier.to(shift.dtype)[..., None] * shift
        allowed = (height > 0) & (slots[..., 0] >= 0).view(size, 1, conditions, 1)
        allowed = allowed & ~batch["drops"][:, PREDICTED_FAMILY].view(size, 1, 1, 1)
        return (
            tokens.reshape(size, count, conditions * peaks, WIDTH),
            allowed.reshape(size, count, conditions * peaks),
            raw_share,
            similarity,
            summary,
        )

    def analogue_inputs(self, batch: dict, prefix: str, bits: torch.Tensor):
        similarity, shift, positive = batch[prefix + "analogue_numbers"].unbind(-1)
        tokens = (
            self.analogue_in(torch.stack([similarity, similarity**3], dim=-1))
            + self.analogue_shift(fourier(shift))
            + self.analogue_polarity(positive.long())
            + self.analogue_rank.weight
            + self.analogue_kind
        )
        with torch.autocast(bits.device.type, enabled=False):
            others = unpacked(batch[prefix + "analogue_bits"])
            shared = bits @ others.transpose(1, 2)
            union = bits.sum(dim=-1, keepdim=True) + others.sum(dim=-1).unsqueeze(1)
            tanimoto = shared / (union - shared).clamp(min=1)
        reach = (similarity > 0).unsqueeze(1)
        reach = reach & (tanimoto >= SAME if self.own_reference else tanimoto < SAME)
        reach = reach & ~batch["drops"][:, ANALOGUES_FAMILY].view(-1, 1, 1)
        if self.own_reference:
            return self.analogue_norm(tokens), self.analogue_band.weight, reach
        band = torch.bucketize(tanimoto, ANALOGUE_EDGES.to(bits.device))
        within = band.unsqueeze(-1) == torch.arange(ANALOGUE_BANDS, device=bits.device)
        keyed = (within & reach.unsqueeze(-1)).permute(0, 1, 3, 2).flatten(2)
        return self.analogue_norm(tokens), self.analogue_band.weight, keyed

    def scalar_tokens(
        self, batch, probabilities, bits, prefix, similarity=None, summary=None
    ):
        with torch.autocast(bits.device.type, enabled=False):
            matched = match_features(probabilities, bits)
            base = bernoulli_scores(probabilities, bits)
        listed = batch["listed"]
        peak = base.masked_fill(~listed, -torch.inf).amax(dim=1, keepdim=True)
        centred = (base - peak).masked_fill(~listed, 0.0)
        zeroed = bool(prefix)
        scalars = _optional_batch(batch, "scalars", zeroed)
        centred_feature = (centred / BERNOULLI_RANGE).clamp(min=-5).unsqueeze(-1)
        if "match" in self.exclude or batch.get("drop_match", False):
            matched = torch.zeros_like(matched)
            centred_feature = torch.zeros_like(centred_feature)
            centred = torch.zeros_like(centred)
        scalar = self.scalar_in(torch.cat([matched, centred_feature, scalars], dim=-1))
        if similarity is not None:
            scalar = scalar + self.reference_match_in(similarity)
        if summary is not None:
            scalar = scalar + self.statistics_in(summary)
        if self.wide_match:
            wide = _optional_batch(batch, "wide_match", zeroed).float()
            wide = wide * ~batch["drops"][:, PREDICTED_FAMILY].view(-1, 1, 1)
            scalar = scalar + self.wide_match_in(wide)
        if self.library_match:
            scalar = scalar + self.library_match_in(
                _optional_batch(batch, "library_match", zeroed)
            )
        if self.analogue_match:
            ana = _optional_batch(batch, "analogue_match", zeroed)
            ana = ana * ~batch["drops"][:, ANALOGUES_FAMILY].view(-1, 1, 1)
            scalar = scalar + self.analogue_match_in(ana)
        if self.derivatives:
            scalar = scalar + self.derivatives_in(
                _optional_batch(batch, "derivatives", zeroed)
            )
        if self.graph_width:
            graph = self.graph_in(batch["graph"].float())
            known = batch["graph_known"].unsqueeze(-1)
            scalar = scalar + torch.where(known, graph, self.graph_unknown)
        if "priors" not in self.exclude and not self.decoupled_priors:
            prior = self.prior_in(self.prior_inputs(batch["priors"]))
            off = batch["drops"][:, PRIORS_FAMILY].view(-1, 1, 1)
            scalar = scalar + torch.where(off, self.unknown, prior)
        return scalar + self.kinds.weight[KIND_SCALAR], centred

    def with_noise(self, batch: dict, bit_noise: float) -> dict:
        truth = batch["truth"]
        rows = torch.arange(len(truth), device=truth.device)
        chosen = unpacked(batch["fingerprints"][rows, truth.clamp(min=0)])
        chosen = chosen * (truth >= 0).unsqueeze(1)
        found = noised(batch["probabilities"].float(), chosen, bit_noise)
        return batch | {"probabilities": found}

    def readouts(
        self,
        batch: dict,
        peak_drop: float = 0.0,
        rolled: bool = False,
        glacier: bool = True,
    ):
        prefix = "rolled_" if rolled else ""
        use_predicted = self.predicted_family and glacier
        packed, listed = batch["fingerprints"], batch["listed"]
        size, count = listed.shape
        device = listed.device
        bits = unpacked(packed)
        probabilities = batch[prefix + "probabilities"].float()
        if self.discriminative_bits:
            weight = listed.float().unsqueeze(-1)
            share = (bits * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1)
            found = probabilities.clamp(EPSILON, 1 - EPSILON)
            split = (found.log() - (1 - found).log()).abs() * share * (1 - share)
            chosen = split.topk(TOP_BITS, dim=1)
            ids, values = chosen.indices, probabilities.gather(1, chosen.indices)
            pad = chosen.values <= 0
        else:
            top = probabilities.topk(TOP_BITS, dim=1)
            ids, values = top.indices, top.values
            pad = values <= 0
        pad[:, 0] = False
        tokens = self.bit_table[ids] + (
            self.strength_weight * values.unsqueeze(-1) + self.strength_bias
        )
        bit_base = self.bit_norm(self.bit_in(tokens))
        raw_share = similarity = summary = None
        if use_predicted:
            predicted, predicted_allowed, raw_share, similarity, summary = (
                self.predicted_tokens(batch, prefix)
            )
        memory, memory_allowed = self.query_memory(batch, prefix, peak_drop, raw_share)
        scalar, centred = self.scalar_tokens(
            batch, probabilities, bits, prefix, similarity, summary
        )
        singles = torch.stack(
            [
                self.readout.expand(size, count, WIDTH)
                + self.kinds.weight[KIND_READOUT],
                scalar,
            ],
            dim=2,
        )
        stream, allowed = (
            singles,
            torch.ones(size, count, 2, dtype=torch.bool, device=device),
        )
        if use_predicted:
            stream = torch.cat([singles, predicted], dim=2)
            allowed = torch.cat([allowed, predicted_allowed], dim=2)
        length = stream.shape[2]
        valid = (~pad).unsqueeze(1)
        if "flags" in self.exclude:
            table = None
            keyed = valid.expand(-1, count, -1)
        else:
            flags = bit_flags(packed, ids)
            table = self.flag_embedding.weight
            keyed = torch.cat([(flags == flag) & valid for flag in range(2)], dim=-1)
        full = torch.cat([memory_allowed.unsqueeze(1).expand(-1, count, -1), keyed], -1)
        extra = ()
        if self.analogues or self.own_reference:
            base, bands, analogue_keyed = self.analogue_inputs(batch, prefix, bits)
            full = torch.cat([full, analogue_keyed], dim=-1)
            extra = ((base, bands),)
        cross_mask = (
            full.unsqueeze(2)
            .expand(-1, -1, length, -1)
            .reshape(size, 1, -1, full.shape[-1])
        )
        bit_inputs = (bit_base, table, ~batch["drops"][:, FLAGS_FAMILY], *extra)
        stream, allowed = stream.flatten(0, 1), allowed.flatten(0, 1)
        last = len(self.blocks) - 1
        for place, block in enumerate(self.blocks):
            final = place == last
            mask = full.unsqueeze(1) if final else cross_mask
            stream = block(stream, allowed, memory, bit_inputs, mask, size, final)
        margin_term = None
        if self.spectral_additive and not prefix:
            margin_term = self.margin_scale * batch["scalars"][..., -1].float()
        readout = self.final(stream[:, 0]).view(size, count, WIDTH)
        leader = None
        if self.reader.world_head and self.world_leader:
            spectral = (batch["scalars"][..., 0] > 0) & listed
            score = batch["scalars"][..., 1].float().masked_fill(~spectral, -1.0)
            best = score.topk(min(2, count), dim=1).values.clamp(min=0)
            second = best[:, 1] if count > 1 else torch.zeros_like(best[:, 0])
            leader = torch.stack([best[:, 0], best[:, 0] - second], dim=-1)
            if prefix:
                leader = torch.zeros_like(leader)
        return readout, centred, margin_term, leader

    def read(self, readout, centred, margin_term, leader, listed, prior_term=None):
        reader, world = self.reader(readout, listed, leader)
        scores = reader + self.base_scale * centred
        if margin_term is not None:
            scores = scores + margin_term
        if prior_term is not None:
            scores = scores + prior_term
        return (
            scores.masked_fill(~listed, -torch.inf),
            reader.masked_fill(~listed, -torch.inf),
            world,
        )

    def stages(
        self,
        batch: dict,
        peak_drop: float = 0.0,
        rolled: bool = False,
        top: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict, torch.Tensor]:
        first = self.scored(batch, peak_drop, rolled, False)[0]
        count = first.shape[1]
        top = first.detach().topk(min(top or self.two_stage, count), dim=1).indices
        subset = candidate_subset(batch, top)
        second = self.scored(subset, peak_drop, rolled, True)[0]
        if self.second_residual:
            base = first.gather(1, top)
            second = second + (base.detach() if self.residual_detach else base)
        return first, second, subset, top

    def world_parts(
        self, batch: dict, peak_drop: float = 0.0, rolled: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not self.two_stage:
            return self.scored(batch, peak_drop, rolled, True)
        first, second, _, top = self.stages(batch, peak_drop, rolled)
        rest = first.scatter(1, top, -torch.inf).amax(dim=1, keepdim=True)
        floor = second.masked_fill(~torch.isfinite(second), torch.inf)
        floor = floor.amin(dim=1, keepdim=True)
        lift = torch.nan_to_num(rest - floor + 1.0, nan=0.0, posinf=0.0, neginf=0.0)
        combined = first.scatter(1, top, second + lift.clamp(min=0.0))
        return combined, combined, None

    def scored(
        self,
        batch: dict,
        peak_drop: float = 0.0,
        rolled: bool = False,
        glacier: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        readout, centred, margin_term, leader = self.readouts(
            batch, peak_drop, rolled, glacier
        )
        prior_term = None
        if self.decoupled_priors and "priors" not in self.exclude:
            with torch.autocast(readout.device.type, enabled=False):
                prior_term = self.prior_head(
                    self.prior_inputs(batch["priors"]).float()
                ).squeeze(-1)
            prior_term = prior_term.masked_fill(
                batch["drops"][:, PRIORS_FAMILY : PRIORS_FAMILY + 1], 0.0
            )
        return self.read(
            readout, centred, margin_term, leader, batch["listed"], prior_term
        )

    def parts(
        self, batch: dict, peak_drop: float = 0.0, rolled: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.world_parts(batch, peak_drop, rolled)[:2]

    def set_attention_temperature(self, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError("attention_temperature must be positive")
        for module in self.modules():
            if isinstance(module, Attention):
                module.temperature = temperature

    def forward(
        self, batch: dict, peak_drop: float = 0.0, rolled: bool = False
    ) -> torch.Tensor:
        return self.parts(batch, peak_drop, rolled)[0]
