import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from enveda_casmi.crossencoder.bits import noised
from enveda_casmi.crossencoder.store import (
    ANALOGUE_BANDS,
    ANALOGUES,
    BITS,
    CONDITION_FEATURES,
    ENCODER_TOKENS,
    ENCODER_WIDTH,
    ENERGIES,
    FORWARD_SOURCES,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MATCH_PEAKS,
    MATCH_TOLERANCE,
    PREDICTED_EACH,
    PREDICTED_PEAKS,
    PRIORS,
    RAW_PEAKS,
    RAW_PEAKS_EACH,
    RAW_SPECTRA,
    SCALARS,
    TOP_BITS,
)
from enveda_casmi.inference.analogues import SAME

WIDTH = 256
HEADS = 4
LAYERS = 4
READER_LAYERS = 2
DROPOUT = 0.1
MATCH_FEATURES = 4
MZ_BANDS = 32
FIRST_PERIOD = 0.02
PERIOD_RATIO = 1.5
EPSILON = 1e-6
BASE_SCALE = 0.05
BERNOULLI_RANGE = 100.0
FAMILIES = ("predicted", "flags", "encoder", "priors", "analogues")
ANALOGUES_FAMILY = FAMILIES.index("analogues")
ANALOGUE_EDGES = torch.tensor([0.2, 0.35, 0.5, 0.65, 0.8])
SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)
PERIODS = FIRST_PERIOD * PERIOD_RATIO ** torch.arange(MZ_BANDS, dtype=torch.float64)
KIND_READOUT, KIND_SCALAR, KIND_PREDICTED, KIND_RAW, KIND_ENCODER, KIND_CONDITION = (
    range(6)
)
MEMORY_TOKENS = RAW_PEAKS + ENCODER_TOKENS + 1


def unpacked(packed: torch.Tensor) -> torch.Tensor:
    bits = (packed.unsqueeze(-1) >> SHIFTS.to(packed.device)) & 1
    return bits.flatten(-2).float()


def bit_flags(packed: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    index = (ids >> 3).unsqueeze(1).expand(-1, packed.shape[1], -1)
    shift = (7 - (ids & 7)).unsqueeze(1)
    return (packed.gather(2, index).long() >> shift) & 1


def bernoulli_scores(probabilities: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    found = probabilities.float().clamp(EPSILON, 1 - EPSILON)
    log_odds = found.log() - (1 - found).log()
    log_rest = (1 - found).log().sum(dim=-1, keepdim=True)
    return (bits.float() * log_odds.unsqueeze(1)).sum(dim=-1) + log_rest


def match_features(probabilities: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    dot = (bits * probabilities.unsqueeze(1)).sum(dim=-1)
    count = bits.sum(dim=-1)
    total = probabilities.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    norm = probabilities.norm(dim=-1, keepdim=True)
    cosine = dot / (count.sqrt() * norm).clamp(min=1e-6)
    return torch.stack(
        [cosine, dot / count.clamp(min=1), dot / total, count.clamp(min=1).log() / 5],
        dim=-1,
    )


def fourier(mz: torch.Tensor) -> torch.Tensor:
    turns = mz.double().unsqueeze(-1) / PERIODS.to(mz.device)
    phase = (2 * math.pi) * (turns - turns.floor()).float()
    return torch.cat([phase.sin(), phase.cos()], dim=-1)


def peak_matches(
    predicted: torch.Tensor,
    classes: torch.Tensor,
    match_mz: torch.Tensor,
    match_height: torch.Tensor,
    match_class: torch.Tensor,
) -> torch.Tensor:
    size, count, conditions, peaks = predicted.shape
    same = (match_class.unsqueeze(1) == classes.unsqueeze(2)) & (
        classes.unsqueeze(2) >= 0
    )
    index = same.long().argmax(dim=2, keepdim=True).expand(-1, -1, MATCH_PEAKS)
    height = match_height.float().gather(1, index)
    usable = (height > 0) & same.any(dim=2, keepdim=True)
    reference = torch.where(usable, match_mz.float().gather(1, index), torch.inf)
    values = predicted.float().permute(0, 2, 1, 3).reshape(size, conditions, -1)
    upper = torch.searchsorted(reference, values.contiguous())
    upper = upper.clamp(max=MATCH_PEAKS - 1)
    lower = (upper - 1).clamp(min=0)
    above = (reference.gather(2, upper) - values).abs()
    below = (reference.gather(2, lower) - values).abs()
    closer = below <= above
    nearest = torch.where(closer, below, above)
    place = torch.where(closer, lower, upper)
    hit = (nearest <= MATCH_TOLERANCE).float()
    features = torch.stack([hit, hit * height.gather(2, place)], dim=-1)
    features = features.view(size, conditions, count, peaks, 2)
    return features.permute(0, 2, 1, 3, 4)


def explained_tokens(
    predicted: torch.Tensor,
    classes: torch.Tensor,
    raw_mz: torch.Tensor,
    raw_height: torch.Tensor,
    raw_class: torch.Tensor,
) -> torch.Tensor:
    usable = (raw_height > 0) & (raw_class >= 0)
    same = usable.unsqueeze(1) & (raw_class.unsqueeze(1) == classes.unsqueeze(2))
    reference = torch.where(same, raw_mz.unsqueeze(1), torch.inf)
    distance = (predicted.unsqueeze(-1) - reference[:, None, :, None, :]).abs()
    return (distance <= MATCH_TOLERANCE).any(dim=3).any(dim=2)


def list_frequency(
    mz: torch.Tensor, height: torch.Tensor, listed: torch.Tensor, present: torch.Tensor
) -> torch.Tensor:
    size, count, conditions, peaks = mz.shape
    energies = len(ENERGIES)
    ok = (height > 0) & listed[:, :, None, None] & present[:, None, :, None]
    grouped = mz.float().masked_fill(~ok, torch.inf)
    grouped = grouped.view(size, count, conditions, energies, PREDICTED_EACH)
    flat = grouped.permute(0, 2, 3, 1, 4).reshape(-1, count * PREDICTED_EACH)
    flat = flat.contiguous()
    ordered = flat.sort(dim=1).values
    lows = torch.searchsorted(ordered, flat - MATCH_TOLERANCE)
    highs = torch.searchsorted(ordered, flat + MATCH_TOLERANCE, right=True)
    others = (listed.sum(dim=1) - 1).clamp(min=1).float()
    share = (highs - lows - 1).clamp(min=0).float()
    share = share.view(size, conditions, energies, count, PREDICTED_EACH)
    share = share / others.view(size, 1, 1, 1, 1)
    share = share.permute(0, 3, 1, 2, 4).reshape(size, count, conditions, peaks)
    return share.masked_fill(~ok, 0.0)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.keys = nn.Linear(WIDTH, 2 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)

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
        out = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=mask,
            dropout_p=DROPOUT if self.training else 0.0,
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


def small_mlp(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))


class Ranker(nn.Module):
    def __init__(
        self,
        exclude: tuple[str, ...] = (),
        prior_tower: bool = False,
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
    ):
        super().__init__()
        if reference_peaks and tuple(forward_sources) != (0,):
            raise ValueError("reference_peaks needs GLACIER peaks alone")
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
        self.exclude = tuple(exclude)
        self.discriminative_bits = discriminative_bits
        if spectral_additive and not spectral_margin:
            raise ValueError("spectral_additive needs spectral_margin")
        self.spectral_additive = spectral_additive
        self.analogues = analogues
        self.prior_tower = prior_tower
        self.peak_frequency = peak_frequency
        self.prior_scale = 1.0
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
        self.match_in = small_mlp(2 + peak_frequency)
        self.rank_embedding = nn.Embedding(RAW_PEAKS_EACH, WIDTH)
        self.slot_embedding = nn.Embedding(RAW_SPECTRA, WIDTH)
        self.adduct_embedding = nn.Embedding(len(GLACIER_ADDUCTS) + 1, WIDTH)
        self.instrument_embedding = nn.Embedding(len(INSTRUMENTS) + 1, WIDTH)
        self.energy_embedding = nn.Embedding(len(ENERGIES) + reference_peaks, WIDTH)
        self.condition_in = small_mlp(CONDITION_FEATURES)
        self.memory_norm = nn.LayerNorm(WIDTH)
        self.scalar_in = small_mlp(
            MATCH_FEATURES + 1 + len(SCALARS) + prior_tower + 2 * spectral_margin
        )
        self.prior_in = small_mlp(len(PRIORS) - prior_tower)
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
        if prior_tower:
            self.prior_head = nn.Linear(WIDTH, 1)
            nn.init.zeros_(self.prior_head.weight)
            nn.init.zeros_(self.prior_head.bias)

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
        condition = self.condition_in(batch[prefix + "condition"]).unsqueeze(1)
        condition = condition + self.kinds.weight[KIND_CONDITION]
        parts, allowed = [raw], [batch[prefix + "raw_slot"] >= 0]
        if "encoder" not in self.exclude:
            encoder = self.encoder_norm(
                self.encoder_in(batch[prefix + "peaks"].to(raw.dtype))
            )
            parts.append(encoder + self.kinds.weight[KIND_ENCODER])
            allowed.append(~batch[prefix + "peak_pad"] & ~batch["drops"][:, 2:3])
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
        slots = batch["slots"].long()
        classes = torch.where(
            slots[..., 0] >= 0, slots[..., 0] * len(INSTRUMENTS) + slots[..., 1], -1
        )
        matched = peak_matches(
            mz,
            classes,
            batch[prefix + "match_mz"],
            batch[prefix + "match_height"],
            batch[prefix + "match_class"],
        )
        raw_share = None
        if self.peak_frequency:
            explained = explained_tokens(
                mz,
                classes,
                batch[prefix + "raw_mz"],
                batch[prefix + "raw_height"],
                batch[prefix + "raw_class"],
            )
            listed = batch["listed"]
            share = list_frequency(mz, height, listed, slots[..., 0] >= 0)
            matched = torch.cat([matched, share.unsqueeze(-1)], dim=-1)
            explained = explained & listed.unsqueeze(-1)
            raw_share = explained.sum(dim=1).float() / listed.sum(
                dim=1, keepdim=True
            ).clamp(min=1)
        adduct = self.adduct_embedding(
            torch.where(slots[..., 0] >= 0, slots[..., 0], len(GLACIER_ADDUCTS))
        )
        instrument = self.instrument_embedding(
            torch.where(slots[..., 1] >= 0, slots[..., 1], len(INSTRUMENTS))
        )
        places = torch.arange(peaks, device=mz.device)
        within = places % PREDICTED_PEAKS
        energy = self.energy_embedding(within // PREDICTED_EACH)
        rank = self.rank_embedding(within % PREDICTED_EACH)
        if self.source_embedding is not None:
            rank = rank + self.source_embedding(
                self.forward_sources[places // PREDICTED_PEAKS]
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
            shift = (own - instrument[:, None, :, None]).unsqueeze(4) + (
                self.energy_embedding.weight[len(ENERGIES)] - energy
            ).view(len(ENERGIES), PREDICTED_EACH, WIDTH)
            measured = batch["measured"].to(shift.dtype)[..., None, None, None]
            tokens = tokens + (measured * shift).view_as(tokens)
        allowed = (height > 0) & (slots[..., 0] >= 0).view(size, 1, conditions, 1)
        allowed = allowed & ~batch["drops"][:, 0].view(size, 1, 1, 1)
        return (
            tokens.reshape(size, count, conditions * peaks, WIDTH),
            allowed.reshape(size, count, conditions * peaks),
            raw_share,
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

    def scalar_tokens(self, batch, probabilities, bits, prefix):
        with torch.autocast(bits.device.type, enabled=False):
            matched = match_features(probabilities, bits)
            base = bernoulli_scores(probabilities, bits)
        listed = batch["listed"]
        peak = base.masked_fill(~listed, -torch.inf).amax(dim=1, keepdim=True)
        centred = (base - peak).masked_fill(~listed, 0.0)
        scalars = torch.zeros_like(batch["scalars"]) if prefix else batch["scalars"]
        centred_feature = (centred / BERNOULLI_RANGE).clamp(min=-5).unsqueeze(-1)
        if "match" in self.exclude:
            matched = torch.zeros_like(matched)
            centred_feature = torch.zeros_like(centred_feature)
        parts = [matched, centred_feature, scalars]
        if self.prior_tower:
            parts.append(batch["priors"][..., -1:])
        scalar = self.scalar_in(torch.cat(parts, dim=-1))
        if "priors" not in self.exclude and not self.prior_tower:
            prior = self.prior_in(batch["priors"])
            off = batch["drops"][:, 3].view(-1, 1, 1)
            scalar = scalar + torch.where(off, self.unknown, prior)
        return scalar + self.kinds.weight[KIND_SCALAR], centred

    def with_noise(self, batch: dict, bit_noise: float) -> dict:
        truth = batch["truth"]
        rows = torch.arange(len(truth), device=truth.device)
        chosen = unpacked(batch["fingerprints"][rows, truth.clamp(min=0)])
        chosen = chosen * (truth >= 0).unsqueeze(1)
        found = noised(batch["probabilities"].float(), chosen, bit_noise)
        return batch | {"probabilities": found}

    def readouts(self, batch: dict, peak_drop: float = 0.0, rolled: bool = False):
        prefix = "rolled_" if rolled else ""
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
        raw_share = None
        if "predicted" not in self.exclude:
            predicted, predicted_allowed, raw_share = self.predicted_tokens(
                batch, prefix
            )
        memory, memory_allowed = self.query_memory(batch, prefix, peak_drop, raw_share)
        scalar, centred = self.scalar_tokens(batch, probabilities, bits, prefix)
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
        if "predicted" not in self.exclude:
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
        bit_inputs = (bit_base, table, ~batch["drops"][:, 1], *extra)
        stream, allowed = stream.flatten(0, 1), allowed.flatten(0, 1)
        last = len(self.blocks) - 1
        for place, block in enumerate(self.blocks):
            final = place == last
            mask = full.unsqueeze(1) if final else cross_mask
            stream = block(stream, allowed, memory, bit_inputs, mask, size, final)
        prior_term = None
        if self.prior_tower:
            on = ~batch["drops"][:, 3:4]
            tower = self.prior_head(self.prior_in(batch["priors"][..., :-1]))
            prior_term = tower.squeeze(-1).float() * on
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
        return readout, centred, prior_term, margin_term, leader

    def read(self, readout, centred, prior_term, margin_term, leader, listed):
        reader, world = self.reader(readout, listed, leader)
        scores = reader + self.base_scale * centred
        if prior_term is not None:
            scores = scores + self.prior_scale * prior_term
        if margin_term is not None:
            scores = scores + margin_term
        return (
            scores.masked_fill(~listed, -torch.inf),
            reader.masked_fill(~listed, -torch.inf),
            world,
        )

    def world_parts(
        self, batch: dict, peak_drop: float = 0.0, rolled: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return self.read(*self.readouts(batch, peak_drop, rolled), batch["listed"])

    def parts(
        self, batch: dict, peak_drop: float = 0.0, rolled: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.world_parts(batch, peak_drop, rolled)[:2]

    def forward(
        self, batch: dict, peak_drop: float = 0.0, rolled: bool = False
    ) -> torch.Tensor:
        return self.parts(batch, peak_drop, rolled)[0]
