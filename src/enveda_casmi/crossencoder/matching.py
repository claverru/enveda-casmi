import math

import torch

from enveda_casmi.crossencoder.store import (
    ENERGIES,
    MATCH_PEAKS,
    MATCH_TOLERANCE,
    MEASURED_SPECTRA,
    PREDICTED_EACH,
    PREDICTED_FAMILY,
    PREDICTED_PEAKS,
)

MATCH_FEATURES = 4
MZ_BANDS = 32
FIRST_PERIOD = 0.02
PERIOD_RATIO = 1.5
EPSILON = 1e-6
SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)
PERIODS = FIRST_PERIOD * PERIOD_RATIO ** torch.arange(MZ_BANDS, dtype=torch.float64)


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


def _matched_query_index(
    classes: torch.Tensor, match_class: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    same = (match_class.unsqueeze(1) == classes.unsqueeze(2)) & (
        classes.unsqueeze(2) >= 0
    )
    index = same.long().argmax(dim=2, keepdim=True).expand(-1, -1, MATCH_PEAKS)
    return index, same.any(dim=2, keepdim=True)


def _nearest_query_peaks(
    predicted: torch.Tensor,
    classes: torch.Tensor,
    match_mz: torch.Tensor,
    match_height: torch.Tensor,
    match_class: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    size, _, conditions, _ = predicted.shape
    index, present = _matched_query_index(classes, match_class)
    query = match_height.float().clamp(min=0).gather(1, index)
    usable = (query > 0) & present
    reference, order = torch.where(
        usable, match_mz.float().gather(1, index), torch.inf
    ).sort(dim=2, stable=True)
    query = torch.where(usable, query, 0.0).gather(2, order)
    values = predicted.float().permute(0, 2, 1, 3).reshape(size, conditions, -1)
    upper = torch.searchsorted(reference, values.contiguous())
    upper = upper.clamp(max=MATCH_PEAKS - 1)
    lower = (upper - 1).clamp(min=0)
    above = (reference.gather(2, upper) - values).abs()
    below = (reference.gather(2, lower) - values).abs()
    closer = below <= above
    nearest = torch.where(closer, below, above)
    place = torch.where(closer, lower, upper)
    return query, nearest, place


def peak_matches(
    predicted: torch.Tensor,
    classes: torch.Tensor,
    match_mz: torch.Tensor,
    match_height: torch.Tensor,
    match_class: torch.Tensor,
) -> torch.Tensor:
    size, count, conditions, peaks = predicted.shape
    query, nearest, place = _nearest_query_peaks(
        predicted, classes, match_mz, match_height, match_class
    )
    hit = (nearest <= MATCH_TOLERANCE).float()
    features = torch.stack([hit, hit * query.gather(2, place)], dim=-1)
    features = features.view(size, conditions, count, peaks, 2)
    return features.permute(0, 2, 1, 3, 4)


def entropy(values: torch.Tensor) -> torch.Tensor:
    return -(values * torch.log(values.clamp(min=1e-12))).sum(dim=-1)


def match_statistics(
    predicted: torch.Tensor,
    height: torch.Tensor,
    classes: torch.Tensor,
    match_mz: torch.Tensor,
    match_height: torch.Tensor,
    match_class: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    size, count, conditions, peaks = predicted.shape
    query, nearest_flat, place_flat = _nearest_query_peaks(
        predicted, classes, match_mz, match_height, match_class
    )
    weights = height.float().clamp(min=0).permute(0, 2, 1, 3)
    nearest = nearest_flat.view(size, conditions, count, peaks)
    place = place_flat.view(size, conditions, count, peaks)
    hit = (nearest <= MATCH_TOLERANCE) & (weights > 0)
    at_query = query.gather(2, place_flat).view(size, conditions, count, peaks)
    onto = torch.zeros(
        size, conditions, count, MATCH_PEAKS, device=predicted.device
    ).scatter_add_(3, place, weights * hit)
    whole = query.unsqueeze(2)
    predicted_total = weights.sum(dim=-1)
    query_total = whole.sum(dim=-1)
    cosine = (onto * whole).sqrt().sum(dim=-1) / (
        predicted_total * query_total
    ).sqrt().clamp(min=1e-12)
    explained = (whole * (onto > 0)).sum(dim=-1) / query_total.clamp(min=1e-12)
    share = onto / predicted_total.unsqueeze(-1).clamp(min=1e-12)
    rest = weights * ~hit / predicted_total.unsqueeze(-1).clamp(min=1e-12)
    normal = whole / query_total.unsqueeze(-1).clamp(min=1e-12)
    joint = entropy((share + normal) / 2) + entropy(rest / 2)
    spread = entropy(share) + entropy(rest) + entropy(normal)
    similarity = (1 - (2 * joint - spread) / math.log(4)).clamp(0, 1)
    valid = (predicted_total > 0) & (query_total > 0)
    stats = torch.stack([similarity, cosine.clamp(0, 1), explained], dim=-1)
    stats = torch.where(valid.unsqueeze(-1), stats, 0.0)
    peaks_extra = torch.stack(
        [
            (nearest / MATCH_TOLERANCE).clamp(max=5.0).nan_to_num(5.0),
            hit * (weights - at_query),
        ],
        dim=-1,
    )
    return stats, valid, peaks_extra.permute(0, 2, 1, 3, 4)


def reference_similarity(
    matched: torch.Tensor,
    height: torch.Tensor,
    classes: torch.Tensor,
    match_height: torch.Tensor,
    match_class: torch.Tensor,
    measured: torch.Tensor,
    start: int,
) -> torch.Tensor:
    places = slice(start, start + MEASURED_SPECTRA * PREDICTED_EACH)
    reference = height[..., places].float().clamp(min=0)
    found = matched[..., places, 1].float().clamp(min=0)
    index, present = _matched_query_index(classes, match_class)
    query = match_height.float().clamp(min=0).gather(1, index).sum(dim=-1)
    query = query * present.squeeze(-1)
    shared = (reference * found).sqrt().sum(dim=-1)
    norm = (reference.sum(dim=-1) * query.unsqueeze(1)).sqrt()
    cosine = (shared / norm.clamp(min=1e-12)).clamp(0, 1)
    cosine = torch.where(measured & (norm > 0), cosine, 0.0)
    counted = measured.sum(dim=-1)
    best = cosine.amax(dim=-1)
    mean = cosine.sum(dim=-1) / counted.clamp(min=1)
    return torch.stack([best, mean], dim=-1)


def explained_tokens(
    predicted: torch.Tensor,
    height: torch.Tensor,
    classes: torch.Tensor,
    raw_mz: torch.Tensor,
    raw_height: torch.Tensor,
    raw_class: torch.Tensor,
) -> torch.Tensor:
    usable = (raw_height > 0) & (raw_class >= 0)
    same = usable.unsqueeze(1) & (raw_class.unsqueeze(1) == classes.unsqueeze(2))
    reference = torch.where(same, raw_mz.unsqueeze(1), torch.inf)
    active = torch.where(height > 0, predicted, -torch.inf)
    distance = (active.unsqueeze(-1) - reference[:, None, :, None, :]).abs()
    return (distance <= MATCH_TOLERANCE).any(dim=3).any(dim=2)


def list_frequency(
    mz: torch.Tensor, height: torch.Tensor, listed: torch.Tensor, present: torch.Tensor
) -> torch.Tensor:
    size, count, conditions, peaks = mz.shape
    blocks = peaks // PREDICTED_EACH
    ok = (height > 0) & listed[:, :, None, None] & present[:, None, :, None]
    grouped = mz.float().masked_fill(~ok, torch.inf)
    grouped = grouped.view(size, count, conditions, blocks, PREDICTED_EACH)
    flat = grouped.permute(0, 2, 3, 1, 4).reshape(-1, count * PREDICTED_EACH)
    flat = flat.contiguous()
    ordered = flat.sort(dim=1).values
    lows = torch.searchsorted(ordered, flat - MATCH_TOLERANCE)
    highs = torch.searchsorted(ordered, flat + MATCH_TOLERANCE, right=True)
    others = (listed.sum(dim=1) - 1).clamp(min=1).float()
    share = (highs - lows - 1).clamp(min=0).float()
    share = share.view(size, conditions, blocks, count, PREDICTED_EACH)
    share = share / others.view(size, 1, 1, 1, 1)
    share = share.permute(0, 3, 1, 2, 4).reshape(size, count, conditions, peaks)
    return share.masked_fill(~ok, 0.0)


def predicted_match_features(
    batch: dict,
    prefix: str,
    slots: torch.Tensor,
    classes: torch.Tensor,
    places: torch.Tensor,
    within: torch.Tensor,
    glacier_start: int,
    forward_sources: torch.Tensor,
    energy_bands: bool,
    reference_peaks: bool,
    statistics: bool,
    reference_match: bool,
    peak_frequency: bool,
):
    mz, height = batch["predicted_mz"], batch["predicted_height"]
    size, count, conditions, peaks = mz.shape
    measured_places = slice(
        glacier_start, glacier_start + MEASURED_SPECTRA * PREDICTED_EACH
    )
    measured_glacier = None
    if reference_peaks:
        glacier = forward_sources[places // PREDICTED_PEAKS] == 0
        measured_glacier = batch["measured"][..., None] & glacier
    if energy_bands:
        energy_of = within // PREDICTED_EACH
        references = [
            (
                torch.nonzero(energy_of == band).squeeze(1),
                batch[prefix + "band_mz"][:, :, band],
                batch[prefix + "band_height"][:, :, band],
            )
            for band in range(len(ENERGIES))
        ]
    else:
        references = [
            (
                places,
                batch[prefix + "match_mz"],
                batch[prefix + "match_height"],
            )
        ]
    matched = mz.new_zeros(size, count, conditions, peaks, 2, dtype=torch.float32)
    for chosen, query_mz, query_height in references:
        matched[..., chosen, :] = peak_matches(
            mz[..., chosen],
            classes,
            query_mz,
            query_height,
            batch[prefix + "match_class"],
        )
    if energy_bands and reference_peaks:
        measured_matched = peak_matches(
            mz[..., measured_places],
            classes,
            batch[prefix + "match_mz"],
            batch[prefix + "match_height"],
            batch[prefix + "match_class"],
        )
        matched[..., measured_places, :] = torch.where(
            batch["measured"][..., None, None],
            measured_matched,
            matched[..., measured_places, :],
        )
    similarity = None
    summary = None
    if statistics:
        extra = mz.new_zeros(size, count, conditions, peaks, 2, dtype=torch.float32)
        band_height = (
            height.masked_fill(measured_glacier, 0.0)
            if energy_bands and measured_glacier is not None
            else height
        )
        stats_parts = []
        valid_parts = []
        with torch.autocast(mz.device.type, enabled=False):
            for chosen, query_mz, query_height in references:
                stats, valid, extra[..., chosen, :] = match_statistics(
                    mz[..., chosen],
                    band_height[..., chosen],
                    classes,
                    query_mz,
                    query_height,
                    batch[prefix + "match_class"],
                )
                stats_parts.append(stats)
                valid_parts.append(valid)
            if energy_bands and reference_peaks:
                measured_height = height[..., measured_places].masked_fill(
                    ~batch["measured"][..., None], 0.0
                )
                stats, valid, measured_extra = match_statistics(
                    mz[..., measured_places],
                    measured_height,
                    classes,
                    batch[prefix + "match_mz"],
                    batch[prefix + "match_height"],
                    batch[prefix + "match_class"],
                )
                extra[..., measured_places, :] = torch.where(
                    batch["measured"][..., None, None],
                    measured_extra,
                    extra[..., measured_places, :],
                )
                stats_parts.append(stats)
                valid_parts.append(valid)
            band_count = torch.stack(valid_parts, dim=0).sum(dim=0)
            cond_valid = band_count > 0
            cond_stats = torch.stack(stats_parts, dim=0).sum(dim=0) / band_count.clamp(
                min=1
            ).unsqueeze(-1)
            cond_stats = torch.where(cond_valid.unsqueeze(-1), cond_stats, 0.0)
            counted = cond_valid.sum(dim=1).clamp(min=1).unsqueeze(-1)
            summary = torch.cat(
                [cond_stats.sum(dim=1) / counted, cond_stats.amax(dim=1)], dim=-1
            )
        summary = summary * ~batch["drops"][:, PREDICTED_FAMILY].view(size, 1, 1)
        matched = torch.cat([matched, extra], dim=-1)
    if reference_match:
        with torch.autocast(mz.device.type, enabled=False):
            similarity = reference_similarity(
                matched,
                height,
                classes,
                batch[prefix + "match_height"],
                batch[prefix + "match_class"],
                batch["measured"],
                glacier_start,
            )
        similarity = similarity * ~batch["drops"][:, PREDICTED_FAMILY].view(size, 1, 1)
    raw_share = None
    if peak_frequency:
        explained = explained_tokens(
            mz,
            height,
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
        raw_share = (
            raw_share * ~batch["drops"][:, PREDICTED_FAMILY : PREDICTED_FAMILY + 1]
        )
    return matched, raw_share, similarity, summary, measured_glacier
