import numpy as np
import torch
from torch.utils.data import Dataset

from enveda_casmi.crossencoder.store import (
    ABSENT_PRIORS,
    ANALOGUE_BANDS,
    ANALOGUE_HARD,
    ANALOGUES,
    ANALOGUES_FAMILY,
    BIT_WORLDS,
    CLASS_WEIGHTS,
    CONDITION_CLASSES,
    ENCODER_TOKENS,
    EXTRA_WORLD,
    FAMILIES,
    GLACIER,
    HARD_LIST,
    HARD_NEAREST,
    INSTRUMENTS,
    MATCHED_MINIMUM,
    MEASURED_SPECTRA,
    PACKED,
    PREDICTED_EACH,
    PREDICTED_PEAKS,
    PRIOR_SCALE,
    PRIORS_FAMILY,
    RAW_PEAKS,
    REFERENCE_SPECTRA,
    SCALARS,
    TOP_BITS,
    WIDE_MATCH_WIDTH,
    Cache,
    channel_enabled,
    condition_class,
)

EVALUATION_ROUND = 8
TOKEN_BUDGET = 200_000
SORT_MOLECULES = 1600
STREAM_FIXED = 2
FAMILY_COUNT = len(FAMILIES)
RANDOM_FAMILIES = ANALOGUES_FAMILY
NOVO_SCALARS = slice(4, 7)
LIBRARY_MATCH_DROP = 0.25
DERIVATIVES_DROP = 0.50
FINGERPRINT_RECIPROCAL = SCALARS.index("fingerprint_reciprocal")


def memory_tokens(
    exclude: tuple[str, ...], analogues: bool = False, own_reference: bool = False
) -> int:
    return (
        RAW_PEAKS
        + 1
        + (0 if "encoder" in exclude else ENCODER_TOKENS)
        + TOP_BITS * (1 if "flags" in exclude else 2)
        + (ANALOGUES * ANALOGUE_BANDS if analogues else 0)
        + (ANALOGUES if own_reference else 0)
    )


def stream_tokens(
    size: int,
    count: int,
    conditions: int,
    exclude: tuple[str, ...] = (),
    analogues: bool = False,
    own_reference: bool = False,
    forward_models: int = 1,
    predicted_peaks: int = PREDICTED_PEAKS,
) -> int:
    width = STREAM_FIXED + predicted_peaks * forward_models * conditions
    return size * (count * width + memory_tokens(exclude, analogues, own_reference))


def hard_rows(
    cache: Cache,
    world: int,
    span: slice,
    truth: int,
    generator: np.random.Generator,
    matched: bool,
) -> np.ndarray:
    lists = cache.lists[world]
    size = span.stop - span.start
    special = lists.special[span].copy()
    score = lists.bernoulli[span]
    chosen = special.copy()
    if matched:
        sids = lists.sids[span]
        qualified = (cache.documentation[sids] >= cache.documentation[sids[truth]]) & (
            np.arange(size) != truth
        )
        if qualified.sum() >= MATCHED_MINIMUM:
            near = np.flatnonzero(qualified)
            order = np.argsort(-score[near], kind="stable")
            kept = np.zeros(size, bool)
            kept[near[order][: HARD_LIST - 1]] = True
            kept[truth] = True
            return np.flatnonzero(kept)
    others = np.flatnonzero(~special)
    nearest = HARD_NEAREST
    if cache.analogues:
        reach = lists.analogue[span]
        close = others[np.argsort(-reach[others], kind="stable")[:ANALOGUE_HARD]]
        close = close[reach[close] > 0]
        chosen[close] = True
        nearest -= len(close)
        others = np.flatnonzero(~chosen)
    order = np.argsort(-score[others], kind="stable")
    chosen[others[order][:nearest]] = True
    rest = np.flatnonzero(~chosen)
    missing = max(HARD_LIST - int(chosen.sum()), 0)
    if missing and len(rest):
        chosen[generator.choice(rest, min(missing, len(rest)), replace=False)] = True
    return np.flatnonzero(chosen)


class ListBatches(Dataset):
    def __init__(
        self,
        cache: Cache,
        molecules: list[np.ndarray],
        worlds: list[np.ndarray],
        seed: int,
        training: bool,
        roll: bool,
        hard: bool,
        family_drop: float,
        prior_drop: float,
        matched_share: float,
        extra: bool = False,
        novo_blind: bool = False,
        masked: np.ndarray | None = None,
        forward_drop: float = 0.0,
        table: int | None = None,
    ):
        self.cache = cache
        self.table = table
        self.masked = masked
        self.forward_drop = forward_drop
        self.molecules = molecules
        self.worlds = worlds
        self.seed = seed
        self.training = training
        self.roll = roll
        self.hard = hard
        self.family_drop = family_drop
        self.prior_drop = prior_drop
        self.matched_share = matched_share
        self.extra = extra
        self.novo_blind = novo_blind

    def __len__(self) -> int:
        return len(self.molecules)

    def query(self, molecules: np.ndarray, worlds: np.ndarray, prefix: str) -> dict:
        cache = self.cache
        found = np.stack(
            [
                cache.probabilities[item, BIT_WORLDS[world]]
                for item, world in zip(molecules, worlds, strict=True)
            ]
        )
        encoder = {}
        if "encoder" not in cache.exclude:
            encoder = {
                prefix + "peaks": torch.from_numpy(np.asarray(cache.peaks[molecules])),
                prefix + "peak_pad": torch.from_numpy(
                    np.arange(cache.peaks.shape[1]) >= cache.counts[molecules, None]
                ),
            }
        analogues = {}
        if cache.analogues or cache.own_reference:
            places = [
                (item, BIT_WORLDS[world])
                for item, world in zip(molecules, worlds, strict=True)
            ]
            analogues = {
                prefix + "analogue_bits": torch.from_numpy(
                    np.stack([cache.analogue_bits[item, kind] for item, kind in places])
                ),
                prefix + "analogue_numbers": torch.from_numpy(
                    np.stack(
                        [cache.analogue_numbers[item, kind] for item, kind in places]
                    )
                ),
            }
        return (
            encoder
            | analogues
            | {
                prefix + "probabilities": torch.from_numpy(found),
                prefix + "raw_mz": torch.from_numpy(
                    np.asarray(cache.raw_mz[molecules])
                ),
                prefix + "raw_height": torch.from_numpy(
                    np.asarray(cache.raw_height[molecules])
                ),
                prefix + "raw_rank": torch.from_numpy(
                    np.asarray(cache.raw_rank[molecules])
                ),
                prefix + "raw_slot": torch.from_numpy(
                    np.asarray(cache.raw_slot[molecules])
                ),
                prefix + "raw_class": torch.from_numpy(
                    np.asarray(cache.raw_class[molecules]).astype(np.int64)
                ),
                prefix + "match_mz": torch.from_numpy(
                    np.asarray(cache.match_mz[molecules])
                ),
                prefix + "match_height": torch.from_numpy(
                    np.asarray(cache.match_height[molecules])
                ),
                prefix + "match_class": torch.from_numpy(
                    np.asarray(cache.match_class[molecules]).astype(np.int64)
                ),
                prefix + "condition": torch.from_numpy(cache.vectors[molecules]),
            }
            | (
                {}
                if cache.match_band_mz is None
                else {
                    prefix + "band_mz": torch.from_numpy(
                        np.asarray(cache.match_band_mz[molecules])
                    ),
                    prefix + "band_height": torch.from_numpy(
                        np.asarray(cache.match_band_height[molecules])
                    ),
                }
            )
        )

    def predicted(
        self,
        molecules: np.ndarray,
        sids: np.ndarray,
        listed: np.ndarray,
        bank: np.ndarray,
        truth: np.ndarray,
        worlds: np.ndarray,
    ) -> dict:
        cache = self.cache
        slots = cache.slots[molecules].astype(np.int64)
        valid = (slots[..., 0] >= 0).sum(axis=1)
        conditions = max(int(valid.max(initial=1)), 1)
        slots = slots[:, :conditions]
        size, count = sids.shape
        classes = np.where(
            slots[..., 0] >= 0,
            condition_class(slots[..., 0], slots[..., 1]),
            0,
        )
        mzs, heights = [], []
        if not cache.forward_models:
            shape = (size, count, conditions, cache.predicted_peaks)
            mzs.append(np.zeros(shape, cache.reference_mz.dtype))
            heights.append(np.zeros(shape, cache.reference_height.dtype))
        for pair_rows, predicted_mz, predicted_height in (
            cache.forward if cache.forward_models else []
        ):
            block = np.asarray(pair_rows[sids.clip(0).ravel()]).reshape(
                size, count, CONDITION_CLASSES
            )
            rows = np.take_along_axis(
                block,
                np.broadcast_to(classes[:, None, :], (size, count, conditions)),
                axis=2,
            )
            rows = np.where(listed[..., None] & (slots[:, None, :, 0] >= 0), rows, -1)
            present = rows >= 0
            mz = np.zeros(
                (size, count, conditions, cache.predicted_peaks), dtype=np.float32
            )
            height = np.zeros_like(mz)
            if present.any():
                unique, inverse = np.unique(rows[present], return_inverse=True)
                mz[present] = np.asarray(predicted_mz[unique])[inverse]
                height[present] = np.asarray(predicted_height[unique])[inverse]
            mzs.append(mz)
            heights.append(height)
        found = {
            "predicted_mz": np.concatenate(mzs, axis=3),
            "predicted_height": np.concatenate(heights, axis=3),
            "slots": slots,
        }
        if not cache.reference_peaks:
            return found
        labelled = cache.labelled[sids.clip(0)]
        usable = listed & bank & (labelled >= 0)
        block = np.asarray(
            cache.reference_rows[np.where(usable, labelled, 0).ravel()]
        ).reshape(size, count, CONDITION_CLASSES)
        references = np.take_along_axis(
            block,
            np.broadcast_to(classes[:, None, :], (size, count, conditions)),
            axis=2,
        )
        present = slots[:, None, :, 0] >= 0
        references = np.where(usable[..., None] & present, references, -1)
        own = np.take_along_axis(cache.own_rows[molecules], classes, axis=1)
        own = np.where(slots[..., 0] >= 0, own, -1)
        first = (worlds == 0) & (truth >= 0)
        references[first, truth[first]] = own[first]
        measured = references >= 0
        default = np.where(slots[..., 1] >= 0, slots[..., 1], len(INSTRUMENTS))
        instrument = np.repeat(
            np.broadcast_to(default[:, None, :, None], (size, count, conditions, 1)),
            REFERENCE_SPECTRA,
            axis=3,
        ).copy()
        if measured.any():
            start = glacier_offset(cache)
            mz = found["predicted_mz"][..., start : start + PREDICTED_PEAKS]
            height = found["predicted_height"][..., start : start + PREDICTED_PEAKS]
            unique, inverse = np.unique(references[measured], return_inverse=True)
            mz[measured] = np.asarray(cache.reference_mz[unique])[inverse]
            height[measured] = np.asarray(cache.reference_height[unique])[inverse]
            instrument[measured] = np.asarray(cache.reference_instrument[unique])[
                inverse
            ]
            kept = MEASURED_SPECTRA * PREDICTED_EACH
            mz[measured, kept:] = 0.0
            height[measured, kept:] = 0.0
        return found | {"measured": measured, "measured_instrument": instrument}

    def __getitem__(self, index: int) -> dict:
        cache = self.cache
        cache.open()
        generator = np.random.default_rng((self.seed, index))
        molecules, worlds = self.molecules[index], self.worlds[index]
        size = len(molecules)
        chosen = []
        for item, world in zip(molecules, worlds, strict=True):
            lists = cache.lists[world]
            span = lists.span(item)
            rows = np.arange(span.stop - span.start)
            if self.training and self.hard:
                hits = np.flatnonzero(lists.truth[span])
                matched = world == 1 and generator.random() < self.matched_share
                rows = hard_rows(
                    cache,
                    world,
                    span,
                    int(hits[0]),
                    generator,
                    matched,
                )
            chosen.append(rows)
        width = max(len(rows) for rows in chosen)
        count = -(-width // EVALUATION_ROUND) * EVALUATION_ROUND
        sids = np.full((size, count), -1, np.int64)
        truth = np.full(size, -1, np.int64)
        novo = np.zeros((size, count), bool)
        bank = np.zeros((size, count), bool)
        scalars = np.zeros(
            (size, count, cache.lists[worlds[0]].scalars.shape[1]), np.float32
        )
        priors = np.zeros((size, count, cache.prior_width), np.float32)
        use_library_match = channel_enabled(
            cache.library_match, "library_match", cache.exclude
        )
        use_analogue_match = channel_enabled(
            cache.analogue_match, "analogue_match", cache.exclude
        )
        use_derivatives = channel_enabled(
            cache.derivatives, "derivatives", cache.exclude
        )
        library_match = (
            np.zeros((size, count, cache.library_match_width), np.float32)
            if use_library_match
            else None
        )
        analogue_match = (
            np.zeros((size, count, cache.analogue_match_width), np.float32)
            if use_analogue_match
            else None
        )
        derivatives = (
            np.zeros((size, count, cache.derivatives_width), np.float32)
            if use_derivatives
            else None
        )
        wide_match = (
            np.zeros((size, count, WIDE_MATCH_WIDTH), np.float16)
            if cache.wide_match
            else None
        )
        keep_priors = "priors" not in cache.exclude
        for row, (item, world, rows) in enumerate(
            zip(molecules, worlds, chosen, strict=True)
        ):
            lists = cache.lists[world]
            places = lists.starts[item] + rows
            length = len(rows)
            sids[row, :length] = lists.sids[places]
            novo[row, :length] = lists.novo[places]
            bank[row, :length] = lists.bank[places]
            scalars[row, :length] = lists.scalars[places]
            if library_match is not None:
                library_match[row, :length] = lists.library_match[places]
            if analogue_match is not None:
                analogue_match[row, :length] = lists.analogue_match[places]
            if derivatives is not None:
                derivatives[row, :length] = lists.derivatives[places]
            if wide_match is not None:
                wide_match[row, :length] = lists.wide_match[places]
            if keep_priors:
                block = np.concatenate(
                    [cache.priors[lists.sids[places]], lists.bank[places, None]],
                    axis=1,
                )
                block[lists.masked[places]] = ABSENT_PRIORS
                block = block / PRIOR_SCALE
                if cache.extra is not None:
                    extra = cache.extra.rows(
                        item,
                        lists.sids[places],
                        lists.masked[places],
                        lists.bank[places],
                    )
                    block = np.concatenate([block, extra], axis=1)
                priors[row, :length] = block
            hits = np.flatnonzero(lists.truth[places])
            if len(hits):
                truth[row] = hits[0]
        if "novo" in cache.exclude or self.novo_blind:
            scalars[..., NOVO_SCALARS] = 0.0
        if "match" in cache.exclude:
            scalars[..., FINGERPRINT_RECIPROCAL] = 0.0
        listed = sids >= 0
        graph = graph_known = None
        if cache.graph_rows is not None:
            graph_rows = np.where(listed, cache.graph_rows[np.maximum(sids, 0)], -1)
            graph_known = graph_rows >= 0
            graph = np.zeros((size, count, cache.graph_width), np.float16)
            graph[graph_known] = cache.graph_table[graph_rows[graph_known]]
        flat = sids[listed]
        fingerprints = np.zeros((size, count, PACKED), np.uint8)
        fingerprints[listed] = cache.fingerprints[flat]
        drops = np.zeros((size, FAMILY_COUNT), bool)
        if self.training:
            drops[:, :RANDOM_FAMILIES] = (
                generator.random((size, RANDOM_FAMILIES)) < self.family_drop
            )
            drops[:, PRIORS_FAMILY] |= generator.random(size) < self.prior_drop
            if cache.analogues or cache.own_reference or use_analogue_match:
                drops[:, ANALOGUES_FAMILY] = generator.random(size) < self.family_drop
            if library_match is not None:
                library_match[generator.random(size) < LIBRARY_MATCH_DROP] = 0.0
            if derivatives is not None:
                derivatives[generator.random(size) < DERIVATIVES_DROP] = 0.0
        batch = {
            "fingerprints": torch.from_numpy(fingerprints),
            "listed": torch.from_numpy(listed),
            "truth": torch.from_numpy(truth),
            "scalars": torch.from_numpy(scalars),
            "drops": torch.from_numpy(drops),
            "molecules": torch.from_numpy(molecules.astype(np.int64)),
            "worlds": torch.from_numpy(worlds.astype(np.int64)),
        }
        if keep_priors:
            batch["priors"] = torch.from_numpy(priors)
        if graph is not None:
            batch["graph"] = torch.from_numpy(graph)
            batch["graph_known"] = torch.from_numpy(graph_known)
        if library_match is not None:
            batch["library_match"] = torch.from_numpy(library_match)
        if analogue_match is not None:
            batch["analogue_match"] = torch.from_numpy(analogue_match)
        if derivatives is not None:
            batch["derivatives"] = torch.from_numpy(derivatives)
        if self.extra:
            batch["drops"][:, PRIORS_FAMILY] = True
        hidden = None
        if (
            self.training
            and cache.predicted_family
            and (self.masked is not None or self.forward_drop > 0)
        ):
            hidden = (
                np.zeros(len(molecules), bool)
                if self.masked is None
                else self.masked[molecules].copy()
            )
            if self.forward_drop > 0:
                hidden |= generator.random(len(molecules)) < self.forward_drop
        if wide_match is not None:
            if hidden is not None:
                wide_match[hidden] = 0.0
            batch["wide_match"] = torch.from_numpy(wide_match)
        if cache.predicted_family:
            found = self.predicted(molecules, sids, listed, bank, truth, worlds)
            if hidden is not None:
                hide_forward(found, hidden, cache)
            batch |= {name: torch.from_numpy(value) for name, value in found.items()}
        batch |= self.query(molecules, worlds, "")
        if not self.training:
            if self.roll:
                batch |= self.query(cache.partners[molecules], worlds, "rolled_")
            batch["novo"] = torch.from_numpy(novo)
            formulas = np.where(listed, cache.formulas[sids.clip(0)], 0)
            batch["formulas"] = torch.from_numpy(formulas.astype(np.int64))
        if self.table is not None:
            batch["table"] = self.table
        return batch


def glacier_offset(cache: Cache) -> int:
    return (
        cache.forward_models.index(GLACIER) * PREDICTED_PEAKS
        if cache.forward_models
        else 0
    )


def hide_forward(found: dict, rows: np.ndarray, cache: Cache) -> None:
    kept = np.zeros(found["predicted_mz"].shape, bool)
    if cache.reference_peaks:
        start = glacier_offset(cache)
        kept[..., start : start + PREDICTED_PEAKS] = found["measured"][..., None]
    hidden = rows[:, None, None, None] & ~kept
    found["predicted_mz"][hidden] = 0.0
    found["predicted_height"][hidden] = 0.0


def molecule_shapes(
    cache: Cache, molecules: np.ndarray, worlds: np.ndarray, hard: bool
) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.zeros(len(molecules), np.int64)
    for world in np.unique(worlds).tolist():
        chosen = worlds == world
        lists = cache.lists[world]
        found = lists.sizes()[molecules[chosen]]
        if hard:
            special = lists.special_counts[molecules[chosen]]
            found = np.minimum(found, np.maximum(HARD_LIST, special + HARD_NEAREST))
        lengths[chosen] = found
    counts = -(-lengths // EVALUATION_ROUND) * EVALUATION_ROUND
    conditions = np.maximum(cache.slots_valid[molecules], 1)
    return counts, conditions


def batch_shape(
    cache: Cache, molecules: np.ndarray, worlds: np.ndarray, hard: bool
) -> tuple[int, int, int]:
    counts, conditions = molecule_shapes(cache, molecules, worlds, hard)
    return len(molecules), int(counts.max()), int(conditions.max())


def token_batches(
    cache: Cache,
    molecules: np.ndarray,
    worlds: np.ndarray,
    budget: int,
    window: int,
    hard: bool,
) -> list[np.ndarray]:
    counts, conditions = molecule_shapes(cache, molecules, worlds, hard)
    key = conditions * 100_000 + counts
    count_list, condition_list = counts.tolist(), conditions.tolist()
    parts = []
    for start in range(0, len(molecules), window):
        ranked = start + np.argsort(key[start : start + window], kind="stable")
        current: list[int] = []
        count = condition = 0
        for place in ranked.tolist():
            wider = (
                max(count, count_list[place]),
                max(condition, condition_list[place]),
            )
            if (
                current
                and stream_tokens(
                    len(current) + 1,
                    *wider,
                    cache.exclude,
                    cache.analogues,
                    cache.own_reference,
                    cache.predicted_blocks,
                    cache.predicted_peaks,
                )
                > budget
            ):
                parts.append(np.array(current))
                current = []
                wider = (count_list[place], condition_list[place])
            current.append(place)
            count, condition = wider
        if current:
            parts.append(np.array(current))
    return parts


def class_pools(
    cache: Cache,
    read_fold: int,
    dropped_libraries: tuple[str, ...],
    excluded_keys: set[str] | None = None,
    drop_seen_w0: bool = False,
    drop_class1_libraries: bool = False,
) -> list[np.ndarray]:
    molecules = cache.outside(read_fold)
    if excluded_keys:
        keys = cache.molecules["metric_key"].str.slice(0, 14).to_list()
        keep = np.array([keys[int(i)] not in excluded_keys for i in molecules], bool)
        molecules = molecules[keep]
    pools = [cache.trainable(world, molecules) for world in range(len(CLASS_WEIGHTS))]
    if drop_seen_w0:
        seen = cache.molecules["massspecgym_train"].to_numpy()
        pools[0] = pools[0][~seen[pools[0]]]
    if dropped_libraries:
        kept = ~cache.molecules["library"].is_in(list(dropped_libraries)).to_numpy()
        pools = [
            pool if world == 0 and not drop_class1_libraries else pool[kept[pool]]
            for world, pool in enumerate(pools)
        ]
    return pools


def epoch_draw(
    generator: np.random.Generator,
    pools: list[np.ndarray],
    counts: np.ndarray,
    probs: list[np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    parts = []
    for index, (pool, count) in enumerate(zip(pools, counts, strict=True)):
        if not count or not len(pool):
            continue
        p = None if probs is None else probs[index]
        replace = True if p is not None else count > len(pool)
        parts.append(generator.choice(pool, size=count, replace=replace, p=p))
    order = np.concatenate(parts)
    kinds = np.repeat(
        np.arange(len(pools)),
        [count if len(pool) else 0 for pool, count in zip(pools, counts, strict=True)],
    )
    shuffle = generator.permutation(len(order))
    return order[shuffle], kinds[shuffle]


def pool_weights(
    cache: Cache,
    pools: list[np.ndarray],
    e180_weight: float = 1.0,
    np_weight: float = 1.0,
    structure_balance: bool = False,
) -> list[np.ndarray] | None:
    if e180_weight == 1.0 and np_weight == 1.0 and not structure_balance:
        return None
    is_e180 = (cache.molecules["library"] == "enveda-180").to_numpy()
    is_np = cache.molecules["coconut"].to_numpy()
    keys = cache.molecules["metric_key"].str.slice(0, 14).to_numpy()
    result = []
    for world, pool in enumerate(pools):
        if world == 0 and not structure_balance:
            result.append(None)
            continue
        w = np.ones(len(pool))
        if structure_balance and len(pool):
            _, inverse, counts = np.unique(
                keys[pool], return_inverse=True, return_counts=True
            )
            w = 1.0 / counts[inverse]
        if world > 0:
            w = w * np.where(
                is_np[pool], np_weight, np.where(is_e180[pool], e180_weight, 1.0)
            )
        result.append(w)
    return result


def pool_probs(
    cache: Cache,
    pools: list[np.ndarray],
    e180_weight: float,
    np_weight: float = 1.0,
    structure_balance: bool = False,
) -> list[np.ndarray | None] | None:
    weights = pool_weights(cache, pools, e180_weight, np_weight, structure_balance)
    if weights is None:
        return None
    return [None if w is None or not len(w) else w / w.sum() for w in weights]


def training_plan(
    cache: Cache,
    budget: int,
    epochs: int,
    seed: int,
    hard: bool,
    read_fold: int,
    dropped_libraries: tuple[str, ...] = (),
    weights: tuple[float, ...] = CLASS_WEIGHTS,
    e180_weight: float = 1.0,
    np_weight: float = 1.0,
    excluded_keys: set[str] | None = None,
    drop_seen_w0: bool = False,
    structure_balance: bool = False,
    drop_class1_libraries: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    pools = class_pools(
        cache,
        read_fold,
        dropped_libraries,
        excluded_keys,
        drop_seen_w0,
        drop_class1_libraries,
    )
    probs = pool_probs(cache, pools, e180_weight, np_weight, structure_balance)
    total = len(np.unique(np.concatenate(pools)))
    generator = np.random.default_rng(seed)
    chosen, worlds, shares = [], [], []
    for _ in range(epochs):
        draws = generator.choice(len(pools), size=total, p=weights)
        counts = np.bincount(draws, minlength=len(pools))
        order, kinds = epoch_draw(generator, pools, counts, probs)
        shares.append(np.bincount(kinds, minlength=len(pools)) / len(kinds))
        parts = token_batches(cache, order, kinds, budget, SORT_MOLECULES, hard)
        for place in generator.permutation(len(parts)):
            chosen.append(order[parts[place]])
            worlds.append(kinds[parts[place]])
    return chosen, worlds, np.array(shares)


def combined_plan(
    caches: list[Cache],
    budget: int,
    epochs: int,
    seed: int,
    hard: bool,
    read_fold: int,
    dropped_libraries: tuple[str, ...] = (),
    weights: tuple[float, ...] = CLASS_WEIGHTS,
    e180_weight: float = 1.0,
    np_weight: float = 1.0,
    excluded_keys: set[str] | None = None,
    drop_seen_w0: bool = False,
    structure_balance: bool = False,
    drop_class1_libraries: bool = False,
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]], np.ndarray, np.ndarray]:
    pools = [
        class_pools(
            cached,
            read_fold,
            dropped_libraries,
            excluded_keys,
            drop_seen_w0,
            drop_class1_libraries,
        )
        for cached in caches
    ]
    total = sum(
        len(np.unique(np.concatenate([np.zeros(0, np.int64), *part_pools])))
        for part_pools in pools
    )
    offsets = np.cumsum([0] + [cached.size for cached in caches])
    merged_pools = [
        np.concatenate(
            [part_pools[world] + offsets[part] for part, part_pools in enumerate(pools)]
        )
        for world in range(len(pools[0]))
    ]
    parts = [
        pool_weights(cached, part_pools, e180_weight, np_weight, structure_balance)
        for cached, part_pools in zip(caches, pools, strict=True)
    ]
    probs: list[np.ndarray | None] | None = None
    if parts[0] is not None:
        probs = []
        for world in range(len(merged_pools)):
            if parts[0][world] is None:
                probs.append(None)
                continue
            w = np.concatenate([part[world] for part in parts])
            probs.append(w / w.sum() if len(w) else None)
    generator = np.random.default_rng(seed)
    chosen = [[] for _ in caches]
    worlds = [[] for _ in caches]
    steps, shares = [], []
    for _ in range(epochs):
        draws = generator.choice(len(merged_pools), size=total, p=weights)
        counts = np.bincount(draws, minlength=len(merged_pools))
        order, kinds = epoch_draw(generator, merged_pools, counts, probs)
        shares.append(np.bincount(kinds, minlength=len(merged_pools)) / len(kinds))
        owner = np.searchsorted(offsets, order, side="right") - 1
        epoch = []
        for part, cached in enumerate(caches):
            inside = owner == part
            members, labels = order[inside] - offsets[part], kinds[inside]
            if not len(members):
                continue
            for batch in token_batches(
                cached, members, labels, budget, SORT_MOLECULES, hard
            ):
                epoch.append((part, len(chosen[part])))
                chosen[part].append(members[batch])
                worlds[part].append(labels[batch])
        steps.append(np.array(epoch)[generator.permutation(len(epoch))])
    return chosen, worlds, np.concatenate(steps), np.array(shares)


def mixed_plan(
    cache: Cache,
    extra: Cache,
    budget: int,
    epochs: int,
    seed: int,
    hard: bool,
    share: float,
    read_fold: int,
    dropped_libraries: tuple[str, ...] = (),
    weights: tuple[float, ...] = CLASS_WEIGHTS,
    e180_weight: float = 1.0,
    np_weight: float = 1.0,
    excluded_keys: set[str] | None = None,
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]], np.ndarray, np.ndarray]:
    pools = class_pools(cache, read_fold, dropped_libraries, excluded_keys)
    probs = pool_probs(cache, pools, e180_weight, np_weight)
    extras = extra.trainable(EXTRA_WORLD, extra.outside(read_fold))
    if excluded_keys:
        keys = extra.molecules["metric_key"].str.slice(0, 14).to_list()
        extras = extras[
            np.array([keys[int(i)] not in excluded_keys for i in extras], bool)
        ]
    total = len(np.unique(np.concatenate(pools)))
    generator = np.random.default_rng(seed)
    drawn = np.random.default_rng((seed, 1))
    chosen = [[], []]
    worlds = [[], []]
    steps, shares = [], []
    for _ in range(epochs):
        draws = generator.choice(len(pools), size=total, p=weights)
        counts = np.bincount(draws, minlength=len(pools))
        replaced = round(share * counts[EXTRA_WORLD])
        shares.append(counts / total)
        main = counts.copy()
        main[EXTRA_WORLD] -= replaced
        order, kinds = epoch_draw(generator, pools, main, probs)
        extra_order = drawn.choice(
            extras, size=replaced, replace=replaced > len(extras)
        )
        extra_kinds = np.full(replaced, EXTRA_WORLD)
        epoch = []
        for part, (cached, members, labels) in enumerate(
            [(cache, order, kinds), (extra, extra_order, extra_kinds)]
        ):
            for batch in token_batches(
                cached, members, labels, budget, SORT_MOLECULES, hard
            ):
                epoch.append((part, len(chosen[part])))
                chosen[part].append(members[batch])
                worlds[part].append(labels[batch])
        steps.append(np.array(epoch)[generator.permutation(len(epoch))])
    return chosen, worlds, np.concatenate(steps), np.array(shares)


def evaluation_plan(
    cache: Cache, molecules: np.ndarray, world: int, budget: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    kinds = np.full(len(molecules), world)
    parts = token_batches(
        cache, molecules, kinds, budget, max(len(molecules), 1), False
    )
    return [molecules[part] for part in parts], [kinds[part] for part in parts]
