import numpy as np
import torch
from torch.utils.data import Dataset

from enveda_casmi.crossencoder.store import (
    ABSENT_PRIORS,
    ANALOGUE_BANDS,
    ANALOGUE_HARD,
    ANALOGUES,
    BIT_WORLDS,
    CLASS_WEIGHTS,
    CONDITION_CLASSES,
    ENCODER_TOKENS,
    EXTRA_SPLIT,
    EXTRA_WORLD,
    HARD_LIST,
    HARD_NEAREST,
    INSTRUMENTS,
    MATCHED_MINIMUM,
    MEASURED_SPECTRA,
    PACKED,
    PREDICTED_EACH,
    PREDICTED_PEAKS,
    PRIOR_SCALE,
    RAW_PEAKS,
    REFERENCE_SPECTRA,
    SCALARS,
    TOP_BITS,
    Cache,
)

EVALUATION_ROUND = 8
TOKEN_BUDGET = 200_000
SORT_MOLECULES = 1600
STREAM_FIXED = 2
FAMILY_COUNT = 5
RANDOM_FAMILIES = 4
ANALOGUES_FAMILY = RANDOM_FAMILIES
NOVO_SCALARS = slice(4, 7)
PRIORS_FAMILY = 3
TIE_BREAK = 1e-6
FINGERPRINT_RECIPROCAL = SCALARS.index("fingerprint_reciprocal")
ISOMER_TANIMOTO = 0.8
POPCOUNT = np.array([value.bit_count() for value in range(256)], np.int32)


def isomers_of_truth(
    fingerprints: np.ndarray,
    formulas: np.ndarray,
    listed: np.ndarray,
    truth: np.ndarray,
) -> np.ndarray:
    rows = np.arange(len(truth))
    label = fingerprints[rows, truth.clip(0)]
    shared = POPCOUNT[fingerprints & label[:, None]].sum(axis=2)
    total = POPCOUNT[fingerprints].sum(axis=2) + POPCOUNT[label].sum(axis=1)[:, None]
    similar = shared >= ISOMER_TANIMOTO * (total - shared)
    same = formulas == formulas[rows, truth.clip(0)][:, None]
    own = np.arange(fingerprints.shape[1]) == truth[:, None]
    return listed & same & similar & ~own & (truth >= 0)[:, None]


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
) -> int:
    width = STREAM_FIXED + (
        0 if "predicted" in exclude else PREDICTED_PEAKS * forward_models * conditions
    )
    return size * (count * width + memory_tokens(exclude, analogues, own_reference))


def hard_rows(
    cache: Cache,
    world: int,
    span: slice,
    truth: int,
    generator: np.random.Generator,
    matched: bool,
    unmasked: bool = False,
) -> np.ndarray:
    lists = cache.lists[world]
    size = span.stop - span.start
    special = lists.special[span].copy()
    score = lists.bernoulli[span]
    chosen = special.copy()
    blocked = np.zeros(size, bool)
    if unmasked:
        sids = lists.sids[span]
        blocked = isomers_of_truth(
            cache.fingerprints[sids][None],
            cache.formulas[sids][None],
            np.ones((1, size), bool),
            np.array([truth]),
        )[0]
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
    others = np.flatnonzero(~special & ~blocked)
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
    rest = np.flatnonzero(~chosen & ~blocked)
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
    ):
        self.cache = cache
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
            slots[..., 0] * len(INSTRUMENTS) + slots[..., 1],
            0,
        )
        mzs, heights = [], []
        for pair_rows, predicted_mz, predicted_height in cache.forward:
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
            unique, inverse = np.unique(rows.clip(0).ravel(), return_inverse=True)
            mz = np.asarray(predicted_mz[unique])[inverse]
            height = np.asarray(predicted_height[unique])[inverse]
            mz = mz.reshape(size, count, conditions, PREDICTED_PEAKS)
            height = height.reshape(size, count, conditions, PREDICTED_PEAKS)
            mz[~present] = 0.0
            height[~present] = 0.0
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
        block = np.asarray(cache.reference_rows[labelled.clip(0).ravel()]).reshape(
            size, count, CONDITION_CLASSES
        )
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
                    self.extra,
                )
            chosen.append(rows)
        width = max(len(rows) for rows in chosen)
        count = -(-width // EVALUATION_ROUND) * EVALUATION_ROUND
        sids = np.full((size, count), -1, np.int64)
        truth = np.full(size, -1, np.int64)
        novo = np.zeros((size, count), bool)
        bank = np.zeros((size, count), bool)
        scalars = np.zeros((size, count, cache.lists[0].scalars.shape[1]), np.float32)
        priors = np.zeros((size, count, len(ABSENT_PRIORS)), np.float32)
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
            if keep_priors:
                block = np.concatenate(
                    [cache.priors[lists.sids[places]], lists.bank[places, None]],
                    axis=1,
                )
                block[lists.masked[places]] = ABSENT_PRIORS
                priors[row, :length] = block / PRIOR_SCALE
            hits = np.flatnonzero(lists.truth[places])
            if len(hits):
                truth[row] = hits[0]
        if "novo" in cache.exclude:
            scalars[..., NOVO_SCALARS] = 0.0
        if "match" in cache.exclude:
            scalars[..., FINGERPRINT_RECIPROCAL] = 0.0
        listed = sids >= 0
        flat = sids[listed]
        fingerprints = np.zeros((size, count, PACKED), np.uint8)
        fingerprints[listed] = cache.fingerprints[flat]
        drops = np.zeros((size, FAMILY_COUNT), bool)
        if self.training:
            drops[:, :RANDOM_FAMILIES] = (
                generator.random((size, RANDOM_FAMILIES)) < self.family_drop
            )
            drops[:, PRIORS_FAMILY] |= generator.random(size) < self.prior_drop
            if cache.analogues or cache.own_reference:
                drops[:, ANALOGUES_FAMILY] = generator.random(size) < self.family_drop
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
        if self.extra:
            batch["drops"][:, PRIORS_FAMILY] = True
            formulas = np.where(listed, cache.formulas[sids.clip(0)], -1)
            batch["masked"] = torch.from_numpy(
                isomers_of_truth(fingerprints, formulas, listed, truth)
            )
        if "predicted" not in cache.exclude:
            batch |= {
                name: torch.from_numpy(value)
                for name, value in self.predicted(
                    molecules, sids, listed, bank, truth, worlds
                ).items()
            }
        batch |= self.query(molecules, worlds, "")
        if not self.training:
            if self.roll:
                batch |= self.query(cache.partners[molecules], worlds, "rolled_")
            batch["novo"] = torch.from_numpy(novo)
            formulas = np.where(listed, cache.formulas[sids.clip(0)], 0)
            batch["formulas"] = torch.from_numpy(formulas.astype(np.int64))
        return batch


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
                    len(cache.forward_models),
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


def class_pools(cache: Cache, dropped_libraries: tuple[str, ...]) -> list[np.ndarray]:
    molecules = cache.split("train")
    pools = [cache.trainable(world, molecules) for world in range(len(CLASS_WEIGHTS))]
    if dropped_libraries:
        kept = ~cache.molecules["library"].is_in(list(dropped_libraries)).to_numpy()
        pools = [
            pool if world == 0 else pool[kept[pool]] for world, pool in enumerate(pools)
        ]
    return pools


def epoch_draw(
    generator: np.random.Generator,
    pools: list[np.ndarray],
    total: int,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.concatenate(
        [
            generator.choice(pool, size=count, replace=count > len(pool))
            for pool, count in zip(pools, counts, strict=True)
            if count and len(pool)
        ]
    )
    kinds = np.repeat(
        np.arange(len(pools)),
        [count if len(pool) else 0 for pool, count in zip(pools, counts, strict=True)],
    )
    shuffle = generator.permutation(len(order))
    return order[shuffle], kinds[shuffle]


def training_plan(
    cache: Cache,
    budget: int,
    epochs: int,
    seed: int,
    hard: bool,
    dropped_libraries: tuple[str, ...] = (),
    weights: tuple[float, ...] = CLASS_WEIGHTS,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    pools = class_pools(cache, dropped_libraries)
    total = len(np.unique(np.concatenate(pools)))
    generator = np.random.default_rng(seed)
    chosen, worlds, shares = [], [], []
    for _ in range(epochs):
        draws = generator.choice(len(pools), size=total, p=weights)
        counts = np.bincount(draws, minlength=len(pools))
        order, kinds = epoch_draw(generator, pools, total, counts)
        shares.append(np.bincount(kinds, minlength=len(pools)) / len(kinds))
        parts = token_batches(cache, order, kinds, budget, SORT_MOLECULES, hard)
        for place in generator.permutation(len(parts)):
            chosen.append(order[parts[place]])
            worlds.append(kinds[parts[place]])
    return chosen, worlds, np.array(shares)


def mixed_plan(
    cache: Cache,
    extra: Cache,
    budget: int,
    epochs: int,
    seed: int,
    hard: bool,
    share: float,
    dropped_libraries: tuple[str, ...] = (),
    weights: tuple[float, ...] = CLASS_WEIGHTS,
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]], np.ndarray, np.ndarray]:
    pools = class_pools(cache, dropped_libraries)
    extras = extra.trainable(EXTRA_WORLD, extra.split(EXTRA_SPLIT))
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
        order, kinds = epoch_draw(generator, pools, total, main)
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
