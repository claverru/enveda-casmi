from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

from enveda_casmi.crossencoder.store import (
    CONDITION_CLASSES,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MATCH_TOLERANCE,
    MEASURED_SPECTRA,
    OWN_ROWS,
    PAIR_ROWS,
    PREDICTED_EACH,
    PREDICTED_PEAKS,
    REFERENCE_DIR,
    REFERENCE_HEIGHT,
    REFERENCE_INSTRUMENT,
    REFERENCE_MZ,
    REFERENCE_SPECTRA,
)
from enveda_casmi.data.spectra import ADDUCTS, mass_corrections
from enveda_casmi.glacier.training import INSTRUMENT_IDS, instrument_class
from enveda_casmi.training.lightning import labelled_spectra

READ_CHUNK = 100_000
GLACIER_INDEX = {name: index for index, name in enumerate(GLACIER_ADDUCTS)}


def bank_spectra(config, owners: np.ndarray) -> pl.DataFrame:
    rows = mass_corrections(labelled_spectra(config)).select(
        "row", "structure", "count", "adduct_id", "timstof", "peak_shift"
    )
    rows = rows.filter(pl.Series((owners >= 0)[rows["row"].to_numpy()]))
    rows = rows.filter(pl.col("count") > 0)
    texts = pl.read_parquet(
        config.raw_dir / "train.parquet", columns=["instrument_type"]
    )
    names = texts["instrument_type"].gather(rows["row"]).to_list()
    mapping = {index: GLACIER_INDEX.get(name, -1) for index, name in enumerate(ADDUCTS)}
    return rows.select(
        pl.col("row").cast(pl.Int64),
        pl.col("structure").cast(pl.Int64),
        pl.col("count").cast(pl.Int64),
        "peak_shift",
        adduct=pl.col("adduct_id")
        .cast(pl.Int64)
        .replace_strict(mapping, default=-1, return_dtype=pl.Int64),
        spectrum_instrument=pl.Series(
            [
                INSTRUMENT_IDS[instrument_class(text, flag > 0)]
                for text, flag in zip(names, rows["timstof"].to_list(), strict=True)
            ],
            dtype=pl.Int64,
        ),
    ).filter(pl.col("adduct") >= 0)


def chosen_spectra(
    wanted: pl.DataFrame, bank: pl.DataFrame, lost: pl.DataFrame | None = None
) -> pl.DataFrame:
    joined = wanted.join(bank, on=["structure", "adduct"], how="inner")
    if lost is not None:
        joined = joined.join(lost, on=["molecule", "row"], how="anti")
    return (
        joined.with_columns(same=pl.col("spectrum_instrument") == pl.col("instrument"))
        .sort(["block", "same", "count", "row"], descending=[False, True, True, False])
        .group_by("block", maintain_order=True)
        .head(MEASURED_SPECTRA)
        .with_columns(place=pl.int_range(pl.len()).over("block"))
    )


def block_arrays(
    chosen: pl.DataFrame, blocks: int, instruments: np.ndarray, spectra_dir: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mz = np.zeros((blocks, PREDICTED_PEAKS), np.float32)
    height = np.zeros((blocks, PREDICTED_PEAKS), np.float16)
    instrument = np.repeat(instruments[:, None], REFERENCE_SPECTRA, axis=1).astype(
        np.int8
    )
    mzs = np.load(spectra_dir / "mzs.npy", mmap_mode="r")
    intensities = np.load(spectra_dir / "intensities.npy", mmap_mode="r")
    ordered = chosen.sort("row")
    rows = ordered["row"].to_numpy()
    block = ordered["block"].to_numpy()
    place = ordered["place"].to_numpy()
    own = ordered["spectrum_instrument"].to_numpy()
    shifts = ordered["peak_shift"].to_numpy().astype(np.float32)
    for start in tqdm(range(0, len(rows), READ_CHUNK), desc="reference spectra"):
        part = slice(start, start + READ_CHUNK)
        peaks = np.asarray(mzs[rows[part], :PREDICTED_EACH])
        tops = np.asarray(intensities[rows[part], :PREDICTED_EACH]).astype(np.float64)
        tops = tops / np.maximum(tops.max(axis=1, keepdims=True), 1e-12)
        peaks = np.where(tops > 0, peaks + shifts[part, None], 0.0)
        columns = place[part, None] * PREDICTED_EACH + np.arange(PREDICTED_EACH)
        mz[block[part, None], columns] = peaks
        height[block[part, None], columns] = tops
        instrument[block[part], place[part]] = own[part]
    return mz, height, instrument


def build_store(
    root: Path,
    config,
    owners: np.ndarray,
    wanted: np.ndarray,
    labelled: np.ndarray,
    structures: int,
    molecules: pl.DataFrame,
    slots: np.ndarray,
    banned: list[np.ndarray],
) -> None:
    bank = bank_spectra(config, owners)
    pairs = np.unique(
        labelled[wanted // CONDITION_CLASSES] * CONDITION_CLASSES
        + wanted % CONDITION_CLASSES
    )
    pairs = pairs[pairs >= 0]
    shared = pl.DataFrame(
        {
            "block": np.arange(len(pairs)),
            "structure": pairs // CONDITION_CLASSES,
            "adduct": pairs % CONDITION_CLASSES // len(INSTRUMENTS),
            "instrument": pairs % len(INSTRUMENTS),
        }
    )
    truths = molecules["structure"].to_numpy().astype(np.int64)
    own_molecule, own_class = [], []
    for place in range(slots.shape[1]):
        present = (slots[:, place, 0] >= 0) & (truths >= 0)
        found = np.flatnonzero(present)
        own_molecule.append(found)
        own_class.append(
            slots[found, place, 0].astype(np.int64) * len(INSTRUMENTS)
            + slots[found, place, 1]
        )
    own_molecule = np.concatenate(own_molecule)
    own_class = np.concatenate(own_class)
    start = len(pairs)
    own = pl.DataFrame(
        {
            "block": start + np.arange(len(own_molecule)),
            "molecule": own_molecule,
            "structure": truths[own_molecule],
            "adduct": own_class // len(INSTRUMENTS),
            "instrument": own_class % len(INSTRUMENTS),
        }
    )
    lost = pl.DataFrame(
        {
            "molecule": np.repeat(
                np.arange(len(banned)), [len(item) for item in banned]
            ).astype(np.int64),
            "row": np.concatenate(banned).astype(np.int64)
            if banned
            else np.zeros(0, np.int64),
        }
    )
    picked_shared = chosen_spectra(shared, bank)
    picked_own = chosen_spectra(own, bank, lost)
    columns = ["block", "row", "place", "spectrum_instrument", "peak_shift"]
    chosen = pl.concat([picked_shared.select(columns), picked_own.select(columns)])
    total = start + own.height
    instruments = np.concatenate(
        [shared["instrument"].to_numpy(), own["instrument"].to_numpy()]
    )
    mz, height, instrument = block_arrays(
        chosen, total, instruments, config.spectra_dir
    )
    present = np.zeros(total, bool)
    present[chosen["block"].to_numpy()] = True
    rows = np.full((structures, CONDITION_CLASSES), -1, np.int32)
    kept = present[:start]
    rows[pairs[kept] // CONDITION_CLASSES, pairs[kept] % CONDITION_CLASSES] = np.arange(
        start
    )[kept]
    own_rows = np.full((molecules.height, CONDITION_CLASSES), -1, np.int32)
    held = present[start:]
    own_rows[own_molecule[held], own_class[held]] = start + np.flatnonzero(held)
    folder = root / REFERENCE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for name, array in (
        (PAIR_ROWS, rows),
        (REFERENCE_MZ, mz),
        (REFERENCE_HEIGHT, height),
        (REFERENCE_INSTRUMENT, instrument),
        (OWN_ROWS, own_rows),
    ):
        np.save(folder / name, array)
    print(
        f"{start} structure blocks wanted, {int(kept.sum())} with a spectrum; "
        f"{own.height} own blocks wanted, {int(held.sum())} with a spectrum outside "
        f"banned.npz",
        flush=True,
    )


def hit_share(
    mz: np.ndarray,
    height: np.ndarray,
    block_class: int,
    raw_mz: np.ndarray,
    raw_height: np.ndarray,
    raw_class: np.ndarray,
) -> np.ndarray:
    usable = (raw_height > 0) & (raw_class == block_class)
    present = height > 0
    if not usable.any():
        return np.full(len(mz), np.nan)
    reference = raw_mz[usable].astype(np.float64)
    distance = np.abs(mz[..., None].astype(np.float64) - reference).min(axis=-1)
    hits = (distance <= MATCH_TOLERANCE) & present
    counts = present.sum(axis=-1)
    return np.where(counts > 0, hits.sum(axis=-1) / np.maximum(counts, 1), np.nan)


def block_hits(
    store_mz, store_height, rows: np.ndarray, classes: np.ndarray, raw: tuple
) -> np.ndarray:
    found = np.full(rows.shape, np.nan)
    for place, block_class in enumerate(classes):
        present = rows[..., place] >= 0
        if present.any():
            chosen = rows[..., place][present]
            found[..., place][present] = hit_share(
                np.asarray(store_mz[chosen]),
                np.asarray(store_height[chosen]),
                int(block_class),
                *raw,
            )
    return found


def mean_or_none(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else None


def separation(cache, split: str) -> pl.DataFrame:
    cache.open()
    found = []
    for world in (0, 1):
        lists = cache.lists[world]
        for molecule in tqdm(
            cache.eligible(world, cache.split(split)), desc=f"R4-1 world {world}"
        ):
            span = lists.span(molecule)
            sids = lists.sids[span]
            truth = np.flatnonzero(lists.truth[span])
            slots = cache.slots[molecule]
            valid = slots[:, 0] >= 0
            classes = (
                slots[valid, 0].astype(np.int64) * len(INSTRUMENTS) + slots[valid, 1]
            )
            raw = (
                np.asarray(cache.raw_mz[molecule]),
                np.asarray(cache.raw_height[molecule]),
                np.asarray(cache.raw_class[molecule]),
            )
            decoys = np.flatnonzero(lists.bank[span] & ~lists.truth[span])
            labelled = cache.labelled[sids[decoys]]
            decoys = decoys[labelled >= 0]
            labelled = labelled[labelled >= 0]
            decoy_measured = block_hits(
                cache.reference_mz,
                cache.reference_height,
                np.asarray(cache.reference_rows[labelled])[:, classes],
                classes,
                raw,
            )
            decoy_glacier = block_hits(
                cache.predicted_mz,
                cache.predicted_height,
                np.asarray(cache.pair_rows[sids[decoys]])[:, classes],
                classes,
                raw,
            )
            row = {
                "molecule": int(molecule),
                "world": world,
                "listed": len(truth) > 0,
                "decoys": len(decoys),
                "decoy_measured": mean_or_none(decoy_measured),
                "decoy_glacier": mean_or_none(decoy_glacier),
                "best_decoy_measured": float(np.nanmax(decoy_measured))
                if np.isfinite(decoy_measured).any()
                else None,
                "best_decoy_glacier": float(np.nanmax(decoy_glacier))
                if np.isfinite(decoy_glacier).any()
                else None,
                "truth_block": False,
                "truth_measured": None,
                "truth_glacier": None,
            }
            if len(truth):
                sid = sids[truth[0]]
                glacier = block_hits(
                    cache.predicted_mz,
                    cache.predicted_height,
                    np.asarray(cache.pair_rows[sid])[classes][None],
                    classes,
                    raw,
                )
                row["truth_glacier"] = mean_or_none(glacier)
            if world == 0:
                own = cache.own_rows[molecule, classes]
                row["truth_block"] = bool((own >= 0).any())
                row["truth_measured"] = mean_or_none(
                    block_hits(
                        cache.reference_mz,
                        cache.reference_height,
                        own[None],
                        classes,
                        raw,
                    )
                )
            found.append(row)
    frame = pl.DataFrame(found, infer_schema_length=None)
    return frame.join(
        cache.molecules.with_row_index("molecule")
        .with_columns(pl.col("molecule").cast(pl.Int64))
        .select("molecule", "exact_copy", "novel", "coconut"),
        on="molecule",
    )


def separation_summary(frame: pl.DataFrame) -> pl.DataFrame:
    truth = (
        pl.when(pl.col("world") == 0)
        .then(pl.col("truth_measured"))
        .otherwise(pl.col("truth_glacier"))
    )
    return (
        frame.with_columns(
            group=pl.when(pl.col("world") == 0)
            .then(
                pl.when("exact_copy")
                .then(pl.lit("class 1, copy"))
                .otherwise(pl.lit("class 1, no copy"))
            )
            .otherwise(
                pl.when("coconut")
                .then(pl.lit("class 2, coconut"))
                .otherwise(pl.lit("class 2, other"))
            ),
            truth_shown=truth,
            beats=(truth > pl.col("best_decoy_measured")).cast(pl.Float64),
            beats_glacier=(pl.col("truth_glacier") > pl.col("best_decoy_glacier")).cast(
                pl.Float64
            ),
        )
        .group_by("group")
        .agg(
            pl.len().alias("lists"),
            pl.col("truth_block").mean().alias("truth_block_share"),
            (pl.col("decoys") > 0).mean().alias("labelled_decoy_share"),
            pl.col("truth_measured").mean(),
            pl.col("truth_glacier").mean(),
            pl.col("decoy_measured").mean(),
            pl.col("decoy_glacier").mean(),
            pl.col("best_decoy_measured").mean(),
            pl.col("best_decoy_glacier").mean(),
            pl.col("beats").mean().alias("truth_above_best_decoy"),
            pl.col("beats_glacier")
            .mean()
            .alias("glacier_truth_above_best_glacier_decoy"),
        )
        .sort("group")
    )
