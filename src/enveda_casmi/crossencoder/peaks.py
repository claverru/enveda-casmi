import gc
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.crossencoder.store import (
    CONDITION_CLASSES,
    CONDITION_FEATURES,
    CONDITIONS,
    ENERGIES,
    FORWARD_DIRS,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MATCH_CLASS,
    MATCH_HEIGHT,
    MATCH_MZ,
    MATCH_PEAKS,
    MATCH_TOLERANCE,
    PAIR_ROWS,
    PREDICTED_EACH,
    PREDICTED_HEIGHT,
    PREDICTED_MZ,
    PREDICTED_PEAKS,
    RAW_CLASS,
    RAW_HEIGHT,
    RAW_MZ,
    RAW_PEAKS,
    RAW_PEAKS_EACH,
    RAW_RANK,
    RAW_SLOT,
    RAW_SPECTRA,
    condition_class,
)
from enveda_casmi.data.spectra import clean_peaks
from enveda_casmi.glacier.training import (
    INSTRUMENT_IDS,
    instrument_class,
    predict_conditioned,
)

CHUNK_PAIRS = 100_000
CHUNKS = "chunks"
ADDUCT_INDEX = {name: index for index, name in enumerate(GLACIER_ADDUCTS)}
ENERGY_SCALE = 100.0
MASS_SCALE = 1000.0


def molecule_groups(spectra: pl.DataFrame) -> list[np.ndarray]:
    groups = (
        spectra.with_row_index("position")
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("position"))
    )
    return [np.array(item) for item in groups["position"]]


def merged_peaks(mzs: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(mzs):
        return mzs, heights
    order = np.argsort(mzs, kind="stable")
    mzs, heights = mzs[order], heights[order]
    group = np.cumsum(np.concatenate([[True], np.diff(mzs) > MATCH_TOLERANCE])) - 1
    order = np.lexsort((-heights, group))
    best = order[np.concatenate([[True], np.diff(group[order]) > 0])]
    mzs, heights = mzs[best], heights[best]
    if len(mzs) > MATCH_PEAKS:
        keep = np.sort(np.argsort(-heights, kind="stable")[:MATCH_PEAKS])
        mzs, heights = mzs[keep], heights[keep]
    return mzs, heights


def query_arrays(spectra: pl.DataFrame, config, size: int) -> dict[str, np.ndarray]:
    mzs, heights, counts = clean_peaks(spectra, config.spectra)
    groups = molecule_groups(spectra)
    if len(groups) != size:
        raise ValueError("spectra and molecules differ")
    adducts = spectra["adduct"].to_list()
    instruments = [
        instrument_class(text, bool(flag))
        for text, flag in zip(
            spectra["instrument_type"].to_list(),
            spectra["timstof"].to_numpy(),
            strict=True,
        )
    ]
    energies = spectra["energy"].to_numpy().astype(np.float64)
    precursors = spectra["precursor_mz"].to_numpy().astype(np.float64)
    timstof = spectra["timstof"].to_numpy().astype(np.float64)
    raw_mz = np.zeros((size, RAW_PEAKS), np.float32)
    raw_height = np.zeros((size, RAW_PEAKS), np.float16)
    raw_rank = np.zeros((size, RAW_PEAKS), np.int8)
    raw_slot = np.full((size, RAW_PEAKS), -1, np.int8)
    raw_class = np.full((size, RAW_PEAKS), -1, np.int16)
    slots = np.full((size, CONDITIONS, 2), -1, np.int8)
    match_mz = np.zeros((size, CONDITIONS, MATCH_PEAKS), np.float32)
    match_height = np.zeros((size, CONDITIONS, MATCH_PEAKS), np.float16)
    match_class = np.full((size, CONDITIONS), -1, np.int16)
    vectors = np.zeros((size, CONDITION_FEATURES), np.float32)
    for molecule, positions in enumerate(groups):
        keys = []
        for position in positions:
            adduct = ADDUCT_INDEX.get(adducts[position])
            keys.append(
                None
                if adduct is None
                else (adduct, INSTRUMENT_IDS[instruments[position]])
            )
        found = {}
        for key in keys:
            if key is not None:
                found[key] = found.get(key, 0) + 1
        ranked = sorted(found, key=lambda key: -found[key])[:CONDITIONS]
        for place, key in enumerate(ranked):
            slots[molecule, place] = key
            covering = [
                positions[item]
                for item, found_key in enumerate(keys)
                if found_key == key
            ]
            peaks = [mzs[position, : counts[position]] for position in covering]
            scaled = [
                heights[position, : counts[position]]
                / max(heights[position, : counts[position]].max(initial=0), 1e-12)
                for position in covering
            ]
            merged_mz, merged_height = merged_peaks(
                np.concatenate(peaks), np.concatenate(scaled)
            )
            match_mz[molecule, place, : len(merged_mz)] = merged_mz
            match_height[molecule, place, : len(merged_mz)] = merged_height
            match_class[molecule, place] = condition_class(*key)
        strength = counts[positions]
        chosen = []
        for key in ranked:
            covering = [place for place, item in enumerate(keys) if item == key]
            chosen.append(max(covering, key=lambda place: (strength[place], -place)))
        rest = sorted(
            (place for place in range(len(positions)) if place not in chosen),
            key=lambda place: (-strength[place], place),
        )
        chosen = (chosen + rest)[:RAW_SPECTRA]
        for slot, place in enumerate(chosen):
            position = positions[place]
            count = min(int(counts[position]), RAW_PEAKS_EACH)
            top = heights[position, :count]
            start = slot * RAW_PEAKS_EACH
            raw_mz[molecule, start : start + count] = mzs[position, :count]
            raw_height[molecule, start : start + count] = top / max(
                top.max(initial=0), 1e-12
            )
            raw_rank[molecule, start : start + count] = np.arange(count)
            raw_slot[molecule, start : start + count] = slot
            if keys[place] is not None:
                raw_class[molecule, start : start + count] = condition_class(
                    *keys[place]
                )
        total = len(positions)
        vector = vectors[molecule]
        for position in positions:
            adduct = ADDUCT_INDEX.get(adducts[position])
            vector[len(GLACIER_ADDUCTS) if adduct is None else adduct] += 1 / total
            vector[
                len(GLACIER_ADDUCTS) + 1 + INSTRUMENT_IDS[instruments[position]]
            ] += 1 / total
        known = energies[positions][energies[positions] > 0]
        base = len(GLACIER_ADDUCTS) + 1 + len(INSTRUMENTS)
        vector[base : base + 3] = (
            [known.mean(), known.min(), known.max()] if len(known) else 0.0
        )
        vector[base : base + 3] /= ENERGY_SCALE
        vector[base + 3] = np.log1p(total) / 2
        vector[base + 4] = precursors[positions].mean() / MASS_SCALE
        vector[base + 5] = timstof[positions].mean()
    return {
        RAW_MZ: raw_mz,
        RAW_HEIGHT: raw_height,
        RAW_RANK: raw_rank,
        RAW_SLOT: raw_slot,
        RAW_CLASS: raw_class,
        MATCH_MZ: match_mz,
        MATCH_HEIGHT: match_height,
        MATCH_CLASS: match_class,
        "condition_slots.npy": slots,
        "condition_vector.npy": vectors,
    }


def wanted_pairs(
    candidates: list[pl.DataFrame], slots: np.ndarray, structures: int
) -> np.ndarray:
    frame = pl.concat([item.select("molecule", "sid") for item in candidates]).unique()
    molecules = frame["molecule"].to_numpy()
    sids = frame["sid"].to_numpy().astype(np.int64)
    found = []
    for place in range(CONDITIONS):
        chosen = slots[molecules, place, 0] >= 0
        classes = np.array(
            [
                condition_class(int(adduct), int(instrument))
                for adduct, instrument in slots[molecules[chosen], place]
            ],
            np.int64,
        )
        found.append(sids[chosen] * CONDITION_CLASSES + classes)
    return np.unique(np.concatenate(found))


def strongest(mzs: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-heights, axis=1)[:, :PREDICTED_EACH]
    top = np.take_along_axis(heights, order, axis=1)
    peaks = np.take_along_axis(mzs, order, axis=1)
    peaks = np.where(top > 0, peaks, 0.0)
    return peaks, top / np.maximum(top.max(axis=1, keepdims=True), 1e-12)


def stored_pairs(folder: Path) -> np.ndarray:
    found = [
        np.load(path / "pairs.npy")
        for path in sorted((folder / CHUNKS).glob("chunk-*"))
        if not path.name.endswith(".partial")
    ]
    return np.concatenate(found) if found else np.zeros(0, np.int64)


def glacier_predictor(model, batch: int, workers: int, device: torch.device):
    return lambda smiles, energies, adducts, instruments: predict_conditioned(
        model, smiles, energies, adducts, instruments, batch, device, workers=workers
    )


def iceberg_predictor(model, batch: int):
    from enveda_casmi.iceberg.model import predict_spectra

    def predict(smiles, energies, adducts, instruments):
        before = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            return predict_spectra(
                model,
                smiles,
                energies,
                adducts,
                ["QTOF" if name == "QTOF" else "Orbitrap" for name in instruments],
                batch,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = before

    return predict


def predict_missing(
    folder: Path,
    pairs: np.ndarray,
    smiles: list[str],
    predict,
    label: str,
    shard: int = 0,
    shards: int = 1,
) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    missing = np.setdiff1d(pairs, stored_pairs(folder))
    missing = missing[(missing // CONDITION_CLASSES) % shards == shard]
    existing = (
        len(list((folder / CHUNKS).glob("chunk-*")))
        if (folder / CHUNKS).exists()
        else 0
    )
    for number, start in enumerate(
        tqdm(range(0, len(missing), CHUNK_PAIRS), desc=f"{label} pairs")
    ):
        part = missing[start : start + CHUNK_PAIRS]
        sids, classes = part // CONDITION_CLASSES, part % CONDITION_CLASSES
        adducts = [GLACIER_ADDUCTS[item // len(INSTRUMENTS)] for item in classes]
        instruments = [INSTRUMENTS[item % len(INSTRUMENTS)] for item in classes]
        gc.freeze()
        mzs, heights = predict(
            [smiles[item] for item in sids for _ in ENERGIES],
            [energy for _ in sids for energy in ENERGIES],
            [name for name in adducts for _ in ENERGIES],
            [name for name in instruments for _ in ENERGIES],
        )
        peaks, tops = strongest(mzs, heights)
        peaks = peaks.reshape(len(part), PREDICTED_PEAKS)
        tops = tops.reshape(len(part), PREDICTED_PEAKS)
        staging = folder / CHUNKS / f"chunk-{shard}-{existing + number:05d}.partial"
        staging.mkdir(parents=True, exist_ok=True)
        np.save(staging / "pairs.npy", part)
        np.save(staging / "mz.npy", peaks.astype(np.float32))
        np.save(staging / "height.npy", tops.astype(np.float16))
        staging.rename(staging.with_name(staging.name.removesuffix(".partial")))
    return len(missing)


def assemble(folder: Path, structures: int) -> None:
    chunks = sorted(
        path for path in (folder / CHUNKS).glob("chunk-*") if path.suffix != ".partial"
    )
    pairs = np.concatenate([np.load(path / "pairs.npy") for path in chunks])
    rows = np.full((structures, CONDITION_CLASSES), -1, np.int32)
    rows[pairs // CONDITION_CLASSES, pairs % CONDITION_CLASSES] = np.arange(len(pairs))
    np.save(folder / PAIR_ROWS, rows)
    for name, target, dtype in (
        ("mz.npy", PREDICTED_MZ, np.float32),
        ("height.npy", PREDICTED_HEIGHT, np.float16),
    ):
        merged = np.lib.format.open_memmap(
            folder / target,
            mode="w+",
            dtype=dtype,
            shape=(len(pairs), PREDICTED_PEAKS),
        )
        start = 0
        for path in chunks:
            part = np.load(path / name)
            merged[start : start + len(part)] = part
            start += len(part)
        merged.flush()


def predicted_folder(root: Path, forward: str = "glacier") -> Path:
    return root / FORWARD_DIRS[forward]
