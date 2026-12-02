import gc
import json
import uuid
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from enveda_casmi.crossencoder.store import (
    BAND_SPLIT,
    CONDITION_CLASSES,
    CONDITION_FEATURES,
    CONDITIONS,
    ENERGIES,
    FORWARD_DIRS,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MATCH_BAND_HEIGHT,
    MATCH_BAND_MZ,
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
PAIRS = "pairs.parquet"
STORE_MODEL = "model.json"
STORES = Path("outputs/experiments/one-model-ranker/stores")
INDEX_SCHEMA = {
    "key": pl.String,
    "class": pl.Int16,
    "chunk": pl.Int32,
    "row": pl.Int32,
}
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
    kept = heights.astype(np.float16) > 0
    mzs, heights = mzs[kept], heights[kept]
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
    band_mz = np.zeros((size, CONDITIONS, len(ENERGIES), MATCH_PEAKS), np.float32)
    band_height = np.zeros((size, CONDITIONS, len(ENERGIES), MATCH_PEAKS), np.float16)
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
            known = np.array([energies[position] for position in covering])
            for band, inside in enumerate(
                (
                    (known <= 0) | (known <= BAND_SPLIT),
                    (known <= 0) | (known > BAND_SPLIT),
                )
            ):
                chosen_rows = inside if inside.any() else np.ones(len(covering), bool)
                band_peaks, band_heights = merged_peaks(
                    np.concatenate(
                        [
                            item
                            for item, keep in zip(peaks, chosen_rows, strict=True)
                            if keep
                        ]
                    ),
                    np.concatenate(
                        [
                            item
                            for item, keep in zip(scaled, chosen_rows, strict=True)
                            if keep
                        ]
                    ),
                )
                band_mz[molecule, place, band, : len(band_peaks)] = band_peaks
                band_height[molecule, place, band, : len(band_peaks)] = band_heights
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
        finite = precursors[positions][np.isfinite(precursors[positions])]
        vector[base + 4] = finite.mean() / MASS_SCALE if len(finite) else 0.0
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
        MATCH_BAND_MZ: band_mz,
        MATCH_BAND_HEIGHT: band_height,
        "condition_slots.npy": slots,
        "condition_vector.npy": vectors,
    }


def wanted_pairs(candidates: list[pl.DataFrame], slots: np.ndarray) -> np.ndarray:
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


def strongest(
    mzs: np.ndarray, heights: np.ndarray, count: int = PREDICTED_EACH
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-heights, axis=1)[:, :count]
    top = np.take_along_axis(heights, order, axis=1)
    peaks = np.take_along_axis(mzs, order, axis=1)
    peaks = np.where(top > 0, peaks, 0.0)
    return peaks, top / np.maximum(top.max(axis=1, keepdims=True), 1e-12)


def stored_index(store: Path) -> tuple[pl.DataFrame, list[Path]]:
    chunks = sorted(
        path
        for path in (store / CHUNKS).glob("chunk-*")
        if not path.name.endswith(".partial")
    )
    found = [
        pl.read_parquet(path / PAIRS).with_columns(
            chunk=pl.lit(number, pl.Int32), row=pl.int_range(pl.len(), dtype=pl.Int32)
        )
        for number, path in enumerate(chunks)
    ]
    if not found:
        return pl.DataFrame(schema=INDEX_SCHEMA), []
    return pl.concat(found).unique(
        ["key", "class"], keep="first", maintain_order=True
    ), chunks


def keyed_pairs(keys: pl.Series, pairs: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "key": keys.gather(pairs // CONDITION_CLASSES),
            "class": (pairs % CONDITION_CLASSES).astype(np.int16),
            "sid": (pairs // CONDITION_CLASSES).astype(np.int64),
        }
    )


def check_store(store: Path, model: dict) -> None:
    store.mkdir(parents=True, exist_ok=True)
    path = store / STORE_MODEL
    if not path.exists():
        path.write_text(json.dumps(model, indent=2))
    elif json.loads(path.read_text()) != model:
        raise ValueError(f"{store} holds predictions of {path.read_text()}")


def glacier_predictor(model, batch: int, workers: int, device: torch.device):
    return lambda smiles, energies, adducts, instruments: predict_conditioned(
        model, smiles, energies, adducts, instruments, batch, device, workers=workers
    )


def iceberg_predictor(model, batch: int):
    from enveda_casmi.iceberg.model import predict_spectra

    def predict(smiles, energies, adducts, instruments):
        inputs = list(
            zip(
                smiles,
                energies,
                adducts,
                ["QTOF" if name == "QTOF" else "Orbitrap" for name in instruments],
                strict=True,
            )
        )
        unique = {item: number for number, item in enumerate(dict.fromkeys(inputs))}
        before = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            mzs, heights = predict_spectra(
                model,
                *([item[field] for item in unique] for field in range(4)),
                batch,
                progress=True,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = before
        rows = np.array([unique[item] for item in inputs], dtype=np.int64)
        return mzs[rows], heights[rows]

    return predict


def predict_missing(
    store: Path,
    table: pl.DataFrame,
    pairs: np.ndarray,
    predict,
    label: str,
    shard: int = 0,
    shards: int = 1,
    energies: tuple[float, ...] = ENERGIES,
    each: int = PREDICTED_EACH,
) -> int:
    store.mkdir(parents=True, exist_ok=True)
    stored, _ = stored_index(store)
    missing = (
        keyed_pairs(table["key"], pairs)
        .join(stored.select("key", "class"), on=["key", "class"], how="anti")
        .unique(["key", "class"])
        .filter(pl.col("key").hash() % shards == shard)
        .sort("key", "class")
    )
    smiles = table["smiles"]
    for start in tqdm(range(0, missing.height, CHUNK_PAIRS), desc=f"{label} pairs"):
        part = missing.slice(start, CHUNK_PAIRS)
        classes = part["class"].to_numpy()
        adducts = [GLACIER_ADDUCTS[item // len(INSTRUMENTS)] for item in classes]
        instruments = [INSTRUMENTS[item % len(INSTRUMENTS)] for item in classes]
        gc.freeze()
        try:
            mzs, heights = predict(
                [text for text in smiles.gather(part["sid"]) for _ in energies],
                [energy for _ in classes for energy in energies],
                [name for name in adducts for _ in energies],
                [name for name in instruments for _ in energies],
            )
        finally:
            gc.unfreeze()
        peaks, tops = strongest(mzs, heights, each)
        peaks = peaks.reshape(part.height, each * len(energies))
        tops = tops.reshape(part.height, each * len(energies))
        staging = store / CHUNKS / f"chunk-{uuid.uuid4().hex}.partial"
        staging.mkdir(parents=True, exist_ok=True)
        part.select("key", "class").write_parquet(staging / PAIRS)
        np.save(staging / "mz.npy", peaks.astype(np.float32))
        np.save(staging / "height.npy", tops.astype(np.float16))
        staging.rename(staging.with_name(staging.name.removesuffix(".partial")))
    return missing.height


def assemble(
    store: Path, folder: Path, keys: pl.Series, width: int = PREDICTED_PEAKS
) -> int:
    stored, chunks = stored_index(store)
    found = (
        pl.DataFrame({"key": keys, "sid": np.arange(len(keys), dtype=np.int64)})
        .join(stored, on="key")
        .sort("chunk", "row")
    )
    folder.mkdir(parents=True, exist_ok=True)
    rows = np.full((len(keys), CONDITION_CLASSES), -1, np.int32)
    rows[found["sid"].to_numpy(), found["class"].to_numpy()] = np.arange(found.height)
    np.save(folder / PAIR_ROWS, rows)
    for name, target, dtype in (
        ("mz.npy", PREDICTED_MZ, np.float32),
        ("height.npy", PREDICTED_HEIGHT, np.float16),
    ):
        merged = np.lib.format.open_memmap(
            folder / target,
            mode="w+",
            dtype=dtype,
            shape=(found.height, width),
        )
        start = 0
        for (chunk,), part in found.group_by("chunk", maintain_order=True):
            rows_of = part["row"].to_numpy()
            merged[start : start + len(rows_of)] = np.load(
                chunks[chunk] / name, mmap_mode="r"
            )[rows_of]
            start += len(rows_of)
        merged.flush()
    return found.height


def predicted_folder(root: Path, forward: str = "glacier") -> Path:
    return root / FORWARD_DIRS[forward]
