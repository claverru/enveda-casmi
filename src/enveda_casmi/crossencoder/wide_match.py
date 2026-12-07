import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

from enveda_casmi.crossencoder.store import (
    CONDITION_SLOTS,
    CONDITIONS,
    MATCH_HEIGHT,
    MATCH_MZ,
    PAIR_ROWS,
    PREDICTED_EACH,
    PREDICTED_HEIGHT,
    PREDICTED_MZ,
    WIDE_DIR,
    WIDE_EACH,
    WIDE_ENERGIES,
    WIDE_MATCH_COLUMNS,
    WIDE_MATCH_FILE,
    WIDE_MATCH_WIDTH,
    WIDE_PEAKS,
    WIDE_TOKENS_DIR,
    WORLDS,
    RowFile,
    candidate_file,
    condition_class,
)
from enveda_casmi.inference.forward_rerank import EMPTY, match_statistics, merged

WIDE_POWER = 0.5
ABSENT = np.array(EMPTY + (0.0,) * len(WIDE_ENERGIES), np.float32)
CHUNK_MOLECULES = 256
TOKEN_CHUNK = 1_000_000
TOKEN_COLUMNS = np.concatenate(
    [band * WIDE_EACH + np.arange(PREDICTED_EACH) for band in range(len(WIDE_ENERGIES))]
)

_state = {}


def condition_features(
    query_mz: np.ndarray, query_height: np.ndarray, mz: np.ndarray, height: np.ndarray
) -> np.ndarray:
    height = height.astype(np.float64) ** WIDE_POWER
    mz = mz.astype(np.float64)
    whole = match_statistics(query_mz, query_height, *merged(mz, height))
    blocks = [
        match_statistics(
            query_mz,
            query_height,
            *merged(
                mz[band * WIDE_EACH : (band + 1) * WIDE_EACH],
                height[band * WIDE_EACH : (band + 1) * WIDE_EACH],
            ),
        )[0]
        for band in range(len(WIDE_ENERGIES))
    ]
    return np.array([*whole, *blocks], np.float32)


def summarize(found: np.ndarray) -> np.ndarray:
    if not len(found):
        return np.zeros(WIDE_MATCH_WIDTH, np.float32)
    return np.concatenate([found.mean(axis=0), found.max(axis=0)])


def molecule_queries(slots, match_mz, match_height, molecule: int) -> list[tuple]:
    found = []
    for place in range(CONDITIONS):
        adduct, instrument = (int(item) for item in slots[molecule, place])
        if adduct < 0:
            continue
        kept = match_height[molecule, place] > 0
        if not kept.any():
            continue
        order = np.argsort(match_mz[molecule, place][kept])
        found.append(
            (
                int(condition_class(adduct, instrument)),
                np.asarray(match_mz[molecule, place][kept], np.float64)[order],
                np.asarray(match_height[molecule, place][kept], np.float64)[order],
            )
        )
    return found


def _start(root: str) -> None:
    root = Path(root)
    folder = root / WIDE_DIR
    _state.update(
        slots=np.load(root / CONDITION_SLOTS, mmap_mode="r"),
        match_mz=np.load(root / MATCH_MZ, mmap_mode="r"),
        match_height=np.load(root / MATCH_HEIGHT, mmap_mode="r"),
        rows=RowFile(folder / PAIR_ROWS),
        mz=RowFile(folder / PREDICTED_MZ),
        height=RowFile(folder / PREDICTED_HEIGHT),
    )


def _chunk(items: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, int, int]:
    found = []
    missing = measured = 0
    for molecule, sids in items:
        queries = molecule_queries(
            _state["slots"], _state["match_mz"], _state["match_height"], molecule
        )
        features = np.zeros((len(sids), WIDE_MATCH_WIDTH), np.float32)
        if queries:
            classes = np.array([item[0] for item in queries])
            rows = np.asarray(_state["rows"][sids])[:, classes]
            missing += int((rows < 0).sum())
            measured += rows.size
            present = np.unique(rows[rows >= 0])
            mzs = dict(zip(present.tolist(), np.asarray(_state["mz"][present])))
            heights = dict(zip(present.tolist(), np.asarray(_state["height"][present])))
            for position in range(len(sids)):
                features[position] = summarize(
                    np.array(
                        [
                            ABSENT
                            if row < 0
                            else condition_features(
                                query_mz, query_height, mzs[row], heights[row]
                            )
                            for row, (_, query_mz, query_height) in zip(
                                rows[position].tolist(), queries, strict=True
                            )
                        ]
                    )
                )
        found.append(features)
    return np.concatenate(found), missing, measured


def candidate_pairs(pack: Path) -> pl.DataFrame:
    return (
        pl.concat(
            [
                pl.scan_parquet(pack / candidate_file(world)).select(
                    pl.col("molecule").cast(pl.Int64), pl.col("sid").cast(pl.Int64)
                )
                for world in range(len(WORLDS))
                if (pack / candidate_file(world)).exists()
            ]
        )
        .unique()
        .sort("molecule", "sid")
        .collect()
    )


def write_wide_match(root: Path, pack: Path, workers: int) -> str:
    pairs = candidate_pairs(pack)
    owners = pairs["molecule"].to_numpy()
    sids = pairs["sid"].to_numpy()
    molecules, starts = np.unique(owners, return_index=True)
    bounds = np.append(starts, len(owners))
    items = [
        (int(molecule), sids[bounds[index] : bounds[index + 1]])
        for index, molecule in enumerate(molecules)
    ]
    chunks = [
        items[start : start + CHUNK_MOLECULES]
        for start in range(0, len(items), CHUNK_MOLECULES)
    ]
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start,
        initargs=(str(root),),
    ) as pool:
        found = list(
            tqdm(pool.map(_chunk, chunks), total=len(chunks), desc="wide match")
        )
    features = np.concatenate([item[0] for item in found])
    missing = sum(item[1] for item in found)
    measured = sum(item[2] for item in found)
    table = pairs.with_columns(
        pl.Series(name, features[:, index])
        for index, name in enumerate(WIDE_MATCH_COLUMNS)
    )
    path = pack / WIDE_MATCH_FILE
    table.write_parquet(path)
    return f"{path}: {len(table)} pairs, {missing} of {measured} pair-conditions without predicted peaks"


def write_wide_tokens(root: Path) -> str:
    source = root / WIDE_DIR
    target = root / WIDE_TOKENS_DIR
    if target.exists():
        raise FileExistsError(f"{target} exists")
    staged = root / f"{WIDE_TOKENS_DIR}.partial"
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir()
    outputs = []
    for name in (PREDICTED_MZ, PREDICTED_HEIGHT):
        found = np.load(source / name, mmap_mode="r")
        if found.shape[1:] != (WIDE_PEAKS,):
            raise ValueError(
                f"{source / name} is {found.shape}, expected N x {WIDE_PEAKS}"
            )
        kept = np.lib.format.open_memmap(
            staged / name, "w+", found.dtype, (len(found), len(TOKEN_COLUMNS))
        )
        for start in tqdm(range(0, len(found), TOKEN_CHUNK), desc=name):
            kept[start : start + TOKEN_CHUNK] = found[start : start + TOKEN_CHUNK][
                :, TOKEN_COLUMNS
            ]
        kept.flush()
        outputs.append(kept.shape)
        del kept
    shutil.copyfile(source / PAIR_ROWS, staged / PAIR_ROWS)
    staged.rename(target)
    return f"{target}: {outputs[0][0]} rows x {outputs[0][1]} peaks"
