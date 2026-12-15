import gc
import json
import math
import multiprocessing
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, DataStructs, RDLogger
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from enveda_casmi.chemistry import (
    ELEMENTS,
    molecule_from_graph,
    morgan_generator,
)
from enveda_casmi.data.dataset import CompactGraphs, decode_gaps_gpu
from enveda_casmi.data.isomer_pretraining import (
    BIT_WIDTH,
    ELEMENT_BITS,
    MIN_ATOMS,
    SKETCH_BITS,
    FormulaIndex,
    heavy_formulas,
    sketches,
)
from enveda_casmi.data.structures import KEY_LETTERS, excluded_mask, key_codes
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.ranking.cleavage import (
    FRAGMENTS,
    GRAPH_SCALARS,
    PEAKS,
    POINTWISE_PHYSICS,
    PPM,
    PPM_CLIP,
    Cleavage,
    Peaks,
    cleavage_of,
    cut_endpoints,
    fragment_scalars,
    match_topk_and_hits,
    precursor_survival,
    query_peaks,
)
from enveda_casmi.ranking.dataset import (
    BENCH_KEYS,
    BENCHES,
    DECOYS,
    DERIVATIVE_BUCKET,
    DERIVATIVE_PER_SEED,
    DERIVATIVE_SEEDS,
    E180,
    ENERGY_DROPOUT,
    ITEMS,
    JITTER,
    KEY_LENGTH,
    MANIFEST,
    MAX_SPECTRA,
    MIN_DECOYS,
    MISSING_ENERGY,
    MODES,
    RIVALS,
    SHORT_RANGE,
    SHORT_SHARE,
    SIMILARITY_ITEMS,
    SINGLE_SHARE,
    SPECTRUM_ARRAYS,
    STORE,
    STORE_COCONUT,
    STRUCTURES,
    TOP_RIVALS,
    VALIDATION_PER_KIND,
    TextColumn,
    bench_keys,
    bucket_width,
    flat_lists,
    heavy_signature,
    overlap_report,
    regioisomers,
    short_keys,
    splitmix_seed,
    transform_pairs,
)

RDLogger.DisableLog("rdApp.*")

SPECTRA_STORE = Path("data/prepared/spectra-v3-9f0d26c510ae")
STRUCTURES_STORE = Path("data/prepared/structures-v2-8b38dd6ea23b")
ROLES_PATH = Path("data/prepared/roles-v2-b3578b55c159/roles.parquet")
MULTIPLEX_STORE = Path("data/prepared/multiplex-v2-e76d05f6bc97")
BANK_EXTRA_STORE = Path("data/prepared/bank-extra-v2")
STORE_SUBSTANCES = Path("data/prepared/retrieval-v1-62af54aa18f0/pool/substances.npy")
STORE_ARTICLES = Path("data/prepared/retrieval-v1-62af54aa18f0/pool/articles.npy")
LABELLED_COUNT = 273_615
SUBSTANCES_MIN = 5
EXCLUDED_FILE = "excluded_keys.parquet"
DOC_BUCKET_V2 = 10
HARD_BUCKET_V2 = 6
BROADER_BUCKET = 2
WRONG_FORMULA_BUCKET = 2
DOC_TOPUPS = 24
E180_WEIGHT_V2 = 0.15
COCONUT_WEIGHT_V2 = 3.0
WRONG_PPM = 20.0
WRONG_STORED_PER_KIND = 8
WRONG_POOL_CAP = 256
SWAP_NEGATIVES = 2
MAX_ATOMS = 80
GPU_POOL_CHUNK = 65_536
PREPARE_WORKERS = 24
CACHE_ENTRIES = 4_000
FINGERPRINT = morgan_generator(2, 2048)


def fold_keys(fold: int) -> set[str]:
    frame = pl.read_parquet(
        ROLES_PATH, columns=["hash_fold", "metric_key", "raw_keys"]
    ).filter(pl.col("hash_fold") == fold)
    keys = set(
        frame.select(short_keys(pl.col("metric_key"))).to_series().drop_nulls().to_list()
    )
    raw = (
        frame.select(pl.col("raw_keys").explode())
        .to_series()
        .drop_nulls()
        .str.slice(0, KEY_LENGTH)
        .to_list()
    )
    keys.update(raw)
    return keys


def decode_keys(k1: np.ndarray, k2: np.ndarray) -> list[str]:
    n = len(k1)
    if n == 0:
        return []
    out = np.empty((n, KEY_LETTERS), dtype=np.uint8)
    rem = k1.astype(np.uint64, copy=True)
    for col in range(KEY_LETTERS - 3, -1, -1):
        out[:, col] = (rem % 26) + ord("A")
        rem //= 26
    tail = k2.astype(np.uint64)
    out[:, KEY_LETTERS - 2] = (tail // 26) + ord("A")
    out[:, KEY_LETTERS - 1] = (tail % 26) + ord("A")
    return [row.tobytes().decode("ascii") for row in out]


def load_pool_documented() -> np.ndarray:
    coco = np.load(STORE_COCONUT) > 0
    sub = np.load(STORE_SUBSTANCES, mmap_mode="r") >= SUBSTANCES_MIN
    art = np.load(STORE_ARTICLES, mmap_mode="r") > 0
    return (coco | sub | art).astype(bool)


def build_formula_index(
    directory: Path,
    documented_mask: np.ndarray,
    bench_excluded_mask: np.ndarray,
    device: torch.device,
) -> FormulaIndex:
    from enveda_casmi.data.dataset import ATOM_COUNTS, HYDROGENS, count_offsets

    counts = np.load(directory / ATOM_COUNTS)
    hydrogens = np.load(directory / HYDROGENS)
    heavy = heavy_formulas(directory, counts)
    sketch = sketches(directory)
    keep = (counts >= MIN_ATOMS) & ~bench_excluded_mask
    rows = np.flatnonzero(keep).astype(np.int32)

    def on(values: np.ndarray) -> torch.Tensor:
        picked = values[rows]
        if picked.dtype == np.uint64:
            picked = picked.view(np.int64)
        return torch.from_numpy(picked).to(device)

    distinct, heavy_ids = torch.unique(on(heavy), return_inverse=True)
    del heavy
    keys = (heavy_ids << 8) | on(hydrogens).to(torch.int64)
    del heavy_ids
    formulas, ids = torch.unique(keys, return_inverse=True)
    del keys
    id_bits = max(1, int(len(formulas) - 1).bit_length())
    sketch_bits = 62 - id_bits
    shift = max(0, SKETCH_BITS * BIT_WIDTH - sketch_bits)
    order = (on(sketch) >> shift) & ((1 << sketch_bits) - 1)
    order |= (~on(documented_mask).bool()).to(torch.int64) << sketch_bits
    order |= ids << (sketch_bits + 1)
    order = torch.argsort(order).cpu().numpy()
    del sketch
    members = rows[order]
    del order
    sizes = torch.bincount(ids, minlength=len(formulas)).cpu().numpy()
    doc_sizes = (
        torch.bincount(ids[on(documented_mask).bool()], minlength=len(formulas))
        .cpu()
        .numpy()
        .astype(np.int32)
    )
    del ids
    formulas = formulas.cpu().numpy().view(np.uint64)
    offsets = count_offsets(sizes)
    index = FormulaIndex(
        offsets,
        members,
        counts[members[offsets[:-1]]].astype(np.uint8),
        doc_sizes,
        distinct.cpu()
        .numpy()
        .view(np.uint64)[(formulas >> np.uint64(8)).astype(np.int64)],
        (formulas & np.uint64(255)).astype(np.uint8),
        int(bench_excluded_mask.sum()),
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return index


def _check_cleavable_and_ik14_chunk(smiles_list: list[str]) -> list[tuple[int, str]]:
    out = []
    for item in smiles_list:
        found = cleavage_of(item)
        if found is None:
            out.append((0, ""))
            continue
        mol = Chem.MolFromSmiles(item)
        ik = Chem.MolToInchiKey(mol)[:KEY_LENGTH] if mol is not None else ""
        out.append((len(found.graph.atoms), ik))
    return out


def parallel_cleavable_and_ik14(
    smiles: list[str], workers: int = PREPARE_WORKERS
) -> tuple[np.ndarray, list[str]]:
    if not smiles:
        return np.zeros(0, dtype=np.int16), []
    chunk = max(128, len(smiles) // (workers * 8))
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(
            tqdm(
                pool.map(_check_cleavable_and_ik14_chunk, parts),
                total=len(parts),
                desc="cleave-extra",
            )
        )
    flat = [v for part in results for v in part]
    return (
        np.array([a for a, _ in flat], dtype=np.int16),
        [ik for _, ik in flat],
    )


def _check_cleavable_chunk(smiles_list: list[str]) -> list[int]:
    out = []
    for item in smiles_list:
        found = cleavage_of(item)
        out.append(0 if found is None else len(found.graph.atoms))
    return out


def parallel_cleavable_atoms(smiles: list[str], workers: int = PREPARE_WORKERS) -> np.ndarray:
    chunk = max(256, len(smiles) // (workers * 8))
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(
            tqdm(pool.map(_check_cleavable_chunk, parts), total=len(parts), desc="cleave")
        )
    return np.array([v for part in results for v in part], dtype=np.int16)


def _decode_smiles_arrays(
    args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> list[str]:
    atoms, mask, bonds, hydrogens = args
    out = []
    for i in range(len(atoms)):
        size = int(mask[i].sum())
        mol = molecule_from_graph(atoms[i, :size], bonds[i, :size, :size])
        if mol is None:
            out.append("")
            continue
        hyd = sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
        if hyd != int(hydrogens[i]):
            out.append("")
            continue
        out.append(Chem.MolToSmiles(mol))
    return out


def parallel_pool_smiles(
    graphs: CompactGraphs, rows: np.ndarray, workers: int = 16
) -> list[str]:
    from collections import deque

    if len(rows) == 0:
        return []
    chunk = 4_096
    total_chunks = -(-len(rows) // chunk)
    ctx = multiprocessing.get_context("spawn")
    out: list[str] = []
    pending: deque = deque()
    max_pending = workers * 2
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        bar = tqdm(total=total_chunks, desc="pool-smiles")
        for start in range(0, len(rows), chunk):
            part = rows[start : start + chunk]
            atoms, mask, bonds = graphs.arrays(part)
            payload = (
                atoms.astype(np.uint8, copy=False),
                mask,
                bonds.astype(np.uint8, copy=False),
                graphs.hydrogens[part].copy(),
            )
            pending.append(pool.submit(_decode_smiles_arrays, payload))
            if len(pending) >= max_pending:
                out.extend(pending.popleft().result())
                bar.update(1)
        while pending:
            out.extend(pending.popleft().result())
            bar.update(1)
        bar.close()
    return out


def unpack_packed_fps(packed: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed[rows], axis=1)


def score_group_tanimoto(
    q_fps: torch.Tensor,
    p_fps: torch.Tensor,
    p_bits: torch.Tensor,
    q_k1: np.ndarray,
    q_k2: np.ndarray,
    p_k1: np.ndarray,
    p_k2: np.ndarray,
    is_train: np.ndarray,
    p_fold0: np.ndarray,
    k_top: int,
    device: torch.device,
) -> np.ndarray:
    q_bits = q_fps.sum(dim=1)
    inter = (q_fps @ p_fps.T).float()
    tan = inter / (q_bits[:, None] + p_bits[None, :] - inter).clamp(min=1.0)
    same = (
        torch.from_numpy(q_k1.astype(np.int64)).to(device)[:, None]
        == torch.from_numpy(p_k1.astype(np.int64)).to(device)[None, :]
    ) & (
        torch.from_numpy(q_k2.astype(np.int64)).to(device)[:, None]
        == torch.from_numpy(p_k2.astype(np.int64)).to(device)[None, :]
    )
    blocked = same
    if p_fold0.any() and is_train.any():
        train_t = torch.from_numpy(is_train).to(device)[:, None]
        fold0_t = torch.from_numpy(p_fold0).to(device)[None, :]
        blocked = blocked | (train_t & fold0_t)
    tan = tan.masked_fill(blocked, -1.0)
    k = min(k_top, p_fps.shape[0])
    vals, idx = torch.topk(tan, k, dim=1)
    idx = idx.cpu().numpy()
    vals = vals.cpu().numpy()
    return np.where(vals >= 0.0, idx, -1)


def mine_same_formula_rivals(
    index: FormulaIndex,
    graphs: CompactGraphs,
    struct_groups: np.ndarray,
    struct_is_train: np.ndarray,
    struct_k1: np.ndarray,
    struct_k2: np.ndarray,
    struct_fp_packed: np.ndarray,
    pool_k1: np.ndarray,
    pool_k2: np.ndarray,
    pool_fold0: np.ndarray,
    device: torch.device,
    k_rivals: int = RIVALS,
    k_doc: int = DOC_TOPUPS,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    n_structs = len(struct_groups)
    rivals_out: list[np.ndarray] = [np.zeros(0, np.int32) for _ in range(n_structs)]
    topups_out: list[np.ndarray] = [np.zeros(0, np.int32) for _ in range(n_structs)]
    order = np.argsort(struct_groups, kind="stable")
    sorted_groups = struct_groups[order]
    starts = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1]])
    ends = np.r_[starts[1:], len(sorted_groups)]
    unique_groups = sorted_groups[starts]
    g_sizes = index.sizes[unique_groups]
    batches: list[list[tuple[int, int, int]]] = []
    cur: list[tuple[int, int, int]] = []
    cur_rows = 0
    for pos, g in enumerate(unique_groups.tolist()):
        sz = int(g_sizes[pos])
        if cur and cur_rows + sz > GPU_POOL_CHUNK:
            batches.append(cur)
            cur, cur_rows = [], 0
        cur.append((g, int(starts[pos]), int(ends[pos])))
        cur_rows += sz
    if cur:
        batches.append(cur)
    for batch in tqdm(batches, desc="same-formula-fp"):
        slices = []
        pool_parts = []
        offset = 0
        for g, st, en in batch:
            p_rows = index.members[int(index.offsets[g]) : int(index.offsets[g + 1])]
            pool_parts.append(p_rows)
            slices.append((g, st, en, offset, offset + len(p_rows), p_rows))
            offset += len(p_rows)
        all_rows = np.concatenate(pool_parts)
        gaps, sizes = graphs.gap_slices(all_rows)
        p_all = decode_gaps_gpu(gaps, sizes, 4096, device, dtype=torch.float16)
        p_bits_all = p_all.float().sum(dim=1)
        for g, st, en, p0, p1, p_rows in slices:
            q_pos = order[st:en]
            q_fps = torch.from_numpy(
                unpack_packed_fps(struct_fp_packed, q_pos).astype(np.float16)
            ).to(device)
            p_fps = p_all[p0:p1]
            p_bits = p_bits_all[p0:p1]
            p_k1 = pool_k1[p_rows]
            p_k2 = pool_k2[p_rows]
            p_f0 = pool_fold0[p_rows]
            q_train = struct_is_train[q_pos]
            picked = score_group_tanimoto(
                q_fps,
                p_fps,
                p_bits,
                struct_k1[q_pos],
                struct_k2[q_pos],
                p_k1,
                p_k2,
                q_train,
                p_f0,
                k_rivals,
                device,
            )
            n_doc = int(index.coconut[g])
            picked_doc = None
            if n_doc > 0 and q_train.any():
                picked_doc = score_group_tanimoto(
                    q_fps,
                    p_fps[:n_doc],
                    p_bits[:n_doc],
                    struct_k1[q_pos],
                    struct_k2[q_pos],
                    p_k1[:n_doc],
                    p_k2[:n_doc],
                    q_train,
                    p_f0[:n_doc],
                    k_doc,
                    device,
                )
            for local_i, global_i in enumerate(q_pos.tolist()):
                idx_row = picked[local_i]
                valid_idx = idx_row[idx_row >= 0]
                if len(valid_idx):
                    rivals_out[global_i] = p_rows[valid_idx].astype(np.int32)
                if picked_doc is not None and q_train[local_i]:
                    d_row = picked_doc[local_i]
                    d_valid = d_row[d_row >= 0]
                    if len(d_valid):
                        topups_out[global_i] = p_rows[d_valid].astype(np.int32)
        del p_all, p_bits_all
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rivals_out, topups_out


def sample_neighbor_pool(
    index: FormulaIndex,
    neighbor_groups: list[int],
    pool_fold0: np.ndarray,
    cap: int,
) -> np.ndarray:
    if not neighbor_groups:
        return np.zeros(0, np.int32)
    per_group = max(2, -(-cap // len(neighbor_groups)))
    chosen = []
    for g in neighbor_groups:
        start, stop = int(index.offsets[g]), int(index.offsets[g + 1])
        rows = index.members[start:stop]
        if len(rows) > per_group * 3:
            coco = int(index.coconut[g])
            head = rows[: min(coco, per_group)]
            rest_needed = per_group * 2 - len(head)
            if rest_needed > 0 and stop - start > len(head):
                tail = rows[len(head) :]
                stride = max(1, len(tail) // rest_needed)
                tail = tail[::stride][:rest_needed]
                rows = np.concatenate([head, tail])
            else:
                rows = head
        rows = rows[~pool_fold0[rows]]
        if len(rows):
            chosen.append(rows[:per_group])
    if not chosen:
        return np.zeros(0, np.int32)
    out = np.concatenate(chosen)
    if len(out) > cap:
        stride = max(1, len(out) // cap)
        out = out[::stride][:cap]
    return out.astype(np.int32)


def mine_wrong_formula_decoys(
    index: FormulaIndex,
    graphs: CompactGraphs,
    train_struct_pos: np.ndarray,
    struct_groups: np.ndarray,
    struct_k1: np.ndarray,
    struct_k2: np.ndarray,
    struct_fp_packed: np.ndarray,
    pool_k1: np.ndarray,
    pool_k2: np.ndarray,
    pool_fold0: np.ndarray,
    device: torch.device,
    k_wrong: int = WRONG_STORED_PER_KIND,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    shifts = np.uint64(ELEMENT_BITS) * np.arange(len(ELEMENTS), dtype=np.uint64)
    mask_bits = np.uint64((1 << ELEMENT_BITS) - 1)
    counts = ((index.heavy[:, None] >> shifts[None, :]) & mask_bits).astype(np.float64)
    masses = (
        index.hydrogens.astype(np.float64) * EXACT_MASSES[0]
        + counts @ EXACT_MASSES[1:]
    )
    mass_order = np.argsort(masses, kind="stable")
    sorted_masses = masses[mass_order]
    lookup = {
        (int(hv), int(hc)): g
        for g, (hv, hc) in enumerate(
            zip(index.heavy.tolist(), index.hydrogens.tolist(), strict=True)
        )
    }
    c_idx = ELEMENTS.index("C")
    o_idx = ELEMENTS.index("O")
    c_bit = int(1 << (ELEMENT_BITS * c_idx))
    o_bit = int(1 << (ELEMENT_BITS * o_idx))
    train_groups = struct_groups[train_struct_pos]
    order = np.argsort(train_groups, kind="stable")
    sorted_pos = train_struct_pos[order]
    sorted_g = train_groups[order]
    starts = np.flatnonzero(np.r_[True, sorted_g[1:] != sorted_g[:-1]])
    ends = np.r_[starts[1:], len(sorted_g)]
    unique_g = sorted_g[starts]
    ppm_pools: list[np.ndarray] = []
    adj_pools: list[np.ndarray] = []
    for pos, g in enumerate(tqdm(unique_g.tolist(), desc="wrong-formula-neighbors")):
        a_cap = min(MAX_ATOMS, int(bucket_width(int(index.atoms[g]))))
        m = masses[g]
        tol = WRONG_PPM * 1e-6 * m
        lo = int(np.searchsorted(sorted_masses, m - tol, "left"))
        hi = int(np.searchsorted(sorted_masses, m + tol, "right"))
        ppm_gs = [
            int(ng)
            for ng in mass_order[lo:hi].tolist()
            if ng != g and int(index.atoms[ng]) <= a_cap
        ]
        if len(ppm_gs) > 32:
            ppm_gs = sorted(ppm_gs, key=lambda ng: -int(index.coconut[ng]))[:32]
        ppm_pools.append(sample_neighbor_pool(index, ppm_gs, pool_fold0, WRONG_POOL_CAP))
        hv = int(index.heavy[g])
        hc = int(index.hydrogens[g])
        c_cnt = int((np.uint64(hv) >> shifts[c_idx]) & mask_bits)
        o_cnt = int((np.uint64(hv) >> shifts[o_idx]) & mask_bits)
        adj_keys = []
        if o_cnt < int(mask_bits):
            adj_keys.append((hv + o_bit, hc))
        if o_cnt > 0:
            adj_keys.append((hv - o_bit, hc))
        if c_cnt < int(mask_bits) and hc + 2 <= 255:
            adj_keys.append((hv + c_bit, hc + 2))
        if c_cnt > 0 and hc >= 2:
            adj_keys.append((hv - c_bit, hc - 2))
        adj_gs = [
            lookup[k]
            for k in adj_keys
            if k in lookup and int(index.atoms[lookup[k]]) <= a_cap
        ]
        adj_pools.append(sample_neighbor_pool(index, adj_gs, pool_fold0, WRONG_POOL_CAP))
    ppm_out: dict[int, np.ndarray] = {}
    adj_out: dict[int, np.ndarray] = {}

    def run_kind(pools: list[np.ndarray], target: dict[int, np.ndarray], desc: str):
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_rows = 0
        for idx_g, p_rows in enumerate(pools):
            if len(p_rows) == 0:
                continue
            if cur and cur_rows + len(p_rows) > GPU_POOL_CHUNK:
                batches.append(cur)
                cur, cur_rows = [], 0
            cur.append(idx_g)
            cur_rows += len(p_rows)
        if cur:
            batches.append(cur)
        for batch in tqdm(batches, desc=desc):
            parts = [pools[idx_g] for idx_g in batch]
            all_rows = np.concatenate(parts)
            gaps, sizes = graphs.gap_slices(all_rows)
            p_all = decode_gaps_gpu(gaps, sizes, 4096, device, dtype=torch.float16)
            p_bits_all = p_all.float().sum(dim=1)
            offset = 0
            for idx_g, p_rows in zip(batch, parts, strict=True):
                n_p = len(p_rows)
                p_fps = p_all[offset : offset + n_p]
                p_bits = p_bits_all[offset : offset + n_p]
                offset += n_p
                q_pos = sorted_pos[int(starts[idx_g]) : int(ends[idx_g])]
                q_fps = torch.from_numpy(
                    unpack_packed_fps(struct_fp_packed, q_pos).astype(np.float16)
                ).to(device)
                picked = score_group_tanimoto(
                    q_fps,
                    p_fps,
                    p_bits,
                    struct_k1[q_pos],
                    struct_k2[q_pos],
                    pool_k1[p_rows],
                    pool_k2[p_rows],
                    np.ones(len(q_pos), dtype=bool),
                    np.zeros(n_p, dtype=bool),
                    k_wrong,
                    device,
                )
                for local_i, global_i in enumerate(q_pos.tolist()):
                    idx_row = picked[local_i]
                    valid_idx = idx_row[idx_row >= 0]
                    if len(valid_idx):
                        target[global_i] = p_rows[valid_idx].astype(np.int32)
            del p_all, p_bits_all

    run_kind(ppm_pools, ppm_out, "wrong-ppm-fp")
    run_kind(adj_pools, adj_out, "wrong-adj-fp")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ppm_out, adj_out


def write_multi_source_spectra(
    spectra_frame: pl.DataFrame, output: Path
) -> dict[tuple[str, str], tuple[int, int]]:
    sources = {
        0: (
            np.load(SPECTRA_STORE / "mzs.npy", mmap_mode="r"),
            np.load(SPECTRA_STORE / "intensities.npy", mmap_mode="r"),
        ),
        1: (
            np.load(MULTIPLEX_STORE / "mzs.npy", mmap_mode="r"),
            np.load(MULTIPLEX_STORE / "intensities.npy", mmap_mode="r"),
        ),
        2: (
            np.load(BANK_EXTRA_STORE / "mzs.npy", mmap_mode="r"),
            np.load(BANK_EXTRA_STORE / "intensities.npy", mmap_mode="r"),
        ),
    }
    folder = output / "spectra"
    folder.mkdir(parents=True, exist_ok=True)
    n = spectra_frame.height
    mzs_out = np.empty((n, 100), dtype=np.float32)
    ints_out = np.empty((n, 100), dtype=np.float32)
    src_ids = spectra_frame["src_id"].to_numpy()
    src_rows = spectra_frame["row"].to_numpy()
    for sid, (mzs_src, ints_src) in sources.items():
        positions = np.flatnonzero(src_ids == sid)
        if len(positions) == 0:
            continue
        chunk = 200_000
        for start in tqdm(range(0, len(positions), chunk), desc=f"copy-spectra-{sid}"):
            stop = min(start + chunk, len(positions))
            dst = positions[start:stop]
            sel = src_rows[dst]
            mzs_out[dst] = mzs_src[sel]
            ints_out[dst] = ints_src[sel]
    np.save(folder / "mzs.npy", mzs_out)
    np.save(folder / "intensities.npy", ints_out)
    np.save(
        folder / "precursors.npy",
        np.nan_to_num(spectra_frame["precursor_mz"].to_numpy().astype(np.float32)),
    )
    np.save(
        folder / "adducts.npy", spectra_frame["adduct_id"].to_numpy().astype(np.int8)
    )
    np.save(
        folder / "energies.npy", spectra_frame["energy"].to_numpy().astype(np.float32)
    )
    np.save(
        folder / "spans.npy", spectra_frame["energy_span"].to_numpy().astype(np.float32)
    )
    spans = (
        spectra_frame.select("key", "item_lib")
        .with_row_index("pos")
        .group_by(["key", "item_lib"], maintain_order=True)
        .agg(
            start=pl.col("pos").min().cast(pl.Int64),
            stop=pl.col("pos").max().cast(pl.Int64),
            count=pl.len().cast(pl.Int32),
        )
    )
    assert bool(((spans["stop"] - spans["start"] + 1) == spans["count"]).all())
    return {
        (str(k), str(lib)): (int(st), int(cnt))
        for k, lib, st, _, cnt in spans.iter_rows()
    }


def rival_similarity(directory: Path) -> dict:
    items = pl.read_parquet(directory / ITEMS, columns=["split", "truth", "rivals"])
    items = items.filter(pl.col("split") == "train").sample(
        min(SIMILARITY_ITEMS, items.height), seed=0
    )
    smiles = TextColumn(
        pl.read_parquet(directory / STRUCTURES, columns=["smiles"])["smiles"]
    )

    def fingerprint(ident: int):
        molecule = Chem.MolFromSmiles(smiles[ident])
        return None if molecule is None else FINGERPRINT.GetFingerprint(molecule)

    highest, average = [], []
    for truth, rivals in items.select("truth", "rivals").iter_rows():
        reference = fingerprint(truth)
        others = [fingerprint(r) for r in rivals[:DECOYS]]
        others = [o for o in others if o is not None]
        if reference is None or not others:
            continue
        values = DataStructs.BulkTanimotoSimilarity(reference, others)
        highest.append(max(values))
        average.append(float(np.mean(values)))
    return {
        "items": len(highest),
        "rivals": DECOYS,
        "median_max_tanimoto": float(np.median(highest)),
        "median_mean_tanimoto": float(np.median(average)),
    }


def prepare_contrastive(
    output: Path, device: torch.device, val_fold: int = 0
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    bench = bench_keys()
    held_fold = fold_keys(val_fold)
    excluded = bench | held_fold
    pl.DataFrame({"key": sorted(excluded)}).write_parquet(output / EXCLUDED_FILE)

    roles = (
        pl.read_parquet(
            ROLES_PATH,
            columns=[
                "structure",
                "metric_key",
                "smiles",
                "hash_fold",
                "coconut",
                "documented",
                "raw_keys",
                "source",
            ],
        )
        .filter(pl.col("source") == "labelled")
        .with_columns(key=short_keys(pl.col("metric_key")))
        .sort("structure")
    )
    raw_keys_list = roles["raw_keys"].to_list()
    keys_list = roles["key"].to_list()
    folds = roles["hash_fold"].to_numpy()
    raw_train_keys = {k for k, f in zip(keys_list, folds, strict=True) if f != val_fold}

    def any_in(key: str, raw: list[str] | None, blocked: set[str]) -> bool:
        if key in blocked:
            return True
        if raw:
            for item in raw:
                if item and item[:KEY_LENGTH] in blocked:
                    return True
        return False

    keep_struct = np.zeros(roles.height, dtype=bool)
    is_train_struct = np.zeros(roles.height, dtype=bool)
    labelled_blocked_train: set[int] = set()
    blocked_extra_keys: set[str] = set()
    role_struct_ids = roles["structure"].to_numpy()
    for i, (sid, key, raw, fold) in enumerate(
        zip(
            role_struct_ids.tolist(),
            keys_list,
            raw_keys_list,
            folds.tolist(),
            strict=True,
        )
    ):
        if fold != val_fold:
            if not any_in(key, raw, excluded):
                keep_struct[i] = True
                is_train_struct[i] = True
            else:
                labelled_blocked_train.add(sid)
                blocked_extra_keys.add(key)
        else:
            labelled_blocked_train.add(sid)
            blocked_extra_keys.add(key)
            if not any_in(key, raw, bench):
                keep_struct[i] = True

    smiles_all = roles["smiles"].to_list()
    kept_positions = np.flatnonzero(keep_struct)
    kept_smiles = [smiles_all[i] for i in kept_positions.tolist()]
    cleavable_atoms = parallel_cleavable_atoms(kept_smiles)
    valid_local = cleavable_atoms >= MIN_ATOMS
    kept_positions = kept_positions[valid_local]
    lab_atoms = cleavable_atoms[valid_local]

    lab_ids = role_struct_ids[kept_positions]
    lab_is_train = is_train_struct[kept_positions]
    lab_keys = [keys_list[i] for i in kept_positions.tolist()]
    lab_smiles = [smiles_all[i] for i in kept_positions.tolist()]
    lab_coconut = roles["coconut"].to_numpy()[kept_positions].astype(bool)
    lab_documented = roles["documented"].to_numpy()[kept_positions].astype(bool)
    lab_forms = np.load(STRUCTURES_STORE / "formulas.npy")[lab_ids]
    lab_fps = np.load(STRUCTURES_STORE / "fingerprints.npy")[lab_ids]
    lab_key_set = set(lab_keys)

    excluded_extra = excluded | blocked_extra_keys
    excluded_list = sorted(excluded_extra)
    blocked_sid_list = sorted(labelled_blocked_train)

    be_sp = (
        pl.read_parquet(
            BANK_EXTRA_STORE / "spectra.parquet",
            columns=[
                "row",
                "count",
                "source",
                "structure",
                "metric_key",
                "precursor_mz",
                "adduct_id",
                "energy",
                "energy_span",
            ],
        )
        .filter((pl.col("source") != "multiplex") & (pl.col("count") > 0))
        .with_columns(
            key=short_keys(pl.col("metric_key")),
            src_id=pl.lit(2, dtype=pl.Int8),
            item_lib=pl.lit("extra_") + pl.col("source"),
        )
        .filter(
            ~pl.col("key").is_in(excluded_list)
            & ~(
                (pl.col("structure") < LABELLED_COUNT)
                & pl.col("structure").is_in(blocked_sid_list)
            )
        )
    )
    mp_sp = (
        pl.read_parquet(
            MULTIPLEX_STORE / "spectra.parquet",
            columns=[
                "row",
                "count",
                "structure",
                "metric_key",
                "precursor_mz",
                "adduct_id",
                "energy",
                "energy_span",
                "isomer_free",
            ],
        )
        .filter(pl.col("isomer_free") & (pl.col("count") > 0))
        .with_columns(
            key=short_keys(pl.col("metric_key")),
            src_id=pl.lit(1, dtype=pl.Int8),
            item_lib=pl.lit("multiplex_isomer_free"),
        )
        .filter(
            ~pl.col("key").is_in(excluded_list)
            & ~(
                (pl.col("structure") < LABELLED_COUNT)
                & pl.col("structure").is_in(blocked_sid_list)
            )
        )
    )

    extra_keys: list[str] = []
    extra_smiles: list[str] = []
    extra_coconut: list[bool] = []
    extra_documented: list[bool] = []
    extra_forms_list: list[np.ndarray] = []
    extra_fps_list: list[np.ndarray] = []
    seen_struct_keys = set(lab_key_set)

    be_hi_ids = sorted(
        be_sp.filter(pl.col("structure") >= LABELLED_COUNT)["structure"]
        .unique()
        .to_list()
    )
    if be_hi_ids:
        be_st = pl.read_parquet(
            BANK_EXTRA_STORE / "structures.parquet",
            columns=[
                "structure",
                "metric_key",
                "smiles",
                "coconut",
                "substances",
                "articles",
            ],
        )
        be_forms_all = np.load(BANK_EXTRA_STORE / "formulas.npy", mmap_mode="r")
        be_fps_all = np.load(BANK_EXTRA_STORE / "fingerprints.npy", mmap_mode="r")
        be_locs = np.array([s - LABELLED_COUNT for s in be_hi_ids], dtype=np.int64)
        be_sub = be_st[be_locs]
        assert np.array_equal(
            be_sub["structure"].to_numpy(), np.asarray(be_hi_ids, dtype=np.int64)
        )
        keep_be_locs = []
        for idx_r, row in enumerate(be_sub.iter_rows(named=True)):
            k = str(row["metric_key"])[:KEY_LENGTH]
            if k in excluded_extra or k in seen_struct_keys:
                continue
            seen_struct_keys.add(k)
            extra_keys.append(k)
            extra_smiles.append(str(row["smiles"]))
            coco = float(row["coconut"] or 0.0) > 0.0
            sub = float(row["substances"] or 0.0) >= SUBSTANCES_MIN
            art = float(row["articles"] or 0.0) > 0.0
            extra_coconut.append(coco)
            extra_documented.append(coco or sub or art)
            keep_be_locs.append(int(be_locs[idx_r]))
        if keep_be_locs:
            extra_forms_list.append(np.array(be_forms_all[keep_be_locs]))
            extra_fps_list.append(np.array(be_fps_all[keep_be_locs]))

    mp_hi_ids = sorted(
        mp_sp.filter(pl.col("structure") >= LABELLED_COUNT)["structure"]
        .unique()
        .to_list()
    )
    if mp_hi_ids:
        mp_st = pl.read_parquet(
            MULTIPLEX_STORE / "structures" / "structures.parquet",
            columns=["structure", "metric_key", "smiles"],
        )
        mp_forms_all = np.load(
            MULTIPLEX_STORE / "structures" / "formulas.npy", mmap_mode="r"
        )
        mp_fps_all = np.load(
            MULTIPLEX_STORE / "structures" / "fingerprints.npy", mmap_mode="r"
        )
        mp_locs = np.array([s - LABELLED_COUNT for s in mp_hi_ids], dtype=np.int64)
        mp_sub = mp_st[mp_locs]
        assert np.array_equal(
            mp_sub["structure"].to_numpy(), np.asarray(mp_locs, dtype=np.int64)
        )
        keep_mp_locs = []
        for idx_r, row in enumerate(mp_sub.iter_rows(named=True)):
            k = str(row["metric_key"])[:KEY_LENGTH]
            if k in excluded_extra or k in seen_struct_keys:
                continue
            seen_struct_keys.add(k)
            extra_keys.append(k)
            extra_smiles.append(str(row["smiles"]))
            extra_coconut.append(False)
            extra_documented.append(False)
            keep_mp_locs.append(int(mp_locs[idx_r]))
        if keep_mp_locs:
            extra_forms_list.append(np.array(mp_forms_all[keep_mp_locs]))
            extra_fps_list.append(np.array(mp_fps_all[keep_mp_locs]))

    extra_atoms, extra_ik14 = parallel_cleavable_and_ik14(extra_smiles)
    extra_valid = np.array(
        [
            (a >= MIN_ATOMS) and (ik not in excluded)
            for a, ik in zip(extra_atoms.tolist(), extra_ik14, strict=True)
        ],
        dtype=bool,
    )
    if len(extra_keys) > 0 and extra_valid.any():
        extra_forms = np.concatenate(extra_forms_list, axis=0)[extra_valid]
        extra_fps = np.concatenate(extra_fps_list, axis=0)[extra_valid]
        struct_keys = lab_keys + [
            k for k, ok in zip(extra_keys, extra_valid.tolist(), strict=True) if ok
        ]
        struct_smiles = lab_smiles + [
            s for s, ok in zip(extra_smiles, extra_valid.tolist(), strict=True) if ok
        ]
        struct_is_train = np.concatenate(
            [lab_is_train, np.ones(int(extra_valid.sum()), dtype=bool)]
        )
        struct_coconut = np.concatenate(
            [lab_coconut, np.array(extra_coconut, dtype=bool)[extra_valid]]
        )
        struct_documented = np.concatenate(
            [lab_documented, np.array(extra_documented, dtype=bool)[extra_valid]]
        )
        kept_atoms = np.concatenate([lab_atoms, extra_atoms[extra_valid]])
        forms = np.concatenate([lab_forms, extra_forms], axis=0)
        struct_fp_packed = np.concatenate([lab_fps, extra_fps], axis=0)
    else:
        struct_keys = lab_keys
        struct_smiles = lab_smiles
        struct_is_train = lab_is_train
        struct_coconut = lab_coconut
        struct_documented = lab_documented
        kept_atoms = lab_atoms
        forms = lab_forms
        struct_fp_packed = lab_fps
    del lab_forms, lab_fps, extra_forms_list, extra_fps_list

    shifts = np.uint64(ELEMENT_BITS) * np.arange(len(ELEMENTS), dtype=np.uint64)
    struct_h = forms[:, 0].astype(np.int64)
    struct_heavy = (forms[:, 1:].astype(np.uint64) << shifts[None, :]).sum(axis=1)
    del forms

    pool_keys_df = pl.read_parquet(STORE / "keys.parquet", columns=["k1", "k2"])
    pool_k1 = pool_keys_df["k1"].to_numpy()
    pool_k2 = pool_keys_df["k2"].to_numpy()
    sample_dec = decode_keys(pool_k1[:32], pool_k2[:32])
    sample_re = key_codes(pl.Series(sample_dec, dtype=pl.String))
    assert np.array_equal(sample_re["k1"].to_numpy(), pool_k1[:32])
    assert np.array_equal(sample_re["k2"].to_numpy(), pool_k2[:32])
    pool_bench_mask = excluded_mask(pool_keys_df, bench).to_numpy()
    pool_fold0_mask = excluded_mask(pool_keys_df, held_fold).to_numpy()
    del pool_keys_df

    pool_documented = load_pool_documented()
    index = build_formula_index(STORE, pool_documented, pool_bench_mask, device)
    lookup = {
        (int(hv), int(hc)): g
        for g, (hv, hc) in enumerate(
            zip(index.heavy.tolist(), index.hydrogens.tolist(), strict=True)
        )
    }
    struct_groups = np.array(
        [
            lookup.get((int(hv), int(hc)), -1)
            for hv, hc in zip(struct_heavy.tolist(), struct_h.tolist(), strict=True)
        ],
        dtype=np.int64,
    )
    in_index = struct_groups >= 0
    struct_is_train = struct_is_train[in_index]
    struct_keys = [
        k for k, ok in zip(struct_keys, in_index.tolist(), strict=True) if ok
    ]
    struct_smiles = [
        s for s, ok in zip(struct_smiles, in_index.tolist(), strict=True) if ok
    ]
    struct_coconut = struct_coconut[in_index]
    struct_documented = struct_documented[in_index]
    kept_atoms = kept_atoms[in_index]
    struct_groups = struct_groups[in_index]
    struct_fp_packed = struct_fp_packed[in_index]

    s_codes = key_codes(pl.Series(struct_keys, dtype=pl.String))
    struct_k1 = s_codes["k1"].to_numpy()
    struct_k2 = s_codes["k2"].to_numpy()

    spec_cols = [
        "src_id",
        "row",
        "key",
        "item_lib",
        "precursor_mz",
        "adduct_id",
        "energy",
        "energy_span",
    ]
    lab_meta = pl.DataFrame(
        {
            "structure": lab_ids,
            "key": lab_keys,
            "is_train": lab_is_train,
        }
    )
    lab_spectra = (
        pl.read_parquet(
            SPECTRA_STORE / "spectra.parquet",
            columns=[
                "row",
                "count",
                "normalized_smiles",
                "ingest_lib",
                "precursor_mz",
                "adduct_id",
                "energy",
                "energy_span",
            ],
        )
        .filter(pl.col("count") > 0)
        .join(
            pl.read_parquet(STRUCTURES_STORE / "labels.parquet"),
            on="normalized_smiles",
            how="inner",
        )
        .join(lab_meta, on="structure", how="inner")
        .filter(pl.col("is_train") | (pl.col("ingest_lib") != E180))
        .with_columns(
            src_id=pl.lit(0, dtype=pl.Int8),
            item_lib=pl.when(pl.col("is_train"))
            .then(pl.col("ingest_lib"))
            .otherwise(pl.lit("validation")),
        )
        .select(spec_cols)
    )
    train_key_set = {
        k for k, tr in zip(struct_keys, struct_is_train.tolist(), strict=True) if tr
    }
    train_key_list = sorted(train_key_set)
    extra_spectra = pl.concat(
        [
            mp_sp.select(spec_cols).filter(pl.col("key").is_in(train_key_list)),
            be_sp.select(spec_cols).filter(pl.col("key").is_in(train_key_list)),
        ]
    )
    valid_key_list = struct_keys
    spectra = pl.concat(
        [
            lab_spectra.filter(pl.col("key").is_in(valid_key_list)),
            extra_spectra,
        ]
    )
    del lab_spectra, extra_spectra, mp_sp, be_sp

    active_keys = set(spectra["key"].unique().to_list())
    active_mask = np.array([k in active_keys for k in struct_keys], dtype=bool)
    struct_is_train = struct_is_train[active_mask]
    struct_keys = [
        k for k, ok in zip(struct_keys, active_mask.tolist(), strict=True) if ok
    ]
    struct_smiles = [
        s for s, ok in zip(struct_smiles, active_mask.tolist(), strict=True) if ok
    ]
    struct_coconut = struct_coconut[active_mask]
    struct_documented = struct_documented[active_mask]
    kept_atoms = kept_atoms[active_mask]
    struct_groups = struct_groups[active_mask]
    struct_k1 = struct_k1[active_mask]
    struct_k2 = struct_k2[active_mask]
    struct_fp_packed = struct_fp_packed[active_mask]

    graphs = CompactGraphs(STORE, 4096)

    rivals_pool, topups_pool = mine_same_formula_rivals(
        index,
        graphs,
        struct_groups,
        struct_is_train,
        struct_k1,
        struct_k2,
        struct_fp_packed,
        pool_k1,
        pool_k2,
        pool_fold0_mask,
        device,
    )

    val_candidates = []
    for pos in range(len(struct_keys)):
        if not struct_is_train[pos] and len(rivals_pool[pos]) >= DECOYS:
            val_candidates.append(pos)
    val_df = (
        pl.DataFrame(
            {
                "pos": val_candidates,
                "key": [struct_keys[p] for p in val_candidates],
                "coconut": [bool(struct_coconut[p]) for p in val_candidates],
            }
        )
        .with_columns(order=pl.col("key").hash(VALIDATION_PER_KIND))
        .sort("order")
        .unique("key", keep="first", maintain_order=True)
    )
    picked_val = pl.concat(
        [
            val_df.filter(pl.col("coconut")).head(VALIDATION_PER_KIND + 64),
            val_df.filter(~pl.col("coconut")).head(VALIDATION_PER_KIND + 64),
        ]
    )["pos"].to_list()
    picked_val_order = {struct_keys[pos]: rank for rank, pos in enumerate(picked_val)}
    picked_val_set = set(picked_val)

    train_pos = np.array(
        [
            pos
            for pos in range(len(struct_keys))
            if struct_is_train[pos] and len(rivals_pool[pos]) >= MIN_DECOYS
        ],
        dtype=np.int64,
    )
    ppm_pool, adj_pool = mine_wrong_formula_decoys(
        index,
        graphs,
        train_pos,
        struct_groups,
        struct_k1,
        struct_k2,
        struct_fp_packed,
        pool_k1,
        pool_k2,
        pool_fold0_mask,
        device,
    )

    keep_pos_list = sorted(set(train_pos.tolist()) | picked_val_set)
    selected_pool_rows: set[int] = set()
    for pos in keep_pos_list:
        selected_pool_rows.update(rivals_pool[pos].tolist())
        selected_pool_rows.update(topups_pool[pos].tolist())
        if pos in ppm_pool:
            selected_pool_rows.update(ppm_pool[pos].tolist())
        if pos in adj_pool:
            selected_pool_rows.update(adj_pool[pos].tolist())
    unique_pool = np.array(sorted(selected_pool_rows), dtype=np.int32)
    pool_keys_list = decode_keys(pool_k1[unique_pool], pool_k2[unique_pool])
    pool_doc_flags = pool_documented[unique_pool].copy()
    del (
        index,
        pool_k1,
        pool_k2,
        pool_fold0_mask,
        pool_documented,
        pool_bench_mask,
        struct_fp_packed,
    )
    gc.collect()
    pool_smiles_list = parallel_pool_smiles(graphs, unique_pool)
    del graphs
    gc.collect()

    table_keys: dict[str, int] = {}
    table_smiles: list[str] = []
    table_doc: list[bool] = []

    def add_struct(key: str, smi: str, doc: bool) -> int:
        found = table_keys.get(key)
        if found is None:
            found = len(table_smiles)
            table_keys[key] = found
            table_smiles.append(smi)
            table_doc.append(doc)
        elif doc:
            table_doc[found] = True
        return found

    truth_table_id: dict[int, int] = {}
    for pos in keep_pos_list:
        truth_table_id[pos] = add_struct(
            struct_keys[pos],
            struct_smiles[pos],
            bool(struct_documented[pos] or struct_coconut[pos]),
        )

    pool_to_table: dict[int, int] = {}
    for row_id, key, smi, is_doc in zip(
        unique_pool.tolist(),
        pool_keys_list,
        pool_smiles_list,
        pool_doc_flags.tolist(),
        strict=True,
    ):
        if smi:
            pool_to_table[row_id] = add_struct(key, smi, bool(is_doc))

    table_keys_arr = list(table_keys.keys())

    def map_pool(rows: np.ndarray, own_id: int, blocked: set[str]) -> list[int]:
        out = []
        seen = {own_id}
        for r in rows.tolist():
            tid = pool_to_table.get(r)
            if tid is None or tid in seen:
                continue
            if table_keys_arr[tid] in blocked:
                continue
            seen.add(tid)
            out.append(tid)
        return out

    key_to_pos = {struct_keys[p]: p for p in keep_pos_list}
    keep_keys = pl.Series(sorted(key_to_pos.keys()), dtype=pl.String)
    spectra = (
        spectra.filter(pl.col("key").is_in(keep_keys))
        .sort(["key", "item_lib", "src_id", "row"])
    )
    span_map = write_multi_source_spectra(spectra, output)

    item_rows = []
    train_decoy_ids: set[int] = set()
    val_decoy_ids: set[int] = set()
    for (key, lib), (sp_start, sp_count) in span_map.items():
        pos = key_to_pos[key]
        is_train = bool(struct_is_train[pos])
        tid = truth_table_id[pos]
        blocked = excluded if is_train else bench
        rivals = map_pool(rivals_pool[pos], tid, blocked)
        topups = map_pool(topups_pool[pos], tid, blocked)
        if is_train:
            if len(rivals) + len(topups) < MIN_DECOYS:
                continue
            ppm = map_pool(ppm_pool.get(pos, np.zeros(0, np.int32)), tid, blocked)
            adj = map_pool(adj_pool.get(pos, np.zeros(0, np.int32)), tid, blocked)
            train_decoy_ids.update(rivals)
            train_decoy_ids.update(topups)
            train_decoy_ids.update(ppm)
            train_decoy_ids.update(adj)
        else:
            if len(rivals) < DECOYS:
                continue
            ppm, adj = [], []
            val_decoy_ids.update(rivals[:DECOYS])
        item_rows.append(
            {
                "split": "train" if is_train else "validation",
                "structure": int(pos),
                "metric_key": key,
                "library": lib,
                "coconut": bool(struct_coconut[pos]),
                "truth": tid,
                "rivals": rivals,
                "topups": topups,
                "wrong_ppm": ppm,
                "wrong_adj": adj,
                "atoms": int(kept_atoms[pos]),
                "spectra_start": sp_start,
                "spectra_count": sp_count,
            }
        )

    items = pl.DataFrame(
        item_rows,
        schema={
            "split": pl.String,
            "structure": pl.Int32,
            "metric_key": pl.String,
            "library": pl.String,
            "coconut": pl.Boolean,
            "truth": pl.Int32,
            "rivals": pl.List(pl.Int32),
            "topups": pl.List(pl.Int32),
            "wrong_ppm": pl.List(pl.Int32),
            "wrong_adj": pl.List(pl.Int32),
            "atoms": pl.Int16,
            "spectra_start": pl.Int64,
            "spectra_count": pl.Int32,
        },
    )
    train_items = items.filter(pl.col("split") == "train")
    train_weights = train_items.select(
        (1.0 / pl.len().over("metric_key"))
        * pl.when(pl.col("library").is_in([E180, "extra_e180_replay"]))
        .then(E180_WEIGHT_V2)
        .otherwise(1.0)
        * pl.when(pl.col("coconut")).then(COCONUT_WEIGHT_V2).otherwise(1.0)
    ).to_series()
    val_items = (
        items.filter(pl.col("split") == "validation")
        .with_columns(
            val_order=pl.col("metric_key").replace_strict(
                picked_val_order,
                default=10**9,
            )
        )
        .sort("val_order")
        .drop("val_order")
    )
    val_items = pl.concat(
        [
            val_items.filter(pl.col("coconut")).head(VALIDATION_PER_KIND),
            val_items.filter(~pl.col("coconut")).head(VALIDATION_PER_KIND),
        ]
    )
    assert val_items.height == 2 * VALIDATION_PER_KIND
    assert int(val_items["coconut"].sum()) == VALIDATION_PER_KIND
    items = pl.concat(
        [
            train_items.with_columns(weight=train_weights),
            val_items.with_columns(weight=pl.lit(0.0)),
        ]
    )

    items.write_parquet(output / ITEMS)
    pl.DataFrame(
        {
            "key": table_keys_arr,
            "smiles": table_smiles,
            "documented": table_doc,
        }
    ).write_parquet(output / STRUCTURES)

    train_truth_keys = set(train_items["metric_key"].to_list())
    train_decoy_keys = {table_keys_arr[i] for i in train_decoy_ids}
    val_truth_keys = set(val_items["metric_key"].to_list())
    val_decoy_keys = {table_keys_arr[i] for i in val_decoy_ids}

    bench_sets = {
        f"fold{val_fold}": held_fold,
        "bench-ood": set(
            pl.read_parquet(BENCH_KEYS, columns=["ik14"])["ik14"].to_list()
        ),
        **{
            path.parent.name: set(
                pl.read_parquet(path)
                .select(short_keys(pl.col("metric_key")))
                .to_series()
                .drop_nulls()
            )
            for path in BENCHES
        },
    }
    truth_overlap = overlap_report(train_truth_keys, bench_sets)
    decoy_overlap = overlap_report(train_decoy_keys, bench_sets)
    for name, report in truth_overlap.items():
        assert report["train_overlap"] == 0, f"train truth overlap with {name}"
    for name, report in decoy_overlap.items():
        assert report["train_overlap"] == 0, f"train decoy overlap with {name}"
    assert len(val_truth_keys & bench) == 0, "val truth overlap with bench"
    assert len(val_decoy_keys & bench) == 0, "val decoy overlap with bench"

    source_counts = {
        str(lib): int(cnt)
        for lib, cnt in train_items.group_by("library")
        .len()
        .sort("len", descending=True)
        .iter_rows()
    }
    manifest = {
        "train_items": int(train_items.height),
        "train_keys": len(train_truth_keys),
        "train_items_by_library": source_counts,
        "validation_items": int(val_items.height),
        "validation_coconut": int(val_items["coconut"].sum()),
        "structures": len(table_smiles),
        "structures_documented": int(sum(table_doc)),
        "topups_coverage": float((train_items["topups"].list.len() > 0).mean()),
        "topups_median": float(train_items["topups"].list.len().median()),
        "wrong_ppm_coverage": float(
            (train_items["wrong_ppm"].list.len() > 0).mean()
        ),
        "wrong_adj_coverage": float(
            (train_items["wrong_adj"].list.len() > 0).mean()
        ),
        "overlap_before_exclusion": overlap_report(raw_train_keys, bench_sets),
        "overlap_train_truths": truth_overlap,
        "overlap_train_decoys": decoy_overlap,
        "val_bench_overlap": {
            "truths": len(val_truth_keys & bench),
            "decoys": len(val_decoy_keys & bench),
        },
        "inputs": {
            "spectra": str(SPECTRA_STORE),
            "multiplex": str(MULTIPLEX_STORE),
            "bank_extra": str(BANK_EXTRA_STORE),
            "structures": str(STRUCTURES_STORE),
            "roles": str(ROLES_PATH),
            "pool": str(STORE),
            "coconut": str(STORE_COCONUT),
            "substances": str(STORE_SUBSTANCES),
            "articles": str(STORE_ARTICLES),
        },
        "rival_similarity": rival_similarity(output),
    }
    (output / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")


def prepare_contrastive_folds(
    shared_dir: Path, folds: tuple[int, ...], device: torch.device
) -> dict[int, Path]:
    shared_dir.mkdir(parents=True, exist_ok=False)
    bench = bench_keys()
    held_by_fold = {f: fold_keys(f) for f in folds}

    def any_in(key: str, raw: list[str] | None, blocked: set[str]) -> bool:
        if key in blocked:
            return True
        if raw:
            for item in raw:
                if item and item[:KEY_LENGTH] in blocked:
                    return True
        return False

    roles = (
        pl.read_parquet(
            ROLES_PATH,
            columns=[
                "structure",
                "metric_key",
                "smiles",
                "hash_fold",
                "coconut",
                "documented",
                "raw_keys",
                "source",
            ],
        )
        .filter(pl.col("source") == "labelled")
        .with_columns(key=short_keys(pl.col("metric_key")))
        .sort("structure")
    )
    raw_keys_list = roles["raw_keys"].to_list()
    keys_list = roles["key"].to_list()
    folds_arr = roles["hash_fold"].to_numpy()
    role_struct_ids = roles["structure"].to_numpy()

    keep_struct = np.zeros(roles.height, dtype=bool)
    bench_blocked_sids: set[int] = set()
    bench_blocked_keys: set[str] = set()
    for i, (sid, key, raw) in enumerate(
        zip(role_struct_ids.tolist(), keys_list, raw_keys_list, strict=True)
    ):
        if not any_in(key, raw, bench):
            keep_struct[i] = True
        else:
            bench_blocked_sids.add(sid)
            bench_blocked_keys.add(key)

    smiles_all = roles["smiles"].to_list()
    kept_positions = np.flatnonzero(keep_struct)
    kept_smiles = [smiles_all[i] for i in kept_positions.tolist()]
    cleavable_atoms = parallel_cleavable_atoms(kept_smiles)
    valid_local = cleavable_atoms >= MIN_ATOMS
    kept_positions = kept_positions[valid_local]
    lab_atoms = cleavable_atoms[valid_local]

    lab_ids = role_struct_ids[kept_positions]
    lab_folds = folds_arr[kept_positions].astype(np.int8)
    lab_keys = [keys_list[i] for i in kept_positions.tolist()]
    lab_raw_keys = [raw_keys_list[i] for i in kept_positions.tolist()]
    lab_smiles = [smiles_all[i] for i in kept_positions.tolist()]
    lab_coconut = roles["coconut"].to_numpy()[kept_positions].astype(bool)
    lab_documented = roles["documented"].to_numpy()[kept_positions].astype(bool)
    lab_forms = np.load(STRUCTURES_STORE / "formulas.npy")[lab_ids]
    lab_fps = np.load(STRUCTURES_STORE / "fingerprints.npy")[lab_ids]
    lab_key_set = set(lab_keys)

    excluded_bench_list = sorted(bench | bench_blocked_keys)
    blocked_bench_sid_list = sorted(bench_blocked_sids)

    be_sp = (
        pl.read_parquet(
            BANK_EXTRA_STORE / "spectra.parquet",
            columns=[
                "row",
                "count",
                "source",
                "structure",
                "metric_key",
                "precursor_mz",
                "adduct_id",
                "energy",
                "energy_span",
            ],
        )
        .filter((pl.col("source") != "multiplex") & (pl.col("count") > 0))
        .with_columns(
            key=short_keys(pl.col("metric_key")),
            src_id=pl.lit(2, dtype=pl.Int8),
            item_lib=pl.lit("extra_") + pl.col("source"),
        )
        .filter(
            ~pl.col("key").is_in(excluded_bench_list)
            & ~(
                (pl.col("structure") < LABELLED_COUNT)
                & pl.col("structure").is_in(blocked_bench_sid_list)
            )
        )
    )
    mp_sp = (
        pl.read_parquet(
            MULTIPLEX_STORE / "spectra.parquet",
            columns=[
                "row",
                "count",
                "structure",
                "metric_key",
                "precursor_mz",
                "adduct_id",
                "energy",
                "energy_span",
                "isomer_free",
            ],
        )
        .filter(pl.col("isomer_free") & (pl.col("count") > 0))
        .with_columns(
            key=short_keys(pl.col("metric_key")),
            src_id=pl.lit(1, dtype=pl.Int8),
            item_lib=pl.lit("multiplex_isomer_free"),
        )
        .filter(
            ~pl.col("key").is_in(excluded_bench_list)
            & ~(
                (pl.col("structure") < LABELLED_COUNT)
                & pl.col("structure").is_in(blocked_bench_sid_list)
            )
        )
    )

    extra_keys: list[str] = []
    extra_smiles: list[str] = []
    extra_coconut: list[bool] = []
    extra_documented: list[bool] = []
    extra_forms_list: list[np.ndarray] = []
    extra_fps_list: list[np.ndarray] = []
    seen_struct_keys = set(lab_key_set)
    bench_extra = bench | bench_blocked_keys

    be_hi_ids = sorted(
        be_sp.filter(pl.col("structure") >= LABELLED_COUNT)["structure"]
        .unique()
        .to_list()
    )
    if be_hi_ids:
        be_st = pl.read_parquet(
            BANK_EXTRA_STORE / "structures.parquet",
            columns=[
                "structure",
                "metric_key",
                "smiles",
                "coconut",
                "substances",
                "articles",
            ],
        )
        be_forms_all = np.load(BANK_EXTRA_STORE / "formulas.npy", mmap_mode="r")
        be_fps_all = np.load(BANK_EXTRA_STORE / "fingerprints.npy", mmap_mode="r")
        be_locs = np.array([s - LABELLED_COUNT for s in be_hi_ids], dtype=np.int64)
        be_sub = be_st[be_locs]
        assert np.array_equal(
            be_sub["structure"].to_numpy(), np.asarray(be_hi_ids, dtype=np.int64)
        )
        keep_be_locs = []
        for idx_r, row in enumerate(be_sub.iter_rows(named=True)):
            k = str(row["metric_key"])[:KEY_LENGTH]
            if k in bench_extra or k in seen_struct_keys:
                continue
            seen_struct_keys.add(k)
            extra_keys.append(k)
            extra_smiles.append(str(row["smiles"]))
            coco = float(row["coconut"] or 0.0) > 0.0
            sub = float(row["substances"] or 0.0) >= SUBSTANCES_MIN
            art = float(row["articles"] or 0.0) > 0.0
            extra_coconut.append(coco)
            extra_documented.append(coco or sub or art)
            keep_be_locs.append(int(be_locs[idx_r]))
        if keep_be_locs:
            extra_forms_list.append(np.array(be_forms_all[keep_be_locs]))
            extra_fps_list.append(np.array(be_fps_all[keep_be_locs]))

    mp_hi_ids = sorted(
        mp_sp.filter(pl.col("structure") >= LABELLED_COUNT)["structure"]
        .unique()
        .to_list()
    )
    if mp_hi_ids:
        mp_st = pl.read_parquet(
            MULTIPLEX_STORE / "structures" / "structures.parquet",
            columns=["structure", "metric_key", "smiles"],
        )
        mp_forms_all = np.load(
            MULTIPLEX_STORE / "structures" / "formulas.npy", mmap_mode="r"
        )
        mp_fps_all = np.load(
            MULTIPLEX_STORE / "structures" / "fingerprints.npy", mmap_mode="r"
        )
        mp_locs = np.array([s - LABELLED_COUNT for s in mp_hi_ids], dtype=np.int64)
        mp_sub = mp_st[mp_locs]
        assert np.array_equal(
            mp_sub["structure"].to_numpy(), np.asarray(mp_locs, dtype=np.int64)
        )
        keep_mp_locs = []
        for idx_r, row in enumerate(mp_sub.iter_rows(named=True)):
            k = str(row["metric_key"])[:KEY_LENGTH]
            if k in bench_extra or k in seen_struct_keys:
                continue
            seen_struct_keys.add(k)
            extra_keys.append(k)
            extra_smiles.append(str(row["smiles"]))
            extra_coconut.append(False)
            extra_documented.append(False)
            keep_mp_locs.append(int(mp_locs[idx_r]))
        if keep_mp_locs:
            extra_forms_list.append(np.array(mp_forms_all[keep_mp_locs]))
            extra_fps_list.append(np.array(mp_fps_all[keep_mp_locs]))

    extra_atoms, extra_ik14 = parallel_cleavable_and_ik14(extra_smiles)
    extra_valid = np.array(
        [
            (a >= MIN_ATOMS) and (ik not in bench)
            for a, ik in zip(extra_atoms.tolist(), extra_ik14, strict=True)
        ],
        dtype=bool,
    )
    if len(extra_keys) > 0 and extra_valid.any():
        extra_forms = np.concatenate(extra_forms_list, axis=0)[extra_valid]
        extra_fps = np.concatenate(extra_fps_list, axis=0)[extra_valid]
        kept_extra_ik14 = [
            [ik] if ik else []
            for ik, ok in zip(extra_ik14, extra_valid.tolist(), strict=True)
            if ok
        ]
        struct_keys = lab_keys + [
            k for k, ok in zip(extra_keys, extra_valid.tolist(), strict=True) if ok
        ]
        struct_raw_keys = lab_raw_keys + kept_extra_ik14
        struct_smiles = lab_smiles + [
            s for s, ok in zip(extra_smiles, extra_valid.tolist(), strict=True) if ok
        ]
        struct_folds = np.concatenate(
            [lab_folds, np.full(int(extra_valid.sum()), -1, dtype=np.int8)]
        )
        struct_coconut = np.concatenate(
            [lab_coconut, np.array(extra_coconut, dtype=bool)[extra_valid]]
        )
        struct_documented = np.concatenate(
            [lab_documented, np.array(extra_documented, dtype=bool)[extra_valid]]
        )
        kept_atoms = np.concatenate([lab_atoms, extra_atoms[extra_valid]])
        forms = np.concatenate([lab_forms, extra_forms], axis=0)
        struct_fp_packed = np.concatenate([lab_fps, extra_fps], axis=0)
    else:
        struct_keys = lab_keys
        struct_raw_keys = lab_raw_keys
        struct_smiles = lab_smiles
        struct_folds = lab_folds
        struct_coconut = lab_coconut
        struct_documented = lab_documented
        kept_atoms = lab_atoms
        forms = lab_forms
        struct_fp_packed = lab_fps
    del lab_forms, lab_fps, extra_forms_list, extra_fps_list

    shifts = np.uint64(ELEMENT_BITS) * np.arange(len(ELEMENTS), dtype=np.uint64)
    struct_h = forms[:, 0].astype(np.int64)
    struct_heavy = (forms[:, 1:].astype(np.uint64) << shifts[None, :]).sum(axis=1)
    del forms

    pool_keys_df = pl.read_parquet(STORE / "keys.parquet", columns=["k1", "k2"])
    pool_k1 = pool_keys_df["k1"].to_numpy()
    pool_k2 = pool_keys_df["k2"].to_numpy()
    pool_bench_mask = excluded_mask(pool_keys_df, bench).to_numpy()
    del pool_keys_df

    pool_documented = load_pool_documented()
    index = build_formula_index(STORE, pool_documented, pool_bench_mask, device)
    lookup = {
        (int(hv), int(hc)): g
        for g, (hv, hc) in enumerate(
            zip(index.heavy.tolist(), index.hydrogens.tolist(), strict=True)
        )
    }
    struct_groups = np.array(
        [
            lookup.get((int(hv), int(hc)), -1)
            for hv, hc in zip(struct_heavy.tolist(), struct_h.tolist(), strict=True)
        ],
        dtype=np.int64,
    )
    in_index = struct_groups >= 0
    struct_folds = struct_folds[in_index]
    struct_keys = [
        k for k, ok in zip(struct_keys, in_index.tolist(), strict=True) if ok
    ]
    struct_raw_keys = [
        r for r, ok in zip(struct_raw_keys, in_index.tolist(), strict=True) if ok
    ]
    struct_smiles = [
        s for s, ok in zip(struct_smiles, in_index.tolist(), strict=True) if ok
    ]
    struct_coconut = struct_coconut[in_index]
    struct_documented = struct_documented[in_index]
    kept_atoms = kept_atoms[in_index]
    struct_groups = struct_groups[in_index]
    struct_fp_packed = struct_fp_packed[in_index]

    s_codes = key_codes(pl.Series(struct_keys, dtype=pl.String))
    struct_k1 = s_codes["k1"].to_numpy()
    struct_k2 = s_codes["k2"].to_numpy()

    spec_cols = [
        "src_id",
        "row",
        "key",
        "item_lib",
        "precursor_mz",
        "adduct_id",
        "energy",
        "energy_span",
    ]
    lab_meta = pl.DataFrame({"structure": lab_ids, "key": lab_keys})
    lab_spectra_raw = (
        pl.read_parquet(
            SPECTRA_STORE / "spectra.parquet",
            columns=[
                "row",
                "count",
                "normalized_smiles",
                "ingest_lib",
                "precursor_mz",
                "adduct_id",
                "energy",
                "energy_span",
            ],
        )
        .filter(pl.col("count") > 0)
        .join(
            pl.read_parquet(STRUCTURES_STORE / "labels.parquet"),
            on="normalized_smiles",
            how="inner",
        )
        .join(lab_meta, on="structure", how="inner")
    )
    lab_spectra_train = (
        lab_spectra_raw.with_columns(
            src_id=pl.lit(0, dtype=pl.Int8),
            item_lib=pl.col("ingest_lib"),
        )
        .select(spec_cols)
        .filter(pl.col("key").is_in(struct_keys))
    )
    val_fold_keys_all = {
        k
        for k, f in zip(struct_keys, struct_folds.tolist(), strict=True)
        if f in held_by_fold
    }
    lab_spectra_val = (
        lab_spectra_raw.filter(
            (pl.col("ingest_lib") != E180)
            & pl.col("key").is_in(sorted(val_fold_keys_all))
        )
        .with_columns(
            src_id=pl.lit(0, dtype=pl.Int8),
            item_lib=pl.lit("validation"),
        )
        .select(spec_cols)
    )
    extra_spectra = pl.concat(
        [
            mp_sp.select(spec_cols).filter(pl.col("key").is_in(struct_keys)),
            be_sp.select(spec_cols).filter(pl.col("key").is_in(struct_keys)),
        ]
    )
    spectra = pl.concat([lab_spectra_train, extra_spectra, lab_spectra_val])
    del lab_spectra_raw, lab_spectra_train, lab_spectra_val, extra_spectra, mp_sp, be_sp

    active_keys = set(spectra["key"].unique().to_list())
    active_mask = np.array([k in active_keys for k in struct_keys], dtype=bool)
    struct_folds = struct_folds[active_mask]
    struct_keys = [
        k for k, ok in zip(struct_keys, active_mask.tolist(), strict=True) if ok
    ]
    struct_raw_keys = [
        r for r, ok in zip(struct_raw_keys, active_mask.tolist(), strict=True) if ok
    ]
    struct_smiles = [
        s for s, ok in zip(struct_smiles, active_mask.tolist(), strict=True) if ok
    ]
    struct_coconut = struct_coconut[active_mask]
    struct_documented = struct_documented[active_mask]
    kept_atoms = kept_atoms[active_mask]
    struct_groups = struct_groups[active_mask]
    struct_k1 = struct_k1[active_mask]
    struct_k2 = struct_k2[active_mask]
    struct_fp_packed = struct_fp_packed[active_mask]

    graphs = CompactGraphs(STORE, 4096)
    no_fold_mask = np.zeros(len(pool_k1), dtype=bool)
    all_train_flag = np.ones(len(struct_keys), dtype=bool)
    rivals_pool, topups_pool = mine_same_formula_rivals(
        index,
        graphs,
        struct_groups,
        all_train_flag,
        struct_k1,
        struct_k2,
        struct_fp_packed,
        pool_k1,
        pool_k2,
        no_fold_mask,
        device,
        k_rivals=RIVALS + 24,
        k_doc=DOC_TOPUPS + 16,
    )
    all_pos = np.array(
        [pos for pos in range(len(struct_keys)) if len(rivals_pool[pos]) >= MIN_DECOYS],
        dtype=np.int64,
    )
    ppm_pool, adj_pool = mine_wrong_formula_decoys(
        index,
        graphs,
        all_pos,
        struct_groups,
        struct_k1,
        struct_k2,
        struct_fp_packed,
        pool_k1,
        pool_k2,
        no_fold_mask,
        device,
        k_wrong=WRONG_STORED_PER_KIND + 8,
    )

    keep_pos_list = sorted(all_pos.tolist())
    selected_pool_rows: set[int] = set()
    for pos in keep_pos_list:
        selected_pool_rows.update(rivals_pool[pos].tolist())
        selected_pool_rows.update(topups_pool[pos].tolist())
        if pos in ppm_pool:
            selected_pool_rows.update(ppm_pool[pos].tolist())
        if pos in adj_pool:
            selected_pool_rows.update(adj_pool[pos].tolist())
    unique_pool = np.array(sorted(selected_pool_rows), dtype=np.int32)
    pool_keys_list = decode_keys(pool_k1[unique_pool], pool_k2[unique_pool])
    pool_doc_flags = pool_documented[unique_pool].copy()
    del (
        index,
        pool_k1,
        pool_k2,
        no_fold_mask,
        pool_documented,
        pool_bench_mask,
        struct_fp_packed,
    )
    gc.collect()
    pool_smiles_list = parallel_pool_smiles(graphs, unique_pool)
    del graphs
    gc.collect()

    table_keys: dict[str, int] = {}
    table_smiles: list[str] = []
    table_doc: list[bool] = []

    def add_struct(key: str, smi: str, doc: bool) -> int:
        found = table_keys.get(key)
        if found is None:
            found = len(table_smiles)
            table_keys[key] = found
            table_smiles.append(smi)
            table_doc.append(doc)
        elif doc:
            table_doc[found] = True
        return found

    truth_table_id: dict[int, int] = {}
    for pos in keep_pos_list:
        truth_table_id[pos] = add_struct(
            struct_keys[pos],
            struct_smiles[pos],
            bool(struct_documented[pos] or struct_coconut[pos]),
        )
    pool_to_table: dict[int, int] = {}
    for row_id, key, smi, is_doc in zip(
        unique_pool.tolist(),
        pool_keys_list,
        pool_smiles_list,
        pool_doc_flags.tolist(),
        strict=True,
    ):
        if smi:
            pool_to_table[row_id] = add_struct(key, smi, bool(is_doc))

    table_keys_arr = list(table_keys.keys())
    pl.DataFrame(
        {
            "key": table_keys_arr,
            "smiles": table_smiles,
            "documented": table_doc,
        }
    ).write_parquet(shared_dir / STRUCTURES)

    key_to_pos = {struct_keys[p]: p for p in keep_pos_list}
    keep_keys = pl.Series(sorted(key_to_pos.keys()), dtype=pl.String)
    spectra = (
        spectra.filter(pl.col("key").is_in(keep_keys))
        .sort(["key", "item_lib", "src_id", "row"])
    )
    span_map = write_multi_source_spectra(spectra, shared_dir)
    del spectra
    gc.collect()

    def map_pool(rows: np.ndarray, own_id: int, blocked: set[str], limit: int) -> list[int]:
        out = []
        seen = {own_id}
        for r in rows.tolist():
            tid = pool_to_table.get(r)
            if tid is None or tid in seen:
                continue
            if table_keys_arr[tid] in blocked:
                continue
            seen.add(tid)
            out.append(tid)
            if len(out) >= limit:
                break
        return out

    base_bench_sets = {
        "bench-ood": set(
            pl.read_parquet(BENCH_KEYS, columns=["ik14"])["ik14"].to_list()
        ),
        **{
            path.parent.name: set(
                pl.read_parquet(path)
                .select(short_keys(pl.col("metric_key")))
                .to_series()
                .drop_nulls()
            )
            for path in BENCHES
        },
    }

    outputs: dict[int, Path] = {}
    for val_fold in folds:
        out_dir = shared_dir.parent / f"data-v2-fold{val_fold}"
        out_dir.mkdir(parents=True, exist_ok=False)
        outputs[val_fold] = out_dir
        held_f = held_by_fold[val_fold]
        excluded_f = bench | held_f
        pl.DataFrame({"key": sorted(excluded_f)}).write_parquet(out_dir / EXCLUDED_FILE)
        (out_dir / "spectra").symlink_to(Path("..") / shared_dir.name / "spectra")
        (out_dir / STRUCTURES).symlink_to(Path("..") / shared_dir.name / STRUCTURES)

        pos_is_train = {}
        pos_is_val = {}
        for pos in keep_pos_list:
            k = struct_keys[pos]
            raw = struct_raw_keys[pos]
            f = int(struct_folds[pos])
            if f == val_fold:
                pos_is_train[pos] = False
                pos_is_val[pos] = not any_in(k, raw, bench)
            else:
                pos_is_train[pos] = not any_in(k, raw, excluded_f)
                pos_is_val[pos] = False

        val_candidates = [
            pos
            for pos in keep_pos_list
            if pos_is_val[pos]
            and (struct_keys[pos], "validation") in span_map
            and len(map_pool(rivals_pool[pos], truth_table_id[pos], bench, DECOYS))
            >= DECOYS
        ]
        val_df = (
            pl.DataFrame(
                {
                    "pos": val_candidates,
                    "key": [struct_keys[p] for p in val_candidates],
                    "coconut": [bool(struct_coconut[p]) for p in val_candidates],
                }
            )
            .with_columns(order=pl.col("key").hash(VALIDATION_PER_KIND))
            .sort("order")
            .unique("key", keep="first", maintain_order=True)
        )
        picked_val = pl.concat(
            [
                val_df.filter(pl.col("coconut")).head(VALIDATION_PER_KIND + 64),
                val_df.filter(~pl.col("coconut")).head(VALIDATION_PER_KIND + 64),
            ]
        )["pos"].to_list()
        picked_val_order = {
            struct_keys[pos]: rank for rank, pos in enumerate(picked_val)
        }
        picked_val_set = set(picked_val)

        item_rows = []
        train_decoy_ids: set[int] = set()
        val_decoy_ids: set[int] = set()
        for (key, lib), (sp_start, sp_count) in span_map.items():
            pos = key_to_pos[key]
            if lib == "validation":
                if pos not in picked_val_set:
                    continue
                tid = truth_table_id[pos]
                rivals = map_pool(rivals_pool[pos], tid, bench, RIVALS)
                if len(rivals) < DECOYS:
                    continue
                topups = map_pool(topups_pool[pos], tid, bench, DOC_TOPUPS)
                val_decoy_ids.update(rivals[:DECOYS])
                item_rows.append(
                    {
                        "split": "validation",
                        "structure": int(pos),
                        "metric_key": key,
                        "library": lib,
                        "coconut": bool(struct_coconut[pos]),
                        "truth": tid,
                        "rivals": rivals,
                        "topups": topups,
                        "wrong_ppm": [],
                        "wrong_adj": [],
                        "atoms": int(kept_atoms[pos]),
                        "spectra_start": sp_start,
                        "spectra_count": sp_count,
                    }
                )
            else:
                if not pos_is_train[pos]:
                    continue
                tid = truth_table_id[pos]
                rivals = map_pool(rivals_pool[pos], tid, excluded_f, RIVALS)
                topups = map_pool(topups_pool[pos], tid, excluded_f, DOC_TOPUPS)
                if len(rivals) + len(topups) < MIN_DECOYS:
                    continue
                ppm = map_pool(
                    ppm_pool.get(pos, np.zeros(0, np.int32)),
                    tid,
                    excluded_f,
                    WRONG_STORED_PER_KIND,
                )
                adj = map_pool(
                    adj_pool.get(pos, np.zeros(0, np.int32)),
                    tid,
                    excluded_f,
                    WRONG_STORED_PER_KIND,
                )
                train_decoy_ids.update(rivals)
                train_decoy_ids.update(topups)
                train_decoy_ids.update(ppm)
                train_decoy_ids.update(adj)
                item_rows.append(
                    {
                        "split": "train",
                        "structure": int(pos),
                        "metric_key": key,
                        "library": lib,
                        "coconut": bool(struct_coconut[pos]),
                        "truth": tid,
                        "rivals": rivals,
                        "topups": topups,
                        "wrong_ppm": ppm,
                        "wrong_adj": adj,
                        "atoms": int(kept_atoms[pos]),
                        "spectra_start": sp_start,
                        "spectra_count": sp_count,
                    }
                )

        items = pl.DataFrame(
            item_rows,
            schema={
                "split": pl.String,
                "structure": pl.Int32,
                "metric_key": pl.String,
                "library": pl.String,
                "coconut": pl.Boolean,
                "truth": pl.Int32,
                "rivals": pl.List(pl.Int32),
                "topups": pl.List(pl.Int32),
                "wrong_ppm": pl.List(pl.Int32),
                "wrong_adj": pl.List(pl.Int32),
                "atoms": pl.Int16,
                "spectra_start": pl.Int64,
                "spectra_count": pl.Int32,
            },
        )
        train_items = items.filter(pl.col("split") == "train")
        train_weights = train_items.select(
            (1.0 / pl.len().over("metric_key"))
            * pl.when(pl.col("library").is_in([E180, "extra_e180_replay"]))
            .then(E180_WEIGHT_V2)
            .otherwise(1.0)
            * pl.when(pl.col("coconut")).then(COCONUT_WEIGHT_V2).otherwise(1.0)
        ).to_series()
        val_items = (
            items.filter(pl.col("split") == "validation")
            .with_columns(
                val_order=pl.col("metric_key").replace_strict(
                    picked_val_order,
                    default=10**9,
                )
            )
            .sort("val_order")
            .drop("val_order")
        )
        val_items = pl.concat(
            [
                val_items.filter(pl.col("coconut")).head(VALIDATION_PER_KIND),
                val_items.filter(~pl.col("coconut")).head(VALIDATION_PER_KIND),
            ]
        )
        assert val_items.height == 2 * VALIDATION_PER_KIND
        assert int(val_items["coconut"].sum()) == VALIDATION_PER_KIND
        items = pl.concat(
            [
                train_items.with_columns(weight=train_weights),
                val_items.with_columns(weight=pl.lit(0.0)),
            ]
        )
        items.write_parquet(out_dir / ITEMS)

        train_truth_keys = set(train_items["metric_key"].to_list())
        train_decoy_keys = {table_keys_arr[i] for i in train_decoy_ids}
        val_truth_keys = set(val_items["metric_key"].to_list())
        val_decoy_keys = {table_keys_arr[i] for i in val_decoy_ids}
        bench_sets = {f"fold{val_fold}": held_f, **base_bench_sets}
        truth_overlap = overlap_report(train_truth_keys, bench_sets)
        decoy_overlap = overlap_report(train_decoy_keys, bench_sets)
        for name, report in truth_overlap.items():
            assert report["train_overlap"] == 0, f"fold{val_fold} train truth overlap with {name}"
        for name, report in decoy_overlap.items():
            assert report["train_overlap"] == 0, f"fold{val_fold} train decoy overlap with {name}"
        assert len(val_truth_keys & bench) == 0, f"fold{val_fold} val truth overlap with bench"
        assert len(val_decoy_keys & bench) == 0, f"fold{val_fold} val decoy overlap with bench"
        assert len(train_truth_keys & val_truth_keys) == 0, f"fold{val_fold} train/val overlap"

        source_counts = {
            str(lib): int(cnt)
            for lib, cnt in train_items.group_by("library")
            .len()
            .sort("len", descending=True)
            .iter_rows()
        }
        manifest = {
            "val_fold": val_fold,
            "train_items": int(train_items.height),
            "train_keys": len(train_truth_keys),
            "train_items_by_library": source_counts,
            "validation_items": int(val_items.height),
            "validation_coconut": int(val_items["coconut"].sum()),
            "structures": len(table_smiles),
            "structures_documented": int(sum(table_doc)),
            "overlap_train_truths": truth_overlap,
            "overlap_train_decoys": decoy_overlap,
            "val_bench_overlap": {
                "truths": len(val_truth_keys & bench),
                "decoys": len(val_decoy_keys & bench),
            },
            "shared_dir": str(shared_dir),
        }
        (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return outputs


class ContrastiveStructures:
    def __init__(self, directory: Path):
        frame = pl.read_parquet(directory / STRUCTURES)
        self.smiles = TextColumn(frame["smiles"])
        self.keys = TextColumn(frame["key"])
        self.documented = frame["documented"].to_numpy()


PACKED_WIDTH_STEP = 4


def packed_width(size: int) -> int:
    return max(16, -(-size // PACKED_WIDTH_STEP) * PACKED_WIDTH_STEP)


def assemble_pointwise(
    cleavages: list[Cleavage],
    spectra: dict,
    label: int,
    coconut: bool,
    truth_id: int = 0,
    metric_key: str = "",
    include_swap_inputs: bool = False,
) -> dict:
    survival = precursor_survival(
        spectra["mzs"], spectra["intensities"], spectra["precursors"]
    )
    peaks = query_peaks(
        spectra["mzs"],
        spectra["intensities"],
        spectra["precursors"],
        spectra["adducts"],
    )
    matched = [match_topk_and_hits(c, peaks) for c in cleavages]
    size = max(len(c.graph.atoms) for c in cleavages)
    count, found = len(cleavages), len(peaks.mzs)
    atoms = np.zeros((count, size), np.int8)
    hydrogens = np.zeros((count, size), np.int8)
    atom_mask = np.zeros((count, size), bool)
    bonds = np.zeros((count, size, size), np.int8)
    frag_members = np.zeros((count, FRAGMENTS, size), bool)
    frag_ends = np.full((count, FRAGMENTS, 2, 2), -1, np.int16)
    frag_scalars = np.zeros((count, FRAGMENTS, GRAPH_SCALARS), np.float32)
    frag_valid = np.zeros((count, FRAGMENTS), bool)
    frag_hit = np.zeros((count, FRAGMENTS), bool)
    frag_obs = np.zeros((count, FRAGMENTS), np.float32)
    exp_slot_parts: list[np.ndarray] = []
    exp_peak_parts: list[np.ndarray] = []
    exp_k_parts: list[np.ndarray] = []
    exp_u_parts: list[np.ndarray] = []
    exp_phys_parts: list[np.ndarray] = []
    u_members_list: list[np.ndarray] = []
    u_ends_list: list[np.ndarray] = []
    u_scalars_list: list[np.ndarray] = []
    for slot, (cleavage, (hit, f_hit, f_obs)) in enumerate(
        zip(cleavages, matched, strict=True)
    ):
        graph = cleavage.graph
        n_atoms = len(graph.atoms)
        atoms[slot, :n_atoms] = graph.atoms
        hydrogens[slot, :n_atoms] = graph.hydrogens
        atom_mask[slot, :n_atoms] = True
        bonds[slot, graph.bonds[:, 0], graph.bonds[:, 1]] = graph.bonds[:, 2]
        bonds[slot, graph.bonds[:, 1], graph.bonds[:, 0]] = graph.bonds[:, 2]
        if hit.explained.any():
            er, ek = np.nonzero(hit.explained)
            ef = hit.fragments[er, ek]
            u_frags, inv = np.unique(ef, return_inverse=True)
            u_mem = np.zeros((len(u_frags), size), bool)
            u_mem[:, :n_atoms] = cleavage.members[u_frags]
            u_members_list.append(u_mem)
            u_ends_list.append(cut_endpoints(cleavage, u_frags).astype(np.int16))
            u_scal = fragment_scalars(cleavage, u_frags)
            u_scalars_list.append(u_scal)
            e_scal = u_scal[inv]
            e_phys = np.zeros((len(er), POINTWISE_PHYSICS), np.float32)
            e_phys[:, 0] = 1.0
            e_phys[:, 1:4] = e_scal[:, :3]
            e_phys[:, 4] = hit.hydrogen_shifts[er, ek] / 2.0
            e_phys[:, 5] = np.clip(hit.ppm[er, ek] / PPM, -PPM_CLIP, PPM_CLIP)
            e_phys[:, 6] = np.log1p(hit.multiplicity[er])
            e_phys[:, 7] = e_scal[:, 3]
            e_phys[:, 8:10] = e_scal[:, 4:6]
            e_phys[:, 10:12] = e_scal[:, 6:8]
            exp_slot_parts.append(np.full(len(er), slot, np.int64))
            exp_peak_parts.append(er.astype(np.int64))
            exp_k_parts.append(ek.astype(np.int64))
            exp_u_parts.append(inv.astype(np.int64))
            exp_phys_parts.append(e_phys)
        else:
            u_members_list.append(np.zeros((0, size), bool))
            u_ends_list.append(np.zeros((0, 2, 2), np.int16))
            u_scalars_list.append(np.zeros((0, GRAPH_SCALARS), np.float32))
        listed = min(len(f_hit), FRAGMENTS)
        frag_members[slot, :listed, :n_atoms] = cleavage.members[:listed]
        frag_ends[slot, :listed] = (
            cleavage.frag_ends_128
            if cleavage.frag_ends_128 is not None
            else cut_endpoints(cleavage, np.arange(listed))
        )
        frag_scalars[slot, :listed] = (
            cleavage.frag_scalars_128
            if cleavage.frag_scalars_128 is not None
            else fragment_scalars(cleavage, np.arange(listed))
        )
        frag_valid[slot, :listed] = True
        frag_hit[slot, :listed] = f_hit[:listed]
        frag_obs[slot, :listed] = f_obs[:listed]
    peak_spectrum = np.zeros(PEAKS, np.int64)
    peak_position = np.zeros(PEAKS, np.int64)
    peak_score = np.zeros(PEAKS, np.float32)
    peak_spectrum[:found] = peaks.spectra
    peak_position[:found] = peaks.positions
    peak_score[:found] = peaks.scores
    item = {
        "spectra": spectra,
        "survival": survival,
        "peak_spectrum": peak_spectrum,
        "peak_position": peak_position,
        "peak_score": peak_score,
        "peak_count": found,
        "atoms": atoms,
        "hydrogens": hydrogens,
        "atom_mask": atom_mask,
        "bonds": bonds,
        "u_members": u_members_list,
        "u_ends": u_ends_list,
        "u_scalars": u_scalars_list,
        "exp_slot": np.concatenate(exp_slot_parts)
        if exp_slot_parts
        else np.zeros(0, np.int64),
        "exp_peak": np.concatenate(exp_peak_parts)
        if exp_peak_parts
        else np.zeros(0, np.int64),
        "exp_k": np.concatenate(exp_k_parts) if exp_k_parts else np.zeros(0, np.int64),
        "exp_u": np.concatenate(exp_u_parts) if exp_u_parts else np.zeros(0, np.int64),
        "exp_phys": np.concatenate(exp_phys_parts)
        if exp_phys_parts
        else np.zeros((0, POINTWISE_PHYSICS), np.float32),
        "frag_members": frag_members,
        "frag_ends": frag_ends,
        "frag_scalars": frag_scalars,
        "frag_valid": frag_valid,
        "frag_hit": frag_hit,
        "frag_obs": frag_obs,
        "label": label,
        "coconut": coconut,
        "truth_id": truth_id,
        "metric_key": metric_key,
    }
    if include_swap_inputs:
        item["truth_cleavage"] = cleavages[label]
        item["peaks"] = peaks
    return item


def collate_pointwise(items: list[dict], swap_negatives: int = SWAP_NEGATIVES) -> dict:
    batch = len(items)
    size = packed_width(max(item["atoms"].shape[1] for item in items))
    slots = max(item["atoms"].shape[0] for item in items)
    width = max(item["spectra"]["mzs"].shape[1] for item in items)
    counts = [len(item["spectra"]["precursors"]) for item in items]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    spectra = {}
    for name in SPECTRUM_ARRAYS:
        parts = [item["spectra"][name] for item in items]
        if name in ("mzs", "intensities"):
            parts = [np.pad(p, ((0, 0), (0, width - p.shape[1]))) for p in parts]
        spectra[name] = np.concatenate(parts)
    mzs = torch.from_numpy(spectra["mzs"])
    out = {
        "precursors": torch.from_numpy(spectra["precursors"]),
        "mzs": mzs,
        "intensities": torch.from_numpy(spectra["intensities"]),
        "energies": torch.from_numpy(spectra["energies"]),
        "energy_spans": torch.from_numpy(spectra["spans"]),
        "adducts": torch.from_numpy(spectra["adducts"].astype(np.int64)),
        "peak_tokens": int((mzs > 0).sum()) + int((spectra["precursors"] > 0).sum()),
        "owners": torch.from_numpy(np.repeat(np.arange(batch), counts)),
        "survival": torch.from_numpy(np.stack([item["survival"] for item in items])),
    }
    peak_valid = np.zeros((batch, PEAKS), bool)
    for slot, item in enumerate(items):
        peak_valid[slot, : max(1, item["peak_count"])] = True
    out["peak_valid"] = torch.from_numpy(peak_valid)
    out["peak_spectrum"] = torch.from_numpy(
        np.stack(
            [item["peak_spectrum"] + offsets[slot] for slot, item in enumerate(items)]
        )
    )
    out["peak_position"] = torch.from_numpy(
        np.stack([item["peak_position"] for item in items])
    )
    out["peak_score"] = torch.from_numpy(
        np.stack([item["peak_score"] for item in items])
    )
    cand_counts = [item["atoms"].shape[0] for item in items]
    n_cand = int(sum(cand_counts))
    cand_offsets = np.concatenate([[0], np.cumsum(cand_counts)])
    candidate_valid = np.zeros((batch, slots), bool)
    atoms = np.zeros((n_cand, size), np.int64)
    hydrogens = np.zeros((n_cand, size), np.int64)
    atom_mask = np.zeros((n_cand, size), bool)
    bonds = np.zeros((n_cand, size, size), np.int8)
    frag_members = np.zeros((n_cand, FRAGMENTS, size), bool)
    frag_ends = np.full((n_cand, FRAGMENTS, 2, 2), -1, np.int16)
    frag_scalars = np.zeros((n_cand, FRAGMENTS, GRAPH_SCALARS), np.float32)
    frag_valid = np.zeros((n_cand, FRAGMENTS), bool)
    frag_hit = np.zeros((n_cand, FRAGMENTS), bool)
    frag_obs = np.zeros((n_cand, FRAGMENTS), np.float32)
    u_lengths = [len(m) for item in items for m in item["u_members"]]
    u_max = max(1, max(u_lengths)) if u_lengths else 1
    u_members = np.zeros((n_cand, u_max, size), bool)
    u_ends = np.full((n_cand, u_max, 2, 2), -1, np.int16)
    u_scalars = np.zeros((n_cand, u_max, GRAPH_SCALARS), np.float32)
    exp_pair_parts: list[np.ndarray] = []
    exp_peak_parts: list[np.ndarray] = []
    exp_k_parts: list[np.ndarray] = []
    exp_u_parts: list[np.ndarray] = []
    exp_phys_parts: list[np.ndarray] = []
    for item_i, item in enumerate(items):
        count, atoms_here = item["atoms"].shape
        c0 = int(cand_offsets[item_i])
        c1 = c0 + count
        candidate_valid[item_i, :count] = True
        atoms[c0:c1, :atoms_here] = item["atoms"]
        hydrogens[c0:c1, :atoms_here] = item["hydrogens"]
        atom_mask[c0:c1, :atoms_here] = item["atom_mask"]
        bonds[c0:c1, :atoms_here, :atoms_here] = item["bonds"]
        frag_members[c0:c1, :, :atoms_here] = item["frag_members"]
        frag_ends[c0:c1] = item["frag_ends"]
        frag_scalars[c0:c1] = item["frag_scalars"]
        frag_valid[c0:c1] = item["frag_valid"]
        frag_hit[c0:c1] = item["frag_hit"]
        frag_obs[c0:c1] = item["frag_obs"]
        for local_s in range(count):
            um = item["u_members"][local_s]
            ul = len(um)
            if ul:
                u_members[c0 + local_s, :ul, :atoms_here] = um
                u_ends[c0 + local_s, :ul] = item["u_ends"][local_s]
                u_scalars[c0 + local_s, :ul] = item["u_scalars"][local_s]
        if len(item["exp_slot"]):
            exp_pair_parts.append(item["exp_slot"] + c0)
            exp_peak_parts.append(item["exp_peak"])
            exp_k_parts.append(item["exp_k"])
            exp_u_parts.append(item["exp_u"])
            exp_phys_parts.append(item["exp_phys"])
    valid_rows = np.flatnonzero(candidate_valid.ravel()).astype(np.int64)
    valid_owner = valid_rows // slots
    labels = np.array([i["label"] for i in items], dtype=np.int64)
    truth_pos = cand_offsets[:-1].astype(np.int64) + labels
    exp_pair = (
        np.concatenate(exp_pair_parts) if exp_pair_parts else np.zeros(0, np.int64)
    )
    exp_peak = (
        np.concatenate(exp_peak_parts) if exp_peak_parts else np.zeros(0, np.int64)
    )
    exp_k = np.concatenate(exp_k_parts) if exp_k_parts else np.zeros(0, np.int64)
    exp_u = np.concatenate(exp_u_parts) if exp_u_parts else np.zeros(0, np.int64)
    exp_phys = (
        np.concatenate(exp_phys_parts)
        if exp_phys_parts
        else np.zeros((0, POINTWISE_PHYSICS), np.float32)
    )
    out |= {
        "candidate_valid": torch.from_numpy(candidate_valid),
        "valid_rows": torch.from_numpy(valid_rows),
        "valid_owner": torch.from_numpy(valid_owner),
        "truth_pos": torch.from_numpy(truth_pos),
        "atoms": torch.from_numpy(atoms),
        "hydrogens": torch.from_numpy(hydrogens),
        "atom_mask": torch.from_numpy(atom_mask),
        "bonds": torch.from_numpy(bonds),
        "u_members": torch.from_numpy(u_members),
        "u_ends": torch.from_numpy(u_ends),
        "u_scalars": torch.from_numpy(u_scalars),
        "exp_pair": torch.from_numpy(exp_pair),
        "exp_peak": torch.from_numpy(exp_peak),
        "exp_k": torch.from_numpy(exp_k),
        "exp_u": torch.from_numpy(exp_u),
        "exp_phys": torch.from_numpy(exp_phys),
        "frag_members": torch.from_numpy(frag_members),
        "frag_ends": torch.from_numpy(frag_ends),
        "frag_scalars": torch.from_numpy(frag_scalars),
        "frag_valid": torch.from_numpy(frag_valid),
        "frag_hit": torch.from_numpy(frag_hit),
        "frag_obs": torch.from_numpy(frag_obs),
        "label": torch.from_numpy(labels),
        "coconut": torch.tensor([i["coconut"] for i in items], dtype=torch.bool),
        "truth_id": torch.tensor([i["truth_id"] for i in items], dtype=torch.long),
    }
    if (
        swap_negatives > 0
        and batch >= 2
        and "truth_cleavage" in items[0]
        and "peaks" in items[0]
    ):
        pairs: list[tuple[int, int]] = []
        for i in range(batch):
            tid_i = items[i]["truth_id"]
            chosen = []
            for step in range(1, batch):
                j = (i + step) % batch
                if items[j]["truth_id"] != tid_i:
                    chosen.append(j)
                    if len(chosen) >= swap_negatives:
                        break
            for j in chosen:
                pairs.append((i, j))
        m_swap = len(pairs)
        swap_truth_item = np.empty(m_swap, dtype=np.int64)
        swap_spec = np.empty(m_swap, dtype=np.int64)
        swap_frag_hit = np.zeros((m_swap, FRAGMENTS), bool)
        swap_frag_obs = np.zeros((m_swap, FRAGMENTS), np.float32)
        s_u_members_list: list[np.ndarray] = []
        s_u_ends_list: list[np.ndarray] = []
        s_u_scalars_list: list[np.ndarray] = []
        s_exp_pair_parts: list[np.ndarray] = []
        s_exp_peak_parts: list[np.ndarray] = []
        s_exp_k_parts: list[np.ndarray] = []
        s_exp_u_parts: list[np.ndarray] = []
        s_exp_phys_parts: list[np.ndarray] = []
        for k, (i, j) in enumerate(pairs):
            cleavage: Cleavage = items[i]["truth_cleavage"]
            peaks: Peaks = items[j]["peaks"]
            n_atoms = len(cleavage.graph.atoms)
            hit, f_hit, f_obs = match_topk_and_hits(cleavage, peaks)
            swap_truth_item[k] = i
            swap_spec[k] = j
            if hit.explained.any():
                er, ek = np.nonzero(hit.explained)
                ef = hit.fragments[er, ek]
                u_frags, inv = np.unique(ef, return_inverse=True)
                u_mem = np.zeros((len(u_frags), size), bool)
                u_mem[:, :n_atoms] = cleavage.members[u_frags]
                s_u_members_list.append(u_mem)
                s_u_ends_list.append(cut_endpoints(cleavage, u_frags).astype(np.int16))
                u_scal = fragment_scalars(cleavage, u_frags)
                s_u_scalars_list.append(u_scal)
                e_scal = u_scal[inv]
                e_phys = np.zeros((len(er), POINTWISE_PHYSICS), np.float32)
                e_phys[:, 0] = 1.0
                e_phys[:, 1:4] = e_scal[:, :3]
                e_phys[:, 4] = hit.hydrogen_shifts[er, ek] / 2.0
                e_phys[:, 5] = np.clip(hit.ppm[er, ek] / PPM, -PPM_CLIP, PPM_CLIP)
                e_phys[:, 6] = np.log1p(hit.multiplicity[er])
                e_phys[:, 7] = e_scal[:, 3]
                e_phys[:, 8:10] = e_scal[:, 4:6]
                e_phys[:, 10:12] = e_scal[:, 6:8]
                s_exp_pair_parts.append(np.full(len(er), k, np.int64))
                s_exp_peak_parts.append(er.astype(np.int64))
                s_exp_k_parts.append(ek.astype(np.int64))
                s_exp_u_parts.append(inv.astype(np.int64))
                s_exp_phys_parts.append(e_phys)
            else:
                s_u_members_list.append(np.zeros((0, size), bool))
                s_u_ends_list.append(np.zeros((0, 2, 2), np.int16))
                s_u_scalars_list.append(np.zeros((0, GRAPH_SCALARS), np.float32))
            listed = min(len(f_hit), FRAGMENTS)
            swap_frag_hit[k, :listed] = f_hit[:listed]
            swap_frag_obs[k, :listed] = f_obs[:listed]
        s_u_max = max(1, max((len(m) for m in s_u_members_list), default=0))
        swap_u_members = np.zeros((m_swap, s_u_max, size), bool)
        swap_u_ends = np.full((m_swap, s_u_max, 2, 2), -1, np.int16)
        swap_u_scalars = np.zeros((m_swap, s_u_max, GRAPH_SCALARS), np.float32)
        for k in range(m_swap):
            ul = len(s_u_members_list[k])
            if ul:
                swap_u_members[k, :ul] = s_u_members_list[k]
                swap_u_ends[k, :ul] = s_u_ends_list[k]
                swap_u_scalars[k, :ul] = s_u_scalars_list[k]
        out |= {
            "swap_truth_item": torch.from_numpy(swap_truth_item),
            "swap_spec": torch.from_numpy(swap_spec),
            "swap_u_members": torch.from_numpy(swap_u_members),
            "swap_u_ends": torch.from_numpy(swap_u_ends),
            "swap_u_scalars": torch.from_numpy(swap_u_scalars),
            "swap_exp_pair": torch.from_numpy(
                np.concatenate(s_exp_pair_parts)
                if s_exp_pair_parts
                else np.zeros(0, np.int64)
            ),
            "swap_exp_peak": torch.from_numpy(
                np.concatenate(s_exp_peak_parts)
                if s_exp_peak_parts
                else np.zeros(0, np.int64)
            ),
            "swap_exp_k": torch.from_numpy(
                np.concatenate(s_exp_k_parts)
                if s_exp_k_parts
                else np.zeros(0, np.int64)
            ),
            "swap_exp_u": torch.from_numpy(
                np.concatenate(s_exp_u_parts)
                if s_exp_u_parts
                else np.zeros(0, np.int64)
            ),
            "swap_exp_phys": torch.from_numpy(
                np.concatenate(s_exp_phys_parts)
                if s_exp_phys_parts
                else np.zeros((0, POINTWISE_PHYSICS), np.float32)
            ),
            "swap_frag_hit": torch.from_numpy(swap_frag_hit),
            "swap_frag_obs": torch.from_numpy(swap_frag_obs),
        }
    return out


def collate_eval(items: list[dict]) -> dict:
    return collate_pointwise(items, swap_negatives=0)


class ContrastiveLists(Dataset):
    def __init__(
        self,
        directory: Path,
        split: str,
        structures: ContrastiveStructures,
        derivative_decoys: bool = True,
        mode: str = "real",
    ):
        assert mode in MODES, mode
        self.directory = directory
        frame = pl.read_parquet(directory / ITEMS).filter(pl.col("split") == split)
        self.items = frame.select(
            "metric_key",
            "coconut",
            "weight",
            "truth",
            "atoms",
            "spectra_start",
            "spectra_count",
        ).to_dict(as_series=False)
        self.rival_offsets, self.rival_values = flat_lists(frame["rivals"].to_list())
        self.topup_offsets, self.topup_values = flat_lists(frame["topups"].to_list())
        self.ppm_offsets, self.ppm_values = flat_lists(frame["wrong_ppm"].to_list())
        self.adj_offsets, self.adj_values = flat_lists(frame["wrong_adj"].to_list())
        self.smiles = structures.smiles
        self.keys = structures.keys
        self.documented = structures.documented
        self.training = split == "train"
        self.derivative_decoys = derivative_decoys and self.training
        self.mode = mode
        self.blocked: set[str] = (
            set(pl.read_parquet(directory / EXCLUDED_FILE)["key"].to_list())
            if self.derivative_decoys
            else set()
        )
        self.spectra: dict[str, np.ndarray] | None = None
        self.cache: OrderedDict = OrderedDict()
        self.pairs = None

    def __len__(self) -> int:
        return len(self.items["truth"])

    def widths(self) -> np.ndarray:
        return np.array(self.items["atoms"])

    def arrays(self) -> dict[str, np.ndarray]:
        if self.spectra is None:
            folder = self.directory / "spectra"
            self.spectra = {
                name: np.load(folder / f"{name}.npy", mmap_mode="r")
                for name in SPECTRUM_ARRAYS
            }
        return self.spectra

    def cleavage(self, ident: int | str) -> Cleavage | None:
        if ident in self.cache:
            self.cache.move_to_end(ident)
            return self.cache[ident]
        found = (
            cleavage_of(ident)
            if isinstance(ident, str)
            else cleavage_of(self.smiles[ident])
        )
        self.cache[ident] = found
        if len(self.cache) > CACHE_ENTRIES:
            self.cache.popitem(last=False)
        return found

    def rivals(self, index: int) -> np.ndarray:
        return self.rival_values[
            self.rival_offsets[index] : self.rival_offsets[index + 1]
        ]

    def topups(self, index: int) -> np.ndarray:
        return self.topup_values[
            self.topup_offsets[index] : self.topup_offsets[index + 1]
        ]

    def wrong_ppm(self, index: int) -> np.ndarray:
        return self.ppm_values[self.ppm_offsets[index] : self.ppm_offsets[index + 1]]

    def wrong_adj(self, index: int) -> np.ndarray:
        return self.adj_values[self.adj_offsets[index] : self.adj_offsets[index + 1]]

    def spectra_rows(self, index: int, generator) -> np.ndarray:
        start = self.items["spectra_start"][index]
        count = self.items["spectra_count"][index]
        rows = np.arange(start, start + count)
        if not self.training:
            return rows[:MAX_SPECTRA]
        if generator.random() < SINGLE_SHARE or count == 1:
            wanted = 1
        else:
            wanted = int(generator.integers(2, MAX_SPECTRA + 1))
        return np.sort(generator.choice(rows, min(wanted, count), replace=False))

    def spectra_of(self, index: int, generator) -> dict[str, np.ndarray]:
        arrays = self.arrays()
        rows = self.spectra_rows(index, generator)
        found = {name: np.array(arrays[name][rows]) for name in SPECTRUM_ARRAYS}
        width = max(1, int((found["mzs"] > 0).sum(axis=1).max()))
        found["mzs"] = found["mzs"][:, :width]
        found["intensities"] = found["intensities"][:, :width]
        if self.training:
            jitter = generator.uniform(
                1 - JITTER, 1 + JITTER, found["intensities"].shape
            )
            found["intensities"] = (found["intensities"] * jitter).astype(np.float32)
            dropped = generator.random(len(rows)) < ENERGY_DROPOUT
            found["energies"] = np.where(
                dropped, MISSING_ENERGY, found["energies"]
            ).astype(np.float32)
            found["spans"] = np.where(dropped, 0.0, found["spans"]).astype(np.float32)
        return found

    def usable(self, pool, limit: int | None = None) -> list[int]:
        found = []
        for ident in pool:
            if limit is not None and len(found) >= limit:
                break
            if self.cleavage(int(ident)) is not None:
                found.append(int(ident))
        return found

    def derivatives(self, index: int, generator) -> tuple[list[str], list[int]]:
        if self.pairs is None:
            self.pairs = transform_pairs()
        truth = self.items["truth"][index]
        signature = heavy_signature(self.cleavage(truth).graph)
        rivals = self.usable(self.rivals(index)[:DERIVATIVE_SEEDS])
        seen = {self.keys[int(i)] for i in self.rivals(index)}
        seen |= {self.keys[int(i)] for i in self.topups(index)}
        seen.add(self.keys[truth])
        clusters = [
            regioisomers(
                self.smiles[seed],
                self.pairs,
                signature,
                self.blocked,
                seen,
                DERIVATIVE_PER_SEED,
                generator,
            )
            for seed in [truth, *rivals]
        ]
        filled = [place for place, found in enumerate(clusters) if found]
        if len(filled) < 2:
            return [], []
        share = min(
            min(len(clusters[p]) for p in filled), DERIVATIVE_BUCKET // len(filled)
        )
        texts = [
            text
            for p in filled
            for _, text in clusters[p][:share]
            if self.cleavage(text) is not None
        ]
        return texts, [rivals[p - 1] for p in filled if p > 0]

    def decoys(self, index: int, generator) -> list[int | str]:
        rivals = self.rivals(index)
        truth = self.items["truth"][index]
        if not self.training:
            return self.usable(rivals, DECOYS)
        topups = self.topups(index)
        target = DECOYS
        if generator.random() < SHORT_SHARE:
            target = int(generator.integers(SHORT_RANGE[0], SHORT_RANGE[1] + 1)) - 1
        chosen: list[int | str] = []
        taken: set[int] = {truth}

        def take(pool, count: int, limit: int = target) -> int:
            added = 0
            for ident in pool:
                if len(chosen) >= limit or added >= count:
                    break
                ident = int(ident)
                if ident in taken or self.cleavage(ident) is None:
                    continue
                taken.add(ident)
                chosen.append(ident)
                added += 1
            return added

        wrong_target = min(WRONG_FORMULA_BUCKET, max(1, target // 4))
        wrong_chosen: list[int] = []
        ppm_pool = self.wrong_ppm(index)
        adj_pool = self.wrong_adj(index)
        width_cap = bucket_width(int(self.items["atoms"][index]))
        for pool in (
            generator.permutation(ppm_pool) if len(ppm_pool) else (),
            generator.permutation(adj_pool) if len(adj_pool) else (),
        ):
            for ident in pool:
                ident = int(ident)
                if ident in taken:
                    continue
                cl = self.cleavage(ident)
                if cl is None or len(cl.graph.atoms) > width_cap:
                    continue
                taken.add(ident)
                wrong_chosen.append(ident)
                break
            if len(wrong_chosen) >= wrong_target:
                break
        if len(wrong_chosen) < wrong_target:
            combined = np.concatenate([ppm_pool, adj_pool]) if (len(ppm_pool) or len(adj_pool)) else np.zeros(0, np.int32)
            if len(combined):
                for ident in generator.permutation(combined):
                    ident = int(ident)
                    if ident in taken:
                        continue
                    cl = self.cleavage(ident)
                    if cl is None or len(cl.graph.atoms) > width_cap:
                        continue
                    taken.add(ident)
                    wrong_chosen.append(ident)
                    if len(wrong_chosen) >= wrong_target:
                        break

        same_target = target - len(wrong_chosen)
        derived, seeds = [], []
        if self.derivative_decoys and len(rivals):
            derived, seeds = self.derivatives(index, generator)
            if len(derived) + len(seeds) > same_target:
                derived, seeds = [], []
        room = same_target - len(derived)
        hard = take(seeds, len(seeds), room)
        documented = rivals[self.documented[rivals]]
        take(
            [*generator.permutation(topups), *generator.permutation(documented)],
            DOC_BUCKET_V2,
            room,
        )
        take(generator.permutation(rivals[:TOP_RIVALS]), max(0, HARD_BUCKET_V2 - hard), room)
        take(generator.permutation(rivals[TOP_RIVALS:]), BROADER_BUCKET, room)
        for pool in (generator.permutation(rivals), topups):
            take(pool, room, room)
        chosen.extend(derived)
        chosen.extend(wrong_chosen)
        for pool in (rivals, topups):
            take(pool, target)
        return chosen

    def __getitem__(self, request: tuple[int, int]) -> dict:
        index, seed = request
        generator = np.random.default_rng(seed)
        truth = self.items["truth"][index]
        decoys = self.decoys(index, generator)
        candidates: list[int | str] = [truth, *decoys]
        shuffler = generator if self.training else np.random.default_rng(index)
        order = shuffler.permutation(len(candidates))
        candidates = [candidates[i] for i in order]
        label = int(np.flatnonzero(order == 0)[0])
        source = (index + 1) % len(self) if self.mode == "swapped" else index
        spectra = self.spectra_of(source, generator)
        if self.mode == "blind":
            empty = np.zeros((len(spectra["precursors"]), 1), np.float32)
            spectra = spectra | {"mzs": empty, "intensities": empty}
        cleavages = [self.cleavage(c) for c in candidates]
        return assemble_pointwise(
            cleavages,
            spectra,
            label,
            bool(self.items["coconut"][index]),
            truth_id=int(truth),
            metric_key=str(self.items["metric_key"][index]),
            include_swap_inputs=self.training,
        )


def contrastive_batch_size(width: int) -> int:
    if width <= 32:
        return 16
    if width <= 56:
        return 8
    return 4


class ContrastiveSampler(Sampler):
    def __init__(self, dataset: ContrastiveLists, seed: int, epochs: int | None = None):
        self.widths = dataset.widths()
        self.weights = np.array(dataset.items["weight"], np.float64)
        self.unique = len(set(dataset.items["metric_key"]))
        self.seed = seed
        self.epochs = epochs

    def __iter__(self):
        epoch = 0
        while self.epochs is None or epoch < self.epochs:
            generator = np.random.default_rng((self.seed, epoch))
            drawn = generator.choice(
                len(self.weights), self.unique, p=self.weights / self.weights.sum()
            )
            pending: dict[int, list[tuple[int, int]]] = {}
            for place, index in enumerate(drawn.tolist()):
                width = bucket_width(int(self.widths[index]))
                bucket = pending.setdefault(width, [])
                bucket.append((index, int(splitmix_seed(self.seed, epoch, place))))
                if len(bucket) == contrastive_batch_size(width):
                    yield bucket
                    pending[width] = []
            epoch += 1


def validation_batches_contrastive(
    dataset: ContrastiveLists,
) -> list[list[tuple[int, int]]]:
    widths = np.array([bucket_width(int(w)) for w in dataset.widths()])
    batches = []
    for width in np.unique(widths).tolist():
        rows = np.flatnonzero(widths == width)
        size = contrastive_batch_size(width)
        batches += [
            [(int(i), int(i)) for i in rows[start : start + size]]
            for start in range(0, len(rows), size)
        ]
    return batches


def steps_per_epoch_contrastive(dataset: ContrastiveLists, accumulate: int) -> int:
    widths = np.array([bucket_width(int(w)) for w in dataset.widths()])
    weights = np.array(dataset.items["weight"], np.float64)
    avg_bs = sum(
        float(weights[widths == w].sum() / weights.sum()) * contrastive_batch_size(int(w))
        for w in np.unique(widths).tolist()
    )
    unique = len(set(dataset.items["metric_key"]))
    return math.ceil(unique / avg_bs / accumulate)
