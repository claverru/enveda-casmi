import multiprocessing
from collections import defaultdict
from contextlib import suppress
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm import tqdm

from enveda_casmi.chemistry import molecule_key, morgan_generator
from enveda_casmi.data.dataset import BIT_GAPS, GRAPH_CODES, GRAPH_EXTRAS, CompactGraphs
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.inference.member_names import MemberNames
from enveda_casmi.inference.retrieval import graph_names, resident

RDLogger.DisableLog("rdApp.*")

H, C, N, O, F, P, S, Cl, Br, I = EXACT_MASSES

TRANSFORMS = (
    ("demethyl_O", "[O;D2:1][CH3]>>[O:1]", -(C + 2 * H)),
    ("methyl_O", "[O;H1;D1:1]>>[O:1]C", +(C + 2 * H)),
    ("demethyl_N", "[N:1][CH3]>>[N:1]", -(C + 2 * H)),
    ("methyl_N", "[N;H1,H2:1]>>[N:1]C", +(C + 2 * H)),
    ("demethyl_C", "[c,C:1][CH3]>>[c,C:1]", -(C + 2 * H)),
    ("methyl_C_arom", "[cH1:1]>>[c:1]C", +(C + 2 * H)),
    ("methyl_C_aliph", "[CH2,CH1:1]>>[C:1]C", +(C + 2 * H)),
    ("dehydroxyl_arom", "[c:1][OH1;D1]>>[c:1]", -O),
    ("hydroxyl_arom", "[cH1:1]>>[c:1]O", +O),
    ("dehydroxyl_aliph", "[C:1][OH1;D1]>>[C:1]", -O),
    ("hydroxyl_aliph", "[CH2,CH1:1]>>[C:1]O", +O),
    ("deacetyl_O", "[O;D2:1][C;D3](=[O;D1])[CH3]>>[O:1]", -(2 * C + 2 * H + O)),
    ("acetyl_O", "[O;H1;D1:1]>>[O:1]C(=O)C", +(2 * C + 2 * H + O)),
    ("deacetyl_N", "[N:1][C;D3](=[O;D1])[CH3]>>[N:1]", -(2 * C + 2 * H + O)),
    ("acetyl_N", "[N;H1,H2:1]>>[N:1]C(=O)C", +(2 * C + 2 * H + O)),
    ("deformyl_O", "[O;D2:1][CH1;D2]=[O;D1]>>[O:1]", -(C + O)),
    ("formyl_O", "[O;H1;D1:1]>>[O:1]C=O", +(C + O)),
    ("decarboxyl", "[c,C:1][C;D3](=[O;D1])[OH1;D1]>>[c,C:1]", -(C + 2 * O)),
    ("carboxyl_arom", "[cH1:1]>>[c:1]C(=O)O", +(C + 2 * O)),
    ("ester_to_acid", "[C:1](=[O;D1])[O;D2][CH3]>>[C:1](=O)O", -(C + 2 * H)),
    ("acid_to_ester", "[C:1](=[O;D1])[OH1;D1]>>[C:1](=O)OC", +(C + 2 * H)),
    ("reduce_CC", "[C:1]=[C:2]>>[C:1]-[C:2]", +(2 * H)),
    ("oxidize_CC", "[CH1,CH2:1]-[CH1,CH2:2]>>[C:1]=[C:2]", -(2 * H)),
    ("reduce_CO", "[C:1]=[O;D1:2]>>[C:1]-[O:2]", +(2 * H)),
    ("oxidize_CO", "[CH1,CH2:1]-[OH1;D1:2]>>[C:1]=[O:2]", -(2 * H)),
    ("dehydrate", "[CH1,CH2:1]-[C:2][OH1;D1]>>[C:1]=[C:2]", -(2 * H + O)),
    ("hydrate", "[C:1]=[C:2]>>[C:1]-[C:2]O", +(2 * H + O)),
    ("de_epoxide", "[C:1]1[O;D2][C:2]1>>[C:1]=[C:2]", -O),
    ("epoxide", "[C:1]=[C:2]>>[C:1]1O[C:2]1", +O),
    (
        "de_hexose_O",
        "[O;D2:1][CH1]1O[CH1]([CH2][OH1])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",
        -(6 * C + 10 * H + 5 * O),
    ),
    (
        "add_hexose_O",
        "[O;H1;D1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O",
        +(6 * C + 10 * H + 5 * O),
    ),
    (
        "de_deoxyhexose_O",
        "[O;D2:1][CH1]1O[CH1]([CH3])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",
        -(6 * C + 10 * H + 4 * O),
    ),
    (
        "add_deoxyhexose_O",
        "[O;H1;D1:1]>>[O:1]C1OC(C)C(O)C(O)C1O",
        +(6 * C + 10 * H + 4 * O),
    ),
    (
        "de_pentose_O",
        "[O;D2:1][CH1]1O[CH2][CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",
        -(5 * C + 8 * H + 4 * O),
    ),
    ("add_pentose_O", "[O;H1;D1:1]>>[O:1]C1OCC(O)C(O)C1O", +(5 * C + 8 * H + 4 * O)),
    (
        "de_glucuronide_O",
        "[O;D2:1][CH1]1O[CH1]([C;D3](=O)[OH1])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",
        -(6 * C + 8 * H + 6 * O),
    ),
    (
        "add_glucuronide_O",
        "[O;H1;D1:1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O",
        +(6 * C + 8 * H + 6 * O),
    ),
    ("de_prenyl_O", "[O;D2:1][CH2][CH1]=[C;D3]([CH3])[CH3]>>[O:1]", -(5 * C + 8 * H)),
    ("add_prenyl_O", "[O;H1;D1:1]>>[O:1]CC=C(C)C", +(5 * C + 8 * H)),
    ("de_prenyl_C", "[c:1][CH2][CH1]=[C;D3]([CH3])[CH3]>>[c:1]", -(5 * C + 8 * H)),
    ("add_prenyl_C", "[cH1:1]>>[c:1]CC=C(C)C", +(5 * C + 8 * H)),
    ("de_methoxy", "[c:1][O;D2][CH3]>>[c:1]", -(C + 2 * H + O)),
    ("add_methoxy", "[cH1:1]>>[c:1]OC", +(C + 2 * H + O)),
    ("de_chloro", "[c,C:1][Cl;D1]>>[c,C:1]", -(Cl - H)),
    ("add_chloro", "[cH1:1]>>[c:1]Cl", +(Cl - H)),
    (
        "de_sulfate",
        "[O;D2:1][S;D4](=[O;D1])(=[O;D1])[OH1;D1]>>[O:1]",
        -(S + 3 * O),
    ),
    ("add_sulfate", "[O;H1;D1:1]>>[O:1]S(=O)(=O)O", +(S + 3 * O)),
    (
        "de_phosphate",
        "[O;D2:1][P;D4](=[O;D1])([OH1;D1])[OH1;D1]>>[O:1]",
        -(P + 3 * O + H),
    ),
    ("add_phosphate", "[O;H1;D1:1]>>[O:1]P(=O)(O)O", +(P + 3 * O + H)),
)

_DELTA_GROUPS: dict[float, list[int]] = defaultdict(list)
for _idx, (_, _, _dm) in enumerate(TRANSFORMS):
    _DELTA_GROUPS[round(_dm, 5)].append(_idx)
UNIQUE_DELTAS = sorted(_DELTA_GROUPS.keys())
DELTA_ARR = np.array(UNIQUE_DELTAS, dtype=np.float64)
DELTA_RXN_INDICES = tuple(tuple(_DELTA_GROUPS[k]) for k in UNIQUE_DELTAS)

DERIV_MAX_PARENTS = 40
DERIV_MIN_COS = 0.55
DERIV_TOP_K = 20
DERIV_WIDTH = 3
DERIV_PPM = 10.0
DERIV_MIN_TOL = 0.002
DERIV_MAX_PRODUCTS = 12
DERIV_MAX_TAUTOMERS = 16
DERIV_CHUNK = 64

_STATE: dict = {}


def deriv_file(masked: bool, split: str) -> str:
    return f"derivatives-{'masked' if masked else 'class1'}-{split}.parquet"


def deriv_files(folder: Path, masked: bool) -> list[Path]:
    prefix = "derivatives-masked-" if masked else "derivatives-class1-"
    return sorted(folder.glob(f"{prefix}*.parquet"))


def _share(array: np.ndarray):
    array = np.ascontiguousarray(array)
    block = shared_memory.SharedMemory(create=True, size=max(array.nbytes, 1))
    try:
        np.ndarray(array.shape, array.dtype, buffer=block.buf)[...] = array
    except BaseException:
        block.close()
        block.unlink()
        raise
    return block, (block.name, array.shape, array.dtype.str)


def _init_select_worker(shared, q_masses, probs_path, world_idx, min_cos, max_parents):
    RDLogger.DisableLog("rdApp.*")
    blocks = []
    for key, (name, shape, dtype) in shared.items():
        block = shared_memory.SharedMemory(name=name, track=False)
        blocks.append(block)
        _STATE[key] = np.ndarray(shape, np.dtype(dtype), buffer=block.buf)
    _STATE["blocks"] = blocks
    _STATE["q_masses"] = q_masses
    _STATE["q_probs"] = np.load(probs_path, mmap_mode="r")
    _STATE["world_idx"] = world_idx
    _STATE["min_cos"] = min_cos
    _STATE["max_parents"] = max_parents


def _select_parents_chunk(
    indices: np.ndarray,
) -> list[tuple[int, list[tuple[int, int, float]]]]:
    sorted_masses = _STATE["sorted_masses"]
    sorted_fps = _STATE["sorted_fps"]
    order = _STATE["order"]
    q_masses = _STATE["q_masses"]
    q_probs = _STATE["q_probs"]
    world_idx = _STATE["world_idx"]
    min_cos = _STATE["min_cos"]
    max_parents = _STATE["max_parents"]
    out = []
    for qi in indices.tolist():
        mass = float(q_masses[qi])
        tol = max(mass * DERIV_PPM * 1e-6, DERIV_MIN_TOL)
        lows = np.searchsorted(sorted_masses, mass - DELTA_ARR - tol, side="left")
        highs = np.searchsorted(sorted_masses, mass - DELTA_ARR + tol, side="right")
        p_parts = []
        d_parts = []
        for di, (lo, hi) in enumerate(zip(lows, highs, strict=True)):
            if hi > lo:
                p_parts.append(np.arange(lo, hi, dtype=np.int64))
                d_parts.append(np.full(hi - lo, di, dtype=np.int16))
        if not p_parts:
            out.append((qi, []))
            continue
        p_idx = np.concatenate(p_parts)
        d_id = np.concatenate(d_parts)
        p_vec = np.asarray(q_probs[qi, world_idx, :], dtype=np.float32).clip(
            1e-6, 1.0 - 1e-6
        )
        unit = p_vec / max(float(np.linalg.norm(p_vec)), 1e-9)
        bits = np.unpackbits(sorted_fps[p_idx], axis=1).astype(np.float32)
        cos = (bits @ unit) / np.sqrt(np.maximum(bits.sum(axis=1), 1.0))
        keep = np.flatnonzero(cos >= min_cos)
        if not len(keep):
            out.append((qi, []))
            continue
        if len(keep) > max_parents:
            sub = cos[keep]
            top = np.argpartition(-sub, max_parents - 1)[:max_parents]
            keep = keep[top]
        keep = keep[np.argsort(-cos[keep])]
        out.append(
            (
                qi,
                [
                    (int(order[p_idx[pos]]), int(d_id[pos]), float(cos[pos]))
                    for pos in keep
                ],
            )
        )
    return out


def _init_expand_pool(probs_path, world_idx, top_k):
    _STATE["q_probs"] = np.load(probs_path, mmap_mode="r")
    _STATE["world_idx"] = world_idx
    _STATE["top_k"] = top_k
    _init_expand_worker()


def _init_expand_worker():
    RDLogger.DisableLog("rdApp.*")
    _STATE["rxns"] = [AllChem.ReactionFromSmarts(smarts) for _, smarts, _ in TRANSFORMS]
    _STATE["mgen"] = morgan_generator(2, 4096)
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(DERIV_MAX_TAUTOMERS)
    te.SetMaxTransforms(DERIV_MAX_TAUTOMERS)
    _STATE["te"] = te


def _expand_chunk(
    batch: list[tuple[int, list[tuple[str, int, float]]]],
) -> list[tuple[int, list[str], list[float]]]:
    rxns = _STATE["rxns"]
    mgen = _STATE["mgen"]
    te = _STATE["te"]
    q_probs = _STATE["q_probs"]
    world_idx = _STATE["world_idx"]
    top_k = _STATE["top_k"]
    out = []
    for qi, plist in batch:
        if not plist:
            out.append((qi, [], []))
            continue
        p_vec = np.asarray(q_probs[qi, world_idx, :], dtype=np.float32).clip(
            1e-6, 1.0 - 1e-6
        )
        lo = np.log(p_vec) - np.log(1.0 - p_vec)
        lr = float(np.log(1.0 - p_vec).sum())
        seen_smi: dict[str, tuple[float, Chem.Mol, float]] = {}
        for smi, d_id, pcos in plist:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            for r_idx in DELTA_RXN_INDICES[d_id]:
                prods = ()
                with suppress(ValueError, RuntimeError, TypeError):
                    prods = rxns[r_idx].RunReactants(
                        (mol,), maxProducts=DERIV_MAX_PRODUCTS
                    )
                for tup in prods:
                    if len(tup) != 1:
                        continue
                    pmol = tup[0]
                    with suppress(ValueError, RuntimeError, TypeError):
                        Chem.SanitizeMol(pmol)
                        Chem.RemoveStereochemistry(pmol)
                        psmi = Chem.MolToSmiles(pmol)
                        prev = seen_smi.get(psmi)
                        if prev is not None:
                            if pcos > prev[2]:
                                seen_smi[psmi] = (prev[0], prev[1], pcos)
                            continue
                        fp = mgen.GetFingerprintAsNumPy(pmol).astype(np.float32)
                        bern = float(fp @ lo + lr)
                        seen_smi[psmi] = (bern, pmol, pcos)
        if not seen_smi:
            out.append((qi, [], []))
            continue
        ranked = sorted(seen_smi.items(), key=lambda kv: -kv[1][0])[: top_k + 8]
        smiles_out: list[str] = []
        cos_out: list[float] = []
        seen_keys: set[str] = set()
        for _, (_, pmol, pcos) in ranked:
            if len(smiles_out) >= top_k:
                break
            with suppress(ValueError, RuntimeError, TypeError):
                can = te.Canonicalize(pmol)
                target = can if can is not None else pmol
                key = molecule_key(target)
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)
                smiles_out.append(Chem.MolToSmiles(target))
                cos_out.append(pcos)
        out.append((qi, smiles_out, cos_out))
    return out


def _load_parent_index(
    root: Path,
    config,
    pool_dir: Path,
    retrieval_dir: Path,
    exclude_holdout_noncoc: bool,
):
    s2_dir = config.structures_dir
    s2 = pl.read_parquet(
        s2_dir / "structures.parquet", columns=["metric_key", "smiles", "mass"]
    )
    s2_fps = np.load(s2_dir / "fingerprints.npy")
    s2_total = s2.height
    if exclude_holdout_noncoc:
        mols = pl.read_parquet(
            root / "molecules.parquet", columns=["metric_key", "coconut"]
        )
        banned_keys = set(mols.filter(~pl.col("coconut"))["metric_key"].to_list())
        keep_s2 = np.array(
            [k not in banned_keys for k in s2["metric_key"].to_list()], dtype=bool
        )
    else:
        keep_s2 = np.ones(s2_total, dtype=bool)
    s2_masses = s2["mass"].to_numpy().astype(np.float64)[keep_s2]
    s2_fps = s2_fps[keep_s2]
    s2_smiles = [
        s for s, keep in zip(s2["smiles"].to_list(), keep_s2, strict=True) if keep
    ]
    s2_n = len(s2_smiles)

    pool_coc = np.load(retrieval_dir / "pool" / "coconut.npy", mmap_mode="r")
    coc_ids = np.flatnonzero(pool_coc > 0).astype(np.int64)
    pool_masses_path = root / "pool_masses.npy"
    if not pool_masses_path.exists():
        import torch

        from enveda_casmi.inference.retrieval import pool_masses as compute_pool_masses

        pm = compute_pool_masses(
            pool_dir, torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        pm = np.load(pool_masses_path, mmap_mode="r")
    coc_masses = np.asarray(pm[coc_ids], dtype=np.float64)
    graphs = CompactGraphs(pool_dir, config.fingerprint.bits)
    graphs.gaps = resident(pool_dir / BIT_GAPS)
    coc_fps = np.empty((len(coc_ids), config.fingerprint.bits // 8), dtype=np.uint8)
    for s0 in range(0, len(coc_ids), 32_768):
        s1 = min(s0 + 32_768, len(coc_ids))
        coc_fps[s0:s1] = np.packbits(graphs.fingerprints(coc_ids[s0:s1]) > 0, axis=1)

    all_masses = np.concatenate([s2_masses, coc_masses])
    all_fps = np.concatenate([s2_fps, coc_fps], axis=0)
    order = np.argsort(all_masses, kind="stable")
    return {
        "sorted_masses": all_masses[order],
        "sorted_fps": all_fps[order],
        "order": order,
        "s2_smiles": s2_smiles,
        "s2_n": s2_n,
        "s2_total": s2_total,
        "coc_ids": coc_ids,
        "pool_dir": pool_dir,
    }


def write_derivatives(
    root: Path,
    pack: Path,
    config,
    pool_dir: Path,
    retrieval_dir: Path,
    member_names: Path | None = None,
    workers: int = 12,
    worlds: tuple[int, ...] = (0, 1),
    split: str = "all",
    exclude_holdout_noncoc: bool = False,
    min_cos: float = DERIV_MIN_COS,
    max_parents: int = DERIV_MAX_PARENTS,
    top_k: int = DERIV_TOP_K,
) -> None:
    from enveda_casmi.crossencoder.store import MOLECULES, PROBABILITIES

    molecules = pl.read_parquet(root / MOLECULES, columns=["molecule_id", "mass"])
    mol_ids = molecules["molecule_id"].to_list()
    q_masses = molecules["mass"].to_numpy().astype(np.float64)
    q_probs = np.load(pack / PROBABILITIES, mmap_mode="r")
    n_mols = len(mol_ids)
    parent = _load_parent_index(
        root, config, pool_dir, retrieval_dir, exclude_holdout_noncoc
    )
    mn = MemberNames.load(member_names) if member_names is not None else None
    s2_n = parent["s2_n"]
    s2_smiles = parent["s2_smiles"]
    coc_ids = parent["coc_ids"]
    offset = parent["s2_total"]

    for world_idx in worlds:
        _STATE.clear()
        _STATE.update(
            {
                "sorted_masses": parent["sorted_masses"],
                "sorted_fps": parent["sorted_fps"],
                "order": parent["order"],
                "q_masses": q_masses,
                "q_probs": q_probs,
                "world_idx": world_idx,
                "min_cos": min_cos,
                "max_parents": max_parents,
                "top_k": top_k,
            }
        )
        idx_chunks = [
            np.arange(s, min(s + DERIV_CHUNK, n_mols), dtype=np.int64)
            for s in range(0, n_mols, DERIV_CHUNK)
        ]
        picked_all: list[list[tuple[int, int, float]]] = [[] for _ in range(n_mols)]
        need_pool: set[int] = set()
        if workers > 1:
            shared = {}
            blocks = []
            try:
                for key in ("sorted_masses", "sorted_fps", "order"):
                    block, spec = _share(parent[key])
                    blocks.append(block)
                    shared[key] = spec
                with multiprocessing.get_context("spawn").Pool(
                    workers,
                    initializer=_init_select_worker,
                    initargs=(
                        shared,
                        q_masses,
                        pack / PROBABILITIES,
                        world_idx,
                        min_cos,
                        max_parents,
                    ),
                ) as pool:
                    for part in tqdm(
                        pool.imap(_select_parents_chunk, idx_chunks),
                        total=len(idx_chunks),
                        desc=f"deriv parents w{world_idx}",
                        mininterval=10,
                    ):
                        for qi, pk in part:
                            picked_all[qi] = pk
                            for orig, _, _ in pk:
                                if orig >= s2_n:
                                    need_pool.add(int(coc_ids[orig - s2_n]))
            finally:
                for block in blocks:
                    block.close()
                    block.unlink()
        else:
            for chunk in tqdm(
                idx_chunks, desc=f"deriv parents w{world_idx}", mininterval=10
            ):
                for qi, pk in _select_parents_chunk(chunk):
                    picked_all[qi] = pk
                    for orig, _, _ in pk:
                        if orig >= s2_n:
                            need_pool.add(int(coc_ids[orig - s2_n]))

        need_arr = np.array(sorted(need_pool), dtype=np.int64)
        pool_map: dict[int, str] = {}
        if len(need_arr):
            if mn is not None:
                names = mn.names(need_arr + offset)
            else:
                graphs = CompactGraphs(pool_dir, config.fingerprint.bits)
                graphs.codes = resident(pool_dir / GRAPH_CODES)
                graphs.extras = resident(pool_dir / GRAPH_EXTRAS)
                names = graph_names(graphs, need_arr)
            for pid, item in zip(need_arr.tolist(), names, strict=True):
                if item and item[0]:
                    pool_map[pid] = item[0]

        expand_tasks = []
        for qi, pk in enumerate(picked_all):
            plist = []
            for orig, d_id, pcos in pk:
                smi = (
                    s2_smiles[orig]
                    if orig < s2_n
                    else pool_map.get(int(coc_ids[orig - s2_n]))
                )
                if smi:
                    plist.append((smi, d_id, pcos))
            expand_tasks.append((qi, plist))

        exp_chunks = [expand_tasks[s : s + 32] for s in range(0, n_mols, 32)]
        smiles_col: list[list[str]] = [[] for _ in range(n_mols)]
        cos_col: list[list[float]] = [[] for _ in range(n_mols)]
        if workers > 1:
            with multiprocessing.get_context("spawn").Pool(
                workers,
                initializer=_init_expand_pool,
                initargs=(pack / PROBABILITIES, world_idx, top_k),
            ) as pool:
                for part in tqdm(
                    pool.imap(_expand_chunk, exp_chunks),
                    total=len(exp_chunks),
                    desc=f"deriv expand w{world_idx}",
                    mininterval=10,
                ):
                    for qi, smis, coss in part:
                        smiles_col[qi] = smis
                        cos_col[qi] = coss
        else:
            _init_expand_worker()
            for chunk in tqdm(
                exp_chunks, desc=f"deriv expand w{world_idx}", mininterval=10
            ):
                for qi, smis, coss in _expand_chunk(chunk):
                    smiles_col[qi] = smis
                    cos_col[qi] = coss

        frame = pl.DataFrame(
            {
                "molecule_id": mol_ids,
                "deriv_smiles": smiles_col,
                "deriv_cos": cos_col,
            },
            schema_overrides={
                "deriv_smiles": pl.List(pl.String),
                "deriv_cos": pl.List(pl.Float32),
            },
        )
        target = pack / deriv_file(world_idx == 1, split)
        staged = target.with_suffix(".partial")
        frame.write_parquet(staged)
        staged.rename(target)
        _STATE.clear()


def derivative_features(frame: pl.DataFrame) -> np.ndarray:
    rank = frame["deriv_rank"].to_numpy().astype(np.float32)
    cos = frame["deriv_cos"].to_numpy().astype(np.float32)
    listed = rank >= 0
    return np.stack(
        [
            listed.astype(np.float32),
            np.where(listed, 1.0 / np.maximum(rank + 1.0, 1.0), 0.0),
            np.where(listed, cos, 0.0),
        ],
        axis=1,
    ).astype(np.float32)
