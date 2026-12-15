import gc
import json
import multiprocessing
import resource
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import rdkit
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

from enveda_casmi.chemistry import molecule_key, morgan_generator
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.crossencoder.candidates import (
    Registry,
    finished,
    load_members,
    pool_key_priors,
    world_frame,
)
from enveda_casmi.crossencoder.derivatives import (
    DELTA_ARR,
    DELTA_RXN_INDICES,
    DERIV_MAX_PARENTS,
    DERIV_MAX_PRODUCTS,
    DERIV_MAX_TAUTOMERS,
    DERIV_MIN_COS,
    DERIV_MIN_TOL,
    DERIV_PPM,
    DERIV_TOP_K,
    TRANSFORMS,
    deriv_file,
)
from enveda_casmi.crossencoder.extra import extend_sources
from enveda_casmi.crossencoder.priors import (
    ADDUCT_MODEL,
    DEPOSITOR_CLASSES,
    DEPOSITORS,
    E180_ONLY_NON_NP,
    LOGITS,
    MOLECULE_PRIORS,
    NPX_DIR,
    PRIORS_DIR,
    STRUCTURE_PRIORS,
    AdductModel,
    adduct_ids,
    adduct_patterns,
    has_v3_priors,
    npx_v2_scores,
)
from enveda_casmi.crossencoder.queries import CONFIG as QUERY_CONFIG
from enveda_casmi.crossencoder.stages import POOL_MASSES, Structures, structure_holder
from enveda_casmi.crossencoder.store import (
    CONDITION_SLOTS,
    CONDITION_VECTOR,
    DEPTH_LISTED,
    MATCH_CLASS,
    MATCH_HEIGHT,
    MATCH_MZ,
    MEMBERS,
    MOLECULES,
    OVERFETCH,
    PACKS,
    PARTNERS,
    PROBABILITIES,
    RAW_CLASS,
    RAW_HEIGHT,
    RAW_MZ,
    RAW_RANK,
    RAW_SLOT,
    REFERENCE,
    STRUCTURES_DIR,
    TOP_FORMULAS,
    candidate_file,
    fingerprint_file,
    novo_file,
    spectral_file,
)
from enveda_casmi.crossencoder.worlds import BANNED
from enveda_casmi.data.dataset import (
    BIT_GAPS,
    FORMULAS,
    GRAPH_CODES,
    GRAPH_EXTRAS,
    BitGaps,
    CompactGraphs,
    decode_gaps_gpu,
)
from enveda_casmi.data.dataset import STRUCTURES as DS_STRUCTURES
from enveda_casmi.formulas import EXACT_MASSES
from enveda_casmi.inference import retrieval
from enveda_casmi.inference.member_names import (
    KEYS as MN_KEYS,
)
from enveda_casmi.inference.member_names import (
    MANIFEST as MN_MANIFEST,
)
from enveda_casmi.inference.member_names import (
    OFFSETS as MN_OFFSETS,
)
from enveda_casmi.inference.member_names import (
    SMILES as MN_SMILES,
)
from enveda_casmi.inference.ranking import (
    Structure,
    StructureSources,
    log_cid,
)
from enveda_casmi.inference.retrieval import (
    CANDIDATE_CHUNK,
    EPSILON,
    MOLECULE_BATCH,
    POOL_PRIORS,
    PRERANKER,
    PRIOR_FILES,
    ROWS,
    Preranker,
    formula_masses,
    graph_names,
    merged_top,
    pool_formulas,
    pool_masses,
    prior_columns,
    prior_features,
    resident,
    window,
)
from enveda_casmi.inference.retrieval import (
    MASSES as RET_MASSES,
)
from enveda_casmi.kaggle import discover_data_root
from scripts.pipeline.predict_ranker import build_set, link_references, written_config

SPLIT = "test"
PACK = "joint"
_REACT_STATE: dict = {}


class ExtractedPool:
    def __init__(
        self,
        masses: np.ndarray,
        id_map: dict[int, int],
        fps_packed: np.ndarray,
        formulas: np.ndarray,
        priors: np.ndarray,
        names_map: dict[int, tuple[str | None, str | None]],
    ):
        self.masses = masses
        self.id_map = id_map
        self.fps_packed = fps_packed
        self.formulas = formulas
        self.priors_arr = priors
        self.names_map = names_map

    def _rows(self, ids: np.ndarray) -> np.ndarray:
        return np.array([self.id_map[int(i)] for i in ids], dtype=np.int64)

    def names(self, ids: np.ndarray) -> list[tuple[str | None, str | None]]:
        return [self.names_map[int(i)] for i in ids.tolist()]

    def fingerprints(self, ids: np.ndarray) -> np.ndarray:
        idx = self._rows(ids)
        return np.unpackbits(self.fps_packed[idx], axis=1)

    def formulas_of(self, ids: np.ndarray) -> np.ndarray:
        return self.formulas[self._rows(ids)]

    def priors(self, ids: np.ndarray) -> np.ndarray:
        return self.priors_arr[self._rows(ids)]


def _pool_structures_override(self, ids: np.ndarray) -> dict[int, Structure]:
    unique = np.unique(ids)
    if len(unique) == 0:
        return {}
    names = self.pool.names(unique)
    bits = self.pool.fingerprints(unique).astype(bool)
    formulas = self.pool.formulas_of(unique)
    priors = self.pool.priors(unique)
    found = {}
    for row, (item, (smiles, key)) in enumerate(
        zip(unique.tolist(), names, strict=True)
    ):
        if key is not None:
            coconut, cid, substances, articles = priors[row]
            found[item] = Structure(
                key,
                smiles,
                bits[row],
                formulas[row],
                float(coconut),
                log_cid(cid),
                float(np.log1p(substances)),
                float(np.log1p(articles)),
            )
    return found


def _init_react_worker() -> None:
    RDLogger.DisableLog("rdApp.*")
    _REACT_STATE["rxns"] = [AllChem.ReactionFromSmarts(smarts) for _, smarts, _ in TRANSFORMS]
    _REACT_STATE["mgen"] = morgan_generator(2, 4096)
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(DERIV_MAX_TAUTOMERS)
    te.SetMaxTransforms(DERIV_MAX_TAUTOMERS)
    _REACT_STATE["te"] = te


def _react_batch(tasks: list[tuple[str, int]]) -> list[tuple[tuple[str, int], list[tuple[str, np.ndarray]]]]:
    rxns = _REACT_STATE["rxns"]
    mgen = _REACT_STATE["mgen"]
    results = []
    for smi, d_id in tasks:
        mol = Chem.MolFromSmiles(smi)
        prods_out: list[tuple[str, np.ndarray]] = []
        if mol is not None:
            seen_local: set[str] = set()
            for r_idx in DELTA_RXN_INDICES[d_id]:
                prods = ()
                with suppress(ValueError, RuntimeError, TypeError):
                    prods = rxns[r_idx].RunReactants((mol,), maxProducts=DERIV_MAX_PRODUCTS)
                for tup in prods:
                    if len(tup) != 1:
                        continue
                    pmol = tup[0]
                    with suppress(ValueError, RuntimeError, TypeError):
                        Chem.SanitizeMol(pmol)
                        Chem.RemoveStereochemistry(pmol)
                        psmi = Chem.MolToSmiles(pmol)
                        if psmi in seen_local:
                            continue
                        seen_local.add(psmi)
                        fp = mgen.GetFingerprintAsNumPy(pmol)
                        on_bits = np.flatnonzero(fp).astype(np.uint16)
                        prods_out.append((psmi, on_bits))
        results.append(((smi, d_id), prods_out))
    return results


def _canon_batch(psmis: list[str]) -> list[tuple[str, tuple[str, str] | None]]:
    te = _REACT_STATE["te"]
    out = []
    for psmi in psmis:
        res = None
        pmol = Chem.MolFromSmiles(psmi)
        if pmol is not None:
            with suppress(ValueError, RuntimeError, TypeError):
                can = te.Canonicalize(pmol)
                target = can if can is not None else pmol
                key = molecule_key(target)
                if key:
                    res = (Chem.MolToSmiles(target), key)
        out.append((psmi, res))
    return out


def _parse_text_batch(texts: list[str]):
    from enveda_casmi.chemistry import canonical_molecule
    from enveda_casmi.crossencoder.candidates import _parse_molecule

    return [(t, _parse_molecule(canonical_molecule(t))) for t in texts]


def _init_parse_worker(fp_cfg) -> None:
    from enveda_casmi.crossencoder.candidates import _init_parsing

    RDLogger.DisableLog("rdApp.*")
    _init_parsing(fp_cfg)


def _read_member_names_seq(
    member_names: Path,
    ids: np.ndarray,
    total_pool_len: int,
    chunk_bytes: int = 64 * 1024 * 1024,
) -> list[tuple[str | None, str | None]]:
    built = json.loads((member_names / MN_MANIFEST).read_text())["rdkit"]
    if built != rdkit.__version__:
        raise ValueError(
            f"member names built with rdkit {built}, running {rdkit.__version__}"
        )
    if not len(ids):
        return []
    keys = np.load(member_names / MN_KEYS)
    adj_ids = np.asarray(ids, dtype=np.int64) + (len(keys) - total_pool_len)
    adj_sorted, inv = np.unique(adj_ids, return_inverse=True)
    keys_list = keys[adj_sorted].tolist()
    del keys
    offsets = np.load(member_names / MN_OFFSETS)
    starts = offsets[adj_sorted].tolist()
    ends = offsets[adj_sorted + 1].tolist()
    del offsets
    out: list[tuple[str | None, str | None]] = [(None, None)] * len(adj_sorted)
    with (member_names / MN_SMILES).open("rb") as f:
        ver = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, ver)
        if dtype != np.dtype(np.uint8) or len(shape) != 1 or fortran:
            raise ValueError(f"unexpected smiles.npy layout: {shape} {dtype} {fortran}")
        total_len = int(shape[0])
        c0 = c1 = 0
        chunk = b""
        for pos, (s, e, k) in enumerate(zip(starts, ends, keys_list, strict=True)):
            if not k:
                continue
            k_str = k.decode()
            if e <= s:
                out[pos] = ("", k_str)
                continue
            while c1 <= s:
                c0 = c1
                chunk = f.read(min(chunk_bytes, total_len - c0))
                if not chunk:
                    raise EOFError(f"unexpected EOF in {member_names / MN_SMILES}")
                c1 = c0 + len(chunk)
            if e <= c1:
                smi_bytes = chunk[s - c0 : e - c0]
            else:
                parts = [chunk[s - c0 :]]
                while c1 < e:
                    c0 = c1
                    chunk = f.read(min(chunk_bytes, total_len - c0))
                    if not chunk:
                        raise EOFError(f"unexpected EOF in {member_names / MN_SMILES}")
                    c1 = c0 + len(chunk)
                    parts.append(chunk[: max(0, min(e, c1) - c0)])
                smi_bytes = b"".join(parts)
            out[pos] = (smi_bytes.decode(), k_str)
    return [out[i] for i in inv.tolist()]


def _lookup_pool_names(
    pool_ids: np.ndarray,
    pool_dir: Path,
    extra_rows: pl.DataFrame,
    pool_size: int,
    bits: int,
    member_names: Path | None,
    workers: int,
) -> dict[int, tuple[str | None, str | None]]:
    if not len(pool_ids):
        return {}
    unique = np.unique(pool_ids)
    out: dict[int, tuple[str | None, str | None]] = {}
    inside = unique < pool_size
    in_ids = unique[inside]
    ext_ids = unique[~inside] - pool_size
    if len(ext_ids):
        ext = extra_rows[ext_ids.tolist()]
        for pid, s, k in zip(unique[~inside].tolist(), ext["smiles"].to_list(), ext["metric_key"].to_list(), strict=True):
            out[pid] = (s, k)
    if len(in_ids):
        if member_names is not None:
            names = _read_member_names_seq(
                member_names, in_ids, pool_size + extra_rows.height
            )
        else:
            prev_workers = retrieval.DECODE_WORKERS
            retrieval.DECODE_WORKERS = max(1, workers)
            graphs = CompactGraphs(pool_dir, bits)
            graphs.codes = np.load(pool_dir / GRAPH_CODES, mmap_mode="r")
            graphs.extras = np.load(pool_dir / GRAPH_EXTRAS, mmap_mode="r")
            names = graph_names(graphs, in_ids)
            retrieval.DECODE_WORKERS = prev_workers
        for pid, item in zip(in_ids.tolist(), names, strict=True):
            out[pid] = item
    return out


class FastPrepCLI(CLISettings):
    model_config = describe("Shared 5-unit Pool, Derivatives, Candidates, and Priors builder (CLASS_TWO only)")

    joints: tuple[Path, ...] = Field(description="Joint directories per unit")
    extras: tuple[Path, ...] = Field(description="Bank-extra directories per unit")
    works: tuple[Path, ...] = Field(description="Work directories per unit (packs/joint populated)")
    priors: Path = Field(description="Priors source directory")
    data_root: Path | None = Field(default=None, description="Directory of test.parquet")
    pool: Path = Field(default=Path("data/prepared/pretraining-v1.1-da70167cce11"), description="Structure pool")
    retrieval_dir: Path = Field(default=Path("data/prepared/retrieval-v1-62af54aa18f0"), description="Retrieval cache")
    pool_keys: Path | None = Field(
        default=None,
        description="Metric-key codes of the structure pool in pool order (claverru/casmi-pool-keys-v2 keys.parquet)",
    )
    structures: Path = Field(default=STRUCTURES_DIR, description="Structures bundle directory")
    members: Path = Field(default=MEMBERS, description="Database members parquet")
    member_names: Path | None = Field(default=None, description="Stored member names directory")
    depth: int = Field(default=DEPTH_LISTED, description="Candidate depth")
    workers: int = Field(default=4, description="CPU worker processes")
    threads: int = Field(default=4, description="Torch threads")

    def cli_cmd(self) -> None:
        if self.pool_keys is not None and not self.pool_keys.is_file():
            raise FileNotFoundError(
                f"{self.pool_keys} is missing: mount claverru/casmi-pool-keys-v2 and pass --pool-keys"
            )
        keys_path = self.pool_keys
        t0 = time.perf_counter()
        torch.set_float32_matmul_precision("high")
        torch.set_num_threads(self.threads)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data_root = self.data_root or discover_data_root()
        n_units = len(self.works)
        if not n_units:
            raise ValueError("works must not be empty")
        if len(self.joints) != n_units or len(self.extras) != n_units:
            raise ValueError("works, joints, and extras must have equal length")
        timings = {}

        t_s = time.perf_counter()
        config_path = written_config(self.joints[0], self.works[0])
        local = load_config(config_path)
        build_set(data_root, self.works[0], config_path)
        shared_set_files = [
            MOLECULES,
            "test.parquet",
            BANNED,
            REFERENCE,
            PARTNERS,
            RAW_MZ,
            RAW_HEIGHT,
            RAW_RANK,
            RAW_SLOT,
            RAW_CLASS,
            MATCH_MZ,
            MATCH_HEIGHT,
            MATCH_CLASS,
            "match_band_mz.npy",
            "match_band_height.npy",
            CONDITION_SLOTS,
            CONDITION_VECTOR,
            QUERY_CONFIG,
        ]
        for w in self.works[1:]:
            w.mkdir(parents=True, exist_ok=True)
            for fname in shared_set_files:
                src = self.works[0] / fname
                dst = w / fname
                if src.exists():
                    if dst.is_symlink():
                        dst.unlink()
                    if not dst.exists():
                        dst.symlink_to(src.resolve())
        for w, ex in zip(self.works, self.extras, strict=True):
            link_references(ex, w)
        timings["set_and_refs"] = round(time.perf_counter() - t_s, 2)

        t_p0 = time.perf_counter()
        molecules_df = pl.read_parquet(self.works[0] / MOLECULES)
        q_masses = molecules_df["mass"].to_numpy().astype(np.float64)
        mol_ids = molecules_df["molecule_id"].to_list()
        n_mols = len(mol_ids)

        pool_masses_path = self.works[0] / POOL_MASSES
        if not pool_masses_path.exists():
            pm_main = pool_masses(self.pool, device)
            np.save(pool_masses_path, pm_main)
        else:
            pm_main = np.load(pool_masses_path)

        n_bits = local.fingerprint.bits
        pool_bits = BitGaps(self.pool, n_bits)
        pool_bits.gaps = resident(self.pool / BIT_GAPS)
        ext_dir = self.retrieval_dir / ROWS
        extra_bits = BitGaps(ext_dir, n_bits)
        extra_bits.gaps = resident(ext_dir / BIT_GAPS)
        extra_formulas = np.load(ext_dir / FORMULAS)
        extra_rows = pl.read_parquet(ext_dir / DS_STRUCTURES, columns=["metric_key", "smiles"])
        pool_size = len(pool_bits.gap_offsets) - 1
        rpool_masses = np.concatenate([pm_main, np.load(ext_dir / RET_MASSES)])
        pool_prior_dir = self.retrieval_dir / POOL_PRIORS
        pool_prior_arrs = [resident(pool_prior_dir / name) for name in PRIOR_FILES]
        ext_prior_arrs = [resident(ext_dir / name) for name in PRIOR_FILES]

        def _pool_priors(
            ids: np.ndarray,
            pp_arrs=pool_prior_arrs,
            ep_arrs=ext_prior_arrs,
        ) -> np.ndarray:
            inside = ids < pool_size
            in_ids = ids[inside]
            ex_ids = ids[~inside] - pool_size
            out = np.empty((len(ids), 4), dtype=np.float64)
            if len(in_ids):
                out[inside] = np.column_stack([arr[in_ids].astype(np.float64) for arr in pp_arrs])
            if len(ex_ids):
                out[~inside] = np.column_stack([arr[ex_ids].astype(np.float64) for arr in ep_arrs])
            return out

        def _packbits_gpu(bits_bool_t: torch.Tensor) -> np.ndarray:
            if len(bits_bool_t) == 0:
                return np.zeros((0, n_bits // 8), dtype=np.uint8)
            p_shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=device)
            return ((bits_bool_t.view(-1, n_bits // 8, 8).to(torch.uint8) << p_shifts).sum(dim=-1, dtype=torch.uint8)).cpu().numpy()

        def _decode_pool_gpu(
            ids: np.ndarray,
            dtype: torch.dtype,
            pb=pool_bits,
            eb=extra_bits,
        ) -> torch.Tensor:
            inside = ids < pool_size
            if inside.all():
                g, s = pb.gap_slices(ids)
                return decode_gaps_gpu(g, s, n_bits, device, dtype)
            if not inside.any():
                g, s = eb.gap_slices(ids - pool_size)
                return decode_gaps_gpu(g, s, n_bits, device, dtype)
            g_in, s_in = pb.gap_slices(ids[inside])
            g_ex, s_ex = eb.gap_slices(ids[~inside] - pool_size)
            out = torch.empty((len(ids), n_bits), device=device, dtype=dtype)
            in_t = torch.from_numpy(inside).to(device)
            out[in_t] = decode_gaps_gpu(g_in, s_in, n_bits, device, dtype)
            out[~in_t] = decode_gaps_gpu(g_ex, s_ex, n_bits, device, dtype)
            return out

        def _fetch_pool_chunk(
            ids: np.ndarray,
            pb=pool_bits,
            eb=extra_bits,
            rm=rpool_masses,
        ):
            inside = ids < pool_size
            g_in, s_in = pb.gap_slices(ids[inside]) if inside.any() else (np.zeros(0, np.uint8), np.zeros(0, np.int64))
            g_ex, s_ex = eb.gap_slices(ids[~inside] - pool_size) if (~inside).any() else (np.zeros(0, np.uint8), np.zeros(0, np.int64))
            return inside, g_in, s_in, g_ex, s_ex, prior_features(_pool_priors(ids)), rm[ids]

        holder = structure_holder(local, n_bits)
        holder.fingerprints = holder.fingerprints.to(device)
        holder.formulas = holder.formulas.to(device)
        holder.shifts = holder.shifts.to(device)

        preranker = Preranker.load(self.structures / PRERANKER, device)
        labelled_priors_dir = self.structures
        ppm = local.generation.mass_tolerance_ppm

        pool_order = np.argsort(rpool_masses, kind="stable").astype(np.int32)
        sorted_pool_masses = rpool_masses[pool_order]
        labelled_masses = formula_masses(holder.formulas).cpu().numpy()
        labelled_order = np.argsort(labelled_masses, kind="stable").astype(np.int32)
        sorted_labelled_masses = labelled_masses[labelled_order]

        pool_lows, pool_highs = window(sorted_pool_masses, q_masses, ppm)
        own_lows, own_highs = window(sorted_labelled_masses, q_masses, ppm)

        u_unit, u_lo, u_lr, probs_all = [], [], [], []
        for w in self.works:
            pr = np.load(w / PACKS / PACK / PROBABILITIES)[:, 1]
            probs_all.append(pr)
            pt = torch.from_numpy(pr.astype(np.float32)).to(device).clamp(EPSILON, 1 - EPSILON)
            u_unit.append(pt / pt.norm(dim=1, keepdim=True))
            u_lo.append(pt.log() - (1 - pt).log())
            u_lr.append((1 - pt).log().sum(dim=1, keepdim=True))

        fetched = round(OVERFETCH * self.depth)
        fp_ids = [[None] * n_mols for _ in range(n_units)]
        fp_scores = [[None] * n_mols for _ in range(n_units)]
        batches = np.argsort(q_masses, kind="stable")
        U_unit = U_lo = U_lr = None

        with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as prefetch:
            for start in range(0, len(batches), MOLECULE_BATCH):
                chosen = batches[start : start + MOLECULE_BATCH]
                bs = len(chosen)
                mass_t = torch.from_numpy(q_masses[chosen]).to(device).unsqueeze(1)
                reach = mass_t * ppm * 1e-6
                best = [
                    (
                        torch.full((bs, 0), -torch.inf, device=device),
                        torch.zeros((bs, 0), dtype=torch.int64, device=device),
                    )
                    for _ in range(n_units)
                ]
                U_unit = torch.cat([t[chosen] for t in u_unit], dim=0)
                U_lo = torch.cat([t[chosen] for t in u_lo], dim=0)
                U_lr = torch.cat([t[chosen] for t in u_lr], dim=0)

                ids_own = np.unique(np.concatenate([labelled_order[own_lows[i] : own_highs[i]] for i in chosen]))
                for first in range(0, len(ids_own), CANDIDATE_CHUNK):
                    ids = ids_own[first : first + CANDIDATE_CHUNK]
                    cand_m = torch.from_numpy(labelled_masses[ids]).to(device)
                    pri = torch.from_numpy(prior_columns(labelled_priors_dir, ids)).float().to(device)
                    bits = holder.unpack(torch.from_numpy(ids.astype(np.int64)).to(device)).float()
                    on = bits.sum(dim=1)
                    cos_all = (U_unit @ bits.T) / on.sqrt().clamp(min=1e-9)
                    bern_all = U_lo @ bits.T + U_lr
                    err = ((cand_m.unsqueeze(0) - mass_t).abs() / mass_t * 1e6).float()
                    names = torch.from_numpy(ids.astype(np.int64)).to(device)
                    outside = (cand_m.unsqueeze(0) - mass_t).abs() > reach
                    for u in range(n_units):
                        s0, s1 = u * bs, (u + 1) * bs
                        cols = [cos_all[s0:s1], bern_all[s0:s1], err] + [
                            c.unsqueeze(0).expand(bs, -1) for c in pri.T
                        ]
                        vals = ((torch.stack(cols, dim=-1) - preranker.mean) / preranker.scale) @ preranker.weights
                        best[u] = merged_top(best[u], fetched, vals.masked_fill(outside, -torch.inf), cand_m, mass_t, reach, names)

                ids_pool = np.unique(np.concatenate([pool_order[pool_lows[i] : pool_highs[i]] for i in chosen])).astype(np.int64)
                chunk_starts = list(range(0, len(ids_pool), CANDIDATE_CHUNK))
                pending_futs: deque = deque()
                next_ci = 0
                while next_ci < len(chunk_starts) and len(pending_futs) < 3:
                    c_first = chunk_starts[next_ci]
                    pending_futs.append((c_first, prefetch.submit(_fetch_pool_chunk, ids_pool[c_first : c_first + CANDIDATE_CHUNK])))
                    next_ci += 1
                while pending_futs:
                    first, fut = pending_futs.popleft()
                    if next_ci < len(chunk_starts):
                        nxt_first = chunk_starts[next_ci]
                        pending_futs.append((nxt_first, prefetch.submit(_fetch_pool_chunk, ids_pool[nxt_first : nxt_first + CANDIDATE_CHUNK])))
                        next_ci += 1
                    ids = ids_pool[first : first + CANDIDATE_CHUNK]
                    inside, g_in, s_in, g_ex, s_ex, pri_np, cand_m_np = fut.result()
                    cand_m = torch.from_numpy(cand_m_np).to(device)
                    pri = torch.from_numpy(pri_np).float().to(device)
                    if inside.all():
                        bits = decode_gaps_gpu(g_in, s_in, n_bits, device, torch.float32)
                    elif not inside.any():
                        bits = decode_gaps_gpu(g_ex, s_ex, n_bits, device, torch.float32)
                    else:
                        bits = torch.empty((len(ids), n_bits), device=device, dtype=torch.float32)
                        in_t = torch.from_numpy(inside).to(device)
                        bits[in_t] = decode_gaps_gpu(g_in, s_in, n_bits, device, torch.float32)
                        bits[~in_t] = decode_gaps_gpu(g_ex, s_ex, n_bits, device, torch.float32)
                    on = bits.sum(dim=1)
                    cos_all = (U_unit @ bits.T) / on.sqrt().clamp(min=1e-9)
                    bern_all = U_lo @ bits.T + U_lr
                    err = ((cand_m.unsqueeze(0) - mass_t).abs() / mass_t * 1e6).float()
                    names = -1 - torch.from_numpy(ids).to(device)
                    outside = (cand_m.unsqueeze(0) - mass_t).abs() > reach
                    for u in range(n_units):
                        s0, s1 = u * bs, (u + 1) * bs
                        cols = [cos_all[s0:s1], bern_all[s0:s1], err] + [
                            c.unsqueeze(0).expand(bs, -1) for c in pri.T
                        ]
                        vals = ((torch.stack(cols, dim=-1) - preranker.mean) / preranker.scale) @ preranker.weights
                        best[u] = merged_top(best[u], fetched, vals.masked_fill(outside, -torch.inf), cand_m, mass_t, reach, names)

                for u in range(n_units):
                    sc, id_t = best[u]
                    for row, item in enumerate(chosen):
                        keep = torch.isfinite(sc[row])
                        fp_ids[u][item] = id_t[row][keep].tolist()
                        fp_scores[u][item] = [float(v) for v in sc[row][keep].tolist()]

        for u, w in enumerate(self.works):
            pl.DataFrame(
                {
                    "molecule_id": mol_ids,
                    "fingerprint_ids": fp_ids[u],
                    "fingerprint_scores": fp_scores[u],
                },
                schema={
                    "molecule_id": pl.String,
                    "fingerprint_ids": pl.List(pl.Int64),
                    "fingerprint_scores": pl.List(pl.Float64),
                },
            ).write_parquet(w / PACKS / PACK / fingerprint_file(1))

        union_pool_ids = np.unique(
            np.array(
                [-1 - fid for u in range(n_units) for lst in fp_ids[u] for fid in lst if fid < 0],
                dtype=np.int64,
            )
        )
        with torch.inference_mode():
            if len(union_pool_ids):
                u_parts = []
                for s0 in range(0, len(union_pool_ids), 32_768):
                    s1 = min(s0 + 32_768, len(union_pool_ids))
                    u_parts.append(_packbits_gpu(_decode_pool_gpu(union_pool_ids[s0:s1], torch.uint8) > 0))
                union_fps_packed = np.concatenate(u_parts, axis=0)
            else:
                union_fps_packed = np.zeros((0, n_bits // 8), dtype=np.uint8)

        if len(union_pool_ids):
            u_inside = union_pool_ids < pool_size
            u_first = pool_formulas(self.pool, union_pool_ids[u_inside])
            u_second = extra_formulas[union_pool_ids[~u_inside] - pool_size].astype(np.float32)
            union_formulas = np.empty((len(union_pool_ids), *u_first.shape[1:]), dtype=u_first.dtype)
            union_formulas[u_inside] = u_first
            union_formulas[~u_inside] = u_second
            union_priors = _pool_priors(union_pool_ids)
        else:
            union_formulas = np.zeros((0, len(EXACT_MASSES)), dtype=np.float32)
            union_priors = np.zeros((0, 4), dtype=np.float64)

        all_coc_ids = np.flatnonzero(pool_prior_arrs[0] > 0).astype(np.int64)
        all_coc_masses = np.asarray(rpool_masses[all_coc_ids], dtype=np.float64)
        if len(all_coc_ids) and n_mols:
            coc_order = np.argsort(all_coc_masses, kind="stable")
            sorted_coc_m = all_coc_masses[coc_order]
            tols = np.maximum(q_masses * DERIV_PPM * 1e-6, DERIV_MIN_TOL)
            c_lows = np.searchsorted(sorted_coc_m, q_masses[:, None] - DELTA_ARR[None, :] - tols[:, None], side="left")
            c_highs = np.searchsorted(sorted_coc_m, q_masses[:, None] - DELTA_ARR[None, :] + tols[:, None], side="right")
            diff = np.zeros(len(sorted_coc_m) + 1, dtype=np.int32)
            np.add.at(diff, c_lows.ravel(), 1)
            np.add.at(diff, c_highs.ravel(), -1)
            active_pos = np.sort(coc_order[np.cumsum(diff[:-1]) > 0])
            coc_ids = all_coc_ids[active_pos]
            coc_masses = all_coc_masses[active_pos]
        else:
            coc_ids = np.zeros(0, dtype=np.int64)
            coc_masses = np.zeros(0, dtype=np.float64)

        with torch.inference_mode():
            if len(coc_ids):
                c_parts = []
                for s0 in range(0, len(coc_ids), 32_768):
                    s1 = min(s0 + 32_768, len(coc_ids))
                    g_c, s_c = pool_bits.gap_slices(coc_ids[s0:s1])
                    c_parts.append(_packbits_gpu(decode_gaps_gpu(g_c, s_c, n_bits, device, torch.uint8) > 0))
                coc_fps = np.concatenate(c_parts, axis=0)
            else:
                coc_fps = np.zeros((0, n_bits // 8), dtype=np.uint8)

        timings["pool_and_extract"] = round(time.perf_counter() - t_p0, 2)

        del pool_bits, extra_bits, pool_prior_arrs, ext_prior_arrs, rpool_masses, pm_main
        del pool_order, sorted_pool_masses, labelled_order, sorted_labelled_masses
        del U_unit, U_lo, U_lr, preranker, all_coc_ids, all_coc_masses
        resident.cache_clear()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        t_d0 = time.perf_counter()
        s2_dir = local.structures_dir
        s2 = pl.read_parquet(s2_dir / "structures.parquet", columns=["metric_key", "smiles", "mass"])
        s2_fps = np.load(s2_dir / "fingerprints.npy")
        s2_masses = s2["mass"].to_numpy().astype(np.float64)
        s2_smiles = s2["smiles"].to_list()
        s2_n = len(s2_smiles)

        all_masses = np.concatenate([s2_masses, coc_masses])
        all_fps = np.concatenate([s2_fps, coc_fps], axis=0)
        del s2_fps, coc_fps
        parent_order = np.argsort(all_masses, kind="stable")
        sorted_parent_masses = all_masses[parent_order]
        sorted_parent_fps_gpu = torch.from_numpy(all_fps[parent_order]).to(device)
        del all_masses, all_fps

        unit_vecs_gpu = torch.stack(u_unit, dim=1).float()
        shifts_gpu = torch.arange(7, -1, -1, dtype=torch.uint8, device=device)

        picked_all = [[[] for _ in range(n_mols)] for _ in range(n_units)]
        need_coc_pool: set[int] = set()
        with torch.inference_mode():
            for qi in range(n_mols):
                mass = float(q_masses[qi])
                tol = max(mass * DERIV_PPM * 1e-6, DERIV_MIN_TOL)
                lows = np.searchsorted(sorted_parent_masses, mass - DELTA_ARR - tol, side="left")
                highs = np.searchsorted(sorted_parent_masses, mass - DELTA_ARR + tol, side="right")
                p_parts, d_parts = [], []
                for di, (lo_i, hi_i) in enumerate(zip(lows, highs, strict=True)):
                    if hi_i > lo_i:
                        p_parts.append(np.arange(lo_i, hi_i, dtype=np.int64))
                        d_parts.append(np.full(hi_i - lo_i, di, dtype=np.int16))
                if not p_parts:
                    continue
                p_idx_np = np.concatenate(p_parts)
                d_id_np = np.concatenate(d_parts)
                cos_chunks = []
                for p0 in range(0, len(p_idx_np), 16_384):
                    p_idx_t = torch.from_numpy(p_idx_np[p0 : p0 + 16_384]).to(device)
                    packed = sorted_parent_fps_gpu[p_idx_t].unsqueeze(-1)
                    bits = ((packed >> shifts_gpu) & 1).flatten(-2).float()
                    norms = bits.sum(dim=1, keepdim=True).clamp(min=1.0).sqrt()
                    cos_chunks.append(((bits @ unit_vecs_gpu[qi].T) / norms).cpu().numpy())
                cos_all = np.concatenate(cos_chunks, axis=0)
                for u in range(n_units):
                    cos_u = cos_all[:, u]
                    keep = np.flatnonzero(cos_u >= DERIV_MIN_COS)
                    if not len(keep):
                        continue
                    if len(keep) > DERIV_MAX_PARENTS:
                        sub = cos_u[keep]
                        top = np.argpartition(-sub, DERIV_MAX_PARENTS - 1)[:DERIV_MAX_PARENTS]
                        keep = keep[top]
                    keep = keep[np.argsort(-cos_u[keep])]
                    pk = []
                    for pos in keep:
                        orig = int(parent_order[p_idx_np[pos]])
                        pk.append((orig, int(d_id_np[pos]), float(cos_u[pos])))
                        if orig >= s2_n:
                            need_coc_pool.add(int(coc_ids[orig - s2_n]))
                    picked_all[u][qi] = pk

        del sorted_parent_fps_gpu, sorted_parent_masses, parent_order, unit_vecs_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

        all_needed_ids = np.unique(
            np.concatenate([union_pool_ids, np.array(sorted(need_coc_pool), dtype=np.int64)])
        )
        all_names = _lookup_pool_names(
            all_needed_ids, self.pool, extra_rows, pool_size, local.fingerprint.bits, self.member_names, self.workers
        )
        timings["deriv_select_and_names"] = round(time.perf_counter() - t_d0, 2)

        t_r0 = time.perf_counter()
        unique_react_pairs: list[tuple[str, int]] = []
        seen_react: set[tuple[str, int]] = set()
        expand_plists = [[[] for _ in range(n_mols)] for _ in range(n_units)]
        for u in range(n_units):
            for qi in range(n_mols):
                plist = []
                for orig, d_id, pcos in picked_all[u][qi]:
                    smi = s2_smiles[orig] if orig < s2_n else (all_names.get(int(coc_ids[orig - s2_n]), (None, None))[0])
                    if smi:
                        plist.append((smi, d_id, pcos))
                        key_pair = (smi, d_id)
                        if key_pair not in seen_react:
                            seen_react.add(key_pair)
                            unique_react_pairs.append(key_pair)
                expand_plists[u][qi] = plist

        react_cache: dict[tuple[str, int], list[tuple[str, np.ndarray]]] = {}
        canon_cache: dict[str, tuple[str, str] | None] = {}
        ranked_lists = [[[] for _ in range(n_mols)] for _ in range(n_units)]

        def _score_and_collect_initial(rc=react_cache) -> list[str]:
            winning: list[str] = []
            seen_win: set[str] = set()
            for u in range(n_units):
                for qi in range(n_mols):
                    plist = expand_plists[u][qi]
                    if not plist:
                        continue
                    p_vec = np.asarray(probs_all[u][qi], dtype=np.float32).clip(1e-6, 1.0 - 1e-6)
                    lo = np.log(p_vec) - np.log(1.0 - p_vec)
                    lr = float(np.log(1.0 - p_vec).sum())
                    seen_smi: dict[str, tuple[float, float]] = {}
                    for smi, d_id, pcos in plist:
                        for psmi, on_bits in rc[(smi, d_id)]:
                            prev = seen_smi.get(psmi)
                            if prev is not None:
                                if pcos > prev[1]:
                                    seen_smi[psmi] = (prev[0], pcos)
                                continue
                            bern = float(lo[on_bits].sum() + lr)
                            seen_smi[psmi] = (bern, pcos)
                    if not seen_smi:
                        continue
                    ranked = sorted(seen_smi.items(), key=lambda kv: -kv[1][0])
                    ranked_lists[u][qi] = ranked
                    for psmi, _ in ranked[: DERIV_TOP_K + 8]:
                        if psmi not in seen_win:
                            seen_win.add(psmi)
                            winning.append(psmi)
            return winning

        def _collect_topup_psmis(cc=canon_cache) -> list[str]:
            more: list[str] = []
            seen_more: set[str] = set()
            for u in range(n_units):
                for qi in range(n_mols):
                    ranked = ranked_lists[u][qi]
                    if len(ranked) <= DERIV_TOP_K:
                        continue
                    seen_k: set[str] = set()
                    needed = 0
                    for psmi, _ in ranked:
                        if psmi in cc:
                            c_val = cc[psmi]
                            if c_val is not None:
                                seen_k.add(c_val[1])
                                if len(seen_k) >= DERIV_TOP_K:
                                    break
                        else:
                            if psmi not in seen_more:
                                seen_more.add(psmi)
                                more.append(psmi)
                            needed += 1
                            if needed >= DERIV_TOP_K - len(seen_k) + 8:
                                break
            return more

        if unique_react_pairs:
            if self.workers > 1:
                ctx = multiprocessing.get_context("spawn")
                with ctx.Pool(self.workers, initializer=_init_react_worker) as rpool_mp:
                    chunks = [unique_react_pairs[i : i + 64] for i in range(0, len(unique_react_pairs), 64)]
                    for res in rpool_mp.map(_react_batch, chunks):
                        for k_pair, plist_out in res:
                            react_cache[k_pair] = plist_out
                    batch_psmis = _score_and_collect_initial()
                    while batch_psmis:
                        c_chunks = [batch_psmis[i : i + 64] for i in range(0, len(batch_psmis), 64)]
                        for res in rpool_mp.map(_canon_batch, c_chunks):
                            for psmi, c_val in res:
                                canon_cache[psmi] = c_val
                        batch_psmis = _collect_topup_psmis()
            else:
                _init_react_worker()
                for k_pair, plist_out in _react_batch(unique_react_pairs):
                    react_cache[k_pair] = plist_out
                batch_psmis = _score_and_collect_initial()
                while batch_psmis:
                    for psmi, c_val in _canon_batch(batch_psmis):
                        canon_cache[psmi] = c_val
                    batch_psmis = _collect_topup_psmis()

        for u, w in enumerate(self.works):
            smiles_col = [[] for _ in range(n_mols)]
            cos_col = [[] for _ in range(n_mols)]
            for qi in range(n_mols):
                ranked = ranked_lists[u][qi]
                if not ranked:
                    continue
                s_out, c_out = [], []
                seen_k: set[str] = set()
                for psmi, (_, pcos) in ranked:
                    if len(s_out) >= DERIV_TOP_K:
                        break
                    c_val = canon_cache.get(psmi)
                    if c_val is None:
                        continue
                    can_smi, key = c_val
                    if key in seen_k:
                        continue
                    seen_k.add(key)
                    s_out.append(can_smi)
                    c_out.append(pcos)
                smiles_col[qi] = s_out
                cos_col[qi] = c_out
            pl.DataFrame(
                {
                    "molecule_id": mol_ids,
                    "deriv_smiles": smiles_col,
                    "deriv_cos": cos_col,
                },
                schema_overrides={
                    "deriv_smiles": pl.List(pl.String),
                    "deriv_cos": pl.List(pl.Float32),
                },
            ).write_parquet(w / PACKS / PACK / deriv_file(True, SPLIT))
        del react_cache, canon_cache
        timings["deriv_expand"] = round(time.perf_counter() - t_r0, 2)

        t_c0 = time.perf_counter()
        draws_all = [pl.read_parquet(w / PACKS / PACK / novo_file(True, SPLIT)) for w in self.works]
        derivs_all = [pl.read_parquet(w / PACKS / PACK / deriv_file(True, SPLIT)) for w in self.works]
        all_texts = sorted(
            {
                t
                for frame in draws_all
                for row in frame["novo_smiles"].to_list()
                for t in row
            }
            | {
                t
                for frame in derivs_all
                for row in frame["deriv_smiles"].to_list()
                for t in row
            }
        )
        parsed: dict = {}
        for w in self.works:
            np_path = w / PACKS / PACK / "novo-parsed.pt"
            if np_path.is_file():
                parsed.update(torch.load(np_path, map_location="cpu", weights_only=False))
        missing_texts = [t for t in all_texts if t not in parsed]
        if missing_texts:
            if self.workers > 1:
                t_chunks = [missing_texts[i : i + 8] for i in range(0, len(missing_texts), 8)]
                with multiprocessing.get_context("spawn").Pool(
                    self.workers, initializer=_init_parse_worker, initargs=(local.fingerprint,)
                ) as ppool:
                    for res in ppool.imap_unordered(_parse_text_batch, t_chunks):
                        for t, val in res:
                            parsed[t] = val
            else:
                _init_parse_worker(local.fingerprint)
                for t, val in _parse_text_batch(missing_texts):
                    parsed[t] = val
        timings["candidates_parse"] = round(time.perf_counter() - t_c0, 2)

        union_id_map = {int(pid): idx for idx, pid in enumerate(union_pool_ids.tolist())}
        ext_names_map = {int(pid): all_names[int(pid)] for pid in union_pool_ids.tolist()}
        ext_pool = ExtractedPool(
            np.zeros(0), union_id_map, union_fps_packed, union_formulas, union_priors, ext_names_map
        )
        StructureSources.pool_structures = _pool_structures_override

        bundle_s2 = pl.read_parquet(self.structures / "structures.parquet")
        bundle_keys = bundle_s2["metric_key"].to_list()
        bundle_smiles = bundle_s2["smiles"].to_list()
        base_fps_t = holder.fingerprints
        base_forms_t = holder.formulas
        base_shifts_t = holder.shifts

        if keys_path is not None:
            base_holder = Structures(base_fps_t, base_forms_t, local.fingerprint.bits)
            base_holder.shifts = base_shifts_t
            base_sources = StructureSources(
                base_holder, bundle_keys, bundle_smiles, self.structures, ext_pool
            )
            pool_priors_by_key = pool_key_priors(
                parsed,
                base_sources,
                SimpleNamespace(
                    size=pool_size, extra_rows=extra_rows, priors=_pool_priors
                ),
                keys_path,
            )
        else:
            pool_priors_by_key = {}

        members_df = load_members(self.members)
        all_unit_keys: list[str] = []
        unit_regs: list[Registry] = []
        for u, w in enumerate(self.works):
            pack_dir = w / PACKS / PACK
            holder_u = Structures(base_fps_t, base_forms_t, local.fingerprint.bits)
            holder_u.shifts = base_shifts_t
            sources = StructureSources(holder_u, bundle_keys, bundle_smiles, self.structures, ext_pool)
            extend_sources(sources, self.extras[u])
            registry = Registry()
            spec_df = pl.read_parquet(pack_dir / spectral_file(1))
            fp_df = pl.read_parquet(pack_dir / fingerprint_file(1))
            lists_df = spec_df.join(fp_df, on="molecule_id")
            frame = world_frame(
                molecules_df,
                lists_df,
                draws_all[u],
                sources,
                registry,
                parsed,
                pool_priors_by_key,
                1,
                self.depth,
                derivs_all[u],
            )
            top_form = np.load(pack_dir / TOP_FORMULAS)[:, 1]
            registry.save(w, members_df)
            fin = finished(frame, registry, np.asarray(probs_all[u]), q_masses, top_form, None)
            fin.write_parquet(pack_dir / candidate_file(1))
            all_unit_keys.extend(registry.keys)
            unit_regs.append(registry)
        timings["candidates"] = round(time.perf_counter() - t_c0, 2)

        t_pr0 = time.perf_counter()
        unique_keys = list(dict.fromkeys(all_unit_keys))
        union_keys_df = pl.DataFrame({"key": unique_keys}, schema={"key": pl.String})
        key_to_packed: dict[str, np.ndarray] = {}
        for reg in unit_regs:
            reg_fps = reg.fingerprints()
            for idx, k_str in enumerate(reg.keys):
                if k_str not in key_to_packed:
                    key_to_packed[k_str] = reg_fps[idx]
        union_packed = np.stack([key_to_packed[k_str] for k_str in unique_keys]) if unique_keys else np.zeros((0, 512), np.uint8)

        adduct_model = AdductModel.load(self.priors / ADDUCT_MODEL)
        dep_path = self.priors / DEPOSITORS
        staged_dep = None
        if str(dep_path.resolve()).startswith("/kaggle/input/"):
            staged_dep = self.works[0] / f"{DEPOSITORS}.tmp"
            shutil.copyfile(dep_path, staged_dep)
            dep_path = staged_dep
        try:
            depositors = (
                pl.scan_parquet(dep_path)
                .join(union_keys_df.lazy(), on="key", how="semi")
                .collect(engine="streaming")
            )
        finally:
            if staged_dep is not None:
                staged_dep.unlink(missing_ok=True)

        logits = adduct_model.structure_logits(union_packed)
        union_table = (
            union_keys_df.with_columns(
                pl.Series(name, logits[:, idx]) for idx, name in enumerate(LOGITS)
            )
            .join(depositors, on="key", how="left", maintain_order="left")
            .with_columns(pl.col(name).fill_null(0) for name in DEPOSITOR_CLASSES)
        )
        if has_v3_priors(self.priors):
            npx = npx_v2_scores(union_keys_df, union_packed, self.priors / NPX_DIR)
            e180_keys = pl.read_parquet(self.priors / E180_ONLY_NON_NP, columns=["key"]).with_columns(
                e180_only_non_np=pl.lit(1.0, pl.Float32)
            )
            union_table = (
                union_table.with_columns(pl.Series("npx_v2", npx))
                .join(e180_keys, on="key", how="left", maintain_order="left")
                .with_columns(pl.col("e180_only_non_np").fill_null(0.0).cast(pl.Float32))
            )

        names_df = molecules_df.select("molecule_id")
        spectra_adducts = adduct_ids(pl.read_parquet(self.works[0] / "test.parquet", columns=["molecule_id", "adduct"]))
        patterns = names_df.join(
            adduct_patterns(spectra_adducts), on="molecule_id", how="left", maintain_order="left"
        ).with_columns(pl.col("observed", "positive_spectra", "negative_spectra").fill_null(0))
        ctx_logits = adduct_model.context_logits(patterns)
        mol_priors_df = patterns.with_columns(
            pl.Series(name, ctx_logits[:, idx]) for idx, name in enumerate(LOGITS)
        )

        for u, w in enumerate(self.works):
            pdir = w / PRIORS_DIR
            pdir.mkdir(parents=True, exist_ok=True)
            k_df = pl.DataFrame({"key": unit_regs[u].keys}, schema={"key": pl.String})
            k_df.join(union_table, on="key", how="left", maintain_order="left").write_parquet(
                pdir / STRUCTURE_PRIORS
            )
            mol_priors_df.write_parquet(pdir / MOLECULE_PRIORS)
            shutil.copyfile(self.priors / ADDUCT_MODEL, pdir / ADDUCT_MODEL)
        timings["priors"] = round(time.perf_counter() - t_pr0, 2)
        timings["total"] = round(time.perf_counter() - t0, 2)
        timings["peak_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        print(json.dumps(timings), flush=True)


if __name__ == "__main__":
    CliApp.run(FastPrepCLI)
