import contextlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy import sparse

from enveda_casmi.chemistry import FORMULA_ELEMENTS, canonical_tautomer, molecule_key
from enveda_casmi.ranking.contrastive import SpectrumCache
from enveda_casmi.ranking.dataset import molecule_spectra
from enveda_casmi.rl.cpu_pool import (
    expand_mols_parallel,
    get_search_pool,
    iter_pack_and_collate_chunks,
)
from enveda_casmi.rl.data import (
    collate_packed_steps_np,
    collate_spectra,
    np_batch_to_torch,
    pack_state_for_peaks,
)
from enveda_casmi.rl.env import (
    Action,
    GraphState,
    analyze_state,
    cleave_fast,
    motif_in_table_frac,
    state_from_smiles,
    target_formula_to_invariants,
    tautomer_wl3_hashes,
    wl2_jaccard,
)
from enveda_casmi.rl.fp import _MORGAN_GEN, FP_EPS
from enveda_casmi.rl.model import CleavageRLModel, amp_dtype
from enveda_casmi.rl.motifs import MOTIF_F_HEAVY, MOTIF_IHD
from enveda_casmi.rl.rerank import (
    ArchiveCandidate,
    _damped_z,
    filter_plausible_top,
    load_specflux_queries_from_parquets,
    rerank_candidates_stage2,
    score_top_crv2,
)
from enveda_casmi.rl.search import (
    _exact_prob,
    action_from_padded_indices,
    expand_with_branch_quotas,
    move_batch_to_device,
    select_diverse_beam,
    select_stratified_beam,
    sorted_chunk_groups,
)

RDLogger.DisableLog("rdApp.*")

DEFAULT_COHORT = Path(
    "outputs/experiments/fp-max/oof-refiner-v2/msgpt-oof_refiner/cohort.json"
)
DEFAULT_BENCH_NPZ = Path("outputs/experiments/fp-max/oof-refiner-v2/eval/bench133.npz")
DEFAULT_DIGRESS_RES = Path(
    "outputs/experiments/digress-128-fpmax/eval-f0-nppass-inpaint/results.json"
)
DEFAULT_DIGRESS_DRAWS = Path(
    "outputs/experiments/digress-128-fpmax/eval-f0-nppass-inpaint/draws.parquet"
)
DEFAULT_MSGPT_RES = Path(
    "outputs/experiments/fp-max/oof-refiner-v2/msgpt-oof_refiner/results.json"
)
DEFAULT_MSGPT_DRAWS = Path(
    "outputs/experiments/fp-max/oof-refiner-v2/msgpt-oof_refiner/draws.parquet"
)
DEFAULT_REF_DIR = Path("data/prepared/class3-index-v1")
DEFAULT_SPEC_PATHS = (
    Path("outputs/experiments/team-merge/bench-main/test.parquet"),
    Path("outputs/experiments/one-model-ranker/fold0-definitive-v2/holdout/test.parquet"),
)


_IHD_V0 = {
    "H": 1,
    "C": 4,
    "N": 3,
    "O": 2,
    "F": 1,
    "P": 3,
    "S": 2,
    "Cl": 1,
    "Br": 1,
    "I": 1,
}
_IHD_COEFF = np.asarray(
    [_IHD_V0[e] - 2 for e in FORMULA_ELEMENTS], dtype=np.int32
)


def _formula_str_from_vec(vec: np.ndarray) -> str:
    counts = {
        FORMULA_ELEMENTS[i]: int(vec[i])
        for i in range(len(FORMULA_ELEMENTS))
        if int(vec[i]) > 0
    }
    parts: list[str] = []
    if "C" in counts:
        c = counts.pop("C")
        parts.append("C" if c == 1 else f"C{c}")
        if "H" in counts:
            h = counts.pop("H")
            parts.append("H" if h == 1 else f"H{h}")
    for el in sorted(counts):
        v = counts[el]
        parts.append(el if v == 1 else f"{el}{v}")
    return "".join(parts)


def _smiles_keys(smiles: str) -> set[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    return _mol_keys(mol)


def _mol_keys(mol: Chem.Mol) -> set[str]:
    out: set[str] = set()
    mk = molecule_key(mol)
    if mk:
        out.add(mk[:14])
    with contextlib.suppress(ValueError, RuntimeError):
        ik = Chem.MolToInchiKey(mol)
        if ik:
            out.add(ik[:14])
    with contextlib.suppress(ValueError, RuntimeError):
        ct = canonical_tautomer(mol)
        if ct is not None:
            cmk = molecule_key(ct)
            if cmk:
                out.add(cmk[:14])
            cik = Chem.MolToInchiKey(ct)
            if cik:
                out.add(cik[:14])
    return out


class MaskedClass3RefIndex:
    def __init__(self, ref_dir: Path, mask_keys: set[str]) -> None:
        ref = pl.read_parquet(ref_dir / "reference.parquet")
        ref_f = np.load(ref_dir / "formulas.npy")
        ref_bits = np.load(ref_dir / "bits.npy")
        ref_off = np.load(ref_dir / "offsets.npy")
        self.smi = ref["smiles"].to_list()
        self.ref_ik = ref["ik14"].to_list()
        self.ref_mk = ref["metric_key"].to_list()
        self.ref_f = np.asarray(ref_f, dtype=np.int16)
        self.mat = sparse.csr_matrix(
            (
                np.ones(len(ref_bits), dtype=np.float32),
                ref_bits.astype(np.int32),
                ref_off.astype(np.int64),
            ),
            shape=(len(ref_off) - 1, 4096),
        )
        counts = np.diff(ref_off).astype(np.float32)
        self.inv_norms = np.where(
            counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0
        ).astype(np.float32)
        valid_mask = np.zeros(len(self.smi), dtype=bool)
        raw_map: dict[tuple[int, ...], list[int]] = {}
        raw_hmap: dict[tuple[int, ...], list[int]] = {}
        for idx, (ik, mk) in enumerate(zip(self.ref_ik, self.ref_mk, strict=True)):
            if counts[idx] == 0:
                continue
            if ik in mask_keys or mk in mask_keys:
                continue
            valid_mask[idx] = True
            ft = tuple(ref_f[idx].tolist())
            raw_map.setdefault(ft, []).append(idx)
            raw_hmap.setdefault(ft[1:], []).append(idx)
        self.valid_mask = valid_mask
        self.f_rows = {k: np.asarray(v, dtype=np.int32) for k, v in raw_map.items()}
        self.fh_rows = {k: np.asarray(v, dtype=np.int32) for k, v in raw_hmap.items()}
        fh_items = list(self.fh_rows.items())
        if fh_items:
            fh_arr = np.asarray([k for k, _ in fh_items], dtype=np.int16)
            fh_sum = fh_arr.sum(axis=1).astype(np.int16)
            order = np.argsort(fh_sum, kind="mergesort")
            self.unique_fh = fh_arr[order]
            self.unique_fh_sum = fh_sum[order]
            self.unique_fh_rows = [fh_items[int(i)][1] for i in order]
        else:
            self.unique_fh = np.zeros((0, 9), dtype=np.int16)
            self.unique_fh_sum = np.zeros((0,), dtype=np.int16)
            self.unique_fh_rows = []
        self.f_heavy_sum = self.ref_f[:, 1:].sum(axis=1).astype(np.int16)
        self.ref_ihd = (
            1 + (self.ref_f.astype(np.int32) @ _IHD_COEFF) // 2
        ).astype(np.int16)
        self.bit_counts = counts

    def _diverse_pick_rows(
        self,
        rows: np.ndarray,
        lo_f32: np.ndarray,
        pred_unit: np.ndarray,
        want: int,
        exclude_keys: set[str] | None,
        cos_w: float,
        tan_thr: float,
        tan_pen: float,
        protect_raw: int = 3,
    ) -> list[int]:
        if len(rows) == 0 or want <= 0:
            return []
        sub = self.mat[rows]
        bern = np.asarray(sub @ lo_f32, dtype=np.float32)
        cos = np.asarray(sub @ pred_unit, dtype=np.float32) * self.inv_norms[rows]
        b_std = max(float(np.std(bern)), 1e-4)
        c_std = max(float(np.std(cos)), 1e-4)
        sc = cos_w * ((cos - float(np.mean(cos))) / c_std) + (1.0 - cos_w) * (
            (bern - float(np.mean(bern))) / b_std
        )
        pool_cap = min(2048, max(want * 16, 256))
        m = min(
            len(rows),
            pool_cap + (len(exclude_keys) if exclude_keys else 0),
        )
        if m < len(rows):
            part = np.argpartition(-sc, m - 1)[:m]
            top_loc = part[np.argsort(-sc[part], kind="mergesort")]
        else:
            top_loc = np.argsort(-sc, kind="mergesort")
        kept_g: list[int] = []
        kept_sc: list[float] = []
        seen_smi: set[str] = set()
        for loc in top_loc.tolist():
            gidx = int(rows[loc])
            if exclude_keys and (
                self.ref_ik[gidx] in exclude_keys or self.ref_mk[gidx] in exclude_keys
            ):
                continue
            s = self.smi[gidx]
            if s in seen_smi:
                continue
            seen_smi.add(s)
            kept_g.append(gidx)
            kept_sc.append(float(sc[loc]))
            if len(kept_g) >= pool_cap:
                break
        n_k = len(kept_g)
        if n_k <= want:
            return kept_g
        g_arr = np.asarray(kept_g, dtype=np.int32)
        sub_top = self.mat[g_arr]
        sim = (sub_top @ sub_top.T).toarray()
        cnts = self.bit_counts[g_arr]
        tmat = sim / np.maximum(cnts[:, None] + cnts[None, :] - sim, 1.0)
        eff = np.asarray(kept_sc, dtype=np.float64)
        used = np.zeros(n_k, dtype=bool)
        picked: list[int] = []
        n_prot = min(protect_raw, want, n_k)
        for j in range(n_prot):
            used[j] = True
            picked.append(kept_g[j])
            eff = np.where(tmat[j] >= tan_thr, eff - tan_pen, eff)
        while len(picked) < want:
            bi = int(np.argmax(np.where(used, -1e9, eff)))
            used[bi] = True
            picked.append(kept_g[bi])
            eff = np.where(tmat[bi] >= tan_thr, eff - tan_pen, eff)
        return picked

    def top_same(
        self,
        pred_fp: np.ndarray,
        pf_t: tuple[int, ...],
        k: int,
        exclude_keys: set[str] | None = None,
    ) -> list[str]:
        rows = self.f_rows.get(pf_t)
        if rows is None or len(rows) == 0 or k <= 0:
            return []
        p = np.clip(pred_fp.astype(np.float32), FP_EPS, 1.0 - FP_EPS)
        lo_f32 = np.log(p / (1.0 - p)).astype(np.float32)
        pred_unit = (pred_fp / (float(np.linalg.norm(pred_fp)) + 1e-8)).astype(
            np.float32
        )
        picked = self._diverse_pick_rows(
            rows,
            lo_f32,
            pred_unit,
            want=k,
            exclude_keys=exclude_keys,
            cos_w=0.55,
            tan_thr=0.68,
            tan_pen=1.5,
            protect_raw=3,
        )
        return [self.smi[g] for g in picked]

    def top_analogs(
        self,
        pred_fp: np.ndarray,
        target_f10: np.ndarray,
        k: int,
        max_heavy_l1: int = 13,
        motif_deltas: np.ndarray | None = None,
        max_atomic_l1: int = 3,
        exclude_keys: set[str] | None = None,
        motif_ihds: np.ndarray | None = None,
    ) -> list[str]:
        if k <= 0 or len(self.unique_fh) == 0:
            return []
        tf_h = np.asarray(target_f10[1:10], dtype=np.int16)
        t_ihd = int(1 + (np.asarray(target_f10, dtype=np.int32) @ _IHD_COEFF) // 2)
        t_sum = int(tf_h.sum())
        tf_t = tuple(int(v) for v in tf_h.tolist())
        t1a_rows: list[np.ndarray] = []
        t1b_rows: list[np.ndarray] = []
        t2_rows: list[np.ndarray] = []
        t3_rows: list[np.ndarray] = []

        same_h_rows = self.fh_rows.get(tf_t)
        if same_h_rows is not None and len(same_h_rows) > 0:
            di = np.abs(self.ref_ihd[same_h_rows].astype(np.int32) - t_ihd)
            m1 = di == 1
            m2 = di == 2
            if np.any(m1):
                t1b_rows.append(same_h_rows[m1])
            if np.any(m2):
                t2_rows.append(same_h_rows[m2])

        rad = max_atomic_l1 if motif_deltas is not None else max_heavy_l1
        lo_i = int(np.searchsorted(self.unique_fh_sum, t_sum - rad, side="left"))
        hi_i = int(np.searchsorted(self.unique_fh_sum, t_sum + rad, side="right"))
        if hi_i > lo_i:
            sub_fh = self.unique_fh[lo_i:hi_i]
            l1 = np.abs(sub_fh - tf_h[None, :]).sum(axis=1)
            dn = np.abs(sub_fh.sum(axis=1) - t_sum)
            hit_u = np.flatnonzero((l1 >= 1) & (l1 <= rad))
            for u_off in hit_u.tolist():
                u_idx = lo_i + u_off
                r = self.unique_fh_rows[u_idx]
                di = np.abs(self.ref_ihd[r].astype(np.int32) - t_ihd)
                if int(l1[u_off]) == 1 or (int(l1[u_off]) == 2 and int(dn[u_off]) == 0):
                    m0 = di == 0
                    m1 = di == 1
                    m2 = di == 2
                    if np.any(m0):
                        t1a_rows.append(r[m0])
                    if np.any(m1):
                        t1b_rows.append(r[m1])
                    if np.any(m2):
                        t2_rows.append(r[m2])
                else:
                    m0 = di == 0
                    m12 = (di >= 1) & (di <= 2)
                    if np.any(m0):
                        t2_rows.append(r[m0])
                    if np.any(m12):
                        t2_rows.append(r[m12])

        if motif_deltas is not None:
            mihds = (
                motif_ihds
                if motif_ihds is not None
                else (MOTIF_IHD if len(motif_deltas) == len(MOTIF_IHD) else None)
            )
            seen_t3: set[tuple[tuple[int, ...], int | None]] = set()
            for m_i, md in enumerate(motif_deltas):
                if int(np.abs(md).sum()) > max_heavy_l1:
                    continue
                mihd = int(mihds[m_i]) if mihds is not None else None
                for sign in (-1, 1):
                    cand = tf_h + sign * md
                    if np.any(cand < 0):
                        continue
                    ft = tuple(int(v) for v in cand.tolist())
                    if ft == tf_t:
                        continue
                    t_key = (ft, sign * mihd if mihd is not None else None)
                    if t_key in seen_t3:
                        continue
                    r = self.fh_rows.get(ft)
                    if r is not None:
                        seen_t3.add(t_key)
                        if mihd is not None:
                            di = np.abs(
                                self.ref_ihd[r].astype(np.int32)
                                - (t_ihd + sign * mihd)
                            )
                            m3_ex = di == 0
                            m3_near = di == 1
                            if np.any(m3_ex):
                                t3_rows.append(r[m3_ex])
                            elif np.any(m3_near):
                                t3_rows.append(r[m3_near])
                        else:
                            t3_rows.append(r)

        p = np.clip(pred_fp.astype(np.float32), FP_EPS, 1.0 - FP_EPS)
        lo_f32 = np.log(p / (1.0 - p)).astype(np.float32)
        pred_unit = (pred_fp / (float(np.linalg.norm(pred_fp)) + 1e-8)).astype(
            np.float32
        )

        def _rank_tier(chunks: list[np.ndarray], want: int) -> list[int]:
            if not chunks or want <= 0:
                return []
            rows = (
                chunks[0]
                if len(chunks) == 1
                else np.unique(np.concatenate(chunks, axis=0))
            )
            if len(rows) == 0:
                return []
            return self._diverse_pick_rows(
                rows,
                lo_f32,
                pred_unit,
                want=want,
                exclude_keys=exclude_keys,
                cos_w=0.65,
                tan_thr=0.65,
                tan_pen=1.5,
                protect_raw=3,
            )

        q1a = max(1, (k * 38) // 100) if t1a_rows else 0
        q1b = max(1, (k * 24) // 100) if t1b_rows else 0
        q3 = max(1, (k * 23) // 100) if (t3_rows and k >= 3) else 0
        q2 = max(0, k - q1a - q1b - q3) if t2_rows else 0
        if q1a + q1b + q3 + q2 < k:
            rem = k - (q1a + q1b + q3 + q2)
            if t1a_rows:
                q1a += rem
            elif t1b_rows:
                q1b += rem
            elif t3_rows:
                q3 += rem
            elif t2_rows:
                q2 += rem

        p1a = _rank_tier(t1a_rows, k)
        p1b = _rank_tier(t1b_rows, k)
        p3 = _rank_tier(t3_rows, k)
        p2 = _rank_tier(t2_rows, k)
        chosen_g: list[int] = []
        chosen_bonus: list[float] = []
        seen: set[str] = set()

        def _append_from(glist: list[int], lim: int, bonus: float) -> None:
            added = 0
            for gidx in glist:
                if added >= lim or len(chosen_g) >= k:
                    break
                s = self.smi[gidx]
                if s not in seen:
                    seen.add(s)
                    chosen_g.append(gidx)
                    chosen_bonus.append(bonus)
                    added += 1

        _append_from(p1a, q1a, 0.15)
        _append_from(p1b, q1b, 0.05)
        _append_from(p3, q3, 0.10)
        _append_from(p2, q2, 0.0)
        if len(chosen_g) < k:
            for glist, bon in ((p1a, 0.15), (p1b, 0.05), (p3, 0.10), (p2, 0.0)):
                _append_from(glist, k - len(chosen_g), bon)
        if not chosen_g:
            return []
        g_arr = np.asarray(chosen_g, dtype=np.int32)
        sub = self.mat[g_arr]
        bern = np.asarray(sub @ lo_f32, dtype=np.float32)
        cos = np.asarray(sub @ pred_unit, dtype=np.float32) * self.inv_norms[g_arr]
        b_std = max(float(np.std(bern)), 1e-4)
        c_std = max(float(np.std(cos)), 1e-4)
        g_sc = (
            0.65 * ((cos - float(np.mean(cos))) / c_std)
            + 0.35 * ((bern - float(np.mean(bern))) / b_std)
            + np.asarray(chosen_bonus, dtype=np.float32)
        )
        ord_g = np.argsort(-g_sc, kind="mergesort")
        return [self.smi[chosen_g[int(j)]] for j in ord_g.tolist()]


@dataclass
class Bench133Task:
    mid: str
    source: str
    tag: str
    is_base_miss: bool
    truth_smiles: str
    truth_keys: set[str]
    truth_wl2: np.ndarray | None
    truth_tauts: set[int]
    pf0_matches_truth: bool
    seed_states: list[tuple[GraphState, str]]
    spectra: dict[str, np.ndarray]
    pred_fp: np.ndarray
    sf_queries: list[dict]


def _fp_bern_score(mol: Chem.Mol, lo_f32: np.ndarray) -> float:
    bits = list(_MORGAN_GEN.GetFingerprint(mol).GetOnBits())
    return float(lo_f32[bits].sum()) if bits else 0.0


def load_bench133_tasks(
    cohort_path: Path = DEFAULT_COHORT,
    bench_npz: Path = DEFAULT_BENCH_NPZ,
    digress_res_path: Path = DEFAULT_DIGRESS_RES,
    digress_draws_path: Path = DEFAULT_DIGRESS_DRAWS,
    msgpt_res_path: Path = DEFAULT_MSGPT_RES,
    msgpt_draws_path: Path = DEFAULT_MSGPT_DRAWS,
    ref_dir: Path = DEFAULT_REF_DIR,
    spec_paths: tuple[Path, ...] = DEFAULT_SPEC_PATHS,
    max_db_seeds: int = 8,
    max_dec_seeds: int = 8,
    max_analog_seeds: int = 8,
    include_pf1: bool = True,
    misses_only: bool = False,
    limit: int = 0,
) -> list[Bench133Task]:
    cohort = json.loads(cohort_path.read_text())
    b133 = np.load(bench_npz, allow_pickle=True)
    mid_to_i = {str(m): i for i, m in enumerate(b133["mids"])}
    fp_pred_b133 = b133["arm_oof_refiner"].astype(np.float32)
    pred_formulas = b133["formulas"]

    dg_res = json.loads(digress_res_path.read_text())
    ms_res = json.loads(msgpt_res_path.read_text())
    dg_hits = {
        r["mid"] for r in dg_res["arms"]["mixed-fold0"]["rows"] if r.get("hit")
    }
    ms_hits = {
        r["mid"] for r in ms_res["arms"]["adapted/flat-fold0"]["rows"] if r.get("hit")
    }
    base_union = dg_hits | ms_hits

    dg_df = pl.read_parquet(digress_draws_path).filter(pl.col("arm") == "mixed-fold0")
    dg_map: dict[str, list[tuple[str, int]]] = {}
    for mid, smi, cnt in zip(
        dg_df["mid"].to_list(),
        dg_df["smiles"].to_list(),
        dg_df["count"].to_list(),
        strict=True,
    ):
        dg_map.setdefault(mid, []).append((smi, int(cnt)))

    ms_df = pl.read_parquet(msgpt_draws_path).filter(
        pl.col("arm") == "adapted/flat-fold0"
    )
    ms_map: dict[str, list[tuple[str, int]]] = {}
    for mid, smi, cnt in zip(
        ms_df["mid"].to_list(),
        ms_df["smiles"].to_list(),
        ms_df["count"].to_list(),
        strict=True,
    ):
        ms_map.setdefault(mid, []).append((smi, int(cnt)))

    mask_keys = {x["ik14"] for x in cohort} | {x["key"] for x in cohort}
    ref = MaskedClass3RefIndex(ref_dir, mask_keys)

    items = [x for x in cohort if (not misses_only or x["mid"] not in base_union)]
    if limit > 0:
        items = items[:limit]

    needed_sources = sorted({x["source"] for x in items})
    spec_map: dict[str, dict[str, np.ndarray]] = {}
    for sp_path in spec_paths:
        if sp_path.exists():
            missing_src = [s for s in needed_sources if s not in spec_map]
            if missing_src:
                spec_map.update(molecule_spectra(sp_path, missing_src))
    sf_queries_map = load_specflux_queries_from_parquets(
        spec_paths, set(needed_sources)
    )

    tasks: list[Bench133Task] = []
    for x in items:
        mid = x["mid"]
        src = x["source"]
        sp = spec_map.get(src)
        if sp is None:
            continue
        idx = mid_to_i[mid]
        p_vec = fp_pred_b133[idx]
        p_clip = np.clip(p_vec.astype(np.float32), FP_EPS, 1.0 - FP_EPS)
        lo_f32 = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
        pf0 = pred_formulas[idx][0]
        pf0_t = tuple(pf0.tolist())
        target_mf = _formula_str_from_vec(pf0)
        pf0_ok = pf0_t == tuple(int(v) for v in x["formula"])

        tkeys = {k for k in (x.get("key"), x.get("ik14")) if k}
        tkeys |= _smiles_keys(x["smiles"])
        truth_st = state_from_smiles(x["smiles"])
        truth_wl2 = truth_st.wl2_sorted if truth_st is not None else None
        truth_tauts = tautomer_wl3_hashes(x["smiles"], max_tautomers=24)
        if truth_st is not None:
            truth_tauts.add(truth_st.wl3_ki)

        raw_seeds: list[tuple[str, str, np.ndarray | None, int | None]] = []
        seen_smi: set[str] = set()
        pf0_fh, pf0_ihd = target_formula_to_invariants(pf0)
        for s in ref.top_same(p_vec, pf0_t, max(16, max_db_seeds * 2)):
            if _smiles_keys(s) & tkeys:
                continue
            dm = Chem.MolFromSmiles(s)
            if dm is None:
                continue
            Chem.RemoveStereochemistry(dm)
            cs = Chem.MolToSmiles(dm, isomericSmiles=False)
            if cs not in seen_smi:
                raw_seeds.append((cs, "db_pf0", pf0_fh, pf0_ihd))
                seen_smi.add(cs)
                if len(raw_seeds) >= max_db_seeds:
                    break

        if max_analog_seeds > 0:
            ana_added = 0
            for s in ref.top_analogs(
                p_vec,
                pf0,
                k=max(16, max_analog_seeds + 8),
                max_heavy_l1=13,
                motif_deltas=MOTIF_F_HEAVY,
                max_atomic_l1=3,
            ):
                dm = Chem.MolFromSmiles(s)
                if dm is None:
                    continue
                if (not pf0_ok) and (_mol_keys(dm) & tkeys):
                    continue
                Chem.RemoveStereochemistry(dm)
                cs = Chem.MolToSmiles(dm, isomericSmiles=False)
                if cs not in seen_smi:
                    raw_seeds.append((cs, "analog_pf0", pf0_fh, pf0_ihd))
                    seen_smi.add(cs)
                    ana_added += 1
                    if ana_added >= max_analog_seeds:
                        break

        if max_dec_seeds > 0:
            for src_name, mp in (("digress", dg_map), ("msgpt", ms_map)):
                dec_pool: dict[str, tuple[int, float, Chem.Mol]] = {}
                for s, cnt in mp.get(mid, []):
                    mol = Chem.MolFromSmiles(s)
                    if mol is None:
                        continue
                    Chem.RemoveStereochemistry(mol)
                    if rdMolDescriptors.CalcMolFormula(mol) != target_mf:
                        continue
                    cs = Chem.MolToSmiles(mol, isomericSmiles=False)
                    if cs in seen_smi:
                        continue
                    if cs in dec_pool:
                        old_cnt, old_b, old_m = dec_pool[cs]
                        dec_pool[cs] = (old_cnt + cnt, old_b, old_m)
                        continue
                    dec_pool[cs] = (cnt, _fp_bern_score(mol, lo_f32), mol)
                if not dec_pool:
                    continue
                by_fp = sorted(
                    dec_pool.items(), key=lambda z: (-z[1][1], -z[1][0])
                )
                by_cnt = sorted(
                    dec_pool.items(), key=lambda z: (-z[1][0], -z[1][1])
                )
                rejected_truth: set[str] = set()
                i_fp = 0
                i_cnt = 0
                added_dec = 0

                def _try_pick(
                    seq: list[tuple[str, tuple[int, float, Chem.Mol]]],
                    pos: int,
                    cur_src: str = src_name,
                    cur_tkeys: set[str] = tkeys,
                    cur_rej: set[str] = rejected_truth,
                    cur_seen: set[str] = seen_smi,
                    cur_raw: list[tuple[str, str, np.ndarray | None, int | None]] = raw_seeds,
                    cur_fh: np.ndarray = pf0_fh,
                    cur_ihd: int = pf0_ihd,
                ) -> tuple[int, bool]:
                    while pos < len(seq):
                        cs_c, (_, _, mol_c) = seq[pos]
                        pos += 1
                        if cs_c in cur_seen or cs_c in cur_rej:
                            continue
                        if _mol_keys(mol_c) & cur_tkeys:
                            cur_rej.add(cs_c)
                            continue
                        cur_raw.append((cs_c, cur_src, cur_fh, cur_ihd))
                        cur_seen.add(cs_c)
                        return pos, True
                    return pos, False

                while added_dec < max_dec_seeds and (
                    i_fp < len(by_fp) or i_cnt < len(by_cnt)
                ):
                    for _ in range(3):
                        if added_dec >= max_dec_seeds:
                            break
                        i_fp, ok = _try_pick(by_fp, i_fp)
                        if ok:
                            added_dec += 1
                    if added_dec < max_dec_seeds:
                        i_cnt, ok = _try_pick(by_cnt, i_cnt)
                        if ok:
                            added_dec += 1

        if include_pf1:
            for pf_k in (1, 2):
                if pred_formulas.shape[1] <= pf_k:
                    continue
                pfk = pred_formulas[idx][pf_k]
                pfk_t = tuple(pfk.tolist())
                if pfk_t == pf0_t or sum(pfk_t) <= 0:
                    continue
                pfk_fh, pfk_ihd = target_formula_to_invariants(pfk)
                added_pfk = 0
                cap_pfk = 4 if pf_k == 1 else 2
                for s in ref.top_same(p_vec, pfk_t, cap_pfk * 2):
                    if _smiles_keys(s) & tkeys:
                        continue
                    dm = Chem.MolFromSmiles(s)
                    if dm is None:
                        continue
                    Chem.RemoveStereochemistry(dm)
                    cs = Chem.MolToSmiles(dm, isomericSmiles=False)
                    if cs not in seen_smi:
                        raw_seeds.append((cs, f"db_pf{pf_k}", pfk_fh, pfk_ihd))
                        seen_smi.add(cs)
                        added_pfk += 1
                        if added_pfk >= cap_pfk:
                            break
                if pf_k == 1 and max_analog_seeds > 0:
                    added_ana1 = 0
                    ana1_cap = min(12, max(4, max_analog_seeds // 4))
                    for s in ref.top_analogs(
                        p_vec,
                        pfk,
                        k=max(16, ana1_cap * 2),
                        max_heavy_l1=13,
                        motif_deltas=MOTIF_F_HEAVY,
                        max_atomic_l1=3,
                    ):
                        if _smiles_keys(s) & tkeys:
                            continue
                        dm = Chem.MolFromSmiles(s)
                        if dm is None:
                            continue
                        Chem.RemoveStereochemistry(dm)
                        cs = Chem.MolToSmiles(dm, isomericSmiles=False)
                        if cs not in seen_smi:
                            raw_seeds.append((cs, "analog_pf1", pfk_fh, pfk_ihd))
                            seen_smi.add(cs)
                            added_ana1 += 1
                            if added_ana1 >= ana1_cap:
                                break

        seed_states: list[tuple[GraphState, str]] = []
        seen_h: set[tuple[int, tuple[int, ...], int]] = set()
        fast_ana = max_analog_seeds > 20
        for cs, src_name, tfh, tihd in raw_seeds:
            st = state_from_smiles(
                cs,
                target_f_heavy=tfh,
                target_ihd=tihd,
                score_only=fast_ana and src_name.startswith("analog_"),
            )
            if st is None:
                continue
            s_key = (st.wl3_ki, tuple(st.target_f_heavy.tolist()), int(st.target_ihd_eff))
            if s_key in seen_h:
                continue
            if not (pf0_ok and src_name == "analog_pf0"):
                mol_chk = st.to_rdkit_mol()
                if mol_chk is not None and (_mol_keys(mol_chk) & tkeys):
                    continue
            seen_h.add(s_key)
            seed_states.append((st, src_name))

        tasks.append(
            Bench133Task(
                mid=mid,
                source=src,
                tag=x["tag"],
                is_base_miss=mid not in base_union,
                truth_smiles=x["smiles"],
                truth_keys=tkeys,
                truth_wl2=truth_wl2,
                truth_tauts=truth_tauts,
                pf0_matches_truth=pf0_ok,
                seed_states=seed_states,
                spectra=sp,
                pred_fp=p_vec,
                sf_queries=sf_queries_map.get(src, []),
            )
        )
    return tasks


def _state_matches_bench_truth(st: GraphState, task: Bench133Task, force_rdkit: bool = False) -> bool:
    need_rd = force_rdkit or (st.wl3_ki in task.truth_tauts)
    if (
        not need_rd
        and task.truth_wl2 is not None
        and wl2_jaccard(st.wl2_sorted, task.truth_wl2) >= 0.72
    ):
        need_rd = True
    if not need_rd:
        return False
    mol = st.to_rdkit_mol()
    if mol is None:
        return False
    return bool(_mol_keys(mol) & task.truth_keys)


def _rank_summary(
    tasks: list[Bench133Task],
    ranked_lists: list[list[ArchiveCandidate]],
    eval_counts: list[int],
    elapsed: float,
) -> dict:
    def _agg(idxs: list[int]) -> dict:
        n = len(idxs)
        h1 = h5 = h8 = h25 = hany = step0_hits = 0
        s_proxs: list[float] = []
        t1_proxs: list[float] = []
        b_proxs: list[float] = []
        hits_detail: list[dict] = []
        for idx in idxs:
            task = tasks[idx]
            ranked = ranked_lists[idx]
            if task.truth_wl2 is not None and task.seed_states:
                sp = max(
                    wl2_jaccard(st.wl2_sorted, task.truth_wl2)
                    for st, _ in task.seed_states
                )
            else:
                sp = 0.0
            s_proxs.append(sp)
            if not ranked:
                t1_proxs.append(sp)
                b_proxs.append(sp)
                continue
            matched_rank = -1
            matched_src = ""
            matched_step = -1
            best_p = sp
            for r_i, c in enumerate(ranked):
                if task.truth_wl2 is not None:
                    best_p = max(best_p, wl2_jaccard(c.state.wl2_sorted, task.truth_wl2))
                if matched_rank < 0 and _state_matches_bench_truth(
                    c.state, task, force_rdkit=(r_i < 30)
                ):
                    matched_rank = r_i
                    matched_src = c.origin
                    matched_step = c.step
            t1_p = (
                wl2_jaccard(ranked[0].state.wl2_sorted, task.truth_wl2)
                if task.truth_wl2 is not None
                else 0.0
            )
            t1_proxs.append(t1_p)
            b_proxs.append(best_p)
            if matched_rank >= 0:
                hany += 1
                if matched_step == 0:
                    step0_hits += 1
                if matched_rank == 0:
                    h1 += 1
                if matched_rank < 5:
                    h5 += 1
                if matched_rank < 8:
                    h8 += 1
                if matched_rank < 25:
                    h25 += 1
                hits_detail.append(
                    {
                        "mid": task.mid,
                        "tag": task.tag,
                        "is_base_miss": task.is_base_miss,
                        "rank": matched_rank + 1,
                        "origin": matched_src,
                        "step": matched_step,
                    }
                )
        den = max(1, n)
        return {
            "n": n,
            "hit1": h1,
            "hit5": h5,
            "hit8": h8,
            "hit25": h25,
            "any_hit": hany,
            "step0_hits": step0_hits,
            "hit1_rate": round(h1 / den, 4),
            "hit5_rate": round(h5 / den, 4),
            "hit8_rate": round(h8 / den, 4),
            "hit25_rate": round(h25 / den, 4),
            "any_rate": round(hany / den, 4),
            "mean_start_prox": round(float(np.mean(s_proxs)) if s_proxs else 0.0, 4),
            "mean_top1_prox": round(float(np.mean(t1_proxs)) if t1_proxs else 0.0, 4),
            "mean_best_prox": round(float(np.mean(b_proxs)) if b_proxs else 0.0, 4),
            "hits_detail": hits_detail,
        }

    all_idxs = list(range(len(tasks)))
    miss_idxs = [i for i, t in enumerate(tasks) if t.is_base_miss]
    tz_idxs = [i for i, t in enumerate(tasks) if t.tag in ("out86_tz", "in86_tz_np")]
    by_tag = {}
    for tag in ("out86_tz", "in86_tz_np", "f0_np_ex_clean", "f0_large_np"):
        t_idxs = [i for i, t in enumerate(tasks) if t.tag == tag]
        if t_idxs:
            sub_res = _agg(t_idxs)
            sub_res.pop("hits_detail", None)
            by_tag[tag] = sub_res

    all_res = _agg(all_idxs)
    miss_res = _agg(miss_idxs)
    tz_res = _agg(tz_idxs)
    tz_res.pop("hits_detail", None)
    all_res.pop("hits_detail", None)
    return {
        "all": all_res,
        "misses_67": miss_res,
        "tz_59": tz_res,
        "by_tag": by_tag,
        "mean_evals": round(float(np.mean(eval_counts)) if eval_counts else 0.0, 2),
        "sec_per_mol": round(elapsed / max(1, len(tasks)), 3),
    }


def _score_beam_pool_z(
    entries: list[
        tuple[
            GraphState,
            str,
            int,
            frozenset[int],
            list[tuple[float, Action]],
            float,
            float,
            float,
            float,
            float,
            float,
            float,
            float,
        ]
    ],
    has_motif: bool,
) -> list[
    tuple[
        GraphState,
        str,
        int,
        frozenset[int],
        list[tuple[float, Action]],
        float,
        float,
    ]
]:
    k = len(entries)
    if k == 0:
        return []
    out: list[
        tuple[
            GraphState,
            str,
            int,
            frozenset[int],
            list[tuple[float, Action]],
            float,
            float,
        ]
        | None
    ] = [None] * k

    ex_idxs = [j for j, e in enumerate(entries) if e[0].is_exact_formula]
    xf_idxs = [j for j, e in enumerate(entries) if not e[0].is_exact_formula]

    if ex_idxs:
        sub = [entries[j] for j in ex_idxs]
        m = len(sub)
        n_med = float(np.median([e[0].n for e in sub]))
        fb_floor = max(6.0, 0.35 * n_med)
        fcos_arr = np.array([e[7] for e in sub], dtype=np.float32)
        max_fcos = float(np.max(fcos_arr))
        fp_trust = float(np.clip((max_fcos - 0.45) / 0.35, 0.35, 1.0))
        ms_boost = 1.0 + 0.45 * (1.0 - fp_trust)
        z_v7 = _damped_z(np.array([e[5] for e in sub], dtype=np.float32), 0.5)
        z_fb = _damped_z(np.array([e[6] for e in sub], dtype=np.float32), fb_floor)
        z_fcos = _damped_z(fcos_arr, 0.04)
        z_ex = _damped_z(np.array([e[8] for e in sub], dtype=np.float32), 0.5)
        z_vl = _damped_z(np.array([e[9] for e in sub], dtype=np.float32), 0.10)
        z_pr = _damped_z(np.array([e[10] for e in sub], dtype=np.float32), 0.05)
        z_mf = (
            _damped_z(np.array([e[11] for e in sub], dtype=np.float32), 0.05)
            if has_motif
            else np.zeros(m, dtype=np.float32)
        )
        z_lp = _damped_z(np.array([e[12] for e in sub], dtype=np.float32), 1.0)
        for loc, j in enumerate(ex_idxs):
            st, orig, sid, vis, acts = entries[j][:5]
            exploit_sc = float(
                0.28 * ms_boost * z_v7[loc]
                + fp_trust * (0.22 * z_fb[loc] + 0.24 * z_fcos[loc])
                + 0.30 * ms_boost * z_ex[loc]
                + 0.28 * z_pr[loc]
                + 0.12 * ms_boost * z_mf[loc]
                + 0.20 * z_lp[loc]
            )
            explore_sc = float(
                0.45 * z_vl[loc]
                + 0.32 * z_pr[loc]
                + fp_trust * (0.18 * z_fb[loc] + 0.22 * z_fcos[loc])
                + 0.25 * z_lp[loc]
            )
            out[j] = (st, orig, sid, vis, acts, exploit_sc, explore_sc)

    if xf_idxs:
        sub = [entries[j] for j in xf_idxs]
        m = len(sub)
        n_med = float(np.median([e[0].n for e in sub]))
        fb_floor = max(6.0, 0.35 * n_med)
        fcos_arr = np.array([e[7] for e in sub], dtype=np.float32)
        max_fcos = float(np.max(fcos_arr))
        fp_trust = float(np.clip((max_fcos - 0.45) / 0.35, 0.40, 1.0))
        z_fb = _damped_z(np.array([e[6] for e in sub], dtype=np.float32), fb_floor)
        z_fcos = _damped_z(fcos_arr, 0.05)
        z_vl = _damped_z(np.array([e[9] for e in sub], dtype=np.float32), 0.10)
        z_pr = _damped_z(np.array([e[10] for e in sub], dtype=np.float32), 0.05)
        z_mf = (
            _damped_z(np.array([e[11] for e in sub], dtype=np.float32), 0.05)
            if has_motif
            else np.zeros(m, dtype=np.float32)
        )
        z_lp = _damped_z(np.array([e[12] for e in sub], dtype=np.float32), 1.0)
        for loc, j in enumerate(xf_idxs):
            st, orig, sid, vis, acts = entries[j][:5]
            explore_sc = float(
                0.45 * z_vl[loc]
                + fp_trust * (0.45 * z_fcos[loc] + 0.20 * z_fb[loc])
                + 0.35 * z_pr[loc]
                + 0.15 * z_mf[loc]
                + 0.25 * z_lp[loc]
                - 0.35 * float(st.formula_l1)
            )
            out[j] = (st, orig, sid, vis, acts, explore_sc, explore_sc)

    return [e for e in out if e is not None]


def _rank_stage1_archive(
    arch: dict[int, ArchiveCandidate], has_motif: bool
) -> list[ArchiveCandidate]:
    cands = list(arch.values())
    if len(cands) <= 1:
        return cands
    n_med = float(np.median([c.state.n for c in cands]))
    fb_floor = max(2.0, 0.15 * n_med)
    fcos_arr = np.array([c.fp_cos for c in cands], dtype=np.float32)
    max_fcos = float(np.max(fcos_arr))
    fp_trust = float(np.clip((max_fcos - 0.45) / 0.35, 0.35, 1.0)) if max_fcos > 0.0 else 1.0
    ms_boost = 1.0 + 0.45 * (1.0 - fp_trust)
    z_v7 = _damped_z(np.array([c.v7 for c in cands], dtype=np.float32), 0.25)
    z_fb = _damped_z(np.array([c.fp_bern for c in cands], dtype=np.float32), fb_floor)
    z_fcos = (
        _damped_z(fcos_arr, 0.03)
        if max_fcos > 0.0
        else np.zeros(len(cands), dtype=np.float32)
    )
    z_ex = _damped_z(np.array([c.exact for c in cands], dtype=np.float32), 0.5)
    z_pr = _damped_z(np.array([c.prox for c in cands], dtype=np.float32), 0.03)
    z_mf = (
        _damped_z(np.array([c.motif for c in cands], dtype=np.float32), 0.03)
        if has_motif
        else np.zeros(len(cands), dtype=np.float32)
    )
    ns_arr = np.array([c.n_seeds for c in cands], dtype=np.float32)
    z_ns = (
        _damped_z(np.log1p(ns_arr), 0.35)
        if float(np.max(ns_arr)) > 1.0
        else np.zeros(len(cands), dtype=np.float32)
    )
    fp_part = (
        fp_trust * (0.22 * z_fb + 0.24 * z_fcos)
        if max_fcos > 0.0
        else 0.42 * z_fb
    )
    sc = (
        0.28 * ms_boost * z_v7
        + fp_part
        + 0.30 * ms_boost * z_ex
        + 0.28 * z_pr
        + 0.12 * ms_boost * z_mf
        + 0.22 * z_ns
    )
    order = np.argsort(-sc, kind="stable").tolist()
    return [cands[j] for j in order]


@torch.no_grad()
def _run_bench133_beam_pass(
    model: CleavageRLModel,
    tasks: list[Bench133Task],
    seed_lists: list[list[tuple[GraphState, str]]],
    device: torch.device,
    motif_table: np.ndarray | None,
    beam_width: int,
    step0_width: int,
    branch_k: int,
    steps: int,
    mol_batch: int,
    chunk_size: int,
    w_fp: float,
    w_motif: float,
    w_exact: float,
    min_sw: int,
    min_hyp: int,
    min_unit: int,
    min_ws: int,
    min_xf: int,
    diverse_sim: float,
    diverse_pen: float,
    gumbel_temp: float,
    rng: np.random.Generator,
    seed_id_offset: int = 0,
) -> tuple[list[dict[int, ArchiveCandidate]], list[dict[int, set[int]]], list[int]]:
    all_archives: list[dict[int, ArchiveCandidate]] = []
    all_reached: list[dict[int, set[int]]] = []
    eval_counts: list[int] = []
    topk_sw = min_sw + 2 if min_sw > 0 else 0
    topk_hy = min_hyp + 1 if min_hyp > 0 else 0
    topk_u = min_unit + 2 if min_unit > 0 else 0
    topk_ws = min_ws + 2 if min_ws > 0 else 0
    topk_xf = min_xf + 2 if min_xf > 0 else 0
    pool = get_search_pool()
    has_motif = motif_table is not None and w_motif > 0.0

    for b0 in range(0, len(tasks), mol_batch):
        sub = tasks[b0 : b0 + mol_batch]
        sub_seeds = seed_lists[b0 : b0 + mol_batch]
        m_cnt = len(sub)
        if not any(sub_seeds):
            all_archives.extend({} for _ in range(m_cnt))
            all_reached.extend({} for _ in range(m_cnt))
            eval_counts.extend(0 for _ in range(m_cnt))
            continue
        spec_batch, peaks_list = collate_spectra([t.spectra for t in sub])
        spec_batch_dev = move_batch_to_device(spec_batch, device)
        with torch.amp.autocast(
            device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
        ):
            spec_cache = model.encode_spectra(spec_batch_dev)

        def eval_policy_chunk(
            items_states: list[tuple[int, GraphState]],
            want_topk: bool,
            cur_peaks: list = peaks_list,
            cur_spec: SpectrumCache = spec_cache,
            cur_sub: list[Bench133Task] = sub,
        ) -> tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            list[list[tuple[float, Action]]],
        ]:
            if not items_states:
                z = np.zeros(0, np.float32)
                return z, z, z, z, z, z, []
            n_tot = len(items_states)
            s_arr = np.empty(n_tot, dtype=np.float32)
            p_arr = np.empty(n_tot, dtype=np.float32)
            e_arr = np.empty(n_tot, dtype=np.float32)
            v_arr = np.empty(n_tot, dtype=np.float32)
            b_arr = np.empty(n_tot, dtype=np.float32)
            c_arr = np.empty(n_tot, dtype=np.float32)
            acts_out: list[list[tuple[float, Action]]] = [[] for _ in range(n_tot)]
            chunk_groups = sorted_chunk_groups(
                items_states, chunk_size, min_chunks=4 if pool is not None else 1
            )

            def _iter_batches():
                if pool is not None and n_tot >= 64 and len(chunk_groups) >= 2:
                    yield from iter_pack_and_collate_chunks(
                        pool,
                        chunk_groups,
                        items_states,
                        cur_peaks,
                        lambda mi: cur_sub[mi].pred_fp,
                        score_only=not want_topk,
                    )
                else:
                    for idxs in chunk_groups:
                        chunk = [items_states[k] for k in idxs]
                        packed = [
                            pack_state_for_peaks(
                                st,
                                cur_peaks[mi],
                                cleavage=cleave_fast(st.to_cleavage_graph()),
                                pred_fp=cur_sub[mi].pred_fp,
                            )
                            for mi, st in chunk
                        ]
                        spec_ids = [mi for mi, _ in chunk]
                        np_b = collate_packed_steps_np(
                            packed,
                            spec_idx=spec_ids,
                            include_targets=False,
                            score_only=not want_topk,
                        )
                        fb_c = np.asarray(
                            [float(p["fp_bern"]) for p in packed], dtype=np.float32
                        )
                        fc_c = np.asarray(
                            [float(p["fp_global"][0]) for p in packed], dtype=np.float32
                        )
                        ei_c = np.asarray(
                            [float(p["exp_int"]) for p in packed], dtype=np.float32
                        )
                        yield idxs, chunk, np_b, fb_c, fc_c, ei_c

            for idxs, chunk, np_batch, fb_c, fc_c, _ei_c in _iter_batches():
                batch = move_batch_to_device(np_batch_to_torch(np_batch), device)
                pad_size = int(batch["atoms"].shape[1])
                with torch.amp.autocast(
                    device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
                ):
                    pout = model.forward_trunk(
                        cur_spec, batch, score_only=not want_topk
                    )
                    tk = (
                        model.topk_actions(
                            pout,
                            batch,
                            k=branch_k + 6,
                            top_dec_edges=None,
                            min_sw=topk_sw,
                            min_hyp=topk_hy,
                            min_unit=topk_u,
                            min_ws=topk_ws,
                            min_xf=topk_xf,
                            mask_stop=True,
                            cpu_batch=np_batch,
                        )
                        if want_topk
                        else None
                    )
                sc_c = pout.score.float().cpu().numpy()
                pr_c = pout.prox.float().cpu().numpy()
                ex_c = pout.exact_logit.float().cpu().numpy()
                vl_c = pout.value.float().cpu().numpy()
                idx_arr = np.asarray(idxs, dtype=np.int64)
                s_arr[idx_arr] = sc_c
                p_arr[idx_arr] = pr_c
                e_arr[idx_arr] = ex_c
                v_arr[idx_arr] = vl_c
                b_arr[idx_arr] = fb_c
                c_arr[idx_arr] = fc_c
                if tk is not None:
                    for orig_i, (_, st), cands in zip(idxs, chunk, tk, strict=True):
                        acts_out[orig_i] = [
                            (lp, action_from_padded_indices(st, pad_size, br, i1, i2))
                            for lp, br, i1, i2 in cands
                        ]
            return (
                s_arr,
                p_arr,
                e_arr,
                v_arr,
                b_arr,
                c_arr,
                (acts_out if want_topk else []),
            )

        init_items: list[tuple[int, GraphState]] = []
        init_origins: list[str] = []
        init_sids: list[int] = []
        for i, sl in enumerate(sub_seeds):
            for s_pos, (st, orig) in enumerate(sl):
                init_items.append((i, st))
                init_origins.append(orig)
                init_sids.append(seed_id_offset + s_pos)

        (
            init_scores,
            init_proxs,
            init_ex,
            init_vals,
            init_berns,
            init_cos,
            init_acts,
        ) = eval_policy_chunk(init_items, want_topk=True)
        beams: list[
            list[
                tuple[
                    GraphState,
                    str,
                    int,
                    frozenset[int],
                    list[tuple[float, Action]],
                ]
            ]
        ] = [[] for _ in range(m_cnt)]
        closed: list[set[int]] = [set() for _ in range(m_cnt)]
        reached: list[dict[int, set[int]]] = [{} for _ in range(m_cnt)]
        archives: list[dict[int, ArchiveCandidate]] = [{} for _ in range(m_cnt)]
        counts = [0] * m_cnt
        per_mol_init: list[list] = [[] for _ in range(m_cnt)]
        for k_i, (mi, st) in enumerate(init_items):
            mf = (
                motif_in_table_frac(st.wl2_sorted, motif_table)
                if motif_table is not None
                else 0.0
            )
            sc = float(init_scores[k_i])
            fb = float(init_berns[k_i])
            fc = float(init_cos[k_i])
            ex = float(init_ex[k_i])
            vl = float(init_vals[k_i])
            pr = float(init_proxs[k_i])
            orig = init_origins[k_i]
            sid = init_sids[k_i]
            counts[mi] += 1
            if st.is_exact_formula:
                reached[mi].setdefault(st.wl3_ki, set()).add(sid)
                fb_norm = fb * (20.0 / max(20.0, float(st.n)))
                arch_sc = (
                    sc
                    + w_fp * fb_norm
                    + (w_motif * mf if motif_table is not None else 0.0)
                    + w_exact * _exact_prob(ex)
                )
                prev = archives[mi].get(st.wl3_ki)
                if prev is None or arch_sc > prev.stage1:
                    archives[mi][st.wl3_ki] = ArchiveCandidate(
                        state=st,
                        stage1=arch_sc,
                        v7=sc,
                        fp_bern=fb,
                        exact=ex,
                        prox=pr,
                        motif=mf,
                        origin=orig,
                        step=0,
                        n_seeds=len(reached[mi][st.wl3_ki]),
                        fp_cos=fc,
                    )
            per_mol_init[mi].append(
                (st, orig, sid, frozenset({st.wl3_ki}), init_acts[k_i], sc, fb, fc, ex, vl, pr, mf, 0.0)
            )
        for i in range(m_cnt):
            scored_init = _score_beam_pool_z(per_mol_init[i], has_motif=has_motif)
            w0 = max(beam_width, step0_width)
            top = select_stratified_beam(
                scored_init,
                w0,
                state_fn=lambda e: e[0],
                score_fn=lambda e: e[5],
                explore_score_fn=lambda e: e[6],
                sim_threshold=diverse_sim,
                sim_penalty=diverse_pen,
                steps_left=steps,
            )
            beams[i] = [(e[0], e[1], e[2], e[3], e[4]) for e in top]
            for e in top:
                closed[i].add(e[0].wl3_ki)

        for step_idx in range(steps):
            need_next = step_idx + 1 < steps
            proposals: list[tuple[int, GraphState, float, str, int, frozenset[int]]] = []
            if pool is not None and m_cnt >= 4:
                mol_jobs = []
                per_mol_k: dict[int, int] = {}
                meta_lu: list[list[tuple[str, int]]] = [[] for _ in range(m_cnt)]
                for i in range(m_cnt):
                    n_b = len(beams[i])
                    eff_k = (
                        max(8, min(branch_k, (beam_width * branch_k) // max(1, n_b)))
                        if (step_idx == 0 and n_b > beam_width)
                        else branch_k
                    )
                    per_mol_k[i] = eff_k
                    b_entries = []
                    for e_idx, (st, orig, sid, t_vis, cands) in enumerate(beams[i]):
                        ordered_cands = cands
                        if gumbel_temp > 0.0 and len(cands) > 1:
                            u = rng.uniform(1e-6, 1.0 - 1e-6, size=len(cands))
                            g = -np.log(-np.log(u))
                            scored_c = [
                                (c[0] + gumbel_temp * float(g[j]), c)
                                for j, c in enumerate(cands)
                            ]
                            scored_c.sort(key=lambda z: z[0], reverse=True)
                            ordered_cands = [z[1] for z in scored_c]
                        meta_lu[i].append((orig, sid))
                        b_entries.append(
                            (
                                st.atoms,
                                st.bonds,
                                st.target_f_heavy,
                                st.target_ihd_eff,
                                st.is_exact_formula,
                                st.wl3_ki,
                                t_vis,
                                ordered_cands,
                                e_idx,
                            )
                        )
                    if b_entries:
                        mol_jobs.append((i, b_entries, closed[i]))
                for mol_i, _new_vis, mol_out in expand_mols_parallel(
                    pool,
                    mol_jobs,
                    branch_k,
                    min_sw,
                    min_hyp,
                    min_unit,
                    min_ws,
                    min_xf,
                    exact_formula_only=not need_next,
                    score_only=not need_next,
                    per_mol_k=per_mol_k,
                ):
                    for e_idx, nst, lp, _, _, n_vis in mol_out:
                        orig_e, sid_e = meta_lu[mol_i][e_idx]
                        proposals.append((mol_i, nst, lp, orig_e, sid_e, n_vis))
            else:
                for i in range(m_cnt):
                    n_b = len(beams[i])
                    eff_k = (
                        max(8, min(branch_k, (beam_width * branch_k) // max(1, n_b)))
                        if (step_idx == 0 and n_b > beam_width)
                        else branch_k
                    )
                    step_vis = set(closed[i])
                    for st, orig, sid, t_vis, cands in beams[i]:
                        ordered_cands = cands
                        if gumbel_temp > 0.0 and len(cands) > 1:
                            u = rng.uniform(1e-6, 1.0 - 1e-6, size=len(cands))
                            g = -np.log(-np.log(u))
                            scored_c = [
                                (c[0] + gumbel_temp * float(g[j]), c)
                                for j, c in enumerate(cands)
                            ]
                            scored_c.sort(key=lambda z: z[0], reverse=True)
                            ordered_cands = [z[1] for z in scored_c]
                        for nst, lp, _ in expand_with_branch_quotas(
                            st,
                            ordered_cands,
                            step_vis,
                            eff_k,
                            min_sw=min_sw,
                            min_hyp=min_hyp,
                            min_unit=min_unit,
                            min_ws=min_ws,
                            min_xf=min_xf,
                            traj_visited=t_vis,
                            exact_formula_only=not need_next,
                            score_only=not need_next,
                        ):
                            proposals.append(
                                (i, nst, lp, orig, sid, t_vis | frozenset({nst.wl3_ki}))
                            )
            if not proposals:
                break
            (
                prop_scores,
                prop_proxs,
                prop_ex,
                prop_vals,
                prop_berns,
                prop_cos,
                prop_acts,
            ) = eval_policy_chunk(
                [(mi, st) for mi, st, _, _, _, _ in proposals], want_topk=need_next
            )
            per_mol_new: list[list] = [[] for _ in range(m_cnt)]
            for idx_p, (mi, st, lp, orig, sid, n_vis) in enumerate(proposals):
                mf = (
                    motif_in_table_frac(st.wl2_sorted, motif_table)
                    if motif_table is not None
                    else 0.0
                )
                sc = float(prop_scores[idx_p])
                fb = float(prop_berns[idx_p])
                fc = float(prop_cos[idx_p])
                ex = float(prop_ex[idx_p])
                vl = float(prop_vals[idx_p])
                pr = float(prop_proxs[idx_p])
                acts_p = prop_acts[idx_p] if need_next else []
                counts[mi] += 1
                if st.is_exact_formula:
                    r_set = reached[mi].setdefault(st.wl3_ki, set())
                    r_set.add(sid)
                    fb_norm = fb * (20.0 / max(20.0, float(st.n)))
                    arch_sc = (
                        sc
                        + w_fp * fb_norm
                        + (w_motif * mf if motif_table is not None else 0.0)
                        + w_exact * _exact_prob(ex)
                    )
                    prev = archives[mi].get(st.wl3_ki)
                    if prev is None or arch_sc > prev.stage1:
                        archives[mi][st.wl3_ki] = ArchiveCandidate(
                            state=st,
                            stage1=arch_sc,
                            v7=sc,
                            fp_bern=fb,
                            exact=ex,
                            prox=pr,
                            motif=mf,
                            origin=orig,
                            step=step_idx + 1,
                            n_seeds=len(r_set),
                            fp_cos=fc,
                        )
                    else:
                        prev.n_seeds = len(r_set)
                per_mol_new[mi].append(
                    (st, orig, sid, n_vis, acts_p, sc, fb, fc, ex, vl, pr, mf, lp)
                )
            if need_next:
                rem_steps = steps - step_idx - 1
                for i in range(m_cnt):
                    scored_new = _score_beam_pool_z(per_mol_new[i], has_motif=has_motif)
                    dedup: dict[int, tuple] = {}
                    for entry in scored_new:
                        h = entry[0].wl3_ki
                        if h not in dedup or entry[5] > dedup[h][5]:
                            dedup[h] = entry
                    top = select_stratified_beam(
                        list(dedup.values()),
                        beam_width,
                        state_fn=lambda e: e[0],
                        score_fn=lambda e: e[5],
                        explore_score_fn=lambda e: e[6],
                        sim_threshold=diverse_sim,
                        sim_penalty=diverse_pen,
                        steps_left=rem_steps,
                    )
                    beams[i] = [(e[0], e[1], e[2], e[3], e[4]) for e in top]
                    for e in top:
                        closed[i].add(e[0].wl3_ki)
        all_archives.extend(archives)
        all_reached.extend(reached)
        eval_counts.extend(counts)

    return all_archives, all_reached, eval_counts


@torch.no_grad()
def _prescreen_analog_seeds(
    model: CleavageRLModel,
    tasks: list[Bench133Task],
    ana_seeds: list[list[tuple[GraphState, str]]],
    device: torch.device,
    keep_k: int = 20,
    protect_fp: int = 4,
    mol_batch: int = 32,
    chunk_size: int = 512,
) -> list[list[tuple[GraphState, str]]]:
    pool = get_search_pool()
    out: list[list[tuple[GraphState, str]]] = [[] for _ in range(len(tasks))]
    for b0 in range(0, len(tasks), mol_batch):
        sub = tasks[b0 : b0 + mol_batch]
        sub_ana = ana_seeds[b0 : b0 + mol_batch]
        m_cnt = len(sub)
        items_states: list[tuple[int, GraphState]] = []
        item_orig: list[tuple[int, int, str]] = []
        for i, sl in enumerate(sub_ana):
            if len(sl) <= keep_k:
                continue
            for pos, (st, orig) in enumerate(sl):
                items_states.append((i, st))
                item_orig.append((i, pos, orig))
        if not items_states:
            for i, sl in enumerate(sub_ana):
                kept = []
                for st, orig in sl:
                    if st.transfer_dec_valid.size == 0 and st.m > 0:
                        try:
                            st = analyze_state(
                                st.atoms,
                                st.bonds,
                                target_f_heavy=st.target_f_heavy,
                                target_ihd=st.target_ihd_eff,
                                score_only=False,
                            )
                        except ValueError:
                            continue
                    kept.append((st, orig))
                out[b0 + i] = kept
            continue

        spec_batch, peaks_list = collate_spectra([t.spectra for t in sub])
        spec_batch_dev = move_batch_to_device(spec_batch, device)
        with torch.amp.autocast(
            device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
        ):
            spec_cache = model.encode_spectra(spec_batch_dev)

        n_tot = len(items_states)
        pr_arr = np.empty(n_tot, dtype=np.float32)
        vl_arr = np.empty(n_tot, dtype=np.float32)
        fb_arr = np.empty(n_tot, dtype=np.float32)
        fc_arr = np.empty(n_tot, dtype=np.float32)
        ei_arr = np.empty(n_tot, dtype=np.float32)
        chunk_groups = sorted_chunk_groups(
            items_states, chunk_size, min_chunks=4 if pool is not None else 1
        )

        def _iter_sc(
            _cg=chunk_groups,
            _is=items_states,
            _pk=peaks_list,
            _sub=sub,
            _nt=n_tot,
        ):
            if pool is not None and _nt >= 64 and len(_cg) >= 2:
                yield from iter_pack_and_collate_chunks(
                    pool,
                    _cg,
                    _is,
                    _pk,
                    lambda mi: _sub[mi].pred_fp,
                    score_only=True,
                )
            else:
                for idxs in _cg:
                    ch = [_is[k] for k in idxs]
                    packed = [
                        pack_state_for_peaks(
                            st,
                            _pk[mi],
                            cleavage=cleave_fast(st.to_cleavage_graph()),
                            pred_fp=_sub[mi].pred_fp,
                        )
                        for mi, st in ch
                    ]
                    np_b = collate_packed_steps_np(
                        packed,
                        spec_idx=[mi for mi, _ in ch],
                        include_targets=False,
                        score_only=True,
                    )
                    fb_c = np.asarray([float(p["fp_bern"]) for p in packed], dtype=np.float32)
                    fc_c = np.asarray([float(p["fp_global"][0]) for p in packed], dtype=np.float32)
                    ei_c = np.asarray([float(p["exp_int"]) for p in packed], dtype=np.float32)
                    yield idxs, ch, np_b, fb_c, fc_c, ei_c

        for idxs, _ch, np_batch, fb_c, fc_c, ei_c in _iter_sc():
            batch = move_batch_to_device(np_batch_to_torch(np_batch), device)
            with torch.amp.autocast(
                device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
            ):
                pout = model.forward_trunk(spec_cache, batch, score_only=True)
            idx_a = np.asarray(idxs, dtype=np.int64)
            pr_arr[idx_a] = pout.prox.float().cpu().numpy()
            vl_arr[idx_a] = pout.value.float().cpu().numpy()
            fb_arr[idx_a] = fb_c
            fc_arr[idx_a] = fc_c
            ei_arr[idx_a] = ei_c + np_batch["delta_f"][:, 12]

        by_mol: list[list[tuple[int, int, GraphState, str, float, float, float, float, float]]] = [
            [] for _ in range(m_cnt)
        ]
        for k_i, (mi, pos, orig) in enumerate(item_orig):
            st = items_states[k_i][1]
            by_mol[mi].append(
                (
                    pos,
                    k_i,
                    st,
                    orig,
                    float(vl_arr[k_i]),
                    float(pr_arr[k_i]),
                    float(fc_arr[k_i]),
                    float(fb_arr[k_i]),
                    float(ei_arr[k_i]),
                )
            )
        for i in range(m_cnt):
            sl = sub_ana[i]
            if len(sl) <= keep_k:
                chosen = sl
            else:
                rows_m = by_mol[i]
                zv = _damped_z(np.array([r[4] for r in rows_m], dtype=np.float32), 0.10)
                zp = _damped_z(np.array([r[5] for r in rows_m], dtype=np.float32), 0.05)
                zc = _damped_z(np.array([r[6] for r in rows_m], dtype=np.float32), 0.05)
                zb = _damped_z(np.array([r[7] for r in rows_m], dtype=np.float32), 10.0)
                ze = _damped_z(np.array([r[8] for r in rows_m], dtype=np.float32), 0.10)
                scored_m = [
                    (
                        r[0],
                        r[2],
                        r[3],
                        float(
                            0.35 * zv[j]
                            + 0.35 * zp[j]
                            + 0.30 * zc[j]
                            + 0.15 * zb[j]
                            + 0.15 * ze[j]
                            - 0.12 * float(r[2].formula_l1)
                        ),
                    )
                    for j, r in enumerate(rows_m)
                ]
                prot = [e for e in scored_m if e[0] < protect_fp]
                pf1_cands = [e for e in scored_m if e[2] == "analog_pf1"]
                pf1_cands.sort(key=lambda e: e[0])
                prot_keys = {
                    (e[1].wl3_ki, tuple(e[1].target_f_heavy.tolist()), int(e[1].target_ihd_eff))
                    for e in prot
                }
                for e in pf1_cands[:4]:
                    ek = (e[1].wl3_ki, tuple(e[1].target_f_heavy.tolist()), int(e[1].target_ihd_eff))
                    if ek not in prot_keys:
                        prot.append(e)
                        prot_keys.add(ek)
                rem = [
                    e
                    for e in scored_m
                    if (e[1].wl3_ki, tuple(e[1].target_f_heavy.tolist()), int(e[1].target_ihd_eff))
                    not in prot_keys
                ]
                picked_rem = select_diverse_beam(
                    rem,
                    max(0, keep_k - len(prot)),
                    state_fn=lambda e: e[1],
                    score_fn=lambda e: e[3],
                    sim_threshold=0.88,
                    sim_penalty=1.5,
                )
                chosen = [(e[1], e[2]) for e in prot + picked_rem]
            rebuilt: list[tuple[GraphState, str]] = []
            for st, orig in chosen:
                if st.transfer_dec_valid.size == 0 and st.m > 0:
                    try:
                        st = analyze_state(
                            st.atoms,
                            st.bonds,
                            target_f_heavy=st.target_f_heavy,
                            target_ihd=st.target_ihd_eff,
                            score_only=False,
                        )
                    except ValueError:
                        continue
                rebuilt.append((st, orig))
            out[b0 + i] = rebuilt
    return out


@torch.no_grad()
def run_bench133_search(
    model: CleavageRLModel,
    tasks: list[Bench133Task],
    device: torch.device,
    motif_table: np.ndarray | None,
    beam_width: int = 12,
    analog_beam_width: int = 10,
    branch_k: int = 14,
    steps: int = 6,
    mol_batch: int = 32,
    alpha_logp: float = 0.25,
    alpha_prox: float = 1.0,
    w_val: float = 2.0,
    chunk_size: int = 384,
    w_fp: float = 0.15,
    w_motif: float = 2.0,
    w_exact: float = 0.0,
    min_sw: int = 2,
    min_hyp: int = 0,
    min_unit: int = 2,
    min_ws: int = 2,
    min_xf: int = 4,
    diverse_sim: float = 0.90,
    diverse_pen: float = 1.5,
    gumbel_temp: float = 0.0,
    cr_model=None,
    cr_w: float = 0.6,
    sf_predictor=None,
    rerank_weights: dict[str, float] | None = None,
    rerank_floors: dict[str, float] | None = None,
    seed: int = 42,
) -> dict:
    _ = (alpha_logp, alpha_prox, w_val)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    model.eval()
    same_seeds = [
        [(st, orig) for st, orig in t.seed_states if st.is_exact_formula]
        for t in tasks
    ]
    ana_seeds = [
        [(st, orig) for st, orig in t.seed_states if not st.is_exact_formula]
        for t in tasks
    ]
    all_archives, all_reached, eval_counts = _run_bench133_beam_pass(
        model,
        tasks,
        same_seeds,
        device,
        motif_table=motif_table,
        beam_width=beam_width,
        step0_width=max(beam_width, 20),
        branch_k=branch_k,
        steps=steps,
        mol_batch=mol_batch,
        chunk_size=chunk_size,
        w_fp=w_fp,
        w_motif=w_motif,
        w_exact=w_exact,
        min_sw=min_sw,
        min_hyp=min_hyp,
        min_unit=min_unit,
        min_ws=min_ws,
        min_xf=min_xf,
        diverse_sim=diverse_sim,
        diverse_pen=diverse_pen,
        gumbel_temp=gumbel_temp,
        rng=rng,
        seed_id_offset=0,
    )
    if analog_beam_width > 0 and any(ana_seeds):
        analog_keep = max(analog_beam_width * 2, 40)
        ana_seeds = _prescreen_analog_seeds(
            model,
            tasks,
            ana_seeds,
            device,
            keep_k=analog_keep,
            protect_fp=12,
            mol_batch=mol_batch,
            chunk_size=max(chunk_size, 512),
        )
        ana_archives, ana_reached, ana_counts = _run_bench133_beam_pass(
            model,
            tasks,
            ana_seeds,
            device,
            motif_table=motif_table,
            beam_width=analog_beam_width,
            step0_width=analog_keep,
            branch_k=branch_k,
            steps=steps,
            mol_batch=mol_batch,
            chunk_size=chunk_size,
            w_fp=w_fp,
            w_motif=w_motif,
            w_exact=w_exact,
            min_sw=min_sw,
            min_hyp=min_hyp,
            min_unit=min_unit,
            min_ws=min_ws,
            min_xf=min_xf,
            diverse_sim=diverse_sim,
            diverse_pen=diverse_pen,
            gumbel_temp=gumbel_temp,
            rng=rng,
            seed_id_offset=10000,
        )
        for i in range(len(tasks)):
            eval_counts[i] += ana_counts[i]
            dst = all_archives[i]
            r_dst = all_reached[i]
            for gh, sset in ana_reached[i].items():
                r_dst.setdefault(gh, set()).update(sset)
            for gh, cand in ana_archives[i].items():
                prev = dst.get(gh)
                if prev is None or cand.stage1 > prev.stage1:
                    dst[gh] = cand
            for gh, cand in dst.items():
                ss = r_dst.get(gh)
                if ss is not None:
                    cand.n_seeds = len(ss)

    search_elapsed = time.perf_counter() - t0
    has_motif = motif_table is not None and w_motif > 0.0
    stage1_ranked = [
        _rank_stage1_archive(arch, has_motif=has_motif) for arch in all_archives
    ]
    out: dict = {
        "stage1": _rank_summary(tasks, stage1_ranked, eval_counts, search_elapsed)
    }

    plaus_ranked = [
        filter_plausible_top(ranked, scan_limit=200) for ranked in stage1_ranked
    ]
    out["stage1_plausible"] = _rank_summary(
        tasks, plaus_ranked, eval_counts, search_elapsed
    )

    if rerank_weights is not None:
        t_rr = time.perf_counter()
        rr_ranked: list[list[ArchiveCandidate]] = []
        for task, ranked in zip(tasks, plaus_ranked, strict=True):
            reordered, _ = rerank_candidates_stage2(
                ranked,
                task.spectra,
                device,
                weights=rerank_weights,
                sf_predictor=sf_predictor,
                sf_queries=task.sf_queries if sf_predictor is not None else None,
                cr_model=cr_model,
                has_fp=True,
                has_motif=has_motif,
                scale_floors=rerank_floors,
                top_k=25,
                sf_top_k=80,
            )
            rr_ranked.append(reordered)
        rr_elapsed = time.perf_counter() - t_rr
        out["stage2_calibrated_plausible"] = _rank_summary(
            tasks, rr_ranked, eval_counts, search_elapsed + rr_elapsed
        )
    elif cr_model is not None:
        t_cr = time.perf_counter()
        cr_ranked: list[list[ArchiveCandidate]] = []
        for task, ranked in zip(tasks, plaus_ranked, strict=True):
            if len(ranked) <= 1:
                cr_ranked.append(ranked)
                continue
            top25 = ranked[:25]
            cr_sc = score_top_crv2(cr_model, top25, task.spectra, device)
            if cr_sc is None:
                cr_ranked.append(ranked)
                continue
            s1_sc = np.array([c.stage1 for c in top25], dtype=np.float32)
            s1_z = (s1_sc - s1_sc.mean()) / (s1_sc.std() + 1e-6)
            cr_z = (cr_sc - cr_sc.mean()) / (cr_sc.std() + 1e-6)
            order = np.argsort(-(s1_z + cr_w * cr_z))
            cr_ranked.append([top25[j] for j in order.tolist()] + ranked[25:])
        cr_elapsed = time.perf_counter() - t_cr
        out["stage2_crv2_plausible"] = _rank_summary(
            tasks, cr_ranked, eval_counts, search_elapsed + cr_elapsed
        )
    return out
