import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
from rdkit import Chem, RDLogger
from scipy import sparse

if os.environ.get("ENVEDA_SPECFLUX_PKG"):
    import enveda_casmi as _ec_pkg

    _sf_pkg = os.environ["ENVEDA_SPECFLUX_PKG"]
    if _sf_pkg not in _ec_pkg.__path__:
        _ec_pkg.__path__.append(_sf_pkg)

from enveda_casmi.specflux import inference as _sf_inf
from enveda_casmi.specflux.chemistry import (
    ACTIVATION_TO_ID,
    ADDUCT_TO_ID,
    cleave_lability_sorted,
    featurize_molecule,
)
from enveda_casmi.specflux.data import (
    MAX_SPECTRA_PER_BUNDLE,
    _filter_peaks_arr,
    _truncate_ce_steps,
    build_sparse_layout,
    classify_instrument,
)
from enveda_casmi.specflux.scoring import (
    resolve_batch_energies as _orig_resolve_batch_energies,
)
from enveda_casmi.specsearch.graft import (
    RGroupIndex,
    expand_rgroup_graft_one,
    retrieve_any_formula_donors_batched,
)
from enveda_casmi.specsearch.grammar import (
    FORMULA_DELTAS,
    op_bond_order_shifts,
    op_bridge_and_pendant,
    op_formula_delta_complete,
    prepare_kekule,
)
from enveda_casmi.specsearch.localize import (
    bernoulli_log_odds,
    r12_atom_blame,
    score_mol_fp,
)

RDLogger.DisableLog("rdApp.*")

CORE_DELTAS: tuple[str, ...] = (
    "+O",
    "-O",
    "+CH2",
    "-CH2",
    "+OMe",
    "-OMe",
    "+2H",
    "-2H",
)

SEC_DELTAS: tuple[str, ...] = (
    "+H2O",
    "-H2O",
    "+Ac",
    "-Ac",
    "+HO-Cl",
    "-HO+Cl",
)

CLEAN_DELTAS: tuple[str, ...] = CORE_DELTAS + SEC_DELTAS

_SF_VOCABS: dict[int, object] = {}
_RG_INDEX: RGroupIndex | None = None


class FastRefIndex:
    def __init__(
        self,
        ref_f: np.ndarray,
        ref_bits: np.ndarray,
        ref_off: np.ndarray,
        ref_smi: list[str],
        ref_ik: list[str],
        ref_mk: list[str],
        mask_keys: set[str],
    ) -> None:
        self.smi = ref_smi
        self.mat = sparse.csr_matrix(
            (
                np.ones(len(ref_bits), dtype=np.float32),
                ref_bits.astype(np.int32),
                ref_off.astype(np.int64),
            ),
            shape=(len(ref_off) - 1, 4096),
        )
        counts = np.diff(ref_off).astype(np.float32)
        self.counts = counts
        self.inv_norms = np.where(
            counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0
        ).astype(np.float32)
        valid_mask = np.zeros(len(ref_smi), dtype=bool)
        raw_map: dict[tuple[int, ...], list[int]] = {}
        for idx, (ik, mk) in enumerate(zip(ref_ik, ref_mk, strict=True)):
            if counts[idx] == 0:
                continue
            if mask_keys and (ik in mask_keys or mk in mask_keys):
                continue
            valid_mask[idx] = True
            raw_map.setdefault(tuple(ref_f[idx].tolist()), []).append(idx)
        self.valid_mask = valid_mask
        self.f_rows: dict[tuple[int, ...], np.ndarray] = {
            k: np.asarray(v, dtype=np.int32) for k, v in raw_map.items()
        }

    def max_same_cos(self, pred_fp: np.ndarray, pf_t: tuple[int, ...]) -> float:
        rows = self.f_rows.get(pf_t)
        if rows is None or len(rows) == 0:
            return 0.0
        punit = (pred_fp / (float(np.linalg.norm(pred_fp)) + 1e-8)).astype(np.float32)
        sc = np.asarray(self.mat[rows] @ punit, dtype=np.float32) * self.inv_norms[rows]
        return float(sc.max())

    def retrieve_graft_donors(
        self,
        pred_fps: list[np.ndarray],
        k_cos: int = 16,
        k_rec: int = 10,
        k_bern: int = 6,
    ) -> list[list[tuple[str, str]]]:
        return retrieve_any_formula_donors_batched(
            self.mat,
            self.inv_norms,
            self.counts,
            self.valid_mask,
            self.smi,
            pred_fps,
            k_cos=k_cos,
            k_rec=k_rec,
            k_bern=k_bern,
        )

    def _top_rows(
        self,
        rows: np.ndarray,
        pred_unit: np.ndarray,
        lo_f32: np.ndarray,
        k_cos: int,
        k_bern: int,
    ) -> list[str]:
        if len(rows) == 0 or (k_cos <= 0 and k_bern <= 0):
            return []
        sub = self.mat[rows]
        out: list[str] = []
        seen: set[str] = set()
        if k_bern > 0:
            bern = np.asarray(sub @ lo_f32, dtype=np.float32)
            kb = min(k_bern, len(rows))
            if kb < len(rows):
                part = np.argpartition(-bern, kb - 1)[:kb]
                order = part[np.argsort(-bern[part])]
            else:
                order = np.argsort(-bern)
            for pos in order:
                s = self.smi[int(rows[pos])]
                if s not in seen:
                    out.append(s)
                    seen.add(s)
        if k_cos > 0:
            cos = np.asarray(sub @ pred_unit, dtype=np.float32) * self.inv_norms[rows]
            kc = min(k_cos, len(rows))
            if kc < len(rows):
                part = np.argpartition(-cos, kc - 1)[:kc]
                order = part[np.argsort(-cos[part])]
            else:
                order = np.argsort(-cos)
            for pos in order:
                s = self.smi[int(rows[pos])]
                if s not in seen:
                    out.append(s)
                    seen.add(s)
        return out

    def top_same(self, pred_fp: np.ndarray, pf_t: tuple[int, ...], k: int) -> list[str]:
        rows = self.f_rows.get(pf_t)
        if rows is None or k <= 0:
            return []
        pnorm = float(np.linalg.norm(pred_fp)) + 1e-8
        pred_unit = (pred_fp / pnorm).astype(np.float32)
        lo_f32 = bernoulli_log_odds(pred_fp).astype(np.float32)
        sub = self.mat[rows]
        bern = np.asarray(sub @ lo_f32, dtype=np.float32)
        cos = np.asarray(sub @ pred_unit, dtype=np.float32) * self.inv_norms[rows]
        kk = min(k, len(rows))
        if kk < len(rows):
            pb = np.argpartition(-bern, kk - 1)[:kk]
            ob = pb[np.argsort(-bern[pb])]
            pc = np.argpartition(-cos, kk - 1)[:kk]
            oc = pc[np.argsort(-cos[pc])]
        else:
            ob = np.argsort(-bern)
            oc = np.argsort(-cos)
        out: list[str] = []
        seen: set[str] = set()
        for r_i in range(kk):
            for arr in (ob, oc):
                if r_i < len(arr):
                    s = self.smi[int(rows[arr[r_i]])]
                    if s not in seen:
                        out.append(s)
                        seen.add(s)
                        if len(out) >= k:
                            return out
        return out

    def select_per_delta(
        self,
        pred_fp: np.ndarray,
        pf0_t: tuple[int, ...],
        per_delta_cos: int = 2,
        per_delta_bern: int = 2,
        sec_cos: int = 1,
        sec_bern: int = 1,
        deltas: tuple[str, ...] = CLEAN_DELTAS,
    ) -> list[tuple[str, str]]:
        pnorm = float(np.linalg.norm(pred_fp)) + 1e-8
        pred_unit = (pred_fp / pnorm).astype(np.float32)
        lo_f32 = bernoulli_log_odds(pred_fp).astype(np.float32)
        core_set = set(CORE_DELTAS)
        out: list[tuple[str, str]] = []
        for dname in deltas:
            dvec = FORMULA_DELTAS[dname]
            pf = tuple(a - b for a, b in zip(pf0_t, dvec, strict=True))
            if any(v < 0 for v in pf):
                continue
            rows = self.f_rows.get(pf)
            if rows is None:
                continue
            kc = per_delta_cos if dname in core_set else sec_cos
            kb = per_delta_bern if dname in core_set else sec_bern
            for smi in self._top_rows(rows, pred_unit, lo_f32, kc, kb):
                out.append((smi, dname))
        return out


def _init_specsearch_worker(
    rg_index: RGroupIndex | None, vocabs_by_model: dict[int, object]
) -> None:
    global _RG_INDEX, _SF_VOCABS
    RDLogger.DisableLog("rdApp.*")
    _RG_INDEX = rg_index
    _SF_VOCABS = vocabs_by_model


def _warmup_ping(_: int) -> int:
    time.sleep(0.05)
    return os.getpid()


def create_specsearch_pool(
    specflux_predictor,
    workers: int = 4,
    rg_index: RGroupIndex | None = None,
    model_indices: list[int] | None = None,
) -> ProcessPoolExecutor | None:
    if model_indices is None:
        model_indices = list(range(len(specflux_predictor.vocabs)))
    vocabs_by_model = {m_idx: specflux_predictor.vocabs[m_idx] for m_idx in model_indices}
    if workers <= 1:
        _init_specsearch_worker(rg_index, vocabs_by_model)
        return None
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=_init_specsearch_worker,
        initargs=(rg_index, vocabs_by_model),
    )
    try:
        seen_pids: set[int] = set()
        for _ in range(8):
            seen_pids.update(pool.map(_warmup_ping, range(workers)))
            if len(seen_pids) >= workers:
                break
    except BaseException:
        pool.shutdown(wait=True)
        raise
    return pool


def _featurize_layout_one(task: tuple[str, list[tuple[int, int]], list[int]]):
    smi, cond_pairs, model_indices = task
    g = featurize_molecule(smi)
    if g is None:
        return smi, None, None, {}
    cl = cleave_lability_sorted(g)
    layouts_by_m: dict[int, dict[tuple[int, int], object]] = {}
    for m_idx in model_indices:
        vocab_c = _SF_VOCABS[m_idx]
        layouts_by_m[m_idx] = {
            (aid, act_id): build_sparse_layout(cl, aid, act_id, vocab_c)
            for aid, act_id in cond_pairs
        }
    g_slim = replace(g, mol=None)
    cl_slim = replace(cl, graph=g_slim)
    return smi, g_slim, cl_slim, layouts_by_m


def _expand_d1_one(task: dict) -> dict:
    t0 = time.perf_counter()
    mid: str = task["mid"]
    target_mf: str = task["target_mf"]
    pred_fp: np.ndarray = task["pred_fp"]
    same_seeds: list[tuple[str, str]] = task["same_seeds"]
    alt_same_seeds: list[str] = task.get("alt_same_seeds", [])
    delta_seeds: list[tuple[str, str]] = task["delta_seeds"]
    alt_delta_seeds: list[tuple[str, str, str]] = task.get("alt_delta_seeds", [])
    d1_budget: int = task["d1_budget"]
    bo_quota: int = task.get("bo_quota", 12)
    alt_quota: int = task.get("alt_quota", 6)
    graft_quota: int = task.get("graft_quota", 12)
    graft_donors: list[tuple[str, str]] = task.get("graft_donors", [])
    pf0: tuple[int, ...] | None = task.get("pf0")

    pnorm = float(np.linalg.norm(pred_fp)) + 1e-8
    lo = bernoulli_log_odds(pred_fp)
    excl_smis = task.get("excl_smis")
    if excl_smis is not None:
        seed_set = set(excl_smis)
    else:
        seed_set = {s for s, src in same_seeds if src not in ("digress", "safe", "msgpt")} | set(
            alt_same_seeds
        )
    base_bern_smis = task.get("base_bern_smis") or [s for s, _ in same_seeds[:6]]
    base_fp_bern = -1e9
    for bs in base_bern_smis[:6]:
        bm = Chem.MolFromSmiles(bs)
        if bm is not None:
            _, b_bern = score_mol_fp(bm, pred_fp, pnorm, lo)
            base_fp_bern = max(base_fp_bern, b_bern)

    cands: dict[str, dict] = {}
    bo_map: dict[str, float] = {}
    buckets: list[list[tuple[float, str]]] = []

    def score_and_record(
        esmi: str,
        pm,
        src: str,
        op: str,
        sub: str,
        parent_smi: str,
    ) -> float | None:
        if esmi in seed_set:
            return None
        entry = cands.get(esmi)
        if entry is not None:
            entry["parents"].add(parent_smi)
            return entry["fp_bern"]
        cos, bern = score_mol_fp(pm, pred_fp, pnorm, lo)
        cands[esmi] = {
            "smiles": esmi,
            "src": src,
            "op": op,
            "sub": sub,
            "parents": {parent_smi},
            "fp_cos": cos,
            "fp_bern": bern,
        }
        return bern

    for smi, src in same_seeds:
        prep = prepare_kekule(smi)
        if prep is None:
            continue
        work, arom_mol, _, mf, orbs, sz, br = prep
        if mf != target_mf:
            continue
        blame = r12_atom_blame(arom_mol, pred_fp)
        for es, sub, pm in op_bond_order_shifts(
            work, arom_mol, target_mf, orbs, sz, br, max_edits=24, return_mols=True
        ):
            val = score_and_record(es, pm, src, "bond_order", sub, smi)
            if val is not None:
                prev = bo_map.get(es)
                if prev is None or val > prev:
                    bo_map[es] = val
        p_map: dict[str, float] = {}
        for es, sub, pm in op_bridge_and_pendant(
            work,
            target_mf,
            orbs,
            sz,
            br,
            max_pendant=12,
            max_edits=48,
            atom_priority=blame,
            return_mols=True,
            arom_mol=arom_mol,
        ):
            val = score_and_record(es, pm, src, "bridge_pendant", sub, smi)
            if val is not None:
                p_map[es] = val
        if p_map:
            buckets.append(sorted(((v, k) for k, v in p_map.items()), key=lambda r: -r[0]))

    delta_maps: dict[str, dict[str, float]] = {}
    for smi, dname in delta_seeds:
        prep = prepare_kekule(smi)
        if prep is None:
            continue
        work, _, arom_bonds, _, orbs, sz, br = prep
        dmap = delta_maps.setdefault(dname, {})
        for es, sub, pm in op_formula_delta_complete(
            work, arom_bonds, dname, target_mf, orbs, sz, br, max_edits=24, return_mols=True
        ):
            val = score_and_record(es, pm, "db_delta", "formula_delta", sub, smi)
            if val is not None and (es not in dmap or val > dmap[es]):
                dmap[es] = val

    for dmap in delta_maps.values():
        if dmap:
            buckets.append(sorted(((v, k) for k, v in dmap.items()), key=lambda r: -r[0]))

    alt_map: dict[str, float] = {}
    for smi, dname, alt_mf in alt_delta_seeds:
        prep = prepare_kekule(smi)
        if prep is None:
            continue
        work, _, arom_bonds, _, orbs, sz, br = prep
        for es, sub, pm in op_formula_delta_complete(
            work, arom_bonds, dname, alt_mf, orbs, sz, br, max_edits=24, return_mols=True
        ):
            val = score_and_record(es, pm, "db_delta_pf1", "formula_delta_pf1", sub, smi)
            if val is not None and (es not in alt_map or val > alt_map[es]):
                alt_map[es] = val

    graft_map: dict[str, float] = {}
    if _RG_INDEX is not None and graft_donors and pf0 is not None and graft_quota > 0:
        for rec in expand_rgroup_graft_one(
            graft_donors,
            pf0,
            target_mf,
            pred_fp,
            _RG_INDEX,
            seed_set,
            top_rgs_per_cut=4,
            max_out=graft_quota + 6,
        ):
            es = rec["smiles"]
            if es in cands:
                cands[es]["parents"].add("rgroup_graft")
            else:
                cands[es] = {
                    "smiles": es,
                    "src": rec["src"],
                    "op": rec["op"],
                    "sub": rec["sub"],
                    "parents": {"rgroup_graft"},
                    "fp_cos": rec["fp_cos"],
                    "fp_bern": rec["fp_bern"],
                }
            val = cands[es]["fp_bern"]
            if es not in graft_map or val > graft_map[es]:
                graft_map[es] = val

    buckets.sort(key=lambda b: -b[0][0])

    selected: list[dict] = []
    sel_set: set[str] = set()

    def add_selected(esmi: str) -> None:
        sel_set.add(esmi)
        meta = cands[esmi]
        selected.append(
            {
                "smiles": esmi,
                "src": meta["src"],
                "op": meta["op"],
                "sub": meta["sub"],
                "n_seeds": len(meta["parents"]),
                "fp_cos": meta["fp_cos"],
                "fp_bern": meta["fp_bern"],
                "d_bern_max": float(meta["fp_bern"] - base_fp_bern) if base_fp_bern > -1e8 else -1e9,
                "depth": 1,
            }
        )

    if alt_map and len(selected) < d1_budget:
        alt_ranked = sorted(((v, k) for k, v in alt_map.items()), key=lambda r: -r[0])
        for v_bern, esmi in alt_ranked[:alt_quota]:
            if base_fp_bern > -1e8 and (v_bern - base_fp_bern) < -30.0:
                continue
            if esmi not in sel_set:
                add_selected(esmi)
                if len(selected) >= d1_budget:
                    break

    bo_ranked = sorted(bo_map.items(), key=lambda r: -r[1])
    for esmi, _ in bo_ranked[: min(bo_quota, max(0, d1_budget - len(selected)))]:
        if esmi not in sel_set:
            add_selected(esmi)

    graft_reserve = min(graft_quota, len(graft_map)) if graft_map else 0
    bucket_cap = max(len(selected), d1_budget - graft_reserve)
    max_rounds = max((len(b) for b in buckets), default=0)
    for rank_idx in range(min(max_rounds, 8)):
        for b_list in buckets:
            if rank_idx >= len(b_list):
                continue
            esmi = b_list[rank_idx][1]
            if esmi in sel_set:
                continue
            if len(selected) >= bucket_cap:
                break
            add_selected(esmi)
        if len(selected) >= bucket_cap:
            break

    if graft_map and len(selected) < d1_budget:
        for _, esmi in sorted(((v, k) for k, v in graft_map.items()), key=lambda r: -r[0])[
            :graft_quota
        ]:
            if esmi not in sel_set:
                add_selected(esmi)
                if len(selected) >= d1_budget:
                    break

    if len(selected) < d1_budget:
        rest = sorted(
            ((m["fp_bern"], s) for s, m in cands.items() if s not in sel_set),
            key=lambda r: -r[0],
        )
        for _, esmi in rest[: d1_budget - len(selected)]:
            add_selected(esmi)

    return {
        "mid": mid,
        "n_raw_d1": len(cands),
        "selected": selected,
        "cpu_ms": (time.perf_counter() - t0) * 1000.0,
    }


def score_molecules_specflux_batched(
    specflux_predictor,
    mol_cands: list[tuple[str, list[str], list[dict]]],
    workers: int = 4,
    base_graph_batch: int = 128,
    use_missing_token: bool = True,
    model_indices: list[int] | None = None,
    executor: ProcessPoolExecutor | None = None,
    parsed_cache: dict[str, tuple[object, object]] | None = None,
) -> tuple[dict[str, np.ndarray], set[str], float, float]:
    if model_indices is None:
        model_indices = [0]
    results = {mid: np.full(len(smis), -1e9, dtype=np.float64) for mid, smis, _ in mol_cands}
    if not mol_cands:
        return results, set(), 0.0, 0.0

    t_cpu0 = time.perf_counter()
    bundle_specs: list[dict] = []
    bundle_meta: list[tuple[str, tuple[int, int, int], float]] = []
    smi_pairs: dict[str, set[tuple[int, int]]] = {}

    for mid, smis, queries in mol_cands:
        if not smis or not queries:
            continue
        cond_groups: dict[tuple[int, int, int], list[dict]] = {}
        for q in queries:
            aid = ADDUCT_TO_ID.get(q["adduct"], -1)
            if aid < 0:
                continue
            act_id = ACTIVATION_TO_ID.get(q.get("activation", "CID"), 0)
            inst_id = classify_instrument(q.get("instrument", ""), bool(q.get("timstof", False)))
            cond_groups.setdefault((aid, act_id, inst_id), []).append(q)

        for cond_key, q_group in cond_groups.items():
            aid, act_id, inst_id = cond_key
            q_sorted = sorted(
                q_group,
                key=lambda x: (
                    0 if any(c >= 0 for c in _truncate_ce_steps(x.get("ce_steps"), -1.0)) else 1,
                    float(
                        np.mean(
                            [c for c in _truncate_ce_steps(x.get("ce_steps"), -1.0) if c >= 0]
                            or [0.0]
                        )
                    ),
                ),
            )
            for start in range(0, len(q_sorted), MAX_SPECTRA_PER_BUNDLE):
                q_chunk = q_sorted[start : start + MAX_SPECTRA_PER_BUNDLE]
                obs_mzs, obs_probs, prec_survs, tau_ms, ce_lists = [], [], [], [], []
                for q in q_chunk:
                    pm, pp, ps, tm = _filter_peaks_arr(
                        np.asarray(q["mzs"], dtype=np.float32),
                        np.asarray(q["intensities"], dtype=np.float32),
                        float(q["precursor_mz"]),
                    )
                    obs_mzs.append(pm)
                    obs_probs.append(pp)
                    prec_survs.append(ps)
                    tau_ms.append(tm)
                    ce_lists.append(_truncate_ce_steps(q.get("ce_steps"), -1.0))
                n_valid = sum(1 for pm in obs_mzs if len(pm) > 0)
                if n_valid == 0:
                    continue
                pmz_mean = float(np.mean([float(q["precursor_mz"]) for q in q_chunk]))
                bundle_specs.append(
                    {
                        "cands": smis,
                        "adduct_id": aid,
                        "activation_id": act_id,
                        "instrument_id": inst_id,
                        "obs_mzs": obs_mzs,
                        "obs_probs": obs_probs,
                        "ce_steps": ce_lists,
                        "prec_surv": prec_survs,
                        "tau_m": tau_ms,
                        "precursor_mz": pmz_mean,
                    }
                )
                bundle_meta.append((mid, cond_key, float(n_valid)))
                for s in smis:
                    smi_pairs.setdefault(s, set()).add((aid, act_id))

    if not bundle_specs:
        return results, set(), time.perf_counter() - t_cpu0, 0.0

    vocabs_by_model = {m_idx: specflux_predictor.vocabs[m_idx] for m_idx in model_indices}
    parsed_by_smi: dict[str, tuple[object, object]] = {}
    layouts_by_model: dict[int, dict[tuple[str, int, int], object]] = {m: {} for m in model_indices}
    enc_smis: list[str] = []
    enc_graphs: list[object] = []

    l_tasks: list[tuple[str, list[tuple[int, int]], list[int]]] = []
    for smi, pairs in smi_pairs.items():
        sorted_pairs = sorted(pairs)
        if parsed_cache is not None and smi in parsed_cache:
            g_slim, cl_slim = parsed_cache[smi]
            parsed_by_smi[smi] = (g_slim, cl_slim)
            enc_smis.append(smi)
            enc_graphs.append(g_slim)
            for m_idx in model_indices:
                vocab_c = vocabs_by_model[m_idx]
                for aid, act_id in sorted_pairs:
                    layouts_by_model[m_idx][(smi, aid, act_id)] = build_sparse_layout(
                        cl_slim, aid, act_id, vocab_c
                    )
        else:
            l_tasks.append((smi, sorted_pairs, list(model_indices)))

    if l_tasks:
        if executor is not None and len(l_tasks) > 32:
            l_out = list(executor.map(_featurize_layout_one, l_tasks, chunksize=32))
        elif workers > 1 and len(l_tasks) > 32:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=get_context("spawn"),
                initializer=_init_specsearch_worker,
                initargs=(None, vocabs_by_model),
            ) as ex:
                l_out = list(ex.map(_featurize_layout_one, l_tasks, chunksize=32))
        else:
            global _SF_VOCABS
            _SF_VOCABS = vocabs_by_model
            l_out = [_featurize_layout_one(t) for t in l_tasks]

        for smi, g_slim, cl_slim, lay_by_m in l_out:
            if g_slim is None or cl_slim is None:
                continue
            parsed_by_smi[smi] = (g_slim, cl_slim)
            if parsed_cache is not None:
                parsed_cache[smi] = (g_slim, cl_slim)
            enc_smis.append(smi)
            enc_graphs.append(g_slim)
            for m_idx, lay_map in lay_by_m.items():
                for (aid, act_id), ly in lay_map.items():
                    layouts_by_model[m_idx][(smi, aid, act_id)] = ly

    sf_cpu_s = time.perf_counter() - t_cpu0
    if not enc_graphs:
        return results, set(), sf_cpu_s, 0.0

    t_gpu0 = time.perf_counter()
    prev_rbe = _sf_inf.resolve_batch_energies
    if use_missing_token:
        _sf_inf.resolve_batch_energies = (
            lambda ce_v, ce_m, act, has_missing_ce=None: _orig_resolve_batch_energies(
                ce_v, ce_m, act, has_missing_ce=has_missing_ce, use_missing_token=True
            )
        )

    scored_mids: set[str] = set()
    try:
        smi_to_enc_idx = {smi: i for i, smi in enumerate(enc_smis)}
        per_mol_acc: dict[str, np.ndarray] = {
            mid: np.zeros(len(smis), dtype=np.float64) for mid, smis, _ in mol_cands
        }
        per_mol_valid: dict[str, np.ndarray] = {
            mid: np.ones(len(smis), dtype=bool) for mid, smis, _ in mol_cands
        }
        per_mol_nonfinite: dict[str, np.ndarray] = {
            mid: np.zeros(len(smis), dtype=bool) for mid, smis, _ in mol_cands
        }
        per_mol_conds: dict[str, set[tuple[int, int, int]]] = {}

        encoded_all = specflux_predictor.encode_unique_molecules(
            enc_graphs, batch_size=128, model_indices=model_indices
        )

        for m_idx in model_indices:
            scored_lists = specflux_predictor.score_bundles_batched(
                bundle_specs,
                parsed_by_smi,
                layouts_by_model[m_idx],
                encoded_all[m_idx],
                smi_to_enc_idx,
                model_idx=m_idx,
                base_graph_batch=base_graph_batch,
            )

            cond_sum: dict[tuple[str, tuple[int, int, int]], np.ndarray] = {}
            cond_w: dict[tuple[str, tuple[int, int, int]], float] = {}
            for (mid, ckey, w_val), arr in zip(bundle_meta, scored_lists, strict=True):
                k = (mid, ckey)
                nf_mask = ~np.isfinite(arr)
                per_mol_nonfinite[mid] |= nf_mask
                valid_mask = (~nf_mask) & (arr > -1e8)
                per_mol_valid[mid] &= valid_mask
                safe_arr = np.where(valid_mask, arr, 0.0)
                if k not in cond_sum:
                    cond_sum[k] = np.zeros_like(safe_arr)
                    cond_w[k] = 0.0
                cond_sum[k] += safe_arr * w_val
                cond_w[k] += w_val
                per_mol_conds.setdefault(mid, set()).add(ckey)

            for (mid, ckey), acc in cond_sum.items():
                w_tot = cond_w[(mid, ckey)]
                if w_tot > 0:
                    per_mol_acc[mid] += (acc / w_tot) / float(len(model_indices))

        for mid, cset in per_mol_conds.items():
            if len(cset) > 0:
                avg = per_mol_acc[mid] / float(len(cset))
                out_arr = np.where(per_mol_valid[mid], avg, -1e9)
                out_arr = np.where(per_mol_nonfinite[mid], np.nan, out_arr)
                results[mid] = out_arr
                scored_mids.add(mid)
    finally:
        _sf_inf.resolve_batch_energies = prev_rbe

    sf_gpu_s = time.perf_counter() - t_gpu0
    return results, scored_mids, sf_cpu_s, sf_gpu_s


def run_specsearch_batch(
    mol_specs: list[dict],
    specflux_predictor,
    workers: int = 4,
    d1_budget: int = 56,
    bo_quota: int = 12,
    alt_quota: int = 6,
    graft_quota: int = 12,
    top_k_out: int = 6,
    sf_batch_size: int = 128,
    use_missing_token: bool = True,
    rg_index: RGroupIndex | None = None,
    executor: ProcessPoolExecutor | None = None,
    parsed_cache: dict[str, tuple[object, object]] | None = None,
) -> tuple[dict[str, list[dict]], dict]:
    t0 = time.perf_counter()

    d1_tasks = [
        {
            "mid": ms["mid"],
            "target_mf": ms["target_mf"],
            "pf0": ms.get("pf0"),
            "pred_fp": ms["pred_fp"],
            "same_seeds": ms["same_seeds"],
            "excl_smis": ms.get("excl_smis"),
            "base_bern_smis": ms.get("base_bern_smis"),
            "alt_same_seeds": ms.get("alt_same_seeds", []),
            "delta_seeds": ms["delta_seeds"],
            "alt_delta_seeds": ms.get("alt_delta_seeds", []),
            "graft_donors": ms.get("graft_donors", []),
            "d1_budget": d1_budget if ms.get("graft_donors") else max(1, d1_budget - graft_quota),
            "bo_quota": bo_quota,
            "alt_quota": alt_quota,
            "graft_quota": graft_quota if ms.get("graft_donors") else 0,
        }
        for ms in mol_specs
    ]

    own_pool = None
    pool_init_s = 0.0
    if executor is None and workers > 1:
        t_pool = time.perf_counter()
        own_pool = create_specsearch_pool(
            specflux_predictor, workers=workers, rg_index=rg_index
        )
        pool_init_s = time.perf_counter() - t_pool
        active_ex = own_pool
    else:
        active_ex = executor

    try:
        t_d1_cpu = time.perf_counter()
        if active_ex is None:
            _init_specsearch_worker(
                rg_index,
                {m: specflux_predictor.vocabs[m] for m in range(len(specflux_predictor.vocabs))},
            )
            d1_res = [_expand_d1_one(t) for t in d1_tasks]
        else:
            d1_res = list(active_ex.map(_expand_d1_one, d1_tasks, chunksize=4))
        d1_cpu_s = time.perf_counter() - t_d1_cpu

        d1_mol_cands: list[tuple[str, list[str], list[dict]]] = []
        d1_meta_map: dict[str, tuple[int, int, list[dict]]] = {}
        all_d1_smis: set[str] = set()
        for ms, r1 in zip(mol_specs, d1_res, strict=True):
            mid = ms["mid"]
            seed_smis = [s for s, _ in ms["same_seeds"][:6]]
            alt_seed_smis = [s for s in ms.get("alt_same_seeds", [])[:8] if s not in set(seed_smis)]
            cand_items = r1["selected"]
            cand_smis = [x["smiles"] for x in cand_items]
            score_list = seed_smis + alt_seed_smis + cand_smis
            all_d1_smis.update(score_list)
            d1_mol_cands.append((mid, score_list, ms["queries"]))
            d1_meta_map[mid] = (len(seed_smis), len(alt_seed_smis), cand_items)

        d1_raw_map, scored_mids, sf_cpu_s, sf_gpu_s = score_molecules_specflux_batched(
            specflux_predictor,
            d1_mol_cands,
            workers=workers,
            base_graph_batch=sf_batch_size,
            use_missing_token=use_missing_token,
            model_indices=[0],
            executor=active_ex,
            parsed_cache=parsed_cache,
        )
    finally:
        if own_pool is not None:
            own_pool.shutdown(wait=True)

    final_by_mid: dict[str, list[dict]] = {}
    for ms in mol_specs:
        mid = ms["mid"]
        n_s, n_alt, cand_items = d1_meta_map[mid]
        if mid not in scored_mids or not cand_items:
            final_by_mid[mid] = []
            continue
        raw = d1_raw_map[mid]
        pf0_seeds = raw[:n_s]
        pf0_valid = pf0_seeds[np.isfinite(pf0_seeds) & (pf0_seeds > -1e8)]
        if len(pf0_valid) == 0:
            final_by_mid[mid] = []
            continue
        best_pf0 = float(np.max(pf0_valid))
        all_seeds = raw[: n_s + n_alt]
        all_valid = all_seeds[np.isfinite(all_seeds) & (all_seeds > -1e8)]
        best_all = float(np.max(all_valid)) if len(all_valid) > 0 else best_pf0
        c_raw = raw[n_s + n_alt :]
        scored_items = []
        for idx, item in enumerate(cand_items):
            val = float(c_raw[idx])
            if not math.isfinite(val) or val <= -1e8:
                continue
            ref_base = best_all if item["src"] == "db_delta_pf1" else best_pf0
            rec = dict(item)
            rec["sf_raw"] = val
            rec["sf_delta"] = float(val - ref_base)
            scored_items.append(rec)
        scored_items.sort(
            key=lambda r: (
                0 if float(r.get("d_bern_max", 0.0)) >= -14.0 else 1,
                -(
                    r["sf_raw"]
                    + 0.005 * max(-14.0, min(15.0, float(r.get("d_bern_max", 0.0))))
                    + 0.03 * min(int(r.get("n_seeds", 1)) - 1, 3)
                ),
                -r["sf_raw"],
                -r["n_seeds"],
            )
        )
        classic_top = [r for r in scored_items if r["op"] != "rgroup_graft"][:top_k_out]
        graft_top = [r for r in scored_items if r["op"] == "rgroup_graft"][: min(3, top_k_out)]
        merged = classic_top + graft_top
        merged.sort(key=lambda r: (-r["sf_raw"], -r["n_seeds"]))
        final_by_mid[mid] = merged

    stats = {
        "n_mols": len(mol_specs),
        "d1_unique_scored": len(all_d1_smis),
        "pool_init_s": round(pool_init_s, 2),
        "d1_cpu_s": round(d1_cpu_s, 2),
        "sf_cpu_s": round(sf_cpu_s, 2),
        "sf_gpu_s": round(sf_gpu_s, 2),
        "d1_sf_s": round(sf_cpu_s + sf_gpu_s, 2),
        "total_s": round(time.perf_counter() - t0, 2),
        "sec_per_mol": round((time.perf_counter() - t0) / max(len(mol_specs), 1), 3),
    }
    return final_by_mid, stats


def rescore_finalists_multifold(
    mol_specs: list[dict],
    final_by_mid: dict[str, list[dict]],
    specflux_predictor,
    model_indices: list[int],
    min_sf1_delta: float = 0.08,
    workers: int = 4,
    sf_batch_size: int = 128,
    use_missing_token: bool = True,
    min_sf1_raw: float = -1e9,
    min_d_bern: float = -1e9,
    graft_sf1_min: float = -1e9,
    centroid_min_seeds: int = 0,
    centroid_min_sf1_delta: float = -0.08,
    centroid_min_sf1_raw: float = 0.75,
    executor: ProcessPoolExecutor | None = None,
    parsed_cache: dict[str, tuple[object, object]] | None = None,
) -> tuple[int, float, float]:
    mol_cands: list[tuple[str, list[str], list[dict]]] = []
    meta_map: dict[str, tuple[int, int, list[dict]]] = {}
    for ms in mol_specs:
        mid = ms["mid"]
        cands = final_by_mid.get(mid, [])
        if not cands:
            continue
        qual: list[dict] = []
        for c in cands:
            sf_d = float(c["sf_delta"])
            sf_r = float(c["sf_raw"])
            d_b = float(c.get("d_bern_max", 0.0))
            n_s = int(c.get("n_seeds", 1))
            ok_a = (
                sf_d
                >= (
                    max(min_sf1_delta, graft_sf1_min)
                    if c["op"] == "rgroup_graft"
                    else min_sf1_delta
                )
                and sf_r >= min_sf1_raw
            )
            ok_b = (
                centroid_min_seeds > 0
                and c["op"] != "rgroup_graft"
                and n_s >= centroid_min_seeds
                and sf_d >= centroid_min_sf1_delta
                and sf_r >= centroid_min_sf1_raw
            )
            if (ok_a or ok_b) and d_b >= min_d_bern:
                qual.append(c)
            else:
                c["sf1_delta"] = c["sf_delta"]
                c["sf_raw"] = -1e9
                c["sf_delta"] = -1e9
        if not qual:
            continue
        seed_smis = [s for s, _ in ms["same_seeds"][:6]]
        alt_seed_smis = [s for s in ms.get("alt_same_seeds", [])[:8] if s not in set(seed_smis)]
        cand_smis = [c["smiles"] for c in qual]
        mol_cands.append((mid, seed_smis + alt_seed_smis + cand_smis, ms["queries"]))
        meta_map[mid] = (len(seed_smis), len(alt_seed_smis), qual)

    if not mol_cands:
        return 0, 0.0, 0.0

    raw_map, scored_mids, sf_cpu_s, sf_gpu_s = score_molecules_specflux_batched(
        specflux_predictor,
        mol_cands,
        workers=workers,
        base_graph_batch=sf_batch_size,
        use_missing_token=use_missing_token,
        model_indices=model_indices,
        executor=executor,
        parsed_cache=parsed_cache,
    )
    for mid, (n_s, n_alt, cands) in meta_map.items():
        if mid not in scored_mids:
            for rec in cands:
                rec["sf1_delta"] = rec["sf_delta"]
                rec["sf_raw"] = -1e9
                rec["sf_delta"] = -1e9
            continue
        raw = raw_map[mid]
        pf0_slice = raw[:n_s]
        pf0_nf = bool(np.any(~np.isfinite(pf0_slice)))
        pf0_valid = pf0_slice[np.isfinite(pf0_slice) & (pf0_slice > -1e8)]
        if len(pf0_valid) == 0:
            fill = float("nan") if pf0_nf else -1e9
            for rec in cands:
                rec["sf1_delta"] = rec["sf_delta"]
                rec["sf_raw"] = fill
                rec["sf_delta"] = fill
            continue
        best_pf0 = float(np.max(pf0_valid))
        all_slice = raw[: n_s + n_alt]
        all_valid = all_slice[np.isfinite(all_slice) & (all_slice > -1e8)]
        best_all = float(np.max(all_valid)) if len(all_valid) > 0 else best_pf0
        c_raw = raw[n_s + n_alt :]
        for idx, rec in enumerate(cands):
            rec["sf1_delta"] = rec["sf_delta"]
            val = float(c_raw[idx])
            if not math.isfinite(val):
                rec["sf_raw"] = float("nan")
                rec["sf_delta"] = float("nan")
                continue
            if val <= -1e8:
                rec["sf_raw"] = -1e9
                rec["sf_delta"] = -1e9
                continue
            ref_base = best_all if rec["src"] == "db_delta_pf1" else best_pf0
            rec["sf_raw"] = val
            rec["sf_delta"] = float(val - ref_base)
    return len(mol_cands), round(sf_cpu_s, 2), round(sf_gpu_s, 2)
