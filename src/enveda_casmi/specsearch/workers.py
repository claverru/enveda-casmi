import os
import time
from dataclasses import replace

import numpy as np
from rdkit import Chem, RDLogger

if os.environ.get("ENVEDA_SPECFLUX_PKG"):
    import enveda_casmi as _ec_pkg

    _sf_pkg = os.environ["ENVEDA_SPECFLUX_PKG"]
    if _sf_pkg not in _ec_pkg.__path__:
        _ec_pkg.__path__.append(_sf_pkg)

from enveda_casmi.specflux.chemistry import (
    build_sparse_layout,
    cleave_lability_sorted,
    featurize_molecule,
)
from enveda_casmi.specsearch.graft import (
    RGroupIndex,
    expand_rgroup_graft_one,
)
from enveda_casmi.specsearch.grammar import (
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

_SF_VOCABS: dict[int, object] = {}
_RG_INDEX: RGroupIndex | None = None


def _warmup_ping(_: int) -> int:
    time.sleep(0.05)
    return os.getpid()


def _init_specsearch_worker(
    rg_index: RGroupIndex | None, vocabs_by_model: dict[int, object]
) -> None:
    global _RG_INDEX, _SF_VOCABS
    RDLogger.DisableLog("rdApp.*")
    _RG_INDEX = rg_index
    _SF_VOCABS = vocabs_by_model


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


def _build_layouts_one(task: tuple[str, object, list[tuple[int, int]], list[int]]):
    smi, cl_slim, cond_pairs, model_indices = task
    layouts_by_m: dict[int, dict[tuple[int, int], object]] = {}
    for m_idx in model_indices:
        vocab_c = _SF_VOCABS[m_idx]
        layouts_by_m[m_idx] = {
            (aid, act_id): build_sparse_layout(cl_slim, aid, act_id, vocab_c)
            for aid, act_id in cond_pairs
        }
    return smi, layouts_by_m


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
    pred_fp_list = pred_fp.astype(np.float64).tolist()
    lo_list = lo.tolist()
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
            _, b_bern = score_mol_fp(bm, pred_fp_list, pnorm, lo_list)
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
        s98_rank: int | None = None,
    ) -> float | None:
        if esmi in seed_set:
            return None
        entry = cands.get(esmi)
        if entry is not None:
            entry["parents"].add(parent_smi)
            if s98_rank is not None:
                entry["s98_ranks"].add(s98_rank)
            return entry["fp_bern"]
        cos, bern = score_mol_fp(pm, pred_fp_list, pnorm, lo_list)
        ranks_s = {s98_rank} if s98_rank is not None else set()
        cands[esmi] = {
            "smiles": esmi,
            "src": src,
            "op": op,
            "sub": sub,
            "parents": {parent_smi},
            "s98_ranks": ranks_s,
            "fp_cos": cos,
            "fp_bern": bern,
        }
        return bern

    s98_rank_counter = 0
    for seed_idx, (smi, src) in enumerate(same_seeds):
        s98_rk: int | None = None
        if src == "s98_list":
            s98_rank_counter += 1
            s98_rk = s98_rank_counter
        prep = prepare_kekule(smi)
        if prep is None:
            continue
        work, arom_mol, _, mf, orbs, sz, br = prep
        if mf != target_mf:
            continue
        blame = r12_atom_blame(arom_mol, pred_fp)
        if seed_idx < 6:
            for es, sub, pm in op_bond_order_shifts(
                work, arom_mol, target_mf, orbs, sz, br, max_edits=24, return_mols=True
            ):
                val = score_and_record(es, pm, src, "bond_order", sub, smi, s98_rank=s98_rk)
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
            max_edits=64,
            atom_priority=blame,
            return_mols=True,
            arom_mol=arom_mol,
        ):
            val = score_and_record(es, pm, src, "bridge_pendant", sub, smi, s98_rank=s98_rk)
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
                    "s98_ranks": set(),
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
        srks = meta["s98_ranks"]
        w_inv = float(sum(1.0 / float(r) for r in srks)) if srks else 0.0
        selected.append(
            {
                "smiles": esmi,
                "src": meta["src"],
                "op": meta["op"],
                "sub": meta["sub"],
                "n_seeds": len(meta["parents"]),
                "n_s98": len(srks),
                "w_inv": round(w_inv, 4),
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
