import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import enveda_casmi

SPECFLUX_PKG = Path("../enveda-CASMI-specflux/src/enveda_casmi")
if SPECFLUX_PKG.exists():
    if str(SPECFLUX_PKG) not in enveda_casmi.__path__:
        enveda_casmi.__path__.append(str(SPECFLUX_PKG))
    os.environ.setdefault("ENVEDA_SPECFLUX_PKG", str(SPECFLUX_PKG))

from enveda_casmi.specflux.inference import SpecFluxPredictor

from enveda_casmi.cli import CLISettings
from enveda_casmi.ranking.cleavage import cleavage_of
from enveda_casmi.ranking.dataset import heavy_signature
from enveda_casmi.specsearch.graft import RGroupIndex
from enveda_casmi.specsearch.grammar import metric_and_ik14
from enveda_casmi.specsearch.search import (
    CORE_DELTAS,
    FastRefIndex,
    create_specsearch_pool,
    rescore_finalists_multifold,
    run_specsearch_batch,
)
from scripts.adhoc.bench_specsearch_stage1 import (
    _formula_str_from_vec,
    _load_crv2_spectra,
    _load_specflux_queries,
    _safe_formula_counts,
    _score_groups_crv2,
)

RDLogger.DisableLog("rdApp.*")
_MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def _fp_cos(mol: Chem.Mol, p_vec: np.ndarray, pnorm: float) -> float:
    on = list(_MG.GetFingerprint(mol).GetOnBits())
    if not on:
        return 0.0
    return float(p_vec[on].sum() / (pnorm * np.sqrt(len(on))))


def _select_decoder_seeds(
    draws: list[tuple[str, int, int]],
    target_mf: str,
    p_vec: np.ndarray,
    pnorm: float,
    seen_s: set[str],
    use_fp_mix: bool,
    k_total: int = 4,
) -> list[str]:
    valid: list[tuple[str, int, int, float]] = []
    seen_local: set[str] = set()
    for smi, cnt, n_folds in draws:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        cs = Chem.MolToSmiles(mol, isomericSmiles=False)
        if cs in seen_local or rdMolDescriptors.CalcMolFormula(mol) != target_mf:
            continue
        seen_local.add(cs)
        cos = _fp_cos(mol, p_vec, pnorm) if use_fp_mix else 0.0
        valid.append((cs, cnt, n_folds, cos))
    if not valid:
        return []
    out: list[str] = []
    by_cnt = sorted(valid, key=lambda r: (-r[1], -r[2], -r[3]))
    if not use_fp_mix:
        for cs, _, _, _ in by_cnt:
            if cs not in seen_s:
                out.append(cs)
                seen_s.add(cs)
                if len(out) >= k_total:
                    break
        return out
    n_cnt = k_total // 2
    for cs, _, _, _ in by_cnt:
        if cs not in seen_s:
            out.append(cs)
            seen_s.add(cs)
            if len(out) >= n_cnt:
                break
    by_fp = sorted(valid, key=lambda r: (-r[3], -r[1], -r[2]))
    for cs, _, _, _ in by_fp:
        if cs not in seen_s:
            out.append(cs)
            seen_s.add(cs)
            if len(out) >= k_total:
                break
    return out


def _select_decoder_graft_donors(
    draws: list[tuple[str, int, int]],
    p_vec: np.ndarray,
    pnorm: float,
    k_donors: int = 4,
    src_tag: str = "rg_dec",
) -> list[tuple[str, str]]:
    scored: list[tuple[float, int, str]] = []
    seen: set[str] = set()
    for smi, cnt, n_folds in draws:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        cs = Chem.MolToSmiles(mol, isomericSmiles=False)
        if cs in seen:
            continue
        seen.add(cs)
        cos = _fp_cos(mol, p_vec, pnorm)
        scored.append((cos + 0.02 * min(cnt, 10) + 0.02 * n_folds, cnt, cs))
    scored.sort(key=lambda r: (-r[0], -r[1]))
    return [(cs, src_tag) for _, _, cs in scored[:k_donors]]


def _build_bench57_groups(
    mols: list[dict],
    sub_lists: dict[str, list[str]],
    ss_by_mid: dict[str, list[dict]],
    e180_only: set[str],
    ref_idx: FastRefIndex,
    fp_by_src: dict[str, np.ndarray],
    dec_smis_by_src: dict[str, list[str]],
    min_sf_delta_for_crv2: float,
    graft_sf_min: float,
    use_fallback: bool,
    max_ss_per_group: int = 8,
    min_sf_raw: float = 0.50,
    min_d_bern: float = -12.0,
    centroid_min_seeds: int = 4,
    centroid_min_s98: int = 2,
    centroid_min_w_inv: float = 0.90,
    centroid_sf_raw_min: float = 0.90,
) -> tuple[list[dict], dict[str, int]]:
    groups: list[dict] = []
    stats = {"s98_groups": 0, "fallback_groups": 0, "dropped_no_rivals": 0}
    for m in mols:
        mid = m["mid"]
        src = m["src"]
        raw_cands = ss_by_mid.get(mid, [])
        passing = []
        for c in raw_cands:
            sf_d = float(c.get("sf_delta", -999.0))
            sf_r = float(c.get("sf_raw", -999.0))
            d_b = float(c.get("d_bern_max", 0.0))
            n_s = int(c.get("n_seeds", 0))
            n_s98 = int(c.get("n_s98", 0))
            w_inv = float(c.get("w_inv", 0.0))
            ok_a = (
                sf_d
                >= (
                    max(min_sf_delta_for_crv2, graft_sf_min)
                    if c.get("op") == "rgroup_graft"
                    else min_sf_delta_for_crv2
                )
                and sf_r >= min_sf_raw
            )
            ok_b = (
                centroid_min_seeds > 0
                and c.get("op") != "rgroup_graft"
                and n_s >= centroid_min_seeds
                and n_s98 >= centroid_min_s98
                and w_inv >= centroid_min_w_inv
                and sf_d >= -0.05
                and sf_r >= centroid_sf_raw_min
            )
            if (ok_a or ok_b) and d_b >= min_d_bern:
                passing.append(c)
        if not passing:
            continue
        passing.sort(
            key=lambda c: (
                1 if c.get("op") == "rgroup_graft" else 0,
                -float(c.get("sf_delta", -999.0)),
            )
        )
        smis = sub_lists.get(src, [])
        existing_keys: set[str] = set()
        existing_raw: set[str] = set()
        db_by_f_sig: dict[tuple[str, tuple], list[tuple[int, str, object]]] = {}
        for pos, smi in enumerate(smis):
            mk, rk = metric_and_ik14(smi)
            if mk:
                existing_keys.add(mk)
            if rk:
                existing_raw.add(rk)
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            cl = cleavage_of(smi)
            if cl is None:
                continue
            mf_str = rdMolDescriptors.CalcMolFormula(mol)
            sig = heavy_signature(cl.graph)
            db_by_f_sig.setdefault((mf_str, sig), []).append((pos, smi, cl))

        fb_by_f_sig: dict[tuple[str, tuple], list[tuple[int, str, object]]] = {}
        fb_built_mfs: set[str] = set()

        novel_by_f_sig: dict[tuple[str, tuple], list[tuple[dict, object]]] = {}
        seen_novel: set[str] = set()
        for cand in passing:
            csmi = cand["smiles"]
            mk, rk = metric_and_ik14(csmi)
            if not rk:
                continue
            if (mk and mk in existing_keys) or rk in existing_raw or rk in seen_novel:
                continue
            if (mk and mk in e180_only) or rk in e180_only:
                continue
            mol = Chem.MolFromSmiles(csmi)
            if mol is None:
                continue
            cl = cleavage_of(csmi)
            if cl is None:
                continue
            mf_str = rdMolDescriptors.CalcMolFormula(mol)
            sig = heavy_signature(cl.graph)
            has_s98 = len(db_by_f_sig.get((mf_str, sig), ())) >= 1
            if not has_s98:
                if not use_fallback:
                    stats["dropped_no_rivals"] += 1
                    continue
                if mf_str not in fb_built_mfs:
                    fb_built_mfs.add(mf_str)
                    pf_t = _safe_formula_counts(mol)
                    fb_seen = set(existing_raw) | seen_novel
                    fb_pool: list[str] = []
                    if pf_t is not None:
                        fb_pool.extend(ref_idx.top_same(fp_by_src[src], pf_t, 12))
                    fb_pool.extend(dec_smis_by_src.get(src, []))
                    pos_fb = 0
                    for fs in fb_pool:
                        _, frk = metric_and_ik14(fs)
                        if not frk or frk in fb_seen or frk == rk:
                            continue
                        fm = Chem.MolFromSmiles(fs)
                        if fm is None or rdMolDescriptors.CalcMolFormula(fm) != mf_str:
                            continue
                        fcl = cleavage_of(fs)
                        if fcl is None:
                            continue
                        fb_seen.add(frk)
                        fsig = heavy_signature(fcl.graph)
                        fb_by_f_sig.setdefault((mf_str, fsig), []).append((pos_fb, fs, fcl))
                        pos_fb += 1
                if len(fb_by_f_sig.get((mf_str, sig), ())) < 1:
                    stats["dropped_no_rivals"] += 1
                    continue
            seen_novel.add(rk)
            lst = novel_by_f_sig.setdefault((mf_str, sig), [])
            if len(lst) < max_ss_per_group:
                rec = dict(cand)
                rec["key"] = mk or rk
                rec["raw_ik14"] = rk
                rec["rival_src"] = "s98" if has_s98 else "fallback"
                lst.append((rec, cl))

        gid = 0
        for (mf_str, sig), ss_pairs in novel_by_f_sig.items():
            rivals = db_by_f_sig.get((mf_str, sig), [])
            is_fb = False
            if not rivals:
                rivals = fb_by_f_sig.get((mf_str, sig), [])
                is_fb = True
            if not rivals:
                continue
            rivals = rivals[:24]
            for cand_rec, cand_cl in ss_pairs:
                if is_fb:
                    stats["fallback_groups"] += 1
                else:
                    stats["s98_groups"] += 1
                groups.append(
                    {
                        "mid": mid,
                        "source_id": src,
                        "group_id": gid,
                        "mf": mf_str,
                        "n_db": len(rivals),
                        "rival_src": "fallback" if is_fb else "s98",
                        "smiles": [x[1] for x in rivals] + [cand_rec["smiles"]],
                        "cleavages": [x[2] for x in rivals] + [cand_cl],
                        "ss_meta": [cand_rec],
                    }
                )
                gid += 1
    return groups, stats


def _pick_best(
    rows: list[dict],
    sf_min: float,
    tau: float,
    graft_sf_min: float,
    sf_raw_min: float = 0.50,
    d_bern_min: float = -12.0,
    min_ndb: int = 2,
    centroid_min_seeds: int = 4,
    centroid_min_s98: int = 2,
    centroid_min_w_inv: float = 0.90,
    centroid_sf_min: float = -0.05,
    centroid_sf_raw_min: float = 0.90,
    centroid_tau: float = -1.00,
) -> dict | None:
    t1 = [
        c
        for c in rows
        if c["op"] != "rgroup_graft"
        and c["rel_margin"] >= tau
        and c["sf_delta"] >= sf_min
        and c["sf_raw"] >= sf_raw_min
        and float(c.get("d_bern_max", 0.0)) >= d_bern_min
        and int(c.get("n_db", 0)) >= min_ndb
    ]
    t1_b = (
        [
            c
            for c in rows
            if c["op"] != "rgroup_graft"
            and int(c.get("n_seeds", 1)) >= centroid_min_seeds
            and int(c.get("n_s98", 0)) >= centroid_min_s98
            and float(c.get("w_inv", 0.0)) >= centroid_min_w_inv
            and c["rel_margin"] >= centroid_tau
            and c["sf_delta"] >= centroid_sf_min
            and c["sf_raw"] >= centroid_sf_raw_min
            and float(c.get("d_bern_max", 0.0)) >= d_bern_min
            and int(c.get("n_db", 0)) >= min_ndb
        ]
        if centroid_min_seeds > 0
        else []
    )
    t2 = [
        c
        for c in rows
        if c["op"] == "rgroup_graft"
        and c["rel_margin"] >= tau
        and c["sf_delta"] >= max(sf_min, graft_sf_min)
        and c["sf_raw"] >= sf_raw_min
        and float(c.get("d_bern_max", 0.0)) >= d_bern_min
        and int(c.get("n_db", 0)) >= min_ndb
    ]
    pool = t1 if t1 else (t1_b if t1_b else t2)
    if not pool:
        return None
    pool.sort(
        key=lambda r: (
            -(r["rel_margin"] + 6.0 * r["sf_delta"] + 0.1 * float(r.get("d_bern_max", 0.0))),
            -r["sf_raw"],
            -r["n_seeds"],
            str(r["smiles"]),
        )
    )
    return pool[0]


def _score_condition(
    cond: str,
    mols: list[dict],
    truth_ranks: dict[str, int | None],
    e305_audit: dict[str, dict],
    e288_audit: dict[str, dict],
    ss_picks: dict[str, dict | None],
) -> dict:
    def _eval_strategy(mode: str) -> dict:
        rows = []
        for m in mols:
            mid = m["mid"]
            src = m["src"]
            gt = m["gt"]
            truth = truth_ranks[src]
            a305 = e305_audit[src]
            a288 = e288_audit[src]
            e305_k = a305["best_key"] if int(a305["would_insert"]) > 0 else ""
            e288_k = a288["best_key"] if int(a288["would_insert"]) > 0 else ""
            e288_rel = float(a288["best_rel_margin"]) if a288.get("best_rel_margin") else -99.0
            e288_src = a288["best_src"] if int(a288["would_insert"]) > 0 else ""
            ss = ss_picks.get(mid)
            ss_k = ss["raw_ik14"] if ss is not None else ""
            ss_mk = ss["key"] if ss is not None else ""
            ss_rel = float(ss["rel_margin"]) if ss is not None else -99.0

            ins_keys: list[tuple[str, str, str]] = []
            if mode == "e305":
                if e305_k:
                    ins_keys.append((e305_k, e305_k, "safe"))
            elif mode == "e288":
                if e288_k:
                    ins_keys.append((e288_k, e288_k, e288_src))
            elif mode == "specsearch":
                if ss is not None:
                    ins_keys.append((ss_k, ss_mk, "specsearch"))
            elif mode == "e288_plus_ss_k1_e288first":
                if e288_k:
                    ins_keys.append((e288_k, e288_k, e288_src))
                elif ss is not None:
                    ins_keys.append((ss_k, ss_mk, "specsearch"))
            elif mode == "e288_plus_ss_k1_crwin":
                if e288_k and ss is not None:
                    if ss_rel > e288_rel and ss_k != e288_k:
                        ins_keys.append((ss_k, ss_mk, "specsearch"))
                    else:
                        ins_keys.append((e288_k, e288_k, e288_src))
                elif e288_k:
                    ins_keys.append((e288_k, e288_k, e288_src))
                elif ss is not None:
                    ins_keys.append((ss_k, ss_mk, "specsearch"))
            elif mode == "e288_plus_ss_k2":
                if e288_k:
                    ins_keys.append((e288_k, e288_k, e288_src))
                if ss is not None and ss_k != e288_k and ss_mk != e288_k:
                    ins_keys.append((ss_k, ss_mk, "specsearch"))

            n_ins = len(ins_keys)
            hit1 = bool(ins_keys[:1]) and (gt in ins_keys[0][:2])
            hit2 = any(gt in pair[:2] for pair in ins_keys[:2])
            rows.append(
                {
                    "mid": mid,
                    "tag": m["tag"],
                    "n_ins": n_ins,
                    "hit1": hit1,
                    "hit2": hit2,
                    "src1": ins_keys[0][2] if n_ins >= 1 else "",
                    "src2": ins_keys[1][2] if n_ins >= 2 else "",
                    "truth": truth,
                }
            )

        out = {}
        for tag in ("in86_tz_np", "out86_tz", "all"):
            rr = [r for r in rows if tag == "all" or r["tag"] == tag]
            fired = [r for r in rr if r["n_ins"] > 0]
            if cond == "c3":
                mrr_k1 = sum((1.0 / 3.0) for r in fired if r["hit1"]) / len(rr)
                mrr_k2 = (
                    sum(
                        (1.0 / 3.0 if r["hit1"] else (1.0 / 4.0 if r["hit2"] else 0.0))
                        for r in fired
                    )
                    / len(rr)
                )
                out[tag] = {
                    "n": len(rr),
                    "fires": len(fired),
                    "hits_k1": sum(r["hit1"] for r in fired),
                    "hits_k2": sum(r["hit2"] for r in fired),
                    "mrr_k1": round(mrr_k1, 4),
                    "mrr_k2": round(mrr_k2, 4),
                }
            else:
                tot_cost = 0.0
                disp = 0
                for r in fired:
                    t = r["truth"]
                    if t is not None and t >= 3:
                        disp += 1
                        k = r["n_ins"]
                        tot_cost += (1.0 / t) - (1.0 / (t + k) if t + k <= 25 else 0.0)
                out[tag] = {
                    "n": len(rr),
                    "fires": len(fired),
                    "displaced": disp,
                    "mrr_cost": round(tot_cost / len(rr), 5),
                    "fires_truth_r1r2": sum(1 for r in fired if r["truth"] in (1, 2)),
                    "fires_truth_absent": sum(1 for r in fired if r["truth"] is None),
                }
        return out

    return {
        m: _eval_strategy(m)
        for m in (
            "e305",
            "e288",
            "specsearch",
            "e288_plus_ss_k1_e288first",
            "e288_plus_ss_k1_crwin",
            "e288_plus_ss_k2",
        )
    }


class Bench57SpecSearch(CLISettings):
    e305_dir: Path = Field(
        default=REPO_ROOT / "outputs/experiments/digress-128-fpmax/e305-guard"
    )
    real_guard_json: Path = Field(
        default=Path(
            "outputs/experiments/specsearch/bench57_real_s98_guard.json"
        )
    )
    cohort_json: Path = Field(
        default=REPO_ROOT / "outputs/experiments/fp-max/oof-refiner-v2/msgpt-oof_refiner/cohort.json"
    )
    test_parquet: Path = Field(default=REPO_ROOT / "outputs/experiments/team-merge/bench-main/test.parquet")
    ref_dir: Path = Field(default=REPO_ROOT / "data/prepared/class3-index-v1")
    specflux_dir: Path = Field(default=REPO_ROOT / "outputs/kaggle/specflux-w4-5fold/dataset")
    crv2_dir: Path = Field(default=REPO_ROOT / "outputs/kaggle/cleavage-ranker-v2-5fold/dataset")
    e180_only_path: Path = Field(
        default=REPO_ROOT / "outputs/kaggle/e305-fpmax-safe-5fold/out_v3/e180_only.json"
    )
    rg_b133_path: Path = Field(
        default=REPO_ROOT / "outputs/experiments/specsearch/rgroups_rh_228k_b133.npz"
    )
    rg_unm_path: Path = Field(
        default=REPO_ROOT / "outputs/experiments/specsearch/rgroups_rh_228k_unmasked.npz"
    )
    out: Path = Field(default=REPO_ROOT / "outputs/experiments/specsearch")
    workers: int = Field(default=4, ge=1, le=8)
    s98_max_seeds: int = Field(default=6, ge=1, le=25)
    d1_budget: int = Field(default=40, ge=8, le=200)
    bo_quota: int = Field(default=8, ge=0, le=64)
    alt_quota: int = Field(default=5, ge=0, le=32)
    graft_quota: int = Field(default=0, ge=0, le=48)
    graft_k_cos: int = Field(default=8, ge=0, le=40)
    graft_k_rec: int = Field(default=10, ge=0, le=40)
    graft_max_db_cos: float = Field(default=0.60, ge=0.0, le=1.0)
    graft_sf_min: float = Field(default=0.20)
    top_k_out: int = Field(default=8, ge=1, le=20)
    crv2_sf_prefilter: float = Field(default=-0.05)
    graft_sf_prefilter: float = Field(default=-0.05)
    sf_min: float = Field(default=0.0)
    tau: float = Field(default=0.05)
    sf_raw_min: float = Field(default=0.50)
    d_bern_min: float = Field(default=-12.0)
    min_ndb: int = Field(default=2)
    centroid_min_seeds: int = Field(default=4, ge=0)
    centroid_min_s98: int = Field(default=2, ge=0)
    centroid_min_w_inv: float = Field(default=0.90, ge=0.0)
    centroid_sf_raw_min: float = Field(default=0.90)
    use_dec_seeds: bool = Field(default=True)
    use_fp_dec_seeds: bool = Field(default=False)
    use_dec_graft: bool = Field(default=False)
    dec_graft_max_db_cos: float = Field(default=0.50)
    use_pf1_graft: bool = Field(default=False)
    pf1_min_prob: float = Field(default=0.05)
    report_tag: str = Field(default="bench57_v5")

    def cli_cmd(self) -> None:
        t0 = time.perf_counter()
        self.out.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        e180_only = set(json.loads(self.e180_only_path.read_text()))
        real = json.loads(self.real_guard_json.read_text())
        cohort = {x["source"]: x for x in json.loads(self.cohort_json.read_text())}
        inp = np.load(self.e305_dir / "bench57_inputs.npz", allow_pickle=True)
        inp_mids = [str(x) for x in inp["molecule_ids"]]
        inp_pos = {m: i for i, m in enumerate(inp_mids)}
        fp_5f = inp["refiner_probs"].astype(np.float32).mean(axis=0)
        f_arr = inp["formulas"]
        f_probs = inp["formula_probs"]

        dg_all = torch.load(
            self.e305_dir / "dg_refiner_c3.pt", map_location="cpu", weights_only=False
        )["mols"]

        mols: list[dict] = []
        mask_c3: set[str] = set()
        fp_by_src: dict[str, np.ndarray] = {}
        dec_draws_by_src: dict[str, dict[str, list[tuple[str, int, int]]]] = {}
        dec_smis_by_src: dict[str, list[str]] = {}
        for item in real:
            mid = item["mid"]
            src = mid.split("::", 1)[1]
            gt = item["gt_k"]
            mask_c3.add(gt)
            if src in cohort:
                c_row = cohort[src]
                if c_row.get("key"):
                    mask_c3.add(c_row["key"])
                if c_row.get("ik14"):
                    mask_c3.add(c_row["ik14"])
            mols.append({"mid": mid, "src": src, "tag": item["tag"], "gt": gt})
            fp_by_src[src] = fp_5f[inp_pos[src]]

            safe_draws: list[tuple[str, int, int]] = []
            for c in item.get("safe_cands", []):
                if c.get("in_draws") and int(c.get("count", 0)) > 0:
                    safe_draws.append((c["smiles"], int(c["count"]), 1))
            dg_draws: list[tuple[str, int, int]] = []
            for e in dg_all.get(src, {}).values():
                if int(e.get("count", 0)) > 0:
                    nf = int(e.get("folds_mask", 1)).bit_count()
                    dg_draws.append((e["smiles"], int(e["count"]), nf))
            dec_draws_by_src[src] = {"safe": safe_draws, "digress": dg_draws}
            dec_smis_by_src[src] = [s for s, _, _ in (safe_draws + dg_draws)]

        ref = pl.read_parquet(self.ref_dir / "reference.parquet")
        ref_f = np.load(self.ref_dir / "formulas.npy")
        ref_bits = np.load(self.ref_dir / "bits.npy")
        ref_off = np.load(self.ref_dir / "offsets.npy")
        ref_smi = ref["smiles"].to_list()
        ref_ik = ref["ik14"].to_list()
        ref_mk = ref["metric_key"].to_list()

        ref_c3 = FastRefIndex(ref_f, ref_bits, ref_off, ref_smi, ref_ik, ref_mk, mask_c3)
        ref_c2 = FastRefIndex(ref_f, ref_bits, ref_off, ref_smi, ref_ik, ref_mk, set())
        rg_c3 = RGroupIndex.load(self.rg_b133_path) if self.graft_quota > 0 else None
        rg_c2 = RGroupIndex.load(self.rg_unm_path) if self.graft_quota > 0 else None

        q_sf = _load_specflux_queries((self.test_parquet,), {m["src"] for m in mols})
        cr_specs = _load_crv2_spectra((self.test_parquet,), {m["src"] for m in mols})
        sf_pred = SpecFluxPredictor.load(
            [self.specflux_dir / f"fold-{k}.pt" for k in range(5)], device=device, use_fp16=True
        )

        cond_results: dict[str, dict] = {}
        for cond, ref_idx, rg_idx in (("c3", ref_c3, rg_c3), ("c2", ref_c2, rg_c2)):
            sub_lists: dict[str, list[str]] = {}
            with (self.e305_dir / f"sub_{cond}.csv").open() as f:
                for r in csv.DictReader(f):
                    sub_lists[r["molecule_id"]] = [s for s in r["smiles"].split(";") if s]

            e305_audit: dict[str, dict] = {}
            with (self.e305_dir / f"runs/safe_only/{cond}/phase4_safe_audit.csv").open() as f:
                for r in csv.DictReader(f):
                    e305_audit[r["molecule_id"]] = r

            e288_audit: dict[str, dict] = {}
            with (self.e305_dir / f"runs/dg_refiner_6x6/{cond}/phase4_safe_audit.csv").open() as f:
                for r in csv.DictReader(f):
                    e288_audit[r["molecule_id"]] = r

            specs: list[dict] = []
            for m in mols:
                mid = m["mid"]
                src = m["src"]
                idx = inp_pos[src]
                p_vec = fp_5f[idx]
                pnorm = float(np.linalg.norm(p_vec)) + 1e-8
                s98_list = sub_lists.get(src, [])
                pf0_t: tuple[int, ...] | None = None
                target_mf = ""
                if s98_list:
                    m0 = Chem.MolFromSmiles(s98_list[0])
                    if m0 is not None:
                        pf0_t = _safe_formula_counts(m0)
                        if pf0_t is not None:
                            target_mf = rdMolDescriptors.CalcMolFormula(m0)
                if pf0_t is None:
                    pf0 = f_arr[idx][0]
                    pf0_t = tuple(pf0.tolist())
                    target_mf = _formula_str_from_vec(pf0)

                excl_smis: list[str] = []
                same_seeds: list[tuple[str, str]] = []
                seen_s: set[str] = set()
                seen_ik14: set[str] = set()
                for s in s98_list:
                    cm = Chem.MolFromSmiles(s)
                    if cm is None:
                        continue
                    Chem.RemoveStereochemistry(cm)
                    cs = Chem.MolToSmiles(cm, isomericSmiles=False)
                    excl_smis.append(cs)
                    try:
                        ik14 = Chem.MolToInchiKey(cm)[:14]
                    except (ValueError, RuntimeError, TypeError):
                        ik14 = ""
                    if ik14:
                        seen_ik14.add(ik14)
                    if (
                        len(same_seeds) < self.s98_max_seeds
                        and rdMolDescriptors.CalcMolFormula(cm) == target_mf
                        and cs not in seen_s
                    ):
                        same_seeds.append((cs, "s98_list"))
                        seen_s.add(cs)
                if not same_seeds:
                    for s in ref_idx.top_same(p_vec, pf0_t, 2):
                        if s in seen_s:
                            continue
                        dm = Chem.MolFromSmiles(s)
                        if dm is None:
                            continue
                        try:
                            dik = Chem.MolToInchiKey(dm)[:14]
                        except (ValueError, RuntimeError, TypeError):
                            dik = ""
                        if dik and dik in seen_ik14:
                            continue
                        same_seeds.append((s, "db_same"))
                        seen_s.add(s)
                        if dik:
                            seen_ik14.add(dik)
                if self.use_dec_seeds:
                    for dec_name in ("digress", "safe"):
                        for cs in _select_decoder_seeds(
                            dec_draws_by_src[src][dec_name],
                            target_mf,
                            p_vec,
                            pnorm,
                            seen_s,
                            use_fp_mix=self.use_fp_dec_seeds,
                            k_total=4,
                        ):
                            same_seeds.append((cs, dec_name))

                delta_seeds = ref_idx.select_per_delta(p_vec, pf0_t, per_delta_cos=2, per_delta_bern=2)
                alt_same_seeds: list[str] = []
                for s in s98_list[:4]:
                    cm = Chem.MolFromSmiles(s)
                    if cm is None:
                        continue
                    Chem.RemoveStereochemistry(cm)
                    cs = Chem.MolToSmiles(cm, isomericSmiles=False)
                    if cs not in seen_s and cs not in alt_same_seeds:
                        alt_same_seeds.append(cs)
                alt_delta_seeds: list[tuple[str, str, str]] = []
                pf1_t: tuple[int, ...] | None = None
                pf1_mf = ""
                alt_graft_pfs: list[tuple[tuple[int, ...], str]] = []
                alt_seen_t: set[tuple[int, ...]] = {pf0_t}
                for k_alt in range(min(3, len(f_arr[idx]))):
                    fp_k = float(f_probs[idx][k_alt])
                    if not math.isfinite(fp_k) or fp_k < self.pf1_min_prob:
                        continue
                    cand_t = tuple(f_arr[idx][k_alt].tolist())
                    if cand_t in alt_seen_t or sum(cand_t) == 0:
                        continue
                    alt_seen_t.add(cand_t)
                    cand_mf = _formula_str_from_vec(f_arr[idx][k_alt])
                    if len(alt_seen_t) <= 3:
                        if pf1_t is None:
                            pf1_t = cand_t
                            pf1_mf = cand_mf
                        alt_graft_pfs.append((cand_t, cand_mf))
                        for s_alt in ref_idx.top_same(p_vec, cand_t, 4):
                            if s_alt not in seen_s and s_alt not in alt_same_seeds:
                                alt_same_seeds.append(s_alt)
                        for dsmi, dname in ref_idx.select_per_delta(
                            p_vec,
                            cand_t,
                            per_delta_cos=2,
                            per_delta_bern=2,
                            sec_cos=0,
                            sec_bern=0,
                            deltas=CORE_DELTAS,
                        ):
                            alt_delta_seeds.append((dsmi, dname, cand_mf))

                specs.append(
                    {
                        "mid": mid,
                        "src": src,
                        "target_mf": target_mf,
                        "pf0": pf0_t,
                        "pf1": pf1_t,
                        "pf1_mf": pf1_mf,
                        "alt_graft_pfs_avail": alt_graft_pfs,
                        "pred_fp": p_vec,
                        "queries": q_sf.get(src, []),
                        "same_seeds": same_seeds,
                        "excl_smis": excl_smis,
                        "base_bern_smis": s98_list[:6],
                        "alt_same_seeds": alt_same_seeds,
                        "delta_seeds": delta_seeds,
                        "alt_delta_seeds": alt_delta_seeds,
                    }
                )

            if rg_idx is not None:
                same_cos = [ref_idx.max_same_cos(ms["pred_fp"], ms["pf0"]) for ms in specs]
                need_g = [k for k, sc in enumerate(same_cos) if sc < self.graft_max_db_cos]
                if need_g:
                    donors_list = ref_idx.retrieve_graft_donors(
                        [specs[k]["pred_fp"] for k in need_g],
                        k_cos=self.graft_k_cos,
                        k_rec=self.graft_k_rec,
                        k_bern=0,
                    )
                    for k, donors in zip(need_g, donors_list, strict=True):
                        d_all = list(donors)
                        if self.use_dec_graft and same_cos[k] < self.dec_graft_max_db_cos:
                            src = specs[k]["src"]
                            p_vec = specs[k]["pred_fp"]
                            pnorm = float(np.linalg.norm(p_vec)) + 1e-8
                            d_all.extend(
                                _select_decoder_graft_donors(
                                    dec_draws_by_src[src]["digress"] + dec_draws_by_src[src]["safe"],
                                    p_vec,
                                    pnorm,
                                    k_donors=4,
                                )
                            )
                        specs[k]["graft_donors"] = d_all
                        if self.use_pf1_graft and specs[k]["alt_graft_pfs_avail"]:
                            specs[k]["alt_graft_pfs"] = specs[k]["alt_graft_pfs_avail"]

            b57_cache: dict[str, tuple[object, object]] = {}
            b57_sf0: dict[str, dict[str, float]] = {}
            b57_pool = create_specsearch_pool(sf_pred, workers=self.workers, rg_index=rg_idx)
            try:
                ss_out, ss_stats = run_specsearch_batch(
                    specs,
                    sf_pred,
                    workers=self.workers,
                    d1_budget=self.d1_budget,
                    bo_quota=self.bo_quota,
                    alt_quota=self.alt_quota,
                    graft_quota=self.graft_quota,
                    top_k_out=self.top_k_out,
                    use_missing_token=True,
                    rg_index=rg_idx,
                    executor=b57_pool,
                    parsed_cache=b57_cache,
                    min_d_bern=self.d_bern_min,
                    sf0_cache=b57_sf0,
                )
                sf5_n, sf5_cpu_s, sf5_gpu_s = rescore_finalists_multifold(
                    specs,
                    ss_out,
                    sf_pred,
                    model_indices=[0, 1, 2, 3, 4],
                    min_sf1_delta=min(self.crv2_sf_prefilter - 0.05, -0.05),
                    workers=self.workers,
                    use_missing_token=True,
                    min_sf1_raw=max(0.0, self.sf_raw_min - 0.05),
                    min_d_bern=self.d_bern_min,
                    centroid_min_seeds=self.centroid_min_seeds,
                    centroid_min_s98=self.centroid_min_s98,
                    centroid_min_w_inv=self.centroid_min_w_inv,
                    centroid_min_sf1_raw=max(0.0, self.centroid_sf_raw_min - 0.05),
                    executor=b57_pool,
                    parsed_cache=b57_cache,
                    sf0_cache=b57_sf0,
                )
            finally:
                if b57_pool is not None:
                    b57_pool.shutdown(wait=True)

            truth_ranks = {
                m["src"]: next(
                    (
                        i + 1
                        for i, s in enumerate(sub_lists.get(m["src"], []))
                        if metric_and_ik14(s)[1] == m["gt"]
                    ),
                    None,
                )
                for m in mols
            }

            groups_all, gstats_all = _build_bench57_groups(
                mols,
                sub_lists,
                ss_out,
                e180_only,
                ref_idx,
                fp_by_src,
                dec_smis_by_src,
                min_sf_delta_for_crv2=self.crv2_sf_prefilter,
                graft_sf_min=self.graft_sf_prefilter,
                use_fallback=True,
                max_ss_per_group=self.top_k_out + (3 if self.graft_quota > 0 else 0),
                min_sf_raw=self.sf_raw_min,
                min_d_bern=self.d_bern_min,
                centroid_min_seeds=self.centroid_min_seeds,
                centroid_min_s98=self.centroid_min_s98,
                centroid_min_w_inv=self.centroid_min_w_inv,
                centroid_sf_raw_min=self.centroid_sf_raw_min,
            )
            cr_scores, cr_s, cr_inf_s = _score_groups_crv2(
                groups_all, cr_specs, self.crv2_dir, (0, 1, 2, 3, 4), device
            )
            by_mid_all: dict[str, list[dict]] = {}
            flat_rows_all: list[dict] = []
            gt_by_mid = {m["mid"]: m["gt"] for m in mols}
            tag_by_mid = {m["mid"]: m["tag"] for m in mols}
            for g in groups_all:
                sc = cr_scores.get((g["mid"], g["group_id"]))
                if sc is None:
                    continue
                n_db = g["n_db"]
                db_best = float(max(sc[:n_db]))
                for off, meta in enumerate(g["ss_meta"]):
                    cr_val = float(sc[n_db + off])
                    rec = dict(meta)
                    rec["n_db"] = n_db
                    rec["cr_val"] = cr_val
                    rec["db_best_cr"] = db_best
                    rec["rel_margin"] = cr_val - db_best
                    by_mid_all.setdefault(g["mid"], []).append(rec)
                    gt_k = gt_by_mid[g["mid"]]
                    flat_rows_all.append(
                        {
                            "mid": g["mid"],
                            "tag": tag_by_mid[g["mid"]],
                            "is_hit": (rec["raw_ik14"] == gt_k) or (rec["key"] == gt_k),
                            "op": rec["op"],
                            "src": rec["src"],
                            "rival_src": rec.get("rival_src", "s98"),
                            "n_db": n_db,
                            "n_seeds": int(rec["n_seeds"]),
                            "n_s98": int(rec.get("n_s98", 0)),
                            "w_inv": float(rec.get("w_inv", 0.0)),
                            "sf_raw": float(rec["sf_raw"]),
                            "sf_delta": float(rec["sf_delta"]),
                            "d_bern_max": float(rec.get("d_bern_max", 0.0)),
                            "cr_val": cr_val,
                            "db_best_cr": db_best,
                            "rel_margin": cr_val - db_best,
                            "smiles": rec["smiles"],
                        }
                    )
            if flat_rows_all:
                pl.DataFrame(flat_rows_all).write_parquet(
                    self.out / f"bench57_{cond}_{self.report_tag}.parquet"
                )

            mode_reports: dict[str, dict] = {}
            for rmode, only_s98 in (("s98_only", True), ("s98_plus_fallback", False)):
                by_mid = (
                    {
                        k: [r for r in v if r.get("rival_src") == "s98"]
                        for k, v in by_mid_all.items()
                    }
                    if only_s98
                    else by_mid_all
                )
                sweep = []
                for sf_t in (0.0, 0.02, 0.06, 0.12):
                    for tau_t in (0.0, 0.05, 0.10, 0.15, 0.25, 0.30, 0.65):
                        gsf = max(sf_t, self.graft_sf_min)
                        pk_s = {
                            m["mid"]: _pick_best(
                                by_mid.get(m["mid"], []),
                                sf_t,
                                tau_t,
                                gsf,
                                sf_raw_min=self.sf_raw_min,
                                d_bern_min=self.d_bern_min,
                                min_ndb=self.min_ndb,
                                centroid_min_seeds=self.centroid_min_seeds,
                                centroid_min_s98=self.centroid_min_s98,
                                centroid_min_w_inv=self.centroid_min_w_inv,
                                centroid_sf_raw_min=self.centroid_sf_raw_min,
                            )
                            for m in mols
                        }
                        arb = _score_condition(
                            cond, mols, truth_ranks, e305_audit, e288_audit, pk_s
                        )
                        sweep.append(
                            {
                                "sf_min": sf_t,
                                "graft_sf_min": gsf,
                                "tau": tau_t,
                                "specsearch": arb["specsearch"]["all"],
                                "specsearch_in86": arb["specsearch"]["in86_tz_np"],
                                "specsearch_out86": arb["specsearch"]["out86_tz"],
                                "e288_k1_e288first": arb["e288_plus_ss_k1_e288first"]["all"],
                                "e288_k1_crwin": arb["e288_plus_ss_k1_crwin"]["all"],
                                "e288_k2": arb["e288_plus_ss_k2"]["all"],
                            }
                        )

                picks: dict[str, dict | None] = {}
                fire_audit = []
                for m in mols:
                    mid = m["mid"]
                    pk = _pick_best(
                        by_mid.get(mid, []),
                        self.sf_min,
                        self.tau,
                        self.graft_sf_min,
                        sf_raw_min=self.sf_raw_min,
                        d_bern_min=self.d_bern_min,
                        min_ndb=self.min_ndb,
                        centroid_min_seeds=self.centroid_min_seeds,
                        centroid_min_s98=self.centroid_min_s98,
                        centroid_min_w_inv=self.centroid_min_w_inv,
                        centroid_sf_raw_min=self.centroid_sf_raw_min,
                    )
                    picks[mid] = pk
                    if pk is not None:
                        is_hit = (pk["raw_ik14"] == m["gt"]) or (pk["key"] == m["gt"])
                        fire_audit.append(
                            {
                                "mid": mid,
                                "tag": m["tag"],
                                "is_hit": is_hit,
                                "op": pk["op"],
                                "src": pk["src"],
                                "rival_src": pk.get("rival_src", "s98"),
                                "n_db": int(pk.get("n_db", 0)),
                                "n_seeds": int(pk.get("n_seeds", 0)),
                                "n_s98": int(pk.get("n_s98", 0)),
                                "w_inv": round(float(pk.get("w_inv", 0.0)), 3),
                                "sf_raw": round(float(pk["sf_raw"]), 3),
                                "sf_delta": round(float(pk["sf_delta"]), 3),
                                "d_bern_max": round(float(pk.get("d_bern_max", 0.0)), 2),
                                "rel_margin": round(float(pk["rel_margin"]), 3),
                                "smiles": pk["smiles"],
                            }
                        )

                mode_reports[rmode] = {
                    "group_stats": gstats_all,
                    "crv2_s": cr_s,
                    "crv2_inf_s": cr_inf_s,
                    "arbitration": _score_condition(
                        cond, mols, truth_ranks, e305_audit, e288_audit, picks
                    ),
                    "sweep": sweep,
                    "fire_audit": fire_audit,
                }

            guided_hits = []
            for m in mols:
                mid = m["mid"]
                gt = m["gt"]
                for c in ss_out.get(mid, []):
                    mk, rk = metric_and_ik14(c["smiles"])
                    if gt in (mk, rk):
                        guided_hits.append(
                            {
                                "mid": mid,
                                "tag": m["tag"],
                                "op": c["op"],
                                "src": c["src"],
                                "sf_delta": round(float(c["sf_delta"]), 3),
                            }
                        )
                        break

            cond_results[cond] = {
                "search_stats": ss_stats,
                "sf5_mols": sf5_n,
                "sf5_cpu_s": round(sf5_cpu_s, 2),
                "sf5_gpu_s": round(sf5_gpu_s, 2),
                "guided_hits": guided_hits,
                "modes": mode_reports,
            }

        del sf_pred
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        report = {
            "config": {
                "report_tag": self.report_tag,
                "rg_b133_path": str(self.rg_b133_path),
                "rg_unm_path": str(self.rg_unm_path),
                "use_fp_dec_seeds": self.use_fp_dec_seeds,
                "use_dec_graft": self.use_dec_graft,
                "use_pf1_graft": self.use_pf1_graft,
                "s98_max_seeds": self.s98_max_seeds,
                "d1_budget": self.d1_budget,
                "top_k_out": self.top_k_out,
                "sf_min": self.sf_min,
                "tau": self.tau,
                "graft_sf_min": self.graft_sf_min,
                "centroid_min_seeds": self.centroid_min_seeds,
                "centroid_min_s98": self.centroid_min_s98,
                "centroid_min_w_inv": self.centroid_min_w_inv,
                "centroid_sf_raw_min": self.centroid_sf_raw_min,
            },
            "total_s": round(time.perf_counter() - t0, 2),
            "results": cond_results,
        }
        out_path = self.out / f"bench57_report_{self.report_tag}.json"
        out_path.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    CliApp.run(Bench57SpecSearch)
