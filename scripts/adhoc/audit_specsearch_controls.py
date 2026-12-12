import gc
import json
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
from rdkit.Chem import rdMolDescriptors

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
from enveda_casmi.specsearch.graft import RGroupIndex
from enveda_casmi.specsearch.grammar import metric_and_ik14
from enveda_casmi.specsearch.phase4_runner import (
    _heavy_formula_key,
    _is_base_tautomer_dup,
)
from enveda_casmi.specsearch.search import (
    CORE_DELTAS,
    FastRefIndex,
    create_specsearch_pool,
    rescore_finalists_multifold,
    run_specsearch_batch,
)
from scripts.adhoc.bench_specsearch_stage1 import (
    _build_joint_groups,
    _formula_str_from_vec,
    _load_crv2_spectra,
    _load_specflux_queries,
    _safe_formula_counts,
    _score_groups_crv2,
)

RDLogger.DisableLog("rdApp.*")


def _truth_rank_of(
    smis: list[str],
    truth_keys: set[str],
    truth_hkey: tuple[tuple[int, int], ...] | None = None,
    key_cache: dict[str, tuple[str | None, str | None]] | None = None,
) -> int | None:
    kc = key_cache if key_cache is not None else {}
    for rank, s in enumerate(smis[:25], start=1):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        try:
            rk_fast = Chem.MolToInchiKey(mol)[:14]
        except (ValueError, RuntimeError, TypeError):
            rk_fast = None
        if rk_fast and rk_fast in truth_keys:
            return rank
        if truth_hkey is not None and _heavy_formula_key(mol) != truth_hkey:
            continue
        got = kc.get(s)
        if got is None:
            got = metric_and_ik14(s)
            kc[s] = got
        mk, rk = got
        if (mk and mk in truth_keys) or (rk and rk in truth_keys):
            return rank
    return None


def _rank_bucket(rank: int | None) -> str:
    if rank is None:
        return "absent"
    if rank == 1:
        return "r1"
    if rank == 2:
        return "r2"
    return "r3plus"


def _pick_best(
    rows: list[dict],
    sf_min: float,
    tau: float,
    graft_sf_min: float,
    sf_raw_min: float,
    d_bern_min: float,
    min_ndb: int,
    allow_graft: bool = True,
    centroid_min_seeds: int = 4,
    centroid_min_s98: int = 2,
    centroid_min_w_inv: float = 0.90,
    centroid_sf_min: float = -0.05,
    centroid_sf_raw_min: float = 0.90,
    centroid_tau: float = -1.00,
    base_smis: list[str] | None = None,
    key_cache: dict[str, tuple[str | None, str | None]] | None = None,
) -> dict | None:
    kc = key_cache if key_cache is not None else {}

    def first_novel(pool: list[dict]) -> dict | None:
        pool.sort(
            key=lambda r: (
                -(r["rel_margin"] + 6.0 * r["sf_delta"] + 0.1 * float(r.get("d_bern_max", 0.0))),
                -r["sf_raw"],
                -r["n_seeds"],
                str(r["smiles"]),
            )
        )
        for c in pool:
            if base_smis is not None and _is_base_tautomer_dup(c, base_smis, kc):
                continue
            return c
        return None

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
    if t1:
        got = first_novel(t1)
        if got is not None:
            return got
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
    if t1_b:
        got = first_novel(t1_b)
        if got is not None:
            return got
    t2 = (
        [
            c
            for c in rows
            if c["op"] == "rgroup_graft"
            and c["rel_margin"] >= tau
            and c["sf_delta"] >= max(sf_min, graft_sf_min)
            and c["sf_raw"] >= sf_raw_min
            and float(c.get("d_bern_max", 0.0)) >= d_bern_min
            and int(c.get("n_db", 0)) >= min_ndb
        ]
        if allow_graft
        else []
    )
    return first_novel(t2) if t2 else None


def _run_one_bench(
    name: str,
    s98_dir: Path,
    bench_dir: Path,
    ref_unmasked: FastRefIndex,
    rg_unmasked: RGroupIndex | None,
    sf_pred: SpecFluxPredictor,
    crv2_dir: Path,
    e180_only: set[str],
    device: torch.device,
    args: "AuditControlsCLI",
) -> dict:
    t0 = time.perf_counter()
    meta_df = pl.read_parquet(bench_dir / "metadata.parquet")
    mids = meta_df["molecule_id"].to_list()
    mid_set = set(mids)
    meta_rows = {r["molecule_id"]: r for r in meta_df.iter_rows(named=True)}

    sub_df = pl.read_csv(
        s98_dir / "submission-s98.csv",
        schema_overrides={"molecule_id": pl.String, "smiles": pl.String},
    ).filter(pl.col("molecule_id").is_in(mids))
    sub_lists: dict[str, list[str]] = {
        mid: [s for s in (smis or "").split(";") if s]
        for mid, smis in zip(
            sub_df["molecule_id"].to_list(), sub_df["smiles"].to_list(), strict=True
        )
    }

    s98_mols = pl.read_parquet(s98_dir / "work-0/molecules.parquet")["molecule_id"].to_list()
    s98_pos = {m: idx for idx, m in enumerate(s98_mols)}
    probs_acc = np.zeros((len(s98_mols), 4096), dtype=np.float32)
    for u in range(5):
        p_u = np.load(s98_dir / f"work-{u}/packs/joint/probabilities.npy")
        probs_acc += p_u[:, 1, :].astype(np.float32) / 5.0

    sp_df = pl.read_parquet(s98_dir / "work-0/packs/joint/spectral-class2.parquet")
    lib_max: dict[str, float] = {}
    for mid, scores in zip(
        sp_df["molecule_id"].to_list(), sp_df["spectral_scores"].to_list(), strict=True
    ):
        lib_max[mid] = float(max(scores)) if scores else 0.0

    q_sf = _load_specflux_queries((bench_dir / "test.parquet",), mid_set)

    specs: list[dict] = []
    source_map = {m: m for m in mids}
    t_prep = time.perf_counter()
    for mid in mids:
        p_vec = probs_acc[s98_pos[mid]]
        sub_smis = sub_lists.get(mid, [])
        if not sub_smis:
            continue
        top_mol = Chem.MolFromSmiles(sub_smis[0])
        if top_mol is None:
            continue
        pf0_t = _safe_formula_counts(top_mol)
        if pf0_t is None:
            continue
        target_mf = rdMolDescriptors.CalcMolFormula(top_mol)

        excl_smis: list[str] = []
        same_seeds: list[tuple[str, str]] = []
        seen_s: set[str] = set()
        for s in sub_smis:
            cm = Chem.MolFromSmiles(s)
            if cm is None:
                continue
            Chem.RemoveStereochemistry(cm)
            cs = Chem.MolToSmiles(cm, isomericSmiles=False)
            excl_smis.append(cs)
            if (
                len(same_seeds) < args.s98_max_seeds
                and rdMolDescriptors.CalcMolFormula(cm) == target_mf
                and cs not in seen_s
            ):
                same_seeds.append((cs, "s98_list"))
                seen_s.add(cs)

        delta_seeds = ref_unmasked.select_per_delta(
            p_vec,
            pf0_t,
            per_delta_cos=args.per_delta_cos,
            per_delta_bern=args.per_delta_bern,
        )
        alt_same_seeds: list[str] = []
        alt_delta_seeds: list[tuple[str, str, str]] = []
        alt_counts: dict[tuple[int, ...], list[str]] = {}
        for s in sub_smis[1:15]:
            cm2 = Chem.MolFromSmiles(s)
            if cm2 is None:
                continue
            pf1_t = _safe_formula_counts(cm2)
            if pf1_t is not None and pf1_t != pf0_t:
                Chem.RemoveStereochemistry(cm2)
                alt_counts.setdefault(pf1_t, []).append(
                    Chem.MolToSmiles(cm2, isomericSmiles=False)
                )
        for pf1_t, s_list in alt_counts.items():
            if len(s_list) >= 2:
                alt_same_seeds = s_list[:5]
                alt_mf = _formula_str_from_vec(np.asarray(pf1_t))
                for dsmi, dname in ref_unmasked.select_per_delta(
                    p_vec,
                    pf1_t,
                    per_delta_cos=2,
                    per_delta_bern=2,
                    sec_cos=0,
                    sec_bern=0,
                    deltas=CORE_DELTAS,
                ):
                    alt_delta_seeds.append((dsmi, dname, alt_mf))
                break

        specs.append(
            {
                "mid": mid,
                "target_mf": target_mf,
                "pf0": pf0_t,
                "pred_fp": p_vec,
                "queries": q_sf.get(mid, []),
                "same_seeds": same_seeds,
                "excl_smis": excl_smis,
                "base_bern_smis": sub_smis[:6],
                "alt_same_seeds": alt_same_seeds,
                "delta_seeds": delta_seeds,
                "alt_delta_seeds": alt_delta_seeds,
            }
        )

    if rg_unmasked is not None and specs:
        need = [
            k
            for k, ms in enumerate(specs)
            if ref_unmasked.max_same_cos(ms["pred_fp"], ms["pf0"]) < args.graft_max_db_cos
        ]
        if need:
            donors_list = ref_unmasked.retrieve_graft_donors(
                [specs[k]["pred_fp"] for k in need],
                k_cos=args.graft_k_cos,
                k_rec=args.graft_k_rec,
                k_bern=0,
            )
            for k, donors in zip(need, donors_list, strict=True):
                specs[k]["graft_donors"] = donors

    prep_s = round(time.perf_counter() - t_prep, 2)
    ctrl_cache: dict[str, tuple[object, object]] = {}
    ctrl_sf0: dict[str, dict[str, float]] = {}
    ctrl_pool = create_specsearch_pool(sf_pred, workers=args.workers, rg_index=rg_unmasked)
    try:
        ss_out, ss_stats = run_specsearch_batch(
            specs,
            sf_pred,
            workers=args.workers,
            d1_budget=args.d1_budget,
            bo_quota=args.bo_quota,
            alt_quota=args.alt_quota,
            graft_quota=args.graft_quota,
            top_k_out=args.top_k_out,
            use_missing_token=True,
            rg_index=rg_unmasked,
            executor=ctrl_pool,
            parsed_cache=ctrl_cache,
            min_d_bern=args.prefilter_d_bern,
            sf0_cache=ctrl_sf0,
        )
        sf5_n, sf5_cpu_s, sf5_gpu_s = rescore_finalists_multifold(
            specs,
            ss_out,
            sf_pred,
            model_indices=[0, 1, 2, 3, 4],
            min_sf1_delta=min(args.prefilter_sf_delta - 0.05, -0.05),
            workers=args.workers,
            use_missing_token=True,
            min_sf1_raw=max(0.0, args.prefilter_sf_raw - 0.05),
            min_d_bern=args.prefilter_d_bern,
            graft_sf1_min=min(args.prefilter_sf_delta - 0.05, -0.05),
            centroid_min_seeds=args.centroid_min_seeds,
            centroid_min_s98=args.centroid_min_s98,
            centroid_min_w_inv=args.centroid_min_w_inv,
            centroid_min_sf1_raw=max(0.0, args.centroid_sf_raw_min - 0.05),
            executor=ctrl_pool,
            parsed_cache=ctrl_cache,
            sf0_cache=ctrl_sf0,
        )
    finally:
        if ctrl_pool is not None:
            ctrl_pool.shutdown(wait=True)

    groups, grp_s = _build_joint_groups(
        mids,
        source_map,
        sub_lists,
        ss_out,
        e180_only,
        max_ss_per_group=args.top_k_out + (3 if args.graft_quota > 0 else 0),
        min_sf_delta_for_crv2=args.prefilter_sf_delta,
        min_db_rivals=1,
        graft_sf_min=args.prefilter_sf_delta,
        min_sf_raw=args.prefilter_sf_raw,
        min_d_bern=args.prefilter_d_bern,
        centroid_min_seeds=args.centroid_min_seeds,
        centroid_min_s98=args.centroid_min_s98,
        centroid_min_w_inv=args.centroid_min_w_inv,
        centroid_sf_raw_min=args.centroid_sf_raw_min,
    )
    cr_specs = _load_crv2_spectra((bench_dir / "test.parquet",), mid_set)
    cr_scores, cr_s, cr_inf_s = _score_groups_crv2(
        groups, cr_specs, crv2_dir, (0, 1, 2, 3, 4), device
    )

    truth_keys: dict[str, set[str]] = {}
    truth_hkeys: dict[str, tuple[tuple[int, int], ...] | None] = {}
    truth_ranks: dict[str, int | None] = {}
    base_mrr: dict[str, float] = {}
    truth_kc: dict[str, tuple[str | None, str | None]] = {}
    for mid, row in meta_rows.items():
        tks = {
            k
            for k in (row.get("metric_key"), row.get("raw_ik14"), row.get("metric_key_rdkit26"))
            if k
        }
        truth_keys[mid] = tks
        raw_tsmi = row.get("smiles")
        tmol = Chem.MolFromSmiles(raw_tsmi) if raw_tsmi and "." not in raw_tsmi else None
        thk = _heavy_formula_key(tmol) if tmol is not None else None
        truth_hkeys[mid] = thk
        tr = _truth_rank_of(sub_lists.get(mid, []), tks, thk, truth_kc)
        truth_ranks[mid] = tr
        base_mrr[mid] = (1.0 / tr) if tr is not None else 0.0

    by_mid: dict[str, list[dict]] = {}
    flat_rows: list[dict] = []
    for g in groups:
        sc = cr_scores.get((g["mid"], g["group_id"]))
        if sc is None:
            continue
        mid = g["mid"]
        n_db = g["n_db"]
        db_best = float(max(sc[:n_db]))
        row = meta_rows[mid]
        lm = lib_max.get(mid, 0.0)
        for off, meta in enumerate(g["ss_meta"]):
            cr_val = float(sc[n_db + off])
            rec = dict(meta)
            rec["n_db"] = n_db
            rec["cr_val"] = cr_val
            rec["db_best_cr"] = db_best
            rec["rel_margin"] = cr_val - db_best
            by_mid.setdefault(mid, []).append(rec)
            is_hit = (rec["key"] in truth_keys[mid]) or (rec["raw_ik14"] in truth_keys[mid])
            flat_rows.append(
                {
                    "mid": mid,
                    "true_zero_leak": bool(row["true_zero_leak"]),
                    "in86": bool(row["in_86m_pool_rdkit26"]),
                    "lib_max": lm,
                    "is_open": lm < 0.90,
                    "truth_rank": truth_ranks[mid] if truth_ranks[mid] is not None else -1,
                    "rank_bucket": _rank_bucket(truth_ranks[mid]),
                    "is_hit": is_hit,
                    "op": rec["op"],
                    "src": rec["src"],
                    "sub": rec["sub"],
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

    if flat_rows:
        pl.DataFrame(flat_rows).write_parquet(
            args.out / f"control_{name}_{args.report_tag}.parquet"
        )

    pick_kc: dict[str, tuple[str | None, str | None]] = {}

    def eval_subset(
        sub_mids: list[str],
        open_only: bool,
        tau: float,
        d_bern_min: float,
        sf_raw_min: float,
        sf_min: float,
        min_ndb: int,
        seat: int,
        allow_graft: bool,
    ) -> dict:
        fires = 0
        hits = 0
        ff = 0
        dmrr_sum = 0.0
        wins = 0
        losses = 0
        by_rank = {"r1": 0, "r2": 0, "r3plus": 0, "absent": 0}
        details = []
        n_open = 0
        for mid in sub_mids:
            is_open = lib_max.get(mid, 0.0) < 0.90
            if is_open:
                n_open += 1
            if open_only and not is_open:
                continue
            pk = _pick_best(
                by_mid.get(mid, []),
                sf_min=sf_min,
                tau=tau,
                graft_sf_min=args.graft_sf_min,
                sf_raw_min=sf_raw_min,
                d_bern_min=d_bern_min,
                min_ndb=min_ndb,
                allow_graft=allow_graft,
                centroid_min_seeds=args.centroid_min_seeds,
                centroid_min_s98=args.centroid_min_s98,
                centroid_min_w_inv=args.centroid_min_w_inv,
                centroid_sf_raw_min=args.centroid_sf_raw_min,
                base_smis=sub_lists.get(mid),
                key_cache=pick_kc,
            )
            if pk is None:
                continue
            fires += 1
            tr = truth_ranks[mid]
            rb = _rank_bucket(tr)
            by_rank[rb] += 1
            old_list = sub_lists[mid]
            ins_idx = seat - 1
            new_list = (old_list[:ins_idx] + [pk["smiles"]] + old_list[ins_idx:])[:25]
            new_tr = _truth_rank_of(new_list, truth_keys[mid], truth_hkeys[mid], truth_kc)
            dm = ((1.0 / new_tr) if new_tr is not None else 0.0) - base_mrr[mid]
            dmrr_sum += dm
            is_hit = (pk["key"] in truth_keys[mid]) or (pk["raw_ik14"] in truth_keys[mid])
            if is_hit:
                hits += 1
            else:
                ff += 1
            if dm > 1e-9:
                wins += 1
            elif dm < -1e-9:
                losses += 1
            details.append(
                {
                    "mid": mid,
                    "tz": bool(meta_rows[mid]["true_zero_leak"]),
                    "open": is_open,
                    "lib_max": round(lib_max.get(mid, 0.0), 3),
                    "tr_rk": tr,
                    "is_hit": is_hit,
                    "op": pk["op"],
                    "src": pk["src"],
                    "n_db": int(pk["n_db"]),
                    "n_seeds": int(pk.get("n_seeds", 0)),
                    "n_s98": int(pk.get("n_s98", 0)),
                    "w_inv": round(float(pk.get("w_inv", 0.0)), 3),
                    "sf_raw": round(float(pk["sf_raw"]), 3),
                    "sf_delta": round(float(pk["sf_delta"]), 3),
                    "d_bern_max": round(float(pk.get("d_bern_max", 0.0)), 2),
                    "rel_margin": round(float(pk["rel_margin"]), 3),
                    "dmrr": round(dm, 5),
                }
            )
        n_tot = max(len(sub_mids), 1)
        return {
            "n_total": len(sub_mids),
            "n_open": n_open,
            "fires": fires,
            "hits": hits,
            "ff": ff,
            "ff_per_100": round(100.0 * ff / n_tot, 2),
            "by_rank": by_rank,
            "dmrr25": round(dmrr_sum / n_tot, 5),
            "wins": wins,
            "losses": losses,
            "details": details,
        }

    tz_mids = [m for m in mids if meta_rows[m]["true_zero_leak"]]
    grid = []
    for tau in (0.0, 0.05, 0.10, 0.15, 0.25, 0.35):
        for db in (-12.0, -10.0, -5.0):
            for seat in (3, 2):
                grid.append(
                    {
                        "tau": tau,
                        "d_bern_min": db,
                        "sf_raw_min": 0.50,
                        "sf_min": 0.0,
                        "seat": seat,
                        "all_open": eval_subset(mids, True, tau, db, 0.50, 0.0, 2, seat, True),
                        "all_unfiltered": eval_subset(
                            mids, False, tau, db, 0.50, 0.0, 2, seat, True
                        ),
                        "tz_open": eval_subset(tz_mids, True, tau, db, 0.50, 0.0, 2, seat, True),
                        "all_open_nograft": eval_subset(
                            mids, True, tau, db, 0.50, 0.0, 2, seat, False
                        ),
                    }
                )

    return {
        "name": name,
        "n_total": len(mids),
        "n_tz": len(tz_mids),
        "n_open": sum(1 for m in mids if lib_max.get(m, 0.0) < 0.90),
        "n_tz_open": sum(1 for m in tz_mids if lib_max.get(m, 0.0) < 0.90),
        "base_mrr25_all": round(float(np.mean(list(base_mrr.values()))), 5),
        "base_mrr25_tz": round(float(np.mean([base_mrr[m] for m in tz_mids])), 5),
        "timing": {
            "total_s": round(time.perf_counter() - t0, 2),
            "prep_s": prep_s,
            "search_stats": ss_stats,
            "sf5_mols": sf5_n,
            "sf5_cpu_s": round(sf5_cpu_s, 2),
            "sf5_gpu_s": round(sf5_gpu_s, 2),
            "groups": len(groups),
            "grp_s": grp_s,
            "crv2_s": cr_s,
            "crv2_inf_s": cr_inf_s,
        },
        "grid": grid,
    }


class AuditControlsCLI(CLISettings):
    ref_dir: Path = Field(default=REPO_ROOT / "data/prepared/class3-index-v1")
    specflux_dir: Path = Field(default=REPO_ROOT / "outputs/kaggle/specflux-w4-5fold/dataset")
    crv2_dir: Path = Field(default=REPO_ROOT / "outputs/kaggle/cleavage-ranker-v2-5fold/dataset")
    e180_only_path: Path = Field(
        default=REPO_ROOT / "outputs/kaggle/e305-fpmax-safe-5fold/out_v3/e180_only.json"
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
    per_delta_cos: int = Field(default=2, ge=1, le=8)
    per_delta_bern: int = Field(default=2, ge=1, le=8)
    prefilter_sf_delta: float = Field(default=-0.02)
    prefilter_sf_raw: float = Field(default=0.45)
    prefilter_d_bern: float = Field(default=-16.0)
    centroid_min_seeds: int = Field(default=4, ge=0)
    centroid_min_s98: int = Field(default=2, ge=0)
    centroid_min_w_inv: float = Field(default=0.90, ge=0.0)
    centroid_sf_raw_min: float = Field(default=0.90)
    report_tag: str = Field(default="v11")

    def cli_cmd(self) -> None:
        t_all = time.perf_counter()
        self.out.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        e180_only = set(json.loads(self.e180_only_path.read_text()))

        ref = pl.read_parquet(self.ref_dir / "reference.parquet")
        ref_f = np.load(self.ref_dir / "formulas.npy")
        ref_bits = np.load(self.ref_dir / "bits.npy")
        ref_off = np.load(self.ref_dir / "offsets.npy")
        ref_unmasked = FastRefIndex(
            ref_f,
            ref_bits,
            ref_off,
            ref["smiles"].to_list(),
            ref["ik14"].to_list(),
            ref["metric_key"].to_list(),
            set(),
        )
        rg_unmasked = RGroupIndex.load(self.rg_unm_path) if self.graft_quota > 0 else None
        sf_pred = SpecFluxPredictor.load(
            [self.specflux_dir / f"fold-{k}.pt" for k in range(5)], device=device, use_fp16=True
        )

        main_rep = _run_one_bench(
            "bench_main_450",
            REPO_ROOT / "outputs/experiments/team-merge/s98-bench-main",
            REPO_ROOT / "outputs/experiments/team-merge/bench-main",
            ref_unmasked,
            rg_unmasked,
            sf_pred,
            self.crv2_dir,
            e180_only,
            device,
            self,
        )
        ead_rep = _run_one_bench(
            "bench_ead_153",
            REPO_ROOT / "outputs/experiments/team-merge/s98-bench-ead",
            REPO_ROOT / "outputs/experiments/team-merge/bench-ead-confirm",
            ref_unmasked,
            rg_unmasked,
            sf_pred,
            self.crv2_dir,
            e180_only,
            device,
            self,
        )

        del sf_pred
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        report = {
            "report_tag": self.report_tag,
            "total_s": round(time.perf_counter() - t_all, 2),
            "bench_main_450": main_rep,
            "bench_ead_153": ead_rep,
        }
        out_path = self.out / f"control_audit_{self.report_tag}.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        for bname in ("bench_main_450", "bench_ead_153"):
            b = report[bname]
            print(f"\n=== {bname} (n={b['n_total']}, open={b['n_open']}, tz={b['n_tz']}) ===")
            print("timing:", b["timing"])
            for g in b["grid"]:
                if g["seat"] == 3:
                    ao = g["all_open"]
                    au = g["all_unfiltered"]
                    tz = g["tz_open"]
                    print(
                        f"  R3 tau={g['tau']:.2f} db>={g['d_bern_min']:+.0f} | "
                        f"all_open: {ao['fires']}f/{ao['ff']}ff ({ao['ff_per_100']}/100, {ao['by_rank']}, dMRR={ao['dmrr25']:+.5f}) | "
                        f"all_450_no_libgate: {au['fires']}f/{au['ff']}ff ({au['ff_per_100']}/100, {au['by_rank']}, dMRR={au['dmrr25']:+.5f}) | "
                        f"tz_open: {tz['fires']}f/{tz['ff']}ff"
                    )


if __name__ == "__main__":
    CliApp.run(AuditControlsCLI)
