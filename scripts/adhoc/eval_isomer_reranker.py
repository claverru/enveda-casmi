import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.evaluation.metrics import MAX_GUESSES, parse_guesses, reciprocal_rank
from enveda_casmi.inference.isomer_rerank import (
    extract_s98_base_scores,
    formula_of,
    lookup_score,
    rerank_isomers,
)
from scripts.adhoc.eval_merge import (
    DEFAULT_KEY_CACHE_PATH,
    _warm_key_cache,
    compare_pair,
    score_submission,
    summarize,
)

RDLogger.DisableLog("rdApp.*")


def _load_sub(path: Path) -> dict[str, list[str]]:
    df = pl.read_csv(path, schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
    return {
        str(mid): parse_guesses(s or "")[:MAX_GUESSES]
        for mid, s in df.select("molecule_id", "smiles").iter_rows()
    }


def _load_parquet_scores(path: Path, cols: list[str]) -> dict[str, dict[str, dict[str, float | None]]]:
    df = pl.read_parquet(path)
    out: dict[str, dict[str, dict[str, float | None]]] = {c: {} for c in cols}
    for r in df.iter_rows(named=True):
        mid = str(r["molecule_id"])
        smi = str(r["smiles"])
        mk = str(r.get("metric_key") or "")
        for c in cols:
            v = r.get(c)
            fv = float(v) if v is not None and math.isfinite(float(v)) else None
            bucket = out[c].setdefault(mid, {})
            bucket[smi] = fv
            if mk:
                bucket[mk] = fv
    return out


def _load_json_scores(path: Path) -> dict[str, dict[str, float | None]]:
    raw = json.loads(path.read_text())
    out: dict[str, dict[str, float | None]] = {}
    for mid, kv in raw.items():
        bucket: dict[str, float | None] = {}
        for k, v in kv.items():
            try:
                fv = float(v)
                bucket[str(k)] = fv if math.isfinite(fv) else None
            except (TypeError, ValueError):
                bucket[str(k)] = None
        out[str(mid)] = bucket
    return out


def _score_rows(
    meta: pl.DataFrame,
    guesses: dict[str, list[str]],
    key_cache: dict[str, str | None],
) -> pl.DataFrame:
    rows = []
    for r in meta.iter_rows(named=True):
        mid = str(r["molecule_id"])
        ans_key = r.get("metric_key_rdkit26") or key_cache.get(str(r["smiles"]))
        toks = guesses.get(mid, [])[:MAX_GUESSES]
        gkeys = [key_cache.get(t) for t in toks]
        non_null = [k for k in gkeys if k is not None]
        dup = len(non_null) - len(set(non_null))
        rr = reciprocal_rank(gkeys, ans_key) if ans_key else 0.0
        rank = round(1.0 / rr) if rr > 0 else 0
        rows.append(
            {
                "molecule_id": mid,
                "rr": rr,
                "hit1": int(rank == 1),
                "hit2": int(1 <= rank <= 2),
                "hit5": int(1 <= rank <= 5),
                "hit25": int(rank > 0),
                "rank": rank,
                "n_guesses": len(toks),
                "dup_keys": dup,
                "r1_key": gkeys[0] if gkeys else "",
            }
        )
    return meta.join(pl.DataFrame(rows), on="molecule_id", how="left")


def _mrr(df: pl.DataFrame) -> float:
    return round(float(df["rr"].mean()), 5) if df.height > 0 else 0.0


def _h1(df: pl.DataFrame) -> float:
    return round(float(df["hit1"].mean()), 5) if df.height > 0 else 0.0


def _main_slices(df: pl.DataFrame) -> dict[str, float]:
    tz = df.filter(pl.col("true_zero_leak"))
    coc = tz.filter(pl.col("coconut"))
    c1 = df.filter(pl.col("stratum") == "class1_timstof")
    ext = df.filter(pl.col("stratum") == "extlib_hit")
    c22 = df.filter(pl.col("library") == "casmi2022")
    mm2 = df.filter(pl.col("library") == "multims2-unseen")
    mb = df.filter(pl.col("library") == "massbank-2026-np")
    return {
        "All450": _mrr(df),
        "All_h1": _h1(df),
        "TZ175": _mrr(tz),
        "TZ_h1": _h1(tz),
        "Coc42": _mrr(coc),
        "CocP28": _mrr(coc.filter(pl.col("is_pos_only"))),
        "CocN14": _mrr(coc.filter(pl.col("has_neg"))),
        "HasNeg": _mrr(tz.filter(pl.col("has_neg"))),
        "NoMH": _mrr(tz.filter(~pl.col("adducts").str.contains("[M+H]+", literal=True))),
        "CASMI22": _mrr(c22),
        "CASMI22_TZ": _mrr(tz.filter(pl.col("library") == "casmi2022")),
        "MM2": _mrr(mm2),
        "MM2_TZ": _mrr(tz.filter(pl.col("library") == "multims2-unseen")),
        "MB_NP": _mrr(mb),
        "ExtL122": _mrr(ext),
        "C1_122": _mrr(c1),
        "C1Coc61": _mrr(c1.filter(pl.col("coconut"))),
    }


def _ead_slices(df: pl.DataFrame) -> dict[str, float]:
    tz = df.filter(pl.col("true_zero_leak"))
    c1 = df.filter(pl.col("stratum") == "class1_ead")
    return {
        "All153": _mrr(df),
        "All_h1": _h1(df),
        "TZ36": _mrr(tz),
        "TZ_h1": _h1(tz),
        "TZCoc": _mrr(tz.filter(pl.col("coconut"))),
        "TZHasNeg": _mrr(tz.filter(pl.col("has_neg"))),
        "C1_100": _mrr(c1),
        "C1Coc": _mrr(c1.filter(pl.col("coconut"))),
    }


def _should_lock(meta_s98: dict | None, mode: str) -> bool:
    if mode == "none":
        return False
    if mode == "always":
        return True
    if not meta_s98:
        return False
    sp = float(meta_s98.get("spectral_top", 0.0))
    p1 = float(meta_s98.get("p1", 0.0))
    mz = float(meta_s98.get("margin_z", 0.0))
    if mode == "spec90":
        return sp >= 0.90
    if mode == "spec90_or_p1_80":
        return sp >= 0.90 or p1 >= 0.80
    if mode == "spec90_or_mz25":
        return sp >= 0.90 or mz >= 2.5
    raise ValueError(f"Unknown lock_mode: {mode}")


def _base_scores_for(
    smis: list[str],
    base_mode: str,
    meta_s98: dict | None,
    kcache: dict[str, str | None],
) -> list[float]:
    if base_mode == "rank_rr" or not meta_s98:
        return [1.0 / (i + 1) for i in range(len(smis))]
    table_key = "z" if base_mode == "s98_z" else ("logp" if base_mode == "s98_logp" else base_mode)
    table = meta_s98[table_key]
    vals: list[float] = []
    floor_v = min(table.values()) if table else -10.0
    for i, smi in enumerate(smis):
        mk = kcache.get(smi) or f"raw:{smi}"
        v = table.get(mk)
        if v is None:
            v = floor_v - 1e-3 * (i + 1)
        vals.append(float(v))
    return vals


def _run_rerank(
    guesses: dict[str, list[str]],
    base_mode: str,
    lock_mode: str,
    base_tau: float,
    terms_cfg: list[tuple[dict[str, dict[str, float | None]], float, float]],
    s98_meta: dict[str, dict] | None,
    fcache: dict[str, str],
    kcache: dict[str, str | None],
    covered_only: bool = False,
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for mid, smis in guesses.items():
        if len(smis) < 2:
            out[mid] = list(smis)
            continue
        m_info = s98_meta.get(mid) if s98_meta else None
        lock_r1 = _should_lock(m_info, lock_mode)
        b_scores = _base_scores_for(smis, base_mode, m_info, kcache)
        forms = [fcache.get(s, "") for s in smis]
        mol_terms = [
            (sc_map.get(mid, {}), float(w), float(tau))
            for sc_map, w, tau in terms_cfg
        ]
        order = rerank_isomers(
            smis,
            b_scores,
            forms,
            mol_terms,
            kcache,
            top_n=MAX_GUESSES,
            min_covered=2,
            lock_r1=lock_r1,
            base_tau=base_tau,
            covered_only=covered_only,
        )
        out[mid] = [smis[i] for i in order]
    return out


def _diagnostics(
    meta: pl.DataFrame,
    guesses: dict[str, list[str]],
    s98_meta: dict[str, dict] | None,
    sources: dict[str, dict[str, dict[str, float | None]]],
    fcache: dict[str, str],
    kcache: dict[str, str | None],
) -> dict:
    tz_mids = set(meta.filter(pl.col("true_zero_leak"))["molecule_id"].cast(pl.String).to_list())
    c22_mids = set(meta.filter(pl.col("library") == "casmi2022")["molecule_id"].cast(pl.String).to_list())
    mm2_mids = set(meta.filter(pl.col("library") == "multims2-unseen")["molecule_id"].cast(pl.String).to_list())
    neg_mids = set(meta.filter(pl.col("has_neg"))["molecule_id"].cast(pl.String).to_list())
    nomh_mids = set(
        meta.filter(~pl.col("adducts").str.contains("[M+H]+", literal=True))["molecule_id"].cast(pl.String).to_list()
    )

    cov = {name: {"all": [0, 0], "tz": [0, 0], "has_neg": [0, 0], "no_mh": [0, 0]} for name in sources}
    multi_iso_mols = 0
    multi_iso_cands = 0
    pairs: dict[str, dict[tuple[str, str], list[tuple[float, float]]]] = {
        sl: {} for sl in ("all", "tz", "casmi22", "mm2")
    }
    src_names = (["s98_z"] if s98_meta else []) + list(sources.keys())

    for r in meta.iter_rows(named=True):
        mid = str(r["molecule_id"])
        smis = guesses.get(mid, [])[:MAX_GUESSES]
        if not smis:
            continue
        forms = [fcache.get(s, "") for s in smis]
        groups: dict[str, list[int]] = {}
        for idx, fm in enumerate(forms):
            if fm:
                groups.setdefault(fm, []).append(idx)
        has_multi = any(len(v) >= 2 for v in groups.values())
        if has_multi:
            multi_iso_mols += 1
        for idxs in groups.values():
            if len(idxs) < 2:
                continue
            multi_iso_cands += len(idxs)
            vals_by_src: dict[str, list[float | None]] = {}
            if s98_meta:
                vals_by_src["s98_z"] = _base_scores_for([smis[i] for i in idxs], "s98_z", s98_meta.get(mid), kcache)
            for sname, smap in sources.items():
                mb = smap.get(mid, {})
                vs = [lookup_score(mb, smis[i], kcache) for i in idxs]
                vals_by_src[sname] = vs
                cov[sname]["all"][0] += sum(v is not None for v in vs)
                cov[sname]["all"][1] += len(vs)
                if mid in tz_mids:
                    cov[sname]["tz"][0] += sum(v is not None for v in vs)
                    cov[sname]["tz"][1] += len(vs)
                if mid in neg_mids:
                    cov[sname]["has_neg"][0] += sum(v is not None for v in vs)
                    cov[sname]["has_neg"][1] += len(vs)
                if mid in nomh_mids:
                    cov[sname]["no_mh"][0] += sum(v is not None for v in vs)
                    cov[sname]["no_mh"][1] += len(vs)

            for i_a, na in enumerate(src_names):
                va = vals_by_src[na]
                for nb in src_names[i_a + 1 :]:
                    vb = vals_by_src[nb]
                    both = [(float(a), float(b)) for a, b in zip(va, vb) if a is not None and b is not None]
                    if len(both) < 2:
                        continue
                    ma = sum(x for x, _ in both) / len(both)
                    mb_v = sum(y for _, y in both) / len(both)
                    sa = math.sqrt(sum((x - ma) ** 2 for x, _ in both) / (len(both) - 1))
                    sb = math.sqrt(sum((y - mb_v) ** 2 for _, y in both) / (len(both) - 1))
                    if sa <= 1e-12 or sb <= 1e-12:
                        continue
                    za = [(x - ma) / sa for x, _ in both]
                    zb = [(y - mb_v) / sb for _, y in both]
                    for sl, flag in (
                        ("all", True),
                        ("tz", mid in tz_mids),
                        ("casmi22", mid in c22_mids),
                        ("mm2", mid in mm2_mids),
                    ):
                        if flag:
                            pairs[sl].setdefault((na, nb), []).extend(zip(za, zb))

    cov_pct = {
        sname: {
            sl: round(c[0] / c[1], 4) if c[1] > 0 else 0.0
            for sl, c in sl_map.items()
        }
        for sname, sl_map in cov.items()
    }
    corr = {}
    for sl, pmap in pairs.items():
        corr[sl] = {}
        for (na, nb), pts in pmap.items():
            xs = np.array([p[0] for p in pts], dtype=np.float64)
            ys = np.array([p[1] for p in pts], dtype=np.float64)
            cval = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else 0.0
            corr[sl][f"{na}_vs_{nb}"] = {"n_pairs": len(xs), "r": round(cval, 4)}

    locks = {}
    if s98_meta:
        for st_name, mset in (
            ("all", set(meta["molecule_id"].cast(pl.String).to_list())),
            ("tz", tz_mids),
            ("extlib", set(meta.filter(pl.col("stratum") == "extlib_hit")["molecule_id"].cast(pl.String).to_list())),
            (
                "c1",
                set(
                    meta.filter(pl.col("stratum").is_in(["class1_timstof", "class1_ead"]))["molecule_id"]
                    .cast(pl.String)
                    .to_list()
                ),
            ),
        ):
            if not mset:
                continue
            locks[st_name] = {
                lm: round(sum(_should_lock(s98_meta.get(m), lm) for m in mset) / len(mset), 4)
                for lm in ("spec90", "spec90_or_p1_80", "spec90_or_mz25")
            }

    return {
        "n_mols": meta.height,
        "multi_iso_mols": multi_iso_mols,
        "multi_iso_cands": multi_iso_cands,
        "coverage": cov_pct,
        "within_formula_corr": corr,
        "s98_lock_rates": locks,
    }


def _eval_config(
    label: str,
    meta: pl.DataFrame,
    base_df: pl.DataFrame,
    cand_guesses: dict[str, list[str]],
    kcache: dict[str, str | None],
    is_ead: bool,
    n_boot: int = 5000,
) -> tuple[dict, pl.DataFrame]:
    cand_df = _score_rows(meta, cand_guesses, kcache)
    sl = _ead_slices(cand_df) if is_ead else _main_slices(cand_df)
    bsl = _ead_slices(base_df) if is_ead else _main_slices(base_df)
    cmp = compare_pair(base_df, cand_df, n_boot=n_boot)
    k_all = "All153" if is_ead else "All450"
    k_tz = "TZ36" if is_ead else "TZ175"
    rec = {
        "label": label,
        "slices": sl,
        "delta": {
            "All": round(sl[k_all] - bsl[k_all], 5),
            "TZ": round(sl[k_tz] - bsl[k_tz], 5),
            **({"C1": round(sl["C1_122"] - bsl["C1_122"], 5), "ExtL": round(sl["ExtL122"] - bsl["ExtL122"], 5)} if not is_ead else {"C1": round(sl["C1_100"] - bsl["C1_100"], 5)}),
        },
        "overall": cmp["overall"],
        "strict_zero": cmp["strict_zero_all"],
        "strict_zero_no_mh": cmp["strict_zero_no_mh"],
        "shakeup_276_mid": cmp.get("shakeup_bootstrap", {}).get("mix_a_mid_20_35_45", {}).get("n276", {}),
    }
    return rec, cand_df


def _write_sub(path: Path, order_mids: list[str], guesses: dict[str, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"molecule_id": m, "smiles": ";".join(guesses.get(m, []))} for m in order_mids]
    pl.DataFrame(rows).write_csv(path)


class EvalIsomerRerankerCLI(CLISettings):
    model_config = describe("Evaluate same-formula ICEBERG + FIORA top-25 reranker on S98 and team-merge proxies")

    work_dir: Path = Field(default=Path("outputs/experiments/forward-rerank-v2"))
    n_boot: int = Field(default=2000)

    def cli_cmd(self) -> None:
        ice_main_p = self.work_dir / "iceberg_scores_main.parquet"
        ice_ead_p = self.work_dir / "iceberg_scores_ead.parquet"
        fiora_main_p = self.work_dir / "fiora_scores_main.parquet"
        fiora_ead_p = self.work_dir / "fiora_scores_ead.parquet"

        meta_main = pl.read_parquet("outputs/experiments/team-merge/bench-main/metadata.parquet")
        meta_ead = pl.read_parquet("outputs/experiments/team-merge/bench-ead-confirm/metadata.parquet")

        s98_main_g = _load_sub(Path("outputs/experiments/team-merge/s98-bench-main/submission-s98.csv"))
        s98_ead_g = _load_sub(Path("outputs/experiments/team-merge/s98-bench-ead/submission-s98.csv"))
        pre_main_g = _load_sub(Path("outputs/teammate-kaggle/bench-main-root/working/submission_pre_icegl2.csv"))
        pre_ead_g = _load_sub(Path("outputs/teammate-kaggle/bench-ead-confirm-root/working/submission_pre_icegl2.csv"))
        cb_main_g = _load_sub(Path("outputs/experiments/team-merge/m3b-plus-s98/2_m3b.csv"))
        cb_ead_g = _load_sub(Path("outputs/experiments/team-merge/gate4-ead-results/cand_b_m3b_rrf.csv"))
        cc_main_g = _load_sub(Path("outputs/experiments/team-merge/m3b-plus-s98/8_m3b.csv"))
        cc_ead_g = _load_sub(Path("outputs/experiments/team-merge/gate4-ead-results/cand_c_m3b_triple_lock.csv"))

        kcache: dict[str, str | None] = {}
        all_smis: set[str] = set()
        for dfm in (meta_main, meta_ead):
            for r in dfm.iter_rows(named=True):
                if not r.get("metric_key_rdkit26"):
                    all_smis.add(str(r["smiles"]))
        for gmap in (s98_main_g, s98_ead_g, pre_main_g, pre_ead_g, cb_main_g, cb_ead_g, cc_main_g, cc_ead_g):
            for lst in gmap.values():
                all_smis.update(lst)
        _warm_key_cache(all_smis, kcache, DEFAULT_KEY_CACHE_PATH)
        fcache: dict[str, str] = {}
        for s in all_smis:
            formula_of(s, fcache)

        s98_main_meta = extract_s98_base_scores(
            Path("outputs/experiments/team-merge/s98-bench-main/scored"),
            Path("outputs/experiments/team-merge/s98-bench-main"),
            top_k_names=s98_main_g,
            key_cache=kcache,
        )
        s98_ead_meta = extract_s98_base_scores(
            Path("outputs/experiments/team-merge/s98-bench-ead/scored"),
            Path("outputs/experiments/team-merge/s98-bench-ead"),
            top_k_names=s98_ead_g,
            key_cache=kcache,
        )

        ice_cols = [
            "msg_mh_ent",
            "msg_mh_max_ent",
            "ft_all_ent",
            "ft_nomh_ent",
            "hybrid_spec_ent",
            "hybrid_mol_ent",
        ]
        fiora_cols = ["fiora_all_ent", "fiora_mh_ent", "fiora_neg_ent", "fiora_max_ent"]
        ice_main = _load_parquet_scores(ice_main_p, ice_cols)
        ice_ead = _load_parquet_scores(ice_ead_p, ice_cols)
        fiora_main = _load_parquet_scores(fiora_main_p, fiora_cols)
        fiora_ead = _load_parquet_scores(fiora_ead_p, fiora_cols)
        gl5_main = _load_parquet_scores(
            Path("outputs/experiments/team-merge/m3b/gl5_native.parquet"), ["entropy"]
        )["entropy"]
        gl5_ead = _load_parquet_scores(
            Path("outputs/experiments/team-merge/m3b/gl5_ead_native.parquet"), ["entropy"]
        )["entropy"]
        gl_pub_main = _load_json_scores(Path("outputs/teammate-kaggle/bench-main-root/working/gl_work/gl_out.json"))

        base_s98_main = _score_rows(meta_main, s98_main_g, kcache)
        base_s98_ead = _score_rows(meta_ead, s98_ead_g, kcache)
        base_pre_main = _score_rows(meta_main, pre_main_g, kcache)
        base_pre_ead = _score_rows(meta_ead, pre_ead_g, kcache)
        base_cb_main = _score_rows(meta_main, cb_main_g, kcache)
        base_cb_ead = _score_rows(meta_ead, cb_ead_g, kcache)
        base_cc_main = _score_rows(meta_main, cc_main_g, kcache)
        base_cc_ead = _score_rows(meta_ead, cc_ead_g, kcache)

        diag_main_s98 = _diagnostics(
            meta_main,
            s98_main_g,
            s98_main_meta,
            {
                "ice_msg": ice_main["msg_mh_ent"],
                "ice_hyb": ice_main["hybrid_spec_ent"],
                "ice_ft": ice_main["ft_all_ent"],
                "fiora_all": fiora_main["fiora_all_ent"],
                "gl5": gl5_main,
            },
            fcache,
            kcache,
        )
        diag_ead_s98 = _diagnostics(
            meta_ead,
            s98_ead_g,
            s98_ead_meta,
            {
                "ice_msg": ice_ead["msg_mh_ent"],
                "ice_hyb": ice_ead["hybrid_spec_ent"],
                "ice_ft": ice_ead["ft_all_ent"],
                "fiora_all": fiora_ead["fiora_all_ent"],
                "gl5": gl5_ead,
            },
            fcache,
            kcache,
        )
        print("Diagnostics done", flush=True)

        mech_ablations = []
        for base_mode in ("rank_rr", "s98_z", "s98_logp"):
            for lock_mode in ("none", "spec90", "spec90_or_p1_80", "spec90_or_mz25", "always"):
                for tau in (0.0, 0.02, 0.03, 0.05):
                    if base_mode != "s98_z" and (tau != 0.03 or lock_mode not in ("none", "spec90_or_p1_80")):
                        continue
                    t_cfg = [(ice_main["hybrid_spec_ent"], 0.30, tau), (fiora_main["fiora_all_ent"], 0.30, tau)]
                    g = _run_rerank(s98_main_g, base_mode, lock_mode, 0.0, t_cfg, s98_main_meta, fcache, kcache)
                    rec, _ = _eval_config(
                        f"mech_{base_mode}_{lock_mode}_tau{tau}", meta_main, base_s98_main, g, kcache, False, self.n_boot
                    )
                    mech_ablations.append(rec)
        print(f"Mech ablations done ({len(mech_ablations)})", flush=True)

        model_ablations = []
        for base_mode, lock_mode, tau in (
            ("s98_z", "spec90_or_p1_80", 0.03),
            ("s98_z", "spec90", 0.03),
            ("s98_z", "none", 0.03),
        ):
            for name, tlist in (
                ("ice_msg_only_025", [(ice_main["msg_mh_ent"], 0.25, tau)]),
                ("ice_msg_only_035", [(ice_main["msg_mh_ent"], 0.35, tau)]),
                ("ice_ft_only_035", [(ice_main["ft_all_ent"], 0.35, tau)]),
                ("ice_hyb_spec_020", [(ice_main["hybrid_spec_ent"], 0.20, tau)]),
                ("ice_hyb_spec_030", [(ice_main["hybrid_spec_ent"], 0.30, tau)]),
                ("ice_hyb_spec_040", [(ice_main["hybrid_spec_ent"], 0.40, tau)]),
                ("ice_hyb_spec_050", [(ice_main["hybrid_spec_ent"], 0.50, tau)]),
                ("ice_hyb_mol_030", [(ice_main["hybrid_mol_ent"], 0.30, tau)]),
                ("fiora_all_020", [(fiora_main["fiora_all_ent"], 0.20, tau)]),
                ("fiora_all_030", [(fiora_main["fiora_all_ent"], 0.30, tau)]),
                ("fiora_all_040", [(fiora_main["fiora_all_ent"], 0.40, tau)]),
                ("fiora_all_050", [(fiora_main["fiora_all_ent"], 0.50, tau)]),
                ("fiora_max_030", [(fiora_main["fiora_max_ent"], 0.30, tau)]),
                ("ice_msg_max_030", [(ice_main["msg_mh_max_ent"], 0.30, tau)]),
            ):
                g = _run_rerank(s98_main_g, base_mode, lock_mode, 0.0, tlist, s98_main_meta, fcache, kcache)
                rec, _ = _eval_config(
                    f"{name}__{lock_mode}", meta_main, base_s98_main, g, kcache, False, self.n_boot
                )
                model_ablations.append(rec)
        print(f"Model ablations done ({len(model_ablations)})", flush=True)

        grid_ablations = []
        for lock_mode in ("spec90_or_p1_80", "spec90", "none"):
            for w_ice in (0.15, 0.25, 0.35, 0.50):
                for w_fiora in (0.15, 0.25, 0.35, 0.50):
                    tlist = [(ice_main["hybrid_spec_ent"], w_ice, 0.03), (fiora_main["fiora_all_ent"], w_fiora, 0.03)]
                    g = _run_rerank(s98_main_g, "s98_z", lock_mode, 0.0, tlist, s98_main_meta, fcache, kcache)
                    rec, _ = _eval_config(
                        f"hyb{w_ice}_fiora{w_fiora}__{lock_mode}",
                        meta_main,
                        base_s98_main,
                        g,
                        kcache,
                        False,
                        self.n_boot,
                    )
                    rec["w_ice"] = w_ice
                    rec["w_fiora"] = w_fiora
                    rec["lock_mode"] = lock_mode
                    grid_ablations.append(rec)
        print(f"Grid ablations done ({len(grid_ablations)})", flush=True)
        for cov_flag in (True, False):
            tlist = [(ice_main["hybrid_spec_ent"], 0.25, 0.03), (fiora_main["fiora_all_ent"], 0.25, 0.03)]
            g = _run_rerank(
                s98_main_g, "s98_z", "spec90_or_p1_80", 0.0, tlist, s98_main_meta, fcache, kcache, covered_only=cov_flag
            )
            rec, _ = _eval_config(
                f"hyb0.25_fiora0.25_cov{int(cov_flag)}", meta_main, base_s98_main, g, kcache, False, self.n_boot
            )
            grid_ablations.append(rec)
        print(f"Grid ablations done ({len(grid_ablations)})", flush=True)

        def _score_key(r: dict) -> tuple[float, float]:
            s = r["slices"]
            return (0.5 * s["TZ175"] + 0.5 * s["Coc42"], s["All450"])

        best_p1 = max((r for r in grid_ablations if r.get("lock_mode") == "spec90_or_p1_80"), key=_score_key)
        best_s90 = max((r for r in grid_ablations if r.get("lock_mode") == "spec90"), key=_score_key)
        best_nolock = max((r for r in grid_ablations if r.get("lock_mode") == "none"), key=_score_key)

        frozen_specs = [
            ("ice_msg_only_035__spec90_or_p1_80", "s98_z", "spec90_or_p1_80", 0.03, [("msg_mh_ent", 0.35)]),
            ("ice_hyb_spec_035__spec90_or_p1_80", "s98_z", "spec90_or_p1_80", 0.03, [("hybrid_spec_ent", 0.35)]),
            ("ice_ft_only_035__spec90_or_p1_80", "s98_z", "spec90_or_p1_80", 0.03, [("ft_all_ent", 0.35)]),
            ("fiora_all_035__spec90_or_p1_80", "s98_z", "spec90_or_p1_80", 0.03, [("fiora_all_ent", 0.35)]),
            ("sym_025_025__spec90_or_p1_80", "s98_z", "spec90_or_p1_80", 0.03, [("hybrid_spec_ent", 0.25), ("fiora_all_ent", 0.25)]),
            ("sym_025_025__spec90", "s98_z", "spec90", 0.03, [("hybrid_spec_ent", 0.25), ("fiora_all_ent", 0.25)]),
            ("sym_025_025__none", "s98_z", "none", 0.03, [("hybrid_spec_ent", 0.25), ("fiora_all_ent", 0.25)]),
            (
                f"best_main_p1_{best_p1['w_ice']}_{best_p1['w_fiora']}",
                "s98_z",
                "spec90_or_p1_80",
                0.03,
                [("hybrid_spec_ent", best_p1["w_ice"]), ("fiora_all_ent", best_p1["w_fiora"])],
            ),
            (
                f"best_main_s90_{best_s90['w_ice']}_{best_s90['w_fiora']}",
                "s98_z",
                "spec90",
                0.03,
                [("hybrid_spec_ent", best_s90["w_ice"]), ("fiora_all_ent", best_s90["w_fiora"])],
            ),
            (
                f"best_main_nolock_{best_nolock['w_ice']}_{best_nolock['w_fiora']}",
                "s98_z",
                "none",
                0.03,
                [("hybrid_spec_ent", best_nolock["w_ice"]), ("fiora_all_ent", best_nolock["w_fiora"])],
            ),
            (
                "3way_msg_ft_fiora__spec90_or_p1_80",
                "s98_z",
                "spec90_or_p1_80",
                0.03,
                [("msg_mh_ent", 0.20), ("ft_all_ent", 0.20), ("fiora_all_ent", 0.25)],
            ),
        ]

        subs_dir = self.work_dir / "subs"
        mids_main = meta_main["molecule_id"].cast(pl.String).to_list()
        mids_ead = meta_ead["molecule_id"].cast(pl.String).to_list()
        ead_results = []
        main_frozen_summary = []
        all_main_scores = {**ice_main, **fiora_main}
        all_ead_scores = {**ice_ead, **fiora_ead}

        for name, bmode, lmode, tau, comp in frozen_specs:
            tm = [(all_main_scores[k], w, tau) for k, w in comp]
            te = [(all_ead_scores[k], w, tau) for k, w in comp]
            gm = _run_rerank(s98_main_g, bmode, lmode, 0.0, tm, s98_main_meta, fcache, kcache)
            ge = _run_rerank(s98_ead_g, bmode, lmode, 0.0, te, s98_ead_meta, fcache, kcache)
            rm, _ = _eval_config(name, meta_main, base_s98_main, gm, kcache, False, 10000)
            re, _ = _eval_config(name, meta_ead, base_s98_ead, ge, kcache, True, 10000)
            main_frozen_summary.append(rm)
            ead_results.append(re)
            pm = subs_dir / f"s98_main_{name}.csv"
            pe = subs_dir / f"s98_ead_{name}.csv"
            _write_sub(pm, mids_main, gm)
            _write_sub(pe, mids_ead, ge)
            chk_m = score_submission(meta_main, pm, kcache)
            chk_e = score_submission(meta_ead, pe, kcache)
            assert abs(_mrr(chk_m) - rm["slices"]["All450"]) < 1e-9
            assert abs(_mrr(chk_e) - re["slices"]["All153"]) < 1e-9

        proxy_results = []
        proxy_configs = [
            ("pre_main_gl5_075", pre_main_g, meta_main, base_pre_main, False, "none", None, [(gl5_main, 0.75, 0.0)]),
            ("pre_main_gl5_icehyb035", pre_main_g, meta_main, base_pre_main, False, "none", None, [(gl5_main, 0.75, 0.0), (ice_main["hybrid_spec_ent"], 0.35, 0.03)]),
            ("pre_main_gl5_fiora035", pre_main_g, meta_main, base_pre_main, False, "none", None, [(gl5_main, 0.75, 0.0), (fiora_main["fiora_all_ent"], 0.35, 0.03)]),
            ("pre_main_gl5_ice025_fiora025", pre_main_g, meta_main, base_pre_main, False, "none", None, [(gl5_main, 0.75, 0.0), (ice_main["hybrid_spec_ent"], 0.25, 0.03), (fiora_main["fiora_all_ent"], 0.25, 0.03)]),
            ("pre_main_glpub_ice025_fiora025", pre_main_g, meta_main, base_pre_main, False, "none", None, [(gl_pub_main, 0.75, 0.0), (ice_main["hybrid_spec_ent"], 0.25, 0.03), (fiora_main["fiora_all_ent"], 0.25, 0.03)]),
            ("pre_ead_gl5_075", pre_ead_g, meta_ead, base_pre_ead, True, "none", None, [(gl5_ead, 0.75, 0.0)]),
            ("pre_ead_gl5_icehyb035", pre_ead_g, meta_ead, base_pre_ead, True, "none", None, [(gl5_ead, 0.75, 0.0), (ice_ead["hybrid_spec_ent"], 0.35, 0.03)]),
            ("pre_ead_gl5_fiora035", pre_ead_g, meta_ead, base_pre_ead, True, "none", None, [(gl5_ead, 0.75, 0.0), (fiora_ead["fiora_all_ent"], 0.35, 0.03)]),
            ("pre_ead_gl5_ice025_fiora025", pre_ead_g, meta_ead, base_pre_ead, True, "none", None, [(gl5_ead, 0.75, 0.0), (ice_ead["hybrid_spec_ent"], 0.25, 0.03), (fiora_ead["fiora_all_ent"], 0.25, 0.03)]),
            ("candB_main_ice020_fiora020_spec90", cb_main_g, meta_main, base_cb_main, False, "spec90", s98_main_meta, [(ice_main["hybrid_spec_ent"], 0.20, 0.03), (fiora_main["fiora_all_ent"], 0.20, 0.03)]),
            ("candB_main_fiora025_spec90", cb_main_g, meta_main, base_cb_main, False, "spec90", s98_main_meta, [(fiora_main["fiora_all_ent"], 0.25, 0.03)]),
            ("candB_ead_ice020_fiora020_spec90", cb_ead_g, meta_ead, base_cb_ead, True, "spec90", s98_ead_meta, [(ice_ead["hybrid_spec_ent"], 0.20, 0.03), (fiora_ead["fiora_all_ent"], 0.20, 0.03)]),
            ("candB_ead_fiora025_spec90", cb_ead_g, meta_ead, base_cb_ead, True, "spec90", s98_ead_meta, [(fiora_ead["fiora_all_ent"], 0.25, 0.03)]),
            ("candC_main_ice020_fiora020_spec90", cc_main_g, meta_main, base_cc_main, False, "spec90", s98_main_meta, [(ice_main["hybrid_spec_ent"], 0.20, 0.03), (fiora_main["fiora_all_ent"], 0.20, 0.03)]),
            ("candC_main_fiora025_spec90", cc_main_g, meta_main, base_cc_main, False, "spec90", s98_main_meta, [(fiora_main["fiora_all_ent"], 0.25, 0.03)]),
            ("candC_ead_ice020_fiora020_spec90", cc_ead_g, meta_ead, base_cc_ead, True, "spec90", s98_ead_meta, [(ice_ead["hybrid_spec_ent"], 0.20, 0.03), (fiora_ead["fiora_all_ent"], 0.20, 0.03)]),
            ("candC_ead_fiora025_spec90", cc_ead_g, meta_ead, base_cc_ead, True, "spec90", s98_ead_meta, [(fiora_ead["fiora_all_ent"], 0.25, 0.03)]),
        ]
        for label, gg, mf, bdf, is_ead, lmode, smeta, tlist in proxy_configs:
            g = _run_rerank(gg, "rank_rr", lmode, 0.0, tlist, smeta, fcache, kcache)
            rec, _ = _eval_config(label, mf, bdf, g, kcache, is_ead, self.n_boot)
            proxy_results.append(rec)

        report = {
            "baselines": {
                "s98_main": _main_slices(base_s98_main),
                "s98_ead": _ead_slices(base_s98_ead),
                "pre_main": _main_slices(base_pre_main),
                "pre_ead": _ead_slices(base_pre_ead),
                "candB_main": _main_slices(base_cb_main),
                "candB_ead": _ead_slices(base_cb_ead),
                "candC_main": _main_slices(base_cc_main),
                "candC_ead": _ead_slices(base_cc_ead),
                "s98_main_summary": summarize(base_s98_main),
                "s98_ead_summary": summarize(base_s98_ead),
            },
            "diagnostics": {"main_s98": diag_main_s98, "ead_s98": diag_ead_s98},
            "mech_ablations_main": mech_ablations,
            "model_ablations_main": model_ablations,
            "grid_ablations_main": grid_ablations,
            "frozen_main": main_frozen_summary,
            "frozen_ead_gate4": ead_results,
            "team_merge_proxies": proxy_results,
        }
        out_json = self.work_dir / "report.json"
        out_json.write_text(json.dumps(report, indent=2))
        print(f"Wrote {out_json}", flush=True)
        print("S98 main baseline:", report["baselines"]["s98_main"])
        print("S98 ead  baseline:", report["baselines"]["s98_ead"])
        for label_grp, rows in (
            ("FROZEN MAIN", main_frozen_summary),
            ("FROZEN EAD GATE 4", ead_results),
            ("TEAM-MERGE PROXIES", proxy_results),
        ):
            print(f"\n=== {label_grp} ===")
            for r in rows:
                s = r["slices"]
                if "All450" in s:
                    print(
                        f"{r['label']:40s} All={s['All450']:.5f}({r['delta']['All']:+.5f}) "
                        f"TZ={s['TZ175']:.5f}({r['delta']['TZ']:+.5f}) Coc={s['Coc42']:.5f} "
                        f"C22={s['CASMI22']:.5f} MM2={s['MM2']:.5f} C1={s['C1_122']:.5f} "
                        f"R1={r['overall']['r1_wins']}/{r['overall']['r1_losses']}"
                    )
                else:
                    print(
                        f"{r['label']:40s} All={s['All153']:.5f}({r['delta']['All']:+.5f}) "
                        f"TZ={s['TZ36']:.5f}({r['delta']['TZ']:+.5f}) TZCoc={s['TZCoc']:.5f} "
                        f"C1={s['C1_100']:.5f} R1={r['overall']['r1_wins']}/{r['overall']['r1_losses']}"
                    )


if __name__ == "__main__":
    CliApp.run(EvalIsomerRerankerCLI)
