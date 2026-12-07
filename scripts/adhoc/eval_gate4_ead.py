from __future__ import annotations

import json
from pathlib import Path

import polars as pl
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc.eval_m3b_dropin import formula_of, load_gl5_scores, rerank_multi
from scripts.adhoc.eval_merge import compare_pair, score_submission
from scripts.adhoc.merge_engine import (
    DEFAULT_KEY_CACHE_PATH,
    _ik,
    load_glacier5,
    load_s98_units,
    load_sub_map,
    s98_delta_z,
    s98_molecule_summary,
)


class EvalGate4Args(CLISettings):
    model_config = describe("Run zero-tuning Gate 4 out-of-instrument EAD confirmation for frozen merge candidates A/B/C")
    bench: Path = Path("outputs/experiments/team-merge/bench-ead-confirm")
    proxy_work: Path = Path("outputs/teammate-kaggle/bench-ead-confirm-root/working")
    s98_dir: Path = Path("outputs/experiments/team-merge/s98-bench-ead")
    gl5_parquet: Path = Path("outputs/experiments/team-merge/m3b/gl5_ead_native.parquet")
    out_dir: Path = Path("outputs/experiments/team-merge/gate4-ead-results")


def main() -> None:
    args = CliApp.run(EvalGate4Args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = pl.read_parquet(args.bench / "metadata.parquet")
    w = args.proxy_work

    pre = pl.read_csv(w / "submission_pre_icegl2.csv", schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
    ice = json.loads((w / "ice_work/ice_out.json").read_text()) if (w / "ice_work/ice_out.json").is_file() else {}
    gl5_drop = load_gl5_scores(args.gl5_parquet, "entropy")
    gl5_map = load_glacier5(args.gl5_parquet)

    ev = pl.read_parquet(w / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
    libmax = dict(
        ev.with_columns(pl.col("molecule_id").cast(pl.String))
        .group_by("molecule_id")
        .agg(pl.col("library_max").max())
        .iter_rows()
    )
    ext_pre = load_sub_map(w / "submission_pre_apex_extlib.csv")
    ext_post = load_sub_map(w / "submission_pre_p5tail.csv")
    lm_s98 = load_sub_map(args.s98_dir / "submission-s98.csv")
    units = load_s98_units(args.s98_dir / "scored")

    kc: dict[str, str | None] = {}
    ik_cache: dict[str, str] = {}
    if DEFAULT_KEY_CACHE_PATH.is_file():
        for s, k in pl.read_parquet(DEFAULT_KEY_CACHE_PATH).select("smiles", "key").iter_rows():
            ik_cache[str(s)] = str(k) if k else f"raw:{str(s).strip()}"

    fcache: dict[str, str] = {}
    cand_a_rows = []
    for mid, raw in pre.select("molecule_id", "smiles").iter_rows():
        m = str(mid)
        cands = [s for s in str(raw).split(";") if s]
        t25 = cands[:25]
        fms = [formula_of(s, fcache) for s in t25]
        base = [1.0 / (i + 1) for i in range(len(t25))]
        ord_ = rerank_multi(t25, base, fms, [ice.get(m, {}) or {}, gl5_drop.get(m, {}) or {}], [0.5, 0.75], kc)
        cand_a_rows.append((m, ";".join([t25[i] for i in ord_] + cands[25:])))
    p_cand_a = args.out_dir / "cand_a_m3b.csv"
    pl.DataFrame(cand_a_rows, schema=["molecule_id", "smiles"], orient="row").write_csv(p_cand_a)
    lm_a = load_sub_map(p_cand_a)

    mids = meta["molecule_id"].to_list()
    has_neg_map = dict(meta.select("molecule_id", "has_neg").iter_rows())

    def build_s98_cand(mode: str, out_csv: Path) -> Path:
        out_rows = []
        for mid in mids:
            lt = lm_a.get(mid, [])
            ls = lm_s98.get(mid, [])
            lm = float(libmax.get(mid, 0.0) or 0.0)
            ep1, ep2 = ext_pre.get(mid, []), ext_post.get(mid, [])
            ext_moved = bool(ep1 and ep2 and _ik(ep1[0], ik_cache) != _ik(ep2[0], ik_cache))
            if (lm >= 0.825) or ext_moved or not ls or not lt:
                out_rows.append((mid, ";".join(lt[:25])))
                continue
            s_info = s98_molecule_summary(mid, units)
            t1_smi, t1_k = lt[0], _ik(lt[0], ik_cache)
            s1_smi, s1_k = s_info["top_smi"], s_info["top_key"]
            gmap = gl5_map.get(mid, {})
            ch_smi, ch_k = t1_smi, t1_k
            if mode == "triple_lock" and s1_k and s1_k != t1_k and s_info["c1"] >= 4:
                dz = s98_delta_z(mid, s1_k, t1_k, units)
                dgl = (gmap[s1_k] - gmap[t1_k]) if (s1_k in gmap and t1_k in gmap) else 0.0
                if dz > 1.5 and (bool(has_neg_map.get(mid, False)) or dgl > 0.02):
                    ch_smi, ch_k = s1_smi, s1_k
            sc: dict[str, float] = {}
            rep: dict[str, str] = {ch_k: ch_smi}
            for r, s in enumerate(lt, 1):
                k = _ik(s, ik_cache)
                rep.setdefault(k, s)
                sc[k] = sc.get(k, 0.0) + 1.0 / (2.0 + r)
            for r, s in enumerate(ls, 1):
                k = _ik(s, ik_cache)
                rep.setdefault(k, s)
                sc[k] = sc.get(k, 0.0) + 0.30 / (2.0 + r)
            fused = [ch_smi] + [rep[k] for k, _ in sorted(sc.items(), key=lambda x: -x[1]) if k != ch_k]
            fused = fused[:25]
            if mode == "triple_lock" and s_info["c1"] >= 4 and s1_k and s1_k != ch_k and len(fused) >= 2:
                f2_k = _ik(fused[1], ik_cache)
                if f2_k != s1_k and s1_k in gmap and f2_k in gmap and gmap[s1_k] >= gmap[f2_k] - 0.02:
                    fused = [fused[0], s1_smi] + [s for s in fused[1:] if _ik(s, ik_cache) != s1_k]
                    fused = fused[:25]
            out_rows.append((mid, ";".join(fused)))
        pl.DataFrame(out_rows, schema=["molecule_id", "smiles"], orient="row").write_csv(out_csv)
        return out_csv

    p_cand_b = build_s98_cand("rrf", args.out_dir / "cand_b_m3b_rrf.csv")
    p_cand_c = build_s98_cand("triple_lock", args.out_dir / "cand_c_m3b_triple_lock.csv")

    p_base = w / "submission.csv"
    p_pre = w / "submission_pre_icegl2.csv"
    p_s98 = args.s98_dir / "submission-s98.csv"

    df_base = score_submission(meta, p_base, kc)
    report: dict[str, dict] = {}
    print(f"{'Gate4 EAD Arm':<28} {'All153':>7} {'TZ36':>7} {'TZ_C2':>7} {'TZ_Coc':>7} {'C1_100':>7} {'dTZ36':>8} {'W/L(TZ)':>8} {'P_boot':>7} {'Dup':>4}")
    for name, path in [
        ("pre_icegl (Cell 54)", p_pre),
        ("0.516 baseline (Cell 55)", p_base),
        ("S98 solo (0.470)", p_s98),
        ("Cand A: M3b [0.5, 0.75]", p_cand_a),
        ("Cand B: M3b + S98 RRF(0.30)", p_cand_b),
        ("Cand C: M3b + Triple-Lock", p_cand_c),
    ]:
        df = score_submission(meta, path, kc)
        tz = df.filter(pl.col("true_zero_leak"))
        tz_c2 = tz.filter(pl.col("in_86m_pool_rdkit26"))
        tz_coc = tz.filter(pl.col("coconut"))
        c1 = df.filter(pl.col("stratum") == "class1_ead")
        cmp = compare_pair(df_base, df) if path != p_base else None
        dtz = cmp["strict_zero_all"]["delta_mrr"] if cmp else 0.0
        wl = f"{cmp['strict_zero_all']['r1_wins']}/{cmp['strict_zero_all']['r1_losses']}" if cmp else "-"
        pb = cmp["strict_zero_all"]["p_boot_gt0"] if cmp else 0.5
        print(
            f"{name:<28} {df['rr'].mean():7.4f} {tz['rr'].mean():7.4f} {tz_c2['rr'].mean():7.4f} "
            f"{tz_coc['rr'].mean() if tz_coc.height else 0.0:7.4f} {c1['rr'].mean():7.4f} "
            f"{dtz:+8.5f} {wl:>8} {pb:7.3f} {int(df['dup_keys'].sum()):4d}"
        )
        report[name] = {
            "all": round(float(df["rr"].mean()), 5),
            "tz36": round(float(tz["rr"].mean()), 5),
            "tz_c2": round(float(tz_c2["rr"].mean()), 5),
            "c1_100": round(float(c1["rr"].mean()), 5),
            "dup": int(df["dup_keys"].sum()),
            "vs_base": cmp,
        }
    (args.out_dir / "gate4_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved -> {args.out_dir / 'gate4_report.json'}")


if __name__ == "__main__":
    main()
