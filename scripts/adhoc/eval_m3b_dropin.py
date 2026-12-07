from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl
from pydantic_settings import CliApp
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from scripts.adhoc.eval_merge import compare_pair, score_submission, summarize

RDLogger.DisableLog("rdApp.*")


class EvalM3bDropinArgs(CLISettings):
    model_config = describe("Evaluate M3b 5-fold ConditionedGlacier drop-in ablations against public ICE+GL")
    meta: Path = Path("outputs/experiments/team-merge/bench-main/metadata.parquet")
    pre_sub: Path
    ice_json: Path
    gl_pub_json: Path
    gl5_path: Path
    gl5_col: str = "entropy"
    gl5_label: str = "gl5"
    out_dir: Path


def _z(vals: list[float | None]) -> list[float]:
    ok = [v is not None and isinstance(v, (int, float)) and math.isfinite(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    n = len(xs)
    if n < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    if not sd > 0:
        return [0.0] * len(vals)
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]


def _clean(v: object) -> float | None:
    try:
        return float(v) if v is not None and math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def load_gl5_scores(path: Path, col: str) -> dict[str, dict[str, float | None]]:
    if path.suffix == ".json":
        return json.loads(path.read_text())
    df = pl.read_parquet(path)
    out: dict[str, dict[str, float | None]] = {}
    for r in df.iter_rows(named=True):
        mid = str(r["molecule_id"])
        val = float(r[col])
        bucket = out.setdefault(mid, {})
        bucket[str(r["smiles"])] = val
        mk = str(r.get("metric_key") or "")
        if mk:
            bucket[mk] = val
    return out


def _lookup(sc: dict[str, float | None], smi: str, kcache: dict[str, str | None]) -> float | None:
    if smi in sc:
        return sc[smi]
    if smi not in kcache:
        kcache[smi] = metric_key(smi)
    mk = kcache[smi]
    return sc.get(mk) if mk else None


def rerank_multi(
    smis: list[str],
    scores: list[float],
    formulas: list[str],
    score_dicts: list[dict[str, float | None]],
    lams: list[float],
    kcache: dict[str, str | None],
    top_n: int = 25,
    min_covered: int = 2,
    tie_eps: float = 1e-9,
    lock_r1: bool = False,
) -> list[int]:
    n = len(smis)
    order = list(range(n))
    use = [(sc, float(l)) for sc, l in zip(score_dicts, lams) if sc and l != 0.0]
    if n < 2 or not use:
        return order
    start = 1 if lock_r1 else 0
    m = min(int(top_n), n)
    groups: dict[str, list[int]] = {}
    for i in range(start, m):
        if formulas[i]:
            groups.setdefault(formulas[i], []).append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        cols = []
        for sc, lam in use:
            v = [_clean(_lookup(sc, smis[i], kcache)) for i in idx]
            cols.append((v, lam, sum(x is not None for x in v)))
        if not any(c >= max(2, min_covered) for _, _, c in cols):
            continue
        fused = _z([scores[i] for i in idx])
        n_act = 0
        for v, lam, c in cols:
            if c >= 2:
                zi = _z(v)
                fused = [a + lam * b for a, b in zip(fused, zi)]
                n_act += 1
        if n_act >= 2 and tie_eps > 0:
            fused = [round(x / tie_eps) for x in fused]
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return order


def formula_of(smi: str, cache: dict[str, str]) -> str:
    if smi not in cache:
        mol = Chem.MolFromSmiles(smi)
        cache[smi] = rdmd.CalcMolFormula(mol) if mol is not None else ""
    return cache[smi]


def build_variant(
    rows: list[tuple[str, list[str]]],
    formulas_by_mid: dict[str, list[str]],
    ice: dict[str, dict[str, float | None]],
    gl_pub: dict[str, dict[str, float | None]],
    gl5: dict[str, dict[str, float | None]],
    has_mh: dict[str, bool],
    kcache: dict[str, str | None],
    mode: str,
    out_csv: Path,
) -> Path:
    out_rows = []
    for mid, cands in rows:
        top25 = cands[:25]
        fms = formulas_by_mid[mid]
        base = [1.0 / (i + 1) for i in range(len(top25))]
        ic = ice.get(mid, {}) or {}
        gp = gl_pub.get(mid, {}) or {}
        g5 = gl5.get(mid, {}) or {}

        if mode == "pre_icegl":
            order = list(range(len(top25)))
        elif mode == "pub_ice_gl":
            order = rerank_multi(top25, base, fms, [ic, gp], [0.5, 0.5], kcache)
        elif mode == "ice_only":
            order = rerank_multi(top25, base, fms, [ic], [0.5], kcache)
        elif mode == "gl5_only_05":
            order = rerank_multi(top25, base, fms, [g5], [0.5], kcache)
        elif mode == "gl5_only_075":
            order = rerank_multi(top25, base, fms, [g5], [0.75], kcache)
        elif mode == "ice_gl5_05_05":
            order = rerank_multi(top25, base, fms, [ic, g5], [0.5, 0.5], kcache)
        elif mode == "ice_gl5_05_075":
            order = rerank_multi(top25, base, fms, [ic, g5], [0.5, 0.75], kcache)
        elif mode == "ice_gl5_05_10":
            order = rerank_multi(top25, base, fms, [ic, g5], [0.5, 1.0], kcache)
        elif mode == "ice_glpub_gl5_04_02_04":
            order = rerank_multi(top25, base, fms, [ic, gp, g5], [0.4, 0.2, 0.4], kcache)
        elif mode == "ice_glpub_gl5_05_025_05":
            order = rerank_multi(top25, base, fms, [ic, gp, g5], [0.5, 0.25, 0.5], kcache)
        elif mode == "ice_gl5_r2only_05_075":
            order = rerank_multi(top25, base, fms, [ic, g5], [0.5, 0.75], kcache, lock_r1=True)
        elif mode == "ice_gl5_nonmh_boost":
            lam_g5 = 0.5 if has_mh.get(mid, True) else 0.75
            order = rerank_multi(top25, base, fms, [ic, g5], [0.5, lam_g5], kcache)
        else:
            raise ValueError(mode)

        reordered = [top25[i] for i in order] + cands[25:]
        out_rows.append({"molecule_id": mid, "smiles": ";".join(reordered)})
    pl.DataFrame(out_rows).write_csv(out_csv)
    return out_csv


def main() -> None:
    args = CliApp.run(EvalM3bDropinArgs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = pl.read_parquet(args.meta)
    has_mh = {
        str(r["molecule_id"]): ("[M+H]+" in str(r["adducts"]))
        for r in meta.iter_rows(named=True)
    }

    sub = pl.read_csv(args.pre_sub, schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
    rows: list[tuple[str, list[str]]] = []
    fcache: dict[str, str] = {}
    formulas_by_mid: dict[str, list[str]] = {}
    for mid, raw in sub.select("molecule_id", "smiles").iter_rows():
        cands = [s for s in str(raw).split(";") if s]
        rows.append((str(mid), cands))
        formulas_by_mid[str(mid)] = [formula_of(s, fcache) for s in cands[:25]]

    ice = json.loads(args.ice_json.read_text()) if args.ice_json.is_file() else {}
    gl_pub = json.loads(args.gl_pub_json.read_text()) if args.gl_pub_json.is_file() else {}
    gl5 = load_gl5_scores(args.gl5_path, args.gl5_col)

    modes = [
        "pre_icegl",
        "pub_ice_gl",
        "ice_only",
        "gl5_only_05",
        "gl5_only_075",
        "ice_gl5_05_05",
        "ice_gl5_05_075",
        "ice_gl5_05_10",
        "ice_glpub_gl5_04_02_04",
        "ice_glpub_gl5_05_025_05",
        "ice_gl5_r2only_05_075",
        "ice_gl5_nonmh_boost",
    ]
    key_cache: dict[str, str | None] = {}
    dfs: dict[str, pl.DataFrame] = {}
    summaries: dict[str, dict] = {}
    for m in modes:
        csv_p = build_variant(
            rows,
            formulas_by_mid,
            ice,
            gl_pub,
            gl5,
            has_mh,
            key_cache,
            m,
            args.out_dir / f"{args.gl5_label}_{m}.csv",
        )
        dfs[m] = score_submission(meta, csv_p, key_cache)
        summaries[m] = summarize(dfs[m])

    base_df = dfs["pub_ice_gl"]
    report: dict[str, dict] = {}
    print(
        f"{'Variant':<26} {'All':>7} {'SZ195':>7} {'SZ-C2':>7} {'SZ-C3':>7} "
        f"{'Neg':>7} {'NoMH':>7} {'ExtL':>7} {'C1':>7} {'dSZ':>8} {'R1 W/L':>7} {'P(276>0)':>8}"
    )
    for m in modes:
        s = summaries[m]
        cmp = compare_pair(base_df, dfs[m]) if m != "pub_ice_gl" else None
        dsz = cmp["strict_zero_all"]["delta_mrr"] if cmp else 0.0
        wl = (
            f"{cmp['strict_zero_all']['r1_wins']}/{cmp['strict_zero_all']['r1_losses']}"
            if cmp
            else "-"
        )
        p276 = (
            min(
                cmp["shakeup_bootstrap"][k]["n276"]["p_gt0"]
                for k in cmp["shakeup_bootstrap"]
            )
            if cmp and cmp.get("shakeup_bootstrap")
            else 0.5
        )
        print(
            f"{m:<26} "
            f"{s['overall']['mrr25']:7.4f} "
            f"{s['strict_zero_all']['mrr25']:7.4f} "
            f"{s['strict_zero_class2']['mrr25']:7.4f} "
            f"{s['strict_zero_class3']['mrr25']:7.4f} "
            f"{s['strict_zero_has_neg']['mrr25']:7.4f} "
            f"{s['strict_zero_no_mh']['mrr25']:7.4f} "
            f"{s['by_stratum'].get('extlib_hit', {}).get('mrr25', 0.0):7.4f} "
            f"{s['by_stratum'].get('class1_timstof', {}).get('mrr25', 0.0):7.4f} "
            f"{dsz:+8.5f} {wl:>7} {p276:8.3f}"
        )
        report[m] = {"summary": s, "vs_pub_ice_gl": cmp}

    out_json = args.out_dir / f"report_{args.gl5_label}.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved report -> {out_json}")


if __name__ == "__main__":
    main()
