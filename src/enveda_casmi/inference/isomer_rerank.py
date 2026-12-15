import math
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rdmd

from enveda_casmi.chemistry import metric_key
from enveda_casmi.evaluation.metrics import MAX_GUESSES


def formula_of(smiles: str, cache: dict[str, str]) -> str:
    if smiles not in cache:
        mol = Chem.MolFromSmiles(smiles)
        cache[smiles] = rdmd.CalcMolFormula(mol) if mol is not None else ""
    return cache[smiles]


def key_of(smiles: str, cache: dict[str, str | None]) -> str | None:
    if smiles not in cache:
        cache[smiles] = metric_key(smiles)
    return cache[smiles]


def lookup_score(
    scores: dict[str, float | None],
    smiles: str,
    key_cache: dict[str, str | None],
) -> float | None:
    if smiles in scores:
        val = scores[smiles]
        return float(val) if val is not None and math.isfinite(float(val)) else None
    mk = key_of(smiles, key_cache)
    if mk and mk in scores:
        val = scores[mk]
        return float(val) if val is not None and math.isfinite(float(val)) else None
    return None


def standardized_guarded(values: list[float | None], tau: float = 0.03) -> list[float]:
    ok = [v is not None and math.isfinite(float(v)) for v in values]
    xs = [float(v) for v, flag in zip(values, ok) if flag]
    if len(xs) < 2:
        return [0.0] * len(values)
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
    if not sd > 0:
        return [0.0] * len(values)
    denom = max(sd, float(tau))
    return [((float(v) - mu) / denom) if flag else 0.0 for v, flag in zip(values, ok)]


def extract_s98_base_scores(
    scored_dir: Path,
    work_root: Path | None = None,
    n_units: int = 5,
    top_k_names: dict[str, list[str]] | None = None,
    key_cache: dict[str, str | None] | None = None,
) -> dict[str, dict]:
    unit_records: list[dict[str, dict]] = []
    for u in range(n_units):
        p = scored_dir / f"scored-{u}.parquet"
        if not p.is_file():
            continue
        df = pl.read_parquet(p)
        umap: dict[str, dict] = {}
        for mid, keys, smiles, scores, lse in df.select(
            "molecule_id", "keys", "smiles", "scores", "logsumexp"
        ).iter_rows():
            sc = np.asarray(scores, dtype=np.float64)
            if len(sc) == 0:
                continue
            mu = float(sc.mean())
            sd = max(float(sc.std(ddof=0)), 1e-6)
            floor_z = float((sc.min() - mu) / sd)
            floor_lp = float(sc.min() - float(lse))
            k_z: dict[str, float] = {}
            k_lp: dict[str, float] = {}
            for k, smi, s in zip(keys, smiles, sc, strict=True):
                kk = k if k else f"raw:{smi}"
                if kk not in k_z:
                    k_z[kk] = float((float(s) - mu) / sd)
                    k_lp[kk] = float(float(s) - float(lse))
            p1 = float(math.exp(float(sc[0]) - float(lse)))
            margin_z = float((float(sc[0]) - float(sc[1])) / sd) if len(sc) >= 2 else 0.0
            umap[str(mid)] = {
                "floor_z": floor_z,
                "floor_lp": floor_lp,
                "k_z": k_z,
                "k_lp": k_lp,
                "p1": p1,
                "margin_z": margin_z,
            }
        unit_records.append(umap)

    spectral_top_map: dict[str, float] = {}
    if work_root is not None:
        for u in range(n_units):
            sp_path = work_root / f"work-{u}" / "packs" / "joint" / "spectral-class2.parquet"
            if not sp_path.is_file():
                continue
            sp_df = pl.read_parquet(sp_path, columns=["molecule_id", "spectral_scores"])
            for mid, sc_list in sp_df.iter_rows():
                top = float(max(sc_list)) if sc_list else 0.0
                mid_s = str(mid)
                if top > spectral_top_map.get(mid_s, 0.0):
                    spectral_top_map[mid_s] = top

    all_mids = sorted({mid for umap in unit_records for mid in umap})
    kcache = key_cache if key_cache is not None else {}
    out: dict[str, dict] = {}
    for mid in all_mids:
        active_units = [umap[mid] for umap in unit_records if mid in umap]
        p1_mean = float(np.mean([u["p1"] for u in active_units])) if active_units else 0.0
        mz_mean = float(np.mean([u["margin_z"] for u in active_units])) if active_units else 0.0
        z_by_key: dict[str, float] = {}
        lp_by_key: dict[str, float] = {}
        all_keys = {k for u in active_units for k in u["k_z"]}
        if top_k_names and mid in top_k_names:
            for smi in top_k_names[mid]:
                mk = key_of(smi, kcache)
                if mk:
                    all_keys.add(mk)
        for k in all_keys:
            z_by_key[k] = float(
                np.mean([u["k_z"].get(k, u["floor_z"]) for u in active_units])
            )
            lp_by_key[k] = float(
                np.mean([u["k_lp"].get(k, u["floor_lp"]) for u in active_units])
            )
        out[mid] = {
            "spectral_top": spectral_top_map.get(mid, 0.0),
            "p1": p1_mean,
            "margin_z": mz_mean,
            "z": z_by_key,
            "logp": lp_by_key,
        }
    return out


def rerank_isomers(
    smiles: list[str],
    base_scores: list[float],
    formulas: list[str],
    terms: list[tuple[dict[str, float | None], float, float]],
    key_cache: dict[str, str | None],
    top_n: int = MAX_GUESSES,
    min_covered: int = 2,
    lock_r1: bool = False,
    base_tau: float = 0.0,
    covered_only: bool = False,
    tie_eps: float = 1e-9,
) -> list[int]:
    n = len(smiles)
    order = list(range(n))
    active = [(sc, float(w), float(tau)) for sc, w, tau in terms if sc and w != 0.0]
    if n < 2 or not active:
        return order
    start = 1 if lock_r1 else 0
    m = min(int(top_n), n)
    groups: dict[str, list[int]] = {}
    for idx in range(start, m):
        fm = formulas[idx]
        if fm:
            groups.setdefault(fm, []).append(idx)
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        raw_cols: list[tuple[list[float | None], float, float, int]] = []
        for sc, weight, tau in active:
            vals = [lookup_score(sc, smiles[i], key_cache) for i in idxs]
            cnt = sum(v is not None for v in vals)
            raw_cols.append((vals, weight, tau, cnt))
        if not any(cnt >= max(2, min_covered) for _, _, _, cnt in raw_cols):
            continue
        if covered_only:
            any_cov = [
                any(vals[pos] is not None for vals, _, _, cnt in raw_cols if cnt >= 2)
                for pos in range(len(idxs))
            ]
            work_pos = [pos for pos, flag in enumerate(any_cov) if flag]
            if len(work_pos) < 2:
                continue
        else:
            work_pos = list(range(len(idxs)))
        sub_idxs = [idxs[pos] for pos in work_pos]
        fused = standardized_guarded([base_scores[i] for i in sub_idxs], base_tau)
        n_terms = 0
        for vals, weight, tau, cnt in raw_cols:
            if cnt < 2:
                continue
            sub_vals = [vals[pos] for pos in work_pos]
            if sum(v is not None for v in sub_vals) < 2:
                continue
            z_vals = standardized_guarded(sub_vals, tau)
            fused = [a + weight * b for a, b in zip(fused, z_vals)]
            n_terms += 1
        if n_terms >= 2 and tie_eps > 0:
            fused = [round(x / tie_eps) for x in fused]
        sorted_sub = [
            sub_idxs[k]
            for k in sorted(range(len(sub_idxs)), key=lambda k: (-fused[k], k))
        ]
        for slot, src in zip(sub_idxs, sorted_sub):
            order[slot] = src
    return order
