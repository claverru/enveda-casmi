import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from scipy.optimize import minimize

import enveda_casmi
from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.ranking.dataset import LIST_SIZE, NO_RANK, assemble, collate
from enveda_casmi.rl.env import GraphState, cleave_fast
from enveda_casmi.rl.model import amp_dtype

DEFAULT_SPECFLUX_CKPT = Path("outputs/kaggle/specflux-w4-5fold/dataset/fold-0.pt")
SPECFLUX_PKG_PATH = Path("../enveda-CASMI-specflux/src/enveda_casmi")

FEATURE_NAMES = ("v7", "fp_bern", "fp_cos", "exact", "prox", "motif", "specflux", "crv2")
FEATURE_SCALE_FLOORS = {
    "v7": 0.25,
    "fp_bern": 2.0,
    "fp_cos": 0.03,
    "exact": 0.5,
    "prox": 0.03,
    "motif": 0.03,
    "specflux": 0.05,
    "crv2": 0.25,
}


@dataclass
class ArchiveCandidate:
    state: GraphState
    stage1: float
    v7: float
    fp_bern: float
    exact: float
    prox: float
    motif: float
    origin: str = ""
    step: int = 0
    exp_int: float = 0.0
    parent_v7: float = 0.0
    parent_exp_int: float = 0.0
    n_seeds: int = 1
    fp_cos: float = 0.0


def load_specflux_predictor(
    ckpt_path: Path = DEFAULT_SPECFLUX_CKPT,
    device: torch.device | None = None,
):
    if SPECFLUX_PKG_PATH.exists() and str(SPECFLUX_PKG_PATH) not in enveda_casmi.__path__:
        enveda_casmi.__path__.append(str(SPECFLUX_PKG_PATH))
    from enveda_casmi.specflux.inference import SpecFluxPredictor

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return SpecFluxPredictor.load([ckpt_path], device=dev)


def spectra_dict_to_specflux_queries(sp: dict[str, np.ndarray]) -> list[dict]:
    adducts = sp["adducts"]
    energies = sp["energies"]
    precursors = sp["precursors"]
    mzs = sp["mzs"]
    ints = sp["intensities"]
    out: list[dict] = []
    for i in range(len(adducts)):
        a_id = int(adducts[i])
        if not (0 <= a_id < len(ADDUCTS)):
            continue
        add_str = ADDUCTS[a_id]
        mask = (mzs[i] > 0.0) & (ints[i] > 0.0)
        if not mask.any():
            continue
        e = float(energies[i])
        ce = [e] if e >= 0.0 else []
        out.append(
            {
                "adduct": add_str,
                "activation": "CID",
                "instrument": "",
                "timstof": False,
                "precursor_mz": float(precursors[i]),
                "mzs": mzs[i][mask].astype(np.float32),
                "intensities": ints[i][mask].astype(np.float32),
                "ce_steps": ce,
            }
        )
    return out


def load_specflux_queries_from_parquets(
    parquet_paths: tuple[Path, ...],
    source_ids: set[str],
) -> dict[str, list[dict]]:
    q_by_src: dict[str, list[dict]] = {}
    for p in parquet_paths:
        if not p.exists():
            continue
        missing = source_ids - set(q_by_src)
        if not missing:
            break
        sc = pl.scan_parquet(p)
        names = set(sc.collect_schema().names())
        cols = [
            c
            for c in (
                "molecule_id",
                "adduct",
                "precursor_mz",
                "instrument_type",
                "collision_energy_ev",
                "collision_energy_orig",
                "ms2_mzs",
                "ms2_normalized_intensities",
            )
            if c in names
        ]
        sub = (
            sc.select(cols)
            .with_columns(pl.col("molecule_id").cast(pl.String))
            .filter(pl.col("molecule_id").is_in(missing))
            .collect()
        )
        for row in sub.iter_rows(named=True):
            sid = row["molecule_id"]
            add = row.get("adduct")
            if not add:
                continue
            raw_mzs = row.get("ms2_mzs")
            raw_ints = row.get("ms2_normalized_intensities")
            if raw_mzs is None or raw_ints is None:
                continue
            mzs = np.asarray(raw_mzs, dtype=np.float32)
            ints = np.asarray(raw_ints, dtype=np.float32)
            if mzs.ndim != 1 or ints.ndim != 1 or len(mzs) == 0 or len(mzs) != len(ints):
                continue
            pmz = float(row.get("precursor_mz") or 0.0)
            inst = str(row.get("instrument_type") or "")
            ce_ev = row.get("collision_energy_ev") or []
            ce_orig = str(row.get("collision_energy_orig") or "")
            act = "EAD" if ("EAD" in ce_orig.upper() or "EAD" in inst.upper()) else "CID"
            q_by_src.setdefault(sid, []).append(
                {
                    "adduct": add,
                    "activation": act,
                    "instrument": inst,
                    "timstof": "tims" in inst.lower(),
                    "precursor_mz": pmz,
                    "mzs": mzs,
                    "intensities": ints,
                    "ce_steps": list(ce_ev),
                }
            )
    return q_by_src


def filter_plausible_top(
    ranked: list[ArchiveCandidate], scan_limit: int = 200
) -> list[ArchiveCandidate]:
    good: list[ArchiveCandidate] = []
    bad: list[ArchiveCandidate] = []
    for entry in ranked[:scan_limit]:
        mol = entry.state.to_rdkit_mol()
        if mol is not None and not implausible(mol):
            good.append(entry)
        else:
            bad.append(entry)
    return good + bad + ranked[scan_limit:]


@torch.no_grad()
def score_top_crv2(
    cr_model,
    cands: list[ArchiveCandidate],
    spectra: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray | None:
    if cr_model is None or len(cands) <= 1:
        return None
    n_maj = Counter(c.state.n for c in cands).most_common(1)[0][0]
    same_idx = [j for j, c in enumerate(cands) if c.state.n == n_maj][:LIST_SIZE]
    if len(same_idx) <= 1:
        return None
    clvs = [cleave_fast(cands[j].state.to_cleavage_graph()) for j in same_idx]
    item = assemble(clvs, spectra, 0, False, np.full(len(clvs), NO_RANK, np.int32))
    batch = {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in collate([item]).items()
    }
    with torch.amp.autocast(
        device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
    ):
        logits, _ = cr_model(batch)
    sub_sc = logits[0, : len(clvs)].float().cpu().numpy()
    out = np.full(len(cands), float(np.mean(sub_sc)), dtype=np.float32)
    for pos, j in enumerate(same_idx):
        out[j] = float(sub_sc[pos])
    return out


def score_top_specflux(
    sf_predictor,
    cands: list[ArchiveCandidate],
    sf_queries: list[dict] | None,
    batch_size: int = 128,
) -> np.ndarray | None:
    if sf_predictor is None or not sf_queries or len(cands) <= 1:
        return None
    smis: list[str] = []
    for c in cands:
        mol = c.state.to_rdkit_mol()
        smis.append(Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else "")
    raw, _ = sf_predictor.score_smiles_against_queries(
        smis, sf_queries, batch_size=batch_size
    )
    return np.asarray(raw, dtype=np.float32)


def _damped_z(vals: np.ndarray, floor: float) -> np.ndarray:
    if len(vals) <= 1:
        return np.zeros(len(vals), dtype=np.float32)
    v = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        finite = v[np.isfinite(v)]
        fill = float(np.mean(finite)) if len(finite) else 0.0
        v = np.where(np.isfinite(v), v, fill)
    var = float(np.var(v))
    if var <= 1e-12:
        return np.zeros(len(vals), dtype=np.float32)
    denom = float(np.sqrt(var + floor * floor))
    z = (v - float(np.mean(v))) / denom
    return np.clip(z, -4.0, 4.0).astype(np.float32)


def build_stage2_features(
    cands: list[ArchiveCandidate],
    sf_raw: np.ndarray | None,
    cr_raw: np.ndarray | None,
    has_fp: bool = True,
    has_motif: bool = True,
    scale_floors: dict[str, float] | None = None,
) -> np.ndarray:
    k = len(cands)
    floors = scale_floors if scale_floors is not None else FEATURE_SCALE_FLOORS
    x = np.zeros((k, len(FEATURE_NAMES)), dtype=np.float32)
    if k <= 1:
        return x
    raw_cols = {
        "v7": np.array([c.v7 for c in cands], dtype=np.float32),
        "fp_bern": (
            np.array([c.fp_bern for c in cands], dtype=np.float32)
            if has_fp
            else np.zeros(k, dtype=np.float32)
        ),
        "fp_cos": (
            np.array([c.fp_cos for c in cands], dtype=np.float32)
            if has_fp
            else np.zeros(k, dtype=np.float32)
        ),
        "exact": np.array([c.exact for c in cands], dtype=np.float32),
        "prox": np.array([c.prox for c in cands], dtype=np.float32),
        "motif": (
            np.array([c.motif for c in cands], dtype=np.float32)
            if has_motif
            else np.zeros(k, dtype=np.float32)
        ),
        "specflux": (
            sf_raw.astype(np.float32)
            if sf_raw is not None
            else np.zeros(k, dtype=np.float32)
        ),
        "crv2": (
            cr_raw.astype(np.float32)
            if cr_raw is not None
            else np.zeros(k, dtype=np.float32)
        ),
    }
    for j, name in enumerate(FEATURE_NAMES):
        x[:, j] = _damped_z(raw_cols[name], float(floors.get(name, 0.25)))
    return x


def weights_dict_to_vec(weights: dict[str, float]) -> np.ndarray:
    return np.array([float(weights.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float32)


def rerank_candidates_stage2(
    cands: list[ArchiveCandidate],
    spectra: dict[str, np.ndarray],
    device: torch.device,
    weights: dict[str, float] | None = None,
    sf_predictor=None,
    sf_queries: list[dict] | None = None,
    cr_model=None,
    has_fp: bool = True,
    has_motif: bool = True,
    scale_floors: dict[str, float] | None = None,
    top_k: int = 25,
    sf_top_k: int = 64,
) -> tuple[list[ArchiveCandidate], np.ndarray]:
    if len(cands) <= 1:
        return cands, np.zeros((len(cands), len(FEATURE_NAMES)), dtype=np.float32)
    pool_k = min(len(cands), max(top_k, sf_top_k if sf_predictor is not None else top_k))
    if pool_k < len(cands) and sf_predictor is not None:
        n_all = len(cands)
        sel_set: set[int] = set()
        pool_idx: list[int] = []
        plaus_cache: dict[int, bool] = {}

        def _is_ok(j: int) -> bool:
            ok = plaus_cache.get(j)
            if ok is None:
                mol = cands[j].state.to_rdkit_mol()
                ok = mol is not None and not implausible(mol)
                plaus_cache[j] = ok
            return ok

        def _take_indices(idxs: list[int], limit: int, check_plaus: bool = False) -> None:
            got = 0
            for j in idxs:
                if got >= limit or len(pool_idx) >= pool_k:
                    break
                if j in sel_set:
                    continue
                if check_plaus and not _is_ok(j):
                    continue
                sel_set.add(j)
                pool_idx.append(j)
                got += 1

        n_base = max(top_k, pool_k // 2)
        _take_indices(list(range(n_all)), n_base, check_plaus=True)
        rem_b = max(0, pool_k - len(pool_idx))
        if rem_b > 0:
            has_ns = any(c.n_seeds > 1 for c in cands)
            if has_ns:
                q_ns = max(1, rem_b // 4)
                q_v7 = max(1, rem_b // 4)
                q_fb = max(1, rem_b // 4)
                q_ex = max(1, rem_b - q_ns - q_v7 - q_fb)
                by_ns = np.argsort([-c.n_seeds for c in cands], kind="stable").tolist()
                _take_indices(by_ns, q_ns, check_plaus=True)
            else:
                q_v7 = max(1, rem_b // 3)
                q_fb = max(1, rem_b // 3)
                q_ex = max(1, rem_b - q_v7 - q_fb)
            by_v7 = np.argsort([-c.v7 for c in cands], kind="stable").tolist()
            by_fb = np.argsort([-c.fp_bern for c in cands], kind="stable").tolist()
            by_ex = np.argsort([-c.exact for c in cands], kind="stable").tolist()
            _take_indices(by_v7, q_v7, check_plaus=True)
            _take_indices(by_fb, q_fb, check_plaus=True)
            _take_indices(by_ex, q_ex, check_plaus=True)
            _take_indices(list(range(n_all)), pool_k - len(pool_idx), check_plaus=True)
            if len(pool_idx) < pool_k:
                _take_indices(list(range(n_all)), pool_k - len(pool_idx), check_plaus=False)
        pool = [cands[j] for j in pool_idx]
        rest_cands = [cands[j] for j in range(n_all) if j not in sel_set]
    else:
        pool = cands[:pool_k]
        rest_cands = cands[pool_k:]
    sf_pool = score_top_specflux(sf_predictor, pool, sf_queries)
    if len(pool) > top_k and sf_pool is not None and weights is not None:
        x_pre = build_stage2_features(
            pool,
            sf_raw=sf_pool,
            cr_raw=None,
            has_fp=has_fp,
            has_motif=has_motif,
            scale_floors=scale_floors,
        )
        w_vec_pre = weights_dict_to_vec(weights).copy()
        w_vec_pre[FEATURE_NAMES.index("crv2")] = 0.0
        pre_order = np.argsort(-(x_pre @ w_vec_pre), kind="stable").tolist()
        sel_idx = pre_order[:top_k]
        rem_idx = pre_order[top_k:]
        top = [pool[j] for j in sel_idx]
        sf_raw = sf_pool[sel_idx]
        tail_pool = [pool[j] for j in rem_idx]
    else:
        top = pool[:top_k]
        sf_raw = sf_pool[:top_k] if sf_pool is not None else None
        tail_pool = pool[top_k:]
    cr_raw = score_top_crv2(cr_model, top, spectra, device)
    x = build_stage2_features(
        top,
        sf_raw=sf_raw,
        cr_raw=cr_raw,
        has_fp=has_fp,
        has_motif=has_motif,
        scale_floors=scale_floors,
    )
    if weights is None:
        return cands, x
    w_vec = weights_dict_to_vec(weights)
    scores = x @ w_vec
    order = np.argsort(-scores, kind="stable")
    return [top[j] for j in order.tolist()] + tail_pool + rest_cands, x


def _fit_weights_subset(
    mats: list[np.ndarray],
    masks: list[np.ndarray],
    l2: float,
) -> np.ndarray:
    d = len(FEATURE_NAMES)
    active = [
        (m.astype(np.float64), mk.astype(bool))
        for m, mk in zip(mats, masks, strict=True)
        if len(m) >= 2 and 0 < int(mk.sum()) < len(mk)
    ]
    if not active:
        return np.ones(d, dtype=np.float64) / float(d)
    inv_n = 1.0 / float(len(active))

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        loss = 0.5 * l2 * float(np.dot(w, w))
        grad = l2 * w.copy()
        for x, pos in active:
            s = x @ w
            s_max = float(np.max(s))
            exp_all = np.exp(s - s_max)
            sum_all = float(np.sum(exp_all))
            lse_all = s_max + float(np.log(sum_all))
            p_all = exp_all / sum_all

            s_pos = s[pos]
            sp_max = float(np.max(s_pos))
            exp_pos = np.exp(s_pos - sp_max)
            sum_pos = float(np.sum(exp_pos))
            lse_pos = sp_max + float(np.log(sum_pos))
            p_pos = np.zeros_like(p_all)
            p_pos[pos] = exp_pos / sum_pos

            loss += inv_n * (lse_all - lse_pos)
            grad += inv_n * (x.T @ (p_all - p_pos))
        return loss, grad

    w0 = np.full(d, 0.5, dtype=np.float64)
    active_col = np.zeros(d, dtype=bool)
    for x, _ in active:
        active_col |= np.any(np.abs(x) > 1e-12, axis=0)
    bounds = [(0.0, 10.0) if active_col[j] else (0.0, 0.0) for j in range(d)]
    w0 = np.where(active_col, w0, 0.0)
    res = minimize(
        obj_and_grad,
        w0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
    )
    return np.where(active_col, res.x, 0.0)


def _eval_rank_metrics(
    mats: list[np.ndarray],
    masks: list[np.ndarray],
    scores_list: list[np.ndarray],
) -> tuple[float, float]:
    n = len(mats)
    h1 = 0
    h5 = 0
    for mk, sc in zip(masks, scores_list, strict=True):
        if len(mk) == 0 or not mk.any():
            continue
        order = np.argsort(-sc, kind="stable")
        if mk[order[0]]:
            h1 += 1
        if mk[order[:5]].any():
            h5 += 1
    den = max(1, n)
    return h1 / den, h5 / den


def fit_stage2_weights(
    feature_mats: list[np.ndarray],
    hit_masks: list[np.ndarray],
    stage1_scores: list[np.ndarray],
    group_ids: list[int] | None = None,
    l2: float = 0.25,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    n = len(feature_mats)
    w_full = _fit_weights_subset(feature_mats, hit_masks, l2=l2)
    rng = np.random.default_rng(seed)
    gids = group_ids if group_ids is not None else list(range(n))
    uniq_g = np.array(sorted(set(gids)), dtype=np.int64)
    rng.shuffle(uniq_g)
    g_to_fold = {int(g): idx % n_folds for idx, g in enumerate(uniq_g.tolist())}
    oof_scores: list[np.ndarray] = [np.zeros(len(m), dtype=np.float64) for m in feature_mats]
    fold_weights: list[dict[str, float]] = []
    for f_i in range(n_folds):
        val_idx = {i for i in range(n) if g_to_fold[int(gids[i])] == f_i}
        tr_mats = [feature_mats[i] for i in range(n) if i not in val_idx]
        tr_masks = [hit_masks[i] for i in range(n) if i not in val_idx]
        wf = _fit_weights_subset(tr_mats, tr_masks, l2=l2)
        fold_weights.append(
            {name: round(float(wf[j]), 4) for j, name in enumerate(FEATURE_NAMES)}
        )
        for i in val_idx:
            oof_scores[i] = feature_mats[i].astype(np.float64) @ wf

    s1_h1, s1_h5 = _eval_rank_metrics(feature_mats, hit_masks, stage1_scores)
    oof_h1, oof_h5 = _eval_rank_metrics(feature_mats, hit_masks, oof_scores)
    tr_h1, tr_h5 = _eval_rank_metrics(
        feature_mats,
        hit_masks,
        [m.astype(np.float64) @ w_full for m in feature_mats],
    )
    standalone: dict[str, dict[str, float]] = {}
    for j, name in enumerate(FEATURE_NAMES):
        fh1, fh5 = _eval_rank_metrics(
            feature_mats,
            hit_masks,
            [m[:, j].astype(np.float64) for m in feature_mats],
        )
        standalone[name] = {"hit1": round(fh1, 4), "hit5": round(fh5, 4)}

    n_solvable = sum(1 for mk in hit_masks if len(mk) > 0 and mk.any())
    return {
        "feature_names": list(FEATURE_NAMES),
        "scale_floors": dict(FEATURE_SCALE_FLOORS),
        "weights": {
            name: round(float(w_full[j]), 5) for j, name in enumerate(FEATURE_NAMES)
        },
        "l2": l2,
        "n_mols": n,
        "n_in_top": n_solvable,
        "stage1_hit1": round(s1_h1, 4),
        "stage1_hit5": round(s1_h5, 4),
        "oof_hit1": round(oof_h1, 4),
        "oof_hit5": round(oof_h5, 4),
        "train_hit1": round(tr_h1, 4),
        "train_hit5": round(tr_h5, 4),
        "standalone": standalone,
        "oof_fold_weights": fold_weights,
    }


def save_reranker_config(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def load_reranker_config(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    data = json.loads(path.read_text())
    weights = {str(k): float(v) for k, v in data["weights"].items()}
    floors = {
        str(k): float(v)
        for k, v in data.get("scale_floors", FEATURE_SCALE_FLOORS).items()
    }
    return weights, floors
