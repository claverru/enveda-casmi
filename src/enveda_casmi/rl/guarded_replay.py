import contextlib
import csv
import gc
import json
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from scipy.optimize import minimize

import enveda_casmi
from enveda_casmi.chemistry import (
    ELEMENTS,
    canonical_tautomer,
    formula_counts,
    molecule_key,
)
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.ranking.contrastive import (
    ContrastiveSettings,
    PointwiseCleavageScorer,
    SpectrumCache,
)
from enveda_casmi.ranking.contrastive_data import assemble_pointwise, collate_eval
from enveda_casmi.ranking.dataset import (
    NO_RANK,
    assemble,
    collate,
    heavy_signature,
    molecule_spectra,
)
from enveda_casmi.ranking.model import CleavageRanker, RankerSettings, listed
from enveda_casmi.rl.bench133 import MaskedClass3RefIndex, _formula_str_from_vec
from enveda_casmi.rl.cpu_pool import get_search_pool, iter_pack_and_collate_chunks
from enveda_casmi.rl.data import (
    collate_packed_steps_np,
    collate_spectra,
    np_batch_to_torch,
    pack_state_for_peaks,
)
from enveda_casmi.rl.env import (
    BRANCH_STOP,
    BRANCH_XFORM,
    Action,
    GraphState,
    analyze_state,
    apply_action_hash,
    cleave_fast,
    formula_and_ihd,
    motif_in_table_frac,
    state_from_smiles,
    target_formula_to_invariants,
)
from enveda_casmi.rl.model import CleavageRLModel, amp_dtype
from enveda_casmi.rl.motifs import MOTIF_F_HEAVY
from enveda_casmi.rl.rerank import (
    FEATURE_SCALE_FLOORS,
    SPECFLUX_PKG_PATH,
    ArchiveCandidate,
    _damped_z,
    load_reranker_config,
    load_specflux_queries_from_parquets,
)
from enveda_casmi.rl.search import (
    _scaled_quotas,
    action_from_padded_indices,
    move_batch_to_device,
    select_stratified_beam,
    sorted_chunk_groups,
)

RDLogger.DisableLog("rdApp.*")

SPECSEARCH_PKG_PATH = Path("src/enveda_casmi")
DEFAULT_SPECFLUX_DIR = Path("outputs/kaggle/specflux-w4-5fold/dataset")
DEFAULT_CRV2_DIR = Path("outputs/kaggle/cleavage-ranker-v2-5fold/dataset")
DEFAULT_E180_PATH = Path("outputs/kaggle/e309-combo-sf-dg-ss-r12/out_v1/e180_only.json")
DEFAULT_REF_DIR = Path("data/prepared/class3-index-v1")
DEFAULT_RERANK_WEIGHTS = Path("outputs/experiments/cleavage-rl/reranker-stage2-v1.json")
DEFAULT_V6_CKPT = Path("outputs/experiments/e310/v6-full/cleavage-contrastive.pt")
DEFAULT_V7_FOLDS = (
    Path("outputs/training/cleavage-contrastive-v7-full/cleavage-contrastive.pt"),
    Path("outputs/training/cleavage-contrastive-v7-fold1/cleavage-contrastive.pt"),
    Path("outputs/training/cleavage-contrastive-v7-fold2/cleavage-contrastive.pt"),
    Path("outputs/training/cleavage-contrastive-v7-fold3/cleavage-contrastive.pt"),
    Path("outputs/training/cleavage-contrastive-v7-fold4/cleavage-contrastive.pt"),
)
ALLOWED_SYMBOLS = set(ELEMENTS)
_MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
BERN_EPS = 1e-5
CRV2_BATCH = 1

GUARD_FEATURE_NAMES = (
    "log1p_n_seeds",
    "log1p_n_s98",
    "w_inv",
    "sf_raw",
    "sf_delta",
    "pc5_rel",
    "has_pc5",
    "exact",
    "prox",
    "cr_rel",
    "has_cr",
    "step_norm",
    "d_bern_scaled",
    "stage15",
    "s15_rank_inv",
)

GUARD_R4_FEATURE_NAMES = (
    "sf_raw",
    "sf_delta",
    "pc5_rel",
    "exact",
    "prox",
    "cr_rel",
    "has_cr",
    "d_bern_scaled",
    "stage15",
    "s15_rank_inv",
)


@dataclass(frozen=True)
class BenchSpec:
    name: str
    sub_in: Path
    audit_in: Path
    parent_audit: Path
    ss_audit: Path
    fpmax_npz: Path
    test_parquet: Path
    solution_csv: Path
    mask_gt_ref: bool


BENCH_SPECS: dict[str, BenchSpec] = {
    "bench57_c3": BenchSpec(
        name="bench57_c3",
        sub_in=Path("outputs/experiments/digress-128-fpmax/e305-guard/sub_c3.csv"),
        audit_in=Path("outputs/experiments/digress-128-fpmax/e305-guard/audit_open.csv"),
        parent_audit=Path(
            "outputs/experiments/digress-128-fpmax/e305-guard/runs/dg_refiner_6x6/c3/phase4_safe_audit.csv"
        ),
        ss_audit=Path(
            "outputs/experiments/specsearch/runner_v15f_c3/phase4_specsearch_audit.csv"
        ),
        fpmax_npz=Path(
            "outputs/experiments/digress-128-fpmax/e305-guard/bench57_inputs.npz"
        ),
        test_parquet=Path("outputs/experiments/team-merge/bench-main/test.parquet"),
        solution_csv=Path("outputs/experiments/team-merge/bench-main/solution.csv"),
        mask_gt_ref=True,
    ),
    "bench57_c2": BenchSpec(
        name="bench57_c2",
        sub_in=Path("outputs/experiments/digress-128-fpmax/e305-guard/sub_c2.csv"),
        audit_in=Path("outputs/experiments/digress-128-fpmax/e305-guard/audit_open.csv"),
        parent_audit=Path(
            "outputs/experiments/digress-128-fpmax/e305-guard/runs/dg_refiner_6x6/c2/phase4_safe_audit.csv"
        ),
        ss_audit=Path(
            "outputs/experiments/specsearch/runner_v15f_c2/phase4_specsearch_audit.csv"
        ),
        fpmax_npz=Path(
            "outputs/experiments/digress-128-fpmax/e305-guard/bench57_inputs.npz"
        ),
        test_parquet=Path("outputs/experiments/team-merge/bench-main/test.parquet"),
        solution_csv=Path("outputs/experiments/team-merge/bench-main/solution.csv"),
        mask_gt_ref=False,
    ),
    "bench_main_450": BenchSpec(
        name="bench_main_450",
        sub_in=Path("outputs/experiments/specsearch/e288_ctrl/bench_main_450/sub_in.csv"),
        audit_in=Path(
            "outputs/experiments/specsearch/e288_ctrl/bench_main_450/audit_in.csv"
        ),
        parent_audit=Path(
            "outputs/experiments/specsearch/e288_ctrl/bench_main_450/out/phase4_safe_audit.csv"
        ),
        ss_audit=Path(
            "outputs/experiments/specsearch/runner_v15f_main450/phase4_specsearch_audit.csv"
        ),
        fpmax_npz=Path(
            "outputs/experiments/specsearch/e288_ctrl/bench_main_450/fpmax_s98.npz"
        ),
        test_parquet=Path("outputs/experiments/team-merge/bench-main/test.parquet"),
        solution_csv=Path("outputs/experiments/team-merge/bench-main/solution.csv"),
        mask_gt_ref=False,
    ),
    "bench_ead_153": BenchSpec(
        name="bench_ead_153",
        sub_in=Path("outputs/experiments/specsearch/e288_ctrl/bench_ead_153/sub_in.csv"),
        audit_in=Path(
            "outputs/experiments/specsearch/e288_ctrl/bench_ead_153/audit_in.csv"
        ),
        parent_audit=Path(
            "outputs/experiments/specsearch/e288_ctrl/bench_ead_153/out/phase4_safe_audit.csv"
        ),
        ss_audit=Path(
            "outputs/experiments/specsearch/runner_v15f_ead153/phase4_specsearch_audit.csv"
        ),
        fpmax_npz=Path(
            "outputs/experiments/specsearch/e288_ctrl/bench_ead_153/fpmax_s98.npz"
        ),
        test_parquet=Path(
            "outputs/experiments/team-merge/bench-ead-confirm/test.parquet"
        ),
        solution_csv=Path(
            "outputs/experiments/team-merge/bench-ead-confirm/solution.csv"
        ),
        mask_gt_ref=False,
    ),
}


def _ensure_external_pkgs() -> None:
    for p in (SPECFLUX_PKG_PATH, SPECSEARCH_PKG_PATH):
        if p.exists() and str(p) not in enveda_casmi.__path__:
            enveda_casmi.__path__.append(str(p))


def _heavy_formula_key(mol: Chem.Mol) -> tuple[tuple[str, int], ...]:
    cnt: dict[str, int] = {}
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            cnt[sym] = cnt.get(sym, 0) + 1
    return tuple(sorted(cnt.items()))


def _safe_formula_counts(mol: Chem.Mol) -> tuple[int, ...] | None:
    if any(a.GetSymbol() not in ALLOWED_SYMBOLS for a in mol.GetAtoms()):
        return None
    try:
        return tuple(int(v) for v in formula_counts(mol).tolist())
    except KeyError:
        return None


def _metric_and_ik14(
    smi: str, cache: dict[str, tuple[str | None, str | None]]
) -> tuple[str | None, str | None]:
    got = cache.get(smi)
    if got is not None:
        return got
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        cache[smi] = (None, None)
        return None, None
    rk = None
    with contextlib.suppress(ValueError, RuntimeError, TypeError):
        ik = Chem.MolToInchiKey(mol)
        rk = ik[:14] if ik else None
    mk = None
    with contextlib.suppress(ValueError, RuntimeError, TypeError):
        ct = canonical_tautomer(mol)
        k = molecule_key(ct if ct is not None else mol)
        mk = k[:14] if k else None
    cache[smi] = (mk, rk)
    return mk, rk


def _raw_ik14(mol: Chem.Mol) -> str | None:
    with contextlib.suppress(ValueError, RuntimeError, TypeError):
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if ik else None
    return None


def _bernoulli_log_odds(pred_fp: np.ndarray) -> np.ndarray:
    p = np.clip(pred_fp.astype(np.float64), BERN_EPS, 1.0 - BERN_EPS)
    return np.log(p) - np.log(1.0 - p)


def _fp_bern(mol: Chem.Mol, lo_f64: np.ndarray) -> float:
    on = _MG.GetFingerprint(mol).GetOnBits()
    n_on = len(on)
    if n_on == 0:
        return -1e9
    arr = np.fromiter(on, dtype=np.int64, count=n_on)
    return float(lo_f64[arr].sum())


def _fp_bern_taut_aware(mol: Chem.Mol, lo_f64: np.ndarray) -> float:
    s_raw = _fp_bern(mol, lo_f64)
    with contextlib.suppress(ValueError, RuntimeError, TypeError):
        ct = canonical_tautomer(mol)
        if ct is not None:
            return max(s_raw, _fp_bern(ct, lo_f64))
    return s_raw


def _fast_cleave_smi(smi: str, clv_cache: dict[str, object]):
    if smi in clv_cache:
        return clv_cache[smi]
    st = state_from_smiles(smi)
    cl = cleave_fast(st.to_cleavage_graph()) if st is not None else None
    clv_cache[smi] = cl
    return cl


def _read_submission(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    order: list[str] = []
    lists: dict[str, list[str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, strict=True):
            mid = str(row["molecule_id"])
            smis = [s for s in row["smiles"].split(";") if s]
            order.append(mid)
            lists[mid] = smis
    return order, lists


def _read_lib_max(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, strict=True):
            mid = str(row["molecule_id"])
            try:
                out[mid] = float(row["library_max"])
            except (ValueError, TypeError):
                out[mid] = float("nan")
    return out


def _read_gt(
    sol_csv: Path, wanted: set[str], key_cache: dict[str, tuple[str | None, str | None]]
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with sol_csv.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, strict=True):
            mid = str(row["molecule_id"])
            if mid not in wanted:
                continue
            smi = str(row["smiles"]).strip()
            mk, rk = _metric_and_ik14(smi, key_cache)
            mol = Chem.MolFromSmiles(smi)
            hkey = _heavy_formula_key(mol) if mol is not None else ()
            out[mid] = {"smiles": smi, "mk": mk or "", "rk": rk or "", "hkey": hkey}
    return out


def _is_truth_smi(
    smi: str,
    gt_info: dict,
    key_cache: dict[str, tuple[str | None, str | None]],
) -> bool:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False
    rk = _raw_ik14(mol)
    if rk and gt_info["rk"] and rk == gt_info["rk"]:
        return True
    if gt_info["hkey"] and _heavy_formula_key(mol) != gt_info["hkey"]:
        return False
    mk, rk2 = _metric_and_ik14(smi, key_cache)
    return bool(
        (mk and gt_info["mk"] and mk == gt_info["mk"])
        or (rk2 and gt_info["rk"] and rk2 == gt_info["rk"])
    )


def _prepare_base_index(base_smis: list[str]) -> list[tuple[str, str | None, tuple]]:
    out: list[tuple[str, str | None, tuple]] = []
    for s in base_smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        out.append((s, _raw_ik14(m), _heavy_formula_key(m)))
    return out


def _is_base_tautomer_dup_fast(
    cmk: str | None,
    crk: str | None,
    chkey: tuple,
    base_idx: list[tuple[str, str | None, tuple]],
    key_cache: dict[str, tuple[str | None, str | None]],
) -> bool:
    if not crk:
        return True
    for s, ork, ohkey in base_idx:
        if ork and ork == crk:
            return True
        if ohkey == chkey:
            omk, ork2 = _metric_and_ik14(s, key_cache)
            if (cmk and omk and omk == cmk) or (ork2 and ork2 == crk):
                return True
    return False


def _expand_and_track_convergence(
    state: GraphState,
    cands: list[tuple[float, Action]],
    visited: set[int],
    traj_visited: frozenset[int],
    seed_hashes: set[int],
    reached_seeds: dict[int, set[int]],
    reached_s98: dict[int, set[int]],
    src_seeds: set[int],
    src_s98: set[int],
    branch_k: int,
    min_sw: int,
    min_hyp: int,
    min_unit: int,
    min_ws: int,
    min_xf: int,
    exact_formula_only: bool = False,
    score_only: bool = False,
) -> list[tuple[GraphState, float]]:
    out: list[tuple[GraphState, float]] = []
    touched: set[int] = set()

    def _try_add(lp: float, act: Action) -> bool:
        if act.branch == BRANCH_STOP:
            return False
        if exact_formula_only and (not state.is_exact_formula) and act.branch != BRANCH_XFORM:
            return False
        hres = apply_action_hash(state.atoms, state.bonds, act)
        if hres is None:
            return False
        gh, wl2, wl3, na, nb = hres
        if exact_formula_only and (not state.is_exact_formula or act.branch == BRANCH_XFORM):
            fi = formula_and_ihd(na, nb)
            if (
                fi is None
                or fi[1] != state.target_ihd_eff
                or not np.array_equal(fi[0], state.target_f_heavy)
            ):
                return False
        if gh not in seed_hashes and gh not in touched:
            touched.add(gh)
            reached_seeds.setdefault(gh, set()).update(src_seeds)
            if src_s98:
                reached_s98.setdefault(gh, set()).update(src_s98)
        if gh in visited or gh in traj_visited:
            return False
        try:
            nst = analyze_state(
                na,
                nb,
                target_f_heavy=state.target_f_heavy,
                target_ihd=state.target_ihd_eff,
                score_only=score_only,
                precomputed_wl=(gh, wl2, wl3),
            )
        except ValueError:
            return False
        visited.add(nst.wl3_ki)
        out.append((nst, lp))
        return True

    quotas = _scaled_quotas(
        state.is_exact_formula,
        branch_k,
        min_sw,
        min_hyp,
        min_unit,
        min_ws,
        min_xf,
    )
    for br_id, q_n in quotas:
        added = 0
        for lp, act in cands:
            if len(out) >= branch_k or added >= q_n:
                break
            if act.branch == br_id and _try_add(lp, act):
                added += 1

    for lp, act in cands:
        if len(out) >= branch_k:
            break
        _try_add(lp, act)

    return out


@dataclass
class OpenSearchTask:
    mid: str
    seed_entries: list[tuple[GraphState, str, int, int]]
    spectra: dict[str, np.ndarray]
    pred_fp: np.ndarray


def _score_guarded_pool_z(
    entries: list[
        tuple[
            GraphState,
            float,
            float,
            str,
            int,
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
        float,
        float,
        str,
        int,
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
    out: list[tuple | None] = [None] * k
    ex_idxs = [j for j, e in enumerate(entries) if e[0].is_exact_formula]
    xf_idxs = [j for j, e in enumerate(entries) if not e[0].is_exact_formula]

    if ex_idxs:
        sub = [entries[j] for j in ex_idxs]
        m = len(sub)
        n_med = float(np.median([e[0].n for e in sub]))
        fb_floor = max(6.0, 0.35 * n_med)
        fcos_arr = np.array([e[10] for e in sub], dtype=np.float32)
        max_fcos = float(np.max(fcos_arr))
        fp_trust = float(np.clip((max_fcos - 0.45) / 0.35, 0.35, 1.0)) if max_fcos > 0.0 else 1.0
        ms_boost = 1.0 + 0.45 * (1.0 - fp_trust)
        z_v7 = _damped_z(np.array([e[8] for e in sub], dtype=np.float32), 0.5)
        z_fb = _damped_z(np.array([e[9] for e in sub], dtype=np.float32), fb_floor)
        z_fcos = (
            _damped_z(fcos_arr, 0.04)
            if max_fcos > 0.0
            else np.zeros(m, dtype=np.float32)
        )
        z_ex = _damped_z(np.array([e[11] for e in sub], dtype=np.float32), 0.5)
        z_vl = _damped_z(np.array([e[12] for e in sub], dtype=np.float32), 0.10)
        z_pr = _damped_z(np.array([e[13] for e in sub], dtype=np.float32), 0.05)
        z_mf = (
            _damped_z(np.array([e[14] for e in sub], dtype=np.float32), 0.05)
            if has_motif
            else np.zeros(m, dtype=np.float32)
        )
        z_lp = _damped_z(np.array([e[15] for e in sub], dtype=np.float32), 1.0)
        for loc, j in enumerate(ex_idxs):
            head = entries[j][:8]
            fp_ex = (
                fp_trust * (0.22 * z_fb[loc] + 0.24 * z_fcos[loc])
                if max_fcos > 0.0
                else 0.42 * z_fb[loc]
            )
            fp_exp = (
                fp_trust * (0.18 * z_fb[loc] + 0.22 * z_fcos[loc])
                if max_fcos > 0.0
                else 0.35 * z_fb[loc]
            )
            exploit_sc = float(
                0.28 * ms_boost * z_v7[loc]
                + fp_ex
                + 0.30 * ms_boost * z_ex[loc]
                + 0.28 * z_pr[loc]
                + 0.12 * ms_boost * z_mf[loc]
                + 0.20 * z_lp[loc]
            )
            explore_sc = float(
                0.45 * z_vl[loc]
                + 0.32 * z_pr[loc]
                + fp_exp
                + 0.25 * z_lp[loc]
            )
            out[j] = (*head, exploit_sc, explore_sc)

    if xf_idxs:
        sub = [entries[j] for j in xf_idxs]
        m = len(sub)
        n_med = float(np.median([e[0].n for e in sub]))
        fb_floor = max(6.0, 0.35 * n_med)
        fcos_arr = np.array([e[10] for e in sub], dtype=np.float32)
        max_fcos = float(np.max(fcos_arr))
        fp_trust = float(np.clip((max_fcos - 0.45) / 0.35, 0.40, 1.0)) if max_fcos > 0.0 else 1.0
        z_fb = _damped_z(np.array([e[9] for e in sub], dtype=np.float32), fb_floor)
        z_fc = _damped_z(fcos_arr, 0.05)
        z_vl = _damped_z(np.array([e[12] for e in sub], dtype=np.float32), 0.10)
        z_pr = _damped_z(np.array([e[13] for e in sub], dtype=np.float32), 0.05)
        z_mf = (
            _damped_z(np.array([e[14] for e in sub], dtype=np.float32), 0.05)
            if has_motif
            else np.zeros(m, dtype=np.float32)
        )
        z_lp = _damped_z(np.array([e[15] for e in sub], dtype=np.float32), 1.0)
        for loc, j in enumerate(xf_idxs):
            head = entries[j][:8]
            st = head[0]
            explore_sc = float(
                0.45 * z_vl[loc]
                + fp_trust * (0.45 * z_fc[loc] + 0.20 * z_fb[loc])
                + 0.35 * z_pr[loc]
                + 0.15 * z_mf[loc]
                + 0.25 * z_lp[loc]
                - 0.35 * float(st.formula_l1)
            )
            out[j] = (*head, explore_sc, explore_sc)

    return [e for e in out if e is not None]


@torch.no_grad()
def search_open_molecules_rl(
    model: CleavageRLModel,
    tasks: list[OpenSearchTask],
    device: torch.device,
    motif_table: np.ndarray | None,
    beam_width: int = 12,
    branch_k: int = 14,
    steps: int = 6,
    mol_batch: int = 32,
    alpha_logp: float = 0.25,
    alpha_prox: float = 1.0,
    w_val: float = 2.0,
    w_exact: float = 0.0,
    chunk_size: int = 384,
    w_fp: float = 0.15,
    w_motif: float = 2.0,
    min_sw: int = 2,
    min_hyp: int = 0,
    min_unit: int = 2,
    min_ws: int = 2,
    min_xf: int = 4,
    diverse_sim: float = 0.90,
    diverse_pen: float = 1.5,
) -> tuple[
    list[dict[int, ArchiveCandidate]],
    list[dict[int, set[int]]],
    list[dict[int, set[int]]],
    list[int],
    float,
]:
    t0 = time.perf_counter()
    model.eval()
    all_archives: list[dict[int, ArchiveCandidate]] = []
    all_reached_seeds: list[dict[int, set[int]]] = []
    all_reached_s98: list[dict[int, set[int]]] = []
    eval_counts: list[int] = []
    topk_sw = min_sw + 2 if min_sw > 0 else 0
    topk_hy = min_hyp + 1 if min_hyp > 0 else 0
    topk_u = min_unit + 2 if min_unit > 0 else 0
    topk_ws = min_ws + 2 if min_ws > 0 else 0
    topk_xf = min_xf + 2 if min_xf > 0 else 0
    pool = get_search_pool()

    for b0 in range(0, len(tasks), mol_batch):
        sub = tasks[b0 : b0 + mol_batch]
        m_cnt = len(sub)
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
            cur_sub: list[OpenSearchTask] = sub,
        ) -> tuple[
            np.ndarray,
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
                return z, z, z, z, z, z, z, []
            n_tot = len(items_states)
            s_arr = np.empty(n_tot, dtype=np.float32)
            p_arr = np.empty(n_tot, dtype=np.float32)
            e_arr = np.empty(n_tot, dtype=np.float32)
            v_arr = np.empty(n_tot, dtype=np.float32)
            b_arr = np.empty(n_tot, dtype=np.float32)
            c_arr = np.empty(n_tot, dtype=np.float32)
            ei_arr = np.empty(n_tot, dtype=np.float32)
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

            for idxs, chunk, np_batch, fb_c, fc_c, ei_c in _iter_batches():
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
                ei_arr[idx_arr] = ei_c
                if tk is not None:
                    for orig_i, (_, st), cands in zip(idxs, chunk, tk, strict=True):
                        acts_out[orig_i] = [
                            (lp, action_from_padded_indices(st, pad_size, br, i1, i2))
                            for lp, br, i1, i2 in cands
                        ]
            return s_arr, p_arr, e_arr, v_arr, b_arr, c_arr, ei_arr, (acts_out if want_topk else [])

        init_items: list[tuple[int, GraphState]] = []
        init_meta: list[tuple[str, int, int]] = []
        for i, t in enumerate(sub):
            for st, orig, seed_id, s98_rank in t.seed_entries:
                init_items.append((i, st))
                init_meta.append((orig, seed_id, s98_rank))

        init_scores, init_proxs, init_ex, init_vals, init_berns, init_cos, init_eint, init_acts = (
            eval_policy_chunk(init_items, want_topk=True)
        )
        beams: list[
            list[
                tuple[
                    GraphState,
                    float,
                    float,
                    str,
                    int,
                    int,
                    frozenset[int],
                    list[tuple[float, Action]],
                ]
            ]
        ] = [[] for _ in range(m_cnt)]
        visited: list[set[int]] = [set() for _ in range(m_cnt)]
        seed_hashes: list[set[int]] = [set() for _ in range(m_cnt)]
        archives: list[dict[int, ArchiveCandidate]] = [{} for _ in range(m_cnt)]
        reached_seeds: list[dict[int, set[int]]] = [{} for _ in range(m_cnt)]
        reached_s98: list[dict[int, set[int]]] = [{} for _ in range(m_cnt)]
        counts = [0] * m_cnt
        has_motif = motif_table is not None and w_motif > 0.0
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
            eint = float(init_eint[k_i])
            orig, seed_id, s98_rank = init_meta[k_i]
            visited[mi].add(st.wl3_ki)
            seed_hashes[mi].add(st.wl3_ki)
            counts[mi] += 1
            per_mol_init[mi].append(
                (
                    st,
                    sc,
                    eint,
                    orig,
                    seed_id,
                    s98_rank,
                    frozenset({st.wl3_ki}),
                    init_acts[k_i],
                    sc,
                    fb,
                    fc,
                    ex,
                    vl,
                    pr,
                    mf,
                    0.0,
                )
            )

        for i in range(m_cnt):
            scored_init = _score_guarded_pool_z(per_mol_init[i], has_motif=has_motif)
            beams[i] = [
                (e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7])
                for e in sorted(scored_init, key=lambda x: x[8], reverse=True)
            ]

        for step_idx in range(steps):
            need_next = step_idx + 1 < steps
            proposals: list[
                tuple[int, GraphState, float, float, float, str, int, int, frozenset[int]]
            ] = []
            for i in range(m_cnt):
                n_beam = len(beams[i])
                eff_k = (
                    max(6, min(branch_k, (beam_width * branch_k) // max(1, n_beam)))
                    if (step_idx == 0 and n_beam > beam_width)
                    else branch_k
                )
                step_vis = set(visited[i])
                for st, par_v7, par_eint, orig, seed_id, s98_rank, t_vis, cands in beams[i]:
                    if step_idx == 0:
                        s_seeds = {seed_id}
                        s_s98 = {s98_rank} if s98_rank > 0 else set()
                    else:
                        s_seeds = reached_seeds[i].get(st.wl3_ki) or {seed_id}
                        s_s98 = reached_s98[i].get(st.wl3_ki) or (
                            {s98_rank} if s98_rank > 0 else set()
                        )
                    pv = par_v7 if st.is_exact_formula else 0.0
                    pe = par_eint if st.is_exact_formula else 0.0
                    for nst, lp in _expand_and_track_convergence(
                        st,
                        cands,
                        step_vis,
                        t_vis,
                        seed_hashes[i],
                        reached_seeds[i],
                        reached_s98[i],
                        s_seeds,
                        s_s98,
                        eff_k,
                        min_sw,
                        min_hyp,
                        min_unit,
                        min_ws,
                        min_xf,
                        exact_formula_only=not need_next,
                        score_only=not need_next,
                    ):
                        proposals.append(
                            (
                                i,
                                nst,
                                lp,
                                pv,
                                pe,
                                orig,
                                seed_id,
                                s98_rank,
                                t_vis | frozenset({nst.wl3_ki}),
                            )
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
                prop_eint,
                prop_acts,
            ) = eval_policy_chunk(
                [(mi, st) for mi, st, _, _, _, _, _, _, _ in proposals],
                want_topk=need_next,
            )
            per_mol_new: list[list] = [[] for _ in range(m_cnt)]
            for idx_p, (mi, st, lp, pv, pe, orig, seed_id, s98_rank, n_vis) in enumerate(
                proposals
            ):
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
                eint = float(prop_eint[idx_p])
                acts_p = prop_acts[idx_p] if need_next else []
                counts[mi] += 1
                if st.is_exact_formula:
                    ex_p = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, ex))))
                    fb_norm = fb * (20.0 / max(20.0, float(st.n)))
                    arch_sc = (
                        sc
                        + w_fp * fb_norm
                        + (w_motif * mf if motif_table is not None else 0.0)
                        + w_exact * ex_p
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
                            step=step_idx + 1
                            if prev is None
                            else min(prev.step, step_idx + 1),
                            exp_int=eint,
                            parent_v7=pv,
                            parent_exp_int=pe,
                            fp_cos=fc,
                        )
                per_mol_new[mi].append(
                    (
                        st,
                        sc,
                        eint,
                        orig,
                        seed_id,
                        s98_rank,
                        n_vis,
                        acts_p,
                        sc,
                        fb,
                        fc,
                        ex,
                        vl,
                        pr,
                        mf,
                        lp,
                    )
                )
            if need_next:
                for i in range(m_cnt):
                    scored_new = _score_guarded_pool_z(
                        per_mol_new[i], has_motif=has_motif
                    )
                    dedup: dict[int, tuple] = {}
                    for entry in scored_new:
                        h = entry[0].wl3_ki
                        if h not in dedup or entry[8] > dedup[h][8]:
                            dedup[h] = entry
                    top = select_stratified_beam(
                        list(dedup.values()),
                        beam_width,
                        state_fn=lambda e: e[0],
                        score_fn=lambda e: e[8],
                        explore_score_fn=lambda e: e[9],
                        sim_threshold=diverse_sim,
                        sim_penalty=diverse_pen,
                        steps_left=steps - step_idx - 1,
                    )
                    beams[i] = [
                        (e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]) for e in top
                    ]
                    for e in top:
                        visited[i].add(e[0].wl3_ki)

        all_archives.extend(archives)
        all_reached_seeds.extend(reached_seeds)
        all_reached_s98.extend(reached_s98)
        eval_counts.extend(counts)

    return (
        all_archives,
        all_reached_seeds,
        all_reached_s98,
        eval_counts,
        time.perf_counter() - t0,
    )


def search_open_molecules_with_analog_beam(
    model: CleavageRLModel,
    tasks: list[OpenSearchTask],
    device: torch.device,
    motif_table: np.ndarray | None,
    analog_eligible_mids: set[str] | None = None,
    beam_width: int = 12,
    analog_beam_width: int = 8,
    branch_k: int = 14,
    steps: int = 6,
    mol_batch: int = 32,
    alpha_logp: float = 0.25,
    alpha_prox: float = 1.0,
    w_val: float = 2.0,
    w_exact: float = 0.0,
    chunk_size: int = 384,
    w_fp: float = 0.15,
    w_motif: float = 2.0,
    min_sw: int = 2,
    min_hyp: int = 0,
    min_unit: int = 2,
    min_ws: int = 2,
    min_xf: int = 4,
    diverse_sim: float = 0.90,
    diverse_pen: float = 1.5,
) -> tuple[
    list[dict[int, ArchiveCandidate]],
    list[dict[int, set[int]]],
    list[dict[int, set[int]]],
    list[int],
    float,
]:
    if not tasks:
        return [], [], [], [], 0.0
    main_tasks: list[OpenSearchTask] = []
    ana_tasks: list[OpenSearchTask] = []
    ana_task_idxs: list[int] = []
    for idx_t, t in enumerate(tasks):
        use_split = analog_eligible_mids is None or t.mid in analog_eligible_mids
        if use_split:
            same_s = [e for e in t.seed_entries if e[1] != "analog_pf0"]
            ana_s = [e for e in t.seed_entries if e[1] == "analog_pf0"]
            if same_s and ana_s:
                main_tasks.append(
                    OpenSearchTask(
                        mid=t.mid,
                        seed_entries=same_s,
                        spectra=t.spectra,
                        pred_fp=t.pred_fp,
                    )
                )
                ana_tasks.append(
                    OpenSearchTask(
                        mid=t.mid,
                        seed_entries=ana_s,
                        spectra=t.spectra,
                        pred_fp=t.pred_fp,
                    )
                )
                ana_task_idxs.append(idx_t)
                continue
        main_tasks.append(t)

    archives, r_seeds, r_s98, eval_cnts, sec_main = search_open_molecules_rl(
        model,
        main_tasks,
        device,
        motif_table=motif_table,
        beam_width=beam_width,
        branch_k=branch_k,
        steps=steps,
        mol_batch=mol_batch,
        alpha_logp=alpha_logp,
        alpha_prox=alpha_prox,
        w_val=w_val,
        w_exact=w_exact,
        chunk_size=chunk_size,
        w_fp=w_fp,
        w_motif=w_motif,
        min_sw=min_sw,
        min_hyp=min_hyp,
        min_unit=min_unit,
        min_ws=min_ws,
        min_xf=min_xf,
        diverse_sim=diverse_sim,
        diverse_pen=diverse_pen,
    )
    sec_tot = sec_main
    if ana_tasks:
        a_arch, a_seeds, a_s98, a_cnts, sec_ana = search_open_molecules_rl(
            model,
            ana_tasks,
            device,
            motif_table=motif_table,
            beam_width=analog_beam_width,
            branch_k=branch_k,
            steps=steps,
            mol_batch=mol_batch,
            alpha_logp=alpha_logp,
            alpha_prox=alpha_prox,
            w_val=w_val,
            w_exact=w_exact,
            chunk_size=chunk_size,
            w_fp=w_fp,
            w_motif=w_motif,
            min_sw=min_sw,
            min_hyp=min_hyp,
            min_unit=min_unit,
            min_ws=min_ws,
            min_xf=min_xf,
            diverse_sim=diverse_sim,
            diverse_pen=diverse_pen,
        )
        sec_tot += sec_ana
        for idx_t, aa, ars, a98, ac in zip(
            ana_task_idxs, a_arch, a_seeds, a_s98, a_cnts, strict=True
        ):
            eval_cnts[idx_t] += ac
            dst_arch = archives[idx_t]
            dst_rs = r_seeds[idx_t]
            dst_98 = r_s98[idx_t]
            for gh, sset in ars.items():
                dst_rs.setdefault(gh, set()).update(sset)
            for gh, sset in a98.items():
                dst_98.setdefault(gh, set()).update(sset)
            for gh, cand in aa.items():
                prev = dst_arch.get(gh)
                if prev is None:
                    dst_arch[gh] = cand
                elif cand.stage1 > prev.stage1:
                    dst_arch[gh] = ArchiveCandidate(
                        state=cand.state,
                        stage1=cand.stage1,
                        v7=cand.v7,
                        fp_bern=cand.fp_bern,
                        exact=cand.exact,
                        prox=cand.prox,
                        motif=cand.motif,
                        origin=cand.origin,
                        step=min(prev.step, cand.step),
                        exp_int=cand.exp_int,
                        parent_v7=cand.parent_v7,
                        parent_exp_int=cand.parent_exp_int,
                    )
                elif cand.step < prev.step:
                    dst_arch[gh] = ArchiveCandidate(
                        state=prev.state,
                        stage1=prev.stage1,
                        v7=prev.v7,
                        fp_bern=prev.fp_bern,
                        exact=prev.exact,
                        prox=prev.prox,
                        motif=prev.motif,
                        origin=prev.origin,
                        step=cand.step,
                        exp_int=prev.exp_int,
                        parent_v7=prev.parent_v7,
                        parent_exp_int=prev.parent_exp_int,
                    )
    return archives, r_seeds, r_s98, eval_cnts, sec_tot


def _load_crv2_fold(
    checkpoint: Path, experiment: Path, device: torch.device
) -> CleavageRanker:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = dict(saved["settings"])
    cfg["experiment"] = str(experiment)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save({"config": saved["graph_config"]}, tmp.name)
        cfg["graph_weights"] = tmp.name
        options = RankerSettings.model_validate(cfg)
        model = CleavageRanker(options, pretrained=False)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def _score_crv2_5fold(
    groups: list[dict],
    spec_by_bench: dict[str, dict],
    crv2_dir: Path,
    device: torch.device,
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> tuple[dict[tuple[str, str, int], list[float]], int, float]:
    t0 = time.perf_counter()
    items = []
    valid_groups = []
    for g in groups:
        bname = g["bench"]
        mid = g["mid"]
        spec_map = spec_by_bench.get(bname, {})
        if mid not in spec_map:
            continue
        clvs = g["cleavages"]
        if any(c is None for c in clvs):
            continue
        if len({heavy_signature(c.graph) for c in clvs}) != 1:
            continue
        items.append(
            assemble(clvs, spec_map[mid], 0, False, np.full(len(clvs), NO_RANK, np.int32))
        )
        valid_groups.append(g)
    if not items:
        return {}, 0, 0.0
    experiment = crv2_dir / "config" / "baseline.yaml"
    acc = [np.zeros(len(g["smiles"]), dtype=np.float64) for g in valid_groups]
    nonfinite = 0
    for fold in folds:
        model = _load_crv2_fold(
            crv2_dir / f"fold{fold}" / "cleavage-ranker.pt", experiment, device
        )
        with torch.inference_mode():
            for start in range(0, len(items), CRV2_BATCH):
                chunk = items[start : start + CRV2_BATCH]
                batch = {
                    k: (v.to(device) if torch.is_tensor(v) else v)
                    for k, v in collate(chunk).items()
                }
                vals, _ = model(batch)
                for offset in range(len(chunk)):
                    g_idx = start + offset
                    k_len = len(valid_groups[g_idx]["smiles"])
                    arr = vals[offset, :k_len].float().cpu().numpy()
                    if not np.all(np.isfinite(arr)):
                        nonfinite += int((~np.isfinite(arr)).sum())
                    acc[g_idx] += arr / float(len(folds))
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out = {
        (g["bench"], g["mid"], g["group_id"]): acc[idx].tolist()
        for idx, g in enumerate(valid_groups)
    }
    return out, nonfinite, round(time.perf_counter() - t0, 2)


def _load_pc_model(
    path: Path, experiment: Path, device: torch.device
) -> PointwiseCleavageScorer:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    opts = ContrastiveSettings.model_validate(saved["settings"]["model"]).model_copy(
        update={"experiment": experiment}
    )
    model = PointwiseCleavageScorer(
        opts, pretrained=False, graph_config=saved.get("graph_config")
    )
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def _score_pc_models(
    tasks: list[tuple[tuple, list, dict]],
    model_paths: dict[str, Path],
    experiment: Path,
    device: torch.device,
    batch_size: int = 2,
) -> tuple[dict[str, dict[tuple, list[float]]], int, float]:
    if not tasks:
        return {k: {} for k in model_paths}, 0, 0.0
    t0 = time.perf_counter()
    loaded: list[tuple[str, PointwiseCleavageScorer]] = []
    results: dict[str, dict[tuple, list[float]]] = {}
    for name, mp in model_paths.items():
        if not mp.exists():
            continue
        loaded.append((name, _load_pc_model(mp, experiment, device)))
        results[name] = {}
    nonfinite = 0
    if loaded:
        with torch.inference_mode():
            for start in range(0, len(tasks), max(1, batch_size)):
                chunk = tasks[start : start + max(1, batch_size)]
                items = [assemble_pointwise(clvs, sp, 0, False) for _, clvs, sp in chunk]
                batch = {
                    k: (v.to(device) if torch.is_tensor(v) else v)
                    for k, v in collate_eval(items).items()
                }
                n_it, slots = batch["candidate_valid"].shape
                rows = batch["valid_rows"]
                owner = batch["valid_owner"]
                for name, model in loaded:
                    spec = model.encode_spectra(batch)
                    _, ae, ee, zm = model.encode_graphs(
                        batch["atoms"],
                        batch["bonds"],
                        batch["hydrogens"],
                        batch["atom_mask"],
                    )
                    fs, _, _ = model.score_from_encoded(spec, owner, batch, ae, ee, zm)
                    grid = listed(fs, rows, n_it, slots).float().cpu().numpy()
                    out_m = results[name]
                    for idx_i, (key, clvs, _) in enumerate(chunk):
                        arr = grid[idx_i, : len(clvs)]
                        if not np.all(np.isfinite(arr)):
                            nonfinite += int((~np.isfinite(arr)).sum())
                        out_m[key] = arr.astype(np.float64).tolist()
    loaded.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results, nonfinite, round(time.perf_counter() - t0, 2)


def _stage15_scores(
    cands: list[dict],
    weights: dict[str, float],
    floors: dict[str, float],
) -> np.ndarray:
    k = len(cands)
    if k <= 1:
        return np.zeros(k, dtype=np.float32)
    tot = np.zeros(k, dtype=np.float32)
    for col in ("v7", "fp_bern", "exact", "prox", "motif"):
        w = float(weights.get(col, 0.0))
        if w == 0.0:
            continue
        arr = np.array([float(c[col]) for c in cands], dtype=np.float32)
        tot += w * _damped_z(arr, float(floors.get(col, FEATURE_SCALE_FLOORS[col])))
    return tot


def _build_pc_single_group_fast(
    cand_smi: str,
    base_smis: list[str],
    clv_cache: dict[str, object],
    exclude_cand: bool = False,
    max_db: int = 25,
) -> tuple[list, int] | None:
    cand_cl = _fast_cleave_smi(cand_smi, clv_cache)
    if cand_cl is None:
        return None
    csig = heavy_signature(cand_cl.graph)
    cand_rk = None
    if exclude_cand:
        cm = Chem.MolFromSmiles(cand_smi)
        if cm is not None:
            cand_rk = _raw_ik14(cm)
    db_clvs = []
    for bs in base_smis[:25]:
        if exclude_cand and bs == cand_smi:
            continue
        if exclude_cand and cand_rk:
            bm = Chem.MolFromSmiles(bs)
            if bm is not None and _raw_ik14(bm) == cand_rk:
                continue
        bcl = _fast_cleave_smi(bs, clv_cache)
        if bcl is not None and heavy_signature(bcl.graph) == csig:
            db_clvs.append(bcl)
            if len(db_clvs) >= max_db:
                break
    return db_clvs + [cand_cl], len(db_clvs)


def _preselect_archive_hashes(
    arch: dict[int, ArchiveCandidate],
    rs_map: dict[int, set[int]],
    r98_map: dict[int, set[int]],
    rr_weights: dict[str, float],
    rr_floors: dict[str, float],
    cap_total: int = 110,
) -> list[int]:
    if len(arch) <= cap_total:
        return list(arch.keys())
    ghs = list(arch.keys())
    cands = [arch[h] for h in ghs]
    raw_dicts = [
        {
            "v7": c.v7,
            "fp_bern": c.fp_bern,
            "exact": c.exact,
            "prox": c.prox,
            "motif": c.motif,
        }
        for c in cands
    ]
    s15 = _stage15_scores(raw_dicts, rr_weights, rr_floors)
    s1_ord = np.argsort([-c.stage1 for c in cands]).tolist()
    s15_ord = np.argsort(-s15).tolist()
    ex_ord = np.argsort([-c.exact for c in cands]).tolist()
    cl_ord = np.argsort([-(c.v7 + 2.0 * c.motif) for c in cands]).tolist()
    conv_ord = sorted(
        [i for i, h in enumerate(ghs) if len(rs_map.get(h, ())) >= 2],
        key=lambda i: (
            -len(rs_map.get(ghs[i], ())),
            -len(r98_map.get(ghs[i], ())),
            -float(s15[i]),
        ),
    )
    ana_ord = sorted(
        [i for i, c in enumerate(cands) if c.origin == "analog_pf0"],
        key=lambda i: (-float(s15[i]), -cands[i].exact),
    )
    picked: list[int] = []
    seen: set[int] = set()
    for seq, cap in (
        (s15_ord, 32),
        (s1_ord, 22),
        (ex_ord, 20),
        (cl_ord, 16),
        (conv_ord, 16),
        (ana_ord, 16),
    ):
        cnt = 0
        for idx in seq:
            if len(picked) >= cap_total or cnt >= cap:
                break
            h = ghs[idx]
            if h not in seen:
                seen.add(h)
                picked.append(h)
                cnt += 1
    return picked


def select_pass2_candidates(scored_ok: list[dict], pass2_k: int) -> list[dict]:
    if len(scored_ok) <= pass2_k:
        return list(scored_ok)
    by_delta = sorted(
        scored_ok,
        key=lambda r: (
            -(
                r["sf0_raw"]
                + 0.005 * max(-14.0, min(15.0, r["d_bern_max"]))
                + 0.03 * min(max(0, r["n_seeds"] - 1), 3)
            ),
            -r["sf0_delta"],
            r["raw_ik14"],
        ),
    )
    by_s15 = sorted(
        scored_ok,
        key=lambda r: (-(r["sf0_delta"] * 2.0 + 0.15 * r["stage15"]), r["raw_ik14"]),
    )
    by_s15_only = sorted(scored_ok, key=lambda r: (-r["stage15"], r["raw_ik14"]))
    by_exact = sorted(
        scored_ok, key=lambda r: (-r["exact"], -r["stage15"], r["raw_ik14"])
    )
    by_ana = sorted(
        [r for r in scored_ok if r.get("origin") == "analog_pf0"],
        key=lambda r: (-(r["sf0_delta"] * 1.5 + 0.25 * r["stage15"]), r["raw_ik14"]),
    )
    by_conv = sorted(
        [r for r in scored_ok if int(r.get("n_seeds", 0)) >= 2],
        key=lambda r: (
            -int(r.get("n_s98", 0)),
            -int(r.get("n_seeds", 0)),
            -r["sf0_delta"],
            r["raw_ik14"],
        ),
    )
    by_sfd = sorted(
        scored_ok, key=lambda r: (-r["sf0_delta"], -r["sf0_raw"], r["raw_ik14"])
    )

    kept: list[dict] = []
    seen_k: set[str] = set()

    def _add_from(seq: list[dict], max_new: int) -> None:
        added = 0
        for rec in seq:
            if len(kept) >= pass2_k or added >= max_new:
                break
            if rec["key"] in seen_k:
                continue
            seen_k.add(rec["key"])
            kept.append(rec)
            added += 1

    k_prot = 1 if pass2_k <= 10 else min(3, pass2_k // 6)
    n_main = max(2, pass2_k - 4 * k_prot) if pass2_k >= 6 else max(1, pass2_k - 2)
    _add_from(by_delta, n_main)
    _add_from(by_ana, k_prot)
    _add_from(by_exact, k_prot)
    _add_from(by_s15_only, k_prot)
    _add_from(by_conv, k_prot)
    _add_from(by_ana, 1)
    _add_from(by_delta, pass2_k)
    _add_from(by_s15, pass2_k)
    _add_from(by_sfd, pass2_k)
    return kept[:pass2_k]


def build_4bench_replay_cache(
    rl_ckpt: Path,
    motif_table: np.ndarray,
    device: torch.device,
    load_rl_fn,
    output_path: Path,
    benches: tuple[str, ...] = (
        "bench57_c3",
        "bench57_c2",
        "bench_main_450",
        "bench_ead_153",
    ),
    scorer_override: Path | None = None,
    rerank_weights_path: Path = DEFAULT_RERANK_WEIGHTS,
    specflux_dir: Path = DEFAULT_SPECFLUX_DIR,
    crv2_dir: Path = DEFAULT_CRV2_DIR,
    e180_path: Path = DEFAULT_E180_PATH,
    ref_dir: Path = DEFAULT_REF_DIR,
    v7_folds: tuple[Path, ...] = DEFAULT_V7_FOLDS,
    v6_ckpt: Path = DEFAULT_V6_CKPT,
    lib_tau: float = 0.825,
    max_s98_seeds: int = 8,
    max_ref_seeds: int = 8,
    max_analog_seeds: int = 16,
    include_pf1: bool = True,
    pf1_min_prob: float = 0.05,
    beam_width: int = 12,
    branch_k: int = 14,
    steps: int = 6,
    min_sw: int = 2,
    min_hyp: int = 0,
    min_unit: int = 2,
    min_ws: int = 2,
    min_xf: int = 4,
    diverse_sim: float = 0.90,
    diverse_pen: float = 1.5,
    pass1_budget: int = 40,
    pass2_k: int = 16,
) -> dict:
    t_all = time.perf_counter()
    _ensure_external_pkgs()
    from enveda_casmi.specflux.inference import SpecFluxPredictor
    from enveda_casmi.specsearch.search import score_molecules_specflux_batched

    e180_only = frozenset(
        str(x) for x in json.loads(e180_path.read_text(encoding="utf-8"))
    )
    rr_weights, rr_floors = (
        load_reranker_config(rerank_weights_path)
        if rerank_weights_path.exists()
        else (
            {
                "v7": 0.124,
                "fp_bern": 0.473,
                "exact": 0.299,
                "prox": 0.292,
                "motif": 0.247,
            },
            dict(FEATURE_SCALE_FLOORS),
        )
    )
    key_cache: dict[str, tuple[str | None, str | None]] = {}
    ct_bits_cache: dict[str, np.ndarray | None] = {}
    clv_cache: dict[str, object] = {}

    bench_state: dict[str, dict] = {}
    for bname in benches:
        spec = BENCH_SPECS[bname]
        sub_order, sub_lists = _read_submission(spec.sub_in)
        lib_max = _read_lib_max(spec.audit_in)
        gt_map = _read_gt(spec.solution_csv, set(sub_order), key_cache)

        open_ids = [
            m
            for m in sub_order
            if m in lib_max
            and not (math.isfinite(lib_max[m]) and lib_max[m] >= lib_tau)
        ]
        open_set = set(open_ids)

        parent_fired: dict[str, dict] = {}
        parent_all: dict[str, dict] = {}
        with spec.parent_audit.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, strict=True):
                mid = str(r["molecule_id"])
                parent_all[mid] = r
                if mid not in open_set:
                    continue
                wi = int(r.get("would_insert") or 0)
                al = int(r.get("applied_live") or 0)
                if wi > 0 or al > 0:
                    try:
                        cr5 = float(r["best_cr5"])
                        rel = float(r["best_rel_margin"])
                    except (KeyError, ValueError, TypeError):
                        cr5 = float("nan")
                        rel = float("nan")
                    parent_fired[mid] = {
                        "smiles": str(r.get("best_smiles") or "").strip(),
                        "src": str(r.get("best_src") or "").strip(),
                        "cr_val": cr5,
                        "rel_margin": rel,
                        "would_insert": wi,
                        "applied_live": al,
                    }

        ss_live: dict[str, dict] = {}
        with spec.ss_audit.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, strict=True):
                mid = str(r["molecule_id"])
                if mid not in open_set or mid in parent_fired:
                    continue
                if int(r.get("applied_live") or 0) > 0:
                    ss_live[mid] = {
                        "smiles": str(r["best_smiles"]).strip(),
                        "branch": str(r["best_branch"]).strip(),
                        "op": str(r["best_op"]).strip(),
                        "src": str(r["best_src"]).strip(),
                        "n_seeds": int(r.get("best_n_seeds") or 0),
                        "n_s98": int(r.get("best_n_s98") or 0),
                        "w_inv": float(r.get("best_w_inv") or 0.0),
                        "n_db": int(r.get("best_n_db") or 0),
                        "sf_raw": float(r["best_sf_raw"]),
                        "sf_delta": float(r["best_sf_delta"]),
                        "d_bern_max": float(r["best_d_bern_max"]),
                        "cr_val": float(r["best_cr5"]),
                        "db_best_cr": float(r["db_best_cr5"]),
                        "rel_margin": float(r["best_rel_margin"]),
                    }

        eligible_ids = [m for m in open_ids if m not in parent_fired]
        inp = np.load(spec.fpmax_npz, allow_pickle=True)
        inp_mids = [str(x) for x in inp["molecule_ids"]]
        inp_pos = {m: i for i, m in enumerate(inp_mids)}
        raw_probs = inp["refiner_probs"].astype(np.float32)
        fp_5f = raw_probs.mean(axis=0) if raw_probs.ndim == 3 else raw_probs
        f_arr = inp["formulas"]
        f_probs = inp["formula_probs"]

        mask_keys: set[str] = set()
        if spec.mask_gt_ref:
            for g in gt_map.values():
                if g["mk"]:
                    mask_keys.add(g["mk"])
                if g["rk"]:
                    mask_keys.add(g["rk"])
        ref_idx = MaskedClass3RefIndex(ref_dir, mask_keys)

        spec_map = molecule_spectra(spec.test_parquet, sorted(open_set))
        sf_queries = load_specflux_queries_from_parquets((spec.test_parquet,), open_set)

        rl_tasks: list[OpenSearchTask] = []
        mol_meta: dict[str, dict] = {}
        for mid in eligible_ids:
            pos = inp_pos.get(mid)
            sp = spec_map.get(mid)
            if pos is None or sp is None:
                continue
            p_vec = fp_5f[pos]
            if not np.all(np.isfinite(p_vec)):
                continue
            s98_list = sub_lists.get(mid, [])
            if not s98_list:
                continue
            lo_f64 = _bernoulli_log_odds(p_vec)
            base_berns = []
            for s in s98_list[:6]:
                bm = Chem.MolFromSmiles(s)
                if bm is not None:
                    base_berns.append(_fp_bern_taut_aware(bm, lo_f64))
            base_fp_bern = max(base_berns) if base_berns else -1e9

            pf0_t = None
            target_mf = ""
            m0 = Chem.MolFromSmiles(s98_list[0])
            if m0 is not None:
                pf0_t = _safe_formula_counts(m0)
                if pf0_t is not None:
                    target_mf = rdMolDescriptors.CalcMolFormula(m0)
            if pf0_t is None:
                pf0_vec = f_arr[pos][0]
                pf0_t = tuple(int(v) for v in pf0_vec.tolist())
                target_mf = _formula_str_from_vec(pf0_vec)
            if not target_mf or sum(pf0_t) <= 0:
                continue
            pf0_arr = np.asarray(pf0_t, dtype=np.int16)
            pf0_fh, pf0_ihd = target_formula_to_invariants(pf0_arr)

            same_s98: list[str] = []
            seen_ik: set[str] = set()
            seed_raw: list[tuple[str, str, int, np.ndarray | None, int | None]] = []
            for s in s98_list[:25]:
                cm = Chem.MolFromSmiles(s)
                if cm is None:
                    continue
                Chem.RemoveStereochemistry(cm)
                if rdMolDescriptors.CalcMolFormula(cm) != target_mf:
                    continue
                ik = _raw_ik14(cm)
                if ik and ik in seen_ik:
                    continue
                cs = Chem.MolToSmiles(cm, isomericSmiles=False)
                if ik:
                    seen_ik.add(ik)
                same_s98.append(cs)
                if len(same_s98) <= max_s98_seeds:
                    seed_raw.append((cs, "s98_pf0", len(same_s98), pf0_fh, pf0_ihd))

            ref_added = 0
            for s in ref_idx.top_same(p_vec, pf0_t, max(16, max_ref_seeds * 2)):
                dm = Chem.MolFromSmiles(s)
                if dm is None:
                    continue
                Chem.RemoveStereochemistry(dm)
                ik = _raw_ik14(dm)
                if ik and (ik in seen_ik or ik in mask_keys):
                    continue
                cs = Chem.MolToSmiles(dm, isomericSmiles=False)
                if (
                    spec.mask_gt_ref
                    and mid in gt_map
                    and _is_truth_smi(cs, gt_map[mid], key_cache)
                ):
                    continue
                if ik:
                    seen_ik.add(ik)
                seed_raw.append((cs, "ref_pf0", 0, pf0_fh, pf0_ihd))
                ref_added += 1
                if ref_added >= max_ref_seeds:
                    break

            if max_analog_seeds > 0:
                ana_added = 0
                for s in ref_idx.top_analogs(
                    p_vec,
                    pf0_arr,
                    k=max(16, max_analog_seeds * 2),
                    max_heavy_l1=13,
                    motif_deltas=MOTIF_F_HEAVY,
                    max_atomic_l1=3,
                ):
                    dm = Chem.MolFromSmiles(s)
                    if dm is None:
                        continue
                    Chem.RemoveStereochemistry(dm)
                    ik = _raw_ik14(dm)
                    if ik and (ik in seen_ik or ik in mask_keys):
                        continue
                    cs = Chem.MolToSmiles(dm, isomericSmiles=False)
                    if (
                        spec.mask_gt_ref
                        and mid in gt_map
                        and _is_truth_smi(cs, gt_map[mid], key_cache)
                    ):
                        continue
                    if ik:
                        seen_ik.add(ik)
                    seed_raw.append((cs, "analog_pf0", 0, pf0_fh, pf0_ihd))
                    ana_added += 1
                    if ana_added >= max_analog_seeds:
                        break

            pa_row = parent_all.get(mid)
            if pa_row is not None:
                psmi = str(pa_row.get("best_smiles") or "").strip()
                if psmi:
                    pm = Chem.MolFromSmiles(psmi)
                    if pm is not None:
                        Chem.RemoveStereochemistry(pm)
                        if rdMolDescriptors.CalcMolFormula(pm) == target_mf:
                            ik = _raw_ik14(pm)
                            cs = Chem.MolToSmiles(pm, isomericSmiles=False)
                            if (not ik or ik not in seen_ik) and not (
                                spec.mask_gt_ref
                                and mid in gt_map
                                and _is_truth_smi(cs, gt_map[mid], key_cache)
                            ):
                                if ik:
                                    seen_ik.add(ik)
                                seed_raw.append((cs, "parent_best", 0, pf0_fh, pf0_ihd))

            pf1_mf = ""
            pf1_same_seeds: list[str] = []
            if include_pf1:
                for pf_k, min_p, cap_r in ((1, pf1_min_prob, 4), (2, 0.03, 2)):
                    if f_arr.shape[1] <= pf_k or float(f_probs[pos][pf_k]) < min_p:
                        continue
                    pfk_vec = f_arr[pos][pf_k]
                    pfk_t = tuple(int(v) for v in pfk_vec.tolist())
                    if pfk_t == pf0_t or sum(pfk_t) <= 0:
                        continue
                    pfk_mf = _formula_str_from_vec(pfk_vec)
                    pfk_fh, pfk_ihd = target_formula_to_invariants(pfk_vec)
                    if pf_k == 1:
                        pf1_mf = pfk_mf
                    pfk_s98_n = 0
                    for s in s98_list[:25]:
                        cm = Chem.MolFromSmiles(s)
                        if cm is None:
                            continue
                        Chem.RemoveStereochemistry(cm)
                        if rdMolDescriptors.CalcMolFormula(cm) != pfk_mf:
                            continue
                        ik = _raw_ik14(cm)
                        cs = Chem.MolToSmiles(cm, isomericSmiles=False)
                        if ik and ik in seen_ik:
                            continue
                        if ik:
                            seen_ik.add(ik)
                        pf1_same_seeds.append(cs)
                        if pfk_s98_n < cap_r:
                            seed_raw.append((cs, f"s98_pf{pf_k}", 0, pfk_fh, pfk_ihd))
                            pfk_s98_n += 1
                    pfk_ref_n = 0
                    for s in ref_idx.top_same(p_vec, pfk_t, cap_r * 2):
                        dm = Chem.MolFromSmiles(s)
                        if dm is None:
                            continue
                        Chem.RemoveStereochemistry(dm)
                        ik = _raw_ik14(dm)
                        if ik and (ik in seen_ik or ik in mask_keys):
                            continue
                        cs = Chem.MolToSmiles(dm, isomericSmiles=False)
                        if (
                            spec.mask_gt_ref
                            and mid in gt_map
                            and _is_truth_smi(cs, gt_map[mid], key_cache)
                        ):
                            continue
                        if ik:
                            seen_ik.add(ik)
                        pf1_same_seeds.append(cs)
                        seed_raw.append((cs, f"ref_pf{pf_k}", 0, pfk_fh, pfk_ihd))
                        pfk_ref_n += 1
                        if pfk_ref_n >= cap_r:
                            break

            seed_entries: list[tuple[GraphState, str, int, int]] = []
            seen_h: set[tuple[int, tuple[int, ...], int]] = set()
            for idx_s, (cs, orig, s98_r, tfh, tihd) in enumerate(seed_raw):
                st = state_from_smiles(cs, target_f_heavy=tfh, target_ihd=tihd)
                if st is None:
                    continue
                s_key = (
                    st.wl3_ki,
                    tuple(st.target_f_heavy.tolist()),
                    int(st.target_ihd_eff),
                )
                if s_key in seen_h:
                    continue
                if spec.mask_gt_ref and mid in gt_map:
                    mchk = st.to_rdkit_mol()
                    if mchk is None:
                        continue
                    cs_chk = Chem.MolToSmiles(mchk, isomericSmiles=False)
                    if _is_truth_smi(cs_chk, gt_map[mid], key_cache):
                        continue
                seen_h.add(s_key)
                seed_entries.append((st, orig, idx_s, s98_r))

            if not seed_entries:
                continue
            rl_tasks.append(
                OpenSearchTask(
                    mid=mid,
                    seed_entries=seed_entries,
                    spectra=sp,
                    pred_fp=p_vec,
                )
            )
            mol_meta[mid] = {
                "target_mf": target_mf,
                "pf1_mf": pf1_mf,
                "same_s98": same_s98[:6] if same_s98 else s98_list[:6],
                "pf1_same_seeds": pf1_same_seeds[:8],
                "base_fp_bern": base_fp_bern,
                "lo_f64": lo_f64,
                "base_idx": _prepare_base_index(s98_list),
            }

        del ref_idx
        gc.collect()
        bench_state[bname] = {
            "spec": spec,
            "sub_order": sub_order,
            "sub_lists": sub_lists,
            "lib_max": lib_max,
            "open_ids": open_ids,
            "parent_fired": parent_fired,
            "ss_live": ss_live,
            "eligible_ids": eligible_ids,
            "gt_map": gt_map,
            "spec_map": spec_map,
            "sf_queries": sf_queries,
            "rl_tasks": rl_tasks,
            "mol_meta": mol_meta,
        }
        print(
            f"[prep {bname}] open={len(open_ids)} parent={len(parent_fired)} "
            f"ss_live={len(ss_live)} rl_tasks={len(rl_tasks)}",
            flush=True,
        )

    rl_model, rl_scorer_path, _ = load_rl_fn(
        rl_ckpt, device, scorer_override=scorer_override
    )
    rl_model.eval()
    stage_timings: dict[str, float] = {}
    t_rl_tot = 0.0
    for bname in benches:
        bs = bench_state[bname]
        tasks = bs["rl_tasks"]
        ana_elig = {t.mid for t in tasks if t.mid not in bs["ss_live"]}
        archives, r_seeds, r_s98, eval_cnts, rl_s = (
            search_open_molecules_with_analog_beam(
                rl_model,
                tasks,
                device,
                motif_table=motif_table,
                analog_eligible_mids=ana_elig,
                beam_width=beam_width,
                analog_beam_width=8,
                branch_k=branch_k,
                steps=steps,
                min_sw=min_sw,
                min_hyp=min_hyp,
                min_unit=min_unit,
                min_ws=min_ws,
                min_xf=min_xf,
                diverse_sim=diverse_sim,
                diverse_pen=diverse_pen,
            )
        )
        t_rl_tot += rl_s
        bs["rl_sec"] = round(rl_s, 2)
        bs["mean_evals"] = round(float(np.mean(eval_cnts)) if eval_cnts else 0.0, 1)

        pass1_by_mid: dict[str, list[dict]] = {}
        archive_diag: dict[str, dict] = {}
        t_filt = time.perf_counter()
        for task, arch, rs_map, r98_map in zip(
            tasks, archives, r_seeds, r_s98, strict=True
        ):
            mid = task.mid
            meta = bs["mol_meta"][mid]
            gt = bs["gt_map"].get(mid)
            base_raw_rks = {ork for _, ork, _ in meta["base_idx"] if ork}

            short_ghs = _preselect_archive_hashes(
                arch, rs_map, r98_map, rr_weights, rr_floors, cap_total=110
            )
            by_rk: dict[str, dict] = {}
            for gh in short_ghs:
                cand = arch[gh]
                mol = cand.state.to_rdkit_mol()
                if mol is None or implausible(mol):
                    continue
                Chem.RemoveStereochemistry(mol)
                rk = _raw_ik14(mol)
                if not rk or rk in e180_only or rk in base_raw_rks:
                    continue
                csmi = Chem.MolToSmiles(mol, isomericSmiles=False)
                chkey = _heavy_formula_key(mol)
                mf_str = rdMolDescriptors.CalcMolFormula(mol)
                s_set = set(rs_map.get(gh, ()))
                s98_set = set(r98_map.get(gh, ()))
                d_v7_p = (
                    float(cand.v7 - cand.parent_v7) if cand.parent_v7 != 0.0 else 0.0
                )
                d_ei_p = (
                    float(cand.exp_int - cand.parent_exp_int)
                    if cand.parent_exp_int != 0.0
                    else 0.0
                )
                prev = by_rk.get(rk)
                if prev is None:
                    by_rk[rk] = {
                        "smiles": csmi,
                        "key": rk,
                        "raw_ik14": rk,
                        "mf": mf_str,
                        "is_pf1": mf_str != meta["target_mf"],
                        "origin": cand.origin,
                        "step": cand.step,
                        "stage1": float(cand.stage1),
                        "v7": float(cand.v7),
                        "fp_bern": float(cand.fp_bern),
                        "exact": float(cand.exact),
                        "prox": float(cand.prox),
                        "motif": float(cand.motif),
                        "exp_int": round(float(cand.exp_int), 5),
                        "d_v7_parent": round(d_v7_p, 5),
                        "d_exp_int": round(d_ei_p, 5),
                        "_mol": mol,
                        "_chkey": chkey,
                        "_seeds": s_set,
                        "_s98": s98_set,
                    }
                else:
                    prev["_seeds"].update(s_set)
                    prev["_s98"].update(s98_set)
                    prev["step"] = min(prev["step"], cand.step)
                    if cand.stage1 > prev["stage1"]:
                        prev["smiles"] = csmi
                        prev["mf"] = mf_str
                        prev["is_pf1"] = mf_str != meta["target_mf"]
                        prev["stage1"] = float(cand.stage1)
                        prev["v7"] = float(cand.v7)
                        prev["fp_bern"] = float(cand.fp_bern)
                        prev["exact"] = float(cand.exact)
                        prev["prox"] = float(cand.prox)
                        prev["motif"] = float(cand.motif)
                        prev["exp_int"] = round(float(cand.exp_int), 5)
                        prev["d_v7_parent"] = round(d_v7_p, 5)
                        prev["d_exp_int"] = round(d_ei_p, 5)
                        prev["origin"] = cand.origin
                        prev["_mol"] = mol
                        prev["_chkey"] = chkey

            all_novel = list(by_rk.values())
            for rec in all_novel:
                rec["n_seeds"] = len(rec.pop("_seeds"))
                s98_r = rec.pop("_s98")
                rec["n_s98"] = len(s98_r)
                rec["w_inv"] = round(sum(1.0 / float(r) for r in s98_r), 4)

            if all_novel:
                s15 = _stage15_scores(all_novel, rr_weights, rr_floors)
                for rec, v15 in zip(all_novel, s15.tolist(), strict=True):
                    rec["stage15"] = round(float(v15), 5)

            s1_ord = sorted(all_novel, key=lambda r: -r["stage1"])
            s15_ord = sorted(all_novel, key=lambda r: -r["stage15"])
            ex_ord = sorted(all_novel, key=lambda r: -r["exact"])
            cleav_ord = sorted(
                all_novel, key=lambda r: -(r["v7"] + 2.0 * r["motif"])
            )
            s1_rank = {r["raw_ik14"]: i + 1 for i, r in enumerate(s1_ord)}
            s15_rank = {r["raw_ik14"]: i + 1 for i, r in enumerate(s15_ord)}

            conv_ord = sorted(
                [r for r in all_novel if r["n_seeds"] >= 2],
                key=lambda r: (-r["n_seeds"], -r["n_s98"], -r["w_inv"], -r["stage15"]),
            )
            ana_ord = sorted(
                [r for r in all_novel if r["origin"] == "analog_pf0"],
                key=lambda r: (-r["stage15"], -r["exact"]),
            )
            picked: list[dict] = []
            seen_pk_mk: set[str] = set()
            seen_pk_rk: set[str] = set()
            rejected_rk: set[str] = set()
            for bucket, cap in (
                (s15_ord, 14),
                (ex_ord, 8),
                (cleav_ord, 6),
                (conv_ord, 6),
                (ana_ord, 6),
            ):
                if len(picked) >= pass1_budget:
                    break
                cnt_b = 0
                for rec in bucket:
                    if len(picked) >= pass1_budget or cnt_b >= cap:
                        break
                    rk_i = rec["raw_ik14"]
                    if rk_i in seen_pk_rk or rk_i in rejected_rk:
                        continue
                    smi_c = rec["smiles"]
                    if smi_c in key_cache and smi_c in ct_bits_cache:
                        mk, rk2 = key_cache[smi_c]
                        ct_b = ct_bits_cache[smi_c]
                    else:
                        rk2 = _raw_ik14(rec["_mol"])
                        mk = None
                        ct_b = None
                        with contextlib.suppress(ValueError, RuntimeError, TypeError):
                            ct_m = canonical_tautomer(Chem.Mol(rec["_mol"]))
                            if ct_m is not None:
                                kk = molecule_key(ct_m)
                                mk = kk[:14] if kk else None
                                on_b = _MG.GetFingerprint(ct_m).GetOnBits()
                                ct_b = (
                                    np.fromiter(on_b, dtype=np.int64, count=len(on_b))
                                    if len(on_b) > 0
                                    else np.empty(0, dtype=np.int64)
                                )
                            else:
                                kk = molecule_key(rec["_mol"])
                                mk = kk[:14] if kk else None
                        key_cache[smi_c] = (mk, rk2)
                        ct_bits_cache[smi_c] = ct_b
                    rk_u = rk2 or rk_i
                    dedup_k = mk or rk_u
                    if (
                        not rk_u
                        or rk_u in e180_only
                        or (mk and mk in e180_only)
                        or dedup_k in seen_pk_mk
                        or _is_base_tautomer_dup_fast(
                            mk, rk_u, rec["_chkey"], meta["base_idx"], key_cache
                        )
                    ):
                        rejected_rk.add(rk_i)
                        continue
                    seen_pk_rk.add(rk_i)
                    seen_pk_mk.add(dedup_k)
                    if meta["base_fp_bern"] > -1e8:
                        s_raw = _fp_bern(rec["_mol"], meta["lo_f64"])
                        s_best = (
                            max(s_raw, float(meta["lo_f64"][ct_b].sum()))
                            if (ct_b is not None and len(ct_b) > 0)
                            else s_raw
                        )
                        d_bern_v = float(s_best - meta["base_fp_bern"])
                    else:
                        d_bern_v = -1e9
                    rec["d_bern_max"] = d_bern_v
                    clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
                    clean_rec["key"] = dedup_k
                    clean_rec["raw_ik14"] = rk_u
                    clean_rec["s1_rank"] = s1_rank[rk_i]
                    clean_rec["s15_rank"] = s15_rank[rk_i]
                    picked.append(clean_rec)
                    cnt_b += 1
            pass1_by_mid[mid] = picked

            if gt is not None:
                hit_rec = None
                for rec in s15_ord:
                    if gt["rk"] and rec["raw_ik14"] == gt["rk"]:
                        hit_rec = rec
                        break
                if hit_rec is None and gt["mk"] and gt["hkey"]:
                    for rec in s15_ord:
                        if rec["_chkey"] == gt["hkey"]:
                            mk_chk, _ = _metric_and_ik14(rec["smiles"], key_cache)
                            if mk_chk == gt["mk"]:
                                hit_rec = rec
                                break
                if hit_rec is not None:
                    rk_h = hit_rec["raw_ik14"]
                    h_db = hit_rec.get("d_bern_max")
                    if h_db is None:
                        h_db = (
                            _fp_bern_taut_aware(hit_rec["_mol"], meta["lo_f64"])
                            - meta["base_fp_bern"]
                            if meta["base_fp_bern"] > -1e8
                            else -1e9
                        )
                    archive_diag[mid] = {
                        "reached_novel": True,
                        "s1_rank": s1_rank[rk_h],
                        "s15_rank": s15_rank[rk_h],
                        "in_pass1": rk_h in seen_pk_rk,
                        "d_bern_max": round(float(h_db), 3),
                        "step": hit_rec["step"],
                        "n_seeds": hit_rec["n_seeds"],
                        "n_s98": hit_rec["n_s98"],
                        "w_inv": hit_rec["w_inv"],
                        "exact": round(hit_rec["exact"], 3),
                        "prox": round(hit_rec["prox"], 3),
                        "origin": hit_rec["origin"],
                        "is_pf1": hit_rec["is_pf1"],
                        "n_novel_total": len(all_novel),
                    }
        filt_s = round(time.perf_counter() - t_filt, 2)
        bs["pass1_by_mid"] = pass1_by_mid
        bs["archive_diag"] = archive_diag
        bs["rl_tasks"] = []
        del archives, r_seeds, r_s98
        print(
            f"[rl {bname}] sec={bs['rl_sec']} filt={filt_s}s evals={bs['mean_evals']} "
            f"p1_cands={sum(len(v) for v in pass1_by_mid.values())} "
            f"novel_truths_reached={len(archive_diag)} "
            f"in_pass1={sum(1 for d in archive_diag.values() if d['in_pass1'])}",
            flush=True,
        )

    stage_timings["rl_search_s"] = round(t_rl_tot, 2)
    del rl_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    t_sf0 = time.perf_counter()
    sf_predictor = SpecFluxPredictor.load([specflux_dir], device=device, use_fp16=True)
    sf_parsed_cache: dict[str, tuple[object, object]] = {}
    for bname in benches:
        bs = bench_state[bname]
        mol_cands_p1: list[tuple[str, list[str], list[dict]]] = []
        ref_lens: dict[str, tuple[int, int]] = {}
        for mid, cands in bs["pass1_by_mid"].items():
            if not cands or not bs["sf_queries"].get(mid):
                continue
            meta = bs["mol_meta"][mid]
            refs_pf0 = list(meta["same_s98"])
            refs_pf1 = list(meta["pf1_same_seeds"])
            all_smis = refs_pf0 + refs_pf1 + [c["smiles"] for c in cands]
            mol_cands_p1.append((mid, all_smis, bs["sf_queries"][mid]))
            ref_lens[mid] = (len(refs_pf0), len(refs_pf1))
        sf0_res, _, _, _ = score_molecules_specflux_batched(
            sf_predictor,
            mol_cands_p1,
            workers=1,
            base_graph_batch=128,
            use_missing_token=True,
            model_indices=[0],
            parsed_cache=sf_parsed_cache,
        )
        pass2_by_mid: dict[str, list[dict]] = {}
        for mid, cands in bs["pass1_by_mid"].items():
            arr = sf0_res.get(mid)
            if arr is None:
                continue
            n0, n1 = ref_lens[mid]
            ref_pf0_vals = [
                float(x) for x in arr[:n0] if math.isfinite(float(x)) and x > -1e8
            ]
            ref_pf1_vals = [
                float(x)
                for x in arr[n0 : n0 + n1]
                if math.isfinite(float(x)) and x > -1e8
            ]
            if not ref_pf0_vals and not ref_pf1_vals:
                continue
            ref_base_pf0 = max(ref_pf0_vals) if ref_pf0_vals else max(ref_pf1_vals)
            ref_base_pf1 = max(ref_pf0_vals + ref_pf1_vals)
            off = n0 + n1
            scored_ok = []
            for j, rec in enumerate(cands):
                sc0 = float(arr[off + j])
                if not math.isfinite(sc0) or sc0 <= -1e8:
                    continue
                rb0 = ref_base_pf1 if rec["is_pf1"] else ref_base_pf0
                rec["sf0_raw"] = round(sc0, 5)
                rec["sf0_delta"] = round(sc0 - rb0, 5)
                scored_ok.append(rec)
            eff_p2_k = min(8, pass2_k) if mid in bs["ss_live"] else pass2_k
            pass2_by_mid[mid] = select_pass2_candidates(scored_ok, eff_p2_k)

        mol_cands_p2: list[tuple[str, list[str], list[dict]]] = []
        ref_lens_p2: dict[str, tuple[int, int]] = {}
        for mid, cands in pass2_by_mid.items():
            if not cands or not bs["sf_queries"].get(mid):
                continue
            meta = bs["mol_meta"][mid]
            refs_pf0 = list(meta["same_s98"])
            refs_pf1 = list(meta["pf1_same_seeds"])
            all_smis = refs_pf0 + refs_pf1 + [c["smiles"] for c in cands]
            mol_cands_p2.append((mid, all_smis, bs["sf_queries"][mid]))
            ref_lens_p2[mid] = (len(refs_pf0), len(refs_pf1))
        sf5_res, _, _, _ = score_molecules_specflux_batched(
            sf_predictor,
            mol_cands_p2,
            workers=1,
            base_graph_batch=128,
            use_missing_token=True,
            model_indices=[0, 1, 2, 3, 4],
            parsed_cache=sf_parsed_cache,
        )
        for mid, cands in pass2_by_mid.items():
            arr = sf5_res.get(mid)
            if arr is None:
                continue
            n0, n1 = ref_lens_p2[mid]
            ref_pf0_vals = [
                float(x) for x in arr[:n0] if math.isfinite(float(x)) and x > -1e8
            ]
            ref_pf1_vals = [
                float(x)
                for x in arr[n0 : n0 + n1]
                if math.isfinite(float(x)) and x > -1e8
            ]
            if not ref_pf0_vals and not ref_pf1_vals:
                continue
            ref_base_pf0 = max(ref_pf0_vals) if ref_pf0_vals else max(ref_pf1_vals)
            ref_base_pf1 = max(ref_pf0_vals + ref_pf1_vals)
            off = n0 + n1
            for j, rec in enumerate(cands):
                sc5 = float(arr[off + j])
                if not math.isfinite(sc5) or sc5 <= -1e8:
                    continue
                rb5 = ref_base_pf1 if rec["is_pf1"] else ref_base_pf0
                rec["sf_raw"] = round(sc5, 5)
                rec["sf_delta"] = round(sc5 - rb5, 5)
        bs["pass2_by_mid"] = pass2_by_mid
        print(
            f"[sf5 {bname}] p2_cands={sum(len(v) for v in pass2_by_mid.values())}",
            flush=True,
        )
    stage_timings["specflux_s"] = round(time.perf_counter() - t_sf0, 2)
    sf_parsed_cache.clear()
    del sf_predictor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cr_groups_all: list[dict] = []
    pc_tasks_all: list[tuple[tuple, list, dict]] = []
    pc_n_db_map: dict[tuple, int] = {}
    pc_cand_refs: list[tuple[tuple, dict]] = []

    for bname in benches:
        bs = bench_state[bname]
        b_groups: list[dict] = []
        for mid, cands in bs["pass2_by_mid"].items():
            passing = []
            for c in cands:
                if "sf_raw" not in c or c["sf_raw"] <= -1e8:
                    continue
                ok_a = c["sf_delta"] >= -0.14 and c["sf_raw"] >= 0.70
                ok_b = c["n_seeds"] >= 2 and c["sf_delta"] >= -0.18 and c["sf_raw"] >= 0.70
                if ok_a or ok_b:
                    c["sf_passed"] = True
                    passing.append(c)
            if not passing:
                continue
            s98_list = bs["sub_lists"].get(mid, [])
            db_by_fsig: dict[tuple[str, tuple], list[tuple[str, object]]] = {}
            want_mfs = {c["mf"] for c in passing}
            for s in s98_list[:25]:
                m = Chem.MolFromSmiles(s)
                if m is None:
                    continue
                mf = rdMolDescriptors.CalcMolFormula(m)
                if mf not in want_mfs:
                    continue
                cl = _fast_cleave_smi(s, clv_cache)
                if cl is None:
                    continue
                db_by_fsig.setdefault((mf, heavy_signature(cl.graph)), []).append((s, cl))

            gid = 0
            for c in passing:
                c_cl = _fast_cleave_smi(c["smiles"], clv_cache)
                if c_cl is None:
                    continue
                fsig = (c["mf"], heavy_signature(c_cl.graph))
                db_rows = db_by_fsig.get(fsig, [])[:24]
                c["n_db"] = len(db_rows)
                db_smis = [s for s, _ in db_rows]
                db_clvs = [cl for _, cl in db_rows]
                pc_key = ("rl", bname, mid, gid)
                pc_tasks_all.append((pc_key, db_clvs + [c_cl], bs["spec_map"][mid]))
                pc_n_db_map[pc_key] = len(db_rows)
                pc_cand_refs.append((pc_key, c))
                if len(db_rows) >= 2:
                    grp = {
                        "bench": bname,
                        "mid": mid,
                        "group_id": gid,
                        "n_db": len(db_rows),
                        "smiles": db_smis + [c["smiles"]],
                        "cleavages": db_clvs + [c_cl],
                        "cand": c,
                    }
                    b_groups.append(grp)
                    cr_groups_all.append(grp)
                gid += 1
        bs["cr_groups"] = b_groups

        for mid, ss_rec in bs["ss_live"].items():
            if mid not in bs["spec_map"]:
                continue
            ss_max_db = 24 if ss_rec.get("branch") in ("A", "B") else 25
            built = _build_pc_single_group_fast(
                ss_rec["smiles"],
                bs["sub_lists"][mid],
                clv_cache,
                exclude_cand=False,
                max_db=ss_max_db,
            )
            if built is not None:
                clvs, n_db = built
                pc_key = ("ss", bname, mid, 0)
                pc_tasks_all.append((pc_key, clvs, bs["spec_map"][mid]))
                pc_n_db_map[pc_key] = n_db

        for mid, pm in bs["parent_fired"].items():
            if mid not in bs["spec_map"] or not pm["smiles"]:
                continue
            p_base = (
                bs["sub_lists"][mid][:24]
                if int(pm.get("applied_live") or 0) > 0
                else bs["sub_lists"][mid][:25]
            )
            built = _build_pc_single_group_fast(
                pm["smiles"], p_base, clv_cache, exclude_cand=True, max_db=25
            )
            if built is not None:
                clvs, n_db = built
                pc_key = ("parent", bname, mid, 0)
                pc_tasks_all.append((pc_key, clvs, bs["spec_map"][mid]))
                pc_n_db_map[pc_key] = n_db

    spec_by_bench = {bn: bench_state[bn]["spec_map"] for bn in benches}
    sc_map_all, cr_nf_tot, t_cr_tot = _score_crv2_5fold(
        cr_groups_all, spec_by_bench, crv2_dir, device
    )
    for bname in benches:
        bs = bench_state[bname]
        for grp in bs["cr_groups"]:
            sc = sc_map_all.get((bname, grp["mid"], grp["group_id"]))
            if sc is None:
                continue
            n_db = grp["n_db"]
            arr_sc = np.asarray(sc, dtype=np.float64)
            if not np.all(np.isfinite(arr_sc)):
                continue
            db_best = float(np.max(arr_sc[:n_db]))
            c_val = float(arr_sc[n_db])
            grp["cand"]["cr_val"] = round(c_val, 5)
            grp["cand"]["db_best_cr"] = round(db_best, 5)
            grp["cand"]["rel_margin"] = round(c_val - db_best, 5)
            grp["cleavages"] = []
        print(
            f"[crv2 {bname}] groups={len(bs['cr_groups'])} sec={t_cr_tot} nf={cr_nf_tot}",
            flush=True,
        )
    stage_timings["crv2_s"] = round(t_cr_tot, 2)

    pc_paths: dict[str, Path] = {
        f"v7_f{i}": p for i, p in enumerate(v7_folds) if p.exists()
    }
    if v6_ckpt.exists():
        pc_paths["v6_f0"] = v6_ckpt
    pc_exp = (
        crv2_dir / "config" / "baseline.yaml"
        if (crv2_dir / "config" / "baseline.yaml").exists()
        else Path("configs/baseline.yaml")
    )
    pc_scores_all, pc_nf, pc_s = _score_pc_models(
        pc_tasks_all, pc_paths, pc_exp, device, batch_size=2
    )
    pc_tasks_all.clear()
    stage_timings["pc_s"] = pc_s
    print(
        f"[pc] tasks={len(pc_n_db_map)} models={list(pc_scores_all)} sec={pc_s} nf={pc_nf}",
        flush=True,
    )

    v7_keys = [k for k in pc_scores_all if k.startswith("v7_f")]

    def _pc_rel_summary(pc_key: tuple) -> dict:
        n_db = pc_n_db_map.get(pc_key, 0)
        out_d: dict[str, float] = {}
        v7_arrs = []
        for vk in v7_keys:
            arr = pc_scores_all[vk].get(pc_key)
            if arr is not None and len(arr) > n_db:
                a = np.asarray(arr, dtype=np.float64)
                if not np.all(np.isfinite(a)):
                    continue
                v7_arrs.append(a)
                if vk == "v7_f0" and n_db > 0:
                    out_d["pc_v7f0_rel"] = round(float(a[n_db] - np.max(a[:n_db])), 5)
        if v7_arrs:
            ens = np.mean(v7_arrs, axis=0)
            out_d["pc5_val"] = round(float(ens[n_db]), 5)
            if n_db > 0:
                out_d["db_best_pc5"] = round(float(np.max(ens[:n_db])), 5)
                out_d["pc5_rel"] = round(float(ens[n_db] - np.max(ens[:n_db])), 5)
        if "v6_f0" in pc_scores_all and n_db > 0:
            arr6 = pc_scores_all["v6_f0"].get(pc_key)
            if arr6 is not None and len(arr6) > n_db:
                a6 = np.asarray(arr6, dtype=np.float64)
                if np.all(np.isfinite(a6)):
                    out_d["pc_v6_rel"] = round(float(a6[n_db] - np.max(a6[:n_db])), 5)
        return out_d

    for pc_key, cand_ref in pc_cand_refs:
        cand_ref.update(_pc_rel_summary(pc_key))

    payload: dict = {
        "meta": {
            "rl_ckpt": str(rl_ckpt),
            "scorer_ckpt": str(rl_scorer_path),
            "lib_tau": lib_tau,
            "beam_width": beam_width,
            "branch_k": branch_k,
            "steps": steps,
            "min_sw": min_sw,
            "min_hyp": min_hyp,
            "min_unit": min_unit,
            "min_ws": min_ws,
            "min_xf": min_xf,
            "max_analog_seeds": max_analog_seeds,
            "include_pf1": include_pf1,
            "pass1_budget": pass1_budget,
            "pass2_k": pass2_k,
            "cr_nonfinite": cr_nf_tot,
            "pc_nonfinite": pc_nf,
            "timings": stage_timings,
            "total_sec": round(time.perf_counter() - t_all, 2),
        },
        "benches": {},
    }

    for bname in benches:
        bs = bench_state[bname]
        for mid, ss_rec in bs["ss_live"].items():
            ss_rec.update(_pc_rel_summary(("ss", bname, mid, 0)))
        for mid, pm in bs["parent_fired"].items():
            pm.update(_pc_rel_summary(("parent", bname, mid, 0)))

        rl_cands_clean: dict[str, list[dict]] = {}
        for mid, cands in bs["pass2_by_mid"].items():
            gt = bs["gt_map"].get(mid)
            cleaned = []
            for c in cands:
                rec = dict(c)
                rec["is_hit"] = bool(
                    gt is not None
                    and (
                        (rec["key"] == gt["mk"] and gt["mk"])
                        or (rec["raw_ik14"] == gt["rk"] and gt["rk"])
                    )
                )
                cleaned.append(rec)
            rl_cands_clean[mid] = cleaned

        mol_group_keys = {
            mid: (gt["mk"] or gt["rk"] or mid) for mid, gt in bs["gt_map"].items()
        }
        payload["benches"][bname] = {
            "rl_sec": bs["rl_sec"],
            "mean_evals": bs["mean_evals"],
            "n_total": len(bs["sub_order"]),
            "n_open": len(bs["open_ids"]),
            "open_ids": bs["open_ids"],
            "mol_group_keys": mol_group_keys,
            "parent_fired": bs["parent_fired"],
            "ss_live": bs["ss_live"],
            "rl_cands": rl_cands_clean,
            "archive_diag": bs["archive_diag"],
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _eval_lists_mrr(
    order: list[str],
    lists: dict[str, list[str]],
    gt_map: dict[str, dict],
    key_cache: dict[str, tuple[str | None, str | None]],
) -> dict:
    n = len(order)
    hit1 = hit3 = hit25 = 0
    mrr_sum = 0.0
    ranks: dict[str, int | None] = {}
    for mid in order:
        gt = gt_map.get(mid)
        r_found = None
        if gt is not None:
            for idx, smi in enumerate(lists[mid][:25], 1):
                if _is_truth_smi(smi, gt, key_cache):
                    r_found = idx
                    break
        ranks[mid] = r_found
        if r_found is not None:
            hit25 += 1
            mrr_sum += 1.0 / float(r_found)
            if r_found == 1:
                hit1 += 1
            if r_found <= 3:
                hit3 += 1
    den = max(1, n)
    return {
        "n": n,
        "hit1": hit1,
        "hit3": hit3,
        "hit25": hit25,
        "mrr": round(mrr_sum / float(den), 6),
        "ranks": ranks,
    }


def _cand_guard_features(c: dict) -> np.ndarray | None:
    if not c.get("sf_passed", False):
        return None
    if "sf_raw" not in c or not math.isfinite(float(c["sf_raw"])):
        return None
    if float(c["sf_raw"]) <= -1e8:
        return None
    pc5_v = c.get("pc5_rel")
    has_pc5 = 1.0 if (pc5_v is not None and math.isfinite(float(pc5_v))) else 0.0
    pc5_rel = float(np.clip(float(pc5_v), -8.0, 8.0)) if has_pc5 > 0.5 else 0.0
    cr_v = c.get("rel_margin")
    has_cr = 1.0 if (cr_v is not None and math.isfinite(float(cr_v))) else 0.0
    cr_rel = float(np.clip(float(cr_v), -8.0, 8.0)) if has_cr > 0.5 else 0.0
    d_bern = float(c.get("d_bern_max", -20.0))
    if not math.isfinite(d_bern):
        d_bern = -20.0
    return np.array(
        [
            math.log1p(max(0, int(c.get("n_seeds", 0)))),
            math.log1p(max(0, int(c.get("n_s98", 0)))),
            float(np.clip(float(c.get("w_inv", 0.0)), 0.0, 5.0)),
            float(np.clip(float(c["sf_raw"]), -2.0, 3.0)),
            float(np.clip(float(c.get("sf_delta", 0.0)), -2.0, 2.0)),
            pc5_rel,
            has_pc5,
            float(np.clip(float(c.get("exact", 0.0)), -15.0, 15.0)),
            float(np.clip(float(c.get("prox", 0.0)), 0.0, 1.0)),
            cr_rel,
            has_cr,
            float(np.clip(float(c.get("step", 0)) / 6.0, 0.0, 2.0)),
            float(np.clip(d_bern, -40.0, 40.0)) / 20.0,
            float(np.clip(float(c.get("stage15", 0.0)), -5.0, 10.0)),
            1.0 / float(max(1, int(c.get("s15_rank", 25)))),
        ],
        dtype=np.float64,
    )


def _cand_r4_features(c: dict) -> np.ndarray | None:
    if not c.get("sf_passed", False):
        return None
    sf = c.get("sf_raw")
    sd = c.get("sf_delta")
    pc5 = c.get("pc5_rel")
    if sf is None or sd is None or pc5 is None:
        return None
    sf_f, sd_f, pc5_f = float(sf), float(sd), float(pc5)
    if not (math.isfinite(sf_f) and math.isfinite(sd_f) and math.isfinite(pc5_f)):
        return None
    if sf_f <= -1e8:
        return None
    cr_v = c.get("rel_margin")
    has_cr = 1.0 if (cr_v is not None and math.isfinite(float(cr_v))) else 0.0
    cr_rel = float(np.clip(float(cr_v), -8.0, 8.0)) if has_cr > 0.5 else 0.0
    d_bern = float(c.get("d_bern_max", -35.0))
    if not math.isfinite(d_bern):
        d_bern = -35.0
    return np.array(
        [
            float(np.clip(sf_f, -2.0, 3.0)),
            float(np.clip(sd_f, -2.0, 2.0)),
            float(np.clip(pc5_f, -8.0, 8.0)),
            float(np.clip(float(c.get("exact", -3.0)), -15.0, 15.0)),
            float(np.clip(float(c.get("prox", 0.0)), 0.0, 1.0)),
            cr_rel,
            has_cr,
            float(np.clip(d_bern, -35.0, 20.0)) / 10.0,
            float(np.clip(float(c.get("stage15", 0.0)), -5.0, 10.0)),
            1.0 / float(max(1, int(c.get("s15_rank", 100)))),
        ],
        dtype=np.float64,
    )


def _passes_r4_floors(c: dict, r4_cfg: dict) -> bool:
    sf = c.get("sf_raw")
    pc5 = c.get("pc5_rel")
    db = c.get("d_bern_max", -1e9)
    if sf is None or pc5 is None:
        return False
    sf_f, pc5_f, db_f = float(sf), float(pc5), float(db)
    if not (math.isfinite(sf_f) and math.isfinite(pc5_f) and math.isfinite(db_f)):
        return False
    if sf_f < float(r4_cfg.get("min_sf_raw", 0.80)):
        return False
    if pc5_f < float(r4_cfg.get("min_pc5_rel", -1.0)):
        return False
    return db_f >= float(r4_cfg.get("min_d_bern", -35.0))


def _passes_guard_floors(c: dict, guard_cfg: dict) -> bool:
    min_s98 = int(guard_cfg.get("min_s98", 0))
    if min_s98 > 0 and int(c.get("n_s98", 0)) < min_s98:
        return False
    min_sf = guard_cfg.get("min_sf_raw")
    if min_sf is not None:
        sf = float(c.get("sf_raw", -1e9))
        if (not math.isfinite(sf)) or sf < float(min_sf):
            return False
    min_db = guard_cfg.get("min_d_bern")
    if min_db is not None:
        db = float(c.get("d_bern_max", -1e9))
        if (not math.isfinite(db)) or db < float(min_db):
            return False
    return True


def _fit_logreg(
    x: np.ndarray,
    y: np.ndarray,
    l2: float = 3.0,
    pos_weight: float = 1.0,
    step_cap: float = 0.80,
    feature_names: tuple[str, ...] = GUARD_FEATURE_NAMES,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 0.10)
    xs = (x - mu) / sd
    d = xs.shape[1]
    sw = np.where(y > 0.5, pos_weight, 1.0)
    bounds = [
        (-float(step_cap), 0.0) if name == "step_norm" else (0.0, None)
        for name in feature_names
    ]
    bounds.append((None, None))

    def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = np.clip(xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = (
            float(np.mean(sw * (np.logaddexp(0.0, z) - y * z)))
            + 0.5 * l2 * float(np.dot(w, w)) / max(1.0, float(len(y)))
        )
        diff = sw * (p - y) / float(len(y))
        gw = xs.T @ diff + (l2 / max(1.0, float(len(y)))) * w
        gb = float(diff.sum())
        return loss, np.concatenate([gw, [gb]])

    res = minimize(
        obj,
        np.zeros(d + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 300},
    )
    w = res.x[:d]
    b = float(res.x[d])
    return w, b, mu, sd


def _predict_prob(
    feat: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray
) -> float:
    z = float(np.clip(np.dot((feat - mu) / sd, w) + b, -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-z))


def fit_calibrated_guard(
    cache_payload: dict,
    calib_benches: tuple[str, ...] = ("bench57_c2", "bench_main_450", "bench_ead_153"),
    exclude_mids: set[str] | None = None,
    exclude_group_keys: set[str] | None = None,
    l2: float = 3.0,
    step_cap: float = 0.80,
    min_s98: int = 2,
    min_sf_raw: float = 0.75,
    min_d_bern: float = -15.0,
    tau_r4: float = 0.15,
    r4_ms_min_sf: float = 0.80,
    r4_ms_min_pc5: float = -1.0,
    r4_ms_min_d_bern: float = -35.0,
    r4_ms_l2: float = 5.0,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    floor_cfg = {
        "min_s98": min_s98,
        "min_sf_raw": min_sf_raw,
        "min_d_bern": min_d_bern,
    }
    rows_x: list[np.ndarray] = []
    rows_y: list[float] = []
    rows_floor: list[bool] = []
    rows_meta: list[tuple[str, str, str, int]] = []
    seen_mids: set[str] = set()

    for bname in calib_benches:
        bdata = cache_payload["benches"].get(bname)
        if bdata is None:
            continue
        parent_fired = bdata["parent_fired"]
        gkeys = bdata.get("mol_group_keys", {})
        for mid in bdata["open_ids"]:
            if mid in parent_fired or mid in seen_mids:
                continue
            if exclude_mids and mid in exclude_mids:
                continue
            gk = str(gkeys.get(mid) or mid)
            if exclude_group_keys and gk in exclude_group_keys:
                continue
            seen_mids.add(mid)
            for c_i, c in enumerate(bdata["rl_cands"].get(mid, ())):
                f = _cand_guard_features(c)
                if f is None:
                    continue
                rows_x.append(f)
                rows_y.append(1.0 if c.get("is_hit") else 0.0)
                rows_floor.append(_passes_guard_floors(c, floor_cfg))
                rows_meta.append((bname, mid, gk, c_i))

    if not rows_x or sum(rows_y) < 3:
        return {
            "feature_names": list(GUARD_FEATURE_NAMES),
            "weights": [0.0] * len(GUARD_FEATURE_NAMES),
            "bias": -10.0,
            "mean": [0.0] * len(GUARD_FEATURE_NAMES),
            "std": [1.0] * len(GUARD_FEATURE_NAMES),
            "tau_r1": 0.99,
            "tau_r2": 0.99,
            "tau_r3": 0.99,
            "min_s98": min_s98,
            "min_sf_raw": min_sf_raw,
            "min_d_bern": min_d_bern,
            "step_cap": step_cap,
            "monotone": True,
            "n_samples": len(rows_x),
            "n_pos": int(sum(rows_y)),
            "group_to_fold": {},
            "fold_models": [],
        }

    x_all = np.stack(rows_x, axis=0)
    y_all = np.asarray(rows_y, dtype=np.float64)
    uniq_gkeys = sorted({m[2] for m in rows_meta})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq_gkeys))
    group_to_fold = {
        uniq_gkeys[idx]: int(k % n_folds) for k, idx in enumerate(perm.tolist())
    }
    folds = np.array([group_to_fold[m[2]] for m in rows_meta], dtype=np.int32)

    oof_p = np.zeros(len(y_all), dtype=np.float64)
    fold_models: list[dict] = []
    for fk in range(n_folds):
        tr = folds != fk
        va = folds == fk
        if np.sum(y_all[tr]) >= 2:
            wf, bf, muf, sdf = _fit_logreg(
                x_all[tr], y_all[tr], l2=l2, step_cap=step_cap
            )
            fold_models.append(
                {
                    "weights": [round(float(v), 6) for v in wf.tolist()],
                    "bias": round(float(bf), 6),
                    "mean": [round(float(v), 6) for v in muf.tolist()],
                    "std": [round(float(v), 6) for v in sdf.tolist()],
                }
            )
            if np.any(va):
                zs = np.clip(((x_all[va] - muf) / sdf) @ wf + bf, -30.0, 30.0)
                oof_p[va] = 1.0 / (1.0 + np.exp(-zs))
        else:
            fold_models.append({})

    best_per_mol: dict[tuple[str, str], tuple[float, float]] = {}
    for idx, (bn, mid, _, _) in enumerate(rows_meta):
        if not rows_floor[idx]:
            continue
        key = (bn, mid)
        pr = float(oof_p[idx])
        if key not in best_per_mol or pr > best_per_mol[key][0]:
            best_per_mol[key] = (pr, float(y_all[idx]))

    db_benches = {"bench57_c2", "bench_main_450", "bench_ead_153"}
    db_neg_probs = [
        p for (bn, _), (p, y) in best_per_mol.items() if bn in db_benches and y < 0.5
    ]
    all_neg_probs = [p for (_, _), (p, y) in best_per_mol.items() if y < 0.5]
    max_neg_p = max(db_neg_probs) if db_neg_probs else (max(all_neg_probs) if all_neg_probs else 0.5)
    tau_r1 = min(0.995, max(0.55, max_neg_p + 1e-4))

    cand_taus = sorted(
        {round(float(p), 4) for p, y in best_per_mol.values() if y > 0.5}
        | {0.15, 0.20, 0.22, 0.25, 0.28, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80}
    )
    best_tau_r2 = tau_r1
    best_obj2 = -1e9
    for t2 in cand_taus:
        if t2 > tau_r1 or t2 < 0.30:
            continue
        tp = sum(1 for p, y in best_per_mol.values() if p >= t2 and y > 0.5)
        fp_db = sum(
            1 for (bn, _), (p, y) in best_per_mol.items() if bn in db_benches and p >= t2 and y < 0.5
        )
        fp_all = sum(1 for p, y in best_per_mol.values() if p >= t2 and y < 0.5)
        if fp_db > 0 or fp_all > max(2, tp // 3):
            continue
        score = 0.5 * float(tp) - 0.8 * float(fp_db) - 0.3 * float(fp_all - fp_db)
        if score > best_obj2:
            best_obj2 = score
            best_tau_r2 = t2

    best_tau_r3 = best_tau_r2
    best_obj3 = -1e9
    for t3 in cand_taus:
        if t3 > best_tau_r2 or t3 < 0.20:
            continue
        tp = sum(1 for p, y in best_per_mol.values() if p >= t3 and y > 0.5)
        fp_db = sum(
            1 for (bn, _), (p, y) in best_per_mol.items() if bn in db_benches and p >= t3 and y < 0.5
        )
        fp_c3 = sum(
            1 for (bn, _), (p, y) in best_per_mol.items() if bn not in db_benches and p >= t3 and y < 0.5
        )
        if fp_db > 1:
            continue
        score = (1.0 / 3.0) * float(tp) - 0.50 * float(fp_db) - 0.12 * float(fp_c3)
        if score > best_obj3:
            best_obj3 = score
            best_tau_r3 = t3

    w_full, b_full, mu_full, sd_full = _fit_logreg(
        x_all, y_all, l2=l2, step_cap=step_cap
    )
    eff_tau_r4 = min(float(tau_r4), float(best_tau_r3))

    r4_floor_cfg = {
        "min_sf_raw": r4_ms_min_sf,
        "min_pc5_rel": r4_ms_min_pc5,
        "min_d_bern": r4_ms_min_d_bern,
    }
    r4_rows_x: list[np.ndarray] = []
    r4_rows_y: list[float] = []
    r4_rows_meta: list[tuple[str, str, str, int]] = []
    seen_r4_mids: set[str] = set()
    for bname in calib_benches:
        bdata = cache_payload["benches"].get(bname)
        if bdata is None:
            continue
        parent_fired = bdata["parent_fired"]
        ss_live = bdata.get("ss_live", {})
        gkeys = bdata.get("mol_group_keys", {})
        for mid in bdata["open_ids"]:
            if mid in parent_fired or mid in ss_live or mid in seen_r4_mids:
                continue
            if exclude_mids and mid in exclude_mids:
                continue
            gk = str(gkeys.get(mid) or mid)
            if exclude_group_keys and gk in exclude_group_keys:
                continue
            seen_r4_mids.add(mid)
            prev_p = best_per_mol.get((bname, mid), (-1.0, 0.0))[0]
            if prev_p >= eff_tau_r4:
                continue
            for c_i, c in enumerate(bdata["rl_cands"].get(mid, ())):
                if not _passes_r4_floors(c, r4_floor_cfg):
                    continue
                f4 = _cand_r4_features(c)
                if f4 is None:
                    continue
                r4_rows_x.append(f4)
                r4_rows_y.append(
                    1.0 if (bname not in db_benches and c.get("is_hit")) else 0.0
                )
                r4_rows_meta.append((bname, mid, gk, c_i))

    r4_ms_cfg: dict = {
        "feature_names": list(GUARD_R4_FEATURE_NAMES),
        "weights": [0.0] * len(GUARD_R4_FEATURE_NAMES),
        "bias": -10.0,
        "mean": [0.0] * len(GUARD_R4_FEATURE_NAMES),
        "std": [1.0] * len(GUARD_R4_FEATURE_NAMES),
        "tau": 0.99,
        "min_s98": 0,
        "min_sf_raw": r4_ms_min_sf,
        "min_pc5_rel": r4_ms_min_pc5,
        "min_d_bern": r4_ms_min_d_bern,
        "n_samples": len(r4_rows_x),
        "n_pos": int(sum(r4_rows_y)),
        "fold_models": [],
    }
    if r4_rows_x and sum(r4_rows_y) >= 3:
        x4_all = np.stack(r4_rows_x, axis=0)
        y4_all = np.asarray(r4_rows_y, dtype=np.float64)
        f4_ids = np.array(
            [group_to_fold.get(m[2], hash(m[2]) % n_folds) for m in r4_rows_meta],
            dtype=np.int32,
        )
        oof_p4 = np.zeros(len(y4_all), dtype=np.float64)
        r4_fold_models: list[dict] = []
        for fk in range(n_folds):
            tr = f4_ids != fk
            va = f4_ids == fk
            if np.sum(y4_all[tr]) >= 2:
                wf, bf, muf, sdf = _fit_logreg(
                    x4_all[tr],
                    y4_all[tr],
                    l2=r4_ms_l2,
                    feature_names=GUARD_R4_FEATURE_NAMES,
                )
                r4_fold_models.append(
                    {
                        "weights": [round(float(v), 6) for v in wf.tolist()],
                        "bias": round(float(bf), 6),
                        "mean": [round(float(v), 6) for v in muf.tolist()],
                        "std": [round(float(v), 6) for v in sdf.tolist()],
                    }
                )
                if np.any(va):
                    zs = np.clip(((x4_all[va] - muf) / sdf) @ wf + bf, -30.0, 30.0)
                    oof_p4[va] = 1.0 / (1.0 + np.exp(-zs))
            else:
                r4_fold_models.append({})
        best_r4_mol: dict[tuple[str, str], tuple[float, float]] = {}
        for idx, (bn, mid, _, _) in enumerate(r4_rows_meta):
            key = (bn, mid)
            pr = float(oof_p4[idx])
            if key not in best_r4_mol or pr > best_r4_mol[key][0]:
                best_r4_mol[key] = (pr, float(y4_all[idx]))
        cand_t4 = sorted(
            {round(float(p), 4) for p, y in best_r4_mol.values() if y > 0.5}
            | {0.20, 0.22, 0.25, 0.28, 0.30, 0.35, 0.40, 0.45, 0.50}
        )
        best_tau4 = 0.99
        for max_db_fp in (0, 1):
            best_obj4 = -1e9
            found = False
            for t4 in cand_t4:
                if t4 < 0.20:
                    continue
                tp = sum(1 for p, y in best_r4_mol.values() if p >= t4 and y > 0.5)
                if tp <= 0:
                    continue
                fp_db = sum(
                    1
                    for (bn, _), (p, y) in best_r4_mol.items()
                    if bn in db_benches and p >= t4 and y < 0.5
                )
                fp_c3 = sum(
                    1
                    for (bn, _), (p, y) in best_r4_mol.items()
                    if bn not in db_benches and p >= t4 and y < 0.5
                )
                if fp_db > max_db_fp or fp_c3 > max(4, tp):
                    continue
                score = 0.25 * float(tp) - 0.50 * float(fp_db) - 0.08 * float(fp_c3)
                if score > best_obj4:
                    best_obj4 = score
                    best_tau4 = t4
                    found = True
            if found:
                break
        w4_f, b4_f, mu4_f, sd4_f = _fit_logreg(
            x4_all, y4_all, l2=r4_ms_l2, feature_names=GUARD_R4_FEATURE_NAMES
        )
        r4_ms_cfg = {
            "feature_names": list(GUARD_R4_FEATURE_NAMES),
            "weights": [round(float(v), 6) for v in w4_f.tolist()],
            "bias": round(float(b4_f), 6),
            "mean": [round(float(v), 6) for v in mu4_f.tolist()],
            "std": [round(float(v), 6) for v in sd4_f.tolist()],
            "tau": round(float(best_tau4), 5),
            "min_s98": 0,
            "min_sf_raw": r4_ms_min_sf,
            "min_pc5_rel": r4_ms_min_pc5,
            "min_d_bern": r4_ms_min_d_bern,
            "n_samples": len(r4_rows_x),
            "n_pos": int(sum(r4_rows_y)),
            "fold_models": r4_fold_models,
        }

    return {
        "feature_names": list(GUARD_FEATURE_NAMES),
        "weights": [round(float(v), 6) for v in w_full.tolist()],
        "bias": round(float(b_full), 6),
        "mean": [round(float(v), 6) for v in mu_full.tolist()],
        "std": [round(float(v), 6) for v in sd_full.tolist()],
        "tau_r1": round(float(tau_r1), 5),
        "tau_r2": round(float(best_tau_r2), 5),
        "tau_r3": round(float(best_tau_r3), 5),
        "tau_r4": round(float(eff_tau_r4), 5),
        "min_s98": min_s98,
        "min_sf_raw": min_sf_raw,
        "min_d_bern": min_d_bern,
        "step_cap": step_cap,
        "monotone": True,
        "n_samples": len(rows_x),
        "n_pos": int(sum(rows_y)),
        "calib_benches": list(calib_benches),
        "excluded_mids": len(exclude_mids) if exclude_mids else 0,
        "excluded_group_keys": len(exclude_group_keys) if exclude_group_keys else 0,
        "group_to_fold": group_to_fold,
        "fold_models": fold_models,
        "r4_ms": r4_ms_cfg,
    }


def evaluate_calibrated_guard(
    cache_payload: dict,
    guard_cfg: dict,
    policy_name: str,
    rl_mode: str = "unified_rl_only",
    pc_field: str | None = "pc5_rel",
    pc_rel_min: float | None = -1.25,
    parent_r1_tau: float = 2.0,
    parent_r1_cr5_min: float = 0.0,
    parent_r2_tau: float = 0.0,
    enable_r4: bool = True,
    key_cache: dict[str, tuple[str | None, str | None]] | None = None,
    loaded_benches: dict[str, tuple] | None = None,
) -> dict:
    kc = key_cache if key_cache is not None else {}
    w_full = np.asarray(guard_cfg["weights"], dtype=np.float64)
    b_full = float(guard_cfg["bias"])
    mu_full = np.asarray(guard_cfg["mean"], dtype=np.float64)
    sd_full = np.asarray(guard_cfg["std"], dtype=np.float64)
    group_to_fold: dict[str, int] = guard_cfg.get("group_to_fold", {})
    fold_models_raw: list[dict] = guard_cfg.get("fold_models", [])
    fold_params: list[tuple[np.ndarray, float, np.ndarray, np.ndarray] | None] = []
    for fm in fold_models_raw:
        if fm and "weights" in fm:
            fold_params.append(
                (
                    np.asarray(fm["weights"], dtype=np.float64),
                    float(fm["bias"]),
                    np.asarray(fm["mean"], dtype=np.float64),
                    np.asarray(fm["std"], dtype=np.float64),
                )
            )
        else:
            fold_params.append(None)
    tau_r1 = float(guard_cfg["tau_r1"])
    tau_r2 = float(guard_cfg["tau_r2"])
    tau_r3 = float(guard_cfg.get("tau_r3", tau_r2))
    tau_r4 = float(guard_cfg.get("tau_r4", tau_r3)) if enable_r4 else 2.0
    r4_ms_cfg = guard_cfg.get("r4_ms") if enable_r4 else None
    r4_ms_params = None
    r4_ms_folds: list[tuple[np.ndarray, float, np.ndarray, np.ndarray] | None] = []
    tau_r4_ms = 2.0
    if r4_ms_cfg and "weights" in r4_ms_cfg:
        r4_ms_params = (
            np.asarray(r4_ms_cfg["weights"], dtype=np.float64),
            float(r4_ms_cfg["bias"]),
            np.asarray(r4_ms_cfg["mean"], dtype=np.float64),
            np.asarray(r4_ms_cfg["std"], dtype=np.float64),
        )
        tau_r4_ms = float(r4_ms_cfg.get("tau", 0.99))
        for fm in r4_ms_cfg.get("fold_models", ()):
            if fm and "weights" in fm:
                r4_ms_folds.append(
                    (
                        np.asarray(fm["weights"], dtype=np.float64),
                        float(fm["bias"]),
                        np.asarray(fm["mean"], dtype=np.float64),
                        np.asarray(fm["std"], dtype=np.float64),
                    )
                )
            else:
                r4_ms_folds.append(None)

    def _pc_ok(rec: dict, thr: float | None) -> bool:
        if pc_field is None or thr is None:
            return True
        v = rec.get(pc_field)
        return v is not None and math.isfinite(float(v)) and float(v) >= thr

    out: dict = {
        "policy": policy_name,
        "guard": {
            k: v
            for k, v in guard_cfg.items()
            if k not in ("group_to_fold", "fold_models")
        },
        "benches": {},
    }
    for bname, bdata in cache_payload["benches"].items():
        if loaded_benches is not None and bname in loaded_benches:
            sub_order, sub_lists_orig, gt_map, base_eval = loaded_benches[bname]
        else:
            spec = BENCH_SPECS[bname]
            sub_order, sub_lists_orig = _read_submission(spec.sub_in)
            gt_map = _read_gt(spec.solution_csv, set(sub_order), kc)
            base_eval = _eval_lists_mrr(sub_order, sub_lists_orig, gt_map, kc)
            if loaded_benches is not None:
                loaded_benches[bname] = (sub_order, sub_lists_orig, gt_map, base_eval)

        lists = {m: list(v) for m, v in sub_lists_orig.items()}
        open_set = set(bdata["open_ids"])
        parent_fired = bdata["parent_fired"]
        ss_live = bdata["ss_live"]
        rl_cands = bdata["rl_cands"]
        gkeys = bdata.get("mol_group_keys", {})

        parent_hits = 0
        parent_ffs = 0
        all_r1_ffs = 0
        for mid, pm in parent_fired.items():
            if mid not in open_set or int(pm.get("applied_live") or 0) <= 0:
                continue
            smi = pm["smiles"]
            if not smi:
                continue
            old = lists[mid]
            cur = (old[:2] + [smi] + old[2:])[:25]
            rel = float(pm["rel_margin"])
            cr5 = float(pm["cr_val"])
            target = 3
            if (
                math.isfinite(rel)
                and math.isfinite(cr5)
                and rel >= parent_r1_tau
                and cr5 >= parent_r1_cr5_min
            ):
                target = 1
            elif math.isfinite(rel) and rel >= parent_r2_tau:
                target = 2
            if target in (1, 2) and not _pc_ok(pm, pc_rel_min):
                target = 3
            if target < 3:
                if target == 1 or not old:
                    cur = [smi] + [x for x in cur if x != smi]
                else:
                    cur = [cur[0], smi] + [x for x in cur[1:] if x != smi]
                cur = cur[:25]
            lists[mid] = cur
            if mid in gt_map and _is_truth_smi(smi, gt_map[mid], kc):
                parent_hits += 1
            else:
                parent_ffs += 1
                if target == 1:
                    all_r1_ffs += 1

        ss_fires = ss_hits = 0
        rl_fires = rl_hits = rl_ffs = rl_r1_ffs = 0
        rl_r4_fires = rl_r4_hits = rl_r4_ffs = rl_r4a_hits = rl_r4b_hits = 0
        rl_fire_details: list[dict] = []

        for mid in bdata["open_ids"]:
            if mid in parent_fired:
                continue
            gk = str(gkeys.get(mid) or mid)
            fk = group_to_fold.get(gk)
            if fk is not None and 0 <= fk < len(fold_params) and fold_params[fk] is not None:
                w, b, mu, sd = fold_params[fk]
            else:
                w, b, mu, sd = w_full, b_full, mu_full, sd_full

            best_c = None
            best_p = -1.0
            for c in rl_cands.get(mid, ()):
                if not _passes_guard_floors(c, guard_cfg):
                    continue
                f = _cand_guard_features(c)
                if f is None:
                    continue
                pr = _predict_prob(f, w, b, mu, sd)
                if pr > best_p:
                    best_p = pr
                    best_c = c

            ss_rec = ss_live.get(mid)
            ss_ok = (
                rl_mode == "additive"
                and ss_rec is not None
                and _pc_ok(ss_rec, pc_rel_min)
            )
            if ss_ok:
                seat = 3
                if str(ss_rec["branch"]) == "A":
                    rel = float(ss_rec["rel_margin"])
                    cr5 = float(ss_rec["cr_val"])
                    if rel >= 2.0 and cr5 >= 0.0:
                        seat = 1
                    elif rel >= 0.05:
                        seat = 2
                if seat == 3 and best_c is not None and best_p >= tau_r2:
                    ss_m = Chem.MolFromSmiles(ss_rec["smiles"])
                    ss_rk = _raw_ik14(ss_m) if ss_m is not None else None
                    if ss_rk and best_c.get("raw_ik14") == ss_rk:
                        seat = 1 if best_p >= tau_r1 else 2
                old = lists[mid]
                smi = ss_rec["smiles"]
                lists[mid] = (old[: seat - 1] + [smi] + old[seat - 1 :])[:25]
                is_hit = mid in gt_map and _is_truth_smi(smi, gt_map[mid], kc)
                ss_fires += 1
                if is_hit:
                    ss_hits += 1
                elif seat == 1:
                    all_r1_ffs += 1
                continue

            lane = "r13"
            chosen_c = best_c
            chosen_p = best_p
            if chosen_c is not None and chosen_p >= tau_r3:
                seat = 1 if chosen_p >= tau_r1 else (2 if chosen_p >= tau_r2 else 3)
            elif enable_r4 and chosen_c is not None and chosen_p >= tau_r4:
                seat = 4
                lane = "r4a"
            elif enable_r4 and r4_ms_params is not None and r4_ms_cfg is not None:
                if (
                    fk is not None
                    and 0 <= fk < len(r4_ms_folds)
                    and r4_ms_folds[fk] is not None
                ):
                    w4, b4, mu4, sd4 = r4_ms_folds[fk]
                else:
                    w4, b4, mu4, sd4 = r4_ms_params
                best_c4 = None
                best_p4 = -1.0
                for c in rl_cands.get(mid, ()):
                    if not _passes_r4_floors(c, r4_ms_cfg):
                        continue
                    f4 = _cand_r4_features(c)
                    if f4 is None:
                        continue
                    pr4 = _predict_prob(f4, w4, b4, mu4, sd4)
                    if pr4 > best_p4:
                        best_p4 = pr4
                        best_c4 = c
                if best_c4 is None or best_p4 < tau_r4_ms:
                    continue
                chosen_c = best_c4
                chosen_p = best_p4
                seat = 4
                lane = "r4b"
            else:
                continue

            old = lists[mid]
            smi = chosen_c["smiles"]
            lists[mid] = (old[: seat - 1] + [smi] + old[seat - 1 :])[:25]
            is_hit = mid in gt_map and _is_truth_smi(smi, gt_map[mid], kc)
            rl_fires += 1
            if seat == 4:
                rl_r4_fires += 1
            if is_hit:
                rl_hits += 1
                if seat == 4:
                    rl_r4_hits += 1
                    if lane == "r4a":
                        rl_r4a_hits += 1
                    else:
                        rl_r4b_hits += 1
            else:
                rl_ffs += 1
                if seat == 4:
                    rl_r4_ffs += 1
                if seat == 1:
                    rl_r1_ffs += 1
                    all_r1_ffs += 1
            rl_fire_details.append(
                {
                    "mid": mid,
                    "hit": is_hit,
                    "prob": round(chosen_p, 5),
                    "seat": seat,
                    "lane": lane,
                    "base_rank": base_eval["ranks"].get(mid),
                    "sf_raw": chosen_c["sf_raw"],
                    "sf_delta": chosen_c["sf_delta"],
                    "d_bern_max": round(float(chosen_c["d_bern_max"]), 3),
                    "cr_rel": chosen_c.get("rel_margin"),
                    "pc5_rel": chosen_c.get("pc5_rel"),
                    "exact": round(float(chosen_c.get("exact", 0.0)), 3),
                    "n_seeds": int(chosen_c.get("n_seeds", 0)),
                    "step": int(chosen_c.get("step", 0)),
                    "n_db": int(chosen_c.get("n_db", 0)),
                    "origin": chosen_c.get("origin", ""),
                }
            )

        final_eval = _eval_lists_mrr(sub_order, lists, gt_map, kc)
        out["benches"][bname] = {
            "n": final_eval["n"],
            "base_hit25": base_eval["hit25"],
            "base_mrr": base_eval["mrr"],
            "hit1": final_eval["hit1"],
            "hit3": final_eval["hit3"],
            "hit25": final_eval["hit25"],
            "mrr": final_eval["mrr"],
            "delta_mrr": round(final_eval["mrr"] - base_eval["mrr"], 6),
            "parent_hits": parent_hits,
            "parent_ffs": parent_ffs,
            "ss_fires": ss_fires,
            "ss_hits": ss_hits,
            "rl_fires": rl_fires,
            "rl_hits": rl_hits,
            "rl_ffs": rl_ffs,
            "rl_r1_ffs": rl_r1_ffs,
            "rl_r4_fires": rl_r4_fires,
            "rl_r4_hits": rl_r4_hits,
            "rl_r4_ffs": rl_r4_ffs,
            "rl_r4a_hits": rl_r4a_hits,
            "rl_r4b_hits": rl_r4b_hits,
            "all_r1_ffs": all_r1_ffs,
            "rl_fire_details": rl_fire_details,
        }
    return out
def evaluate_replay_policy(
    cache_payload: dict,
    policy_name: str,
    use_rl: bool = True,
    rl_mode: str = "additive",
    pc_field: str | None = "pc5_rel",
    pc_rel_min: float | None = -1.25,
    pc_rank_w: float = 0.25,
    sf_min: float = 0.0,
    sf_raw_min: float = 0.50,
    d_bern_min: float = -12.0,
    cr_rel_tau: float = 0.05,
    rl_branch_b_min_seeds: int = 4,
    rl_branch_b_min_s98: int = 2,
    rl_branch_b_min_w_inv: float = 0.90,
    rl_branch_b_sf_min: float = -0.05,
    rl_branch_b_sf_raw_min: float = 0.90,
    rl_branch_b_cr_tau: float = -1.00,
    r1_tau: float = 2.0,
    r1_cr5_min: float = 0.0,
    r2_tau: float = 0.05,
    parent_r1_tau: float = 2.0,
    parent_r1_cr5_min: float = 0.0,
    parent_r2_tau: float = 0.0,
    rl_max_seat: int = 1,
    rl_exact_min: float | None = None,
    rl_sf_min: float | None = None,
    rl_cr_tau: float | None = None,
    rl_pc_min: float | None = None,
    key_cache: dict[str, tuple[str | None, str | None]] | None = None,
    loaded_benches: dict[str, tuple] | None = None,
) -> dict:
    if rl_mode not in ("additive", "unified"):
        raise ValueError(f"unsupported rl_mode: {rl_mode}")
    kc = key_cache if key_cache is not None else {}
    out: dict = {"policy": policy_name, "benches": {}}
    eff_rl_sf = sf_min if rl_sf_min is None else rl_sf_min
    eff_rl_cr = cr_rel_tau if rl_cr_tau is None else rl_cr_tau
    eff_rl_pc = pc_rel_min if rl_pc_min is None else rl_pc_min

    def _pc_ok(rec: dict, thr: float | None) -> bool:
        if pc_field is None or thr is None:
            return True
        v = rec.get(pc_field)
        return v is not None and math.isfinite(float(v)) and float(v) >= thr

    def _rank_key(rec: dict) -> tuple:
        pv = rec.get(pc_field) if pc_field is not None else None
        pc_t = (
            pc_rank_w * float(pv)
            if (pc_rank_w != 0.0 and pv is not None and math.isfinite(float(pv)))
            else 0.0
        )
        return (
            -(
                float(rec["rel_margin"])
                + pc_t
                + 6.0 * float(rec["sf_delta"])
                + 0.1 * float(rec["d_bern_max"])
            ),
            -float(rec["sf_raw"]),
            -int(rec.get("n_seeds", 0)),
            str(rec["smiles"]),
        )

    for bname, bdata in cache_payload["benches"].items():
        if loaded_benches is not None and bname in loaded_benches:
            sub_order, sub_lists_orig, gt_map, base_eval = loaded_benches[bname]
        else:
            spec = BENCH_SPECS[bname]
            sub_order, sub_lists_orig = _read_submission(spec.sub_in)
            gt_map = _read_gt(spec.solution_csv, set(sub_order), kc)
            base_eval = _eval_lists_mrr(sub_order, sub_lists_orig, gt_map, kc)
            if loaded_benches is not None:
                loaded_benches[bname] = (sub_order, sub_lists_orig, gt_map, base_eval)

        lists = {m: list(v) for m, v in sub_lists_orig.items()}
        open_set = set(bdata["open_ids"])
        parent_fired = bdata["parent_fired"]
        ss_live = bdata["ss_live"]
        rl_cands = bdata["rl_cands"]

        parent_hits = 0
        parent_ffs = 0
        all_r1_ffs = 0
        for mid, pm in parent_fired.items():
            if mid not in open_set or int(pm.get("applied_live") or 0) <= 0:
                continue
            smi = pm["smiles"]
            if not smi:
                continue
            old = lists[mid]
            cur = (old[:2] + [smi] + old[2:])[:25]
            rel = float(pm["rel_margin"])
            cr5 = float(pm["cr_val"])
            target = 3
            if (
                math.isfinite(rel)
                and math.isfinite(cr5)
                and rel >= parent_r1_tau
                and cr5 >= parent_r1_cr5_min
            ):
                target = 1
            elif math.isfinite(rel) and rel >= parent_r2_tau:
                target = 2
            if target in (1, 2) and not _pc_ok(pm, pc_rel_min):
                target = 3
            if target < 3:
                if target == 1 or not old:
                    cur = [smi] + [x for x in cur if x != smi]
                else:
                    cur = [cur[0], smi] + [x for x in cur[1:] if x != smi]
                cur = cur[:25]
            lists[mid] = cur
            if mid in gt_map and _is_truth_smi(smi, gt_map[mid], kc):
                parent_hits += 1
            else:
                parent_ffs += 1
                if target == 1:
                    all_r1_ffs += 1

        ss_fires = 0
        ss_hits = 0
        rl_fires = 0
        rl_hits = 0
        rl_r1_ffs = 0
        rl_ffs = 0
        rl_fire_details: list[dict] = []

        for mid in bdata["open_ids"]:
            if mid in parent_fired:
                continue
            ss_rec = ss_live.get(mid)
            ss_ok = ss_rec is not None and _pc_ok(ss_rec, pc_rel_min)
            rl_pool_a = []
            rl_pool_b = []
            if use_rl and (rl_mode == "unified" or not ss_ok):
                for c in rl_cands.get(mid, ()):
                    if "rel_margin" not in c or int(c.get("n_db", 0)) < 2:
                        continue
                    if not _pc_ok(c, eff_rl_pc):
                        continue
                    if (
                        rl_exact_min is not None
                        and float(c.get("exact", -99.0)) < rl_exact_min
                    ):
                        continue
                    if (
                        float(c["sf_delta"]) >= eff_rl_sf
                        and float(c["sf_raw"]) >= sf_raw_min
                        and float(c["d_bern_max"]) >= d_bern_min
                        and float(c["rel_margin"]) >= eff_rl_cr
                    ):
                        rl_pool_a.append(c)
                    elif (
                        rl_branch_b_min_seeds > 0
                        and int(c.get("n_seeds", 0)) >= rl_branch_b_min_seeds
                        and int(c.get("n_s98", 0)) >= rl_branch_b_min_s98
                        and float(c.get("w_inv", 0.0)) >= rl_branch_b_min_w_inv
                        and float(c["sf_delta"]) >= rl_branch_b_sf_min
                        and float(c["sf_raw"]) >= rl_branch_b_sf_raw_min
                        and float(c["d_bern_max"]) >= d_bern_min
                        and float(c["rel_margin"]) >= rl_branch_b_cr_tau
                    ):
                        rl_pool_b.append(c)

            chosen_src = ""
            chosen = None
            chosen_br = ""
            if rl_mode == "additive":
                if ss_ok:
                    chosen_src = "ss"
                    chosen = ss_rec
                    chosen_br = str(ss_rec["branch"])
                elif rl_pool_a:
                    rl_pool_a.sort(key=_rank_key)
                    chosen_src = "rl"
                    chosen = rl_pool_a[0]
                    chosen_br = "A"
                elif rl_pool_b:
                    rl_pool_b.sort(key=_rank_key)
                    chosen_src = "rl"
                    chosen = rl_pool_b[0]
                    chosen_br = "B"
            else:
                comb_a = []
                if ss_ok and str(ss_rec["branch"]) == "A":
                    comb_a.append(("ss", ss_rec))
                for c in rl_pool_a:
                    comb_a.append(("rl", c))
                if comb_a:
                    comb_a.sort(key=lambda z: _rank_key(z[1]))
                    chosen_src, chosen = comb_a[0]
                    chosen_br = "A"
                elif ss_ok:
                    chosen_src = "ss"
                    chosen = ss_rec
                    chosen_br = str(ss_rec["branch"])
                elif rl_pool_b:
                    rl_pool_b.sort(key=_rank_key)
                    chosen_src = "rl"
                    chosen = rl_pool_b[0]
                    chosen_br = "B"

            if chosen is None:
                continue
            seat = 3
            if chosen_br == "A":
                rel = float(chosen["rel_margin"])
                cr5 = float(chosen["cr_val"])
                if rel >= r1_tau and cr5 >= r1_cr5_min:
                    seat = 1
                elif rel >= r2_tau:
                    seat = 2
            if chosen_src == "rl":
                seat = max(seat, rl_max_seat)
            old = lists[mid]
            smi = chosen["smiles"]
            lists[mid] = (old[: seat - 1] + [smi] + old[seat - 1 :])[:25]
            is_hit = mid in gt_map and _is_truth_smi(smi, gt_map[mid], kc)
            if not is_hit and seat == 1:
                all_r1_ffs += 1
            if chosen_src == "ss":
                ss_fires += 1
                if is_hit:
                    ss_hits += 1
            else:
                rl_fires += 1
                if is_hit:
                    rl_hits += 1
                else:
                    rl_ffs += 1
                    if seat == 1:
                        rl_r1_ffs += 1
                rl_fire_details.append(
                    {
                        "mid": mid,
                        "hit": is_hit,
                        "branch": chosen_br,
                        "seat": seat,
                        "base_rank": base_eval["ranks"].get(mid),
                        "sf_raw": chosen["sf_raw"],
                        "sf_delta": chosen["sf_delta"],
                        "d_bern_max": round(float(chosen["d_bern_max"]), 3),
                        "cr_rel": chosen["rel_margin"],
                        "cr5": chosen["cr_val"],
                        "pc5_rel": chosen.get("pc5_rel"),
                        "pc_v6_rel": chosen.get("pc_v6_rel"),
                        "exact": round(float(chosen.get("exact", 0.0)), 3),
                        "prox": round(float(chosen.get("prox", 0.0)), 3),
                        "n_seeds": int(chosen.get("n_seeds", 0)),
                        "n_s98": int(chosen.get("n_s98", 0)),
                        "w_inv": float(chosen.get("w_inv", 0.0)),
                        "step": int(chosen.get("step", 0)),
                        "is_pf1": bool(chosen.get("is_pf1", False)),
                    }
                )

        final_eval = _eval_lists_mrr(sub_order, lists, gt_map, kc)
        out["benches"][bname] = {
            "n": final_eval["n"],
            "base_hit25": base_eval["hit25"],
            "base_mrr": base_eval["mrr"],
            "hit1": final_eval["hit1"],
            "hit3": final_eval["hit3"],
            "hit25": final_eval["hit25"],
            "mrr": final_eval["mrr"],
            "delta_mrr": round(final_eval["mrr"] - base_eval["mrr"], 6),
            "parent_hits": parent_hits,
            "parent_ffs": parent_ffs,
            "ss_fires": ss_fires,
            "ss_hits": ss_hits,
            "rl_fires": rl_fires,
            "rl_hits": rl_hits,
            "rl_ffs": rl_ffs,
            "rl_r1_ffs": rl_r1_ffs,
            "all_r1_ffs": all_r1_ffs,
            "rl_fire_details": rl_fire_details,
        }
    return out


def build_val_c3_guard_cache(
    cache_dir: Path,
    rl_ckpt: Path,
    device: torch.device,
    load_rl_fn,
    output_path: Path,
    n_mols: int = 200,
    scorer_override: Path | None = None,
    rerank_weights_path: Path = DEFAULT_RERANK_WEIGHTS,
    specflux_dir: Path = DEFAULT_SPECFLUX_DIR,
    crv2_dir: Path = DEFAULT_CRV2_DIR,
    ref_dir: Path = DEFAULT_REF_DIR,
    v7_folds: tuple[Path, ...] = DEFAULT_V7_FOLDS,
    max_s98_seeds: int = 8,
    max_ref_seeds: int = 8,
    max_analog_seeds: int = 16,
    beam_width: int = 12,
    branch_k: int = 14,
    steps: int = 4,
    pass1_budget: int = 40,
    pass2_k: int = 8,
    seed: int = 777,
) -> dict:
    import polars as pl

    from enveda_casmi.chemistry import molecule_from_graph
    from enveda_casmi.rl.data import CompactRLCache
    from enveda_casmi.rl.mitm import load_all_bench_mask_keys
    from enveda_casmi.rl.rerank import spectra_dict_to_specflux_queries

    t_all = time.perf_counter()
    _ensure_external_pkgs()
    from enveda_casmi.specflux.inference import SpecFluxPredictor
    from enveda_casmi.specsearch.search import score_molecules_specflux_batched

    cache = CompactRLCache(cache_dir)
    val_df = pl.read_parquet(cache_dir / "val_items.parquet")
    mask_keys = load_all_bench_mask_keys(cache_path=cache_dir / "bench_mask_keys.json")
    rr_weights, rr_floors = (
        load_reranker_config(rerank_weights_path)
        if rerank_weights_path.exists()
        else (
            {
                "v7": 0.271,
                "fp_bern": 0.565,
                "exact": 0.412,
                "prox": 0.314,
                "motif": 0.185,
            },
            dict(FEATURE_SCALE_FLOORS),
        )
    )
    rng = np.random.default_rng(seed)

    coco_pool: list[int] = []
    other_pool: list[int] = []
    mks = val_df["metric_key"].to_list()
    gids = val_df["truth_gid"].to_numpy()
    rivals_col = val_df["rival_gids"].to_list()
    coco_col = val_df["coconut"].to_list()
    for v_idx in range(len(val_df)):
        if cache.get_fp("val", v_idx) is None:
            continue
        if len(rivals_col[v_idx]) < 4:
            continue
        mk = str(mks[v_idx])
        ik = bytes(cache.ik14[int(gids[v_idx])]).decode("ascii", errors="ignore")[:14]
        if mk[:14] in mask_keys or ik in mask_keys:
            continue
        if coco_col[v_idx]:
            coco_pool.append(v_idx)
        else:
            other_pool.append(v_idx)

    rng.shuffle(coco_pool)
    rng.shuffle(other_pool)
    half = n_mols // 2
    picked_idxs = coco_pool[:half] + other_pool[: n_mols - min(half, len(coco_pool))]
    if len(picked_idxs) < n_mols:
        rem = coco_pool[half:] + other_pool[n_mols - min(half, len(coco_pool)) :]
        picked_idxs.extend(rem[: n_mols - len(picked_idxs)])

    ref_idx = MaskedClass3RefIndex(ref_dir, mask_keys)
    key_cache: dict[str, tuple[str | None, str | None]] = {}
    clv_cache: dict[str, object] = {}

    open_ids: list[str] = []
    rl_tasks: list[OpenSearchTask] = []
    mol_meta: dict[str, dict] = {}
    gt_map: dict[str, dict] = {}
    sub_lists: dict[str, list[str]] = {}
    spec_map: dict[str, dict] = {}
    sf_queries: dict[str, list[dict]] = {}
    mol_group_keys: dict[str, str] = {}

    starts_col = val_df["spectra_start"].to_numpy()
    counts_col = val_df["spectra_count"].to_numpy()

    for v_idx in picked_idxs:
        mid = f"val_c3_{v_idx}"
        tid = int(gids[v_idx])
        ta, tb = cache.get_graph(tid)
        tmol = molecule_from_graph(ta, tb)
        if tmol is None:
            continue
        tsmi = Chem.MolToSmiles(tmol, canonical=True)
        tmk, trk = _metric_and_ik14(tsmi, key_cache)
        if not trk:
            continue
        thkey = _heavy_formula_key(tmol)
        tf_str = rdMolDescriptors.CalcMolFormula(tmol)
        f10 = formula_counts(tmol).astype(np.int16)
        tf_heavy, t_ihd = target_formula_to_invariants(f10)
        pfp = cache.get_fp("val", v_idx)
        if pfp is None:
            continue
        p_vec = np.asarray(pfp, dtype=np.float32)
        lo_vec = _bernoulli_log_odds(p_vec)
        sp = cache.get_spectra(
            int(starts_col[v_idx]), int(counts_col[v_idx]), training=False, rng=rng
        )
        sf_q = spectra_dict_to_specflux_queries(sp)
        if not sf_q:
            continue

        rival_scored: list[tuple[float, str]] = []
        seen_r_rk: set[str] = set()
        for rg in rivals_col[v_idx]:
            ra, rb = cache.get_graph(int(rg))
            rm = molecule_from_graph(ra, rb)
            if rm is None:
                continue
            rrk = _raw_ik14(rm)
            if not rrk or rrk == trk or rrk in seen_r_rk:
                continue
            rsmi = Chem.MolToSmiles(rm, canonical=True)
            rmk, _ = _metric_and_ik14(rsmi, key_cache)
            if tmk and rmk and rmk == tmk:
                continue
            seen_r_rk.add(rrk)
            rb_sc = _fp_bern(rm, lo_vec)
            rival_scored.append((rb_sc, rsmi))
        if len(rival_scored) < 4:
            continue
        rival_scored.sort(key=lambda z: z[0], reverse=True)
        db_smis = [s for _, s in rival_scored[:24]]
        base_idx = _prepare_base_index(db_smis)
        base_fp_bern = max(sc for sc, _ in rival_scored[:24])

        mask_excl = {trk}
        if tmk:
            mask_excl.add(tmk[:14])
        seed_entries: list[tuple[GraphState, str, int, int]] = []
        seen_h: set[int] = set()
        sid = 0

        for r_i, s in enumerate(db_smis[:max_s98_seeds], 1):
            st = state_from_smiles(s, target_f_heavy=tf_heavy, target_ihd=t_ihd)
            if st is None or st.wl3_ki in seen_h:
                continue
            seen_h.add(st.wl3_ki)
            seed_entries.append((st, "s98_pf0", sid, r_i))
            sid += 1

        if max_ref_seeds > 0:
            pf_t = tuple(int(x) for x in f10.tolist())
            for s in ref_idx.top_same(
                p_vec, pf_t, k=max_ref_seeds * 2, exclude_keys=mask_excl
            ):
                if sid >= max_s98_seeds + max_ref_seeds:
                    break
                st = state_from_smiles(s, target_f_heavy=tf_heavy, target_ihd=t_ihd)
                if st is None or st.wl3_ki in seen_h:
                    continue
                seen_h.add(st.wl3_ki)
                seed_entries.append((st, "ref_pf0", sid, 0))
                sid += 1

        if max_analog_seeds > 0:
            an_cnt = 0
            for s in ref_idx.top_analogs(
                p_vec,
                f10,
                k=max_analog_seeds * 2,
                max_heavy_l1=13,
                motif_deltas=MOTIF_F_HEAVY,
                max_atomic_l1=3,
                exclude_keys=mask_excl,
            ):
                if an_cnt >= max_analog_seeds:
                    break
                st = state_from_smiles(s, target_f_heavy=tf_heavy, target_ihd=t_ihd)
                if st is None or st.wl3_ki in seen_h or st.is_exact_formula:
                    continue
                seen_h.add(st.wl3_ki)
                seed_entries.append((st, "analog_pf0", sid, 0))
                sid += 1
                an_cnt += 1

        if not seed_entries:
            continue
        open_ids.append(mid)
        gt_map[mid] = {"smiles": tsmi, "mk": tmk, "rk": trk, "hkey": thkey}
        mol_group_keys[mid] = tmk or trk
        sub_lists[mid] = db_smis
        spec_map[mid] = sp
        sf_queries[mid] = sf_q
        rl_tasks.append(OpenSearchTask(mid, seed_entries, sp, p_vec))
        mol_meta[mid] = {
            "p_vec": p_vec,
            "lo_vec": lo_vec,
            "base_idx": base_idx,
            "base_fp_bern": float(base_fp_bern),
            "target_mf": tf_str,
            "same_s98": db_smis,
            "pf1_same_seeds": [],
        }

    del ref_idx
    gc.collect()
    print(f"[val_c3 prep] tasks={len(rl_tasks)}", flush=True)

    rl_model, _, _ = load_rl_fn(
        rl_ckpt, device, freeze_scorer=True, scorer_override=scorer_override
    )
    archives, r_seeds, r_s98, _eval_counts, rl_sec = (
        search_open_molecules_with_analog_beam(
            rl_model,
            rl_tasks,
            device,
            cache.motif_table,
            analog_eligible_mids={t.mid for t in rl_tasks},
            beam_width=beam_width,
            analog_beam_width=8,
            branch_k=branch_k,
            steps=steps,
            mol_batch=16,
        )
    )
    del rl_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pass1_by_mid: dict[str, list[dict]] = {}
    reached_n = 0
    in_p1_n = 0
    for task, arch, rs_map, rs98_map in zip(
        rl_tasks, archives, r_seeds, r_s98, strict=True
    ):
        mid = task.mid
        meta = mol_meta[mid]
        gt = gt_map[mid]
        pre_hashes = _preselect_archive_hashes(
            arch, rs_map, rs98_map, rr_weights, rr_floors, cap_total=110
        )
        by_rk: dict[str, dict] = {}
        for gh in pre_hashes:
            cand = arch[gh]
            mol = cand.state.to_rdkit_mol()
            if mol is None or implausible(mol):
                continue
            rk = _raw_ik14(mol)
            if not rk:
                continue
            chkey = _heavy_formula_key(mol)
            if any(ork == rk for _, ork, _ in meta["base_idx"]):
                continue
            csmi = Chem.MolToSmiles(mol, canonical=True)
            mf_str = rdMolDescriptors.CalcMolFormula(mol)
            c_bern = _fp_bern_taut_aware(mol, meta["lo_vec"])
            d_bern = (
                float(c_bern - meta["base_fp_bern"])
                if meta["base_fp_bern"] > -1e8
                else -1e9
            )
            s_set = set(rs_map.get(gh, ()))
            s98_set = set(rs98_map.get(gh, ()))
            prev = by_rk.get(rk)
            if prev is None:
                by_rk[rk] = {
                    "smiles": csmi,
                    "raw_ik14": rk,
                    "mf": mf_str,
                    "is_pf1": False,
                    "origin": cand.origin,
                    "step": cand.step,
                    "stage1": float(cand.stage1),
                    "v7": float(cand.v7),
                    "fp_bern": float(cand.fp_bern),
                    "exact": float(cand.exact),
                    "prox": float(cand.prox),
                    "motif": float(cand.motif),
                    "exp_int": round(float(cand.exp_int), 5),
                    "d_bern_max": float(d_bern),
                    "_chkey": chkey,
                    "_seeds": s_set,
                    "_s98": s98_set,
                }
            else:
                prev["_seeds"].update(s_set)
                prev["_s98"].update(s98_set)
                prev["step"] = min(prev["step"], cand.step)
                if cand.stage1 > prev["stage1"]:
                    prev.update(
                        {
                            "smiles": csmi,
                            "d_bern_max": float(d_bern),
                            "stage1": float(cand.stage1),
                            "v7": float(cand.v7),
                            "fp_bern": float(cand.fp_bern),
                            "exact": float(cand.exact),
                            "prox": float(cand.prox),
                            "motif": float(cand.motif),
                            "origin": cand.origin,
                        }
                    )
        all_novel = list(by_rk.values())
        for rec in all_novel:
            rec["n_seeds"] = len(rec.pop("_seeds"))
            s98_r = rec.pop("_s98")
            rec["n_s98"] = len(s98_r)
            rec["w_inv"] = round(sum(1.0 / float(r) for r in s98_r), 4)
        if all_novel:
            s15 = _stage15_scores(all_novel, rr_weights, rr_floors)
            for rec, v15 in zip(all_novel, s15.tolist(), strict=True):
                rec["stage15"] = round(float(v15), 5)
        s1_ord = sorted(all_novel, key=lambda r: -r["stage1"])
        s15_ord = sorted(all_novel, key=lambda r: -r["stage15"])
        ex_ord = sorted(all_novel, key=lambda r: -r["exact"])
        cleav_ord = sorted(all_novel, key=lambda r: -(r["v7"] + 2.0 * r["motif"]))
        conv_ord = sorted(
            [r for r in all_novel if r["n_seeds"] >= 2],
            key=lambda r: (-r["n_seeds"], -r["n_s98"], -r["w_inv"], -r["stage15"]),
        )
        s1_rank = {r["raw_ik14"]: i + 1 for i, r in enumerate(s1_ord)}
        s15_rank = {r["raw_ik14"]: i + 1 for i, r in enumerate(s15_ord)}
        picked: list[dict] = []
        seen_pk_mk: set[str] = set()
        seen_pk_rk: set[str] = set()
        rejected_rk: set[str] = set()
        for bucket, cap in (
            (s15_ord, 16),
            (ex_ord, 10),
            (cleav_ord, 8),
            (conv_ord, 8),
        ):
            if len(picked) >= pass1_budget:
                break
            cnt_b = 0
            for rec in bucket:
                if len(picked) >= pass1_budget or cnt_b >= cap:
                    break
                rk_i = rec["raw_ik14"]
                if rk_i in seen_pk_rk or rk_i in rejected_rk:
                    continue
                mk, rk2 = _metric_and_ik14(rec["smiles"], key_cache)
                rk_u = rk2 or rk_i
                dedup_k = mk or rk_u
                if (
                    not rk_u
                    or dedup_k in seen_pk_mk
                    or _is_base_tautomer_dup_fast(
                        mk, rk_u, rec["_chkey"], meta["base_idx"], key_cache
                    )
                ):
                    rejected_rk.add(rk_i)
                    continue
                seen_pk_rk.add(rk_i)
                seen_pk_mk.add(dedup_k)
                clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
                clean_rec["key"] = dedup_k
                clean_rec["raw_ik14"] = rk_u
                clean_rec["s1_rank"] = s1_rank[rk_i]
                clean_rec["s15_rank"] = s15_rank[rk_i]
                picked.append(clean_rec)
                cnt_b += 1
        pass1_by_mid[mid] = picked
        if any(r["raw_ik14"] == gt["rk"] for r in all_novel):
            reached_n += 1
            if gt["rk"] in seen_pk_rk:
                in_p1_n += 1

    print(
        f"[val_c3 rl] sec={rl_sec:.1f} reached={reached_n}/{len(rl_tasks)} in_p1={in_p1_n}",
        flush=True,
    )

    sf_predictor = SpecFluxPredictor.load([specflux_dir], device=device, use_fp16=True)
    sf_cache: dict[str, tuple[object, object]] = {}
    mol_cands_p1 = [
        (mid, list(mol_meta[mid]["same_s98"]) + [c["smiles"] for c in cands], sf_queries[mid])
        for mid, cands in pass1_by_mid.items()
        if cands
    ]
    sf0_res, _, _, _ = score_molecules_specflux_batched(
        sf_predictor,
        mol_cands_p1,
        workers=1,
        base_graph_batch=128,
        use_missing_token=True,
        model_indices=[0],
        parsed_cache=sf_cache,
    )
    pass2_by_mid: dict[str, list[dict]] = {}
    for mid, cands in pass1_by_mid.items():
        arr = sf0_res.get(mid)
        if arr is None:
            continue
        n0 = len(mol_meta[mid]["same_s98"])
        r0 = [float(x) for x in arr[:n0] if math.isfinite(float(x)) and x > -1e8]
        rb = max(r0) if r0 else 0.0
        scored_ok = []
        for idx, rec in enumerate(cands):
            sc0 = float(arr[n0 + idx]) if n0 + idx < len(arr) else -1e9
            if not math.isfinite(sc0) or sc0 <= -1e8:
                continue
            rec["sf0_raw"] = round(sc0, 5)
            rec["sf0_delta"] = round(sc0 - rb, 5)
            scored_ok.append(rec)
        pass2_by_mid[mid] = select_pass2_candidates(scored_ok, pass2_k)

    mol_cands_p2 = [
        (mid, list(mol_meta[mid]["same_s98"]) + [c["smiles"] for c in cands], sf_queries[mid])
        for mid, cands in pass2_by_mid.items()
        if cands
    ]
    sf5_res, _, _, _ = score_molecules_specflux_batched(
        sf_predictor,
        mol_cands_p2,
        workers=1,
        base_graph_batch=128,
        use_missing_token=True,
        parsed_cache=sf_cache,
    )
    for mid, cands in pass2_by_mid.items():
        arr = sf5_res.get(mid)
        if arr is None:
            continue
        n0 = len(mol_meta[mid]["same_s98"])
        r5 = [float(x) for x in arr[:n0] if math.isfinite(float(x)) and x > -1e8]
        rb5 = max(r5) if r5 else 0.0
        for idx, rec in enumerate(cands):
            sc5 = float(arr[n0 + idx]) if n0 + idx < len(arr) else -1e9
            if not math.isfinite(sc5) or sc5 <= -1e8:
                continue
            rec["sf_raw"] = round(sc5, 5)
            rec["sf_delta"] = round(sc5 - rb5, 5)
    sf_cache.clear()
    del sf_predictor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cr_groups: list[dict] = []
    pc_tasks: list[tuple[tuple, list, dict]] = []
    pc_n_db: dict[tuple, int] = {}
    pc_refs: list[tuple[tuple, dict]] = []
    for mid, cands in pass2_by_mid.items():
        passing = []
        for c in cands:
            if "sf_raw" not in c or c["sf_raw"] <= -1e8:
                continue
            ok_a = c["sf_delta"] >= -0.14 and c["sf_raw"] >= 0.70
            ok_b = c["n_seeds"] >= 2 and c["sf_delta"] >= -0.18 and c["sf_raw"] >= 0.70
            if ok_a or ok_b:
                c["sf_passed"] = True
                passing.append(c)
        if not passing:
            continue
        db_clvs = []
        db_smis_ok = []
        for s in sub_lists[mid][:24]:
            cl = _fast_cleave_smi(s, clv_cache)
            if cl is not None:
                db_clvs.append(cl)
                db_smis_ok.append(s)
        gid = 0
        for c in passing:
            c_cl = _fast_cleave_smi(c["smiles"], clv_cache)
            if c_cl is None:
                continue
            hsig = heavy_signature(c_cl.graph)
            same_rows = [
                (s, cl)
                for s, cl in zip(db_smis_ok, db_clvs, strict=True)
                if heavy_signature(cl.graph) == hsig
            ]
            c["n_db"] = len(same_rows)
            d_s = [s for s, _ in same_rows]
            d_c = [cl for _, cl in same_rows]
            pk = ("val_c3_200", mid, gid)
            pc_tasks.append((pk, d_c + [c_cl], spec_map[mid]))
            pc_n_db[pk] = len(same_rows)
            pc_refs.append((pk, c))
            if len(same_rows) >= 2:
                cr_groups.append(
                    {
                        "bench": "val_c3_200",
                        "mid": mid,
                        "group_id": gid,
                        "n_db": len(same_rows),
                        "smiles": d_s + [c["smiles"]],
                        "cleavages": d_c + [c_cl],
                        "cand": c,
                    }
                )
            gid += 1

    sc_map, cr_nf, cr_s = _score_crv2_5fold(
        cr_groups, {"val_c3_200": spec_map}, crv2_dir, device
    )
    for grp in cr_groups:
        sc = sc_map.get(("val_c3_200", grp["mid"], grp["group_id"]))
        if sc is None:
            continue
        n_db = grp["n_db"]
        arr_sc = np.asarray(sc, dtype=np.float64)
        if not np.all(np.isfinite(arr_sc)):
            continue
        db_best = float(np.max(arr_sc[:n_db]))
        c_val = float(arr_sc[n_db])
        grp["cand"]["cr_val"] = round(c_val, 5)
        grp["cand"]["db_best_cr"] = round(db_best, 5)
        grp["cand"]["rel_margin"] = round(c_val - db_best, 5)
        grp["cleavages"] = []
    print(f"[val_c3 crv2] groups={len(cr_groups)} sec={cr_s} nf={cr_nf}", flush=True)

    pc_paths = {f"v7_f{i}": p for i, p in enumerate(v7_folds) if p.exists()}
    pc_exp = (
        crv2_dir / "config" / "baseline.yaml"
        if (crv2_dir / "config" / "baseline.yaml").exists()
        else Path("configs/baseline.yaml")
    )
    pc_scores, pc_nf, pc_s = _score_pc_models(
        pc_tasks, pc_paths, pc_exp, device, batch_size=2
    )
    print(f"[val_c3 pc5f] tasks={len(pc_tasks)} sec={pc_s} nf={pc_nf}", flush=True)

    v7_keys = [k for k in pc_scores if k.startswith("v7_f")]
    for pk, c in pc_refs:
        n_db = pc_n_db.get(pk, 0)
        arrs = []
        for vk in v7_keys:
            a = pc_scores[vk].get(pk)
            if a is not None and len(a) > n_db:
                aa = np.asarray(a, dtype=np.float64)
                if np.all(np.isfinite(aa)):
                    arrs.append(aa)
        if arrs and n_db > 0:
            ens = np.mean(arrs, axis=0)
            c["pc5_val"] = round(float(ens[n_db]), 5)
            c["db_best_pc5"] = round(float(np.max(ens[:n_db])), 5)
            c["pc5_rel"] = round(float(ens[n_db] - np.max(ens[:n_db])), 5)

    rl_cands_clean: dict[str, list[dict]] = {}
    p2_hits = 0
    for mid, cands in pass2_by_mid.items():
        gt = gt_map[mid]
        cleaned = []
        mol_hit = False
        for c in cands:
            if not c.get("sf_passed", False):
                continue
            item = dict(c)
            ih = _is_truth_smi(item["smiles"], gt, key_cache)
            item["is_hit"] = ih
            if ih:
                mol_hit = True
            cleaned.append(item)
        if mol_hit:
            p2_hits += 1
        rl_cands_clean[mid] = cleaned

    payload = {
        "meta": {
            "rl_ckpt": str(rl_ckpt),
            "n_tasks": len(open_ids),
            "reached": reached_n,
            "in_pass1": in_p1_n,
            "in_pass2_hits": p2_hits,
            "elapsed_s": round(time.perf_counter() - t_all, 2),
        },
        "benches": {
            "val_c3_200": {
                "open_ids": open_ids,
                "parent_fired": {},
                "ss_live": {},
                "mol_group_keys": mol_group_keys,
                "rl_cands": rl_cands_clean,
            }
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[val_c3 done] tasks={len(open_ids)} p2_hits={p2_hits} elapsed={payload['meta']['elapsed_s']}s",
        flush=True,
    )
    return payload
