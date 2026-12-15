import atexit
import multiprocessing
import os
import sys
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

from enveda_casmi.chemistry import molecule_from_graph, molecule_key
from enveda_casmi.inference.plausibility import implausible
from enveda_casmi.ranking.cleavage import (
    FRAGMENTS,
    GRAPH_SCALARS,
    POINTWISE_PHYSICS,
    PPM,
    PPM_CLIP,
    Graph,
    Peaks,
    cut_endpoints,
    fragment_scalars,
    match_topk_and_hits,
)
from enveda_casmi.ranking.dataset import (
    FAST_TAUTOMERS,
    TAUTOMER_COMPLETED,
    bucket_width,
)
from enveda_casmi.rl.data import (
    collate_packed_steps_np,
    collate_spectra_np,
    compute_xform_ms2_features,
    pack_state_for_peaks,
    spectrum_peaks_and_survival,
)
from enveda_casmi.rl.env import (
    BRANCH_HYPER,
    BRANCH_STOP,
    BRANCH_SWITCH,
    BRANCH_TRANSFER,
    BRANCH_UNIT,
    BRANCH_WAVESWAP,
    BRANCH_XFORM,
    Action,
    GraphState,
    _load_lib,
    analyze_state,
    apply_action_hash,
    augment_kekule_6rings,
    cleave_fast,
    expand_symmetry_targets,
    formula_and_ihd,
    formula_residual_vec,
    permute_graph,
    unpack_action,
    wl2_jaccard,
)
from enveda_casmi.rl.fp import compute_fp_features

_POOL: ProcessPoolExecutor | None = None
_POOL_WORKERS: int = 0


def _default_workers() -> int:
    env_w = os.environ.get("ENVEDA_RL_CPU_WORKERS")
    if env_w is not None:
        return max(0, int(env_w))
    main_mod = sys.modules.get("__main__")
    main_f = getattr(main_mod, "__file__", None)
    if not main_f or not os.path.isfile(str(main_f)):
        return 0
    cpus = os.cpu_count() or 4
    if cpus <= 4:
        return 0
    return min(12, max(2, cpus // 3))


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _load_lib()


def get_search_pool(workers: int | None = None) -> ProcessPoolExecutor | None:
    global _POOL, _POOL_WORKERS
    nw = _default_workers() if workers is None else workers
    if nw <= 1:
        return None
    if _POOL is not None and _POOL_WORKERS == nw:
        return _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=False)
        _POOL = None
    ctx = multiprocessing.get_context("spawn")
    _POOL = ProcessPoolExecutor(
        max_workers=nw, mp_context=ctx, initializer=_worker_init
    )
    _POOL_WORKERS = nw
    atexit.register(_shutdown_pool)
    return _POOL


def _shutdown_pool() -> None:
    global _POOL, _POOL_WORKERS
    if _POOL is not None:
        _POOL.shutdown(wait=False)
        _POOL = None
        _POOL_WORKERS = 0


@dataclass
class _CollateState:
    atoms: np.ndarray
    bonds: np.ndarray
    hydrogens: np.ndarray
    dists: np.ndarray
    total_h: int
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_ord: np.ndarray
    bridge: np.ndarray
    target_f_heavy: np.ndarray
    target_ihd_eff: int
    df_heavy: np.ndarray
    dihd: int
    is_exact_formula: bool
    sides_lo: np.ndarray | None = None
    sides_hi: np.ndarray | None = None
    transfer_dec_valid: np.ndarray | None = None
    transfer_inc_mask: np.ndarray | None = None
    branch_mask_arr: np.ndarray | None = None
    switches: np.ndarray | None = None
    hypers: np.ndarray | None = None
    units: np.ndarray | None = None
    waveswaps: np.ndarray | None = None
    xforms: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.atoms)

    @property
    def m(self) -> int:
        return len(self.edge_u)

    @property
    def formula_l1(self) -> int:
        return int(np.abs(self.df_heavy).sum()) + abs(int(self.dihd))

    def branch_mask(self) -> np.ndarray:
        assert self.branch_mask_arr is not None
        return self.branch_mask_arr

    def to_cleavage_graph(self) -> Graph:
        triples = np.stack(
            [self.edge_u, self.edge_v, self.edge_ord.astype(np.int16)], axis=1
        )
        return Graph(self.atoms, triples, self.hydrogens)

    def to_rdkit_mol(self):
        return molecule_from_graph(self.atoms, self.bonds)


def _pack_light_one(
    st: _CollateState,
    peaks: Peaks,
    pred_fp: np.ndarray | None,
) -> dict:
    cl = cleave_fast(st.to_cleavage_graph())
    hit, f_hit, f_obs = match_topk_and_hits(cl, peaks)
    n = st.n
    if len(peaks.scores) > 0:
        pk_exp = hit.explained.any(axis=1)
        exp_int = float(peaks.scores[pk_exp].sum()) / max(
            float(peaks.scores.sum()), 1e-6
        )
    else:
        exp_int = 0.0
    if hit.explained.any():
        er, ek = np.nonzero(hit.explained)
        ef = hit.fragments[er, ek]
        u_frags, inv = np.unique(ef, return_inverse=True)
        u_mem = cl.members[u_frags].copy()
        u_ends = cut_endpoints(cl, u_frags).astype(np.int16)
        u_scal = fragment_scalars(cl, u_frags)
        e_scal = u_scal[inv]
        e_phys = np.zeros((len(er), POINTWISE_PHYSICS), np.float32)
        e_phys[:, 0] = 1.0
        e_phys[:, 1:4] = e_scal[:, :3]
        e_phys[:, 4] = hit.hydrogen_shifts[er, ek] / 2.0
        e_phys[:, 5] = np.clip(hit.ppm[er, ek] / PPM, -PPM_CLIP, PPM_CLIP)
        e_phys[:, 6] = np.log1p(hit.multiplicity[er])
        e_phys[:, 7] = e_scal[:, 3]
        e_phys[:, 8:10] = e_scal[:, 4:6]
        e_phys[:, 10:12] = e_scal[:, 6:8]
        exp_peak = er.astype(np.int64)
        exp_k = ek.astype(np.int64)
        exp_u = inv.astype(np.int64)
    else:
        u_mem = np.zeros((0, n), bool)
        u_ends = np.zeros((0, 2, 2), np.int16)
        u_scal = np.zeros((0, GRAPH_SCALARS), np.float32)
        e_phys = np.zeros((0, POINTWISE_PHYSICS), np.float32)
        exp_peak = np.zeros(0, np.int64)
        exp_k = np.zeros(0, np.int64)
        exp_u = np.zeros(0, np.int64)
    listed = min(len(f_hit), FRAGMENTS)
    frag_members = np.zeros((FRAGMENTS, n), bool)
    frag_ends = np.full((FRAGMENTS, 2, 2), -1, np.int16)
    frag_scalars = np.zeros((FRAGMENTS, GRAPH_SCALARS), np.float32)
    frag_valid = np.zeros((FRAGMENTS,), bool)
    frag_hit = np.zeros((FRAGMENTS,), bool)
    frag_obs = np.zeros((FRAGMENTS,), np.float32)
    if listed:
        frag_members[:listed] = cl.members[:listed]
        frag_ends[:listed] = (
            cl.frag_ends_128
            if cl.frag_ends_128 is not None
            else cut_endpoints(cl, np.arange(listed))
        )
        frag_scalars[:listed] = (
            cl.frag_scalars_128
            if cl.frag_scalars_128 is not None
            else fragment_scalars(cl, np.arange(listed))
        )
        frag_valid[:listed] = True
        frag_hit[:listed] = f_hit[:listed]
        frag_obs[:listed] = f_obs[:listed]

    xform_atom_ms2, exp_int_dm, exp_int_sub = compute_xform_ms2_features(
        st, cl, peaks, f_obs
    )

    fp_feats = compute_fp_features(st, pred_fp)
    return {
        "delta_f": formula_residual_vec(
            st.df_heavy,
            st.dihd,
            st.is_exact_formula,
            exp_int_unsh=exp_int,
            exp_int_dm_sh=exp_int_dm,
            exp_int_sub_sh=exp_int_sub,
        ),
        "xform_atom_ms2": xform_atom_ms2,
        "u_members": u_mem,
        "u_ends": u_ends,
        "u_scalars": u_scal,
        "exp_peak": exp_peak,
        "exp_k": exp_k,
        "exp_u": exp_u,
        "exp_phys": e_phys,
        "frag_members": frag_members,
        "frag_ends": frag_ends,
        "frag_scalars": frag_scalars,
        "frag_valid": frag_valid,
        "frag_hit": frag_hit,
        "frag_obs": frag_obs,
        "target_locs": [],
        "prox": 0.0,
        "is_exact": False,
        "target_value": 0.0,
        "exp_int": float(exp_int),
        "fp_valid": fp_feats["fp_valid"],
        "fp_atom": fp_feats["fp_atom"],
        "fp_edge": fp_feats["fp_edge"],
        "fp_miss_bits": fp_feats["fp_miss_bits"],
        "fp_miss_probs": fp_feats["fp_miss_probs"],
        "fp_miss_valid": fp_feats["fp_miss_valid"],
        "fp_global": fp_feats["fp_global"],
        "fp_motif": fp_feats["fp_motif"],
        "fp_bern": fp_feats["fp_bern"],
    }


def _collate_state_from_graph(st: GraphState, score_only: bool) -> _CollateState:
    if score_only:
        return _CollateState(
            atoms=st.atoms,
            bonds=st.bonds,
            hydrogens=st.hydrogens,
            dists=st.dists,
            total_h=st.total_h,
            edge_u=st.edge_u,
            edge_v=st.edge_v,
            edge_ord=st.edge_ord,
            bridge=st.bridge,
            target_f_heavy=st.target_f_heavy,
            target_ihd_eff=st.target_ihd_eff,
            df_heavy=st.df_heavy,
            dihd=st.dihd,
            is_exact_formula=st.is_exact_formula,
        )
    return _CollateState(
        atoms=st.atoms,
        bonds=st.bonds,
        hydrogens=st.hydrogens,
        dists=st.dists,
        total_h=st.total_h,
        edge_u=st.edge_u,
        edge_v=st.edge_v,
        edge_ord=st.edge_ord,
        bridge=st.bridge,
        target_f_heavy=st.target_f_heavy,
        target_ihd_eff=st.target_ihd_eff,
        df_heavy=st.df_heavy,
        dihd=st.dihd,
        is_exact_formula=st.is_exact_formula,
        sides_lo=st.sides_lo,
        sides_hi=st.sides_hi,
        transfer_dec_valid=st.transfer_dec_valid,
        transfer_inc_mask=st.transfer_inc_mask,
        branch_mask_arr=st.branch_mask(),
        switches=st.switches,
        hypers=st.hypers,
        units=st.units,
        waveswaps=st.waveswaps,
        xforms=st.xforms,
    )


def _pack_and_collate_chunk_worker(
    args: tuple[
        list[tuple[int, _CollateState]],
        dict[int, Peaks],
        dict[int, np.ndarray | None],
        bool,
    ],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    items, peaks_map, fp_map, score_only = args
    n_it = len(items)
    packed: list[dict] = []
    fb_arr = np.empty(n_it, dtype=np.float32)
    fc_arr = np.empty(n_it, dtype=np.float32)
    ei_arr = np.empty(n_it, dtype=np.float32)
    spec_ids: list[int] = []
    for k, (mi, st) in enumerate(items):
        p_d = _pack_light_one(st, peaks_map[mi], fp_map[mi])
        p_d["state"] = st
        packed.append(p_d)
        fb_arr[k] = float(p_d["fp_bern"])
        fc_arr[k] = float(p_d["fp_global"][0])
        ei_arr[k] = float(p_d["exp_int"])
        spec_ids.append(mi)
    np_batch = collate_packed_steps_np(
        packed,
        spec_idx=spec_ids,
        include_targets=False,
        score_only=score_only,
    )
    return np_batch, fb_arr, fc_arr, ei_arr


def iter_pack_and_collate_chunks(
    pool: ProcessPoolExecutor,
    chunk_groups: list[list[int]],
    items_states: list[tuple[int, GraphState]],
    peaks_list: list[Peaks],
    fp_getter,
    score_only: bool,
    max_in_flight: int | None = None,
) -> Iterator[
    tuple[
        list[int],
        list[tuple[int, GraphState]],
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
]:
    n_chunks = len(chunk_groups)
    if n_chunks == 0:
        return
    limit = max(4, _POOL_WORKERS + 2) if max_in_flight is None else max(1, max_in_flight)
    pending: deque[tuple[list[int], list[tuple[int, GraphState]], Future]] = deque()
    next_i = 0

    def _submit_one(c_idx: int) -> None:
        idxs = chunk_groups[c_idx]
        ch = [items_states[k] for k in idxs]
        c_items = [(mi, _collate_state_from_graph(st, score_only)) for mi, st in ch]
        uniq_m = {mi for mi, _ in ch}
        peaks_map = {mi: peaks_list[mi] for mi in uniq_m}
        fp_map = {mi: fp_getter(mi) for mi in uniq_m}
        fut = pool.submit(
            _pack_and_collate_chunk_worker, (c_items, peaks_map, fp_map, score_only)
        )
        pending.append((idxs, ch, fut))

    while next_i < n_chunks and len(pending) < limit:
        _submit_one(next_i)
        next_i += 1

    while pending:
        idxs, ch, fut = pending.popleft()
        if next_i < n_chunks:
            _submit_one(next_i)
            next_i += 1
        np_batch, fb_arr, fc_arr, ei_arr = fut.result()
        yield idxs, ch, np_batch, fb_arr, fc_arr, ei_arr


def _scaled_quotas_local(
    is_exact_formula: bool,
    branch_k: int,
    min_sw: int,
    min_hyp: int,
    min_unit: int,
    min_ws: int,
    min_xf: int,
) -> list[tuple[int, int]]:
    if not is_exact_formula:
        q_xf = max(min_xf, branch_k - 1) if min_xf > 0 else 0
        q_xf = min(q_xf, branch_k)
        out_q: list[tuple[int, int]] = []
        if q_xf > 0:
            out_q.append((BRANCH_XFORM, q_xf))
        if min_ws > 0 and q_xf < branch_k:
            out_q.append((BRANCH_WAVESWAP, 1))
        return out_q
    raw = [
        (BRANCH_TRANSFER, 2),
        (BRANCH_UNIT, min_unit),
        (BRANCH_WAVESWAP, min_ws),
        (BRANCH_SWITCH, min_sw),
        (BRANCH_HYPER, min_hyp),
    ]
    cap = max(0, branch_k // 2)
    active = [(br, q) for br, q in raw if q > 0]
    tot = sum(q for _, q in active)
    if tot <= cap:
        return active
    scaled: list[tuple[int, int]] = []
    used = 0
    for br, q in active:
        if used >= cap:
            break
        sq = min(q, max(1, (q * cap) // max(1, tot)), cap - used)
        if sq > 0:
            scaled.append((br, sq))
            used += sq
    return scaled


def _expand_batch_worker(
    args: tuple[
        list[
            tuple[
                int,
                list[
                    tuple[
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        int,
                        bool,
                        int,
                        frozenset[int],
                        list[tuple[float, Action]],
                        int,
                    ]
                ],
                set[int],
            ]
        ],
        int,
        int,
        int,
        int,
        int,
        int,
        bool,
        bool,
        dict[int, int] | None,
    ],
) -> list[tuple[int, list[int], list[tuple[int, GraphState, float, int, Action, frozenset[int]]]]]:
    (
        mol_jobs,
        branch_k,
        min_sw,
        min_hyp,
        min_unit,
        min_ws,
        min_xf,
        exact_formula_only,
        score_only,
        per_mol_k,
    ) = args
    results: list[
        tuple[int, list[int], list[tuple[int, GraphState, float, int, Action, frozenset[int]]]]
    ] = []
    for mol_i, beam_entries, vis in mol_jobs:
        eff_k = per_mol_k.get(mol_i, branch_k) if per_mol_k is not None else branch_k
        new_vis: list[int] = []
        mol_out: list[tuple[int, GraphState, float, int, Action, frozenset[int]]] = []
        for (
            atoms,
            bonds,
            tf,
            ti,
            is_ex,
            par_h,
            t_vis,
            cands,
            entry_idx,
        ) in beam_entries:
            out_e: list[tuple[GraphState, float, Action]] = []

            def _try_add(
                lp: float,
                act: Action,
                _atoms=atoms,
                _bonds=bonds,
                _tf=tf,
                _ti=ti,
                _is_ex=is_ex,
                _vis=vis,
                _t_vis=t_vis,
                _new_vis=new_vis,
                _out_e=out_e,
            ) -> bool:
                if act.branch == BRANCH_STOP:
                    return False
                if exact_formula_only and (not _is_ex) and act.branch != BRANCH_XFORM:
                    return False
                hres = apply_action_hash(_atoms, _bonds, act)
                if hres is None:
                    return False
                gh, wl2, wl3, na, nb = hres
                if gh in _vis or gh in _t_vis:
                    return False
                if exact_formula_only and (not _is_ex or act.branch == BRANCH_XFORM):
                    fi = formula_and_ihd(na, nb)
                    if fi is None or fi[1] != _ti or not np.array_equal(fi[0], _tf):
                        return False
                try:
                    nst = analyze_state(
                        na,
                        nb,
                        target_f_heavy=_tf,
                        target_ihd=_ti,
                        score_only=score_only,
                        precomputed_wl=(gh, wl2, wl3),
                    )
                except ValueError:
                    return False
                _vis.add(nst.wl3_ki)
                _new_vis.append(nst.wl3_ki)
                _out_e.append((nst, lp, act))
                return True

            quotas = _scaled_quotas_local(
                is_ex, eff_k, min_sw, min_hyp, min_unit, min_ws, min_xf
            )
            for br_id, q_n in quotas:
                added = 0
                for lp, act in cands:
                    if len(out_e) >= eff_k or added >= q_n:
                        break
                    if act.branch == br_id and _try_add(lp, act):
                        added += 1
            for lp, act in cands:
                if len(out_e) >= eff_k:
                    break
                _try_add(lp, act)
            for nst, lp, act in out_e:
                mol_out.append(
                    (entry_idx, nst, lp, par_h, act, t_vis | frozenset({nst.wl3_ki}))
                )
        results.append((mol_i, new_vis, mol_out))
    return results


def expand_mols_parallel(
    pool: ProcessPoolExecutor,
    mol_jobs: list[
        tuple[
            int,
            list[
                tuple[
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    int,
                    bool,
                    int,
                    frozenset[int],
                    list[tuple[float, Action]],
                    int,
                ]
            ],
            set[int],
        ]
    ],
    branch_k: int,
    min_sw: int,
    min_hyp: int,
    min_unit: int,
    min_ws: int,
    min_xf: int,
    exact_formula_only: bool,
    score_only: bool,
    per_mol_k: dict[int, int] | None = None,
) -> list[tuple[int, list[int], list[tuple[int, GraphState, float, int, Action, frozenset[int]]]]]:
    if not mol_jobs:
        return []
    nw = max(1, _POOL_WORKERS)
    chunk_sz = max(2, (len(mol_jobs) + nw - 1) // nw)
    tasks = [
        (
            mol_jobs[i : i + chunk_sz],
            branch_k,
            min_sw,
            min_hyp,
            min_unit,
            min_ws,
            min_xf,
            exact_formula_only,
            score_only,
            per_mol_k,
        )
        for i in range(0, len(mol_jobs), chunk_sz)
    ]
    out: list[
        tuple[int, list[int], list[tuple[int, GraphState, float, int, Action, frozenset[int]]]]
    ] = []
    for part in pool.map(_expand_batch_worker, tasks):
        out.extend(part)
    return out


def _exit_update_step_worker(
    args: tuple[list, list, list, int],
) -> tuple[
    tuple[dict, dict] | None,
    list[tuple[dict, dict, np.ndarray, np.ndarray, int, list[tuple[int, int, bool]]]],
]:
    pos_jobs, neg_jobs, lw_jobs, step_seed = args
    rng = np.random.default_rng(step_seed)
    packed_steps: list[dict] = []
    spectra_list: list[dict[str, np.ndarray]] = []

    for ta, tb, a, b, act_row, rem, prox, sp, pfp in pos_jobs:
        fi = formula_and_ihd(ta, tb)
        if fi is None:
            continue
        tf, ti = fi
        try:
            act = unpack_action(act_row)
            pa, pb, inv_perm = permute_graph(a, b, rng)
            p_act = act.permute(inv_perm)
            st = analyze_state(pa, pb, target_f_heavy=tf, target_ihd=ti)
        except ValueError:
            continue
        if not st.is_legal(p_act):
            continue
        tgts = expand_symmetry_targets(st, [p_act], max_targets=16)
        if not tgts:
            continue
        pks, _ = spectrum_peaks_and_survival(sp)
        packed_steps.append(
            pack_state_for_peaks(
                st,
                pks,
                targets=tgts,
                prox=prox,
                is_exact=False,
                target_value=float(0.80 ** max(1, rem)),
                pred_fp=pfp,
            )
        )
        spectra_list.append(sp)

    for ta, tb, a, b, prox, sp, pfp in neg_jobs:
        fi = formula_and_ihd(ta, tb)
        if fi is None:
            continue
        tf, ti = fi
        try:
            pa, pb, _ = permute_graph(a, b, rng)
            st = analyze_state(pa, pb, target_f_heavy=tf, target_ihd=ti)
        except ValueError:
            continue
        pks, _ = spectrum_peaks_and_survival(sp)
        packed_steps.append(
            pack_state_for_peaks(
                st,
                pks,
                targets=[],
                prox=prox,
                is_exact=False,
                target_value=0.0,
                pred_fp=pfp,
            )
        )
        spectra_list.append(sp)

    ex_out: tuple[dict, dict] | None = None
    if packed_steps:
        sp_b, _ = collate_spectra_np(spectra_list)
        st_b = collate_packed_steps_np(packed_steps, include_targets=True)
        ex_out = (sp_b, st_b)

    lw_built: list[tuple[dict, list[dict], list[float], bool, int]] = []
    for ta, tb, neg_list, sp, pfp, truth_absent in lw_jobs:
        tb_aug = augment_kekule_6rings(ta, tb, rng)
        pa_t, pb_t, _ = permute_graph(ta, tb_aug, rng)
        try:
            truth_st = analyze_state(pa_t, pb_t, score_only=True)
        except ValueError:
            continue
        pks, _ = spectrum_peaks_and_survival(sp)
        cur_group: list[tuple[GraphState, bool, float]] = (
            [] if truth_absent else [(truth_st, True, 1.0)]
        )
        for na, nb in neg_list:
            nb_aug = augment_kekule_6rings(na, nb, rng)
            pa_n, pb_n, _ = permute_graph(na, nb_aug, rng)
            try:
                nst = analyze_state(pa_n, pb_n, score_only=True)
            except ValueError:
                continue
            cur_group.append(
                (nst, False, wl2_jaccard(nst.wl2_sorted, truth_st.wl2_sorted))
            )
        if len(cur_group) < 3:
            continue
        lw_steps = [
            pack_state_for_peaks(
                st_g,
                pks,
                targets=None,
                prox=pr_g,
                is_exact=is_p,
                target_value=1.0 if is_p else 0.0,
                pred_fp=pfp,
            )
            for st_g, is_p, pr_g in cur_group
        ]
        max_n_g = max(st_g.n for st_g, _, _ in cur_group)
        lw_built.append(
            (
                sp,
                lw_steps,
                [1.0 if is_p else 0.0 for _, is_p, _ in cur_group],
                not truth_absent,
                max_n_g,
            )
        )

    lw_batches: list[
        tuple[dict, dict, np.ndarray, np.ndarray, int, list[tuple[int, int, bool]]]
    ] = []
    if lw_built:
        can_fuse = len(lw_built) > 1 and max(g[4] for g in lw_built) <= 64
        if can_fuse:
            all_sp = [g[0] for g in lw_built]
            all_steps: list[dict] = []
            all_spec_idx: list[int] = []
            all_gids: list[int] = []
            all_pos: list[float] = []
            slices: list[tuple[int, int, bool]] = []
            off = 0
            for gi, (_, steps_g, pos_g, has_pos, _) in enumerate(lw_built):
                all_steps.extend(steps_g)
                all_spec_idx.extend([gi] * len(steps_g))
                all_gids.extend([gi] * len(steps_g))
                all_pos.extend(pos_g)
                slices.append((off, off + len(steps_g), has_pos))
                off += len(steps_g)
            sp_b, _ = collate_spectra_np(all_sp)
            st_b = collate_packed_steps_np(
                all_steps,
                spec_idx=all_spec_idx,
                include_targets=True,
                score_only=True,
            )
            lw_batches.append(
                (
                    sp_b,
                    st_b,
                    np.asarray(all_gids, dtype=np.int64),
                    np.asarray(all_pos, dtype=np.float32),
                    len(lw_built),
                    slices,
                )
            )
        else:
            for sp_g, steps_g, pos_g, has_pos, _ in lw_built:
                sp_b, _ = collate_spectra_np([sp_g])
                st_b = collate_packed_steps_np(
                    steps_g,
                    spec_idx=[0] * len(steps_g),
                    include_targets=True,
                    score_only=True,
                )
                lw_batches.append(
                    (
                        sp_b,
                        st_b,
                        np.zeros(len(steps_g), dtype=np.int64),
                        np.asarray(pos_g, dtype=np.float32),
                        1,
                        [(0, len(steps_g), has_pos)],
                    )
                )

    return ex_out, lw_batches


def iter_exit_update_batches(
    pool: ProcessPoolExecutor | None,
    step_job_iter,
    max_in_flight: int | None = None,
):
    if pool is None:
        for job in step_job_iter:
            yield _exit_update_step_worker(job)
        return
    limit = max(4, _POOL_WORKERS + 2) if max_in_flight is None else max(1, max_in_flight)
    pending: deque[Future] = deque()
    it = iter(step_job_iter)
    exhausted = False
    while len(pending) < limit:
        try:
            job = next(it)
        except StopIteration:
            exhausted = True
            break
        pending.append(pool.submit(_exit_update_step_worker, job))
    while pending:
        fut = pending.popleft()
        if not exhausted:
            try:
                job = next(it)
            except StopIteration:
                exhausted = True
            else:
                pending.append(pool.submit(_exit_update_step_worker, job))
        yield fut.result()


def _strict_metric_keys_mol(mol: Chem.Mol) -> set[str] | None:
    mk = molecule_key(mol)
    if not mk:
        return None
    try:
        enum = FAST_TAUTOMERS.Enumerate(mol)
    except (ValueError, RuntimeError):
        return None
    if enum.status != TAUTOMER_COMPLETED or not enum.tautomers:
        return None
    best_mol = max(enum.tautomers, key=FAST_TAUTOMERS.ScoreTautomer)
    cmk = molecule_key(best_mol)
    if not cmk:
        return None
    return {mk[:14], cmk[:14]}


def _filter_hard_neg_chunk_worker(
    args: tuple[
        list[
            tuple[
                int,
                set[str],
                float,
                list[tuple[np.ndarray, np.ndarray, float, float]],
            ]
        ],
        set[str],
        int,
        int,
    ],
) -> list[tuple[int, list[str], float, int]]:
    RDLogger.DisableLog("rdApp.*")
    jobs, excluded_keys, max_keep, v7_keep = args
    results: list[tuple[int, list[str], float, int]] = []
    for mol_i, truth_keys, truth_v7, cands in jobs:
        if not cands:
            continue
        by_v7 = sorted(range(len(cands)), key=lambda j: cands[j][2], reverse=True)
        by_s1 = sorted(range(len(cands)), key=lambda j: cands[j][3], reverse=True)
        ordered: list[int] = []
        seen_idx: set[int] = set()
        for j in by_v7[: max(v7_keep * 3, 18)]:
            if j not in seen_idx:
                seen_idx.add(j)
                ordered.append(j)
        for j in by_s1[: max(max_keep * 3, 24)]:
            if j not in seen_idx:
                seen_idx.add(j)
                ordered.append(j)
        kept: list[str] = []
        kept_seen: set[str] = set()
        n_fooled = 0
        top_v7 = -1e9
        n_from_v7 = 0
        v7_top_set = set(by_v7[: max(v7_keep * 3, 18)])
        s1_extra: list[tuple[str, float]] = []
        for j in ordered:
            atoms, bonds, sc_v7, _sc_s1 = cands[j]
            mol = molecule_from_graph(atoms, bonds)
            if mol is None or implausible(mol):
                continue
            keys = _strict_metric_keys_mol(mol)
            if keys is None or (keys & truth_keys) or (keys & excluded_keys):
                continue
            smi = Chem.MolToSmiles(mol, isomericSmiles=False)
            if smi in kept_seen:
                continue
            kept_seen.add(smi)
            if j in v7_top_set and n_from_v7 < v7_keep:
                kept.append(smi)
                n_from_v7 += 1
                top_v7 = max(top_v7, float(sc_v7))
                if float(sc_v7) >= truth_v7:
                    n_fooled += 1
            else:
                s1_extra.append((smi, float(sc_v7)))
            if len(kept) >= v7_keep and len(kept) + len(s1_extra) >= max_keep:
                break
        for smi, sc_v7 in s1_extra:
            if len(kept) >= max_keep:
                break
            kept.append(smi)
            top_v7 = max(top_v7, sc_v7)
            if sc_v7 >= truth_v7:
                n_fooled += 1
        if kept:
            results.append((mol_i, kept, top_v7, n_fooled))
    return results


def filter_hard_negatives_parallel(
    pool: ProcessPoolExecutor | None,
    jobs: list[
        tuple[
            int,
            set[str],
            float,
            list[tuple[np.ndarray, np.ndarray, float, float]],
        ]
    ],
    excluded_keys: set[str],
    max_keep: int = 10,
    v7_keep: int = 6,
) -> list[tuple[int, list[str], float, int]]:
    if not jobs:
        return []
    if pool is None or len(jobs) < 8:
        return _filter_hard_neg_chunk_worker((jobs, excluded_keys, max_keep, v7_keep))
    n_chunks = min(max(2, _POOL_WORKERS * 2), len(jobs))
    sz = (len(jobs) + n_chunks - 1) // n_chunks
    futs = [
        pool.submit(
            _filter_hard_neg_chunk_worker,
            (jobs[c0 : c0 + sz], excluded_keys, max_keep, v7_keep),
        )
        for c0 in range(0, len(jobs), sz)
    ]
    out: list[tuple[int, list[str], float, int]] = []
    for fut in futs:
        out.extend(fut.result())
    return out


def _pack_light_v7_chunk_worker(
    args: tuple[
        list[
            tuple[
                int,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
            ]
        ],
        dict[int, Peaks],
    ],
) -> dict[str, np.ndarray]:
    chunk, peaks_map = args
    b = len(chunk)
    max_n = bucket_width(max(len(x[1]) for x in chunk))
    atoms = np.zeros((b, max_n), np.int64)
    hydrogens = np.zeros((b, max_n), np.int64)
    atom_mask = np.zeros((b, max_n), bool)
    bonds = np.zeros((b, max_n, max_n), np.int8)
    frag_members = np.zeros((b, FRAGMENTS, max_n), bool)
    frag_ends = np.full((b, FRAGMENTS, 2, 2), -1, np.int16)
    frag_scalars = np.zeros((b, FRAGMENTS, GRAPH_SCALARS), np.float32)
    frag_valid = np.zeros((b, FRAGMENTS), bool)
    frag_hit = np.zeros((b, FRAGMENTS), bool)
    frag_obs = np.zeros((b, FRAGMENTS), np.float32)
    u_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    exp_pair_parts, exp_peak_parts, exp_k_parts, exp_u_parts, exp_phys_parts = (
        [],
        [],
        [],
        [],
        [],
    )
    for i, (mi, a, bd, hy, eu, ev, eo) in enumerate(chunk):
        n = len(a)
        atoms[i, :n] = a
        hydrogens[i, :n] = hy
        atom_mask[i, :n] = True
        bonds[i, :n, :n] = bd
        triples = np.stack([eu, ev, eo.astype(np.int16)], axis=1)
        cl = cleave_fast(Graph(a, triples, hy))
        hit, f_hit, f_obs = match_topk_and_hits(cl, peaks_map[mi])
        listed = min(len(f_hit), FRAGMENTS)
        if listed:
            frag_members[i, :listed, :n] = cl.members[:listed]
            frag_ends[i, :listed] = (
                cl.frag_ends_128
                if cl.frag_ends_128 is not None
                else cut_endpoints(cl, np.arange(listed))
            )
            frag_scalars[i, :listed] = (
                cl.frag_scalars_128
                if cl.frag_scalars_128 is not None
                else fragment_scalars(cl, np.arange(listed))
            )
            frag_valid[i, :listed] = True
            frag_hit[i, :listed] = f_hit[:listed]
            frag_obs[i, :listed] = f_obs[:listed]
        if hit.explained.any():
            er, ek = np.nonzero(hit.explained)
            ef = hit.fragments[er, ek]
            u_frags, inv = np.unique(ef, return_inverse=True)
            u_mem = cl.members[u_frags].copy()
            u_ends_i = cut_endpoints(cl, u_frags).astype(np.int16)
            u_scal = fragment_scalars(cl, u_frags)
            e_scal = u_scal[inv]
            e_phys = np.zeros((len(er), POINTWISE_PHYSICS), np.float32)
            e_phys[:, 0] = 1.0
            e_phys[:, 1:4] = e_scal[:, :3]
            e_phys[:, 4] = hit.hydrogen_shifts[er, ek] / 2.0
            e_phys[:, 5] = np.clip(hit.ppm[er, ek] / PPM, -PPM_CLIP, PPM_CLIP)
            e_phys[:, 6] = np.log1p(hit.multiplicity[er])
            e_phys[:, 7] = e_scal[:, 3]
            e_phys[:, 8:10] = e_scal[:, 4:6]
            e_phys[:, 10:12] = e_scal[:, 6:8]
            u_list.append((u_mem, u_ends_i, u_scal))
            exp_pair_parts.append(np.full(len(er), i, np.int64))
            exp_peak_parts.append(er.astype(np.int64))
            exp_k_parts.append(ek.astype(np.int64))
            exp_u_parts.append(inv.astype(np.int64))
            exp_phys_parts.append(e_phys)
        else:
            u_list.append(
                (
                    np.zeros((0, n), bool),
                    np.zeros((0, 2, 2), np.int16),
                    np.zeros((0, GRAPH_SCALARS), np.float32),
                )
            )
    u_max = max(1, max((len(x[0]) for x in u_list), default=0))
    u_members = np.zeros((b, u_max, max_n), bool)
    u_ends = np.full((b, u_max, 2, 2), -1, np.int16)
    u_scalars = np.zeros((b, u_max, GRAPH_SCALARS), np.float32)
    for i, (row, (um, ue, us)) in enumerate(zip(chunk, u_list, strict=True)):
        ul = len(um)
        if ul:
            u_members[i, :ul, : len(row[1])] = um
            u_ends[i, :ul] = ue
            u_scalars[i, :ul] = us
    return {
        "spec_idx": np.asarray([x[0] for x in chunk], dtype=np.int64),
        "atoms": atoms,
        "hydrogens": hydrogens,
        "atom_mask": atom_mask,
        "bonds": bonds,
        "frag_members": frag_members,
        "frag_ends": frag_ends,
        "frag_scalars": frag_scalars,
        "frag_valid": frag_valid,
        "frag_hit": frag_hit,
        "frag_obs": frag_obs,
        "u_members": u_members,
        "u_ends": u_ends,
        "u_scalars": u_scalars,
        "exp_pair": (
            np.concatenate(exp_pair_parts) if exp_pair_parts else np.zeros(0, np.int64)
        ),
        "exp_peak": (
            np.concatenate(exp_peak_parts) if exp_peak_parts else np.zeros(0, np.int64)
        ),
        "exp_k": (
            np.concatenate(exp_k_parts) if exp_k_parts else np.zeros(0, np.int64)
        ),
        "exp_u": (
            np.concatenate(exp_u_parts) if exp_u_parts else np.zeros(0, np.int64)
        ),
        "exp_phys": (
            np.concatenate(exp_phys_parts)
            if exp_phys_parts
            else np.zeros((0, POINTWISE_PHYSICS), np.float32)
        ),
    }


def iter_pack_light_v7_chunks(
    pool: ProcessPoolExecutor | None,
    chunk_groups: list[list[int]],
    items_graphs: list[
        tuple[
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ],
    peaks_list: list[Peaks],
    max_in_flight: int | None = None,
) -> Iterator[tuple[list[int], dict[str, np.ndarray]]]:
    n_chunks = len(chunk_groups)
    if n_chunks == 0:
        return
    if pool is None or n_chunks < 2:
        for idxs in chunk_groups:
            ch = [items_graphs[k] for k in idxs]
            uniq_m = {x[0] for x in ch}
            pmap = {mi: peaks_list[mi] for mi in uniq_m}
            yield idxs, _pack_light_v7_chunk_worker((ch, pmap))
        return
    limit = max(4, _POOL_WORKERS + 2) if max_in_flight is None else max(1, max_in_flight)
    pending: deque[tuple[list[int], Future]] = deque()
    next_i = 0

    def _submit(c_idx: int) -> None:
        idxs = chunk_groups[c_idx]
        ch = [items_graphs[k] for k in idxs]
        uniq_m = {x[0] for x in ch}
        pmap = {mi: peaks_list[mi] for mi in uniq_m}
        pending.append((idxs, pool.submit(_pack_light_v7_chunk_worker, (ch, pmap))))

    while next_i < n_chunks and len(pending) < limit:
        _submit(next_i)
        next_i += 1
    while pending:
        idxs, fut = pending.popleft()
        if next_i < n_chunks:
            _submit(next_i)
            next_i += 1
        yield idxs, fut.result()


def _bridge_hindsight_chunk_worker(
    args: tuple[
        list[
            tuple[
                int,
                np.ndarray,
                np.ndarray,
                set[int],
                list[tuple[int, np.ndarray, np.ndarray]],
                int,
            ]
        ],
        int,
        int,
        int,
    ],
) -> list[tuple[int, int, list[Action]]]:
    from enveda_casmi.rl.mitm import mitm_find_path

    jobs, bwd_depth, fwd_depth, beam_w = args
    out: list[tuple[int, int, list[Action]]] = []
    for mol_i, ta, tb, tauts, anchors, job_seed in jobs:
        try:
            truth = analyze_state(ta, tb)
        except ValueError:
            continue
        rng = np.random.default_rng(job_seed)
        best_h = -1
        best_acts: list[Action] = []
        for anc_h, aa, ab in anchors:
            br = mitm_find_path(
                aa,
                ab,
                truth,
                tauts,
                rng,
                bwd_depth=bwd_depth,
                fwd_depth=fwd_depth,
                beam_w=beam_w,
            )
            if br:
                acts = [row[2] for row in br]
                if not best_acts or len(acts) < len(best_acts):
                    best_h = anc_h
                    best_acts = acts
                if len(best_acts) <= 2:
                    break
        if best_acts:
            out.append((mol_i, best_h, best_acts))
    return out


def bridge_hindsight_parallel(
    pool: ProcessPoolExecutor | None,
    jobs: list[
        tuple[
            int,
            np.ndarray,
            np.ndarray,
            set[int],
            list[tuple[int, np.ndarray, np.ndarray]],
            int,
        ]
    ],
    bwd_depth: int = 3,
    fwd_depth: int = 2,
    beam_w: int = 10,
) -> list[tuple[int, int, list[Action]]]:
    if not jobs:
        return []
    if pool is None or len(jobs) < 4:
        return _bridge_hindsight_chunk_worker((jobs, bwd_depth, fwd_depth, beam_w))
    n_chunks = min(max(2, _POOL_WORKERS * 2), len(jobs))
    sz = (len(jobs) + n_chunks - 1) // n_chunks
    futs = [
        pool.submit(
            _bridge_hindsight_chunk_worker,
            (jobs[c0 : c0 + sz], bwd_depth, fwd_depth, beam_w),
        )
        for c0 in range(0, len(jobs), sz)
    ]
    res: list[tuple[int, int, list[Action]]] = []
    for fut in futs:
        res.extend(fut.result())
    return res
