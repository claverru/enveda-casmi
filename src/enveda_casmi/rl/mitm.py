import contextlib
import csv
import json
import multiprocessing
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem

from enveda_casmi.chemistry import canonical_tautomer, molecule_key
from enveda_casmi.rl.bench133 import (
    DEFAULT_COHORT,
    DEFAULT_REF_DIR,
    MaskedClass3RefIndex,
)
from enveda_casmi.rl.data import CompactRLCache, _pack_graph_list
from enveda_casmi.rl.env import (
    BRANCH_HYPER,
    BRANCH_SWITCH,
    BRANCH_TRANSFER,
    BRANCH_UNIT,
    BRANCH_WAVESWAP,
    BRANCH_XFORM,
    XF_ADD_MOTIF,
    XF_DEL_MOTIF,
    Action,
    GraphState,
    _load_lib,
    _sample_random_legal_actions,
    analyze_state,
    apply_action_hash,
    apply_action_with_inverse,
    compute_formula_invariants,
    compute_hydrogens,
    graph_arrays_from_smiles,
    pack_action,
    pair_tables,
    wl2_jaccard,
)
from enveda_casmi.rl.motifs import MOTIF_F_HEAVY

DEFAULT_OOD_KEYS = Path("data/prepared/bench-ood-keys/keys.parquet")
DEFAULT_BENCH_MAIN_SOL = Path("outputs/experiments/team-merge/bench-main/solution.csv")
DEFAULT_BENCH_EAD_SOL = Path("outputs/experiments/team-merge/bench-ead-confirm/solution.csv")


def _smi_keys_fast(smi: str) -> set[str]:
    out: set[str] = set()
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return out
    with contextlib.suppress(ValueError, RuntimeError, TypeError):
        ik = Chem.MolToInchiKey(m)
        if ik:
            out.add(ik[:14])
    mk = molecule_key(m)
    if mk:
        out.add(mk[:14])
    ct = canonical_tautomer(m)
    if ct is not None:
        cmk = molecule_key(ct)
        if cmk:
            out.add(cmk[:14])
        with contextlib.suppress(ValueError, RuntimeError, TypeError):
            cik = Chem.MolToInchiKey(ct)
            if cik:
                out.add(cik[:14])
    return out


def load_all_bench_mask_keys(
    ood_keys_path: Path = DEFAULT_OOD_KEYS,
    bench_main_sol: Path = DEFAULT_BENCH_MAIN_SOL,
    bench_ead_sol: Path = DEFAULT_BENCH_EAD_SOL,
    bench133_cohort: Path = DEFAULT_COHORT,
    cache_path: Path | None = None,
) -> set[str]:
    if cache_path is not None and cache_path.exists():
        return set(json.loads(cache_path.read_text()))
    keys: set[str] = set()
    if ood_keys_path.exists():
        df = pl.read_parquet(ood_keys_path)
        for col in df.columns:
            if "key" in col or "ik" in col:
                keys |= {str(x)[:14] for x in df[col].drop_nulls().to_list()}
    for sol_p in (bench_main_sol, bench_ead_sol):
        if sol_p.exists():
            with sol_p.open(newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    keys |= _smi_keys_fast(row["smiles"])
    if bench133_cohort.exists():
        for x in json.loads(bench133_cohort.read_text()):
            for k in (x.get("key"), x.get("ik14")):
                if k:
                    keys.add(str(k)[:14])
            if x.get("smiles"):
                keys |= _smi_keys_fast(x["smiles"])
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(sorted(keys)) + "\n")
    return keys


def _find_graph_iso(
    a1: np.ndarray,
    b1: np.ndarray,
    wl3_1: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
    wl3_2: np.ndarray,
    strict_bo: bool = True,
    max_nodes: int = 512,
) -> np.ndarray | None:
    n = len(a1)
    if n != len(a2):
        return None
    g1: dict[tuple[int, int], list[int]] = {}
    g2: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        k1 = (int(a1[i]), int(wl3_1[i]))
        g1.setdefault(k1, []).append(i)
        k2 = (int(a2[i]), int(wl3_2[i]))
        g2.setdefault(k2, []).append(i)
    if len(g1) != len(g2):
        return None
    for k, v1 in g1.items():
        v2 = g2.get(k)
        if v2 is None or len(v2) != len(v1):
            return None

    adj1 = [np.flatnonzero(b1[i]).tolist() for i in range(n)]
    order: list[int] = []
    cands: dict[int, list[int]] = {}
    for k in sorted(g1.keys(), key=lambda x: len(g1[x])):
        v1 = g1[k]
        v2 = g2[k]
        for u in v1:
            order.append(u)
            cands[u] = v2

    mapping = [-1] * n
    used = [False] * n
    steps = [0]

    def dfs(pos: int) -> bool:
        if pos == n:
            return True
        steps[0] += 1
        if steps[0] > max_nodes:
            return False
        u = order[pos]
        u_nbrs = adj1[u]
        for v in cands[u]:
            if used[v]:
                continue
            ok = True
            for w in u_nbrs:
                mw = mapping[w]
                if mw >= 0:
                    if strict_bo:
                        if int(b2[v, mw]) != int(b1[u, w]):
                            ok = False
                            break
                    else:
                        if (b2[v, mw] > 0) != (b1[u, w] > 0):
                            ok = False
                            break
            if not ok:
                continue
            mapping[u] = v
            used[v] = True
            if dfs(pos + 1):
                return True
            mapping[u] = -1
            used[v] = False
        return False

    if dfs(0):
        return np.asarray(mapping, dtype=np.int32)
    return None


def _atom_1hop_sigs(
    atoms: np.ndarray, bonds: np.ndarray, hydrogens: np.ndarray
) -> list[tuple]:
    n = len(atoms)
    out: list[tuple] = []
    for i in range(n):
        nbrs = np.flatnonzero(bonds[i])
        nsig = tuple(sorted(int(atoms[j]) for j in nbrs.tolist()))
        out.append((int(atoms[i]), int(hydrogens[i]), nsig))
    return out


def _hot_atoms(cur: GraphState, goal_sig_counts: Counter) -> set[int]:
    sigs = _atom_1hop_sigs(cur.atoms, cur.bonds, cur.hydrogens)
    cur_counts = Counter(sigs)
    hot: set[int] = set()
    for i, s in enumerate(sigs):
        if cur_counts[s] > goal_sig_counts.get(s, 0):
            hot.add(i)
    if not hot:
        return set(range(cur.n))
    warm = set(hot)
    for i in hot:
        for j in np.flatnonzero(cur.bonds[i]).tolist():
            warm.add(int(j))
    return warm


def _propose_mitm_candidates(
    state: GraphState,
    goal_sig_counts: Counter,
    rng: np.random.Generator,
    max_within: int = 80,
    max_xf: int = 120,
) -> list[Action]:
    cands: list[Action] = []
    seen_acts: set[Action] = set()

    def _add(a: Action) -> None:
        if a not in seen_acts:
            seen_acts.add(a)
            cands.append(a)

    warm = _hot_atoms(state, goal_sig_counts)

    n_xf = len(state.xforms)
    if n_xf > 0:
        if n_xf <= max_xf:
            for xi in range(n_xf):
                _add(state.action_from_xform(xi))
        else:
            mot_idx: list[int] = []
            hot_idx: list[int] = []
            rest_idx: list[int] = []
            for xi in range(n_xf):
                row = state.xforms[xi]
                sub = int(row[0])
                if sub in (XF_ADD_MOTIF, XF_DEL_MOTIF):
                    mot_idx.append(xi)
                elif int(row[1]) in warm or int(row[2]) in warm:
                    hot_idx.append(xi)
                else:
                    rest_idx.append(xi)
            for xi in mot_idx:
                _add(state.action_from_xform(xi))
            rem = max(0, max_xf - len(cands))
            if hot_idx and rem > 0:
                take_h = min(len(hot_idx), int(rem * 0.85) + 4)
                picks = (
                    hot_idx
                    if len(hot_idx) <= take_h
                    else rng.choice(hot_idx, size=take_h, replace=False).tolist()
                )
                for xi in picks:
                    _add(state.action_from_xform(int(xi)))
            rem = max(0, max_xf - len(cands))
            if rest_idx and rem > 0:
                picks = (
                    rest_idx
                    if len(rest_idx) <= rem
                    else rng.choice(rest_idx, size=rem, replace=False).tolist()
                )
                for xi in picks:
                    _add(state.action_from_xform(int(xi)))

    eff_within = min(160, max(max_within, 2 * state.n))
    budget = eff_within if state.is_exact_formula else eff_within // 3
    if budget > 0:
        xs, ys, _ = pair_tables(state.n)
        tr_hot: list[tuple[int, int]] = []
        valid_e = np.flatnonzero(state.transfer_dec_valid)
        for ei in valid_e.tolist():
            u = int(state.edge_u[ei])
            v = int(state.edge_v[ei])
            if u not in warm and v not in warm:
                continue
            ps = np.flatnonzero(state.transfer_inc_mask[ei])
            for pi in ps.tolist():
                if int(xs[pi]) in warm or int(ys[pi]) in warm:
                    tr_hot.append((ei, pi))
        if tr_hot:
            take = min(len(tr_hot), max(16, budget // 2))
            idx = (
                range(len(tr_hot))
                if len(tr_hot) <= take
                else rng.choice(len(tr_hot), size=take, replace=False).tolist()
            )
            for k in idx:
                ei, pi = tr_hot[int(k)]
                _add(state.action_from_transfer(ei, pi))

        if len(state.hypers) > 0:
            for hi in range(min(len(state.hypers), 12)):
                _add(state.action_from_hyper(hi))

        if len(state.waveswaps) > 0:
            ws_hot: list[int] = []
            for wi in range(len(state.waveswaps)):
                row = state.waveswaps[wi]
                if int(row[1]) in warm or int(row[2]) in warm:
                    ws_hot.append(wi)
            take = min(len(ws_hot), max(8, budget // 5))
            if ws_hot:
                picks = (
                    ws_hot
                    if len(ws_hot) <= take
                    else rng.choice(ws_hot, size=take, replace=False).tolist()
                )
                for wi in picks:
                    _add(state.action_from_waveswap(int(wi)))

        if len(state.units) > 0:
            un_hot: list[int] = []
            for ui in range(len(state.units)):
                row = state.units[ui]
                if (
                    int(row[1]) in warm
                    or int(row[2]) in warm
                    or int(row[4]) in warm
                ):
                    un_hot.append(ui)
            take = min(len(un_hot), max(8, budget // 5))
            if un_hot:
                picks = (
                    un_hot
                    if len(un_hot) <= take
                    else rng.choice(un_hot, size=take, replace=False).tolist()
                )
                for ui in picks:
                    _add(state.action_from_unit(int(ui)))

        if len(state.switches) > 0:
            sw_hot: list[int] = []
            for si in range(len(state.switches)):
                e1 = int(state.switches[si, 0])
                e2 = int(state.switches[si, 1])
                if (
                    int(state.edge_u[e1]) in warm
                    or int(state.edge_v[e1]) in warm
                    or int(state.edge_u[e2]) in warm
                    or int(state.edge_v[e2]) in warm
                ):
                    sw_hot.append(si)
            take = min(len(sw_hot), max(8, budget // 5))
            if sw_hot:
                picks = (
                    sw_hot
                    if len(sw_hot) <= take
                    else rng.choice(sw_hot, size=take, replace=False).tolist()
                )
                for si in picks:
                    _add(state.action_from_switch(int(si)))

        for a in _sample_random_legal_actions(state, rng, n_samples=max(12, budget // 4)):
            _add(a)

    return cands


def _wl2_l1_score(
    wl2: np.ndarray,
    goal_wl2: np.ndarray,
    na: np.ndarray,
    nb: np.ndarray,
    goal_f: np.ndarray,
    goal_ihd: int,
) -> float:
    prox = wl2_jaccard(wl2, goal_wl2)
    hres = compute_hydrogens(na, nb)
    if hres is None:
        return -1e9
    fh, ihd = compute_formula_invariants(na, hres[0])
    l1 = int(np.abs(goal_f - fh).sum()) + abs(goal_ihd - ihd)
    return prox - 0.05 * float(l1)


def _find_matching_legal_action(
    cur_st: GraphState, branch: int, target_hashes: set[int]
) -> Action | None:
    if branch == BRANCH_XFORM:
        for xi in range(len(cur_st.xforms)):
            act = cur_st.action_from_xform(xi)
            hres = apply_action_hash(cur_st.atoms, cur_st.bonds, act)
            if hres is not None and hres[0] in target_hashes:
                return act
        return None
    if branch == BRANCH_HYPER:
        for hi in range(len(cur_st.hypers)):
            act = cur_st.action_from_hyper(hi)
            hres = apply_action_hash(cur_st.atoms, cur_st.bonds, act)
            if hres is not None and hres[0] in target_hashes:
                return act
        return None
    if branch == BRANCH_UNIT:
        for ui in range(len(cur_st.units)):
            act = cur_st.action_from_unit(ui)
            hres = apply_action_hash(cur_st.atoms, cur_st.bonds, act)
            if hres is not None and hres[0] in target_hashes:
                return act
        return None
    if branch == BRANCH_WAVESWAP:
        for wi in range(len(cur_st.waveswaps)):
            act = cur_st.action_from_waveswap(wi)
            hres = apply_action_hash(cur_st.atoms, cur_st.bonds, act)
            if hres is not None and hres[0] in target_hashes:
                return act
        return None
    if branch == BRANCH_TRANSFER:
        valid_e = np.flatnonzero(cur_st.transfer_dec_valid)
        for ei in valid_e.tolist():
            ps = np.flatnonzero(cur_st.transfer_inc_mask[ei])
            for pi in ps.tolist():
                act = cur_st.action_from_transfer(ei, pi)
                hres = apply_action_hash(cur_st.atoms, cur_st.bonds, act)
                if hres is not None and hres[0] in target_hashes:
                    return act
        return None
    if branch == BRANCH_SWITCH:
        for si in range(min(len(cur_st.switches), 400)):
            act = cur_st.action_from_switch(si)
            hres = apply_action_hash(cur_st.atoms, cur_st.bonds, act)
            if hres is not None and hres[0] in target_hashes:
                return act
        return None
    return None


def mitm_find_path(
    seed_atoms: np.ndarray,
    seed_bonds: np.ndarray,
    truth_state: GraphState,
    truth_tauts: set[int],
    rng: np.random.Generator,
    bwd_depth: int = 2,
    fwd_depth: int = 2,
    beam_w: int = 12,
) -> list[tuple[np.ndarray, np.ndarray, Action, int, float]] | None:
    tf = truth_state.f_heavy
    ti = truth_state.ihd_eff
    try:
        seed_st = analyze_state(
            seed_atoms, seed_bonds, target_f_heavy=tf, target_ihd=ti
        )
    except ValueError:
        return None
    if seed_st.wl3_ki in truth_tauts:
        return None

    try:
        truth_bwd0 = analyze_state(
            truth_state.atoms,
            truth_state.bonds,
            target_f_heavy=seed_st.f_heavy,
            target_ihd=seed_st.ihd_eff,
        )
    except ValueError:
        return None

    seed_sigs = Counter(_atom_1hop_sigs(seed_st.atoms, seed_st.bonds, seed_st.hydrogens))
    truth_sigs = Counter(
        _atom_1hop_sigs(truth_state.atoms, truth_state.bonds, truth_state.hydrogens)
    )

    bwd_nodes: dict[
        int, tuple[int, Action | None, int, np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    bwd_nodes[truth_state.wl3_ki] = (
        -1,
        None,
        0,
        truth_state.atoms,
        truth_state.bonds,
        truth_state.wl3_colors,
    )

    bwd_frontier: list[GraphState] = [truth_bwd0]
    bwd_seen: set[int] = set(truth_tauts) | {truth_state.wl3_ki}
    for d_b in range(1, bwd_depth + 1):
        scored_next: list[
            tuple[float, int, np.ndarray, np.ndarray, np.ndarray, Action, int]
        ] = []
        for cur in bwd_frontier:
            cands = _propose_mitm_candidates(
                cur, seed_sigs, rng, max_within=56, max_xf=80
            )
            for act in cands:
                hres = apply_action_hash(cur.atoms, cur.bonds, act)
                if hres is None:
                    continue
                gh, wl2, wl3, na, nb = hres
                if gh in bwd_seen:
                    continue
                if gh == seed_st.wl3_ki:
                    bwd_seen.add(gh)
                    bwd_nodes[gh] = (cur.wl3_ki, act, d_b, na, nb, wl3)
                    break
                sc = _wl2_l1_score(
                    wl2, seed_st.wl2_sorted, na, nb, seed_st.f_heavy, seed_st.ihd_eff
                )
                scored_next.append((sc, gh, na, nb, wl3, act, cur.wl3_ki))
            if seed_st.wl3_ki in bwd_nodes:
                break
        if seed_st.wl3_ki in bwd_nodes or not scored_next:
            break
        scored_next.sort(key=lambda x: x[0], reverse=True)
        next_frontier: list[GraphState] = []
        for _, gh, na, nb, wl3, act, par_h in scored_next:
            if gh in bwd_seen:
                continue
            bwd_seen.add(gh)
            bwd_nodes[gh] = (par_h, act, d_b, na, nb, wl3)
            if len(next_frontier) < beam_w and d_b < bwd_depth:
                try:
                    nst = analyze_state(
                        na,
                        nb,
                        target_f_heavy=seed_st.f_heavy,
                        target_ihd=seed_st.ihd_eff,
                    )
                    next_frontier.append(nst)
                except ValueError:
                    continue
        bwd_frontier = next_frontier

    fwd_parent: dict[int, tuple[int, Action]] = {}
    meet_h: int | None = None
    if seed_st.wl3_ki in bwd_nodes:
        meet_h = seed_st.wl3_ki
    else:
        fwd_frontier: list[GraphState] = [seed_st]
        fwd_seen: set[int] = {seed_st.wl3_ki}
        for d_f in range(1, fwd_depth + 1):
            scored_f: list[tuple[float, int, np.ndarray, np.ndarray, Action, int]] = []
            for cur in fwd_frontier:
                cands = _propose_mitm_candidates(
                    cur, truth_sigs, rng, max_within=56, max_xf=80
                )
                for act in cands:
                    hres = apply_action_hash(cur.atoms, cur.bonds, act)
                    if hres is None:
                        continue
                    gh, wl2, _, na, nb = hres
                    if gh in bwd_nodes or gh in truth_tauts:
                        fwd_parent[gh] = (cur.wl3_ki, act)
                        meet_h = gh
                        break
                    if gh in fwd_seen:
                        continue
                    sc = _wl2_l1_score(wl2, truth_state.wl2_sorted, na, nb, tf, ti)
                    scored_f.append((sc, gh, na, nb, act, cur.wl3_ki))
                if meet_h is not None:
                    break
            if meet_h is not None or not scored_f:
                break
            scored_f.sort(key=lambda x: x[0], reverse=True)
            next_f: list[GraphState] = []
            for _, gh, na, nb, act, par_h in scored_f:
                if gh in fwd_seen:
                    continue
                fwd_seen.add(gh)
                fwd_parent[gh] = (par_h, act)
                if len(next_f) < beam_w and d_f < fwd_depth:
                    try:
                        nst = analyze_state(na, nb, target_f_heavy=tf, target_ihd=ti)
                        next_f.append(nst)
                    except ValueError:
                        continue
            fwd_frontier = next_f

    if meet_h is None:
        return None

    fwd_acts: list[Action] = []
    cur_h = meet_h
    guard = 0
    while cur_h != seed_st.wl3_ki and cur_h in fwd_parent and guard < 10:
        par_h, act = fwd_parent[cur_h]
        fwd_acts.append(act)
        cur_h = par_h
        guard += 1
    if cur_h != seed_st.wl3_ki:
        return None
    fwd_acts.reverse()

    bwd_chain: list[tuple[int, int, Action, np.ndarray, np.ndarray, np.ndarray]] = []
    cur_h = meet_h
    guard = 0
    while cur_h in bwd_nodes and guard < 10:
        par_h, act_from_par, dist_t, ba, bb, bwl3 = bwd_nodes[cur_h]
        if act_from_par is None or dist_t == 0 or par_h < 0:
            break
        pa, pb = bwd_nodes[par_h][3], bwd_nodes[par_h][4]
        _, _, inv_act = apply_action_with_inverse(pa, pb, act_from_par)
        bwd_chain.append((par_h, dist_t, inv_act, ba, bb, bwl3))
        cur_h = par_h
        guard += 1

    total_len = len(fwd_acts) + len(bwd_chain)
    if total_len == 0:
        return None

    cur_st = seed_st
    out_steps: list[tuple[np.ndarray, np.ndarray, Action, int, float]] = []
    step_i = 0

    for act in fwd_acts:
        if not cur_st.is_legal(act):
            return None
        prox = wl2_jaccard(cur_st.wl2_sorted, truth_state.wl2_sorted)
        out_steps.append(
            (
                cur_st.atoms.copy(),
                cur_st.bonds.copy(),
                act,
                total_len - step_i,
                float(prox),
            )
        )
        try:
            cur_st = cur_st.apply(act)
        except ValueError:
            return None
        step_i += 1

    for par_h, dist_t, inv_act, ba, bb, bwl3 in bwd_chain:
        target_hs = truth_tauts | {par_h} if dist_t == 1 else {par_h}
        chosen: Action | None = None
        for strict in (True, False):
            pi = _find_graph_iso(
                ba,
                bb,
                bwl3,
                cur_st.atoms,
                cur_st.bonds,
                cur_st.wl3_colors,
                strict_bo=strict,
            )
            if pi is None:
                continue
            remapped = inv_act.permute(pi)
            if cur_st.is_legal(remapped):
                hres = apply_action_hash(cur_st.atoms, cur_st.bonds, remapped)
                if hres is not None and hres[0] in target_hs:
                    chosen = remapped
                    break
        if chosen is None:
            chosen = _find_matching_legal_action(cur_st, inv_act.branch, target_hs)
        if chosen is None or not cur_st.is_legal(chosen):
            return None
        prox = wl2_jaccard(cur_st.wl2_sorted, truth_state.wl2_sorted)
        out_steps.append(
            (
                cur_st.atoms.copy(),
                cur_st.bonds.copy(),
                chosen,
                total_len - step_i,
                float(prox),
            )
        )
        try:
            cur_st = cur_st.apply(chosen)
        except ValueError:
            return None
        step_i += 1

    if cur_st.wl3_ki not in truth_tauts:
        return None
    return out_steps


def _mitm_worker(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["POLARS_MAX_THREADS"] = "1"
    cache_dir, ref_dir, mask_keys_list, item_idxs, seed = args
    _load_lib()
    cache = CompactRLCache(Path(cache_dir))
    train_df = pl.read_parquet(Path(cache_dir) / "train_items.parquet")
    ref_idx = MaskedClass3RefIndex(Path(ref_dir), set(mask_keys_list))
    rng = np.random.default_rng(seed)

    seed_items: list[int] = []
    seed_is_xf: list[int] = []
    seed_graphs: list[tuple[np.ndarray, np.ndarray]] = []

    mitm_items: list[int] = []
    mitm_graphs: list[tuple[np.ndarray, np.ndarray]] = []
    mitm_acts: list[np.ndarray] = []
    mitm_rem: list[int] = []
    mitm_prox: list[float] = []
    solved_same = 0
    solved_xf = 0

    for item_idx in item_idxs:
        tid = int(train_df["truth_gid"][item_idx])
        mk = str(train_df["metric_key"][item_idx])[:14]
        ik = bytes(cache.ik14[tid]).decode("ascii", errors="ignore")[:14]
        excl = {mk, ik}
        pred_fp = cache.get_fp("train", item_idx)
        if pred_fp is None:
            continue
        ta, tb = cache.get_graph(tid)
        try:
            truth = analyze_state(ta, tb)
        except ValueError:
            continue
        tauts = cache.get_tautomer_hashes(tid)
        tauts.add(truth.wl3_ki)
        f10 = np.empty(10, dtype=np.int16)
        f10[0] = truth.total_h
        f10[1:] = truth.f_heavy
        pf_t = tuple(int(v) for v in f10.tolist())

        same_cands: list[tuple[float, np.ndarray, np.ndarray]] = []
        seen_h: set[int] = set(tauts)
        rivals = train_df["rival_gids"][item_idx]
        if rivals is not None:
            for rg in rivals[:4]:
                rgid = int(rg)
                if int(cache.wl3[rgid]) in seen_h:
                    continue
                ra, rb = cache.get_graph(rgid)
                hr = compute_hydrogens(ra, rb)
                if hr is None:
                    continue
                try:
                    rst = analyze_state(ra, rb)
                except ValueError:
                    continue
                if rst.wl3_ki in seen_h:
                    continue
                seen_h.add(rst.wl3_ki)
                same_cands.append(
                    (wl2_jaccard(rst.wl2_sorted, truth.wl2_sorted), ra, rb)
                )

        for smi in ref_idx.top_same(pred_fp, pf_t, 4, exclude_keys=excl):
            arr = graph_arrays_from_smiles(smi)
            if arr is None:
                continue
            ra, rb, _ = arr
            try:
                rst = analyze_state(ra, rb)
            except ValueError:
                continue
            if rst.wl3_ki in seen_h:
                continue
            seen_h.add(rst.wl3_ki)
            same_cands.append(
                (wl2_jaccard(rst.wl2_sorted, truth.wl2_sorted), ra, rb)
            )

        xf_cands: list[tuple[float, np.ndarray, np.ndarray]] = []
        for smi in ref_idx.top_analogs(
            pred_fp,
            f10,
            k=12,
            max_heavy_l1=13,
            motif_deltas=MOTIF_F_HEAVY,
            max_atomic_l1=3,
            exclude_keys=excl,
        ):
            arr = graph_arrays_from_smiles(smi)
            if arr is None:
                continue
            ra, rb, _ = arr
            try:
                rst = analyze_state(
                    ra, rb, target_f_heavy=truth.f_heavy, target_ihd=truth.ihd_eff
                )
            except ValueError:
                continue
            if rst.wl3_ki in seen_h or rst.is_exact_formula:
                continue
            seen_h.add(rst.wl3_ki)
            xf_cands.append((wl2_jaccard(rst.wl2_sorted, truth.wl2_sorted), ra, rb))

        for _, sa, sb in same_cands[:3]:
            seed_items.append(item_idx)
            seed_is_xf.append(0)
            seed_graphs.append((sa, sb))
        for _, xa, xb in xf_cands[:3]:
            seed_items.append(item_idx)
            seed_is_xf.append(1)
            seed_graphs.append((xa, xb))

        same_oracle = sorted(same_cands, key=lambda x: x[0], reverse=True)
        xf_oracle = sorted(xf_cands, key=lambda x: x[0], reverse=True)

        for pr_s, sa, sb in same_oracle[:2]:
            if pr_s < 0.20:
                continue
            path = mitm_find_path(
                sa, sb, truth, tauts, rng, bwd_depth=3, fwd_depth=2, beam_w=8
            )
            if path is not None:
                solved_same += 1
                for ga, gb, act, rem, pr in path:
                    mitm_items.append(item_idx)
                    mitm_graphs.append((ga, gb))
                    mitm_acts.append(pack_action(act))
                    mitm_rem.append(rem)
                    mitm_prox.append(pr)
                break

        xf_try: list[tuple[float, np.ndarray, np.ndarray]] = list(xf_oracle[:2])
        for cand_m in xf_oracle[2:]:
            if abs(len(cand_m[1]) - truth.n) >= 5 and cand_m[0] >= 0.25:
                xf_try.append(cand_m)
                break
        xf_got_one = False
        for pr_x, xa, xb in xf_try:
            if pr_x < 0.20:
                continue
            is_big_motif = abs(len(xa) - truth.n) >= 5
            if xf_got_one and not is_big_motif:
                continue
            path = mitm_find_path(
                xa,
                xb,
                truth,
                tauts,
                rng,
                bwd_depth=2 if is_big_motif else 3,
                fwd_depth=2,
                beam_w=8,
            )
            if path is not None:
                if not xf_got_one:
                    solved_xf += 1
                    xf_got_one = True
                for ga, gb, act, rem, pr in path:
                    mitm_items.append(item_idx)
                    mitm_graphs.append((ga, gb))
                    mitm_acts.append(pack_action(act))
                    mitm_rem.append(rem)
                    mitm_prox.append(pr)
                if is_big_motif:
                    break

    return (
        seed_items,
        seed_is_xf,
        seed_graphs,
        mitm_items,
        mitm_graphs,
        mitm_acts,
        mitm_rem,
        mitm_prox,
        solved_same,
        solved_xf,
    )


def _real_seeds_only_worker(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["POLARS_MAX_THREADS"] = "1"
    cache_dir, ref_dir, mask_keys_list, item_idxs = args
    _load_lib()
    cache = CompactRLCache(Path(cache_dir))
    train_df = pl.read_parquet(Path(cache_dir) / "train_items.parquet")
    ref_idx = MaskedClass3RefIndex(Path(ref_dir), set(mask_keys_list))

    seed_items: list[int] = []
    seed_is_xf: list[int] = []
    seed_graphs: list[tuple[np.ndarray, np.ndarray]] = []

    for item_idx in item_idxs:
        tid = int(train_df["truth_gid"][item_idx])
        mk = str(train_df["metric_key"][item_idx])[:14]
        ik = bytes(cache.ik14[tid]).decode("ascii", errors="ignore")[:14]
        excl = {mk, ik}
        pred_fp = cache.get_fp("train", item_idx)
        if pred_fp is None:
            continue
        ta, tb = cache.get_graph(tid)
        try:
            truth = analyze_state(ta, tb)
        except ValueError:
            continue
        tauts = cache.get_tautomer_hashes(tid)
        tauts.add(truth.wl3_ki)
        f10 = np.empty(10, dtype=np.int16)
        f10[0] = truth.total_h
        f10[1:] = truth.f_heavy
        pf_t = tuple(int(v) for v in f10.tolist())

        seen_h: set[int] = set(tauts)
        same_n = 0
        for smi in ref_idx.top_same(pred_fp, pf_t, 6, exclude_keys=excl):
            if same_n >= 3:
                break
            arr = graph_arrays_from_smiles(smi)
            if arr is None:
                continue
            ra, rb, _ = arr
            try:
                rst = analyze_state(ra, rb)
            except ValueError:
                continue
            if rst.wl3_ki in seen_h:
                continue
            seen_h.add(rst.wl3_ki)
            seed_items.append(item_idx)
            seed_is_xf.append(0)
            seed_graphs.append((ra, rb))
            same_n += 1

        if same_n < 3:
            rivals = train_df["rival_gids"][item_idx]
            if rivals is not None:
                for rg in rivals[:4]:
                    if same_n >= 3:
                        break
                    rgid = int(rg)
                    if int(cache.wl3[rgid]) in seen_h:
                        continue
                    ra, rb = cache.get_graph(rgid)
                    try:
                        rst = analyze_state(ra, rb)
                    except ValueError:
                        continue
                    if rst.wl3_ki in seen_h:
                        continue
                    seen_h.add(rst.wl3_ki)
                    seed_items.append(item_idx)
                    seed_is_xf.append(0)
                    seed_graphs.append((ra, rb))
                    same_n += 1

        xf_n = 0
        for smi in ref_idx.top_analogs(
            pred_fp,
            f10,
            k=8,
            max_heavy_l1=13,
            motif_deltas=MOTIF_F_HEAVY,
            max_atomic_l1=3,
            exclude_keys=excl,
        ):
            if xf_n >= 3:
                break
            arr = graph_arrays_from_smiles(smi)
            if arr is None:
                continue
            ra, rb, _ = arr
            try:
                rst = analyze_state(
                    ra, rb, target_f_heavy=truth.f_heavy, target_ihd=truth.ihd_eff
                )
            except ValueError:
                continue
            if rst.wl3_ki in seen_h or rst.is_exact_formula:
                continue
            seen_h.add(rst.wl3_ki)
            seed_items.append(item_idx)
            seed_is_xf.append(1)
            seed_graphs.append((ra, rb))
            xf_n += 1

    return seed_items, seed_is_xf, seed_graphs


def rebuild_real_seeds_inference_order(
    cache_dir: Path,
    ref_dir: Path = DEFAULT_REF_DIR,
    n_mols: int = 50000,
    workers: int = 6,
    seed: int = 2026,
    exclude_mitm: bool = True,
) -> dict:
    t0 = time.perf_counter()
    _load_lib()
    mask_keys = load_all_bench_mask_keys(
        cache_path=cache_dir / "bench_mask_keys.json"
    )
    train_df = pl.read_parquet(cache_dir / "train_items.parquet")
    fp_idx = np.load(cache_dir / "train_fp_idx.npy")
    valid = np.flatnonzero(fp_idx >= 0)
    excluded_mitm_items = 0
    if exclude_mitm and (cache_dir / "mitm_paths_v5.npz").exists():
        mz = np.load(cache_dir / "mitm_paths_v5.npz")
        mitm_items = set(mz["items"].astype(np.int64).tolist())
        truth_gids = train_df["truth_gid"].to_numpy()
        mitm_gids = {int(truth_gids[i]) for i in mitm_items if 0 <= i < len(truth_gids)}
        keep_mask = np.array(
            [
                (int(i) not in mitm_items) and (int(truth_gids[int(i)]) not in mitm_gids)
                for i in valid.tolist()
            ],
            dtype=bool,
        )
        excluded_mitm_items = int((~keep_mask).sum())
        valid = valid[keep_mask]
    atoms_v = train_df["atoms"].to_numpy()[valid]
    w = train_df["weight"].to_numpy()[valid].astype(np.float64)
    w = np.where(atoms_v >= 35, w * 2.5, np.where(atoms_v >= 30, w * 1.6, w))
    w /= w.sum()
    rng = np.random.default_rng(seed)
    n_pick = min(n_mols, len(valid))
    picked = rng.choice(valid, size=n_pick, replace=False, p=w).tolist()

    mask_list = sorted(mask_keys)
    chunk_sz = max(64, (n_pick + workers * 4 - 1) // (workers * 4))
    tasks = [
        (str(cache_dir), str(ref_dir), mask_list, picked[i : i + chunk_sz])
        for i in range(0, n_pick, chunk_sz)
    ]
    if workers <= 1:
        parts = [_real_seeds_only_worker(t) for t in tasks]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            parts = list(pool.map(_real_seeds_only_worker, tasks))

    seed_items: list[int] = []
    seed_is_xf: list[int] = []
    seed_graphs: list[tuple[np.ndarray, np.ndarray]] = []
    for si, sxf, sg in parts:
        seed_items.extend(si)
        seed_is_xf.extend(sxf)
        seed_graphs.extend(sg)

    sa, sao, sb, sbo = _pack_graph_list(seed_graphs)
    np.savez(
        cache_dir / "real_seeds_v5.npz",
        items=np.asarray(seed_items, dtype=np.int32),
        is_xform=np.asarray(seed_is_xf, dtype=np.uint8),
        atoms=sa,
        atom_off=sao,
        bonds=sb,
        bond_off=sbo,
    )
    return {
        "n_mols": n_pick,
        "excluded_mitm_items": excluded_mitm_items,
        "pool_available": len(valid),
        "n_real_seeds": len(seed_items),
        "n_real_seeds_xform": int(sum(seed_is_xf)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def harvest_real_seeds_and_mitm(
    cache_dir: Path,
    out_dir: Path,
    ref_dir: Path = DEFAULT_REF_DIR,
    n_mols: int = 12000,
    workers: int = 4,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    _load_lib()
    mask_keys = load_all_bench_mask_keys(
        cache_path=cache_dir / "bench_mask_keys.json"
    )
    train_df = pl.read_parquet(cache_dir / "train_items.parquet")
    fp_idx = np.load(cache_dir / "train_fp_idx.npy")
    valid = np.flatnonzero(fp_idx >= 0)
    atoms_v = train_df["atoms"].to_numpy()[valid]
    w = train_df["weight"].to_numpy()[valid].astype(np.float64)
    w = np.where(atoms_v >= 35, w * 3.0, np.where(atoms_v >= 30, w * 1.8, w))
    w /= w.sum()
    rng = np.random.default_rng(seed)
    n_pick = min(n_mols, len(valid))
    picked = rng.choice(valid, size=n_pick, replace=False, p=w).tolist()

    mask_list = sorted(mask_keys)
    chunk_sz = max(64, (n_pick + workers * 4 - 1) // (workers * 4))
    tasks = [
        (
            str(cache_dir),
            str(ref_dir),
            mask_list,
            picked[i : i + chunk_sz],
            seed + 1009 * (i // chunk_sz + 1),
        )
        for i in range(0, n_pick, chunk_sz)
    ]

    seed_items: list[int] = []
    seed_is_xf: list[int] = []
    seed_graphs: list[tuple[np.ndarray, np.ndarray]] = []
    mitm_items: list[int] = []
    mitm_graphs: list[tuple[np.ndarray, np.ndarray]] = []
    mitm_acts: list[np.ndarray] = []
    mitm_rem: list[int] = []
    mitm_prox: list[float] = []
    solved_same = 0
    solved_xf = 0

    if workers <= 1:
        parts = [_mitm_worker(t) for t in tasks]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            parts = list(pool.map(_mitm_worker, tasks))

    for si, sxf, sg, mi, mg, ma, mr, mp, ss, sx in parts:
        seed_items.extend(si)
        seed_is_xf.extend(sxf)
        seed_graphs.extend(sg)
        mitm_items.extend(mi)
        mitm_graphs.extend(mg)
        mitm_acts.extend(ma)
        mitm_rem.extend(mr)
        mitm_prox.extend(mp)
        solved_same += ss
        solved_xf += sx

    sa, sao, sb, sbo = _pack_graph_list(seed_graphs)
    np.savez(
        out_dir / "real_seeds_v5_mitm.npz",
        items=np.asarray(seed_items, dtype=np.int32),
        is_xform=np.asarray(seed_is_xf, dtype=np.uint8),
        atoms=sa,
        atom_off=sao,
        bonds=sb,
        bond_off=sbo,
    )
    ma_g, mao, mb_g, mbo = _pack_graph_list(mitm_graphs)
    np.savez(
        out_dir / "mitm_paths_v5.npz",
        items=np.asarray(mitm_items, dtype=np.int32),
        atoms=ma_g,
        atom_off=mao,
        bonds=mb_g,
        bond_off=mbo,
        actions=np.stack(mitm_acts, axis=0)
        if mitm_acts
        else np.zeros((0, 23), dtype=np.int16),
        rem_steps=np.asarray(mitm_rem, dtype=np.int16),
        prox=np.asarray(mitm_prox, dtype=np.float32),
    )
    summary = {
        "n_mols_queried": n_pick,
        "n_mask_keys": len(mask_list),
        "n_real_seeds": len(seed_items),
        "n_real_seeds_xform": int(sum(seed_is_xf)),
        "n_mitm_steps": len(mitm_items),
        "solved_same_mols": solved_same,
        "solved_xform_mols": solved_xf,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "mitm_manifest_v5.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
