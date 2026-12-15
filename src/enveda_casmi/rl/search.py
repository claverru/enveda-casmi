import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from enveda_casmi.ranking.contrastive import PointwiseCleavageScorer, SpectrumCache
from enveda_casmi.rl.cpu_pool import (
    expand_mols_parallel,
    get_search_pool,
    iter_pack_and_collate_chunks,
)
from enveda_casmi.rl.data import (
    CompactRLCache,
    collate_packed_steps_np,
    collate_spectra,
    np_batch_to_torch,
    pack_state_for_peaks,
)
from enveda_casmi.rl.env import (
    BRANCH_HYPER,
    BRANCH_STOP,
    BRANCH_SWITCH,
    BRANCH_TRANSFER,
    BRANCH_UNIT,
    BRANCH_WAVESWAP,
    BRANCH_XFORM,
    STOP_ACTION,
    Action,
    GraphState,
    _is_unstable_local,
    _sample_random_legal_actions,
    analyze_state,
    apply_action_hash,
    canon_pair,
    cleave_fast,
    formula_and_ihd,
    motif_in_table_frac,
    pair_tables,
    wl2_jaccard,
)
from enveda_casmi.rl.model import CleavageRLModel, amp_dtype, run_scorer_with_evidence
from enveda_casmi.rl.motifs import MOTIF_F_HEAVY, MOTIF_IHD
from enveda_casmi.rl.rerank import (
    ArchiveCandidate,
    filter_plausible_top,
    rerank_candidates_stage2,
    score_top_crv2,
    spectra_dict_to_specflux_queries,
)


def _exact_prob(ex: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, ex))))


def _is_one_step_exact_reachable(st: GraphState) -> bool:
    if st.is_exact_formula:
        return True
    l1_h = int(np.abs(st.df_heavy).sum())
    di = abs(int(st.dihd))
    if l1_h == 0:
        return di <= 1
    if l1_h == 1:
        return di <= 1
    if l1_h == 2 and int(st.df_heavy.sum()) == 0 and di == 0:
        return True
    for m_i in range(len(MOTIF_F_HEAVY)):
        md = MOTIF_F_HEAVY[m_i]
        mihd = int(MOTIF_IHD[m_i])
        if np.array_equal(st.df_heavy, md) and st.dihd == mihd:
            return True
        if np.array_equal(st.df_heavy, -md) and st.dihd == -mihd:
            return True
    return False


def select_diverse_beam(
    candidates: list,
    beam_width: int,
    state_fn,
    score_fn,
    sim_threshold: float = 0.90,
    sim_penalty: float = 1.5,
    prior_wl2s: list[np.ndarray] | None = None,
) -> list:
    if len(candidates) <= beam_width:
        return sorted(candidates, key=score_fn, reverse=True)
    ordered = sorted(candidates, key=score_fn, reverse=True)
    if sim_penalty <= 0.0 or sim_threshold >= 1.0:
        return ordered[:beam_width]
    pool_n = min(len(ordered), max(beam_width * 4, 32))
    pool = ordered[:pool_n]
    eff = [float(score_fn(c)) for c in pool]
    wl2s = [state_fn(c).wl2_sorted for c in pool]
    n_med = float(np.median([state_fn(c).n for c in pool]))
    eff_sim = max(0.78, min(sim_threshold, 1.0 - 5.5 / max(14.0, n_med)))
    if prior_wl2s:
        for p_wl2 in prior_wl2s:
            for j in range(pool_n):
                if wl2_jaccard(p_wl2, wl2s[j]) >= eff_sim:
                    eff[j] -= sim_penalty
    used = [False] * pool_n
    selected: list = []
    for _ in range(min(beam_width, pool_n)):
        best_j = -1
        best_v = -1e30
        for j in range(pool_n):
            if not used[j] and eff[j] > best_v:
                best_v = eff[j]
                best_j = j
        if best_j < 0:
            break
        used[best_j] = True
        selected.append(pool[best_j])
        ref_wl2 = wl2s[best_j]
        for j in range(pool_n):
            if not used[j] and wl2_jaccard(ref_wl2, wl2s[j]) >= eff_sim:
                eff[j] -= sim_penalty
    return selected


def sorted_chunk_groups(
    items_states: list[tuple[int, GraphState]],
    base_chunk: int = 512,
    min_chunks: int = 1,
) -> list[list[int]]:
    n_tot = len(items_states)
    if n_tot == 0:
        return []
    soft_cap = (
        max(96, -(-n_tot // min_chunks))
        if (min_chunks > 1 and n_tot >= 128)
        else base_chunk
    )
    order = sorted(range(n_tot), key=lambda idx: items_states[idx][1].n)
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_cap = base_chunk
    for idx in order:
        n_a = items_states[idx][1].n
        if n_a <= 32:
            cap = min(base_chunk, 512)
        elif n_a <= 48:
            cap = min(base_chunk, 320)
        elif n_a <= 64:
            cap = min(base_chunk, 160)
        else:
            cap = min(base_chunk, 64)
        if min_chunks > 1 and n_tot < cap * 2:
            cap = min(cap, soft_cap)
        if cur and (len(cur) >= cur_cap or cap < cur_cap):
            groups.append(cur)
            cur = []
            cur_cap = cap
        elif not cur:
            cur_cap = cap
        cur.append(idx)
    if cur:
        groups.append(cur)
    return groups


def select_stratified_beam(
    candidates: list,
    beam_width: int,
    state_fn,
    score_fn,
    explore_score_fn=None,
    sim_threshold: float = 0.90,
    sim_penalty: float = 1.5,
    xform_share: float = 0.40,
    explore_share: float = 0.40,
    steps_left: int | None = None,
) -> list:
    if beam_width <= 0 or not candidates:
        return []
    if beam_width == 1:
        return select_diverse_beam(
            candidates, 1, state_fn, score_fn, sim_threshold, sim_penalty
        )

    def _pick_exact(pool: list, k: int) -> list:
        if len(pool) <= k or explore_score_fn is None or k < 3:
            return select_diverse_beam(
                pool, k, state_fn, score_fn, sim_threshold, sim_penalty
            )
        n_exp = max(1, round(k * explore_share))
        n_ex = max(1, k - n_exp)
        sel_ex = select_diverse_beam(
            pool, n_ex, state_fn, score_fn, sim_threshold, sim_penalty
        )
        picked_h = {state_fn(c).wl3_ki for c in sel_ex}
        rem = [c for c in pool if state_fn(c).wl3_ki not in picked_h]
        prior_w = [state_fn(c).wl2_sorted for c in sel_ex]
        sel_exp = select_diverse_beam(
            rem,
            k - len(sel_ex),
            state_fn,
            explore_score_fn,
            sim_threshold,
            sim_penalty,
            prior_wl2s=prior_w,
        )
        return sel_ex + sel_exp

    exact_c = [c for c in candidates if state_fn(c).is_exact_formula]
    xform_c = [c for c in candidates if not state_fn(c).is_exact_formula]
    if steps_left is not None and steps_left <= 1 and xform_c:
        reach_xf = [c for c in xform_c if _is_one_step_exact_reachable(state_fn(c))]
        xform_c = reach_xf
    eff_xf_share = xform_share
    if steps_left is not None:
        if steps_left >= 3:
            eff_xf_share = max(xform_share, 0.55)
        elif steps_left <= 1:
            eff_xf_share = min(xform_share, 0.30)
    xf_scorer = explore_score_fn if explore_score_fn is not None else score_fn
    if not xform_c:
        return _pick_exact(exact_c, beam_width)
    if not exact_c:
        return select_diverse_beam(
            xform_c, beam_width, state_fn, xf_scorer, sim_threshold, sim_penalty
        )
    want_xf = max(1, min(len(xform_c), round(beam_width * eff_xf_share)))
    want_ex = max(1, beam_width - want_xf)
    if len(exact_c) < want_ex:
        want_ex = len(exact_c)
        want_xf = min(len(xform_c), beam_width - want_ex)
    sel_ex = _pick_exact(exact_c, want_ex)
    sel_xf = select_diverse_beam(
        xform_c, want_xf, state_fn, xf_scorer, sim_threshold, sim_penalty
    )
    return sel_ex + sel_xf


def _scaled_quotas(
    is_exact_formula: bool,
    branch_k: int,
    min_sw: int,
    min_hyp: int,
    min_unit: int,
    min_ws: int,
    min_xf: int,
    min_tr: int = 2,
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
        (BRANCH_TRANSFER, min_tr),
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


def expand_with_branch_quotas(
    state: GraphState,
    cands: list[tuple[float, Action]],
    visited: set[int],
    branch_k: int,
    min_sw: int = 2,
    min_hyp: int = 0,
    min_unit: int = 2,
    min_ws: int = 2,
    min_xf: int = 4,
    traj_visited: frozenset[int] | None = None,
    exact_formula_only: bool = False,
    score_only: bool = False,
) -> list[tuple[GraphState, float, Action]]:
    out: list[tuple[GraphState, float, Action]] = []

    def _try_add(lp: float, act: Action) -> bool:
        if act.branch == BRANCH_STOP:
            return False
        if exact_formula_only and (not state.is_exact_formula) and act.branch != BRANCH_XFORM:
            return False
        hres = apply_action_hash(state.atoms, state.bonds, act)
        if hres is None:
            return False
        gh, wl2, wl3, na, nb = hres
        if gh in visited or (traj_visited is not None and gh in traj_visited):
            return False
        if exact_formula_only and (not state.is_exact_formula or act.branch == BRANCH_XFORM):
            fi = formula_and_ihd(na, nb)
            if (
                fi is None
                or fi[1] != state.target_ihd_eff
                or not np.array_equal(fi[0], state.target_f_heavy)
            ):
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
        out.append((nst, lp, act))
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


def action_from_padded_indices(
    state: GraphState,
    padded_size: int,
    br: int,
    i1: int,
    i2: int,
) -> Action:
    if br == BRANCH_STOP:
        return STOP_ACTION
    if br == BRANCH_TRANSFER:
        xs, ys, _ = pair_tables(padded_size)
        u = int(state.edge_u[i1])
        v = int(state.edge_v[i1])
        x = int(xs[i2])
        y = int(ys[i2])
        return Action(BRANCH_TRANSFER, 0, (canon_pair(u, v),), (canon_pair(x, y),))
    if br == BRANCH_SWITCH:
        return state.action_from_switch(i1)
    if br == BRANCH_HYPER:
        return state.action_from_hyper(i1)
    if br == BRANCH_UNIT:
        return state.action_from_unit(i1)
    if br == BRANCH_WAVESWAP:
        return state.action_from_waveswap(i1)
    if br == BRANCH_XFORM:
        return state.action_from_xform(i1)
    return STOP_ACTION


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = move_batch_to_device(v, device)
        else:
            out[k] = v
    return out


def is_exact_match(
    state: GraphState,
    truth_tauts: set[int],
    truth_metric_key: str,
) -> bool:
    if not state.is_exact_formula or state.wl3_ki not in truth_tauts:
        return False
    mk = state.metric_key()
    if mk is not None and mk == truth_metric_key:
        return True
    cmk = state.canonical_metric_key()
    return cmk is not None and cmk == truth_metric_key


@dataclass
class SearchEvalTask:
    item_idx: int
    truth_gid: int
    truth_metric_key: str
    truth_wl2: np.ndarray
    truth_tauts: set[int]
    coconut: bool
    start_atoms: np.ndarray
    start_bonds: np.ndarray
    spectra: dict[str, np.ndarray]
    pred_fp: np.ndarray | None = None
    target_f_heavy: np.ndarray | None = None
    target_ihd: int | None = None


def _propose_heuristic_neighbors(
    state: GraphState,
    rng: np.random.Generator,
    motif_table: np.ndarray | None,
    visited: set[int],
    n_keep: int,
    n_pool: int = 96,
) -> list[GraphState]:
    cands = _sample_random_legal_actions(state, rng, n_samples=n_pool)
    scored: list[tuple[float, np.ndarray, np.ndarray]] = []
    local_seen: set[int] = set()
    for act in cands:
        res = apply_action_hash(state.atoms, state.bonds, act)
        if res is None:
            continue
        gh, wl2, _, na, nb = res
        if gh in visited or gh in local_seen:
            continue
        local_seen.add(gh)
        frac = motif_in_table_frac(wl2, motif_table)
        pen = (
            -1.5
            if _is_unstable_local(na, nb, tuple(act.mutated_atoms()))
            else 0.0
        )
        scored.append((frac + pen + float(rng.uniform(0.0, 0.05)), na, nb))
    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[GraphState] = []
    for _, na, nb in scored[:n_keep]:
        try:
            nst = analyze_state(
                na,
                nb,
                target_f_heavy=state.target_f_heavy,
                target_ihd=state.target_ihd_eff,
            )
            visited.add(nst.wl3_ki)
            out.append(nst)
        except ValueError:
            continue
    return out


@torch.no_grad()
def _score_states_v7(
    scorer: PointwiseCleavageScorer,
    spec_cache: SpectrumCache,
    peaks_list: list,
    items_states: list[tuple[int, GraphState]],
    device: torch.device,
    chunk_size: int = 128,
) -> np.ndarray:
    if not items_states:
        return np.zeros(0, dtype=np.float32)
    scores_all: list[np.ndarray] = []
    for s0 in range(0, len(items_states), chunk_size):
        chunk = items_states[s0 : s0 + chunk_size]
        packed = [
            pack_state_for_peaks(
                st, peaks_list[mi], cleavage=cleave_fast(st.to_cleavage_graph())
            )
            for mi, st in chunk
        ]
        spec_ids = [mi for mi, _ in chunk]
        batch = move_batch_to_device(
            np_batch_to_torch(
                collate_packed_steps_np(
                    packed, spec_idx=spec_ids, include_targets=False, score_only=True
                )
            ),
            device,
        )
        with torch.amp.autocast(
            device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
        ):
            _, atom_emb, edge_emb, z_m = scorer.encode_graphs(
                batch["atoms"],
                batch["bonds"],
                batch["hydrogens"],
                batch["atom_mask"],
            )
            ev = run_scorer_with_evidence(
                scorer,
                spec_cache,
                batch["spec_idx"],
                batch,
                atom_emb,
                edge_emb,
                z_m,
            )
        scores_all.append(ev.score.float().cpu().numpy())
    return np.concatenate(scores_all, axis=0)


def _summarize_archive_results(
    tasks: list[SearchEvalTask],
    archives: list[dict[int, ArchiveCandidate]],
    start_proxs: list[float],
    eval_counts: list[int],
    elapsed: float,
    cr_model=None,
    cr_w: float = 0.5,
    sf_predictor=None,
    rerank_weights: dict[str, float] | None = None,
    rerank_floors: dict[str, float] | None = None,
    has_motif: bool = True,
    device: torch.device | None = None,
) -> dict:
    n = len(tasks)
    hit1 = 0
    hit5 = 0
    hit25 = 0
    any_hit = 0
    s1_hit1 = 0
    s1_hit5 = 0
    s1_hit25 = 0
    coco_n = 0
    coco_hit1 = 0
    coco_hit25 = 0
    coco_any = 0
    top1_proxs: list[float] = []
    best_proxs: list[float] = []
    t_rr0 = time.perf_counter()
    for task, arch, s_prox in zip(tasks, archives, start_proxs, strict=True):
        s1_ranked = sorted(arch.values(), key=lambda c: c.stage1, reverse=True)
        if rerank_weights is not None:
            s1_match = -1
            for r_i, c in enumerate(s1_ranked[:25]):
                if is_exact_match(c.state, task.truth_tauts, task.truth_metric_key):
                    s1_match = r_i
                    break
            if s1_match == 0:
                s1_hit1 += 1
            if 0 <= s1_match < 5:
                s1_hit5 += 1
            if 0 <= s1_match < 25:
                s1_hit25 += 1
        if rerank_weights is not None and device is not None and len(s1_ranked) > 1:
            plaus = filter_plausible_top(s1_ranked)
            sf_q = (
                spectra_dict_to_specflux_queries(task.spectra)
                if sf_predictor is not None
                else None
            )
            ranked, _ = rerank_candidates_stage2(
                plaus,
                task.spectra,
                device,
                weights=rerank_weights,
                sf_predictor=sf_predictor,
                sf_queries=sf_q,
                cr_model=cr_model,
                has_fp=(task.pred_fp is not None),
                has_motif=has_motif,
                scale_floors=rerank_floors,
                top_k=25,
            )
        elif cr_model is not None and device is not None and len(s1_ranked) > 1:
            top25 = s1_ranked[:25]
            cr_sc = score_top_crv2(cr_model, top25, task.spectra, device)
            if cr_sc is not None:
                s1_sc = np.array([c.stage1 for c in top25], dtype=np.float32)
                s1_z = (s1_sc - s1_sc.mean()) / (s1_sc.std() + 1e-6)
                cr_z = (cr_sc - cr_sc.mean()) / (cr_sc.std() + 1e-6)
                order = np.argsort(-(s1_z + cr_w * cr_z))
                ranked = [top25[j] for j in order.tolist()] + s1_ranked[25:]
            else:
                ranked = s1_ranked
        else:
            ranked = s1_ranked

        matched_rank = -1
        best_p = s_prox
        for r_i, c in enumerate(ranked):
            p = wl2_jaccard(c.state.wl2_sorted, task.truth_wl2)
            best_p = max(best_p, p)
            if matched_rank < 0 and is_exact_match(
                c.state, task.truth_tauts, task.truth_metric_key
            ):
                matched_rank = r_i
        top1_p = (
            wl2_jaccard(ranked[0].state.wl2_sorted, task.truth_wl2)
            if ranked
            else s_prox
        )
        top1_proxs.append(top1_p)
        best_proxs.append(best_p)
        if matched_rank >= 0:
            any_hit += 1
            if matched_rank == 0:
                hit1 += 1
            if matched_rank < 5:
                hit5 += 1
            if matched_rank < 25:
                hit25 += 1
        if task.coconut:
            coco_n += 1
            if matched_rank >= 0:
                coco_any += 1
                if matched_rank == 0:
                    coco_hit1 += 1
                if matched_rank < 25:
                    coco_hit25 += 1
    total_elapsed = elapsed + (time.perf_counter() - t_rr0)
    denom = max(1, n)
    cden = max(1, coco_n)
    out = {
        "n": n,
        "hit1": hit1 / denom,
        "hit5": hit5 / denom,
        "hit25": hit25 / denom,
        "any_hit": any_hit / denom,
        "coco_n": coco_n,
        "coco_hit1": coco_hit1 / cden,
        "coco_hit25": coco_hit25 / cden,
        "coco_any": coco_any / cden,
        "mean_start_prox": float(np.mean(start_proxs)) if start_proxs else 0.0,
        "mean_top1_prox": float(np.mean(top1_proxs)) if top1_proxs else 0.0,
        "mean_best_prox": float(np.mean(best_proxs)) if best_proxs else 0.0,
        "mean_delta_top1_prox": float(
            np.mean(np.asarray(top1_proxs) - np.asarray(start_proxs))
        )
        if start_proxs
        else 0.0,
        "mean_evals": float(np.mean(eval_counts)) if eval_counts else 0.0,
        "sec_per_mol": total_elapsed / denom,
    }
    if rerank_weights is not None:
        out["stage1_hit1"] = s1_hit1 / denom
        out["stage1_hit5"] = s1_hit5 / denom
        out["stage1_hit25"] = s1_hit25 / denom
    return out


@torch.no_grad()
def run_zero_rl_beam_search(
    scorer: PointwiseCleavageScorer,
    tasks: list[SearchEvalTask],
    motif_table: np.ndarray | None,
    device: torch.device,
    beam_width: int = 8,
    branch_k: int = 12,
    steps: int = 4,
    mol_batch: int = 32,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    scorer.eval()
    all_archives: list[dict[int, ArchiveCandidate]] = []
    start_proxs: list[float] = []
    eval_counts: list[int] = []

    for b0 in range(0, len(tasks), mol_batch):
        sub = tasks[b0 : b0 + mol_batch]
        m_cnt = len(sub)
        spec_batch, peaks_list = collate_spectra([t.spectra for t in sub])
        spec_batch_dev = move_batch_to_device(spec_batch, device)
        with torch.amp.autocast(
            device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
        ):
            spec_cache = scorer.encode_spectra(spec_batch_dev)

        init_states = [
            analyze_state(
                t.start_atoms,
                t.start_bonds,
                target_f_heavy=t.target_f_heavy,
                target_ihd=t.target_ihd,
            )
            for t in sub
        ]
        init_scores = _score_states_v7(
            scorer,
            spec_cache,
            peaks_list,
            [(i, init_states[i]) for i in range(m_cnt)],
            device,
        )
        beams: list[list[tuple[GraphState, float]]] = []
        visited: list[set[int]] = []
        archives: list[dict[int, ArchiveCandidate]] = []
        counts = [1] * m_cnt
        for i in range(m_cnt):
            st = init_states[i]
            sc = float(init_scores[i])
            start_proxs.append(wl2_jaccard(st.wl2_sorted, sub[i].truth_wl2))
            beams.append([(st, sc)])
            visited.append({st.wl3_ki})
            arch: dict[int, ArchiveCandidate] = {}
            if st.is_exact_formula:
                arch[st.wl3_ki] = ArchiveCandidate(
                    state=st,
                    stage1=sc,
                    v7=sc,
                    fp_bern=0.0,
                    exact=0.0,
                    prox=0.0,
                    motif=0.0,
                    step=0,
                )
            archives.append(arch)

        for step_idx in range(steps):
            proposals: list[tuple[int, GraphState]] = []
            for i in range(m_cnt):
                for st, _ in beams[i]:
                    nbrs = _propose_heuristic_neighbors(
                        st, rng, motif_table, visited[i], n_keep=branch_k
                    )
                    for nb_st in nbrs:
                        proposals.append((i, nb_st))
            if not proposals:
                break
            prop_scores = _score_states_v7(
                scorer, spec_cache, peaks_list, proposals, device
            )
            per_mol_new: list[list[tuple[GraphState, float]]] = [
                [] for _ in range(m_cnt)
            ]
            for (mi, st), sc in zip(proposals, prop_scores.tolist(), strict=True):
                counts[mi] += 1
                if st.is_exact_formula:
                    prev = archives[mi].get(st.wl3_ki)
                    if prev is None or sc > prev.stage1:
                        archives[mi][st.wl3_ki] = ArchiveCandidate(
                            state=st,
                            stage1=sc,
                            v7=sc,
                            fp_bern=0.0,
                            exact=0.0,
                            prox=0.0,
                            motif=0.0,
                            step=step_idx + 1,
                        )
                per_mol_new[mi].append((st, sc))
            for i in range(m_cnt):
                pool = beams[i] + per_mol_new[i]
                dedup: dict[int, tuple[GraphState, float]] = {}
                for st, sc in pool:
                    prev = dedup.get(st.wl3_ki)
                    if prev is None or sc > prev[1]:
                        dedup[st.wl3_ki] = (st, sc)
                beams[i] = sorted(dedup.values(), key=lambda x: x[1], reverse=True)[
                    :beam_width
                ]
        all_archives.extend(archives)
        eval_counts.extend(counts)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    elapsed = time.perf_counter() - t0
    return _summarize_archive_results(
        tasks, all_archives, start_proxs, eval_counts, elapsed
    )


@torch.no_grad()
def run_policy_beam_search(
    model: CleavageRLModel,
    tasks: list[SearchEvalTask],
    device: torch.device,
    beam_width: int = 8,
    branch_k: int = 12,
    steps: int = 4,
    mol_batch: int = 128,
    alpha_logp: float = 0.25,
    alpha_prox: float = 1.0,
    w_val: float = 2.0,
    w_exact: float = 0.0,
    chunk_size: int = 384,
    motif_table: np.ndarray | None = None,
    w_fp: float = 0.15,
    w_motif: float = 2.0,
    min_sw: int = 2,
    min_hyp: int = 0,
    min_unit: int = 2,
    min_ws: int = 2,
    min_xf: int = 4,
    diverse_sim: float = 0.90,
    diverse_pen: float = 1.5,
    cr_model=None,
    cr_w: float = 0.5,
    sf_predictor=None,
    rerank_weights: dict[str, float] | None = None,
    rerank_floors: dict[str, float] | None = None,
    return_archives: bool = False,
):
    t0 = time.perf_counter()
    model.eval()
    all_archives: list[dict[int, ArchiveCandidate]] = []
    start_proxs: list[float] = []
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
            cur_sub: list[SearchEvalTask] = sub,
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

        init_states = [
            analyze_state(
                t.start_atoms,
                t.start_bonds,
                target_f_heavy=t.target_f_heavy,
                target_ihd=t.target_ihd,
            )
            for t in sub
        ]
        (
            init_scores,
            init_proxs,
            init_ex,
            _init_vals,
            init_berns,
            init_cos,
            init_eint,
            init_acts,
        ) = eval_policy_chunk(
            [(i, init_states[i]) for i in range(m_cnt)], want_topk=True
        )
        beams: list[
            list[
                tuple[
                    GraphState,
                    float,
                    float,
                    frozenset[int],
                    list[tuple[float, Action]],
                ]
            ]
        ] = []
        closed: list[set[int]] = []
        archives: list[dict[int, ArchiveCandidate]] = []
        counts = [1] * m_cnt
        for i in range(m_cnt):
            st = init_states[i]
            mf = (
                motif_in_table_frac(st.wl2_sorted, motif_table)
                if motif_table is not None
                else 0.0
            )
            sc = float(init_scores[i])
            fb = float(init_berns[i]) if sub[i].pred_fp is not None else 0.0
            fb_eff = fb * (20.0 / max(20.0, float(st.n)))
            ex = float(init_ex[i])
            pr = float(init_proxs[i])
            eint = float(init_eint[i])
            arch_sc = (
                sc
                + w_fp * fb_eff
                + (w_motif * mf if motif_table is not None else 0.0)
                + w_exact * _exact_prob(ex)
            )
            start_proxs.append(wl2_jaccard(st.wl2_sorted, sub[i].truth_wl2))
            beams.append([(st, sc, eint, frozenset({st.wl3_ki}), init_acts[i])])
            closed.append({st.wl3_ki})
            arch: dict[int, ArchiveCandidate] = {}
            if st.is_exact_formula:
                arch[st.wl3_ki] = ArchiveCandidate(
                    state=st,
                    stage1=arch_sc,
                    v7=sc,
                    fp_bern=fb,
                    exact=ex,
                    prox=pr,
                    motif=mf,
                    step=0,
                    exp_int=eint,
                    parent_v7=sc,
                    parent_exp_int=eint,
                    fp_cos=float(init_cos[i]) if sub[i].pred_fp is not None else 0.0,
                )
            archives.append(arch)

        for step_idx in range(steps):
            need_next = step_idx + 1 < steps
            proposals: list[tuple[int, GraphState, float, float, float, frozenset[int]]] = []
            if pool is not None and m_cnt >= 8:
                mol_jobs = []
                meta_lu: list[list[tuple[float, float]]] = [[] for _ in range(m_cnt)]
                for i in range(m_cnt):
                    b_entries = []
                    for e_idx, (st, par_v7, par_eint, t_vis, cands) in enumerate(beams[i]):
                        pv = par_v7 if st.is_exact_formula else 0.0
                        pe = par_eint if st.is_exact_formula else 0.0
                        meta_lu[i].append((pv, pe))
                        b_entries.append(
                            (
                                st.atoms,
                                st.bonds,
                                st.target_f_heavy,
                                st.target_ihd_eff,
                                st.is_exact_formula,
                                st.wl3_ki,
                                t_vis,
                                cands,
                                e_idx,
                            )
                        )
                    if b_entries:
                        mol_jobs.append((i, b_entries, closed[i]))
                for mol_i, _new_vis, mol_out in expand_mols_parallel(
                    pool,
                    mol_jobs,
                    branch_k,
                    min_sw,
                    min_hyp,
                    min_unit,
                    min_ws,
                    min_xf,
                    exact_formula_only=not need_next,
                    score_only=not need_next,
                ):
                    for e_idx, nst, lp, _, _, n_vis in mol_out:
                        pv, pe = meta_lu[mol_i][e_idx]
                        proposals.append((mol_i, nst, lp, pv, pe, n_vis))
            else:
                for i in range(m_cnt):
                    step_vis = set(closed[i])
                    for st, par_v7, par_eint, t_vis, cands in beams[i]:
                        pv = par_v7 if st.is_exact_formula else 0.0
                        pe = par_eint if st.is_exact_formula else 0.0
                        for nst, lp, _ in expand_with_branch_quotas(
                            st,
                            cands,
                            step_vis,
                            branch_k,
                            min_sw=min_sw,
                            min_hyp=min_hyp,
                            min_unit=min_unit,
                            min_ws=min_ws,
                            min_xf=min_xf,
                            traj_visited=t_vis,
                            exact_formula_only=not need_next,
                            score_only=not need_next,
                        ):
                            proposals.append(
                                (i, nst, lp, pv, pe, t_vis | frozenset({nst.wl3_ki}))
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
                [(mi, st) for mi, st, _, _, _, _ in proposals], want_topk=need_next
            )
            per_mol_new: list[
                list[
                    tuple[
                        GraphState,
                        float,
                        float,
                        frozenset[int],
                        list[tuple[float, Action]],
                        float,
                        float,
                    ]
                ]
            ] = [[] for _ in range(m_cnt)]
            for idx_p, (mi, st, lp, pv, pe, n_vis) in enumerate(proposals):
                mf = (
                    motif_in_table_frac(st.wl2_sorted, motif_table)
                    if motif_table is not None
                    else 0.0
                )
                sc = float(prop_scores[idx_p])
                fb = float(prop_berns[idx_p]) if sub[mi].pred_fp is not None else 0.0
                fb_eff = fb * (20.0 / max(20.0, float(st.n)))
                ex = float(prop_ex[idx_p])
                vl = float(prop_vals[idx_p])
                pr = float(prop_proxs[idx_p])
                eint = float(prop_eint[idx_p])
                arch_sc = (
                    sc
                    + w_fp * fb_eff
                    + (w_motif * mf if motif_table is not None else 0.0)
                    + w_exact * _exact_prob(ex)
                )
                acts_p = prop_acts[idx_p] if need_next else []
                counts[mi] += 1
                if st.is_exact_formula:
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
                            step=step_idx + 1,
                            exp_int=eint,
                            parent_v7=pv,
                            parent_exp_int=pe,
                            fp_cos=float(prop_cos[idx_p]) if sub[mi].pred_fp is not None else 0.0,
                        )
                    exploit_sc = arch_sc + alpha_logp * lp
                    explore_sc = (
                        w_val * vl
                        + alpha_logp * lp
                        + alpha_prox * pr
                        + 0.35 * w_fp * fb_eff
                    )
                else:
                    explore_sc = (
                        w_val * vl
                        + 0.5 * w_fp * fb_eff
                        + (w_motif * mf if motif_table is not None else 0.0)
                        + alpha_logp * lp
                        + alpha_prox * pr
                        - 0.35 * float(st.formula_l1)
                    )
                    exploit_sc = explore_sc
                per_mol_new[mi].append(
                    (st, sc, eint, n_vis, acts_p, exploit_sc, explore_sc)
                )
            if need_next:
                for i in range(m_cnt):
                    dedup: dict[
                        int,
                        tuple[
                            GraphState,
                            float,
                            float,
                            frozenset[int],
                            list[tuple[float, Action]],
                            float,
                            float,
                        ],
                    ] = {}
                    for entry in per_mol_new[i]:
                        h = entry[0].wl3_ki
                        if h not in dedup or entry[5] > dedup[h][5]:
                            dedup[h] = entry
                    top = select_stratified_beam(
                        list(dedup.values()),
                        beam_width,
                        state_fn=lambda e: e[0],
                        score_fn=lambda e: e[5],
                        explore_score_fn=lambda e: e[6],
                        sim_threshold=diverse_sim,
                        sim_penalty=diverse_pen,
                        steps_left=steps - step_idx - 1,
                    )
                    beams[i] = [(e[0], e[1], e[2], e[3], e[4]) for e in top]
                    for e in top:
                        closed[i].add(e[0].wl3_ki)
        all_archives.extend(archives)
        eval_counts.extend(counts)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    elapsed = time.perf_counter() - t0
    summary = _summarize_archive_results(
        tasks,
        all_archives,
        start_proxs,
        eval_counts,
        elapsed,
        cr_model=cr_model,
        cr_w=cr_w,
        sf_predictor=sf_predictor,
        rerank_weights=rerank_weights,
        rerank_floors=rerank_floors,
        has_motif=(motif_table is not None and w_motif > 0.0),
        device=device,
    )
    if return_archives:
        return summary, all_archives
    return summary


def build_suite_tasks(
    cache: CompactRLCache,
    val_frame,
    suite_name: str,
    mode: str = "real",
    max_items: int | None = None,
    use_fp: bool = True,
    start_idx: int = 0,
    exclude_item_idxs: set[int] | None = None,
) -> list[SearchEvalTask]:
    suite = cache.load_suite(suite_name)
    if start_idx > 0:
        suite = suite[start_idx:]
    if exclude_item_idxs:
        suite = [row for row in suite if row[0] not in exclude_item_idxs]
    if max_items is not None:
        suite = suite[:max_items]
    rng = np.random.default_rng(777)
    n_val = len(val_frame)
    truth_gids = val_frame["truth_gid"].to_numpy()
    metric_keys = val_frame["metric_key"].to_list()
    coconuts = val_frame["coconut"].to_numpy()
    spec_starts = val_frame["spectra_start"].to_numpy()
    spec_counts = val_frame["spectra_count"].to_numpy()

    tasks: list[SearchEvalTask] = []
    for item_idx, start_a, start_b in suite:
        tid = int(truth_gids[item_idx])
        truth_st = cache.get_state(tid)
        tauts = cache.get_tautomer_hashes(tid)
        src = item_idx
        if mode == "swapped":
            for step in range(1, n_val):
                cand = (item_idx + step) % n_val
                if int(truth_gids[cand]) != tid:
                    src = cand
                    break
        sp = cache.get_spectra(
            int(spec_starts[src]),
            int(spec_counts[src]),
            training=False,
            rng=rng,
            blind=(mode == "blind"),
        )
        pred_fp = cache.get_fp("val", src) if (use_fp and mode != "blind") else None
        tasks.append(
            SearchEvalTask(
                item_idx=item_idx,
                truth_gid=tid,
                truth_metric_key=str(metric_keys[item_idx]),
                truth_wl2=truth_st.wl2_sorted,
                truth_tauts=tauts,
                coconut=bool(coconuts[item_idx]),
                start_atoms=start_a,
                start_bonds=start_b,
                spectra=sp,
                pred_fp=pred_fp,
                target_f_heavy=truth_st.f_heavy,
                target_ihd=truth_st.ihd_eff,
            )
        )
    return tasks


def prune_trajectory_shortcuts(
    states: list[GraphState], actions: list[Action]
) -> tuple[list[GraphState], list[Action]]:
    if not actions:
        return states, actions
    out_s = [states[0]]
    out_a: list[Action] = []
    seen_pos: dict[int, int] = {states[0].wl3_ki: 0}
    for step_i, act in enumerate(actions):
        nxt = states[step_i + 1]
        if nxt.wl3_ki in seen_pos:
            cut = seen_pos[nxt.wl3_ki]
            out_s = out_s[: cut + 1]
            out_a = out_a[:cut]
            seen_pos = {s.wl3_ki: j for j, s in enumerate(out_s)}
            continue
        out_a.append(act)
        out_s.append(nxt)
        seen_pos[nxt.wl3_ki] = len(out_s) - 1
    return out_s, out_a

