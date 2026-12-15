import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import RDLogger
from torch.utils.data import DataLoader, Sampler

from enveda_casmi.ranking.cleavage import (
    Cleavage,
    Graph,
    smiles_graph,
)
from enveda_casmi.ranking.contrastive import (
    PointwiseCleavageModule,
    PointwiseCleavageScorer,
    SpectrumCache,
    binary_auroc,
)
from enveda_casmi.ranking.contrastive_data import (
    CACHE_ENTRIES,
    ContrastiveLists,
    ContrastiveStructures,
    collate_eval,
    collate_pointwise,
    contrastive_batch_size,
    validation_batches_contrastive,
)
from enveda_casmi.ranking.dataset import (
    TextColumn,
    bucket_width,
    splitmix_seed,
)
from enveda_casmi.ranking.model import list_losses, ranks
from enveda_casmi.rl.cpu_pool import (
    expand_mols_parallel,
    filter_hard_negatives_parallel,
    get_search_pool,
    iter_pack_and_collate_chunks,
    iter_pack_light_v7_chunks,
)
from enveda_casmi.rl.data import (
    CompactRLCache,
    collate_packed_steps_np,
    collate_spectra,
    np_batch_to_torch,
    pack_state_for_peaks,
)
from enveda_casmi.rl.env import (
    Action,
    GraphState,
    analyze_state,
    cleave_fast,
    motif_in_table_frac,
    permute_graph,
    sample_tier1a_example,
    sample_xform_example,
    wl2_jaccard,
)
from enveda_casmi.rl.exit_loop import RealSeedPool, _score_exit_pool_z
from enveda_casmi.rl.mitm import load_all_bench_mask_keys
from enveda_casmi.rl.model import (
    CleavageRLModel,
    amp_dtype,
    load_pointwise_v7,
    run_scorer_with_evidence,
)
from enveda_casmi.rl.search import (
    SearchEvalTask,
    _exact_prob,
    action_from_padded_indices,
    build_suite_tasks,
    expand_with_branch_quotas,
    is_exact_match,
    move_batch_to_device,
    select_stratified_beam,
    sorted_chunk_groups,
)

RDLogger.DisableLog("rdApp.*")


def _fast_cleavage_of_smiles(smiles: str) -> Cleavage | None:
    graph = smiles_graph(smiles)
    if graph is None:
        return None
    cl = cleave_fast(graph)
    return cl if len(cl.masses) > 0 else None


@dataclass(frozen=True)
class _LightArchiveGraph:
    atoms: np.ndarray
    bonds: np.ndarray
    hydrogens: np.ndarray
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_ord: np.ndarray
    wl2_sorted: np.ndarray

    @classmethod
    def from_state(cls, st: GraphState) -> "_LightArchiveGraph":
        return cls(
            atoms=st.atoms,
            bonds=st.bonds,
            hydrogens=st.hydrogens,
            edge_u=st.edge_u,
            edge_v=st.edge_v,
            edge_ord=st.edge_ord,
            wl2_sorted=st.wl2_sorted,
        )

    def to_cleavage_graph(self) -> Graph:
        triples = np.stack(
            [self.edge_u, self.edge_v, self.edge_ord.astype(np.int16)], axis=1
        )
        return Graph(self.atoms, triples, self.hydrogens)


def _sorted_light_chunks(
    items_graphs: list[tuple[int, _LightArchiveGraph]],
    base_chunk: int,
    min_chunks: int = 1,
) -> list[list[int]]:
    n_tot = len(items_graphs)
    if n_tot == 0:
        return []
    order = sorted(range(n_tot), key=lambda k: len(items_graphs[k][1].atoms))
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_cap = base_chunk
    for k in order:
        n_at = len(items_graphs[k][1].atoms)
        cap = (
            min(base_chunk, 384)
            if n_at <= 32
            else (
                min(base_chunk, 256)
                if n_at <= 48
                else (min(base_chunk, 128) if n_at <= 64 else min(base_chunk, 64))
            )
        )
        if cur and (len(cur) >= cur_cap or len(cur) >= cap):
            groups.append(cur)
            cur = []
            cur_cap = cap
        cur.append(k)
        cur_cap = min(cur_cap, cap)
    if cur:
        groups.append(cur)
    if min_chunks > 1 and len(groups) < min_chunks and n_tot >= min_chunks * 16:
        out: list[list[int]] = []
        target_sz = max(16, (n_tot + min_chunks - 1) // min_chunks)
        for g in groups:
            for c0 in range(0, len(g), target_sz):
                out.append(g[c0 : c0 + target_sz])
        return out
    return groups


@torch.no_grad()
def _score_light_graphs_v7(
    scorer: PointwiseCleavageScorer,
    spec_cache: SpectrumCache,
    peaks_list: list,
    items_graphs: list[tuple[int, _LightArchiveGraph]],
    device: torch.device,
    chunk_size: int = 384,
) -> np.ndarray:
    n_tot = len(items_graphs)
    if n_tot == 0:
        return np.zeros(0, dtype=np.float32)
    pool = get_search_pool()
    chunk_groups = _sorted_light_chunks(
        items_graphs, chunk_size, min_chunks=4 if pool is not None else 1
    )
    raw_items = [
        (mi, lg.atoms, lg.bonds, lg.hydrogens, lg.edge_u, lg.edge_v, lg.edge_ord)
        for mi, lg in items_graphs
    ]
    out = np.empty(n_tot, dtype=np.float32)
    for idxs, np_batch in iter_pack_light_v7_chunks(
        pool, chunk_groups, raw_items, peaks_list
    ):
        batch = move_batch_to_device(np_batch_to_torch(np_batch), device)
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
        out[np.asarray(idxs, dtype=np.int64)] = ev.score.float().cpu().numpy()
    return out


@torch.no_grad()
def mine_rl_hard_negatives(
    model: CleavageRLModel,
    cache: CompactRLCache,
    train_frame: pl.DataFrame,
    excluded_keys: set[str],
    device: torch.device,
    n_mols: int = 16000,
    beam_width: int = 6,
    branch_k: int = 10,
    steps: int = 4,
    mol_batch: int = 192,
    max_keep: int = 10,
    chunk_size: int = 512,
    min_sw: int = 2,
    min_hyp: int = 0,
    min_unit: int = 2,
    min_ws: int = 2,
    min_xf: int = 4,
    diverse_sim: float = 0.90,
    diverse_pen: float = 1.5,
    seed: int = 42,
) -> tuple[pl.DataFrame, dict]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    model.eval()
    pool = get_search_pool()

    bench_mask = load_all_bench_mask_keys(
        cache_path=cache.directory / "bench_mask_keys.json"
    )
    all_excl = excluded_keys | bench_mask

    truth_gids = train_frame["truth_gid"].to_numpy()
    metric_keys = train_frame["metric_key"].to_list()
    atoms_col = train_frame["atoms"].to_numpy()
    spec_starts = train_frame["spectra_start"].to_numpy()
    spec_counts = train_frame["spectra_count"].to_numpy()
    rivals_col = train_frame["rival_gids"].to_list()
    weights = train_frame["weight"].to_numpy().astype(np.float64)

    real_seeds: RealSeedPool | None = None
    same_by_item: dict[int, list[int]] = {}
    xf_by_item: dict[int, list[int]] = {}
    if (cache.directory / "real_seeds_v5.npz").exists():
        real_seeds = RealSeedPool(cache.directory)
        for slot in range(len(real_seeds.items)):
            it = int(real_seeds.items[slot])
            if int(real_seeds.is_xform[slot]) == 0:
                same_by_item.setdefault(it, []).append(slot)
            else:
                xf_by_item.setdefault(it, []).append(slot)

    n_avail = len(train_frame)
    valid_mask = np.array(
        [str(metric_keys[i])[:14] not in all_excl for i in range(n_avail)], dtype=bool
    )
    size_boost = np.where(
        atoms_col >= 38, 2.2, np.where(atoms_col >= 30, 1.6, np.where(atoms_col >= 24, 1.2, 1.0))
    )
    if real_seeds is not None:
        has_rs = np.zeros(n_avail, dtype=bool)
        has_rs[np.unique(real_seeds.items)] = True
        rs_idxs = np.flatnonzero(valid_mask & has_rs)
        rs_w = weights[rs_idxs] * size_boost[rs_idxs]
        rs_w = rs_w / rs_w.sum()
        n_pick = min(n_mols, len(rs_idxs))
        chosen = rng.choice(rs_idxs, size=n_pick, replace=False, p=rs_w).tolist()
    else:
        avail_idxs = np.flatnonzero(valid_mask)
        w = weights[avail_idxs] * size_boost[avail_idxs]
        w = w / w.sum()
        n_pick = min(n_mols, len(avail_idxs))
        chosen = rng.choice(avail_idxs, size=n_pick, replace=False, p=w).tolist()

    topk_sw = min_sw + 2 if min_sw > 0 else 0
    topk_hy = min_hyp + 1 if min_hyp > 0 else 0
    topk_u = min_unit + 2 if min_unit > 0 else 0
    topk_ws = min_ws + 2 if min_ws > 0 else 0
    topk_xf = min_xf + 2 if min_xf > 0 else 0
    has_motif = cache.motif_table is not None

    out_mks: list[str] = []
    out_smis: list[list[str]] = []
    out_truth_v7: list[float] = []
    out_top_v7: list[float] = []
    out_fooled: list[int] = []
    out_atoms: list[int] = []
    seen_mk: set[str] = set()
    total_fooled_mols = 0
    total_kept_smis = 0
    total_large_mols = 0

    for b0 in range(0, len(chosen), mol_batch):
        sub_idxs = chosen[b0 : b0 + mol_batch]
        sub_items: list[
            tuple[
                int,
                str,
                set[str],
                GraphState,
                list[GraphState],
                set[int],
                dict,
                np.ndarray | None,
                int,
            ]
        ] = []
        for idx in sub_idxs:
            mk = str(metric_keys[idx])[:14]
            if mk in seen_mk or mk in all_excl:
                continue
            tid = int(truth_gids[idx])
            truth_st = cache.get_state(tid)
            tauts = cache.get_tautomer_hashes(tid)
            truth_keys = {mk}
            t_mk = truth_st.metric_key()
            if t_mk:
                truth_keys.add(t_mk[:14])
            tfh = truth_st.f_heavy
            tihd = truth_st.ihd_eff

            seeds_i: list[GraphState] = []
            seen_sh: set[int] = set()

            def _try_add_seed(
                sa: np.ndarray,
                sb: np.ndarray,
                cur_tauts: set[int] = tauts,
                cur_tfh: np.ndarray = tfh,
                cur_tihd: int = tihd,
                cur_seen: set[int] = seen_sh,
                cur_seeds: list[GraphState] = seeds_i,
            ) -> bool:
                pa, pb, _ = permute_graph(sa, sb, rng)
                try:
                    cand = analyze_state(pa, pb, target_f_heavy=cur_tfh, target_ihd=cur_tihd)
                except ValueError:
                    return False
                if cand.is_exact_formula and cand.wl3_ki in cur_tauts:
                    return False
                if cand.wl3_ki in cur_seen:
                    return False
                cur_seen.add(cand.wl3_ki)
                cur_seeds.append(cand)
                return True

            if real_seeds is not None:
                sm_slots = same_by_item.get(idx)
                if sm_slots:
                    s_slot = sm_slots[int(rng.integers(len(sm_slots)))]
                    _, _, sa, sb = real_seeds.get_seed_graph(s_slot)
                    _try_add_seed(sa, sb)
                xf_slots = xf_by_item.get(idx)
                if xf_slots:
                    x_slot = xf_slots[int(rng.integers(len(xf_slots)))]
                    _, _, xa, xb = real_seeds.get_seed_graph(x_slot)
                    _try_add_seed(xa, xb)

            if not seeds_i:
                rivals = rivals_col[idx]
                if rivals is not None and len(rivals) > 0 and rng.random() < 0.70:
                    rgid = int(rivals[int(rng.integers(len(rivals)))])
                    ra, rb = cache.get_graph(rgid)
                    _try_add_seed(ra, rb)
            if not seeds_i:
                ex = sample_tier1a_example(
                    truth_st, rng, motif_table=cache.motif_table, tautomer_hashes=tauts
                )
                if ex is not None:
                    seeds_i.append(ex[0])
            if not seeds_i:
                continue

            sp = cache.get_spectra(
                int(spec_starts[idx]),
                int(spec_counts[idx]),
                training=False,
                rng=rng,
            )
            pred_fp = cache.get_fp("train", idx)
            seen_mk.add(mk)
            sub_items.append(
                (idx, mk, truth_keys, truth_st, seeds_i, tauts, sp, pred_fp, int(atoms_col[idx]))
            )

        if not sub_items:
            continue
        m_cnt = len(sub_items)
        spec_batch, peaks_list = collate_spectra([it[6] for it in sub_items])
        spec_dev = move_batch_to_device(spec_batch, device)
        with torch.amp.autocast(
            device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
        ):
            spec_cache = model.encode_spectra(spec_dev)

        def eval_chunk(
            items_states: list[tuple[int, GraphState]],
            want_topk: bool,
            cur_peaks: list = peaks_list,
            cur_spec: SpectrumCache = spec_cache,
            cur_sub: list = sub_items,
        ) -> tuple[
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
                return z, z, z, z, z, z, []
            n_tot = len(items_states)
            s_arr = np.empty(n_tot, dtype=np.float32)
            p_arr = np.empty(n_tot, dtype=np.float32)
            e_arr = np.empty(n_tot, dtype=np.float32)
            v_arr = np.empty(n_tot, dtype=np.float32)
            b_arr = np.empty(n_tot, dtype=np.float32)
            c_arr = np.empty(n_tot, dtype=np.float32)
            acts_out: list[list[tuple[float, Action]]] = [[] for _ in range(n_tot)]
            chunk_groups = sorted_chunk_groups(
                items_states, chunk_size, min_chunks=4 if pool is not None else 1
            )

            def _iter_b():
                if pool is not None and n_tot >= 64 and len(chunk_groups) >= 2:
                    yield from iter_pack_and_collate_chunks(
                        pool,
                        chunk_groups,
                        items_states,
                        cur_peaks,
                        lambda mi: cur_sub[mi][7],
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
                                pred_fp=cur_sub[mi][7],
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

            for idxs, chunk, np_batch, fb_c, fc_c, _ei_c in _iter_b():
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
                idx_arr = np.asarray(idxs, dtype=np.int64)
                s_arr[idx_arr] = pout.score.float().cpu().numpy()
                p_arr[idx_arr] = pout.prox.float().cpu().numpy()
                e_arr[idx_arr] = pout.exact_logit.float().cpu().numpy()
                v_arr[idx_arr] = pout.value.float().cpu().numpy()
                b_arr[idx_arr] = fb_c
                c_arr[idx_arr] = fc_c
                if tk is not None:
                    for orig_i, (_, st), cands in zip(idxs, chunk, tk, strict=True):
                        acts_out[orig_i] = [
                            (lp, action_from_padded_indices(st, pad_size, br, i1, i2))
                            for lp, br, i1, i2 in cands
                        ]
            return s_arr, p_arr, e_arr, v_arr, b_arr, c_arr, (acts_out if want_topk else [])

        truth_scores, _, _, _, _, _, _ = eval_chunk(
            [(i, sub_items[i][3]) for i in range(m_cnt)], want_topk=False
        )
        init_items: list[tuple[int, GraphState]] = []
        for i in range(m_cnt):
            for st in sub_items[i][4]:
                init_items.append((i, st))
        init_sc, init_pr, init_ex, init_vl, init_fb, init_fc, init_ac = eval_chunk(
            init_items, want_topk=True
        )

        beams: list[list[tuple[GraphState, frozenset[int], list[tuple[float, Action]]]]] = [
            [] for _ in range(m_cnt)
        ]
        visited: list[set[int]] = [set() for _ in range(m_cnt)]
        generated_archives: list[dict[int, tuple[np.ndarray, np.ndarray, float, float]]] = [
            {} for _ in range(m_cnt)
        ]
        per_init: list[list] = [[] for _ in range(m_cnt)]
        for k_i, (mi, st) in enumerate(init_items):
            visited[mi].add(st.wl3_ki)
            sc = float(init_sc[k_i])
            fb = float(init_fb[k_i]) if sub_items[mi][7] is not None else 0.0
            fc = float(init_fc[k_i]) if sub_items[mi][7] is not None else 0.0
            ex = float(init_ex[k_i])
            vl = float(init_vl[k_i])
            pr = float(init_pr[k_i])
            mf = (
                motif_in_table_frac(st.wl2_sorted, cache.motif_table)
                if has_motif
                else 0.0
            )
            per_init[mi].append(
                (st, frozenset({st.wl3_ki}), init_ac[k_i], sc, fb, fc, ex, vl, pr, mf, 0.0)
            )
        for i in range(m_cnt):
            scored = _score_exit_pool_z(per_init[i], has_motif=has_motif)
            top = select_stratified_beam(
                scored,
                beam_width,
                state_fn=lambda e: e[0],
                score_fn=lambda e: e[3],
                explore_score_fn=lambda e: e[4],
                sim_threshold=diverse_sim,
                sim_penalty=diverse_pen,
            )
            beams[i] = [(e[0], e[1], e[2]) for e in top]

        for step_idx in range(steps):
            need_next = step_idx + 1 < steps
            proposals: list[tuple[int, GraphState, float, frozenset[int]]] = []
            if pool is not None and m_cnt >= 4:
                mol_jobs = []
                for i in range(m_cnt):
                    b_entries = [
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
                        for e_idx, (st, t_vis, cands) in enumerate(beams[i])
                    ]
                    if b_entries:
                        mol_jobs.append((i, b_entries, visited[i]))
                for mol_i, new_vis, mol_out in expand_mols_parallel(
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
                    visited[mol_i].update(new_vis)
                    for _, nst, lp, _par_h, _act, nvis in mol_out:
                        proposals.append((mol_i, nst, lp, nvis))
            else:
                for i in range(m_cnt):
                    for st, t_vis, cands in beams[i]:
                        for nst, lp, _act in expand_with_branch_quotas(
                            st,
                            cands,
                            visited[i],
                            branch_k=branch_k,
                            min_sw=min_sw,
                            min_hyp=min_hyp,
                            min_unit=min_unit,
                            min_ws=min_ws,
                            min_xf=min_xf,
                            traj_visited=t_vis,
                            exact_formula_only=not need_next,
                            score_only=not need_next,
                        ):
                            proposals.append((i, nst, lp, t_vis | {nst.wl3_ki}))
            if not proposals:
                break
            p_sc, p_pr, p_ex, p_vl, p_fb, p_fc, p_ac = eval_chunk(
                [(mi, st) for mi, st, _, _ in proposals], want_topk=need_next
            )
            per_new: list[list] = [[] for _ in range(m_cnt)]
            for idx_p, (mi, st, lp, nvis) in enumerate(proposals):
                sc = float(p_sc[idx_p])
                fb = float(p_fb[idx_p]) if sub_items[mi][7] is not None else 0.0
                fc = float(p_fc[idx_p]) if sub_items[mi][7] is not None else 0.0
                ex = float(p_ex[idx_p])
                vl = float(p_vl[idx_p])
                pr = float(p_pr[idx_p])
                mf = (
                    motif_in_table_frac(st.wl2_sorted, cache.motif_table)
                    if has_motif
                    else 0.0
                )
                if st.is_exact_formula and st.wl3_ki not in sub_items[mi][5]:
                    s1 = sc + 0.15 * fb + 2.0 * mf + 0.35 * _exact_prob(ex) + 0.8 * pr
                    prev = generated_archives[mi].get(st.wl3_ki)
                    if prev is None or sc > prev[2]:
                        generated_archives[mi][st.wl3_ki] = (st.atoms, st.bonds, sc, s1)
                if need_next:
                    per_new[mi].append(
                        (st, nvis, p_ac[idx_p], sc, fb, fc, ex, vl, pr, mf, lp)
                    )
            if need_next:
                for i in range(m_cnt):
                    scored = _score_exit_pool_z(per_new[i], has_motif=has_motif)
                    top = select_stratified_beam(
                        scored,
                        beam_width,
                        state_fn=lambda e: e[0],
                        score_fn=lambda e: e[3],
                        explore_score_fn=lambda e: e[4],
                        sim_threshold=diverse_sim,
                        sim_penalty=diverse_pen,
                    )
                    beams[i] = [(e[0], e[1], e[2]) for e in top]

        filter_jobs = [
            (
                i,
                sub_items[i][2],
                float(truth_scores[i]),
                list(generated_archives[i].values()),
            )
            for i in range(m_cnt)
            if generated_archives[i]
        ]
        v7_keep = max(1, (max_keep * 6) // 10)
        for mi, kept, top_v7, n_fooled in filter_hard_negatives_parallel(
            pool, filter_jobs, all_excl, max_keep=max_keep, v7_keep=v7_keep
        ):
            out_mks.append(sub_items[mi][1])
            out_smis.append(kept)
            out_truth_v7.append(float(truth_scores[mi]))
            out_top_v7.append(top_v7)
            out_fooled.append(n_fooled)
            out_atoms.append(sub_items[mi][8])
            total_kept_smis += len(kept)
            if n_fooled > 0:
                total_fooled_mols += 1
            if sub_items[mi][8] >= 30:
                total_large_mols += 1

        if device.type == "cuda" and torch.cuda.memory_reserved() > 18 * 1024**3:
            torch.cuda.empty_cache()

        done = min(len(chosen), b0 + mol_batch)
        if done % (mol_batch * 4) == 0 or done == len(chosen):
            el = time.perf_counter() - t0
            rate = done / max(el, 1e-6)
            eta_m = (len(chosen) - done) / max(rate, 1e-6) / 60.0
            print(
                f"[mine {done}/{len(chosen)}] kept={len(out_mks)} large30={total_large_mols} "
                f"fooled={total_fooled_mols / max(1, len(out_mks)):.3f} "
                f"avg_negs={total_kept_smis / max(1, len(out_mks)):.1f} "
                f"mol/s={rate:.2f} eta={eta_m:.1f}m",
                flush=True,
            )

    df = pl.DataFrame(
        {
            "metric_key": out_mks,
            "neg_smiles": out_smis,
            "truth_v7": out_truth_v7,
            "top_neg_v7": out_top_v7,
            "n_fooled": out_fooled,
            "atoms": out_atoms,
        }
    )
    elapsed = time.perf_counter() - t0
    stats = {
        "n_requested": n_pick,
        "n_mined_mols": len(out_mks),
        "n_large30_mols": total_large_mols,
        "total_neg_smiles": total_kept_smis,
        "fooled_mol_frac": round(total_fooled_mols / max(1, len(out_mks)), 4),
        "mean_truth_v7": round(float(np.mean(out_truth_v7)) if out_truth_v7 else 0.0, 4),
        "mean_top_neg_v7": round(float(np.mean(out_top_v7)) if out_top_v7 else 0.0, 4),
        "elapsed_sec": round(elapsed, 2),
        "sec_per_mol": round(elapsed / max(1, n_pick), 4),
    }
    return df, stats


class RLHardNegContrastiveLists(ContrastiveLists):
    def __init__(
        self,
        directory: Path,
        split: str,
        structures: ContrastiveStructures,
        rl_negs: dict[str, list[str]] | None = None,
        rl_neg_slots: int = 4,
        derivative_decoys: bool = True,
        mode: str = "real",
        compact_structures: bool = True,
    ):
        super().__init__(
            directory,
            split,
            structures,
            derivative_decoys=derivative_decoys,
            mode=mode,
        )
        self.rl_negs = rl_negs or {}
        self.rl_neg_slots = rl_neg_slots
        if compact_structures:
            self._compact_structures(structures)

    def _compact_structures(self, structures: ContrastiveStructures) -> None:
        truth_arr = np.asarray(self.items["truth"], dtype=np.int32)
        parts = [truth_arr]
        for arr in (
            self.rival_values,
            self.topup_values,
            self.ppm_values,
            self.adj_values,
        ):
            if len(arr):
                parts.append(arr)
        used = np.unique(np.concatenate(parts))
        self.items["truth"] = np.searchsorted(used, truth_arr).astype(np.int32).tolist()
        if len(self.rival_values):
            self.rival_values = np.searchsorted(used, self.rival_values).astype(np.int32)
        if len(self.topup_values):
            self.topup_values = np.searchsorted(used, self.topup_values).astype(np.int32)
        if len(self.ppm_values):
            self.ppm_values = np.searchsorted(used, self.ppm_values).astype(np.int32)
        if len(self.adj_values):
            self.adj_values = np.searchsorted(used, self.adj_values).astype(np.int32)
        used_list = used.tolist()
        self.smiles = TextColumn(
            pl.Series([structures.smiles[i] for i in used_list], dtype=pl.String)
        )
        self.keys = TextColumn(
            pl.Series([structures.keys[i] for i in used_list], dtype=pl.String)
        )
        self.documented = structures.documented[used].copy()

    def cleavage(self, ident: int | str) -> Cleavage | None:
        if ident in self.cache:
            self.cache.move_to_end(ident)
            return self.cache[ident]
        smi = ident if isinstance(ident, str) else self.smiles[ident]
        found = _fast_cleavage_of_smiles(smi)
        self.cache[ident] = found
        if len(self.cache) > CACHE_ENTRIES:
            self.cache.popitem(last=False)
        return found

    def decoys(self, index: int, generator) -> list[int | str]:
        base = super().decoys(index, generator)
        if not self.training or not self.rl_negs or self.rl_neg_slots <= 0:
            return base
        mk = str(self.items["metric_key"][index])[:14]
        pool = self.rl_negs.get(mk)
        if not pool:
            return base
        width_cap = bucket_width(int(self.items["atoms"][index]))
        want = min(self.rl_neg_slots, max(1, len(base) // 3), len(pool))
        order = generator.permutation(len(pool)).tolist()
        existing_smi = {
            x if isinstance(x, str) else self.smiles[int(x)] for x in base
        }
        picked: list[str] = []
        for pos in order:
            s = pool[pos]
            if s in existing_smi:
                continue
            cl = self.cleavage(s)
            if cl is None or len(cl.graph.atoms) > width_cap:
                continue
            picked.append(s)
            existing_smi.add(s)
            if len(picked) >= want:
                break
        if not picked:
            return base
        n_base = len(base)
        tail_keep = min(2, n_base)
        head_keep = min(14, max(0, n_base - tail_keep - len(picked)))
        mid_budget = max(0, n_base - head_keep - tail_keep - len(picked))
        head = base[:head_keep]
        mid = base[head_keep : n_base - tail_keep][:mid_budget]
        tail = base[n_base - tail_keep :] if tail_keep else []
        return [*head, *mid, *picked, *tail]


class MixedRLContrastiveSampler(Sampler):
    def __init__(
        self,
        dataset: RLHardNegContrastiveLists,
        rl_share: float = 0.55,
        steps_per_epoch: int = 1000,
        seed: int = 42,
    ):
        self.widths = dataset.widths()
        weights = np.array(dataset.items["weight"], np.float64)
        atoms_arr = np.array(dataset.items["atoms"], np.int32)
        self.p_all = weights / weights.sum()
        mks = dataset.items["metric_key"]
        has_rl = np.array([str(m)[:14] in dataset.rl_negs for m in mks], dtype=bool)
        self.rl_indices = np.flatnonzero(has_rl)
        if len(self.rl_indices) > 0:
            sz_b = np.where(
                atoms_arr[self.rl_indices] >= 38,
                2.0,
                np.where(atoms_arr[self.rl_indices] >= 30, 1.5, 1.0),
            )
            rl_w = weights[self.rl_indices] * sz_b
            self.p_rl = rl_w / rl_w.sum()
        else:
            self.p_rl = np.zeros(0, np.float64)
        self.rl_share = rl_share if len(self.rl_indices) > 0 else 0.0
        self.steps_per_epoch = steps_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        pending: dict[int, list[tuple[int, int]]] = {}
        yielded = 0
        place = 0
        while yielded < self.steps_per_epoch:
            chunk = 4096
            use_rl = rng.random(chunk) < self.rl_share
            n_rl = int(use_rl.sum())
            n_all = chunk - n_rl
            drawn = np.empty(chunk, dtype=np.int64)
            if n_rl > 0:
                drawn[use_rl] = rng.choice(self.rl_indices, size=n_rl, p=self.p_rl)
            if n_all > 0:
                drawn[~use_rl] = rng.choice(len(self.p_all), size=n_all, p=self.p_all)
            for index in drawn.tolist():
                width = bucket_width(int(self.widths[index]))
                bucket = pending.setdefault(width, [])
                bucket.append((index, int(splitmix_seed(self.seed, self.epoch, place))))
                place += 1
                if len(bucket) == contrastive_batch_size(width):
                    yield bucket
                    pending[width] = []
                    yielded += 1
                    if yielded >= self.steps_per_epoch:
                        return


def _build_large_np_val_tasks(
    cache: CompactRLCache,
    val_frame: pl.DataFrame,
    exclude_item_idxs: set[int],
    max_items: int = 128,
) -> list[SearchEvalTask]:
    rng = np.random.default_rng(779)
    atoms_arr = val_frame["atoms"].to_numpy()
    truth_gids = val_frame["truth_gid"].to_numpy()
    metric_keys = val_frame["metric_key"].to_list()
    coconuts = val_frame["coconut"].to_numpy()
    spec_starts = val_frame["spectra_start"].to_numpy()
    spec_counts = val_frame["spectra_count"].to_numpy()
    rivals_col = val_frame["rival_gids"].to_list()
    cands = [
        i
        for i in range(len(val_frame))
        if i not in exclude_item_idxs and int(atoms_arr[i]) >= 30
    ]
    rng.shuffle(cands)
    tasks: list[SearchEvalTask] = []
    for item_idx in cands:
        tid = int(truth_gids[item_idx])
        truth_st = cache.get_state(tid)
        tauts = cache.get_tautomer_hashes(tid)
        start_a: np.ndarray | None = None
        start_b: np.ndarray | None = None
        if len(tasks) % 2 == 0:
            ex = sample_xform_example(
                truth_st,
                2,
                rng,
                motif_table=cache.motif_table,
                tautomer_hashes=tauts,
            )
            if ex is not None:
                start_a, start_b = ex[0].atoms, ex[0].bonds
        if start_a is None:
            rivals = rivals_col[item_idx]
            if rivals is not None and len(rivals) > 0:
                rgid = int(rivals[int(rng.integers(len(rivals)))])
                ra, rb = cache.get_graph(rgid)
                pa, pb, _ = permute_graph(ra, rb, rng)
                try:
                    st_r = analyze_state(pa, pb)
                    if st_r.wl3_ki not in tauts:
                        start_a, start_b = st_r.atoms, st_r.bonds
                except ValueError:
                    start_a = None
        if start_a is None:
            ex1 = sample_tier1a_example(
                truth_st, rng, motif_table=cache.motif_table, tautomer_hashes=tauts
            )
            if ex1 is not None:
                start_a, start_b = ex1[0].atoms, ex1[0].bonds
        if start_a is None or start_b is None:
            continue
        sp = cache.get_spectra(
            int(spec_starts[item_idx]),
            int(spec_counts[item_idx]),
            training=False,
            rng=rng,
        )
        pred_fp = cache.get_fp("val", item_idx)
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
        if len(tasks) >= max_items:
            break
    return tasks


@torch.no_grad()
def build_fixed_rl_val_archives(
    policy_model: CleavageRLModel,
    cache: CompactRLCache,
    val_frame: pl.DataFrame,
    device: torch.device,
    suites: tuple[str, ...] = ("tier1b", "tier3", "xform_d2", "large_np"),
    max_items: int = 128,
    beam_width: int = 8,
    branch_k: int = 12,
    steps: int = 4,
    min_sw: int = 2,
    min_hyp: int = 0,
    min_unit: int = 2,
    min_ws: int = 2,
    min_xf: int = 4,
    diverse_sim: float = 0.90,
    diverse_pen: float = 1.5,
) -> dict[
    str,
    list[tuple[SearchEvalTask, float, list[tuple[_LightArchiveGraph, float, float, bool]]]],
]:
    policy_model.eval()
    pool = get_search_pool()
    bench_mask = load_all_bench_mask_keys(
        cache_path=cache.directory / "bench_mask_keys.json"
    )
    excl_val = {
        i
        for i, mk in enumerate(val_frame["metric_key"].to_list())
        if str(mk)[:14] in bench_mask
    }
    topk_sw = min_sw + 2 if min_sw > 0 else 0
    topk_hy = min_hyp + 1 if min_hyp > 0 else 0
    topk_u = min_unit + 2 if min_unit > 0 else 0
    topk_ws = min_ws + 2 if min_ws > 0 else 0
    topk_xf = min_xf + 2 if min_xf > 0 else 0
    has_motif = cache.motif_table is not None

    out: dict[
        str,
        list[
            tuple[
                SearchEvalTask,
                float,
                list[tuple[_LightArchiveGraph, float, float, bool]],
            ]
        ],
    ] = {}
    for sname in suites:
        if sname == "large_np":
            tasks = _build_large_np_val_tasks(
                cache, val_frame, excl_val, max_items=max_items
            )
        else:
            tasks = build_suite_tasks(
                cache,
                val_frame,
                sname,
                mode="real",
                max_items=max_items,
                use_fp=True,
                exclude_item_idxs=excl_val,
            )
        suite_rows: list[
            tuple[
                SearchEvalTask,
                float,
                list[tuple[_LightArchiveGraph, float, float, bool]],
            ]
        ] = []
        for b0 in range(0, len(tasks), 64):
            sub = tasks[b0 : b0 + 64]
            m_cnt = len(sub)
            spec_batch, peaks_list = collate_spectra([t.spectra for t in sub])
            with torch.amp.autocast(
                device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
            ):
                spec_cache = policy_model.encode_spectra(
                    move_batch_to_device(spec_batch, device)
                )

            def eval_chunk(
                items_states: list[tuple[int, GraphState]],
                want_topk: bool,
                cur_peaks: list = peaks_list,
                cur_spec: SpectrumCache = spec_cache,
                cur_sub: list[SearchEvalTask] = sub,
            ):
                if not items_states:
                    z = np.zeros(0, np.float32)
                    return z, z, z, z, z, z, []
                n_tot = len(items_states)
                s_arr = np.empty(n_tot, dtype=np.float32)
                p_arr = np.empty(n_tot, dtype=np.float32)
                e_arr = np.empty(n_tot, dtype=np.float32)
                v_arr = np.empty(n_tot, dtype=np.float32)
                b_arr = np.empty(n_tot, dtype=np.float32)
                c_arr = np.empty(n_tot, dtype=np.float32)
                acts_out: list[list[tuple[float, Action]]] = [[] for _ in range(n_tot)]
                chunk_groups = sorted_chunk_groups(
                    items_states, 384, min_chunks=4 if pool is not None else 1
                )

                def _iter_b():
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
                            np_b = collate_packed_steps_np(
                                packed,
                                spec_idx=[mi for mi, _ in chunk],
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

                for idxs, chunk, np_batch, fb_c, fc_c, _ei_c in _iter_b():
                    batch = move_batch_to_device(np_batch_to_torch(np_batch), device)
                    pad_size = int(batch["atoms"].shape[1])
                    with torch.amp.autocast(
                        device.type,
                        dtype=amp_dtype(device),
                        enabled=device.type == "cuda",
                    ):
                        pout = policy_model.forward_trunk(
                            cur_spec, batch, score_only=not want_topk
                        )
                        tk = (
                            policy_model.topk_actions(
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
                    idx_arr = np.asarray(idxs, dtype=np.int64)
                    s_arr[idx_arr] = pout.score.float().cpu().numpy()
                    p_arr[idx_arr] = pout.prox.float().cpu().numpy()
                    e_arr[idx_arr] = pout.exact_logit.float().cpu().numpy()
                    v_arr[idx_arr] = pout.value.float().cpu().numpy()
                    b_arr[idx_arr] = fb_c
                    c_arr[idx_arr] = fc_c
                    if tk is not None:
                        for orig_i, (_, st), cands in zip(idxs, chunk, tk, strict=True):
                            acts_out[orig_i] = [
                                (lp, action_from_padded_indices(st, pad_size, br, i1, i2))
                                for lp, br, i1, i2 in cands
                            ]
                return s_arr, p_arr, e_arr, v_arr, b_arr, c_arr, (acts_out if want_topk else [])

            init_states = [
                analyze_state(
                    t.start_atoms,
                    t.start_bonds,
                    target_f_heavy=t.target_f_heavy,
                    target_ihd=t.target_ihd,
                )
                for t in sub
            ]
            _, _, _, _, ifb, _, iac = eval_chunk(
                [(i, init_states[i]) for i in range(m_cnt)], True
            )
            beams: list[list[tuple[GraphState, frozenset[int], list[tuple[float, Action]]]]] = []
            visited: list[set[int]] = []
            archives: list[dict[int, tuple[_LightArchiveGraph, float, float, bool]]] = []
            start_proxs: list[float] = []
            for i in range(m_cnt):
                st = init_states[i]
                task = sub[i]
                start_proxs.append(wl2_jaccard(st.wl2_sorted, task.truth_wl2))
                mf = (
                    motif_in_table_frac(st.wl2_sorted, cache.motif_table)
                    if has_motif
                    else 0.0
                )
                fb = float(ifb[i]) if task.pred_fp is not None else 0.0
                beams.append([(st, frozenset({st.wl3_ki}), iac[i])])
                visited.append({st.wl3_ki})
                arch_i: dict[int, tuple[_LightArchiveGraph, float, float, bool]] = {}
                if st.is_exact_formula:
                    arch_i[st.wl3_ki] = (
                        _LightArchiveGraph.from_state(st),
                        fb,
                        mf,
                        is_exact_match(st, task.truth_tauts, task.truth_metric_key),
                    )
                archives.append(arch_i)

            for step_idx in range(steps):
                need_next = step_idx + 1 < steps
                proposals: list[tuple[int, GraphState, float, frozenset[int]]] = []
                if pool is not None and m_cnt >= 4:
                    mol_jobs = []
                    for i in range(m_cnt):
                        b_entries = [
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
                            for e_idx, (st, t_vis, cands) in enumerate(beams[i])
                        ]
                        if b_entries:
                            mol_jobs.append((i, b_entries, visited[i]))
                    for mol_i, new_vis, mol_out in expand_mols_parallel(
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
                        visited[mol_i].update(new_vis)
                        for _, nst, lp, _par_h, _act, nvis in mol_out:
                            proposals.append((mol_i, nst, lp, nvis))
                else:
                    for i in range(m_cnt):
                        for st, t_vis, cands in beams[i]:
                            for nst, lp, _act in expand_with_branch_quotas(
                                st,
                                cands,
                                visited[i],
                                branch_k=branch_k,
                                min_sw=min_sw,
                                min_hyp=min_hyp,
                                min_unit=min_unit,
                                min_ws=min_ws,
                                min_xf=min_xf,
                                traj_visited=t_vis,
                                exact_formula_only=not need_next,
                                score_only=not need_next,
                            ):
                                proposals.append((i, nst, lp, t_vis | {nst.wl3_ki}))
                if not proposals:
                    break
                psc, ppr, pex, pvl, pfb, pfc, pac = eval_chunk(
                    [(mi, st) for mi, st, _, _ in proposals], need_next
                )
                per_new: list[list] = [[] for _ in range(m_cnt)]
                for idx_p, (mi, st, lp, nvis) in enumerate(proposals):
                    task = sub[mi]
                    mf = (
                        motif_in_table_frac(st.wl2_sorted, cache.motif_table)
                        if has_motif
                        else 0.0
                    )
                    fb = float(pfb[idx_p]) if task.pred_fp is not None else 0.0
                    fc = float(pfc[idx_p]) if task.pred_fp is not None else 0.0
                    if st.is_exact_formula and st.wl3_ki not in archives[mi]:
                        archives[mi][st.wl3_ki] = (
                            _LightArchiveGraph.from_state(st),
                            fb,
                            mf,
                            is_exact_match(st, task.truth_tauts, task.truth_metric_key),
                        )
                    if need_next:
                        per_new[mi].append(
                            (
                                st,
                                nvis,
                                pac[idx_p],
                                float(psc[idx_p]),
                                fb,
                                fc,
                                float(pex[idx_p]),
                                float(pvl[idx_p]),
                                float(ppr[idx_p]),
                                mf,
                                lp,
                            )
                        )
                if need_next:
                    for i in range(m_cnt):
                        scored = _score_exit_pool_z(per_new[i], has_motif=has_motif)
                        top = select_stratified_beam(
                            scored,
                            beam_width,
                            state_fn=lambda e: e[0],
                            score_fn=lambda e: e[3],
                            explore_score_fn=lambda e: e[4],
                            sim_threshold=diverse_sim,
                            sim_penalty=diverse_pen,
                        )
                        beams[i] = [(e[0], e[1], e[2]) for e in top]
            for i in range(m_cnt):
                suite_rows.append((sub[i], start_proxs[i], list(archives[i].values())))
        out[sname] = suite_rows
    return out


@torch.no_grad()
def eval_scorer_on_fixed_archives(
    scorer: PointwiseCleavageScorer,
    fixed_archives: dict[
        str,
        list[
            tuple[
                SearchEvalTask,
                float,
                list[tuple[_LightArchiveGraph, float, float, bool]],
            ]
        ],
    ],
    device: torch.device,
    w_fp: float = 0.15,
    w_motif: float = 2.0,
) -> dict:
    scorer.eval()
    summary: dict = {}
    for sname, rows in fixed_archives.items():
        n = len(rows)
        v7_h1 = v7_h25 = cmb_h1 = cmb_h25 = hany = 0
        s_proxs, v7_proxs, cmb_proxs = [], [], []
        for b0 in range(0, n, 64):
            sub = rows[b0 : b0 + 64]
            spec_batch, peaks_list = collate_spectra([r[0].spectra for r in sub])
            with torch.amp.autocast(
                device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
            ):
                spec_cache = scorer.encode_spectra(
                    move_batch_to_device(spec_batch, device)
                )
            flat_items = []
            offsets = [0]
            for i, (_, _, entries) in enumerate(sub):
                for lg, _, _, _ in entries:
                    flat_items.append((i, lg))
                offsets.append(len(flat_items))
            scores = _score_light_graphs_v7(
                scorer, spec_cache, peaks_list, flat_items, device, chunk_size=384
            )
            for i, (task, sp, entries) in enumerate(sub):
                sc_i = scores[offsets[i] : offsets[i + 1]]
                if not entries:
                    continue
                s_proxs.append(sp)
                flags = [e[3] for e in entries]
                if any(flags):
                    hany += 1
                v7_ord = np.argsort(-sc_i)
                v7_proxs.append(
                    wl2_jaccard(entries[int(v7_ord[0])][0].wl2_sorted, task.truth_wl2)
                )
                for pos, idx in enumerate(v7_ord.tolist()):
                    if flags[idx]:
                        if pos == 0:
                            v7_h1 += 1
                        if pos < 25:
                            v7_h25 += 1
                        break
                cmb_sc = np.array(
                    [
                        float(sc_i[j]) + w_fp * entries[j][1] + w_motif * entries[j][2]
                        for j in range(len(entries))
                    ],
                    dtype=np.float32,
                )
                cmb_ord = np.argsort(-cmb_sc)
                cmb_proxs.append(
                    wl2_jaccard(entries[int(cmb_ord[0])][0].wl2_sorted, task.truth_wl2)
                )
                for pos, idx in enumerate(cmb_ord.tolist()):
                    if flags[idx]:
                        if pos == 0:
                            cmb_h1 += 1
                        if pos < 25:
                            cmb_h25 += 1
                        break
        den = max(1, n)
        summary[sname] = {
            "n": n,
            "any_hit": round(hany / den, 4),
            "v7_hit1": round(v7_h1 / den, 4),
            "v7_hit25": round(v7_h25 / den, 4),
            "v7_dprox": round(
                float(np.mean(np.asarray(v7_proxs) - np.asarray(s_proxs)))
                if v7_proxs
                else 0.0,
                4,
            ),
            "combo_hit1": round(cmb_h1 / den, 4),
            "combo_hit25": round(cmb_h25 / den, 4),
            "combo_dprox": round(
                float(np.mean(np.asarray(cmb_proxs) - np.asarray(s_proxs)))
                if cmb_proxs
                else 0.0,
                4,
            ),
        }
    return summary


def _prebuild_val_batches(
    data_dir: Path,
    structures: ContrastiveStructures,
    workers: int,
) -> tuple[list[dict], list[dict]]:
    del workers
    real_ds = RLHardNegContrastiveLists(
        data_dir,
        "validation",
        structures,
        rl_negs=None,
        rl_neg_slots=0,
        derivative_decoys=False,
        mode="real",
        compact_structures=True,
    )
    swap_ds = RLHardNegContrastiveLists(
        data_dir,
        "validation",
        structures,
        rl_negs=None,
        rl_neg_slots=0,
        derivative_decoys=False,
        mode="swapped",
        compact_structures=True,
    )
    swap_ds.cache = real_ds.cache
    batches_idx = validation_batches_contrastive(real_ds)
    real_batches = [
        collate_eval([real_ds[req] for req in grp]) for grp in batches_idx
    ]
    swap_batches = [
        collate_eval([swap_ds[req] for req in grp]) for grp in batches_idx
    ]
    return real_batches, swap_batches


@torch.no_grad()
def eval_fold0_db_val(
    scorer: PointwiseCleavageScorer,
    real_batches: list[dict],
    swap_batches: list[dict],
    device: torch.device,
) -> dict:
    scorer.eval()
    loss_sum = 0.0
    top1_sum = 0.0
    mrr_sum = 0.0
    coco_top1 = 0.0
    coco_cnt = 0.0
    cnt = 0.0
    pos_zs: list[torch.Tensor] = []
    hard_zs: list[torch.Tensor] = []
    swap_zs: list[torch.Tensor] = []
    swap_top1_sum = 0.0
    for real_cpu, swap_cpu in zip(real_batches, swap_batches, strict=True):
        real = move_batch_to_device(real_cpu, device)
        swap = move_batch_to_device(swap_cpu, device)
        with torch.amp.autocast(
            device.type, dtype=amp_dtype(device), enabled=device.type == "cuda"
        ):
            _, atoms, edges, z_m = scorer.encode_graphs(
                real["atoms"], real["bonds"], real["hydrogens"], real["atom_mask"]
            )
            out_r = scorer.forward_with_graphs(real, atoms, edges, z_m)
            out_s = scorer.forward_with_graphs(swap, atoms, edges, z_m)
        scores = out_r["scores"].float()
        valid = real["candidate_valid"]
        label = real["label"]
        losses = list_losses(scores, valid, label, 0.0)
        rk = ranks(scores, label)
        top = (rk == 1).float()
        coco = real["coconut"].float()
        loss_sum += float(losses.sum().item())
        top1_sum += float(top.sum().item())
        mrr_sum += float((1.0 / rk.float()).sum().item())
        coco_top1 += float((top * coco).sum().item())
        coco_cnt += float(coco.sum().item())
        cnt += float(label.numel())
        z = scorer.calibrated(scores)
        pos_z = z.gather(1, label[:, None]).squeeze(1)
        decoy_mask = valid & ~torch.nn.functional.one_hot(label, scores.shape[1]).bool()
        hard_z = z.masked_fill(~decoy_mask, -1e9).amax(dim=1)
        pos_zs.append(pos_z.cpu())
        hard_zs.append(hard_z.cpu())

        s_scores = out_s["scores"].float()
        s_rk = ranks(s_scores, swap["label"])
        swap_top1_sum += float((s_rk == 1).float().sum().item())
        s_z = scorer.calibrated(s_scores)
        swap_zs.append(s_z.gather(1, swap["label"][:, None]).squeeze(1).cpu())

    if not pos_zs:
        raise RuntimeError("Empty validation set in eval_fold0_db_val")
    pos_all = torch.cat(pos_zs)
    hard_all = torch.cat(hard_zs)
    swap_all = torch.cat(swap_zs)
    iso_auc = float(binary_auroc(pos_all, hard_all))
    swap_auc = float(binary_auroc(pos_all, swap_all))
    return {
        "val_loss": round(loss_sum / max(1.0, cnt), 5),
        "val_top1": round(top1_sum / max(1.0, cnt), 5),
        "val_mrr25": round(mrr_sum / max(1.0, cnt), 5),
        "val_coco_top1": round(coco_top1 / max(1.0, coco_cnt), 5),
        "val_swap_top1": round(swap_top1_sum / max(1.0, cnt), 5),
        "val_cal_auroc_iso": round(iso_auc, 5),
        "val_cal_auroc_swap": round(swap_auc, 5),
        "val_cal_auroc": round(0.5 * (iso_auc + swap_auc), 5),
        "n": int(cnt),
    }


def _param_groups_matching_v7(
    model: PointwiseCleavageScorer, head_lr: float, graph_lr: float
) -> list[dict]:
    owned = {
        id(p) for sub in (model.graph, model.spectrum) for p in sub.parameters()
    }
    head_params = [
        p for p in model.parameters() if id(p) not in owned and p.requires_grad
    ]
    graph_params = [p for p in model.graph.parameters() if p.requires_grad]
    groups: list[dict] = []
    for params, lr in ((head_params, head_lr), (graph_params, graph_lr)):
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        if decay:
            groups.append(
                {"params": decay, "lr": lr, "initial_lr": lr, "weight_decay": 0.01}
            )
        if no_decay:
            groups.append(
                {"params": no_decay, "lr": lr, "initial_lr": lr, "weight_decay": 0.0}
            )
    return groups


def run_verifier_refresh(
    scorer_ckpt: Path,
    policy_ckpt: Path,
    data_dir: Path,
    cache_dir: Path,
    mined_path: Path,
    run_dir: Path,
    max_steps: int = 2500,
    val_every: int = 500,
    accumulate: int = 2,
    head_lr: float = 6e-5,
    graph_lr: float = 1.5e-5,
    rl_neg_slots: int = 4,
    rl_share: float = 0.55,
    workers: int = 6,
    seed: int = 42,
    load_policy_fn=None,
) -> dict:
    if load_policy_fn is None:
        raise ValueError("load_policy_fn is required")
    torch.set_float32_matmul_precision("high")
    mined_df = pl.read_parquet(mined_path)
    rl_negs = {
        str(mk)[:14]: list(smis)
        for mk, smis in zip(
            mined_df["metric_key"].to_list(),
            mined_df["neg_smiles"].to_list(),
            strict=True,
        )
        if smis
    }
    print(
        f"[refresh] loaded {len(rl_negs)} molecules with mined RL hard negatives",
        flush=True,
    )
    device = torch.device("cuda")
    torch.manual_seed(seed)
    np.random.seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    scorer, saved_ckpt = load_pointwise_v7(scorer_ckpt, device=device)
    settings = saved_ckpt["settings"]
    module = PointwiseCleavageModule(settings, pretrained=False).to(device)
    module.model.load_state_dict(scorer.state_dict(), strict=True)
    del scorer

    for p in module.model.spectrum.parameters():
        p.requires_grad_(False)
    module.model.spectrum.eval()

    cache = CompactRLCache(cache_dir)
    val_rl_frame = pl.read_parquet(cache_dir / "val_items.parquet")
    policy_model, _, _ = load_policy_fn(policy_ckpt, device)
    t_arch = time.perf_counter()
    fixed_archives = build_fixed_rl_val_archives(
        policy_model, cache, val_rl_frame, device
    )
    del policy_model
    torch.cuda.empty_cache()
    print(
        f"[refresh] built lightweight RL val archives ({list(fixed_archives.keys())}) "
        f"in {time.perf_counter() - t_arch:.1f}s",
        flush=True,
    )

    t_ds = time.perf_counter()
    structures = ContrastiveStructures(data_dir)
    real_val_batches, swap_val_batches = _prebuild_val_batches(
        data_dir, structures, workers
    )
    train_ds = RLHardNegContrastiveLists(
        data_dir,
        "train",
        structures,
        rl_negs=rl_negs,
        rl_neg_slots=rl_neg_slots,
        derivative_decoys=True,
        mode="real",
        compact_structures=False,
    )
    del structures
    gc.collect()
    print(
        f"[refresh] prebuilt {len(real_val_batches)} val batches & train_ds "
        f"({len(train_ds.documented)} structs) in {time.perf_counter() - t_ds:.1f}s",
        flush=True,
    )

    base_db = eval_fold0_db_val(
        module.model, real_val_batches, swap_val_batches, device
    )
    print("[refresh BASELINE db]", json.dumps(base_db), flush=True)
    base_rl = eval_scorer_on_fixed_archives(module.model, fixed_archives, device)
    print("[refresh BASELINE rl]", json.dumps(base_rl), flush=True)

    opt_groups = _param_groups_matching_v7(module.model, head_lr, graph_lr)
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95))
    warmup = max(20, min(150, max_steps // 10))

    def lr_mult(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, max_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lr_mult] * len(opt_groups))

    sampler = MixedRLContrastiveSampler(
        train_ds,
        rl_share=rl_share,
        steps_per_epoch=max_steps * accumulate + 16,
        seed=seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=workers,
        collate_fn=collate_pointwise,
        pin_memory=True,
        prefetch_factor=3 if workers > 0 else None,
        persistent_workers=workers > 0,
        multiprocessing_context="spawn" if workers > 0 else None,
    )
    train_it = iter(train_loader)

    def rl_gate_score(rl_m: dict) -> float:
        t1 = rl_m["tier1b"]
        t3 = rl_m["tier3"]
        xf = rl_m.get("xform_d2", t3)
        lnp = rl_m.get("large_np", t3)
        return (
            0.20 * t1["v7_hit1"]
            + 0.25 * t3["v7_hit1"]
            + 0.20 * xf["v7_hit1"]
            + 0.20 * lnp["v7_hit1"]
            + 0.05 * t3["combo_hit1"]
            + 0.05 * xf["combo_hit1"]
            + 0.05 * lnp["combo_hit1"]
        )

    best_score = rl_gate_score(base_rl)
    best_step = 0
    log_path = run_dir / "refresh_metrics.jsonl"
    with log_path.open("w") as f:
        f.write(
            json.dumps(
                {"step": 0, "db_val": base_db, "rl_val": base_rl, "gate": best_score}
            )
            + "\n"
        )

    t_start = time.perf_counter()
    losses_win: list[float] = []
    for step in range(1, max_steps + 1):
        module.train()
        module.model.spectrum.eval()
        module.model.graph_frozen = False
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accumulate):
            batch_cpu = next(train_it)
            batch = move_batch_to_device(batch_cpu, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = module.model(batch)
                l_iso = list_losses(
                    out["scores"],
                    batch["candidate_valid"],
                    batch["label"],
                    module.options.smoothing,
                ).mean()
                l_cal = module.cal_loss(out["scores"], out["swap_scores"], batch)
                l_bi = module.bi_loss(out["z_s"], out["z_m"], batch)
                l_fwd = out["forward"]["loss"]
                loss = (
                    l_iso
                    + module.options.cal_weight * l_cal
                    + module.options.bi_weight * l_bi
                    + module.options.forward_weight * l_fwd
                ) / float(accumulate)
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(
            [p for p in module.model.parameters() if p.grad is not None], 1.0
        )
        opt.step()
        sched.step()
        losses_win.append(step_loss)

        if step % 50 == 0 or step == 1:
            el = time.perf_counter() - t_start
            ms_step = el / step * 1000.0
            eta_m = (max_steps - step) * ms_step / 60000.0
            print(
                f"step={step}/{max_steps} loss={float(np.mean(losses_win)):.4f} "
                f"lr={sched.get_last_lr()[0]:.2e} ms={ms_step:.1f} eta={eta_m:.1f}m",
                flush=True,
            )
            losses_win.clear()

        if step % val_every == 0 or step == max_steps:
            db_m = eval_fold0_db_val(
                module.model, real_val_batches, swap_val_batches, device
            )
            rl_m = eval_scorer_on_fixed_archives(module.model, fixed_archives, device)
            g = rl_gate_score(rl_m)
            db_ok = (
                db_m["val_top1"] >= base_db["val_top1"] - 0.005
                and db_m["val_loss"] <= base_db["val_loss"] + 0.035
                and db_m["val_cal_auroc_swap"] >= base_db["val_cal_auroc_swap"] - 0.015
                and db_m["val_coco_top1"] >= base_db["val_coco_top1"] - 0.012
            )
            print(
                f"[VAL step={step}] db_top1={db_m['val_top1']:.4f} (base {base_db['val_top1']:.4f}) "
                f"coco={db_m['val_coco_top1']:.4f} loss={db_m['val_loss']:.4f} "
                f"iso_auc={db_m['val_cal_auroc_iso']:.4f} swap_auc={db_m['val_cal_auroc_swap']:.4f} | "
                f"t1b={rl_m['tier1b']['v7_hit1']:.3f} t3={rl_m['tier3']['v7_hit1']:.3f} "
                f"xf={rl_m['xform_d2']['v7_hit1']:.3f} lnp={rl_m['large_np']['v7_hit1']:.3f} "
                f"lnp_h25={rl_m['large_np']['v7_hit25']:.3f} gate={g:.4f} ok={db_ok}",
                flush=True,
            )
            rec = {
                "step": step,
                "db_val": db_m,
                "rl_val": rl_m,
                "gate": g,
                "db_ok": db_ok,
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if db_ok and g > best_score:
                best_score = g
                best_step = step
                torch.save(
                    {
                        "settings": settings,
                        "graph_config": saved_ckpt["graph_config"],
                        "state_dict": {
                            k: v.detach().cpu() for k, v in module.model.state_dict().items()
                        },
                        "refresh_meta": rec,
                    },
                    run_dir / "cleavage-contrastive.pt",
                )

    summary = {
        "base_db": base_db,
        "base_rl": base_rl,
        "best_step": best_step,
        "best_gate": round(best_score, 4),
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
