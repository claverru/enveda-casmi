import gc
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch

from enveda_casmi.ranking.contrastive import SpectrumCache
from enveda_casmi.rl.cpu_pool import (
    bridge_hindsight_parallel,
    expand_mols_parallel,
    get_search_pool,
    iter_exit_update_batches,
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
    Action,
    GraphState,
    analyze_state,
    apply_action_hash,
    cleave_fast,
    motif_in_table_frac,
    pack_action,
    permute_graph,
    wl2_jaccard,
)
from enveda_casmi.rl.fp import perturb_fp_probs
from enveda_casmi.rl.mitm import load_all_bench_mask_keys
from enveda_casmi.rl.model import CleavageRLModel
from enveda_casmi.rl.rerank import _damped_z
from enveda_casmi.rl.search import (
    SearchEvalTask,
    action_from_padded_indices,
    build_suite_tasks,
    expand_with_branch_quotas,
    is_exact_match,
    move_batch_to_device,
    prune_trajectory_shortcuts,
    run_policy_beam_search,
    select_stratified_beam,
    sorted_chunk_groups,
)


@dataclass
class ExItConfig:
    mols_per_round: int = 5000
    beam_width: int = 8
    branch_k: int = 12
    steps: int = 6
    mol_batch: int = 256
    chunk_size: int = 512
    alpha_logp: float = 0.25
    alpha_prox: float = 1.0
    w_val: float = 2.0
    w_exact: float = 0.0
    w_fp: float = 0.15
    w_motif: float = 2.0
    min_sw: int = 2
    min_hyp: int = 0
    min_unit: int = 2
    min_ws: int = 2
    min_xf: int = 4
    diverse_sim: float = 0.90
    diverse_pen: float = 1.5
    max_archive_negs: int = 15
    max_archive_groups: int = 3000
    max_neg_val_per_mol: int = 3
    use_fp: bool = True
    fp_dropout: float = 0.20
    distill_bs: int = 48
    pos_share: float = 0.50
    listwise_groups_per_step: int = 4
    listwise_every: int = 1
    listwise_weight: float = 0.50
    listwise_bce_weight: float = 0.20
    truth_absent_prob: float = 0.05
    sft_anchor_every: int = 1
    sft_anchor_weight: float = 0.35
    update_steps_per_round: int = 350
    grad_clip: float = 1.0


def _score_exit_pool_z(
    entries: list[
        tuple[
            GraphState,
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
        frozenset[int],
        list[tuple[float, Action]],
        float,
        float,
    ]
]:
    k = len(entries)
    if k == 0:
        return []
    out: list[
        tuple[
            GraphState,
            frozenset[int],
            list[tuple[float, Action]],
            float,
            float,
        ]
        | None
    ] = [None] * k

    ex_idxs = [j for j, e in enumerate(entries) if e[0].is_exact_formula]
    xf_idxs = [j for j, e in enumerate(entries) if not e[0].is_exact_formula]

    if ex_idxs:
        sub = [entries[j] for j in ex_idxs]
        m = len(sub)
        n_med = float(np.median([e[0].n for e in sub]))
        fb_floor = max(6.0, 0.35 * n_med)
        fcos_arr = np.array([e[5] for e in sub], dtype=np.float32)
        max_fcos = float(np.max(fcos_arr))
        fp_trust = float(np.clip((max_fcos - 0.45) / 0.35, 0.35, 1.0)) if max_fcos > 0.0 else 1.0
        ms_boost = 1.0 + 0.45 * (1.0 - fp_trust)
        z_v7 = _damped_z(np.array([e[3] for e in sub], dtype=np.float32), 0.5)
        z_fb = _damped_z(np.array([e[4] for e in sub], dtype=np.float32), fb_floor)
        z_fcos = (
            _damped_z(fcos_arr, 0.04)
            if max_fcos > 0.0
            else np.zeros(m, dtype=np.float32)
        )
        z_ex = _damped_z(np.array([e[6] for e in sub], dtype=np.float32), 0.5)
        z_vl = _damped_z(np.array([e[7] for e in sub], dtype=np.float32), 0.10)
        z_pr = _damped_z(np.array([e[8] for e in sub], dtype=np.float32), 0.05)
        z_mf = (
            _damped_z(np.array([e[9] for e in sub], dtype=np.float32), 0.05)
            if has_motif
            else np.zeros(m, dtype=np.float32)
        )
        z_lp = _damped_z(np.array([e[10] for e in sub], dtype=np.float32), 1.0)
        for loc, j in enumerate(ex_idxs):
            st, vis, acts = entries[j][:3]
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
            out[j] = (st, vis, acts, exploit_sc, explore_sc)

    if xf_idxs:
        sub = [entries[j] for j in xf_idxs]
        m = len(sub)
        n_med = float(np.median([e[0].n for e in sub]))
        fb_floor = max(6.0, 0.35 * n_med)
        fcos_arr = np.array([e[5] for e in sub], dtype=np.float32)
        max_fcos = float(np.max(fcos_arr))
        fp_trust = float(np.clip((max_fcos - 0.45) / 0.35, 0.40, 1.0)) if max_fcos > 0.0 else 1.0
        z_fb = _damped_z(np.array([e[4] for e in sub], dtype=np.float32), fb_floor)
        z_fc = _damped_z(fcos_arr, 0.05)
        z_vl = _damped_z(np.array([e[7] for e in sub], dtype=np.float32), 0.10)
        z_pr = _damped_z(np.array([e[8] for e in sub], dtype=np.float32), 0.05)
        z_mf = (
            _damped_z(np.array([e[9] for e in sub], dtype=np.float32), 0.05)
            if has_motif
            else np.zeros(m, dtype=np.float32)
        )
        z_lp = _damped_z(np.array([e[10] for e in sub], dtype=np.float32), 1.0)
        for loc, j in enumerate(xf_idxs):
            st, vis, acts = entries[j][:3]
            explore_sc = float(
                0.45 * z_vl[loc]
                + fp_trust * (0.45 * z_fc[loc] + 0.20 * z_fb[loc])
                + 0.35 * z_pr[loc]
                + 0.15 * z_mf[loc]
                + 0.25 * z_lp[loc]
                - 0.35 * float(st.formula_l1)
            )
            out[j] = (st, vis, acts, explore_sc, explore_sc)

    return [e for e in out if e is not None]


@dataclass
class ExItRoundData:
    distill_steps: list[
        tuple[int, np.ndarray, np.ndarray, np.ndarray, int, float]
    ] = field(default_factory=list)
    neg_value_states: list[
        tuple[int, np.ndarray, np.ndarray, float]
    ] = field(default_factory=list)
    archive_groups: list[
        tuple[int, list[tuple[np.ndarray, np.ndarray]]]
    ] = field(default_factory=list)


class RealSeedPool:
    def __init__(self, cache_dir: Path) -> None:
        p = cache_dir / "real_seeds_v5.npz"
        if not p.exists():
            raise FileNotFoundError(f"missing real seeds file: {p}")
        z = np.load(p)
        self.items = z["items"].astype(np.int32)
        self.is_xform = z["is_xform"].astype(np.uint8)
        self.atoms = z["atoms"]
        self.atom_off = z["atom_off"]
        self.bonds = z["bonds"]
        self.bond_off = z["bond_off"]
        self.same_idxs = np.flatnonzero(self.is_xform == 0)
        self.xform_idxs = np.flatnonzero(self.is_xform == 1)

    def get_seed_graph(self, slot: int) -> tuple[int, int, np.ndarray, np.ndarray]:
        item_idx = int(self.items[slot])
        is_xf = int(self.is_xform[slot])
        a0, a1 = int(self.atom_off[slot]), int(self.atom_off[slot + 1])
        b0, b1 = int(self.bond_off[slot]), int(self.bond_off[slot + 1])
        a = self.atoms[a0:a1].copy()
        n = len(a)
        b = np.zeros((n, n), dtype=np.uint8)
        if b1 > b0:
            tri = self.bonds[b0:b1]
            b[tri[:, 0], tri[:, 1]] = tri[:, 2]
            b[tri[:, 1], tri[:, 0]] = tri[:, 2]
        return item_idx, is_xf, a, b

    def sample_slots(
        self,
        n_total: int,
        rng: np.random.Generator,
        xform_frac: float = 0.50,
        used_items: set[int] | None = None,
        atoms_arr: np.ndarray | None = None,
    ) -> list[int]:
        if used_items:
            sm_pool = self.same_idxs[
                np.fromiter(
                    (int(self.items[i]) not in used_items for i in self.same_idxs),
                    dtype=bool,
                    count=len(self.same_idxs),
                )
            ]
            xf_pool = self.xform_idxs[
                np.fromiter(
                    (int(self.items[i]) not in used_items for i in self.xform_idxs),
                    dtype=bool,
                    count=len(self.xform_idxs),
                )
            ]
            if len(sm_pool) < n_total // 2:
                sm_pool = self.same_idxs
            if len(xf_pool) < n_total // 2:
                xf_pool = self.xform_idxs
        else:
            sm_pool = self.same_idxs
            xf_pool = self.xform_idxs
        n_xf = min(len(xf_pool), round(n_total * xform_frac))
        n_sm = min(len(sm_pool), n_total - n_xf)

        def _pick(pool_arr: np.ndarray, want: int) -> list[int]:
            if want <= 0 or len(pool_arr) == 0:
                return []
            if atoms_arr is None:
                return rng.choice(pool_arr, size=want, replace=False).tolist()
            a_sub = atoms_arr[self.items[pool_arr]]
            w = np.where(a_sub >= 35, 2.2, np.where(a_sub >= 28, 1.4, 1.0)).astype(
                np.float64
            )
            w /= w.sum()
            return rng.choice(pool_arr, size=want, replace=False, p=w).tolist()

        p_xf = _pick(xf_pool, n_xf)
        p_sm = _pick(sm_pool, n_sm)
        all_p = p_sm + p_xf
        rng.shuffle(all_p)
        if used_items is not None:
            for sl in all_p:
                used_items.add(int(self.items[sl]))
        return all_p


@torch.no_grad()
def collect_exit_round(
    model: CleavageRLModel,
    cache: CompactRLCache,
    train_frame: pl.DataFrame,
    seed_pool: RealSeedPool,
    cfg: ExItConfig,
    device: torch.device,
    rng: np.random.Generator,
    xform_frac: float = 0.50,
    used_items: set[int] | None = None,
) -> tuple[ExItRoundData, dict]:
    t0 = time.perf_counter()
    model.eval()
    atoms_arr = train_frame["atoms"].to_numpy()
    rivals_col = train_frame["rival_gids"].to_list()
    slots = seed_pool.sample_slots(
        cfg.mols_per_round,
        rng,
        xform_frac=xform_frac,
        used_items=used_items,
        atoms_arr=atoms_arr,
    )
    truth_gids = train_frame["truth_gid"].to_numpy()
    spec_starts = train_frame["spectra_start"].to_numpy()
    spec_counts = train_frame["spectra_count"].to_numpy()
    arch_seen_cnt = 0

    topk_sw = cfg.min_sw + 2 if cfg.min_sw > 0 else 0
    topk_hy = cfg.min_hyp + 1 if cfg.min_hyp > 0 else 0
    topk_u = cfg.min_unit + 2 if cfg.min_unit > 0 else 0
    topk_ws = cfg.min_ws + 2 if cfg.min_ws > 0 else 0
    topk_xf = cfg.min_xf + 2 if cfg.min_xf > 0 else 0
    pool = get_search_pool()

    data = ExItRoundData()
    n_same = 0
    n_xf = 0
    solved_same = 0
    solved_xf = 0
    solved_hindsight = 0
    branch_counts = np.zeros(7, dtype=np.int64)
    total_evals = 0

    for b0 in range(0, len(slots), cfg.mol_batch):
        chunk_slots = slots[b0 : b0 + cfg.mol_batch]
        sub_meta: list[
            tuple[int, int, GraphState, GraphState, set[int], dict, np.ndarray | None]
        ] = []
        for sl in chunk_slots:
            item_idx, is_xf, sa, sb = seed_pool.get_seed_graph(sl)
            tid = int(truth_gids[item_idx])
            ta, tb = cache.get_graph(tid)
            try:
                truth = analyze_state(ta, tb)
                tauts = cache.get_tautomer_hashes(tid)
                tauts.add(truth.wl3_ki)
                pa, pb, _ = permute_graph(sa, sb, rng)
                st0 = analyze_state(
                    pa, pb, target_f_heavy=truth.f_heavy, target_ihd=truth.ihd_eff
                )
            except ValueError:
                continue
            if st0.wl3_ki in tauts:
                continue
            sp = cache.get_spectra(
                int(spec_starts[item_idx]),
                int(spec_counts[item_idx]),
                training=False,
                rng=rng,
                blind=False,
            )
            pfp = cache.get_fp("train", item_idx) if cfg.use_fp else None
            sub_meta.append((item_idx, is_xf, truth, st0, tauts, sp, pfp))
            if is_xf:
                n_xf += 1
            else:
                n_same += 1

        if not sub_meta:
            continue
        m_cnt = len(sub_meta)
        spec_batch, peaks_list = collate_spectra([m[5] for m in sub_meta])
        spec_batch_dev = move_batch_to_device(spec_batch, device)
        with torch.amp.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            spec_cache = model.encode_spectra(spec_batch_dev)

        def eval_chunk(
            items_states: list[tuple[int, GraphState]],
            want_topk: bool,
            cur_peaks: list = peaks_list,
            cur_spec: SpectrumCache = spec_cache,
            cur_meta: list = sub_meta,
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
                items_states, cfg.chunk_size, min_chunks=4 if pool is not None else 1
            )

            def _iter_batches():
                if pool is not None and n_tot >= 64 and len(chunk_groups) >= 2:
                    yield from iter_pack_and_collate_chunks(
                        pool,
                        chunk_groups,
                        items_states,
                        cur_peaks,
                        lambda mi: cur_meta[mi][6],
                        score_only=not want_topk,
                    )
                else:
                    for idxs in chunk_groups:
                        ch = [items_states[k] for k in idxs]
                        packed = [
                            pack_state_for_peaks(
                                st,
                                cur_peaks[mi],
                                cleavage=cleave_fast(st.to_cleavage_graph()),
                                pred_fp=cur_meta[mi][6],
                            )
                            for mi, st in ch
                        ]
                        spec_ids = [mi for mi, _ in ch]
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
                        yield idxs, ch, np_b, fb_c, fc_c, ei_c

            for idxs, ch, np_batch, fb_c, fc_c, _ei_c in _iter_batches():
                batch = move_batch_to_device(np_batch_to_torch(np_batch), device)
                pad_size = int(batch["atoms"].shape[1])
                with torch.amp.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    pout = model.forward_trunk(
                        cur_spec, batch, score_only=not want_topk
                    )
                    tk = (
                        model.topk_actions(
                            pout,
                            batch,
                            k=cfg.branch_k + 6,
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
                if tk is not None:
                    for orig_i, (_, st), cands in zip(idxs, ch, tk, strict=True):
                        acts_out[orig_i] = [
                            (lp, action_from_padded_indices(st, pad_size, br, i1, i2))
                            for lp, br, i1, i2 in cands
                        ]
                del batch, pout, tk
                if (
                    device.type == "cuda"
                    and torch.cuda.memory_reserved() > 18 * 1024**3
                ):
                    torch.cuda.empty_cache()
            return (
                s_arr,
                p_arr,
                e_arr,
                v_arr,
                b_arr,
                c_arr,
                (acts_out if want_topk else []),
            )

        init_s, _init_p, init_e, _init_v, init_b, _init_c, init_acts = eval_chunk(
            [(i, sub_meta[i][3]) for i in range(m_cnt)], want_topk=True
        )
        total_evals += m_cnt
        beams: list[list[tuple[GraphState, frozenset[int], list[tuple[float, Action]]]]] = []
        closed: list[set[int]] = []
        beam_seen: list[set[int]] = []
        parent_map: list[dict[int, tuple[int, Action, int]]] = []
        state_store: list[dict[int, GraphState]] = []
        archive_wrong: list[dict[int, tuple[float, float, float, np.ndarray, np.ndarray]]] = []
        hit_hashes: list[list[tuple[int, int]]] = [[] for _ in range(m_cnt)]

        for i in range(m_cnt):
            st0 = sub_meta[i][3]
            beams.append([(st0, frozenset({st0.wl3_ki}), init_acts[i])])
            closed.append({st0.wl3_ki})
            beam_seen.append({st0.wl3_ki})
            parent_map.append({})
            state_store.append({st0.wl3_ki: st0})
            aw: dict[int, tuple[float, float, float, np.ndarray, np.ndarray]] = {}
            if st0.is_exact_formula and st0.wl3_ki not in sub_meta[i][4]:
                sc0 = float(init_s[i])
                fb0 = float(init_b[i]) if sub_meta[i][6] is not None else 0.0
                ex0 = float(init_e[i])
                mf0 = (
                    motif_in_table_frac(st0.wl2_sorted, cache.motif_table)
                    if cache.motif_table is not None
                    else 0.0
                )
                ex_p0 = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, ex0))))
                fb0_norm = fb0 * (20.0 / max(20.0, float(st0.n)))
                asc0 = sc0 + cfg.w_fp * fb0_norm + cfg.w_motif * mf0 + cfg.w_exact * ex_p0
                aw[st0.wl3_ki] = (sc0, asc0, ex0, st0.atoms.copy(), st0.bonds.copy())
            archive_wrong.append(aw)

        for step_idx in range(cfg.steps):
            need_next = step_idx + 1 < cfg.steps
            proposals: list[tuple[int, GraphState, float, int, Action, frozenset[int]]] = []
            if pool is not None and m_cnt >= 8:
                mol_jobs = []
                for i in range(m_cnt):
                    if hit_hashes[i] and min(s for s, _ in hit_hashes[i]) <= 1:
                        continue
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
                        mol_jobs.append((i, b_entries, closed[i]))
                for mol_i, _new_vis, mol_out in expand_mols_parallel(
                    pool,
                    mol_jobs,
                    cfg.branch_k,
                    cfg.min_sw,
                    cfg.min_hyp,
                    cfg.min_unit,
                    cfg.min_ws,
                    cfg.min_xf,
                    exact_formula_only=not need_next,
                    score_only=not need_next,
                ):
                    for _, nst, lp, par_h, act, n_vis in mol_out:
                        proposals.append((mol_i, nst, lp, par_h, act, n_vis))
            else:
                for i in range(m_cnt):
                    if hit_hashes[i] and min(s for s, _ in hit_hashes[i]) <= 1:
                        continue
                    step_vis = set(closed[i])
                    for st, t_vis, cands in beams[i]:
                        for nst, lp, act in expand_with_branch_quotas(
                            st,
                            cands,
                            step_vis,
                            cfg.branch_k,
                            min_sw=cfg.min_sw,
                            min_hyp=cfg.min_hyp,
                            min_unit=cfg.min_unit,
                            min_ws=cfg.min_ws,
                            min_xf=cfg.min_xf,
                            traj_visited=t_vis,
                            exact_formula_only=not need_next,
                            score_only=not need_next,
                        ):
                            proposals.append(
                                (i, nst, lp, st.wl3_ki, act, t_vis | frozenset({nst.wl3_ki}))
                            )
            if not proposals:
                break
            p_s, p_p, p_e, p_v, p_b, p_c, p_acts = eval_chunk(
                [(mi, st) for mi, st, _, _, _, _ in proposals], want_topk=need_next
            )
            total_evals += len(proposals)
            per_mol_new: list[list] = [[] for _ in range(m_cnt)]

            for idx_p, (mi, st, lp, par_h, act, n_vis) in enumerate(proposals):
                h = st.wl3_ki
                if h not in parent_map[mi]:
                    parent_map[mi][h] = (par_h, act, step_idx + 1)
                    state_store[mi][h] = st
                if st.is_exact_formula and h in sub_meta[mi][4]:
                    hit_hashes[mi].append((step_idx + 1, h))
                sc = float(p_s[idx_p])
                fb = float(p_b[idx_p]) if sub_meta[mi][6] is not None else 0.0
                fc = float(p_c[idx_p]) if sub_meta[mi][6] is not None else 0.0
                ex = float(p_e[idx_p])
                vl = float(p_v[idx_p])
                pr = float(p_p[idx_p])
                mf = (
                    motif_in_table_frac(st.wl2_sorted, cache.motif_table)
                    if cache.motif_table is not None
                    else 0.0
                )
                if st.is_exact_formula:
                    ex_p = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, ex))))
                    fb_norm = fb * (20.0 / max(20.0, float(st.n)))
                    arch_sc = sc + cfg.w_fp * fb_norm + cfg.w_motif * mf + cfg.w_exact * ex_p
                    if h not in sub_meta[mi][4]:
                        prev_aw = archive_wrong[mi].get(h)
                        if prev_aw is None:
                            archive_wrong[mi][h] = (
                                sc,
                                arch_sc,
                                ex,
                                st.atoms.copy(),
                                st.bonds.copy(),
                            )
                        elif arch_sc > prev_aw[1] or ex > prev_aw[2]:
                            archive_wrong[mi][h] = (
                                max(sc, prev_aw[0]),
                                max(arch_sc, prev_aw[1]),
                                max(ex, prev_aw[2]),
                                st.atoms.copy(),
                                st.bonds.copy(),
                            )
                acts_p = p_acts[idx_p] if need_next else []
                per_mol_new[mi].append(
                    (st, n_vis, acts_p, sc, fb, fc, ex, vl, pr, mf, lp)
                )

            if need_next:
                has_motif = cache.motif_table is not None and cfg.w_motif > 0.0
                rem_steps = cfg.steps - step_idx - 1
                for i in range(m_cnt):
                    scored_i = _score_exit_pool_z(per_mol_new[i], has_motif=has_motif)
                    dedup: dict[
                        int,
                        tuple[
                            GraphState,
                            frozenset[int],
                            list[tuple[float, Action]],
                            float,
                            float,
                        ],
                    ] = {}
                    for entry in scored_i:
                        h = entry[0].wl3_ki
                        if h not in dedup or entry[3] > dedup[h][3]:
                            dedup[h] = entry
                    top = select_stratified_beam(
                        list(dedup.values()),
                        cfg.beam_width,
                        state_fn=lambda e: e[0],
                        score_fn=lambda e: e[3],
                        explore_score_fn=lambda e: e[4],
                        sim_threshold=cfg.diverse_sim,
                        sim_penalty=cfg.diverse_pen,
                        steps_left=rem_steps,
                    )
                    beams[i] = [(e[0], e[1], e[2]) for e in top]
                    for e in top:
                        h_top = e[0].wl3_ki
                        closed[i].add(h_top)
                        beam_seen[i].add(h_top)

        win_hashes_all: list[set[int]] = [set() for _ in range(m_cnt)]
        start_proxs: list[float] = [0.0] * m_cnt
        hindsight_jobs: list[
            tuple[
                int,
                np.ndarray,
                np.ndarray,
                set[int],
                list[tuple[int, np.ndarray, np.ndarray]],
                int,
            ]
        ] = []
        for i in range(m_cnt):
            item_idx, is_xf, truth, st0, tauts, _, _ = sub_meta[i]
            win_hashes = win_hashes_all[i]
            if hit_hashes[i]:
                hit_hashes[i].sort(key=lambda x: x[0])
                _, goal_h = hit_hashes[i][0]
                chain_s: list[GraphState] = []
                chain_a: list[Action] = []
                cur_h = goal_h
                guard = 0
                ok_chain = True
                while cur_h != st0.wl3_ki and guard <= cfg.steps + 2:
                    if cur_h not in parent_map[i]:
                        ok_chain = False
                        break
                    par_h, act, _ = parent_map[i][cur_h]
                    chain_s.append(state_store[i][cur_h])
                    chain_a.append(act)
                    cur_h = par_h
                    guard += 1
                if ok_chain and cur_h == st0.wl3_ki and chain_a:
                    chain_s.append(st0)
                    chain_s.reverse()
                    chain_a.reverse()
                    ps, pa = prune_trajectory_shortcuts(chain_s, chain_a)
                    if pa and all(s.is_legal(a) for s, a in zip(ps[:-1], pa, strict=True)):
                        if is_xf:
                            solved_xf += 1
                        else:
                            solved_same += 1
                        t_len = len(pa)
                        for t_i, (st_p, act_p) in enumerate(zip(ps[:-1], pa, strict=True)):
                            win_hashes.add(st_p.wl3_ki)
                            branch_counts[act_p.branch] += 1
                            prox_p = wl2_jaccard(st_p.wl2_sorted, truth.wl2_sorted)
                            data.distill_steps.append(
                                (
                                    item_idx,
                                    st_p.atoms.copy(),
                                    st_p.bonds.copy(),
                                    pack_action(act_p),
                                    t_len - t_i,
                                    float(prox_p),
                                )
                            )
                        win_hashes.add(ps[-1].wl3_ki)

            start_prox = wl2_jaccard(st0.wl2_sorted, truth.wl2_sorted)
            start_proxs[i] = start_prox
            if not win_hashes and len(state_store[i]) > 1:
                best_p_h = -1
                best_p = -1.0
                best_fl_h = -1
                best_fl = -1e9
                best_ex_h = -1
                best_ex_p = -1.0
                for h_v, st_v in state_store[i].items():
                    if h_v == st0.wl3_ki or h_v in tauts:
                        continue
                    pv = wl2_jaccard(st_v.wl2_sorted, truth.wl2_sorted)
                    if pv > best_p:
                        best_p = pv
                        best_p_h = h_v
                    fl_sc = pv - 0.05 * float(st_v.formula_l1)
                    if fl_sc > best_fl:
                        best_fl = fl_sc
                        best_fl_h = h_v
                    if st_v.is_exact_formula and pv > best_ex_p:
                        best_ex_p = pv
                        best_ex_h = h_v
                qualifies = best_p_h != -1 and (
                    (best_p >= 0.50 and best_p >= start_prox + 0.05 * (1.0 - start_prox))
                    or best_p >= 0.75
                )
                if qualifies:
                    anc_hashes: list[int] = []
                    for ah in (best_p_h, best_fl_h, best_ex_h):
                        if ah != -1 and ah not in anc_hashes:
                            anc_hashes.append(ah)
                    anchors = [
                        (ah, state_store[i][ah].atoms, state_store[i][ah].bonds)
                        for ah in anc_hashes
                    ]
                    hindsight_jobs.append(
                        (
                            i,
                            truth.atoms,
                            truth.bonds,
                            tauts,
                            anchors,
                            int(rng.integers(0, 2**31 - 1)),
                        )
                    )

        if hindsight_jobs:
            for mol_i, anc_h, b_acts in bridge_hindsight_parallel(
                pool, hindsight_jobs, bwd_depth=3, fwd_depth=2, beam_w=10
            ):
                item_idx, _is_xf, truth, st0, tauts, _, _ = sub_meta[mol_i]
                win_hashes = win_hashes_all[mol_i]
                pre_s: list[GraphState] = []
                pre_a: list[Action] = []
                cur_h = anc_h
                guard = 0
                ok_pre = True
                while cur_h != st0.wl3_ki and guard <= cfg.steps + 2:
                    if cur_h not in parent_map[mol_i]:
                        ok_pre = False
                        break
                    par_h, act, _ = parent_map[mol_i][cur_h]
                    pre_s.append(state_store[mol_i][cur_h])
                    pre_a.append(act)
                    cur_h = par_h
                    guard += 1
                if not ok_pre or cur_h != st0.wl3_ki:
                    continue
                pre_s.append(st0)
                pre_s.reverse()
                pre_a.reverse()
                st_anc = state_store[mol_i][anc_h]
                try:
                    cur_st = analyze_state(
                        st_anc.atoms,
                        st_anc.bonds,
                        target_f_heavy=truth.f_heavy,
                        target_ihd=truth.ihd_eff,
                    )
                except ValueError:
                    continue
                ok_br = True
                pre_s[-1] = cur_st
                for b_act in b_acts:
                    if not cur_st.is_legal(b_act):
                        ok_br = False
                        break
                    pre_a.append(b_act)
                    try:
                        cur_st = cur_st.apply(b_act)
                    except ValueError:
                        ok_br = False
                        break
                    pre_s.append(cur_st)
                if ok_br and pre_s[-1].wl3_ki in tauts and pre_a:
                    def _chain_valid(
                        s_seq: list[GraphState], a_seq: list[Action]
                    ) -> bool:
                        if not a_seq or len(s_seq) != len(a_seq) + 1:
                            return False
                        for st_c, act_c, nxt_c in zip(
                            s_seq[:-1], a_seq, s_seq[1:], strict=True
                        ):
                            if not st_c.is_legal(act_c):
                                return False
                            hr = apply_action_hash(st_c.atoms, st_c.bonds, act_c)
                            if hr is None or hr[0] != nxt_c.wl3_ki:
                                return False
                        return True

                    ps, pa = prune_trajectory_shortcuts(pre_s, pre_a)
                    if not _chain_valid(ps, pa):
                        ps, pa = pre_s, pre_a
                    if _chain_valid(ps, pa):
                        solved_hindsight += 1
                        t_len = len(pa)
                        for t_i, (st_p, act_p) in enumerate(
                            zip(ps[:-1], pa, strict=True)
                        ):
                            win_hashes.add(st_p.wl3_ki)
                            branch_counts[act_p.branch] += 1
                            prox_p = wl2_jaccard(st_p.wl2_sorted, truth.wl2_sorted)
                            data.distill_steps.append(
                                (
                                    item_idx,
                                    st_p.atoms.copy(),
                                    st_p.bonds.copy(),
                                    pack_action(act_p),
                                    t_len - t_i,
                                    float(prox_p),
                                )
                            )
                        win_hashes.add(ps[-1].wl3_ki)

        for i in range(m_cnt):
            item_idx, _is_xf, truth, _st0, tauts, _, _ = sub_meta[i]
            win_hashes = win_hashes_all[i]

            if win_hashes:
                beam_dead = [
                    state_store[i][h_v]
                    for h_v in beam_seen[i]
                    if h_v in state_store[i]
                    and h_v not in win_hashes
                    and h_v not in tauts
                ]
                dead_pool = beam_dead if beam_dead else [
                    st_v
                    for h_v, st_v in state_store[i].items()
                    if h_v not in win_hashes and h_v not in tauts
                ]
            else:
                beam_dead = [
                    state_store[i][h_v]
                    for h_v in beam_seen[i]
                    if h_v in state_store[i] and h_v not in tauts
                ]
                dead_pool = beam_dead if beam_dead else [
                    st_v for h_v, st_v in state_store[i].items() if h_v not in tauts
                ]
            if dead_pool:
                take_n = min(len(dead_pool), cfg.max_neg_val_per_mol)
                picks = rng.choice(len(dead_pool), size=take_n, replace=False)
                for p_i in picks.tolist():
                    st_d = dead_pool[p_i]
                    prox_d = wl2_jaccard(st_d.wl2_sorted, truth.wl2_sorted)
                    data.neg_value_states.append(
                        (item_idx, st_d.atoms.copy(), st_d.bonds.copy(), float(prox_d))
                    )

            if len(archive_wrong[i]) >= 4:
                aw_items = list(archive_wrong[i].items())
                by_arch = sorted(aw_items, key=lambda kv: kv[1][1], reverse=True)
                by_ex = sorted(aw_items, key=lambda kv: kv[1][2], reverse=True)
                by_v7 = sorted(aw_items, key=lambda kv: kv[1][0], reverse=True)
                chosen_h: set[int] = set()
                chosen_g: list[tuple[np.ndarray, np.ndarray]] = []
                rivals_i = rivals_col[item_idx]
                if rivals_i is not None and len(rivals_i) > 0:
                    r_take = min(5, len(rivals_i))
                    r_idxs = rng.choice(len(rivals_i), size=r_take, replace=False).tolist()
                    for r_pos in r_idxs:
                        rgid = int(rivals_i[r_pos])
                        ra, rb = cache.get_graph(rgid)
                        rw = int(cache.wl3[rgid])
                        if rw not in tauts and rw not in chosen_h:
                            chosen_h.add(rw)
                            chosen_g.append((ra.copy(), rb.copy()))
                rem_slots = max(1, cfg.max_archive_negs - len(chosen_g))
                half_a = max(1, rem_slots // 2)
                for h_k, rec in by_arch:
                    if len(chosen_g) >= cfg.max_archive_negs - (rem_slots - half_a):
                        break
                    if h_k not in chosen_h:
                        chosen_h.add(h_k)
                        chosen_g.append((rec[3], rec[4]))
                for h_k, rec in by_ex:
                    if len(chosen_g) >= cfg.max_archive_negs:
                        break
                    if h_k not in chosen_h:
                        chosen_h.add(h_k)
                        chosen_g.append((rec[3], rec[4]))
                for h_k, rec in by_v7:
                    if len(chosen_g) >= cfg.max_archive_negs:
                        break
                    if h_k not in chosen_h:
                        chosen_h.add(h_k)
                        chosen_g.append((rec[3], rec[4]))
                arch_seen_cnt += 1
                if len(data.archive_groups) < cfg.max_archive_groups:
                    data.archive_groups.append((item_idx, chosen_g))
                else:
                    rep_j = int(rng.integers(0, arch_seen_cnt))
                    if rep_j < cfg.max_archive_groups:
                        data.archive_groups[rep_j] = (item_idx, chosen_g)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    elapsed = time.perf_counter() - t0
    stats = {
        "n_tasks": n_same + n_xf,
        "n_same": n_same,
        "n_xform": n_xf,
        "solved_same": solved_same,
        "solved_xform": solved_xf,
        "solved_hindsight": solved_hindsight,
        "solve_rate_same": round(solved_same / max(1, n_same), 4),
        "solve_rate_xform": round(solved_xf / max(1, n_xf), 4),
        "n_distill_steps": len(data.distill_steps),
        "n_neg_value_states": len(data.neg_value_states),
        "n_archive_groups": len(data.archive_groups),
        "branch_counts": {str(i): int(branch_counts[i]) for i in range(7)},
        "mean_evals": round(total_evals / max(1, n_same + n_xf), 1),
        "elapsed_sec": round(elapsed, 2),
        "sec_per_mol": round(elapsed / max(1, n_same + n_xf), 4),
    }
    return data, stats


def run_exit_update_epoch(
    model: CleavageRLModel,
    opt: torch.optim.Optimizer,
    round_data: ExItRoundData,
    cache: CompactRLCache,
    train_frame: pl.DataFrame,
    sft_loader,
    cfg: ExItConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict:
    t0 = time.perf_counter()
    truth_gids = train_frame["truth_gid"].to_numpy()
    atoms_arr = train_frame["atoms"].to_numpy()
    spec_starts = train_frame["spectra_start"].to_numpy()
    spec_counts = train_frame["spectra_count"].to_numpy()

    sft_iter = iter(sft_loader) if sft_loader is not None else None
    n_pos = len(round_data.distill_steps)
    n_neg = len(round_data.neg_value_states)
    n_grp = len(round_data.archive_groups)
    if n_pos == 0:
        return {"skipped": True, "reason": "no_distill_steps"}

    bc_losses: list[float] = []
    val_losses: list[float] = []
    list_losses: list[float] = []
    list_top1: list[float] = []
    sft_losses: list[float] = []

    pos_buckets: dict[int, list[int]] = {}
    pos_bucket_w: dict[int, np.ndarray] = {}
    for pi, row in enumerate(round_data.distill_steps):
        w_b = max(16, -(-len(row[1]) // 8) * 8)
        pos_buckets.setdefault(w_b, []).append(pi)
    for w_b, idxs_b in pos_buckets.items():
        ws = np.array(
            [
                (
                    1.5
                    if round_data.distill_steps[pi][4] >= 3
                    else (1.25 if round_data.distill_steps[pi][4] == 2 else 1.0)
                )
                * (1.35 if len(round_data.distill_steps[pi][1]) >= 35 else 1.0)
                for pi in idxs_b
            ],
            dtype=np.float64,
        )
        ws /= ws.sum()
        pos_bucket_w[w_b] = ws
    neg_buckets: dict[int, list[int]] = {}
    for ni, row in enumerate(round_data.neg_value_states):
        w_b = max(16, -(-len(row[1]) // 8) * 8)
        neg_buckets.setdefault(w_b, []).append(ni)
    b_keys = sorted(pos_buckets.keys())
    b_probs = np.array(
        [
            len(pos_buckets[k]) * (1.35 if k >= 40 else (1.15 if k >= 32 else 1.0))
            for k in b_keys
        ],
        dtype=np.float64,
    )
    b_probs /= b_probs.sum()

    grp_probs = (
        np.array(
            [
                1.6
                if int(atoms_arr[round_data.archive_groups[gi][0]]) >= 35
                else (
                    1.25
                    if int(atoms_arr[round_data.archive_groups[gi][0]]) >= 30
                    else 1.0
                )
                for gi in range(n_grp)
            ],
            dtype=np.float64,
        )
        if n_grp > 0
        else None
    )
    if grp_probs is not None:
        grp_probs /= grp_probs.sum()

    pool = get_search_pool()

    def _step_job_gen():
        for step_i in range(1, cfg.update_steps_per_round + 1):
            w_pick = b_keys[int(rng.choice(len(b_keys), p=b_probs))]
            eff_bs = (
                cfg.distill_bs
                if w_pick <= 48
                else (
                    min(cfg.distill_bs, 24) if w_pick <= 64 else min(cfg.distill_bs, 12)
                )
            )
            want_pos = max(4, round(eff_bs * cfg.pos_share))
            neg_pool = neg_buckets.get(w_pick)
            if not neg_pool:
                neg_pool = [
                    i
                    for i in range(n_neg)
                    if len(round_data.neg_value_states[i][1]) <= w_pick
                ]
            want_neg = max(1, eff_bs - want_pos) if neg_pool else 0

            pos_pool = pos_buckets[w_pick]
            pos_picks = [
                pos_pool[j]
                for j in rng.choice(
                    len(pos_pool), size=want_pos, replace=True, p=pos_bucket_w[w_pick]
                ).tolist()
            ]
            pos_jobs = []
            for pi in pos_picks:
                item_idx, a, b, act_row, rem, prox = round_data.distill_steps[pi]
                tid = int(truth_gids[item_idx])
                ta, tb = cache.get_graph(tid)
                sp = cache.get_spectra(
                    int(spec_starts[item_idx]),
                    int(spec_counts[item_idx]),
                    training=True,
                    rng=rng,
                    blind=False,
                )
                pfp = None
                if cfg.use_fp and rng.random() >= cfg.fp_dropout:
                    raw_fp = cache.get_fp("train", item_idx)
                    if raw_fp is not None:
                        pfp = perturb_fp_probs(raw_fp, rng)
                pos_jobs.append((ta, tb, a, b, act_row, rem, prox, sp, pfp))

            neg_jobs = []
            if want_neg > 0 and neg_pool:
                neg_picks = [
                    neg_pool[j]
                    for j in rng.integers(0, len(neg_pool), size=want_neg).tolist()
                ]
                for ni in neg_picks:
                    item_idx, a, b, prox = round_data.neg_value_states[ni]
                    tid = int(truth_gids[item_idx])
                    ta, tb = cache.get_graph(tid)
                    sp = cache.get_spectra(
                        int(spec_starts[item_idx]),
                        int(spec_counts[item_idx]),
                        training=True,
                        rng=rng,
                        blind=False,
                    )
                    pfp = None
                    if cfg.use_fp and rng.random() >= cfg.fp_dropout:
                        raw_fp = cache.get_fp("train", item_idx)
                        if raw_fp is not None:
                            pfp = perturb_fp_probs(raw_fp, rng)
                    neg_jobs.append((ta, tb, a, b, prox, sp, pfp))

            lw_jobs = []
            if n_grp > 0 and step_i % cfg.listwise_every == 0:
                g_picks = rng.choice(
                    n_grp,
                    size=cfg.listwise_groups_per_step,
                    replace=True,
                    p=grp_probs,
                ).tolist()
                for gi in g_picks:
                    item_idx, neg_list = round_data.archive_groups[gi]
                    tid = int(truth_gids[item_idx])
                    ta, tb = cache.get_graph(tid)
                    sp = cache.get_spectra(
                        int(spec_starts[item_idx]),
                        int(spec_counts[item_idx]),
                        training=True,
                        rng=rng,
                        blind=False,
                    )
                    pfp = None
                    if cfg.use_fp and rng.random() >= cfg.fp_dropout:
                        raw_fp = cache.get_fp("train", item_idx)
                        if raw_fp is not None:
                            pfp = perturb_fp_probs(raw_fp, rng)
                    truth_absent = bool(rng.random() < cfg.truth_absent_prob)
                    lw_jobs.append((ta, tb, neg_list, sp, pfp, truth_absent))

            step_seed = int(rng.integers(0, 2**31 - 1))
            yield (pos_jobs, neg_jobs, lw_jobs, step_seed)

    for step_i, (ex_out, lw_batches) in enumerate(
        iter_exit_update_batches(pool, _step_job_gen()), start=1
    ):
        model.train()
        opt.zero_grad(set_to_none=True)
        has_grad = False
        if ex_out is not None:
            spec_b_np, step_b_np = ex_out
            spec_dev = move_batch_to_device(np_batch_to_torch(spec_b_np), device)
            step_dev = move_batch_to_device(np_batch_to_torch(step_b_np), device)
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                sc = model.encode_spectra(spec_dev)
                out = model.forward_trunk(sc, step_dev)
                res = model.compute_sft_loss(
                    out, step_dev, prox_weight=0.5, exact_weight=0.0, value_weight=1.0
                )
                loss = res["loss"]
            if torch.isfinite(loss):
                loss.backward()
                has_grad = True
                bc_losses.append(float(res["bc_loss"].item()))
                val_losses.append(float(res["val_loss"].item()))

        if lw_batches:
            n_lw_b = len(lw_batches)
            hits_g = 0
            pos_g_cnt = 0
            sum_lw = 0.0
            for sp_b_np, st_b_np, g_np, p_np, num_g, slices in lw_batches:
                sp_dev = move_batch_to_device(np_batch_to_torch(sp_b_np), device)
                st_dev = move_batch_to_device(np_batch_to_torch(st_b_np), device)
                g_t = torch.from_numpy(g_np).to(device, non_blocking=True)
                p_t = torch.from_numpy(p_np).to(device, non_blocking=True)
                with torch.amp.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    sc = model.encode_spectra(sp_dev)
                    out = model.forward_trunk(sc, st_dev, score_only=True)
                    lw_res = model.compute_listwise_exact_loss(
                        out,
                        g_t,
                        p_t,
                        num_groups=num_g,
                        bce_weight=cfg.listwise_bce_weight,
                    )
                    prox_l = (
                        torch.nn.functional.smooth_l1_loss(
                            out.prox, st_dev["target_prox"], beta=0.1
                        )
                        * 4.0
                    )
                    pos_m = p_t > 0.5
                    if pos_m.any():
                        pw = (
                            (~pos_m).float().sum().clamp(min=1.0)
                            / pos_m.float().sum().clamp(min=1.0)
                        ).clamp(min=1.0, max=8.0)
                        val_lw = torch.nn.functional.binary_cross_entropy_with_logits(
                            out.value_logit, p_t, pos_weight=pw
                        )
                    else:
                        val_lw = torch.nn.functional.binary_cross_entropy_with_logits(
                            out.value_logit, p_t
                        )
                    loss = (
                        cfg.listwise_weight
                        * (lw_res["loss"] + 0.25 * prox_l + 0.25 * val_lw)
                        / float(n_lw_b)
                    )
                if torch.isfinite(loss):
                    loss.backward()
                    has_grad = True
                    n_pos_here = sum(1 for _, _, hp in slices if hp)
                    if n_pos_here > 0:
                        pos_g_cnt += n_pos_here
                        sum_lw += float(lw_res["list_loss"].item()) * n_pos_here
                        ex_cpu = out.exact_logit.detach().float().cpu().numpy()
                        for s0, s1, hp in slices:
                            if hp and (s1 - s0) > 1 and ex_cpu[s0] > np.max(ex_cpu[s0 + 1 : s1]):
                                hits_g += 1
            if pos_g_cnt > 0:
                list_losses.append(sum_lw / float(pos_g_cnt))
                list_top1.append(hits_g / float(pos_g_cnt))

        if sft_iter is not None and step_i % cfg.sft_anchor_every == 0:
            try:
                batch_cpu = next(sft_iter)
            except StopIteration:
                sft_iter = iter(sft_loader)
                batch_cpu = next(sft_iter)
            batch = move_batch_to_device(batch_cpu, device)
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                sc = model.encode_spectra(batch["spectra_batch"])
                out = model.forward_trunk(sc, batch)
                res = model.compute_sft_loss(
                    out, batch, exact_weight=0.0, value_weight=0.0
                )
                loss = cfg.sft_anchor_weight * res["loss"]
            if torch.isfinite(loss):
                loss.backward()
                has_grad = True
                sft_losses.append(float(res["bc_loss"].item()))

        if has_grad:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
            )
            opt.step()

    gc.collect()
    return {
        "steps": cfg.update_steps_per_round,
        "bc_loss": round(float(np.mean(bc_losses)), 4) if bc_losses else 0.0,
        "val_loss": round(float(np.mean(val_losses)), 4) if val_losses else 0.0,
        "listwise_loss": round(float(np.mean(list_losses)), 4) if list_losses else 0.0,
        "listwise_top1": round(float(np.mean(list_top1)), 4) if list_top1 else 0.0,
        "sft_anchor_bc": round(float(np.mean(sft_losses)), 4) if sft_losses else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _val_bench_overlap_idxs(cache: CompactRLCache, val_frame: pl.DataFrame) -> set[int]:
    mask_keys = load_all_bench_mask_keys(
        cache_path=cache.directory / "bench_mask_keys.json"
    )
    bad: set[int] = set()
    mks = val_frame["metric_key"].to_list()
    gids = val_frame["truth_gid"].to_numpy()
    for v_idx, (mk, gid) in enumerate(zip(mks, gids.tolist(), strict=True)):
        ik = bytes(cache.ik14[int(gid)]).decode("ascii", errors="ignore")[:14]
        if str(mk)[:14] in mask_keys or ik in mask_keys:
            bad.add(v_idx)
    return bad


def load_paired_500_eval_tasks(
    cache: CompactRLCache,
    val_frame: pl.DataFrame,
    use_fp: bool = True,
) -> dict[str, list[SearchEvalTask]]:
    excl = _val_bench_overlap_idxs(cache, val_frame)
    spec = (
        ("tier1b", 128),
        ("tier2_d4", 112),
        ("tier3", 128),
        ("xform_d1", 100),
        ("xform_d2", 100),
    )
    out: dict[str, list[SearchEvalTask]] = {}
    for sname, limit in spec:
        out[sname] = build_suite_tasks(
            cache,
            val_frame,
            sname,
            mode="real",
            max_items=limit,
            use_fp=use_fp,
            exclude_item_idxs=excl,
        )
    return out


@torch.no_grad()
def eval_paired_500(
    model: CleavageRLModel,
    suite_tasks: dict[str, list[SearchEvalTask]],
    cache: CompactRLCache,
    device: torch.device,
    beam_width: int = 8,
    branch_k: int = 12,
    steps: int = 4,
    prev_vectors: dict[str, list[int]] | None = None,
) -> tuple[dict, dict[str, list[int]]]:
    t0 = time.perf_counter()
    per_suite: dict[str, dict] = {}
    hit1_vec: list[int] = []
    hit1_ex_vec: list[int] = []
    hit1_z_vec: list[int] = []
    hit25_vec: list[int] = []
    any_vec: list[int] = []
    has_motif = cache.motif_table is not None

    for sname, tasks in suite_tasks.items():
        if not tasks:
            continue
        summary, archives = run_policy_beam_search(
            model,
            tasks,
            device,
            beam_width=beam_width,
            branch_k=branch_k,
            steps=steps,
            motif_table=cache.motif_table,
            return_archives=True,
        )
        ex_h1_suite = 0
        z_h1_suite = 0
        for task, arch in zip(tasks, archives, strict=True):
            cands = list(arch.values())
            ranked = sorted(cands, key=lambda c: c.stage1, reverse=True)
            matched = -1
            for r_i, cand in enumerate(ranked):
                if is_exact_match(cand.state, task.truth_tauts, task.truth_metric_key):
                    matched = r_i
                    break
            ranked_ex = sorted(
                cands, key=lambda c: c.stage1 + c.exact, reverse=True
            )
            m_ex = (
                1
                if (
                    ranked_ex
                    and is_exact_match(
                        ranked_ex[0].state, task.truth_tauts, task.truth_metric_key
                    )
                )
                else 0
            )
            if len(cands) > 1:
                zv7 = _damped_z(np.array([c.v7 for c in cands], dtype=np.float32), 0.25)
                zfb = _damped_z(
                    np.array([c.fp_bern for c in cands], dtype=np.float32), 2.0
                )
                zex = _damped_z(
                    np.array([c.exact for c in cands], dtype=np.float32), 0.5
                )
                zpr = _damped_z(
                    np.array([c.prox for c in cands], dtype=np.float32), 0.03
                )
                zmf = (
                    _damped_z(np.array([c.motif for c in cands], dtype=np.float32), 0.03)
                    if has_motif
                    else np.zeros(len(cands), dtype=np.float32)
                )
                top_z = cands[
                    int(np.argmax(0.25 * zv7 + 0.42 * zfb + 0.30 * zex + 0.30 * zpr + 0.12 * zmf))
                ]
                m_z = (
                    1
                    if is_exact_match(
                        top_z.state, task.truth_tauts, task.truth_metric_key
                    )
                    else 0
                )
            elif len(cands) == 1:
                m_z = m_ex
            else:
                m_z = 0
            ex_h1_suite += m_ex
            z_h1_suite += m_z
            hit1_vec.append(1 if matched == 0 else 0)
            hit1_ex_vec.append(m_ex)
            hit1_z_vec.append(m_z)
            hit25_vec.append(1 if 0 <= matched < 25 else 0)
            any_vec.append(1 if matched >= 0 else 0)
        per_suite[sname] = {
            "n": summary["n"],
            "hit1": round(summary["hit1"], 4),
            "hit1_ex": round(ex_h1_suite / max(1, len(tasks)), 4),
            "hit1_z": round(z_h1_suite / max(1, len(tasks)), 4),
            "hit5": round(summary["hit5"], 4),
            "hit25": round(summary["hit25"], 4),
            "any_hit": round(summary["any_hit"], 4),
            "sec_per_mol": round(summary["sec_per_mol"], 4),
        }

    n_tot = max(1, len(hit1_vec))
    report: dict = {
        "n_total": len(hit1_vec),
        "hit1": round(sum(hit1_vec) / n_tot, 4),
        "hit1_ex": round(sum(hit1_ex_vec) / n_tot, 4),
        "hit1_z": round(sum(hit1_z_vec) / n_tot, 4),
        "hit25": round(sum(hit25_vec) / n_tot, 4),
        "any_hit": round(sum(any_vec) / n_tot, 4),
        "suites": per_suite,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    if prev_vectors is not None and len(prev_vectors.get("hit1", [])) == len(hit1_vec):
        p_h1 = prev_vectors["hit1"]
        p_any = prev_vectors["any"]
        w_h1 = sum(1 for a, b in zip(p_h1, hit1_vec, strict=True) if b > a)
        l_h1 = sum(1 for a, b in zip(p_h1, hit1_vec, strict=True) if b < a)
        w_any = sum(1 for a, b in zip(p_any, any_vec, strict=True) if b > a)
        l_any = sum(1 for a, b in zip(p_any, any_vec, strict=True) if b < a)
        report["paired_vs_prev"] = {
            "hit1_wins": w_h1,
            "hit1_losses": l_h1,
            "hit1_net": w_h1 - l_h1,
            "any_wins": w_any,
            "any_losses": l_any,
            "any_net": w_any - l_any,
        }
        if len(prev_vectors.get("hit1_ex", [])) == len(hit1_ex_vec):
            p_ex = prev_vectors["hit1_ex"]
            w_ex = sum(1 for a, b in zip(p_ex, hit1_ex_vec, strict=True) if b > a)
            l_ex = sum(1 for a, b in zip(p_ex, hit1_ex_vec, strict=True) if b < a)
            report["paired_vs_prev"]["hit1_ex_wins"] = w_ex
            report["paired_vs_prev"]["hit1_ex_losses"] = l_ex
            report["paired_vs_prev"]["hit1_ex_net"] = w_ex - l_ex
        if len(prev_vectors.get("hit1_z", [])) == len(hit1_z_vec):
            p_z = prev_vectors["hit1_z"]
            w_z = sum(1 for a, b in zip(p_z, hit1_z_vec, strict=True) if b > a)
            l_z = sum(1 for a, b in zip(p_z, hit1_z_vec, strict=True) if b < a)
            report["paired_vs_prev"]["hit1_z_wins"] = w_z
            report["paired_vs_prev"]["hit1_z_losses"] = l_z
            report["paired_vs_prev"]["hit1_z_net"] = w_z - l_z
    return report, {
        "hit1": hit1_vec,
        "hit1_ex": hit1_ex_vec,
        "hit1_z": hit1_z_vec,
        "hit25": hit25_vec,
        "any": any_vec,
    }
