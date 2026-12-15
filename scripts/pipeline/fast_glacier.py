import gc
import json
import multiprocessing
import queue
import resource
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.crossencoder.store import (
    CONDITION_CLASSES,
    CONDITION_SLOTS,
    CONDITIONS,
    GLACIER_ADDUCTS,
    INSTRUMENTS,
    MATCH_HEIGHT,
    MATCH_MZ,
    PACKS,
    PAIR_ROWS,
    PREDICTED_HEIGHT,
    PREDICTED_MZ,
    STRUCTURES,
    WIDE_EACH,
    WIDE_ENERGIES,
    WIDE_MATCH_COLUMNS,
    WIDE_MATCH_FILE,
    WIDE_MATCH_WIDTH,
    WIDE_PEAKS,
    WIDE_TOKEN_PEAKS,
    WIDE_TOKENS_DIR,
    WORLDS,
    candidate_file,
    condition_class,
)
from enveda_casmi.crossencoder.wide_match import (
    ABSENT,
    TOKEN_COLUMNS,
    molecule_queries,
)
from enveda_casmi.crossencoder.wide_match_gpu import condition_features_gpu
from enveda_casmi.glacier.features import featurize_safe
from enveda_casmi.glacier.model import batch_to, handed, heavy_atoms, replicas
from enveda_casmi.glacier.training import (
    ConditionedGlacier,
    conditioned_collate_repeated,
)

PACK = "joint"
CLASS_TWO = WORLDS.index("class 2")
_WORKER_CFG: dict = {}


def _init_worker(walk_steps: int, max_hops: int) -> None:
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    _WORKER_CFG["walk_steps"] = walk_steps
    _WORKER_CFG["max_hops"] = max_hops


def _heavy_batch(texts: list[str]) -> list[int]:
    return [heavy_atoms(t) for t in texts]


def _feat_to_numpy(feat: dict | None) -> dict | None:
    if feat is None:
        return None
    out = {}
    for k, v in feat.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.numpy()
        elif isinstance(v, dict):
            out[k] = {
                sk: sv.numpy() if isinstance(sv, torch.Tensor) else sv
                for sk, sv in v.items()
            }
        else:
            out[k] = v
    return out


def _feat_to_torch(feat: dict) -> dict:
    out = {}
    for k, v in feat.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v)
        elif isinstance(v, dict):
            out[k] = {
                sk: torch.from_numpy(sv) if isinstance(sv, np.ndarray) else sv
                for sk, sv in v.items()
            }
        else:
            out[k] = v
    return out


def _featurize_batch(texts: list[str]) -> list[tuple[str, dict | None]]:
    ws = _WORKER_CFG["walk_steps"]
    mh = _WORKER_CFG["max_hops"]
    return [(t, _feat_to_numpy(featurize_safe(t, ws, mh))) for t in texts]


def _strongest_gpu(
    mzs: torch.Tensor, heights: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.argsort(-heights, dim=1, stable=True)[:, :count]
    top = torch.gather(heights, 1, order)
    peaks = torch.where(top > 0, torch.gather(mzs, 1, order), 0.0)
    norm = top.max(dim=1, keepdim=True).values.clamp(min=1e-12)
    return peaks, top / norm


def _amp_dtype(name: str) -> torch.dtype | None:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return None
    raise ValueError(f"Unsupported amp_dtype: {name}")


class FastGlacierCLI(CLISettings):
    model_config = describe(
        "Streaming multi-unit GLACIER wide_tokens and GPU wide_match builder"
    )

    works: tuple[Path, ...] = Field(description="Work directories per unit")
    glaciers: tuple[Path, ...] = Field(description="GLACIER checkpoints per unit")
    batch_pairs: int = Field(default=42, description="Structure-condition pairs per batch")
    workers: int = Field(default=4, description="CPU featurization worker processes")
    threads: int = Field(default=4, description="Torch threads")
    amp_dtype: str = Field(default="bf16", description="Intensities autocast: bf16, fp16, fp32")
    slot_amp_dtype: str = Field(default="bf16", description="SlotDecoder autocast: same, bf16, fp16, fp32")
    emb_amp_dtype: str = Field(default="fp32", description="Embedding autocast: bf16, fp16, fp32")
    chunk_smiles: int = Field(default=8000, description="Max unique SMILES per chunk")
    chunk_max_mb: int = Field(default=400, description="Max estimated feature cache MB per chunk")

    def cli_cmd(self) -> None:
        t0 = time.perf_counter()
        torch.set_float32_matmul_precision("high")
        torch.set_num_threads(self.threads)
        cast_dtype = _amp_dtype(self.amp_dtype)
        slot_dtype = _amp_dtype(self.amp_dtype if self.slot_amp_dtype == "same" else self.slot_amp_dtype)
        emb_dtype = _amp_dtype(self.emb_amp_dtype)
        n_units = len(self.works)
        if not n_units:
            raise ValueError("works must not be empty")
        if len(self.glaciers) != n_units:
            raise ValueError("works and glaciers length mismatch")

        saved0 = torch.load(self.glaciers[0], map_location="cpu", weights_only=True)
        state0 = saved0["state_dict"]
        base_cpu = ConditionedGlacier(
            saved0["hyper_parameters"],
            {name: tuple(val.shape) for name, val in state0.items()},
        )
        walk_steps = int(base_cpu.walk_steps)
        max_hops = int(base_cpu.max_hops)
        unit_states = [state0]
        for gpath in self.glaciers[1:]:
            saved_u = torch.load(gpath, map_location="cpu", weights_only=True)
            unit_states.append(saved_u["state_dict"])
        del saved0, state0

        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(
            max(1, self.workers),
            initializer=_init_worker,
            initargs=(walk_steps, max_hops),
        ) as mp_pool:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            base_cpu.load_state_dict(unit_states[0])
            base_gpu = base_cpu.to(device).eval().requires_grad_(False)
            model_replicas = replicas(base_gpu, device)
            n_gpus = len(model_replicas)

            t_idx0 = time.perf_counter()
            slots = np.load(self.works[0] / CONDITION_SLOTS)
            match_mz = np.load(self.works[0] / MATCH_MZ)
            match_height = np.load(self.works[0] / MATCH_HEIGHT)
            n_mols = len(slots)
            mol_queries = [
                molecule_queries(slots, match_mz, match_height, m) for m in range(n_mols)
            ]
            mol_classes = np.full((n_mols, CONDITIONS), -1, dtype=np.int16)
            mol_qidx = np.full((n_mols, CONDITIONS), -1, dtype=np.int32)
            mol_nslots = np.zeros(n_mols, dtype=np.int8)
            q_list_mz, q_list_h, q_list_len = [], [], []
            max_q = 1
            for m, qs in enumerate(mol_queries):
                mol_nslots[m] = len(qs)
                for sl, (cls, qmz, qh) in enumerate(qs):
                    mol_classes[m, sl] = cls
                    mol_qidx[m, sl] = len(q_list_mz)
                    q_list_mz.append(qmz)
                    q_list_h.append(qh)
                    q_list_len.append(len(qmz))
                    max_q = max(max_q, len(qmz))

            q_mzs_cpu = torch.zeros((len(q_list_mz), max_q), dtype=torch.float64)
            q_hs_cpu = torch.zeros((len(q_list_mz), max_q), dtype=torch.float64)
            for qi, (qmz, qh) in enumerate(zip(q_list_mz, q_list_h, strict=True)):
                q_mzs_cpu[qi, : len(qmz)] = torch.from_numpy(qmz)
                q_hs_cpu[qi, : len(qh)] = torch.from_numpy(qh)
            q_lens_cpu = torch.tensor(q_list_len, dtype=torch.int64)
            q_devs = {
                dev: (
                    q_mzs_cpu.to(dev),
                    q_hs_cpu.to(dev),
                    q_lens_cpu.to(dev),
                )
                for _, dev in model_replicas
            }

            absent_vec = np.asarray(ABSENT, np.float32)
            n_stats = len(ABSENT)
            token_cols_t = torch.as_tensor(TOKEN_COLUMNS, dtype=torch.long)
            token_cols_devs = {dev: token_cols_t.to(dev) for _, dev in model_replicas}

            unit_meta = []
            global_smiles_set: set[str] = set()
            for u, w in enumerate(self.works):
                st_df = pl.read_parquet(w / STRUCTURES, columns=["sid", "key", "smiles"])
                cands_df = (
                    pl.read_parquet(
                        w / PACKS / PACK / candidate_file(CLASS_TWO),
                        columns=["molecule", "sid"],
                    )
                    .unique()
                    .sort("molecule", "sid")
                )
                owners = cands_df["molecule"].to_numpy()
                c_sids = cands_df["sid"].to_numpy()
                n_pairs = len(owners)

                active_chunks = []
                for place in range(CONDITIONS):
                    chosen = slots[owners, place, 0] >= 0
                    if chosen.any():
                        clss = np.array(
                            [
                                condition_class(int(a), int(i))
                                for a, i in slots[owners[chosen], place]
                            ],
                            dtype=np.int64,
                        )
                        active_chunks.append(c_sids[chosen].astype(np.int64) * CONDITION_CLASSES + clss)
                if active_chunks:
                    u_codes = np.unique(np.concatenate(active_chunks))
                    p_sids = u_codes // CONDITION_CLASSES
                    p_clss = (u_codes % CONDITION_CLASSES).astype(np.int16)
                    order_p = (
                        pl.DataFrame(
                            {
                                "key": st_df["key"].gather(p_sids),
                                "class": p_clss,
                                "orig_pos": np.arange(len(u_codes), dtype=np.int64),
                            }
                        )
                        .sort("key", "class")["orig_pos"]
                        .to_numpy()
                    )
                    p_sids = p_sids[order_p]
                    p_clss = p_clss[order_p]
                else:
                    p_sids = np.zeros(0, dtype=np.int64)
                    p_clss = np.zeros(0, dtype=np.int16)

                n_wanted = len(p_sids)
                wt_dir = w / WIDE_TOKENS_DIR
                staged = w / f"{WIDE_TOKENS_DIR}.partial"
                shutil.rmtree(staged, ignore_errors=True)
                shutil.rmtree(wt_dir, ignore_errors=True)
                staged.mkdir(parents=True)

                pair_rows = np.full((st_df.height, CONDITION_CLASSES), -1, dtype=np.int32)
                if n_wanted:
                    pair_rows[p_sids, p_clss] = np.arange(n_wanted, dtype=np.int32)
                np.save(staged / PAIR_ROWS, pair_rows)

                mz_mm = np.lib.format.open_memmap(
                    staged / PREDICTED_MZ, mode="w+", dtype=np.float32, shape=(n_wanted, WIDE_TOKEN_PEAKS)
                )
                h_mm = np.lib.format.open_memmap(
                    staged / PREDICTED_HEIGHT, mode="w+", dtype=np.float16, shape=(n_wanted, WIDE_TOKEN_PEAKS)
                )

                pair_nslots = mol_nslots[owners] if n_pairs else np.zeros(0, dtype=np.int8)
                if n_pairs:
                    slot_mask = np.arange(CONDITIONS)[None, :] < pair_nslots[:, None]
                    c_idx, sl_idx = np.nonzero(slot_mask)
                    s_mols = owners[c_idx]
                    s_sids = c_sids[c_idx]
                    s_clss = mol_classes[s_mols, sl_idx]
                    s_qidx = mol_qidx[s_mols, sl_idx].astype(np.int64)
                    s_prow = pair_rows[s_sids, s_clss].astype(np.int64)
                    s_flat = (c_idx * CONDITIONS + sl_idx).astype(np.int64)
                    prow_order = np.argsort(s_prow, kind="stable")
                    s_prow_sorted = s_prow[prow_order]
                    prow_bounds = np.searchsorted(s_prow_sorted, np.arange(n_wanted + 1))
                else:
                    s_qidx = np.zeros(0, dtype=np.int64)
                    s_flat = np.zeros(0, dtype=np.int64)
                    prow_order = np.zeros(0, dtype=np.int64)
                    prow_bounds = np.zeros(n_wanted + 1, dtype=np.int64)

                slot_feats = np.empty((n_pairs, CONDITIONS, n_stats), dtype=np.float32)
                if n_pairs:
                    slot_feats[:] = absent_vec
                slot_feats_flat = slot_feats.reshape(-1, n_stats)

                st_smiles = st_df["smiles"].to_list()
                p_smiles = [st_smiles[int(s)] for s in p_sids.tolist()]
                global_smiles_set.update(p_smiles)
                smiles_to_pairs: dict[str, list[tuple[int, int]]] = {}
                for row_i, (smi, cl) in enumerate(zip(p_smiles, p_clss.tolist(), strict=True)):
                    smiles_to_pairs.setdefault(smi, []).append((row_i, cl))

                unit_meta.append(
                    {
                        "staged": staged,
                        "wt_dir": wt_dir,
                        "cands_df": cands_df,
                        "pair_nslots": pair_nslots,
                        "mz_mm": mz_mm,
                        "h_mm": h_mm,
                        "s_qidx": s_qidx,
                        "s_flat": s_flat,
                        "prow_order": prow_order,
                        "prow_bounds": prow_bounds,
                        "slot_feats": slot_feats,
                        "slot_feats_flat": slot_feats_flat,
                        "smiles_to_pairs": smiles_to_pairs,
                        "p_sids": p_sids,
                        "p_clss": p_clss,
                        "failed_prs": [],
                    }
                )

            all_texts = sorted(global_smiles_set)
            atom_map: dict[str, int] = {}
            if all_texts:
                text_chunks = [all_texts[i : i + 512] for i in range(0, len(all_texts), 512)]
                for chunk_t, counts in zip(
                    text_chunks, mp_pool.map(_heavy_batch, text_chunks), strict=True
                ):
                    for t, c in zip(chunk_t, counts, strict=True):
                        atom_map[t] = c

            ordered_texts = sorted(all_texts, key=lambda t: (atom_map[t], t))
            chunks: list[list[str]] = []
            cur_chunk: list[str] = []
            cur_mem = 0
            limit_bytes = self.chunk_max_mb * 1_000_000
            for t in ordered_texts:
                n_a = max(atom_map[t], 1)
                est = n_a * n_a * 260
                if cur_chunk and (len(cur_chunk) >= self.chunk_smiles or cur_mem + est > limit_bytes):
                    chunks.append(cur_chunk)
                    cur_chunk = []
                    cur_mem = 0
                cur_chunk.append(t)
                cur_mem += est
            if cur_chunk:
                chunks.append(cur_chunk)
            index_s = time.perf_counter() - t_idx0

            adduct_names = tuple(GLACIER_ADDUCTS)
            inst_names = tuple(INSTRUMENTS)

            feat_s = 0.0
            gpu_s = 0.0
            total_pairs_run = 0
            next_feat_fut = (
                mp_pool.map_async(
                    _featurize_batch,
                    [chunks[0][i : i + 128] for i in range(0, len(chunks[0]), 128)],
                )
                if chunks
                else None
            )
            last_unit = 0

            for ci, chunk_texts in enumerate(chunks):
                t_f0 = time.perf_counter()
                feat_res = next_feat_fut.get()
                next_feat_fut = (
                    mp_pool.map_async(
                        _featurize_batch,
                        [
                            chunks[ci + 1][i : i + 128]
                            for i in range(0, len(chunks[ci + 1]), 128)
                        ],
                    )
                    if ci + 1 < len(chunks)
                    else None
                )
                feat_map: dict[str, dict] = {}
                for res in feat_res:
                    for smi, feat in res:
                        if feat is not None:
                            feat_map[smi] = _feat_to_torch(feat)
                feat_s += time.perf_counter() - t_f0

                t_g0 = time.perf_counter()
                for u, meta in enumerate(unit_meta):
                    s2p = meta["smiles_to_pairs"]
                    valid_items: list[tuple[int, int, str, int]] = []
                    for smi in chunk_texts:
                        pairs_list = s2p.get(smi)
                        if not pairs_list:
                            continue
                        if smi not in feat_map:
                            meta["failed_prs"].extend(pr for pr, _ in pairs_list)
                            continue
                        sz = atom_map[smi]
                        for pr, cl in pairs_list:
                            valid_items.append((sz, pr, smi, cl))
                    if not valid_items:
                        continue
                    valid_items.sort(key=lambda x: (x[0], x[2], x[3], x[1]))
                    total_pairs_run += len(valid_items)

                    if last_unit != u:
                        state_u = unit_states[u]
                        for rep, _ in model_replicas:
                            rep.load_state_dict(state_u)
                        last_unit = u

                    batch_groups = [
                        valid_items[i : i + self.batch_pairs]
                        for i in range(0, len(valid_items), self.batch_pairs)
                    ]
                    inboxes = [queue.Queue(maxsize=4) for _ in range(n_gpus)]
                    write_lock = threading.Lock()
                    mz_mm = meta["mz_mm"]
                    h_mm = meta["h_mm"]
                    s_qidx = meta["s_qidx"]
                    s_flat = meta["s_flat"]
                    prow_order = meta["prow_order"]
                    prow_bounds = meta["prow_bounds"]
                    slot_feats_flat = meta["slot_feats_flat"]

                    def collate_group(grp: list[tuple[int, int, str, int]], fm=feat_map):
                        unique_items = [fm[x[2]] for x in grp]
                        energies_g = [e for _ in grp for e in WIDE_ENERGIES]
                        adducts_g = [
                            adduct_names[x[3] // len(inst_names)]
                            for x in grp
                            for _ in WIDE_ENERGIES
                        ]
                        insts_g = [
                            inst_names[x[3] % len(inst_names)]
                            for x in grp
                            for _ in WIDE_ENERGIES
                        ]
                        pr_arr = np.array([x[1] for x in grp], dtype=np.int64)
                        return pr_arr, conditioned_collate_repeated(
                            unique_items,
                            energies_g,
                            adducts_g,
                            insts_g,
                            len(WIDE_ENERGIES),
                        ), grp

                    def gpu_worker(
                        rep: ConditionedGlacier,
                        target_dev: torch.device,
                        inbox: queue.Queue,
                        pb=prow_bounds,
                        po=prow_order,
                        sq=s_qidx,
                        sf=s_flat,
                        wl=write_lock,
                        mzm=mz_mm,
                        hm=h_mm,
                        sff=slot_feats_flat,
                        failed_prs=meta["failed_prs"],
                        cg=collate_group,
                    ):
                        if target_dev.type == "cuda":
                            torch.cuda.set_device(target_dev)
                        qm_d, qh_d, ql_d = q_devs[target_dev]
                        tcols_d = token_cols_devs[target_dev]
                        while (item := inbox.get()) is not None:
                            pr_arr, cpu_batch, grp = item
                            n_p = len(pr_arr)
                            bad_rows: set[int] = set()
                            try:
                                mzs_t, h_t = rep.predict_tensors(
                                    batch_to(cpu_batch, target_dev),
                                    amp_dtype=cast_dtype,
                                    slot_amp_dtype=slot_dtype,
                                    emb_amp_dtype=emb_dtype,
                                )
                                top_mz, top_h = _strongest_gpu(mzs_t, h_t, WIDE_EACH)
                                mz_300 = top_mz.reshape(n_p, WIDE_PEAKS).float()
                                h_300_f16 = top_h.reshape(n_p, WIDE_PEAKS).to(torch.float16)
                            except ValueError:
                                mz_300 = torch.zeros((n_p, WIDE_PEAKS), dtype=torch.float32, device=target_dev)
                                h_300_f16 = torch.zeros((n_p, WIDE_PEAKS), dtype=torch.float16, device=target_dev)
                                for b_j, entry in enumerate(grp):
                                    _, s_batch, _ = cg([entry])
                                    try:
                                        sm, sh = rep.predict_tensors(
                                            batch_to(s_batch, target_dev),
                                            amp_dtype=cast_dtype,
                                            slot_amp_dtype=slot_dtype,
                                            emb_amp_dtype=emb_dtype,
                                        )
                                        tmz, th = _strongest_gpu(sm, sh, WIDE_EACH)
                                        mz_300[b_j] = tmz.reshape(WIDE_PEAKS).float()
                                        h_300_f16[b_j] = th.reshape(WIDE_PEAKS).to(torch.float16)
                                    except ValueError:
                                        bad_rows.add(b_j)
                                        with wl:
                                            failed_prs.append(entry[1])

                            mz_tok = mz_300[:, tcols_d].cpu().numpy()
                            h_tok = h_300_f16[:, tcols_d].cpu().numpy()

                            b_idxs = []
                            q_idxs = []
                            f_idxs = []
                            for b_i, pr in enumerate(pr_arr.tolist()):
                                if b_i in bad_rows:
                                    continue
                                lo = pb[pr]
                                hi = pb[pr + 1]
                                if hi > lo:
                                    pos = po[lo:hi]
                                    b_idxs.append(np.full(hi - lo, b_i, dtype=np.int64))
                                    q_idxs.append(sq[pos])
                                    f_idxs.append(sf[pos])
                            f_all = None
                            out_stats = None
                            if f_idxs:
                                b_all = np.concatenate(b_idxs)
                                q_all = np.concatenate(q_idxs)
                                f_all = np.concatenate(f_idxs)
                                out_stats = np.empty((len(f_all), n_stats), dtype=np.float32)
                                for s0 in range(0, len(f_all), 4096):
                                    s1 = min(s0 + 4096, len(f_all))
                                    bi_t = torch.from_numpy(b_all[s0:s1]).to(target_dev)
                                    qi_t = torch.from_numpy(q_all[s0:s1]).to(target_dev)
                                    out_stats[s0:s1] = (
                                        condition_features_gpu(
                                            qm_d[qi_t],
                                            qh_d[qi_t],
                                            ql_d[qi_t],
                                            mz_300[bi_t],
                                            h_300_f16[bi_t],
                                        )
                                        .cpu()
                                        .numpy()
                                    )
                            with wl:
                                mzm[pr_arr] = mz_tok
                                hm[pr_arr] = h_tok
                                if f_all is not None:
                                    sff[f_all] = out_stats

                    with (
                        ThreadPoolExecutor(max_workers=2) as collator,
                        ThreadPoolExecutor(max_workers=n_gpus) as gpu_exec,
                    ):
                        gpu_futs = [
                            gpu_exec.submit(gpu_worker, rep, target_dev, inbox)
                            for (rep, target_dev), inbox in zip(
                                model_replicas, inboxes, strict=True
                            )
                        ]
                        pending: deque = deque()
                        it_grp = iter(batch_groups)
                        for _ in range(min(16, len(batch_groups))):
                            pending.append(collator.submit(collate_group, next(it_grp)))
                        try:
                            step_i = 0
                            while pending:
                                cfut = pending.popleft()
                                for nxt in it_grp:
                                    pending.append(collator.submit(collate_group, nxt))
                                    break
                                slot = step_i % n_gpus
                                if not handed(inboxes[slot], cfut.result(), gpu_futs[slot]):
                                    break
                                step_i += 1
                        finally:
                            for inbox, gfut in zip(inboxes, gpu_futs, strict=True):
                                handed(inbox, None, gfut)
                        for gfut in gpu_futs:
                            gfut.result()

                gpu_s += time.perf_counter() - t_g0
                del feat_map
                gc.collect()

            t_w0 = time.perf_counter()
            for u, meta in enumerate(unit_meta):
                meta["mz_mm"].flush()
                meta["h_mm"].flush()
                del meta["mz_mm"], meta["h_mm"]
                if meta["failed_prs"]:
                    pr_tbl = np.load(meta["staged"] / PAIR_ROWS)
                    failed = np.asarray(meta["failed_prs"], dtype=np.int64)
                    pr_tbl[meta["p_sids"][failed], meta["p_clss"][failed]] = -1
                    np.save(meta["staged"] / PAIR_ROWS, pr_tbl)
                meta["staged"].rename(meta["wt_dir"])

                cands_df = meta["cands_df"]
                pair_nslots = meta["pair_nslots"]
                slot_feats = meta["slot_feats"]
                features = np.zeros((cands_df.height, WIDE_MATCH_WIDTH), dtype=np.float32)
                for k_sl in range(1, CONDITIONS + 1):
                    mask = pair_nslots == k_sl
                    if mask.any():
                        sub = slot_feats[mask, :k_sl, :]
                        features[mask] = np.concatenate(
                            [sub.mean(axis=1), sub.max(axis=1)], axis=1
                        )
                out_df = cands_df.with_columns(
                    pl.Series(col, features[:, idx])
                    for idx, col in enumerate(WIDE_MATCH_COLUMNS)
                )
                out_df.write_parquet(self.works[u] / PACKS / PACK / WIDE_MATCH_FILE)
            write_s = time.perf_counter() - t_w0

        timings = {
            "units": n_units,
            "unique_smiles": len(all_texts),
            "chunks": len(chunks),
            "pairs_predicted": total_pairs_run,
            "amp_dtype": self.amp_dtype,
            "slot_amp_dtype": self.slot_amp_dtype,
            "emb_amp_dtype": self.emb_amp_dtype,
            "index_s": round(index_s, 2),
            "featurize_s": round(feat_s, 2),
            "gpu_s": round(gpu_s, 2),
            "write_s": round(write_s, 2),
            "total": round(time.perf_counter() - t0, 2),
            "peak_rss_gib": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2
            ),
        }
        print(json.dumps(timings), flush=True)


if __name__ == "__main__":
    CliApp.run(FastGlacierCLI)
