import json
import math
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.chemistry import ADDUCT_SHIFTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.formulas import EXACT_MASSES, KEY_WIDTHS
from enveda_casmi.mist.annotation import ADDUCTS as MIST_ADDUCTS
from enveda_casmi.mist.annotation import (
    CANDIDATE_PEAKS,
    ION_MASSES,
    PPM,
    PPM_FLOOR_MZ,
    prepared_peaks,
    subformula_table,
)
from enveda_casmi.mist.model import Mist
from enveda_casmi.modeling.formula_chain import mass_log_prob_np
from enveda_casmi.provenance import write_manifest

torch._dynamo.config.cache_size_limit = 64
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True

MH_INDEX = MIST_ADDUCTS.index("[M+H]+")
MH_SHIFT = ADDUCT_SHIFTS["[M+H]+"]
MH_ION_MASS = ION_MASSES[MH_INDEX]
MIN_PEAKS = 5
TOLERANCE_PPM = 10.0
PRIOR_POOL_WEIGHT = 0.900
PRIOR_MASS_WEIGHT = 1.171
SCORE_WEIGHTS = (12.495, 276.252, -39.359, 0.900, 1.171)
BUCKETS = (2, 4, 7, 11, 16, 21)
SUBCHUNK_SPECS = 10_000
MIX_SLICE = 4096
RULE_VERSION = 1

_POOL_STATE: dict = {}


class LabelGemsMistCLI(CLISettings):
    model_config = describe(
        "Label GeMS-A spectra with MIST confidence-weighted fingerprint mixtures "
        "and formula posteriors over pool candidates within 10 ppm for [M+H]+; "
        "writes row-aligned memmaps (bit_indices, bit_probs, formula_indices, "
        "formula_weights) plus pool_formulas and supports chunk-level resume"
    )

    gems: Path = Field(
        default=Path("data/prepared/gems-a"), description="Prepared GeMS-A directory"
    )
    mist: Path = Field(
        default=Path("data/external/mist/mist_msg_aug.ckpt"),
        description="Released MassSpecGym MIST checkpoint",
    )
    pool_keys: Path = Field(
        default=Path("outputs/kaggle/glacier-rerank-v15/dataset/pool_keys.npy"),
        description="Pool structure formula keys",
    )
    output: Path = Field(description="Output directory for teacher labels")
    candidates: int = Field(default=6, description="Max pool formulas per spectrum")
    max_fragments: int = Field(
        default=20, description="Max annotated fragment peaks per pair"
    )
    top_bits: int = Field(
        default=128, description="Top fingerprint bits stored per spectrum"
    )
    chunk_size: int = Field(
        default=250_000, description="Spectra processed per sequential chunk"
    )
    batch_size: int = Field(default=2048, description="MIST GPU batch size")
    workers: int = Field(default=24, description="CPU annotation worker processes")
    limit: int | None = Field(
        default=None, description="Stop after this many spectra (profiling)"
    )
    resume: bool = Field(
        default=False, description="Resume an interrupted run in output"
    )

    def cli_cmd(self) -> None:
        run(self)


def load_pool_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = np.load(path, mmap_mode="r")
    unique, counts = np.unique(keys, return_counts=True)
    valid = (unique >= 0) & (unique < int(np.prod(KEY_WIDTHS)))
    unique, counts = unique[valid], counts[valid]
    remainder = unique.copy()
    formulas = np.empty((len(unique), 10), dtype=np.uint8)
    for index in range(10):
        formulas[:, index] = remainder % KEY_WIDTHS[index]
        remainder //= KEY_WIDTHS[index]
    masses = formulas.astype(np.float64) @ EXACT_MASSES
    order = np.argsort(masses)
    return (
        np.ascontiguousarray(masses[order]),
        np.ascontiguousarray(formulas[order]),
        np.ascontiguousarray(np.log1p(counts[order]).astype(np.float32)),
    )


def select_candidates(
    precursors: np.ndarray,
    valid_mask: np.ndarray,
    pool_masses: np.ndarray,
    pool_log_cnt: np.ndarray,
    cap_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid_specs = np.flatnonzero(valid_mask)
    if not len(valid_specs):
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float32)
        return empty_i, empty_i, empty_f, empty_f
    neutral = precursors[valid_specs].astype(np.float64) - MH_SHIFT
    tol = neutral * (TOLERANCE_PPM * 1e-6)
    lo = np.searchsorted(pool_masses, neutral - tol)
    hi = np.searchsorted(pool_masses, neutral + tol, side="right")
    counts = hi - lo
    has = np.flatnonzero(counts > 0)
    if not len(has):
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float32)
        return empty_i, empty_i, empty_f, empty_f
    lo_h, n_h = lo[has], counts[has]
    total_raw = int(n_h.sum())
    local_idx = np.repeat(has, n_h)
    spec_local = valid_specs[local_idx].astype(np.int32)
    starts = np.repeat(np.cumsum(n_h) - n_h, n_h)
    pool_idx = (np.repeat(lo_h, n_h) + np.arange(total_raw) - starts).astype(np.int32)
    err = (pool_masses[pool_idx] - neutral[local_idx]) / neutral[local_idx] * 1e6
    log_pool = pool_log_cnt[pool_idx]
    mass_lp = mass_log_prob_np(err).astype(np.float32)
    big = n_h > cap_k
    if big.any():
        prior = PRIOR_POOL_WEIGHT * log_pool + PRIOR_MASS_WEIGHT * mass_lp
        g_starts = np.cumsum(np.r_[0, n_h])
        keep = np.ones(total_raw, dtype=bool)
        for group in np.flatnonzero(big):
            a, b = g_starts[group], g_starts[group + 1]
            drop = (b - a) - cap_k
            keep[a + np.argpartition(prior[a:b], drop)[:drop]] = False
        return spec_local[keep], pool_idx[keep], log_pool[keep], mass_lp[keep]
    return spec_local, pool_idx, log_pool, mass_lp


def _annotate_task(args: tuple) -> None:
    slot, lo_g, hi_g, unique_fidx, g_starts, sorted_specs = args
    state = _POOL_STATE
    pool_forms = state["pool_forms"]
    max_frags = state["max_frags"]
    peak_mzs = state["peak_mzs"][slot]
    peak_heights = state["peak_heights"][slot]
    tokens = state["tokens"][slot]
    intens = state["intens"][slot]
    matched_counts = state["matched_counts"][slot]

    for gi in range(lo_g, hi_g):
        a = int(g_starts[gi])
        b = int(g_starts[gi + 1])
        formula = pool_forms[int(unique_fidx[gi])]
        sub_masses, sub_forms = subformula_table(formula.astype(np.int16).tobytes())
        tokens[a:b] = 0
        intens[a:b] = 0.0
        tokens[a:b, 0] = formula
        intens[a:b, 0] = 1.0
        if not len(sub_masses):
            matched_counts[a:b] = 0
            continue
        sp = sorted_specs[a:b]
        mzs = peak_mzs[sp]
        hts = peak_heights[sp]
        targets = mzs - MH_ION_MASS
        place = np.searchsorted(sub_masses, targets).clip(1, len(sub_masses) - 1)
        nearest = np.where(
            targets - sub_masses[place - 1] <= sub_masses[place] - targets,
            place - 1,
            place,
        )
        matched = (
            np.abs(targets - sub_masses[nearest]) / np.maximum(mzs, PPM_FLOOR_MZ) * 1e6
            < PPM
        ) & (hts > 0)
        places = np.cumsum(matched, axis=1)
        chosen = matched & (places <= max_frags)
        rows, cols = np.nonzero(chosen)
        if len(rows):
            pos = places[rows, cols]
            tokens[a + rows, pos] = sub_forms[nearest[rows, cols]]
            intens[a + rows, pos] = hts[rows, cols]
        matched_counts[a:b] = np.minimum(places[:, -1], max_frags)


class FastMistFP16(torch.nn.Module):
    def __init__(self, mist: Mist):
        super().__init__()
        self.mist = mist
        self.heads = mist.layers[0].heads
        self.hidden = mist.layers[0].in_proj.in_features
        self.width = self.hidden // self.heads
        self.scale = 1.0 / math.sqrt(self.width)

    def forward(
        self,
        forms: torch.Tensor,
        intensities: torch.Tensor,
        adducts: torch.Tensor,
        pairs_bh: torch.Tensor,
    ) -> torch.Tensor:
        batch, length = forms.shape[:2]
        heads, width = self.heads, self.width
        dtype = pairs_bh.dtype
        positions = torch.arange(length, device=forms.device)
        padding = intensities <= 0
        kinds = (positions == 0).long().expand(batch, -1)
        inputs = torch.cat(
            [
                self.mist.embed_counts(forms).to(dtype),
                intensities.unsqueeze(-1).to(dtype),
            ],
            dim=-1,
        )
        first = self.mist.tokens.input_layer(inputs) + self.mist.kinds(kinds)
        first = first + self.mist.adducts(adducts)[:, None]
        values = F.relu(first)
        values = F.relu(self.mist.tokens.middle_layer(values))

        pad_mask = padding[:, None, None, :]
        for index, layer in enumerate(self.mist.layers):
            rows = 1 if index == len(self.mist.layers) - 1 else length
            q, k, v = layer.in_proj(values).chunk(3, dim=-1)
            q = q[:, :rows].view(batch, rows, heads, width).transpose(1, 2) * self.scale
            k = k.view(batch, length, heads, width).transpose(1, 2)
            v = v.view(batch, length, heads, width).transpose(1, 2)
            qu = q + layer.bias_u[None, :, None, :]
            qv = q + layer.bias_v[None, :, None, :]
            s1 = torch.matmul(qu, k.transpose(-1, -2))
            s2 = (qv.unsqueeze(-2) * pairs_bh[:, :, :rows]).sum(dim=-1)
            scores = (s1 + s2).masked_fill(pad_mask, float("-inf"))
            attn = scores.softmax(dim=-1, dtype=torch.float32).to(dtype)
            mixed = (
                torch.matmul(attn, v).transpose(1, 2).reshape(batch, rows, self.hidden)
            )
            mixed = layer.out_proj(mixed)
            values = layer.norm1(values[:, :rows] + mixed)
            feed = layer.linear2(F.relu(layer.linear1(values)))
            values = layer.norm2(values + feed)

        return self.mist.predicted(values[:, 0])[-1]


def sparse_pairs_bh(
    mist: Mist,
    forms: torch.Tensor,
    intensities: torch.Tensor,
    constant: torch.Tensor,
    triu: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    batch, length = forms.shape[:2]
    heads = mist.layers[0].heads
    width = mist.layers[0].in_proj.in_features // heads
    dtype = constant.dtype
    padding = intensities <= 0
    signed = forms.short()
    first, second = triu
    differences = signed[:, first] - signed[:, second]
    nested = (differences >= 0).all(-1) | (differences <= 0).all(-1)
    used = nested & ~padding[:, first] & ~padding[:, second]
    rows, slots = used.nonzero(as_tuple=True)
    out = constant.view(1, 1, 1, -1).expand(batch, length, length, -1).clone()
    if len(rows):
        emb = mist.embed_counts(differences[rows, slots].abs()).to(dtype)
        computed = mist.pairs(emb)
        f_idx = first[slots]
        s_idx = second[slots]
        out[rows, f_idx, s_idx] = computed
        out[rows, s_idx, f_idx] = computed
    return out.view(batch, length, length, heads, width).permute(0, 3, 1, 2, 4).contiguous()


def gpu_telemetry() -> str:
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def run(cli: LabelGemsMistCLI) -> None:
    pool_masses, pool_forms, pool_log_cnt = load_pool_table(cli.pool_keys)
    gems_counts = np.load(cli.gems / "counts.npy", mmap_mode="r")
    gems_precursors = np.load(cli.gems / "precursors.npy", mmap_mode="r")
    gems_mzs = np.load(cli.gems / "mzs.npy", mmap_mode="r")
    gems_intensities = np.load(cli.gems / "intensities.npy", mmap_mode="r")
    total_spectra = len(gems_counts) if cli.limit is None else min(cli.limit, len(gems_counts))

    progress_path = cli.output / "progress.json"
    if cli.resume:
        progress = json.loads(progress_path.read_text())
        start_row = int(progress["completed"])
        mode = "r+"
    else:
        cli.output.mkdir(parents=True, exist_ok=False)
        np.save(cli.output / "pool_formulas.npy", pool_forms)
        np.save(cli.output / "pool_masses.npy", pool_masses)
        np.save(cli.output / "pool_log_counts.npy", pool_log_cnt)
        start_row = 0
        mode = "w+"

    out_bit_idx = np.lib.format.open_memmap(
        cli.output / "bit_indices.npy", mode, np.uint16, (total_spectra, cli.top_bits)
    )
    out_bit_prob = np.lib.format.open_memmap(
        cli.output / "bit_probs.npy", mode, np.uint8, (total_spectra, cli.top_bits)
    )
    out_form_idx = np.lib.format.open_memmap(
        cli.output / "formula_indices.npy",
        mode,
        np.int32,
        (total_spectra, cli.candidates),
    )
    out_form_wt = np.lib.format.open_memmap(
        cli.output / "formula_weights.npy",
        mode,
        np.float16,
        (total_spectra, cli.candidates),
    )

    max_pairs = cli.chunk_size * cli.candidates
    width = cli.max_fragments + 1
    shms = []
    pool = None
    executor = None
    producer_future = None
    stop = Event()
    try:
        peak_mzs_slots, peak_heights_slots, tokens_slots, intens_slots, matched_slots = (
            [],
            [],
            [],
            [],
            [],
        )
        for _ in range(2):
            for shape, dtype, target in (
                ((cli.chunk_size, CANDIDATE_PEAKS), np.float64, peak_mzs_slots),
                ((cli.chunk_size, CANDIDATE_PEAKS), np.float64, peak_heights_slots),
                ((max_pairs, width, 10), np.uint8, tokens_slots),
                ((max_pairs, width), np.float16, intens_slots),
                ((max_pairs,), np.uint8, matched_slots),
            ):
                shm = shared_memory.SharedMemory(
                    create=True, size=int(np.prod(shape)) * np.dtype(dtype).itemsize
                )
                shms.append(shm)
                target.append(np.ndarray(shape, dtype=dtype, buffer=shm.buf))

        _POOL_STATE.clear()
        _POOL_STATE.update(
            pool_forms=pool_forms,
            max_frags=cli.max_fragments,
            peak_mzs=peak_mzs_slots,
            peak_heights=peak_heights_slots,
            tokens=tokens_slots,
            intens=intens_slots,
            matched_counts=matched_slots,
        )
        pool = multiprocessing.get_context("fork").Pool(cli.workers)

        device = torch.device("cuda")
        mist = Mist.released(cli.mist, device).eval().half()
        core = FastMistFP16(mist).eval()
        compiled = torch.compile(core, dynamic=False)
        buckets = tuple(b for b in BUCKETS if b <= width)
        if buckets[-1] < width:
            buckets = (*buckets, width)
        trius = {length: torch.triu_indices(length, length, 1, device=device) for length in buckets}
        adduct_batch = torch.full((cli.batch_size,), MH_INDEX, dtype=torch.long, device=device)

        t_warm = time.perf_counter()
        with torch.inference_mode():
            const_h = mist.pairs(
                mist.embed_counts(torch.zeros((1, 10), dtype=torch.uint8, device=device)).half()
            ).squeeze(0)
            for length in buckets:
                ft = torch.zeros((cli.batch_size, length, 10), dtype=torch.uint8, device=device)
                it = torch.zeros((cli.batch_size, length), dtype=torch.float16, device=device)
                it[:, 0] = 1.0
                pbh = sparse_pairs_bh(mist, ft, it, const_h, trius[length])
                _ = compiled(ft, it, adduct_batch, pbh)
            torch.cuda.synchronize()
        print(f"Compiled {len(buckets)} MIST buckets in {time.perf_counter() - t_warm:.1f}s", flush=True)

        ready_q: Queue = Queue(maxsize=1)
        free_q: Queue = Queue(maxsize=2)
        free_q.put(0)
        free_q.put(1)

        def producer() -> None:
            try:
                for c_start in range(start_row, total_spectra, cli.chunk_size):
                    c_end = min(c_start + cli.chunk_size, total_spectra)
                    c_len = c_end - c_start
                    slot = free_q.get()
                    if stop.is_set():
                        break
                    t_c0 = time.perf_counter()
                    counts_c = np.array(gems_counts[c_start:c_end])
                    prec_c = np.array(gems_precursors[c_start:c_end])
                    mzs_c = np.array(gems_mzs[c_start:c_end])
                    int_c = np.array(gems_intensities[c_start:c_end])
                    pm, ph = prepared_peaks(mzs_c, int_c, counts_c, prec_c)
                    peak_mzs_slots[slot][:c_len] = pm
                    peak_heights_slots[slot][:c_len] = ph
                    spec_local, pool_idx, log_pool, mass_lp = select_candidates(
                        prec_c,
                        counts_c >= MIN_PEAKS,
                        pool_masses,
                        pool_log_cnt,
                        cli.candidates,
                    )
                    n_pairs = len(spec_local)
                    if n_pairs:
                        order = np.argsort(pool_idx, kind="stable")
                        sorted_fidx = pool_idx[order]
                        sorted_specs = spec_local[order]
                        sorted_lp = log_pool[order]
                        sorted_mlp = mass_lp[order]
                        unique_fidx, g_counts = np.unique(sorted_fidx, return_counts=True)
                        g_starts = np.cumsum(np.r_[0, g_counts])
                        n_tasks = min(len(unique_fidx), cli.workers * 4)
                        edges = np.linspace(0, len(unique_fidx), n_tasks + 1, dtype=np.int64)
                        tasks = [
                            (
                                slot,
                                int(edges[i]),
                                int(edges[i + 1]),
                                unique_fidx,
                                g_starts,
                                sorted_specs,
                            )
                            for i in range(n_tasks)
                            if edges[i] < edges[i + 1]
                        ]
                        pool.map(_annotate_task, tasks)
                    else:
                        sorted_fidx = np.empty(0, dtype=np.int32)
                        sorted_specs = np.empty(0, dtype=np.int32)
                        sorted_lp = np.empty(0, dtype=np.float32)
                        sorted_mlp = np.empty(0, dtype=np.float32)
                    ready_q.put(
                        (
                            slot,
                            c_start,
                            c_end,
                            sorted_specs,
                            sorted_fidx,
                            sorted_lp,
                            sorted_mlp,
                            time.perf_counter() - t_c0,
                        )
                    )
            finally:
                ready_q.put(None)

        executor = ThreadPoolExecutor(max_workers=1)
        producer_future = executor.submit(producer)

        w_t64, w_cf, w_ne, w_lp, w_mlp = SCORE_WEIGHTS
        t_run = time.perf_counter()
        done_specs_run = 0
        done_pairs_run = 0
        pin_ft = torch.empty((cli.batch_size, width, 10), dtype=torch.uint8, pin_memory=True)
        pin_it = torch.empty((cli.batch_size, width), dtype=torch.float16, pin_memory=True)

        while True:
            item = ready_q.get()
            if item is None:
                break
            (
                slot,
                c_start,
                c_end,
                sorted_specs,
                sorted_fidx,
                sorted_lp,
                sorted_mlp,
                cpu_s,
            ) = item
            c_len = c_end - c_start
            n_pairs = len(sorted_specs)
            t_g0 = time.perf_counter()
            live_gpu = ""

            chunk_bit_idx = np.zeros((c_len, cli.top_bits), dtype=np.uint16)
            chunk_bit_prob = np.zeros((c_len, cli.top_bits), dtype=np.uint8)
            chunk_form_idx = np.full((c_len, cli.candidates), -1, dtype=np.int32)
            chunk_form_wt = np.zeros((c_len, cli.candidates), dtype=np.float16)

            if n_pairs:
                tok_buf = tokens_slots[slot][:n_pairs]
                int_buf = intens_slots[slot][:n_pairs]
                cnt_buf = matched_slots[slot][:n_pairs]

                spec_order = np.argsort(sorted_specs, kind="stable")
                specs_by_s = sorted_specs[spec_order]
                sub_edges = np.searchsorted(
                    specs_by_s, np.arange(0, c_len + SUBCHUNK_SPECS, SUBCHUNK_SPECS)
                )
                mid_sub = (len(sub_edges) - 1) // 2

                with torch.inference_mode():
                    for sub_i in range(len(sub_edges) - 1):
                        pa, pb = int(sub_edges[sub_i]), int(sub_edges[sub_i + 1])
                        if pb <= pa:
                            continue
                        sub_src = spec_order[pa:pb]
                        sub_len = len(sub_src)
                        s0 = sub_i * SUBCHUNK_SPECS
                        s1 = min(s0 + SUBCHUNK_SPECS, c_len)
                        n_sub_specs = s1 - s0

                        l_ord = np.argsort(cnt_buf[sub_src], kind="stable")
                        run_idx = sub_src[l_ord]
                        run_tok = np.ascontiguousarray(tok_buf[run_idx])
                        run_int = np.ascontiguousarray(int_buf[run_idx])
                        run_cnts = cnt_buf[run_idx]

                        probs_gpu = torch.empty((sub_len, 4096), dtype=torch.float16, device=device)
                        scores_gpu = torch.empty(sub_len, dtype=torch.float32, device=device)

                        for off in range(0, sub_len, cli.batch_size):
                            end = min(off + cli.batch_size, sub_len)
                            actual = end - off
                            max_l = int(run_cnts[end - 1]) + 1
                            bucket_l = next(b for b in buckets if b >= max_l)
                            if actual == cli.batch_size:
                                pin_ft[:, :bucket_l].copy_(
                                    torch.from_numpy(run_tok[off:end, :bucket_l])
                                )
                                pin_it[:, :bucket_l].copy_(
                                    torch.from_numpy(run_int[off:end, :bucket_l])
                                )
                            else:
                                pin_ft[:, :bucket_l].zero_()
                                pin_it[:, :bucket_l].zero_()
                                pin_it[:, 0].fill_(1.0)
                                pin_ft[:actual, :bucket_l].copy_(
                                    torch.from_numpy(run_tok[off:end, :bucket_l])
                                )
                                pin_it[:actual, :bucket_l].copy_(
                                    torch.from_numpy(run_int[off:end, :bucket_l])
                                )
                            ft = pin_ft[:, :bucket_l].to(device, non_blocking=True)
                            it = pin_it[:, :bucket_l].to(device, non_blocking=True)
                            pbh = sparse_pairs_bh(mist, ft, it, const_h, trius[bucket_l])
                            p_out = compiled(ft, it, adduct_batch, pbh)[:actual]
                            probs_gpu[off:end] = p_out
                            pf = p_out.float()
                            t64 = pf.topk(64, dim=1).values.mean(dim=1)
                            cf = (2.0 * pf - 1.0).abs().mean(dim=1)
                            pc = pf.clamp(1e-6, 1.0 - 1e-6)
                            ne = (pc * pc.log() + (1.0 - pc) * (1.0 - pc).log()).mean(dim=1)
                            scores_gpu[off:end] = w_t64 * t64 + w_cf * cf + w_ne * ne

                        if sub_i == mid_sub:
                            live_gpu = gpu_telemetry()

                        l_ord_t = torch.from_numpy(l_ord).to(device)
                        inv_l = torch.empty(sub_len, dtype=torch.long, device=device)
                        inv_l[l_ord_t] = torch.arange(sub_len, device=device)
                        scores_by_s = scores_gpu[inv_l]
                        lp_t = torch.from_numpy(sorted_lp[sub_src]).to(device)
                        mlp_t = torch.from_numpy(sorted_mlp[sub_src]).to(device)
                        total_sc = scores_by_s + w_lp * lp_t + w_mlp * mlp_t

                        rel_specs = torch.from_numpy(specs_by_s[pa:pb] - s0).to(
                            device, dtype=torch.long
                        )
                        max_per_s = torch.full(
                            (n_sub_specs,), -1e9, dtype=torch.float32, device=device
                        )
                        max_per_s.scatter_reduce_(
                            0, rel_specs, total_sc, reduce="amax", include_self=False
                        )
                        exps = torch.exp(total_sc - max_per_s[rel_specs])
                        sum_exp = torch.zeros(n_sub_specs, dtype=torch.float32, device=device)
                        sum_exp.scatter_add_(0, rel_specs, exps)
                        weights_by_s = exps / sum_exp[rel_specs]

                        mix_gpu = torch.zeros(
                            (n_sub_specs, 4096), dtype=torch.float32, device=device
                        )
                        weights_run = weights_by_s[l_ord_t]
                        rel_run = rel_specs[l_ord_t]
                        for m0 in range(0, sub_len, MIX_SLICE):
                            m1 = min(m0 + MIX_SLICE, sub_len)
                            mix_gpu.index_add_(
                                0,
                                rel_run[m0:m1],
                                probs_gpu[m0:m1].float() * weights_run[m0:m1, None],
                            )
                        top_vals, top_ids = mix_gpu.topk(cli.top_bits, dim=1)
                        chunk_bit_idx[s0:s1] = top_ids.to(torch.uint16).cpu().numpy()
                        chunk_bit_prob[s0:s1] = (
                            (top_vals * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
                        )

                        w_cpu = weights_by_s.cpu().numpy()
                        f_cpu = sorted_fidx[sub_src]
                        s_cpu = specs_by_s[pa:pb]
                        sc_ord = np.lexsort((-w_cpu, s_cpu))
                        s_ord = s_cpu[sc_ord]
                        f_ord = f_cpu[sc_ord]
                        w_ord = w_cpu[sc_ord]
                        _, s_first, s_cnt = np.unique(
                            s_ord, return_index=True, return_counts=True
                        )
                        ranks = np.arange(len(s_ord)) - np.repeat(s_first, s_cnt)
                        chunk_form_idx[s_ord, ranks] = f_ord
                        chunk_form_wt[s_ord, ranks] = w_ord.astype(np.float16)

                        del probs_gpu, mix_gpu

            out_bit_idx[c_start:c_end] = chunk_bit_idx
            out_bit_prob[c_start:c_end] = chunk_bit_prob
            out_form_idx[c_start:c_end] = chunk_form_idx
            out_form_wt[c_start:c_end] = chunk_form_wt
            out_bit_idx.flush()
            out_bit_prob.flush()
            out_form_idx.flush()
            out_form_wt.flush()
            progress_temp = progress_path.with_suffix(".json.tmp")
            progress_temp.write_text(
                json.dumps({"completed": c_end, "total": total_spectra})
            )
            os.replace(progress_temp, progress_path)
            free_q.put(slot)

            gpu_s = time.perf_counter() - t_g0
            done_specs_run += c_len
            done_pairs_run += n_pairs
            elapsed = time.perf_counter() - t_run
            spec_rate = done_specs_run / elapsed
            pair_rate = done_pairs_run / elapsed
            eta_h = (total_spectra - c_end) / max(spec_rate, 1e-6) / 3600.0
            print(
                f"[{c_end:,}/{total_spectra:,}] cpu={cpu_s:.1f}s gpu={gpu_s:.1f}s | "
                f"{pair_rate:,.0f} pairs/s ({spec_rate:,.0f} specs/s) | "
                f"ETA={eta_h:.2f}h | GPU: {live_gpu or gpu_telemetry()}",
                flush=True,
            )

        producer_future.result()
        executor.shutdown(wait=True)

        write_manifest(
            cli.output,
            "gems-mist-labels",
            {
                "spectra": total_spectra,
                "candidates": cli.candidates,
                "max_fragments": cli.max_fragments,
                "top_bits": cli.top_bits,
                "tolerance_ppm": TOLERANCE_PPM,
                "score_weights": list(SCORE_WEIGHTS),
                "mist_checkpoint": str(cli.mist.resolve()),
            },
            [str(cli.gems.resolve()), str(cli.mist.resolve()), str(cli.pool_keys.resolve())],
            RULE_VERSION,
        )
    finally:
        if executor is not None:
            stop.set()
            while producer_future is not None and not producer_future.done():
                try:
                    ready_q.get(timeout=0.1)
                except Empty:
                    pass
                try:
                    free_q.put_nowait(0)
                except Full:
                    pass
            executor.shutdown(wait=True)
        if pool is not None:
            pool.close()
            pool.join()
        _POOL_STATE.clear()
        for shm in shms:
            shm.close()
            shm.unlink()


if __name__ == "__main__":
    CliApp.run(LabelGemsMistCLI)
