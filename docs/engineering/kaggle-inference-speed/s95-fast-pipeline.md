# S95 fast five-unit inference pipeline

End-to-end optimisation of the five-unit S95 submission pipeline (`casmi-inference-ranker-wt-blind-inner-five-rrf`) on `casmi-pseudo-hidden-400` (400 molecules × 5 units, class-2 world) cuts real Kaggle `2 × Tesla T4` wall time from ~220 min (extrapolated from the unmodified 20-molecule unit-0 reference) to **46.86 min (`2,811.62 s`, ~4.7× faster)** in `fp16` mode and **59.20 min (`3,552.01 s`, ~3.7× faster)** in pure `fp32` mode, with **398/400 (99.50%)** 5-unit RRF Top-1 agreement and **16.6–18.6 GiB** minimum free host RAM.

## Summary benchmark results

All Kaggle benchmarks run on `NvidiaTeslaT4` (`2 × T4`, ~29.5 GiB host RAM, internet disabled) over `casmi-pseudo-hidden-400` (400 molecules, 5 units, 25 inner ranker checkpoints):

| Configuration | Total | `fast_joint` | `fast_prep` | `fast_glacier` | `fast_score` | Min Free RAM | 5u Top-1 Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| S95 unmodified (`ref-20mol-u0.json`, 20 mol × 1 unit) | 524.7 s | 259.6 s | — | — | — | — | baseline (~220m projected 400m×5u) |
| **`v2` (`fp32/fp16/fp16` GLACIER, `fp16` Ranker)** | **2,811.6 s (46.9 m)** | 1,067.7 s | 307.2 s | 1,262.7 s | 174.1 s | 16,981 MiB | **398/400** vs `exact-v2` |
| **`exact-v2` (`fp32` GLACIER, `fp32` Ranker)** | **3,552.0 s (59.2 m)** | 1,218.7 s | 324.2 s | 1,754.0 s | 255.1 s | 19,082 MiB | reference (`0` NaNs) |
| `v1 fp16` (`fp16/bf16` GLACIER, `auto` Ranker) | 3,365.7 s (56.1 m) | 1,237.7 s | 434.2 s | 1,570.8 s | 123.0 s | 16,939 MiB | `u0` Ranker `fp16` vs `fp32`: 400/400 |

### 5-unit × 400-molecule `v2` vs `exact-v2` parity (`kaggle-v2-vs-exact-parity.json`)

Both `v2` and `exact-v2` share the identical mass-sorted `parts=2` `fast_joint` de novo inputs (`400` molecules, `0` nulls):
- **Merged 5-unit RRF:** Top-1 **398/400 (99.50%)**, Top-5 exact 339/400, Top-5 set 370/400, Top-25 set 303/400.
- **Per-unit `scored-{0..4}.parquet`:** Top-1 **397/400, 394/400, 398/400, 395/400, 395/400** across 59,579–59,733 paired candidate rows per unit; `logit_mean_abs_diff = 0.0228–0.0236`; **`0` NaNs/Infs** in both runs.

### Local RTX 3090 verification milestones

- **Baseline S95 unmodified (`400` mol Unit 0):** `460.76 s` (`joint 158.58 s`, `predict 302.18 s`).
- **40-mol × 5-unit E2E (`e2e-40mol-5u/`):** `425.42 s` vs `519.29 s` unmodified baseline, **40/40 (100.0%) Top-1 exact**, peak RSS <= `12.02 GiB`.

### Post-merge `main` Kaggle `2 × T4` visible-slice smoke verification (`SLICE = 20`, `fp16` mode)

- **`s95-fast-main-smoke/out/result/timings.json`** (`20` molecules × 5 units on `NvidiaTeslaT4`, overlaid directly from `main` `src/enveda_casmi/` and `scripts/pipeline/`, including all P0/P1 audit fixes): **`519.3 s`** total (`fast_joint 255.14 s`, `fast_prep 151.07 s`, `fast_glacier 70.03 s`, `fast_score 43.03 s`), peak RAM `14.13 GiB`, `400`-row `submission.csv` with `0` nulls, `20` rows across `scored-0..4.parquet` with `0` NaNs/Infs.
- **Isolated `bf16` GLACIER + `fp16` Ranker (`400` mol Unit 0):** **400/400 Top-1 exact**, 399/400 Top-5 order, `logit_mean_diff = 0.000386`.
- **GLACIER FP16 precision sweep (`400` mol Unit 0, `glacier-fp16-modes-local.json`):**
  - `fp32` embedding / `fp16` SlotDecoder / `fp16` intensities: **395/400 Top-1**, `0` NaNs, `logit_mean_diff = 0.03877` (selected).
  - `fp32` embedding / `fp32` SlotDecoder / `fp16` intensities: **395/400 Top-1**, `0` NaNs, `logit_mean_diff = 0.03875`.
  - `fp16` all (`fp16` embedding): drops to **392/400 Top-1**, `logit_mean_diff = 0.04685` (rejected).

## Pipeline architecture

Five-unit inference runs sequentially through four cross-unit scripts under `scripts/pipeline/` instead of 5 × 2 separate subprocesses:

1. **[`scripts/pipeline/fast_joint.py`](../../../scripts/pipeline/fast_joint.py)** — Persistent multi-unit de novo + merged encode across `parts = device_count()` spawned GPU workers:
   - Loads and compiles `GraphDenoiser` (`compile_denoiser`) once per worker, swapping weights (`_swap_joint_weights`) and `memory_embeddings` across units 0..4 without reloading Graphormer/CUDA or rebuilding `graph_pool("fork")` before CUDA init.
   - Replaces arbitrary `log2(N)` bond-matrix squaring in [`src/enveda_casmi/modeling/graph.py`](../../../src/enveda_casmi/modeling/graph.py) with fixed 4-squaring `cube` (`(1 + adj)^16`, covering diameter up to 128) and merges `joint.formula(..., return_queries=True)` with formula encode.
   - Pre-parses `novo` SMILES during `GraphReader.describe(..., packed_descriptors=True)` into `packs/joint/novo-parsed.pt`, avoiding duplicate tautomer canonicalization and Morgan hashing in `fast_prep.py` (`candidates_parse`).
   - Preserves original `all_groups` order with `pl.col("group") % parts == part` (for all `parts`) and `tight_chunks=False` (matching `joint_novo.py` de novo RNG/padding parity; previously `parts > 1` mass-sorted striping + `tight_chunks=True` shifted `probabilities` up to `0.0011` and diverged the `novo` candidate set).
   - Serializes unit checkpoint and bank-memory reads across spawned workers via `fcntl.flock` (`mem-lock-init`, `mem-lock-{u}`), cutting unit-0 cold FUSE read contention on Kaggle from `85.36 s` per worker to `4.63 s / 9.03 s`.

2. **[`scripts/pipeline/fast_prep.py`](../../../scripts/pipeline/fast_prep.py)** — Shared five-unit pool pre-ranking, zero-shot derivatives, candidate parsing, and priors:
   - Computes pool masses, pool/extra retrieval (`BitGaps` `decode_gaps_gpu` GPU decoder: 50× faster than CPU bit unpacking), and `np.searchsorted` COCONUT parent mass filtering once across all 5 units in batched float32 matmuls (`torch.set_float32_matmul_precision("high")`), avoiding redundant 8 GiB `CompactGraphs` copies ([`src/enveda_casmi/inference/retrieval.py`](../../../src/enveda_casmi/inference/retrieval.py)).
   - Streams `MemberNames` sequentially in 64 MiB chunks (`_read_member_names_seq`, sorted/deduplicated via `np.unique`), avoiding 100k+ random mmap seeks over `/kaggle/input`.
   - Unpacks candidate derivative parent fingerprints in GPU chunks (`16_384`), expands RDKit SMARTS reactions + tautomer canonicalization over the unique union across units (`spawn` pool), and parses deduplicated `novo + deriv` SMILES once (`imap_unordered`, chunk 64).
   - Evaluates depositor, adduct, and `npx_v2`/`e180_only_non_np` priors once on the five-unit unique key union (`union_keys_df`), and applies `pool_key_priors` only when `--pool-keys` is explicitly passed.
   - Uses iterative tautomer canonicalization top-up in `deriv_expand` (instead of cutting before canonicalization) and skips SMILES already cached in `novo-parsed.pt` (`imap_unordered` chunk 8).

3. **[`scripts/pipeline/fast_glacier.py`](../../../scripts/pipeline/fast_glacier.py)** + **[`src/enveda_casmi/crossencoder/wide_match_gpu.py`](../../../src/enveda_casmi/crossencoder/wide_match_gpu.py)** — Streaming union GLACIER + fused GPU wide match:
   - Single-pass SMILES featurization (`featurize_safe` in [`src/enveda_casmi/glacier/features.py`](../../../src/enveda_casmi/glacier/features.py)) overlapped asynchronously (`mp_pool.map_async` returning numpy arrays to avoid PyTorch shared-memory FD exhaustion) over the unique `(smiles, condition_class)` union across all 5 units, ordered by heavy-atom count and bounded by `chunk_max_mb=400`.
   - Deduplicates `GraphAttnBias` and edge/spatial collation across the `3` collision-energy spectra per `(smiles, condition_class)` pair (`conditioned_collate_repeated`, `attn_bias_repeat`), runs at `--batch-pairs 42` (`126` spectra/batch, matching `predict_ranker.py --glacier-batch 128` breakpoint padding), and falls back to per-pair evaluation updating `pair_rows` to `-1` if `featurize_safe` returns `None` or `predict_tensors` raises `ValueError`.
   - Bit-exact `glacier/model.py` optimizations (`0` diff verified vs unmodified `model.py` and for `3×` `GraphAttnBias` deduplication on CPU): `_dedup_rows` deduplicates `(owner, breakpoint_mask)` before `reachability`, `patterns` keeps only canonical lowest-index component representatives, and `breakpoints` evaluates `linsat_sum` only on rows matching each `wanted == k` (`k in 1..3`) slot cardinality.
   - Streams directly to memmapped 48-peak `predicted-wide-tokens/` (`_strongest_gpu`), never writing the 300-peak `predicted-wide/` store to disk, and computes `wide_0..15` (`wide_match_gpu.py`, `float64` verified `0.0` max abs diff vs CPU `wide_match.py`) on GPU before freeing chunk tensors.

4. **[`scripts/pipeline/fast_score.py`](../../../scripts/pipeline/fast_score.py)** — Multi-GPU spawned scoring, shared molecular network graph, and in-memory RRF merge:
   - Assigns units round-robin to isolated `get_context("spawn")` worker processes (`CUDA_VISIBLE_DEVICES` isolated per worker) before parent CUDA initialization, then runs `build_molecular_graph` once in the parent (`shared_graph` passed read-only to `test_network.network_lists` across all 5 units) and merges `whole_u` in memory without re-reading disk intermediates.

## Kaggle T4-specific discoveries

1. **Tesla T4 lacks hardware `bf16` Tensor Cores (`t4-v2-microbench.json`, 1,200 structures × 3 energies = 3,600 rows across `2 × T4`):**
   - `bf16` GLACIER (`bf16_slot_bf16_b21`) fell back to emulated kernels at **508.5 rows/s** (`449.1 rows/s` before `patterns`/`breakpoints` speedups).
   - Pure `fp32` (`fp32_slot_fp32_b21`) reached **622.3 rows/s** in the initial microbench (**+38.6% faster than `bf16`** with zero precision loss).
   - Keeping Graphormer `embedding` in `fp32` while running `SlotDecoder` and `intensities` in `fp16` (`fp32_slot_fp16_b21`, `batch_pairs=21`) reached **1,203.2 rows/s** (`924.0 rows/s` before `patterns`/`breakpoints`), **`2.37×` faster than `bf16`**, with `0` NaNs and `398/400` 5-unit RRF parity.

2. **GCS FUSE random seek & dual-process read bottlenecks:**
   - Random mmap indexing in `MemberNames.names()` across `/kaggle/input` took `94.10 s` in `v1`; sequential 64 MiB streaming reads (`_read_member_names_seq`) dropped `deriv_select_and_names` to **`16.60 s` (5.7× faster)**.
   - Two processes loading `unit0`'s checkpoint and `memory_embeddings.npy` concurrently contended on cold GCS FUSE streams (`85.36 s` × 2 -> `111.82 s` × 2); serializing file reads with `fcntl.flock` so one worker warms the Linux page cache cut `unit0` `memory` to **`4.63 s / 9.03 s`**.

3. **In-process multi-GPU `ThreadPoolExecutor` `cudaErrorIllegalAddress` crash:**
   - Sharing two CUDA devices via threads inside a single Python process with `expandable_segments:True` caused an asynchronous `CUDA error: an illegal memory access was encountered` when starting unit 2 in `exact_fast_score` (`fp32`). Moving multi-GPU unit scoring into isolated `get_context("spawn")` processes (before any parent CUDA context) eliminated the crash cleanly on both `v2` (`fp16`) and `exact-v2` (`fp32`).

4. **Post-benchmark P0/P1 audit hardening:**
   - A read-only adversarial audit over all overlay files found and fixed three edge-case P0 hazards after `v2`/`exact-v2` ran (plus P1 input validation & bounding fixes):
     - `fast_glacier.py` P0-1: compute `condition_class(a, i)` directly from `slots[owners[chosen], place]` instead of packed `mol_classes`, preventing `-1` / shifted class corruption if any condition slot has 0 non-zero peaks.
     - `fast_glacier.py` P0-2: dispatch via `handed(...)` inside `try ... finally` so worker exceptions cannot deadlock bounded queues.
     - `fast_prep.py` P0-3: switch `deriv_expand` and `candidates` pools to `"spawn"` (never `fork` after CUDA/Rayon/threads); keep `generation.py:graph_pool` default `"spawn"`.

## Parity & root-cause fixes (S98 fast vs original S98)

Kaggle `2 × T4` stage-swap isolation (`diag-s98-parity`, `diag-s98-stress`, `diag-s98-verify-s1`, `diag-s98-verify-s2`) identified why earlier fast S98 runs (`S114`–`S116`) diverged from unmodified `S98`:
1. **`fast_joint` `parts=2` mass-sorted striping & `tight_chunks=True`**: changed molecule batch grouping (`probabilities` shift up to `0.0011`, flipping rank-ordered candidate sets) and diverged the `novo` diffusion RNG stream. Restoring `group % parts` + `tight_chunks=False` restored exact `SLICE=10` candidate parity across all 5 units (`miss=0, extra=0` over `1,431–1,452` candidates/unit).
2. **`fast_glacier` precision (`fp32` instead of `bf16`) & `--batch-pairs 21` (`63` spectra vs `128`)**: `breakpoints()` discrete `argmax`/`topk` responds to batch padding length (`linsat_sum` over padded nodes) and `bf16` vs `fp32` numerics (`bp=21` shifted `85.6%` of `wide_tokens` pairs vs `orig`). Switching back to `bf16/bf16/fp32` at `--batch-pairs 42` (`126` spectra/batch) plus `3×` `GraphAttnBias` deduplication cut per-unit median logit drift by ~50×.

Verified 5-unit `SLICE=10` parity (`diag-s98-verify-s1` vs original `S98`) and 50 Fold-0 OOD ground-truth benchmark (`diag-s98-verify-s2`, Unit 0):
- **`exact` (`bf16/bf16/fp32` GLACIER `bp=42`, `fp32` Ranker)**: `u0..u4` median `|Δlogit| = 0.00038–0.00097` (`t25 = 24.90–25.00`), 5-unit RRF merged Top-1 `10/10` / exact Top-25 `7/10` / mean Top-25 overlap `25.00/25`; 50-OOD `MRR@25 = 0.79400` (`0.79400` unmodified), `fast_glacier = 70.8 s` wall (`48.0 s` GPU) on S1 and `62.2 s` (`40.4 s` GPU) on S2.
- **`exact_fast` (`bf16/bf16/fp32` GLACIER `bp=42`, `fp16` Ranker)**: `u0..u4` median `|Δlogit| = 0.00156–0.00193`, 5-unit RRF merged Top-1 `10/10` / exact Top-25 `7/10` / overlap `24.90/25`; 50-OOD `MRR@25 = 0.79400`; cuts `fast_score` `score_s` ~1.5–1.9× (`35.41 s -> 22.90 s` on S1, `9.33 s -> 5.00 s` on S2).
- **`fp16` (`fp16/fp16/fp32` GLACIER `bp=42`, `fp16` Ranker)**: `u0..u4` median `|Δlogit| = 0.0199–0.0230`, overlap `24.60/25`; 50-OOD `MRR@25 = 0.79333` (`-0.00067`); cuts `fast_glacier` GPU time ~2–2.8× (`48.00 s -> 17.05 s` on S1, `40.35 s -> 21.48 s` on S2).

## Generating the ready-to-submit S95 notebook

```bash
uv run --locked python -m scripts.adhoc.build_fast_s95_notebook \
  --fast-mode exact \
  --rrf-k 1.0 \
  --slice-n 20
```

- Writes `outputs/experiments/fast-inference/s95-fast-notebook/` (`inference.ipynb` + `kernel-metadata.json`), mounting the exact S95 datasets with the `tar.xz`+`base85` code overlay from `src/enveda_casmi/` and `scripts/pipeline/` in Cell 0.
- Toggle `FAST_MODE = "exact"` (`bf16` GLACIER + `fp32` Ranker), `"exact_fast"` (`bf16` GLACIER + `fp16` Ranker), or `"fp16"` (`fp16/fp16/fp32` GLACIER + `fp16` Ranker) and `RRF_K = 1.0` (S95) vs `0.0` (S98) at the top of Cell 0.
- Artifact outputs are stored locally under `outputs/experiments/fast-inference/` (`kaggle-bench/out-v2/`, `kaggle-bench/out-exact-v2/`, `kaggle-v2-vs-exact-parity.json`, `glacier-fp16-modes-local.json`, `milestone-*.json`).
