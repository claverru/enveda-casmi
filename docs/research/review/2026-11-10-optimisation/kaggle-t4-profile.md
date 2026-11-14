# Kaggle T4 prediction profile, 2026-11-10

## Answer

On one Kaggle T4, the current `predict.py` path takes **594 s** for the 400 visible-test molecules at 64 samples. With
interpreter start and imports (about 44 s) and model load (12 s), the process takes **651 s (10.9 min)**. Peak GPU
memory is **4.19 GiB allocated and 4.84 GiB reserved** of 15 GiB. The 651 s is 4.0× the 3090's 162 s wall for the same command.

The **denoiser steps take 98% of the run**: 585 s, of which about 75 s is the `torch.compile` warm-up on the first
chunk. Everything else adds up to under 12 s.

The compiled denoiser **runs on sm75 in fp16**. It makes one frame and one graph, with no recompiles over the 13 molecule
sizes (18 to 30 heavy atoms), no graph breaks and no fallback. **fp16 is the right choice**: bf16 is 4.1× slower,
because inductor skips bf16 compilation on the T4.

The hidden test fits the **9-hour limit by a wide margin** at 64 samples. It also has about 400 molecules, and
sampling cost depends on molecules × samples × size, not on the spectrum count. A realistic estimate is 11-15 min. A
deliberately pessimistic bound puts every molecule at 80 heavy atoms and gives under 2 h; see
[Hidden test extrapolation](#hidden-test-extrapolation).

## Full run stage table (fp16, 400 molecules, 1,213 spectra, 25,600 samples)

| Stage | Seconds | Notes |
|---|---:|---|
| Interpreter start, imports, exit | ≈ 44 | Subprocess wall 651 s minus in-process 607 s |
| Spectrum features and arrays | 0.24 | |
| Model build | 2.09 | |
| `model.pt` read (1.66 GB) | 5.37 | Cold dataset mount; 1.2 s on a re-read |
| `load_state_dict`, move to GPU | 0.69 | |
| fp16 bank conversion (2,539,608 × 256) | 0.05 | |
| `compile_denoiser` (wrap only, compile is lazy) | 3.29 | |
| Spectrum encoding | 2.85 | Of which kNN `EmbeddingMemory.search` 0.50, `retrieval_loss` 0.12 |
| Formula ranking and draws | 3.41 | `ranked_formulas` 3.36 (first-call cost; 0.03 on a warm pass) |
| Denoiser, first chunk (compile warm-up) | 80.9 | Dynamo `compile_inner` 70.6 s; a steady chunk of that size takes 6.1 s |
| Denoiser, the other 49 chunks | 503.7 | 512 rows × 50 steps each; 6.1 s at 18 atoms up to 15.9 s at 30 atoms |
| of which `solve_bonds` | 2.84 | Inside the chunk times |
| Chunk overhead (`sample_graphs` minus denoiser), `collect_graphs` | 2.0 | |
| RDKit pool drain | 1.40 | 4 workers (4 CPUs); reads overlap sampling, so only the tail shows |
| Ranking, validation, CSV write | 0.03 | |
| **Prediction pass total** | **594.4** | `generate` 591.5 |

Per denoiser step, a 512-sample chunk takes 122 ms at 18 atoms and 319 ms at 30 atoms. GPU 0 was 99.8% busy during
steady sampling, so the run is GPU-bound. The profiler agrees: the CPU waits in "Command Buffer Full".

The submission matches the 3090 fp16 output (`outputs/bundles/predict-fp16.csv`) at top 1 for 78.8% of molecules.
That is expected, because sampling is stochastic (see [Findings](#findings)); valid and formula-matched rates were
25,288 and 25,112 of 25,600.

## Where the denoiser time goes

`torch.profiler` on the third warm pass of the 32-molecule fp16 slice (4 chunks, 200 denoiser calls), by CUDA time:

| Kernel group | Share | Source |
|---|---:|---|
| cuBLAS fp16 tensor-core GEMMs (`aten::addmm`, `turing_fp16_s1688gemm`) | 28.5% | Linear layers |
| Triton fused masked softmax over edge scores | 24.2% | `modeling/graph.py:249-251` |
| Triton fused pointwise edge update (add, mul, div, mask) | 14.8% | `modeling/graph.py:235-247` |
| Eager `aten::cumsum` (`tensor_kernel_scan_innermost_dim`), 12 ms a call | 11.1% | `modeling/diffusion.py:35` and `:83`, the categorical draws in `sample` and `sample_hydrogens`, outside the compiled region |
| Memory-efficient SDPA (`fmha_cutlassF_f16_aligned_64x64_rf_sm75`) | 4.4% | Cross-attention |

The biggest remaining cost is the denoiser forward itself, about 70% in GEMMs and the fused edge attention. The cheapest
target is the eager cumsum in the diffusion draws: about 11% of step time is spent on a scan over a handful of classes.

## Compile on the T4

- Triton 3.6.0 and torch 2.11.0+cu130 compile the denoiser on sm75 without error. Dynamo counters show one frame and one
  unique graph, so the `dynamic=True` graph covered every chunk shape. Inductor printed only "Not enough SMs to use
  max_autotune_gemm mode", which is harmless because max-autotune is not set.
- The cold compile costs about 75 s (13% of the run). With the inductor cache warm from the full run, the slice process
  compiled in 22.6 s. A real submission starts cold, so count 75 s.
- `fused_kernels` is False on the T4 as designed: no varlen FlashAttention, no fused kNN kernel. The kNN search costs
  0.5 s in total, so the fused kernel would not matter here.

## fp16 against bf16 (32-molecule slice, 2,048 samples, same process layout)

| Pass | fp16 total (s) | bf16 total (s) |
|---|---:|---|
| 1 (includes compile) | 74.5 | 272.3 |
| 2 (warm) | 46.4 | 189.4 |
| 3 (warm, profiled) | 48.2 | not run |
| Peak allocated / reserved (GiB) | 3.88 / 4.45 | 5.87 / 6.36 |

Under bf16, inductor warns "Tesla T4 does not support bfloat16 compilation natively, skipping". It produced 13 frames
and 6 graphs, and the warm pass is 4.1× slower. Keep fp16 on the T4.

## Hidden test extrapolation

The hidden set has about 400 molecules: 1,500 spectra by the data page, 2,500 by a press statement. Their neutral
masses run from 157 to 1,159 Da, median 348 ([competition](../../../metadata/competition.md#hidden-test-set)).
Spectrum count only moves encoding, which takes 2.85 s for 1,213 spectra. Sampling scales with molecules × 64 samples
and grows with molecule size: chunk time rose by about atoms^1.9 between 18 and 30 atoms. Above 60 atoms the pair cap
in `sample_chunks` shrinks the chunks, which keeps the cost per sample at about atoms².

- **Fixed cost:** about 135 s (imports 44, load 12, compile 75, encoding and formulas 6).
- **Per molecule at 64 samples:** 1.26 s steady on the visible test, whose drawn formulas have 18 to 30 heavy atoms.
- **Realistic hidden run:** a median mass of 348 Da is about 25 heavy atoms, as on the visible test, so 11-15 min.
- **Pessimistic bounds:** every molecule at 40 heavy atoms gives about 25 min; every molecule at 80 heavy atoms (the
  1,159 Da ceiling) gives about 1.7 h. Both are well under 9 h.

## Findings

- **Second T4 idle.** The Kaggle `NvidiaTeslaT4` accelerator gives two T4s, and `predict.py` uses only `cuda:0`.
  GPU 1 sat at 0% for the whole run. Splitting the size-sorted sample stream across both GPUs would roughly halve
  sampling if more speed is ever needed.
- **Prediction is not reproducible.** `scripts/pipeline/predict.py:66` seeds only the NumPy formula draws. The bond and
  hydrogen draws use `torch.rand_like` in `modeling/diffusion.py:36` and `:84`, and no torch seed is set anywhere on the
  prediction path, so two runs of the same bundle give different candidates. The 78.8% top-1 agreement with the 3090
  run includes this.
- **The fused kNN kernel cannot run in prediction on any GPU.** `top_scores` (`modeling/search.py:101-105`) takes the
  fused path only for a bf16 bank, and `predict.py:62-63` converts the bank to fp16, so even the 3090 uses the plain
  matmul. That is harmless here, since the search takes 0.5 s, but the bf16 condition and the fp16 conversion do not
  agree.
- **The retrieval loss runs at inference.** `SpectrumEncoder.neighbour_prior` computes `retrieval_loss` in eval
  (`modeling/encoder.py:108`). It costs 0.12 s, which is negligible.

## Reproduce

- **Dataset:** private `claverru/casmi-t4-profile`, version 1. It holds the `opt-gate` bundle: `model.pt` from
  `outputs/training/ft-gate-h/fold-0/checkpoints/last.ckpt` (model SHA-256 `e5c75e7a…`), `config.yaml`, and wheels for
  rdkit 2026.3.3 and pydantic-settings 2.15.0. Its code is refreshed from the working tree on 2026-11-10 (based on
  `2227ec1` with uncommitted changes): `src/enveda_casmi` and `scripts/pipeline/predict.py`. It also holds the profiling
  script `code/profile_t4.py`, which replicates `PredictCLI.cli_cmd` and adds synchronised timers around the stages.
  Local staging is `outputs/kaggle/t4-profile/dataset/`.
- **Kernel:** private `claverru/casmi-t4-inference-profile`, version 1, accelerator `NvidiaTeslaT4` (2× T4, one used),
  internet off, competition data attached, push timeout 1,920 s. The notebook ran for 1,380 s after an 18-minute queue.
  It made no submission.
- **Runs in the notebook:**
  - `full-fp16`: all molecules, writing `t4-submission.csv`.
  - `slice-fp16`: the first 32 molecules, 3 passes, the last one profiled.
  - `slice-bf16`: the first 32 molecules, 2 passes.

  Each run used `TORCH_LOGS=recompiles` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Outputs** are in `outputs/kaggle/t4-profile/result/`: per-run JSON reports and logs, `gpu.csv` (nvidia-smi every
  2 s for both GPUs), `runs.json` and the kernel log.
