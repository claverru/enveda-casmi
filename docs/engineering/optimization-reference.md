# Optimisation reference

The profiling procedure and the catalogue of every speed change tried so far, applied or rejected, by component.
Rows give the measured effect, the equivalence class and the code location, and link to the evidence. Rows whose
evidence lives in `docs/ongoing/` carry their sample, hardware and script, because those files are deleted when the work
ends. Numbers are measurements unless marked [est.]. Hardware: **3090** is the local RTX 3090 (24 GB, 350 W limit,
WSL); **T4** is Kaggle's T4 × 2; **Kaggle CPU** is a Xeon @ 2.20 GHz or an AMD EPYC 7B12 with 4 vCPUs.

**Equivalence classes.** **exact**: identical outputs (bitwise, or the same tensors and lists). **num.**: the same
maths with differences at the dtype's rounding or in near-tie order; same-seed losses stay within run-to-run noise.
Numerically equivalent changes are accepted without a decision read. **beh.**: changes predictions, training draws or
the recipe; it needs a paired read on the decision metric before adoption. **num. (read)**: rounding-level, but lists
or ranks move, so a paired read was taken.

## 1. Profiling procedure

Do this before any job is launched, on the least data that answers the question: a few batches for output parity, a
few hundred steps for loss parity, warm-up plus a short timed window for speed. Launch only once the GPU stays busy at
high power. State the measured rate and an ETA at launch, give the main loop a tqdm bar, keep step logs sparse (every
10 steps, `LOG_STEPS`, in the screen and the joint; every 100 in MIST and the ranker), and arm a watcher for stalls,
tracebacks, low GPU use, VRAM above 22.5 GB and RAM below 8 GB.

1. **Reuse first.** Check whether existing stores, caches or predictions already cover part of the job, and measure
   the overlap. Never delete an id map while keeping the data it indexes: tier A's deleted `structures.parquet` made
   1.7M ICEBERG and 6.6M GLACIER pairs unusable ([ICEBERG speed review](../research/review/2026-11-22-iceberg-inference-speed.md#reuse-first)).
2. **GPU stats.** Sample `nvidia-smi --query-gpu=utilization.gpu,power.draw,power.limit,memory.used,clocks.sm
   --format=csv -lms 500` over the timed window.
   - **Busy below about 80%:** the job is host-, loader- or launch-bound. Go to steps 3-4.
   - **Busy but power well under the limit:** the kernels are inefficient (fp32 SGEMM without tensor cores, indexing
     backward, gathers). Go to step 5. On the ICEBERG store, fp32 drew 185-300 W, TF32 336-339 W. On GLACIER
     training, batch 32 ran 75% busy at 298 W (launch-bound), batch 128 94% busy at 338 W of 350.
   - **Low memory use:** batches are small. At inference that leaves headroom. In training a batch change is a recipe
     change (beh.).
   - **Memory near 24 GB:** WSL spills VRAM into shared memory, and the same kernels run about 6× slower. Use
     `expandable_segments` and an atom or token budget.
   - **SM clock below boost:** throttling. No recorded case so far.
3. **Loader wait against GPU time.** Time the wait for each batch separately from the step. GLACIER predict: 0.3 s of
   9 s. Ranker: wait share 0.04%. MIST: 0.06 ms a step. The ICEBERG intensity fine-tune, in contrast, was loader-bound
   at about 37% GPU. Confirm a preloaded-batch rate in the real script. Current loaders, all pinned and persistent on
   memory-mapped caches: screen 12 workers, MIST 4 (prefetch 4), joint 8.
4. **Host syncs.** Count them per step: run `torch.cuda.set_sync_debug_mode("warn")` once, and count the profiler's
   `cudaStreamSynchronize` and `cudaMemcpyAsync` (`profile_glacier_*.py` print both). Typical sources are `.item()`,
   `.tolist()`, `nonzero`, boolean indexing, `torch.unique`, data-dependent shapes and Python branches on tensors.
   Removing syncs pays only when the GPU idles: the ICEBERG generator fine-tune's about 43 syncs a step were removed
   with no gain, because the step was GPU-bound.
5. **Top kernels by self CUDA time.** Run `torch.profiler` over a few dozen warm steps and read `key_averages()` sorted
   by self CUDA time before guessing. One kernel can dominate: `Embedder`'s advanced-index backward
   (`indexing_backward_kernel`) 68% in GLACIER training, `torch.unique(dim=0)` 70-85% in the GLACIER port, float64
   sin and cos 16% in GeMS, fp32 `ampere_sgemm` 67% in ICEBERG, and autocast copying the fp16 kNN bank (1.3 GB per
   search chunk) in encoder-only steps.
6. **Compiler.** Watch for recompiles and graph breaks (`TORCH_LOGS=recompiles,graph_breaks,cudagraphs`). The warning
   `hit config.recompile_limit` means steps are running eagerly. Use `runs.configure_compiler()` (`recompile_limit`
   32, `specialize_float`, no duck shapes, no shape padding); MIST keeps the defaults on its constant 256 × 65 batches.
7. **Exactness.** Take run-to-run noise as the reference (two eager fine-tune baselines differ by .0065 in total
   loss; GLACIER gradients by 1.6e-6). Compare same-seed losses, max and relative output differences, and for
   predictions the share of identical rows, cosine (mean, 1st percentile, minimum) and top-k list identity; when lists
   move, take a paired read on the decision metric. Compiled code draws other random numbers, so compare it against
   the noise band, not bitwise. Compare re-validations only with re-validations
   ([found on the way](training-speed.md#optimisation-pass-2026-11-10)).
8. **Memory and environment.** Measure peak VRAM in every phase, in-loop reads included. Launch through
   `training/runs.py` `configure_process` (expandable segments, `TMPDIR`, inductor cache, thread count).
9. **Inference that ships.** Check at hidden size on Kaggle (`casmi-pseudo-hidden-400`, gate forced): identical or
   rounding-level lists, no GPU or host OOM. Then hand the files to the submission session against
   `outputs/kaggle/submission-base-fast`.

**Profilers to reuse** (`scripts/adhoc/`, [index](../../scripts/adhoc/INDEX.md)):

| Script | Measures |
|---|---|
| `profile_pretraining_step.py`, `profile_pretraining_loop.py` | Decoder or GeMS step on preloaded batches, eager or compiled, with an optional kernel table; the real Lightning loop for `STEPS` steps, timed over the last 1,000, with peak memory |
| `profile_finetune.py` | Fine-tune loop, kNN refresh and one validation pass (`PROFILE=1` adds the kernel table) |
| `profile_glacier_step.py` | GLACIER training: sync-free rate, synchronised section times, top kernels |
| `profile_glacier_predict.py` | GLACIER store prediction: variants of batch, workers, TF32 and bf16 slot decoder; agreement with the first variant; sections; trace; `--compile` |
| `measure_glacier_rate.py` | GLACIER pairs a second on registry pairs |
| `time_iceberg_store.py` | ICEBERG store ETA on 2,000 missing pairs |
| `profile_crossencoder.py` | Ranker step, loader wait, `nvidia-smi` use, peak on the heaviest batches, compiled-graph count |

## 2. Catalogue

### Decoder pretraining (3090) — [training speed](training-speed.md#pretraining-what-was-fixed)

| Change | Effect | Class | Code |
|---|---|---|---|
| Fixed `REACH_SQUARINGS` = 7 instead of a size-dependent loop (recompiles past the limit ran eager) | about 14 → 20.8 steps/s | exact | `modeling/graph.py` |
| Fused AdamW, clipping in the module (Lightning's fused check is for fp16 scaling) | 20.8 → 21.7 steps/s (+34% in the real loop) | num. | `training/runs.py` `ClippedModule` |
| Whole loss compiled with `reduce-overhead` (CUDA graphs), `specialize_float`, `cudagraph_mark_step_begin` | 21.7 → 24.8 steps/s, 26.6 live; with all rows above, the 5M run 2 h 50 → 1 h 16 | num. | `pretraining_losses`, `configure_compiler` |
| *Rejected:* bf16 reachability products | no gain | — | |
| *Rejected:* bf16 pair-attention softmax (2026-11-11) | 59.4 against 57.1 ms, slower; inductor already fuses it | — | |
| *Not needed after CUDA graphs:* width-bucketed sampling, filling narrow batches | +30-45% molecules/s without graphs | beh. | |

### GeMS encoder pretraining (3090) — [training speed](training-speed.md#gems-a-encoder-pretraining-2026-11-10)

| Change | Effect | Class | Code |
|---|---|---|---|
| `encode_mz`: range reduction in float64, sin and cos in float32 (float64 trig runs at 1/64 rate) | 42.6 → 36.6 ms a step | num. (6e-7) | `modeling/peaks.py` `encode_mz` |
| Layers through one in-projection viewed as q, k, v with SDPA (the `select` backward wrote zero buffers) | 36.6 → 29.3 ms | exact | `modeling/attention.py` `encoder_layer` |
| Packed peak encoder: valid tokens only, `varlen_attn` (FlashAttention) on sm80 | 30.1 → 15.6 ms; pass about 43 → 25 min (58 before the two rows above) | num. (bf16, rel. 5e-3) | `modeling/attention.py` `PackedLayout`, `packed_layer` |
| *Rejected:* CUDA graphs (#9) | GPU-bound (15.3 of 15.9 ms), at most about 4% | — | |
| *Rejected:* `max-autotune` (#20) | 16.6 against 15.6 ms, plus 158 s of tuning | — | |

### Encoder screen, decoder fine-tune and kNN memory (3090) — [training speed](training-speed.md#fine-tuning-what-was-fixed), [2026-11-20 audit](training-speed-2026-11-20.md#measured-and-applied-main-2026-11-20)

| Change | Effect | Class | Code |
|---|---|---|---|
| Losses and denoiser compiled, `dynamic=True` | step 166 → 120 ms; validation 174 → 117 s | num. | `MoleculeModule.setup` |
| Recompile fixes: no duck shapes, contiguous padding, no shape padding, memory average precomputed | 14 → 8 recompiles | exact | `configure_compiler`, `SpectrumEncoder.assemble` |
| Memory ops kept eager | avoids loop and mutation guards | exact | `EmbeddingMemory` (`torch.compiler.disable`) |
| Validation `sample_batch` 128 → 512 | validation sampling about 18% faster | num. | `inference/generation.py` |
| kNN bank in bf16, not fp16 (autocast had copied it each chunk) | encoder-only 12.17 → 15.54 steps/s, peak 6.9 → 5.7 GiB | num. | `EmbeddingMemory.embeddings` |
| Fused kNN search: threshold from a 1/16 sample, Triton filtered matmul, small `topk`; survivors sorted by row | 15.3 → 7.3 ms per 256-query chunk; one host sync a chunk remains (the overflow check) | exact values (ties sorted) | `modeling/search.py` `fused_top_scores` |
| Search in one call, 1,024-query chunks, bank tile read once (2026-11-14) | 24.9 → 20.3 ms in the joint step | exact | `modeling/memory.py`, `search.py` |
| View-split attention in the mixing layer and the detector | 3.4% of an encoder-only step | exact | `encoder_layer`, `decoder_layer` |
| GPU nearest Tanimoto in validation setup | 114 → 0.3 s | exact | `evaluation/similarity.py` |
| Packed-key formula votes; one host transfer in `formula_votes`; cached peak hashes; uint8 bonds | votes 46× faster | exact | `inference/generation.py` `vote_shares` |
| Multiplex side rows write back a spare row's value instead of a boolean index (a sync and a graph break each step) | step 0.190 → 0.145 s | num. | `modeling/memory.py` `load_side` |
| Refresh batches built in loader workers | encoder validation 2.8 min → 75 s refresh + 9 s reads (deciding slices) | num.; slices are a read choice | `modeling/memory.py` `RefreshBatches` |
| `save_last="link"` | 3.2 GB, about 5 s an epoch (screen); 1.69 GB, 3.7 s (joint); 288 MB, 0.5 s (MIST) | exact | the three trainers |
| *Rejected:* losses-only compiled step (#2) | 59.4 against 59.2 ms | — | |
| *Rejected:* blocked two-stage top-k (#15) | 13-25 against 10.3 ms | — | |
| *Rejected:* factorised pair bias (sin(a − b) expansion) | exact but 3-40× slower | — | |
| *Rejected:* refresh batches sorted by peak count | shapes fragment the allocator, WSL spill 660 against 97 ms a batch | — | |
| *Rejected:* range-reducing pair phases; compiled refresh backbone | 16 → 30 ms; 99 → 86 ms, not worth the compile risk | — | |
| *Rejected:* compiled validation losses | dynamo guard bug under inference mode | — | |
| *Rejected:* fp16-accumulate search | about 2× the kernel, moves neighbour picks | beh. | |
| *Not done:* CUDA graphs in the fine-tune (buffer mutation, about 90% busy; nor in MIST or the joint); TF32 (walk counts exceed its significand); refresh less often | — | beh. for the last | [transfers](../research/review/2026-11-10-optimisation/transfers.md#not-worth-transferring) |

### MIST fine-tune (3090) — [MIST fine-tune](../validation/runs/mist-finetune/recipe-and-readout.md#profile-gpu)

| Change | Effect | Class | Code |
|---|---|---|---|
| Device-side augmentation shifts, fused AdamW, compiled model, compiled augmentation and loss | 45.3 → 30.8 ms a step at batch 256 (early recipe); syncs 1 → 0 | num.; the augmentation's draws differ | `finetune_mist.py` |
| Last layer for the output token only; pair features on unordered token pairs (2026-11-14) | MIST 53.0 → 42.8 ms in the joint step | num. (7e-7) | `mist/model.py` |
| Eval pair path on one triangle of real pairs | eval forward 4.19 → 3.76 s on CPU at 65 tokens | num. (2e-6) | `Mist.pair_features` |
| *Rejected:* batch 512 | +14% spectra/s | beh. (recipe) | |
| *Rejected:* `max-autotune` GEMMs (merged-64, 0.31 s a step, 99-100% busy) | 0.3077 against 0.3078 s, 4 min more compile | — | |
| *Open:* triangle pair path in training | CPU fwd + bwd 21.8 → 11.2 s at 65 tokens; about 1.5-1.9× a step [est.] | beh. (shared dropout draws) | [audit](training-speed-2026-11-20.md#2-mist-fine-tune-finetune_mistpy-merged-64) |

### Joint fine-tune (3090) — [modular pipeline](../validation/runs/modular-pipeline/design.md#speed-up-2026-11-14), [2026-11-20 audit](training-speed-2026-11-20.md#measured-and-applied-main-2026-11-20)

| Change | Effect | Class | Code |
|---|---|---|---|
| MIST rows above, one-call search, 4,096-way bit head on valid peaks only | 192.2 → 176.2 ms a step (2026-11-14 cache) | num. | `mist/model.py`, `modeling/search.py`, `bits.py` |
| `torch.cuda.empty_cache()` after the memory rebuild | evaluation sampling had run 8× slower near 24 GB | exact | `evaluate_joint_pipeline.py` |
| The epoch read's `measure` restores each module's mode; it had flipped eval-mode MIST to train | 1.1-1.25 → 0.78 s a step after validation | fixes a bug | `train_joint_pipeline.py` `OODRead` |
| `--threads` 1 and cloned MIST chunk inputs (the pin-memory thread's `set_num_threads` recompiled every graph) | no recompiles | exact | `train_joint_pipeline.py` |
| Cooldown branch restores the rebuilt memory buffers | branch 180 s end to end | exact | `on_load_checkpoint`, `REBUILT_BUFFERS` |
| *Rejected:* batch 256 | −12% a molecule, 16.4 GiB | beh. (recipe) | |
| *Rejected:* bf16 softmax storage in the decoder; removing the two syncs a step | 1-3 ms; at most the 7-8% idle share | — | |
| *Open:* partial gradient checkpointing of MIST's chunks (today every chunk above 21 tokens, `UNCHUNKED_TOKENS`, is checkpointed, so MIST's forward runs twice; 11 GB free) | up to 0.07 s a step for half the chunks at about +4 GB [est.] | num. | `candidate_fingerprints` |

### GLACIER training (3090, 2026-11-23)

Evidence: [GLACIER fine-tune](../validation/runs/glacier-finetune.md).

Profiled with `profile_glacier_step.py` on preloaded real batches of `finetune_glacier.py`'s plan, `nvidia-smi` every 0.5 s.

| Change | Effect | Class | Code |
|---|---|---|---|
| `Embedder` uses `F.embedding`. Its advanced-index backward over about 256k duplicated lookups, twice a step, was 68% of GPU time | step 2.95× faster; batch 128 434 → 1,279 spectra/s; backward .25 → .055 s | num. (same forward) | `glacier/model.py` `Embedder` |
| Sync-free cosine loss: dense 150,000-bin rows instead of `torch.unique` | loss to 2e-6; gradients to rounding (worst rel. 2.4e-2 on a near-zero-norm bias, 1.5e-3 on large weights, against 1.6e-6 run to run) | num. | `glacier/training.py` `cosine_loss` |
| Batch 32 → 128 | real script 670 (75% busy, 298 W, launch-bound) → 1,100 spectra/s (94%, 338 W) | beh. (recipe) | `--batch-size 128` (the default is still 32) |
| bf16 slot decoder, also in training | see the prediction table | num. (read) | `SlotDecoder` |
| *Not used:* batch 256 | 1,347 spectra/s preloaded | beh. | |

### GLACIER prediction and stores

Evidence: [port](../research/encoder/forward-models/assessment.md#port-on-the-3090-2026-11-14), [Kaggle](kaggle-inference-speed/hidden-run.md#glacier-on-both-gpus), [store shards](training-speed-2026-11-20.md#measured-and-applied-main-2026-11-20), [GLACIER fine-tune](../validation/runs/glacier-finetune.md).

| Change | Effect | Class | Code |
|---|---|---|---|
| Fragment dedupe on packed 63-bit words with stable sorts instead of `torch.unique(dim=0)` (2026-11-14) | 187 → 23 ms a batch of 64 | exact | `glacier/model.py` `patterns` |
| Featurization in forked `DataLoader` workers overlapping the GPU, not a pool spawned per chunk | port 230-330 → 850-900 spectra/s with the rows below | exact at the same batch | `predicted_batches` |
| Intensity network in bf16 autocast | cosine 1.0000 mean, .9998 1st pct | num. | `Glacier.predict` |
| LinSAT `torch.where` for data-dependent branches; `edge_input` int8 until the encoder, prefetch 2 | fewer syncs; RAM 8.5 GB on the heaviest candidates | exact | |
| Vectorized featurization v1 (SciPy BFS, array gathers), then v2 (one parse, BFS by matrix products) | 2.5-2.6× on one Kaggle CPU core (57.6 → 142.5 structures/s), then 152.8 → 175.8 | exact | `glacier/features.py` |
| Batches alternate over every visible GPU | 344.5 → 604.4 rows/s on T4 × 2 | exact (24,000/24,000) | `predicted_batches` |
| Store `--shard i --shards n` (host-bound prediction thread, featurization 2.2 ms a structure; 2026-11-20) | 679 → 943 pairs/s at 2, 1,012 at 3 | exact | `crossencoder/peaks.py`, `build_crossencoder_caches.py predicted` |
| 2026-11-23 set: bf16 slot decoder (+29%), peak packing on the GPU, one host sync instead of two in the fragment step, device-resident constants | 1,787 → 2,650 items/s (+48%), syncs 11 → 4 a batch, GPU about 78% busy | num. (read): slot cosine .9996; deciding read +.0017 ± .0019; 18% of lists change rank. Live tree only: shipped by mistake in submission 49, it moved 14 of 400 visible rank 1s; rankers trained on old-code stores need the committed code; T4 speed unmeasured | `SlotDecoder`, `packed_rows`, `patterns` |
| Two processes on one GPU (2026-11-23) | +17% | exact | `--shards` |
| *Rejected:* batch 128 and 256 at 64's 850-900/s (2026-11-14) | 850 and 700/s, no help | — | |
| *Rejected:* batch 256 on the T4 | 329.2 against 344.5 rows/s; only 1,354 of 24,000 rows identical (padding, bf16) | beh. | |
| *Measured 2026-11-23:* batch size changes GLACIER's output through padding (store builder 256; kernel and `finetune_glacier.py`'s read 64) | against batch 64 on 24,000 store-like predictions (3090, role-table GLACIER pick): rerun at 64 identical; 128 2.4% identical rows, mean cosine .9996, lowest 1% .9905; 256 1.9%, .9995, .9877. A molecule's batch-mates differ between the store and the kernel at any batch size, so padding-level differences cannot be removed; one batch size everywhere only keeps them at this level | num. | `build_crossencoder_caches.py` |
| *Rejected:* compile, larger batches, 16 workers (host-bound store, 2026-11-20) | no gain | — | |
| *Rejected (2026-11-23):* more workers; batch 128, 384 or 512; TF32 | TF32 +8%, worse agreement | — | |
| *Rejected (2026-11-23):* 2-3 CUDA streams; a one-batch-behind host copy; no nested tensors in the intensity encoder | +5% at best; no gain; no change | — | |
| *Rejected (2026-11-23):* `torch.compile` of every transformer; graph encoder in bf16 | +4% for about 33 s of compile a process; +3%, lowest 1% of spectra at cosine .975 | — | |
| *Rejected:* fp16 intensities on the T4 | 12% faster rerank (917 → 811 s); top-25 lists identical on 298 of 400 | beh. | [Kaggle](kaggle-inference-speed/hidden-run.md#glacier-on-both-gpus) |
| *Rejected:* fp16 embedding and intensities; fp16 everywhere | cosine minimum .866; overflow in `breakpoints` | beh. | |

### ICEBERG (3090) — [ICEBERG fine-tune training](../research/encoder/forward-models/iceberg.md#training), [generator stage](../research/encoder/forward-models/iceberg.md#generator-stage), [ICEBERG speed review](../research/review/2026-11-22-iceberg-inference-speed.md)

The 2026-11-22 store comparisons each timed their own batch-128 baseline of the as-built code (265, 259, 262 spectra/s), so 259-265 is the run-to-run spread of one setup.

| Change | Effect | Class | Code |
|---|---|---|---|
| Intensity training in bf16, per-node gated convolution, 26 forked workers, array-backed keys | 4.4 → 12.7-14.4 steps/s; GPU step 83 → 34 ms (bf16 loss .40687 against .40680) | num. | `finetune_iceberg_inten.py` |
| Generator fine-tune (2026-11-19): files held open, one group lookup, random-walk encodings on the GPU, collate-built index vectors in place of DGL pooling | loader 22-31 → 10 ms a sample; 12 → 14.5 steps/s (85-87% busy); probabilities within 4e-6 of ms-pred; removing its about 43 syncs a step gave nothing alone (GPU-bound) | num. | `finetune_iceberg_gen.py` |
| Generator graph build: per-process memory cap .45, batches capped at 128 structures and 3,584 heavy atoms | shard 714 s (WSL spill) → 139 s | exact | |
| Store: 4,096-heavy-atom batch budget. Each molecule is predicted on its own (768 largest structures, 2026-11-20) | 18.8 GB reserved against 31.4 GB at 8,192 | exact | `iceberg/model.py` `BATCH_ATOMS` |
| Store: `expandable_segments` | 15-29 GB → 8-10 GB reserved | exact | `configure_process` |
| Store: elementwise `formula_mass`, so no matmul precision touches m/z | enables TF32 | exact | `iceberg/model.py` `formula_mass` |
| Store: TF32 for the `iceberg_predictor` call only (1,200 spectra, four adducts) | 210 → 295 spectra/s (+40%); 185-300 → 336-339 W, 88-97% busy | num. (read): entropy similarity .997 mean, .96 1st pct, .80 min | `crossencoder/peaks.py` `iceberg_predictor` |
| Store: `--batch 128`, not the default 32 (768 structures, fp32) | 182 → 222 spectra/s; fold 0 about 19 → 16 h [est.] | exact | `build_crossencoder_caches.py iceberg-predicted` |
| Store: each distinct (SMILES, energy, adduct, ICEBERG instrument) predicted once (2026-11-22) | 1.1% of the validation root's pairs | exact | `iceberg_predictor` |
| *Rejected:* bf16 on the generator | 344/s (+17% over TF32), similarity .986 mean, .90 1st pct; bf16 masses would round to about 1 Da | beh. | |
| *Rejected (2026-11-22, `time_iceberg_store.py`, 2,000 pairs, batch 128):* per received bond type; with a compiled GRU | 246 and 243 against 265; heights up to .19 off under TF32 | — | |
| *Rejected:* batch 256 or 512 | 266-267 against 259 (+3%, noise); TF32 tiling changes the stored spectra | — | |
| *Rejected:* two processes on one GPU | 121 + 121 = 242 against 262; 54 combined in an earlier run, probably before the allocator fix [inference] | — | |
| *Rejected:* per-node convolution in the generator graph build | 6.6 → 5.5 ms a condition, but 36% of fragment lists differ | beh. | |
| *Open:* sync-free tree expansion (2,534 syncs for 800 spectra) | at most the 17% of wall time outside kernels | num. | `FragGnn.fragments` |
| *Open, needs the user's call:* one tree for both energies; 50-node trees | 1.68× and 1.6× [est.] | beh. | |

### One-model ranker (3090) — [implementation](../validation/runs/one-model-ranker/implementation.md#training-speed-ups-from-past-work-2026-11-18), [cross-encoder build](../validation/runs/cross-encoder-implementation.md)

| Change | Effect | Class | Code |
|---|---|---|---|
| Whole loss compiled (`dynamic=True`, `configure_compiler`), bit noise eager; last block on the readout token only; float64-range-reduced Fourier features | synthetic batch 226 → 197 ms a step, 9.2 → 8.2 GB | num. (7e-7) | `crossencoder/training.py` `step_loss`, `crossencoder/model.py` |
| Batches cut by a padded-token budget (32 whole-list molecules did not fit 24 GB); flat atom rows scattered on the GPU; prefetch 2 | real cache 1.95 steps/s, 17.1 GB at 200k tokens, 99.6% busy, wait .04% (trains at 220k) | beh. (batching) | `crossencoder/batches.py` `TOKEN_BUDGET` |
| Hot arrays (peak tokens, probabilities, fingerprints, predicted peaks) read row by row with `os.preadv` under `POSIX_FADV_RANDOM` instead of memory maps, whose readahead pulled about 35× the needed bytes (2026-12-01, 4-pack fold ranker) | 16-worker loader from a cold cache 5.0 → 14.7 batches/s, 975 → 28 MB read a batch; real run 4.65 → 5.74 steps/s, GPU 99%, disk 7.7 GB/s → 37 MB/s | exact (byte-identical rows) | `crossencoder/store.py` `RowFile` |
| `listwise_loss` without the `valid.any()` branch and boolean indexing (the loss tail had hit the recompile limit and ran eager) | no recompile fallback | exact (values and gradients) | `crossencoder/metrics.py` |
| Attention dropout removed (it forced the memory-efficient kernel's slow dropout backward, 29% of GPU time); allocator `expandable_segments` + `garbage_collection_threshold:0.6` in `fit` (the cache had grown past 24 GB and spilled to shared memory on WSL) | step 198 → 168 ms; VRAM 24 → 10 GB, power 210 → 340 W | beh. (dropout); exact (allocator) | `crossencoder/model.py`, `train_crossencoder.py` |
| *Not applied:* packed varlen attention on the stream | the cross-attention needs per-candidate masks; padding share unmeasured | beh. | |

### De novo sampling and prediction — [optimisation pass](training-speed.md#optimisation-pass-2026-11-10), [T4 profile](../research/review/2026-11-10-optimisation/kaggle-t4-profile.md)

| Change | Effect | Class | Code |
|---|---|---|---|
| Compiled denoiser, one size-sorted stream, fp16 autocast with an fp16 bank, cached cross-attention keys and values, pair-capped chunks | 400 visible × 64 samples 424 → 162 s on the 3090 | num. (overlap equals run-to-run) | `scripts/pipeline/predict.py`, `compile_denoiser`, `GraphDenoiser.prepare`, `sample_chunks` |
| fp16 rather than bf16 on the T4 (inductor skips bf16 on sm75) | bf16 is 4.1× slower | num. | |
| Molecules split over both T4s (`--part`, `--parts`), since submission 13 | 569 s → 357 and 365 s per GPU | num. | `joint_novo.py` |
| De novo draws (2026-11-20) | 0.64 → 0.23-0.45 s a molecule, 97% busy at 344 W | num. | |
| *Rejected:* CUDA graphs for sampling | about 95% busy already; a memory pool per shape | — | |
| *Rejected:* fewer steps, early exit | — | beh. | |
| *Open:* large-molecule tail (100% busy, 333 W, batches 19 → 150 s); try SDPA or flash, bf16, an atom budget | — | — | [backlog](../backlog/untried-ideas.md#sampling-and-inference) |

### Kaggle kernel (T4 × 2) — [Kaggle inference speed](kaggle-inference-speed/INDEX.md)

| Change | Effect | Class | Code |
|---|---|---|---|
| Bank embeddings built by `export_joint.py`, loaded by the kernel | 546-612 s saved per GPU process | num. | `scripts/pipeline/export_joint.py`, `load_memory` |
| `JointModel.load` reads the checkpoint plainly (`mmap=True` faulted pages in during `load_state_dict`); in submission 15 v2 | 281.3 → 21.7 s, about 260 s of the 590 s joint load of submission 14 | exact | `modular/joint.py` `JointModel.load` |
| Analogue search in torch on the GPU, same stable sort order as `np.lexsort` (summation order differs); in submission 17 | 402.3 → 49.6 s | num. (398/400 lists identical) | `inference/analogues.py` |
| Pool arrays read into RAM once (pool gaps, graph codes and extras, hydrogens, extension gaps, pool priors; the reads were scattered); in submission 17 | 92 s of predict | exact | `inference/retrieval.py` `resident` |
| Stored member names in place of graph decoding and InChIKeys; shipped in submission 25 with the fast base | `members` 1,989 → 320 s on 333 formulas; rerank 514 s less on the stand-in, about 16 min of a hidden run [est.] | exact | `inference/member_names.py`, `build_member_names.py` |
| End to end, submission 14's kernel with the overlay | 2,168 → 1,183 s | num. (top-1 400/400) | [end to end](kaggle-inference-speed/verified.md#verified-speed-ups-end-to-end) |
| Fast base: submission 17's speed-ups plus member names, against submission 19's code | predict 3,709 → 2,217 s on the forced stand-in, top-25 identical 400/400; RAM 11.7 → 19.0 GiB | num. (top-25 400/400) | `outputs/kaggle/submission-base-fast`, [checks](../research/evaluation/candidate-entry-routes.md#parent) |
| *Withdrawn:* predict alongside the joint step, the joint on both GPUs | verified on visible: 1,154 → 686 s (468 s), all 400 lists identical; then OOM on GPU 0 at hidden size | — | [overlap](kaggle-inference-speed/verified.md#predict-alongside-the-joint-step), [failure](kaggle-inference-speed/hidden-run.md#submission-15-v1s-failure) |
| *Rejected:* stored pool InChIKeys (InChIKey generation is 333 of 345 s of graph decoding per 20,000 structures) | about 95 of predict's 97 s of pool decoding [est.]; 18 of 48,000 keys (0.04%) differ after the graph round trip | beh. | [pool keys](kaggle-inference-speed/measurements.md#stored-pool-inchikeys) |
| *Rejected:* resident graph arrays with 4 decode workers | 256 against 241 s | — | [union members](kaggle-inference-speed/hidden-run.md#union-members) |
| *Rejected:* skipping the fingerprint decode; union shards grouped by formula | 319.8 against 274.3 s; 1.3% fewer requests, same time | — | |
| *Rejected:* vectorized match statistics | 208 against 239 µs a pair; 111 of 80,000 rows differ | beh. | [CPU costs](kaggle-inference-speed/hidden-run.md#cpu-costs-inside-the-rerank) |
| *Not started:* one process for the joint step and predict; shipped inductor cache for the denoiser | about 45 s of imports and the 75 s cold compile [est.] | — | [imports](kaggle-inference-speed/measurements.md#predict-profile-on-the-t4), [compile](kaggle-inference-speed/measurements.md#submission-12-baseline) |

### Data building (Kaggle CPU and 3090)

| Change | Effect | Class | Evidence |
|---|---|---|---|
| MAGMa labels: one fragment engine a structure; `wl_hash` cached, run once (its second pass repeated the first) | fragment generation 1,671 → 420 s of CPU on 1,000 structures (3.98×) | exact | [MAGMa labels](../data/magma-labels.md#speed-ups-exact) |
| MAGMa: 4 workers on 4 vCPUs | 6 and 8 doubled CPU time, no faster | — | same |
| Pretraining caches: re-roll the host to AMD EPYC (1.7×); 4 workers | 246 against 141-150 SMILES/s | exact | [pretraining caches](../data/pretraining-caches.md#build-speed-on-kaggle) |
| Pretraining caches: sorted `searchsorted` membership; fill memmaps in two bucketed passes, not by random scatter | OOM fixed; the scatter had written 446 GB in 2 h | exact (byte for byte) | same |
| Simulator drops a canonical-tautomer key it threw away (47% of its time) | 1M structures about 16 → 4 min, without the key and on 16 workers | exact | [experiment protocol](../research/encoder/experiment-protocol.md) |
| Bank export batched by a token budget (262,144 tokens, ≤ 32,768 spectra) | memory loop slowing to 3.5 batches/s (stopped) → 94 s; GPU 61-76 → 94-97%; VRAM 24 → 9.7 GB | num. | [shipped bank memory](kaggle-inference-speed/measurements.md#shipped-bank-memory) |
| Bank peaks read sequentially into RAM, encoded sorted by peak count (later replaced by shipping) | 6.3 s a batch of memory-mapped scattered reads → 8.7 s for both arrays | exact | [memory rebuild](../validation/submissions/submission-bet4-mist.md#memory-rebuild) |
| `nearest_similarity` on packed fingerprints viewed as `uint64` | 60 → 16 ms a query | exact | [2026-11-09 review](../research/review/2026-11-09-code-and-direction.md) |
| Stage-4 review: no second canonicalisation of generated SMILES; one bank build per checkpoint | about 42 and 7.5 min [est.] | exact; num. | [stage-4 review](../research/review/2026-11-12-stage4-efficiency.md) |

## Lessons and pitfalls

- **Busy is not efficient, and one kernel can dominate.** Read power against the 350 W limit next to utilisation: the
  ICEBERG store drew 185-300 W until TF32 put its products on tensor cores. The dominant kernels of step 5 took 16-85%
  of GPU time where measured and were invisible without the kernel table.
- **GPU-bound jobs ignore host-side levers.** Removing syncs, compile, CUDA graphs, more workers, streams and async
  copies each gave 0-5% on GLACIER, ICEBERG, MIST and GeMS. Only kernel or precision changes moved them.
- **Precision depends on the regime.** TF32 gains about nothing under bf16 autocast (off in the screen, MIST and the
  joint; on in ranker training), +40% on fp32 ICEBERG, and +8% on GLACIER, where it was rejected for agreement. The
  T4 has no TF32 and no bf16 tensor cores, so use fp16 there. Never let reduced precision touch masses or bin edges.
- **Store and kernel parity.** A precision or packing change in a forward model shared by the store and the kernel
  changes the ranker's inputs. Submission 49 shipped the live GLACIER edits (bf16 slot decoder, GPU packing) and moved
  14 of 400 visible rank 1s, so rankers trained on old-code stores ship with the committed GLACIER code
  ([GLACIER store and kernel](../validation/runs/glacier-finetune.md#store-and-kernel)).
- **Batch size is not free.** In training it is a recipe change. At inference it can change outputs through padding
  and bf16 (GLACIER on the T4, ICEBERG's TF32 tiling).
- **A second process on the GPU helps only a host-bound job.** GLACIER: +39% and +17%. ICEBERG, which is GPU-bound:
  242 against 262.
- **The allocator and WSL.** Changing shapes fragment the cache, and past 24 GB WSL spills VRAM to shared memory at
  about 6× the time. Use expandable segments, atom or token budgets and constant shapes, and call `empty_cache()`
  between phases.
- **Compiler traps.** Shape-dependent Python loops fall back to eager past the recompile limit; the pin-memory
  thread's `set_num_threads` invalidates graphs; Python floats become CPU tensors under `dynamic=True` (use
  `specialize_float`); `index_add` into a length-1 tensor is wrong under compile (`MIN_BATCH` = 2,
  [pitfall](training-speed.md#compiler-pitfall-one-molecule-batches)); compiled validation under inference mode hit a
  guard bug; a cold compile costs about 75 s on a T4.
- **Module modes.** Lightning keeps the modes modules are loaded in. A stray `.train()` put the joint's MIST into
  dropout mode, and the step slowed by 40-60%. Lightning also leaves the model on the CPU after `fit`: a refresh run
  there cost about 25 min.
- **Kaggle I/O.** Memory-mapped checkpoints fault in page by page. Scattered memory-mapped reads are slow until the
  page cache fills, so RAM loads pay only for scattered reads (contiguous member reads gained nothing). A freshly
  uploaded dataset can read slowly (575 s against 96 s). A spawn pool costs 3.6 s to start against 0.06 s for fork.
- **Host Python loops.** Per-molecule RDKit or NumPy loops on the main thread leave the GPU idle. Examples are the
  stage-4 re-canonicalisation (about 42 min [est.]) and GLACIER's per-pair path walk. Vectorize, move the work to loader
  workers, or reuse values computed upstream.
- **Split work by cost, not by count.** Member-name shards of equal counts ran 7,039-37,408 s, because the cost grows
  about as the cube of heavy atoms.
- **Disk.** `/tmp` is a 20 GB tmpfs. Keep `TORCHINDUCTOR_CACHE_DIR` and `TMPDIR` under `~/.cache`
  ([disk](training-speed.md#disk)).
- **Old numbers go stale.** Re-measure when width, tokens or data change. For example, MIST is 30.8 ms a step on the
  early recipe and 0.31 s on merged-64. The joint is 176 ms on the 2026-11-14 cache and 0.78 s on merged-64.
