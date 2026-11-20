# Part 2: new cross-process optimisations, 2026-11-10

Status: implemented on 2026-11-10; what was kept, rejected and measured is in
[Training speed](../../../engineering/training-speed.md#optimisation-pass-2026-11-10). The estimates below are the
proposal's. Part 2 of the optimisation review covers speed changes that exist nowhere in
the code yet and reach several processes at once. It complements [Part 1](transfers.md), which carries fixes from one
process to the others, and uses Part 1's labels and exactness terms. Items are numbered after Part 1's and in ranked
order. Code: commit `2227ec1` plus the working tree of 2026-11-10. The GPU was busy with `pre-wsd`, so every GPU-side
gain is an estimate, and each item says how to measure it. The [implementation order](implementation-order.md)
sequences both parts.

## Where the time goes

| Process | Time | Source |
|---|---|---|
| GeMS step, batch 512 × 101 tokens | 28.8 ms of GPU time: GEMMs 11.8 ms, attention kernels 4.6 ms (backward 3.4 ms), GELU forward and backward 2.7 ms, LayerNorm backward 1.2 ms, `encode_mz` 0.8 ms | [log] scratch profile `gemsprof/compile3.log`, 30 steps |
| GeMS padding | 55% of token slots and 39% of attention pairs hold real peaks | [measured, CPU] 200 random batches from `counts.npy` |
| Encoder-only step (screens) | About 57 ms (17.5 steps a second). The kNN search's `topk` takes 11.3 ms of it, the search GEMM kernel about 5 ms | [log] screen logs; `outputs/profiling/encoder-only-base.log`, 20 steps |
| Full fine-tune epoch (`ft-declr-h`) | 6:31: training 4:22 at 8.67 steps a second (115 ms a step), validation sampling 1:25, refresh about 44 s | [log] `outputs/training/logs/ft-declr-h.log` |
| Denoiser, per sample and step | Cross-attention key and value projections are 11-29% of the FLOPs at 192 condition tokens and 6-17% at 100 | [measured, CPU] FLOP count |

## Ranking

| # | Optimisation | Processes | Expected gain | Exactness | Effort |
|---|---|---|---|---|---|
| 15 | [Blocked two-stage top-k in the kNN search](#15-blocked-two-stage-top-k-in-the-knn-search) | Screens, fine-tunes, validation, prediction | 5-13% of a screen step, 3-7% of a fine-tune step [est.] | Numerically equivalent: same values; slots differ only among ties at the 256th score [measured, CPU] | 15 lines |
| 16 | [Packed (varlen) peak encoder](#16-packed-varlen-peak-encoder) | GeMS, screens, fine-tunes, refresh, validation, prediction | GeMS step 29 to about 19.5 ms (−33%); about 10% of a screen step and 5% of a fine-tune step; refresh about −45% [est.] | Numerically equivalent | 100-150 lines |
| 17 | [Cross-attention key and value cache in the sampler](#17-cross-attention-key-and-value-cache-in-the-sampler) | Validation sampling, prediction, decoder benchmark, sampling probes | 8-15% of sampling GPU time [est., from a CPU FLOP count] | Bitwise in eager; numerically equivalent compiled | 40 lines |
| 18 | [fp16 autocast on pre-Ampere Kaggle GPUs](#18-fp16-autocast-on-pre-ampere-kaggle-gpus) | Kaggle prediction, with the memory bank, Part 1 #5 and #16 | Unmeasured; a guess of 1.5-3× on Kaggle sampling | Behaviour-changing (rounding) | 10 lines |
| 19 | [Fewer denoising steps with the composed posterior](#19-fewer-denoising-steps-with-the-composed-posterior) | Validation, prediction, decoder benchmark, sampling probes | −50% of sampling at 25 steps | Behaviour-changing | 20 lines |
| 20 | [Static shapes and `max-autotune` in GeMS](#20-static-shapes-and-max-autotune-in-gems) | GeMS pretraining | 0-8% [est.], for minutes of compilation on a cold cache | Numerically equivalent | 2 lines |
| 21 | [Small items](#21-small-items) | Sampling | Under 0.5% | Statistically equivalent | 3 lines |

The candidates that did not survive are [below](#not-worth-it).

## 15. Blocked two-stage top-k in the kNN search

- **Target:** `EmbeddingMemory.search` (`modeling/memory.py:71-105`), line 80:
  `(part @ self.embeddings.T).topk(FETCHED, dim=1)` over 2,539,608 rows. `SpectrumEncoder.neighbour_prior`
  (`modeling/encoder.py:96`) calls it in every training step of screens and full fine-tunes, and in validation and
  prediction. The refresh does not search.
- **Cost now:** each chunk's score matrix is 256 × 2.54M bf16, 1.3 GB. In the encoder-only profile, `topk` took
  11.3 ms a step: a multi-block radix select that makes two digit-count passes (`computeBlockDigitCounts`, 1.5 ms
  each) and a gather pass (`gatherTopK`, 3.1 ms) over the matrix, for about 1.75 chunks a step. The search GEMM kernel
  took about 5 ms. So the top-k is about 20% of a 57 ms screen step and 10% of a 115 ms fine-tune step [log].
- **Change:** view the first 155 × 16,384 columns as (queries, 155, 16,384) without a copy, and take
  `topk(256, dim=2, sorted=False)` per block. Add the block offsets to the slots and append the 88 tail columns. Then
  run one sorted `topk(256)` over the 39,768 candidates. The global top 256 lies inside the union of the per-block top
  256s, so the values are the same. One thread block selects each 32 KB block from cache, so the 1.3 GB matrix is
  read about once instead of three times. The second stage reads 6% of it.
- **Gain:** the top-k from 11 ms to 3-5 ms a step [est.]: 5-13% of a screen step (0.5-1.5 min per 18-minute screen),
  3-7% of a fine-tune step (about 1 min per 35-minute run). The CPU check below gives no GPU timing.
- **Exactness:** the check used 16 random queries against 2,539,608 random 64-dimensional bf16 rows. Block sizes 4,096,
  16,384 and 65,536 all returned the same 256 values in the same order, and the slots above the 256th value were the
  same in every row. All 31 slot differences were among entries tied at the 256th value (315 tied entries)
  [measured, CPU]. The radix select already breaks ties arbitrarily. In `search`, a different tied slot can change
  which duplicate owner is kept, at the same score. Numerically equivalent.
- **Further step, only if the search stays above about 8 ms a step:** a fused Triton kernel, a matmul whose epilogue
  keeps rows at or above a threshold.
  - The threshold costs little. The 256th best score over any subset of rows, such as a strided 1/16 of the bank,
    is at most the true 256th best, so filtering at it is exact. It keeps about 4,096 candidates a query.
  - The kernel never writes the 1.3 GB matrix, and one launch serves all of a step's queries, so the bank is read
    once a step.
  - About 150 lines of Triton plus a capacity check; on the T4 it needs fp16 (#18).
  - Empty rows (owner −1) score 0 and can take top-256 slots while the bank fills during epoch 0. Skipping them in
    the kernel changes results in that phase only.
- **Alternatives rejected:** FAISS's exact GPU search also fuses the k-selection. But it is a dependency outside the
  Kaggle image, and it takes fp16 rather than bf16, so neighbours would change at score boundaries. Approximate
  indexes (IVF) would change neighbours to save a part of the step that is not large enough to justify it.
- **Risk:** low; the block size is a constant to tune.
- **Validate:**
  - On the GPU, run a micro-benchmark with 300 queries against the live bank, or a random normalised 2.54M × 256
    bf16 bank. Time the current line against block sizes 4,096, 16,384 and 65,536, and check that the sorted values
    are equal.
  - Then run `profile_finetune.py` with `trainer.encoder_only` for steps a second, and compare same-seed losses over
    1,500 steps, as in the bf16-bank check.

## 16. Packed (varlen) peak encoder

- **Target:** `LightPeakEncoder.forward` and `encoder_layer` (`modeling/peaks.py:50-93`).
  - It is the one encoder behind every process: GeMS (`EncoderPretrainingModule.detection`), screens and fine-tunes
    (`SpectrumBackbone.backbone_tokens`), the refresh (`refresh_memory`), validation and prediction.
  - Its inputs come from `GemsSpectra.collate` (`data/gems.py:26`) and `spectrum_tensors` (`data/dataset.py:210`),
    which already know every spectrum's peak count.
- **Change:**
  - Run every encoder layer on the valid tokens only, as one (T, 256) tensor plus `cu_seqlens`. Attention uses
    `torch.nn.attention.varlen.varlen_attn` instead of masked SDPA. In torch 2.11 it is a FlashAttention custom op
    with an autograd formula and a fake kernel, so it compiles.
  - The collate functions emit the flat token index, `cu_seqlens` and the token total as host values, so nothing
    calls `nonzero` and nothing syncs.
  - The GeMS corruption (`clean_masses`) stays on the padded (512, 100) layout, and the encoder gathers from it
    afterwards.
  - The output is scattered back to (B, 101, 256) once at the end, so `assemble`, `BitPredictor.logits` and the
    detector are unchanged. The refresh needs only the precursor tokens, `tokens[cu_seqlens[:-1]]`, and no scatter.
- **Relation to Part 1:** it extends Part 1's
  [padding-free per-token layers](transfers.md#found-on-the-way-not-transfers) to attention. It also replaces #4 for
  the refresh: batches stay the same, with no bucketing and no new shape per sort.
- **Gain [est.]:**
  - **GeMS**, at 55% token and 39% pair fill:
    - GEMMs 11.8 ms to about 7 ms.
    - GELU, LayerNorm and `encode_mz` kernels 6.7 ms to about 4 ms.
    - Attention 4.6 ms to 1.2-1.8 ms, from 39% of the pairs and flash kernels in place of the masked cutlass ones,
      whose backward here takes three times their forward.
    - In total, a step goes from about 29 ms to 19-20 ms, about 19.5 ms with the fixed token budget below. A pass goes
      from 43 to about 29 minutes, if the loader keeps up.
  - **Screens and fine-tunes:** about 300-450 spectra a step (1.75 search chunks of 256 in the profile), filling 60% of
    token slots and 50% of pairs (Part 1 #4). That is about −35% of the peak encoder: about 10% of a screen step and 5%
    of a fine-tune step.
  - **Refresh:** 37-44 s to about 20 s an epoch. With the screen-step gain, that is about 2.5 minutes of an 18-minute
    screen.
- **Exactness:** numerically equivalent.
  - Padded keys are already masked, and every consumer discards padded queries, so the valid outputs depend on the
    same values. Only the kernels differ.
  - Batches are unchanged, so ELECTRA's in-batch donors are too, which bucketing would change.
- **Risks:**
  - **The Kaggle GPU:** FlashAttention needs sm80, and Kaggle's T4 is sm75. Prediction needs another attention on the
    same packed layout. One is FlexAttention with a document mask, which runs on both GPUs (fp16 on the T4, #18).
    Another is SDPA on nested (jagged) tensors. If FlexAttention comes within about 10% of `varlen_attn` on the 3090,
    use it everywhere. Otherwise the attention call branches on device capability. That is a hardware dispatch, not a
    legacy path, but it is still two paths to keep equal.
  - **CUDA graphs:** #9 needs constant shapes, so pad each GeMS batch's packed tokens to a fixed budget of 32,768.
    Split the tail into a fixed number of short dummy sequences, so that `cu_seqlens` keeps its length and no dummy
    sequence attends over thousands of tokens.
    - Over 20,000 random batches the total was 28,326 ± 663 tokens, at most 31,347 [measured, CPU].
    - 32,768 is 6.7 standard deviations above the mean; the collate should raise if a batch exceeds it.
    - Token fill is then 86%.
  - **Loader:** the GeMS loader gave 55 batches a second with 12 workers. At about 50 steps a second it would nearly
    bind, so measure it with 16-24 workers; the machine has 32 CPUs.
  - **CPU-bound steps:** at about 19 ms a step, the CPU's launch work per step comes closer to the GPU's. That makes
    #9 worth more.
- **Effort:** 100-150 lines across `peaks.py`, the two collate functions and `refresh_memory`.
- **Validate:**
  - On the GPU, take the maximum difference of the valid output tokens against the padded encoder, on 10 GeMS and 10
    fine-tune batches, in train and eval.
  - Measure step time and peak memory with `profile_gems.py`, the scratch copy of `profile_pretraining_step.py` in the
    session scratchpad's `gemsprof/`.
  - Compare same-seed GeMS losses at 1k and 5k steps against `pre-clean`, as for the attention change.
  - Measure steps a second with `profile_finetune.py` and `trainer.encoder_only`, and the refresh time per epoch.

## 17. Cross-attention key and value cache in the sampler

- **Target:** `GraphLayer.forward` (`modeling/graph.py:253-283`) calls
  `self.cross(queried, tokens.values, tokens.values, ...)`.
  - In sampling, each layer projects the condition tokens to keys and values again at each of the 50 steps
    (`denoise_bonds`, `inference/generation.py:271-292`).
  - `sample_graphs` gives each sample its own copy of its molecule's tokens (`tokens.select(owned)`, `:325`). The
    copies are padded to the batch's widest molecule: up to 128 spectrum tokens plus 64 bit tokens, and padded slots
    are projected too.
  - `self.condition(tokens.summary())` (`graph.py:401`) does not change across steps either.
- **Change:**
  - Before the step loop, compute each layer's keys and values once per sample batch, from `cross.k_proj_weight`,
    `cross.v_proj_weight` and the matching thirds of `in_proj_bias`. Compute the condition summary once too.
  - Pass them to the denoiser, and attend with `F.scaled_dot_product_attention` on the projected queries, then
    `cross.out_proj`. That is the same maths as `nn.MultiheadAttention` with separate key and value weights.
  - Training (one call per graph) computes them inline through the same function, so there is one path.
  - Memory is 5 layers × 512 samples × 192 tokens × 1,024 bf16 values, about 1 GB per sample batch. Stored per
    molecule instead of per sample it is 16-64 times less, at the cost of a gather per layer.
- **Gain:**
  - At 192 tokens, the projections are 11% (45 atoms), 18.5% (30) and 29% (20) of the denoiser's FLOPs; at 100
    tokens, 6-17% [measured, CPU, `FlopCounterMode` on `GraphDenoiser` with the baseline config].
  - The pair path is memory-bound, so the share of time is lower: 8-15% of sampling GPU time [est.].
  - That is about 7-13 s of a full fine-tune's 85 s validation, and the same share of prediction, the decoder
    benchmark and the sampling probes.
- **Exactness:** in eager, the same GEMM on the same input gives the same keys and values, so outputs are bitwise
  identical. Compiled, fusion choices can differ: numerically equivalent. The random stream is unchanged.
- **Risk:** low. Parameter names stay the same, so checkpoints load as before.
- **Validate:** take the maximum difference of `denoise_bonds` logits with and without the cache on one validation
  sample batch; it should be 0 in eager. Then time `validate_checkpoint.py` or `benchmark_decoder.py` on the GPU.

## 18. fp16 autocast on pre-Ampere Kaggle GPUs

- **Source:** the [generation audit](../../evaluation/generation-audit.md) (B6) and the
  [closed tooling ideas](../../../backlog/closed-ideas.md#validation-and-tooling). Prediction runs bf16 autocast
  (`scripts/pipeline/predict.py:79`), and neither the T4 (sm75) nor the P100 (sm60) has bf16 tensor cores. It has not
  been measured. This item adds the other code the dtype reaches.
- **Couplings:**
  - **Memory bank:** the bank is a bf16 buffer, and `search` and `update` cast to bf16 explicitly
    (`modeling/memory.py:79, 196`). Under fp16 autocast, both matmul operands would be cast in every chunk: the 1.3 GB
    copy that the bf16 bank removed. Cast queries and updates to `self.embeddings.dtype` instead, and convert the
    loaded bank to fp16 once in prediction. The conversion is exact for normalised components above 6e-5, since fp16
    has more mantissa bits.
  - **Attention:** PyTorch's memory-efficient SDPA supports bf16 only on sm80 and newer. On the T4, bf16 attention in
    the peak encoder, mixing layer, detector and denoiser cross-attention falls back to the math kernel, which
    materialises the attention weights. fp16 keeps the efficient kernel.
  - **Triton:** Part 1 #5 (compiling the denoiser for prediction) and #16's FlexAttention option go through Triton.
    Its bf16 support on sm75 is unverified, and fp16 is supported.
  - **Range:** masks use −1e4, inside fp16's 65,504, and softmax and LayerNorm run in fp32 under autocast. Whether the
    pair activations stay inside fp16's range is unchecked.
- **Change:** `torch.autocast(device.type, dtype=torch.float16)` in prediction on every GPU, so there is one path; on
  the 3090, fp16 and bf16 run at the same tensor rate. Training and validation stay bf16.
- **Gain:** unmeasured. The T4's fp16 tensor peak is 65 TFLOPS, and it has no bf16 tensor cores. The sampler is partly
  memory-bound, which the dtype does not change, so 1.5-3× on Kaggle sampling is a guess [est.]. Within the 9-hour
  limit, time buys samples (Part 1 #5).
- **Exactness:** behaviour-changing in rounding: fp16 has 3 more mantissa bits than bf16 and far less range.
- **Validate:** on the 3090, run `predict.py` on the visible test in bf16 and in fp16, and check that all logits are
  finite and the candidates and ranks agree. Then time both in the Kaggle dry run that the backlog already needs.
- **Related, Kaggle only:** the generation audit's split of molecules across both T4s.

## 19. Fewer denoising steps with the composed posterior

- **Evidence:** the backlog's [fewer steps, more samples](../../../backlog/untried-ideas.md). With the exact two-step
  posterior, 25 steps found 23.4% from noise on `unfold-e5`, as 50 steps did. It is not implemented, and no current
  decoder has been checked.
- **Target:** `denoise_bonds` (`inference/generation.py:271-292`) steps by one, and `BondDiffusion.previous` and
  `previous_hydrogens` (`modeling/diffusion.py:58, 104`) use the one-step `alphas[step]`. With uniform or per-atom
  marginals the kernels compose: the transition from step s to step t has α = ᾱ_t / ᾱ_s.
- **Change:** pass the target step, and build the posterior from `transition(alpha_bars[step] / alpha_bars[target])`
  and `transition(alpha_bars[target])`. `refine_drafts` starts at `refine_start` (5) and must land on the same grid.
  The number of sampling steps becomes a setting, a parameter to vary.
- **Gain:** −50% of sampling at 25 steps.
  - About 42 s of the 85 s validation in each full fine-tune epoch, 3.5 minutes a run.
  - Half of prediction, the decoder benchmark and the sampling probes.
  - The backlog plans to spend the saved time on samples instead.
- **Exactness:** behaviour-changing.
- **Validate:** on the current decoder, run the 503-molecule validation at 64 samples, the Kaggle setting. Compare
  found and MRR at 50 and 25 steps, then at 25 steps with twice the samples.
- **Effort:** about 20 lines.

## 20. Static shapes and `max-autotune` in GeMS

- **Target:** `EncoderPretrainingModule.setup` (`training/encoder_pretraining.py:34-36`) compiles with `dynamic=True`.
  But every GeMS batch is 512 × 101: 18% of spectra have 100 peaks, and the loader drops the last batch. After #16 it is
  one fixed token budget.
- **Change:** first `dynamic=False`, then `mode="max-autotune-no-cudagraphs"`, or `"max-autotune"` together with #9.
  Autotuning picks Triton GEMM templates where they are faster and fuses bias and GELU into their epilogues; the GELU
  kernels take 2.7 ms of a step now.
- **Gain:** 0-8% [est.].
- **Cost:** on a cold cache, autotuning takes minutes per GEMM shape, several minutes at the start of a run. The result
  is cached under `TORCHINDUCTOR_CACHE_DIR` if every launcher sets it (Part 1 #7).
- **Not elsewhere:** shapes vary per batch in fine-tunes and in decoder pretraining, which recorded about 310 graphs
  in 5,000 steps.
- **Exactness:** numerically equivalent.
- **Risk:** a batch without a 100-peak spectrum costs one more static compile, within `recompile_limit` 32.
- **Validate:** run `profile_gems.py` with each setting and record compile time, step time and peak memory. Do it after
  #9 and #16, since both change the graph.

## 21. Small items

- **Skip the last posterior draw:** at step 1, `denoise_bonds` calls `previous` and `previous_hydrogens`, then
  discards their result, because `solve_bonds` reads `clean` and the hydrogen logits. Skipping them is under 0.5% of
  sampling. The batch's outputs are the same; later batches' random draws shift (statistically equivalent).

## Not worth it

- **Gradient checkpointing or other activation savings:** memory binds nowhere in training. GeMS peaks at 1.7 GiB and
  a fine-tune at 7.1 GiB, on a 24 GiB card. Checkpointing adds about a third more compute, and bigger batches would
  change the optimisation, not the speed of a step whose GEMMs already have 28,000-52,000 rows. Sampling stores no
  activations; Part 1 #12 bounds its memory.
- **Another optimiser:**
  - Fused AdamW over 51.3M parameters reads and writes about 1.4 GB a step: about 1.5 ms of a 115 ms fine-tune step
    (1.3%), and about 3.5% of a 37.6 ms decoder-pretraining step. GeMS's encoder has about 2.5M parameters.
  - 8-bit states would save under 1% and change the optimisation; `bitsandbytes` is not in the Kaggle image. ZeRO
    needs more than one GPU.
- **bf16 for the remaining fp32 parts:** the losses are reductions over (128, 4,096) or smaller, the search already
  multiplies in bf16, and the graph features stay fp32 for Part 1's [TF32 reason](transfers.md#not-worth-transferring).
- **Async prefetch to the GPU, side streams, GPU-side collation:** Lightning already copies pinned batches with
  `non_blocking=True` (`lightning_fabric/utilities/apply_func.py:102`). A GeMS batch is about 0.4 MB and a fine-tune
  batch a few MB: under 0.5 ms a step.
- **Overlapping the refresh or validation with training:** the refresh needs the epoch's final weights, validation
  needs the refresh, and all three are GPU-bound. Overlapping the search with the mixing layer on a second stream fails
  the same way: both fill the GPU.
- **Early exit for converged samples:** the output depends only on the last step's `clean` and hydrogen logits, and no
  test of convergence leaves the distribution unchanged. Dropping rows would also change shapes inside the loop.
- **Concatenated `GraphLayer` projections** (edge multiply and add; query, key and value; endpoint sum and product;
  the four global FiLM layers):
  - exact, but the pair path's cost is its (B, N, N, 512) outputs, not reading the 64-channel edges twice. The gain is
    under 2%;
  - it either renames parameters, which breaks every decoder checkpoint, or concatenates weights on every call.
- **Fused LayerNorm and Linear:** inductor already fuses LayerNorm with the bf16 cast
  (`triton_per_fused__to_copy_add_native_layer_norm...` in the GeMS profile). GEMM epilogue fusion is #20.
- **Smaller checkpoints:** the memory bank is 1.3 GB of the 2.0 GB `last.ckpt`. But in `ft-declr-h`, startup and all 5
  saves took about 77 s outside the epoch bars (34:44 against 33:27). Dropping the bank would save under 1% and change
  resumed runs.
- **Compile-cache reuse:** the FX graph and AOTAutograd caches are on by default in torch 2.11 and persist under
  `TORCHINDUCTOR_CACHE_DIR` (14 GB now). Epoch 0 is only 30-35 s slower than later epochs, in screens and full
  fine-tunes alike. Part 1 #7 gives every launcher the same cache.
- **Memory-mapped caches and data preparation:** spectra, GeMS peaks and structure graphs already open with
  `mmap_mode="r"`. Preparation is a one-off, content-addressed and already pooled (`data/structures.py:157`).

## How the CPU numbers were taken

Scratch scripts in the session scratchpad's `opt-new/`, run at nice 19 with 4 threads next to the live run:

- **Fill and token budget** (`fill.py`, `budget.py`): `counts.npy` of `data/prepared/gems-a` only, spectra with at
  least 5 peaks, plus the precursor token. 200 batches of 512 for fill, 20,000 for the budget.
- **Key and value FLOPs** (`kv_flops.py`): `FlopCounterMode` on one `GraphDenoiser` forward, baseline config, 4
  chain graphs. Keys and values are counted as 5 layers × 2 projections × tokens × 256 × 512 × 2.
- **Blocked top-k** (`blocked_topk.py`): bf16 scores of 16 random normalised queries against 2,539,608 random
  normalised 64-dimensional rows; single `topk` against the blocked version.
