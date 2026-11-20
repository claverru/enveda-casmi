# Training speed

What was profiled and fixed in decoder pretraining, fine-tuning, encoder-only screens and GeMS-A encoder
pretraining, what was rejected and why, and the profilers. Numbers are steady state after compilation on the RTX
3090; the 2026-11-05 pretraining and fine-tuning numbers are for the joint-hydrogen rewiring recipe.

## Pretraining: what was fixed

| Step | Rate | Change |
|---|---|---|
| Start | about 14 steps a second | A shape-dependent loop forced recompiles; past dynamo's limit of 8, steps ran uncompiled |
| Fixed loop | 20.8 | `fragment_features` uses a fixed `REACH_SQUARINGS` (7, enough for 80 atoms, same output) |
| Fused AdamW | 21.7 (+34% in the real loop) | `fused=True`; gradients clipped directly, see below |
| CUDA graphs | 24.8, then 26.6 in the live 5M run | `pretraining_losses` compiled with `mode="reduce-overhead"` |

The full 5M pretraining (`pretrain-5m-rewire`, 3 passes, 122,064 steps) took 1 h 16 min: 28.6, 23.9 and 23.0
minutes per pass, against 2 h 50 min for `pretrain-5m` on the old code.

Each fix kept the training losses equal to the baseline within the noise of two repeated baseline runs (same seed
and batches).

- **Recompiles.** Python loops or branches whose count depends on a tensor size become dynamo guards, and every new
  value recompiles. Over the limit, dynamo silently runs eagerly. Check with `TORCH_LOGS=recompiles`; the warning
  `hit config.recompile_limit` means steps are running uncompiled. `DecoderPretraining.on_fit_start` raises
  `recompile_limit` to 32 as a margin.
- **Launch-bound steps.** The step issued about 1,690 kernels, roughly 30-35 ms of CPU, so the GPU idled on narrow
  batches. Compiling the whole loss function (`pretraining_losses`: fingerprint tokens, `graph_losses` and the sum),
  not just the denoiser, removed most eager kernels.
- **Fused AdamW with clipping.** Lightning refuses gradient clipping with a fused optimiser ("does not allow for
  gradient clipping because it performs unscaling of gradients internally"), a check meant for fp16 loss scaling
  that does not apply to bf16. `DecoderPretraining.configure_gradient_clipping` calls `torch.nn.utils.clip_grad_norm_`
  on the optimiser's parameters instead.
- **CUDA graphs.** They need every op in the graph on the GPU. Under `dynamic=True`, dynamo lifts Python floats it
  sees (config loss weights and similar) to 0-d CPU float64 inputs; graph partitioning then splits off CPU
  partitions, and an inductor-generated CPU kernel in the backward segfaulted. `torch._dynamo.config.specialize_float
  = True` makes them constants, after which every graph is cudagraphable (`TORCH_LOGS=cudagraphs` shows "1
  cudagraphable, 0 non-cudagraphable"). `fallback_random` did not help. Each step calls
  `torch.compiler.cudagraph_mark_step_begin()`, and logged values are cloned, because graph outputs are overwritten by
  the next replay. About 310 graphs, one per batch shape, were recorded in 5,000 steps, with no extra peak memory
  (4.3 GiB).
- **Not bottlenecks:** the data loader (240 batches a second, 8 ms per collate of 108 molecules), padding (batches
  come from size-sorted pools of 6,400), the progress bar and clipping together (1.8 ms a step).
- **Rejected:** bfloat16 for the reachability products (identical output, no measurable gain).
- **Rejected (2026-11-11):** a bfloat16 pair-attention softmax. Training is already bf16-mixed; the only fp32 tensor
  left on the pair path is the softmax over the (B, N, N, heads, head_dim) attention, which autocast upcasts. Moving
  it out of autocast (`graph.py` `attend`) was slower in `profile_pretraining_step.py` compiled on 80 batches: 59.4 ms
  against 57.1 ms a step. Inductor already fuses the mask, softmax and product, so the fp32 tensor is never stored.
- **Why the loop was launch-bound** (`pretrain-5m-rewire` before CUDA graphs, 19.4 steps a second): 57% of steps are
  narrow batches (width under 30, capped at 128 molecules, half the pairs or fewer), which the GPU finished before the
  CPU had issued the next step, while wide batches were GPU-bound. The driver's launch queue (about 1,000 entries)
  holds less than one step, so wide batches could not bank work for narrow ones; the main and autograd threads
  together saturated one core.
- **Not needed after CUDA graphs:** width-bucketed sampling (12 buckets give 12-16 shapes for 9.5% more pair work)
  and filling narrow batches past 128 molecules up to the pair cap (30-45% more molecules a second without graphs,
  but it changes the batch size and the schedule, so it is a training experiment, not a speed fix).

## Fine-tuning: what was fixed

Measured on 2026-11-05 with `scripts/adhoc/profile_finetune.py`, decoder from `pretrain-5m-rewire`, fold 0. The
baseline epoch was about 11 minutes: 2,286 training steps at 166 ms (about 380 s), the kNN-memory refresh (90 s),
4 validation batches of generation (174 s) and about 60 s of validation setup.

| Change | Effect |
|---|---|
| `MoleculeModule.setup` compiles `self.losses` (encoder and every loss) and the denoiser, `dynamic=True` | Step 166 ms to 120 ms (6.0 to 8.4 steps a second, +39%), peak memory 8.3 to 7.1 GiB; validation batches 174 s to 117 s because sampling uses the compiled denoiser |
| `EmbeddingMemory.search`, `update` and `formula_votes` kept eager (`torch.compiler.disable`) | They are a matmul, a top-k, a buffer write and CPU work; leaving them out avoids loop-count and mutation guards |
| Recompile fixes: `use_duck_shape = False`, contiguous padding from `SpectrumEncoder.assemble`, memory average computed in `load_structures`, `shape_padding = False` | 14 recompiles to 8, all one-time; compile cost about 3.5 minutes per run, so it pays off from the first 5-epoch run |
| `coalesce_tiling_analysis = False` | Works around an inductor assertion (`get_pw_red_splits`) when compiling the whole loss |
| Validation losses stay eager | Compiling them under inference mode hit a dynamo guard bug (dispatch-key mismatch on the NumPy formula votes) |
| Fused AdamW with gradient clipping in `ClippedModule` (`training/runs.py`, shared with pretraining) | About 1% here, since the step is GPU-bound |
| `generation.sample_batch` 128 to 512 | Validation sampling about 18% faster on small and medium molecules, none on the largest batch; peak 7.8 GiB there |

Parity: same-seed losses over steps 100-600 match within run-to-run noise. Two eager baselines differ by .0065 in
total loss; the compiled run lies inside that band, and its graph loss differs by .0045 against a standard error of
about .005, because compiled code draws different random noise steps. Fused AdamW alone matches the eager baseline
exactly.

Expected epoch: about 9 minutes instead of 11.

## Encoder-only and the memory bank (2026-11-08)

Profiled with an encoder-only copy of `scripts/adhoc/profile_finetune.py` (`trainer.encoder_only`, fold 0, 1,500
steps, last 300 timed), logs `outputs/profiling/encoder-only-{base,bf16}.log`.

| Change | Effect |
|---|---|
| kNN memory bank stored in bf16 instead of fp16 (`EmbeddingMemory.embeddings`, search queries and updates) | Autocast had cast the 2.5M × 256 fp16 bank to bf16 for every search chunk (a 1.3 GB copy each time); the matmul already ran in bf16, so results are unchanged. Encoder-only 12.17 to 15.54 steps a second (+28%), peak 6.9 to 5.7 GiB; the full fine-tune runs the same search. Same-seed losses over steps 100-1,499 match (fingerprint .04231 against .04238, retrieval .12576 against .12580, formula .0068 against .0069) |

Per encoder-only epoch: about 2.5 minutes of training, a 90 s memory refresh and seconds of validation. The kNN
search (matmul and top-k over 2.5M rows) is about 16 ms of each step; exact top-k needs a custom kernel to go
faster.

Rejected, with the reason:

- A factorised pair bias: sin(a − b) expansions turn the pair MLP's first layer into a batched matmul of per-token
  features. It is exact (2e-7 against a float64 reference, where the float32 pair differences of the current code
  are off by up to .011), but 3-40× slower: the inner dimension is 32 and the output doubles the hidden channels,
  and the pair cost is memory traffic, not trigonometry.
- Refresh batches sorted by peak count, to cut padding (49% of pair positions are padding): every batch changes
  shape, the caching allocator fragments past the card, and under WSL the overflow pages to shared system memory,
  so identical kernels ran 6× slower (660 against 97 ms per full-width batch). Constant shapes keep the refresh
  inside the 24 GB. The same paging made a 21 GiB benchmark take 1.5 s per call.
- Range-reducing the pair phases before sin and cos: not the bottleneck (16 ms per full batch), and slower (30 ms).
- Compiling the backbone for the refresh: 99 to 86 ms per batch, not worth the compile risk.

## GeMS-A encoder pretraining (2026-11-10)

Profiled with a scratch copy of `profile_pretraining_step.py` on 120 preloaded batches (batch 512, compiled losses,
fused AdamW), objective `replaced` with the clean draw. The loop was GPU-bound (the driver's command buffer full);
the data loader gives 55 batches a second against 23.5 steps, collation 2 ms, and every batch is 100 peaks wide.

| Change | Step | Steps a second |
|---|---|---|
| Start | 42.6 ms | 23.5 (one pass about 58 min) |
| `encode_mz` (`modeling/peaks.py`): only the range reduction (multiply by precomputed inverse wavelengths, take the fractional turn) in float64, sin and cos in float32 | 36.6 ms | 27.3 |
| `LightPeakEncoder` runs its `nn.TransformerEncoderLayer`s through `encoder_layer`: one in-projection viewed as q, k, v and `scaled_dot_product_attention` with the padding mask; same parameters and state-dict keys | 29.3 ms | 34.2 |

- **Why `encode_mz`:** float64 sin and cos run at 1/64 rate on the 3090; the fused kernel was 6.6 ms of each step
  (16%). The new features differ from the old by at most 6e-7. An all-float32 Dekker split was 3× faster again but
  differs by 3e-6; not needed.
- **Why the attention path:** `nn.MultiheadAttention`'s packed in-projection is split by `select`, whose backward
  writes zero-filled full-width buffers (4.4 ms a step over 3 layers). Viewing the projection and unbinding avoids it.
  Outputs equal the old `nn.TransformerEncoder` exactly (max difference 0, train and eval).
- **Real loop:** about 32 steps a second averaged over the first 17k steps of a real pass, including compilation, so a
  pass takes about 43 min instead of 58. Same-seed losses match `pre-clean`: total loss .3051 / .1684 / .1132 at steps
  1k / 5k / 15k against .3050 / .1677 / .1129, accuracy .8848 / .9362 / .9585 against .8849 / .9366 / .9587 (the
  schedule now decays smoothly rather than by cosine, a separate change).
- **Shared code:** both changes are in the encoder used by screens, fine-tunes and the kNN-memory refresh.
- **Padding:** removed without changing batches by the packed peak encoder of the
  [optimisation pass](#optimisation-pass-2026-11-10).
- `pretrain_encoder.py` does not pass `trainer.limit_train_batches` to the trainer, so a short check run needs to be
  stopped by hand.

## Compiler pitfall: one-molecule batches

Under `torch.compile(dynamic=True)` (torch 2.11.0+cu130), an `index_add` into a length-1 tensor of a computed input
is wrong, so a batch of one molecule gave an infinite formula loss and a zero formula gradient while eager stayed
finite. `SizeBatchSampler` (`data/dataset.py`) therefore never forms a one-molecule batch (`MIN_BATCH = 2`); the
trace, the rejected fixes (`backed_size_oblivious`, an eager branch, a padded `chosen_nll`) and the fine-tune check
are in the [depth audit](../research/encoder/depth-audit.md#follow-up-the-non-finite-formula-loss-2026-11-13).

## Optimisation pass (2026-11-10)

The [optimisation review](../research/review/2026-11-10-optimisation/INDEX.md) implemented in its
[order](../research/review/2026-11-10-optimisation/implementation-order.md), on the 3090. Every kept change is
bitwise or numerically equivalent (differences at bf16 rounding); none changes sampling or training behaviour.

| Process | Before | After | Changes |
|---|---|---|---|
| GeMS step, compiled (batch 512) | 30.1 ms | 15.6 ms; real loop 57 steps a second with compilation and loader, a pass about 25 min | packed encoder |
| Encoder-only screen step | 56-59 ms | 46.5 ms | fused search, packed encoder, view-split mixing and detector |
| kNN search, one 256-query chunk | 15.3 ms | 7.3 ms | fused search |
| kNN-memory refresh, one epoch | about 37 s | 24.5 s | packed encoder |
| Validation-setup nearest Tanimoto, 1,846 molecules | 114 s | 0.3 s | GPU matmul of unpacked bits |
| Prediction, 400 visible-test molecules × 64 samples | 424 s | 162 s | compiled denoiser, one sampling stream, fp16, and the above |

**Kept (code):**

- **Packed peak encoder** (`modeling/attention.py`: `PackedLayout`, `packed_layer`): every encoder layer runs on the
  valid tokens only, with `varlen_attn` (FlashAttention) for half precision on sm80 and no dropout, otherwise padded
  SDPA from the packed layout (the T4). The collates (`spectrum_tensors`, `GemsSpectra.collate`) carry
  `peak_tokens`, the host-side token total. Batches are unchanged, so ELECTRA's in-batch donors are too. Same-seed
  GeMS losses at 1k / 5k steps: .3126 / .1682 against .3130 / .1680, accuracy .8825 / .9364 against .8824 / .9365.
  Outputs match the padded encoder exactly in fp32 and to bf16 rounding (relative 5e-3) under autocast.
- **Fused kNN search** (`modeling/search.py`): a threshold from a 1/16 strided sample of the bank (the 256th best
  there, minus 1/256, is a lower bound on the true 256th), then a Triton matmul that keeps only scores above it
  (at most about 7k of 2.54M rows a query, capacity 16,384), then one small `topk`. Same 256 values as
  `(queries @ bank.T).topk(256)`; slots differ only among ties. Survivors are sorted by row before the final
  `topk`, since the kernel writes them in atomic order and tied scores would otherwise pick different rows from run to
  run (the `pool-prior` probe's exact rebuild check caught it). Falls back to the plain search on overflow (an
  empty bank in epoch 0), for a non-bf16 bank and before sm80.
- **Sampler key and value cache** (`GraphDenoiser.prepare`, `CrossCondition`): each layer's cross-attention keys and
  values and the condition summary are computed once per sample batch instead of at each of the 50 steps.
- **View-split attention in the mixing layer and the detector** (`encoder_layer`, `decoder_layer`): 3.4% of an
  encoder-only step.
- **Nearest Tanimoto** (`evaluation/similarity.py`), **packed-key formula votes** (`vote_shares`, bitwise, 46×
  faster), **one host transfer in `formula_votes`**, **cached peak hashes** (`peak_hashes.npy` in the spectra cache)
  and **uint8 bonds to the RDKit pool**.
- **Prediction** (`scripts/pipeline/predict.py`): compiled denoiser (`compile_denoiser`, shared with training), all
  molecules encoded first and sampled in one size-sorted stream, fp16 autocast with an fp16 bank. Overlap with the
  bf16, per-16-molecule original equals the overlap of two runs of the same code (top-1 the same for .777-.792 of
  molecules, Jaccard .17-.18). It has run on the Kaggle T4 in every submission since ([submissions](../research/evaluation/timstof-eval-set.md)).
- **Pair-capped sample batches** (`sample_chunks`): 512 samples up to 60 heavy atoms, fewer above, so sampling
  memory is bounded on a 16 GB T4.
- **Launch environment:** `runner.sh`, `queue.sh`, the `justfile` and the Kaggle notebook all set
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the `justfile` also sets `TMPDIR` and
  `TORCHINDUCTOR_CACHE_DIR` to `~/.cache`. Decoder pretraining with CUDA graphs runs unchanged with it (58.7 against
  58.4 ms a step, losses level).

**Rejected (measured):**

- **Losses-only compiled step (#2):** no gain (59.4 against 59.2 ms). The graph break at the memory update makes the
  bit tokens a graph output, so the detector's backward runs anyway; skipping the tokens in encoder-only training
  would stop the gate parameters' weight decay and change the warm starts later fine-tunes begin from.
- **Blocked two-stage top-k (#15):** 13-25 ms against 10.3 ms for plain `topk` on the GPU, at every block size.
- **CUDA graphs in GeMS (#9):** the packed step is GPU-bound (15.3 of 15.9 ms GPU time), so at most about 4%, for a
  fixed token budget with dummy sequences.
- **`max-autotune` in GeMS (#20):** 16.6 against 15.6 ms, and 158 s of autotuning.
- **#4 (bucketed refresh)** is superseded by the packed encoder; **#21** (under 0.5%) and the eager solver loops
  were not done.

**Found on the way:**

- **Re-validation is not comparable to in-training validation.** `validate_checkpoint.py` on `ft-gate-h` gives p̂
  .0580 with the original code and .0588 with the new (paired +.0007 ± .0008, bits and formulas identical on all
  503 rows), against .0667 in the run's own epoch-4 validation (−.0087 ± .0029). The torch random stream at
  validation differs from the training process's. Compare re-validations only with re-validations.
- **bf16 sensitivity of the decoder** (synthetic tokens, not checked on real ones): bf16 against fp32 in eager flips
  34% of hydrogen argmaxes and moves bond logits by 1.4 on average (scale 2.3); compiled against eager in fp32 differs
  by .34. On the visible test, fp16 prediction agrees with bf16 at the noise level.
- **Decoder pretraining** now takes 58.4 ms a step at `graph_dim` 512 (37.6 ms was the narrower decoder).

## Fine-tuning: what is left

- **The kNN-memory refresh** (24.5 s an epoch after the packed encoder) could run less often, since training writes
  each batch's embeddings into memory, but that changes the prior's freshness and needs a metric check.
- **CUDA graphs** were not tried: the step is about 90% GPU-busy (unlike pretraining), and the memory write mutates a
  buffer inside the step.
- **Validation sampling** is GPU-bound (about 95% while busy); further gains would come from fewer samples or steps,
  which changes behaviour.

## Disk

`/tmp` is a 20 GB tmpfs here. The inductor cache defaults to `/tmp/torchinductor_<user>` and reached 15 GB after a day of
compiled runs; Lightning's atomic checkpoint save also writes a temporary copy (about 620 MB) under `TMPDIR`, so a full
`/tmp` kills runs at their first checkpoint. Set `TORCHINDUCTOR_CACHE_DIR` and `TMPDIR` to a directory on disk for
long sessions.

## Tools

- `scripts/adhoc/profile_pretraining_step.py`: steady-state step time on preloaded batches, eager or compiled, with
  an optional kernel table.
- `scripts/adhoc/profile_pretraining_loop.py`: the real Lightning loop for a set number of steps, timed over the
  last 1,000, with peak memory.
