# Optimisation transfers, 2026-11-10 (Part 1)

Status: implemented on 2026-11-10; what was kept, rejected and measured is in
[Training speed](../../../engineering/training-speed.md#optimisation-pass-2026-11-10). The estimates below are the
proposal's. It checks where each speed fix in [Training speed](../../../engineering/training-speed.md)
applies today, and where else the same or a similar change would help. Code: commit `2227ec1` plus the working tree of
2026-11-10 (`model.peak_layers`, the encoder cooldown). Optimisations that exist nowhere in the code yet are in
[Part 2](new-optimisations.md), and both parts are sequenced in the [implementation order](implementation-order.md).

Labels:

- **[measured, CPU]**: run for this review at nice 19 with 4 threads or fewer, next to the live `pre-wsd` GeMS run. The
  contention inflates the absolute CPU times; the ratios hold.
- **[log]**: read from run logs and file timestamps.
- **[est.]**: an estimate from the code and the existing profiles. The GPU was busy and was not used.

## Where an encoder-only screen spends its time

The screens are the queue's most common job (`--trainer.encoder-only --validation.molecules 2048`).
`encoder-screen-pre-clean-2p-cool` took 18 min from launch to exit [log]:

| Part | Time |
|---|---|
| Launch to first step: data-module setup and model build | about 2 min |
| Training, per epoch | 2:06-2:14 at 17-18 steps a second (2:38 in epoch 0, including about 30 s of compilation) |
| kNN-memory refresh, per epoch | about 37 s: the epoch bar's total minus the validation bar. The 92 s in training-speed.md predates the `encode_mz` and attention fixes |
| Validation of 2,048 molecules, per epoch | 15-21 s over 16 batches |

Transfers 1-4 together would cut about 4-5 min, roughly a quarter, from an 18-minute screen [est.].

## Ranking

Ranked by expected gain against effort. Exactness is one of three things. **Bitwise** means identical outputs.
**Numerically equivalent** means the same maths with different kernels or summation order. **Statistically
equivalent** means different random draws from the same distribution.

| # | Transfer | Expected gain | Exactness | Effort |
|---|---|---|---|---|
| 1 | [Word-wide popcount in `nearest_similarity`](#1-word-wide-popcount-in-nearest_similarity) | 74 to 25 ms per validation molecule at setup [measured, CPU]: about 1-1.5 min per 2,048-molecule screen, 25 s per 503-molecule fit | Bitwise | 3 lines |
| 2 | [Return only the losses from the compiled training step](#2-return-only-the-losses-from-the-compiled-training-step) | 4-8% of an encoder-only training step [est.] | Losses numerically equivalent | 2 lines |
| 3 | [Packed-key formula votes](#3-packed-key-formula-votes) | 22 to 0.7 ms per molecule at 96 voters [measured, CPU]: about 10-15 s per screen epoch, 10-40 s per prediction run | Numerically equivalent (6e-17) | 15 lines |
| 4 | [Size-bucketed, constant-shape refresh](#4-size-bucketed-constant-shape-refresh) | Refresh token work −33%, attention work −44% [measured, CPU, on peak counts]; about 37 to 24 s an epoch [est.] | Numerically equivalent | 25 lines, with #7 |
| 5 | [Compile the denoiser in prediction](#5-compile-the-denoiser-in-prediction) | About −30% of sampling GPU time [est., from validation's 174 to 117 s] | Numerically equivalent, same random stream | 5 lines |
| 6 | [One size-sorted sampling stream in prediction](#6-one-size-sorted-sampling-stream-in-prediction) | Denoiser pair work −17% to −47% [measured, CPU, on size proxies]; 1 pool drain instead of 25 | Statistically equivalent | 30 lines |
| 7 | [Launch environment parity](#7-launch-environment-parity) | None in steady state; it is a precondition for #4 and prevents full-`/tmp` crashes | Bitwise | Environment lines |
| 8 | [View-split attention in the mixing layer and the detector](#8-view-split-attention-in-the-mixing-layer-and-the-detector) | 1.5-3% of an encoder-only step, about 1.5% of a full fine-tune step [est.] | Exact for the mixing layer; check the detector | 30 lines |
| 9 | [CUDA graphs in GeMS pretraining](#9-cuda-graphs-in-gems-pretraining) | 0-5% of a pass [est.] | Statistically equivalent | 5 lines |
| 10 | [Cache the peak hashes with the spectra cache](#10-cache-the-peak-hashes-with-the-spectra-cache) | 10-20 s per fit [est.] | Bitwise | 10 lines |
| 11 | [`configure_compiler` in decoder pretraining](#11-configure_compiler-in-decoder-pretraining) | About 0; one fewer duplicated setting | Numerically equivalent | 2 lines |
| 12 | [Pair cap on sample batches](#12-pair-cap-on-sample-batches) | No speed change; bounds sampling memory | Statistically equivalent | 10 lines |
| 13 | [RDKit pool for FRIGID drafts and repairs](#13-rdkit-pool-for-frigid-drafts-and-repairs) | None while `frigid_samples` is 0 | Bitwise | 20 lines |
| 14 | [Small items](#14-small-items) | Under 1-2% each | Exact | A few lines each |

## Where each known optimisation applies

| Optimisation | Applied in | Missing from |
|---|---|---|
| CUDA graphs and `specialize_float` | Decoder pretraining: `training/pretraining.py:55-60, 69, 75, 81`. `specialize_float` is also in `configure_compiler` | GeMS (#9). Fine-tuning and sampling, where they do not fit ([below](#not-worth-transferring)) |
| Whole loss compiled | Decoder pretraining (`pretraining_losses`), GeMS (`losses`), fine-tuning (`losses`) | Validation losses (a guard bug), refresh (measured 13%, rejected), sampling step (denoiser only) |
| Fused AdamW with manual clipping | All three trainers, through `ClippedModule` (`training/runs.py:67-72`) | Nowhere |
| Fixed loop count (`REACH_SQUARINGS`) | `modeling/graph.py:128`, in every compiled denoiser call | The eager solver's loops (#14) |
| Recompile fixes (`configure_compiler`) | GeMS and fine-tuning (`training/runs.py:59-64`) | Decoder pretraining sets 2 of the 5 (#11) |
| bf16 memory bank | `modeling/memory.py`, shared by every caller | Nowhere |
| `encode_mz` range reduction | `modeling/peaks.py:21-25`, shared, including the precursor context | No other float64 trigonometry exists |
| View-split attention | Peak encoder (`modeling/peaks.py:67-93`): GeMS, fine-tuning, refresh, prediction | Mixing layer and detector (#8). The graph cross-attention does not need it |
| Spawn RDKit pool | The graph samples in `generate` (`inference/generation.py:76-78, 155-218`) | FRIGID drafts and repairs (#13) |
| Size-sorted pools and pair caps | `SizeBatchSampler` (`data/dataset.py:450-491`), used by decoder pretraining and fine-tuning | Refresh (#4) and sample batches (#12) |
| Constant-shape refresh batches | `modeling/memory.py:214` | Bucketing can keep the property with a few equal-budget shapes (#4) |
| Inductor cache and `TMPDIR` | `runner.sh:7`, `queue.sh:5` | `justfile` (#7) |
| `expandable_segments` | `justfile:5` | `runner.sh`, `queue.sh`, direct `uv run` launches, the Kaggle notebook (#7) |
| Per-pass checkpoints | `save_pass` in both pretrainings | The fine-tune saves `last` each epoch, which is enough |

## 1. Word-wide popcount in `nearest_similarity`

- **Source:** the kNN memory takes Tanimoto over packed fingerprints viewed as 32-bit words (`modeling/memory.py:109-115,
  203-207`).
- **Target:** `evaluation/similarity.py:4-11` counts bits one byte at a time, looping over the validation molecules
  against all 268,643 structures. `MoleculeDataModule.setup` (`training/lightning.py:152-157`) runs it once per fit,
  in `train.py` and in `validate_checkpoint.py`.
- **Gain:** a `uint64` view of the same arrays takes it from 74 to 25 ms per query, with output identical to the
  current function on 20 queries [measured, CPU]. That is about 37 to 12 s for 503 molecules, and 150 to 50 s for the
  screens' 2,048, at contention-inflated rates. It is probably most of the about 2 min before a screen's first step
  [log, est.], and of the "about 60 s of validation setup" in training-speed.md. A GPU version with the memory's `popcount`, or an fp16 matmul of unpacked bits (counts under 2,048 are exact),
  would take about 1 s [est.].
- **Exactness:** bitwise.
- **Risk:** none for the CPU view. The GPU version needs the 137 MB fingerprint table on the device during setup.
- **Validate:** `np.array_equal` against the current function on all validation molecules, and time `setup`.

## 2. Return only the losses from the compiled training step

- **Source:** `pretraining_losses` (`training/pretraining.py:35-40`) and GeMS `losses`
  (`training/encoder_pretraining.py:92-104`) return only scalars from the compiled function.
- **Target:** `MoleculeModule.losses` returns `(losses, tokens)` (`training/lightning.py:229`), and `training_step`
  compiles it as is and drops `tokens` (`:179, 236`). Every field of `tokens` is then a graph output. In encoder-only
  mode the bit tokens and the 2-layer detector (`modeling/bits.py:56-82`) run every step, though no loss uses them.
  AOTAutograd also runs their backward with zero gradients: it does not set `set_materialize_grads`, as the comment
  in `torch/_functorch/_aot_autograd/runtime_wrappers.py:2043` says. So the detector, the bit embedding and the
  strength layer get zero gradients, and AdamW still decays them.
- **Change:** compile a training-only wrapper that returns `self.losses(batch)[0]`. Validation keeps the eager
  `self.losses`.
- **Gain:** the detector is about 115 of roughly 1,000 GFLOP per step, plus attention and layer-norm traffic: 4-8% of
  an encoder-only step, about 6-10 s per screen epoch [est.]. In the full fine-tune every output is used, so nothing
  changes.
- **Exactness:** the losses are numerically equivalent (fusion choices can change), and the detector has no random
  ops. The detector weights stop decaying; encoder-only screens never use them.
- **Risk:** low. Graph breaks at `search` and `update` stay where they are.
- **Validate:** after one step, the detector parameters' `.grad` is `None`. Run `profile_finetune.py` with
  `trainer.encoder_only` for steps a second. Same-seed losses over steps 100-1,499 should match, as in the bf16-bank
  check.

## 3. Packed-key formula votes

- **Source:** formulas are already keyed rather than compared column by column elsewhere (`formula_cache` by bytes,
  `data/dataset.py:328-338`; `peak_hashes`, `:236-247`).
- **Target:** `ranked_formulas` (`inference/generation.py:232-235`) compares every candidate with every kNN voter by
  broadcasting. That is a 12k × V × 10 array, where V is 32 voters per spectrum. It runs in the main process for
  every molecule, with the GPU idle: in `encoder_rows` (`training/lightning.py:356`), in `generate` (`:471-487`) and
  in prediction.
- **Change:** pack each formula into one int64 key, with field widths 256, 128, 32, 64, 16, 4, 8, 8, 4, 4 for
  H, C, N, O, F, P, S, Cl, Br, I. That is 42 bits, which covers `HETERO_LIMITS` and H < 2C + 20. A voter outside the
  widths gets key −1, since it can never match a candidate. Then sum the weights per unique voter key and look up
  each candidate with `searchsorted`.
- **Gain:** 22.0 to 0.70 ms per molecule at 96 voters, and 120.6 to 0.81 ms at 512 [measured, CPU]. A less contended
  first run gave 12.7 ms at 96 voters. At that rate validation's 128 molecules a batch take about the 1-1.3 s a batch
  that the screens show [log], so the votes are probably most of validation [est.]. Expected saving: 10-15 s per screen epoch at 2,048 molecules, about 5 s per full validation, and 10-40 s per
  prediction run, where molecules have up to 16 spectra and 512 voters.
- **Exactness:** numerically equivalent. The maximum difference was 5.6e-17 over 100 masses, from summation order.
- **Risk:** none known; the widths must stay above `HETERO_LIMITS`.
- **Validate:** compare `ranked_formulas` outputs, order and scores, on the validation molecules.

## 4. Size-bucketed, constant-shape refresh

- **Source:** `SizeBatchSampler` sorts within pools and caps pairs per batch (`data/dataset.py:466-483`). The refresh
  keeps every batch at 2,048 spectra (`modeling/memory.py:211-228`), because batches sorted by peak count each had a
  new shape and paged under WSL ([training-speed.md](../../../engineering/training-speed.md#encoder-only-and-the-memory-bank-2026-11-08)).
- **Change:** sort the training spectra by peak count and use 4 fixed widths: 26, 51, 76 and 101 tokens, the precursor
  included. Each batch holds 2,048 × 101 // width spectra, so every batch has the same token count and equal-sized
  activations. Owners and rows are permuted with the spectra; `update` writes by row, so order does not matter.
- **Gain:** on the fold-0 training spectra (1.50M, mean 59 peaks), in-order batches fill 60% of token slots and 50% of
  attention pairs [measured, CPU]. Four widths do 67% of the token work and 56% of the pair work, in 493 batches
  instead of 732; 6 or 10 widths add little (65%, 63%). The GeMS profile splits the encoder's GPU time about 2:1
  between GEMMs and attention. So the refresh would drop from about 37 s to about 24 s an epoch, about 1 min per
  5-epoch screen or fine-tune [est.].
- **Exactness:** numerically equivalent. A spectrum's embedding does not depend on its batchmates, and padding is
  masked, but kernels differ by width.
- **Superseded if [#16](new-optimisations.md#16-packed-varlen-peak-encoder) lands:** a packed encoder removes the
  refresh's padding without bucketing.
- **Risk:** the WSL paging seen with sorted batches. Four shapes with equal token budgets should allocate the same block
  sizes. `expandable_segments` (#7) is the allocator's own fix for fragmentation; whether the rejected measurement had
  it is not recorded.
- **Validate:** log the time per batch and `torch.cuda.memory_reserved()` across one refresh. Compare the embeddings
  with the current refresh: the maximum difference, and the overlap of the top-32 neighbours for the validation
  queries.

## 5. Compile the denoiser in prediction

- **Source:** `MoleculeModule.setup` calls `configure_compiler()` and compiles `denoiser.forward` with `dynamic=True`
  (`training/lightning.py:174-179`). That took validation sampling from 174 to 117 s.
- **Target:** `scripts/pipeline/predict.py:50-54` builds the model with no compilation, so Kaggle samples eagerly.
  `validate_checkpoint.py` already compiles, through Lightning's `setup`; the frozen probes do not.
- **Gain:** about −30% of prediction's sampling GPU time [est.]. Kaggle's GPU is a T4 (sm75); its absolute speed is
  unmeasured. Within the 9-hour limit, speed buys samples: found rises about 5 points per doubling on small
  molecules ([generation audit](../../evaluation/generation-audit.md#2-measurements-behind-the-ranking)).
- **Exactness:** numerically equivalent. In eval the denoiser has no random ops, and the draws happen in eager
  `diffusion.sample`, so the random stream is unchanged.
- **Risk:** Triton needs sm70 or newer, so guard on `torch.cuda.get_device_capability() >= (7, 0)`; a P100 would fail.
  Whether inductor's bf16 kernels work on the T4 is unverified; fp16 autocast ([#18](new-optimisations.md#18-fp16-autocast-on-pre-ampere-kaggle-gpus))
  avoids the question.
  Compilation takes a few minutes on Kaggle's 4 CPUs with a cold cache [est.].
- **Validate:** `just infer` on the visible test once the GPU is free: wall time, and candidate overlap with the
  uncompiled run. Then one Kaggle dry run, which the backlog already needs.

## 6. One size-sorted sampling stream in prediction

- **Source:** the probes encode every molecule first, then sample all molecules' draws in one size-sorted stream
  through one `GraphReader`, drained once (`scripts/adhoc/probe_hydrogen_ceiling.py:281-316`,
  `scripts/adhoc/probe_pool_prior.py:351-361`).
- **Target:** prediction calls `generate` once per 16 molecules (`scripts/pipeline/predict.py:22, 62-90`). Each call
  sorts only its own 1,024 draws, and drains the pool before the GPU continues.
- **Change:** keep the encoding loop, concatenate the tokens (padded to the widest; about 40 MB for 400 molecules),
  and call `generate` once. The NumPy formula draws come out in the same order.
- **Gain:** denoiser pair work, counting B × N² per sample batch, is 1.22× the ideal per 16 molecules against 1.01×
  for one stream. That uses the visible test set, with size taken as precursor m/z / 13.5 (molecule order has no size
  trend, Spearman −.03). On 400 random validation-fold sizes the figures are 1.99× against 1.06× [measured, CPU]. That
  makes −17% to −47% of the dominant sampling cost, plus 1 drain instead of 25 on 4 CPUs.
- **Not for validation:** validation batches follow structure index, which follows size (Spearman .92). There,
  per-batch sorting already gives 1.35× against 1.33× for one stream [measured, CPU].
- **Exactness:** statistically equivalent: each sample gets different torch draws. Prediction was not torch-seeded
  then; it is now ([closed ideas](../../../backlog/closed-ideas.md#validation-and-tooling)).
- **Risk:** one call holds every molecule's collectors until the end, which is small.
- **Validate:** `just infer` timing and found-style overlap on the visible test.

## 7. Launch environment parity

- **Source and gap:** the `justfile` exports `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and
  `_RJEM_MALLOC_CONF` (`justfile:5-6`). The queue launches with plain `uv run`, as does
  [full pretraining](../../../validation/runs/full-cache-pretraining.md). The live `pre-wsd` process has no `PYTORCH_CUDA_ALLOC_CONF`
  in its environment. In the other direction, `runner.sh:7` and `queue.sh:5` set `TMPDIR` and
  `TORCHINDUCTOR_CACHE_DIR`, but the `justfile` does not. A `just train` or `just pretrain` therefore writes the
  inductor cache and checkpoint temporaries to the 20 GB tmpfs that killed `logbias-e5`. The Kaggle notebook sets
  neither.
- **Change:** export all three in the runner, the queue and the `justfile`. The notebook passes
  `PYTORCH_CUDA_ALLOC_CONF` in its subprocess `env`.
- **Gain:** no steady-state speed. It reduces fragmentation for variable-shape runs (fine-tunes, refresh, sampling),
  which #4 needs.
- **Exactness:** bitwise.
- **Risk:** `expandable_segments` with CUDA graphs in decoder pretraining is untested here. Check one 5k-step
  `profile_pretraining_loop.py` run.

## 8. View-split attention in the mixing layer and the detector

- **Source:** `encoder_layer` (`modeling/peaks.py:72-93`). It views one in-projection as q, k and v, instead of
  `nn.MultiheadAttention`'s `select`, whose backward writes zero-filled full-width buffers. Its output equals
  `nn.TransformerEncoderLayer`'s exactly, and it saved 7.3 ms of a GeMS step (3 layers × 52k tokens).
- **Targets:**
  - The spectrum mixing layer (`modeling/encoder.py:58-66, 93`): the same module type, so the change is to call
    `encoder_layer(self.mixing, memory, memory_padding)`.
  - The detector's `nn.TransformerDecoder` (`modeling/bits.py:19-30, 68-70`): self-attention over 64 bit tokens, and
    cross-attention whose k and v are a packed pair. It needs a decoder twin that splits `in_proj_weight` into the q
    and kv parts.
  - The encoder-only base profile still shows `select_backward` fusions at about 1.5 ms a step
    (`outputs/profiling/encoder-only-base.log`).
  - The graph cross-attention (`modeling/graph.py:155-162`) is not affected: `kdim` 256 differs from `graph_dim` 512,
    so q, k and v have separate weights. Only a config with `graph_dim == model.dim` would pack them.
- **Gain:** scaled from GeMS by token count, about 0.8 ms for the mixing layer (about 16k tokens × 1 layer) and 1.2 ms
  for the detector [est.]. That is 1.5-3% of an encoder-only step, or about 1.5% after #2 removes the detector there,
  and about 1.5% of a 120 ms full fine-tune step.
- **Exactness:** exact for the mixing layer, as for the peak encoder. Check the decoder twin the same way: maximum
  difference, train and eval.
- **Risk:** low; the parameter names do not change.
- **Validate:** maximum difference against the modules, then `profile_finetune.py` steps a second.

## 9. CUDA graphs in GeMS pretraining

- **Source:** `DecoderPretraining.on_fit_start` and `training_step` (`training/pretraining.py:53-60, 69, 75, 81`):
  `mode="reduce-overhead"`, `cudagraph_mark_step_begin()`, and cloned logged values.
- **Target:** `EncoderPretrainingModule.setup` and `training_step` (`training/encoder_pretraining.py:34-36, 106-117`).
  `configure_compiler` already sets `specialize_float`. There is one shape: batch 512 with `drop_last`, and 18% of
  GeMS spectra have 100 peaks, so every batch is 101 tokens wide.
- **Gain:** the step is GPU-bound. In the scratch profile, self CUDA time was 28.8 of 29.3 ms a step, and "Command
  Buffer Full" was 52% of CPU time, so launch overhead hides behind GPU work. The real loop ran at 31.8 steps a second
  against 34.2 in the profile, a gap that is partly compilation. Expected 0-5% [est.].
- **Exactness:** statistically equivalent; `rand_like` and `randint` draws can differ under graphs.
- **Risk:** graph outputs are overwritten on replay, so clone the three logged values. Peak memory is 1.7 GiB.
- **Validate:** a GeMS copy of `scripts/adhoc/profile_pretraining_step.py`, as the 2026-11-10 profile used, with and
  without the change. Then same-seed losses at 1k and 5k steps against `pre-clean`, as for the attention change.

## 10. Cache the peak hashes with the spectra cache

- **Source:** prepared caches are content-addressed and built once (`build_cache` returns when the manifest exists,
  `scripts/pipeline/pretrain.py:170-182`).
- **Target:** `fold_rows` calls `peak_hashes` (`training/lightning.py:93`, `data/dataset.py:236-247`). That reads
  every row of `mzs.npy` and `intensities.npy` in 100k-row chunks, about 2 GB for 2.5M spectra, on every fit.
- **Change:** write `peak_hashes.npy` into the spectra cache when it is prepared, and load it in `fold_rows`.
- **Gain:** 10-20 s per fit [est.; not run, since it reads every peak array].
- **Exactness:** bitwise.
- **Validate:** compare the cached array with a fresh computation once.

## 11. `configure_compiler` in decoder pretraining

- **Source:** `configure_compiler` (`training/runs.py:59-64`).
- **Target:** `DecoderPretraining.on_fit_start` (`training/pretraining.py:53-55`) sets `recompile_limit` and
  `specialize_float` by hand. It lacks `use_duck_shape = False`, `shape_padding = False` and
  `coalesce_tiling_analysis = False`. Duck shaping can specialise when batch size equals width: the pair cap gives
  B = 150,000 // N², which equals N near 53 atoms.
- **Gain:** about 0 [est.]; it replaces a duplicate.
- **Risk:** `shape_padding = False` can slow matmuls on odd widths, so measure it.
- **Validate:** `TORCH_LOGS=recompiles,cudagraphs` and `profile_pretraining_loop.py` for 5k steps against the current
  code; losses within baseline noise.

## 12. Pair cap on sample batches

- **Source:** `MAX_BATCH_PAIRS // widths**2` in `SizeBatchSampler` (`data/dataset.py:473-475`).
- **Target:** `generate` cuts sample batches at a fixed `generation.sample_batch` (`inference/generation.py:493-497`).
  512 hit full memory once on large molecules, and 256 worked.
- **Change:** cut each chunk at min(512, P // N²), with N the chunk's largest size. P = 512 × 60² keeps 512 up to
  60 atoms and gives 281 at 80.
- **Gain:** no speed change: total pair work stays within ±4% of fixed 512 [measured, CPU]. Memory per batch becomes
  bounded, which a 16 GB Kaggle GPU may need.
- **Exactness:** statistically equivalent, since batch composition changes.

## 13. RDKit pool for FRIGID drafts and repairs

- **Source:** `GraphReader` (`inference/generation.py:155-218`).
- **Target:** two paths do RDKit work in the main process. `sample_frigid` calls `Collector.add_molecule`, with
  SMILES writing, plausibility and tautomer description, serially for every draft (`:446-451`). `refine_drafts`
  passes plain collectors to `collect_graphs` (`:401`).
- **Gain:** none while `generation.frigid_samples` is 0, as in `configs/baseline.yaml`. Once enabled, it removes the
  serial cost the 2026-11-09 review measured: 1-107 ms per molecule by size.
- **Exactness:** bitwise, since keys and counts are the same.

## 14. Small items

- **Sum inside the compiled losses:** `MoleculeModule.training_step` sums the losses eagerly
  (`training/lightning.py:237`); pretraining sums them inside (`training/pretraining.py:40`). Under 0.5%.
- **One transfer in `formula_votes`:** it makes two `.cpu()` calls per molecule (`modeling/memory.py:178-189`), so a
  128-molecule batch makes 256 syncs. `collect_graphs` copies once per batch instead. Validation and prediction only:
  under 1 s per screen epoch [est.].
- **uint8 bonds to the pool:** `collect_graphs` (`inference/generation.py:304-310`) copies and pickles int64 bond
  matrices, up to 26 MB per 512-graph batch at 80 atoms. The caches store graphs as uint8. Under 2% of sampling
  [est.]; exact.
- **Solver loops:** `choose_hydrogens`, `row_distribution` and `fit_bonds` (`inference/constraints.py:31-33, 58,
  122-150`) loop over the atom count with an `.any()` sync per iteration, eagerly. Fixed counts, the
  `REACH_SQUARINGS` lesson, would let them compile. Sampling is about 95% GPU-busy, so the gain is at most 5% [est.].

## Not worth transferring

- **TF32 (`set_float32_matmul_precision`, the Lightning Tensor Cores warning):** under bf16 autocast, the only fp32
  matmuls are the autocast-disabled graph features (`modeling/graph.py:350-353`). Walk counts reach degree⁵ in noisy
  graphs, past TF32's 11-bit significand, so cycle counts could change; bf16 for the reachability products already
  showed no gain. Leave it at `highest`. The warning is harmless.
- **CUDA graphs in the fine-tune or screen step:** spectrum count, peak width, molecules, token width and
  formula-choice count all vary per batch, so almost every batch would record a graph. `memory.update` also mutates a
  buffer, and `search` breaks the graph.
- **CUDA graphs or whole-step compilation for sampling:** one shape per sample batch replayed 50 times would fit. But
  sampling is about 95% GPU-busy, and each shape keeps its own memory pool beside 7.8 GiB peaks. The eager
  `previous` and `previous_hydrogens` are under 1% of a step whose denoiser materialises (B, N, N, 512) tensors per
  layer [est.].
- **Data loaders:** every trainer uses 12 persistent, pinned workers (`data/dataset.py:499-504`,
  `data/gems.py:44-54`). A fine-tune collate takes 24-49 ms [measured, CPU], so 12 workers give 250-490 batches a
  second against 18 steps; GeMS gives 55 a second against 32. The refresh and prediction copy without pinning, about
  1 ms a batch.
- **Other float64 trigonometry:** there is none; `encode_time` (`modeling/graph.py:38-41`) is float32 on t in [0, 1].
- **Logging:** every trainer logs every 10 steps; the encoder-only profile shows 27 `.item()` syncs in 20 steps.
- **Training-time batching changes, which are experiments rather than speed fixes:**
  - GeMS spectra fill 55% of token slots (from `counts.npy`), so bucketing by peak count would cut work. It changes
    the in-batch ELECTRA donors.
  - Encoder-only screens inherit the pair cap, which shrinks batches for the 5.9% of molecules with 35 atoms or more.
    That gives about 11% more, smaller steps per epoch for graph memory they never allocate [measured, CPU, on atom
    counts]. Dropping the cap changes the batches and the schedule.

## Found on the way, not transfers

- **Precursor-only last layer in the refresh:** the refresh keeps only token 0 (`modeling/memory.py:220`). The last
  peak layer needs keys and values for every token, but queries, output projection and FFN only for the precursor.
  That is about 25% of the refresh's GEMM work [est.]; numerically equivalent. With #4, the refresh would take about
  18 s an epoch.
- **Padding-free per-token layers:** gather the valid tokens for the input, projection, FFN and LayerNorm layers, and
  scatter them back for attention, as `SpectrumEncoder.assemble` packs tokens (`modeling/encoder.py:139-160`).
  Batches stay the same, so it is numerically equivalent. GeMS fills 55% of token slots, so it is worth about 15-20%
  of a GeMS step, where GEMMs are 12 of 29 ms [est.]. It is the numerically equivalent alternative to bucketing.
  [#16](new-optimisations.md#16-packed-varlen-peak-encoder) extends it to attention, so nothing is scattered back.

## How the CPU numbers were taken

The scripts were scratch files for this review. To repeat them:

- **Padding:** read `count` from `spectra.parquet` for the fold-0 training rows (no peak arrays). Batch in structure
  order at 2,048 and sum filled against padded tokens and pairs; repeat for the bucket widths. For sampling, sum
  B × N² over sample batches of 512, from `graph_atom_offsets.npy` sizes and the visible test's precursor m/z.
- **Votes:** `candidate_formulas` for 100 masses from 150 to 800 Da. Half the voters are drawn from the candidates,
  half at random; compare broadcasting with the packed-key lookup.
- **`nearest_similarity`:** 20 queries against `fingerprints.npy`, current function against a `uint64` view.
- **Collate:** 50 `SizeBatchSampler` batches of the fold-0 training set through `MoleculeDataset.collate` in one
  process.
