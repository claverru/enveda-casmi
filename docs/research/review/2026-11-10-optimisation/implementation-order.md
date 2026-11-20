# Optimisation implementation order, 2026-11-10

Status: implemented on 2026-11-10; what was kept, rejected and measured is in
[Training speed](../../../engineering/training-speed.md#optimisation-pass-2026-11-10). The estimates below are the
proposal's. One order for the items of [Part 1](transfers.md) (#1-14) and
[Part 2](new-optimisations.md) (#15-21). Exact and cheap changes come first, then those that need GPU measurement, then
the statistically equivalent ones and #18; #19 is dropped for now. Each step lands only after its check passes; the check is in
the item's Validate line.

## Stage 1: exact, cheap, checkable without GPU timing

| Step | Item | Exactness | Gate before moving on |
|---|---|---|---|
| 1 | [#7 Launch environment parity](transfers.md#7-launch-environment-parity) | Bitwise | Environment of a launched job; it underpins steps 10 and 12 |
| 2 | [#1 Word-wide popcount](transfers.md#1-word-wide-popcount-in-nearest_similarity) | Bitwise | `np.array_equal` on all validation molecules |
| 3 | [#10 Peak hashes in the spectra cache](transfers.md#10-cache-the-peak-hashes-with-the-spectra-cache) | Bitwise | Cached array equals a fresh one |
| 4 | [#3 Packed-key formula votes](transfers.md#3-packed-key-formula-votes) | Numerically equivalent | `ranked_formulas` order and scores on validation molecules |
| 5 | [#2 Losses-only compiled step](transfers.md#2-return-only-the-losses-from-the-compiled-training-step) | Numerically equivalent | Detector `.grad` is `None`; same-seed losses |
| 6 | [#17 Cross-attention key and value cache](new-optimisations.md#17-cross-attention-key-and-value-cache-in-the-sampler) | Bitwise in eager | Maximum logit difference 0 in eager; time it once the GPU is free |
| 7 | [#8 View-split attention in the mixing layer and detector](transfers.md#8-view-split-attention-in-the-mixing-layer-and-the-detector) | Exact for the mixing layer | Maximum difference against the modules |
| 8 | [#14 Small items](transfers.md#14-small-items), the exact ones | Exact | Same outputs |

## Stage 2: needs GPU measurement

| Step | Item | Exactness | Gate before moving on |
|---|---|---|---|
| 9 | [#15 Blocked two-stage top-k](new-optimisations.md#15-blocked-two-stage-top-k-in-the-knn-search) | Numerically equivalent | Micro-benchmark picks the block size; encoder-only steps a second |
| 10 | [#16 Packed (varlen) peak encoder](new-optimisations.md#16-packed-varlen-peak-encoder) | Numerically equivalent | Maximum difference, GeMS and encoder-only step time, same-seed GeMS losses; the T4 attention path chosen |
| 11 | [#9 CUDA graphs in GeMS](transfers.md#9-cuda-graphs-in-gems-pretraining), on #16's fixed token budget | Statistically equivalent | GeMS step time; same-seed losses at 1k and 5k steps |
| 12 | [#20 Static shapes and `max-autotune` in GeMS](new-optimisations.md#20-static-shapes-and-max-autotune-in-gems) | Numerically equivalent | Step time against compile time |
| 13 | [#11 `configure_compiler` in decoder pretraining](transfers.md#11-configure_compiler-in-decoder-pretraining) | Numerically equivalent | 5k-step `profile_pretraining_loop.py`; no slowdown from `shape_padding` |
| 14 | [#5 Compile the denoiser in prediction](transfers.md#5-compile-the-denoiser-in-prediction) | Numerically equivalent | `just infer` wall time and candidate overlap on the 3090; T4 behaviour waits for step 20 |
| 15 | [#4 Size-bucketed refresh](transfers.md#4-size-bucketed-constant-shape-refresh), only if #16 was rejected | Numerically equivalent | Refresh time and reserved memory |
| 16 | #15's fused search kernel, only if the search still takes over about 8 ms a step | Numerically equivalent | Same as step 9 |

## Stage 3: statistically equivalent, and #18

**#19 (25 denoising steps) is dropped for now (user, 2026-11-10): no changes to sampling behaviour.** #18 (fp16 in
prediction) stays, with its agreement check.


| Step | Item | Exactness | Gate before moving on |
|---|---|---|---|
| 17 | [#12 Pair cap on sample batches](transfers.md#12-pair-cap-on-sample-batches) | Statistically equivalent | Peak sampling memory on the largest molecules |
| 18 | [#6 One size-sorted sampling stream in prediction](transfers.md#6-one-size-sorted-sampling-stream-in-prediction) | Statistically equivalent | `just infer` timing and found-style overlap |
| 19 | [#21 Skip the last posterior draw](new-optimisations.md#21-small-items) | Statistically equivalent | Same outputs for one batch |
| 20 | [#18 fp16 autocast in prediction](new-optimisations.md#18-fp16-autocast-on-pre-ampere-kaggle-gpus) | Rounding changes | 3090 agreement with bf16, then the Kaggle dry run, which also times steps 14 and 18 on the T4 |
| 22 | [#13 RDKit pool for FRIGID](transfers.md#13-rdkit-pool-for-frigid-drafts-and-repairs) | Bitwise | Only once `generation.frigid_samples` is above 0 |
