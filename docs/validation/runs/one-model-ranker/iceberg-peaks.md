# ICEBERG peaks in the one-model ranker (2026-11-20)

The ranker's candidates carry GLACIER's predicted peaks only. ICEBERG's are a second view of the same candidate, and in the
stack they add on the board (submission 29, .442 against .431). This line gives the ranker ICEBERG's peaks, from the
generator-plus-intensity fine-tune of [ICEBERG generator fine-tune](../iceberg-generator-finetune.md). Status: the tier-A store build is paused and
overtaken by [data splits](../../../data/data-splits.md) (2026-11-20); the arms wait for the fold-0 caches. Since 2026-11-20 `iceberg-predicted` writes to the shared store (`stores/iceberg`, keyed by structure key) and no longer reads a set's own `predicted-iceberg/chunks`, so the paused tier-A build cannot be resumed as written below ([ranker fold-0 sets](../../../ongoing/ranker-fold0.md#design)).

## Code (2026-11-20, untested)

- **Store:** `build_crossencoder_caches.py iceberg-predicted --packs ... --weights iceberg.pt` predicts the GLACIER store's
  pairs (every candidate × its molecule's condition classes, the 16 strongest peaks at 20 and 40 eV) through the port into
  `predicted-iceberg/`, in the same chunked, restartable layout. `predict_missing` now takes the predictor
  (`glacier_predictor`, `iceberg_predictor`).
- **Ranker input:** `train_crossencoder.py fit --forward-models '["glacier", "iceberg"]'` (or `'["iceberg"]'`). The cache
  loads each model's store and the batches concatenate their 32 peak tokens a condition; the model adds a learned source
  embedding, built only when the list is not GLACIER alone, so existing checkpoints and the kernel load unchanged. Reference
  peaks combine with GLACIER alone only.
- **Port:** ten adducts, with the charge mass signed by polarity (`src/enveda_casmi/iceberg/model.py`).

## Store build (2026-11-20)

- **Port speed:** 182, 207 and 222 spectra/s at batches of 32, 64 and 128 on the 3090 (fp32; 768 tier-A structures at 20
  and 40 eV). It is GPU-bound in the generation loop (the time shows up at `padded_rows`' host syncs). Two processes on the
  one GPU fell to 54 spectra/s combined. bf16 autocast is not a drop-in: fragment masses come from a matmul, which bf16
  would round to about a dalton.
- **Pairs:** pack `v4-preranker-100` alone needs 3,212,048 of the 6.6M stored GLACIER pairs (6.06M candidate rows, 22,236
  molecules), so about 6.4M spectra. The store keeps every candidate: ICEBERG tokens only on high base-score candidates would
  be a constructed cue.
- **Atom budget:** each chunk is sorted by size, so fixed batches of 128 put the largest molecules together and filled the
  24 GB card (04:34). `predict_spectra` now also cuts a batch at 4,096 heavy atoms (count × largest), as the generator stage
  does: on the 768 largest of 20,000 tier-A structures that peaks at 18.8 GB reserved and 86 spectra/s, against 31.4 GB at
  8,192. Each molecule is predicted on its own, so batching does not change a prediction.
- **Run:** `iceberg-predicted` on `tier-a-own-timstof`, relaunched 04:37 with the budget, 33 chunks of 100,000 pairs at about 15 minutes each, so
  about 8 h (to about 13:00). IT-FT and Unknown map to Orbitrap, as in rule 6.

- **Speed-up (2026-11-20 09:00, user: the GPU drew 185-300 W of 350):** the build was stopped after 10 chunks and
  profiled on 2,000 of the 2.2M remaining pairs.
  - **Where the time goes:** the generator is 81% of wall time (graph building 2%, intensity and the rest 16%, packing
    1%), and 67% of GPU time is fp32 `ampere_sgemm` (the gated graph convolution and its GRU, `mm`/`addmm`); fp32
    matmuls do not use the 3090's tensor cores.
  - **VRAM:** without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (the queue's `lib.sh` sets it; this launch did
    not) the caching allocator fragmented over shifting batch shapes to 15-29 GB reserved, past the 24 GB card, which
    spills on WSL. With it: 8-10 GB at any batch cap. Batch cap (128-512) and atom budget (2,048-8,192) move speed by
    under 5% once warm.
  - **Precision:** `formula_mass` now sums masses elementwise, so no matmul precision can touch fragment m/z.
    Against fp32 on 1,200 spectra (four adducts): TF32 295 spectra/s against 210 (+40%), entropy similarity to the
    fp32 spectra mean .997, 1st percentile .96, minimum .80 (tighter than the port against ms-pred, .991-.995 mean);
    bf16 autocast on the generator 344/s but .986 mean and .90 at the 1st percentile, not used.
  - **Applied:** `iceberg_predictor` turns TF32 on for its call only (restored after); relaunched 09:03 with
    `expandable_segments`. Live: 336-339 W, 88-97% busy, 9.7 GB VRAM, one CPU core at 100%; 23 chunks at about 11 min,
    to about 13:20. The first 10 chunks are fp32, the rest TF32 (rounding-level). The kernel path must call
    `iceberg_predictor` so inference matches the store.
- **Paused (user, 2026-11-20 10:34)** with 17 of 33 chunks on disk; the build and the queued chain are stopped. Resume:
  relaunch `iceberg-predicted` on `tier-a-own-timstof` (same flags, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
  it skips the finished chunks), then `queue/70-iceberg-peaks.sh`.
- **Overtaken (2026-11-20):** [data splits](../../../data/data-splits.md) replaces the held-out probe set with fold-0 caches (its step 4), so this build is not resumed; the
  ICEBERG ranker arms wait for the new caches.
- **Ranker check (CPU, validation root, a temporary `predicted-iceberg` link to the GLACIER store, removed after):** with both
  models the peak axis doubles from 32 to 64 a condition, scores stay finite, and from `referenced-class1-e4`'s weights
  (strict=False, only `source_embedding` new) the gradient reaches the peak inputs (`mz_in` 5,887) and the source
  embedding (252). From random init every peak gradient is zero for GLACIER alone too, because the output path starts at
  zero; that is not a fault of the new code.
- **Chain:** `queue/70-iceberg-peaks.sh` (05:07) waits for the tier-A store, builds the ICEBERG stores of the five read roots
  (validation 177k pairs, kernel replay `run` 35k with pack `joint`, `np-replay` 16k, `timstof-heldout` 71k, `e180-replay`
  39k; about 50 min), then fits `iceberg-beside-glacier-e4` (`--forward-models '["glacier", "iceberg"]'`) and
  `iceberg-in-place-e4` (`'["iceberg"]'`) on `referenced-class1-e4`'s recipe, each with the validation decision read, the
  tims_ kernel replay and the three external sets, then `read_external_truths` against `referenced-class1-e4`. Events go to
  `logs/arms.log`.

## Plan

1. Export the new ICEBERG to `iceberg.pt`, then time the port on the 3090 (spectra a second) before the store build.
2. Build `predicted-iceberg/` for tier A (`tier-a-own-timstof`, pack `v4-preranker-100`), validation and the replay sets.
   The GLACIER store took 1.5 h for tier A at 621 pairs/s.
3. Two arms on submission 31's recipe (`referenced-class1-e4` options): ICEBERG beside GLACIER, and ICEBERG in place of
   GLACIER. Each is read through the four-check gate with the champion rows.
4. Only if an arm passes: the kernel path (`predict_ranker.py`) predicts ICEBERG peaks for every listed candidate, and its
   runtime is timed locally against submission 31's (no Kaggle probes).
