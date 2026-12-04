# Fold-0 arm 3: class-1 exact matches (2026-11-22 → 23)

Design, build and checks of arm 3 of the [fold-0 arms](fold0-arms.md): reference peaks beside ICEBERG, reference-match
scalars and own timsTOF references; fit results are in [fold-0 arms](fold0-arms.md#results).

**Predates the 2026-11-24 fixes.** These fold-0 reads were taken on packs, lists and adduct priors built before the
[class-3, adduct and read fixes](implementation.md#class-3-fingerprint-ranks-2026-11-24), so their local numbers may be
inflated; board scores are unaffected.

## Arm 3: class-1 exact matches

### (i) Reference peaks beside ICEBERG (built 2026-11-22)

**Layout (the kernel uses the same `ListBatches`, so it follows):**
- A labelled candidate with a bank spectrum of the condition's adduct gets its measured block in GLACIER's 32 places:
  one spectrum, 16 peaks, the second 16 zeroed. The class-1 truth reads its own rows outside `banned.npz`.
- The measured energy id and the spectrum's instrument shift only those places.
- ICEBERG's block stays predicted for every candidate, truth and decoys alike.
- `--reference-peaks` now needs `glacier` among `--forward-models`, in place of GLACIER alone.

**Bug fixed on the way.** Since `forward_models` came in, `ListBatches.predicted` wrote the measured peaks into a copy,
so they never reached the batch, with GLACIER alone too. Only the measured flag and its embedding shift arrived.
- The fix writes the peaks into the batch arrays.
- Every earlier `--reference-peaks` run (tier A, 2026-11-19) predates `forward_models`, so their reads stand.
- Re-scoring those checkpoints with the code before this fix would have shown GLACIER peaks.

**CPU check (2026-11-22, inline scripts on real batches).**
- Hold-out, GLACIER alone, 8 lists each of class 1 and class 2: 294 measured blocks, 8 of them class-1 truths.
  - After the fix each block's first 16 peaks are a row of `reference_mz` (200 of 200 checked) and the second 16 are
    zero. Before the fix the blocks held GLACIER's prediction.
  - Unmeasured places are unchanged.
- Multiplex, two forward models: `predicted_mz` is (4, 136, 2, 64), with 35 measured blocks.
  - The ICEBERG half is identical to the batch without reference peaks.
  - The GLACIER half changes exactly at the measured blocks.
  - The token shift is non-zero at measured GLACIER places and exactly 0 at ICEBERG and unmeasured places.
- Gradients, after 4 AdamW steps on that batch:
  - The measured energy row's gradient is 4.7e-5, and the row moved .010.
  - The instrument and source embeddings get gradients too.
- The new shift formula equals the old one for GLACIER alone: maximum difference 0.0. `fold0-full-e4/last.ckpt`
  loads strictly.

**Lists differ from the parent's in class 1.** With `--reference-peaks`, a class-1 truth without its own block of the
query's condition loses its spectral row and bank flag (`unlabelled_truths`).
- That is 3,010 of fold 0's 7,538 class-1 lists. Those lists keep their candidates, so the change is part of the arm's
  effect on class 1 and board-like.
- 29 lists change their candidates; none is an exact copy. Class 2 and class 3 lists are unchanged.
- `read_ranker_fold0 --common-lists` (new) pairs on the lists that are the same in every run and prints those it drops.
- Checked on CPU: a fake arm file (the parent's scores, with the 29 lists rebuilt as `--reference-peaks` builds them)
  read 0.0 ± 0.0 on every row and slice. It dropped 29 class-1 lists, leaving 4,621 class 1 novel rows against
  4,644.

Fit after arm 1, with the hold-out ICEBERG store assembled (about 25 min, not profiled on the GPU):
```
$P.train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --forward-models '["glacier", "iceberg"]' \
  --reference-peaks --output $X/runs/fold0-iceberg-reference-e4 --epochs 4 --compile
$P.train_crossencoder score --root $F/holdout --pack $N --split heldout --fold 0 \
  --checkpoint $X/runs/fold0-iceberg-reference-e4/checkpoints/last.ckpt --output $X/runs/fold0-iceberg-reference-e4/scores-fold0.parquet
$P.read_ranker_fold0 --root $F/holdout --pack $N --fold 0 --common-lists \
  --runs '{"fold0-iceberg-e4": "'$X'/runs/fold0-iceberg-e4/scores-fold0.parquet", "fold0-iceberg-reference-e4": "'$X'/runs/fold0-iceberg-reference-e4/scores-fold0.parquet"}' \
  --output $X/runs/fold0-iceberg-reference-e4/read-fold0.json
```

### (iii) Reference-match scalars (built 2026-11-23)

Aimed at the combination's exact-copy loss (.886 against the base order's .950). The ranker saw the measured peaks
as tokens but no direct query-to-reference similarity.

- `--reference-match` (needs `--reference-peaks`) adds two candidate scalars through their own small MLP into the
  scalar token. They are the best and the mean, over the candidate's measured conditions, of the square-root-intensity
  cosine between the query's match peaks of that condition and the measured block. A peak counts as a hit within
  `MATCH_TOLERANCE`.
- The value is 0 without a block, and 0 when the predicted family drops.
- It is computed in the model (`model.reference_similarity`) from `peak_matches` on the GLACIER places the measured
  block already fills. So it sees exactly the blocks `--reference-peaks` shows, banned rules included, and nothing
  more.
- `batches.py`, `store.py`, `references.py`, `peaks.py` and `predict_ranker.py` are unchanged (SHA-256), and the
  kernel follows through the checkpoint's options.

**CPU check (2026-11-23):**
- Option off: the parent `fold0-iceberg-reference-priors-e4/last.ckpt` loads strictly. It scores 6 real batches
  (classes 1-3) identically to the model code before the change.
- Option on: the shape is (size, count, 2), finite and within [0, 1]. The mean never exceeds the best, and the value
  is exactly 0 wherever no block is measured.
- Gradient: on a real class-1 batch (reader logit given a random init, since it starts at zero), all four
  parameters of `reference_match_in` get non-zero gradients and are in `model.parameters()`, so they are in AdamW.

GLACIER only (2026-11-23, after ICEBERG's fold-0 gain proved a leak): a GLACIER-only `Ranker` built with the same
seed has the same weights and scores 4 real batches identically to the code before the change. The option-on module
scores finite on the same batches.

Best similarity, truth against same-formula listed decoys, on fold-0 evaluation lists with a GLACIER-only cache.
"Clean" is every fold-0 molecule whose `metric_key` is in the GLACIER fine-tune's `held_out.parquet`
(3,161 of 13,764):

| Fold-0 lists | Lists | AUC ↑ | Truth has a block | Truth above best decoy ↑ |
|---|---|---|---|---|
| Class 1, exact copy, clean | 123 | .9998 | 1.000 | .976 |
| Class 1, no copy, clean | 2,314 | .935 | .914 | .753 |
| Class 2, clean | 1,465 | .464 | 0 | 0 |
| Class 1, exact copy, sample of all | 205 | .9997 | 1.000 | .971 |
| Class 1, no copy, sample of all | 1,281 | .728 | .538 | .456 |
| Class 2, sample of all | 574 | .448 | 0 | 0 |

Class-2 truths never have a block, which the measured flag already shows, so the scalar adds no new class-2 cue.

Exact copies read about .87, not 1: the query side sums all its merged match peaks (up to 256) against a 16-peak
block. The order within a condition is unaffected. The fit path through `RankerModule` was checked on CPU: the module
is built, the rolled control scores finite on the `rolled_` match arrays, and a dropped predicted family zeroes the
scalar's input. It has not run compiled or in bf16.

Fit on the GLACIER-only parent `fold0-reference-priors-e4`, then score and read against it. About 25 min [est.], then
3 min of scoring:
```
$P.train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --epochs 4 --compile \
  --reference-peaks --extra-priors '["depositors", "adducts"]' \
  --reference-match --output $X/runs/fold0-reference-priors-match-e4
$P.train_crossencoder score --root $F/holdout --pack $N --split heldout --fold 0 \
  --checkpoint $X/runs/fold0-reference-priors-match-e4/checkpoints/last.ckpt \
  --output $X/runs/fold0-reference-priors-match-e4/scores-fold0.parquet
$P.read_ranker_fold0 --root $F/holdout --pack $N --fold 0 --common-lists \
  --runs '{"fold0-reference-priors-e4": "'$X'/runs/fold0-reference-priors-e4/scores-fold0.parquet", "fold0-reference-priors-match-e4": "'$X'/runs/fold0-reference-priors-match-e4/scores-fold0.parquet"}' \
  --output $X/runs/fold0-reference-priors-match-e4/read-fold0.json
```

### (ii) Own timsTOF references on fold 0

**Status (2026-12-03): never run.** The CPU rows (`$F/holdout-own-rows`) were built, but the GPU stages and the fit
were held unless reference peaks left the exact-copy loss in place; the rows were deleted with
`outputs/experiments/one-model-ranker/fold0/` on 2026-12-03 ([data registry](../../../data/registry.md)).

The arm names two things:
- **The rows:** `build_crossencoder_lists own-reference`, tier A's `own-timstof-reference` lists. Each `enveda-180`
  molecule with two spectra of one adduct and first energy gets one class-1-only row: one spectrum leaves the query and
  stays in the bank as the truth's reference. These need no flag and combine with `--extra-root`.
- **The fit flag `--own-reference`:** identity-only analogue tokens from the `analogues` stage. Only the flag is
  refused with `--extra-root`, and it raises without the stage's files.

**Rows, measured on fold 0 (CPU stages run 2026-11-22, into new folders only):**
- 22,482 rows (fold 0: 4,505; training folds: 17,977), all class-1 eligible.
- `own-reference` took 75 s and `set` 60 s; they wrote `$F/holdout-own-rows`.
- The draw shifts: the training folds' class-1 pool is 14,159 lists (2,889 timsTOF), so the rows would be up to 56% of
  the class-1 draw at the fixed .17.
- On tier A a .47 share diluted the non-timsTOF no-copy lists (.688 → .603). The rows also differ in query make-up
  (one spectrum fewer).

Commands (`R=$F/holdout-own-rows`, `M=$F/holdout-own`). Times are this cycle's fold-0 stage times scaled by molecules:

| Step | Command | Device | Cost |
|---|---|---|---|
| 1 | `$P.build_crossencoder_lists own-reference --output $R --source $F/holdout --joint $J` | CPU | done (75 s) |
| 2 | `$P.build_crossencoder_caches set --output $R --joint $J` | CPU | done (60 s) |
| 3 | `$P.build_crossencoder_caches encode --output $R --pack $N --joint $J` | GPU | about 9 min (hold-out: 25 min for 64,373) |
| 4 | `$P.build_crossencoder_caches pool --output $R --pack $N --device cpu --workers 4` | CPU, beside 5 | about 10-15 min (19 min at 8 workers) |
| 5 | `$P.sample_crossencoder_novo --output $R --pack $N --joint $J --world class1` | GPU | about 2.8 h (4 h 11 min for 34,048) |
| 6 | `$P.build_crossencoder_caches merge --source $F/holdout --rows $R --output $M --pack $N` | CPU | minutes; writes about 11 GB (`peaks.npy`) |
| 7 | `$P.build_crossencoder_caches candidates --output $M --pack $N --workers 4` | CPU | about 2-3 h at 4 workers beside a fit (1 h 22 min at 12 between fits) |
| 8 | `predicted` on `$M`: two `--shard 0\|1 --shards 2` processes, then `--shards 1` (flags as in [fold-0 commands](fold0-sets.md#commands)) | GPU | missing pairs only: about 0.3-1M [est.], 10-35 min at 460 pairs/s |
| 9 | `$P.build_crossencoder_caches iceberg-predicted --output $M --packs '["'$N'"]' --weights $G/iceberg-gen/inten/export/iceberg.pt --batch 128` | GPU | the same pairs, about 0.6-1.8 h at 637 s per 100,000 |
| 10 | `$P.build_crossencoder_caches references --output $M --joint $J --packs '["'$N'"]'` | CPU | about 1 min (40 s) |
| 11 (flag only) | `$P.build_crossencoder_caches analogues --output $M --pack $N --joint $J` | GPU | about 2.4 h for 86,855 molecules at tier A's 10 a second |

- GPU total: about 4-5 h for the rows, plus 2.4 h for the flag.
- Steps 8-9 run after the hold-out ICEBERG store finishes and never beside a fit.
- `merge` inputs pre-flighted on CPU: the molecule tables concatenate (86,855, 22,482 own), the `test.parquet` schemas
  are equal, and every root array and `banned.npz` matches in dtype and trailing shape.
- `merge` keeps the hold-out's 64,373 molecules first and unchanged. `candidates` rebuilds all three worlds over the
  merged set. The registry, pool names and masses are hard links, but `candidates` writes through `.partial` and
  renames, so `$F/holdout` is not touched.

Fit (one run per piece; about 30 min, since the rows add about 36% more lists an epoch), then score and read:
```
$P.train_crossencoder fit --root $M --pack $N --read-fold 0 --output $X/runs/fold0-own-rows-e4 --epochs 4 --compile
$P.train_crossencoder score --root $M --pack $N --split heldout --fold 0 \
  --checkpoint $X/runs/fold0-own-rows-e4/checkpoints/last.ckpt --output $X/runs/fold0-own-rows-e4/scores-fold0-all.parquet
nice -n 19 uv run --locked python -c "import polars as pl; s = pl.read_parquet('$X/runs/fold0-own-rows-e4/scores-fold0-all.parquet'); s.filter(pl.col('molecule') < 64373).write_parquet('$X/runs/fold0-own-rows-e4/scores-fold0.parquet'); s.filter(pl.col('molecule') >= 64373).write_parquet('$X/runs/fold0-own-rows-e4/scores-fold0-own.parquet')"
$P.read_ranker_fold0 --root $F/holdout --pack $N --fold 0 \
  --runs '{"fold0-full-e4": "'$X'/runs/fold0-full-e4/scores-fold0.parquet", "fold0-own-rows-e4": "'$X'/runs/fold0-own-rows-e4/scores-fold0.parquet"}' \
  --output $X/runs/fold0-own-rows-e4/read-fold0.json
```
- The training log's `class1/*` values include the fold-0 own rows. The paired read uses the hold-out molecules only.
- If `candidates` rebuilt a hold-out list differently, the read raises ("scored other lists"); then read the run
  alone.
- With `--reference-peaks` added, read with `--common-lists`, as in (i).
