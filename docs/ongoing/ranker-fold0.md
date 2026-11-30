# Ranker fold-0 sets (2026-11-20)

The one-model ranker's sets on the role table's hold-out ([data splits](../data/data-splits.md)), replacing tier A
(`probe-isomer-negatives-20k`), the 990-molecule validation set, the tier B control and the natural-product, 332 and
Multiplex external sets. **Status (2026-11-24):** built and used by every fold-0 fit
([fold-0 arms](../validation/runs/one-model-ranker/fold0-arms.md)); after the
[2026-11-24 fixes](../validation/runs/one-model-ranker/implementation.md#class-3-fingerprint-ranks-2026-11-24) the `candidates` stage, the
lists and the adduct prior need rebuilding before the next fit. Code written 2026-11-20. At writing, `holdout`, the new `banned` report and `write_set`'s streamed join, sort and sink had
not run (training kept free RAM at 8-10 GB); all three have since run (`fold0/holdout/banned.json` exists) and every
fold-0 fit used them. The hold-out counts
below come from the role table and the spectra metadata.

## Design

- **Hold-out set** `fold0/holdout` (`build_crossencoder_lists.py holdout`): every (structure, library) molecule of the
  labelled hold-out (all five inner folds) that has a test-adduct spectrum within the precursor and mass tolerances. All of
  those spectra are its query, as before. `molecules.parquet` has split `heldout` and the role flags `inner_fold`, `read`,
  `read_order`, `nearest`, `novel`, `documented`, `coconut`, `enamine`, `np_examples`, `heldout_332`, `np_59` and
  `massspecgym_train`. `nearest` and `novel` are measured against the training role, taken from the table.
- **Folds at fit and score time.** Lists stay whole for every labelled molecule, so any inner fold can be read without a
  rebuild. `train_crossencoder.py fit --read-fold k` (default 0) trains on the other inner folds and
  reads fold k after the last epoch. `score --split heldout --fold k` scores one fold. Only split `multiplex` still drops
  lists whose truth is missing.
- **Worlds.** Class 1 is unchanged: `banned` bans the query spectra and their loose-key re-deposits, and 15% of class-1
  rows keep an exact copy, in every fold, flagged `exact_copy`. Reads that must exclude them filter on the flag. The
  ranker decides on class 2, which exact copies do not touch. Classes 2 and 3 mask the own structure, as before.
- **MassSpecGym flag.** A molecule with `massspecgym_train` gets no class-2 or class-3 list (`candidates`) and no masked
  de novo draw (`sample_crossencoder_novo --world masked`); it trains and reads in class 1 only. This replaces
  `sets.blocked_structures`, which dropped those structures altogether.
- **Multiplex set** `fold0/multiplex` (`build_crossencoder_lists.py multiplex`).
  - Membership comes from the role table: source `multiplex`, role hold-out, `isomer_free` (N1). Every row joins exactly
    one replay molecule by metric key, or the stage raises.
  - Spectra and pool facts come from `data/prepared/multiplex-replay`.
  - The molecules have structure -1, class 2 and split `multiplex`. Each keeps the table's `inner_fold`; `nearest` and
    `novel` also come from the table.
  - `fit --extra-root` leaves out the read fold's Multiplex molecules (N2).
  - Only no-known-isomer molecules enter, as data-splits' ranker row asks (the all-8,033 arm read −1.2 novel). It stays an
    arm against the hold-out set alone.
- **Bank.** The joint folder's `memory_owners.npy` (`export_joint.py`: every labelled spectrum) defines class-1
  references. The `v4` export matches today's bank exactly: 2,490,309 rows and the same owners. So `banned` gives the same
  rows with `v4` or the fold-0 joint.
- **Shared predicted-peak stores.**
  - Layout: `stores/glacier` and `stores/iceberg` under `outputs/experiments/one-model-ranker/`. Each holds
    `chunks/chunk-<uuid>/{pairs.parquet (key, class), mz.npy, height.npy}` and a `model.json` naming the weights; a run
    with other weights raises.
  - A pair is keyed by the registry's structure key (metric key) and the condition class. `predict_missing` predicts only
    pairs that no set has stored, in restartable chunks of 100,000; `--shard`/`--shards` split pairs by a hash of the key.
  - `assemble` then copies the set's pairs into `<set>/predicted/` and `<set>/predicted-iceberg/` (`pair_rows.npy` by the
    set's registry ids, `predicted_mz.npy`, `predicted_height.npy`). `Cache` and the batches are unchanged, and adding
    chunks never moves a set's rows.
  - The kernel (`predict_ranker.py`) uses its own predicted folder as the store.
  - Limit: a key predicted from one SMILES serves every set, even when another set registered a different SMILES for it
    (stereo, tautomer). The old tier-A stores cannot be imported: their `structures.parquet` registries are deleted.
- **Config.** `LOCAL_CONFIG` is now `configs/baseline.yaml`; the old `joint-list-refits` config no longer validates.

## Counts

Hold-out set: 64,373 molecules, 53,110 structures (of the 54,646 labelled hold-out; 1,536 have no eligible spectrum),
420,159 spectra (1,727 without peaks, 36,915 under 5 peaks; kept, as before). That is 3.9× tier A's 16,305 molecules.

| Inner fold | Molecules | Structures | Spectra | `massspecgym_train` (class 1 only) | Class-2 and class-3 molecules | Novel | Novel undocumented |
|---|---|---|---|---|---|---|---|
| 0 (read) | 13,764 | 10,888 | 98,931 | 2,821 | 10,943 | 8,737 | 6,658 |
| 1 | 12,730 | 10,615 | 79,600 | 2,049 | 10,681 | 8,173 | 6,594 |
| 2 | 12,684 | 10,514 | 82,451 | 2,162 | 10,522 | 7,983 | 6,358 |
| 3 | 12,460 | 10,488 | 78,694 | 1,961 | 10,499 | 8,031 | 6,440 |
| 4 | 12,735 | 10,605 | 80,483 | 2,085 | 10,650 | 8,168 | 6,613 |

Class-2 and class-3 molecules are those with a list in those worlds before `candidates` (molecules minus flagged); the
lists that keep the truth are known only after `candidates`. No metric key of the hold-out lies in two inner folds.

- Libraries: `enveda-180` 35,754 molecules, `pluskal_ms2` 9,455, `gnps` 8,576, `riken` 2,788, `mona` 2,165, others 5,635.
  Spectra per molecule: median 4, mean 6.5, max 624. The encoder reads the first 16.
- `massspecgym_train` molecules (11,078) are class 1 only. The class-1 counts per fold (with a reference, exact copies,
  flagged molecules that have no world at all) come from `banned` (`banned.json`, since built).
- Multiplex set (built 2026-11-20, `fold0/multiplex/multiplex.json`): 3,334 isomer-free molecules of 8,033 (fold 0:
  699, then 667, 658, 666, 644; novel 358, 347, 327, 331, 315) with 7,073 spectra (fold 0: 1,476); every role-table row
  joined one replay molecule.

## Commands

`X=outputs/experiments/one-model-ranker`, `F=$X/fold0`, `J` = the fold-0 joint export (`export_joint.py`; `v4` gives the
same banned rows), `N` = its pack name, `G=outputs/experiments/forward-models`,
`P="nice -n 19 uv run --locked python -m scripts.adhoc"`.

CPU, before the GPU stages (check `free -g` first; `holdout` streams the raw spectra into `test.parquet`):
```
$P.build_crossencoder_lists holdout --output $F/holdout
$P.build_crossencoder_lists banned --output $F/holdout --joint $J
$P.build_crossencoder_lists multiplex --output $F/multiplex
$P.build_crossencoder_caches set --output $F/holdout --joint $J
$P.build_crossencoder_caches set --output $F/multiplex --joint $J
```

GPU, per set `S` (`$F/holdout`, then `$F/multiplex`; the class-1 draw on the hold-out only):
```
$P.build_crossencoder_caches encode --output $S --pack $N --joint $J
$P.build_crossencoder_caches pool --output $S --pack $N
$P.sample_crossencoder_novo --output $S --pack $N --joint $J --world masked
$P.sample_crossencoder_novo --output $S --pack $N --joint $J --world class1
$P.build_crossencoder_caches candidates --output $S --pack $N                 # CPU, 12 workers
$P.build_crossencoder_caches predicted --output $S --packs '["'$N'"]' \
  --released $G/weights/glacier-msg/best.ckpt \
  --checkpoint $G/glacier-finetune-all-adducts-tail/checkpoints/final.ckpt --batch 256
$P.build_crossencoder_caches iceberg-predicted --output $S --packs '["'$N'"]' \
  --weights $G/iceberg-gen/inten/export/iceberg.pt
$P.build_crossencoder_caches references --output $S --joint $J --packs '["'$N'"]'   # CPU, after predicted; Cache needs reference/own_rows.npy
```
For `predicted`, two processes with `--shard 0|1 --shards 2` run 1.4× one; then run once with `--shards 1` to assemble.

Training and reads:
```
$P.train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --output $X/runs/fold0-full-e4 --epochs 4 --compile
$P.train_crossencoder score --root $F/holdout --pack $N --split heldout --fold 0 \
  --checkpoint $X/runs/fold0-full-e4/checkpoints/last.ckpt --output $X/runs/fold0-full-e4/scores-fold0.parquet
```
The Multiplex arm adds `--extra-root $F/multiplex`. Rankers are decided and shipped on fold 0; the five-fold cross-fit
was dropped (user, 2026-11-24).

## Fold-0 read

`read_ranker_fold0.py` reads `score --split heldout --fold k` files by label. For each (molecule, world) it takes the
truth's reciprocal rank in the whole scored list: a list without the truth scores 0, ties count against the truth, and
ranks past 25 score 0. The reference is the base order, the candidates' `bernoulli` joined onto the same scored rows,
so every gain is paired by molecule.

- Rows: board-like (novel, class 2 undocumented, board weights .22 / .325 / .455), then class 1 novel (also split by
  `exact_copy`), class 2 novel undocumented (the deciding row), class 2 novel and class 3 novel.
- Slices: all fold molecules, and timsTOF (`timstof_share` > .5; fold 0 has 7,641 of 13,764).
- Columns: rows, truth-listed share (board-weighted on the board-like row), the base, then each run with its gain over the base in points ± the standard
  error by molecule. Later runs also show their gain over the first run. The board-like error sums each molecule's
  influence over the three classes, since one molecule sits in up to three of them.
- Expected base on fold 0, from the lists rebuilt as `Lists` builds them (depth 100, class 1 only with a
  reference): .481 board-like (class 1 novel .719 on 4,644 rows, class 2 novel undocumented .494 on 6,356, class 3
  novel .357 on 7,258; class 2 novel 7,258 rows) and .485 on timsTOF. A real run's base column and row counts should
  reproduce them; if not, it scored other lists (depth, reference peaks) or its file is truncated. Runs scored on other
  lists must be read separately: the script raises when two labels' lists differ.
- In class 1 the Bernoulli order ignores the spectral evidence, so the class-1 gain over the base mostly measures that
  evidence, not ranker quality.
- A real run's "class 2 novel" row should match the fit's logged `class2/novel_mrr25` on the same fold closely (that
  is a separate validation pass); a visible difference needs a look.
- Checked on CPU (2026-11-22, about 3 s) with fake scores built from the base on fold 0's lists at depth 100: the
  base as the score gives 0.0 ± 0.0 on every row, and a truth bonus gives positive gains with the listed shares
  unchanged.

```
$P.read_ranker_fold0 --root $F/holdout --pack roles --fold 0 \
  --runs '{"fold0-full-e4": "'$X'/runs/fold0-full-e4/scores-fold0.parquet", "fold0-multiplex-e4": "'$X'/runs/fold0-multiplex-e4/scores-fold0.parquet"}' \
  --output $X/runs/fold0-full-e4/read-fold0.json
```

## Cost

Tier A's measured times scaled by molecules (3.9×), next to data-splits' plan (2.5× tier A).

| Stage | Tier A (16,305) | Fold 0, scaled [est.] | Plan |
|---|---|---|---|
| `encode` | 458 s | about 30 min | — |
| `pool` | about 25 min on CPU (faster on the GPU) | about 1.6 h CPU | — |
| Masked de novo draw | 2.9 h | about 9.5 h (53,295 molecules outside MassSpecGym) | de novo about 7 h |
| Class-1 de novo draw | 1.3 h | about 5 h, if 44% have a reference as in tier A | in the 7 h |
| `candidates` | CPU | CPU, hours | — |
| GLACIER store | 1.5 h (3.4M pairs, 621 pairs/s) | 8-9M pairs [est.] at 144 pairs a molecule (depth 100, `v4-preranker-100`), minus the flagged class-2/3 lists: about 4 h | GLACIER and ICEBERG about 25 h |
| ICEBERG store | 3.2M pairs, about 11 min a chunk of 100,000 | about 16 h | in the 25 h |

Whole lists on the training folds add pairs (tier A dropped training lists that missed the truth). The store dedupes pairs
across molecules, so the real pair count is below the per-molecule scaling.

### ICEBERG store speed-ups (2026-11-22)

From the [ICEBERG inference-speed review](../research/review/2026-11-22-iceberg-inference-speed.md), the user's
order (via Research): faster with the store output unchanged up to rounding. Measured on the 3090 at batch 128 on
2,000 evenly spaced pairs of the validation root (`scripts/adhoc/time_iceberg_store.py`, 06:20):

| Variant | Spectra a second ↑ | Kept |
|---|---:|---|
| Per-node gated graph convolution (as built) | 265 | yes |
| Per received bond type (sources summed per node and type, then projected) | 246 | no: 7% slower; heights differed by up to .19 under TF32 (fragments past the top-100 cut swap) |
| Per bond type with a compiled GRU | 243 | no |

- The fold-0 command passes `--batch 128` (the 16 h was measured at 128; the default 32 would take about 19 h).
- Kept: `iceberg_predictor` predicts each distinct (SMILES, energy, adduct, ICEBERG instrument) once and scatters it
  back (the four instrument classes are two ICEBERG inputs); output identical, 1.1% of the validation root's pairs.
- On CPU the per-type form matched to 1.7e-6 (fp32), so the GPU difference is TF32 rounding meeting the top-100 cut.
- `time_iceberg_store.py` runs in the chain before the build and prints the measured ETA on the fold-0 pairs.
- Not applied (they change the spectra): one tree for both energies, 50-node trees.
- **Profile** (torch profiler, 800 validation spectra at batch 128, 06:40): GPU kernels fill 83% of wall time.
  TF32 tensor-core matrix products (`mm`, `addmm`: the generator's and intensity network's projections) take 60%
  of kernel time, the fused GRU cell 14%, gathers and `index_add_` 14%, the rest small. The 17% of wall time
  outside kernels is the expansion loop's host syncs (2,534 `cudaStreamSynchronize` for 800 spectra: `nonzero`,
  `int(max)` and the data-dependent shapes of each tree level).
- **Batch and processes:** batch 256 (atoms 4,096 or 8,192) and 512 (16,384) give 266-267 against 259 spectra/s
  at 128 (+3%, noise level) and change the TF32 tiling, so the stored spectra would not match today's; two
  processes on the one GPU give 121 + 121 = 242 against 262. Neither kept. Each comparison timed its own
  batch-128 baseline of the as-built code (the table's 265 at 06:20, then 259 and 262), so 259-265 spectra/s is
  the run-to-run spread of one setup; the other two runs' sample and time were not recorded.
- **Left:** removing the host syncs from the tree expansion (a rewrite of `FragGnn.fragments` with fixed-size
  device-side selection) is worth at most the 17% outside kernels; CUDA graphs need static shapes, which the
  expansion does not have. Not attempted for this build.

The first fold-0 fits and their board scores are in [fold-0 arms](../validation/runs/one-model-ranker/fold0-arms.md#first-fold-0-fits-queued-2026-11-22).

## Not settled

- **Novelty against the bank.** `novel` is measured against the training role (the split's definition), but the ranker's
  kNN prior and spectral lists search the export's bank, which holds every other hold-out structure. A read-fold molecule called novel can still have a close hold-out relative in the prior, so
  the deciding slice (`class2/novel_mrr25`, board-like) is not novel against everything the lists see. Tier A measured
  `nearest` against every other labelled structure. Not changed; the count of such molecules is not measured.

## Still to do

- **Before the next de novo draw (user, 2026-11-24): profile and speed up `sample_crossencoder_novo.py`** (roles pack:
  10.5 h for 5.6M graphs, about 155 graphs/s, never profiled); details in
  [ranker after the joint](../validation/runs/one-model-ranker/pack-after-joint.md#3-pack-from-the-new-joint-gpu-about-11-h-the-long-pole).
- Rebuild what the [2026-11-24 fixes](../validation/runs/one-model-ranker/implementation.md#class-3-fingerprint-ranks-2026-11-24) name:
  the `candidates` stage of every pack, `build_crossencoder_lists.py` and `fit_adduct_prior.py`.
- From the 2026-11-20 build list, not seen run since: `references` on the Multiplex set (structure -1, no own blocks);
  the old `external/multiplex` set lacks `reference/`, so its `--extra-root` arm could not have loaded either.
- `iceberg-predicted` has no `--shard`; two processes on the one GPU fell to 54 spectra/s combined.
