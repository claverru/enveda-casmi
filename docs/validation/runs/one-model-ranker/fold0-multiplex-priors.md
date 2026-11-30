# Fold-0 arms: Multiplex lists and extra priors (2026-11-22 → 23)

Design, build and checks of arm 2 (Multiplex without the de novo lesson) and arms 4 and 4b (depositor and
adduct-pattern priors) of the [fold-0 arms](fold0-arms.md); their fit results are in [fold-0 arms](fold0-arms.md#results).

**Predates the 2026-11-24 fixes.** These fold-0 reads were taken on packs, lists and adduct priors built before the
[class-3, adduct and read fixes](implementation.md#class-3-fingerprint-ranks-2026-11-24), so their local numbers may be
inflated; board scores are unaffected.

## Arm 2: Multiplex without the de novo lesson

**Pick: the second fix, Multiplex class-2 lists with same-formula rivals (built 2026-11-22).**

Why not class-1 lists only:
- A Multiplex truth has structure −1 and no row in the joint's bank. A class-1 list needs the truth's own spectrum in
  the bank the encoder searches: the kNN prior in `encode`, the spectral list, the bank flag and the measured block.
- That means a new bank export with Multiplex owners, then encode, the class-1 draw, candidates and stores. It is not
  a clean change.
- It would also add class-1 lists and dilute the others, as tier A's own lists did
  ([lookup arms](lookup-arms.md)).

**What was built.** The extra set no longer masks the label's close isomers: same formula, Tanimoto ≥ .8. They now sit
in the hard 31 and in the softmax like any decoy.
- The mask was there for the all-8,033 set's positional isomers, whose label was the expected product. The set is
  isomer-free only, so that reason is gone.
- Removed: `batches.isomers_of_truth`, the `hard_rows` block and the `masked` loss path. Priors stay off and there are
  no prior-matched lists.
- `--extra-root` has no other change, so `fold0-multiplex-e4` cannot be rerun as it was.

**CPU check (2026-11-22).** Batches are byte-identical without `--extra-root` (hold-out training and evaluation,
Multiplex with two forward models); the extra batch differs only by the dropped mask.

The real mixed plan, 4 epochs, seed 20261116:
- 4,028 steps, 362 of them Multiplex, at world shares .17 / .45 / .38.
- 21,364 Multiplex lists drawn from 2,489 molecules, each about 8.6 times; none from the read fold.
- In 2,678 sampled Multiplex batch lists the truth is listed in all, 64.4 rows a list.

The lesson it targets moves little. Hard lists over all 2,489 training-fold Multiplex molecules, by world 2's rules:

| Hard lists, class 2 | Multiplex before | Multiplex after | Hold-out (4,000 sampled) |
|---|---|---|---|
| Lists with a close same-formula rival | 0 (masked) | .227 (.58 a list) | .263 (1.23 a list) |
| A rival beats the truth by Bernoulli | 0 | .014 | .059 |
| Truth is the Bernoulli leader | .609 | .603 | .414 |
| Truth is the top de novo sample | .550 | .529 | .341 |
| Truth is a de novo candidate | .745 | .745 | .575 |

So this arm moves the de novo-leader and Bernoulli-leader shares by about 1-2 points of the 20-point gap. Expect a
small read. The flip read ties the class-1 gain to the same lesson, so a fix that works may take that gain with it.

**Third route, built 2026-11-23: `--extra-novo-blind`.** Multiplex lists carry no de novo scalars, as their priors
are already dropped.
- Evidence: the truth's de novo share is .23 against .03 on the hold-out, and the de novo candidate is the truth in
  75% against 58%. The rivals are not missing; the joint model's draw is simply surer on Multiplex chemistry.
- What it zeroes: `in_novo`, `novo_share` and `novo_reciprocal` (`SCALARS[4:7]`), on the extra set's batches only.
  These are the only inputs from the de novo draws; the `novo` flag reaches evaluation batches only. List building and
  the hard 31 are unchanged, so de novo decoys stay in the lists.
- Also fixed: `--reference-peaks` with `--extra-root` would fail with a `KeyError` on the first Multiplex batch (read,
  not run): the extra cache was built without reference peaks, so its batches lacked `measured`, which the model reads.
  The extra cache now takes `--reference-peaks` and reads Multiplex's own `reference/` store (built after its
  candidates), so Multiplex lists now show measured peaks for labelled decoys. `--extra-priors` already combined.

**CPU check (2026-11-23, real batches, plan of one epoch):**
- Option off: byte-identical batches (SHA-256 of every tensor) against the tree before the change for hold-out
  training (ICEBERG, reference peaks, priors; 3 batches), the three evaluation worlds, and `--extra-root` without
  reference peaks (3 hold-out and 3 Multiplex batches).
- Option on, with the full command's settings: the plan is identical; hold-out batches are identical; Multiplex batches
  differ only in `scalars[..., 4:7]`, all zero (off: 233-784 non-zero rows a batch). Key sets and dtypes match the
  hold-out batches. Multiplex batches now carry measured reference peaks (164-756 rows a batch).
- Source leak checked: in class 2 the truth sits in the fingerprint list in both sets (hold-out 77 of 77, Multiplex
  331 of 332 sampled truths), and rows with only a de novo source are decoys in both. The only truths without a
  spectral or fingerprint source are class 3's, which the option does not touch.
- No class-2 truth shows measured peaks (hold-out 0 of 44, Multiplex 0 of 269 sampled), so reference peaks give no
  shortcut on Multiplex lists. A CPU forward of the ranker built with the command's options runs on a hold-out and a
  Multiplex batch with finite scores.

Fit, score and read on the reference-plus-priors parent (`fold0-iceberg-reference-priors-e4`, fitting since 06:21), about 30 min [est.] then 3 min of scoring:
```
$P.train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --epochs 4 --compile \
  --forward-models '["glacier", "iceberg"]' --reference-peaks --extra-priors '["depositors", "adducts"]' \
  --extra-root $F/multiplex --extra-novo-blind --output $X/runs/fold0-combined-multiplex-blind-e4
$P.train_crossencoder score --root $F/holdout --pack $N --split heldout --fold 0 \
  --checkpoint $X/runs/fold0-combined-multiplex-blind-e4/checkpoints/last.ckpt \
  --output $X/runs/fold0-combined-multiplex-blind-e4/scores-fold0.parquet
```
Read it paired against `fold0-iceberg-reference-priors-e4` with `read_ranker_fold0` and `--common-lists`. The scoring
command takes the forward-model, reference-peak and prior settings from the checkpoint's options, as for the parent.

Earlier rivals-only commands (no ICEBERG):
```
$P.train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --extra-root $F/multiplex \
  --output $X/runs/fold0-multiplex-rivals-e4 --epochs 4 --compile
$P.train_crossencoder score --root $F/holdout --pack $N --split heldout --fold 0 \
  --checkpoint $X/runs/fold0-multiplex-rivals-e4/checkpoints/last.ckpt --output $X/runs/fold0-multiplex-rivals-e4/scores-fold0.parquet
$P.read_ranker_fold0 --root $F/holdout --pack $N --fold 0 \
  --runs '{"fold0-full-e4": "'$X'/runs/fold0-full-e4/scores-fold0.parquet", "fold0-multiplex-e4": "'$X'/runs/fold0-multiplex-e4/scores-fold0.parquet", "fold0-multiplex-rivals-e4": "'$X'/runs/fold0-multiplex-rivals-e4/scores-fold0.parquet"}' \
  --output $X/runs/fold0-multiplex-rivals-e4/read-fold0.json
```

## Arms 4 and 4b: depositor and adduct-pattern priors

Built 2026-11-22 (CPU only). `--extra-priors '["depositors", "adducts"]'` appends 8 columns after the 8 base priors
(`prior_in` 8 → 16 inputs). Off by default; without it batches, widths and checkpoints are unchanged.

**Inputs** (`fit_adduct_prior.py`, [registry](../../../data/registry.md)):
- Depositors: `depositors-v2` (NIST sources inside `spectral`), cut to the six classes and the 98.7M of 105.9M keys
  with any of them (`one-model-ranker/priors/depositors.parquet`, 838 MB; trimmed by columns only, as vendors and
  patents cover most keys). The fit's sets and the kernel join this same file. Columns are log1p distinct depositors / 5, zeroed where
  the base priors are masked (class-3 truths).
- Adducts: a logistic model per test adduct of "the molecule shows this adduct, given its polarity was measured",
  from the candidate's 4,096 fingerprint bits plus polarity flags and log spectra counts. Fitted on 143,939
  `enveda-180` molecules with no key in the hold-out set (all five inner folds), so every hold-out truth is out of
  sample, in the training folds as in fold 0. Labelled `enveda-180` decoys outside the hold-out are in sample, in the
  fit as at the kernel (and so are class-1 truths at the kernel). 12 epochs, best of a 5% structure split. Columns: sum of log p over the observed adducts and of
  log(1 − p) over the absent ones in the measured polarities, p clipped to [.001, .999], each / 5. Not masked: they are
  structure-intrinsic, like the predicted peaks.
- Hold-out AUC of the model (`fit.json`), `enveda-180` molecules: [M−H]− .947, formate .950, [M+H]+ .798,
  [M+Na]+ .802, [M+Cl]− .755 (public notebook: .946, .903, .824, .751). Other libraries: .833, .787, .498, .652.
- `build_crossencoder_caches.py priors --output $F/holdout` wrote `$F/holdout/priors/` (new files only, 22 s).

**CPU check (2026-11-22, scratchpad scripts on real batches):**
- Option off, against a copy of the tree from before the change: 249 tensors of 9 batches byte-identical (hold-out
  evaluation in all three worlds, hold-out training, Multiplex training with GLACIER and ICEBERG). `fold0-full-e4`
  loads strictly and scores identically on CPU. The two-model `Ranker` state (what `fold0-iceberg-e4` saves) has the
  same keys and shapes.
- Option on, three training batches: every other tensor and the 8 base prior columns equal to the option-off batch;
  `priors` is (lists, rows, 16); extra columns span [0, 1.03] (depositors) and [−1.44, 0] (adducts); padding rows zero;
  12 masked class-3 truths read 0 depositors and keep their adduct columns.
- Gradients on a 4-list batch with priors kept: all 8 new input columns of `prior_in` get non-zero gradients from the
  second step (1e-8 to 8e-5; the first step is zero for every prior column, as the reader starts at zero).
- Through `RankerModule.setup` from checkpoint options: `fold0-full-e4` gets prior width 8; a saved checkpoint with
  the option reloads strictly with width 16 in the cache and in `prior_in`, and scores a batch. Cache start-up +2.2 s;
  batch building 5.6 ms against 4.1 ms.
- Kernel path: `write_set_priors` on a scratch set of 150,000 structures and 1,000 molecules built like the kernel's
  gives the same values as the hold-out set's (maximum difference 0.0).

**Within-list AUC on fold-0 class-2 lists** (`read-fold0.json`, truth against same-formula decoys, ties half; raw, no
other prior held, so the depositor columns repeat the [SID-count confound](../../../research/encoder/depositor-priors.md#fold-0-read)):

| Slice (lists) | spectral | patents | medchem | vendors | natural products | metabolomes | adducts present | adducts absent |
|---|---|---|---|---|---|---|---|---|
| All (10,565) | .554 | .502 | .520 | .560 | .532 | .539 | .564 | .551 |
| Novel undocumented (6,094) | .513 | .444 | .456 | .518 | .495 | .499 | .569 | .551 |
| `enveda-180` (7,014) | .513 | .447 | .457 | .497 | .492 | .498 | .575 | .554 |
| Other libraries (3,551) | .635 | .610 | .643 | .685 | .612 | .619 | .542 | .544 |

`spectral` is the expected overstatement: fold-0 truths are library molecules. The adduct columns are the only ones
above .55 on novel undocumented and `enveda-180` lists.

**Kernel.** `predict_ranker.py` runs a `priors` stage after `candidates` when the checkpoint has `extra_priors`
(`--priors <folder with depositors.parquet and adducts.npz>`, required then). Cost on 150,000 structures: 2.2 s and
about 3 GB of RAM for the streamed key join; the dataset grows by 838 MB. The adduct pattern comes from the test
spectra's `adduct` column. The ranker notebooks still lack that mount and flag.

Fit, score and read (about 25 min, then about 3 min of scoring), after arm 1:
```
$P.train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --forward-models '["glacier", "iceberg"]' \
  --extra-priors '["depositors", "adducts"]' --output $X/runs/fold0-iceberg-priors-e4 --epochs 4 --compile
$P.train_crossencoder score --root $F/holdout --pack $N --split heldout --fold 0 \
  --checkpoint $X/runs/fold0-iceberg-priors-e4/checkpoints/last.ckpt --output $X/runs/fold0-iceberg-priors-e4/scores-fold0.parquet
$P.read_ranker_fold0 --root $F/holdout --pack $N --fold 0 \
  --runs '{"fold0-iceberg-e4": "'$X'/runs/fold0-iceberg-e4/scores-fold0.parquet", "fold0-iceberg-priors-e4": "'$X'/runs/fold0-iceberg-priors-e4/scores-fold0.parquet"}' \
  --output $X/runs/fold0-iceberg-priors-e4/read-fold0.json
```
`$F/multiplex/priors` is built too (7 s), so the option combines with `--extra-root`; a Multiplex batch with both
forward models and the option has priors (43, 64, 16), all dropped as usual for Multiplex lists.
