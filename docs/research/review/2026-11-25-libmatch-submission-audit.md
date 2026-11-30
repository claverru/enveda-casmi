# Library-match submissions audit (subs 56 and 57), 2026-11-25

**Verdict.** No wiring defect, missing input or train/inference mismatch specific to submissions 56 and 57 was found:
their kernels ran the checkpoints that were read on fold 0, on the same candidate lists as submission 53, with the
library-match, analogue-match, prior and GLACIER inputs matching what training saw. One inherited defect is
confirmed in the pack both rankers trained and were read on (the class-3 fingerprint-rank gap, fixed in code on
2026-11-24 but never rebuilt), shared with submission 53, so it does not explain the loss against 53 but makes the
local class-3 numbers unusable. The board loss is therefore not a kernel bug; what remains untested is whether the
fold-0 gain transfers outside fold 0 (no external-truth read of these rankers exists).

Scope: read-only audit on CPU (4 threads); nothing in `src/`, `scripts/`, the kernel builds or the runs was changed.
The Kaggle work directory is not available, so kernel-side feature values were checked through code identity,
input identity and the stage logs, not by reading the kernel's tables. Not run: an end-to-end re-scoring of fold-0
lists through the kernel snapshot, and any GPU check.

## Board facts

| Sub | Ranker | Visible ↑ | Public ↑ |
|---|---|---|---|
| 53 (parent, best one-model ranker) | `fold0-priors-e4`, GLACIER v14 | .830 | .449 |
| 56 | `fold0-libmatch-cool-e3-0.5`, role-table GLACIER | 1.000 | .426 |
| 57 | `fold0-libmatch-anamatch-constant` epoch 6 | 1.000 | .405 |

## What ran

- **Checkpoints.** `ranker.ckpt` of both datasets equals the run checkpoint by SHA-256 (`fold0-libmatch-cool-e3-0.5/checkpoints/last.ckpt`,
  step 516 of the cooldown; `fold0-libmatch-anamatch-constant/checkpoints/epoch-6.ckpt`, step 6,186). Options: depth
  100, `forward_models ["glacier"]`, `exclude []`, `library_match true` (57 also `analogue_match true`); the kernel
  overrides only `root`, `pack`, `compile` and `depth` (100).
- **Same lists as 53.** Kernel logs of 53 and 56 report the same 52,604 structures and 67,589 GLACIER pairs, the same
  `{'class 2': 400, 'class 3': 400}` lists and the same `members.parquet`; 57 reports 52,607 and 67,598 (3 more
  structures, cause not found; its joint step also loaded and sampled in different times). The encoder-side code
  (`queries.py`, `sets.py`, modeling) is 53's. Between 53 and 56 the kernel's inputs differ only in the library-match
  features, the GLACIER weights and the checkpoint; the ranker code that reads them changed too and was compared by
  snapshot diff, not by re-scoring.
- **Code delta 53 → 56** (`diff -rq` of the snapshots): `crossencoder/{batches,candidates,model,peaks,priors,store,training,worlds}.py`,
  new `library_match.py`, `glacier/{features,model,training}.py`, `build_crossencoder_caches.py`, `predict_ranker.py`.
  `candidates.py` changes only `class_three` (the rank shift), which the kernel builds but never scores
  (`predict_ranker.py:70,466` scores the class-2 world). 56 → 57 adds `analogue_match.py` and its plumbing only.
- **Visible outputs.** 56 against 53: rank 1 equal on 68.5% of 400, 56's rank 1 always inside 53's top 25; 57 against
  56: rank 1 equal on 400 of 400.

## Suspects

| # | Suspect | Verdict | Evidence |
|---|---|---|---|
| 1 | Library match at inference against training (banned rows, masks, adducts, cleaning, precursor, scaling, gap over the same list) | RULED OUT | Same function both sides (`library_match.py:326` `write_library_match`, identical file in the snapshot and the live tree). Training bans the molecule's own rows and loose copies (`library_match.py:433`, `worlds.py:87`); the kernel's ban list is empty (`predict_ranker.py:367`), right for hidden queries. In the training pack every class-2 and class-3 truth has `bank` false and zero features (51,685 and 29,911 truths, 0 with a match), as a hidden class-2 or class-3 truth has. `exactness` and `gap` are computed in `Lists.__init__` after the same depth filter in both (`store.py:215-290`, depth 100 both). Query adduct and precursor in the training set are the raw ones (0 of 420,159 spectra relabelled, largest precursor difference 6e-5 Da), as in the kernel. `clean_peaks` reads the same `spectra` settings in both (`configs/baseline.yaml` for the training build and the joint export's `config.yaml`: 100 peaks, margin 2.0, 5 minimum, 20 ppm). |
| 1b | Class-3 lists missing from `library-match.parquet` (`write_library_match` reads worlds 0 and 1 only) | RULED OUT | All 1,144,403 `bank` rows of `candidates-class3.parquet` join the table (the class-3 bank rows are the class-2 ones). In the kernel the scored world is world 1. |
| 1c | Bank peaks cover the kernel's bank; ids of the extra bank | RULED OUT | `bank-peaks-roles`: 2,490,309 rows = `bank_spectra` of `casmi-joint-novo-roles`, 273,602 of 273,615 structures with spectra; the Kaggle copy's `offsets`, `adducts`, `rows`, `precursors` are byte-identical and `mzs.npy` the same size. Extra `bank_peaks`: offsets over 311,361 structures = `structure_offset` 273,615 + 37,746, 107,796 rows, row counts per structure equal to `owners.npy` (100%); `labelled` of extra structures is the same absolute id (`extra.py:133`), and `slice_of` returns empty outside a store's range (`library_match.py:207`). |
| 2 | Bank extra in the kernel but not in training | MISMATCH, small, not a wiring bug | The training set holds 0 extra structures (largest `labelled` 273,515) and its `library-match.parquet` was built without `--bank-extra`; the kernel matches against 107,796 extra spectra (11,497 known structures gain spectra, 37,746 new structures become `bank` candidates). Feature kind and scale are the same; extra spectra hold a median 30 cleaned peaks against 21 in the bank. Lists with extra structures already cost nothing on the board (sub 52 = sub 41, .442). Effect on 56 unmeasured. |
| 3 | GLACIER: training store against kernel weights and settings | RULED OUT | `stores/glacier-roles/model.json` names `glacier-roles/cooldown/step-10358-0.5/checkpoints/final.ckpt`, the manifest of `casmi-glacier-roles` the same step with batch 128; the store was built at batch 128 (the v14 store at 256 against 64 in sub 53's kernel). CPU spot check, snapshot code + `glacier.pt` against store rows: mean cosine .997 (48 pairs) and .981 (64 pairs), 92% and 87% of blocks above .99; the same pairs with the v14 weights: .934, 29% above .99. Control: v14 weights against the v14 store give the same residual (.996 and .981, 95% and 85%), so the residual is not a model difference; its cause is unattributed (CPU fp32 against GPU bf16, or batch padding, which the [T4 check](../../engineering/kaggle-inference-speed/hidden-run.md#glacier-on-both-gpus) found to change rows) and applies to sub 53 alike. The GLACIER code of 56 and 57 is newer than the one subs 50, 51 and 53 shipped (edited 2026-11-24 11:56): `training.py` changes the loss's cosine only, `model.py` the replica cache of the second GPU (weak keys, weights re-copied, no arithmetic change), `features.py` the source of the unreachable-pair mask (CPU featurization); 53's snapshot code returns the identical numbers on the check. |
| 3b | Forward-model leak | RULED OUT for the role-table GLACIER; known residue | No role-table training row shares a structure or key with the hold-out ([GLACIER fine-tune](../../validation/runs/glacier-finetune.md#data)). The released weights saw MassSpecGym's 4,533 fold-0 structures and both rankers trained with `mask_seen_forward false`; the reads exclude those molecules. Sub 53's ranker (checkpoint of 2026-11-23 09:31, before the store swap at 18:15) trained on the v14 store with 73% of truths seen and still scores higher. |
| 4 | Sub 53's `queries.py` and `sets.py` kept in the kernel | RULED OUT | The live `sets.py` differs in `eligible_spectra` only (set building, not used by the kernel); the live `queries.py` is the new encoder API. The kernel's encode stage is 53's code on the same joint dataset, and the hold-out pack (`probabilities.npy`, `peaks.npy`, spectral lists, 2026-11-21) was built with that API. |
| 5 | Priors | RULED OUT | `casmi-ranker-priors` files are hard links of `one-model-ranker/priors` (same md5 for `adducts.npz`, `depositors.parquet`, `fit.json`), and `fold0/holdout/priors/adducts.npz` has the same md5. `priors.py` changed only by dropping the `names` argument (priors always on). 57 reads a `/tmp` copy of the same folder. |
| 5b | Analogue match (57) | RULED OUT for wiring; extra bank as in row 2 | Same function both sides (`analogue_match.py:402`, identical to the live file); the truth's own structure is masked from the analogue set in training (`analogue_match.py:533`) and same-mass structures are outside the 0.05-200 Da window in both. `analogue-match.parquet`: 8,806,327 rows, no NaN, every listed candidate of the three worlds joins, `ap3_for` non-zero on 99.99%. The build command is not recorded; the kernel's analogue index includes the extra bank's structures. |
| 6 | Stage logs | RULED OUT | All stages exit 0; a grep of both logs for `Traceback`, `Error`, `Warning` and `nan` finds only torch Inductor deprecation notices in the joint step and nbconvert syntax warnings. `library_match` 106 s in 56 against 16 s in 57 with identical `library_match.py`: the same session read the priors parquet in 1,630 s (714 s in 53, 5 s from `/tmp` in 57), a cold input disk. T4 runs the ranker in fp32 (`predict_ranker.py:475`), as in 53. |
| 7 | Class-3 fingerprint-rank gap in the training pack | DEFECT, inherited (also in 53) | `fold0/holdout/packs/roles/candidates-class3.parquet` is dated 2026-11-22: 59.4% of its 53,295 class-3 lists have no fingerprint rank 0 (0% in classes 1 and 2), the shortcut described in the [implementation notes](../../validation/runs/one-model-ranker/implementation.md#class-3-fingerprint-ranks-2026-11-24). Both rankers were fitted on 2026-11-25 on this pack and read on it. The kernel's lists never show the gap, so the class-3 behaviour learned on 38% of the training lists is not triggered on hidden class-3 molecules, and local class-3 numbers (57's +.6 class 3 and +2.0 novel COCONUT class 3 against 56) rest on it. |
| 8 | Corrected adducts and masses in the training set (the other 2026-11-24 fix) | RULED OUT as material | Stored adducts and precursors are raw; the set's molecule mass differs from the raw median by more than 5 ppm on 0.34% of 64,373 molecules (riken 4.0%, mona 1.4%). |

## The one defect and its fix

- **Class-3 rank gap (row 7).** Minimal fix: rerun the `candidates` stage of `build_crossencoder_caches.py` for
  `fold0/holdout` pack `roles` with the current `candidates.py` (it shifts the ranks below the removed truth), then
  rebuild `library-match.parquet` and `analogue-match.parquet` only if the candidate pairs change (they are keyed by
  molecule and structure id), and refit before the next class-3 decision. It applies to every fold-0 ranker so far,
  53 included.

## What the audit does not explain

- The loss of 56 against 53 (−.023) and of 57 against 56 (−.021) is on hidden class-2 and class-3 molecules and is
  not produced by any input or code mismatch found here.
- Three changes separate 53 from 56 and the board has not seen them apart: the role-table GLACIER (sub 50, its only
  board read, lost .010 with energy bands), the constant-rate schedule with a cooldown, and the library-match
  features. A role-table ranker with priors and no library match was never submitted.
- In the training pack 31% of class-2 lists hold a library decoy with a raw-peak match of .7 or more (11% at .9 or
  more), and in class 1 the best match of .9 or more is the truth in 84% of lists; 56% of the hold-out molecules are
  `enveda-180`. Whether hidden class-2 lists show the same decoy statistics is not checked by any local read: the
  external-truth sets (`one-model-ranker/external/{np-replay,e180-replay,timstof-heldout}`) carry no role-table
  GLACIER store or library-match table, so neither ranker was read outside fold 0.
- The library-match input has no training dropout (`batches.py:395-402` drops priors and feature families
  only), so the ranker cannot fall back when the feature distribution moves.

## Follow-up: subs 58 to 60

Board reads that split the three changes: 58 (role-table GLACIER, constant + cooldown, no library match) .421; 59
(GLACIER v14, constant + cooldown, library match) .414; 60 (GLACIER v14, cosine, library match, derivatives, energy
bands, match statistics, the rebuilt `holdout-v14-deriv` pack) .426. The role-table GLACIER is not the cause; the
constant schedule lost .012 against cosine with the same GLACIER and library match (59 against 60).

Checks on the sub 60 kernel and its training root, none a defect:

- GLACIER store: every ranker's training store matches its kernel model. `fold0-priors-e4` (sub 53) trained on
  2026-11-23 09:31, before `holdout/predicted` was rebuilt with the role-table GLACIER (18:15); `holdout-v14/predicted`
  links `predicted-shipped-glacier`; `holdout-v14-deriv/predicted` was assembled from `stores/glacier`
  (`glacier-finetune-all-adducts-tail`, updated 2026-11-25 15:10).
- Derivatives world: the kernel writes only `derivatives-masked-test` (`worlds=(1,)`) and scores only the class-2
  world (`ranker_lists`, `CLASS_TWO`), which reads that file; training has both worlds.
- No zero-mass transform: the smallest of the 32 deltas is 2.016 Da, so a derivative can never be its own parent.
- Masked priors are not a label: class-3 truths get `ABSENT_PRIORS` (log CID 9.5, the rest 0), and 94% of de novo and
  derived decoys carry the same vector from `structures.parquet`.
- Schedule: `cosine` uses the same warmup (3% of all steps) and decay as sub 53's code.

The class-3 fingerprint-rank gap is fixed in `holdout-v14-deriv` (0.1% of class-3 lists miss the fingerprint
list's rank 0, against 59.4% in `holdout`), so sub 60 is the first ranker trained without it; subs 53 to 59 all
trained with it. In that pack the derivatives put the truth in 14.5% of class-3 lists (5.6% through derivatives
alone); the simulated class-3 truths are COCONUT members with library relatives, so hidden novel truths may be
reached less often.
