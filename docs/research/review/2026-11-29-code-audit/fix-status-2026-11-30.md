# Where the audit fixes stand (2026-11-30)

Which audit fixes are in the live tree, which are held as patches and what each class changes. Records of the fix loops:
[audit 3 review](audit3-review.md), [bug list](audit4-bugs.md), [fix pass](audit4-fix-pass-1.md), [review](audit4-review-1.md).
Moved from the [upstream rebuild](../../../validation/runs/upstream-rebuild-reads.md) plan.

## Batch of 2026-11-30 00:30 (audit 3)

Made in a scratch clone, since deleted; reviewed ([record](audit3-review.md)). 16 applied to the live tree while the
pack was on hold: listwise-loss NaN guard, resume seeds, `cool()` bounded by steps, GLACIER deciding metric
`ood/strict/glacier_score`, joint weights-only resume on absolute steps, decoder-standalone seeding, empty-slice rounding,
`predict.py --names` check, ICEBERG explicit H, merged GLACIER list-read peaks, `--rerank` and empty `forward_models`
ValueErrors, `training_set` extra guard, `joint_novo` CPU fallback, topology side structures, `Stacked` indexing.

Deferred, patches in `outputs/training/logs/deferred-fixes/`:
- the diffusion zero-marginal hydrogen mask: it changes de novo draws, so apply it only when every draw and the kernel are
  regenerated together, after counting how often the old sampler lands on a zero-marginal state;
- the derivatives spawn pool: after the step-7 code freeze; the kernel keeps sub 69's proven fork path.

The 5-cycle formula stays: fixing it changes the trained decoder's inputs.

## Pack out-of-memory, 2026-11-30 03:37

`candidates-e180` was OOM-killed (main process 23–29 GB at 8 and at 2 workers). Cause: an uncommitted Nov 29 16:23 change
(not from the audit batch) moved `retrieval.graph_names` from a fork pool to a spawn pool whose initializer pickles the
whole `CompactGraphs` (2.2 GB codes and more) into every worker; with 1 worker it decodes in process, which is why the bench
candidates passed. Reverted to the fork pool (identical to HEAD and to sub 69's snapshot); without the revert the frozen
definitive kernel would have copied the graphs into its 2 Kaggle decode workers. Rerun at 8 workers: 47 s, 15.7 GB peak.
The small sets run in `logs/definitive-small.sh`; `logs/definitive-relaunch.sh` restarts the pack (v2: holdout candidates
retry at 2 workers on a crash) and the ranker chain once the running holdout draw ends (~05:40).

## Bug-fix batch of 2026-11-30 (audit 4)

Made in a scratch clone (deleted 2026-11-30; merged code in `logs/deferred-fixes/fixes4-merge.patch`), reviewed.
15 fixes go into the live tree right after the step-7 code freeze (`logs/deferred-fixes/apply-fixes4-after-freeze.sh`,
patch `fixes4-merge.patch`), so the definitive kernel keeps the pack's code; the GLACIER fixed retrain runs on its `merge`
branch ([plan](../../../validation/runs/upstream-rebuild-reads.md#fixed-glacier-and-folds-1-4-2026-11-30-to-12-01)).

- **Change what GLACIER learns and reads:** #1 fragment loss on null-energy rows (197,593 of 1,389,823 fold-0 tree rows were
  left out, all of GNPS), #3 electron-mass correction on targets in both pipelines, #7 Multiplex as Orbitrap, and #14
  (GLACIER OOD reads merge 20/40 eV peaks, so reads after the merge are not comparable with earlier ones: re-read old
  checkpoints on the new code before comparing). Never resume a pre-merge GLACIER run across them.
- **Open:** the shared electron-mass table is off for MoNA negative (already corrected, 1.1% of rows) and mixed for RIKEN,
  MS-DIAL and SpectraVerse negative.
- **MIST subformula caps** (250k heavy combinations, 10M rows) change 7 rows of `annotations-64-roles-v2` (labelled
  formulas of at least 1,633 Da) and 16 of 41.95M GeMS spectra; `RULE_VERSIONS` stays unchanged by user decision
  (2026-11-30).
- **Held as patches in `logs/deferred-fixes/`:** #9 GLACIER fp16 on sm < 8 (never run on a GPU; would score fp16 peaks with
  a ranker trained on bf16 stores) and #15 greedy peak groups plus its empty guard (changes ranker-pack features: packs,
  store and ranker rebuilt together).

## Batch 5 (2026-11-30 evening): applied 19:25

Second bug list of the day ([list](audit5-bugs.md), [fix pass](audit5-fix-pass-1.md), [code review](audit5-review-1.md)) plus the user's own review (commit `483e864`); merged as `outputs/training/logs/deferred-fixes/fixes5-merge.patch`. None of it changes what the encoder, MIST, joint or GLACIER trainings see, so folds 1–4 stay consistent with fold 0.

- **Applied, output-preserving:** analogue non-finite guards and precursor tracking (#6), 0-heavy-atom subformula guard (#10), stale `bit_table` on refit (#13), `reference_rows` bounds (#14), shared-memory cleanup (#16, #17), `Stacked` indexing (#18 and the review fixes), dead `fusion_loss` branch removed (#3), resumed encoder-pretraining cooldown seed (#11).
- **Applied, change ranker packs and reads (before the fold 1–4 packs):** `eligible(world=0)` no longer requires `same_adduct` (#1: the definitive ranker's .648 board-like read was inflated by it; sub 79's .606 used the old rule); derivative-only and de novo candidates now get pool priors (#9); reference polarity follows the adduct sign, 6,022 rows (#12).
- **Applied, kernel:** zero-shot derivatives always written at inference, matching sub 69 (#2), so the definitive kernel's freeze patches are obsolete. A live-tree kernel must attach `claverru/casmi-pool-keys` and pass `--pool-keys` (#9; `predict_ranker` checks it up front), and ships only with a ranker trained on a pack rebuilt with #9.
- **Data rebuilds still to do, in order, before the fold 1–4 rankers:** fold 0 `set` (#12) → `candidates` (#9, #12) → refit `adducts.npz` with the fixed `fit_adduct_prior.py` (#4: water-loss adduct columns were dead) and rerun `priors` → retrain fold 0's ranker and redo its reads (#1). The bench-ext structure registry carries 11,595 bad labelled ids from a one-off build (#14).
- **Report only:** grass filter and encoder input features (#7), GLACIER energies and the 16-spectra cap (#15), per-library electron-mass corrections (#8: conflicting evidence, about 1% of rows clearly affected (MoNA negative) plus mixed libraries; changing it alters every training set and forces a `RULE_VERSIONS` bump). **Skipped by the user (2026-11-30)**; fold it into any future full retrain.
