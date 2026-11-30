# Next two submissions (review, 2026-11-20)

Two slots today, both built on the champion, submission 33 (.449). Read-only review of the
[ledger](../../validation/submissions.yaml), the [ICEBERG submissions](../../validation/submissions/iceberg-submissions.md),
the [setups review](2026-11-20-iceberg-submission-setups.md) and the shipped overlay
(`outputs/kaggle/submission-glacier-iceberg-ft/overlay`); nothing was run. Tags: **[board]**, **[local]** (a read in
our docs), **[code]**, **[inference]**, **[est.]**.

## Verdict

1. **Unlocked leader.** Parent 33; one setting, `iceberg_confident` .5 → 1.01, so ICEBERG may move every
   open-regime leader at share .5. 66 of the 150 class-2 truths at ranks 2-25 sit behind a leader the lock holds
   [local], and no board read has removed the lock at a fixed push. Risk: those leaders are right more often than not.
2. **Own collision energy, both forward models.** Parent 33; GLACIER and ICEBERG predict at each spectrum's own
   energy in place of the nearer of 20 and 40 eV. Both fine-tunes trained on the real energy [code, docs], and 26%
   of natural-product timsTOF spectra are at 60 or 80 eV [local]. Risk: new code without a Kaggle stand-in check.

Both read against .449 on the sorted board. They differ in kind: slot 1 gives ICEBERG more freedom, slot 2 makes
the predictions of the two channels that carry our gains (GLACIER +.035, ICEBERG +.018 [board]) fit the spectrum.

| Submission | ICEBERG | Push per sd | Rank-1 moves, ratio to 32 [sim] | Public ↑ |
|---|---|---|---|---|
| 19, fast base | none | 0 | 0 | .431 |
| 29 | intensity fine-tune, [M+H]+, share .3, lock .5 | .39 | about 1 | .442 |
| 32 | generator fine-tune, ten adducts, share .3, lock .5 | .39 | 1.0 | .438 |
| 34 | five statistics, share .3, no lock | .65 | 2.3 | .444 |
| **33, champion** | share .5, lock .5 | .90 | 1.9 | **.449** |
| Slot 1, unlocked leader | share .5, no lock | .90 | 2.85 | |
| Slot 2, own energy | 33's settings, new predictions | .90 | 1.9 | |

**Size.** MRR@25 is a plain mean over molecules and the public board holds about 124 of them, so one truth going
from rank 2 to rank 1 is +.004; 33 over 32 is under three such molecules [inference]. Slot 1: −.010 to +.015.
Slot 2: −.005 to +.010 [est.]. Neither is shown to be a .01 step; slot 1 has the wider spread.

## Slot 1: unlocked leader

- **What the board says.** A leader free to move gained under the lock (29 over 28 and 30). The lock itself has one
  read, 34 over 32, confounded with five statistics; 33 gained by dose with the lock on, and 34 had more simulated
  reach than 33 yet scored lower. This slot is the missing read: the lock removed at the champion's push.
- **The margin is the guard.** At .90 per sd, a leader above .9 (5.0 ahead of rank 2) needs a 5.6 sd swing, 2% of
  simulated moves. The .5 to .9 band opens (wrong leader to truth 1.5 to 2.6); its leaders are right .57 to .82 of
  the time on validation, .41 on novel undocumented rows [local], and less often on the board.
- **Build.** One entry in `VERSIONS` of `outputs/kaggle/submission-glacier-iceberg-ft/make_notebooks.py`:
  `"ten-share5-unlocked": COMMON | {"iceberg_share": 0.5, "iceberg_confident": 1.01}`. Same overlay and datasets
  (`claverru/casmi-iceberg-finetuned` v3, the fast base's sources). No code change: `pinned` is never true at 1.01
  [code, `IcebergChannel.reordered`].
- **Runtime.** As 33: commit run about 18 min (predict about 500 s, RAM peak 17.2 GiB), scoring about 105 min [board].
- **Checks.** Visible test .998; on 33's local CPU molecules, `molecules` equal to 33's and `top1_changed` above it.
  Nothing in the pipeline changes; the 3% of molecules without GLACIER spectra are unlocked too.

## Slot 2: own collision energy

- **The mismatch.** A query's energy is the mean of its collision-energy list (`data/spectra.py:58`). Both
  fine-tunes take that value through a sinusoidal embedding (GLACIER: `finetune_glacier.py:239` and
  [bet 1](../encoder/forward-model-bets.md#bet-1-fine-tune-glacier-on-our-spectra); ICEBERG: `ce`, rounded to 1 eV), but inference predicts
  at 20 and 40 eV and scores each spectrum against the nearer (`candidate_statistics`, `IcebergChannel.reordered`)
  [code]. In `enveda-np-examples` 26% of spectra are at 60 or 80 eV and 34% are stepped, with means of 35, 40 and 50
  [local]. A quarter of the spectra are scored 20 to 40 eV off.
- **Evidence against.** On validation-300 with the released GLACIER, a 10-60 eV grid read .649 against .644 for 20
  and 40 [local]; that set is not timsTOF. `enveda-180`, the timsTOF training library, stops at 60 eV [local], so
  80 eV timsTOF is new to both models. The size on the board is unmeasured.
- **Build** (overlay `enveda_casmi/inference/forward_rerank.py` only; settings, datasets and notebook as 33; kernel
  `claverru/casmi-inference-iceberg-gen-ten-share5-own-energy`):
  1. `predicted_spectra` and the ICEBERG request list: key (structure, adduct, instrument, energy), energy = the
     query's mean rounded to 1 eV. A spectrum without an energy keeps today's 20 and 40 eV pair, merged.
  2. `candidate_statistics` and the ICEBERG loop read the prediction at the query's own key.
  3. Clip the energy to each model's own training range: GLACIER's fine-tune rows, ICEBERG's
     `iceberg-gen/data/rows.parquet` (`ce`).
  4. Print the number of distinct keys beside the `glacier` and `iceberg` lines.
- **Runtime.** Predictions per (structure, adduct, instrument) go from two to the number of distinct energies among
  the molecule's spectra of that adduct. Count that on the stand-in's `test.parquet` metadata before pushing: one
  or two keeps 33's time; four (20, 40, 60, 80 eV as separate spectra) doubles GLACIER's union predictions, up to
  2,000 members a molecule. Worst case predict about 1,000 s and scoring about 3.5 h of the 9 h limit [est.]. RAM
  follows the statistics matrices, not the predictions, so the peak stays near 17.2 GiB [inference].
- **Checks** (local CPU, 4 threads; no Kaggle stand-in check under the GPU-quota rule):
  - stand-in molecules whose spectra are all at 20 or 40 eV, or without an energy, give 33's lists exactly;
  - both ports predict a non-empty spectrum at 60 and 80 eV, and the ICEBERG port check passes there (it covered
    20 and 40 only);
  - visible test .998.
- **What could break.** An energy outside a trained range (the clip); more keys than counted on the hidden set;
  GLACIER statistics drifting under union weights fitted on grid predictions, which is the board risk.

## For the Submission session

- Build both through `make_notebooks.py` on the fast base, as subs 32 to 34; never clone an old kernel.
- Confirm the remaining Kaggle GPU hours first: the weekly quota ran out on 2026-11-19 and resets Saturday 01:00
  CET [inference]. Each slot is one commit run.
- If slot 2 is not built and checked today, its slot goes to the user's fallback, 33 with ICEBERG on [M+H]+ only
  ([open](../../validation/runs/iceberg-generator-finetune.md#after-the-reads)), not to a second share or lock variant.

## Not proposed

- **Five statistics at share .5.** They read at parity with entropy (.670 against .664 [local]), so they add volume,
  not evidence: 1.52 per sd reaches leaders above .9 (a 3.3 sd swing) and changes two things at once.
- **One-model ranker.** Its best arm scored .412 (sub 31) against .431, and the ICEBERG-peak arms are paused behind
  the data-split rebuild. No doc shows a fixed version.
- **Matched regime (leader at .90 or more).** The twin rate on natural products is .288 [local], so the prize is
  real, but the one board read lost (sub 9 below 10) and the score margin does not separate true class-1 leaders
  from twins [local]. It needs a learned decision, not a rule. Deeper window, rank fusion and GLACIER on ten
  adducts: the setups review's reasons stand.
