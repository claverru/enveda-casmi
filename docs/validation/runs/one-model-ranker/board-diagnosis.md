# Ranker board diagnosis (2026-11-19)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](../../../data/data-splits.md); the runs here used the old sets.

Why submission 27 (the one-model ranker `full-e4`, public .356) lost .075 to submission 19 (.431), which local read
shows it, and what to run. CPU reads on saved scores only; nothing trained, pushed or submitted. Tags: **[board]**,
**[local]** (on disk), **[inference]** (my arithmetic). The reads are inline Polars joins, no script: the join of
`scripts/adhoc/read_ranker_decision.py` (reciprocal rank within 25 over the whole list, unlisted truth = 0) on other
row groups. Context: [ranker follow-ups](tier-a-followups.md), [design](../../../research/encoder/one-model-ranker-design.md).

## Verdicts

1. **Continue, re-scoped and time-boxed: two fixes, then one board slot.** Both board losses are located: missing
   evidence for lookups, missing candidates for class 2. With both fixed the ranker reads about level with sub 19
   (−.01 to +.01 [inference]), not above it. Parity is not a .02 lever. The stack has none on hand either: subs 23
   to 26 all scored below 19 (.423, .422, .417, .400) [board]. The ranker is the side where new evidence costs one
   7-minute training, so the effort stays there until the stop rules fire. Sub 19 stays the submission of record.
2. **The loss has two causes of similar size.** Class-1 lookups cost .02 to .03. Class-2 natural products cost about
   .04, because the truth is missing from the ranker's candidate list. "The hidden set weighs class-1 lookups far
   more" (follow-ups doc, memory `ranker-board-356`) is not supported: class 1 is worth .156 of board score in total.
3. **Validation board-like picked the slice where the ranker wins.** It keeps the 206 undocumented novel class-2
   rows and drops the 143 documented ones, where the ranker is 10.6 points below sub 21. Inside the 206, the 176
   rows outside COCONUT carry the win. Pseudo-hidden-400 holds no natural-product class 2 at all.
4. **No trained arm could have fixed it.** Every trained run to date (26, `lr-half-e4` included) shares the same
   lists (truth listed .786 on novel COCONUT class 2) and every one is below sub 21 there, by 6.4 to 16.2 points.
5. **Gate, next steps and stop rules** are in the last three sections.

## Why it loses on the board

**Class 1 cannot carry −.075.** The spectral list alone scored .156 (submission 5), which is about the whole class-1
contribution [board]. The visible test fell from .998 to .793 (−20.5%) and pseudo-hidden tims_ from .956 to .840
(−12.1%). Scaled to .156, that is −.032 or −.019 [inference]. At least .04 is left for classes 2 and 3.

**The rest is on validation, in rows the decision read drops** (`full-e4` against sub 21, novel class 2, 349 rows):

| Novel class-2 rows | n | Ranker ↑ | Sub 21 ↑ | Points | Better / worse | Truth in the ranker's list ↑ | Truth in sub 21's scored list ↑ |
|---|---|---|---|---|---|---|---|
| Undocumented, not COCONUT | 176 | .618 | .546 | +7.2 | 56 / 31 | .875 | .892 |
| Undocumented, COCONUT | 30 | .256 | .488 | −23.2 | 2 / 17 | .600 | .833 |
| Documented, not COCONUT | 56 | .680 | .856 | −17.6 | 1 / 17 | .821 | 1.000 |
| Documented, COCONUT | 87 | .590 | .651 | −6.1 | 18 / 26 | .851 | .977 |
| All COCONUT | 117 | .504 | .609 | −10.5 | 20 / 43 | .786 | .940 |
| All documented | 143 | .625 | .731 | −10.6 | 19 / 43 | .839 | .986 |
| Board-like's rows (undocumented) | 206 | .565 | .538 | +2.8 | 58 / 48 | .835 | .883 |
| All novel | 349 | .590 | .617 | −2.7 | 77 / 91 | .837 | .926 |

- **The loss is recall, not ranking.** On the COCONUT rows, 25 truths are not in the ranker's list and cost 8.4 of the
  10.5 points; the 92 listed rows cost 2.1 (20 better, 25 worse). On the documented rows the split is 10.1 and 0.5.
  On all 292 listed novel rows the ranker is 4.4 points ahead (77 better, 55 worse).
- **The missing piece is the prior-weighted pre-ranker, not the union.** Of the 57 unlisted novel truths, 36 are in
  sub 21's scored list (about 115 candidates a row: pre-ranker depth 100, spectral, de novo), and sub 21 scores 30 of
  them at .705. 13 are only in its same-formula union and score .055; 8 are in neither. The design's "the union gave
  +.001 on the board" holds, but the design also took the priors out of the pool cut (plain Bernoulli, depth 250).
- **Depth does not fix it.** Depth 400 lists .868 of novel truths (COCONUT .829, documented .881) and reads −7.1 on
  the COCONUT rows.
- **Stage 0 measured the gap and it was accepted.** Validation class 2 at depth 250 lists .898 of truths (.817 of
  novel ones), against the design's own bar of .967 for depth 100 plus union; tier A reads .958 (.940).
- **Sub 21's column is in sample** (`shipped` was fitted on these rows), so the ranking part leans toward sub 21 by
  an unknown amount. The listing part does not, and the deltas are negative in all five folds (COCONUT −4.5 to −20.2,
  documented −2.6 to −22.4).

**One-point fit** [inference; one board score, not a calibration]:

| Term | Board share | Ranker against the stack | Board |
|---|---|---|---|
| Class 1 | .156 of score (sub 5) | −20.5% (visible) or −12.1% (tims_) | −.032 or −.019 |
| Class 2 | .45 | −.082 at 80% COCONUT (COCONUT −.105, others +.012) | −.037 |
| Class 3 | .38 | −.021 at the same mix (−.025, −.005) | −.008 |
| Sum | | | −.064 to −.077; board −.075 |

At 50% COCONUT the sum is −.046 to −.059; with every novel row weighted equally, −.036 to −.049. The fit leans on
the board's class 2 being mostly natural products, the working figure since the class-2 board gap review.

**Pseudo-hidden-400 had the right sign for the wrong reason.** Its e180_ half is 235 class-2 molecules, 228 of them
undocumented and none in COCONUT, plus 7 of class 3. That is the ranker's winning slice (.166 against .143, 20 better,
8 worse). Its −.033 came from holding 39.5% class 1; at the board's shares it reads about zero [inference].

## Kernel collapse: labelled truths without spectra (2026-11-19)

The kernel check of `all-peak-matches-e4` on pseudo-hidden-400 read tims_ .635, against .840 for `full-e4`.
- **Where it fell:** the spike-in lookups. Truth first 35 of 99, against 69 for `full-e4` and 88 for the base; 37 lists lost and 3 won.
- **The cause is a training-list construction that never occurs at inference.**

**The defect, on held-out tier A (`v4-preranker-100`, world 0)** [local]:
- In 467 of the 797 no-copy class-1 lists (59%), the truth is labelled but has no bank spectrum left after the class-1 ban (`worlds.banned_rows`).
  - Its measured block is empty, so it falls back to GLACIER.
  - The ranker puts it first in .978 of those lists.
- When the truth still has a bank spectrum (330 lists), it is first in only about .67.
- Labelled decoys carry a measured block in .92 of cases.
- So training teaches: **a labelled candidate without a measured block is the truth.**
- At inference every labelled structure has its bank spectra, so the truth carries a block (.996) and reads as a decoy.
- The local "no copy .848" was inflated by these lists. The honest read is about .67.

**Kernel path reproduced locally** (CPU, the 37 lost plus 5 kept spike-ins, the ranker code bundle, `MEASURED_SPECTRA` 2) [local]:
- The truth comes first in 6 of 42, against 5 in the kernel (32 of 42 at the same rank).
- With only the truth's measured block removed from the store, the same model puts it first in **42 of 42**.
- The other suspects are ruled out by this:
  - the world is not an input;
  - the pre-ranker lists hold the truth;
  - the bank store holds the truth's references, as it should.
- Files: `pseudo-hidden` scratch reads in the session; the store patch was made on a copy.

**Fix: make "labelled" in a training list mean what it means at inference.**
- A structure counts as labelled in a list only if it keeps a bank spectrum there after the ban.
- In class-1 lists whose truth has no unbanned spectrum, the truth gets `bank` false and no labelled id, as an unlabelled candidate.
  - The list then trains the class-2 case, where the truth has no references, which is the case it actually is.
- Copies keep their own block (the query spectrum), as on the visible test.
- No gate, share or weight changes. It is a fix to `Candidates` (the `bank` flag) and to the measured-block lookup for class-1 truths.
- The same configuration also gave `full-e4` a cue: a labelled truth missing from the spectral list. That may be part of its visible-test loss (.793).
- **Read:** held-out no-copy lookups split by whether the truth keeps a spectrum (the honest .67 must rise), copies (.728), check 3, then the kernel check again.

## What the ranker is worth with both defects fixed

- Validation, the ranker's order on listed rows and sub 21's reciprocal rank on unlisted ones: novel class 2 .654
  against .617 (COCONUT .589 against .609, others .686 against .621). At 80% COCONUT that is level; at 50%, +.010 on
  the board [inference].
- Pseudo-hidden, fast base on tims_ and ranker on e180_: .475 against .462, the friendliest proxy.
- Class 3 stays 1.2 points below sub 21 on novel rows, about −.005. So: parity, −.01 to +.01. A gain has to come
  from evidence arms after parity (measured peaks, analogue tokens).

## Gate for every ranker run

One ranker board score cannot calibrate a predictor. These are breakage checks, each one failed by `full-e4`, the
known −.075 run. A run that passes all four is a board candidate, and the board decides.

| # | Check | Passes when | `full-e4` |
|---|---|---|---|
| 1 | Lists, on CPU before training: truth listed on validation novel class 2, with COCONUT and documented rows apart | not below sub 21's scored list (.926, .940, .986) | .837, .786, .839 |
| 2 | Lookups: visible test through the check kernel; `read_ranker_round4.py lookups` exact copy as the local pre-screen (it is top-1) | visible ≥ .99 (fast base .998) | .793; exact copy .610 |
| 3 | Paired against sub 21 on all 349 novel class-2 rows, with the four cells of the table | not negative on all rows nor on the COCONUT rows, by counts | −2.7 (77 / 91); COCONUT −10.5 (20 / 43) |
| 4 | Pseudo-hidden-400 by subset | tims_ not below the fast base (.956), e180_ not below .139 | .840, .161 |

- Board-like on the 206 undocumented rows must not rank ranker runs. `read_ranker_decision.py` should print check 3
  and the listed shares; that is a code change for Main.
- The natural-product replay (59) and the held-out 332 are class 2 by exclusion on timsTOF and were never run through
  the ranker kernel. One `full-e4` run there would say whether they see the loss. A signal, not a gate.

## What to run next, in order

1. **Board diagnostic, with the user's OK, in a spare slot today.** The fast base's order where its .90 gate fires,
   `full-e4`'s order elsewhere; a diagnostic, not a design. It splits the −.075 with no training.
   - Cost: Submission builds one notebook that runs both pipelines and exports `spectral_top`; predict is about
     514 s plus 776 s.
   - The fit above predicts about .39. At .43 or more the list diagnosis is wrong for the board and step 3 is
     dropped. In between, both causes are real and the score sizes the list fix: .431 minus the score.
2. **`reference-peaks-e4` now** (`queue/47a`, `47b`), ahead of everything else on the GPU. It is the only arm that
   targets the lookup defect; R4-1 separates copies at .939 against .694. Read: check 2's pre-screen, then class-2
   novel and COCONUT not lower.
3. **Lists with priors in the cut, then `full-e4`'s flags retrained on them.**
   - First a CPU read on validation (minutes): truth listed on the three row groups of check 1 for Bernoulli 250
     (now), the fast base's pre-ranker at 100 and at 250, Bernoulli 250 plus pre-ranker 100, and one cut with no
     fitted weights: Bernoulli 250 plus every labelled and COCONUT structure of the mass window (31 to 56 a molecule
     in the class-2 board gap review). Take the weight-free cut if it reaches sub 21's coverage, else the smallest
     list that does.
   - Then rebuild pool, candidates and predicted peaks on tier A and validation, and train once.
   - This reverses one design decision (a prior-free cut). The priors are already ranker inputs; only who enters the
     list changes. If the pre-ranker cut is the one that passes, a learned cut can replace its seven weights after
     the board confirms the gain.
   - Read: checks 1 and 3. This is the larger half of the loss, about .04.
4. **Both fixes in one run, through the check kernel (checks 2 and 4), then one board slot** with the user's OK.
5. **`analogues-e4`** (`queue/45`, caches done): the only queued arm that adds class-2 evidence. Read it on check 3's
   rows. It does not block steps 2 to 4 and is not kernel-ready.

**Drop from the queue**

| Job | Why |
|---|---|
| `44b` lr-double (running since 09:29; `44` lr-half ended meanwhile) | Tuning, not a change in what the model sees; no board-size lever. `lr-half-e4` reads −12.2 on the COCONUT rows. Nothing was stopped |
| `46` own-reference | R4-0 and R4-1 already answered it; reference-peaks runs whatever it reads |
| Any further arm on the `v4` lists | Every arm shares the list ceiling; no arm read above .453 on board-like (control .449) |

Closed, no follow-up: `whole-lists-e4` (board-like .430 against .449, class 1 .723, COCONUT rows −10.0; hard lists
of 64 stay) and `bit-noise-calibrated-e4` (rate .2: board-like .440, class 2 .571, class 3 .193, COCONUT rows −9.7).

## What stops the line

- **Lookups:** `reference-peaks-e4` leaves the visible test under .99 through the check kernel. Both scalar forms
  already failed, so no input-side class-1 arm would be left, and the ranker cannot replace the .90 gate.
- **Lists:** the run retrained on lists with sub 21's coverage is still negative on check 3. Then the network cannot
  rank truths with a weak fingerprint, which is what the board's class 2 holds.
- **Board:** the run with both fixes scores more than .02 below sub 19. No local read would be left to explain it.
- **Time:** the gate is not passed by 2026-11-22. Each fix is about a day of work [inference].
- **After parity:** no evidence arm is up on check 3's COCONUT rows. Parity alone is not a .02 lever.

## Sources

| What | Path |
|---|---|
| Sub 21 per-row reciprocal ranks (`shipped`), row groups | `outputs/experiments/step5/sub21-shipped/work/rows.parquet` |
| Sub 21 scored lists and union | `outputs/experiments/joint-retrieval/v4blend/work/scores.parquet`, `union-new.parquet` |
| Ranker scores, every arm | `outputs/experiments/one-model-ranker/runs/*/scores-validation*.parquet`, `decision*.json` |
| Validation molecule index | `outputs/experiments/one-model-ranker/validation/molecules.parquet` |
| Stage-0 coverage, tier A and validation by depth | `outputs/experiments/one-model-ranker/stage0-lists.json` |
| Pseudo-hidden orders of both sides | `outputs/kaggle/ranker-inference/result-check/result/submission-{base,ranker}.csv` |
| E180 classes and documentation | `data/prepared/e180-replay/molecules.parquet` |
| Board scores, class shares, sub 5 | `docs/validation/submissions.yaml`, [class-2 board gap](../../../research/review/2026-11-16-class2-board-gap.md#1-hidden-class-2-mrr-from-the-board) |

## Runs since the diagnosis

The fixes, their runs and reads, and the arms that followed are in
[ranker board runs](board-runs.md) and [lookup arms](lookup-arms.md): [step 3 list cuts](board-runs.md#step-3-results),
[run table](board-runs.md#step-3-and-4-runs-2026-11-19) and the latest arm.


## Upstream leakage on tier A (2026-11-19)

- All 16,305 tier-A molecules (train 14,277, held-out 2,028) are in the GLACIER fine-tune's `held_out.parquet`,
  matched by metric key. Tier A is `probe-isomer-negatives-20k`, which the fine-tune held out. The ICEBERG
  intensity fine-tune used the same held-out set. So both forward models' predictions on tier-A truths are already
  out of fold, and no out-of-fold forward-model training is needed.
- Per [design](../../../research/encoder/one-model-ranker-design.md), MIST and the joint fine-tune also held tier A out; only the encoder's
  pretraining weights saw it.
- So the ranker's simulation is needed only for the library (bank) side: tier A's spectra are in the bank. Building
  the bank without them and running the kernel's own path would give realistic class-2/3 lists with no model
  retraining.
