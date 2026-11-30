# ICEBERG submission setups for the generator fine-tune (review, 2026-11-20)

Three approved submissions use the new ICEBERG ([generator fine-tune](../../validation/runs/iceberg-generator-finetune.md)),
all on the ten test adducts. Setup 1 is fixed: submission 29's recipe ([ICEBERG
submissions](../../validation/submissions/iceberg-submissions.md)). This note gives the smallest change that runs
setup 1 on ten adducts, and proposes setups 2 and 3. CPU reads on saved files only (4 threads); nothing was run on
the GPU, pushed or edited. The new model is still training, so every number below is from the intensity-only model
or from saved lists. Tags: **[board]**, **[local]** read today, **[docs]**, **[sim]** simulation.

## Verdict

| Setup | Against submission 29 | Rank-1 moves expected on the stand-in [sim] | ICEBERG push per sd |
|---|---|---|---|
| Base, submission 19 | no ICEBERG, public .431 | 0 | 0 |
| Champion, submission 29 | [M+H]+ only, public .442 | 5 of 189 (measured) | .39 |
| 1. Fixed | ten adducts | about 6 of about 218 | .39 |
| **2. Equal volume** | ten adducts, `iceberg_share` .3 → .5 | about 2× setup 1 | .90 |
| **3. Full channel, margin as guard** | ten adducts, ICEBERG's five match statistics through GLACIER's weights, no rank-1 lock | about 2.3× setup 1 | .65 |

- **Reach at rank 1 is the only lever that can show on the board.** Submission 29 moved rank 1 on 5 of 189 stand-in
  lists and still gained .008 over the frozen version [board]. Its term is about .4 per sd, against a median gap of
  1.3 to 2.6 between a wrong leader and the truth [local]. So any setup at share .3 behind the .5 lock will read
  like setup 1.
- **Setups 2 and 3 both raise reach about twofold, by different means, and share no change.** Setup 2 makes
  ICEBERG's entropy as loud as GLACIER's and keeps the lock. Setup 3 keeps the share, gives ICEBERG GLACIER's five
  statistics, and lets the score margin replace the lock.
- **Not proposed, with today's reads:** a deeper window, the matched regime, rank fusion and prediction-side
  changes alone ([reasons](#not-proposed)).

## Setup 1 on ten adducts: the smallest change

**GLACIER stays on its four adducts; ICEBERG gets its own query list.** `sd_G` is one number per list: the spread
of GLACIER's entropy over the scored top 25, from whichever listed spectra the molecule has. Only molecules with no
[M+H]+, [M-H]-, formate or chloride spectrum lack it.

| By molecule [local, `train.parquet` metadata columns] | `enveda-np-examples` (250) | Stand-in (400) |
|---|---|---|
| Has an [M+H]+ spectrum (rule 6 today) | 84% | 349 |
| Has a GLACIER-listed spectrum (`sd_G` exists) | 97.2% | 389 |
| Has a spectrum in one of the other six adducts | 39% (19% of spectra) | |
| Adducts per molecule | 2.08 | 1.59 |

- By molecule, ten adducts raise coverage from 84% to 100%, not from 48%; the larger change is that ICEBERG reads
  2.08 adducts per molecule instead of one.
- **Why not switch GLACIER on for the six:** [M+Na]+ failed its bar (fine-tuned isomer RR .455 against the
  fingerprint's .669, 26 molecules), and the other five were never read, because an adduct was switched on only
  where its row beat the fingerprint [docs, [bet 1](../encoder/forward-model-bets.md#bet-1-readouts)]. It would also
  change GLACIER's statistics, and so the union order, for the 39% of molecules with such a spectrum, under union
  weights fitted on four-adduct statistics. The slot would no longer test ICEBERG alone.

Changes (the overlay of `outputs/kaggle/submission-glacier-iceberg-ft`):

1. **Port** (`iceberg/model.py`): `ADDUCTS` and `ADDUCT_MASSES` for the ten adducts in ms-pred's slots
   (`[M+CH2O2-H]-` is `[M+CHO2]-`, `[M-2H2O+H]+` is `[M+H-2H2O]+`). The bare-charge offset at line 644 is
   `-ELECTRON_MASS` for every row; negative adducts take `+ELECTRON_MASS`, as the coverage read does
   (`finetune_iceberg_gen.py:485-488`). Port check per adduct.
2. **`rerank.json`:** `iceberg_adducts`, the ten names.
3. **`predict.py`** (joins the overlay): a second `measured_queries(..., reranker.iceberg.adducts)`, passed to
   `ForwardReranker.reordered`. Today `IcebergChannel` only sees the four GLACIER adducts' spectra.
4. **`ForwardReranker.reordered`:** blank the ICEBERG list by `chosen`, as it blanks `queries`, so the matched
   regime stays out. Pass the ICEBERG list, not `queries`, to `self.iceberg.reordered`.
5. **`IcebergChannel.reordered`:** each spectrum at its own adduct, requests keyed by (structure, adduct, instrument),
   entropy averaged over all the molecule's spectra. Remove `ICEBERG_ADDUCT`; warm up on all ten adducts.
6. **The 3% without `sd_G`:** `if not measured` skips two groups, these molecules and every matched-regime one. Add
   a molecule to `fused_lists` there only when it is `chosen` and has ICEBERG spectra: scorer order,
   `weights["score"]` × score, `weights["entropy"]`. The channel then uses ICEBERG's own entropy spread in place of
   `sd_G`, which is raw ICEBERG entropy at .43 of GLACIER's shortlist entropy weight. About 12 hidden molecules, so
   under one rank-1 move either way. Print `sd_I` beside `sd_G` in the counts line.

**Runtime.** The stage took 216 s for 189 molecules, 1.14 s per molecule and adduct. Ten adducts: about 7 min on
the stand-in, 16 min if all 400 hidden molecules are open with 2.08 adducts. Setups 2 and 3 cost the same.
Submission 29 scored within 112 min of a 9 h limit.

## What the saved lists say

Submission 21's open-regime unions on validation (`outputs/experiments/step5/sub21-shipped/work`, shipped union
weights) [local]. The calibration is weak: an older submission's weights, non-timsTOF truths that carry library
priors. On the board leaders are wrong more often.

| Leader's softmax probability | Class 2 rows | Truth first ↑ | Truth at 2-3 | Truth at 4-25 | Novel undocumented rows | Truth first ↑ | Truth at 2-25 |
|---|---|---|---|---|---|---|---|
| below .5 (free today) | 142 | .27 | .25 | .35 | 77 | .20 | .58 |
| .5 to .8 (locked today) | 130 | .57 | .26 | .15 | 49 | .41 | .53 |
| .8 to .9 (locked) | 67 | .82 | .13 | .03 | 13 | .77 | .23 |
| above .9 (locked) | 216 | .99 | .01 | 0 | 41 | .98 | .02 |

- **The lock at .5 protects leaders that are right about half the time.** 66 of the 150 class-2 truths at ranks
  2-25 sit behind a locked leader.
- **Gaps:** wrong leader to truth, median 1.3 to 1.6 below .5 and 1.5 to 2.6 from .5 to .9; a leader above .9 is
  5.0 ahead of rank 2. A term under 1 per sd cannot reach those leaders, so the margin guards them without a lock.
- **Truth position, class 2 (555 rows):** first 381, ranks 2-25 150, ranks 26-100 10, deeper or absent 14.

Reach simulation on the same 1,120 lists [sim]: ICEBERG's z drawn at correlation .5 with GLACIER's, 20 draws. It
has no truth signal, so it sizes reach only. It over-reads setup 1 (5.9% of lists against the measured 2.6%), so
use the ratios.

| Form | Rank-1 moves, ratio to setup 1 | Share of moves on leaders above .9 |
|---|---|---|
| Setup 1: entropy, share .3, lock .5 | 1.0 | 0 |
| Entropy, share .3, no lock | 1.2 | 0 |
| **Setup 2: entropy, share .5, lock .5** | 1.9 | 0 |
| Entropy, share .5, no lock | 2.85 | .02 |
| Five statistics, share .3, lock .5 | 1.65 | 0 |
| **Setup 3: five statistics, share .3, no lock** | 2.3 | .01 |
| Reciprocal-rank fusion `1/(3+r) + .5/(3+r_ICE)`, lock .5 | 0.8 | 0 |
| Reciprocal-rank fusion, no lock | 2.4 | .27 |

## Setup 2: equal volume

- **Change:** setup 1 with `iceberg_share` .5. No code change. The term becomes GLACIER's entropy weight × `sd_G` ×
  z_ICEBERG, the same push as GLACIER's own entropy (about .90 per sd against .39).
- **Why:** on the board, the version free to move rank 1 won; the frozen one and the one needing GLACIER's
  endorsement tied [board]. The gaps above
  say the current term reaches few truths. Against GLACIER's whole five-statistic part (sd 1.52 [local]), setup 1
  is a .20 share and setup 2 a .37 share. The z blend of the two models on [M+H]+ isomer lists is positive from .2
  to .4 (+.020 and +.021; novel +.032 and +.011) [docs]. That mapping is loose, since the stack also holds the
  scorer and the memberships.
- **Board:** up against setup 1 if the added moves keep submission 29's hit rate; about twice as many moves.
- **What could make it lose:** this dose is untested. The nearest point is submission 14: released ICEBERG, raw
  term at about .57 per sd if its entropy spread matched GLACIER's .084, −.004 [board], but with weights whose
  blend was already negative at .2 [docs]. On the intensity-only model the blend is +.008 at .5 and −.004 on novel
  molecules; if the new model keeps that shape, setup 2 sits past the peak.
- **Read before submitting:** the z blend of the new ICEBERG with fine-tuned GLACIER at .3, .4 and .5 on [M+H]+ and
  [M-H]- isomer lists, novel molecules apart (stage 5 of the fine-tune already plans .3). If novel
  molecules read lower at .4 to .5 than at .2 to .3, as now, setup 2 is past the peak.

## Setup 3: full channel, margin as guard

- **Change:** setup 1, and
  - the channel computes `match_statistics` (all five) for ICEBERG, averaged over the molecule's spectra, and
    reduces them with the list's own GLACIER weights: `union_weights` on union lists, `weights` on the others;
  - callers pass those five weights and GLACIER's full statistics rows (`glacier[order]`, `close[local]`) in place
    of the entropy weight and column 0;
  - term = (w / (1 − w)) × sd of GLACIER's five-statistic part over the scored top 25 × z of ICEBERG's part, w = .3;
  - `iceberg_confident` 1.01: no leader is pinned;
  - the 3% without GLACIER use the sd of ICEBERG's own part.
- **Why:** it uses more of ICEBERG without a new weight. GLACIER's five statistics beat its entropy alone by .007
  board-like, and the comparator bet found that they carry the signal [docs]. The fitted weights already say what
  each statistic is worth in the score's logit. The term is then a full forward-model log-odds, so the margin is
  the natural guard: leaders above .9 stay (1% of simulated moves), and the .5 to .8 band, right .57 of the time
  (.41 on novel undocumented rows), opens.
- **Board:** up against setup 1; about 2.3 times its rank-1 moves, three in ten of them on leaders the lock holds today.
- **What could make it lose:** GLACIER's statistic weights may not transfer. ICEBERG predicts at most 100 fragments
  with a different intensity profile, so `predicted_matched` and `strong_absent` can mean something else. And
  leaders from .5 to .9 are right more often than not locally; an ICEBERG weaker than its entropy read would
  displace them.
- **Read before submitting:** isomer RR of the new ICEBERG's five-statistic part (GLACIER's union weights) against
  its entropy alone, same lists as stage 5. If the part ranks below entropy alone, the
  weights do not transfer and setup 3 has no basis.

## Checks for all three

- **Stand-in:** `top1_changed` per setup, printed also by leader-probability band. A setup near setup 1's count is
  not a separate submission. tims_ must stay at the champion's .956, the visible test at .998.
- **New adducts:** stage 5's isomer RR per adduct on the six new ones against the fingerprint. An adduct below the
  fingerprint, as [M+Na]+ has been for every forward model so far (.449 against .669), dilutes the average of the
  39% of molecules that carry it. This read is setup 1's as well.
- **GPU quota:** the five-side stand-in check took about 4.3 h of session; the quota resets Saturday 01:00 CET
  [inferred]. Each commit run is about 16 min.

## Not proposed

- **Deeper window (top 100 into the top 25):** 10 of 555 class-2 truths sit at ranks 26-100 (7 of 180 novel
  undocumented), [local]; a candidate promoted from there enters low in the 25, where a reciprocal rank is under .1.
- **Matched regime:** the one clean board read lost: submission 9 (GLACIER reranks the matched regime) .364
  against submission 10 (matched regime kept) .368. Submission 8's −.006 is confounded (both regimes, released
  weights) [docs]. On validation the scorer's margin does not separate the cases: wrong class-2 leaders are 2.1 to
  2.3 ahead of the truth, while the weakest tenth of true class-1 leaders are .85 to 1.2 ahead of rank 2 [local].
- **Reciprocal-rank fusion (the public timsTOF ICEBERG recipe):** behind the lock it moves rank 1 less than setup 1;
  without it, 27% of its moves hit leaders above .9, which are right .99 of the time [sim].
- **Share .5 without the lock:** the largest reach (2.85×), but it stacks both changes; it is the follow-up if
  setups 2 and 3 both gain.
- **Own collision energy, an untried idea:** rule 6 predicts at the nearer of 20 and 40 eV of the list mean. In
  `enveda-np-examples`, 26% of spectra are at 60 or 80 eV and 34% are stepped (20/50, 20/40/60, 20/40/60/80)
  [local]; the new model trains on energies rounded to 1 eV. It changes scores, not reach, so it cannot show at
  setup 1's dose; pair it with whichever of setups 2 and 3 wins.

## Scripts

Inline Polars and NumPy, 4 threads, not saved. All list reads use the validation rows of
`outputs/experiments/step5/sub21-shipped/work` with submission 21's shipped union weights (`report.json`); setup
3's .65 per sd uses those weights too.

- Truth position, leader-probability bands and gaps: `union-new.parquet`, `rows.parquet`.
- Matched-regime margins: `scores.parquet` (`new`, `spectral_top`).
- Two reach simulations: the top 25 of each union, NumPy seed 0, 20 draws. The entropy and rank forms ran at
  correlation .3, .5 and .7 (ratios within .2 of the .5 values), the five-statistic forms at .5 only.
- Adduct and energy counts: metadata columns of `data/raw/train.parquet` and the stand-in's `test.parquet`.
