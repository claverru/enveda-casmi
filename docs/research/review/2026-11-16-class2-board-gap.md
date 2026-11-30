# Class-2 board gap, 2026-11-16

Why class-2 work that wins locally barely moves the board, and where the board's class-2 truths are lost. CPU
probes on saved tables only (`outputs/experiments/class2-coconut`, `outputs/experiments/modular-pipeline/joint-novo`),
nothing trained on GPU, nothing submitted. Code: the class-2 COCONUT refit code copy plus the two scripts below. Tags:
**[board]** public leaderboard, **[local]** our tables, **[est.]** arithmetic or estimate. Context:
[channel audit](2026-11-15-channel-audit.md), [class-2 COCONUT refit](../../validation/runs/class2-ranking/class2-coconut-refit.md),
[gap to the top, 11-15](2026-11-15-gap-to-top.md), [submissions](../evaluation/timstof-eval-set/kaggle-readiness.md#submissions).

## Verdict

- **The .44 holds.** Our hidden class-2 MRR is about **.43** (range .35-.51), theirs .72-.74. The gap sits in
  class 2: about .135 of board score against them, against at most .016 in class 1, and class 3 is .03-.06 in our
  favour ([arithmetic](#1-hidden-class-2-mrr-from-the-board)).
- **No local set reproduces the board's class 2 as it stands.** Every local class-2 truth is a library
  molecule, a structure with public spectra, and it carries library priors. Validation COCONUT truths have a median
  of 100 PubChem substances, against 9 for an ordinary COCONUT pool row. ChEBI membership is 76% for documented
  COCONUT truths against 12% for COCONUT pool rows. Our pre-ranker, scorer and union logit all reward these priors.
  The `enveda-np-examples` molecules are the extreme case: all 60 fold-0 rows are documented standards, and 51 of
  them are MassSpecGym training molecules. The mined COCONUT tables share the same design: the truth is a
  labelled row with library priors, and the encoder trained on those molecules
  ([sets](#2-which-local-set-matches-the-boards-class-2)).
- **The best match is a counterfactual.** Take the validation class-2 rows and give each truth the priors and
  database memberships of a random pool row of its mass and COCONUT status, which is what a board truth is. That set
  reads **.571** at 80% COCONUT and **.509** on novel truths, against .727 as shipped. The drop is 15.6 points
  (sd 1.4) from priors alone, and it lands inside the board range.
- **The gap is ranking, not recall.** On the pool-row set the truth is in the final 25 for 92% of COCONUT rows but
  first for 43%. That splits the COCONUT loss into 8 points outside the top 25 and 35 points of ranking inside it
  ([stages](#3-where-the-truth-is-lost)).
- **We do not solve a harder candidate problem where it counts.** Our window holds about 2,400 candidates against
  31-56 for the public line's labelled ∪ COCONUT pool. But 93% of the candidates that beat a COCONUT truth are
  COCONUT, and 92-99% share its formula. Cutting our candidates to the public pool raises COCONUT-truth MRR by
  only +1.1 points (shipped) and +2.3 (pool rows) ([competitors](#what-outranks-coconut-truths-and-the-public-lines-candidate-set)).
  Their advantage is the order of same-formula natural-product isomers.
- **The final ordering loses the most.** Inside it, the version-5 union logit over the open-regime top 25 and
  same-formula members takes 77% of the prior-induced loss (737 of 990 rows). The matched-regime scorer takes 20%:
  205 rows, MRR .46 → .35.
- **Why the refit barely moved the board.** The board read +.003 over submission 12 and +.007 over submission 14
  [board]. On pool-row truths the refit gains more than on the shipped rows: +4.2 points (sd 1.1) on COCONUT
  truths and −4.5 on the others, which is +.011 board at 80% COCONUT and about zero at 50%. One public molecule is
  .004-.008, and submission 15 also changed the joint model, so the board neither confirms nor refutes +.011. The
  refit did what it could. What fails is our local level (.74), which is not the board's level (about .43).
- **Build with the most measured recovery: refit on pool-row class-2 truths.** Rebuild every class-2 fitting row
  with pool-row priors and memberships for the truth, then refit the pre-ranker, gated scorer and union logit. The
  union logit alone, refitted this way, gains +2.1 points (sd .8) at 80% COCONUT and +2.6 (sd .7) on held-out mined
  rows. Class-1 union rows hold (12 rows, .958 → 1.000) and class 3 is flat. That is **+.007 to +.012 board**
  [est.], and **+.01 to +.02** once the scorer and pre-ranker are refitted too (unmeasured). The bigger prize is
  same-formula isomer ranking: 35 points inside the top 25. The spectrum-grounded rankers of the channel audit
  (builds 2 and 3) go after it. None is measured here, and they should be judged on pool-row rows, not on the
  shipped ones.

## 1. Hidden class-2 MRR from the board

Inputs: submission 15 .389, best public notebook .489, spectral list alone .156 (submission 5), class shares
.17/.45/.38 [board]. The spectral list holds only labelled structures, so .156 is all class 1 (class-1 MRR about
.92). Our full pipeline keeps the spectral leader when its cosine is at least .90, and the visible test is 1.000. Our
local class 3 is .174 on novel validation rows. The joint list moved the board +.017 against a local +.06 at
weight .38, so board class 3 is roughly .7-1× local.

| Term | Low class 2 | Central | High class 2 |
|---|---|---|---|
| our class 1 (share × MRR) | .156 | .150 | .140 |
| our class 3 (.38 × MRR) | .065 (MRR .17) | .046 (.12) | .030 (.08) |
| **our class 2 = (.389 − class 1 − class 3) / .45** | **.37** | **.43** | **.49** |
| board noise ±.01 | ±.02 | ±.02 | ±.02 |
| class-2 share .40 / .50 | | .48 / .39 | |
| their class 2 = (.489 − .156 − 0 to .008) / .45 | | .72-.74 | |

- Range for ours: .35-.51. For theirs: .65-.83 if the class-2 share runs .40-.50.
- Split of the .100 gap at the central mix: class 2 +.135 for them, class 1 +.006, class 3 −.042 (our de novo list
  against their single FRIGID candidate). Class 1 cannot carry it: with them at 1.0 and us at .83 it is .03 at most.
  The gap is class 2.

## 2. Which local set matches the board's class 2

The board's class 2 is timsTOF, about 80% COCONUT, and its truths are pool rows (no public spectra, so not
labelled; our pool excludes labelled keys) with their own priors, and spectra no model saw. Class-2 MRR under the
submission-15 path (`new | old matched`, MassSpecGym-train rows excluded as in the refit):

| Set | Rows | timsTOF | Truth enters as | Truth priors | Unseen by encoder / GLACIER / MIST | Class-2 MRR ↑ |
|---|---|---|---|---|---|---|
| validation, COCONUT truths | 322 | few | labelled row | library | yes / yes / yes | .740 |
| validation, novel undocumented COCONUT | 30 | few | labelled row | library, undocumented | yes / yes / yes | .491 |
| validation, other truths | 668 | few | labelled row | library | yes / yes / yes | .675 |
| mined COCONUT, held out | 512 | 136 of the 4,157 mined | labelled row | library | no / yes / yes | .768 |
| E180 replay | 1,894 | all | pool row | synthetic, undocumented | yes / yes / yes | .19 (truth reached 28%) |
| `enveda-np-examples`, fold 0 | 60 (9 eligible) | all | labelled row | all documented | yes / yes / yes; folds 1-4 trained by all three | .89-1.00 |
| **validation, truth as a pool row** | 990 | few | pool-row priors and memberships | drawn from pool | yes / yes / yes | **.571 at 80% COCONUT, .509 novel** |
| mined held out, truth as a pool row | 512 | 136 of the 4,157 mined | the same | the same | no / yes / yes | .598 |

- The mined COCONUT tables are not the board's way. `mine_coconut_class2.py` drops the truth from the kNN prior,
  the spectral list and the analogue store, but keeps it as a labelled structure in the fingerprint list, with its
  library priors. `ft-512-b3` trained on these molecules.
- `enveda-np-examples` cannot serve. Only fold 0 is held out by the encoder, GLACIER and MIST, all its truths are
  documented standards, and 51 of the 60 rows are MassSpecGym training molecules. The 9 eligible rows go
  1.000 → .676 as pool rows.
- E180 is recall-limited: the fingerprint top 100 holds the truth for 26-28%, which is synthetic chemistry in dense
  PubChem windows. It is not a natural-product proxy, as expected.

**Truth priors against pool rows** (`probe_class2_pool_priors.py` inputs; pool rows 157-1,160 Da):

| Group | Rows | PubChem substances, median (quartiles) ↓ for board-likeness | log10 lowest CID, median | PubMed article share | ChEBI | PubChemLite |
|---|---|---|---|---|---|---|
| validation COCONUT truths, documented | 238 | 180 (62-364) | 5.1 | 100% | 76% | 73% |
| validation COCONUT truths, undocumented | 84 | 18.5 (10-31) | 7.2 | 0% | 35% | 22% |
| validation other truths, documented | 142 | 101 (48-163) | 6.5 | 100% | 39% | 69% |
| validation other truths, undocumented | 526 | 1 (0-4); 40% without CID | 7.2 | 0% | 3% | 9% |
| **COCONUT pool rows** | 408,070 | **9 (3-18)** | 7.7 | 22% | 12% | 6% |
| other pool rows | 84.4M | 2 (1-4) | 8.0 | 2% | 0.1% | 1% |

ChEBI and PubChemLite shares are for truths and pool members inside the same-formula unions (COCONUT pool members:
22,630). The pre-ranker gives +1.14 per unit of log(1 + substances) and +1.85 for the COCONUT flag. A documented
COCONUT truth therefore drops by a median of 3.2 pre-ranker units, about .26 of fingerprint cosine, when it becomes
a pool row.

**Counterfactual design.** Each truth gets the raw priors of one random pool row within ±5 Da (COCONUT truths,
COCONUT rows) or ±1 Da (other truths, every 25th non-COCONUT row), seed 0. It also gets the ChEBI, PubChemLite and
annotation values of a random union member of the same COCONUT status. The change then runs through:

1. the pre-ranker list, where the truth's score moves by the prior shift and it leaves the list if it falls below
   the 100th score;
2. the hybrid scorer, as the change of the all-row scorer added to the out-of-fold score, which can push the truth
   out of the head;
3. the same-formula cap of 2,000 by prior, which drops a truth that left the head with the wrong formula or a prior
   under the cap;
4. the union logit, the fused head or the scorer order, whichever the row uses.

Competitors and GLACIER and MIST statistics do not change. With no change the reconstruction gives .7273 against
the out-of-fold .7269.

## 3. Where the truth is lost

### Shipped validation rows (submission-15 path)

Eligible validation class-2 rows, shares of rows (MRR loss = recall + out of 25 + inside 25):

| Group | Rows | MRR ↑ | Top 1 ↑ | Final top 25 ↑ | Fingerprint top 100 ↑ | Fingerprint top 25 ↑ | De novo list | Only via union | Reached ↑ | Scorer top 25 ↑ | Recall loss ↓ | Out of 25 ↓ | Inside 25 ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| COCONUT, novel, undocumented | 30 | .491 | .433 | .800 | .833 | .600 | 0 | .100 | .933 | .767 | .067 | .133 | .309 |
| COCONUT, novel, documented | 107 | .714 | .607 | .944 | .981 | .963 | .215 | .009 | .991 | .953 | .009 | .047 | .230 |
| COCONUT, not novel, undocumented | 54 | .773 | .667 | .981 | 1.000 | .963 | .056 | 0 | 1.000 | .963 | 0 | .019 | .209 |
| COCONUT, not novel, documented | 131 | .805 | .695 | .992 | 1.000 | .969 | .122 | 0 | 1.000 | .977 | 0 | .008 | .187 |
| other, novel, undocumented | 220 | .518 | .405 | .800 | .786 | .623 | .286 | .095 | .882 | .714 | .118 | .082 | .282 |
| other, novel, documented | 113 | .873 | .823 | .956 | .973 | .912 | .177 | .018 | .991 | .956 | .009 | .035 | .083 |
| other, not novel, undocumented | 306 | .702 | .585 | .951 | .974 | .944 | .529 | .013 | .987 | .948 | .013 | .036 | .249 |
| other, not novel, documented | 29 | .800 | .690 | .966 | .966 | .966 | .414 | .034 | 1.000 | .966 | 0 | .034 | .166 |
| **undocumented, all** | 610 | .632 | .520 | .892 | .902 | .813 | .374 | .046 | .948 | .856 | .052 | .056 | .260 |
| **documented, all** | 380 | .799 | .708 | .966 | .984 | .950 | .187 | .011 | .995 | .963 | .005 | .029 | .167 |

- The spectral list never holds a class-2 truth, here by construction and on the board by definition. Analogues
  are features, not candidates.
- The truth is in the ±10 ppm window for every validation row. The leader's formula is the truth's for 97-98% of
  open-regime rows, so the formula stage costs little.
- By mass (undocumented): under 300 Da .627, 300-450 Da .587, over 450 Da .693. The middle bin has the most recall
  loss, 8.6%.
- Matched regime (best cosine to another labelled structure at least .90): 21.8% of undocumented rows at .453
  against .682 for open rows, and 44 of those 133 rows lose ranking inside the top 25.

### Truths as pool rows

| Validation class 2 | Rows | Fingerprint top 25 ↑ | Scorer top 25 ↑ | Scorer top 1 ↑ | Final top 1 ↑ | Final top 25 ↑ | MRR ↑ | Union refitted on pool rows ↑ |
|---|---|---|---|---|---|---|---|---|
| COCONUT, shipped | 322 | .932 | .947 | .596 | .637 | .957 | .741 | |
| COCONUT, pool row | 322 | .882 | .904 | .425 | .432 | .916 | .568 | .588 |
| other, shipped | 668 | .834 | .873 | .466 | .569 | .901 | .674 | |
| other, pool row | 668 | .695 | .774 | .350 | .461 | .877 | .586 | .597 |
| novel COCONUT, pool row | 137 | .810 | .839 | .394 | .409 | .854 | .511 | .519 |
| novel other, pool row | 333 | .477 | .616 | .201 | .378 | .808 | .501 | .517 |

- COCONUT pool rows lose 17.3 points of MRR. Of the remaining loss (1 − .568), 8.4 points sit outside the top 25
  and 34.8 inside: ranking is 81%. On novel truths the split is about 15 and 34.
- By stage of the final order (all 990 rows, 115.6 MRR units lost): open regime with a union 89.5 (77%,
  .769 → .648), matched regime 23.3 (20%, .460 → .347), other open rows 2.7.
- Arms: priors only, memberships kept: .633 at 80/20. Pool priors with memberships drawn from pool rows (the arm in
  this table): .571. Memberships zeroed: .558.

### What outranks COCONUT truths, and the public line's candidate set

`probe_class2_competitors.py`, COCONUT-truth rows (validation 322, held-out mined 512) under the submission-15
order. The probe counts the candidates scored above the truth. It also re-reads the truth's rank with the candidates
cut to the public line's main pool, labelled structures ∪ COCONUT. That is the most favourable cut for a COCONUT
truth: their PubChem slots can only push it down.

| Arm, set | Rows | MRR ↑ | MRR, public pool ↑ | Top 1 ↑ | Top 1, public pool ↑ | Labelled ∪ COCONUT in ±10 ppm, median | All pool rows in ±10 ppm, median |
|---|---|---|---|---|---|---|---|
| shipped, validation | 322 | .741 | .752 | .637 | .643 | 31.5 | 2,426 |
| shipped, mined held out | 512 | .768 | .773 | .648 | .654 | 46 | 3,972 |
| pool row, validation | 322 | .568 | .591 | .432 | .453 | 31.5 | 2,426 |
| pool row, mined held out | 512 | .598 | .613 | .479 | .494 | 46 | 3,972 |

For truths found but not first, here is what the top candidate is and what share of all candidates above the truth
falls in each kind:

| Arm, set | Rows | Top candidate COCONUT | Top candidate labelled | Top candidate same formula | Top candidate's list: spectral / fingerprint / de novo / member only | Candidates above, median | Above: COCONUT / labelled / same formula | No public-pool candidate above |
|---|---|---|---|---|---|---|---|---|
| shipped, validation | 114 | 93.9% | 59.6% | 92.1% (4.4% not, 3.5% unknown) | 57.0 / 39.5 / 3.5 / 0% | 2 | 85.6 / 52.7 / 92.9% | 1.8% |
| shipped, mined held out | 174 | 97.1% | 69.5% | 98.9% | 69.0 / 31.0 / 0 / 0% | 1 | 95.0 / 59.6 / 99.0% | 1.7% |
| pool row, validation | 175 | 92.6% | 49.1% | 95.4% | 46.3 / 49.1 / 4.6 / 0% | 4 | 83.5 / 31.5 / 95.1% | 4.0% |
| pool row, mined held out | 255 | 93.7% | 58.8% | 98.4% | 58.4 / 41.2 / 0 / .4% | 4 | 88.9 / 33.7 / 98.8% | 3.1% |

- **The candidate problem is not harder in the way that matters.** Our ±10 ppm window holds about 75× the
  labelled ∪ COCONUT window (median 2,426 against 31.5). But the candidates that beat a COCONUT truth are
  COCONUT same-formula isomers: 93% of top candidates are COCONUT and 92-99% share the truth's formula, and they
  are in the public line's 31-56 candidates too. Cutting to that pool gains +1.1 points (shipped) and +2.3 (pool
  rows) of MRR on COCONUT truths, and the truth gains first place in 2-4% of beaten rows. That is +.004 to +.008 board
  at 80% COCONUT, before the loss on the 20% non-COCONUT truths. It matches diagnostic 6 (COCONUT-first: −.014
  board).
- **Who beats the truth:** a labelled isomer with library spectra in the spectral list in 46-69% of beaten rows.
  This is a natural product whose own spectrum resembles the query (cosine under .90 in the open regime). The
  other 31-49% are COCONUT pool isomers from the fingerprint list. As pool rows, the truth falls to a median of 4
  candidates above it, two thirds of them pool rows.
- Their .72-.76 therefore does not come from a smaller candidate set: on these rows the same small set gives us
  .59. It has to come from ordering same-formula COCONUT isomers, the 35 points of inside-25 loss.
- Limits: competitors outside our fingerprint top 100 and the union are not scored here, so they count as below
  the truth. Membership COCONUT flags for union-only members come from the validation member cache; the one
  mined row it misses counts as non-COCONUT.

### Refit gains on shipped and pool-row truths

Submission 15 (`new | old matched`) against the shipped GLACIER v8 path (`old`), and the union refit on pool-row
rows against a control fit on the shipped union. Both use 5-fold by structure with class 2 at 80% COCONUT.
Differences in points, sd by structure bootstrap:

| Comparison | Validation 80/20 ↑ | Validation COCONUT ↑ | Validation other ↑ | Mined held out ↑ |
|---|---|---|---|---|
| submission 15 − v8, shipped truths | +.8 (sd .6) | +1.7 | −3.1 | +2.6 |
| submission 15 − v8, pool-row truths | +2.4 (sd .9) | +4.2 (sd 1.1) | −4.5 | +5.2 (sd .9) |
| union refitted on pool-row truths − control | +2.1 (sd .8) | +2.3 (sd 1.0) | +1.1 | +2.6 (sd .7) |

The refitted union moves weight off memberships and the prior: ChEBI 1.28 → −.19, PubChemLite .36 → −1.08, prior
.053 → −.047, MIST cosine −.67 → 1.28; annotations .42 → .98. On the same folds, class-1 union rows go .958 → 1.000
(12 rows) and class-3 union rows .329 → .328 (520 rows).

## 4. What this means for the board

- **The local class-2 level is the wrong target.** .74 on COCONUT truths becomes .57 as pool rows. The board-derived
  .43 is lower still, by .06-.14, which this probe does not explain. Novelty, the share of matched-regime rows on
  timsTOF and the documented share of the hidden truths are the open candidates.
- **Read class-2 changes on pool-row rows.** A change that only helps library-prior truths reads well on shipped
  rows and not on the board. Version 5 memberships did exactly that: +.011 board-like, +.001 board.
- **First build: pool-row class-2 rows in every class-2 fit.** Replace each class-2 truth's priors and memberships
  with a same-mass pool row's in the validation and mined tables. Refit the pre-ranker (its substance weight drops
  novel non-COCONUT truths out of the top 25: .72 → .48), the gated scorer (COCONUT scorer top 1 .60 → .43) and the
  union logit, then decide on the pool-row metric. Measured for the union alone: +.021 to +.026, which is +.007 to
  +.012 board at 70-100% transfer [est.]. Expected with all three: +.01 to +.02 [est.]. CPU only, under an hour of
  fitting.
- **Then isomer ranking.** Inside the top 25, 35 points of COCONUT class-2 MRR are lost to same-formula competitors.
  That is where the public line's .72 comes from. Judge builds 2 and 3 of the
  [channel audit](2026-11-15-channel-audit.md#build-order) on pool-row rows.

## Reproduce

From the repository root, CPU only, 4 threads, `nice -n 19`, with the refit code copy first on the path. The stage
table runs in about 1 min (peak 0.9 GB). The counterfactual takes 5 s per arm and 17 s with the union refit (peak
4.0 GB):

```bash
export PYTHONPATH=outputs/experiments/class2-coconut/code:. CUDA_VISIBLE_DEVICES= POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4
nice -n 19 uv run --locked python -m scripts.adhoc.probe_class2_board_gap --output outputs/experiments/class2-board-gap
nice -n 19 uv run --locked python -m scripts.adhoc.probe_class2_pool_priors --output outputs/experiments/class2-board-gap --arm old
nice -n 19 uv run --locked python -m scripts.adhoc.probe_class2_pool_priors --output outputs/experiments/class2-board-gap --arm new --refit
nice -n 19 uv run --locked python -m scripts.adhoc.probe_class2_competitors --output outputs/experiments/class2-board-gap
```

Outputs: `stages.parquet` and `report.json` (stage table), `priors-{new,old}.parquet` and `.json` (counterfactual,
per row, with the truth's ordering value per arm), `competitors.parquet` and `.json` (5 s, peak 2.9 GB), logs
`priors-{new,old}.log`.

## Pool coverage of COCONUT (checked 2026-11-16 13:05)

Is the leftover gap a recall ceiling, hidden class-2 truths that are not rows of our pool? COCONUT export
`data/external/coconut/coconut_csv-11-2026.zip`, 479,689 InChIKey first blocks, looked up in the graph pool
(`pretraining-v1.1-da70167cce11/keys.parquet`), the graphless rows (`retrieval-v1-62af54aa18f0`) and the labelled
structures (`scripts/tools/build_e180_replay.py::pool_rows`):

- By InChIKey first block, 86.2% are in the pool or labelled (81.2% pool, 5.0% labelled); coverage is about 89% from
  100 to 900 Da and falls to 44% at 1,200 Da and about 2% above 1,300 Da (the graph cap of 80 heavy atoms).
- 84.5% of the uncovered blocks are key-form differences: our `metric_key` of COCONUT's own SMILES differs from its
  InChIKey block (charge and tautomer standardisation). With our key, 83% of a 3,000-row sample of the uncovered
  rows below 900 Da are found.
- Truly missing below 900 Da: about 17% of 51,671, about 2% of COCONUT's 431,295 blocks there. As a recall ceiling
  that is about 1-2 points of class-2 MRR, about .005 board: not the leftover gap.

## Board test of the pool-row counterfactual (2026-11-16 14:40): refuted

Submission 17 (submission 16 plus the LightGBM open-regime scorer and union fitted on pool-row truths) scored .398
against 16's .409 [board]. Locally the same change read +8.8 points of class-2 MRR in the pool world and −1.2 in the
plain world (80/20; mined held out +10.1 / −1.9). The board followed the plain world: hidden class-2 truths carry
the library priors our validation truths carry, so a ranker that discounts them loses. Decide class-2 changes on the
plain world and the [board-like metric](../evaluation/board-like-metric.md), not on pool rows; the leftover gap to
the public line is not a documentation-prior effect.
