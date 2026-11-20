# Direction memo, 2026-11-16

A read-only review written after submission 17 (.398) and the timsTOF slice. The only computation was group-bys on
the final-order rows tagged with each truth's timsTOF share, and on `data/prepared/spectra-v3-9f0d26c510ae/spectra.parquet`.
Paths below are relative to `docs/`.

## 1. The last two days against the ranked gaps

| Gap | Status | Evidence |
|---|---|---|
| Gap 1, head scorer (GBDT with public-style features, fitted on pool rows) | **Refuted on the board**: submission 17 read .398 against .409 | `validation/runs/class2-ranking/gbdt-class2-ranker.md`; `research/review/2026-11-16-class2-board-gap.md`, last section |
| Gap 1, union-member GBDT | Local only, about +.005 board at best; the fit on plain rows was still running | `validation/runs/class2-ranking/gbdt-class2-ranker.md` |
| Gap 2, leader lock on library similarity ≥ .9 | Closed locally: .564 → .562 | same |
| Rank-1 judge, listwise ranker, analogue variants, leader refit, learning curve | All level or driven by priors; local only | `validation/runs/class2-ranking/rank1-challenge.md`, `listwise-ranker.md`, `analogue-variants.md` |
| "What does not fit", item 2 (timsTOF) | **Untouched** until the 30-row slice of 2026-11-16 | `research/review/2026-11-16-public-gap-ranking.md` |
| External overlay, test-set network | Untouched; each ≤ .01 on the board | same |

The submission table (`research/evaluation/timstof-eval-set.md#submissions`) shows a pattern on the board:

- **Model changes transferred.** Fine-tuned GLACIER gained +.035. The merged-64 joint model gained +.020, against a local estimate of +.003 to +.008.
- **Ranker and prior refits did not.** Submissions 2, 11 and 13, submission 15's refit and submission 17 read between −.011 and +.003.

## 2. Does the timsTOF slice change the diagnosis?

Partly. The gap is not a general timsTOF failure, but it is not shown to be an ordering problem either.

**Against a general instrument shift** (s15 arm):

| Validation class-2 rows | MRR | rows |
|---|---|---|
| All-timsTOF spectra | .78 | 197 |
| Other instruments | .68 | — |
| Held-out `enveda-np-examples` (timsTOF natural products, documented) | .92 | 60 |
| Novel, documented, non-COCONUT timsTOF | .89 | 51 |

**For a shift that shows up only where priors cannot decide:**

- Novel undocumented timsTOF rows read .36 on 29 eligible rows. The matching non-COCONUT rows from other instruments read .54 on 191. All 29 are GNPS and non-COCONUT.
- The loss there is recall. The truth falls outside the top 25 in 43% of the 30 timsTOF rows, against 16% of the 329 others.
- E180 shows the same shape. It reads .19, and the truth is in any list for 513 of 1,954 molecules (`validation/runs/class2-ranking/class2-coconut-refit.md`).
- mathleteutd quotes .27 for the public line on Enveda-180 molecules absent from train. That figure is second-hand and comes from a different build than our replay.

**Reading.**

- **The timsTOF slice is weak evidence.** Thirty rows put the difference at about two standard errors, and matching the board's .43 may be a coincidence.
- **The stronger fact is structural.** Our local class 2 (.73 at 80/20) equals the public line's class 2 on the board (about .72), yet ours loses 30 points in transfer.
- **Priors are ruled out as the cause.** Submission 17 refuted the pool-row counterfactual.
- **What remains is the quality of spectrum evidence on unseen timsTOF natural-product spectra.** That chain runs from the encoder bits that feed the top-100 cut to GLACIER and MIST.
- **No local set measures it.** Every timsTOF natural-product row we have is documented or in-sample.

**Cheapest decisive check: the visible test replayed as class 2.** Its 238 known molecules are real competition spectra that no model trained on.

1. Build them as the mined tables are built: remove the truth from the bank, the spectral list and the analogue store.
2. Compare with mined held-out rows (.75 to .77), which carry the same bias from seen structures but come from other instruments.
3. Read off the stage where each truth is lost: the top-100 cut, the head, or the final 25.

How to read the result:

- **Near .5, with losses at the top-100 cut:** confirms the shift and locates it in recall.
- **Near .75:** rules the shift out.

No record of this check exists in the docs. It costs about an hour, mostly CPU, plus a few GPU minutes for GLACIER and MIST.

A free companion on tables already on disk:

- Split the 30 timsTOF rows and E180 by the stage where the truth is lost.
- Split E180 by adduct, since `[M-H2O+H]+` dominates it.

## 3. How the public line copes with timsTOF

It has no instrument-specific model. What is visible:

- **A timsTOF mass-error prior on ranks 2-25:** the "v8" cell in the alexchilton and mathleteutd notebooks under `outputs/analysis/public-notebooks-2026-11-16/`.
- **A timsTOF flag as an input to heliosli's RT model.**
- **heliosli switches M5 off for natural-product lists.** Its reason: "on the timsTOF NP panel ICE-T errs 5-10x more". They saw forward models degrade there and chose not to trust them.

Their robustness comes from the design (`research/public-notebooks.md`):

- **A small candidate pool.** Labelled ∪ COCONUT gives 31-56 candidates per window, so recall never depends on a learned fingerprint. Ours has to survive an encoder-driven top-100 cut from about 2,400 candidates.
- **Rule-based evidence on raw peaks:** entropy and shifted entropy, analogue propagation, and the MetFrag-lite share.
- **Training-set structures frozen in the isomer reranks.** RR8 FREEZE at α 1.0 → .5 took the board from .466 to .487.

## 4. Levers, ranked

1. **Recall-safe COCONUT tier under shift.** When the encoder is unsure, admit every labelled ∪ COCONUT candidate in the mass window to the scored head, bypassing the top-100 cut.
   - *Evidence for:* the 43% and 74% miss rates above, and the public pool design.
   - *Evidence against:* on non-timsTOF validation the pool cut is worth only +1.1 to +2.3 points (`research/review/2026-11-16-class2-board-gap.md`).
   - *Check:* the stage split from the visible-as-class-2 replay. Build this only if the losses sit at the cut.
   - *Cost:* 1 day.
   - *Risk:* diagnostic 6 (COCONUT-first ordering) lost .014 on the board, so admit these candidates without ranking them in a separate tier.
2. **Make the encoder and MIST robust to timsTOF natural-product spectra.** Use train-time instrument augmentation, or fine-tune on the visible-test spectra of known structures (check the rules first: `metadata/competition.md`).
   - *Evidence:* model changes are the only ones that moved the board. Training data has three timsTOF sources:

     | Source | Spectra |
     |---|---|
     | E180, synthetic | 1.15M |
     | GNPS | 26.5k |
     | natural products | 1,184 |

   - *Check:* bit recall, and the truth's cosine on visible-test spectra against library spectra of the same structures. This only reads a saved embedding pass.
   - *Cost:* 1-2 GPU days.
   - *Risk:* medium.
3. **More model quality on the merged line.** The rejection audit's class A items on merged-64 are the formula judge and the simulated-fragment encoder (`research/review/2026-11-16-rejection-audit.md`).
   - *Evidence:* merged-64 gained +.020 on the board.
   - *Size:* each item is +.005 to +.01, so stack them before spending a submission.
4. **Split the board estimate** with a diagnostic submission without de novo (`backlog/untried-ideas.md`). Class 2 at .43 has a range of .35 to .51. This submission pins class 3, and through it the size of every lever above.

**Stop:**

- GBDT, union, judge and analogue refits fitted on validation rows. Five board reads came in at about zero or below.
- Decisions made on pool rows.
- Using E180 as a ranking guard.

## 5. The single submission of 2026-11-16

Nothing built has evidence that transfers to a board of timsTOF and COCONUT truths.

**v13 gains on the board's minority.** Its board-like +6.7 points come from non-COCONUT novel undocumented rows (.54 → .61 on 191).

**On the majority it does not gain:**

- COCONUT novel undocumented rows read .476 → .468 on 30 rows.
- The timsTOF slice reads .36 → .33, while the plain GBDT reads .41.

**Expected size:**

- At the board's 80/20 COCONUT mix, v13 is worth +1.7 points of class 2. That is about +.008 on the board at full transfer.
- Changes of this kind have transferred at about zero.
- The MIST cosines are the suspect part: in the earlier pool-world fit they cost COCONUT truths 1.7 to 2.5 points (`validation/runs/class2-ranking/gbdt-class2-ranker.md`).

**Recommendation:** spend the submission on the no-de-novo diagnostic. If a score attempt is preferred, v13 is low-risk: it is a plain fit, and class 1 and visible hold. It is not a .02 lever. Expect the union-member GBDT fitted on plain rows, from the same family, to read about zero.

## Later result: MIST checkpoint as the cosine source

Plain-fit GBDT per MIST checkpoint, from `outputs/experiments/mist-sources/scorer`. c2nu is class-2 novel undocumented, BL the board-like metric.

| Arm | c2nu ↑ | BL ↑ | mined held out ↑ |
|---|---|---|---|
| s15 | .419 | .396 | .744 |
| merged-64 (v13's source) | **.553** | **.460** | **.777** |
| merged-32, step 17k | .544 | .455 | .765 |
| isomer-contrastive | .530 | .449 | .761 |
| merged-20, 66k | .529 | .448 | .769 |

Merged-64 leads on every column, so v13's source stands.

## Result: visible test replayed as class 2

`scripts/adhoc/probe_visible_class2.py` on `outputs/experiments/class2-coconut/visible-excluded`, built by
`chain-visible-excluded.sh` (`mine_coconut_class2` with exclusion: own structure out of the kNN prior, spectral list
and analogue store; CPU, 8 min). The table shows head scorer MRR@25 before GLACIER, MIST and the union, where `old` is
the GLACIER v8 scorer and `new` the 80%-COCONUT refit.

| Set | rows | truth listed ↑ | matched regime | MRR old ↑ | MRR new ↑ | MRR new, listed ↑ |
|---|---|---|---|---|---|---|
| Visible test, own structure excluded (timsTOF) | 238 | .929 | .160 | .736 | .716 | .771 |
| Mined held out (other instruments) | 512 | .988 | .312 | .727 | .758 | .767 |
| Mined held out, novel undocumented | 27 | .963 | .148 | .532 | .616 | .640 |

What the result shows:

- **There is no large timsTOF shift at the head.** Real competition timsTOF spectra, simulated as class 2, read
  .72–.74, level with mined held-out rows from other instruments. By the memo's own test (near .75 rules the shift
  out), the shift is ruled out for these molecules.
- **Recall is the only timsTOF-specific loss.** The truth drops out of the candidates for 7.1% of rows, against 1.2%
  on mined held-out rows. Recovering all 17 molecules at the listed MRR would add about .05 on this set.
- **The 80%-COCONUT refit costs .02 here** (.736 → .716) while gaining .03 on mined held-out rows.
- **These are documented library molecules**, so priors help them. The board's loss sits on novel undocumented
  truths: mined novel undocumented rows read .53–.62 on 27 rows. That ordering problem is the remaining gap, not
  the instrument.
