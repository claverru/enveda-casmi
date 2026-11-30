# List-free formula head: improvements (2026-11-24)

Research on the list-free chain head (`modeling/formula_chain.py`, `CHAINS["listfree"]`), on run 5's pick
`encoder-screen-roles-formula-chain-listfree/averages/e5-11-bank.ckpt`. No training and no model forward was run:
every number is CPU arithmetic on the validation items' masses (`candidate_keys` at 10 ppm) joined to the stored
per-item validation reads ([reads](#reads-behind-the-numbers)). An item is one (structure, library) validation group,
3,550 items over 2,145 structures.

## Verdict

- **The beam is not what limits the head.** Going from width 8 to width 64 on the same checkpoint brought 112 truths
  back into the list and 1 of them became top-1. Exact scoring is worth doing as a removal (beam, `matched`, the
  carbon step), at the same cost as the beam, for +.000 to +.001 top-1 [est.]. It does not explain the gap above
  700 Da to the enumerated chain: only 4 of those 57 items are outside the beam.
- **The mass term is the mis-specified part.** Gaussian σ = 2 ppm is twice the measured error of the test instrument
  (`enveda-180`, per item: sd 1.07 ppm, median +.35 ppm). Replacing it by the measured error law is an
  inference-only read; on the stored Gaussian-head outputs the fitted law removes 6 of 41 errors (9 when centred, as
  those libraries are), and 9 of the 10 fixed units have the truth within 2 ppm: the gain is the sharper core, which
  is what the hidden set has. The thin Gaussian tail costs about 35 errors on this validation set, but in RIKEN and
  GNPS items, not Enveda ones.
- **Putting the term into training needs a screen** and is ranked third: the decode-time product is already the
  correct Bayes rule once the density is right, so the gain is only in where the gradient goes.
- **Not supported:** the formula weight (.01 is not mis-scaled; the head is limited by generalisation, train NLL .15
  against validation .68), a different element order, "explained peaks" in the query (no evidence without a
  candidate scorer, which is rejected).
- **Found on the way:** the GNPS timsTOF rows sit a constant +.69 mDa above the exact mass, consistent with a
  missing electron-mass correction (.549 mDa) plus the +.11 mDa residual `enveda-180` keeps after its own
  ([details](#found-on-the-way-gnps-timstof-mass-offset)).

Ordered by expected value:

| # | Idea | Kind | Expected head top-1 ↑ [est.] | Cost |
|---|---|---|---|---|
| 1 | Measured mass-error law in place of σ = 2 (and of the jitter law) | inference-only read, then default | +.5 to +1.5 points on Enveda timsTOF items (core only) | one density, three constants removed |
| 2 | Exact scoring without the carbon step | removal | +.000 to +.001 (top-5 +.001 to +.002) | same time as the beam |
| 3 | Mass term inside training (branch bias) | one screen | 0 to +1 point | one cumulative sum per batch |
| 4 | kNN votes off for the de novo path | inference-only read | −.001 (3 items of 3,550) | removes the vote term from lists |

## Callers

| Use | Where |
|---|---|
| `decode` | `training/lightning.py` validation (`head == "listfree"`); `modular/formulas.FormulaState.ranked`, reached from `modular/joint.py` (`formula_state`), `crossencoder/queries.py` (`state.lists`), `scripts/pipeline/joint_novo.py` (`outputs.formula.lists`) and `scripts/adhoc/build_joint_annotations.py` (`ranked`) |
| `candidate_log_probs` | `FormulaState.scores`, called by `modular/joint.py` on the annotated candidates (truth plus three) |
| `jittered_masks` + `loss` | `training/lightning.py` `losses`; `FormulaState.loss` (joint) |
| Not ported (still `predict_formula`) | `inference/pipeline.py`, `inference/generation.py`, `inference/boosted.py`, the kernel; `scripts/pipeline/export_joint.py` has no formula code |

## 1. Measured mass-error law in place of σ = 2 ppm

**Mechanism.** The head is trained without the mass error (only the window), so `chain log-probability + log p(mass
error)` at decode is the Bayes posterior, provided the second term is the real error density. Today it is
N(0, 2 ppm) in three places (`candidate_keys`, `FormulaState.scores`, `chain_ranked`), and the training jitter is a
second copy of the same assumption (`JITTER_PPM`, `JITTER_CLIP_PPM`).

**The term is a per-formula prior, nothing else.** In all 3,550 validation windows (5.70M feasible formulas) no two
formulas share the hetero counts: the carbon step is forced at every one of them and no key is duplicated.
So "same hetero counts, different mass error" never happens, and `MATCHES = 8` in `matched` always sees one slot.

**Measured errors** (electron-corrected neutral mass against the exact mass, training rows of the role table):

| Source | n | Median signed | sd | \|error\| median / p90 / p99 | > 4 ppm | > 6 ppm |
|---|---|---|---|---|---|---|
| **N(0, 2) assumed today** | | 0 | 2.00 | 1.35 / 3.29 / 5.15 | 4.6% | .27% |
| `enveda-180`, per item (median of its spectra, as decoded) | 146,404 | +.35 | 1.07 | .68 / 1.72 / 3.23 | .54% | .10% |
| `enveda-180`, per spectrum | 917,420 | +.32 | 1.38 | .84 / 2.09 / 4.69 | 1.7% | .27% |
| `enveda-np-examples`, per spectrum | 892 | +.39 | 1.51 | .75 / 2.16 / 5.56 | 2.9% | .8% |
| GNPS timsTOF, per spectrum | 16,652 | +1.73 | 3.08 | 1.89 / 4.28 / 14.6 | 11.9% | 5.7% |
| GNPS other / MoNA / MassBank | 262,845 | .00 | 1.7-2.1 | .10-.84 / 1.1-2.5 / 8.3-8.6 | 3.0-3.7% | 1.6-1.8% |
| RIKEN | 156,532 | .00 | 6.14 | 1.34 / 11.5 / 18.7 | 34% | 25% |
| Pluskal, MS-DIAL, drug_plus (computed m/z) | 403,689 | .00 | .09-.25 | .06-.08 / .15-.20 / .25-.38 | 0 | 0 |

- Maximum-likelihood Student-t on the `enveda-180` item errors (measured − exact): ν 5.3, location +.33, scale
  .84. N(0, 2) loses .33 nats per item against it (−1.76 against −1.44). `candidate_keys` returns candidate −
  measured, so there the location is −.33.
- The item law is for a median of 6 spectra an item; the hidden set has a median of 3, so its law lies between the
  item row (sd 1.07) and the spectrum row (sd 1.38). Fit it on medians of 3 drawn spectra.
- The +.33 ppm offset is the same in `enveda-np-examples` (+.39), so it is the instrument, not the split.
- The report's "median .8, p90 2.8 ppm" was per spectrum, mixed libraries, before the adduct fix. σ = 2 is not
  justified by any timsTOF row: it is too wide in the core and, being Gaussian, too thin in the tail.
- **Learning σ is circular.** In training the truth's error is the jitter draw, so a learned σ recovers the jitter
  law. The choice is one measured law that replaces both `MASS_ERROR_PPM` and the jitter constants.

**Effect of the term on the pick** (head-only, 338 errors of 3,550 items):

| Truth's \|error\| (ppm) | Items | Head top-1 ↑ | Head top-5 ↑ |
|---|---|---|---|
| ≤ .2 | 2,282 | .923 | .976 |
| .2-1 | 624 | .894 | .952 |
| 1-2 | 363 | .931 | .975 |
| 2-3 | 136 | .868 | .971 |
| 3-4 | 58 | .810 | .966 |
| 4-6 | 47 | .723 | .894 |
| > 6 | 40 | .275 | .650 |

- Above 4 ppm: 87 items, 42 errors; at the ≤ 2 ppm rate they would hold about 7. About 35 of the 338 errors are the
  Gaussian tail (−4.5 nats at 6 ppm, −12.5 at 10). By library: RIKEN 37 items (20 errors), GNPS timsTOF 15 (7),
  other GNPS 12 (5), MoNA 8 (4), MassBank 6 (2), Spectraverse 6 (4), `enveda-np-examples` 3 (0). None of it is
  Enveda data, where .54% of items are above 4 ppm: the tail is a validation-read effect, not a board one.
- Among the 338 errors the truth has the best mass error in 36 and pays more than 1 nat of its own term in 56 (more
  than 2 nats in 42).
- Truth's mass error is the best in its window for 69% / 47% / 20% / 6% / 0% of items by mass bin; above 700 Da a
  median of 162 formulas (12%) lie closer to the measured mass than the truth.

**Proxy re-rank** (stored Gaussian-head outputs, `mist-cf/validation-300`, 485 units, no votes, masses from before
the fix; density parameters taken from `enveda-180`, not fitted here):

| Mass term | Top-1 ↑ | Top-4 ↑ | Errors ↓ |
|---|---|---|---|
| none | .882 | .942 | 57 |
| **N(0, 2), today** | **.915** | **.967** | **41** |
| N(0, 1.4) / N(0, 1) | .915 / .909 | .967 / .959 | 41 / 44 |
| Student-t ν 5.3, scale .84, location +.33 | .928 | .969 | 35 |
| Student-t ν 5.3, scale .84, centred | .934 | .969 | 32 (10 fixed, 1 broken) |

Fixed / broken against N(0, 2), by the truth's |error| (399 units ≤ 2 ppm, 60 at 2-4, 26 above 4):

| Mass term | ≤ 2 ppm | 2-4 ppm | > 4 ppm |
|---|---|---|---|
| N(0, 1.4) | 3 / 0 | 0 / 0 | 0 / 3 |
| N(0, 1.07) | 8 / 0 | 0 / 1 | 0 / 6 |
| Student-t, location +.33 | 9 / 1 | 0 / 2 | 1 / 1 |
| Student-t, centred | 9 / 0 | 0 / 0 | 1 / 1 |

- The term saves 21 truths and loses 5 at σ = 2.
- The gain is in the core: 8 to 9 truths within 2 ppm are fixed by any law of the measured width (1.9 points of
  485). A Gaussian of that width gives them back above 4 ppm; the heavy tail keeps them.
- These units are GNPS, RIKEN, MoNA and MassBank, whose errors are centred, hence the centred row. Their masses
  predate the adduct fix, so the core gain may be overstated.

**Read (inference only).** `validate_encoder.py` on the pick with the term swapped, paired by item against the
stored read of the same checkpoint.
- Arm: log-density of the fitted Student-t (ν 5.3, location +.33, scale .84) in place of −½(ppm/2)².
- Control: the stored `averages/e5-11-bank-read`.
- The validation reads cannot decide this for the board: they hold 20 Enveda items (`enveda-np-examples`, all
  right already) and no `enveda-180`; the other libraries have other error laws (table above).
- Deciding read: head-only top-1 and top-4 NLL on `enveda-180` structures of the role table's hold-out (outside
  training and outside the bank, `bank_rows`), about 2,000 structures at 3 spectra each, paired by structure.
- Sanity read on the stored validation set: items of measured-mass libraries (all but Pluskal, MS-DIAL and
  drug_plus, whose masses are computed and reward any sharper term for free); the location will cost there.
- Expected on the hidden set [est.]: +.5 to +1.5 points head top-1, from the core only (the proxy's 1.9 points,
  discounted for the old masses and the weaker Gaussian head). The tail adds nothing there.
- If it holds: the jitter draws from the same law, truncated at the window. `MASS_ERROR_PPM`, `JITTER_PPM` and
  `JITTER_CLIP_PPM` become one measured law.

## 2. Exact scoring without the carbon step

**Mechanism.** Every feasible formula is already enumerated as a sorted key. A step is a decision only at a prefix
with at least two feasible children; elsewhere its log-probability is 0. Score each such prefix once, gather the
eight step log-probabilities per formula, add the mass term, keep the top 64. No pruning, no `matched`.

**The carbon step is never a decision.** Same hetero counts and one more carbon is 93.9 mDa (12 H), outside a 10 ppm
window below 4,700 Da; measured: 0 of 3,550 items. The list-free spec can be the hetero-only spec (8 steps, 41
logits instead of 111), with C and H both read from `rest`. The current checkpoint reads identically with the first
41 logits, 8 step embeddings and 328 count embeddings.

**Cost from the validation windows** (measured masses, 10 ppm):

| Neutral mass | Items | Feasible formulas, median / max | Decision prefixes, median / max | Beam rows (64 × 9) |
|---|---|---|---|---|
| ≤ 300 | 1,043 | 18 / 247 | 11 / 120 | 576 |
| 300-400 | 1,637 | 114 / 1,362 | 56 / 538 | 576 |
| 400-500 | 575 | 514 / 4,244 | 203 / 1,562 | 576 |
| 500-700 | 238 | 1,801 / 20,103 | 688 / 7,798 | 576 |
| > 700 | 57 | 11,443 / 2,955,562 | 4,386 / 330,477 | 576 |
| **All** | 3,550 | mean 1,605 | **mean 393** (1.40M in total) | **576** (2.04M in total) |

- Unique prefixes per step, mean: 1, 1.4, 2.3, 6.3, 16, 39, 162, 650 (I to O); with a decision: .4, .7, 1.7, 4.3,
  11, 30, 116, 229. Above 700 Da, median: 1, 4, 10, 41, 135, 355, 1,559, 7,831.
- The largest windows are larger than reported: 2.96M formulas at 1,874 Da (one RIKEN item), 148k at 1,025 Da, 125k
  at 952 Da. The hidden set tops at 1,159 Da.
- Time. The two beam timings (.12 ms at width 8, .33 ms at width 64, a molecule, enumeration included) give at most
  .42 µs a query row and .09 ms fixed on the 3090. Exact scoring: about .26 ms a molecule on average, 25 ms for the
  60k-row item, .14 s for the 330k-row one [est.]. T4 at about 5× [est.]: 1.3 ms on average, under 1 s for the
  worst; the hidden set (about 400 molecules) decodes in about a second.

**Memory guard.** Attention memory is query rows × peak tokens × heads, and an item has up to 101 tokens a
spectrum (1,616 at 16 spectra).
- Sort the batch's items by decision-prefix count and pack calls under a cell budget (items × longest row count ×
  token width ≤ 2²⁷, about 2 GB if the weights are materialised in bf16 at 8 heads).
- An item above the budget runs alone in slices of budget / token width rows (83k rows at 1,616 tokens; the
  330k-row item takes 4 slices).
- Leaf side: 8 gathers and one float per formula, 150 MB for the 2.96M window; the keys are already built today.

**Expected top-1 by mass** (items; the pick's stored read):

| Neutral mass | Items | Head top-1 ↑, beam 64 | Outside the beam | Exact, expected [est.] | Bound (every miss first) | Enumerated chain (run 2) |
|---|---|---|---|---|---|---|
| ≤ 300 | 1,043 | .967 | 0 | .967 | .967 | .970 |
| 300-400 | 1,637 | .936 | 2 | .936 | .937 | .929 |
| 400-500 | 575 | .842 | 3 | .842 | .847 | .781 |
| 500-700 | 238 | .664 | 15 (4 not in the window) | .664-.668 | .710 | .622 |
| > 700 | 57 | .491 | 4 | .491-.509 | .561 | .684 |
| **All** | 3,550 | **.905** | 24 (20 reachable) | .905-.906 | .910 | |

- Conversion: on `cooldown/epoch-epoch=7`, width 8 → 64 recovered 112 of 147 misses; 1 became top-1, 28 top-5; top-1
  moved by 2 items. Truths the beam drops are truths the chain ranks low.
- 4 of the 24 are one structure (539.757 Da, four libraries) whose formula is not in the window at all.
- Above 700 Da the enumerated chain leads by 11 items and the beam accounts for at most 4. The rest is not the
  decode; the stored reads cannot separate the picks, the jittered masks and noise (25 structures). Run 5's own
  stored reads span .40 to .49 there by structure (the pick .402, `averages/e5-11` .494, epoch 7 + cooldown .462).
- By structure the pick reads .962 / .940 / .838 / .630 / .402 with .000 / .002 / .002 / .063 / .130 outside the
  beam (504 / 1,136 / 370 / 110 / 25). No stored parquet of the run reproduces the brief's .956 / .925 / .829 /
  .616 / .414 exactly; the counts match.

**Downstream.**
- `decode` keeps its return (64 ranked formulas and totals), so `beam_ranked`, the votes and `top_list` are
  untouched. The lists become the true top 64; the items outside the beam (.7%) gain their truth.
- Top-4 weights: `top_list` renormalises over 4 and stays. The log-sum-exp over all formulas is now available, so
  `formula_p1` can be the true posterior mass instead of a share of the top 4.
- `candidate_log_probs` (joint) is unchanged: it already equals the exact score of a given formula.
- `joint-annotations-64-roles-listfree` changes only where the beam missed; no rebuild is needed for the running
  joint.
- Removes `beam`, `matched`, `MATCHES`, `DECODE_BEAM`, `--decode-beam`, the carbon step, and with the enumerated
  spec retired `FormulaChain.score`, `chain_masks` and the collate's `formula_chain_masks`.

**Read (inference only).** Pick reread with exact scoring against the stored beam-64 read, paired by item: head top-1
and top-5 by mass bin, `decode_seconds`, peak memory on the 1,874 Da item. Pass: totals equal for formulas in both
lists, the exact top total at least the beam's on every item, time within the beam's. (Top-1 can drop on an item
where the beam had pruned a higher-scoring wrong formula; that is the head's error, not the decode's.)

## 3. Mass term inside training

**Mechanism.** Add to each child's logit the log-sum-exp of the mass log-density over the feasible formulas below
it. The chain then is a normalised posterior that already contains the mass term: a zero-logit head reproduces the
mass posterior, and candidates the mass already rules out stop taking gradient, which leaves it for the
mass-ambiguous swaps (the winner sits a median 1.1 mDa from the truth). Decode adds nothing afterwards.

- **Prior shift.** Today a zero-logit head is uniform over children, which puts the truth at −7.5 / −9.7 / −11.3 /
  −13.4 nats (300-400 / 400-500 / 500-700 / > 700 Da); the mass posterior alone puts it at −3.5 / −5.0 / −6.4 /
  −8.9. The bias hands the head 4 nats it now has to learn, most in the largest windows.
- **Cost.** One float64 cumulative sum of exp(log-density) over the sorted keys; each branch's sum is the difference
  at the two `searchsorted` bounds `prefix_masks` already computes.
- **Jitter.** `candidate_keys` returns errors relative to the mass it is given, so passing the jittered mass makes
  the truth's error the jitter draw. The term's density and the jitter law must therefore be the same law (idea 1),
  and draws must stay inside the window: today's mask forces the truth in even when it has no key, and with the bias
  that branch would be −∞.
- **Double counting.** The decode-time additions go: `matched` (the errors from `candidate_keys`),
  `FormulaState.scores` and `chain_ranked`.
- **Not an inference-only read.** The current weights were trained with a uniform-children prior; adding the bias to
  them changes the prior and the term at once.

**Screen.** Recipe of the roles screens ([encoder roles queue](../../validation/runs/encoder-roles-queue.md)), list-free head, same stop rule and pick.
- Arm: branch bias in loss and decode, jitter drawn from the measured law.
- Control: a twin with the same jitter law and the measured law at decode only, picked by the same rule. Run 5's
  e5-11 average is not a control: it differs in jitter law and in pick type as well.
- Deciding read: top-4 NLL paired by structure (a point of top-1 is the resolution of one screen), on the
  `enveda-180` hold-out structures of idea 1 and on the validation set; isomer RR and timsTOF retrieval level.
- Expected [est.]: 0 to +1 point top-1, largest above 500 Da; top-4 NLL lower. Run it only after idea 1's read.

## 4. kNN votes on the de novo path

- Pick, 3,550 items: head-only .9048, with votes .9056: 20 items fixed, 17 broken. Rare-element items: 13 fixed, 17
  broken. Items measured on a timsTOF: 5 fixed, 3 broken.
- The validation set is all novel, so this covers the de novo path only. For known molecules the votes are unread
  with the chain head.
- **Read (inference only):** the joint's 503-molecule deciding slice with `votes=None` in `FormulaState.ranked`,
  paired by molecule (novel p̂, p̂, formula top-1). If level, the vote term leaves the formula lists.

## Dropped

| Idea | Evidence |
|---|---|
| Formula weight .01 is mis-scaled | Weighted train loss at epoch 10: formula .0015, fingerprint .020, retrieval .090; the Gaussian head with log1p was at .0012, so the scale did not change. Per nat the formula term already weighs 41× a fingerprint bit (.01 against 1 / 4,096). Train NLL is .15 against validation .68 and validation NLL is flat from epoch 7: more weight fits the training formulas harder |
| Rare elements are under-represented | 50.4% of training structures hold F, P, S, Cl, Br or I (validation 50.1%); F 19% against 16%, Cl 11% against 13% |
| Element order | Decisions concentrate at N (116 prefixes a molecule) and O (229) whatever comes first; no stored read separates orders |
| Query sees explained peaks | Needs peaks read under a candidate; inside the chain that is a candidate scorer. No local evidence without one |

Where the remaining errors are (pick, head-only): 272 of 338 hold a rare element; COCONUT or `enveda-np-examples`
members without one are at .974 below 500 Da (975 items) and .853 above (102); with one, .810 (268) and .400 (50).

## Found on the way: GNPS timsTOF mass offset

GNPS rows flagged timsTOF (16,652 training spectra, 213 validation items) have a median error of +.69 mDa, about
constant in Da across mass bins (+.66, +.74, +.71, +.53 mDa from ≤ 300 to 500-700 Da) while it falls in ppm (+2.4 to
+1.0), and the same for every positive adduct (+.53 to +.70). `enveda-180` keeps +.11 mDa after its correction, so
the excess is .58 mDa against an electron mass of .549. `mass_corrections` shifts only `enveda-180` and
`enveda-np-examples`. Head top-1 on the 213 validation items is .775 against .913 on non-timsTOF items; over all
233 timsTOF items top-5 is .96 at 2-4 ppm where top-1 is .77. Not verified against the source; a check of the data
rule is the next step.

## Reads behind the numbers

CPU, 4 threads, nice 19; throwaway scripts not kept.

| Numbers | Input |
|---|---|
| Windows, prefixes, duplicates, mass ranks | `role_rows` validation rows (metadata only), item mass = median corrected neutral mass, `formula_chain.candidate_keys` at 10 ppm |
| Head top-1, beam misses, votes | `encoder-screen-roles-formula-chain-listfree/averages/e5-11-bank-read/validation/epoch-0.parquet`; beam 8 against 64 from `cooldown/epoch-epoch=7/validation/epoch-1.parquet` and `reread-e7-cool-beam64/validation/epoch-0.parquet`; run 2 from `encoder-screen-roles-formula-chain/cooldown/epoch-epoch=6/validation/epoch-1.parquet` |
| Mass errors | `role_rows` training rows with `mass_corrections`; Student-t by `scipy.stats.t.fit` on the per-structure medians |
| Proxy re-rank | `outputs/experiments/mist-cf/validation-300/encoder.parquet` re-scored with `formulas.candidate_masses` and `formula_scores` |
| Loss scale | `metrics/metrics.csv` of the two chain runs and `encoder-screen-roles-nodetector` |

## Adopted (2026-11-24): ideas 1 & 2

Ideas 1 and 2 were verified on `encoder-screen-roles-formula-chain-listfree/averages/e5-11-bank.ckpt` and adopted in `src/enveda_casmi/modeling/formula_chain.py`, `modular/formulas.py`, `training/lightning.py`, `inference/generation.py`, and `scripts/adhoc/validate_encoder.py`.

### Error fits behind the law choice
- Training-role `enveda-180` 3-spectrum random draws (`n = 133,860`, electron-mass corrected): median `+0.574 ppm`, sd `0.953`, `t(ν = 7.03, loc = +0.566, scale = 0.793)` (`floc = 0`: `t(17.35, 0, 1.022)`). By adduct: `[M+H]+` `+0.54`, `[M-H]-` `+0.80`, `[M+Na]+` `-0.60`, `[M+K]+` `-1.62 ppm`.
- TIMS-Bench `plasma_spikein_internal_lib` (`n = 1,135`, electron-mass corrected): median `+0.194 ppm`, sd `4.290`, `t(ν = 1.03, loc = +0.198, scale = 0.728)` — confirms heavy tails are universal while location drift varies across acquisitions and adducts.
- GNPS timsTOF positive (`n = 20,868`, `Validation timsTOF` is 257 GNPS + 20 `enveda-np-examples`): median `+0.694 mDa` (`+1.73 ppm`), sd `3.08 ppm`; left untouched in `mass_corrections` (would require cache rebuild).

### Paired reads (`e5-11-bank`, exact 8-step vs beam 64 and mass-error laws)
- **Exact 8-step vs beam 64 at `N(0, 2.0)`:** identical top-1 / top-5 / `formula_nll4` across all 3,550 validation items (`0.9048` / `0.9668` / `0.4175`), `>500 Da` (`0.6305`), `>700 Da` (`0.4912`), and 2,000 `enveda-180` items (`0.9855`). Parity against 9-step `candidate_log_probs`: `max_diff = 0.0033`, `mean_diff = 0.0001` (bf16).
- **Adopted law: symmetric `t(df = 3.0, loc = 0.0, scale = 1.25 ppm)`** (`MASS_ERROR_DF = 3.0`, `MASS_ERROR_SCALE_PPM = 1.25`, replacing `MASS_ERROR_PPM = 2.0` everywhere and driving Student-t jitter clamped to `±tolerance_ppm` in `jittered_masks`). Symmetric `loc = 0` avoids overfitting to acquisition/adduct drift and beat `loc > 0` on 5,000 × 3-spectrum held-out `enveda-180` (`98.66%` / `nll4 0.0562` vs `98.60%` / `0.0569` at `loc = +0.5`).

| Slice | Baseline (`beam64 + N(0,2)`) | Adopted (`exact 8-step + t(3, 1.25)`) | Delta |
|---|---|---|---|
| Validation ALL (`n = 3,550`, `validate_encoder.py`) | head `0.9048`, vote `0.9056`, top5 `0.9676`, `nll4 0.4175` | head `0.9124`, vote `0.9132`, top5 `0.9716`, `nll4 0.3794` | **`+0.76 ± 0.19 pp`**, **`-0.0381 ± 0.0063`** |
| Validation measured-mass (`n = 1,790`) | head `0.8737`, vote `0.8788`, `nll4 0.5622` | head `0.8799`, vote `0.8849`, `nll4 0.5228` | **`+0.61 ± 0.31 pp`**, **`-0.0394 ± 0.0113`** |
| Validation `> 500 Da` (`n = 295`) | head `0.6305`, vote `0.6407`, `nll4 1.7768` | head `0.6441`, vote `0.6542`, `nll4 1.6879` | **`+1.36 ± 0.96 pp`**, **`-0.0889 ± 0.0378`** |
| Held-out `enveda-180` (`5,000 × 3` spectra) | head `0.9856`, top5 `0.9968`, `nll4 0.0591` | head `0.9866`, top5 `0.9968`, `nll4 0.0562` | **`+0.10 ± 0.05 pp`**, **`-0.0029 ± 0.0013`** |
| Unseen `enveda-np-examples` (`n = 60`) | head `0.9500`, top5 `0.9500`, `nll4 0.3563` | head `0.9333`, top5 `0.9667`, `nll4 0.2799` | top5 `+1.67 pp`, `nll4 -0.0764` |

### Code & performance
- `CHAINS["listfree"]` is now the 8-step hetero spec (`HETERO_SPEC`, `HETERO_WIDTH = 41`, retiring the forced 9th Carbon step), shrinking `FormulaChain` tensors from `(9, 512) / (439, 512) / (111, 512)` to `(8, 512) / (328, 512) / (41, 512)`.
- Removed `beam`, `matched`, `DECODE_BEAM`, `MATCHES`, `MASS_ERROR_PPM`, `JITTER_PPM`, `JITTER_CLIP_PPM`, and `validate_encoder.py --decode-beam`.
- Exact decision-prefix decode builds prefix queries per chunk under `CELL_BUDGET = 1 << 27` (peak VRAM `13.17 GB` on the 1,874 Da / 2.96M-formula validation batch) and extracts top-64 per molecule via vectorized GPU sort (`0.45 ms/item` on all 3,550 validation items; `0.18–0.28 ms/item` on `enveda-180`).
- Verification read saved at `outputs/training/encoder-screen-roles-formula-chain-listfree/averages/e5-11-bank-exact-t3-read/validation/epoch-0.parquet`.

