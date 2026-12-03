# Formula decoding head (2026-11-23)

Research for replacing the encoder's candidate-list formula head (one linear layer, Gaussian per element count,
softmax over the mass-consistent list) with a head that decodes the formula under the exact-mass constraint.
No training was run; every number is a CPU read of files on disk ([reads](#reads-behind-the-numbers)).

**Predates the 2026-11-24 fixes.** These validation reads used query rows whose adduct correction carried the
truth's mass ([data rules](../../data/data-rules.md#rules); the encoder decision in progress:
[encoder overnight queue](../../validation/runs/encoder-roles-queue.md)), so formula and retrieval reads may be inflated; the numbers are kept as read.

## Verdict

- **Try the autoregressive head (option 2) once, as a like-for-like replacement, not as an accuracy lever.** Expect
  0 to +1.5 points of formula top-1 [est.], which is the resolution of one screen: top-1 will most likely tie. It
  is worth having for other reasons, which the screen can read with less noise (top-4 NLL, reliability): an exact
  likelihood over every feasible formula at 8 small steps, no 512 sampling, proper top-4 probabilities, and a
  sampler that needs neither a truth-centred list nor the kNN votes (what the GeMS-A imitation pretraining would use).
- **Normalising over the full list gave no gain.** The softmax over every candidate instead of 512 sampled ones
  ended at .887 against .902 (over 512 candidates .743 against .768). Molecules whose loss was unchanged moved
  1.1 points too, so the screen resolves about a point and shows no gain, not a loss.
- **The errors are isobaric swaps of rare elements.** 324 of 382 errors of the roles screen are on molecules holding
  F, P, S, Cl, Br or I (top-1 .795; CHNO-only molecules .971). Above 500 Da: .449 with a rare element, .893 without.
  On the older encoder's stored head outputs the winner and the truth are a median 1.1 mDa apart and the truth
  stays in the top 4 for 25 of 41 errors.
- **Option 1 is the current head with a freer shape.** The Gaussian is not a count regression (its mean for F is a
  median 33 atoms from the truth); it is already a product of per-element energies normalised over the feasible list.
  Trained per element without the constraint it becomes FIDDLE's design, which reports 68.9% per compound on this
  competition's timsTOF data (its own encoder and a scaffold split, so only the direction compares with our .893).
- **Option 3 (denoiser) last.** Eight integers under one linear constraint have a natural order and an exact chain
  rule; a denoiser gives up the likelihood and needs many samples for top-4 weights.
- **What adds information is reading the peaks under a candidate formula**: the MIST judge, +2.8 points with votes
  and +4.6 without, passed and still not integrated ([backlog](../../backlog/closed-ideas.md#dropped-2026-12-03-upstream-model-training)).

Two corrections to the brief: .893 includes the kNN votes (the head-only number of the roles encoder is not on
disk), and the mass bins quoted (.806 / .839 above 500 Da) are the 256-wide head-only column of an older run on the
old validation set. The roles encoder, with votes, is at .653 / .684 on the roles validation set, which is all
novel and 44% rare-element.

## 1. Where the errors are

`encoder-screen-roles-2e-4`, epoch 7 + cooldown, 3,562 validation molecules (all novel, none Enamine), **with
votes**. Candidates counted at 10 ppm around the exact mass.

| Neutral mass | n | Median candidates | Top-1 ↑ | Top-5 ↑ | CHNO only: top-1 ↑ (n) | With F/P/S/Cl/Br/I: top-1 ↑ (n) |
|---|---|---|---|---|---|---|
| ≤ 300 | 1,052 | 6 / 28 | .969 | .996 | .988 (767) | .916 (285) |
| 300-400 | 1,639 | 114 | .920 | .987 | .978 (829) | .860 (810) |
| 400-500 | 575 | 515 | .797 | .937 | .934 (242) | .697 (333) |
| 500-700 | 239 | 1,625 | .653 | .833 | .948 (97) | .451 (142) |
| > 700 | 57 | 11,181 | .684 | .754 | .767 (43) | .429 (14) |
| **All (current head)** | 3,562 | | **.893** | **.967** | .971 (1,978) | .795 (1,584) |

| Cause asked about | Evidence | Share of the 382 errors |
|---|---|---|
| Truth outside the 512 cap | Not an inference error: the cap only samples training negatives, inference scores every candidate | 0 |
| Truth not enumerated (element limits, 10 ppm, unsaturation) | `formula_listed` false | 4 (1%) |
| Truth in the top 5, not first | | 266 (70%) |
| Truth listed below the top 5 | | 112 (29%) |
| Rare-element molecules | F .702 (456 molecules, 136 errors), Cl .759 (464, 112), S .818 (859, 156), Br .744 (78, 20), P .677 (31, 10), I .688 (16, 5) | 324 (85%) |

Test-like subsets: `enveda-np-examples` members .944 (143, 8% with a rare element), COCONUT members .918 (1,407,
23%), timsTOF spectra .836 (727). COCONUT or np-examples members without rare elements: .975 at ≤ 500 Da (981) and
.893 above (103, 11 errors).

Head-only error anatomy, from the only stored head outputs (`encoder-screen-512-gems-3p`, validation-300, 485
molecule-adduct units, **no votes**, 2 ppm term; top-1 .915, top-4 .967, 41 errors):

| Read | Result |
|---|---|
| Units against molecules | the 41 unit errors are 32 molecules: 25 with a rare-element swap, 7 CHNO only |
| Elements in the swap, by unit | 32 of 41 change a rare-element count (F 16, Cl 14, S 14, P 5, Br 2); 9 are CHNO only |
| Typical swaps, by molecule | H±1 C∓3 O±1 F±1 (7 molecules), C±5 N∓2 O∓2 (3), H±4 C∓1 N∓4 O±4 (2), H−4 C−1 O+5 S−2 (1 molecule, all 4 adducts) |
| Mass gap winner to truth | median 1.1 mDa, p90 3.6 mDa |
| Mass error | truth median .8 ppm, winner 2.3 ppm: winners win against the ppm term |
| Truth rank | 2nd 14, 3rd-4th 11 (25 of 41 in the top 4), 5th 1, 6th-10th 7, lower 8 |
| Score margin | median 4.4 nats, 12 errors within 2 nats; on an over-sharp scale (see the top-4 weights row) |
| Oracle counts given | rare elements: fixes 28; N: 13; O: 22; rare + N: 40 of 41 |
| Freedom left along a chain | N given the rare counts: median 4 feasible values, 9 above 500 Da. O given rare counts and N: one value in 86% of lists (all ≤ 300 Da, 96% at 300-500, 41% at 500-700, none above 700 where the median is 5) |
| H count | never an independent error: the 8 hetero counts fix (C, H) in every one of the 485 lists (12 H against 1 C is 93.9 mDa) |
| Adduct | [M+H]+ .917 (326), [M+Na]+ .892 (83), [M+K]+ .897 (29), [M+NH4]+ .917 (24): not the cause |
| Gaussian mean against truth, median atoms | F 33, P 36, Br 30, Cl 11, I 8.5; C 2.6, H 5.1, N 1.3, O 1.3 |
| Top-4 weights (softmax, T = 1) | over-confident: mean top weight .956 against accuracy .915; weight .90-.99 → .864, .70-.90 → .682, .50-.70 → .476. T = 2 lowers the top-4 NLL from .237 to .192 |

So the decision is the hetero vector (I, Br, Cl, S, P, F, N, O); C and H follow from the mass. Knowing the rare
counts and N leaves one error. The encoder prefers the wrong side of S2 against O5, or F against C3H−1O−1. Whether
another head on the same pooled summary reads it better is untested; the screen below is that test.

### The full-list softmax did not help

Final epoch (epoch 4), 2,016 molecules, with votes, paired by molecule. This is the read the
[rejection audit](../review/2026-11-16-rejection-audit.md) left open for these two screens.

| Screen | Top-1 ↑ | Top-5 ↑ | > 512 candidates ↑ (491) | ≤ 512 ↑ (1,525) |
|---|---|---|---|---|
| **Reference `encoder-screen-512-gems-3p`** (512 sampled) | **.902** | .959 | **.768** | .945 |
| `-full-formula-list` (every candidate) | .887 | .958 | .743 | .934 |
| `-formula-only` (no fingerprint loss) | .885 | .958 | .727 | .936 |

The full list is about 29 molecules behind, 12 of them above 512 candidates. Its loss term was unchanged for the
1,525 molecules with at most 512 candidates, and they moved 1.1 points (17 molecules) as well: these screens carry
the jolt noise of [screen regression](../../validation/runs/screen-regression.md) and resolve about a point. Read
it as "no gain". Its loss was `chosen_nll`'s log1p over the full-set NLL (code copy
`outputs/experiments/full-formula-list/code`), which damps exactly the heavy molecules it was meant to help.

## 2. The options against the current head

| | Current head | 1. Independent categorical | 2. Autoregressive | 3. Discrete denoiser |
|---|---|---|---|---|
| Model of the formula | product of concave quadratic energies per element | product of free per-element tables | chain over 8 hetero counts, each step sees the earlier ones | joint, iterative |
| Normalised over the feasible set | yes if ≤ 512 candidates, sampled above | only with the list (same cap or 216k-1.2M rows a batch); per-element cross-entropy is not | yes, exactly, by masking each step | no closed form |
| Train = inference | no (sampled list, no ppm term, log1p) | no with per-element loss | yes (ppm term as in section 3) | no (projection at sampling) |
| Top-4 probabilities | softmax of scores, over-confident | renormalised product | chain-rule probabilities | sample frequencies |
| New information | none | none | none | none |
| Removes | | the Gaussian | the Gaussian, the 512 draw, `chosen_nll`, `FORMULA_SCALE`, the variance clamp | the same, adds a sampler |

## 3. Mass constraint in training (option 2)

- **Order.** I, Br, Cl, S, P, F, N, O; then C and H are read off the list. Rare elements first: that is where the
  errors are. N stays a real decision (median 4 feasible values given the rare counts), O is then forced below
  500 Da and a choice among about 5 above 700.
- **Mask from the enumerated list.** Step k allows the counts that occur among the candidates sharing the prefix
  chosen so far. This carries `HETERO_LIMITS`, the carbon range, the unsaturation rule and the ppm window with no
  extra rule, and it is the same computation in training (truth prefix, teacher forcing) and at inference.
  Enumeration stays; it costs at most 50 ms a molecule and is not the bottleneck, so "no enumeration" is not the
  selling point.
- **Loss.** Plain sum of the 8 masked cross-entropies = −log p(truth) over the whole feasible set, at today's
  weight .01, without `chosen_nll`'s log1p: log1p is not a proper scoring rule and scales the gradient of a hard
  molecule by 1 / (1 + NLL). Steps with one allowed count cost nothing. The truth path's masks are 8 × 41 booleans
  per structure, so they cache where the 38k-row lists did not.
- **ppm tolerance.** Consistent version: bias each branch by the log-sum-exp of −½(ppm / 2)² over its leaves, so a
  head with zero logits reproduces the mass-error posterior and the mask is the limit case. First screen: mask
  only, ppm term added at inference as today, so the arms differ in the head alone.
- **Mass leak.** Training lists are centred on the truth's exact mass; inference on the measured mass (median .8,
  p90 2.8 ppm). A "remaining mass" input at ppm resolution would read the answer. Either leave it out (the summary
  already holds the precursor) or enumerate around a jittered mass (2 ppm Gaussian). Measured m/z does not solve it:
  several source libraries carry computed precursor m/z (FIDDLE changelog 2.4.0, below).
- **Calibration.** Trained on the plain NLL the chain's probabilities are a proper posterior over the feasible set;
  keep `top_list`'s renormalisation over the top 4 and read the reliability table against today's (T = 1 row
  above). One fitted temperature is the fallback.
- **Later.** An adduct step in front of the chain gives the sampled (adduct, formula) of the imitation pretraining.

## 4. Cost

| | Training step | Collate | Kaggle T4 |
|---|---|---|---|
| Current head | ≤ 66k candidate rows a batch, closed form | enumeration cached per structure, ≤ 512 kept | closed form over every candidate |
| 1. Categorical, list-normalised | as today | as today | as today |
| 2. Autoregressive | 8 × 128 rows through a 2-layer MLP (about .2M parameters) [est.]; no measurable change in it/s [est.] | one enumeration per structure, masks cached | one MLP row per unique prefix, ≤ 8 per candidate: about 1-2 s per 1,000 molecules [est.]; worst list seen 107,692 candidates ≈ .1 s [est.] |
| 3. Denoiser | T noise levels, small | as option 2 | steps × samples per molecule (e.g. 16 × 64) for usable top-4 frequencies |

Joint integration of option 2: `candidate_scores` in `modular/joint.py` becomes the chain's log-probability of the
listed formulas, and the joint annotations need each candidate's masks (rebuild, about 11 min last time).

## 5. Published work

| Method | What it does | Relevance | Source, licence |
|---|---|---|---|
| MIST-CF | Ranks enumerated formula-adduct candidates with a formula transformer over subformula-annotated peaks | Candidate-conditioned peak reading; released weights lose to our head ([MIST-CF](mist-cf.md)) | [arXiv 2307.08240](https://arxiv.org/abs/2307.08240), MIT |
| FIDDLE | TCN on the binned spectrum regresses the count vector (MSE, with mass, atom number, H/C and a contrastive term), then enumerates formulas within caps around the prediction (±5 C/O/N, ±2 Cl/F/S, ±1 Br/I/P) in the mass window, ranks by heavy-atom edit distance, and rescores up to 20 of them with a Siamese model | Closest to option 1 with an unconstrained loss. Abstract: top-1 88.3%, top-5 93.6%. Its v2.4.0 timsTOF model, trained on the timsTOF libraries of this competition's `train.parquet`, reports 66.4% per spectrum and 68.9% per compound (scaffold split, not our split) | Hong et al., Nat Commun 2025, [preprint](https://www.biorxiv.org/content/10.1101/2024.11.25.625316.full.pdf); [repository](https://github.com/JosieHong/FIDDLE) Apache-2.0, code and changelog read 2026-11-23 |
| BUDDY / msbuddy | Bottom-up candidates from fragment and neutral-loss formulas, learned ranking, false discovery rate | Shrinks the list with MS2 evidence, the same information route as the judge | [Xing et al., Nat Methods 2023](https://www.nature.com/articles/s41592-023-01850-x); [msbuddy](https://msbuddy.readthedocs.io/en/stable/) Apache-2.0; the terms of its bundled formula database were not checked |
| SIRIUS, ZODIAC | Fragmentation trees and isotope patterns | Banned here | |
| Comparison study | SIRIUS against MIST-CF on NIST23 and MoNA: top-1 .284 / .193 against .378 / .744 retrained; retraining raised top-1 and lowered top-5 | Ranking against calibration trade-off | [arXiv 2601.00941](https://arxiv.org/abs/2601.00941) |
| Autoregressive or diffusion formula predictors | None found in three searches (2026-11-23). Structure generators take the formula as input, e.g. [arXiv 2510.23746](https://arxiv.org/abs/2510.23746) | Option 2 has no published precedent to copy or to warn | |

Every published formula model that beats plain mass decomposition does it by explaining peaks under a candidate,
not by changing how the counts are output.

## 6. Screen

| | |
|---|---|
| Recipe | As `encoder-screen-roles-2e-4`: from `pre-512-gems-3p-cool`, `--validation.subset encoder --validation.molecules 100000 --trainer.encoder-only --trainer.learning-rate 0.0002 --trainer.epochs 16`, the same stop rule, then cooldowns of a tenth of an epoch from the last two epochs and the same pick; about 50 min to epoch 8 [est.] |
| Arm | `encoder-screen-roles-formula-chain`: the autoregressive head of section 3 in place of `MoleculeModel.formula`. Step input: summary, sum of the earlier counts' embeddings, step embedding; shared 2-layer MLP, 41 logits, masked. Loss: plain Σ cross-entropy at weight .01 |
| Control | The roles screen itself (no rerun): .893 is the better of its two cooldown picks (.885 from epoch 6). One validation pass of `cooldown/epoch-epoch=7/final.ckpt` re-ranked without votes, since its rows hold the vote-assisted rank only |
| Inference | Enumerate as today, score every candidate by prefix groups (exact, no beam), add the 2 ppm term; with votes add the vote term as today |
| Saved per molecule | Truth rank with and without votes, top-4 formulas and weights, candidate count |
| Read | Top-1 and top-5 without votes by mass bin (≤ 300, 300-400, 400-500, 500-700, > 700) and by rare-element presence, paired by molecule against the control; top-1 with votes; top-4 NLL and reliability table, the reads with the least noise |
| Bar | .893 top-1 overall with votes; wins above 500 Da without losing below. Above 500 Da there are 296 molecules, so one point is 3 molecules, and a screen resolves about a point overall |

| Estimate [est.] | Top-1 ↑ | Reasoning |
|---|---|---|
| **Current head** | **.893** | |
| Chain head | .893 to .908, most likely a tie at the screen's resolution | No local evidence that the head's form is the limit: the full list gave no gain, the judge's gain came from new peak evidence. The upside is the 266 errors (70%) with the truth already in the top 5 |
| Chain head above 500 Da | .66 to .70 (0 to 12 molecules) | 86 of the 101 errors there are rare-element swaps |
| Re-ranking within the top 5 | ≤ .967 | Top-5; the lists hold the truth for 99.9% |
| Encoder + MIST judge | +2.8 points measured on the older screen | Reads peaks under the candidate |

Downstream scale: the judge's +2.8 points gave found +.005 (novel +.013) at 2,016 × 64. A chain head at +1.5 points
would be worth about half of that [est.].

If the chain ties the control, keep it for what it removes and stop tuning the head; the next formula step is then
peak evidence under a candidate (the judge, or chain steps that cross-attend the peak tokens with the prefix as the
query), read on the rare-element molecules.

## Why the Gaussian head collapses (2026-11-24)

`encoder-screen-roles-nodetector` (Gaussian head, constant 2e-4): the training formula loss jumped from a block mean
of .0018 to .015 at step 13,000 (epoch 4.5) and recovered by step 14,000. The fingerprint and retrieval losses did not
move. Validation at epoch 4 fell inside the burst: formula top-1 .869 → .698, recovered to .863 at epoch 5.

Head outputs on 768 validation molecules, epoch 3 and epoch 4 checkpoints (CPU read, scratch script):

| | Epoch 3 | Epoch 4 |
|---|---|---|
| top-1 without votes ↑ | .858 | .634 |
| candidate NLL, mean / max ↓ | 1.6 / 328 | 2,058 / 37,860 |
| F: raw log-variance, median | −3.3 | −13.3 (below the −8 floor in 100%) |
| F: mean, median (truth/10 is 0) | −1.1 | −31.5 |
| I: raw log-variance, median | −11.0 (below the floor in 100%) | −4.6 |

Mechanism:
- **Nothing in the loss bounds the precision.** The `+ log_variance` term is the same for every candidate of a
  molecule, so it cancels in the softmax. The precision acts as an inverse temperature, and on candidates that are
  already ranked right a sharper head always lowers the loss, so the log-variance drifts down without limit.
- **The clamp turns the drift into a trap.** Below the floor of −8 (`LOG_VARIANCE_RANGE`) the clamp passes no gradient,
  so the log-variance cannot recover. Only the mean keeps moving, at AdamW's fixed step size, and the per-atom slope
  e^8 × μ / 10 reaches about 9,000 nats per F atom at epoch 4. Every fluorinated molecule then ranks the lowest-F
  candidate first.
- **`chosen_nll`'s log1p weakens the correction.** It scales a molecule's gradient by 1 / (1 + NLL), so the molecules
  ranked badly wrong pull back least.
- Which element trips varies by run (I was already past the floor at epoch 3 with little damage, being rare), so it
  shows up as bursts at constant rate in every Gaussian screen.

The chain head avoids all three: a normalised categorical cross-entropy with no clamp and no log1p.

## Reads behind the numbers

All on CPU, 4 threads, with `formulas.candidate_formulas` at 10 ppm and `structures-v2-8b38dd6ea23b/formulas.npy`
for each row's formula; the throwaway scripts were not kept.

| Numbers | Input |
|---|---|
| Section 1 mass, element and subset tables | `outputs/training/encoder-screen-roles-2e-4/cooldown/epoch-epoch=7/validation/epoch-1.parquet` (`formula_top1`, `formula_top5`, `formula_listed`) |
| Head-only anatomy, calibration | `outputs/experiments/mist-cf/validation-300/encoder.parquet` (stored mean, log-variance, truth, neutral mass), re-ranked as `ranked_formulas` with `votes=None` |
| Full-list table | `outputs/training/encoder-screen-512-gems-3p{,-full-formula-list,-formula-only}/fold-0/validation/epoch-4.parquet` |
| Judge and vote effect | `outputs/experiments/mist-formula-judge/readout/summary.json` |
