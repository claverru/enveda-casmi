# MIST's confidence as a formula signal, and formula-free GeMS pretraining

2026-11-23. Can the teacher of a GeMS-A pretraining (MIST fingerprints in place of ELECTRA) teach the formula without
formula labels? Measured: MIST's own confidence under each candidate formula. Design: the pretraining it supports.

**Predates the 2026-11-24 fixes.** These validation reads used query rows whose adduct correction carried the
truth's mass ([data rules](../../data/data-rules.md#rules); the encoder decision in progress:
[encoder overnight queue](../../validation/runs/encoder-roles-queue.md)), so formula and retrieval reads may be inflated; the numbers are kept as read.

## Verdict

- **MIST's confidence carries the formula.** Among each molecule's truth plus the encoder's three best other
  formulas (hard, isobaric candidates), the mean of MIST's top 64 bits ranks the truth first 69% of the time against
  25% by chance. A cross-fitted softmax over three confidence scores reaches 73-75% top-1 and p(truth) .61. It is
  well below the labelled encoder head (88.4%), and fusing the two by rank does not help.
- **Annotation coverage does not.** Isobaric candidates explain the same peaks. Coverage ties in 44% of molecules and
  ranks the truth first at or below chance (.215 tie-aware).
- **With the pool prior it nearly matches the head.** log(1 + pool structures with the formula) plus MIST's
  confidence reaches .868 top-1 against the head's .884, with no new model and no trained head. It beats the head on
  rare-element molecules (.827 against .806) and above 500 Da (.699 against .618).
- **Design:** a formula-free student trained on a confidence-weighted MIST mixture. The formula is learned only
  through the fingerprint loss, by factoring the student's bits as Σ q(f) · g(f), the joint's own structure, with
  MIST replaced. Next step: label a GeMS-A slice and screen it (below).

## Measurement

`scripts/adhoc/probe_mist_formula_confidence.py`, output `outputs/experiments/mist-formula-confidence/`
(`candidates.parquet`, `summary.json`, `run.log`).

- **Molecules:** 2,148 encoder-screen validation molecules (read fold, all novel, 33,884 spectra), unseen by both
  models; 2,110 have more than one candidate.
- **Models:** encoder `encoder-screen-roles-2e-4` cooldown epoch 7; MIST `finetune-merged-64-roles` cooldown
  step 15,792.
- **Candidates:** the truth plus the encoder's three best others (count head plus kNN votes, as
  `build_joint_annotations.py`).
- **Run:** MIST merged per molecule × adduct under each candidate, pooled over spectra. One GPU, about 1 minute of
  MIST: 33.9k spectra × 4 formulas in about 25 s with annotation.

Truth ranked first among the candidates ↑ (strict; coverage tie-aware in the text above):

| Slice | n | chance | encoder head + votes | top-64 mean | mean \|2p−1\| | −entropy | intensity coverage |
|---|---|---|---|---|---|---|---|
| all | 2,110 | .253 | .884 | .694 | .512 | .546 | .110 |
| rare element (F P S Cl Br I) | 1,074 | .250 | .806 | .698 | .587 | .625 | .161 |
| CHNO only | 1,036 | .255 | .965 | .690 | .435 | .465 | .057 |
| encoder wrong | 244 | .250 | 0 | .578 | .529 | .549 | .234 |
| < 300 Da | 469 | .262 | .964 | .723 | .390 | .409 | .179 |
| 300-500 Da | 1,505 | .250 | .884 | .704 | .554 | .596 | .089 |
| ≥ 500 Da | 136 | .250 | .618 | .485 | .471 | .471 | .103 |

- **Means:** under the truth, the top-64 mean is .539 against .442 for the other candidates.
- **Calibration:** a cross-fitted softmax (2-fold) of the z-scored top-64 mean, |2p−1| and −entropy gives held-out
  top-1 .729 / .745 and NLL .71 / .78, against 1.38 uniform. Top-64 alone gives .69 and .81-.87.
- **Rank fusion with the encoder** (encoder rank plus λ × z-scored top-64) only loses: .877 at λ .5, .838 at 1. The
  encoder's probabilities are not stored, so a proper fusion was not read.

Limits:
- The candidates are the encoder's hardest. GeMS-A candidates would be every plausible mass-consistent formula:
  easier on average (median precursor 224 Da, few candidates), but also including formulas MIST never saw.
- MIST read merged multi-spectrum inputs here; GeMS gives single spectra.

## Pool prior, alone and with MIST's confidence

The pool prior is log(1 + the number of structures in the 85.8M PubChem plus COCONUT pool with that formula), from
`pool_keys.npy` of `glacier-rerank-v15` (2,573,590 distinct formulas). It needs no model.
- **Coverage:** 99.8% of truths and 90% of the other candidates have a pool structure.
- **Counts:** a median of 1,480 structures for the truth, against 90 for the others.
- **Fit:** the softmax weights are cross-fitted 2-fold, as above, with 4 weights.
- **Output:** `outputs/experiments/mist-formula-confidence/candidates-pool.parquet`.

Truth ranked first ↑ (ties shared):

| Slice | n | chance | encoder head + votes (labelled) | pool prior | MIST confidence (3 scores) | pool + MIST confidence |
|---|---|---|---|---|---|---|
| all | 2,110 | .253 | **.884** | .664 | .737 | .868 |
| rare element | 1,074 | .250 | .806 | .527 | .773 | **.827** |
| CHNO only | 1,036 | .255 | **.965** | .805 | .700 | .911 |
| encoder wrong | 244 | .250 | 0 | .404 | .652 | .656 |
| < 300 Da | 469 | .262 | **.964** | .802 | .738 | .930 |
| 300-500 Da | 1,505 | .250 | **.884** | .629 | .759 | .864 |
| ≥ 500 Da | 136 | .250 | .618 | .574 | .493 | **.699** |

p(truth): .611 for MIST confidence, .798 with the pool.

**The label-free pair reaches .868 against the labelled head's .884, and beats it on rare-element molecules and above
500 Da.** The two signals are complementary: the pool knows which formulas exist (strong on CHNO), and MIST knows
which ones explain the peaks (strong on rare elements). The only labelled step is fitting 4 weights on validation.

Caveat: the candidates are the encoder's top 4, selected partly by kNN votes that also favour common formulas. On
GeMS the candidates would be every plausible formula, so the pair has to be re-read on candidates drawn without
the encoder before it labels GeMS.

## Encoder-free candidates (as GeMS would draw them)

`--source pool --others 15` (`outputs/experiments/mist-formula-confidence-pool/`, CPU, 4 threads, 47 min):
- **Candidates:** the truth plus a uniform draw of up to 15 formulas within 10 ppm that have a pool structure. There
  are typically 9 below 300 Da, 41 at 300-500 Da and 121 above 500 Da; 99.8% of truths have a pool structure.
- **Size:** 30,061 candidates on 2,097 molecules with more than one candidate.
- **Encoder column:** the head with votes, scored on the same draw.

Truth ranked first ↑:

| Slice | n | chance | encoder head + votes (labelled) | pool | MIST top-64 | pool + top-64, unweighted z sum | pool + 3 MIST scores, fitted |
|---|---|---|---|---|---|---|---|
| all | 2,097 | .085 | **.937** | .635 | .572 | .773 | .822 |
| rare element | 1,072 | .068 | **.900** | .512 | .546 | .710 | .752 |
| CHNO only | 1,025 | .103 | **.976** | .764 | .599 | .839 | .896 |
| < 300 Da | 458 | .148 | **.976** | .736 | .631 | .823 | .873 |
| 300-500 Da | 1,504 | .067 | **.936** | .620 | .578 | .783 | .830 |
| ≥ 500 Da | 135 | .066 | **.815** | .467 | .296 | .489 | .563 |

**On realistic candidates the label-free signal falls well behind the labelled head.**
- **The gap:** .822 fitted (.773 unweighted) against .937. On the encoder's own top 4 it was .868 against .884.
- **Why it widens:** random pool formulas are easier for the head, but MIST's confidence stays at the same level.
- **Single scores:** |2p−1| and entropy fall to chance (.13), and only the top-64 mean keeps signal.
- **Above 500 Da:** both label-free signals are weakest there.

The pretraining replaces ELECTRA, not the labelled screen, so the bar is ELECTRA's donor-peak detection, which
teaches no formula at all. A formula signal about 4 in 5 right, plus MIST's fingerprints, is the stage-1 signal; the
labelled screen still trains the head on true formulas. Untested: the weight-free marginal
likelihood over pool structures, p(f | s) ∝ Σ over m with formula f of p(fp(m) | MIST(s, f)), with the
log-likelihood scaled by the pool bits' effective dimension.

## Why the fingerprint loss alone cannot teach the formula, and what can

- **Formula as input, student and teacher:** the loss says "under f, these bits", never "f is right".
- **Formula hidden from the student:** the student learns the average target over the sampled formulas.
- **The only label-free channel is the teacher's behaviour across formulas.** Measured above: its confidence.

So the formula can be learned indirectly, through the fingerprint loss, if the teacher's target is weighted by that
confidence and the student's bits are a mixture over formulas.

## Design: confidence-weighted mixture distillation

Per GeMS-A spectrum s:

1. **Candidates F(s):**
   - adduct: sampled within the polarity, weighted by labelled-data frequency, or kept as a candidate dimension;
   - formulas: mass-consistent ones under the valence and RDBE rules, restricted to formulas with a pool
     structure (median 7 for [M+H]+), capped at k.
2. **Teacher:**
   - per candidate: t_f = MIST(s, f), from the roles-era MIST only, with no fold 0;
   - weights: w_f = softmax over f of a·top64(t_f) + b·|2t_f − 1| + c·(−H(t_f)) + d·log(1 + pool count of f).
     The four weights are fitted once on labelled validation, as above (.868 top-1 on the encoder's candidates);
   - target: T = Σ w_f t_f.
3. **Student, formula-free at inference:**
   - g(s, f): bits conditioned on the candidate, the formula entering late, at the bit readout;
   - q(f | s): the formula head, a softmax over F(s);
   - bits: b(s) = Σ q(f | s) g(s, f).
4. **Losses, no formula labels:**
   - conditional, per candidate: BCE(g(s, f), t_f), so g must depend on f;
   - mixture: BCE(b(s), T). Its only extra free parameter is q, so its gradient moves q toward the formulas whose
     conditional bits match the confidence-weighted target. The formula is learned from the fingerprint loss.
5. **Downstream:**
   - the labelled screen fine-tunes q on true formulas (sharper, still mass-constrained);
   - the joint uses b(s) where it uses Σ w_f MIST(s, f) today, so MIST leaves the joint;
   - the kNN prior is unchanged in this step.

A simpler variant drops g's conditioning and trains b(s) directly on T, with q distilled from w by cross-entropy.
It is one model with no formula input anywhere, but the formula then comes from a second loss rather than from the
fingerprint loss.

## Cost and the next read

- **Teacher labelling:** about 5.4k spectrum × formula pairs a second on one GPU, annotation included (this run).
  GeMS-A × k = 7 is about 294M pairs, about 15 h [est.]. A 10% slice is about 1.5 h [est.].
- **Storage:** keep T as the top 256 bits a spectrum plus w (k floats).
- **Smallest decisive read:**
  1. label a 4M-spectrum GeMS-A slice;
  2. pretrain the variant against ELECTRA from scratch, at equal steps;
  3. run the roles encoder screen from each;
  4. read novel R-precision of the encoder bits alone against the .5 blend (.606), and formula top-1 without votes.
- **Bar:** the encoder bits alone close most of the gap from .497 toward .606, with formula top-1 level.
