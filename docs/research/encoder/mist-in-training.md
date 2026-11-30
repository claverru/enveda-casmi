# MIST in training and a formula-only encoder (2026-11-14)

> **2026-11-14, user decision:** experiment 3 (out-of-fold MIST bits for the decoder) is dropped: it does not scale, and MIST and the decoder are to be fine-tuned together; over-confidence is handled inside the joint fine-tune (fragment cap).

Design research for the queue that follows the formula-only screen
(`encoder-screen-512-gems-3p-formula-only`). The target design: spectra → our encoder → formula (top-k with
probabilities); spectra + formula → MIST → fingerprint; formula + fingerprint → our pretrained decoder → structure.
Nothing was trained here. Project revision `10a24e2` plus working changes; CPU probes only, on the MIST fine-tune's
`final.ckpt` minutes after it finished. The official fine-tune readout belongs to
[MIST fine-tune](../../validation/runs/mist-finetune/INDEX.md); the joint model is in
[Modular joint pipeline](../../validation/runs/modular-pipeline/INDEX.md).

## Verdict

- **The encoder's bit head can go; its kNN prior cannot.** The encoder's fingerprint already is the prior: prior
  alone gives bit recall .717 / novel .596 / relative .829 against .718 / .604 / .822 with the head
  ([screen convergence](screen-convergence.md#final-checkpoints-prior-and-head-apart)). MIST is the spectrum reader
  the head never became. A plain average of MIST and the encoder's probabilities beats both in every novelty band
  ([probe](#probe-1-blend-of-mist-and-the-encoder)), so the design to aim at is **formula + retrieval encoder, MIST,
  and fingerprint = mean(MIST, kNN prior)**: one part replaced, none added.
- **No learned gate.** The blend weight is flat from .25 to .75 in every band; the gain is two views averaged, not a
  switch between regimes.
- **Formula errors sit where training samples its negatives.** 114 of 198 formula errors are on the 24% of
  validation molecules with more than 512 mass-consistent formulas, the only ones whose training softmax is over 512
  random candidates ([probe](#probe-3-formula-errors-by-candidate-count)). This is the first experiment.
- **MIST is over-confident on its training spectra against novel molecules only.** Cosine to the truth .77-.87 on
  training spectra, .84 on held-out relatives, .615 on held-out novel molecules
  ([probe](#probe-2-mist-on-its-own-training-spectra)). A decoder trained on live MIST outputs sees the relatives'
  quality and never the novel one. Out-of-fold predictions fix that for 52 minutes of GPU.
- **End to end with soft formulas is worth one run, as a comparison, not as the default.** Under 10% of molecules
  have any weight off the truth, so the gradient through the mixture weights is small, while the decoder loss
  flowing into MIST deepens its memorisation. The staged version (experiment 3) is its control.

## Ranked queue

| # | Experiment | GPU | Bar |
|---|---|---|---|
| 0 | [Blend read](#0-blend-read-no-training): mean(MIST, encoder) as the fingerprint of the validation inference | none for training | board-like +.010; class-2 novel undocumented up |
| 1 | [Full-list formula loss](#1-full-list-formula-loss) | 35 min | formula top-1 .902 → ≥ .915; molecules over 512 candidates .768 → ≥ .80 |
| 2 | [Prior-only encoder](#2-prior-only-encoder-with-mist) with MIST (bit head and fingerprint loss removed) | none (CPU read of the formula-only screen) | prior-alone recall ≥ .712 / novel ≥ .590; blend matches probe 1 |
| 3 | [Out-of-fold MIST bits for the decoder](#3-out-of-fold-mist-bits-for-the-decoder) | 52 min + about 45 min | novel p̂ ≥ .0269 and p̂ ≥ .0483 with no peak tokens |
| 4 | [Joint fine-tune with soft formulas](#4-joint-fine-tune-with-soft-formulas) (the whiteboard) | 1-1.5 h (unprofiled) | novel p̂ ≥ experiment 3 + .003, else staged stays |
| 5 | [MIST as formula judge](#5-mist-as-formula-judge) | 25 min | formula top-1 ≥ .925, novel ≥ .90 |
| 6 | [Memory prior inside MIST](#6-memory-prior-inside-mist) | about 20 min | beats the fixed mean: recall .753, isomer RR .678 |
| 7 | [Multiplex formula labels](#7-multiplex-formula-labels) | 35 min + CPU cache | novel formula top-1 +.015 |

**First: experiment 1.** It has the strongest local evidence, costs one screen, changes one function, holds
whichever way the formula-only screen falls, and every later piece reads the formula (a wrong one drops MIST's
isomer RR from .53 to .11 on that molecule, [MIST](mist.md#verdict)). Step 0 and experiment 2 need no GPU and run
beside it.

## Decision tree on the formula-only screen

Reference `encoder-screen-512-gems-3p`, final epoch, 2,016 molecules: formula top-1 .902 (novel .873, relative
.929), top-5 .959, `val/retrieval` .0947, prior-alone bit recall .717 / .596 / .829. Paired standard error of
formula top-1 about .005. Read three things from the screen: formula top-1, `val/retrieval`, and prior-alone bit
recall (the probe of [screen convergence](screen-convergence.md#final-checkpoints-prior-and-head-apart); the logged
bit recall includes an untrained head).

| Formula top-1 | Prior-alone recall | Meaning | Queue |
|---|---|---|---|
| holds (within ±.010) | holds (≥ .712, novel ≥ .590) | The fingerprint loss does nothing the retrieval loss does not | Delete the bit head, gate and fingerprint loss (experiment 2). Run 1 on the formula-only config, then 3, 4 |
| holds | falls | The memory query was trained by the fingerprint loss through the differentiable prior | Keep BCE on the prior alone (no head: `knngrad-nohead` was level on found, [rankless night](../../validation/runs/rankless-night.md)). Then 1, 3 |
| rises (≥ +.010) | either | The fingerprint loss competed with the formula | As the first row, and 7 moves up: the formula head has headroom for data |
| falls (≤ −.010) | either | Either the fingerprint loss teaches composition, or the weights are wrong: with the fingerprint loss gone the total is .01 × formula + .025 × retrieval, a ratio tuned beside a loss of weight 1 | One control: the same screen with `trainer.formula_weight 1`. If it recovers, first row. If not, the bit loss stays as an auxiliary on the encoder and MIST still supplies the fingerprint; run 1 on the reference config |

Experiment 1, step 0 and experiment 3 do not depend on the outcome.

## Probes

Scripts and rows: `outputs/experiments/mist/blend-probe/` (`probe_blend.py`, `probe_noise.py`, `blend.parquet`,
`heldout_spectra.parquet`). Molecules: the kill test's (validation-300 outside MassSpecGym training, held out from
the MIST fine-tune), true formula, encoder probabilities from `kill-test/encoder.npz`
(`encoder-screen-512-gems-3p`). Precision and recall are over the top 64 bits, the decoder's tokens. Isomer RR as
in the kill test (about 30 mined same-formula candidates, cosine).

### Probe 1: blend of MIST and the encoder

[M+H]+, 140 molecules (77 novel, 63 relatives):

| Fingerprint | Recall ↑ all / novel / relative | Cosine ↑ | Isomer RR ↑ all / novel / relative |
|---|---|---|---|
| Encoder | .715 / .614 / .838 | .711 | .598 / .477 / .746 |
| MIST released | .690 / .640 / .751 | .687 | .625 / .560 / .705 |
| MIST fine-tuned | .731 / .675 / .800 | .740 | .692 / .601 / .802 |
| Mean of encoder and fine-tuned MIST | **.772 / .691 / .871** | **.765** | **.705** / .593 / **.842** |
| Top 64 of either (union) | .810 / .736 / .901 | | |

All ten adducts, fine-tuned MIST, 201 molecule × adduct rows, by MIST's weight in the average:

| MIST weight | Recall ↑ | Isomer RR ↑ all | novel (110) | relative .7-.9 (64) | relative ≥ .9 (27) |
|---|---|---|---|---|---|
| 0 (encoder) | .708 | .601 | .489 | .811 | .559 |
| .25 | .754 | .649 | .542 | .847 | .617 |
| .5 | .753 | .678 | .569 | .883 | .635 |
| .75 | .747 | .677 | .567 | .860 | .689 |
| 1 (MIST) | .710 | .640 | .551 | .770 | .695 |

- MIST alone, replacing the encoder's fingerprint, loses .04 recall on relatives; the average gains .03 on relatives
  and .06-.08 on novel molecules.
- Averaging logits, the maximum and the geometric mean are all behind the plain mean on cosine.
- By adduct, fine-tuned MIST isomer RR against the encoder: [M+H]+ .692 / .598; [M+Na]+ (26) .532 / .678, mean
  .653; [M-H]- (18) .399 / .416, mean .503. Sodium stays below the encoder, as before the fine-tune.

### Probe 2: MIST on its own training spectra

Per spectrum, [M+H]+, cosine of the predicted probabilities to the truth:

| Spectra | Released | Fine-tuned |
|---|---|---|
| Training, enveda-180 (1,500) | .576 | .774 |
| Training, other libraries (1,500) | .751 | .866 |
| Held out, relatives (158) | .742 | .844 |
| Held out, novel (175) | .615 | .615 |

The fine-tune adds nothing per spectrum on novel molecules (+.000 ± .011; pooled over a molecule's spectra, .638 →
.677) and +.10 on relatives. Its training spectra look like relatives. Random structure folds would therefore give
out-of-fold bits of the relatives' quality; folds that keep relatives together are needed to show the decoder the
novel regime.

A cap on fragment tokens reproduces the held-out quality on training spectra (1,500 training spectra, fine-tuned):

| Fragments kept at most | 10 | 6 | 4 | 3 | 2 | 1 | 0 |
|---|---|---|---|---|---|---|---|
| Cosine | .822 | .755 | .704 | .673 | .638 | .602 | .553 |

Two to four fragments match the held-out novel and average quality. This is missing evidence, not wrong evidence,
so it is the cheap stand-in for cross-fitting, usable inside live joint training.

### Probe 3: formula errors by candidate count

`encoder-screen-512-gems-3p`, final validation rows, candidates within 10 ppm from `candidate_formulas`:

| Candidates | Molecules | Median mass | Formula top-1 ↑ | Top-5 ↑ |
|---|---|---|---|---|
| ≤ 32 | 616 | 238 | .989 | 1.000 |
| 33-128 | 467 | 324 | .929 | .985 |
| 129-512 | 442 | 384 | .900 | .957 |
| 513-2,048 | 248 | 473 | .778 | .911 |
| 2,049-8,192 | 107 | 602 | .757 | .841 |
| > 8,192 | 136 | 861 | .757 | .868 |

24% of validation molecules (12% of all labelled structures) have more than 512 candidates and carry 114 of the
198 errors. The count and the difficulty rise together, so the split does not prove the sampling is the cause; the
drop between 129-512 (.900) and 513-2,048 (.778) at a 90 Da difference is what points at it.

## Experiments

### 0. Blend read (no training)

- **Hypothesis.** The fingerprint gain of probe 1 carries to the real candidate lists and the scorer.
- **Change.** In the validation inference, the fingerprint probabilities become the mean of the encoder's and
  fine-tuned MIST's (MIST under the top-1 formula); rebuild the candidate tables, refit the pre-ranker and the
  linear scorer, 5-fold as today. Sodium rows keep the encoder alone if the fine-tune readout confirms probe 1.
- **Readout.** Board-like MRR, class-2 novel undocumented rows, fingerprint-list recall at 25 and 100.
  Go at board-like +.010. It is also the bar every trained blend must beat.
- **Replaces.** Nothing yet; it prices experiment 2.
- **Risk.** GLACIER already reorders the top 25 (fine-tuned .713 on the same molecules), so part of the isomer gain
  overlaps; the part that does not is the truth reaching the top 25.

### 1. Full-list formula loss

- **Hypothesis.** The softmax over the truth plus 512 random candidates never shows the head its near misses on
  heavy molecules; a softmax over the whole list does, and the score is closed form, so the cost is small.
- **Evidence.** Probe 3; top-5 on those molecules is .84-.91, so the truth is near the top and loses to neighbours
  the loss rarely sampled; `clean-fade2k3-noknn-e5` shows formula ranking moves with what the head is given (87.3%
  against 90.5%).
- **Change.** `MoleculeDataset.formula_choices` (`data/dataset.py`) returns every candidate;
  `MAX_FORMULA_CANDIDATES` is deleted. Cache only lists up to 512 in `formula_cache` (38k × 10 counts for each
  heavy formula would not fit) and enumerate the rest per call. Add the 2 ppm mass-error term to the training
  score, as `modular.formulas.candidate_scores` and inference do. Profile the collate before launching.
- **Data, cost, readout.** The reference screen or its formula-only twin, 5 epochs, about 35 minutes. Formula top-1
  .902 → ≥ .915, molecules over 512 candidates .768 → ≥ .80 (16 more of 491), no bucket under 512 down by more
  than .005, steps per second within 10%.
- **Replaces.** The random draw and its constant.
- **Risks.** The diagonal Gaussian may be the limit (it cannot hold two correlated alternatives); then experiment 5
  is the fix, not more negatives. Batch memory on the heaviest buckets.

### 2. Prior-only encoder with MIST

- **Hypothesis.** With MIST as the spectrum reader, the encoder needs only the formula head and the memory query;
  the fingerprint is mean(MIST, kNN prior).
- **Evidence.** Prior alone equals the full readout within .003 bit recall; 86% of the 64 chosen bits are the
  prior's own; probe 1.
- **Change.** After the formula-only screen: no training. Read mean(MIST, prior of the formula-only screen) with
  `probe_blend.py`. If it holds, delete `encoder.predictor`'s head term, the gate and `trainer.fingerprint_weight`;
  the bit embedding and strength stay as the decoder's token table.
- **Readout.** Prior-alone recall ≥ .712 (novel ≥ .590); the blend within .005 of probe 1's rows.
- **Replaces.** The bit head, the gate, the fingerprint loss.
- **Risk.** The fine-tune stage used the decoder's loss through peak tokens to train the encoder (`ft-nopeak-h`,
  bit quality −.010); with no bits from the encoder that path has nothing left to improve, but class-1 retrieval
  embeddings should be checked with `probe_same_molecule.py`.

### 3. Out-of-fold MIST bits for the decoder

- **Hypothesis.** The decoder's gap (found 48.5% with true bits, 13.4% with predicted ones, 22.9% with false tokens
  silenced, [rankless night](../../validation/runs/rankless-night.md)) is a condition mismatch that honest
  predicted bits in training close; simulated noise did not (`simencoder`, level,
  [bit pretraining](../../validation/runs/bit-pretraining.md)) because it was not the predictor's real error.
- **Evidence.** Probe 2: live MIST outputs on training molecules are .16-.25 cosine better than on novel ones.
- **Change.** `finetune_mist.py` four times, each without one fold of structures; folds by generic Murcko scaffold
  so relatives stay together. Predict each fold with the model that did not see it and save the pooled
  probabilities' top 64 per structure (about 60 MB). Fine-tune `pretrain-full-t512-cool/decoder.pt` with
  `pretraining_losses` on the labelled structures, `batch["fingerprints"]` the out-of-fold probabilities (so the
  strength slope trains), true formula. No encoder, no peak tokens, no teacher fade.
- **Cost.** 4 × 13 minutes, 2 minutes of prediction, a decoder fine-tune of about 45 minutes (to profile).
- **Readout.** Check first that out-of-fold cosine on training molecules is .62-.72. Then validation molecules,
  MIST bits from the full fine-tune, true formula, 16 samples, paired by molecule against `ft-wide512-qk-lr2-h`
  (p̂ .0483, novel .0269, found .169): go if novel p̂ and p̂ are at least level, since this decoder has no peak
  tokens; strong go at novel p̂ +.005.
- **Replaces.** The teacher fade and the live encoder-bits path in fine-tuning.
- **Risks.** Earlier decoder-side token changes did not move p̂ ([gate night](../../validation/runs/gate-night-2026-11-09.md));
  fold models at three quarters of the data are a little weaker than the final one, which errs on the safe side.

### 4. Joint fine-tune with soft formulas

The build in [Modular joint pipeline](../../validation/runs/modular-pipeline/INDEX.md). Recommendations for its first run:

- **No schedule from true to predicted formulas.** The decoder's atoms are the truth's, so a list without the truth
  teaches nothing usable; the build's list (truth plus the encoder's three best others, weights from the encoder
  from step 0) is already the predicted condition wherever it matters. Scheduled sampling is not needed.
- **Soft weights matter at inference more than in training.** Their value is marginalising over the top formulas
  when the first is wrong; read that first with `evaluate_joint_pipeline.py --released` (mixture over 4 against
  top-1), before any training.
- **Fragment cap on the decoder branch.** Each step, MIST's input to the decoder keeps k ~ U{1..10} fragments
  (probe 2), while MIST's own fingerprint loss sees the full annotation. Without it the decoder trains on
  relative-quality bits.
- **One ablation only:** the decoder loss stopped before MIST. If stopping it is level, MIST stays frozen and the
  staged pipeline of experiment 3 is the simpler winner.
- **Bar.** Novel p̂ ≥ experiment 3 + .003 on the same molecules; MIST's held-out cosine not below the fine-tune's
  (.724 per spectrum on [M+H]+); formula top-1 not below the screen's.
- **Replaces.** The three-stage fine-tune.
- **Risks.** Memorisation of training structures by MIST under the decoder loss; training weights have no kNN
  votes while evaluation has them, so mixtures are sharper at evaluation.

### 5. MIST as formula judge

> **Status 2026-11-14:** queued (`queue-research.d/50-mist-formula-judge.sh`); see [formula screens](../../validation/runs/formula-screens.md).

- **Hypothesis.** MIST reads a spectrum annotated under a formula; a wrong formula explains fewer peaks, so one
  linear head on its precursor token can score the formula, and the mixture weight becomes the encoder's score plus
  that logit. It reranks the encoder's top candidates (the truth is in the top 5 for 96%; top 4 unmeasured).
- **Evidence.** Top-5 .959 against top-1 .902; the true formula explains 73% of intensity, a typical wrong one 55%,
  worth +.008 to +.015 as a fixed feature at 80.7% ([untried ideas](../../backlog/untried-ideas.md#formula)).
  MIST-CF was closed on released weights and long lists ([MIST-CF](mist-cf.md)); this is fine-tuned, on our lists,
  over 4 candidates.
- **Change.** In `finetune_mist.py`, each spectrum also runs under one wrong candidate from the joint cache
  (`joint-annotations`); cross-entropy on the head; in `JointModel.forward` the head's logit joins
  `candidate_scores`.
- **Cost, readout.** About 25 minutes (twice the forward). Formula top-1 ≥ .925 (novel ≥ .90) on the 2,016
  validation molecules. If it also holds without votes (≥ .90), the formula step no longer needs the memory.
- **Replaces.** Possibly the kNN votes.
- **Risk.** Overlaps experiment 1 if the errors are sampling; run after it.

### 6. Memory prior inside MIST

> **Status 2026-11-14:** queued before step 0 was read (`queue-research.d/60-mist-memory-offset.sh`); see [formula screens](../../validation/runs/formula-screens.md).

- **Hypothesis.** MIST given the prior learns what to add to it, as our bit head was meant to.
- **Evidence against a large gain.** The flat blend weight of probe 1.
- **Change.** Cache each training spectrum's 32 neighbours with its own structure excluded; MIST's output becomes
  sigmoid(MIST logit + a × prior logit + b), a and b learned per adduct, in the fine-tune.
- **Cost, readout.** An encoder pass over the training spectra (unprofiled, minutes) and a 13-minute fine-tune. Bar: the fixed mean of probe 1 (recall .753,
  isomer RR .678 over all adducts; novel RR .569). Run only if step 0 pays on the board-like metric.
- **Risk.** In-sample trust of the prior, the stage-4a failure ([audit](stage4-4a-audit.md)).

### 7. Multiplex formula labels

> **Status 2026-11-14:** not built; Multiplex not downloaded.

- **Hypothesis.** Multiplex's weakness is positional labels; its formulas are exact, which is all a formula-only
  encoder trains on. 270,901 spectra of 82,996 structures, 80,207 new to us, all test positive adducts
  ([external spectra](../external-spectra.md#multiplex-synthesis-library)).
- **Change.** Download (547 MB), filter ¹³C-labelled reagents, build a spectra cache with formula labels only, mix
  into the formula-only screen with the retrieval loss masked on those rows.
- **Readout.** Novel formula top-1 .873 → ≥ .888; the over-512 buckets.
- **Risks.** Orbitrap positive only and narrow chemistry (conjugates); labelled-spectra pretraining gave nothing
  (data fix B3) and data size is the last lever. Only after 1, and only if the screen says the head has headroom.
  MSnLib MS2 is already in training (`pluskal_ms2`).

## What the scorer and retrieval features become

| Consumer today | With mean(MIST, prior) |
|---|---|
| Fingerprint list: pool cosine within ±10 ppm (`inference/retrieval.py`) | Same code, new probabilities. Cosine is scale-free, so MIST's uncalibrated sigmoids are fine |
| Pre-ranker and scorer likelihood terms (`log_odds`, `log_rest`, on-bit log p, Bernoulli) | Need calibrated probabilities: MIST trains on a cosine loss and thresholds at .19. Fit one scale and offset on MIST's logits on held-out molecules before averaging, then refit both rankers |
| Scorer fit | Unchanged: 5-fold on validation tables. MIST's hold-out (`held_out.parquet`) contains fold-0 validation, so the tables stay honest |
| Spectral list and analogue features | Unchanged: they read the memory embeddings, which the retrieval loss keeps training |
| GLACIER rerank | Unchanged |
| De novo tokens | Top 64 of the blended probabilities (experiments 3 and 4) |
| Formula for MIST at inference | The top-1 of the encoder, or the mixture over the top 4; for class-2 candidates the candidate's own formula is available and is right 97.9% of the time for the shortlist leader |

## Literature, from memory, not re-read

- MSNovelist trained its decoder on fingerprints with the predictor's cross-validated error statistics, the
  precedent for experiment 3.
- DiffMS pretrains the decoder on exact fingerprints and the MIST encoder on fingerprint prediction, then
  fine-tunes both end to end with the true formula, the precedent for experiment 4; it reports both pretrainings
  as necessary.
- Scheduled sampling is the standard answer to teacher-forcing mismatch; it does not apply here for the reason in
  experiment 4.
