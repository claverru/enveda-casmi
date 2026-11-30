# Encoder fingerprint losses and bit dependence, 2026-11-23

Research for the [encoder overnight queue](../../validation/runs/encoder-roles-queue.md): which fingerprint loss would serve
class 2 (isomer ranking) better, and which bit-bit mechanism differs in kind from the closed attention head. Read-only
on code; CPU probes on files already on disk (4 threads, nice 19); nothing trained. Scripts in
`outputs/experiments/encoder-fingerprint-losses/` (`p1`-`p8`; `p5b` and `p7b` replace `p5` and `p7`; folder arguments
point at the saved `m.npy`, `C.npy`, `excl.npy`, `B140.pkl` beside them). Code at `cedd832` plus working changes as of
23:00 (detector removed, formula FiLM and `fingerprint_loss: set` being added by the Encoder session).

Tags: **[probe]** measured here, **[local]** repository docs or code, **[est.]** my estimate, **[memory]** literature
recalled, not re-read.

Data and limits: **val-140** is 140 `validation-300` [M+H]+ molecules (77 novel) with the 11-15
`encoder-screen-512-gems-3p` and MIST `finetune-all-adducts-66k` probabilities (`fingerprint-gap-probes/66k/bits.npz`)
and 31 mined candidates each (`forward-models/validation-300/candidates.parquet`); its encoder isomer RR .598
reproduces `isomer-readout-*/summary.json`. **base-2008** is 2,008 old fold-0 molecules (924 novel) with the 11-08
`encoder-screen-base` logits, prior and spectrum term (`outputs/analysis/novel-signal/base`), joined by fingerprint
(its ids predate `structures-v2`), with labelled same-formula structures as isomer lists (1,155 molecules with ≥ 3).
Training statistics use 50k-80k `roles-v1` training-role structures. The current pick (`encoder-screen-roles-2e-4`
epoch 7 + cooldown) has no per-bit dump or isomer read; both older encoders are prior-dominated like it.

**Predates the 2026-11-24 fixes.** These validation reads used query rows whose adduct correction carried the
truth's mass ([data rules](../../data/data-rules.md#rules); the encoder decision in progress:
[encoder overnight queue](../../validation/runs/encoder-roles-queue.md)), so formula and retrieval reads may be inflated; the numbers are kept as read.

## Verdict

- **The fingerprint loss reaches only the part of the prediction that barely matters.** `neighbour_prior` builds the
  prior from `memory.search` under `no_grad`. The query is trained only by `retrieval_loss`, a Tanimoto-softmax
  target (T .05); still so after the 23:00 edits [local]. So the fingerprint BCE reaches the head and, through it,
  the trunk, but never the neighbour weights. That head changes bit recall by −.003 to +.001 ([screen convergence](../encoder/screen-convergence.md#final-checkpoints-prior-and-head-apart))
  and isomer RR by +.007 (base-2008: final .589, prior alone .582, the head's own reading .273) [probe].
- **Isomer RR is limited by correlated errors, not by the per-bit error rate.** Within the top 64 the encoder ranks
  true bits above false ones at AUC .852 [probe]. Give a simulated verifier the same AUC .85 but independent
  per-bit errors: clamping verified bits up and rejected ones down lifts isomer RR from .598 to .777-.792 (novel
  .477 → .68-.71; three seeds). The same transform using the encoder's own confidence lowers it to .537-.582. The encoder's wrong bits come
  as one neighbour's whole substructure, so a same-formula isomer carrying that substructure wins.
- **The evidence on that point.** When the truth is beaten, its own bits (18-20 a molecule) average p .07-.08, while
  the beater's own bits average .20-.44. A labelled (training) structure is the encoder's beater in 18 of 73
  beaten molecules against a 2.1% candidate share; MIST, which has no memory, 8 of 57 [probe]. So neighbour copying
  adds to a bias both predictors share.
- **Calibration, scoring and counts are not the lever.** On isomer RR, cosine .598, Bernoulli likelihood .591 and
  soft Tanimoto .600 are level. Scaling the logits by .5 gives +.016 and sharpening loses. None of the 4.2k
  candidates ties the truth's binary fingerprint, so count fingerprints separate nothing [probe].
- **A memory-free predictor ranks isomers much better at the same bit recall.** MIST against the encoder, paired on
  val-140: isomer RR +.106 ± .033 (novel +.139 ± .047). This holds with MIST's predicted formula too (+.107), and
  bit recall is .726 against .715. MIST also carries half the false mass (10.9 against 21.8). Adding the encoder to
  MIST does not help novel isomers (MIST weight 1: .605; .5: .570) [probe].
  Its set loss (cosine + .1 soft Tanimoto) may contribute, but MIST's own loss variants moved RR by .03 or less
  [local], so the reader and the absence of neighbour copying are the likelier cause [est.].
- **Pairwise bit structure is already respected, so coupling bits has almost no ceiling.** Only 0.4% of missed true
  bits have a strong implier (P(i|j) ≥ .8, lift ≥ 3) among the correct top-64 bits; implication violations are
  0.02-0.13 and exclusive pairs 0.2-0.4 a molecule (truths .12) [probe].
- **Higher-order dependence exists but needs verified bits.** Given only the correct top-64 bits, a fingerprint-kNN
  completion puts 3.4 missed bits in the next 16 (encoder 1.5; novel base-2008). Given all top-64 bits it puts 0.85,
  and given the confident ones (p ≥ .9, precision .95) 0.53. The decoder already does this completion
  ([radius oracle](../../validation/runs/modular-pipeline/overnight-frozen-encoder.md#0b-radius-split-oracle-on-joint-finetune-2026-11-15-1210-1221-radius-0-1-carries-the-gap)).
- **So the designs that pay decorrelate errors.** Coupling bits more tightly makes errors more coherent, which fits
  the attention head's +.008 recall with no isomer gain. Reshaping the retrieval target to favour
  isomer-discriminating neighbours was probed and does not help (RR +.003 / −.017, design 3).

## Measurements

| val-140, [M+H]+ (all / novel) [probe] | Encoder (11-15) | MIST 66k |
|---|---|---|
| Isomer RR ↑ by cosine | .598 / .477 | .694 / .605 |
| Bit recall in the top 64 ↑ | .715 / .614 | .726 / .662 |
| Truth beaten by its top candidate ↓ | .521 / .662 | .407 / .519 |
| Beater is a labelled structure (share of candidates .021 / .007) | .247 / .118 | .140 / .050 |
| False mass Σp off the truth ↓ | 21.8 / 25.7 | 10.9 / 13.3 |
| Bits at p .1-.6 per molecule | 44.2 / 52.9 | 21.9 / 26.1 |
| When beaten: p of truth-only / beater-only / shared bits | .080 / .274 / .681 | .084 / .309 / .774 |

| Verifier on the encoder's top 64 (val-140) [probe] | Precision of kept bits | Isomer RR ↑ all / novel |
|---|---|---|
| None (encoder as is) | n/a | .598 / .477 |
| Encoder's own p ≥ .3 / .5 / .7 (token AUC .852) | .738 / .843 / .913 | .582 / .547 / .537 (novel .452 / .394 / .385) |
| Simulated, independent errors, AUC .85 / .90 / .95 (3 seeds) | .76-.77 / .82 / .88 | .777-.792 / .822-.835 / .859-.888 (novel .68-.71 / .75-.76 / .80-.84) |
| base-2008: head's own reading as verifier, p ≥ .5 (AUC .673; novel .718) | n/a | .386 (final .589) |
| base-2008: extra weight on the spectrum term, +.5 / +1 | n/a | .592 / .595 |

**Training fingerprints** (50k structures) [probe]: 723 bits at frequency ≥ 1%, 46.5 on-bits a structure; a
frequent bit's best partner explains a median 31% of its entropy; 193 strict implications (P ≥ .95, lift ≥ 2, 64
bits) and 691 exclusions; not low-rank (100 principal components 47% of variance, 500 72%).

**Retrieval target**: see [Question 1, design 3](#question-1-losses-ranked) (`p5b_target_labelled.py`).

## Already tried, do not repeat

| Idea | Result | Source |
|---|---|---|
| Focal, ASL, listwise over bits (frozen-feature CPU proxy) | Top-64 precision .315 / .307 / .336 against BCE .347 | [light encoder ideas](../encoder/light-encoder-ideas.md#ruled-out-or-deprioritised-by-measurement) |
| Rare-weighted BCE, rare-cal, lift offsets | Only per-bit offsets of the head; novel p̂ lost | [rare recall](../encoder/rare-recall.md), [novel bit misses](../encoder/novel-bit-misses.md) |
| Size-normalised bit loss (`sizenorm`) | −.001 precision, more timid | [encoder screen](../../validation/runs/encoder-screen.md) |
| Bit contrast on the token head (`contrast2`, `hardrivals`) | Precision −.02 | [token-head contrast](../encoder/token-head-contrast.md) |
| Isomer likelihood on the fingerprint (weight .1, learned temperature) | Recall −.079 → −.123, false strength .61 | [simulated fragments](../../validation/runs/simulated-fragments.md#isomer-likelihood-objective) |
| Isomer contrastive MIST, rank-loss MIST, radius-weighted MIST | RR +.006 / novel −.014; +.007; closed | [rejection audit](2026-11-16-rejection-audit.md) |
| Post-hoc temperature, prior weight at inference, learned prior gate | Wrong direction or loses everywhere | [false strength](../encoder/false-strength.md), [simulated fragments](../../validation/runs/simulated-fragments.md#prior-and-identity-variants-on-the-stages-weights) |
| Bit attention (top-256 detector, K 512, grouped queries), bit refiner v1 | Recall +.008, isomer +.007 then joint −.016 found; refiner radius 2 up, found −.002 | [attention head](../../validation/runs/encoder-attention-head.md), [MIST fine-tune](../../validation/runs/mist-finetune/objectives.md#refiner-v1-result-and-v2-built-not-queued) |
| Peak-level substructure targets | Bit recall +.002, novel −.001, true mass +.022 (no isomer read written) | `encoder-screen-512-gems-3p-peak-targets` metrics |
| Unfolded or bigger fingerprints, radius-2 work | Stopped | [fingerprint gaps](2026-11-15-fingerprint-gaps.md) |

## Question 1: losses, ranked

Each design: change, gradient path, evidence, expected size [est.], screen test, and what justifies stage 3 or the
joint (reads in [screen and reads](#screen-and-reads)).

**1. A separate listwise isomer score (stop-gradient into the fingerprint).**
- **Change.** `IsomerScore`: own LayerNorm and `Linear(dim, 4096)` g on the pooled peak features; score
  s_k = 20·cos(p.detach(), c_k) + ⟨c_k, g⟩ / √|c_k|; truth-first listwise cross-entropy (`chosen_nll`) over
  role-table isomer lists, weight .05, L2 on g. Its RR replaces `fingerprint_reciprocal` in the one-model ranker.
- **Path.** g and the trunk; tokens, prior and fingerprint untouched by construction. Every failed isomer term put
  the gradient on the fingerprint itself (table above).
- **Evidence.** It targets the measured failure: truth-only bits at p .07 against the beater's .20-.44, errors
  correlated by neighbour. Against: the head's own isomer RR is .273, and the one-model ranker may already learn this
  from the encoder tokens.
- **Data.** `probe-isomer-negatives-20k` now holds 3,671 hold-out structures, so training lists must be re-mined on
  the training role (`mine_isomer_negatives.py`, about 50k structures, [est.] a few CPU hours). Validation lists
  cover 955 of the screen's 2,148 structures; mine the rest with `--split validation`.
- **Expected:** +.01 to +.03 novel isomer RR on the score, bits level. **Screen:** read the score's novel RR against
  `fingerprint_reciprocal`'s on the same lists. **Justifies the next stage:** the score's RR above the fingerprint's
  with bit recall and true mass level; then the ranker's fold-0 class 2 with the score as its feature.

**2. The set loss (run 3 of the queue), read with the right expectation.**
- **Path.** Cosine + .1 soft Tanimoto on the final logits reaches head and trunk, not the neighbour weights.
- **Expected:** isomer RR within ±.01. Watch true and false strength: the decoder tokens and the MIST blend read the
  probabilities. MIST's +.106 is not evidence for the loss, because MIST's own loss variants moved RR by .03 or less.
- **Screen:** run 3 against run 1; next stage on novel isomer RR up, true mass and false strength not worse.
- **If level,** rerun it with the differentiable prior: scores recomputed with gradient through `memory.scores`, as
  `knngrad` did on 11-08, with the retrieval loss kept. That is the only path by which a set loss reaches the
  neighbour weights. Same screen and read.

**3. Isomer-discriminative retrieval target: probed, not recommended.**
- **Change.** In `retrieval_loss`, target `softmax((Tanimoto + DT)/(2·.05))`. DT is the neighbour Tanimoto weighted
  by w = 4m(1 − m) over the truth's labelled training-role same-formula structures (truth left out).
- **Path.** Through the query, so it moves the prior.
- **Probe, in that exact form** (900 training structures with ≥ 2 labelled isomers, RR on their mined lists, oracle
  query) [probe]:
  - 256 Tanimoto-nearest as the fetched set: RR .906 → .909, bit recall .896 → .865.
  - 256 drawn from the 4,096 nearest: RR .823 → .806, recall .756 → .721.
  - It helps only with close relatives (nearest ≥ .7, top set: +.022 ± .009) and hurts below .5 (−.024 ± .008).
- The first, circular form (w from the scored lists themselves) had shown +.024; it is withdrawn.
- **If run anyway:** keep `val/timstof_retrieval` (this loss) on the Tanimoto target, and restrict groups to the
  training role (the memory's table holds hold-out structures).

Closed by this probe: focal and asymmetric variants (per-bit offsets of the head only); calibration
(scoring-agnostic, sharpening loses). Count targets show no oracle-level isomer gain (no binary ties among 4.2k
candidates); not tested for the decoder.

## Question 2: mechanisms different in kind, ranked

**Ceiling.** Mechanisms that only couple predicted bits have a ceiling near zero (pairwise at most 0.2 bits a
molecule; higher-order completion worse than the encoder without verified inputs). What pays is per-bit evidence
that does not come from the neighbours.

**1. Neighbour-independent per-bit evidence fused as a product of experts.**
- **Change.** A second bit reader trained with the marginal in place of the prior on every row (own BCE, no bit
  self-attention, MIST-style formula-annotated peak tokens), fused as prior logit + α·(own − marginal logit).
- **Evidence.** Independence is the point. At AUC .85, independent errors take RR from .598 to .777-.792 in
  simulation, against .537-.582 for the encoder's own confidence (matched transform, three seeds) [probe]. But
  today's head reading has AUC .67-.72 and adds +.006 at α = 1. In the joint model MIST plays this role, and it
  does not raise novel isomers at a .5 blend.
- **Screen:** the reader's AUC within the top 64 and the fused novel isomer RR against run 1. **Next stage:** reader
  AUC ≥ .8 and fused RR up. Expected ≤ +.01 until a reader gets there.

**2. Formula-budget structured output over radius-0 and radius-1 environment counts.**
- **Change.** A count head over the 50 radius-0 and common radius-1 environments (unfolded `envs.py` classes),
  constrained so radius-0 counts per element equal the formula's atom counts and radius-1 counts per centre equal
  the radius-0 counts (Sinkhorn on the budget); radius-0/1 bits follow from the counts.
- **Why different.** Environments compete for atoms, so a neighbour's extra substructure must displace something;
  today only element presence is used (element-absent bits carry .02-.04 of the false mass,
  [false strength](../encoder/false-strength.md)). Not measured: the share of false radius-0/1 bits the budget
  removes; measure it on val-140 with the true formula before building.
- **Screen:** novel radius-1 recall and isomer RR against run 1. **Joint:** both up (radius 0-1 is 79% of the gap).

**3. Verify, then complete (iterative refinement).**
Re-query the fingerprint table with the bits a verifier keeps and blend in the completion. Simulated next-16 hits against the encoder's 2.01: 2.23-2.30 at verifier AUC .85, 2.47-2.53 at
  .90, 2.82-2.89 at .95. It needs design 1's reader, and the decoder already completes from correct radius 0-1
  bits; read it inference-only (radius-1 recall, RR) after design 1 passes. Last.

Closed by measurement: learned pairwise or low-rank potentials, mean-field over co-occurrence, prototype
dictionaries (fingerprints are not low-rank), and bit self-attention.

## Screen and reads

- **Screen.** The 5-epoch encoder-only screen (`train.py --validation.subset encoder --validation.molecules 100000
  --trainer.encoder-only --trainer.learning-rate 0.0002`, from `pre-512-gems-3p-cool`) at a constant 2e-4, with
  the stop rule of the [queue](../../validation/runs/encoder-roles-queue.md). The control is run 1
  (`encoder-screen-roles-nodetector`). `encoder-screen-roles-2e-4` predates the detector removal.
- **Deciding read.** Novel `val/isomer_rr` on read-fold lists, paired by structure (being added in `lightning.py`);
  guards true mass, formula top-1, timsTOF retrieval, false strength. Bit recall is reported, not decided on: it
  misled in both directions ([rejection audit](2026-11-16-rejection-audit.md)).
- **To stage 3 or joint.** Per design above; the is decided by novel p̂, p̂ and true mass at 2,016 × 16; no class-2 loss may be traded for class 3.

## Literature (second)

MIST trains with cosine and soft Tanimoto [memory]; De Waele (MassSpecGym) found focal raises retrieval hit rate and
lowers Tanimoto, IoU the reverse ([light encoder ideas](../encoder/light-encoder-ideas.md)). CSI:FingerID-style
reliability-weighted likelihoods [memory] are level here (.591 against cosine .598) because errors are correlated.
REALM trains its query by the retrieved set's usefulness [memory]; design 3 tried that with isomer separation and
failed on the probe.
