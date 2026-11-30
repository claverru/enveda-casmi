# Fingerprint prediction gaps, 2026-11-15

Research: local docs, CPU probes on files on disk (4 threads, nice 19), literature and public notebooks, and one
queued GPU inference job (the radius-split oracle). Nothing trained, nothing submitted. Code revision `10a24e2` plus working changes. Probes and their outputs:
`outputs/experiments/mist/fingerprint-gap-probes/` (`bits_ck.py` MIST bits per checkpoint, `envs.py` unfolded Morgan
environment counts, `recall.py` / `cut.py` / `nn.py` recall by environment, `post.py` / `verify.py` / `posterior.py`
decoder-sample posteriors, `reserve.py` reserved radius 0-1 token slots, `ident.py` isomer identity by radius; run from the repository root with the probe folder as argument).
Builds on the [MIST bottleneck review](2026-11-15-mist-bottleneck.md) and the
[oracle ladder](../../validation/runs/modular-pipeline/overnight-frozen-encoder.md#0-oracle-ladder-and-sample-curve-on-joint-finetune-2329-2357-missing-bits-dominate).
The fingerprint-level metric for every experiment below is the isomer reciprocal rank (`probe_mist_isomers.py`,
`probe_identity.py`; bars in [encoder identity objective](../encoder/encoder-identity-objective.md) and
[MIST fine-tune](../../validation/runs/mist-finetune/INDEX.md)), with recall of true bits in the top 64 by radius as the diagnostic.

## Verdict

- **The decoder needs radius 0-1 bits, not radius-2 bits.** Radius-split oracle on `joint-finetune` (480 × 16):
  true radius 0-1 bits at 1 lift found@16 .287 → .542 (novel .248 → .597), true radius-2 bits only to .358 (novel
  .332), all true bits .610. Radius 0-1 carries 79% of the gap (novel 78%) although radius 2 is two thirds of the
  novel misses: given right radius 0-1 bits and the formula, the decoder fills in radius 2 itself. The fingerprint
  metric that matters is novel radius-1 recall (.753 in the top 64; missed bits at median rank 173, so token
  selection cannot fix it).
- **Both predictors return the fingerprint of the molecule's training neighbourhood.** On novel molecules, a
  radius-1 environment carried by at least 100 training structures is recalled .92 of the time when most of the ten
  nearest training structures have it, and .29 when none do (radius 2: .78 against .18). MIST, which has no kNN
  memory, has the same profile as our encoder. 60% of novel radius-1 and radius-2 misses are bits that at most 30%
  of the ten nearest training structures share; radius-1 misses are almost all common environments (311 of 353 seen
  in ≥ 100 training structures).
- **Rarity, hashing, training length and the random simulated set do not explain it.** Within a frequency band,
  recall does not depend on how many environments share the folded bit. The 66k-step and simulated-COCONUT MIST
  checkpoints leave novel recall where the 22k checkpoint had it (radius 1 .742 / .743 against .753, radius 2
  .416 / .419 against .411); simulation moved only the 20 radius-2 bits it flooded (MIST .10 → .70).
- **A sample posterior helps the fingerprint a little, mostly on radius 2.** Mixing a quarter of the GLACIER-weighted
  fingerprint of the 256 decoder samples into the input: novel radius-2 recall .411 → .494, radius 1 .753 → .770,
  novel isomer RR .581 → .608 (truth removed from the samples: .456, .766, .596). Count weights give most of it
  (.462, .769, .605). It passes its bar, but by the oracle it is worth about +.01 to +.02 found.
- **So the gap is radius-1 evidence.** A per-bit predictor trained on 240k structures emits the radius-1 environments
  its neighbourhood carries. Levers: more evidence per molecule, judged on radius-1 recall (1, running as
  `93a2`-`93a4`); a radius 0-1 weighted objective (2); the propose-verify-recondition round (3, small, cheap).
- **Stop:** radius-2 work of any kind (environment-targeted simulation, unhashed or bigger fingerprints, rare-bit
  weighting), longer or rank-loss MIST fine-tunes, untargeted simulated sets, candidate-reading scorers as a
  fingerprint replacement, embedding targets for the decoder, more spectrum pretraining.

## 1. Evidence

### What the neighbourhood decides

140 [M+H]+ validation-300 molecules outside MassSpecGym training (77 novel, nearest training Tanimoto < .7), true
formula, MIST pooled over the molecule's spectra, the screen encoder's bits (`next-probes/bits.npz`); "mean" is the
blend the joint pipeline feeds the decoder, here with the 66k MIST. Neighbour share: fraction of the ten nearest
training structures (true-fingerprint Tanimoto, 242k structures) that carry the bit. Recall in the top 64 ↑:

| Novel, environment in ≥ 100 training structures | Neighbour share 0 | ≤ .3 | .3-.7 | > .7 |
|---|---|---|---|---|
| Radius 1, mean (bits) | .290 (93) | .590 (249) | .724 (330) | .919 (641) |
| Radius 1, MIST alone | .333 | .590 | .727 | .885 |
| Radius 2, mean (bits) | .179 (78) | .437 (183) | .519 (243) | .775 (311) |
| Radius 2, MIST alone | .167 | .421 | .527 | .746 |

Environments in fewer than 100 training structures, radius 2: .006 / .157 / .255 / .483 over the same bands. Of the
1,109 novel radius-1 and radius-2 misses, 321 have neighbour share 0 and 341 share ≤ .3.

### Rarity, collisions and the simulated set

Unfolded Morgan environments (`envs.py`): 50 radius-0, 5,372 radius-1 and 122,580 radius-2 environments in the 242k
training structures, about 30 radius-2 environments a folded bit.

| Novel radius-2 true bits, by training structures with the environment | 0 | 1-9 | 10-99 | 100-999 | ≥ 1,000 |
|---|---|---|---|---|---|
| Bits | 87 | 115 | 277 | 428 | 387 |
| Recall ↑, mean with 22k / 66k / simulated-COCONUT MIST | .023 / .000 / .023 | .130 / .130 / .122 | .227 / .224 / .264 | .470 / .493 / .477 | .649 / .646 / .643 |
| Relatives' recall ↑, 66k mean | .000 | .293 | .534 | .809 | .898 |

- Novel misses of the 66k mean: 1,131. Radius 2 below 100 structures 402, radius 1 below 100 structures 42; radius 2
  at 100 or more 354, radius 1 at 100 or more 311, radius 0 22.
- Within one frequency band the share of the bit's training positives that come from the molecule's own environment
  changes little (radius 2, 100-999: .53 / .45 / .43 at shares .1-.5 / < .1 / > .5). Hash collisions are not the
  problem; a 16k or unfolded radius-2 target would not fix recall.
- Relatives recall frequent environments .898, novel molecules .646: the same environment, a different
  neighbourhood.

### Decoder samples as a fingerprint

`post.py`, the same 140 molecules, `joint-finetune` 256 samples (`joint-novo/samples/novo-256.parquet`):

| Top-64 recall ↑, novel | Radius 0 | Radius 1 | Radius 2 |
|---|---|---|---|
| Input blend (22k MIST) | .969 | .753 | .411 |
| Sample counts | .964 | .726 | .444 |
| Sample counts, truth removed | .963 | .707 | .401 |
| Truth not among the samples: input / samples | .956 / .943 | .684 / .616 | .328 / .264 |

`verify.py`, the 480 oracle-ladder molecules, `ranked-1024` lists with the cross-fitted rerank `score` of
[inference-time scaling](../../validation/runs/modular-pipeline/overnight-frozen-encoder.md#inference-time-scaling) (`probe_joint_scaled_rerank.py`:
listwise softmax over the fine-tuned GLACIER's five match statistics against the measured spectra, log sample share
and 1 / count rank, 5-fold by molecule), truth removed, recall averaged per molecule:

| Novel (219), top-64 recall ↑ | Radius 1 | Radius 2 |
|---|---|---|
| Sample counts | .698 | .359 |
| Softmax of the rerank score | .719 | **.427** |
| Softmax of score / 3 | .721 | .392 |
| Best-scored sample only | .554 | .305 |

The decoder's own sampling distribution is as neighbourhood-bound as the predictors. A score that reads the spectrum
against each sample moves radius-2 recall by +.07; a single best sample loses, a posterior over many gains.

### How much each radius identifies

`ident.py`, validation-300, 30 mined nearest isomers a molecule: the truth's unfolded radius ≤ 1 environment set is
unique among its isomers for 83.7% of molecules (counts: 83.7%), radius ≤ 2 for 99.3%. Radius-1 environments carry
most of the identity against near isomers, and they are the radius predictors get .75 of (.92 when the neighbourhood
has them).

### Instruments and inputs

- The test instrument is the training majority: enveda-180 (timsTOF) is 772k of 1.6M annotated training spectra, so
  timsTOF shift is not the fingerprint gap. What timsTOF costs is MIST's ten-token cap: 94.8% of enveda-180 spectra
  fill it ([bottleneck review](2026-11-15-mist-bottleneck.md#mists-input-cap)).
- Averaging MIST's outputs over a molecule's spectra is worth +.06 cosine on novel molecules (.615 → .677), the
  largest fingerprint gain measured without new data. Test molecules have 1-16 spectra, median 3.

## 2. Literature and public notebooks

- **MassSpecGym retrieval** (≤ 256 candidates, by mass / by formula): MIST 14.64 / 9.57, JESTR 15.13 / 11.85, MVP
  26.37 / 11.10 (consensus spectrum 35.99 / 13.96), FLARE 43.15 / 22.66
  ([same-molecule retrieval research](../encoder/same-molecule-retrieval-research.md)). The gains on same-formula
  candidates are small for joint embeddings and largest for peak-against-atom scoring.
- **SpecBridge** ([arXiv 2601.17204](https://arxiv.org/html/2601.17204v1), read 2026-11-15, preprint): DreaMS
  encoder regressed onto frozen ChemBERTa-2 embeddings. Formula-disjoint Spectraverse, PubChem formula pools of 1,494:
  R@1 36.6 against MIST 7.8 and its own InfoNCE baseline 30.4; MassSpecGym 84.7 against MVP 13.96, unexplained and
  without a leakage discussion. Our FLARE blind control ranks .33 of truths first without any spectrum, so
  same-formula pools carry a strong structure-only signal; a frozen molecule embedding can learn that prior, which
  version 5 already has through its documentation features. Not evidence that an embedding target fixes novel bits.
- **FRIGID** (Bohde et al., ICML 2026, [arXiv 2604.16648](https://arxiv.org/abs/2604.16648)): fingerprint-conditioned
  diffusion language model whose drafts ICEBERG checks, remasking spectrum-inconsistent fragments; over 18% top-1 on
  MassSpecGym, log-linear in inference compute [abstract]. This is lever 1's mechanism.
- **MIST release ablation**: real only .117 isomer RR, with 78M simulated spectra .625
  ([MIST](../encoder/mist.md)). That was a small real set (MassSpecGym); we have 242k labelled structures, so the
  marginal structure is rarer and the random 416k draw did nothing.
- **Public FPNet** (6,930 bits): ECFP4 (4,096) ‖ ECFP6 (4,096) ‖ RDKit path (2,048) ‖ MACCS (167), keeping bits with
  training frequency in [0.5%, 99.5%], scored by a Bernoulli log-likelihood. It drops the rare bits we miss instead
  of predicting them. A 26.5% better offline Tanimoto lost on the board
  ([public notebooks](../public-notebooks.md)): on retrieval, fingerprint quality is not the board limit.
- DreaMS-style self-supervised pretraining is in our stage 1 already (GeMS-A ELECTRA); its gains end in the kNN
  prior ([GeMS pretraining gain](../encoder/gems-pretraining-gain.md)).

## 3. Levers, ranked

| # | Lever | Fingerprint read | Expected | GPU |
|---|---|---|---|---|
| 1 | Merged multi-spectrum MIST input, 20 tokens | novel radius-1 recall in the neighbour-absent bands; pooled novel isomer RR | radius-1 recall +.03 to +.05; novel found@16 +.03 to +.06 | ≈ 2.5 h (queued) |
| 2 | Radius 0-1 weighted MIST objective | novel radius-1 recall; isomer RR | radius-1 recall +.01 to +.03; novel found@16 +.01 to +.04 | ≈ 1.5 h |
| 3 | Propose, verify, recondition: second round on the sample posterior | measured: radius 2 +.083, radius 1 +.017, novel isomer RR +.027 | novel found@16 +.01 to +.02 | ≈ .3 h |

Found estimates scale the oracle: true radius 0-1 bits (+.247 novel radius-1 recall in the top 64, plus radius 0)
are worth +.349 novel found@16, about +.014 found per point of radius-1 recall if linear [est., optimistic for
the hardest bits]; radius 2 about +.0014 per point.

### Measured: radius-split oracle (was lever 3)

Rows and table in [modular pipeline](../../validation/runs/modular-pipeline/overnight-frozen-encoder.md#0b-radius-split-oracle-on-joint-finetune-2026-11-15-1210-1221-radius-0-1-carries-the-gap).
Decision taken: the target is radius 0-1 recall within the existing 4,096 bits. Radius-1 environments are nearly
unhashed (5,372 in 4,096 bits, 1.3 a bit), so the decoder already reads them and no new target or decoder
pretraining is needed; an unfolded radius 0-1 head only makes sense if lever 2 shows hashing costs radius-1 recall.
Reserving 16-40 of the 64 tokens for bits whose training positives are mostly radius 0-1 changes novel radius-1
recall by +.002 at most (`reserve.py`): the misses are far below the cut.

### 1. More evidence per molecule

- **Change.** Experiment 3 of the [bottleneck review](2026-11-15-mist-bottleneck.md#3-mist-with-more-fragment-tokens-merged-over-spectra):
  one MIST token set per structure × adduct, the 20 strongest distinct subformulas over the molecule's spectra, pair
  block over 210 pairs; fine-tune 66,000 steps. Queued by the coordinator as `93a2-mist-merged-spectra.sh`
  (running from 12:20), `93a3-mist-merged-readout.sh`, `93a4-joint-e2e-merged-mist.sh`.
- **Why first.** Radius-1 misses are common environments the neighbourhood lacks; only spectral evidence specific to
  them can call them, and this is the one change that adds evidence instead of data or loss. A radius-1 environment
  is an atom with its neighbours, the scale of a neutral loss or a small fragment, and merged spectra add the losses
  across energies that one spectrum's ten tokens cut. Output pooling is already worth +.06 novel cosine.
- **Read.** `recall.py` and `nn.py` (in `fingerprint-gap-probes/`, with `bits_ck.py`'s output format for the readout's pooled
  bits): novel radius-1 recall, overall and in the neighbour-share 0 and ≤ .3 bands, against the 66k checkpoint
  (.742; bars ≥ .77 overall and +.05 in the two bands), and pooled novel [M+H]+ isomer RR (bar +.03).

### 2. Radius 0-1 weighted objective

- **Change.** `finetune_mist.py`: per training structure, a radius mask over its on-bits (smallest environment
  radius, `bitInfo`; 244k structures, about 2 min of CPU, cached beside the annotations); the cosine and soft
  Tanimoto terms computed on radius-weighted targets (radius 0-1 on-bits weight 3, radius-2 on-bits 1, off-bits 1),
  plus an extra BCE on radius 0-1 on-bits. 66,000 steps from the released weights, otherwise the 66k recipe.
- **Why.** Two thirds of the target's on-bits, and of the loss's gradient, are radius 2, which the decoder barely
  uses; the predictor's capacity goes to the bits worth least. Unlike the closed rare-bit weighting, this weights
  common bits by what the decoder reads, and it does not depend on frequency.
- **Risk.** It adds no evidence; if lever 1's read shows radius-1 recall moves only with evidence, skip it. Radius-2
  recall will fall; the oracle says that costs about .0014 found a point.
- **Read.** As lever 1, against the 66k checkpoint; bar novel radius-1 recall ≥ .77 with relatives' radius-1 recall
  within .01 and novel isomer RR not lower. Then the decoder fine-tune at novel found@16 +.02 on 2,016.

### 3. Propose, verify, recondition

- **Change.** No training. After the first decoding round, P' = (1 − λ) · input + λ · Σ softmax(score) ·
  fingerprint(sample), with the GLACIER score of `probe_joint_scaled_rerank.py` (cross-fitted), averaged over the
  molecule's spectrum sets; feed P' as the bit tokens and sample again; merge both rounds' lists before the
  version-5 fit.
- **CPU step (done 2026-11-15).** The 256-sample `joint-finetune` lists of the 140 probe molecules (143 rows, 20,841
  unique candidates, 27,646 GLACIER pairs; 32 min of GLACIER on 4 CPU threads, `posterior/rerank/`), then
  `posterior.py` (3 min). Input: the 22k-MIST blend of `next-probes/bits.npz`; isomer RR as `probe_mist_isomers.py`
  (cosine to the mined isomers of validation-300; this reproduction reads .581 novel for the input against .593
  there). found@256 on these molecules: novel .442.

  | λ = .25 unless stated | Novel radius 1 ↑ | Novel radius 2 ↑ | Relatives radius 2 ↑ | Novel isomer RR ↑ | All isomer RR ↑ | Relatives isomer RR ↑ |
  |---|---|---|---|---|---|---|
  | Input | .753 | .411 | .700 | .581 | .694 | .832 |
  | GLACIER-weighted posterior | .770 | **.494** | .733 | **.608** | .706 | .825 |
  | GLACIER-weighted, λ = .5 | .762 | .501 | .716 | .593 | .693 | .816 |
  | GLACIER-weighted, truth removed | .766 | .456 | .711 | .596 | .686 | .797 |
  | Count-weighted posterior | .769 | .462 | .722 | .605 | .708 | .834 |
  | Count-weighted, truth removed | .763 | .435 | .711 | .602 | .698 | .817 |

  Bar (novel radius-2 recall ≥ +.03, isomer RR not lower): **passed** at λ = .25 (+.083, +.027), and with the
  truth removed (+.045, +.015). The GLACIER weights add radius-2 recall over counts (+.032) but not isomer RR
  (+.003); most of the gain is the decoder's own samples mixed in. Radius 1 moves +.017, the part the oracle values.
- **GPU step.** The second round on 2,016 × 16 with the current joint checkpoint at λ = .25 (sampling about 15 min,
  GLACIER scoring of the first round about 30 min of CPU per 140 molecules, so score the 2,016 on the GPU first:
  about 440k pairs, 15 min at the measured 487 pairs/s). Bar: novel found@16 +.02 over one round of 32 samples, so the gain is not
  sample count. Expected +.01 to +.02: cheap, but behind levers 1 and 2.

## 4. What to stop

| Line | Why |
|---|---|
| Radius-2 work: environment-targeted simulation, bigger or unhashed fingerprints, rare-bit weighting | True radius-2 bits are worth .071 found (novel .084) of the .323 gap; recall is flat in collision share |
| Longer, rank-loss or re-weighted MIST fine-tunes | 22k → 66k steps and the rank loss leave novel recall level at radius 1 and 2 |
| Untargeted simulated sets at any share | 416k COCONUT structures moved no recall band except 20 flooded radius-2 bits |
| Token-selection tricks for radius 0-1 (reserved slots, wider lists) | Missed radius-1 bits sit at median rank 173; reserved slots +.002 |
| Candidate-reading scorers as the fingerprint channel | FLARE no go (+.002 class-2 COCONUT); its blind control shows a structure prior |
| Embedding targets (SpecBridge, JESTR style) for the decoder | No local gain (pool tower E1 3.2% first); the literature gains overlap the structure prior |
| More spectrum pretraining (DreaMS-style) | Stage 1 has it; its gains end in the kNN prior |
| Instrument or energy conditioning as a fingerprint lever | timsTOF is the training majority; the instrument costs the token cap (lever 1) |
