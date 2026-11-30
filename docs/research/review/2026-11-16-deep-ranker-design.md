# Deep ranker design, 2026-11-16: one spectrum-graph cross-encoder in place of steps 3-6

A design for one learned ranker that replaces candidate features, the regime-gated scorer, the GLACIER rerank and the
same-formula union (steps 3-6 of the inference). Candidate retrieval (step 2: de novo ≤ 25, fingerprint ≤ 100,
spectral ≤ 25, union ≤ 150 within 10 ppm) stays. Refined the same day with the decisions on the candidate side,
neighbours, priors, query context, frozen towers and training scale. Nothing run, trained or submitted. Tags:
**[local]** our docs, **[est.]** estimate, **[lit.]** literature, **[second-hand]** a claim not checked. No
gradient-boosted trees, by decision. 
(private).

## Verdict

- **A network that reads evidence, a small fusion that weighs priors.** The network scores each (query, candidate)
  pair from three frozen sources: the query's bit and peak tokens (joint encoder, merged-64), the candidate's atom
  tokens (GLACIER's graph encoder) and the spectra of the candidate's 4 nearest labelled structures. Each query bit
  token is flagged with whether the candidate has that bit. Only a ~5.5M-parameter head trains [est.].
- **Priors never enter the network.** In training every truth is a documented library molecule and most decoys are
  pool rows, so priors inside are a shortcut. They go into a ~38-parameter fusion after the network, fitted on plain
  validation rows.
- **No gate.** A candidate's own library spectrum is a neighbour at Tanimoto 1, an analogue's a neighbour below 1.
  The fusion's weights move smoothly with query context (bounded to a factor of 3), replacing the cosine ≥ .90
  switch that sends 21.8% of undocumented class-2 rows to the matched regime (.453 against .682 open) and 26% of
  class-1 lists to the open one [local, [public gap ranking](2026-11-16-public-gap-ranking.md)].
- **Train large, measure the leak.** 100k+ molecules are affordable but in sample for both towers. Bit noise covers
  the query side; the candidate side is measured with the rolled-spectra control in sample against held out, with
  the 19,487 structures both towers held out as reference and fallback.
- **First experiment:** the head on those held-out structures in two worlds, with a rolled-trained control. About
  2 days after starting ([plan](#staged-plan)). Protocol: [cross-encoder validation](../evaluation/cross-encoder-validation.md).

## Architecture

| Input | Tokens | Source, frozen | Cached |
|---|---|---|---|
| Query bits | 64: `embedding[bit] + strength(p)` of the top 64 blended bits, plus a trained 2-way flag embedding (candidate has the bit or not) | joint encoder of `joint.pt` (merged-64) | bit ids and p per (molecule, world): the kNN prior differs by world |
| Query peaks | ≤ 128 (4 spectra × 32 peaks; more spectra read in groups of four and averaged), with adduct, energy, instrument, precursor | same | per molecule, projected 512 → 256 by the head, one projection and norm shared with the neighbour spectrum tokens so query and references stay in the same coordinates |
| Fingerprint match | 1: cosine, precision-like and recall-like sums of the candidate's bits against all 4,096 probabilities, candidate bit count | pool fingerprints | computed in the loader (it follows the bit noise) |
| Candidate graph | one per heavy atom (≤ 100, mean about 25-30 [est.]) | GLACIER graph encoder (fine-tuned, ten-adduct weights), last layer | fp16 memmap per unique structure |
| Neighbours | k = 4 labelled structures nearest the candidate by Tanimoto, itself first when labelled; one spectrum per query polarity (≤ 2); 9 tokens a spectrum (pooled + 8 strongest peaks) plus a Tanimoto embedding: ≤ 72 | joint encoder on the analogue store (one spectrum per structure and polarity, 368k [local]) | store tokens once (about 1.7 GB at width 256 fp16 [est.]); 5 neighbour ids and Tanimotos per candidate structure, so one exclusion still leaves 4 |

- **Head.** The candidate side is the stream: a readout token, the match token, atoms and neighbour tokens (about
  100 a pair, ≤ 174). Four pre-norm layers, width 256, 4 heads: self-attention over the stream, cross-attention to
  the 192 query tokens (read-only, shared by the molecule's candidates; only the flag differs per candidate), FFN.
  The readout goes through one layer across the molecule's ≤ 150 candidates (gaps to the best candidate were worth
  +.020 on the board as hand features, submission 4 [local]) and a linear logit. Listwise softmax, no null option.
- **Why flags.** The fingerprint match is our strongest single signal (fingerprint reciprocal rank led the boosted
  scorer's inputs by gain [local, [boosted ranker](../../validation/runs/class2-ranking/gbdt-class2-ranker.md)]). The head should not have
  to rebuild it from atoms.
- **Why 4 neighbours of the candidate only.** The spectral list already brings the query's nearest library
  structures in as candidates; each then carries its own spectra at Tanimoto 1.
- **Family dropout.** Atoms, neighbours, flags and peaks are each dropped for 10% of training pairs: missing
  families become ordinary inputs and the single-family arms of the protocol come from one training.
- **Towers stay frozen.** If the frozen head plateaus, unfreeze GLACIER's top graph layers at a low learning rate,
  and only after the [seen-structure check](#glaciers-in-sample-embeddings) passes. The joint encoder never
  unfreezes: the decoder and the bank memory read its outputs.

## Fusion with query context

The final score of candidate c for molecule q, three groups with positive gains:

`s = g₁(q)·z + g₂(q)·(v·priors) + g₃(q)·(u·lists)`, with `log g_k(q) = a_k + log 3 · tanh(B_k·ctx(q) / log 3)`.

| Part | Content | Parameters |
|---|---|---|
| z | the network's log-softmax over the list | — |
| priors | COCONUT, log CID, log substances, log articles, ChEBI, PubChemLite, labelled | v: 7 |
| lists | de novo share, de novo reciprocal rank, spectral-list membership, fingerprint reciprocal rank | u: 4 |
| ctx(q) | 8 molecule-level values, standardised on validation and clipped at ± 2.5: log structures within 10 ppm, best library-spectrum cosine, best neighbour Tanimoto among the candidates, de novo agreement (top share), log mass, log number of spectra, timsTOF share, share of non-protonated adducts | a: 3, B: 3 × 8 |

- **Why context.** The query has no database priors, but its context says how far to trust the candidates' priors
  and the network: a crowded mass window, a weak library match and a split de novo list all argue differently.
- **Fit.** Listwise softmax on plain rows of the 990 validation molecules (2,026 rows), 5-fold by structure, the
  network frozen and never trained on them. Class weights .17/.45/.38; inside class 2 the COCONUT rows carry 80%
  (hidden class 2 is about 80% COCONUT; validation class-2 truths are 78% non-COCONUT [local]). No pool-row
  priors: submission 17 refuted that world. The hidden prior distribution is unknown, so nothing is tuned to a guess
  of it.
- **Against over-fitting 2,000 molecules.** (1) Context moves three group gains, not each weight. (2) L2 on B
  toward zero, the constant fusion (14 parameters), with the largest penalty whose out-of-fold loss is not above the
  best. (3) The context fusion is kept only if its out-of-fold board-like improves on the constant fusion; else the
  constant one ships. (4) Coverage: a context value whose visible-test distribution lies outside validation's 5-95%
  range is dropped. timsTOF share is the likely case: few validation rows, most of the hidden set. (5) Weights are
  frozen before the second-opinion sets are read.
- **Against a new hard gate.** Gains are bounded to a factor of 3 each way around the constant fusion, each is
  monotone in every context value (one tanh of a linear form), and every input is continuous: no thresholded
  feature, no cosine ≥ .90 indicator. Class 1 needs no switch: an own spectrum that matches gives the network a
  large margin by itself. Report the 5th-95th percentile ratio of each gain and the rows of the shipped matched
  regime.

## Evidence that shapes it

| Evidence [local] | Consequence |
|---|---|
| A from-scratch graph ranker cross-attending to spectrum tokens stayed at cross-entropy 3.14-3.30 against 3.43 uniform ([rank-loss screen](../../validation/runs/rank-loss-screen.md), [why](../encoder/encoder-identity-objective.md#why-the-from-scratch-graph-ranker-did-not-learn)) | The main risk. Warm frozen towers, bit flags, and "does it learn" first |
| FLARE (peaks against atoms, 281k molecules) reads spectra (.80 truth first against .20 rolled) but trained without spectra still ranks .33 of truths first ([FLARE](../../validation/runs/flare-scorer.md)) | A graph tower learns a structure-only prior. The rolled controls measure it |
| Stage 4a collapsed on in-sample bits and constant de novo columns ([audit](../encoder/stage4-4a-audit.md)); MIST's false mass is 2.1 on training molecules against 9.5 on novel ones ([bit noise](../../validation/runs/bit-noise.md)) | Flags on clean in-sample bits mark the truth: bit noise in training; de novo features only in the fusion |
| Isomer-contrastive GLACIER: the truth topped its 7 pool decoys for 81% of spectra by step 200 ([bets](../encoder/forward-model-bets.md)) | Negatives come from our own candidate lists; seen truths against unseen decoys is a leak to measure |
| Decoder likelihood ranks candidates at MRR .38 against .60 ([likelihood](../encoder/same-molecule-and-conditions.md#decoder-likelihood-of-database-candidates)) | A discriminative score, trained listwise |
| MLP with analogues everywhere: visible test .212; bit-token head without own references: .126 ([two-regime scorer](../encoder/analogue-channel.md#two-regime-scorer-with-analogue-features-2026-11-12), [stage 4](../encoder/stage4-ranker.md#measured-2026-11-13-the-held-out-variant-fails)) | A third of training rows are the class-1 world ([class 1](#class-1-without-a-gate)) |
| Model changes transferred to the board (fine-tuned GLACIER +.035, merged-64 +.020); refits on validation rows did not (−.011 to +.003) ([direction memo](2026-11-16-direction-memo.md)) | The network trains on training molecules only; validation fits 38 parameters |
| Submission 17 (.398 against .409): hidden class-2 truths are not like random pool rows ([board gap](2026-11-16-class2-board-gap.md#board-test-of-the-pool-row-counterfactual-2026-11-16-1440-refuted)) | Priors are real and useful, fitted on plain rows, outside the network |

## Class 1 without a gate

| Earlier cause of collapse | Answer |
|---|---|
| Training rows never held the truth's own references | A third of training rows are the class-1 world: the truth's bank spectra other than the query's stay in the store and in its neighbour set, as at inference |
| Validation class-1 references are re-deposits (median cosine .981 against .966 test-like); the visible test is an exact copy | Re-deposits removed as `probe_spectral_dedup.py` does, cross-instrument references preferred, 15% of class-1 rows keep an exact copy of a query spectrum |
| 2,000 molecules, scalar features out of range | Tens of thousands of training molecules; inputs are bounded tokens |

If the visible test or the spike-ins fail, the design stops; it is not patched with a threshold.

## Training data and leakage

- **Worlds.** Class 1 (own references kept, query spectra and re-deposits removed) and class 2 (own structure out
  of the kNN prior, spectral list and neighbour store), sampled 1 : 2. Class 3 is the class-2 world for the network:
  a de novo candidate is one more structure, and de novo share and rank live in the fusion. De novo lists are built
  only for the held-out sets and validation.
- **Lists.** `scripts/adhoc/mine_coconut_class2.py`, extended to non-COCONUT truths, the class-1 world and the
  current bundle: encode and lists stages only, about 15 min CPU per 4k molecules at the
  [refit's](../../validation/runs/class2-ranking/class2-coconut-refit.md) rates. The 4,154 mined lists came from `ft-512-b3` and are rebuilt.
- **Loss.** Listwise over each molecule's whole candidate list (≤ 150), as at inference, so the list layer trains on
  the list sizes and composition it will see; training lists without the truth are dropped. Batches are sorted by
  list length within atom-bucket groups to limit padding and filled by a padded-token budget (about 200k stream tokens, set by the stage-0 profile) instead of a molecule count. Peak
  tokens dropped at 30% against memorised query spectra.
- **Tier A, both towers held out:** the 19,487 fold-0 structures of `probe-isomer-negatives-20k`, held out by the
  GLACIER, MIST and joint fine-tunes. One caveat: the joint encoder started from the screen encoder, which held out
  only the validation molecules, so its half of the blend saw tier A [local,
  [modular pipeline](../../validation/runs/modular-pipeline/INDEX.md)]. Stage 1 trains here; it is the fallback if the pool fails.
- **Tier B, the pool:** 100k (structure, library) molecules drawn by seed from the other labelled structures, 2,000
  kept out of the ranker's training as the in-sample control set.
- **Query side: bit noise.** The operator of [bit noise](../../validation/runs/bit-noise.md) on the 4,096 probabilities
  before the top 64, the flags and the match token: true bits zeroed at .2·S, a partner molecule's bits injected by
  max at .25·S, S drawn per molecule and step from .5 to 1 (.5 matches the novel blend's confident false tokens, 1
  MIST's novel recall and false mass). Recalibrate once on the merged-64 tokens: the maximum strength is scanned under that per-molecule draw and chosen so that
  the top-64 recall, false mass and confident false tokens of noised tier B match tier A and validation, novel and relative molecules apart
  (`calibrate_crossencoder_bit_noise.py`); truth-first by bit cosine is read beside it in the bit-flag check, not fitted. Lists stay built from clean bits: only listed rows train, and levels
  are never compared across sets.
- **Leak control.** Rolled queries at evaluation, tier B control set against the tier A held-out set: with the
  spectrum gone, a higher truth-first in sample means the model finds the truth from the candidate side. If it does,
  apply the fix below; if it still does, train on tier A only.

### GLACIER's in-sample embeddings

GLACIER fitted the tier B truths and never saw their pool decoys. Noise does not remove a systematic seen/unseen
difference, and on the board a class-2 truth is an unseen pool row, so a learned "seen" signature points the wrong way.

| Option | Cost | Verdict |
|---|---|---|
| Measure: a linear probe on pooled atom embeddings, tier B truths against their same-formula pool decoys (labelled decoys are seen too), then scored on tier A's truths and own pool decoys (labelled, unseen). Tier A truths reading as pool-like means a memorisation signature; reading as tier B truths means only chemistry of labelled molecules (`probe_crossencoder_seen.py`) | CPU on the cache | **Do first**, with the rolled control above |
| Drop the atom tokens on every tier B row: tier B trains flags, peaks and neighbours, the graph pathway trains on tier A only | none; reuses family dropout | **The fix if a signature shows** |
| Cross-fitted GLACIER: two fold fine-tunes, each structure embedded by the one that never fitted it | two GLACIER fine-tunes on the GPU; two embedding spaces to reconcile | Only if the graph pathway on tier A alone plateaus, and before any unfreezing |
| Loss only among seen-matched candidates | none | No: it drops the pool isomers, which are the class-2 problem |
| Released MassSpecGym GLACIER for the atoms | none | No: fine-tuned GLACIER was +.035 on the board, and MassSpecGym truths are seen there too |

Neighbour spectra carry no such asymmetry: every neighbour is a library spectrum the encoder trained on, in training
and at test alike.

## What is deleted

| Deleted | Survives |
|---|---|
| `ranking.py` feature table and `CandidateScorer` (linear, MLP, gate .90) | Steps 1 and 2 |
| `fragments.py` at inference, `analogues.py` scoring, `boosted.py`, `challenge.py` | Analogue store spectra as neighbour inputs; Tanimoto search over labelled structures |
| `forward_rerank.py`: GLACIER spectrum prediction, leader, union logit, ICEBERG channel | GLACIER's graph encoder weights; the fusion in place of the union logit |
| `formula_pool.py` same-formula members (validation +1.1 points, board +.001, most of the hidden run's time) | Prior arrays and membership lookups for ≤ 150 candidates |
| `mist_features.py` cosines | MIST inside the joint model's bit tokens |

## Compute [est.]

| Item | Cost |
|---|---|
| Lists | Stage 1: 17.5k molecules × 2 worlds, about 2.5 h CPU. Stage 3: 100k × 2 worlds, about 12.5 h CPU (4 threads, nice 19) |
| Atom cache | 6.3 ms a structure to featurize [local rate]: about 1M unique structures in stage 1 (0.5 h on 4 threads, 14 GB at GLACIER's width 256 (`hidden-size` in `configs/glacier/joint_train_msg.yaml`), fp16), about 3M in stage 3 (1.5 h, 43 GB; 32 candidates a molecule if disk-bound). GLACIER's width is read from the checkpoint; the forward is minutes on the 3090 |
| Query and store tokens | Joint encoder forward: about 15 min of GPU for 100k molecules × 2 worlds plus the 368k store spectra; peak tokens about 13 GB |
| Training, RTX 3090 | Whole lists (≤ 152) in batches of about 200k padded stream tokens (the token count of 32 molecules varies about 4× and does not fit 24 GB), bf16; the budget is set by the stage-0 profile of the heaviest batch; the 6 steps/s of FLARE (3.4M parameters, ran 10.5 [local]) at 32 molecules does not carry over [est.]. Stage 1: 10 epochs, about 30-45 min a run [est.]. Stage 3: rescale from the stage-1 profile (the 31k steps at 6 steps/s no longer hold). Profile before either |
| Kaggle T4 × 2, per 400 molecules × ≤ 150 candidates | Featurize 60k structures about 3-6 min on 4 workers, graph encoder about 1 min, neighbour search on GPU under 1 min, head and fusion under 1 min: about 10 min, against 887 s of plain predict plus the union's GLACIER decoding today [local]. No GLACIER decoding, no same-formula pool |

## Staged plan

Kept-when rules are the three questions of the [protocol](../evaluation/cross-encoder-validation.md#protocol): a
change is kept when its decision metric improves, and this one deletes modules, so not below submission 16 is enough.

| Stage | What | Cost, ETA [est.] | Read |
|---|---|---|---|
| 0. Profile | Profile the training step and loader on the stage-1 caches (cached tokens, bf16, compile, batch shape, loader workers) and apply every speed-up before any training run | part of the code days | Steps/s and GPU utilisation recorded; no idle GPU |
| 1. Does it learn | Tier A in two worlds (17.5k train, 2,000 pool held out with de novo lists); caches; the head and a rolled-trained control; family ablation | 1.5 days of code, 3.5 h CPU, about 1.5 h GPU [est.]; result about 2 days after start | Question 1: network alone against the rolled control on novel rows; graph and neighbour families non-zero |
| 2. Final order | Fusion on the 990, constant against context; reads A-D against submission 16; class-1 guards | CPU, half a day | Questions 2 and 3 |
| 3. The pool | 100k tier B with bit noise; seen-structure probe; rolled control in sample against held out | 14 h CPU, 2 h GPU; 1.5 days | Kept if validation network-only improves on stage 1 and the control is not higher in sample; else the atom-token fix, then tier A only |
| 4. Unfreeze | Top GLACIER graph layers, low learning rate, if stage 3 plateaus and the probe is clean | 1 day | Board-like in the final order |
| 5. Kaggle path | Model and fusion in `predict.py`, steps 3-6 removed, pseudo-hidden 400 for time and RAM | 1 day | Hidden-size run completes |

**Risks, ranked:**

1. **It does not learn**, as the from-scratch ranker. Stage 1 answers in two days; the fallback is the
   [evidence reader](#alternative-considered-evidence-reader).
2. **In-sample towers.** Seen truths against unseen decoys, clean bits and memorised query peaks inflate training
   and can point the wrong way on the board. Tier A reference, noise, probe and rolled control; fallback tier A only.
3. **Class-1 collapse** without a gate. Guarded in stage 2 by the visible test and the spike-ins.
4. **Recall without the same-formula union:** the truth enters only through it on 4.6% of undocumented class-2
   rows [local]. Read A against B of the protocol shows the cost.
5. **The fusion over-fits validation** or turns into a gate. Shrinkage, bounded gains, the constant fusion as the
   nested default, the coverage check.
6. **De novo candidates never seen in training.** Checked on the class-3 world of the held-out set and on
   validation class 3 (shipped .173).

## Alternative considered: evidence reader

The first draft fed the head hand-computed evidence instead of a graph: bit annotations, fragment peak matches from
`fragments.py`, GLACIER-predicted spectra statistics and analogue match statistics, with priors in a separate
twelve-weight fusion. Safer to train (every local model handed that wiring learned in an epoch), but it keeps most
of today's feature code and was expected at parity to +.02 on the board. Not chosen: it adds a network without
removing modules. It stays the fallback if stage 1 shows the cross-encoder does not learn.

## Literature

- **MIST** (Goldman et al., 2023) [lit., memory]: peaks as subformula tokens; our bit tokens carry its fingerprint.
- **JESTR** (Kalia et al., Bioinformatics 2025, [arXiv 2411.14464](https://arxiv.org/pdf/2411.14464)): two-tower
  contrastive; training against candidate molecules credited with +11.4% rank@1. Candidate negatives matter, and
  two towers are weak on isomers, which is why this is a cross-encoder.
- **GLMR** (AAAI 2026, [arXiv 2511.06259](https://arxiv.org/pdf/2511.06259)) [second-hand]: retrieval, then a
  cross-fusion rerank with list context; claims MassSpecGym recall@1 68.5.
- **Cross-encoder rerankers in text retrieval** (monoBERT) [lit., memory]: frozen or warm-started towers, a reranker
  trained on hard negatives from its own first-stage retriever. The same recipe here.
