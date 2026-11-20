# Cross-encoder postmortem and next ideas (research, 2026-11-17)

Read-only postmortem of the first night of the [spectrum-graph cross-encoder](2026-11-16-deep-ranker-design.md)
([protocol](../evaluation/cross-encoder-validation.md), [implementation](../../validation/runs/cross-encoder-implementation.md),
[night summary](../../validation/runs/overnight-2026-11-16.md#2-cross-encoder-first-iterations),
[running log](../../validation/runs/overnight-2026-11-15.md#cross-encoder-overnight-from-0020)). Sources: the code in
`src/enveda_casmi/crossencoder/`, the run folders `outputs/training/crossencoder-stage1*` and the JSON reports and
logs in `outputs/experiments/cross-encoder/`. Nothing was run for this note. Tags: **[local]** measured and on disk,
**[code]** read in the code, **[hyp.]** a hypothesis no experiment has tested, **[est.]** estimate, **[lit.]**
literature from memory. Deep learning only: no boosted trees, no hand-tuned rules.

## Verdict

- **The head is a learned fingerprint matcher.** It reads the spectrum (held-out class-2 novel .436 against .019
  with rolled queries), but through one route: the 64 flagged bit tokens. Flags alone give .489 of the full .534. On
  novel molecules with a close competitor, the board's hard case, flags only, no atoms and the full head are the
  same number (.623 / .624 / .622, 213 molecules).
- **What the neighbours add is query-blind** (.132 alone on own queries, .137 on rolled ones). The likeliest
  reading, untested, is a labelled-candidate detector, not analogue-spectrum matching ([§2](#2-why-neighbours-help-only-non-novel-close-competitor-molecules)).
- **It has no evidence the stack lacks, and lacks three kinds the stack has**: GLACIER's forward-model spectra
  (+.035 on the board), de novo counts (the head never trained with a de novo candidate in a list; class 3 is 38% of
  the metric), and database priors. A better head over the same inputs cannot close that; three earlier neural
  rankers over existing evidence already tied the linear fit.
- **The frozen atoms were never going to work as wired.** They ask attention to discover which atom subsets sum to
  a peak mass, with no mass on the atom side, from 14k molecules, next to a shortcut that already explains the loss.
- **Everything was learned in the first epoch** (class 2 .512 after one pass, .534 at best). More epochs, a larger
  head or more molecules of the same inputs will not move it.
- **Next:** two zero-GPU reads on scores already on disk (do the no-flags graph scores add to the flags scores; are
  neighbours more than a labelled flag), then GLACIER-predicted peak tokens with explicit masses as the candidate's
  structural evidence, a residual objective that takes the flags out of the attention, and de novo candidates in the
  training lists. Unfreezing Graphormer layers on the present wiring is the weakest of the options
  ([ideas](#ideas-ranked)).

## Numbers checked against the sources

| Claim | Source | Status |
|---|---|---|
| Held-out class-2 novel .436, rolled queries .019 | `crossencoder-stage1/metrics/metrics.csv`, validation 4 of 10 | holds |
| `--roll` control novel .061 | `crossencoder-stage1-rolled`, final validation | holds; its best checkpoint scores .207 on all held-out class 2 (`reference-crossencoder-stage1-rolled.json`), the log's .173 is the final epoch |
| Class-1 share .438 / .460 | running log | holds as the share of molecules with a reference. The share of training lists in the class-1 world is about .15, see [data and setup](#4-data-and-setup) |
| Family ablation .534 / .489 / .132 / .022 / .540 | `reference-ablation-*.json` | holds |
| Hard subset .681 / .685 / .564 and .622 / .624 / .623 | `hard.json` | holds |
| Fusion .386, network .319, priors .343, context .372 | `fusion/fit/fusion.json` | holds; "priors" is priors plus the four list features |
| GBDT stack .421, + head .433 | `gbdt-head-full-crossencoder-stage1.json` | holds |
| No flags .286, no flags and no atoms .189 (4 epochs) | `reference-noflags*.json` | holds |
| 10-epoch no-flags result | `fit-noflags-long.log` | **does not exist**: stopped by SIGTERM at step 174 of 6,409 |

## Postmortem

### 1. What the head learned, and why the atoms were unused

**It learned the fingerprint match.** Held-out class 2, best checkpoint [local]:

| Arm | own queries | rolled queries |
|---|---|---|
| full | .534 | .039 |
| no atoms | .540 | .046 |
| flags only | .489 | .017 |
| neighbours only | .132 | .137 |
| atoms only | .022 | .022 |

Two cautions on this table. Family dropout is drawn per candidate at 10% [code, `batches.py`], so the head never saw
a list with a family absent everywhere: the single-family arms are out of distribution and weaker evidence than the
trained-without runs. And no plain bit-cosine baseline was read on the same lists, so "flags only .489" is not yet
separated from "the bit cosine the match token already holds".

**Why the atoms carry nothing.**

1. **What GLACIER's last layer encodes.** The cached tokens are the Graphormer's final node states
   (`Glacier.embedding`), the input of its fragment decoder: `breakpoints` takes dot products of slot vectors with
   node states to choose which atoms a fragment keeps [code]. A node state says "how likely this atom is on a
   fragment boundary", not "this substructure weighs m". Mass enters GLACIER only after the fragment is chosen
   (`intensities` sums atom formulas over the fragment mask). So the head receives the half of the forward model
   that has no masses and must redo the other half by attention.
2. **The condition.** Every structure was embedded once as [M+H]+, missing energy, Orbitrap (`atoms.py`), while
   GLACIER concatenates adduct, energy and instrument to every atom's input. Queries are ten adducts, mostly
   timsTOF. This is a mismatch, but a secondary one: point 1 holds under any condition.
3. **How they enter.** One linear map into the candidate stream; the stream cross-attends to the joint encoder's
   mixed peak tokens (512-d, mixed across spectra, m/z not explicit) and to the bit tokens. Matching an atom subset
   to a peak is a subset sum over atoms against a number the peak token does not expose. That is reason 3 of
   [why the from-scratch graph ranker did not learn](../encoder/encoder-identity-objective.md#why-the-from-scratch-graph-ranker-did-not-learn):
   the fragment scorer learned in one epoch because the sum was computed outside the network.
4. **The shortcut starves them.** A listwise gradient is the posterior-weighted difference between candidates. Once
   flags rank most lists, the remaining gradient sits on same-fingerprint isomers, where atom multisets are equal and
   pooled atom states nearly so. The curriculum shows it: a head pretrained without flags (atoms worth .097 there)
   ends level with the plain one once flags return (.425 against .436 novel).
5. **Capacity, epochs and rate did not limit.** 5.47M parameters, 3e-4, 6,409 steps; the no-atoms run of 8 epochs
   is level with the plain run (.530 against .523 class 2 at the last validation). FLARE, a trainable graph tower
   on 276k molecules, needed 30 epochs to reach truth-first .80 [local, [FLARE](../../validation/runs/flare-scorer.md)]: a graph route is
   a data-hungry route, and tier A is 14k molecules.

**The one positive read is weaker than reported.** In the no-flags run the head still attends to the 64 bit tokens:
excluding the flags family removes only the flag shifts and the match token [code, `model.py`]. So .286 against .189
may be the atoms rebuilding "does this candidate have bit b" for the bits the query shows, the same information the
flags give for free, not information the flags lack. The gain is spectrum-conditional (rolled reads .117 and .113).
Whether it is complementary to the flags was not tested ([read A](#zero-gpu-reads-first)).

### 2. Why neighbours help only non-novel close-competitor molecules

The night's reading was "analogue spectra of non-novel molecules are near-duplicates of the query". The sources
point somewhere else.

- **Neighbours alone are query-blind**: .132 on own queries, .137 on rolled ones (shared mined .209 against .223)
  [local]. Whatever that arm reads, it is not a comparison of a neighbour spectrum with the query.
- **A competing reading [hyp.]: neighbours mark labelled candidates.** In the class-2 world the truth's own
  structure is removed from its neighbours, while every labelled decoy keeps its own library spectrum at Tanimoto 1
  [code, `neighbour_rows`]. "A Tanimoto-1 neighbour means not the truth" is exact on every class-2 list, about .85
  of training lists ([§4](#4-data-and-setup)). The rule is also correct on the board (a class-2 truth has no library
  spectrum), and it is the same information as the fusion's `labelled` weight (−3.2) and the stack's library
  features.
- **A second query-blind reading [hyp.], which would not transfer.** Every training truth is a library molecule, so
  its neighbour Tanimotos are high and its neighbours look like labelled chemistry; pool decoys sit further from the
  library. On the board a class-2 truth is a pool row and that prior points the wrong way. The `--roll` run sizes the
  whole candidate-side prior: .207 on all held-out class 2 at its best checkpoint, .061 on novel.
- **It explains the split.** A non-novel truth has a labelled relative at Tanimoto ≥ .7 by definition; its closest
  competitor is often that labelled relative, which the rule demotes (.564 → .685 on the 561). A novel truth's close
  competitors are unlabelled pool isomers with no own spectrum, so the rule says nothing (.623 → .622 on the 213).
- **Why real analogue matching would also fail on novel isomers.** Two isomers at Tanimoto ≥ .8 share most of their
  4 nearest labelled structures, so the neighbour tokens of truth and competitor are nearly the same set with nearly
  the same Tanimotos. Evidence shared by both candidates cannot rank them.

Deciding reads, none run: the labelled share of the closest competitor, novel against non-novel; scoring with
neighbour spectra rolled while Tanimotos stay; and scoring with Tanimoto-1 entries masked
([read B](#zero-gpu-reads-first)).

### 3. Why the network (.319) is below priors (.343) and the fusion (.386) below the stack (.421)

- **The "priors" arm already holds the head's main signal.** It is the 7 priors plus the 4 list features, and
  fingerprint reciprocal rank is one of them. The network's own contribution over that arm is +.043.
- **The fusion relearned a switch.** Its largest standardised weights are spectral-list membership (+7.0) and
  `labelled` (−3.2); de novo share is +.05 and de novo reciprocal rank +.34, although class 3 is 38% of board-like.
  The context fusion lost to the constant one (.372 against .386).
- **What the stack has that the head lacks.**

  | Evidence | In the stack | In the head | Size where measured [local] |
  |---|---|---|---|
  | GLACIER predicted spectra (entropy and four more statistics, same-formula union) | yes | no | board +.035 (submission 9); gate board-like .342 → .377 with GLACIER; union +1.0 board-like |
  | De novo share and rank | top-4 input by gain | fusion only, 2 weights; no de novo candidate in any training list | de novo list +.017 on the board (submission 12) |
  | Database priors, COCONUT | top-5 input | fusion only | — |
  | Analogue and library z-scores | top-3 inputs | neighbour tokens, read as a labelled flag (§2) | — |
  | List context | z-scores, gaps | one reader layer | +.020 as hand features (submission 4) |
  | Fingerprint match | yes | yes, the head's whole content | — |

- **The comparison is not like for like.** The cross-encoder's lists are gate-bundle lists with the `joint-novo-v5`
  de novo draw; the GBDT tables use submission 12's. Per-class numbers of the fusion were not logged, so the .035
  gap is not attributed to a class. That read is free from `fusion/fit/oof.parquet` and should be made before any
  claim about class 3.
- **Training limits.** The worlds never contain a de novo candidate, so the head's class-3 behaviour (held-out
  class 3 .366, truth among de novo candidates .736) is untrained transfer. The loss is a plain listwise softmax
  over whole lists of about 120 candidates, most of them easy; a step holds 26 molecules at the median, so 26
  positives.
- **Precedent.** FLARE (+.002 over version 5), the listwise ranker (tie) and the spectrum comparator (+.008 over
  entropy, tie with five linear statistics) all read spectra or lists and all tied the linear stack
  [local, [FLARE](../../validation/runs/flare-scorer.md), [listwise ranker](../../validation/runs/class2-ranking/listwise-ranker.md),
  [forward-model bets](../encoder/forward-model-bets.md#outcome-2026-11-14)]. The
  listwise-ranker note states the rule: a neural ranker is worth trying again only with new per-candidate or
  per-peak inputs.

### 4. Data and setup

| Item | What happened | Effect |
|---|---|---|
| Class-1 share | .438 of training molecules have a reference, but a list is drawn into the class-1 world with probability 1/3 only among those whose truth is listed there (`training_plan`, `Cache.listed`), so about .15 of training lists are class 1, not the design's third [code, est.: not logged] | Held-out class 1 swings between validations (.645 to .751; without exact copies .49 to .64): under-trained and unstable |
| Tier A size | 14,277 training molecules, 709 steps an epoch | Enough for the flags route (done in one epoch), far too few for a graph route |
| In-sample bits | Tier A is held out of the fine-tunes but the joint encoder's starting weights saw it. Training loss sits near 1 while held-out class-2 loss is 2.25 (rough: single batches, class-1 lists included) | The flags are cleaner in training than at test. The bit-flag check, the noise calibration and the seen-structure probe were never run (no report on disk, `tier-b-control` not built); bit noise .5 was a guess and came out level |
| Query encoder | `joint-novo-v5` (simulated-fragment encoder), not the design's merged-64 | The encoder of submission 18 (.373, unresolved). Not a cause of the findings, but validation levels do not compare with merged-64 tables |
| Whole lists | Every candidate (≤ 152) each step | 26 molecules a step at 220k tokens; most of the compute scores candidates the fingerprint already rejects |
| Token budget | Stream is 2 + atoms (24 to 100) + 36 neighbour tokens a polarity; peak 17.1 GB | Atoms and neighbours, the two families that add no query-conditional evidence, are almost all of the cost |
| Epochs | Best checkpoint at validation 4 of 10; class-2 novel moves within .417 to .436 across all ten | Checkpoint choice on this metric is noise; the no-atoms run's "best at epoch 1" is the same effect |
| First-run fixes | `ClippedModule` for fused AdamW, token budget 200k → 220k, CLI list arguments, `mine_coconut_class2` API | None changes the model or the data |

### 5. What was not tested and should have been

1. Whether the no-flags graph scores add anything to the flags scores (late fusion of two score files).
2. Whether neighbours are more than a labelled flag (rolled neighbour spectra; labelled share of competitors).
3. A plain bit-cosine and fingerprint-reciprocal-rank baseline on the same lists, held out and hard subset.
4. The fusion per class, and against the stack on the same lists and de novo draw.
5. The leak checks of the plan (bit-flag check, noise calibration, seen-structure probe).
6. Any candidate-side input with masses. Every atom experiment used the same frozen, mass-free tokens.
7. A no-flags run trained to convergence: the 4-epoch run was still rising (.074 → .147 novel) and the long one was
   stopped at step 174.

## Ideas, ranked

Decision metric for the network: held-out class 2 on the 213 novel close-competitor molecules, incumbent .624 (one
molecule is about .5 point), with the 1,925 truth-listed molecules beside it (.569). For the final order:
validation board-like out of fold, incumbent .386. A change is kept when its metric improves. Measured costs on the
3090: about 6.5 min an epoch at 220k tokens, about 1 min a scoring arm [local].

### Zero-GPU reads first

Two reads on files already in `outputs/experiments/cross-encoder/`, CPU, minutes each. They decide the order below.

- **Read A, graph beyond flags.** Per list, z-score the incumbent (`scores-ablation-atoms.parquet`, .624 on the
  213) and fuse it, one weight fitted 5-fold by structure on the held-out lists, once with `scores-noflags.parquet`
  and once with `scores-noflags-noatoms.parquet`; read the 213 and the 1,925. Both no-flags scores include
  neighbours, so the atoms' part is the difference between the two fusions. A positive difference means the graph
  route holds information the flags lack and idea 2 leads; level means the no-flags atoms only rebuilt the
  fingerprint and frozen atoms are closed for good.
- **Read B, neighbours.** The share of closest competitors that are labelled, novel against non-novel, from the
  candidate tables; then two scoring arms (1 min GPU each): neighbour store rows permuted with Tanimotos kept, and
  Tanimoto-1 entries masked. Permuted level with the full head means the spectra are not read; masked falling to
  flags only means the labelled flag is the content, masked staying up means the Tanimoto profile (the reading that
  does not transfer). For the labelled flag: replace the 36 to 72 neighbour tokens by one "has own spectrum of this
  polarity" embedding on the candidate token and keep spectra only for the class-1 own reference, which removes
  about half of the stream. For the Tanimoto profile: drop the neighbours outside class 1.

### 1. GLACIER as a forward model inside the network: predicted-peak tokens with masses

- **Mechanism.** Replace the atom tokens by the candidate's predicted spectrum: for each candidate, GLACIER's 16
  strongest predicted peaks under the query's adduct, energy and instrument, each a token of (Fourier m/z embedding,
  root intensity, rank, energy). Give the query side raw peak tokens with the same m/z embedding beside the mixed
  memory. Peak matching becomes a lookup between two tokens that carry the same number, which attention learns in
  an epoch, and the conditioning problem of §1 disappears because the prediction is made under the query's
  condition.
- **Gap it closes.** The stack's largest evidence the head lacks (§3 table). On novel isomers the fingerprint ties
  by construction; the forward model does not ([M+H]+ isomer reciprocal rank .713 against the fingerprint's .588,
  novel .707 against .458 [local, [bet 1 readouts](../encoder/forward-model-bets.md#bet-1-readouts)]).
- **Honest expectation.** The comparator ([bet 2](../encoder/forward-model-bets.md#outcome-2026-11-14))
  shows a transformer over predicted-peak tokens equals five linear statistics (.623 against .620). So expect the
  head to reach the GLACIER channel's value, not exceed it: this closes the gap to the stack and deletes
  `forward_rerank.py`'s statistics, it is not a new source. That is still the largest measured step available.
- **Smallest experiment.** Predictions for the 2,028 held-out lists and for the top 32 candidates by fingerprint
  cosine plus the truth of each training list (about 520k candidates, the size `predict_comparator_spectra.py`
  already handled for the same tier A molecules); train 4 epochs with predicted-peak tokens in place of atoms on
  truncated lists.
- **Cost [est.].** Prediction about 1 to 1.5 h GPU, training 30 min, half a day of code (token cache, raw peak
  tokens). Tier A is clean: GLACIER's fine-tune held it out.
- **Read.** The 213 against .624; the 1,925 against .569; network alone on validation against .319.
- **Leak to state.** Labelled decoys have memorised-quality predictions, the truth (held out) does not, as noted
  for the comparator; it is the mix met at test.
- **Limits.** A molecule has up to four spectra and conditions: predict once per distinct (adduct, energy grid)
  of the query, which can multiply the prediction count. [M+Na]+ failed GLACIER's bar, so those spectra get no
  predicted tokens and read as a dropped family.

### 2. Take the flags out of the attention: a residual objective with hard lists

- **Mechanism.** Score = a·(fingerprint match, one scalar path) + head(candidate evidence), where the head has no
  flag embeddings and no match token. The fingerprint term explains what it can; the head's gradient then comes only
  from lists the fingerprint misorders or ties. Train on truth plus the 31 candidates nearest the truth in
  fingerprint score, not the whole list, so every step is isomer contrast and holds about four times more
  molecules. This replaces the flag machinery (64 bit keys and values materialised per candidate)
  instead of adding to it.
- **Evidence.** The curriculum washed out because flags and atoms shared one stream (§1.4). Flag dropout cannot fix
  that: 10% family dropout was already on and the head still ignored atoms. The isomer-contrastive GLACIER
  fine-tune failed because its pool decoys were easy from step 200
  [local, [bet 1b](../encoder/forward-model-bets.md#outcome-2026-11-14)]: hardness has to be defined by the
  fingerprint the head would otherwise lean on.
- **Smallest experiment.** Read A is the free version. If it is positive, 4 epochs of the residual head on truncated
  lists, 26 min GPU, a small code change (`exclude` flags plus one scalar and a list sampler).
- **Read.** The 213 against .624. With idea 1's tokens this is the natural training design; with frozen atoms alone
  it is worth running only if read A is positive.
- **Truncation against the design.** The design trains whole lists so the reader layer sees inference-size lists.
  Score the held-out set both ways, whole lists and the top 32 by fingerprint, and keep truncation only if the
  whole-list read is not lower.
- **Adversarial variant (gradient reversal so the readout cannot predict the fingerprint score): no.** The
  fingerprint is correct evidence, not a nuisance; the residual form keeps it and is stable to train.
- **Auxiliary loss worth adding here, not alone:** predict, per query peak, whether the candidate's predicted
  spectrum explains it (labels from the truth's GLACIER prediction). It gives the evidence path a dense target that
  the flags cannot satisfy. Formula prediction is not useful: lists are within 10 ppm and 1,920 of 1,925 held-out
  lists already hold a same-formula competitor.

### 3. De novo candidates and counts inside the training lists

- **Mechanism.** Sample de novo lists for the 14,277 training molecules with the own structure masked, as
  `sample_crossencoder_novo.py` does for the held-out ones; train the class-3 world; add the candidate's de novo
  share and rank as an embedding on its stream token. It is not a prior shortcut: the joint fine-tune and the
  decoder pretraining held tier A out, so the counts are as honest as at test, apart from the encoder's starting
  weights.
- **Gap it closes.** Class 3 is 38% of the metric and de novo share is a top-4 stack input; the head has never seen
  a de novo candidate in training and the fusion gives the counts a weight of .05.
- **Smallest experiment.** First the free per-class read of `fusion/fit/oof.parquet` against the stack. Then
  sampling: `val-novo` took 10.6 min for 990 molecules (`chain.log`), so about 2.5 h GPU for tier A; 4 epochs,
  30 min.
- **Read.** Validation class-3 novel rows and board-like out of fold against .386; held-out class 3 against .366.

### 4. A graph side that trains: unfrozen Graphormer layers or a warm-started small graph tower

- **Verdict: not on the present wiring.** Three local results argue against it: the from-scratch graph ranker
  (stuck at the formula rows), FLARE (trainable tower, 276k molecules, reads spectra, +.002 over version 5), and
  the isomer-contrastive GLACIER fine-tune (.710 against .713). Tier A is 14k molecules. Unfreezing changes the
  weights, not the missing arithmetic.
- **Cost is high.** Featurisation in the loader is 3.4 to 6 ms a structure and a step holds about 2,700 candidates,
  so 9 to 16 s of CPU a step against .5 s of GPU; back-propagating through Graphormer layers for 2,700 graphs does
  not fit 24 GB at this batch. It needs truncated lists (idea 2) and cached features: about a day of code.
- **When it becomes worth it.** After idea 1, with mass on the tokens: fragment-level tokens (GLACIER's fragment
  slots, each the pooled node states of its atom mask plus the fragment's mass embedding) are the form in which an
  unfrozen top layer can receive a useful gradient. Run it then, at a low rate, inside the residual objective.
  Read: the 213 against the idea-1 head.
- **A small graph tower warm-started from the pretrained `GraphDenoiser`: no.** Its likelihood ranks database
  candidates at MRR .38 against .60 for the fingerprint
  [local, [likelihood](../encoder/same-molecule-and-conditions.md#decoder-likelihood-of-database-candidates)],
  it carries no masses either, and it is the tower the from-scratch note already declined to repeat.
- **Atom tokens re-embedded under the query's adduct and instrument** alone: cheap (about 30 min of cache) but
  expected level, since §1.1 holds under any condition. Skip in favour of idea 1, which conditions natively.

### 5. Pretraining peak-substructure alignment on simulated or unlabelled data

- **Mechanism.** Contrastive alignment between a peak token and the fragment token that produced it, on spectra
  simulated from structures, where the peak-to-fragment assignment is exact; on real spectra it is ambiguous
  (several fragments per mass, 63% of peaks unmatched)
  [local, [per-peak fragment targets](../encoder/simulated-spectra-refinements.md#3-per-peak-fragment-targets)].
  GLACIER predictions for 416k COCONUT structures exist from bet 3 (folder
  `outputs/experiments/forward-models/glacier-pool-coconut-finetuned`, contents not opened for this note).
- **Evidence.** For: it is the only source of isomer supervision at scale, and COCONUT is 80% of hidden class 2.
  Against: the earlier per-peak loss on simulated labels did not move the reading on real spectra (.431 against
  .429) [local, [peak supervision](../encoder/peak-substructure-supervision.md#verdict)]; the real-spectrum
  [peak-target screen](../../validation/runs/peak-target-screen.md) is queued with no result recorded; simulated rows hurt when mixed into
  the encoder's memory (novel bit recall .604 → .522)
  [local, [bet 3](../encoder/forward-model-bets.md#outcome-2026-11-14)]; and with idea 1 the alignment is
  already exact by construction (both sides carry m/z), so there is little left to pretrain.
- **Verdict.** Only if idea 4's fragment tokens are built and plateau on tier A. Not before.

### 6. Scale: tier B, longer training, a larger head

- **Evidence says no for the current head.** One epoch saturates it; 8 and 10 epochs are level; noise is level.
  Tier B adds in-sample bits and seen truths whose checks were never run.
- **Yes for an evidence route, later.** Ideas 1 and 4 learn from molecules, not from flags; FLARE's curve rose for
  30 epochs on 276k molecules. If idea 1 improves on tier A and its validation curve is still rising at the last
  epoch, tier B is the next step, with atoms or predictions cross-fitted or the seen probe run first.

### Priors and list context

Keep priors in the fusion. Training truths are all documented library molecules; the pool-row world was refuted on
the board (submission 17, −.011) and prior-driven refits transferred at zero to a sixth. A learned alternative that
does not reintroduce the shortcut does not exist on our data. The constant fusion should lose its switch instead:
with idea 3 and read B the network carries de novo and labelled evidence itself, and the fusion can shrink to the
priors.

## What not to do

| Not this | Why |
|---|---|
| More epochs, larger head, learning-rate changes | Saturated after one epoch; 8 and 10 epochs level |
| Flag dropout schedules or another curriculum | Family dropout was on; the curriculum washed out (.425 against .436) |
| A longer no-flags run as the product | Without read A it may only relearn the fingerprint at great cost (.147 novel after 4 epochs against .436) |
| Unfreezing Graphormer on mass-free atom tokens | Three local precedents, 14k molecules, a day of code |
| Tier B now | Leak checks unrun; the flags route does not need data |
| The head as a GBDT input | Not the direction; +.012 board-like, nothing on the COCONUT metric |
| Priors inside the network | Truths are documented, decoys are pool rows: a shortcut that points the wrong way on the board |
| Checkpoint choice by held-out novel MRR | The ten validations span .417 to .436; use the final epoch |
| Stage 5 (Kaggle path) | No read shows the head above the shipped order |

## Literature

- **MIST / MIST-CF** (Goldman et al., 2023) [lit.]: peaks become useful to a transformer once they carry subformula
  identity; the same point as masses on both sides of idea 1.
- **ICEBERG, GLACIER-style forward models with retrieval** [lit.]: the strongest published isomer rankers score
  candidates by predicted-against-measured spectra, not by a joint embedding of graph and spectrum.
- **JESTR** (Kalia et al., 2025) [lit.]: two-tower contrastive needs candidate negatives and stays weak on isomers.
- **Residual and product-of-experts debiasing in NLI and VQA** (Clark et al., 2019; He et al., 2019) [lit.]: train
  the main model on what a biased shortcut model cannot explain. Idea 2 is that recipe with the fingerprint as the
  shortcut model.
- **Hard-negative mining for cross-encoder rerankers** (monoBERT line, ANCE) [lit.]: negatives from the first-stage
  retriever's own top results; here, the fingerprint's own near-ties.
