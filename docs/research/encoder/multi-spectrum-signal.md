# A training signal for sets of spectra: identity and complementarity (research, 2026-11-13)

What signal tells the encoder that a set of spectra is one molecule while it still uses everything the different
spectra show. Code read at revision `2227ec1` plus working changes; one CPU probe on the reference screen's final
checkpoint (4 threads, nice 19, no GPU, nothing trained); metadata counts with Polars. No peak lists were loaded.

Tags: **[code]** read from `src/`; **[local]** from repo docs and saved probe summaries; **[probe]** measured here
(scratch scripts, not kept; method under [Probes](#probes)); **[memory]** literature recalled, not re-read;
**[inference]** my reading; **[est.]** my estimate.

**Status, 2026-11-14.** Design 1 (sibling term, weight .025) ran: class-1 identity rose (same adduct hit@1 .897 →
.919, opposite polarity .006 → .053) but bit recall fell .039 at epoch 1, so it was stopped. The light retry was
stopped in epoch 0 and design 4 (separate identity projection) was built but never run. Results: [simulated-fragment
stage](../../validation/runs/simulated-fragments.md#prior-and-identity-variants-on-the-stages-weights).

## Verdict

- **Identity across adducts is absent, and nothing trains it.** Sibling queries of one molecule have cosine .88 with
  the same adduct, .70 with another adduct, .69 across polarity; the best foreign bank row sits at .87. The retrieval
  loss only sees the 256 nearest rows, which are same-adduct rows of other structures, and the pretraining stages
  put no loss on the query at all.
- **Complementarity exists today in one place: the average of the per-spectrum neighbour priors.** A set beats one
  spectrum by +.037 bit recall through the prior (+.049 with four or more spectra, +.060 when both polarities are
  present). The encoder's own reading gains +.005 from a set. The decoder's token memory cuts the median test
  molecule from about 300 tokens to 128.
- **The two halves do collide in the current design, and the probe shows where.** The prior gains most from a set
  exactly where sibling queries are farthest apart (other adduct, opposite polarity), because they fetch different
  neighbours. A plain invariance term on the query would remove that. So identity has to be asked softly (match any
  sibling, not every sibling) and checked against the prior's set gain.
- **Cross-adduct identity is worth less at test than the .05 suggests.** 93% of visible-test molecules have an
  [M+H]+ spectrum, and 95% of the closest-to-test library's spectra have a public spectrum with the same adduct; the
  class-1 gap is across instruments (.32 against .93) [local]. Only labelled data has cross-instrument pairs (4,841
  structures), so the identity term needs real spectra, not only simulated ones.
- **Ranking:** (1) a sibling term inside the existing retrieval loss on labelled sets; (2) the same loss in a
  simulated family stage, with a subset structure term; (3) cross-spectrum replaced-peak prediction through the
  mixer; (4) a separate identity projection, only if 1 costs the prior. Plain multi-view contrast on pooled
  embeddings and stand-alone conditioned reconstruction are not recommended.
- **First experiment:** the sibling term in one encoder-only screen from the reference stage weights. About 1 h of
  GPU and 1-2 h of code. It decides whether query-space identity can be had without cost to the prior, which every
  later design depends on.
- **Measuring caveat found on the way:** the own-reading recall (.448) depends on the head's scale against the
  marginal prior. At 3-5 times the scale the same head reads .47 from one spectrum and .50 from a set. Compare own
  readings at their best scale.

## 1. Diagnosis

### What the code does with a molecule's spectra [code]

| Step | Where | Across spectra |
|---|---|---|
| Peak tokens | `LightPeakEncoder`, `SpectrumBackbone.spectrum_context` | Each spectrum alone. Every token carries the precursor m/z, the loss `precursor − m/z`, energy and an additive adduct embedding; neutral mass is never an input |
| kNN query and prior | `EmbeddingMemory.search`, `.prior` | One query per spectrum (its precursor token), 32 neighbours each, own structure masked; the molecule's prior is the mean of the per-spectrum priors |
| Retrieval loss | `EmbeddingMemory.retrieval_loss` | Per spectrum, over its 256 fetched rows with `softmax(Tanimoto / .05)` targets; siblings are masked and other-adduct rows are never fetched |
| Own reading | `BitPredictor.logits` | Per-peak head, log-mean-exp within a spectrum, then the mean of the spectra's scores. No token has seen another spectrum |
| Token memory | `SpectrumEncoder.spectrum_memory` | All peak tokens of the set, cut to the 128 strongest by per-spectrum relative intensity, one mixing layer. Read by the formula head, the bit-token detector and the decoder; trained by the formula loss alone until stage 3 |
| Training sets | `MoleculeDataset.__getitem__` | One (structure, library) group, a geometric number of its spectra (mean 4, at most 16) |
| GeMS stage | `pretrain_encoder.py` | Single spectra, no adduct, no set, no loss on the query |
| Simulated stage | `train_simulated_stage.py` | 2 spectra per structure with independently drawn metadata; BCE on the mean of the two readings, formula loss on the mixed summary; no loss on the query, no term between the two spectra |

So the only cross-spectrum computation is one mixing layer that the bit path and the query never read, and the only
place two spectra of a molecule meet in a loss is as two terms of an average.

### How often sets are mixed [probe]

| Data | Spectra per molecule, mean | ≥ 2 spectra | ≥ 2 adducts | Both polarities | ≥ 2 energies | Both instrument kinds |
|---|---|---|---|---|---|---|
| Visible test (238 molecules, 772 spectra) | 3.2 | .90 | .33 | .31 | .90 | |
| Labelled structures (273,017; 2.39M spectra) | 8.8 | .94 | .54 | .34 | .86 | .018 (4,841) |
| Labelled (structure, library) groups, the training unit (326,301) | 7.3 | .89 | .51 | .33 | .77 | .007 |

- The usual test set is one adduct at several energies; a third also cross polarity. 7% of test molecules have no
  [M+H]+ spectrum. Test adducts: [M+H]+ 593, [M−H]− 133, [M+CH2O2−H]− 26, [M+Na]+ 15, others 5.
- Bank coverage by adduct, share of labelled structures: [M+H]+ .895, [M−H]− .363, [M+Na]+ .092, [M+CH2O2−H]−
  .046, [M+NH4]+ .030, [M+Cl]− .026, [M+K]+ .015.

### What a set adds today [probe]

Reference screen `encoder-screen-512-gems-3p-simulated`, final checkpoint, 2,016 validation molecules (4,693
spectra, 1,025 molecules with two or more). Each spectrum is read alone and as part of its set; top-64 bit recall.
The full readout reproduces the logged value (.7176 against .7174).

| Molecules | n | Readout | One spectrum ↑ | Set, as pooled today ↑ | Set − one ↑ | Best single spectrum (oracle) ↑ |
|---|---|---|---|---|---|---|
| ≥ 2 spectra | 1,025 | prior alone | .693 | .730 | +.037 ± .002 | .758 |
| | | own reading, marginal prior | .441 | .445 | +.005 ± .001 | .470 |
| | | full readout | .696 | .729 | +.033 ± .001 | .756 |
| ≥ 2 spectra, novel | 479 | prior alone | .574 | .612 | +.038 ± .003 | .640 |
| ≥ 4 spectra | 359 | prior alone | .676 | .724 | +.049 ± .003 | .767 |
| One adduct, ≥ 2 energies | 202 | prior alone | .696 | .717 | +.020 ± .004 | .748 |
| ≥ 2 adducts, one polarity | 223 | prior alone | .682 | .729 | +.047 ± .005 | .766 |
| Both polarities | 295 | prior alone | .675 | .735 | +.060 ± .004 | .765 |

With the first k spectra of the 359 molecules that have four: prior alone .685, .696, .709, .717; own reading .426,
.429, .428, .429.

Agreement between two siblings, top-64 bits, and their query cosine:

| Sibling pair | Pairs | Query cosine | Own reading, Jaccard | Prior, Jaccard |
|---|---|---|---|---|
| Same adduct, same energy | 1,953 | .88 (all same-adduct) | .76 | .65 |
| Same adduct, other energy | 2,562 | | .73 | .60 |
| Other adduct, same polarity | 1,301 | .70 | .65 | .51 |
| Opposite polarity | 1,594 | .69 | .63 | .46 |

- **The prior is where sets pay, and it pays by diversity.** The gain rises as the siblings' neighbour lists
  overlap less: +.020 within one adduct, +.047 across adducts, +.060 across polarity.
- **The fusion is crude.** The best single spectrum's prior beats the set mean by .03; geometric and maximum
  pooling of the priors are level with the mean (.727 against .730). Which spectrum to trust is unused information.
- **The own reading is the same answer from every spectrum.** Each spectrum is trained to give the whole
  fingerprint, so siblings agree (.73) and their mean adds .005.

The own reading's set gain is hidden by its scale. Own-reading recall on the 1,025 sets, head multiplied before the
marginal prior is added:

| Head scale | One spectrum ↑ | Set ↑ | Set − one ↑ |
|---|---|---|---|
| 1 (as deployed) | .441 | .445 | +.005 |
| 2 | .471 | .487 | +.016 |
| 3 | .474 | .501 | +.028 |
| 5 | .461 | .505 | +.044 |
| 100 (head alone) | .386 | .455 | +.069 |

The head's scores are small corrections sized for a kNN prior; against the marginal they are under-weighted. With
the weight raised the spectra do complement each other (+.03 to +.07). Whether the prior-dropout screen's .536 is a
better reading or a larger scale is not checked [inference].

Per-spectrum recall by query adduct: prior alone [M+H]+ .701, [M−H]− .723, [M+NH4]+ .660, [M+CH2O2−H]− .633,
[M+Na]+ .598, [M+K]+ .586, [M+Cl]− .550. The adducts with thin banks and poor fragmentation read worst; [M−H]−
does not, although it reaches only 36% of the structures.

### Where each half is lost

| Half | Where | Evidence |
|---|---|---|
| Identity | The query space. Other-adduct siblings rank below the foreign neighbourhood | hit@1 .90 same adduct, .05 other adduct, .005 opposite polarity; cosine .70 against .87 for the best foreign row [local, probe] |
| | No objective reaches it. Fetched rows are same-adduct, the own structure is masked, pretraining never trains the query | [code] |
| | Inputs are in precursor coordinates; the adduct enters by addition | [code]; [same-molecule retrieval research](same-molecule-retrieval-research.md#2-cross-adduct-invariance) |
| | Across instruments, even with the same adduct | .32 against .93 [local] |
| Complementarity | Own reading: no cross-spectrum token, mean of complete answers, scale too small to count | +.005 from a set [probe] |
| | Prior: late mean of independent retrievals, no weighting | oracle best single +.03 above the mean [probe] |
| | Token memory: 128-token cut by relative intensity, so equal masses repeated across energies take slots that weak unique peaks lose; one mixing layer trained by the formula loss | 83% of visible-test molecules exceed 128 tokens, median 303, assuming the 100-peak cap [probe, est.]; duplicate share not measured |
| | Earlier pooling variants | `pool` level, `fusion` −.006, `molquery` −.015, `centroid` −.017 [local]; all judged on prior-dominated metrics |

### What the literature adds [memory, except where the linked note verified it]

- **Symmetric contrast keeps what views share.** InfoMin (Tian et al. 2020) and the multi-view analysis of Tsai et
  al. (2021) say so directly; FactorCL (Liang et al. 2023) and CoMM (Dufumier et al. 2024) add terms for
  view-unique and joint information because plain contrast drops them. That is the complementarity half.
- **Part-to-whole targets do not.** DINO and iBOT train a crop to predict the teacher's view of the whole image;
  the student must infer what it does not see. With labels the "whole" is the structure, so a per-view or
  per-subset structure loss is the supervised form. Objective H here was the unsupervised form on GeMS halves and
  transferred like the others (+.009) [local].
- **Matching any positive, not all.** MIL-NCE (Miech et al. 2020) puts the sum over positives inside the
  logarithm, so an anchor is satisfied by its closest positive. For spectra this lets a high-energy spectrum match
  its nearest sibling without being forced onto every other condition.
- **Invariant and variant subspaces.** LooC (Xiao et al. 2021): enforced invariances hurt tasks that need the
  factor; separate spaces fix it [verified in the linked note].
- **Spectra.** MVP's consensus spectrum lifts retrieval rank@1 from 26.4 to 36.0%; SpecEmbedding combines
  same-compound SupCon with a Tanimoto term and still fails mostly on adduct mismatch; MS2DeepScore 2.0 bridges ion
  modes by training on cross-mode Tanimoto pairs with conditions kept as inputs [verified in the linked note].
  SIRIUS merges a compound's spectra across energies before analysis.

## 2. Designs, ranked

### 1. Sibling term in the retrieval loss, on labelled sets

- **Objective.** For spectrum i with query q_i: positives P_i are the other spectra of its structure in the batch,
  plus up to 4 bank rows of the structure drawn from other adducts or the other instrument kind (bank keys,
  detached). Negatives N_i are the 256 fetched rows (own structure already masked) and the batch's other molecules.
  `L = −log( Σ_P exp(40 q_i·k_p) / (Σ_P exp(40 q_i·k_p) + Σ_N exp(40 q_i·k_n)) )`, averaged over spectra with a
  positive, added at a quarter of `retrieval_weight`. The sum over positives is inside the logarithm (any sibling,
  not all). `search`, the prior and the Tanimoto-ranked term are unchanged, so the truth stays out of the prior.
- **Why this form.** It is the limit case of the existing target (a sibling is a Tanimoto-1 row), it scores the
  sibling against the best foreign bank row, which is what the hit@1 probe and a class-1 decision measure, and the
  fetched rows are isobaric rivals (92.5% of queries have another structure within 10 ppm [local]).
- **Data.** Labelled only. It is the one source of real cross-instrument pairs.
- **Stage.** Stage 2 (the encoder-only fine-tune), carried by stage 3 without extra code because it is part of the
  retrieval loss. It is not a GeMS or simulated-stage signal; design 2 is its pretraining form.
- **Class 1.** Direct: cross-adduct and cross-instrument match and the margin over foreign rows. **Class 2.**
  Through the prior, sign unknown: single queries may reach more of the bank, the set's diversity may shrink.
  **Class 3.** No new path; the query is also a peak token the mixer reads, which is the known risk.
- **Shortcuts.** Neutral mass (precursor minus the adduct shift) links siblings without reading fragments; the
  isobaric fetched rows limit it. Same-library siblings share acquisition quirks, hence the bank positives.
- **Cost.** One CSR index of bank rows by structure (2.19M integers), a gather of 4 rows per spectrum; no
  measurable step time.

### 2. Simulated family stage

- **Data.** The original simulator (the energy-aware one lost), K = 4 spectra per structure instead of 2, the
  family forced onto two adducts (two draws each). Batches of 128 structures drawn by formula family: .85 of the
  1M structures share a formula with another, .60 sit in families of 8 or more [local]. Energy-spread families wait
  for an energy-aware simulator that holds the peak count.
- **Objective.** Three terms replace the stage's current two.
  - Structure, part to whole: the fingerprint BCE on the reading of a random non-empty subset of the family (1 to
    4 spectra) instead of always both.
  - Formula loss, unchanged.
  - Family retrieval: the in-batch form of `retrieval_loss` on the query. Candidates are all other spectra of the
    batch, logits `40 × cosine`, targets `softmax(Tanimoto / .05)`; siblings enter at Tanimoto 1 and same-formula
    isomers at their true similarity.
- **Why.** The query decides the bits through the prior and gets no pretraining signal today. This gives it one
  with unlimited structures, cross-adduct positives by construction and isomer negatives that the precursor mass
  cannot separate. Both terms are anchored to the structure, so neither asks two views to be equal beyond what the
  structure implies.
- **Stage.** The simulated stage, before the screen.
- **Class 1.** A cross-adduct start for the query; no instrument realism. **Class 2.** A query trained on isomer
  families, and a head that has read single spectra and sets. **Class 3.** Indirect.
- **Shortcuts.** Simulated siblings share exact fragment masses, so matching is copying unless the adducts differ;
  the forced two-adduct family covers half the pairs. The simulator's unexplained peaks are random per spectrum,
  which is easier than real noise.
- **Risk.** Washout: every stage variant's lead vanished in the screen, and the screen's own retrieval loss
  rebuilds the query on same-adduct neighbours. It should be run with design 1 in the screen, not instead of it.
- **Cost.** Simulation about 8 min on 16 workers; stage about 50 min for 1M structures and 3 passes (26 min with 2
  spectra), about 12 GB; screen 48-56 min [est.].

### 3. Cross-spectrum replaced-peak prediction (set-level masked modelling)

- **Objective.** In each set with two or more spectra, one spectrum is the target. Half of its peaks become probes:
  each real probe is paired with a fake (the GeMS stage's `clean` donor draw; on simulated rows a fragment of a
  same-formula isomer, or the true fragment under the wrong adduct shift). A probe token is its mass, loss and the
  target's adduct and energy context, with no other peak of the target; it attends to the sibling spectra through
  the mixing layer, and a linear head says real or fake (BCE). This is the replaced-peak task across spectra,
  conditioned on adduct and energy; it covers "cross-view prediction", "set-level masked modelling" and
  "conditioned reconstruction" in one discriminative form.
- **Data.** Labelled sets (no structure label needed) and simulated families.
- **Stage.** Next to the simulated stage's losses.
- **Class 3** is the target: it trains the mixing layer and the token memory, which only the formula loss trains
  before stage 3. **Class 1 and 2:** little, through the body.
- **Shortcuts.** Equal masses across energies can be copied; hide sibling peaks within 10 ppm of the probe for half
  the probes. Intensity and mass-range cues, as in [donor selection](electra-donor-selection.md).
- **Why third.** Nine single-spectrum objectives on GeMS did not beat the replaced-peak task, and `heldout` tied
  [local]. Its read is the decoder benchmark after a stage-3 fine-tune, the most expensive read here.
- **Cost.** About +30% on the stage step [est.].

### 4. Separate identity projection (LooC-style)

A second linear map of the precursor token to a 128-d identity embedding, trained by design 1's term; the query and
its prior are left alone, and a second bank buffer (2.19M × 128, .56 GB) serves class-1 matching. It keeps the
adduct-specific neighbourhoods that the prior's set gain comes from. It adds a head, a buffer and an inference
path, so it is the fallback if design 1 gains identity and loses the prior.

### Not recommended

- **Multi-view contrast on pooled embeddings, with or without leave-one-out pooling.** A pooled target is off the
  single-spectrum key distribution (`molquery` −.015, `centroid` −.017), and full invariance removes the diversity
  behind the +.047 to +.060 set gain. Design 1 is its per-row, any-positive form.
- **Energy- or adduct-conditioned reconstruction of a spectrum from itself.** No identity term; the replaced-peak
  task already covers it; the energy-aware simulator lost.
- **Rescan contrast on GeMS.** Same-adduct, same-instrument matching is already .90
  ([better use of GeMS](gems-better-use.md#3-rescan-consistency)).

### Not training signals, but shown by the probe

- **A weight per spectrum in the prior's average.** The oracle best single spectrum is +.03 above the mean. The
  [learned prior weight](../../validation/runs/simulated-fragments.md) under test is per molecule; per spectrum is the same
  idea one level down.
- **Merging equal-mass tokens across spectra before the 128-token cut** (the consensus spectrum of MVP), so weak
  unique peaks keep their slots. Needs the duplicate share measured first.
- **Neutral mass in the context** in place of the precursor m/z, if design 1 cannot bridge adducts with the
  current inputs.

## 3. How to measure

Bit recall follows the prior, so it is only the guard. Three reads, all on a finished screen:

| Read | Tool | Baseline (two screens) | Noise |
|---|---|---|---|
| Identity: memory-query hit@1, other adduct same polarity; opposite polarity; AUC of best reference against best bank row; same adduct as guard | `probe_same_molecule.py` | .051 / .043; .005 / .006; .823 / .821; .900 / .897 | about .01 on other-adduct hit@1 (two screens differ by .008; 525 molecules); .003 on the rest |
| Identity across instruments, same adduct | `probe_retrieval_controls.py` | .324 (stage 3, `ft-gate-h`) | not measured |
| Complementarity: set minus one spectrum, prior alone and own reading at scale 5, on molecules with ≥ 2 spectra | per-spectrum variant of `probe_prior_head_swap.py` ([Probes](#probes)) | +.037; +.044 | ± .002 per molecule |
| Guard: paired bit recall, all and novel | `compare_screens.py`, [protocol](experiment-protocol.md#3-protocol) | | σ .0020 / .0025 |
| Guard: prior effect | `probe_prior_head_swap.py` | | ± .0013 |

Own-reading recall for any direct-path claim: sweep the head scale (1, 2, 3, 5) and compare the best values, or the
marginal's weight decides the result.

Go and stop for the first experiment, against `encoder-screen-512-gems-3p-simulated`:

| Outcome | Condition | Next |
|---|---|---|
| Stop early | Paired bit recall ≤ −.002 on all and on novel molecules at epoch 3 | Design 4 (projection), same read |
| Identity go | Other-adduct hit@1 ≥ .20 and opposite-polarity ≥ .05 (15 σ and far above base), AUC ≥ .84, same-adduct hit@1 ≥ .887 | |
| No harm | Final paired bit recall within ± .004 (a tie passes: the claim is identity at no cost), prior effect ≥ −.0026, prior set gain ≥ +.030 | |
| Go | Identity go and no harm | Design 2 with design 1 kept in the screen; cross-instrument read |
| Identity without the prior | Identity go, a guard fails | Design 4 |
| No identity | Other-adduct hit@1 < .10 | Neutral mass in the context, once; then stop the line |

## 4. First experiment

Design 1 in one screen.

- **Change** (code copy under `outputs/experiments/`, as the other screen variants): a bank-row index by structure
  built at fit start; the sibling term in `SpectrumEncoder.neighbour_prior` next to `retrieval_loss`; one logged
  scalar.
- **Run.** `encoder-screen-512-gems-3p-simulated-sibling-term`: the reference screen from
  `simulated-stage-512-gems-3p/encoder.pt` with the term as the only change.
- **Reads.** The protocol's epoch-3 rule; at the end `probe_same_molecule.py`, `probe_prior_head_swap.py` with the
  reference, and the set-gain read.
- **ETA.** 1-2 h of code; 48 min of GPU to the epoch-3 decision, 56 min to the end; probes about 10 min
  (same-molecule probe on GPU, the rest on CPU) [est.]. About 1 h 10 min of GPU once the queue is free.

## Probes

- **Set and single readings.** As `probe_prior_head_swap.py` (same checkpoint loading, bank search and neighbour
  masking), but `BitPredictor.logits` and `EmbeddingMemory.prior` are called with every spectrum as its own
  molecule; sets are then pooled offline as the model does (mean of head scores, logit of the mean prior). About
  2 min on 4 threads, 4 GB.
- **Counts.** Polars on `data/prepared/spectra-v3-9f0d26c510ae/spectra.parquet` (test adducts, precursor error ≤
  20 ppm, metadata columns only) and on the visible test's identifiers, adducts and peak-list lengths.
- **Existing summaries.** `outputs/training/probe-same-molecule-encoder-screen-512-gems-3p/summary.md` and
  `-simulated/summary.md`.
