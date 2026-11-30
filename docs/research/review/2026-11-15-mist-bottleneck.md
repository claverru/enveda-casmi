# MIST bottleneck and the de novo fusion gate, 2026-11-15

Research only: local docs and CPU reads of files on disk (4 threads, nice 19). Nothing trained, nothing submitted.
Code revision `10a24e2` plus working changes. Probe scripts: `outputs/experiments/mist/bottleneck-probes/`
(`missed_bits.py`, `coconut_cover.py`, `fusion_candidates.py`, `fusion_row_gate.py`, `fusion_count_gate.py`).
Context: [modular joint pipeline](../../validation/runs/modular-pipeline/INDEX.md), [MIST](../encoder/mist.md),
[MIST in training](../encoder/mist-in-training.md), [joint pipeline: what to run next](../encoder/joint-pipeline-next.md),
[submissions](../../validation/submissions/submission-bet4-mist.md), [gap to the top](2026-11-15-gap-to-top.md).

## Verdict

- **The missing bits are radius-2 environments MIST has rarely seen, and it is sure they are absent.** On novel
  molecules the blend's top 64 hold 97% of radius-0 bits, 75% of radius-1 and 41% of radius-2; radius-2 bits are 68%
  of all misses. A missed true bit has a median MIST probability of .001 and sits at median rank 298 of the blend.
  No reweighting, ranking loss, wider token list or longer fine-tune on the same structures reaches them.
- **The lever with the right size is structure coverage through simulated spectra.** It is what made MIST work at
  all (real-only release .117 isomer RR, with 78M simulated spectra .625), and our real-spectra fine-tune added
  +.000 cosine per spectrum on novel molecules against +.10 on relatives. The 1.66M fine-tuned-GLACIER spectra of
  416k COCONUT structures are already on disk and have never been shown to MIST.
- **MIST's ten-peak input is saturated on the test instrument.** 94.8% of enveda-180 training spectra fill all ten
  fragment slots (89.6% of all [M+H]+ spectra), while MIST's cosine still rises .017 per fragment between 6 and 10.
  More tokens, or one token set per molecule merged over its spectra, is the architecture change with evidence.
- **Fusion: the gate is the sample count, not a row classifier.** With 1,024 samples, 72% of the de novo
  candidates that sit above a listed class-2 truth were drawn once or twice; 71 of the 76 class-3 truths were drawn
  five times or more. Dropping de novo-only candidates drawn fewer than 3 times of 1,024 recovers half of the
  class-2 loss and keeps the class-3 gain, with no refit. A row-level "is the truth in the pool" gate from the
  existing features is worth a quarter of that.
- **Not worth a run:** more bit tokens (closed on 11-10 and confirmed here), MIST seed ensembles, the kNN prior
  inside MIST (closed), a per-molecule test-time fit (it is the GLACIER rerank of the pool union again).

## 1. Which bits are missed

140 [M+H]+ validation-300 molecules outside MassSpecGym training (77 novel, 63 relatives), true formula, fine-tuned
MIST pooled over the molecule's spectra, encoder of `encoder-screen-512-gems-3p`
(`next-probes/bits.npz`). 45.4 on-bits a molecule; 10.7% have more than 64. "In top 64" is recall of true bits.

### By Morgan radius

| True bits, novel molecules | Bits | Encoder ↑ | MIST ↑ | Mean ↑ | Missed by the mean |
|---|---|---|---|---|---|
| Radius 0 (atom types) | 752 | .944 | .960 | .969 | 23 |
| Radius 1 | 1,367 | .654 | .737 | .753 | 338 |
| Radius 2 | 1,294 | .338 | .392 | .411 | 762 |

Relatives: .977 / .897 / .700 for the mean, 14 / 122 / 343 missed.

### By radius and training frequency, novel molecules

| Radius | Share of training structures with the bit | Bits | Mean ↑ | Missed |
|---|---|---|---|---|
| 1 | .1-1% | 201 | .478 | 105 |
| 1 | 1-10% | 699 | .715 | 199 |
| 1 | > 10% | 465 | .931 | 32 |
| 2 | .1-1% | 764 | .309 | 528 |
| 2 | 1-10% | 449 | .550 | 202 |
| 2 | > 10% | 55 | .836 | 9 |

- 47% of all novel misses (528 of 1,123) are radius-2 bits carried by .1-1% of the 220k training structures.
- Environments with a heteroatom and an aromatic atom are the worst (.534, 609 misses); pure-carbon aliphatic ones
  are fine (.855).
- By size, novel: ≤ 15 heavy atoms .845, 16-20 .745, 21-25 .707, 26-30 .632, 31-40 .596, > 40 .492.
- By adduct ([blend probe](../encoder/mist-in-training.md#probe-1-blend-of-mist-and-the-encoder), 201 rows): novel
  blend recall [M+H]+ .690, [M+Na]+ .651, [M-H]- .663. MIST alone on [M+Na]+ relatives is .676 against the
  encoder's .841, the one cell where the mean (.808) is below the encoder.

### Where the missed bits rank

| | Missed true bits | Recovered at 96 tokens | at 128 | at 256 | Median rank | Median MIST p | Median encoder p |
|---|---|---|---|---|---|---|---|
| Novel | 1,123 | 17.5% | 26.0% | 45.5% | 298 | .001 | .008 |
| Relatives | 479 | 43.0% | 56.6% | 70.8% | 108 | .002 | .045 |

Blend recall and precision by token count, novel: 64 tokens .688 / .465, 128 .768 / .262, 256 .829 / .142;
relatives .870 / .611, .940 / .339, .961 / .174. Doubling the tokens buys 8 points of recall for 20 of precision
on novel molecules: the 11-10 closure of the token count stands.

**Reading.** The misses are not near the cut. MIST gives them a probability of .001: it has no evidence for
them, because a radius-2 environment is only learnable from structures that carry it, and ten subformula tokens
do not identify it otherwise. That is why the rank loss (blend recall .776 → .779), detach, fragment tokens and
all-spectra training were all level.

## 2. What could raise the recall

### Coverage by the simulated COCONUT set

`outputs/experiments/forward-models/glacier-pool-coconut-finetuned`: 416,232 COCONUT pool structures (none
labelled), 1,664,928 spectra from the fine-tuned four-adduct GLACIER, [M+H]+ and [M-H]-, 20 and 40 eV. Read on the
480 oracle-ladder molecules (Tanimoto of the truth to its nearest structure):

| Molecules | n | Nearest in train | Nearest in the simulated set | Simulated ≥ .7 | Simulated closer than train |
|---|---|---|---|---|---|
| Novel | 226 | .556 | .567 | 28.3% | 48.7% |
| Novel, natural | 16 | .604 | .725 | 56.2% | 75.0% |
| Novel, not natural | 210 | .553 | .555 | 26.2% | 46.7% |
| Relatives | 254 | .845 | .739 | 63.4% | 26.8% |

Joint model found@16 by nearest training structure (480 molecules): ≤ .4 .143, .4-.5 .067, .5-.6 .226, .6-.7 .380,
.7-.8 .372. The step is between .5 and .7; a simulated neighbour above .7 exists for 28% of novel molecules.

- **For:** the release's own ablation (real only .117, with simulated .625); the fine-tune on real spectra moved
  relatives +.10 and novel +.000 per spectrum; blend recall is .870 with a relative and .688 without; the set is
  built; a missed novel bit is carried by a median of 2,967 simulated structures against 1,510 training ones, and
  27% of them are more than twice as frequent in the simulated set.
- **Against:** the same spectra as kNN memory rows lowered novel bit recall .604 → .522
  ([forward-model bets](../encoder/forward-model-bets.md#outcome-2026-11-14)). That failure was neighbour crowding
  in the embedding space. MIST reads only subformulas of the ten strongest peaks, the representation its release
  was already trained on with simulated spectra, so the mechanism differs. The simulated set used GLACIER's
  "Orbitrap" instrument input.
- **Validation under-reads it:** 93% of the novel validation molecules are not natural products, and the hidden
  class 2 is estimated at about 80% COCONUT. Read the natural subset and the E180 replay beside the usual rows.

### MIST's input cap

Annotation cache (`outputs/experiments/mist/annotations`, 1,605,333 training spectra), fragment tokens per spectrum:

| Library | Spectra | Structures | Tokens ↑ | All ten slots full |
|---|---|---|---|---|
| enveda-180 (timsTOF) | 772,438 | 169,385 | 9.80 | 94.8% |
| pluskal_ms2 | 406,929 | 40,205 | 8.97 | 74.5% |
| gnps | 142,632 | 36,192 | 8.94 | 78.5% |
| riken | 130,101 | 8,943 | 6.58 | 42.9% |
| [M+H]+, all libraries | 1,031,560 | 221,745 | 9.54 | 89.6% |
| [M+Na]+ | 83,799 | 19,844 | 6.61 | 44.6% |

- On training spectra the cosine falls .822 → .755 → .704 → .673 at 10, 6, 4, 3 fragments
  ([probe 2](../encoder/mist-in-training.md#probe-2-mist-on-its-own-training-spectra)): still .017 a fragment at
  the cap. Enveda-180 has the lowest in-sample cosine (.774 against .866) while nearly every spectrum is cut at ten.
- Averaging MIST's outputs over a molecule's spectra is worth +.06 cosine on novel molecules (.615 → .677); the
  other spectra carry different fragments, which the model never sees together. MIST's pair features are formula
  differences between tokens, so merged tokens add neutral losses across collision energies.
- Sodium: 6.6 tokens and 27% of spectra with at most three; MIST is behind the encoder there. No lever found beyond
  simulated [M+Na]+ spectra (experiment 4).

### The other candidates

| Candidate | Verdict | Why |
|---|---|---|
| Training data mix | Small | MIST saw every labelled library and adduct but the 21,377 held-out structures; a final refit on all of them is free at packaging. Multiplex (83k structures) is Orbitrap conjugate chemistry and data size is the last lever |
| Test-time adaptation per molecule | No | Fitting MIST on simulated spectra of a test molecule's same-formula pool members is the GLACIER rerank of the union with an extra model in between; class 3 has no truth to simulate |
| MIST checkpoint ensemble | No | The mean with the encoder works because the errors differ (rank correlation .43); two MIST seeds share theirs. Blend weight is flat .25-.75. A simulated-data MIST next to the real one is the only ensemble worth reading, inside experiment 1 |
| kNN neighbours as a prior | Done | It is the encoder half of the mean; inside MIST it was closed |
| Subformula annotation | Inside experiment 3 | Token counts are high except riken, msdial and sodium; the limit on timsTOF is the cap, not the 20 ppm match |

## 3. De novo samples against retrieval

`joint-list-refits-local/scaled`: version 5 refitted 5-fold on each list, candidates rebuilt with their fused
scores (`fusion_candidates.py`). 360 open-regime rows (180 molecules, each once as class 2 and once as class 3 with
the truth taken out of the pool); the other 136 rows keep version 3 and do not change. "De novo-only" = generated,
not in the fingerprint or spectral lists.

| Open-regime rows | Class 2 ↑ | Class 3 ↑ | .45 × class 2 + .38 × class 3 ↑ | Novel class 2 / 3 ↑ |
|---|---|---|---|---|
| `novo-64` by frequency | .801 | .285 | .4688 | .754 / .222 |
| `ranked-1024` | .753 | .347 | .4708 | .679 / .284 |
| `ranked-1024`, de novo-only below the first pool candidate | .796 | .190 | .4304 | .739 / .156 |
| `ranked-1024`, row gate on all row features (5-fold, threshold .6) | .777 | .324 | .4728 | .705 / .264 |
| **`ranked-1024`, de novo-only drawn < 3 times dropped** | **.774** | **.344** | **.4790** | .712 / .279 |
| `ranked-1024`, drawn < 5 times dropped | .777 | .340 | .4789 | .718 / .266 |
| `ranked-1024`, drawn < 10 times dropped | .780 | .320 | .4727 | .718 / .244 |
| Oracle gate (class known) | .796 | .347 | .4901 | .739 / .284 |

- **What moves.** De novo-only candidates in the top 25: 4.2 a row at 64 samples, 8.4 at 1,024; at rank 1 on
  class-2 rows, 10 against 23. Class-2 losses are mostly one place (1 → 2 on 8 rows, 2 → 3 on 7, 3 → 4 on 4).
- **Who displaces.** 140 de novo-only candidates stand above a listed class-2 truth (28 rows): 79 drawn once, 22
  twice, 11 three to ten times, 28 more than ten. Class-3 truths (76, all de novo-only): 1 drawn once, 2 twice, 8
  three to ten times, 65 more than ten. The GLACIER reorder of the list threw the count away: single draws with a
  good simulated spectrum are isomers of the truth, not the truth.
- **A row gate has little to read.** Predicting "truth not in the pool" per row: AUC .82 with every feature, but
  that leans on the fused score, which carries the database priors that favour library molecules on validation;
  spectral features alone give .70, the fused gap .73, the pool leader's margin .72. Class 2 and class 3 here are the
  same molecules, so no de novo-side feature can separate them (sample concentration: AUC .50). On the board the
  classes are different molecules, where concentration may carry more; that cannot be measured on this set.
- **Test.** Test lists hold 160 unique candidates a molecule against 610 and the leader takes 52% of samples, so
  there are fewer single draws to remove and fewer to add: expect a fraction of the validation numbers either way.

## 4. Experiments, ranked

| # | Experiment | GPU | Bar |
|---|---|---|---|
| 1 | MIST fine-tune with the simulated COCONUT spectra | about 1.3 h | novel found@16 +.03 on 2,016 against the 66k control |
| 2 | Count-gated 1,024-sample list in version 5 | none (CPU refit, 45 min) | board-like ≥ `novo-64` + .008 on the 480, class 2 ≥ .60 |
| 3 | MIST with 20 fragment tokens merged over the molecule's spectra | about 2.5 h | held-out novel cosine .677 → ≥ .70 pooled |
| 4 | Only if 1 passes: simulate the same-formula pool and sodium, refit | about 2.5 h | experiment 1's read, again +.02 novel |

### 1. Simulated COCONUT spectra in the MIST fine-tune

- **Change.** `build_mist_annotations.py` gains a reader for the simulated shards (`rows.parquet` SMILES →
  formula, `mzs.npy`, `intensities.npy`; annotate under the structure's own formula) and writes a second cache,
  about 1 min of CPU at 31,600 spectra/s. `finetune_mist.py` from the released weights on both caches, each batch
  half real and half simulated, 66,000 steps, otherwise the `finetune-all-adducts` recipe
  (`mist-variant.sh finetune-simulated-coconut`). Then the decoder fine-tune on it
  (`joint-variant.sh ... --frozen-encoder --frozen-mist`, `MIST_CHECKPOINT`), as `93-joint-66k-mist.sh`.
- **Evidence.** Section 1 (radius-2 rare bits, p .001) and the coverage table; the release's ablation; the
  fine-tune's +.000 on novel molecules.
- **Read.** Against `finetune-all-adducts-66k` (running) and its decoder fine-tune: `probe_mist_isomers.py` on CPU
  for [M+H]+ novel isomer RR (.601 at 22k) and Tanimoto; `missed_bits.py` for novel radius-2 recall (.392 MIST,
  .411 blend); found@16 on 2,016 × 16.
- **Expected.** Novel blend recall .69 → .72-.74, novel found@16 +.03 to +.05, class-3 MRR +.01 to +.02, board
  +.004 to +.008; more if the hidden class 3 is natural-product-like, where coverage rises from 26% to 56%.
- **Bar.** Novel found@16 +.03 and all +.015 on 2,016 against the 66k control; MIST novel isomer RR ≥ +.03. Stop
  if relatives' recall falls more than .01 (simulated rows diluting the real ones); then try a 25% share once.
- **Cost.** MIST 66,000 steps about 35 min (30 steps/s), decoder fine-tune and reads about 45 min.

### 2. Count-gated 1,024-sample list

- **Change.** In `joint-list-refits-local/run.py`, a `frequency-1024` list: the 1,024-sample candidates in count
  order (not GLACIER order), de novo candidates drawn fewer than 3 times removed unless they are in the pool
  lists; `log count` added to the union features of `probe_joint_v5_rerank.py` so the fit reads it. Refit as
  `scaled`.
- **Evidence.** Section 3: +.008 on the open rows with no refit (.4790 against .4708 ungated and .4688 for
  `novo-64`); half of the class-2 loss comes back (.753 → .774) and class 3 keeps .344 of .347.
- **Expected.** Board-like on the 480 about +.006 to +.010 over `novo-64` (.471); on the board +.003 to +.005
  [est.], since test lists are 4× more concentrated.
- **Bar.** Board-like ≥ .479 on the 480 with class 2 ≥ .60 and class 3 ≥ .24. Below that the scaled kernel stays
  closed. The kernel already runs in 105 min; a submission needs the user's approval.
- **Cost.** No GPU; about 45 min of CPU for tables, GLACIER pairs (cached) and the refit.

### 3. MIST with more fragment tokens, merged over spectra

- **Change.** `mist/annotation.py` and `build_mist_annotations.py`: one token set per structure × adduct, the 20
  strongest distinct subformulas over the molecule's spectra (maximum intensity per subformula), in place of ten
  per spectrum; `mist/model.py`: the pair block over 210 unordered pairs instead of 66 (the model has no
  positions, so the released weights load unchanged). `finetune_mist.py` on the new cache, 66,000 steps.
  Profile first: the pair block grows 3.2×, expect 60-90 ms a step.
- **Evidence.** The cap table (94.8% of enveda-180 spectra cut at ten), the fragment-count curve, pooling worth
  +.06 on novel molecules. `94-mist-pooled.sh` (queued) trains the output average; if it gains nothing, this still
  stands, because the average never shows the model the other spectra's fragments.
- **Expected.** Pooled novel cosine .677 → .70-.72, most on enveda-180-like molecules; board unknown until the
  E180 replay is read.
- **Bar.** Pooled held-out novel cosine ≥ .70 and [M+H]+ novel isomer RR ≥ +.02 against the 66k control; then the
  decoder fine-tune at novel found@16 +.02.
- **Cost.** About 1.5-2 h for the MIST run at the profiled speed, 45 min for the decoder fine-tune and reads.

### 4. Wider simulation, only if experiment 1 passes

- **Change.** `simulate_glacier_pool.py` on the pool members that share a formula with the encoder's top
  formulas of the test and validation molecules (the bet-4 union, up to 2,000 a molecule), with [M+H]+, [M+Na]+
  and [M-H]-; add to experiment 1's cache and refit. Choosing which public structures to simulate from unlabelled
  test spectra needs the user's ruling; the formula-blind version is a mass-stratified pool sample of the same
  size.
- **Evidence.** Experiment 1's result; sodium is MIST's weakest adduct (isomer RR .532 against the encoder's
  .678, 6.6 tokens a spectrum) and has no simulated spectra at all.
- **Expected.** A further +.02 novel found@16; [M+Na]+ isomer RR to the encoder's level.
- **Cost.** Simulation 35-45 min per 1.6M spectra (measured for the COCONUT set), MIST and decoder 1.3 h.

## Order

Experiment 2 now on CPU. Experiment 1 as soon as the 66k control finishes; experiment 3's code while it trains.
