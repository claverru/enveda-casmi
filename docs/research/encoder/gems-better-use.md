# Using GeMS for what simulated spectra cannot give (research, 2026-11-13)

How GeMS-A should be used now that the [simulated-fragment stage](../../validation/runs/simulated-fragments.md) gives gains
of the same size as the replaced-peak (ELECTRA) pretraining, for the three encoder questions: embedding match
(class 1), fingerprint match (class 2), decoder representation (class 3). Read-only on code and run outputs; three
CPU probes on GeMS-A metadata, 12,000 peak-list pairs and the pool's formulas; nothing trained. Code revision
`2227ec1` plus working changes.

Tags: **[probe]** measured in this session, **[local]** from repo docs, code or logs, **[memory]** literature from
memory and not re-fetched, **[est.]** my estimate.

## Verdict

- **GeMS has one thing a simulator cannot make: real spectra of molecules no library holds.** It has no structure,
  adduct, energy or instrument label, it is 97% Orbitrap and positive only, and its run structure does not yield
  clean same-compound or isomer pairs beyond rescans [probe]. So its value is real peaks with a structure target we
  have to supply ourselves.
- **Top direction: distil the retrieval pipeline into the encoder on GeMS.** Label GeMS spectra with the
  posterior-weighted fingerprint of their mass-consistent pool candidates (the stage-3 encoder plus the ±10 ppm
  pre-ranker), and train these rows in the simulated stage with its own losses. Simulated rows have a true
  structure and a fake spectrum; these rows have a real spectrum and an uncertain structure. The teacher is much
  stronger than the student on exactly this: the mass-filtered database ranking puts the truth first for .32 of
  molecules (novel .15), against .04 for the encoder's fingerprint alone [local]. It merges three of the candidate
  directions (pseudo-labelling, weak supervision over candidates, the realism anchor) into one, and it replaces the
  replaced-peak task instead of adding to it.
- **GeMS-A cannot close the class-1 gap.** That gap is cross-instrument (.93 within an instrument kind, .32 across)
  [local]; GeMS-A has no identity across runs and almost no timsTOF. Rescans are the only reliable positives, and
  same-instrument matching is already .90.
- **New self-supervised objectives are closed.** Nine were screened against donor ELECTRA and none beat it; more
  passes add nothing [local].
- **First experiment:** the simulated stage from random init (is ELECTRA redundant?), about 1 h of GPU, together with
  a no-training read of whether the candidate-snapped target beats the encoder's own fingerprint on the held-out
  lists (about 10 min). [Details](#first-experiment).

## 1. What a GeMS-A record holds

| Field | Content | Kept in `data/prepared/gems-a` |
|---|---|---|
| `spectrum` | top 128 peaks (m/z, intensity) | strongest 100 up to precursor + 2 Da |
| `precursor_mz` | float32 | yes |
| `RT` | seconds within the run | yes (`rt.npy`) |
| `name` | run, for example `MSV000088040_Blank_08_PlateC_no_inj`; rows are grouped by run in RT order | no |
| `charge` | always 1 in a 1-in-997 sample [probe] | no |
| `instrument accuracy est.` | 2.6e-5 to 9.6e-5 (5-95%), units undocumented [probe] | no |

No adduct, collision energy, instrument name or polarity field (all positive). Blanks are present (the first run is
a no-injection blank).

## 2. Probes

Four contiguous 200,000-row blocks (rows 0, 14M, 28M, 40M; 599 runs, 800,000 spectra), a random 200,000-row sample
for the mass reads, and the 85,762,833-row pool.

### Run structure gives rescans, not adduct pairs or isomer pairs [probe]

| Same-run partner | Share of spectra | Chance control | Reading |
|---|---|---|---|
| Same precursor (10 ppm), within 30 s | .665 | | rescans of one feature; matches the earlier .67 |
| Same precursor, more than 120 s away | .496 (both kinds .419) | | not usable as isomer negatives, see below |
| +21.9819 ([M+Na]+ of an [M+H]+), within 6 s | .026 | .019 at 60-72 s | at most a third of the pairs are real |
| +17.0265 ([M+NH4]+), within 6 s | .025 | .016 | the same |
| +37.9559 ([M+K]+), within 6 s | .003 | .003 | none |
| −18.0106 (in-source water loss), within 6 s | .048 | .037 | a quarter real |
| +14.0157 (CH2, a homologue: negative control) | .050 | .050 | the control behaves |

Cosine between the two spectra of a same-precursor pair (square-root intensities, 0.02 Da bins, peaks below the
precursor; 5,996 pairs each):

| Pair | p10 | Median | p90 | Above .9 | Below .5 |
|---|---|---|---|---|---|
| Within 30 s | .69 | .91 | .98 | .53 | .04 |
| 30-120 s | .59 | .88 | .97 | .44 | .07 |
| More than 120 s | .47 | .84 | .96 | .32 | .11 |

- **Rescans are real replicate noise.** A tenth of them fall below cosine .69. This is the only clean positive
  signal in the data.
- **Far pairs are mostly the same ion again** (background ions, tailing, carry-over), not separated isomers: their
  cosines overlap the rescans'. A "same mass, different retention time" negative would be wrong most of the time.
- **Adduct pairs cannot be mined by mass difference and co-elution.** Only .007-.009 of spectra sit above the
  chance rate, and class 1 does not need them: 95.3% of `enveda-np-examples` spectra have a same-adduct reference
  [local].

### Mass-consistent candidates: many, unless the natural-product prior is used [probe]

Candidates within ±10 ppm of each GeMS precursor's neutral mass under one adduct hypothesis:

| Hypothesis | Labelled structure (273,615) | Pool (85.8M): any / median count / median formulas | COCONUT pool rows (416,977): any / median |
|---|---|---|---|
| [M+H]+ | .635 | .981 / 1,449 / 7 | .717 / 4 |
| [M+NH4]+ | .510 | .939 / 788 / 4 | .652 / 3 |
| [M+Na]+ | .364 | .755 / 131 / 3 | .417 / 0 |
| Decoy (shifted .3 Da) | .034 | .154 / 0 / 0 | .041 / 0 |

By precursor m/z under [M+H]+:

| m/z | Share of GeMS-A | Labelled candidate | Median pool candidates | COCONUT candidate / median |
|---|---|---|---|---|
| under 200 | .43 | .47 | 440 | .60 / 1 |
| 200-300 | .24 | .78 | 5,840 | .80 / 8 |
| 300-450 | .20 | .84 | 3,033 | .87 / 15 |
| above 450 | .13 | .57 | 221 | .72 / 3 |

- **GeMS-A is small-molecule heavy.** Median precursor 224; only .32 above m/z 300, where the test sits (neutral
  mass median 348 [local]).
- **GeMS masses are real chemistry:** .98 have a pool candidate against .15 for the decoy, .64 a labelled one
  against .03.
- **A bare candidate set is a weak label.** A median of 1,449 structures in 7 formulas says little more than the
  formula, which the encoder already ranks first at .90 [local]. It needs a posterior over the candidates, so weak
  supervision here is the same thing as pseudo-labelling with the candidate set as its support.
- **The COCONUT subset is tight** (median 4, 15 at m/z 300-450) and is the natural-product prior the test rewards;
  it is a strong feature of that posterior, not a label by itself, since GeMS is not natural products only.

## 3. Directions, ranked

| # | Direction | What it teaches beyond simulation | Classes | Verdict |
|---|---|---|---|---|
| 1 | Pipeline distillation: candidate-snapped pseudo-labels in the simulated stage | real peaks (the simulator leaves .64 of real peaks unexplained [local]) tied to a structure target the encoder alone cannot produce | 2, 3 | **build** |
| 2 | Same stage with the encoder's own predictions as targets (noisy student) | real peaks only; no new structure information | 2, 3 | control of 1, not a line |
| 3 | Rescan consistency on GeMS (`rescan`, designed, never run) | real replicate noise | 1 (margin) | low: no measured need |
| 4 | Merged multi-task, GeMS as realism anchor | nothing measured to anchor | all | only as stage economy, after experiment 0 |
| 5 | Bare multiple-instance loss over candidates | about the formula | 2 | folded into 1 |
| 6 | New self-supervised objectives; retention order | polarity (retention order) | 3 | closed |
| 7 | GeMS to fit the simulator | unconditional statistics only | 2 | no: labelled spectra do it better |
| 8 | Adduct or isomer pairs from run structure | | 1, 2 | no: not minable [probe] |

### 1. Pipeline distillation

- **Intuition.** The simulated stage shows the encoder structures without spectra. GeMS can show it spectra without
  libraries. What is missing is the target, and we already own a strong one: the retrieval inference. It uses
  information the encoder never has (the exact-mass filter, the pool, the database priors), so its ranked list is a
  better structure estimate than the encoder's fingerprint. Distilling it puts that information where classes 2 and
  3 read it: the predicted bits.
- **Local evidence.**
  - Teacher against student: truth first for .32 of molecules with the ±10 ppm filter and top 25 for .74 (novel .15
    and .57), against hit@1 .04 and median rank 21 for the fingerprint alone
    ([same-molecule recognition](same-molecule-and-conditions.md)).
  - A wrong top candidate is nearly always an isomer, so most of its bits are right; the encoder's limit is reach
    away from the library, not the target ([identity objective](encoder-identity-objective.md)).
  - The ELECTRA gain was composition and rare bits on far molecules
    ([GeMS pretraining gain](gems-pretraining-gain.md)), which a formula-and-fingerprint target on the same spectra
    covers directly.
  - Candidate rankers fitted on training molecules over-trust in-sample features
    ([stage-4a audit](stage4-4a-audit.md)); GeMS rows are honest by construction, since no GeMS spectrum is in the
    bank.
- **Design.**
  - Rows: GeMS-A at precursor m/z 200 or more, blanks dropped by run name, one spectrum per feature (the rescans
    collapse .67 of the rows).
  - Teacher: a stage-3 checkpoint with the pre-ranker and scorer, candidates from the pool plus training-fold
    structures within ±10 ppm under [M+H]+ and [M+NH4]+ (the adduct read from the spectrum is .90 accurate [local]).
  - Target: Σ π_c · fingerprint_c over the top 25, and the posterior formula. Bits the candidates agree on become
    hard targets, disputed bits stay soft. Keep a row when the top-25 posterior mass passes a threshold set on the
    held-out lists.
  - Student: `train_simulated_stage.py` unchanged in loss (fingerprint BCE, formula), batches of simulated and
    pseudo-labelled rows; context coded as GeMS does today (missing energy, `OTHER_ADDUCT` replaced by the
    hypothesis adduct).
- **Shortcut risks.**
  - Confirmation bias: the student inherits teacher errors. Control: direction 2 on the same rows.
  - Class-3 spectra forced onto a pool structure. The posterior threshold and the scorer's de novo probability drop
    them; watch novel bit precision and false-token strength.
  - Validation: drop validation-fold structures from the candidates, as the simulated draw drops labelled
    structures. A GeMS spectrum of a validation molecule then gets an isomer's label, which biases validation down
    slightly; it cannot leak.
  - Orbitrap only: the gain must show on the timsTOF rows of the screen, not only overall.
- **Cheapest decisive test.** Step 1 of the [first experiment](#first-experiment) costs no training. Then a pilot:
  label 200k features (about 30 min of GPU [est.]), the stage (26 min), the screen (28 min), the rank read and the
  same-molecule probe (about 12 min). About 1.7 h on one GPU. Go and stop bars as in the simulated-fragment table,
  paired against the simulated-only screen.
- **Literature.** Noisy-student self-training gains come from a teacher with more information or more noise than
  the student (Xie et al. 2020) [memory]. COSMIC's high-confidence annotations were proposed as new training data
  for CSI:FingerID (Hoffmann et al. 2022) [memory]; note the SIRIUS ban risk applies to the tool, not the idea.

### 2. Noisy student (control)

[Option 1 of the pretraining alternatives](pretraining-alternatives/options.md#option-1-noisy-student-distillation-on-gems-a),
untried. Without the database snap the student is asked to reproduce what the teacher already computes from the
same peaks, so I expect little beyond the "more epochs" effect. It is the control that tells whether direction 1's
gain comes from the candidates or from real spectra alone. Same cost as the pilot without the labelling.

### 3. Rescan consistency

- **What it teaches:** invariance to real scan-to-scan noise (cosine p10 .69), which the simulator's independent
  draws cannot give.
- **Why low:** same-adduct, same-instrument hit@1 is already .90 and unchanged by the simulated stage (.867 → .864)
  [local]; the class-1 gap is cross-instrument, which no GeMS-A pair spans. The two query-only objectives that were
  run (`dino`, `heldout`) transferred less than ELECTRA [local].
- **Shortcuts:** the precursor (must be blinded, as designed for `rescan`), co-isolated neighbours shared by
  adjacent scans, and a random encoder already matching .875 without peak dropping [local].
- **Test:** one 500k-window pass (about 10 min) and `probe_same_molecule.py`; read the true-match margin AUC (.82),
  not hit@1.
- **What would serve class 1:** unlabelled timsTOF runs matched to the bank by the pipeline, giving real
  cross-instrument pairs. That is a different corpus (MassIVE `.d` files, [external spectra](../external-spectra.md)),
  about a day of conversion before any test; the labelled data already holds 1.18M timsTOF spectra of 192k
  molecules [probe], so check first how many cross-instrument pairs it has.

### 4. Merged multi-task, GeMS as the realism anchor

The simulated stage passed every no-regression row and left class 1 level [local], so there is no realism loss to
anchor against. Merging is only worth it to save a stage, and
[simulated-spectra refinements](simulated-spectra-refinements.md#3-where-the-objective-lives) already says to run
the stage without GeMS first. Direction 1 is the form of merging that adds information.

### 5. Bare multiple-instance loss

A loss over all mass-consistent candidates with a uniform prior teaches about the formula (median 7 formulas, 1,449
structures). The same loss with the pipeline's posterior as the prior is direction 1. No separate test.

### 6. Other self-supervised objectives

Masked m/z, data2vec, masked intensity, held-out peaks, DINO, two learned generators, same-run donors, mixed and
graded fakes were all screened and none beat donor ELECTRA; three to five passes equal two
([encoder pretraining](../../validation/runs/encoder-pretraining.md#objective-screen), [depth audit](depth-audit.md)).
Precursor or formula prediction from fragments has no label here: the precursor is an input and the formula is
unknown. Retention order is the one untried objective with a signal of its own (polarity), but DreaMS found it
minor [local] and composition already carries it. Not proposed.

### 7. GeMS to fit or calibrate the simulator

Fitting fragment rates needs structures, so the labelled spectra (2,999 molecules today) are the right data and
the rest of the 273,615 labelled structures are there to fit on. GeMS could only supply label-free statistics (peak counts, noise), and
those would be Orbitrap statistics for a timsTOF test.

## First experiment

1. **Is ELECTRA redundant under simulation?** `train_simulated_stage.py` from random init (`--encoder` is required today, so it needs
   to become optional), then
   the standard screen, rank read and same-molecule probe, read against `encoder-screen-512-gems-3p-simulated` and
   `encoder-screen-512-gems-3p`. About 1 h of GPU.
   - Level with GeMS + simulated (novel true mass within .005, formula top-1 within .01): the replaced-peak stage
     adds nothing beyond simulation, and GeMS's only role is direction 1.
   - Below by the ELECTRA gain (about −.02 novel true mass): the two are additive, GeMS is not wasted, and direction
     1 is judged as an addition.
2. **Does the snapped target know more than the encoder?** No training, on `outputs/training/probe-heldout-lists-x0`
   (honest predictions for 8,648 held-out molecules): per molecule, compare the truth's fingerprint with (a) the
   encoder's predicted bits and (b) the posterior-weighted fingerprint of the top 25 pre-ranked candidates with the
   truth left in (class 2) and removed (class 3). About 10 min.
   - Go: (b) beats (a) on novel molecules by .03 true mass or more with the truth in, and is not below (a) with the
     truth removed.
   - Stop: level. The snap then has nothing to teach and direction 1 reduces to the noisy student.
3. On a go, the 200k-feature pilot of direction 1 with direction 2 as its control.

## Probes

Scratch scripts, 4 threads, nice 19, under 3 GB: run names read from `GeMS_A.hdf5` for four 200,000-row blocks with
`rt.npy` and `precursors.npy`; mass-difference partners by sorted search within a run, with the 60-72 s window as
the chance control; binned cosine on 12,000 sampled pairs (the only peak lists read); pool masses and formula
hashes for all 85.8M rows from `graph_codes.npy` and `hydrogens.npy` (27 s), COCONUT rows from
`retrieval-v1-62af54aa18f0/pool/coconut.npy`. The pool is ordered by size and formula, so contiguous chunks are not
a random sample of it.
