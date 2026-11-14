# Simulated-fragment encoder stage

Started 2026-11-13: design 1 of the [encoder identity objective](../research/encoder/encoder-identity-objective.md#design-1-simulated-fragment-pretraining).
The encoder reads structure mostly through library neighbours, and isomer rank follows bit recall. This stage
trains the encoder's direct path on spectra simulated from unmeasured pool structures, so it learns to read
structure from peaks beyond the library.

## Setup

| Item | Setting |
|---|---|
| Simulator | `scripts/adhoc/simulate_fragment_spectra.py`, run `simulated-fragments-1m`. Rates fitted on 2,999 real fold-0 training molecules (test adducts): observation rate per fragment class of `fragment_table` (cuts 0/1/2 × ring cut × hetero cut × heavy-atom share in 4 bins; 25 classes with data), hydrogen shift per cut count, adduct carrier .47, ppm error (median 5.1), peak counts (mean 60), unexplained share (.64; unexplained peaks drawn from real unexplained m/z below the precursor). Intact precursor seen in .58 of spectra, one-cut fragments .23, two-cut .12 |
| Structures | 1M pool graph rows (`pretraining-v1.1-da70167cce11`, no labelled structure), neutral mass 100-1,500 Da, seed 20261101; 2 spectra each, metadata drawn from real test-adduct spectra; labels are the pool's fingerprints and formulas |
| Stage | `scripts/adhoc/train_simulated_stage.py`, run `simulated-stage-512-gems-3p`: from `pre-512-gems-3p-cool/encoder.pt`, 3 passes, 128 structures a step, the YAML's trainer schedule (peak learning rate 2e-4, not the screen's 4e-4); fingerprint BCE on the predictor's pooled peak logits with the marginal as the prior, plus the formula loss; no memory. Hands the encoder and formula weights on |
| Screen | `encoder-screen-512-gems-3p-simulated`, as `encoder-screen-512-gems-3p` from the stage's `encoder.pt`; then `rank-read-encoder-screen-512-gems-3p-simulated` (`validate_rank_baseline.py`) for the isomer reciprocal rank |
| Queue | `outputs/experiments/simulated-fragments/queue.sh`, log `outputs/training/logs/queue-simulated-fragments.log` |

## Decision

The report's table, final epoch, paired against `encoder-screen-512-gems-3p`: novel isomer reciprocal rank ≥ .423
(stop < .408), novel bit recall ≥ .615 (stop < .605), with no regression in all/relative isomer rank, true mass, novel
bit precision, novel false-token strength, formula top-1 and `val/retrieval`.

## Results

### Run 1: 1M structures, 3 passes (2026-11-13)

Simulation 15 min on 8 CPU workers (999,998 structures, 1,999,996 spectra); stage 26 min (15 steps/s, 7.3 GB),
fingerprint BCE on simulated spectra .0435 → .0372, formula .66 → .14. Screen `encoder-screen-512-gems-3p-simulated`,
paired by molecule against `encoder-screen-512-gems-3p` (2,016 molecules; isomer rows 1,957):

| Signal | Class | Baseline | Simulated | Paired | Go | Stop | Row |
|---|---|---|---|---|---|---|---|
| Isomer reciprocal rank, novel ↑ (938) | 2 | .394 | .415 | +.021 ± .007 | ≥ .423 | < .408 | between |
| Bit recall, novel ↑ | 2, 3 | .595 | .604 | +.009 ± .002 | ≥ .615 | < .605 | stop by .001 |
| Isomer reciprocal rank, all / relative ↑ | 2 | .519 / .634 | .541 / .658 | +.023 / +.024 | ≥ .518 / .623 | relative < .613 | go |
| True mass, all / novel ↑ | 3 | .503 / .371 | .513 / .384 | +.011 / +.013 | ≥ .495 / .371 | all < .487 | go |
| Bit precision, novel ↑ | 3 | .372 | .378 | +.006 | ≥ .367 | < .362 | go |
| False-token strength, novel ↓ | 3 | .258 | .263 | +.005 | ≤ .268 | > .278 | go |
| Formula top-1 ↑ | 1, 2, 3 | .902 | .906 | +.004 | ≥ .892 | < .882 | go |
| Retrieval loss ↓ | 1 | .0946 | .0938 | | ≤ .099 | > .104 | go |

Per epoch, the stage's handoff costs epoch 0 (true mass −.065, formula top-1 −.075: the predictor head was trained
on the marginal prior, the screen adds the kNN prior), recovers by epoch 1 and leads from epoch 2 (true mass +.018).

**Verdict: between.** Every no-regression row passes and every isomer row gains (+.02, 3-4 standard errors), but
neither novel row reaches its go bar; only one novel row sits in the stop column, so the rule's one revision applies.

**Class 1 and database matching** (`probe_same_molecule.py`, `probe-same-molecule-encoder-screen-512-gems-3p` and
`-simulated`, 2,016 validation molecules):

| Question | Measure | Baseline | Simulated |
|---|---|---|---|
| Embedding match (class 1) | memory query, leave one spectrum out, any reference: hit@1 ↑ | .867 | .864 |
| | same adduct hit@1 ↑ | .900 | .897 |
| Fingerprint match (class 2) | truth among 273,615 structure fingerprints, molecule query, cosine, novel: hit@1 ↑ | .020 | .035 |
| | hit@10 ↑ / median rank ↓ | .243 / 126 | .273 / 95 |
| | all molecules: hit@1 ↑ / median rank ↓ | .045 / 20.2 | .058 / 17.0 |

Class 1 is unchanged within .01; database matching by fingerprint improves most on novel molecules (median rank
126 → 95). Class 3 (decoder) needs a stage-3 fine-tune.

### Run 2 (revision, stopped): 4M structures, one pass

The revision keeps the simulator and the step count and widens what it teaches: 4M distinct pool structures seen once
(about 31k steps) instead of 1M seen three times (23k). If reading structure from peaks scales with the structures
seen, the novel rows move; if not, design 1 stops here. Stopped at 20% of the simulation in favour of run 3.

### Run 3: COCONUT-weighted draw

The random draw held 4,870 COCONUT natural products in 1M (0.5%); the test is natural products. Run 3 is run 1 with
`--coconut-share 0.5` (every COCONUT member of the pool within 100-1,500 Da, about 410k, plus random pool rows):
`simulated-fragments-1m-coconut`, `simulated-stage-512-gems-3p-coconut`, `encoder-screen-512-gems-3p-simulated-coconut`.

Result, final epoch, paired (2,016 molecules; isomer rows 1,957; `scripts/adhoc/compare_screens.py`):

| Signal | Baseline | Run 1 (random) | Run 3 (COCONUT) | Run 3 − run 1 |
|---|---|---|---|---|
| True mass ↑ | .503 | .513 | .508 | −.005 ± .001 |
| True mass, novel ↑ | .371 | .384 | .379 | −.005 ± .001 |
| Bit recall, novel ↑ | .595 | .604 | .600 | −.004 ± .002 |
| Formula top-1 ↑ | .902 | .906 | .902 | −.004 ± .005 |
| Isomer reciprocal rank, all ↑ | .519 | .541 | .530 | −.012 ± .005 |
| Isomer reciprocal rank, novel ↑ | .394 | .415 | .408 | −.007 ± .007 |

The COCONUT draw starts better (epoch 0: true mass +.054 over run 1, the handoff dip mostly gone) but ends below
the random draw: the random draw's broader chemistry teaches more than the test's domain does, at least with this
simulator (two cuts open few polycyclic natural-product rings). Kept: the random draw.

### Faster fragment enumeration

`fragments.cut_parts` (used by `fragment_table` and `fragment_masses`) enumerates only the cuts that disconnect the
molecule: cycle-space XOR labels on a DFS tree mark bridges (label 0) and two-edge cuts (equal labels); a bridge's
pieces are read off the DFS subtree, so only ring pairs need a reachability search. Identical output on 3,004
structures (masses and traits), 2.5-2.8× faster.

### Run 4: learned, energy-aware fragment model

Refinement 1 of [simulated-spectra refinements](../research/encoder/simulated-spectra-refinements.md). `--fragment-model
learned`: a 2 × 128 MLP on the fragment traits, fragment mass over precursor, precursor, adduct and collision energy
(fitted on every eligible fragment of the 2,999 fit molecules' spectra, 20 epochs) gives each fragment's chance of
appearing and its log intensity; each fragment is drawn independently with its chance, intensities are the
prediction plus a real residual, and metadata and the unexplained share come from one real spectrum.

Found while checking it: drawing a fixed number of fragments in proportion to their weights (the `rates` mode of runs
1 and 3) ignores the weights' absolute size, so the intact precursor appeared in .27 of simulated spectra at every
energy against .03-.86 in real ones. The learned mode draws each fragment independently. Calibration of the fit
(observed against predicted, by cut count and energy band) is printed and kept in `rates.json`; the intact molecule
.82/.81 at under 15 eV, .86/.82 at 15-25, .62/.55 at 25-50, .04/.07 at 50-70; one- and two-cut fragments within .02.

Run 4 is run 1 with only the simulator changed (random draw): `simulated-fragments-1m-learned`,
`simulated-stage-512-gems-3p-learned`, `encoder-screen-512-gems-3p-simulated-learned`; queue
`outputs/experiments/simulated-fragments/queue-learned.sh`, after run 3.

### No-GeMS check: the simulated stage from random weights

`simulated-stage-512-scratch` (run 1's simulated data, 3 passes, random weights; `train_simulated_stage.py` without
`--encoder`), then `encoder-screen-512-simulated-scratch`. Stopped after epoch 1 by agreement with the user, far
behind and falling, paired against run 1 (2,016 molecules):

| Epoch | True mass ↑ (run 1 / scratch) | True mass, novel ↑ | Bit recall, novel ↑ | Formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .381 / .330 | .295 / .261 | .509 / .478 | .759 / .743 |
| 1 | .485 / .298 | .364 / .243 | .573 / .455 | .810 / .759 |

On simulated spectra the scratch stage trailed by only .0004-.0008 fingerprint BCE (formula loss clearly slower), so
the gap is in reading real spectra: the replaced-peak GeMS stage is what makes the simulated knowledge transfer.
**Verdict: GeMS and simulation are complementary; GeMS stays.** Whether its data could teach more than the
replaced-peak task is in [GeMS better use](../research/encoder/gems-better-use.md).

### Handing over the encoder body only

Every screen from a simulated stage dips at epoch 0 (run 1: true mass −.065 against the baseline): the stage trains
the fingerprint head with the marginal as its prior, the screen adds the kNN prior, and the head's corrections start
miscalibrated. `simulated-stage-512-gems-3p/encoder-body.pt` is run 1's handed weights without `encoder.predictor.*`
and `formula.*` (73 of 122 tensors: peaks, context, adduct, mixing, norm); `encoder-screen-512-gems-3p-simulated-body`
screens it, queued after the energy-aware run (`queue-body-only.sh`). Read against run 1: the dip, and the final
epoch.

### Verdicts: energy-aware simulator and body-only hand-over (2026-11-13)

Final epoch, paired against run 1 (original simulator, full hand-over; 2,016 molecules, isomer rows 1,957):

| Variant | True mass ↑ | True mass, novel ↑ | Formula top-1 ↑ | Isomer rank, all ↑ | Isomer rank, novel ↑ |
|---|---|---|---|---|---|
| Energy-aware simulator (`-simulated-learned`) | −.017 ± .001 | −.011 ± .001 | −.030 ± .006 | −.017 ± .005 | −.014 ± .007 |
| Body-only hand-over (`-simulated-body`) | −.007 ± .001 | −.006 ± .001 | −.012 ± .005 | −.013 ± .004 | −.016 ± .007 |

Both start far better (epoch 0 true mass +.045 and +.072 over run 1; the body-only screen starts above the
no-simulation baseline) and both end below. With the COCONUT draw, three variants now remove the early dip and lose
at the end. The dip is not harm: the pretrained fingerprint head carries knowledge the screen keeps once it has
adjusted to the kNN prior. The energy-aware simulator also draws fewer fragments (about 46 peaks against 60, the intact
molecule more often): the original's richer fragment lists teach more than realism does. Kept: the original
simulator, random draw, full hand-over. Next: more simulated signal, as more passes over the same spectra
(`simulated-stage-512-gems-3p-6pass`) and as 4M distinct structures in one pass (`simulated-stage-512-gems-3p-4m`);
queue `queue-scale.sh`.

### Per-peak fragment targets (in progress)

Refinement 3 of [simulated-spectra refinements](../research/encoder/simulated-spectra-refinements.md#3-per-peak-fragment-targets).
`fragments.fragment_parts` keeps each fragment's atom set, and `fragments.fragment_bits` lists the Morgan bits whose
atom environment (`FindAtomEnvironmentOfRadiusN`) lies inside it; the intact fragment's bits equal the fingerprint.
`simulate_fragment_spectra.py --peak-targets` writes, per stored peak, its fragment's bits intersected with the pool
fingerprint (`target_lengths.npy`, `target_bits.npy`, the spectra's `targets` column; check on 2,000 structures: .37
of peaks explained, about 20 bits each, every bit inside the molecule's fingerprint). `train_simulated_stage.py` adds,
when the targets exist, BCE between each explained peak's 4,096 logits (the bit predictor's head on that peak token)
and its fragment's bits, weight .5, next to the pooled fingerprint and formula losses. Run: original simulator, random
draw, 1M structures, 3 passes (`simulated-fragments-1m-peaks`, `simulated-stage-512-gems-3p-peaks`,
`encoder-screen-512-gems-3p-simulated-peaks`), against run 1. Queue `queue-peak.sh`, which stops the 6-pass filler
when the data are ready and runs the 4M one-pass scale test after.

Result (2026-11-13, 18:45): a loss. Paired against the original stage at the final epoch: bit recall −.0027, novel
−.0055 (2.2σ by [the experiment protocol](../research/encoder/experiment-protocol.md)), isomer rank all −.019, novel
.390. It started best of all (epoch 0 true mass +.076 over the original, above the no-stage screen) and fell behind
by epoch 2, like the other variants.

### Reading these results: the experiment protocol (2026-11-13)

[Experiment protocol](../research/encoder/experiment-protocol.md) measured run-to-run noise from screens that should
tie. One comparison's σ: bit recall .0020 (novel .0025), true mass .0041, formula top-1 .014, isomer rank about
.007-.009. Only bit recall is decided by the per-molecule error printed above; true mass and formula top-1 were read
against errors 4-3× too small. Re-read in σ: the original stage over no stage is real (3-4σ); the energy-aware
simulator and per-peak targets are real losses; the COCONUT draw and body-only hand-over are undecided (1.5-1.8σ);
the original stage is the best of five variants, so part of its lead is selection. From now on: epochs 0-2 do not
decide; stop at epoch 3 if paired bit recall is ≤ −.002 on all and on novel molecules; go at epoch 4 at bit recall
≥ +.004 (all) and ≥ +.005 (novel); anything else is a tie; the isomer read only for a go.

### Faster simulator (2026-11-13)

From the [experiment protocol](../research/encoder/experiment-protocol.md#speedups): the simulator decodes pool graphs
to SMILES itself (`pool_smiles`) instead of `RetrievalPool.names`, which also computed a canonical-tautomer key that
was discarded (47% of the time); per-peak targets compute the bits inside a fragment only for drawn fragments
(`fragments.inside_bits`); 16 workers by default. Output byte-identical to the previous code on 1,000 structures with
per-peak targets (every array and the spectra table).

### Simulated molecules inside the screen (queued)

The stage raises frozen-feature bit recall by +.04 to +.05 but only +.006 survives the screen. Code copy
`outputs/experiments/simulated-in-screen/code`: with `--paths.simulated`, every screen step also takes 32 simulated
structures (`--trainer.simulated-batch`) through the direct path (fingerprint BCE with the marginal prior, formula
loss), the real batch unchanged (`CombinedLoader`, `min_size`). Two screens, queue
`outputs/experiments/simulated-in-screen/queue.sh`, after the 4M chain: `encoder-screen-512-gems-3p-simulated-mixed`
(from the original stage's weights) and `encoder-screen-512-gems-3p-mixed-only` (from the GeMS encoder, no separate
stage). Read by the protocol against `encoder-screen-512-gems-3p-simulated` and `encoder-screen-512-gems-3p`.

Result for `-simulated-mixed`, paired against the reference screen (bit recall all / novel): epoch 0 +.069 / +.055,
epoch 1 −.002 / .000, epoch 2 −.008 / −.006, epoch 3 −.008 / −.007; stopped at epoch 3 by the protocol's rule.
Keeping simulated molecules in the screen does not stop the convergence: the early lead is gone by epoch 1, as with
every other variant, so washout through the screen is not undone by mixing.

### Prior dropout (queued)

The encoder reads structure mostly through its kNN neighbour prior ([encoder identity
objective](../research/encoder/encoder-identity-objective.md)); for novel molecules the neighbours are wrong and the
direct path is weak. Code copy `outputs/experiments/prior-dropout/code`: with `--trainer.prior-dropout p`, each
training molecule's kNN prior is replaced by the fingerprint marginal with probability p (validation unchanged), so
the bit predictor must read the spectrum. `encoder-screen-512-gems-3p-simulated-prior-dropout`: the original stage's
weights, p = .3, otherwise the reference screen; queue `outputs/experiments/prior-dropout/queue.sh`, after the mixed
screens. Read by the protocol against `encoder-screen-512-gems-3p-simulated`.

Result, paired against the reference screen (bit recall all / novel; true mass; false-token strength, novel):
epoch 1 +.007 / +.008, +.042, +.038; epoch 2 −.002 / +.002, +.032, +.042; epoch 3 −.005 / −.001, +.033, +.043;
epoch 4 −.005 / −.002, +.034, +.046. A slight loss on bit recall, the only metric the protocol decides on: hiding
the prior made the encoder more confident on every bit, right and wrong (true mass up with false-token strength),
not a better reader of peaks.

The 4M one-pass scale test was stopped in its screen's epoch 2 at the user's call: data size is the last lever.

### Queued after prior dropout: direct-path reads and a gentler screen

Every screen converges to bit recall .710-.717 whatever came before it. `validate_direct_path.py` validates the final
checkpoints of `encoder-screen-512-gems-3p`, `-simulated` and `-simulated-prior-dropout` with the neighbour prior
replaced by the marginal, so the bits come from the peaks alone: whether the pretraining gain survives the screen
under the prior. Then a screen pair at 2e-4 instead of 4e-4 (`encoder-screen-512-gems-3p-simulated-gentle` from the
original stage, `encoder-screen-512-gems-3p-gentle` from GeMS alone): whether a gentler screen keeps the pretraining
gap open. Queue `outputs/experiments/prior-dropout/queue-next.sh`.

### Isomer-discrimination objective in the screen (queued before the gentler pair)

Design 3 of the [encoder identity objective](../research/encoder/encoder-identity-objective.md): it acts inside the
screen, so the screen cannot wash it out. Code copy `outputs/experiments/isomer-likelihood/code` (from the rank-loss
copy, graph ranker removed): for every training molecule with mined candidates (`rank-candidates-20k`), each
candidate scores the Bernoulli log-likelihood of its fingerprint under the predicted bit logits, times a learned
inverse temperature (from 1/4); listwise cross-entropy with the truth first, weight .1. Shared bits score alike, so
only the bits that tell isomers apart are trained. Validation adds the truth's reciprocal rank among its candidates
by that likelihood (`val/rank_rr`) and by cosine (`val/fingerprint_rr`). Screen
`encoder-screen-512-gems-3p-simulated-isomer` from the original stage's weights, otherwise the reference screen.

### Why the screens start apart and converge (2026-11-13)

[Screen convergence](../research/encoder/screen-convergence.md): the reference's epoch-0 dip (.605) is a training
jolt at step 2,350, 50 steps before the first validation at the 4e-4 peak, not its head's miscalibration; the same
weights start at .670-.673 in the mixed and prior-dropout screens. Each screen's jolt position orders epochs 0 and 1.
Final bit recall is the kNN prior's (prior alone within .003 of the full readout in six screens), so the screens
converge; the stage's direct-path gain survives the screen (.448 against .424 with the marginal prior) and is worth
+.002 to +.004 of bit recall next to the prior. This replaces the dip explanations given under run 1 and the
body-only hand-over above.

### Isomer-discrimination objective: broken calibration, stopped

`encoder-screen-512-gems-3p-simulated-isomer` (weight .1, learned inverse temperature from 1/4): epoch 0 bit recall
−.079 and false-token strength .610 against .252 for the reference; epoch 1 −.123 and .556. The listwise
likelihood lowered its loss by pushing logits to extremes, the failure recorded for token-head contrasts. Stopped
after epoch 1. A retry would need a fixed temperature and a much smaller weight.

### Why every screen converges ([screen convergence](../research/encoder/screen-convergence.md))

The final bit recall is the kNN prior's: removing the encoder's own part changes it by −.003 to +.001. The encoder's
own reading (prior replaced by the marginal, `validate_direct_path.py` on GPU): no stage .424, original stage .447,
prior dropout .536 (novel .428 / .446 / .489). The stage and prior dropout do improve the encoder; the prediction
ignores it. Epoch-0 orderings were set by a training jolt at the warm-up's 4e-4 peak (step 2,400), which lands on the
first validation for some runs.

### Learned prior weight (queued)

Code copy `outputs/experiments/prior-gate/code` (from the prior-dropout copy): a per-molecule weight on the kNN prior,
`sigmoid(linear(best neighbour similarity, mean neighbour similarity))`, starting at .98 (today's behaviour); the
prior logit becomes trust × prior + (1 − trust) × marginal, so where the neighbours match poorly the encoder's own
reading can decide. `encoder-screen-512-gems-3p-simulated-prior-gate`: the original stage's weights, prior dropout .3
(as the prior-dropout screen, whose own reading reached .536), the gate the only change. Read against the prior-dropout
screen and the reference, on bit recall and on the own-reading probe. Queue `outputs/experiments/prior-gate/queue.sh`:
the gentler screen of the original stage now (2e-4, `encoder-screen-512-gems-3p-simulated-gentle`), then the gate,
then the gentler no-stage control.

Gentler screen result (`encoder-screen-512-gems-3p-simulated-gentle`, 2e-4, original stage), paired against the
reference (bit recall all / novel; formula top-1): epoch 0 +.067 / +.054; epoch 1 +.010 / +.011, +.075; epoch 2
−.012 / −.009, −.078 (formula top-1 fell .884 → .798, a jolt at its own warm-up peak); epoch 3 −.011 / −.008.
Stopped at epoch 3 by the rule: at half the rate the screen keeps the start but learns less from the real spectra in
five epochs.

Prior-weight screen result: stopped in epoch 2. Against the prior-dropout screen (its control) epoch 0 bit recall
+.005 / +.005 and epoch 1 −.001 / .000: level, because the weight did not move. After 1.5 epochs its trust was
.978-.979 for every similarity from .4 to .95 (start .982): started at .98 the sigmoid is flat (gradient ×.017), the
raw similarities span a narrow range, and at the screen's rate it cannot learn in five epochs. A design error, not
evidence against the idea. The copy is fixed for a retry: similarities centred at .8 and scaled by .1, trust starting
at .88, and the weight's two parameters at 10× the learning rate without weight decay.

First, a no-training read (`validate_prior_weight.py`, queue `outputs/experiments/prior-gate/queue-sweep.sh`): the
prior-dropout and reference screens validated with the prior's logit fixed at w × prior + (1 − w) × marginal, w = 1,
.75, .5. A gain at w < 1, above all on novel molecules, says the combination is the lever and the fixed learned
weight is worth training.

Sweep result (prior-dropout screen; bit recall all / novel / relative; true mass): w = 1 .712 / .602 / .813, .547 (the
screen's own value); w = .75 .703 / .597 / .800, .489; w = .5 .678 / .580 / .769, .422. Trusting the prior less
loses everywhere, novel molecules included, even for the encoder with the best own reading. The [multi-spectrum
researcher](../research/encoder/multi-spectrum-signal.md) adds that own-reading recall depends on the head's scale
against the marginal prior, so .536 may be partly scale. The fixed learned weight still runs once
(`encoder-screen-512-gems-3p-simulated-prior-gate-fixed`, queue `outputs/experiments/prior-gate/queue-fixed.sh`), with
low expectations.

Fixed weight result (`-prior-gate-fixed`, against the prior-dropout screen; bit recall all / novel): epoch 0 +.005 /
+.005; epoch 1 −.018 / −.016 (a training jolt after the 4e-4 warm-up peak, fingerprint loss .033 → .045 at steps
2,500-2,900); epoch 2 −.011 / −.011. The weight learned to trust the prior .98 for weak neighbours down to .88 for
close ones (the reverse of the hypothesis). Stopped at epoch 2: with the sweep, trusting the kNN prior less does not
help, and the prior-weight line is closed.

### Sibling term in the retrieval loss (queued)

Design 1 of [multi-spectrum signal](../research/encoder/multi-spectrum-signal.md): identity across a molecule's
spectra is absent (sibling query cosine .70 across adducts against .87 for the best foreign bank row) and nothing
trains it. Code copy `outputs/experiments/sibling-term/code`: `memory.sibling_loss` adds, for every spectrum with a
sibling in the batch, −log(Σ siblings exp(s) / Σ all exp(s)) over the batch's other queries and the 256 fetched bank
rows (s = 40 × cosine), so a spectrum must match any sibling, not all; added to the retrieval loss (weight .025).
`encoder-screen-512-gems-3p-simulated-sibling-term` from the original stage, then `probe_same_molecule.py`. Go: other
adduct hit@1 ≥ .20, opposite polarity ≥ .05, AUC ≥ .84, same adduct ≥ .887, final bit recall within ± .004. Queue
`outputs/experiments/sibling-term/queue.sh`, after the gate screen.

Sibling-term result (`-sibling-term`, stopped after epoch 1 when the bit-recall guard failed by 20σ: bit recall
−.039 / −.034 against the reference). `probe_same_molecule.py` on that epoch-1 checkpoint against the reference's
final one, memory-query hit@1: any reference .864 → .885, same adduct .897 → .919, other adduct same polarity .043 →
.035, opposite polarity .006 → .053. Identity for class 1 improves (same adduct +.022 even at epoch 1), cross-adduct
within a polarity does not, and the kNN prior pays: arranging the query space by molecule pushes structurally similar
other molecules, the prior's neighbours, away. One query space serves class 1 and the prior, so the next form is the
researcher's design 4, a separate identity projection. First, the same term at a quarter of the weight
(`-sibling-light`, `outputs/experiments/sibling-term-light`) maps the trade-off.

### Separate identity head (queued)

Design 4 of [multi-spectrum signal](../research/encoder/multi-spectrum-signal.md). The memory query is the backbone's
raw precursor token, so the sibling term reshaped the space the prior searches. Code copy
`outputs/experiments/identity-head/code`: `SpectrumEncoder.identity` (two layers to 128 dimensions) maps the precursor
token to its own space, trained by an in-batch sibling loss (`identity_loss`: −log Σ siblings / Σ all over the batch's
spectra, sharpness 20), added to the retrieval loss; the memory query and the prior are untouched.
`encoder-screen-512-gems-3p-simulated-identity-head`, then `scripts/adhoc/probe_identity.py`: leave-one-out
identity among all validation spectra (sibling = same structure) by relation, in the identity space for this run and
in the memory-query space for the reference, the sibling-term and the light sibling-term runs. Queue
`outputs/experiments/identity-head/queue.sh`, after the light run.

### Merging the simulated stage into the screen (queued)

The separate simulated stage reaches the decoder: `ft-512-gems-3p-simulated` (GeMS → simulated stage → screen →
fine-tune) against `ft-512-gems-3p-two-per-batch` (the same without the simulated stage), epoch 3: found 19.7%
against 17.3% of 502 molecules, true mass +1.1 points, novel p̂ +0.3 points (± 0.4). To cut a stage: the screen from
the GeMS encoder with simulated molecules in every batch (`simulated-in-screen` code copy, 32 a step, no separate
stage), `encoder-screen-512-gems-3p-merged-simulated`, then its fine-tune `ft-512-gems-3p-merged-simulated`. Judged on
the fine-tune against `ft-512-gems-3p-simulated`: level means the separate stage can go. Queue
`outputs/experiments/merged-stage/queue.sh`, after the candidate scorer.


### Merged stage: simulated spectra mixed into the screen (2026-11-14, closed)

`encoder-screen-512-gems-3p-merged-simulated`: the screen started from the GeMS encoder (`pre-512-gems-3p-cool`) with
`simulated-fragments-1m` batches mixed in (code copy `simulated-in-screen`), no separate simulated stage. Against
`encoder-screen-512-gems-3p-simulated` (separate stage then screen), paired on validation: ahead at epoch 0 (bit recall
+4.3 points), level at epoch 1, behind from epoch 2; final epoch 4: true mass −1.3 points (novel −1.2), bit recall
−1.0 (novel −1.2), bit precision novel −0.7, formula top-1 −0.1. The separate stage stays; its fine-tune was skipped.
