# Simulated-fragment encoder stage (2026-11-13 to 14, closed)

Design 1 of the [encoder identity objective](../../research/encoder/encoder-identity-objective.md#design-1-simulated-fragment-pretraining):
the encoder reads structure mostly through library neighbours, and isomer rank follows bit recall, so a stage between
GeMS pretraining and the encoder-only screen trains the encoder's direct path on spectra simulated from unmeasured
pool structures. Refinements: [simulated spectra refinements](../../research/encoder/simulated-spectra-refinements.md);
how to read the screens: [experiment protocol](../../research/encoder/experiment-protocol.md); why they converge:
[screen convergence](../../research/encoder/screen-convergence.md).

**Outcome.** The original stage (run 1: hand-fitted rates, random 1M draw, 3 passes, full hand-over) is the best of
every variant and stays in the recipe: in the screen +.009 novel bit recall and +.02 isomer reciprocal rank (3-4σ),
class 1 unchanged, fingerprint database match better on novel molecules; in the fine-tune found 19.7% against 17.3%
at epoch 3. It sits between the go and stop bars of the original rule. Every other variant (COCONUT draw,
energy-aware simulator, body-only hand-over, per-peak targets, simulated molecules in the screen, prior dropout,
gentler screen, isomer likelihood, learned and fixed prior weights, sibling term, merged stage) starts ahead and ends
level or behind, because final bit recall is the kNN prior's. GeMS and simulation are complementary.

## Setup

| Item | Setting |
|---|---|
| Simulator | `scripts/adhoc/simulate_fragment_spectra.py`, run `simulated-fragments-1m`. Rates fitted on 2,999 real fold-0 training molecules (test adducts): observation rate per fragment class of `fragment_table` (cuts 0/1/2 × ring cut × hetero cut × heavy-atom share in 4 bins; 25 classes with data), hydrogen shift per cut count, adduct carrier .47, ppm error (median 5.1), peak counts (mean 60), unexplained share (.64; unexplained peaks drawn from real unexplained m/z below the precursor). Intact precursor seen in .58 of spectra, one-cut fragments .23, two-cut .12 |
| Structures | 1M pool graph rows (`pretraining-v1.1-da70167cce11`, no labelled structure), neutral mass 100-1,500 Da, seed 20261101; 2 spectra each, metadata drawn from real test-adduct spectra; labels are the pool's fingerprints and formulas |
| Stage | `scripts/adhoc/train_simulated_stage.py`, run `simulated-stage-512-gems-3p`: from `pre-512-gems-3p-cool/encoder.pt`, 3 passes, 128 structures a step, the YAML's trainer schedule (peak 2e-4); fingerprint BCE on the predictor's pooled peak logits with the marginal as the prior, plus the formula loss; no memory. Hands the encoder and formula weights on |
| Screen | `encoder-screen-512-gems-3p-simulated`, as `encoder-screen-512-gems-3p` from the stage's `encoder.pt`; then `rank-read-encoder-screen-512-gems-3p-simulated` (`validate_rank_baseline.py`) for the isomer reciprocal rank |

Decision rule of the first run, final epoch, paired against `encoder-screen-512-gems-3p`: novel isomer reciprocal
rank ≥ .423 (stop < .408), novel bit recall ≥ .615 (stop < .605), with no regression in all/relative isomer rank, true
mass, novel bit precision, novel false-token strength, formula top-1 and `val/retrieval`. From the
[experiment protocol](../../research/encoder/experiment-protocol.md#3-protocol) on, later variants were read in σ of
run-to-run noise: epochs 0-2 do not decide; stop at epoch 3 if paired bit recall is ≤ −.002 on all and on novel
molecules; go at epoch 4 at ≥ +.004 (all) and ≥ +.005 (novel); otherwise a tie; the isomer read only for a go.

## Results

### Run 1: 1M structures, 3 passes

Simulation 15 min on 8 CPU workers (999,998 structures, 1,999,996 spectra); stage 26 min (15 steps/s, 7.3 GB),
fingerprint BCE on simulated spectra .0435 → .0372, formula .66 → .14. Screen paired by molecule against
`encoder-screen-512-gems-3p` (2,016 molecules; isomer rows 1,957):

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

Verdict: between. Every no-regression row passes and every isomer row gains (3-4 standard errors), but neither novel
row reaches its go bar. Re-read in σ by the experiment protocol, the stage over no stage is real (3-4σ) and part of
its lead over the later variants is selection (best of five).

Class 1 and database matching (`probe_same_molecule.py`, `probe-same-molecule-encoder-screen-512-gems-3p` and
`-simulated`, 2,016 validation molecules):

| Question | Measure | Baseline | Simulated |
|---|---|---|---|
| Embedding match (class 1) | memory query, leave one spectrum out, any reference: hit@1 ↑ | .867 | .864 |
| | same adduct hit@1 ↑ | .900 | .897 |
| Fingerprint match (class 2) | truth among 273,615 structure fingerprints, molecule query, cosine, novel: hit@1 ↑ | .020 | .035 |
| | hit@10 ↑ / median rank ↓ | .243 / 126 | .273 / 95 |
| | all molecules: hit@1 ↑ / median rank ↓ | .045 / 20.2 | .058 / 17.0 |

Every screen from a simulated stage dips at epoch 0 (true mass −.065) and leads from epoch 2. The dip is a training
jolt at the 4e-4 warm-up peak landing on the first validation, not head miscalibration
([screen convergence](../../research/encoder/screen-convergence.md#the-jolt)).

Fine-tune: `ft-512-gems-3p-simulated` (GeMS → simulated stage → screen → fine-tune) against
`ft-512-gems-3p-two-per-batch` (the same without the stage), epoch 3, 502 molecules: found 19.7% against 17.3%, true
mass +1.1 points, novel p̂ +0.3 points (± 0.4). The stage reaches the decoder.

### Variants of the stage

Final epoch unless stopped, paired by molecule; "run 1" is the original stage's screen.

| Variant | Runs | Change | Result | Verdict |
|---|---|---|---|---|
| 4M structures, one pass | `simulated-stage-512-gems-3p-4m` | 4M distinct structures seen once (about 31k steps) instead of 1M three times | Stopped twice (at 20% of the simulation, then in the screen's epoch 2): data size is the last lever | not read |
| COCONUT-weighted draw | `simulated-fragments-1m-coconut`, `simulated-stage-512-gems-3p-coconut`, `encoder-screen-512-gems-3p-simulated-coconut` | `--coconut-share 0.5`: every COCONUT member of the pool within 100-1,500 Da (about 410k) plus random rows; the random draw held 4,870 COCONUT structures (0.5%) | Against run 1: true mass −.005 ± .001 (novel −.005), novel bit recall −.004 ± .002, isomer rank all −.012 ± .005, novel −.007 ± .007; epoch 0 +.054 true mass | random draw kept: its broader chemistry teaches more than the test's domain with this simulator (two cuts open few polycyclic rings); undecided in σ (1.5-1.8σ) |
| Energy-aware simulator | `simulated-fragments-1m-learned`, `simulated-stage-512-gems-3p-learned`, `encoder-screen-512-gems-3p-simulated-learned` | `--fragment-model learned` (refinement 1): a 2 × 128 MLP on fragment traits, mass over precursor, precursor, adduct and collision energy gives each fragment's chance and log intensity; fragments drawn independently; metadata and unexplained share from one real spectrum | Against run 1: true mass −.017 ± .001 (novel −.011), formula top-1 −.030 ± .006, isomer rank all −.017 ± .005, novel −.014 ± .007; epoch 0 +.045 | real loss: about 46 peaks against 60; the original's richer fragment lists teach more than realism |
| Body-only hand-over | `encoder-screen-512-gems-3p-simulated-body` | run 1's weights without `encoder.predictor.*` and `formula.*` (`encoder-body.pt`, 73 of 122 tensors) | Against run 1: true mass −.007 ± .001 (novel −.006), formula top-1 −.012 ± .005, isomer rank all −.013 ± .004, novel −.016 ± .007; epoch 0 +.072 | full hand-over kept; the pretrained fingerprint head carries knowledge |
| No GeMS | `simulated-stage-512-scratch`, `encoder-screen-512-simulated-scratch` | run 1's data from random weights | Epoch 0 / 1 true mass .330 / .298 against run 1's .381 / .485 (novel bit recall .478 / .455 against .509 / .573); on simulated spectra the stage trailed by only .0004-.0008 BCE | stopped after epoch 1: GeMS is what makes the simulated knowledge transfer to real spectra; GeMS stays |
| Per-peak fragment targets | `simulated-fragments-1m-peaks`, `simulated-stage-512-gems-3p-peaks`, `encoder-screen-512-gems-3p-simulated-peaks` | refinement 3: per stored peak, its fragment's Morgan bits (`fragments.fragment_bits`, environments inside the fragment's atom set) intersected with the pool fingerprint; BCE on each explained peak's 4,096 logits, weight .5 (.37 of peaks explained, about 20 bits each) | Against run 1: bit recall −.0027, novel −.0055 (2.2σ), isomer rank all −.019, novel .390; epoch 0 +.076 | real loss |
| Simulated molecules in the screen | `encoder-screen-512-gems-3p-simulated-mixed` (code copy `outputs/experiments/simulated-in-screen/code`) | every screen step also takes 32 simulated structures through the direct path (`--paths.simulated`, `--trainer.simulated-batch`) | Bit recall all / novel: epoch 0 +.069 / +.055, epoch 1 −.002 / .000, epoch 3 −.008 / −.007 | stopped at epoch 3: mixing does not stop the washout |
| Merged stage | `encoder-screen-512-gems-3p-merged-simulated` | the same mixing from the GeMS encoder, no separate stage; against the separate stage's screen | Final epoch: true mass −1.3 points (novel −1.2), bit recall −1.0 (novel −1.2), novel precision −0.7, formula top-1 −0.1; epoch 0 +4.3 bit recall | separate stage kept; its fine-tune skipped |
| More passes | `simulated-stage-512-gems-3p-6pass` | 6 passes over the same spectra | stopped before its screen | not read |

### Prior and identity variants on the stage's weights

All from the original stage's weights, otherwise the reference screen, against `encoder-screen-512-gems-3p-simulated`.

| Variant | Runs and code | Change | Result | Verdict |
|---|---|---|---|---|
| Prior dropout | `-simulated-prior-dropout`, `outputs/experiments/prior-dropout/code` | `--trainer.prior-dropout .3`: a training molecule's kNN prior replaced by the fingerprint marginal | Bit recall all / novel epoch 1 +.007 / +.008, epoch 4 −.005 / −.002; true mass +.034, novel false strength +.046 | slight loss: more confident on every bit, right and wrong; but its own reading (marginal prior) reaches .536 against .447 |
| Gentler screen | `-simulated-gentle` | screen peak 2e-4 instead of 4e-4 | Epoch 0 +.067 / +.054, epoch 3 −.011 / −.008; formula top-1 fell .884 → .798 at its own warm-up peak | stopped at epoch 3: keeps the start, learns less from real spectra in five epochs |
| <a id="isomer-likelihood-objective"></a>Isomer-likelihood objective | `-simulated-isomer`, `outputs/experiments/isomer-likelihood/code` | design 3 of the identity objective: each mined candidate (`rank-candidates-20k`) scores the Bernoulli log-likelihood of its fingerprint under the predicted logits times a learned inverse temperature (from 1/4); listwise CE, truth first, weight .1 | Epoch 0 bit recall −.079 and false strength .610 against .252; epoch 1 −.123, .556 | stopped: the loss pushed logits to extremes (the token-head contrast failure); a retry needs a fixed temperature and a much smaller weight |
| Learned prior weight | `-simulated-prior-gate`, `outputs/experiments/prior-gate/code` | per-molecule trust `sigmoid(linear(best, mean neighbour similarity))` from .98; prior logit = trust × prior + (1 − trust) × marginal; prior dropout .3 | Level with prior dropout; trust stayed .978-.979 at every similarity | design error: a sigmoid started at .98 is flat (gradient ×.017) |
| Fixed prior weight (no training) | `validate_prior_weight.py` on the prior-dropout screen | prior logit fixed at w × prior + (1 − w) × marginal | Bit recall all / novel / relative, true mass: w 1 .712 / .602 / .813, .547; w .75 .703 / .597 / .800, .489; w .5 .678 / .580 / .769, .422 | trusting the prior less loses everywhere, novel included |
| Retrained prior weight | `-simulated-prior-gate-fixed` | similarities centred at .8 and scaled by .1, trust from .88, its two parameters at 10× the rate without weight decay | Epoch 1 −.018 / −.016 (a jolt after the warm-up peak), epoch 2 −.011 / −.011; trust .98 for weak neighbours, .88 for close ones | stopped; the prior-weight line is closed |
| Sibling term | `-simulated-sibling-term`, `outputs/experiments/sibling-term/code` | design 1 of [multi-spectrum signal](../../research/encoder/multi-spectrum-signal.md): `memory.sibling_loss`, −log(Σ siblings exp(s) / Σ all exp(s)) over the batch's other queries and the 256 fetched rows, s = 40 × cosine, weight .025 | Bit recall −.039 / −.034 at epoch 1 (guard failed by 20σ). Memory-query hit@1, epoch 1 against the reference's final: any reference .864 → .885, same adduct .897 → .919, other adduct same polarity .043 → .035, opposite polarity .006 → .053 | stopped: identity for class 1 improves, but arranging the shared query space by molecule pushes the prior's neighbours away |

`-simulated-sibling-light` (the sibling term at a quarter of the weight) was stopped in epoch 0 when the direction
changed to candidate scoring; the separate identity head (design 4 of multi-spectrum signal, code copy
`outputs/experiments/identity-head/code`, read by `scripts/adhoc/probe_identity.py`) was built but never ran.

The encoder's own reading, with the prior replaced by the marginal (`validate_direct_path.py`): no stage .424,
original stage .447, prior dropout .536 (novel .428 / .446 / .489). The stage and prior dropout improve the encoder,
but the final prediction is the prior's (removing the encoder's own part changes bit recall by −.003 to +.001); see
[screen convergence](../../research/encoder/screen-convergence.md#final-checkpoints-prior-and-head-apart).

## Simulator notes

- **Fixed-count draw bug (found with the learned model):** drawing a fixed number of fragments in proportion to
  their weights (the `rates` mode of runs 1 and 3) ignores the weights' absolute size, so the intact precursor
  appeared in .27 of simulated spectra at every energy against .03-.86 in real ones. The learned mode draws each
  fragment independently; its fit's calibration by cut count and energy band is kept in `rates.json` (intact molecule
  observed/predicted .82/.81 under 15 eV, .86/.82 at 15-25, .62/.55 at 25-50, .04/.07 at 50-70; cut fragments within
  .02).
- **Faster fragment enumeration:** `fragments.cut_parts` (used by `fragment_table` and `fragment_masses`) enumerates
  only the cuts that disconnect the molecule: cycle-space XOR labels on a DFS tree mark bridges (label 0) and two-edge
  cuts (equal labels), so only ring pairs need a reachability search. Identical output on 3,004 structures, 2.5-2.8×
  faster.
- **Faster simulator:** it decodes pool graphs to SMILES itself (`pool_smiles`) instead of `RetrievalPool.names`,
  whose discarded canonical-tautomer key took 47% of the time; per-peak targets compute bits only for drawn fragments
  (`fragments.inside_bits`); 16 workers by default. Byte-identical output on 1,000 structures with per-peak targets.
