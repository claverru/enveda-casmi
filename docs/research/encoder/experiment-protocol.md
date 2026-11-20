# Experiment protocol for pretraining changes (research, 2026-11-13)

**Sets superseded (2026-11-20):** the fold-0 validation rows of `fold_rows` used here are replaced by the read fold of [data splits](../../ongoing/data-splits.md).

How to judge a change to the [simulated-fragment stage](../../validation/runs/simulated-fragments.md) faster and with a
decision that holds: the noise floor between screens, which epoch and metric decide, whether a probe can replace the
screen, where the pipeline's time goes, and the next experiments ranked by effect per GPU hour. Read-only on run
outputs (60 screens, their per-epoch validation rows and logs); CPU probes on saved stage weights (4 threads, nice
19); nothing trained on GPU. Code revision `2227ec1` plus working changes.

Tags: **[rows]** computed here from `fold-0/validation/epoch-*.parquet`, paired by molecule; **[log]** from
`outputs/training/logs`; **[probe]** CPU measurement in this session; **[est.]** my estimate.

## Verdict

- **The decisions so far were read against bars and metrics that were too noisy.** Between screens that should tie,
  true mass moves by .004 and formula top-1 by .013, four and three times their per-molecule standard errors. Bit
  recall moves by .0015, no more than its standard error. Bit recall is the metric that decides.
- **Re-read with that noise:** the original simulated stage is a real gain (3-4 σ), the energy-aware simulator and
  the per-peak targets are real losses against it, the from-scratch stage is a real loss, and the COCONUT draw and
  the body-only hand-over are undecided (1.5-1.8 σ below). The reference is the best of five stage variants, so a
  variant that truly ties is expected about .002 below it.
- **No probe replaces the screen.** A frozen linear probe and the stage's own direct path on real validation spectra
  both score the from-scratch stage level with the reference, and the COCONUT draw above it. Epoch 0 and 1 of the
  screen mislead too (now four times). Epoch 3 gives the final-epoch decision in every pair.
- **Protocol:** decide on paired bit recall (all and novel) at epoch 3 of the unchanged 5-epoch screen; finish the
  screen and run the isomer read only for a candidate that is not a stop. 48 min of GPU instead of 56, and 31 min if
  the one-pass stage holds.
- **Largest exact speedup:** the simulator spends 47% of its time on a canonical-tautomer key it throws away. Without
  it and on 16 workers, 1M structures take about 4 min instead of 16.
- **The stage's own signal saturates in the first pass and washes out in the screen.** Simulated-spectrum loss falls
  .0457 → .0393 in pass 1 and .0372 after pass 3; six passes reach .0369 and the from-scratch stage .0374. Frozen
  features gain +.04 to +.05 bit recall from the stage; after the screen +.006 is left. The next experiments follow
  from these two facts.

## 1. Noise floor between screens

Final epoch, every pair inside a group of screens that the docs call tied, paired by molecule [rows]. "Run noise" is
the root mean square of the paired differences; the standard error is the usual per-molecule one that
`compare_screens.py` prints.

| Metric | Standard error | Run noise, 512-wide (4 screens) | Run noise, 256-wide null architectures (6) | Run noise, 256-wide GeMS variants (6) | σ of one comparison |
|---|---|---|---|---|---|
| Bit recall ↑ | .0013 | .0015 | .0015 | .0011 | **.0020** |
| Bit recall, novel ↑ | .0020 | .0015 | .0017 | .0011 | **.0025** |
| Bit precision, novel ↑ | .0013 | .0013 | .0010 | .0008 | .0018 |
| True mass ↑ | .0010 | .0040 (max .0064) | .0016 | .0016 | **.0041** |
| True mass, novel ↑ | .0013 | .0031 | .0009 | .0020 | .0034 |
| False-token strength, novel ↓ | .0013 | .0014 | .0017 | .0025 | .0019 |
| Formula top-1 ↑ | .0045 | .0133 (max .021) | .0047 | .0046 | **.014** |
| Isomer reciprocal rank, all / novel ↑ | .0047 / .0072 | not measured | | | about .007 / .009 [est.] |

- Groups: `encoder-screen-512-gems-3p`, `-4p`, `-5p-batch-trace`, `-5p-two-per-batch` (depths that tie, one of them a
  new data order); `encoder-screen-base`, `-formbias`, `-nomix`, `-nopair`, `-pool`, `-ppm`; `encoder-screen-pre-clean`,
  `-pre-clean-2p-cool`, `-pre-clean-2p-pass2`, `-pre-wsd-cool1`, `-pre-wsd-cool2`, `-pre-graded`. The groups are
  not exact repeats, so the run noise is an upper bound.
- σ of one comparison is the standard error and the 512-wide run noise in quadrature. The isomer rank has no
  near-duplicate reads; its estimate is the bit-recall run noise times the measured ratio of mean changes (3.6 all,
  2.2 novel).
- The closest pair, the same encoder on two data orders (`-5p-batch-trace` against `-5p-two-per-batch`): bit recall
  +.0001, novel +.0004, true mass +.0015, formula top-1 −.010.
- True mass and formula top-1 jump in the 512-wide screens at 4e-4 (the same pair at epoch 1: true mass −.008,
  formula top-1 −.071). The standard errors printed today do not contain that.
- One 512-wide screen in twelve collapsed by chance (`encoder-screen-512-gems-5p`, [depth audit](depth-audit.md)). A
  screen whose true mass falls between epochs is a failed draw or a failed start, not a measurement.

### The simulated-fragment runs in σ

Final epoch against the original simulated stage (`encoder-screen-512-gems-3p-simulated`) [rows]:

| Run | Bit recall ↑ | Bit recall, novel ↑ | True mass ↑ | Isomer rank, all ↑ | Reading |
|---|---|---|---|---|---|
| No stage (`encoder-screen-512-gems-3p`) | −.0064 (3.2 σ) | −.0094 (3.8 σ) | −.0108 (2.6 σ) | −.023 (3.2 σ) | the stage is a real gain |
| COCONUT draw | −.0029 (1.5 σ) | −.0039 (1.6 σ) | −.0054 (1.3 σ) | −.012 (1.7 σ) | undecided |
| Body-only hand-over | −.0035 (1.8 σ) | −.0046 (1.8 σ) | −.0073 (1.8 σ) | −.013 (1.8 σ) | undecided |
| Energy-aware simulator | −.0079 (4.0 σ) | −.0070 (2.8 σ) | −.0166 (4.0 σ) | −.018 (2.5 σ) | real loss (confounded with peak count) |
| Per-peak fragment targets | −.0027 (1.4 σ) | −.0055 (2.2 σ) | −.0077 (1.9 σ) | −.019 (2.8 σ) | loss; isomer rank novel .390, below no stage |

- The original plan's go bars (novel isomer rank +.03, novel bit recall +.02) sat at 3.5 σ and 8 σ. "Between" was the
  bar, not the effect.
- Formula top-1 differences up to .03 (energy-aware −.030, body-only −.012) are at or inside two σ of that metric.
- **Winner's curse.** The reference is the best of five GeMS-initialised stage variants. Against no stage, the
  five average +.003 bit recall and +.010 isomer rank; the reference is +.006 and +.023. Part of every "below the
  reference" is the reference's own luck, and no rerun is needed to act on that: read ties as ties.
- Every variant that starts above the reference at epoch 0 ended below it (4 of 4: +.054, +.045, +.072, +.076 true
  mass at epoch 0).

## 2. What predicts the final epoch

### Epochs of the same screen

Share of screen pairs whose final-epoch order (difference ≥ .005) already holds at an earlier epoch, and the rank
correlation with the final epoch [rows]:

| Metric | Group | Epoch 0 | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|---|---|
| Bit recall, novel ↑ | 512-wide, 10 screens | .73 (ρ .38) | .69 (.44) | 1.00 (.83) | 1.00 (.99) |
| True mass ↑ | 512-wide | .62 (.27) | .65 (.33) | .97 (.90) | 1.00 (1.00) |
| Formula top-1 ↑ | 512-wide | .53 (.07) | .56 (.09) | .92 (.81) | 1.00 (.99) |
| Bit recall, novel ↑ | 256-wide, 34 screens | .95 (.91) | .97 (.96) | 1.00 (.98) | 1.00 (.99) |
| True mass ↑ | 256-wide | .90 (.87) | .98 (.96) | 1.00 (.99) | 1.00 (.99) |

- Epochs 0 and 1 are near chance for hand-over changes (the 512-wide group). They predict only large architecture
  differences (the 256-wide group).
- Epoch 2 keeps large gaps but not the small ones that matter here: at epoch 2 the body-only and COCONUT runs lead the
  reference on novel bit recall (+.0030, +.0012) and end −.0046 and −.0039.
- Epoch 3 is the final epoch for decisions. Paired bit recall against the reference, epoch 3 → 4: no stage −.0067 →
  −.0064, COCONUT −.0026 → −.0029, energy-aware −.0089 → −.0079, body-only −.0043 → −.0035, per-peak −.0032 →
  −.0027. The largest shift is .001, half a σ.
- Training loss does not decide: the median `train/fingerprint` of the last fifth of the screen correlates .49 with
  final novel bit recall in the 512-wide group.
- A screen with fewer epochs (its own shorter cosine) has no evidence in the existing runs; cutting the unchanged
  schedule at epoch 3 does.

### A smaller validation set

No. Validation is 8 s of a 105 s epoch end [log]. On random subsets, the reference's gain over no stage is detected
(z > 2) by novel bit recall in .93 of draws at 500 novel molecules and .56 at 250; by all-molecule bit recall in .91
at 1,000 molecules and .53 at 500 [rows]. The 2,016 molecules are already at the point where molecule noise equals
run noise.

### Probes without the screen

Stage weights, frozen, on the 2,016 fold-0 validation molecules (4,693 spectra) [probe]:

| Stage weights | Direct path, marginal prior: bit recall ↑ (all / novel) | Linear probe, precursor token: bit recall ↑ (all / novel) | Screen, final bit recall ↑ (all / novel) |
|---|---|---|---|
| No stage (`pre-512-gems-3p-cool`) | head untrained | .435 / .394 | .711 / .595 |
| Original simulated stage | .429 / .430 | .488 / .440 | .717 / .604 |
| COCONUT draw | .451 / .436 | .492 / .443 | .715 / .600 |
| Energy-aware simulator | .423 / .425 | .490 / .442 | .710 / .597 |
| Per-peak fragment targets | .431 / .433 | .494 / .447 | .715 / .599 |
| From scratch (no GeMS) | .426 / .427 | .491 / .445 | epoch 1: .455 novel, falling |

- Direct path: the stage's own forward (`BitPredictor.logits` with the marginal as the prior), top-64 bit recall.
- Linear probe: mean precursor token per molecule, standardised, one linear layer to 4,096 bits with the marginal as
  bias, 40 epochs of AdamW on 12,000 fold-0 training molecules (34,568 spectra). Adding the mean peak token gives the
  same ordering (.453 no stage, .495-.500 with any stage).
- Both probes see the stage (no stage −.054 ± .002 on the linear probe). Neither orders the variants: the per-peak
  and COCONUT runs lead, and the from-scratch stage, which fails the screen outright, is level with the reference.
- What the screen measures and the probes do not is how the body adapts next to the kNN prior on real spectra. A
  frozen kNN probe would be the screen's epoch 0 without training, and epoch 0 already misleads.
- The probes are still useful as a **stage sanity read** (30 s of GPU for the direct path): a stage whose direct-path
  recall on real spectra is near the marginal's has a broken simulator.

## 3. Protocol

| Step | What | GPU time | Decides |
|---|---|---|---|
| 0 | Simulate on CPU while the previous experiment trains; reuse the reference's data when only the stage changes | 0 | |
| 1 | Stage (`train_simulated_stage.py`) | 26 min (9 if one pass holds) | Sanity only: simulated-spectrum loss within .001 of the reference's curve unless the change is meant to move it |
| 2 | Screen, unchanged (`train.py --trainer.encoder-only`, 4e-4, 2,048 validation molecules, 5-epoch schedule) | 22 min to the epoch-3 rows | **Stop at epoch 3** if paired bit recall is ≤ −.002 on all molecules and ≤ −.002 on novel ones; stop at any epoch where true mass falls from the epoch before |
| 3 | Finish epoch 4 | 5 min | **Go:** bit recall ≥ +.004 (all) and ≥ +.005 (novel), both 2 σ. **Tie:** anything else; the idea is not adopted and not called worse |
| 4 | Isomer read (`validate_rank_baseline.py`) for a go only | 2 min | Confirms: isomer rank, all ≥ +.010 |

- **Reference:** `encoder-screen-512-gems-3p-simulated`, paired with `compare_screens.py --epoch 3` and `--epoch 4`.
  A go becomes the new reference.
- **Guards at the final epoch** (regressions beyond 2 σ of the metric): true mass ≥ −.008, novel bit precision ≥
  −.004, novel false-token strength ≤ +.004, formula top-1 ≥ −.03, `val/retrieval` ≤ +.005.
- **Rows that leave the decision:** novel isomer rank as a go bar (σ about .009 against effects of .02), formula
  top-1 as anything but a guard, and every epoch before 3.
- **The stop rule on existing runs:** it stops the COCONUT (−.0026 / −.0029 at epoch 3), body-only, energy-aware and
  per-peak runs at epoch 3 and keeps the reference against no stage (+.0067 / +.0093). It would have saved 7 min on
  each of the four.
- **Per experiment:** 48 min of GPU for a stop (26 + 22), 56 for a go, against 56 plus 16-24 min of serial simulation
  today. With a one-pass stage, 31 and 39.
- **Ties.** Two undecided variants cost two GPU hours and changed nothing. A change whose expected effect is under
  .004 bit recall cannot be decided by one screen; do not queue it.

## 4. Pipeline speed

Per experiment today [log]: simulation 15:41 (24:00 with per-peak targets, 8 workers), stage 25:56, screen 27:40,
isomer read 2:13.

### Simulation (`simulate_fragment_spectra.py`)

Profile of one 500-structure chunk, one process [probe]: 6.8 ms per structure (10.3 ms with per-peak targets); the
logs give 7.5 ms per structure per worker.

| Finding | Change | Saving | Same output |
|---|---|---|---|
| `pool.names` computes the metric key of every structure (`canonical_tautomer`, 3.2 ms each) and the simulator uses only the SMILES: 1.60 of 3.41 s, 47% (1.63 of 5.17 s with targets) | Decode the SMILES without the key | 1M structures 15:41 → about 8:30; with targets 24:00 → about 16:30 | identical |
| `fragment_bits` tests every Morgan environment against every fragment of the table, 1.4 of 5.17 s (27%), and only the drawn fragments are written | Compute the bits of the drawn fragments only | up to a quarter of the per-peak simulation | identical |
| 8 workers on a 32-core machine; the stage's and screen's loaders are mostly idle (section below) | 16 workers | about half the wall time | identical |
| Simulation runs in series with the GPU queue | Start it when the previous experiment's stage starts; stage-only changes (passes, loss weights, hand-over) reuse `simulated-fragments-1m` | 16-24 min per data change, all of it for stage-only changes | — |

Together: 1M structures in about 4 min, 4M in about 13 instead of 46. `fragment_table` itself is 1.1 of 3.4 s and
the per-peak random draws under .3 s; neither is worth touching.

### Stage (`train_simulated_stage.py`)

- **GPU-bound.** One worker collates a 128-structure batch in 102 ms, 93 ms of it the formula candidates [probe]; 12
  workers supply about 118 batches a second against 15 steps. The loader needs nothing.
- **The step is eager.** 66 ms for 256 spectra; the screen's compiled step is 88 ms with a 2.5M-row kNN search and
  the detector on top. Compiling the fine-tune's losses gave +39% ([training speed](../../engineering/training-speed.md)).
  Expected here 26 → 19-21 min less 1-3 min of compilation [est.]; measure with a 3-minute profile when the GPU is
  free before adopting.
- **Padding in the head.** Every batch is 100 peaks wide and spectra hold 57-61 peaks, so 40% of the 256 × 100 ×
  4,096 peak scores are computed for padding and masked. Scoring valid tokens only is exact; the gain is unmeasured.
- **Passes are the real lever** (an experiment, not an exact speedup; section 5). Simulated-spectrum fingerprint loss
  by share of the run [log]:

| Stage | first 5% | end of pass 1 | middle | end |
|---|---|---|---|---|
| Original, 3 passes | .0457 | .0393 | .0381 | .0373 |
| Six passes (stopped at 77%) | .0462 | .0403 (at 1/3) | .0387 | .0369 |
| From scratch, 3 passes | .0456 | .0403 | .0388 | .0374 |
| Per-peak targets, 3 passes | .0510 | .0400 | .0390 | .0379 |

- The stage ran at a peak rate of 2e-4 (the YAML's `trainer.learning_rate`), not the 4e-4 the
  [setup table](../../validation/runs/simulated-fragments.md#setup) states.
- The per-worker formula cache grows with distinct formulas (253,513 in 1M structures, about 4.5 kB each): about
  .5 GB per worker over three passes of 1M, under 1 GB per worker for 4M in one pass [est.]. Not a risk at 39 GB.

### Screen (`train.py --trainer.encoder-only`)

- Per epoch 3:31 of training at 11.4 steps a second and 1:45 outside it: the kNN-memory refresh, 8 s of validation,
  the checkpoint [log]. Five epoch ends are 8.8 of 27.7 min.
- The refresh cannot be skipped exactly: it rewrites the memory the next epoch trains against, so validating only
  at the end is a different screen and would need the reference rerun.
- The exact saving is the cut at epoch 3 (5:15) and the isomer read only for a go (2:13): section 3.
- Compilation costs about 20 s of epoch 0; start-up and shutdown 50 s. Nothing to gain there.

## 5. Next experiments, ranked by effect per GPU hour

One change each, against the reference, judged by section 3.

| # | Experiment | Change | GPU | Evidence | Go | Stop |
|---|---|---|---|---|---|---|
| 1 | One-pass stage | `--epochs 1` on `simulated-fragments-1m`; nothing else | 9 + 28 min, no simulation | Loss .0393 after pass 1 at the peak rate, .0373 after three, .0369 on six; the from-scratch stage reaches the same loss | Within the tie band of the reference (bit recall ≥ −.004, novel ≥ −.005): one pass becomes the standard and every later run costs 17 min less | Below the band: keep three passes; dose matters, so read the 4M run as a dose test |
| 2 | Simulated molecules inside the screen | A quarter of each screen batch is simulated molecules on the direct path with the marginal prior (the stage's loss), from the reference's stage weights | about 35 min, no simulation | The stage adds +.042 to +.054 bit recall to frozen features and +.006 survives the screen; fine-tunes kept a quarter of earlier screen gaps ([depth audit](depth-audit.md)) | Bit recall ≥ +.004, novel ≥ +.005: then repeat without the separate stage, which would remove 26 min from every experiment | Tie: retention is not the limit; do not mix in the fine-tune either |
| 3 | Fragment dose | Simulator with the unexplained share halved (.64 → .32) at the same peak count; original rates, random draw | 16 min CPU ahead, then 48-56 min (31-39 after #1) | The one confounded loss also cut peaks 60 → 46; the diagnosis says fragment information beats realism; this is its only clean test | Go by the protocol: then the energy-aware simulator at matched fragment count is worth one run | Tie or stop: the simulator's content is not the lever; stop simulator variants |
| 4 | Fine-tune from the reference screen | The cancelled `ft-512-gems-3p-simulated` against `ft-512-gems-3p`, plus `probe_same_molecule.py` on both | 48 min + 4 min | The line's value past the screen is unmeasured. Power is low: a quarter of +.011 true mass is +.003 against a standard error of .003 on 502 molecules | Novel p̂ or true mass above +2 standard errors, or fingerprint-match hit@10 on novel molecules ≥ +.02: the gain survives | Tie: expected if the usual quarter is kept; it then argues for #2, not against the stage |
| 5 | Pipeline distillation on GeMS | Real GeMS spectra with candidate-snapped fingerprints as stage rows ([GeMS better use](gems-better-use.md)) | 10 min no-training read first; the build is hours | The only queued idea that adds real spectra of unmeasured molecules; the stage on fake spectra saturates in one pass | The no-training read's own bar (+.03 novel true mass with the truth in) | Read fails: do not build |

- **In flight.** The 4M one-pass run is the dose test in structures. Expect a tie: three passes over 1M show no gap
  between seen and fresh structures to close (the loss still falls through pass 3, and six passes add .0004). A tie
  there and a tie in #1 close scale in both directions.
- **Not queued, with the reason.**
  - Stage learning rate and loss weights: no evidence that they bind. The loss plateaus under the schedule, and the
    one added loss (per-peak, weight .5) lost.
  - Another draw or domain weighting (COCONUT share): undecided at 1.5 σ; a rerun to decide it is variance work.
  - Head hand-over variants: same.
  - A repeat of the reference: the cleanest fix for the winner's curse, but a variance-only run. Experiments 1 and
    the 4M run are near-repeats of it and will show where its mean lies.
- **Order.** 1 first (it shortens everything after it), 2 and 3 next (3's simulation runs during 2), 4 once on the
  best encoder of 1-3, 5's read any time on CPU.

## Probes

Scratch scripts in the session scratchpad, not kept. CPU, 4 threads, nice 19.

- **Rows:** Polars joins of `outputs/training/encoder-screen-*/fold-0/validation/epoch-{0..4}.parquet` on `library`
  and `structure`; novel is `nearest` < .7 (`RELATIVE_SIMILARITY`); isomer rank from `fingerprint_rr` of the
  `rank-read-*` and `rank-baseline-*` rows with `rank_candidates` > 1.
- **Direct path and linear probe:** `SpectrumEncoder` with `memory_rows` 1, weights from each stage's `encoder.pt`,
  the validation set of `fold_rows` (2,048 molecules requested), one deterministic spectrum set per molecule as in
  validation. 28 s per checkpoint for the direct path, 200 s for 12,000 training molecules of features. Peak
  resident memory 4.9 GB (the labelled-spectra join).
- **Simulator profile:** `cProfile` of `simulated(0)` on the first 500 pool ids of `simulated-fragments-1m` with its
  `rates.json`, with and without per-peak targets. Loading `RetrievalPool` peaked at 11 GB resident.
- **Collation:** `SimulatedSpectra.collate` on 20 random 128-structure batches, one thread.
- **Not measured:** GPU step profiles of the stage (compile, padding), and the isomer rank's run noise.
