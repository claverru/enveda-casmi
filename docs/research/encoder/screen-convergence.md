# Why the simulated-stage screens start apart and converge (research, 2026-11-13)

Why the reference screen (`encoder-screen-512-gems-3p-simulated`) starts lowest at epoch 0 (.605 bit recall), is level
by epoch 2 and ends highest, and why every [simulated-fragment](../../validation/runs/simulated-fragments.md) variant ends at
.710-.717. Read-only on run outputs, plus one CPU probe on the final checkpoints (4 threads, nice 19, no GPU, nothing
trained). Code revision `2227ec1` plus working changes.

Tags: **[log]** from `fold-0/metrics/metrics.csv`; **[rows]** from `fold-0/validation/epoch-*.parquet`, paired by
molecule; **[probe]** `scripts/adhoc/probe_prior_head_swap.py`, output `outputs/training/prior-head-swap-simulated-screens`,
log `outputs/training/logs/prior-head-swap-simulated-screens.log`.

## Verdict

- **The reference's epoch 0 is a training jolt caught by the validation step, not its stage weights.** At step 2,350
  all three training losses jump together; validation runs at step 2,400. The same weights give .673 and .670 at
  epoch 0 in two other screens, one of which has the same jolt at step 2,470, 70 steps after validation.
- **Epochs 0 and 1 are ordered by where each screen's jolt falls.** Six of seven screens that take a pretrained head
  jolt once between steps 1,100 and 4,500, where the rate is 1.8e-4 to 4e-4. Body-only and per-peak have none and
  lead at epochs 0 and 1. The reference does not overtake; it recovers.
- **Final bit recall is the kNN neighbour prior.** With the head removed, each final checkpoint scores within .003 of
  its full readout (.714 against .711 without a stage, .717 against .718 for the reference). Every screen learns the
  same retrieval on the same library, so every screen lands on .71.
- **The stage is not overwritten.** Without the prior, the reference's head reads .448 against .424 without a stage,
  and .429 straight after the stage. That gain is real and kept; bit recall cannot show it because the prior decides
  the top 64 bits.
- **What a stage variant changes in bit recall is small and has two parts.** The head, next to any prior: +.002 to
  +.004 (novel +.005 to +.007), measured to ±.0005. The prior: ±.003, measured to ±.0013, noise for all but the
  energy-aware run. The reference's final lead is one part or the other depending on the rival, as expected from the
  best of five.
- **No measurement artefact.** An independent CPU recomputation reproduces the logged bit recall to .0002.

## 1. Why the reference starts lowest

### Nothing differs in the run or its weights

- **Configuration:** the screens' `config.yaml` differ only in `paths.encoder_weights` (and `paths.simulated`,
  `trainer.simulated_batch` for the mixed screen). The stages' `config.yaml` are identical.
- **Hand-over:** every stage's `handed.json` lists the same 122 tensors (encoder body, predictor, formula head).
  `encoder-body.pt` is the reference's file without `encoder.predictor.*` and `formula.*` (73 tensors, equal values).
- **Code:** `src` did not change between the first and the last screen (latest file 09:27, first screen 12:53).
  `train_simulated_stage.py` changed at 17:19, for the per-peak loss only.
- **Weights:** the reference stage is in the middle of the others on every norm.

| Stage weights | Predictor head weight norm | Head bias | Predictor norm weight | Formula weight | Change from GeMS, peak layers |
|---|---|---|---|---|---|
| Original (reference) | 53.0 | 1.89 | 28.7 | 3.14 | .171 |
| COCONUT draw | 55.3 | 1.90 | 29.6 | 3.06 | .176 |
| Energy-aware simulator | 53.1 | 1.91 | 28.4 | 3.14 | .171 |
| Per-peak fragment targets | 62.3 | 2.00 | 26.2 | 3.19 | .175 |
| 4M structures, one pass | 55.9 | 1.94 | 29.2 | 3.36 | .187 |

- **One difference, on the baseline's side:** `encoder-screen-512-gems-3p` ran on 2026-11-12, before the sampler fix
  of [non-finite batches](depth-audit.md#follow-up-the-non-finite-formula-loss-2026-11-13). It logs `inf` formula losses and the one-molecule
  batch spike at step 3,171; the simulated screens do not. The fix changed nothing measurable in its own checks.

### The same weights start at .67 in two other screens

| Screen from `simulated-stage-512-gems-3p/encoder.pt` | Epoch-0 bit recall ↑ | Epoch-0 `val/retrieval` ↓ | Jolt |
|---|---|---|---|
| Reference | .605 | .1065 | step 2,350, before validation |
| Simulated molecules in the batches (`-simulated-mixed`) | .673 | .0978 | steps 3,000-4,500 |
| Prior dropout (`-simulated-prior-dropout`) | .670 | .0975 | step 2,470, after validation |
| Body only (`-simulated-body`, fresh head) | .675 | .0969 | none |

Neither is an exact repeat (each changes the training loss), but both changes act from step 0 and neither moved the
loss before step 2,300.

### The jolt

Training losses minus the mean of the two screens without a jolt (body-only, per-peak), same step and data order,
×1,000 [log]:

| Step | Reference: fingerprint / retrieval / formula | Prior dropout, same weights |
|---|---|---|
| 2,309-2,329 | +0 / +1 / +1 | +2 / +1 / +3 |
| 2,339 | +2 / +4 / +3 | +8 / +5 / +7 |
| 2,349 | +5 / +13 / +10 | +2 / 0 / +1 |
| 2,359 | **+18 / +17 / +16** | +9 / +6 / +10 |
| 2,369-2,399 | +12 / +11 / +9 | +3 / 0 / +4 |
| validation at 2,400 | bit recall **.605** | bit recall **.670** |
| 2,409-2,449 | +4 / +10 / +9 | +3 / +1 / +1 |
| 2,469-2,499 | | **+15 / +24 / +9** |
| 2,509-2,549 | | +9 / +17 / +9 |

- All three losses rise within 20 steps, so the shared body moved, not one head.
- The retrieval loss recovers slowest: the reference stays +.002 to +.006 above the others until step 4,700. That is
  the kNN query, and so the prior.
- At epoch 0 the reference loses .082 on relatives and .039 on novel molecules against no stage [rows]. Relatives
  are the molecules the prior serves, so the loss is in the neighbours.
- Across the eight screens, epoch-0 bit recall follows epoch-0 `val/retrieval` in order: .1065 → .605, .1012 → .649
  (energy-aware), .0993 → .659 (COCONUT), .0979 → .666 (no stage), then .0969-.0978 → .670-.677.

### Where each screen's jolt falls

Mean loss above the cross-run median per 100 steps, ×1,000, largest window [log]:

| Screen | Jolt (steps) | Fingerprint / retrieval at its worst | Epoch 0 | Epoch 1 |
|---|---|---|---|---|
| Energy-aware | 1,100-2,300 | +15.7 / +9.5 | .649 | .695 |
| Reference | 2,340-3,000, retrieval to 4,700 | +6.7 / +7.4 | .605 | .688 |
| COCONUT | 2,400-2,500 and 3,000-3,600 | +4.5 / +7.8 | .659 | .689 |
| Simulated molecules mixed in | 3,000-4,500 | +10.6 / +16.7 | .673 | .686 |
| Body only | none | under +2 | .675 | .700 |
| Per-peak | none | under +1 | .677 | .699 |
| No stage | none (one-molecule batch at 3,171) | | .666 | .695 |

- The lowest epoch-0 values are the two screens hit before step 2,400; the lowest epoch-1 values are the three hit
  during epoch 1. "Fits the training data slowest around epoch 1" for the reference and COCONUT is this recovery.
- Final training fingerprint loss does not separate the runs: .0217-.0223 for all but the energy-aware run (.0231).

### Learning rate

- `cosine_schedule` warms up over `int(steps × warmup_fraction)` = 2,400 steps: exactly epoch 0. The first validation
  runs at the peak of 4e-4 [log: 3.997e-4 at step 2,399].
- The stage trained the same weights at a peak of 2e-4, and 512-wide fine-tunes run at 2e-4 because 4e-4 collapses
  them ([width 512](width-512.md)). The jolts are the instability already recorded for 4e-4 screens ([non-finite
  batches](depth-audit.md#follow-up-the-non-finite-formula-loss-2026-11-13)): a chance event from nondeterministic GPU kernels, at a different
  step in each run.
- A pretrained head makes it likelier, not certain: six of seven screens with a pretrained head and formula head
  jolted (per-peak did not); body-only and no stage, with fresh heads, did not. Not tested further.

## 2. Why everything converges

### How the prior enters

- `SpectrumEncoder.forward`: `logits = head(peaks) pooled per molecule + logit(prior.clamp(.01, .99))`.
- `EmbeddingMemory.prior`: the mean of the 32 nearest library structures' fingerprints, weighted by
  `exp(40 × cosine)`. A bit that no neighbour has sits at logit −4.6; one that all have at +4.6. The head's scores
  have a standard deviation of 1.2-1.3.
- `on_validation_start` → `refresh_memory` re-encodes the whole bank with the current weights before every
  validation, so the validation prior is always fresh and equally built in every screen.
- Bit recall is the share of true bits among the 64 highest logits (ceiling .985; 45 true bits on average).

### Final checkpoints, prior and head apart

Each `last.ckpt` holds the bank embeddings refreshed at its last validation. The probe encodes the 2,016 validation
molecules on CPU, searches that bank, and scores the head and the prior together, apart, and swapped between runs
[probe]. Bit recall, all / novel / relative:

| Screen | Logged | Probe, full readout | Prior alone | Head, marginal prior | Stage weights, marginal prior |
|---|---|---|---|---|---|
| No stage | .7111 / .595 / .818 | .7112 / .595 / .818 | .7139 / .593 / .825 | .424 / .429 / .420 | head untrained |
| Reference | .7174 / .604 / .822 | .7176 / .604 / .822 | .7173 / .596 / .829 | .448 / .446 / .449 | .429 / .430 / .428 |
| COCONUT draw | .7146 / .600 / .820 | .7148 / .600 / .820 | .7143 / .593 / .826 | .448 / .445 / .450 | .451 / .436 / .465 |
| Energy-aware | .7096 / .597 / .813 | .7093 / .597 / .812 | .7095 / .590 / .820 | .434 / .438 / .431 | .423 / .425 / .422 |
| Body only | .7139 / .599 / .819 | .7139 / .599 / .819 | .7143 / .593 / .826 | .435 / .439 / .431 | as the reference |
| Per-peak | .7148 / .599 / .822 | .7147 / .599 / .821 | .7174 / .595 / .830 | .431 / .434 / .429 | .431 / .433 / .428 |

- **Removing the head changes bit recall by −.003 to +.001.** It adds +.002 (no stage) to +.008 (reference) on novel
  molecules and costs .006-.009 on relatives in every run.
- 86% of the 64 chosen bits are the prior's own top 64. Under 1% of chosen bits are absent from every neighbour,
  while 9% of true bits are.
- The screen alone teaches the direct path to .424; a stage adds .007-.024 to that, and the screen keeps it.

### What a stage changes, by part

Head of one run scored with the prior of another, all molecules [probe]:

| Head \ prior | No stage | Reference | Body only | Per-peak | COCONUT | Energy-aware |
|---|---|---|---|---|---|---|
| No stage | .7112 | .7145 | .7130 | .7134 | .7123 | .7079 |
| Reference | .7159 | .7176 | .7160 | .7181 | .7163 | .7121 |
| Body only | .7138 | .7162 | .7139 | .7162 | .7142 | .7093 |
| Per-peak | .7140 | .7154 | .7143 | .7147 | .7131 | .7093 |
| COCONUT | .7151 | .7178 | .7160 | .7175 | .7148 | .7117 |
| Energy-aware | .7141 | .7164 | .7147 | .7161 | .7140 | .7093 |

Reference minus each run, one part swapped and averaged over the six choices of the other part, paired by molecule
(the script prints the same effects against the no-stage screen; these are their differences, with the error of the
direct pairing computed from the stored arrays):

| Reference minus | Head ↑ | Head, novel ↑ | Prior ↑ | Prior, novel ↑ | Logged difference |
|---|---|---|---|---|---|
| No stage | +.0039 ± .0005 | +.0069 ± .0008 | +.0023 ± .0013 | +.0025 ± .0019 | +.0064 |
| COCONUT draw | +.0005 ± .0005 | +.0008 ± .0007 | +.0022 ± .0011 | +.0028 ± .0017 | +.0029 |
| Body only | +.0021 ± .0004 | +.0028 ± .0007 | +.0017 ± .0011 | +.0021 ± .0016 | +.0035 |
| Per-peak | +.0025 ± .0005 | +.0040 ± .0008 | +.0003 ± .0012 | +.0015 ± .0019 | +.0027 |
| Energy-aware | +.0019 ± .0005 | +.0030 ± .0008 | +.0064 ± .0012 | +.0046 ± .0018 | +.0079 |

- **Head:** every stage's head beats the no-stage head (+.002 to +.004). The reference and COCONUT heads tie; body
  only, per-peak and energy-aware are .002 behind them. The errors are per-molecule only; run-to-run noise of the
  head part is not measured.
- **Prior:** differences are within two standard errors except the energy-aware run (−.006), whose loss to the
  reference is mostly its neighbours, not its head.
- **The reference's lead has no single cause:** against COCONUT it is the prior, against per-peak the head, against
  body only both. That is the winner's curse of the [experiment protocol](experiment-protocol.md#1-noise-floor-between-screens)
  seen from inside: the best of five on two parts that vary separately.

### Why the earlier explanations fell short

- "The screen overwrites pretraining": it does not; the direct path keeps the stage's gain (.448 against .424).
- "The prior masks the gain once the bank matures": right about the level, and it does not need to explain an
  overtaking, because there is none. The reference was knocked down at step 2,350 and came back.

## 3. Measurement artefacts

- **`compare_screens.py`:** none. It joins on (library, structure), 2,016 unique rows in every screen, same
  molecules. Its ± is the per-molecule error only, as the experiment protocol already says.
- **Validation:** none. The probe's independent search and float32 forward reproduce the logged bit recall to .0002
  (mean absolute per-molecule difference .003, from bf16 rounding of ties).
- **Reading, not computing:** the first validation sits at the rate's peak, and bit recall is decided by the prior.
  Both are properties of the protocol, not bugs.

## 4. Tests

### Run: prior and head apart (decides the convergence)

```bash
CUDA_VISIBLE_DEVICES= nice -n 19 uv run --locked python -m scripts.adhoc.probe_prior_head_swap \
  --runs '["encoder-screen-512-gems-3p","encoder-screen-512-gems-3p-simulated","encoder-screen-512-gems-3p-simulated-coconut","encoder-screen-512-gems-3p-simulated-learned","encoder-screen-512-gems-3p-simulated-body","encoder-screen-512-gems-3p-simulated-peaks"]' \
  --stages '["outputs/training/simulated-stage-512-gems-3p/encoder.pt","outputs/training/simulated-stage-512-gems-3p-coconut/encoder.pt","outputs/training/simulated-stage-512-gems-3p-learned/encoder.pt","outputs/training/simulated-stage-512-gems-3p-peaks/encoder.pt"]' \
  --output outputs/training/prior-head-swap-simulated-screens
```

Two to three minutes a screen on 4 threads, about 4 GB; run once here for the six screens. If the head carried the result, the full readout would be far above the prior
alone and the heads would not be interchangeable; they are within .003 and swap freely.

### Not run: the epoch-0 jolt

| Test | Cost | If the jolt explanation holds | If it is the weights |
|---|---|---|---|
| Repeat the reference screen unchanged and stop it after the first validation | 6 min GPU | bit recall .66-.68, `val/retrieval` about .098, unless a jolt again falls in steps 1,100-2,400 | .605 again with no loss jump before step 2,400 |
| The same screen at a 2e-4 peak, first two epochs | 12 min GPU | no jolt; epoch 0 ordered as the direct path (reference at or above body only) | reference still .06 below body only at epoch 0 |

The prior-dropout screen already is most of the first test (same weights, same jolt 120 steps later, .670).

### Cheaper from now on

Two more validation numbers per epoch would show this split in every screen without a probe: top-64 recall of the
prior alone, and of the head with the marginal as the prior. Expected in any screen: the first follows `val/bit_recall`
within .003 from epoch 1; the second carries the stage's gain from epoch 0 and is the number a direct-path stage should
be judged on, together with the head effect on novel molecules.
