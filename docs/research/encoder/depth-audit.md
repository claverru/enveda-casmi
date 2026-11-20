# Audit of the GeMS-only encoder-depth runs (3, 4 and 5 passes)

**Status, 2026-11-13.** Audit by reading run files, logs, CSVs and checkpoints on CPU; nothing was retrained. Item 2
of the fixes was then traced and fixed ([follow-up](#follow-up-the-non-finite-formula-loss-2026-11-13)): the
non-finite loss was a compiler bug on one-molecule batches, and the 5-pass collapse did not reproduce.
Runs: `outputs/experiments/data-fixes/queue-encoder-passes-gems-interleaved.sh`, night of 2026-11-12.

## Verdict

**A measurement problem in the encoder-only screens. The pretraining chain is correct, and the fine-tune result is
genuine.**

1. **Pretraining is clean.** Resume, kill, adduct remap, cooldowns and weight hand-offs all check out. The loss falls
   every pass (.0676 → .0656 → .0645) with no sign of memorising GeMS.
2. **The screens at 4e-4 are unstable on the post-data-fix data.** Each screen's training losses jump near the peak
   learning rate, at a different step per run, and some never recover.
   - **Pass 5 below pass 2 is an artefact.** `encoder-screen-512-gems-5p` matched passes 3 and 4 until step 3,109,
     jumped at step 3,119 and stayed damaged to the end.
   - **The +.08 formula top-1 of pass 3 over pass 2 is inflated.** The 2-pass reference screen's formula loss rose at
     step 2,400 and never came back. The same 2-pass encoder scored formula top-1 .916 on the earlier data.
3. **The fine-tune table is genuine: 3 passes = 4 passes = `ft-512-b3`.** The fine-tune reference is `ft-512-b3`, whose
   screen is only .015 true mass below pass 3, and the fine-tune shrinks screen gaps about four-fold.
4. **`ft-512-gems-5p` is tainted.** Its warm start carries the damaged screen encoder, which is where its −.013 true
   mass comes from. `queue-stage4-gems.sh` picked 5 passes anyway (novel p̂ −.006 against −.006 and −.007, a tie) and
   is running stage 4 from `wide512-gems-5p-warm-start.pt`.

**What depth does:** passes 3, 4 and 5 are indistinguishable wherever the measurement is clean. Going from 2 to 3
passes shows a small real gain early in the screen, which the fine-tune does not keep.

## Evidence by candidate

### Resume (`--continue-from`): correct

Checkpoint state, read on CPU:

| Checkpoint | global step | AdamW step | scheduler `last_epoch` | LR |
|---|---|---|---|---|
| `pre-wide512-qk-2p/pass-2.ckpt` | 163,846 | 163,846 | 163,846 | 4e-4 |
| `pre-512-gems-5p/pass-3.ckpt` | 245,769 | 245,769 | 245,769 | 4e-4 |
| `pre-512-gems-4p/pass-4.ckpt` | 327,692 | 327,692 | 327,692 | 4e-4 |
| `pre-512-gems-to5p/pass-5.ckpt` | 409,615 | 409,615 | 409,615 | 4e-4 |

- Each pass is exactly 81,923 steps. The first logged learning rate of every continued run is 4e-4: no warmup reset.
- `pass_decay` is 1.0, so the total-epochs setting cannot change the schedule.
- Each log says "Restored all states from the checkpoint".

**One real quirk: every resumed process replays the same data order and the same corruptions.**
`torch.manual_seed(config.seed)` runs at each start, so the first pass of a process always draws the same shuffle and
the same replaced peaks. `train/replaced` at the first logged step is .1452329 in passes 3, 4 and 5 and in all three
cooldowns, and .1396137 in passes 1 and 2 and the 2-pass cooldown (older code, different stream). So five passes saw
two distinct orders. Within one process the next pass draws a new order (the killed run's pass 4 starts at .1418).

**It did not cause memorisation.** The killed run trained 1,190 steps of pass 4 on a fresh order from the same
weights that `pre-512-gems-4p` replayed:

| Steps 245,769-246,959, 120 logged batches | train loss |
|---|---|
| Fresh order (killed `pre-512-gems-5p`) | .06654 |
| Replayed order (`pre-512-gems-4p`) | .06671 |
| Difference | +.00017 ± .00045 |

Replayed batches are no easier than new ones.

### The kill: harmless

- `pass-3.ckpt` loads, and its loop, optimiser and scheduler counters agree (table above).
- The first batch of `pre-512-gems-3p-cool` and of `pre-512-gems-4p` gives the same loss, .0688848: both loaded the
  same intact weights.
- The 1,190 steps trained after pass 3 were discarded (`last.ckpt` is the pass-3 save).

### Adduct remap: correct

- Row map new ← old is `[0..9, 0, 4, 6, 10]`: dimers copy their monomers, the other-adduct row moves last.
- In the remapped checkpoint every other weight is bit-identical, the adduct rows and both AdamW moments follow the
  map, and loops and scheduler are unchanged. The same holds for the remapped 2-pass cooldown encoder.
- Pass 3 starts at the loss where pass 2 ended (.0687 against .0686).

Side effect of GeMS-only pretraining, not a bug: GeMS rows all use the other-adduct row, so the labelled-adduct rows
get only weight decay. Their norm falls 11.6 → 8.3 → 6.0 → 4.3 from 2 to 5 passes.

### Cooldowns: same recipe everywhere

- All five cooldowns (2-pass, B3, 3, 4, 5 passes) have the same learning-rate trace: 256 warmup steps to 3.87e-4, linear to
  zero at 8,192, fresh AdamW.
- The 2-pass cooldown's config differs only in a recorded `pass_decay: 0.5`, which a cooldown does not use, and in
  the older data settings.
- Cooldown mean loss: .0659 (2 passes), .0640, .0628, .0620.

### Weight loading: correct

- Each cooldown `encoder.pt` equals the backbone of its `last.ckpt`; hashes differ across depths
  (`eb691a3a25d4`, `f950a26b61c2`, `c14f3594bfeb`); all have the same 59 keys.
- `load_state_dict(strict=False)` raises on unexpected keys, so all 59 loaded.
- Each warm start holds the 81 encoder-side keys of its screen's `last.ckpt` and the 362 keys of
  `pretrain-full-t512-cool/decoder.pt`, bit-identical, with the same keys and shapes as `wide512-b3-warm-start.pt`.

### Configs: matched

- The four GeMS screens differ only in `encoder_weights`. `encoder-screen-512-b3` likewise.
- The three fine-tunes differ from `ft-512-b3` only in `decoder_weights`.

### Validation identity and metrics: identical

- Screens: the same 2,016 molecules (965 novel) in every run, `nearest` equal row by row.
- Fine-tunes: the same 502 molecules (240 novel), `nearest` equal.
- The reported table reproduces from the per-molecule files.

### Pretraining curves: sane

Mean train loss per tenth of a pass:

| Pass | first tenth | last tenth | whole pass |
|---|---|---|---|
| 2 | .0732 | .0686 | .0706 |
| 3 | .0687 | .0669 | .0676 |
| 4 | .0662 | .0652 | .0656 |
| 5 | .0648 | .0643 | .0645 |

No spikes, no non-finite values, diminishing gains.

### The screens: unstable, and this is the cause

Mean train fingerprint loss per 200 steps:

| Steps | 2 passes | B3 | 3 passes | 4 passes | 5 passes |
|---|---|---|---|---|---|
| 2,000 | .0340 | .0317 | .0318 | .0319 | .0322 |
| 2,600 | .0289 | .0326 | .0263 | .0264 | .0264 |
| 2,800 | .0302 | .0437 | .0289 | .0288 | .0280 |
| 3,200 | .0289 | .0343 | .0282 | .0285 | **.0450** |
| 4,000 | .0281 | .0342 | .0265 | .0268 | **.0413** |
| 6,000 | .0274 | .0264 | .0244 | .0259 | **.0380** |
| 11,800 | .0251 | .0237 | .0222 | .0223 | **.0274** |

- **5 passes:** identical to 3 and 4 passes through step 3,109, then .044 at step 3,119 against .031. Validation true
  mass goes .439 (epoch 0) → .302 → .341 → .432 → .449.
- **Formula loss jumps in every screen**, at different steps (median train formula × 1,000 per 400 steps):
  - 2 passes: 7.7 → 11.0 at step 2,400, ends at 5.3.
  - B3: 4.3 → 14.5 at step 2,400, ends at 1.7.
  - 4 passes: 4.2 → 8.7 at 3,200 and 3.8 → 12.1 at 5,200, ends at 1.5.
  - 5 passes: 5.6 → 11.1 at 3,200, ends at 3.9.
  - 3 passes: no lasting jump, ends at 1.1. It is the only clean screen.
- The same 2-pass encoder on the earlier data: true mass .512, formula top-1 .916, formula loss falling smoothly.

**Non-finite formula loss on the same batches in every run.** `train/formula` is `inf` at logged steps 3,179, 4,739,
5,459, 9,139, 9,219 and 9,789 in all five screens and all four fine-tunes (one exception: step 5,459 in the 4-pass
screen). Logging covers one step in ten, so about 60 batches per run. The earlier-data screen had one. The weights
survive, so the gradients stay finite. At step 3,179 the screens' fingerprint loss is .17-.22 against a normal .03.

The source of the `inf` is not identified. What is established:
- It follows the data order, not the model.
- `chosen_nll` gives finite values for every structure formula with dummy predictions, including the heaviest.
- The spectrum features of trainable rows are finite and in range.

Leading suspect, unverified: `structures-v2` added 4,972 structures, 556 of them above 1,300 Da. 165 of those are
trainable (2,187 spectra), 7 above 2,000 Da, and their true formula lies outside the candidate table (C ≤ 110).

The fine-tunes at 2e-4 hit the same batches without visible damage.

### Fine-tunes: genuine, with one tainted run

Paired final-epoch differences against pass 3 in the screens, and against `ft-512-b3` in the fine-tunes:

| Encoder | screen true mass ↑ vs 3 passes | fine-tune true mass ↑ vs B3 | fine-tune novel p̂ ↑ vs B3 |
|---|---|---|---|
| B3 | −.015 ± .001 | 0 | 0 |
| 3 passes | 0 | +.004 ± .003 | −.006 ± .005 |
| 4 passes | −.005 ± .001 | +.000 ± .003 | −.007 ± .006 |
| 5 passes | −.053 ± .002 | −.013 ± .003 | −.006 ± .005 |

- Suspicious point 1 compared two different references. Pass 3 leads the 2-pass GeMS screen by .035 true mass but
  leads B3, the fine-tune reference, by .015.
- The fine-tune keeps about a quarter of a screen gap: 5 passes −.053 → −.013, 3 passes +.015 → +.004.
- `ft-512-gems-5p` also has `strength_true` −.017 ± .003, the same signature as its screen (−.040).

### Overfitting GeMS: no evidence

- Replayed batches are no easier than fresh ones (above).
- Passes 3, 4 and 5 give the same screen training curves until the first jump (fingerprint loss .0318, .0319, .0322
  at step 2,000) and close epoch-0 true mass (.446, .444, .439).
- The 2-pass screen is behind from the start (.0340 at step 2,000, epoch-0 true mass .421), so part of the
  2 → 3 gain is real. That screen then also took a formula jump, so the size is not measurable from it.

## What to fix or rerun

1. **Do not use 5 passes.** Stage 4 is running from `wide512-gems-5p-warm-start.pt`, the damaged encoder. Three passes
   (`wide512-gems-3p-warm-start.pt`) is the clean choice: the only screen without a lasting jump, and no measured
   loss against 4 or 5 passes.
2. **Find the non-finite formula loss.** Done: a compiler bug on one-molecule batches, fixed in the sampler; see
   [the follow-up](#follow-up-the-non-finite-formula-loss-2026-11-13).
3. **Do not read depth from 4e-4 screens on this data until item 2 is fixed.** Screen differences under about .02
   true mass are within the jump noise; the per-molecule standard errors do not include it.
4. **No pretraining rerun is needed.** Optional hardening: seed resumed passes by pass number
   (`config.seed + passes done`) so a resumed pass draws a new order and new corruptions.
5. **Do not pretrain past 3 passes.**

Scratch scripts: `curves.py`, `ck.py`, `screens.py`, `inf*.py`, `weights.py`, `ws.py`, `val.py`, `dummy.py`,
`big.py` in the session scratchpad.

## Follow-up: the non-finite formula loss (2026-11-13)

Item 2 was run as a batch trace and a skip test, both repeats of `encoder-screen-512-gems-5p` (same encoder, seed and
data order). Code copy `outputs/experiments/filler/code`: `MoleculeModule.trace` appended every non-finite or
one-molecule training batch to `<run>/fold-0/metrics/batch-trace.jsonl` (groups, formulas, candidate counts, compiled
losses and an eager float32 recomputation), restoring the random state so the run kept its trajectory;
`SKIP_NON_FINITE=1` returned `None` from `training_step` on a non-finite loss.

**Cause: a compiler bug on one-molecule batches, not data.** `encoder-screen-512-gems-5p-batch-trace` logged 55
non-finite batches, every one a single molecule (27 molecules of 73-223 carbons, each heavy enough to fill a batch
alone under `MAX_BATCH_PAIRS`); no multi-molecule batch was non-finite, and the eager loss on the same batches was
finite (at most 3.1). Isolated on CUDA (torch 2.11.0+cu130): under `torch.compile(dynamic=True)`, an `index_add` into
a length-1 tensor of a computed input (for example `x.exp()`) is wrong; a plain input, or any length of 2 or more, is
right. In `chosen_nll` this gives an infinite loss and a zero formula gradient (eager gradient norm .043). The encoder
uses the same per-molecule pattern (`modeling/encoder.py` token counts, `modeling/memory.py`, `modeling/bits.py`),
so a compiled one-molecule batch is not trusted anywhere. The structures-v2 suspect above is cleared.

**Fix (`src`):** `SizeBatchSampler` (`data/dataset.py`) never forms a one-molecule batch: each batch holds at least
`MIN_BATCH = 2` molecules even when `MAX_BATCH_PAIRS` allows one, and a one-molecule remainder takes a molecule from
the batch before it, or merges with it when that batch has two. It covers fine-tunes, screens and decoder pretraining
(encoder pretraining drops its last batch). Synthetic check on 200k molecules plus 60 heavy: no one-molecule batch,
every molecule kept, the largest batch at 2.9× the pair budget. Rejected:
- `torch.fx.experimental._config.backed_size_oblivious = True` in `configure_compiler`: exact on the isolated ops
  (largest difference 3.7e-4 on a sum of 513 terms), but `encoder-screen-512-gems-5p-size-oblivious` crashed at the
  first step with an inductor `AssertionError` on an unbacked symbol in `Scheduler.compute_dependencies`;
- an eager branch for one-molecule batches (a workaround);
- a padded `logsumexp` `chosen_nll` (fixes only the formula loss).

**The 5-pass collapse does not reproduce.** The trace run, with the bug still present, ends at true mass
.494/.500/.502/.502 (epochs 1-4), level with 3 passes (.502) and 4 passes (.497), against .302 at epoch 1 for the
original. The original drifted from about step 3,110 (fingerprint loss .044 against .031), before the one-molecule
batch at 3,171 that every run shows as a fingerprint spike (about .20). So the collapse was a chance event of that run
(nondeterministic GPU kernels), not the depth, and not shown to be the one-molecule batches; the trace run is the clean
5-pass screen, and depths 3-5 tie in screens as in fine-tunes. The skip run was stopped in favour of the fix, so
whether such batches cause the other 4e-4 jumps is not settled (their formula gradient was zero, not wrong; the encoder
part is unverified).

**Fine-tune check:** `ft-512-gems-3p-two-per-batch` (as `ft-512-gems-3p`, sampler fix only), final epoch, 502
molecules paired: novel p̂ .025 → .026 (+.001 ± .004), p̂ .053 → .052 (−.000 ± .003), true mass .511 → .512
(+.001 ± .001); no `inf` logged (the original logged 6), peak GPU memory 12.6 of 24 GB. The fix changes nothing
measurable and is kept. The screen rerun on the fix is `encoder-screen-512-gems-5p-two-per-batch` (new data order).
