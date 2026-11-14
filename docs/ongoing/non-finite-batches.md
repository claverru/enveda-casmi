# Non-finite formula loss: batch trace and skip test

Started 2026-11-13, from item 2 of the [depth audit](../research/encoder/depth-audit.md#what-to-fix-or-rerun):
`train/formula` is `inf` on about 60 batches in every screen and fine-tune since the data fixes, and the 4e-4
encoder-only screens jump at different steps. Queue `outputs/experiments/filler/queue-filler.sh` (log
`outputs/training/logs/queue-filler.log`), which waits for the gated queue; about 08:45-09:45.

## Code

Copy of `src/enveda_casmi` at `outputs/experiments/filler/code` (on `PYTHONPATH`), changed only in
`training/lightning.py`:

- `MoleculeModule.trace`: for every training batch whose loss is not finite or that holds one molecule, appends a
  row to `<run>/fold-0/metrics/batch-trace.jsonl`: step, epoch, groups, true formulas, candidate counts, the compiled
  losses, and an eager float32 recomputation per molecule (formula loss, the true and best candidate scores, the
  ranges of the predicted mean and log-variance). The random state is restored afterwards, so the run keeps its
  trajectory.
- With `SKIP_NON_FINITE=1`, `training_step` returns `None` on a non-finite loss, so the batch gives no gradient.

## Runs

Both repeat `encoder-screen-512-gems-5p` (5-pass GeMS encoder, 4e-4, 2,048 validation molecules), the screen that
was damaged at step 3,119.

| Run | Change | Answers |
|---|---|---|
| `encoder-screen-512-gems-5p-batch-trace` | trace only | Which molecules give the `inf`; compile artefact (eager finite) or data (eager `inf`); single-molecule batches or not; whether the jumps at steps 2,400, 3,119, 3,200 and 5,200 follow a traced batch |
| `encoder-screen-512-gems-5p-skip-non-finite` | trace and skip | Whether those batches cause the jumps |

## Decision rule

- Skip run without a lasting jump and level with the 3- and 4-pass screens (final true mass within .02, fingerprint
  loss about .022 at step 11,800): the batches are the cause. Fix the source in `src` (by what the trace shows:
  the candidate table, the compiled `chosen_nll`, or the sampler) and screens at 4e-4 are usable again.
- Skip run still jumps: the instability is the 4e-4 rate on this data; move the screen protocol to 2e-4. The trace
  still names the molecules to fix.
- The trace alone closes or confirms the backlog item on the compiled formula loss on single-molecule batches.

## Results (2026-11-13)

**The trace (`encoder-screen-512-gems-5p-batch-trace`, complete):** 55 non-finite batches. Every one holds a
single molecule, 27 distinct molecules from 73 to 223 carbons, each heavy enough to fill a batch alone under
`MAX_BATCH_PAIRS`. No multi-molecule batch is non-finite. The eager loss on the same batches is finite (at most
3.1), so it is a compiler bug, not data.

**Isolated (CUDA, torch 2.11.0+cu130):** under `torch.compile(dynamic=True)`, an `index_add` into a length-1
tensor (one molecule, size 1 specialised) of a computed input (for example `x.exp()`) is wrong. A plain input is
right, and so is any length of 2 or more. In `chosen_nll` the result is an infinite loss and a zero formula gradient
(eager gradient norm .043). The encoder uses the same pattern per molecule (`modeling/encoder.py` token counts,
`modeling/memory.py`, `modeling/bits.py`), so a one-molecule batch is not trusted anywhere in the compiled graph. A
padded `logsumexp` form of `chosen_nll` compiles correctly, but it would fix only the formula loss.

**Tried fix, isolated ops only:** `configure_compiler` (`training/runs.py`) sets
`torch.fx.experimental._config.backed_size_oblivious = True`, so size 1 is no longer specialised and one-molecule
batches run the general graph. Isolated test (CUDA): default settings give `inf` and sums off by up to 127 on every
one-molecule case; with the setting, every case matches eager to rounding (largest difference 3.7e-4 on a sum of 513
terms), gradients included. Every compiled phase calls `configure_compiler` (fine-tunes and screens, encoder
pretraining, decoder pretraining, the denoiser at inference). Only fine-tunes, screens and decoder pretraining can
form one-molecule batches; encoder pretraining drops its last batch. Rejected: an eager branch for one-molecule batches
(a workaround) and a padded `logsumexp` `chosen_nll` (fixes only the formula loss).

**Setting fails on the full model:** `encoder-screen-512-gems-5p-size-oblivious` (09:25) crashed at the first
step: inductor `AssertionError: u6 not in {... u0: 'op21'}` in `Scheduler.compute_dependencies` (unbacked symbol).
The setting is reverted; `src` is unchanged. 
**Fix (`src`, 2026-11-13):** `SizeBatchSampler` (`data/dataset.py`) never forms a one-molecule batch: each batch
holds at least `MIN_BATCH = 2` molecules even when `MAX_BATCH_PAIRS` allows one, and a one-molecule remainder takes a
molecule from the batch before it, or merges with it when that batch has two. The compiler never sees size 1. Applies
to fine-tunes, screens and decoder pretraining (the same sampler). Synthetic check (200k molecules plus 60 heavy):
no one-molecule batch, every molecule kept, the largest batch at 2.9× the pair budget. Rejected: the eager branch (a
workaround). Rerun `encoder-screen-512-gems-5p-two-per-batch` (09:28; new data order, so it does not line up step by
step with the damaged run): no `inf`, peak GPU memory, and whether the 5-pass screen still jumps.

**Skip run:** stopped by the user at about 09:10, in favour of the fix. Whether these batches cause the 4e-4 screen
jumps is still open: the formula gradient on them was zero, not wrong, but the encoder part is unverified.

**The 5-pass collapse does not reproduce (2026-11-13):** `encoder-screen-512-gems-5p-batch-trace` repeats
`encoder-screen-512-gems-5p` exactly (same encoder, seed and data order, the one-molecule bug still present; the trace
restores the random state) and ends at true mass .494/.500/.502/.502 (epochs 1-4), level with 3 passes (.502) and
4 passes (.497), against .302 at epoch 1 for the original. The original drifts from step about 3,110 (fingerprint
loss .044 against .031), before the one-molecule batch at 3,171 that every run shows as a fingerprint spike (about
.20; skipped in the skip run, .127 as a heavy pair in the two-per-batch run). So the collapse was a chance event of
that run (nondeterministic GPU kernels), not the depth and not shown to be the one-molecule batches. The trace run is
the clean 5-pass screen: depths 3-5 tie in screens as in fine-tunes.

**Fine-tune check:** `ft-512-gems-3p-two-per-batch` (queue `outputs/experiments/sampler-fix/queue-finetune.sh`, log
`outputs/training/logs/queue-sampler-fix.log`), the same as `ft-512-gems-3p` except the sampler fix. It checks that
fine-tuning with the fix logs no `inf` and fits in memory, and pairs by molecule with `ft-512-gems-3p` to show what
the fix changes.
Result, final epoch, 502 molecules paired: novel p̂ .025 → .026 (+.001 ± .004), p̂ .053 → .052 (−.000 ± .003), true
mass .511 → .512 (+.001 ± .001); no `inf` logged (the original logged 6), peak GPU memory 12.6 GB of 24. The fix
changes nothing measurable in fine-tuning and is safe to keep.
