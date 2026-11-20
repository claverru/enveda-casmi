# Screen regression hunt (2026-11-14)

Why `encoder-screen-512-gems-3p-control-current-code` (today) ended below `encoder-screen-512-gems-3p` (2026-11-12)
with the same config: formula top-1 .856 against .902, bit recall .698 against .711, and a collapse at epoch 1
(.738 / .616 against .876 / .695).

## Verdict

**No regression in code or data. The control was a failed draw of the known 4e-4 instability.** An exact repeat of
the control (`regression-hunt-current`, today's `src` copied, same command) ends at formula top-1 .895, bit recall
.709, `val/retrieval` .0953, against the reference's .902 / .711 / .0947: inside the run noise of the
[experiment protocol](../../research/encoder/experiment-protocol.md#1-noise-floor-between-screens) (.014 and .002).
Nothing to fix in `src`.

## Runs

Same command for all: `just train configs/baseline.yaml --paths.encoder-weights
outputs/training/pre-512-gems-3p-cool/encoder.pt --validation.molecules 2048 --trainer.encoder-only
--trainer.learning-rate 0.0004`. Formula top-1 / bit recall by epoch:

| Run | Code | Epoch 0 | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---|---|---|---|---|---|
| `encoder-screen-512-gems-3p` (11-12) | reference | .835 / .666 | .876 / .695 | .884 / .705 | .896 / .710 | .902 / .711 |
| `regression-hunt-old-sampler` | today's `src` with the 11-12 `data/dataset.py` (no `MIN_BATCH`) | .864 / .668 | .801 / .690 | stopped | | |
| `encoder-screen-512-gems-3p-control-current-code` | today's `src` | .856 / .667 | .738 / .616 | .827 / .686 | .858 / .695 | .856 / .698 |
| `regression-hunt-current` | today's `src`, copied | .854 / .669 | .847 / .690 | .887 / .701 | .893 / .707 | .895 / .709 |

- The two `regression-hunt` runs were stopped after the epoch-1 validation; `-current` was then resumed from its
  `last.ckpt` to the end (`--resume`, new data order from epoch 2). `-old-sampler` was not finished.
- Epoch-1 formula top-1 differs by .075 between the two runs on the 11-12 code and by .109 between the two on today's
  code. It is not a reading of the code.
- Novel formula top-1, final: reference .873, repeat .855, control .822.

## What was ruled out

- **Code.** The bundle copy `outputs/bundles/gate-512-b3-gated-full/code` (files dated up to 11-12 21:49 local, one
  hour before the reference) differs from today's `src` in training code only by: the sampler fix of 11-13
  (`MIN_BATCH = 2` in `data/dataset.py`), `trainer.fingerprint_weight` (× 1.0), and `data/gems.py` (encoder
  pretraining only). `modeling/`, `training/losses.py`, `training/runs.py`, `RULE_VERSIONS`, `uv.lock` and the
  `just` environment are unchanged. The mass file dates of 11-14 12:28 in `src` are touches, not edits.
- **Data.** Both runs resolve `structures-v2-8b38dd6ea23b` and `spectra-v3-9f0d26c510ae`; their files date from
  11-12 13:52 or earlier, before the reference. The encoder weights date from 11-12 22:47. Today's deletions did not
  touch them.
- **Data order.** Reference and control log the same losses to four decimals at steps 19-79 and stay within .001 on
  400-step medians up to step 4,000. The sampler fix changes 13 batches an epoch (the one-molecule pool remainders
  take a second molecule) and leaves the batch count and the shuffle as they were.

## What happened in the control

- Steps 0-4,200: on the reference's trajectory.
- Steps 4,279-4,299: fingerprint .030 → .042, retrieval .103 → .130, formula up, all three together (the jolt of
  [screen convergence](../../research/encoder/screen-convergence.md#the-jolt)); still at .040 / .126 at step 4,799.
  Validation at 4,801 catches it.
- The reference has the same event at step 4,249 (fingerprint .037, retrieval .116) and is back by step 4,300. The
  repeat has a smaller one over steps 3,600-4,400 and is back before validation.
- The control never returns fully: `train/retrieval` .1018 over the last 600 steps against .0991.

## Open

- **Does the sampler fix raise the jolt rate?** Not shown. Training formula loss after the rate's peak is higher in
  the control (median .0057-.0109 over steps 2,400-4,800 against .0028-.0055) and in `-5p-two-per-batch` against
  `-5p-batch-trace`, but the repeat on today's code sits near the reference (.0035-.0079) and the old-sampler run
  dipped to .801 at epoch 1 after the one-molecule batch at step 4,739. Two runs a side; not decided, and not worth
  more runs unless screens keep failing.
- **Screens at a 4e-4 peak stay a noisy read.** Today's two formula screens (`-formula-only` .739,
  `-full-formula-list` .718 at epoch 1) have the same jolts; their final values carry this noise.

## Files

- Code copies and scripts: `outputs/experiments/regression-hunt/{current,old-sampler}/code`, `run.sh` (launch, stop
  by PID after n validations), `resume.sh`, `compare.py`.
- Logs: `outputs/training/logs/regression-hunt-*.log`. The resumed run's epochs 0-1 are in `metrics-part-1.csv`.
- The first `regression-hunt-old-sampler` launch was killed after 40 s by a bug in `run.sh` (fixed) and its folder
  removed before the relaunch.
