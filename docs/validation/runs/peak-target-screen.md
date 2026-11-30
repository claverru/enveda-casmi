# Peak-target encoder screen (queued 2026-11-15)

**Status, 2026-11-19: the run folder `outputs/training/encoder-screen-512-gems-3p-peak-targets` exists but no deciding read was written (`outputs/experiments/peak-substructure/read/` is empty); the outcome is not recorded.** The peak-target code (`PeakTargets`, `paths.peak_targets`, the bit head's
`loss_head`, `build_peak_targets.py`, `read_peak_target_screen.py`) was removed on 2026-11-24 and is in git history;
it had also stopped working once training added Multiplex side rows, whose ids fall outside the target offsets.

Per-peak substructure supervision on real spectra: design, labels, code and bars are in
[peak substructure supervision](../../research/encoder/peak-substructure-supervision.md).

## Steps

| Step | State |
|---|---|
| Labels (`build_peak_targets.py`) | done: `outputs/experiments/peak-substructure/targets`, 232 s on 4 CPU workers |
| Code and CPU check | done |
| Screen `encoder-screen-512-gems-3p-peak-targets` | queued as `outputs/training/queue-overnight.d/93c1-encoder-screen-peak-targets.sh` |
| Deciding read (`read_peak_target_screen.py`) | runs inside the same job; results to `outputs/experiments/peak-substructure/read/read.json` |

## Job

- **Run.** `just train configs/baseline.yaml --paths.encoder-weights outputs/training/pre-512-gems-3p-cool/encoder.pt
  --paths.peak-targets <targets> --validation.molecules 2048 --trainer.encoder-only --trainer.learning-rate 0.0004`,
  about 35 min.
- **Guards.**
  - Speed under 4.83 steps/s (70% of the attention-head screen's 6.9) in 4 progressing 60-s windows in a row.
  - GPU under 80% at the first measured window.
  - No step for 10 min.
  - Available RAM under 6 GB.
  - 80 min overall.
- **After the run.** `compare_screens.py` at epochs 3 and 4 against `encoder-screen-512-gems-3p-attention-head` (the
  same code without the term) and `encoder-screen-512-gems-3p`. Then the read: top-64 dumps of the three screens on
  the GPU (memory refreshed as in validation), and bands on the CPU. Everything is logged to
  `outputs/training/queue-overnight-joint.log`.
- **Bars, final epoch, against the attention-head screen.**
  - Go: novel radius-1 recall in the neighbour-share 0-.3 band ≥ +.03 and novel radius-1 recall overall ≥ +.01.
  - Stop: band gain under +.015.
  - Protocol §3 stop rule and guards apply as well.
- **On a go.** Carry the term into `train_joint_pipeline.py`; a screen checkpoint has a `loss_head` that a
  config without `paths.peak_targets` refuses. Then port it to MIST (experiment 2 of the design).
