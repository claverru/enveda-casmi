# Kaggle inference speed


Goal: cut the wall time of the submission notebook (joint de novo step, then `predict.py`) on the Kaggle T4 × 2
machine. Baseline: submission 12 (`claverru/casmi-inference-gate-512-joint-novo` v1). This page holds the
measurements; every kernel speed-up and rejection, with its status, is listed in the
[optimisation reference](../optimization-reference.md#2-catalogue) (Kaggle kernel table).

## Verified speed-ups, end to end

`claverru/casmi-speedup-e2e-t4` v2 (2026-11-16, T4 × 2, `outputs/kaggle/speedup-e2e`): submission 14's kernel
(`casmi-glacier-v9`, `casmi-joint-novo-v2`, 64 samples, one GPU) with the three files of `speedup-e2e/overlay/`:
`enveda_casmi/inference/analogues.py` and `retrieval.py` over the predict code, and `casmi-joint-novo-v2`'s own
`enveda_casmi/modular/joint.py` with the plain checkpoint read over the joint code.

| Step, s | Submission 14 commit run | With the overlay ↓ |
|---|---:|---:|
| Joint load ("memory") | 590 | 22 |
| Joint encode | 12 | 10 |
| Joint 64 samples | 520 | 569 |
| Joint step | 1,196 | 644 |
| Predict | 936 | 510 |
| Kernel | 2,168 | 1,183 |

Top-1 is identical on all 400 molecules. The joint step's sampling is not reproducible run to run (240 of 400 de
novo lists identical); where the de novo lists match, 236 of 240 submission lists are identical, and the other 4
differ below the top from the analogue tie order. Sampling is untouched; its 520 against 569 s is run-to-run
variation.

Do not overlay the current `src/enveda_casmi/modular/joint.py` onto `casmi-joint-novo-v2`: `src` has moved on
(`mixed_memory`) and crashes with v2's encoder code.

## Predict alongside the joint step

Withdrawn: at hidden size this layout runs GPU 0 out of memory ([v1's failure](hidden-run.md#submission-15-v1s-failure)).

`claverru/casmi-speedup-overlap-t4` v1 (2026-11-16, T4 × 2, `outputs/kaggle/speedup-e2e/result-overlap`,
notebook `speedup-e2e/notebook-overlap`, built by `make_overlap_notebook.py`): the end-to-end overlay plus the
reordered `pipeline.py`. The joint step runs as two processes, one per GPU (`--part`, `--parts 2`, 64 samples); predict
starts at the same time on GPU 0 and waits for `joint-novo.parquet`, which the notebook writes by rename after
concatenating the parts.

| Step, s | End to end, one after the other | Overlapped ↓ |
|---|---:|---:|
| Joint load ("memory") | 22 | 91 (three processes reading the mount at once) |
| Joint samples | 569 (400 molecules, one GPU) | 357 and 365 (200 molecules on each GPU) |
| Joint step | 644 | 496 |
| Predict after the de novo file | 510 | 190 |
| Joint step and predict | 1,154 | 686 |

The same notebook then ran predict alone on the end-to-end run's de novo parquet: all 400 submission lists are
identical to the end-to-end submission, so the reordering does not change results.
