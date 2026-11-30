# Submission A/B: submission 12 plus ICEBERG (2026-11-15)

Submission 12 (public .386) with one change: the released ICEBERG `msg_all` model adds a second forward-model term
to the open-regime order (rule 6). Port, check and rule:
[forward models](../../research/encoder/forward-models/iceberg.md#iceberg-port-and-rule-6-2026-11-15). Approved by the user;
the Kaggle Inference session submits.

| Step | State |
|---|---|
| Plain-torch ICEBERG port (`src/enveda_casmi/iceberg/`), checked against ms-pred with DGL | done |
| Rule 6 in `forward_rerank.py` (src and the v9 overlay) | done |
| Dataset folder `outputs/kaggle/glacier-rerank-v9/dataset` | built, not uploaded |
| CPU check of the open path (gate forced to 1.01) on two visible-test molecules | passed: ICEBERG moved 17 and 15 of 25 positions, rank 1 kept; [details](../../research/encoder/forward-models/iceberg.md#end-to-end-check) |
| Staging `outputs/kaggle/submission-gate-512-joint-novo-iceberg` (notebook, `upload.sh`) | written, not run |
| Upload, commit run, submission | Kaggle Inference session (started 2026-11-15) |

## What changes against submission 12

- **GLACIER dataset:** `claverru/casmi-glacier-v9` (new) from `outputs/kaggle/glacier-rerank-v9/dataset` (1.0 GB)
  in place of `claverru/casmi-glacier-v6`. Every v6 file is hard-linked unchanged except `rerank.json` (three
  `iceberg_*` keys added), `manifest.json` (rule 6) and `code/enveda_casmi/inference/forward_rerank.py` (v6's plus
  the ICEBERG channel); new are `iceberg.pt` (28 MB) and `code/enveda_casmi/iceberg/`.
- **Joint dataset (speed only):** `outputs/kaggle/joint-novo-v2/dataset` (precomputed bank memory of
  `scripts/pipeline/export_joint.py`, numerically equivalent to the memory submission 12 rebuilt in the kernel) as
  `claverru/casmi-joint-novo-v2` in place of `claverru/casmi-joint-novo` v1, and `--samples 64` in the joint cell
  (its `joint_novo.py` defaults to 256; one part, so `--part`/`--parts` stay at their defaults). This saves the
  124-min memory rebuild. If the Inference speed session has already uploaded that folder under another slug, mount
  that one instead and skip its `create` in `upload.sh`. To keep the A/B strictly byte-for-byte on the joint step,
  mount `claverru/casmi-joint-novo` v1 and drop `--samples 64` instead (kernel about 2.5 h). Do not mount any
  `glacier-v7`/`v8` `joint-code/`: it brings back the old rebuild.
- Everything else as submission 12: `claverru/casmi-gate-512-gated`, `claverru/casmi-structure-pool` v2,
  `claverru/casmi-retrieval`, GPU on (the same accelerator as `claverru/casmi-inference-gate-512-joint-novo` v1),
  internet off, the same three notebook cells.

## Steps for the Kaggle Inference session

1. Check the joint folder's slug with the Inference speed session (see above); edit `upload.sh` and
   `notebook/kernel-metadata.json` if it differs from `claverru/casmi-joint-novo-v2`.
2. `outputs/kaggle/submission-gate-512-joint-novo-iceberg/upload.sh` stages both folders with hard links, creates
   the datasets, waits until their files are listed, pushes the kernel
   `claverru/casmi-inference-gate-512-joint-novo-iceberg` and polls it to completion (log `upload.log`, output in
   `result/`).
3. Before submitting, check the commit run:
   - it completed; the log shows the joint step and `predict` timings and no traceback. The predict step loads
     ICEBERG and runs its warm-up (two paracetamol spectra on the GPU; it raises if a spectrum comes back empty), so
     a completed commit run means the CUDA path of the port ran;
   - `submission.csv` has 400 rows of 25 guesses, no nulls; visible MRR 1.000;
   - against submission 12's `outputs/kaggle/submission-gate-512-joint-novo/result/submission.csv`: top-1
     identical on all 400 molecules. With joint v1 the whole file should be identical (every visible molecule is
     in the matched regime, so neither GLACIER nor ICEBERG reorders anything: the log shows `glacier: 0it` and no
     `iceberg` bar); with joint v2, lists may differ below the top at rounding-level memory differences.
4. Submit the commit run's output, then record the score in
   [timsTOF eval set](../../research/evaluation/timstof-eval-set/INDEX.md) (submission 14) and here.

## Runtime [est.]

- **Commit run (visible test):** submission 12's 149.5 min with joint v1, or about 35 min with joint v2 (joint step
  25 min without the rebuild, predict 15 min; GLACIER and ICEBERG skipped), plus a few seconds of ICEBERG loading
  and warm-up.
- **Scoring run (hidden test):** ICEBERG scores the top 25 of each open-regime molecule with an [M+H]+ spectrum at
  20 and 40 eV and the row instrument class (QTOF for timsTOF): 50 spectra a molecule. Measured on CPU, 4 threads:
  0.18-0.20 s a spectrum. T4 at 30-45 ms a spectrum (the GLACIER port's CPU-to-T4 ratio of 4.4-5.0, and the
  authors' 10.8 ms on an A5000, about three times a T4): 1.5-2.3 s a molecule, at most 10-15 min if all 400 hidden
  molecules are open; on CPU alone it would be 70-100 min. Well inside the 9 h with either joint dataset.

## Result (2026-11-15)

Commit run v1 (22:59-23:35): completed, no traceback, `glacier: 0it` and `iceberg: 0it` (every visible molecule
matched), 400 rows of 25 guesses, no nulls, 64 samples, visible MRR 1.000, top-1 identical to submission 12 on all
400 (253 lists identical end to end). Joint step 1,196 s (memory 590 s with the precomputed memory, about the same as
the fixed rebuild's 546-612 s; encode 12 s; 64 samples 520 s), predict 936 s. Submitted 22:36 (Kaggle time), scored
in about 2 h 21 min: **public LB .382**, against .386 for submission 12. ICEBERG does not help on the public LB.
