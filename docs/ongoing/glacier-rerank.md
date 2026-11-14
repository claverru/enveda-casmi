# GLACIER rerank of the submission shortlist

Started 2026-11-13 night. Adds the GLACIER forward model ([evidence](../research/encoder/forward-models.md)) to the
submission: each molecule with an [M+H]+ spectrum gets its top candidates reranked by the scorer score plus a weight
times the entropy similarity of GLACIER's predicted spectra to the measured ones. CPU only on this machine; the
Kaggle notebook is the CUDA check.

## Steps

1. **Port** to the project venv (torch 2.11, no DGL): `src/enveda_casmi/glacier/` (plain-torch model, featurization
   with a numpy/torch random-walk encoding, LinSAT special case, MIT notices in `LICENSE`). Checked against the
   original on the 300-molecule sample with `scripts/adhoc/compare_glacier_port.py`.
2. **Fusion** on validation molecules outside MassSpecGym's training fold: `scripts/adhoc/probe_forward_rerank.py`
   (5-fold gated-scorer scores on `probe-analogue-tables-512-b3`, shortlist depth 25/50/100, one weight per scorer
   regime, 5-fold by structure). Output `outputs/experiments/forward-models/rerank-512-b3/`.
3. **Package**: `scripts/tools/build_glacier_dataset.py` writes the folder for `predict.py --glacier` (weights,
   `rerank.json`, code overlay); the notebook template copies the overlay over the bundle code when a `glacier`
   manifest is mounted.
4. **Submit** through the Kaggle Inference session with the unchanged `claverru/casmi-gate-512-gated` bundle.

## Results

- Port: bit-identical to ms-pred in the same torch; in the project venv 62.5% identical spectra (top-k tie flips),
  isomer rank .656 against .649 ([port](../research/encoder/forward-models.md#port-to-the-project-environment)).
- Fusion: five statistics, depth 25, board-like .348 → .370 outside MassSpecGym training
  ([rerank](../research/encoder/forward-models.md#rerank-of-the-submission-shortlist)).
- Dataset folder `outputs/kaggle/glacier-rerank/dataset` built; upload as `claverru/casmi-glacier` and submission
  requested from the Kaggle Inference session 2026-11-14. Kernel `casmi-inference-gate-512-glacier` v1 failed at the rerank after 25 min (`predict.py` called a missing `ForwardReranker.regime`); fixed 2026-11-14 03:00 and checked on CPU through the dataset overlay, v2 requested. **Submission 8: public .323 against submission 7's .329 (−.006)**; 32.1 min (GLACIER 6 min, 18,284 spectra); visible test .969 against 1.000, top-1 changed on 22 of 400 molecules, 30 lists identical. The rerank displaces spectral-library leaders on class 1 more than validation showed (−1.5 there).
- If version 2 also drops on the board, the next fix is to leave the matched regime (best spectral cosine ≥ .90) unreranked.

## Version 2

- Fine-tuned GLACIER (all adducts), conditioned per spectrum, [M+H]+, [M-H]-, [M+CH2O2-H]-, [M+Cl]-: board-like
  .388 against version 1's .370 on the same molecules
  ([version 2](../research/encoder/forward-models.md#version-2-fine-tuned-glacier-four-adducts)).
- The version 1 and 2 folders keep their own code overlays.
- Folder `outputs/kaggle/glacier-rerank-v2/dataset` built and checked end to end on CPU; upload as
  `claverru/casmi-glacier-v2` and submission 9 requested from the Kaggle Inference session after submission 8's score.
- **Submission 9: public .364, best so far** (+.035 over submission 7's .329, +.041 over submission 8); 32.0 min (GLACIER 7 min, 12,317 items); visible test .992 (submission 7 1.000), top-1 changed on 9 of 400. CSVs: `outputs/kaggle/submission-gate-512-glacier-v2/result/submission.csv` (sub 7: `submission-gate-512-gated`, sub 8: `submission-gate-512-glacier`).

## Version 3

- Submission 8 (version 1) scored .323 public against submission 7's .329; the visible test fell from 1.000 to
  .969 (top-1 changed on 22 of 400): the rerank displaces correct spectral-library leaders. Validation cannot show
  it (its high-cosine leaders are right on 14% of rows;
  [guards](../research/encoder/forward-models.md#version-2-fine-tuned-glacier-four-adducts)).
- Version 3 = version 2 with molecules whose best spectral cosine reaches the gate (.90) kept in scorer order,
  now fixed behaviour in `src` (`ForwardReranker.reranks`; `rerank.json` holds one weight set). Validation
  board-like .380 (version 2 .388, no rerank .348).
- Folder `outputs/kaggle/glacier-rerank-v3/dataset` built; dataset `claverru/casmi-glacier-v3`; submission 10
  requested from the Kaggle Inference session after submission 9's public score.
- End-to-end CPU checks of `scripts.pipeline.predict --glacier` with the bundle code plus the v3 overlay: 5 and
  10 visible-test molecules completed, all strong spectral matches, so nothing reranked (the visible test is almost
  all matched regime); the gate forced open on a scratch copy reranked 4 molecules and completed. A 20-molecule run
  was killed by the kernel OOM killer while other jobs held RAM.
- **Submission 10: public .368, best so far** (+.004 over submission 9's .364, +.039 over submission 7); 24.7 min. All 400 visible-test molecules pass the .90 gate, so GLACIER ran on none of them (visible 1.000, top-1 equal to submission 7 on 400 of 400); the board is the only test of the rerank itself. CSV `outputs/kaggle/submission-gate-512-glacier-v3/result/submission.csv`.
