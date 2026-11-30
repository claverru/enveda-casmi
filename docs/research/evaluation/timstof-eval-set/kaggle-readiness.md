# timsTOF evaluation set: Kaggle readiness of the retrieval bundles (2026-11-11 → 12)

Runtime and packaging of the retrieval bundles measured on the [timsTOF set](set-and-results.md), and the submissions they became.

## Kaggle readiness

Both retrieval bundles fit the 9-hour limit on one T4 by a wide margin: **`gate-scorer4` takes 25.5 min** (1,529 s)
and `gate-scorer2` 12.9 min on the 400 visible-test molecules (1,213 spectra). Both submissions validate.

**Private datasets**, all version 1, uploaded 2026-11-11 (staging `outputs/kaggle/retrieval-t4/`):

| Dataset | Size | Contents |
|---|---|---|
| `claverru/casmi-structure-pool` | 7.9 GB | From `pretraining-v1.1-da70167cce11`: `fingerprint_gaps.npy`, `fingerprint_gap_counts.npy`, `graph_codes.npy`, `graph_extras.npy`, `graph_atom_counts.npy`, `graph_extra_counts.npy`, `hydrogens.npy`, `coconut.npy`, `cids.npy`, `substances.npy`, `articles.npy` |
| `claverru/casmi-train-spectra` | 2.0 GB | From `spectra-v2-9f0d26c510ae`: `spectra.parquet`, `mzs.npy`, `intensities.npy` (derived from the competition `train.parquet`; keep private) |
| `claverru/casmi-gate-scorer2` | 1.6 GB | Bundle `gate-scorer2` without `inference.ipynb` |
| `claverru/casmi-gate-scorer4` | 1.6 GB | Bundle `gate-scorer4` without `inference.ipynb` |

- **Exactly these files are opened** by `predict` and its loaders: `PoolIndex`, `CompactGraphs`, `pool_formulas`,
  `StructureSources` and `AnalogueIndex`. Neither data directory needs its `manifest.json` or `peak_hashes.npy`.
  Leaving out both manifests is required: `scripts/pipeline/inference.ipynb` expects exactly one `manifest.json`
  under `/kaggle/input`, the bundle's. With these datasets the notebook works unchanged.
- **Mount paths** are now `/kaggle/input/datasets/<owner>/<slug>/` and
  `/kaggle/input/competitions/<competition>/`, which the notebook's three-level globs cover.

**Timing run**: private kernel `claverru/casmi-retrieval-t4-timing`, version 2. It used accelerator `NvidiaTeslaT4`
(2× T4, one used, 4 CPUs, 31 GB RAM), internet off and the competition data attached. It made no submission.
- It runs `predict` from each bundle's frozen code through a wrapper,
  `outputs/kaggle/retrieval-t4/notebook/time_predict.py`, that puts CUDA-synchronised timers around the stage
  functions.
- `gate-scorer4` ran first, cold. `gate-scorer2` ran second, with the pool's page cache warm. Each run had its own
  empty inductor cache.
- Version 1 died on a wrapper flag typo (`--data_root` for `--data-root`) after 75 s, before any compute.
- Outputs are in `outputs/kaggle/retrieval-t4/result/`.

| Stage (s) | `gate-scorer4` (cold) | `gate-scorer2` (warm pool) |
|---|---:|---:|
| Interpreter start, imports, exit | 36 | 17 |
| Spectrum features, model build, `model.pt` read | 8 | 8 |
| Spectrum encoding | 2 | 1 |
| Generation: formulas and denoiser, including about 75 s of compile | 558 | 564 |
| Spectral lists | 0.4 | 0.4 |
| Pool masses | 8.7 | 3.9 |
| Pool graphs open | 3.3 | 2.3 |
| Pool search (fingerprint list, depth 100) | 79 | 59 |
| Pool structures (SMILES, bits, formulas and priors of the listed pool ids) | **229** | 47 |
| Generated structures (8.8k calls) | 2.8 | 2.7 |
| Fragmentation (4 spawned workers) | 109 | 61 |
| Analogue index build | 23 | — |
| Analogue search (4 forked workers) | **456** | — |
| Candidate features and scoring | 6.2 | 1.0 |
| **Process wall** | **1,529** | **772** |

| Memory | `gate-scorer4` | `gate-scorer2` |
|---|---:|---:|
| GPU allocated / reserved, `torch` peak (GiB) | 5.45 / 6.89 | 5.45 / 6.89 |
| GPU used, `nvidia-smi` peak over both runs (MiB) | 7,199 | 7,199 |
| Process RSS peak, anonymous / file-backed (GiB) | 12.0, 9.1 / 2.7 | 7.7, 6.8 / 2.1 |
| System RAM used, peak (GiB of 31) | 13.7 | 12.7 |

- **The new CPU stages take as long as generation.** The analogue search (456 s) and the cold pool-structure reads
  (229 s) are the largest. Pool structures run the same code in both bundles. The 4.9× gap comes from cold random
  reads of the pool on the dataset mount, so count the cold 229 s for a submission.
- **GPU 0 averaged 43% busy and GPU 1 stayed idle.** The CPU stages leave the GPU waiting, and there are only 4 CPUs.
- **Hidden test:** about 400 molecules and about 1,500 spectra. If the analogue search scales with spectra it grows
  1.24×, to about 565 s, so a realistic run is about 27 min. The pessimistic generation bound from the
  [T4 profile](../../review/2026-11-10-optimisation/kaggle-t4-profile.md#hidden-test-extrapolation) still keeps it under
  2.5 h.
- **Submissions:** 400 rows, ids matching `sample_submission.csv`, 25 guesses each, no nulls, and
  `validate_submission` passed inside `predict`. The top-1 SMILES strings of the two bundles agree for only 6.8% of
  molecules. This was not compared by InChIKey14.
- **Submission bundle `gate-scorer7-full`:** `gate-scorer7` with the refreshed-bank `model.pt` of `gate-scorer4-full`
  (same `opt-gate` base; `scripts/tools/refresh_bundle_memory.py`, every training spectrum except the validation
  fold's `enveda-np-examples`, which suits evaluation; a bank with those too needs a code change and a GPU refresh).

### Submissions

| # | Submitted (UTC) | Bundle | Notebook | Visible-test run | Submit to score ↓ | Public LB ↑ |
|---|---|---|---|---|---|---|
| 1 | 2026-11-11 22:39:14 | `gate-scorer7-full` (dataset `claverru/casmi-gate-scorer7` v1, with `claverru/casmi-structure-pool` v1) | `claverru/casmi-inference-gate-scorer7` v1 (`scripts/pipeline/inference.ipynb`, T4, internet off) | 17.2 min | ≈51 min (scored by 23:30:39, polled every 90 s) | **.293** |
| 2 | 2026-11-12 12:50:31 | `gate-a2-full` (datasets `claverru/casmi-gate-a2` v1, `claverru/casmi-structure-pool` v2, `claverru/casmi-retrieval` v1) | `claverru/casmi-inference-gate-a2` v2 (`scripts/pipeline/inference.ipynb`, T4, internet off; v1 failed on a pool still processing) | 21.0 min | ≈47 min | **.295** |
| 3 | 2026-11-12 16:33:43 | `gate-512-full`, model `ft-512-a2` (datasets `claverru/casmi-gate-512` v1, `claverru/casmi-structure-pool` v2, `claverru/casmi-retrieval` v1) | `claverru/casmi-inference-gate-512` v1 (`scripts/pipeline/inference.ipynb`, T4, internet off) | 21.7 min | ≈46 min (scored by 17:19:14, polled every 90 s) | **.300** |
| 4 | 2026-11-12 17:02:45 | `gate-512-fixed-full`: `gate-512-full` with the board-weighted scorer with 7 gap-to-best features and current code (datasets `claverru/casmi-gate-512-fixed` v1, `claverru/casmi-structure-pool` v2, `claverru/casmi-retrieval` v1) | `claverru/casmi-inference-gate-512-fixed` v1 (`scripts/pipeline/inference.ipynb`, T4, internet off) | 21.2 min | ≈46 min (scored by 17:48:17, polled every 90 s) | **.320** |
| 5 | 2026-11-12 20:05:22 | diagnostic `gate-512-diag-spectral-only`: submission 4's bundle (`claverru/casmi-gate-512-fixed` v1) with `predict.py` from `claverru/casmi-gate-512-diag-code` v1, ranking the spectral list alone | `claverru/casmi-inference-gate-512-diag-spectral-only` v1 (bundle code copied and overlaid, T4, internet off) | 18.8 min | ≈59 min (scored by 21:04:44, polled every 90 s) | **.156** |
| 6 | 2026-11-12 20:05:25 | diagnostic `gate-512-diag-coconut-first`: the same with COCONUT and labelled candidates ranked above other PubChem, each tier by the scorer | `claverru/casmi-inference-gate-512-diag-coconut-first` v1 (same overlay) | 18.7 min | ≈59 min (scored together with 5) | **.306** |
| 7 | 2026-11-13 08:05:16 | `gate-512-b3-gated-full`, model `ft-512-b3`, two-regime scorer (gate .9 on `spectral_top`: linear when matched, linear plus GELU MLP 64 when open) with analogue references, levers code copy (datasets `claverru/casmi-gate-512-gated` v1, `claverru/casmi-structure-pool` v2, `claverru/casmi-retrieval` v1) | `claverru/casmi-inference-gate-512-gated` v1 (`scripts/pipeline/inference.ipynb`, T4, internet off) | 25.7 min | ≈52 min (scored by 08:56:56, polled every 90 s) | **.329** |
| 8 | 2026-11-14 02:26:19 | submission 7's bundle (`claverru/casmi-gate-512-gated` v1) plus the GLACIER rerank: MassSpecGym GLACIER weights, top 25 reordered with five match statistics per scorer regime, [M+H]+ at 20 and 40 eV (`claverru/casmi-glacier` v2) | `claverru/casmi-inference-gate-512-glacier` v2 (`scripts/pipeline/inference.ipynb` with the glacier overlay, T4, internet off; v1 failed on a missing `ForwardReranker.regime`) | 32.1 min (GLACIER 5.9 min, 18,284 spectra) | ≈59 min (scored by 03:25:38, polled every 90 s) | **.323** |
| 9 | 2026-11-14 04:00:22 | submission 7's bundle plus the fine-tuned GLACIER rerank: weights fine-tuned on our spectra for all adducts, [M+H]+, [M-H]-, [M+CH2O2-H]- and [M+Cl]-, refitted fused weights (`claverru/casmi-glacier-v2` v1) | `claverru/casmi-inference-gate-512-glacier-v2` v1 (`scripts/pipeline/inference.ipynb` with the glacier overlay, T4, internet off) | 32.0 min (GLACIER 7.0 min, 12,317 items) | ≈58 min (scored by 04:58:09, polled every 90 s) | **.364** |
| 10 | 2026-11-14 05:26:19 | submission 9 with molecules whose best spectral cosine is at least .90 kept in scorer order (`claverru/casmi-glacier-v3` v1, rule version 3) | `claverru/casmi-inference-gate-512-glacier-v3` v1 (`scripts/pipeline/inference.ipynb` with the glacier overlay, T4, internet off) | 24.7 min (GLACIER skipped: all 400 visible molecules are strong matches) | ≈58 min (scored by 06:24:03, polled every 90 s) | **.368** |
| 11 | 2026-11-14 18:06:39 | GLACIER v5: version 3 rule plus the same-formula pool union, fine-tuned MIST cosines and ChEBI and PubChemLite membership features in the open regime (claverru/casmi-glacier-v5 v1, rule version 5; validation board-like .402 against v4's .391) | claverru/casmi-inference-gate-512-glacier-v5 v1 (T4, `claverru/casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`) | 24.2 min (GLACIER skipped: all 400 visible molecules are strong matches) | under 3 h (polling gap) | .369 |
| 12 | 2026-11-15 01:36:56 | joint model de novo list (64 samples, kNN memory rebuilt on every labelled spectrum) in place of the decoder list, GLACIER v6: version 4 rule and gated scorer refitted on the joint lists (`claverru/casmi-glacier-v6` v1, `claverru/casmi-joint-novo` v1; validation board-like .415) | `claverru/casmi-inference-gate-512-joint-novo` v1 (T4, `claverru/casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`) | 149.5 min (joint 134 min, of which memory rebuild 124 min and 64 samples 8.6 min; predict 15 min, GLACIER skipped) | under 2 h 41 min (polled every 5 min) | **.386** |
| 13 | 2026-11-15 09:56:31 | submission 12 with the joint de novo list at 256 samples in count order (split over T4 × 2, fixed memory rebuild) and GLACIER v8: version 5 union weights refitted on the 256-sample lists (`claverru/casmi-glacier-v8` v1; local board-like .435 against .426 for the 64-sample list) | `claverru/casmi-inference-gate-512-joint-256` v1 (T4 × 2, `claverru/casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-joint-novo` v1) | 46 min (joint 29 min, of which memory rebuild 9-10 min and 256 samples 17-19 min per GPU; predict 16 min, GLACIER skipped) | ≈2 h 46 min (polled every 2 min) | .383 |
| 14 | 2026-11-15 22:36 | submission 12 plus ICEBERG: released `msg_all` weights add an entropy term on the open-regime [M+H]+ top 25 (rule 6, `claverru/casmi-glacier-v9` v1), with the precomputed bank memory (`claverru/casmi-joint-novo-v2` v1, 64 samples) | `claverru/casmi-inference-gate-512-joint-novo-iceberg` v1 (T4, `claverru/casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`) | 36 min (joint 20 min, of which memory load 9.8 min and 64 samples 8.7 min; predict 15.6 min, GLACIER and ICEBERG skipped) | ≈2 h 21 min (polled every 2 min) | .382 |
| 15 | 2026-11-16 05:17:44 | merged-20 joint model (`claverru/casmi-joint-novo-v3` v1: merged MIST fine-tune, precomputed bank memory, 64 samples split over T4 × 2) with GLACIER v10: class-2 COCONUT refit of the union weights and gated scorer (`claverru/casmi-glacier-v10` v1), plain v8 predict after the joint step, no ICEBERG; version 1 of the kernel (overlay predict overlapped with the joint step) failed the hidden rerun | `claverru/casmi-inference-gate-512-joint-v3-coconut` v2 (T4 × 2, `claverru/casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-v3`) | 23 min (joint 8.2 min, of which memory load 1.6 min and 64 samples 5.8 min per GPU; predict 14.8 min, GLACIER skipped) | ≈2 h 15 min (polled every 2 min) | **.389** |
| 16 | 2026-11-16 09:52:54 | submission 15 with the merged-64 joint model (`claverru/casmi-joint-novo-v4` v1: `modular-pipeline/joint-finetune-e2e-merged-64-mist`, MIST predict cap, 64 samples split over T4 × 2) and the faster GLACIER featurization (identical feature tensors); plain v8 predict after the joint step, GLACIER v10 | `claverru/casmi-inference-gate-512-joint-v4-coconut` v1 (T4 × 2, `claverru/casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-v4`) | 31.5 min (joint 16.3 min, of which memory load 9.6 min and 64 samples 5.7 min per GPU, peak 6,995 MiB per GPU; predict 14.7 min, GLACIER skipped) | ≈2 h 17 min (polled every 2 min) | **.409** |
| 17 | 2026-11-16 11:33:37 | submission 16 with GLACIER v12 (`claverru/casmi-glacier-v12` v1: LightGBM open-regime scorer of build 2, union refitted on its scores) and the predict speed-ups: GLACIER `features.py` v2, two-GPU GLACIER `model.py`, RAM-loaded retrieval and GPU analogue search (near-tie analogue order swaps in 2 of 400 visible lists); predict sees both GPUs after the joint step | `claverru/casmi-inference-gate-512-joint-v4-gbdt` v1 (T4 × 2, `claverru/casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v12`, `casmi-joint-novo-v4`) | 20.8 min (joint 8.9 min, peak 6,995 MiB per GPU; predict 11.0 min, GLACIER skipped) | ≈1 h 49 min (polled every 2 min) | .398 |
| 18 | 2026-11-16 23:45:20 | simulated-fragment encoder joint (`claverru/casmi-joint-novo-v5`, 64 samples); retrieval from the joint encoder and its bank with the .5 bits + MIST blend; refitted preranker, v8 scorer and union refitted on the new tables (GLACIER v10) | `claverru/casmi-inference-gate-512-joint-v5-retrieval` v1 (T4 × 2, `claverru/casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-v5`) | 26 min (retrieval bundle 32 s; joint 8.2 min, peak 6,995 MiB per GPU; predict 15.3 min) | ≈2 h 0 min (polled every 10 min) | .373 |
| 19 | 2026-11-17 16:35:10 | submission 16 with retrieval from the joint v4 encoder (.5 bits + .5 MIST, retrieval bundle built in the kernel from `casmi-joint-novo-v4`) and the candidate scorer and union refitted on that encoder's tables (`claverru/casmi-glacier-v14` v1, all rows; [refit](../../../validation/submissions/sub18-diagnosis.md#refit-result-1635)); fixed `plausibility.py` overlaid | `claverru/casmi-inference-gate-512-joint-v4-blend-refit` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`) | 23 min (joint 6.9 min, peak 6,995 MiB per GPU; predict 15.3 min); visible test .998 | about 1 h 56 min (watcher polled every 10 min) | **.431** |
| 20 | 2026-11-17 18:50:31 | diagnostic: submission 16 with retrieval from the joint v4 MIST fingerprint alone (retrieval bundle built in the kernel from `casmi-joint-novo-v4`), v10 ranker | `claverru/casmi-inference-gate-512-joint-v4-retrieval-mist` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-v4`) | 24 min (retrieval bundle 47 s; joint 7.7 min, peak 6,995 MiB per GPU; predict 14.7 min); visible test .994 | ≈2 h 15 min (polled every 10 min) | .428 |
| 21 | 2026-11-17 18:51:05 | diagnostic: submission 16 with retrieval from the joint v4 encoder (.5 bits + .5 MIST, retrieval bundle built in the kernel from `casmi-joint-novo-v4`), v10 ranker unrefitted (submission 19 without the refit) | `claverru/casmi-inference-gate-512-joint-v4-joint-retrieval` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-v4`) | 24 min (retrieval bundle 24 s; joint 7.6 min, peak 6,995 MiB per GPU; predict 15.8 min); visible test 1.000 | ≈2 h 15 min (polled every 10 min) | **.431** |
| 22 | 2026-11-17 19:01:21 | diagnostic: submission 16 with only the joint model switched to `casmi-joint-novo-v5` | `claverru/casmi-inference-gate-512-joint-v5-only` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-v5`) | 24 min (joint 8.1 min, peak 6,995 MiB per GPU; predict 14.7 min); visible test 1.000 | ≤2 h 16 min (polled every 10 min) | .395 |
| 23 | 2026-11-17 23:22:33 | submission 19 with the joint model swapped to v6 (`claverru/casmi-joint-novo-v6`: merged-64 recipe started from the carrier-aware MIST, predictor converted to the old layout in the kernel) and the candidate scorer and union refitted on v6 tables (`claverru/casmi-glacier-v15`); fallback with the v14 ranker not submitted | `claverru/casmi-inference-gate-512-joint-v6-refit` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v15`, `casmi-joint-novo-v6`) | about 26 min; visible test .992 | ≈2 h 20 min (polled every 10 min) | .423 |
| 24 | 2026-11-18 13:50:40 | submission 21's kernel (v10 ranker unrefitted, plausibility overlay) with the joint model swapped to the fusion joint (`claverru/casmi-joint-novo-fusion`, `joint-finetune-e2e-merged-64-fusion-trained`): a learned fusion of encoder bits, MIST and the kNN prior replaces the fixed .5 blend for both de novo and retrieval | `claverru/casmi-inference-gate-512-joint-fusion` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-fusion`) | 24 min; visible test .992 | ≤2 h 40 min | .422 |
| 25 | 2026-11-18 17:59:48 | submission 19 on the fast base (submission 17's speed-ups and stored member names) plus an analogue list: up to 25 structures of the 10 ppm window ranked by the strong-foreign analogue score, shipped v14 ranker unrefitted ([candidate entry routes](../candidate-entry-routes.md)) | `claverru/casmi-inference-analogue-list` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, notebook output `casmi-member-names`) | 21 min (joint 7.8 min, predict 12.0 min, RAM peak 17.5 GiB); visible test .998 | ≈1 h 29 min (polled every 2 min) | .417 |
| 26 | 2026-11-18 20:22:12 | submission 19 on the fast base plus a GLACIER list: up to 25 structures of the 10 ppm window ranked by GLACIER match statistics alone, statistics cached for the rerank and union, shipped v14 ranker unrefitted ([candidate entry routes](../candidate-entry-routes.md)) | `claverru/casmi-inference-glacier-list` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, notebook output `casmi-member-names`) | 118 min (joint 7.1 min, predict 110.8 min, RAM peak 20.0 GiB); visible test .998 | ≈2 h 49 min (polled every 3 min) | .400 |
| 27 | 2026-11-19 03:21:51 | the one-model cross-encoder ranker (`runs/full-e4`, 4 epochs) after the joint v4 de novo step: `predict_ranker.py` rebuilds the training caches' stages on the test set and orders the class-2 lists ([one-model ranker](../../encoder/one-model-ranker-design.md)) | `claverru/casmi-inference-ranker` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, `casmi-ranker-inference`, notebook output `casmi-member-names`) | 22 min (joint 8.1 min, predict_ranker 12.9 min, RAM peak 17.5 GiB); visible test .793 | ≈43 min (polled every 3 min) | .356 |
| 28 | 2026-11-19 10:33:25 | submission 19 on the fast base plus the fine-tuned ICEBERG as rule 6 (z form, w = .3, top 25, [M+H]+ open regime), rank 1 by confidence .5 and agreement with GLACIER entropy ([ICEBERG submissions](../../../validation/submissions/iceberg-submissions.md)) | `claverru/casmi-inference-iceberg-agreement` (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, `casmi-iceberg-finetuned` v2, notebook output `casmi-member-names`) | 16 min (joint 7.3 min, predict 8.3 min, RAM peak 16.6 GiB); visible test .998 | ≤1 h 52 min | .434 |
| 29 | 2026-11-19 10:33:36 | as 28, rank 1 by confidence .5 alone | `claverru/casmi-inference-iceberg-confidence` (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, `casmi-iceberg-finetuned` v2, notebook output `casmi-member-names`) | 16 min (joint 7.6 min, predict 7.7 min, RAM peak 16.6 GiB); visible test .998 | ≤1 h 52 min | **.442** |
| 30 | 2026-11-19 10:45:47 | as 28, rank 1 frozen | `claverru/casmi-inference-iceberg-frozen` (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, `casmi-iceberg-finetuned` v2, notebook output `casmi-member-names`) | 16 min (joint 6.9 min, predict 7.8 min, RAM peak 17.0 GiB); visible test .998 | ≤1 h 40 min | .434 |

- Submission 1 scored .293 on the public LB (31% of the hidden test). The expectation was a simulated weighted MRR@25
  of .44-.48 and .860 on the timsTOF set. The leaderboard top was .537 on 2026-11-09.
- Submission 1: ref 58252033, description "gate-scorer7 retrieval, refreshed bank". Its visible-test
  `submission.csv` passed the checks: 400 rows, ids matching the sample, 25 guesses each, no nulls. Staging is
  in `outputs/kaggle/submission-gate-scorer7/`.
- The Kaggle pipeline is sound. The commit run's `submission.csv`, scored on the 238 visible molecules with a known
  structure (`data/prepared/visible-test/solution.csv`), gives .995, the local value, with the same top-1 SMILES for
  all 238. So the .293 is a gap between our evaluations and the hidden test, not a Kaggle packaging fault. The 25-guess
  lists overlap 56% with the local run, which used the unrefreshed bank.
- Submission 2 (A1-A4: graphless retrieval rows, the new bank rule, pre-ranker and scorer refitted) scored .295, +.002
  over submission 1: a quarter of a molecule on about 125, inside the board's noise. The board-like metric predicted
  +.012 (.323 → .335) and the timsTOF set +.048; neither moved the board measurably. Its visible-test output scored
  .998, as locally.
- Submissions 3 (.300) and 4 (.320) share model, bank and pre-ranker and differ only by the scorer, so the +.020 is
  the board-weighted gap-feature scorer, as predicted (board-like .291 → .319). Their visible-test outputs scored .998
  and 1.000.
- Diagnostics 5 and 6 differ from submission 4 only in `predict.py`; both visible-test outputs scored 1.000. The
  spectral list alone gives .156, about half of .320. Ranking COCONUT and labelled candidates first gives .306, .014
  below the scorer's own order. `gate-512-diag-no-denovo` was not submitted.
- Submission 7 scored .329, +.009 over submission 4. Its evaluation twin `gate-512-b3-gated` had timsTOF .919 (against
  .913) and board-like .372 (against .318), so the board moved by about a sixth of the board-like gain. Its visible-test
  output scored 1.000; every top-1 equals submission 4's, which is the spectral leader on the visible test.
- Submission 8 (GLACIER rerank) scored .323, −.006 against submission 7, while validation predicted +.022 board-like
  (.348 → .370). Its visible-test output fell to .969 (top-1 changed on 22 of 400 molecules), so the rerank costs
  class-1 molecules more than the −.015 seen in validation.
- Submission 9 (fine-tuned GLACIER) scored .364, +.035 over submission 7; validation predicted board-like .348 → .388.
  Its visible test stayed at .992, with the top-1 changed on 9 of 400 molecules (22 for submission 8).
- Submission 10 (strong spectral matches kept) scored .368, +.004 over submission 9, inside the board's noise, while
  validation predicted .388 → .380. Its visible test is 1.000 with every top-1 equal to submission 7's; GLACIER ran
  on none of the 400 visible molecules, so the visible test does not exercise the v3 rerank.
- The [board-like validation metric](../board-like-metric.md) (.301 cross-validated for this scorer) matches the board;
  the full weighted validation (.442) does not.
