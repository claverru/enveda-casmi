# timsTOF evaluation set

A test-like set for measuring the whole inference without Kaggle submissions: timsTOF spectra in the competition's
`test.parquet` format, with a `solution.csv` for `just score`. Built 2026-11-11 by
`scripts/tools/build_timstof_eval.py` into `data/prepared/timstof-eval/` (git-ignored). Sources:
[TIMS-Bench](../external-spectra.md#tims-bench-zenodo-20816379) spike-ins and the validation fold's
`enveda-np-examples` molecules.

## Contents

| Source | Group | Molecules | Spectra | Median mass |
|---|---|---|---|---|
| plasma spike-in (TIMS-Bench) | structure in train with non-timsTOF spectra only | 55 | 312 | 175 |
| plasma spike-in | structure in train with timsTOF spectra too | 13 | 155 | 392 |
| plant spike-in (TIMS-Bench) | non-timsTOF only | 21 | 69 | 288 |
| plant spike-in | timsTOF too | 10 | 45 | 333 |
| `enveda-np-examples`, fold 0 | held out of fold-0 training | 59 | 286 | 362 |

- Test adducts only (inferred for every spike-in from the precursor and the train SMILES mass within 15 ppm), at
  least 5 peaks, at most 16 spectra per molecule (seeded draw), positive-mode m/z and precursors minus the electron
  mass (0.000548 Da), as the hidden test is corrected. Spike-ins have no collision energy or base-peak intensity
  (null, the encoder's missing value).
- Roles: the spike-ins are class 1 at test conditions (timsTOF queries, the structure's public spectra in train,
  the spectra themselves new to us); the fold-0 `enveda-np-examples` molecules are held out of fold-0 checkpoints,
  so for those checkpoints they are class 2 (the structure is in the labelled set) without references.
- Limits: small (158 molecules); the plasma molecules are small metabolites, not natural products; plant spike-ins
  and `enveda-np-examples` are Enveda timsTOF data close to the hidden test, so keep them out of training while they
  serve here.

## Results

MRR@25 by bundle, both from checkpoint `ft-gate-h`:

| Source, group | molecules | `opt-gate` (de novo only) ↑ | `gate-retrieval` (retrieval and list ordering) ↑ |
|---|---|---|---|
| all | 158 | .381 | **.607** |
| plasma, non-timsTOF only | 55 | .627 | .746 |
| plasma, timsTOF too | 13 | .462 | .782 |
| plant, non-timsTOF only | 21 | .575 | .769 |
| plant, timsTOF too | 10 | .306 | .933 |
| `enveda-np-examples`, fold 0 (class 2 for this checkpoint) | 59 | .076 | **.327** |

| Source, group | molecules | `gate-scorer` ↑ | `gate-scorer2` ↑ |
|---|---|---|---|
| all | 158 | .768 | **.795** |
| plasma, non-timsTOF only | 55 | .788 | .800 |
| plasma, timsTOF too | 13 | .865 | .923 |
| plant, non-timsTOF only | 21 | .889 | .887 |
| plant, timsTOF too | 10 | .833 | .950 |
| `enveda-np-examples`, fold 0 | 59 | .673 | **.702** |

`gate-scorer` ran in 135 s, `gate-scorer2` in 111 s. The held-out natural products gain most from the database priors; they are well
documented standards, so part of the gain is the prior's bias, which the public board suggests holds on the test
as well ([public notebooks](../public-notebooks.md)).

- `opt-gate`, run 2026-11-11: `just infer outputs/bundles/opt-gate data/prepared/timstof-eval
  outputs/training/timstof-eval-opt-gate/submission.csv`, 77 s on the 3090, then `just score`. De novo already
  finds class-1 molecules well (.58-.63) because their public spectra are in the kNN memory, whose prior carries
  their fingerprint; held-out molecules score .076, close to novel validation molecules.
- `gate-retrieval`, run 2026-11-11: the same model with the retrieval stage of `predict.py`
  ([how it works](#retrieval-stage-of-the-inference)), `--pool data/prepared/pretraining-v1.1-da70167cce11`, 101 s
  (pool masses from the graph codes included). Class 1 rises to .75-.93 and the held-out natural products, whose
  structures are in the database, from .076 to .327.
- The bundle was assembled from `opt-gate` (its cleaned `config.yaml`, `model.pt`) with fresh code, because
  `ft-gate-h`'s saved config carries removed keys and `export.py` rejects it.

## Retrieval stage of the inference

Since 2026-11-11 `scripts/pipeline/predict.py` builds three lists per molecule, all within the generation mass
tolerance (10 ppm) of the median measured neutral mass (`src/enveda_casmi/inference/retrieval.py`):

1. **Spectral:** the kNN bank's structures by best memory-query cosine over the molecule's spectra, with the queries'
   timsTOF input set to 0 ([why](../encoder/same-molecule-and-conditions.md#class-1-at-test-conditions-enveda-np-examples)).
2. **Fingerprint:** the bundle's labelled structures and the structure pool (`--pool`, the decoder-pretraining
   cache: PubChem and COCONUT) by cosine of the predicted bit probabilities; pool SMILES are decoded from the graph
   codes.
3. **De novo:** the generated candidates, ranked by count.

**Ranking (since the afternoon of 2026-11-11).** Every candidate of the three lists, merged by metric key, gets
the features of `src/enveda_casmi/inference/ranking.py`: list membership and position, the spectral cosine and its
gap to the best, match against the predicted bits (cosine, Bernoulli, mean log p over on-bits, outside mass,
top-bit Tanimoto), formula-head density, mass error, similarity to the spectral list's structures, in-silico
fragmentation (`inference/fragments.py`), database priors (COCONUT, lowest PubChem CID, and from the second version
PubChem substance and PubMed article counts) and the list tops. One conditional logit over a molecule's candidates
and a "none" option (`scripts/tools/fit_candidate_scorer.py`, fitted on the tables of
`scripts/adhoc/probe_candidate_tables.py`, rows weighted to the class prior .22/.325/.455) ranks them; it travels
as `scorer.json` with `structures.parquet` and the labelled priors (`coconut.npy`, `cids.npy`, `substances.npy`,
`articles.npy`); the pool directory holds the pool's priors. It replaced a class classifier with reciprocal-rank
fusion of the three lists (`ordering.json`, cross-validated .321), which the probes showed dilutes the right list.

| Ranking, fitted on validation | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted, cross-validated ↑ |
|---|---|---|---|---|
| class classifier + fusion | .735 | .330 | .119 | .323 |
| candidate scorer, first version (`gate-scorer`) | .636 | .501 | .194 | .391 |
| + PubChem substance and PubMed counts, spectral-leader features (`gate-scorer2`) | .633 | .545 | .200 | .408 |
| same tables, one-hidden-layer MLP instead of linear (`probe-scorer-mlp-docs`) | .826 | .625 | .218 | **.484** |

The Kaggle notebook expects a mounted pool dataset (`fingerprint_gap_counts.npy`, the graph files and the priors),
which does not exist yet.

## Lessons from the scorer iterations

- **Simulate the store as the test sees it.** `gate-scorer3` (MLP, analogue features, fingerprint depth 100)
  cross-validated at .505 but fell on the timsTOF set's class-1 molecules (.47-.66 against .80-.95) while class 2 rose
  (.702 → .860). At test a class-1 molecule's own reference spectrum is in the analogue store, so the truth is its
  own analogue; the validation tables had built the store from the bank only, where class-1 references (other
  validation libraries) are absent, so the scorer never saw that pattern. The fix puts validation spectra in the store,
  masks each molecule's own spectra, and drops the truth only in simulated classes 2 and 3 (`gate-scorer4`).
- **Non-linearity matters.** On the same tables a one-hidden-layer MLP beats the linear scorer by .076 weighted,
  mostly on class 1 (.633 → .826): a strong spectral match should win outright, which a linear score cannot express.

## Where the truth is lost on the timsTOF set

Run `probe-eval-tables-scorer4b` (`scripts/adhoc/probe_eval_tables.py`, bundle `gate-scorer4`) writes the timsTOF
set's candidate tables with truth flags, so scorers can be fitted on validation and tested on test-like data
offline.

| Group | truth in any list (ceiling) | `gate-scorer2` ↑ | `gate-scorer4` ↑ | in spectral list | in fingerprint top 25 |
|---|---|---|---|---|---|
| plasma, non-timsTOF refs (55) | .818 | .800 | .518 | .727 | .955 of those found |
| plasma, timsTOF too (13) | 1.000 | .923 | .635 | .846 | 1.000 |
| plant, non-timsTOF refs (21) | .952 | .887 | .531 | .905 | 1.000 |
| plant, timsTOF too (10) | 1.000 | .950 | .859 | 1.000 | 1.000 |
| `enveda-np-examples` fold 0 (59) | .881 | .702 | .862 | 0 | .885 |

- Recall: 18% of plasma molecules have the truth in no list (small metabolites, median 175 Da).
- Ranking: `gate-scorer2` nearly reaches the ceiling on class 1, `gate-scorer4` on class 2. Filling the bank with
  every usable training spectrum adds only 2% of rows (1.817M → 1.858M) and does not change this.
- Ablation (MLP fitted on the validation tables, scored on the timsTOF tables; `outputs/analysis/offline-scorers/check.py`):

| Features | timsTOF set ↑ |
|---|---|
| all | .670 |
| without the spectral step features (`spectral_above_*`, `leader_above_*`) | .761 |
| without step and analogue features | **.778** |
| without database priors | .452 |

  The step features learn hard cosine thresholds from validation, where reference matches are same-instrument and
  very high; timsTOF queries against other instruments match lower and fall below them. The priors are essential.

## Ranker capacity against domain

Run `probe-ranker-architectures-gpu` (`scripts/adhoc/probe_ranker_architectures.py`): rankers fitted on the
validation tables (`probe-candidate-tables-s3-analogue2`), cross-validated on validation and scored on the timsTOF
tables. Robust features leave out the threshold-step and analogue features.

| Ranker | validation weighted ↑ | timsTOF set ↑ | class-1 spike-ins ↑ | `enveda-np-examples` ↑ |
|---|---|---|---|---|
| linear, robust | .421 | **.821** | .80-.95 | .77 |
| linear, all | .469 | .800 | .76-.87 | .82 |
| MLP 64, robust | .495 | .726 | .55-1.00 | .84 |
| MLP 64, all | .506 | .698 | .52-.84 | .85 |
| MLP 256 × 2 | .476-.479 | .517-.635 | .29-.76 | .84 |
| cross network (DCN-v2) + MLP | .442-.450 | .475-.514 | .19-.63 | .83 |
| two-tower, bilinear | .478-.487 | .528-.619 | .23-.80 | .85-.86 |

- Capacity is not the limit: every more flexible ranker scores better on validation and worse on class 1 at test
  conditions; class 2 is about .84 for all.
- The validation class-1 truths match their references at a median cosine of .981 (q75 .995), against .966 (q75
  .975) for the timsTOF set's class-1 truths: many validation references look like the same measurement deposited in
  two libraries. Flexible rankers learn "≥ .99 is the truth". `scripts/adhoc/probe_spectral_dedup.py` removes those
  re-deposits from the simulation.

### Natural-product subset and the adopted scorer

The timsTOF set mixes small plasma metabolites (68, median 175 Da, unlike the hidden test's natural products,
median 348 Da) with plant spike-ins and held-out `enveda-np-examples` (90, natural-product-like). Read by subset
(`probe-ranker-architectures-dedup`, de-duplicated tables):

| Ranker, robust features | natural-product-like (90) ↑ | plasma (68) ↑ | all ↑ |
|---|---|---|---|
| linear | .833 | **.815** | **.825** |
| **MLP 64** | **.864** | .616 | .759 |
| MLP 256 × 2 | .771 | .485 | .647 |
| two-tower | .764 | .410 | .611 |
| cross network | .696 | .313 | .531 |
| MLP 64, all features (with steps and analogues) | .806 | .552 | .697 |

The flexible rankers' class-1 failures concentrate in the plasma metabolites, outside the training distribution;
on the natural-product subset only the small MLP gains, and larger rankers lose. Adopted: MLP 64 on the robust
features (no threshold steps, no analogue channel), fitted on the de-duplicated tables (`gate-scorer5`). The subset
has 90 molecules, so differences of a few hundredths are within noise.

## Database pre-ranking

Run `probe-preranker-s3` (`scripts/adhoc/probe_preranker.py`): every labelled and pool structure within ±10 ppm of
each fold-0 molecule's measured mass (12.2M candidates, median 4,966 per molecule; the truth is always in the window)
scored by cheap features, a linear softmax pre-ranker cross-validated by structure:

| Pre-ranking | recall@25 ↑ | recall@100 ↑ | recall@250 ↑ | recall@1000 ↑ |
|---|---|---|---|---|
| predicted-bit cosine | .745 | .833 | .876 | .936 |
| learned: cosine, Bernoulli, mass error, COCONUT, lowest CID, PubChem substance and PubMed counts | **.907** | **.956** | **.976** | **.989** |

With it (`gate-scorer6`: pre-ranked pool search at depth 100, class-2 recall .957; robust MLP 64 scorer on the
pre-ranked, de-duplicated tables, cross-validated .508 weighted, class 1 .794, class 2 .721, class 3 .219):

| Group | `gate-scorer2` ↑ | `gate-scorer6` ↑ |
|---|---|---|
| all (158) | .795 | **.826** |
| natural-product-like (90) | .773 | **.918** |
| `enveda-np-examples` fold 0 (59) | .702 | **.972** |
| plant, non-timsTOF refs (21) | **.887** | .753 |
| plant, timsTOF refs (10) | .950 | .950 |
| plasma, non-timsTOF refs (55) | **.800** | .680 |
| plasma, timsTOF refs (13) | **.923** | .808 |

Class 1 against other instruments remains the weak spot, which the stage-4a mining
([stage-4 ranker](../encoder/stage4-ranker.md)) targets.

The pool search now ranks every window candidate with this pre-ranker (`Preranker` in
`src/enveda_casmi/inference/retrieval.py`, `preranker.json` in the bundle) and keeps the top 100 for the final
scorer. The prior bias applies: validation truths are well-documented library compounds.

## Caveats found 2026-11-11 evening

- **The `enveda-np-examples` group is in-sample for the candidate scorers.** Its 59 molecules (and 6 spike-in
  structures) are fold-0 validation molecules, and every scorer since `gate-scorer` is fitted on the fold-0 validation
  tables. Their scores and the "natural-product-like" subset built on them are inflated; only the 99 plasma and plant
  spike-ins are held out of the scorer fits. `scripts/adhoc/probe_ranker_ablation.py` leaves those structures out of
  the fits it scores on evaluation sets.
- **The visible test is not electron-mass corrected,** unlike the hidden test and our prepared spectra: its truths
  sit at +2.11 ppm (validation +0.26) and match their references at cosine .959, not near 1.0. Its failure for the MLP
  scorer is therefore more likely the mass-error feature out of range than a perfect-match problem;
  `correct_electron_mass.py` builds a corrected copy (`data/prepared/visible-test-corrected`).

## Rank-1 safety: the visible test

`scripts/adhoc/build_visible_solution.py` recovers identities for 238 of the visible `test.parquet`'s 400 molecules
(spectra matched to training rows by peak hash); they are training molecules, so each has its own spectra in the
bank, a trivial class-1 check. `gate-scorer2` (linear) scores 1.000 on them, `gate-scorer4` .229, `gate-scorer6`
(MLP) .188. Fitted on the same validation tables (`probe-ranker-monotonic`):

| Ranker | timsTOF set ↑ | visible test ↑ |
|---|---|---|
| **linear** | **.859** | **.995** |
| MLP 64 | .794 | .369 |
| MLP 64, spectral cosines through a non-negative linear term | .839 | .208 |
| MLP 64, class-1 rows duplicated at a perfect match | .778 | .431 |

The MLP extrapolates badly whenever features leave the validation range: perfect spectral matches and in-sample
bits on training molecules. Monotonic spectral inputs and augmentation do not cure it. Adopted: a linear scorer
(`scripts/tools/fit_candidate_scorer.py`, `CandidateScorer` in `ranking.py`), bundle `gate-scorer7`. It gives up
a little on the natural-product subset (.893 against .917 for the MLP) for robustness. Through real inference
(`eval-gate-scorer7`, `scripts/adhoc/run_bundle_evaluation.py`): timsTOF set **.860**, visible test **.995**; by group
`enveda-np-examples` .879, plant .905 and .950, plasma .800 and .885.

## Feature ablation of the linear scorer

Runs `probe-ranker-ablation` and `probe-ranker-ablation-prerank250` (`scripts/adhoc/probe_ranker_ablation.py`); fits
leave out the evaluation structures, so the timsTOF numbers are held out.

| Linear ranker | validation weighted ↑ | timsTOF set ↑ | visible test |
|---|---|---|---|
| all features | .440 | **.862** | passes (.993; .993 corrected) |
| without the de novo list | .369 (class 3 → 0) | .849 | passes |
| without database priors | .408 | .838 | passes |
| without bit-match features | .425 | .863 | passes |
| without fragmentation | .431 | .859 | passes |
| without formula density | .435 | .858 | passes |
| without mass error | .438 | .859 | passes |
| fingerprint depth 250 | .441 | .862 | passes |

- The MLP fails the visible test in every variant, including the electron-mass-corrected copy (.362), so the
  mass-shift explanation does not hold; the linear scorer stays.
- De novo carries class 3 and the priors are the largest database feature; bit matches, fragmentation, formula density
  and mass error each add .01 or less. Depth 250 adds nothing over 100.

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
  [T4 profile](../review/2026-11-10-optimisation/kaggle-t4-profile.md#hidden-test-extrapolation) still keeps it under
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
| 19 | 2026-11-17 16:35:10 | submission 16 with retrieval from the joint v4 encoder (.5 bits + .5 MIST, retrieval bundle built in the kernel from `casmi-joint-novo-v4`) and the candidate scorer and union refitted on that encoder's tables (`claverru/casmi-glacier-v14` v1, all rows; [refit](../../validation/submissions/sub18-diagnosis.md#refit-result-1635)); fixed `plausibility.py` overlaid | `claverru/casmi-inference-gate-512-joint-v4-blend-refit` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`) | 23 min (joint 6.9 min, peak 6,995 MiB per GPU; predict 15.3 min); visible test .998 | about 1 h 56 min (watcher polled every 10 min) | **.431** |
| 20 | 2026-11-17 18:50:31 | diagnostic: submission 16 with retrieval from the joint v4 MIST fingerprint alone (retrieval bundle built in the kernel from `casmi-joint-novo-v4`), v10 ranker | `claverru/casmi-inference-gate-512-joint-v4-retrieval-mist` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-v4`) | 24 min (retrieval bundle 47 s; joint 7.7 min, peak 6,995 MiB per GPU; predict 14.7 min); visible test .994 | ≈2 h 15 min (polled every 10 min) | .428 |
| 21 | 2026-11-17 18:51:05 | diagnostic: submission 16 with retrieval from the joint v4 encoder (.5 bits + .5 MIST, retrieval bundle built in the kernel from `casmi-joint-novo-v4`), v10 ranker unrefitted (submission 19 without the refit) | `claverru/casmi-inference-gate-512-joint-v4-joint-retrieval` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-v4`) | 24 min (retrieval bundle 24 s; joint 7.6 min, peak 6,995 MiB per GPU; predict 15.8 min); visible test 1.000 | ≈2 h 15 min (polled every 10 min) | **.431** |
| 22 | 2026-11-17 19:01:21 | diagnostic: submission 16 with only the joint model switched to `casmi-joint-novo-v5` | `claverru/casmi-inference-gate-512-joint-v5-only` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-v5`) | 24 min (joint 8.1 min, peak 6,995 MiB per GPU; predict 14.7 min); visible test 1.000 | ≤2 h 16 min (polled every 10 min) | .395 |
| 23 | 2026-11-17 23:22:33 | submission 19 with the joint model swapped to v6 (`claverru/casmi-joint-novo-v6`: merged-64 recipe started from the carrier-aware MIST, predictor converted to the old layout in the kernel) and the candidate scorer and union refitted on v6 tables (`claverru/casmi-glacier-v15`); fallback with the v14 ranker not submitted | `claverru/casmi-inference-gate-512-joint-v6-refit` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v15`, `casmi-joint-novo-v6`) | about 26 min; visible test .992 | ≈2 h 20 min (polled every 10 min) | .423 |
| 24 | 2026-11-18 13:50:40 | submission 21's kernel (v10 ranker unrefitted, plausibility overlay) with the joint model swapped to the fusion joint (`claverru/casmi-joint-novo-fusion`, `joint-finetune-e2e-merged-64-fusion-trained`): a learned fusion of encoder bits, MIST and the kNN prior replaces the fixed .5 blend for both de novo and retrieval | `claverru/casmi-inference-gate-512-joint-fusion` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v10`, `casmi-joint-novo-fusion`) | 24 min; visible test .992 | ≤2 h 40 min | .422 |
| 25 | 2026-11-18 17:59:48 | submission 19 on the fast base (submission 17's speed-ups and stored member names) plus an analogue list: up to 25 structures of the 10 ppm window ranked by the strong-foreign analogue score, shipped v14 ranker unrefitted ([candidate entry routes](candidate-entry-routes.md)) | `claverru/casmi-inference-analogue-list` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, notebook output `casmi-member-names`) | 21 min (joint 7.8 min, predict 12.0 min, RAM peak 17.5 GiB); visible test .998 | ≈1 h 29 min (polled every 2 min) | .417 |
| 26 | 2026-11-18 20:22:12 | submission 19 on the fast base plus a GLACIER list: up to 25 structures of the 10 ppm window ranked by GLACIER match statistics alone, statistics cached for the rerank and union, shipped v14 ranker unrefitted ([candidate entry routes](candidate-entry-routes.md)) | `claverru/casmi-inference-glacier-list` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, notebook output `casmi-member-names`) | 118 min (joint 7.1 min, predict 110.8 min, RAM peak 20.0 GiB); visible test .998 | ≈2 h 49 min (polled every 3 min) | .400 |
| 27 | 2026-11-19 03:21:51 | the one-model cross-encoder ranker (`runs/full-e4`, 4 epochs) after the joint v4 de novo step: `predict_ranker.py` rebuilds the training caches' stages on the test set and orders the class-2 lists ([one-model ranker](../../ongoing/one-model-ranker.md)) | `claverru/casmi-inference-ranker` v1 (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, `casmi-ranker-inference`, notebook output `casmi-member-names`) | 22 min (joint 8.1 min, predict_ranker 12.9 min, RAM peak 17.5 GiB); visible test .793 | ≈43 min (polled every 3 min) | .356 |
| 28 | 2026-11-19 10:33:25 | submission 19 on the fast base plus the fine-tuned ICEBERG as rule 6 (z form, w = .3, top 25, [M+H]+ open regime), rank 1 by confidence .5 and agreement with GLACIER entropy ([ICEBERG submissions](../../validation/submissions/iceberg-submissions.md)) | `claverru/casmi-inference-iceberg-agreement` (T4 × 2, `casmi-gate-512-gated`, `casmi-structure-pool` v2, `casmi-retrieval`, `casmi-glacier-v14`, `casmi-joint-novo-v4`, `casmi-iceberg-finetuned` v2, notebook output `casmi-member-names`) | 16 min (joint 7.3 min, predict 8.3 min, RAM peak 16.6 GiB); visible test .998 | ≤1 h 52 min | .434 |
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
- The [board-like validation metric](board-like-metric.md) (.301 cross-validated for this scorer) matches the board;
  the full weighted validation (.442) does not.


## E180 replay set

Lever 4, check 2 of the [gap review](../review/2026-11-15-gap-to-top.md#4-validation-repair): a larger board-like
set with timsTOF queries, truths absent from training and truths sitting in the structure pool as ordinary rows.
Built 2026-11-15 by `scripts/tools/build_e180_replay.py --config configs/baseline.yaml --output
data/prepared/e180-replay` (CPU, 4 processes, about 4 min).

**Source and licence.** Kaggle dataset `aryanawasthiteykik/casmi26-e180-not-in-train` (CC BY 4.0, "as the original
release"; built by its `83_e180_probe_lib.py` from both Zenodo releases of Enveda-180). The two Zenodo records,
[20436851](https://doi.org/10.5281/zenodo.20436851) (v1.0.0, 2026-05-29) and 21346580 (2026-07-13), are CC BY 4.0
on the record; their `enveda-180.jsonl.gz` were downloaded too (md5 match the record and the Kaggle `report.json`),
because the Kaggle file drops collision energies and raw intensities, which every test spectrum has. The set is
built from the Zenodo files; the Kaggle parquet serves as the cross-check. Compounds are Enamine screening
compounds (`enamine_catalog_id`), synthetic and drug-like, not natural products.

**Reconciling 14,471 with the audit's +4,508.** The [data audit](../review/2026-11-12-data-audit.md#sources-not-downloaded)
compared spectrum counts: the May release has 1,158,293 spectra against 1,153,785 `enveda-180` rows in train. That
is not a count of absent structures. By structure: the May release holds 1,765 spectra of 528 structures outside
train; the July release holds 14,341 of 3,717 such structures (526 shared with May); 14,489 distinct spectra over
3,719 structures once the shared ones are merged. The Kaggle file's 14,471 is the same set after its own ≥ 3 peak
filter and duplicate rule. The July release adds compounds and annotates in-source fragments
(`[M-H2O+H]+` 2,821, `[M-NH3+H]+` 1,115, …), which is why most of the new spectra are not `[M+H]+`.

**Leakage checks** (metric key = `chemistry.metric_key`):

| Check | Result |
|---|---|
| InChIKey first block in `train.parquet` `inchikey14` | 0 of 3,719 |
| metric key in the labelled structures (`structures-v2-8b38dd6ea23b`) or in train `inchikey14` | 0 (23 keys differ from the InChIKey block through the tautomer; none is in train) |
| MassSpecGym 1.5 train / val / test, by metric key of its SMILES and by its InChIKey block | 0 / 0 / 0 |

So no model, bank, scorer or GLACIER and MIST fine-tune has seen these structures' spectra. Their structures are
pool rows, so the decoder pretraining has seen them as structures, as for any hidden-test class-2 truth.

**Build rules** (shared with this page's set): duplicates across releases merged on (InChIKey block, energies, peak
count, retention time), July kept; test adducts only (`[M-H4O2+H]+` read as `[M-2H2O+H]+`, `[M+FA-H]-` as
`[M+CH2O2-H]-`), all within 15 ppm of the SMILES mass (none dropped); at least 5 peaks; at most 16 spectra per
molecule (the largest has 13); m/z and precursor rounded to 4 decimals as train is, positive mode minus the electron
mass; intensities over the base peak, `base_peak_intensity` the raw base peak, `collision_energy_orig` as
published and `collision_energy_ev` the sorted absolute energies, as train converts the same records. 1,765 of the
3,719 structures have no test-adduct spectrum and drop out.

**Classes, the board's way.** Class 1: metric key in the labelled set. Class 2: metric key in the pool, either a
graph row of `pretraining-v1.1-da70167cce11` (`keys.parquet`) or a graphless row of `retrieval-v1-62af54aa18f0/rows`.
Class 3: neither. Nothing is added to the pool: membership is looked up, and the priors (`coconut`, lowest CID,
substances, articles) are read from the truth's own pool row, as inference sees them. `novel` is a nearest labelled
Tanimoto below .7 (4,096-bit Morgan, as validation); `documented` is at least one PubMed article.

| Class | molecules | spectra | COCONUT | documented | novel | novel undocumented | median mass |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 0 | — | — | — | — | — |
| 2 | 1,894 | 6,987 | 0 | 49 | 1,234 | 1,212 | 327 |
| 3 | 60 | 219 | 0 | 0 | 47 | 47 | 331 |

1,892 class-2 truths are graph rows and 2 graphless rows. The COCONUT share is 0: the COCONUT metric cannot be read
here.

| Polarity | adduct | spectra | molecules | class 2 | class 3 |
|---|---|---|---|---|---|
| positive | `[M-H2O+H]+` | 2,813 | 839 | 817 | 22 |
| positive | `[M+H]+` | 1,410 | 417 | 403 | 14 |
| positive | `[M+NH4]+` | 987 | 291 | 284 | 7 |
| positive | `[M-2H2O+H]+` | 921 | 290 | 278 | 12 |
| negative | `[M-H2O-H]-` | 558 | 225 | 216 | 9 |
| negative | `[M-H]-` | 220 | 81 | 80 | 1 |
| positive | `[M+Na]+` | 160 | 49 | 47 | 2 |
| negative | `[M+CH2O2-H]-` | 93 | 38 | 38 | 0 |
| positive | `[M+K]+` | 29 | 11 | 11 | 0 |
| negative | `[M+Cl]-` | 15 | 7 | 7 | 0 |

Molecules by polarity: 1,605 positive only, 89 negative only, 260 both.

**Limits.**
- Mostly a class-2 test (97%) on undocumented synthetic PubChem compounds, with no COCONUT truths; class 3 has 60
  molecules. It checks instrument, pool path and priors on undocumented truths, not natural-product ranking.
- The adduct mix is unlike the visible test's (79% `[M+H]+`, 16% `[M-H]-`): 839 molecules carry `[M-H2O+H]+`.
- The GLACIER rerank only touches molecules with a `[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-` or `[M+Cl]-` spectrum (473:
  459 class 2, 14 class 3); versions 3 and 5 are identical elsewhere. Read rerank versions on that subgroup.

### Running the versions

`outputs/experiments/e180-replay/run.sh <versions>` runs each listed version on the GPU (it refuses to start while
another process holds it), each under `guard.sh` with only its 6 GB available-memory floor, logs to
`<version>/predict.log` and the times to `timing.log`, then scores every finished submission. Versions, as
submitted on Kaggle (bundle `gate-512-b3-gated-full`, pool `pretraining-v1.1-da70167cce11`, retrieval
`retrieval-v1-62af54aa18f0`; code = bundle code with the GLACIER overlay copied over it, as the notebook does):

| Version | GLACIER folder | extra | estimate, RTX 3090 [est.] |
|---|---|---|---|
| `v3` | `outputs/kaggle/glacier-rerank-v3/dataset` | — | 30-35 min |
| `v5` | `outputs/kaggle/glacier-rerank-v5/dataset` | same-formula union up to 2,000 on the 473 GLACIER-adduct molecules | 45-60 min |
| `v4-joint` | `outputs/kaggle/glacier-rerank-v6/dataset`, `--scorer` its `scorer.json` | `scripts.pipeline.joint_novo` from `outputs/kaggle/joint-novo-v1/dataset` (64 samples) first | 1.3-1.7 h |

All three: `nohup bash outputs/experiments/e180-replay/run.sh v3 v5 v4-joint > outputs/experiments/e180-replay/run.log
2>&1 &`, about 2.7-3.5 h. Basis of the estimates: the gated bundle ran the 400 visible molecules (1,213 spectra) in
4.7 min locally (`eval-gate-512-b3-gated`), scaled by 4.9× molecules and 5.9× spectra; GLACIER at 566
structure-condition pairs a second ([cap 2,000 run](../encoder/forward-models.md#full-run)), about 1,000-2,000 pairs
per union molecule; joint sampling at about 1 s a molecule for 64 samples (`modular-pipeline/joint-novo/sample.log`).
`v3` first calibrates the rest.

Scoring alone (CPU, 4 processes, about 1 min):
`python -m scripts.tools.score_e180_replay --replay data/prepared/e180-replay --submissions <csv>,<csv>,…
--output outputs/experiments/e180-replay/scores`: MRR@25 by class and subgroup (novel, documented, GLACIER
adducts, polarity, adduct), the board-like metric under .22/.325/.455 and .17/.45/.38 (novel rows, class 2
undocumented; weights renormalised over classes 2 and 3, since class 1 is empty), the COCONUT metric (n/a here) and
the paired bootstrap sd of each version's gap to the first. Results: pending.
