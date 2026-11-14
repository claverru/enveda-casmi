# Data registry

One row per data directory, bundle and Kaggle dataset: what it is, its source and licence, what built it, what
reads it and whether it is current. `just data-check --config configs/baseline.yaml` fails when a directory under
`data/external`, `data/prepared`, `outputs/bundles` or `outputs/kaggle` is missing from this file, when a path
here no longer exists, or when the current caches disagree with the config. Update this file in the same change
that adds, rebuilds, uploads, supersedes or deletes an artifact.

Status: **current** (read by the maintained path), **reference** (kept for a cited result or a backlog idea),
**superseded** (replaced; a deletion candidate, deleted only with the user's approval), **staging** (a copy for
upload). Sizes, revisions and row counts live in each directory's `manifest.json` and `du`, not here. Licences
marked *unverified* were not found in the repository's docs.

## Cache names

Caches are named `<kind>-v<rule version>-<settings hash>`. The settings hash comes from the config
(`enveda_casmi.config`); the rule version from `RULE_VERSIONS` beside it. Raise a kind's version in the same change
that alters what its builder writes for the same settings; the next build then gets a new name and stale caches are
never reused. The pool is `pretraining-v<described>.<pretraining>-…`, because it is derived from the described
store. The retrieval cache's hash covers the structures and pool directory names it was built from. Every manifest
records `kind`, `rule_version`, inputs, command, revision and whether the tree was dirty
(`enveda_casmi.provenance.write_manifest`).

## `data/raw` and `data/external`

| Path | What, source and licence | Built by | Read by | Status |
|---|---|---|---|---|
| `data/raw` | Competition `train.parquet`, `test.parquet`, `sample_submission.csv`; competition rules, no redistribution | `just download` | `prepare.py`, `predict.py`, evaluation builders | current |
| `data/external/coconut` | COCONUT 11-2026 CSV, CC0, downloaded 2026-11-02 (`source.txt`) | manual download | pool sampling, `build_retrieval.py`, `novelty.py` (`paths.coconut`) | current |
| `data/external/pubchem` | PubChem Compound Extras `CID-SMILES.gz`, `CID-InChI-Key.gz`, `CID-SID.gz`, `CID-PMID.gz` with md5 files; NCBI public data, licence *unverified* | manual download (`source.txt`) | pool sampling (`paths.pubchem`), `build_retrieval.py`, `novelty.py` | current |
| `data/external/gems` | GeMS (DreaMS) unlabelled spectra, MIT, Hugging Face `roman-bushuiev/GeMS`: `GeMS_A.hdf5` and two random subsets | manual download | `prepare_gems.py` | A: reference once converted (kept, user 2026-11-14); subsets deleted 2026-11-14 |
| `data/external/frigid` | FRIGID code (Apache-2.0) and checkpoints, extracted plus tarball; `tokenizer.json`, `lengths.npy` | manual download; `fit_frigid_lengths.py` | `paths.frigid_*` (`generation.frigid_samples` is 0) | reference; tarball superseded |
| `data/external/duallgd` | DualLGD code and checkpoints plus tarball; licence *unverified* | manual download | nothing ([backlog](../backlog/untried-ideas.md)) | reference; tarball superseded |
| `data/external/diffms` | DiffMS code (MIT) and checkpoints plus tarball | manual download | cited in the [generation audit](../research/evaluation/generation-audit.md) | reference; tarball superseded |
| `data/external/reference` | EDM and MiDi source trees (own LICENSE files, *unverified*) | manual clone | nothing | reference |
| `data/external/tims-bench` | TIMS-Bench library spectra, CC BY 4.0: full library, `light.parquet`, `tims_subset.parquet`, loose scripts in `work/` | manual download; `work/*.py` made `tims_subset.parquet` | `build_timstof_eval.py` (`tims_subset.parquet` only) | subset current; full file reference |
| `data/external/overlap-check` | GNPS library headers and TIMS-Bench tables for the overlap study, scripts and key tables in `work/`; per-library licences *unverified* | loose scripts in `work/` | cited in [external spectra](../research/external-spectra.md) | reference |

## `data/prepared`

| Path | What | Built by | Inputs | Read by | Status |
|---|---|---|---|---|---|
| `data/prepared/structures-v2-8b38dd6ea23b` | Labelled structures, rule 2 (net-neutral, oxide rewrite, graph optional): 273,615 rows, 4,096-bit fingerprints, graphs where possible, labels | `just prepare` | `data/raw` | training, bank, `export.py`, `refresh_bundle_memory.py`, `build_retrieval.py`, probes | current |
| `data/prepared/structures-v1-81bf221094c1` | 2,048-bit labelled structures of 2026-11-01 with `novel_structures.parquet` (cited) | `just prepare`, `just novelty`, old config | `data/raw` | nothing | superseded |
| `data/prepared/spectra-v3-9f0d26c510ae` | Labelled spectra, rule 3 (dimer adducts `[2M+H]+`, `[2M+Na]+`, `[2M-H]-` with their own ids and neutral masses): 2,539,608 rows, 100 peaks, `spectra.parquet`, `peak_hashes.npy` | `just prepare` | `data/raw` | training, bank, probes | current |
| `data/prepared/spectra-v2-9f0d26c510ae` | The same under rule 2 (dimers as other adducts) | `just prepare`, old code | `data/raw` | `gate-a2` tables and bundles | superseded |
| `data/prepared/described-v1-8b38dd6ea23b` | Described store: 125.5M PubChem and COCONUT SMILES in parquet parts, rule 1; rejected rows kept with null keys | `merge_pretraining_shards.py` (Kaggle shards, about 30 h of CPU sessions) | `data/external/pubchem`, `data/external/coconut` | `pretrain.py`, `build_retrieval.py`; the shard tools refuse to add to it while its rule is behind the structures rule | current, frozen |
| `data/prepared/pretraining-v1.1-da70167cce11` | Structure pool and decoder pretraining cache: 85,762,833 graph rows (compact codes, fingerprint gaps), `keys.parquet` (row keys) | `just pretrain` (`write_from_store`) or `merge_pretraining_shards.py` | described store, labelled keys | `pretrain.py`, `predict.py --pool`, `build_retrieval.py`, probes | current |
| `data/prepared/pretraining-v1.1-4a732d200b2c` | 5M decoder pretraining cache, on-bit format | `just pretrain` with `pretraining.pubchem_molecules` 5M | described store | short decoder pretrainings, `probe_pool_recalibration.py` | current for screens |
| `data/prepared/retrieval-v1-62af54aa18f0` | Retrieval cache: `rows/` (4,281,370 graphless pool rows up to 1,250 Da), `pool/`, `labelled/` and `rows/` database priors | `build_retrieval.py` (2026-11-12, 54 min of store re-description plus the priors) | structures-v2, pretraining-v1.1-da70167cce11, described store, `data/external/pubchem`, `data/external/coconut` | `predict.py --retrieval`, `export.py`, `refresh_bundle_memory.py`, probes | current |
| `data/prepared/gems-a` | GeMS-A as memory-mapped peaks: 41,951,922 spectra | `prepare_gems.py` | `data/external/gems` | `pretrain_encoder.py` (`paths.gems`) | current |
| `data/prepared/timstof-eval` | Test-like timsTOF set in competition format with a solution | `scripts/tools/build_timstof_eval.py` | `tims_subset.parquet`, structures and spectra caches | `just infer`, `just score` | current |
| `data/prepared/visible-test` | Visible test molecules with recovered solutions | `scripts/adhoc/build_visible_solution.py` | `data/raw`, spectra cache | rank-1 safety check | current |
| `data/prepared/visible-test-corrected` | The same with the electron-mass correction | `correct_electron_mass.py` | `visible-test` | visible-test check at hidden-test conditions | current |

## Bundles (`outputs/bundles`)

The `gate-512` bundles come from `outputs/training/ft-512-a2/fold-0/checkpoints/last.ckpt`; the rest from
`outputs/training/ft-gate-h/fold-0/checkpoints/last.ckpt`. They share files by hard
link; `refresh_bundle_memory.py` replaces the files it rewrites. Bundles from `gate-a2` on record their structures
and retrieval caches and their bank rule in `manifest.json`.

| Path | Differs by | Status |
|---|---|---|
| `outputs/bundles/gate-512-fixed-full` | `gate-512-full` with the board-weighted scorer with 7 gap-to-best features and current code; uploaded as `claverru/casmi-gate-512-fixed`; submitted 2026-11-12, public .320 | current submission |
| `outputs/bundles/gate-512-diag-spectral-only` | Hard links of `gate-512-fixed-full`; `predict.py` ranks the spectral list alone (`outputs/experiments/diagnostics/predict-spectral-only.py`); diagnostic submission of the [gap-to-top review](../research/review/2026-11-12-gap-to-top.md#diagnostic-submissions) | diagnostic |
| `outputs/bundles/gate-512-diag-no-denovo` | Hard links of `gate-512-fixed-full`; `predict.py` drops the de novo list before the scorer | diagnostic |
| `outputs/bundles/gate-512-diag-coconut-first` | Hard links of `gate-512-fixed-full`; `predict.py` ranks COCONUT and labelled candidates above the rest, each tier by the scorer | diagnostic |
| `outputs/bundles/gate-512-b3-base` | Export of `ft-512-b3` (encoder pretrained on GeMS plus labelled spectra), pre-ranker `probe-preranker-512-b3`, scorer `fit-scorer-512-b3`, evaluation bank | experiment; labelled-spectra pretraining removed |
| `outputs/bundles/gate-512-b3` | `gate-512-b3-base` with the board-weighted scorer; timsTOF set .913, visible test 1.000 | experiment |
| `outputs/bundles/gate-512-b3-levers` | Hard links of `gate-512-b3` plus `analogues/` references; source of the levers' evaluation tables ([ranking levers](../ongoing/ranking-levers.md)) | experiment |
| `outputs/bundles/gate-512-b3-gated` | Hard links of `gate-512-b3-levers` with the two-regime scorer (`fit-gated-scorer-512-b3`) and the levers code copy; evaluation bank; timsTOF set .919, visible test 1.000 | experiment |
| `outputs/bundles/gate-512-b3-gated-full` | `gate-512-b3-base` refreshed with nothing held out, plus `analogues/` references, the two-regime scorer and the levers code copy | submission candidate |
| `outputs/bundles/gate-x0-base` | Export of `ft-512-x0` (5-pass GeMS warm start, every validation-library molecule held out), scorer `fit-scorer-x0-512`, evaluation bank; timsTOF set .900, visible test 1.000 as `gate-x0` | experiment; stage-4 control |
| `outputs/bundles/gate-x0` | Evaluation copy of `gate-x0-base` (`run_bundle_evaluation.py`) | experiment |
| `outputs/bundles/gate-x0-head-base` | Hard links of `gate-x0-base` plus the stage-4 head `train-stage4-x0/ranker.pt`; timsTOF set .768, visible test .126 as `gate-x0-head` | rejected ([stage 4](../research/encoder/stage4-ranker.md)) |
| `outputs/bundles/gate-x0-head` | Evaluation copy of `gate-x0-head-base` | rejected |
| `outputs/bundles/gate-512-fixed-levers` | Hard links of `gate-512-fixed` plus `analogues/` references (`write_analogue_references.py`); [ranking levers](../ongoing/ranking-levers.md) | experiment |
| `outputs/bundles/gate-512-full` | Model `ft-512-a2`, pre-ranker `probe-preranker-512`, scorer `fit-scorer-512`, bank with nothing held out; uploaded as `claverru/casmi-gate-512`; submitted 2026-11-12, public .300 | superseded by `gate-512-fixed-full` |
| `outputs/bundles/gate-512` | The same with the evaluation bank (fold held out); evaluated as `eval-gate-512` (timsTOF .926) | current evaluation |
| `outputs/bundles/gate-512-base` | Export of `ft-512-a2` with pre-ranker `probe-preranker-512`, bank refreshed with `--evaluation`; the base `run_bundle_evaluation.py` copied into `gate-512` (which `gate-512-full` copies) | current evaluation base |
| `outputs/bundles/gate-a2-full` | Structures v2 and retrieval rows, the new bank rule with nothing held out, pre-ranker `probe-preranker-a2`, scorer fitted on `probe-candidate-tables-a2`; uploaded as `claverru/casmi-gate-a2`; submitted 2026-11-12, public .295 | superseded by `gate-512-fixed-full` |
| `outputs/bundles/gate-a2` | The same with the fold's `enveda-np-examples` held out of the bank; evaluated as `eval-gate-a2` (timsTOF .908, visible .998) | current evaluation |
| `outputs/bundles/gate-a2-base` | `gate-a2` before the scorer and code were added (input of `run_bundle_evaluation.py`) | current evaluation base |
| `outputs/bundles/gate-scorer7-full` | Structures v1; pre-ranker, linear scorer, bank refreshed with nothing held out; submitted 2026-11-11, public .293 | superseded by `gate-a2-full` |
| `outputs/bundles/gate-scorer4-full` | The same with a refreshed bank; T4 timing run | superseded |

## Kaggle datasets and staging (`outputs/kaggle`)

A Kaggle dataset is a flat copy of one local directory and carries its `manifest.json`; `inference.ipynb` finds its
mounts by manifest `kind` (`bundle`, `pretraining`, `retrieval`). Staging directories hold hard links to the source
files; `data-check` warns when a staged file is no longer a hard link (a stale copy).

| Dataset (all private) | Local source | Used by | Status |
|---|---|---|---|
| `claverru/casmi-structure-pool` v2, 2026-11-12 | `pretraining-v1.1-da70167cce11`: graph files, gaps, hydrogens, counts and manifest (v1 also had the priors, now in `casmi-retrieval`) | submission 2 | current |
| `claverru/casmi-retrieval` v1, 2026-11-12 | `retrieval-v1-62af54aa18f0`: `pool/`, `rows/` and manifest (not `labelled/`, whose priors are in the bundle) | submission 2 | current |
| `claverru/casmi-glacier-v3` v1, 2026-11-14 | `outputs/kaggle/glacier-rerank-v3/dataset`: the version 2 weights and adducts, molecules with a best spectral cosine at the gate (.90) or above kept in scorer order, the open-regime fused weights of `rerank-512-b3-finetuned`; code overlay of the current `src`; manifest kind `glacier` rule 3 | submission 10 (with `claverru/casmi-gate-512-gated`) | current |
| `claverru/casmi-glacier-v2` v1, 2026-11-14 | `outputs/kaggle/glacier-rerank-v2/dataset`: fine-tuned GLACIER (`glacier-finetune-all-adducts-tail/checkpoints/final.ckpt` with the released hyperparameters), `rerank.json` (depth 25, adducts [M+H]+, [M-H]-, [M+CH2O2-H]-, [M+Cl]-, fused weights from `outputs/experiments/forward-models/rerank-512-b3-finetuned`), code overlay; manifest kind `glacier` rule 2 | submission 9 (with `claverru/casmi-gate-512-gated`) | current |
| `claverru/casmi-glacier` v2, 2026-11-14 (v1 lacked `ForwardReranker.regime`) | `outputs/kaggle/glacier-rerank/dataset`: GLACIER MassSpecGym weights (`glacier.pt`, MIT, from `outputs/experiments/forward-models/weights/glacier-msg`), `rerank.json` (depth 25, five-statistic fused weights from `outputs/experiments/forward-models/rerank-512-b3`), code overlay; manifest kind `glacier` | submission 8 (with `claverru/casmi-gate-512-gated`) | current |
| `claverru/casmi-gate-512-gated` v1, 2026-11-13 | bundle `gate-512-b3-gated-full` without `inference.ipynb` | submission 7 | current |
| `claverru/casmi-gate-512-diag-code` v1, 2026-11-12 | `predict.py` of the `gate-512-diag-*` bundles (no manifest), overlaid on the `claverru/casmi-gate-512-fixed` bundle code | diagnostic submissions 5 and 6 | current |
| `claverru/casmi-gate-512-fixed` v1, 2026-11-12 | bundle `gate-512-fixed-full` (board-weighted gap-feature scorer, current code) without `inference.ipynb` | submission 4 | current |
| `claverru/casmi-gate-512` v1, 2026-11-12 | bundle `gate-512-full` (model `ft-512-a2`) without `inference.ipynb` | submission 3 | current |
| `claverru/casmi-gate-a2` v1, 2026-11-12 | bundle `gate-a2-full` without `inference.ipynb` | submission 2 | current |
| `claverru/casmi-gate-scorer7` v1 | bundle `gate-scorer7-full` | submission 1 (.293) | superseded |
| `claverru/casmi-train-spectra` v1 | `spectra-v2-9f0d26c510ae` | the removed analogue search | superseded |
| `claverru/casmi-gate-scorer2`, `claverru/casmi-gate-scorer4` | bundles of the same names | timing kernel | superseded |
| `claverru/casmi-t4-profile` | bundle `opt-gate` | T4 profile kernel | superseded |
| `claverru/casmi-novel-pool-probe` | files of the 5M cache | novel-pool kernels | superseded |
| `claverru/casmi-pretraining-*` (shard inputs) | staged SMILES, code and wheels | the described store, merged | superseded |
| `claverru/casmi-speed-code` | local staging deleted 2026-11-14 | nothing | superseded |

| Staging path | What | Status |
|---|---|---|
| `outputs/kaggle/glacier-rerank-v3` | `dataset/`: version 3 GLACIER folder (matched regime kept), source of `claverru/casmi-glacier-v3` | current |
| `outputs/kaggle/glacier-rerank-v2` | `dataset/`: the fine-tuned, multi-adduct GLACIER folder (both regimes reranked; its own code overlay), source of `claverru/casmi-glacier-v2` | current |
| `outputs/kaggle/glacier-rerank` | `dataset/`: the first GLACIER folder (released weights, [M+H]+ only; built by the first version of `build_glacier_dataset.py`), source of `claverru/casmi-glacier` | current |
| `outputs/kaggle/submission-gate-512-glacier-v3` | GLACIER v3 dataset staging (hard links), notebook `claverru/casmi-inference-gate-512-glacier-v3`, upload script and log, results of submission 10 | current |
| `outputs/kaggle/submission-gate-512-glacier-v2` | GLACIER v2 dataset staging (hard links), notebook `claverru/casmi-inference-gate-512-glacier-v2`, upload script and log, results of submission 9 | current |
| `outputs/kaggle/submission-gate-512-glacier` | GLACIER dataset staging (hard links), notebook `claverru/casmi-inference-gate-512-glacier`, upload script and log, kernel results | current |
| `outputs/kaggle/submission-gate-512-gated` | Bundle staging (hard links), notebook `claverru/casmi-inference-gate-512-gated`, upload script and log, results of submission 7 | current |
| `outputs/kaggle/submission-gate-512-diag` | Code-dataset staging (hard links), notebooks `claverru/casmi-inference-gate-512-diag-spectral-only` and `-coconut-first`, upload script and log, results of submissions 5 and 6 | current |
| `outputs/kaggle/submission-gate-512-fixed` | Bundle staging (hard links), notebook `claverru/casmi-inference-gate-512-fixed`, upload script and log, results of submission 4 | current |
| `outputs/kaggle/submission-gate-512` | Bundle staging (hard links), notebook `claverru/casmi-inference-gate-512`, upload scripts and log, results of submission 3 | current |
| `outputs/kaggle/submission-gate-a2` | Bundle, pool and retrieval staging (hard links), notebook `claverru/casmi-inference-gate-a2`, upload scripts and log, results of submission 2 | current |
| `outputs/kaggle/submission-gate-scorer7` | Dataset, notebook and results of submission 1 | reference |

## Other inputs

- `outputs/analysis/database-membership/` holds the tables and scripts of the
  [database-membership study](../research/encoder/database-membership.md). Nothing in the pipeline reads them;
  `build_retrieval.py` rebuilds the priors from `data/external/pubchem` and `data/external/coconut`.
- The kNN bank cache (directory `banks` under `outputs/training`, created on first use) holds slots, embeddings and
  owners per checkpoint and bank rows (about 2.5 GB each), written by `probe_same_molecule.cached_banks` for the
  candidate-table chain; safe to delete.
- Run outputs under `outputs/training`, `outputs/experiments` and `outputs/profiling` are covered by
  [Run artifacts](../validation/run-artifacts.md).
