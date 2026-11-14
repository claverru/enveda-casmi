# Data organisation plan

**Status 2026-11-12.** Done: the registry ([docs/data/registry.md](../data/registry.md)) and the `AGENTS.md` rules;
versioned cache names (`RULE_VERSIONS`, six directories renamed, manifests stamped, docs updated); the retrieval
cache `retrieval-v1-62af54aa18f0` with `scripts/tools/build_retrieval.py` (the two old tools removed; pool row keys
saved as `keys.parquet` in the pool, so the analysis tables are no longer read); `just data-check` (0 failures);
notebook mount discovery by manifest `kind`; the submission bundle `gate-a2-full` with current code and notebook.
Verified: a full `build_retrieval.py` run reproduced the moved rows and the labelled and rows priors exactly; the
pool priors differed on 0.013% of rows, always upwards (639 more COCONUT members, 10,903 lower CIDs, 7,735 higher
substance and 343 higher article counts), because rejected oxide SMILES now map to their pool keys. That build
replaced the assembled cache; the assembled copy is in `~/.cache/enveda-tmp/retrieval-assembled-2026-11-12`
(1.6 GB, a deletion candidate).
Waiting on the user: the commit (step 2), the Kaggle uploads (pool v2, `casmi-retrieval`, the bundle) and every
deletion. The rest of this document is the original plan. It answers four
verified failures: cache names that ignore code changes, pipeline inputs in git-ignored analysis scratch, derived
files written into another cache's directory, and no record of what each artifact is.

## Recommended plan

1. **Registry.** Create `docs/data/registry.md` from the [inventory](#inventory) below, and one line in `AGENTS.md`
   that makes it part of every change that adds, rebuilds, uploads, supersedes or deletes an artifact.
2. **Commit the working tree** (your call). 121 files are uncommitted on top of two commits, so the `git_revision`
   in every manifest written since 2026-11-10 identifies nothing.
3. **Versioned cache names.** One `RULE_VERSIONS` constant in `config.py` enters each cache name
   (`structures-v2-8b38dd6ea23b`). The existing directories are renamed once by hand; nothing is rebuilt.
4. **A retrieval cache with one builder.** `data/prepared/retrieval-v1-<hash>/` holds the retrieval rows and every
   database prior. `scripts/tools/build_retrieval.py` replaces `write_database_priors.py`,
   `build_retrieval_rows.py` and the two analysis scripts. Today's outputs are moved in; nothing is rebuilt.
5. **`just data-check`.** A metadata-only check of names, manifests, row counts, the registry and Kaggle staging.
6. **Kaggle.** Every dataset carries its source `manifest.json`; the notebook finds its mounts by manifest `kind`.
   One new small dataset (`casmi-retrieval`) and one re-upload of the pool (7 GB) before the next submission.
7. **Prune** the [deletion candidates](#deletion-candidates-needs-approval) you approve: about 19 GB now, about
   30 GB more behind conditions.

Steps 3 and 4 wait until `build_retrieval_rows` and `chain-a2.sh` have finished, because the chain tests the path
`data/prepared/pretraining-da70167cce11/retrieval/articles.npy`. See [sequence](#sequence).

**Rebuild cost: zero forced rebuilds.** Renames and moves replace rebuilds. The only compute is one verification run
of the new builder (about the length of today's `build_retrieval_rows` run, CPU) and about 8 GB of Kaggle uploads.

## Findings beyond the four failures

- **`git_revision` is not provenance today.** Every manifest before 2026-11-10 has `null`; later ones point at
  `2227ec1` with a dirty tree.
- **Three tools write into caches they do not own.** `write_database_priors.py` writes four `.npy` files into the
  pretraining cache, `build_retrieval_rows.py` writes `retrieval/` there and four priors into the structures cache,
  and `export.py` and `refresh_bundle_memory.py` then copy the priors out of the structures cache. A structures
  rebuild silently leaves a cache without priors (true of `structures-8b38dd6ea23b` until the running job ends).
- **Row order is an unchecked contract.** `pool_provenance.parquet` and the pool priors are aligned to the row order
  of `pretraining-da70167cce11` by position only. `documentation.py` hard-codes `LABELLED = 268_643`, the old count.
- **`configs/baseline.yaml` hard-codes cache sizes** (`model.memory_rows: 2539608`, `memory_structures: 273615`).
  Nothing compares them with the caches.
- **The notebook's mount discovery works by accident.** `inference.ipynb` requires exactly one `manifest.json` and
  one `fingerprint_gap_counts.npy` within three levels of `/kaggle/input`. `<pool>/retrieval/` now holds both. Under
  today's mount layout (`/kaggle/input/datasets/<owner>/<slug>/`) the subfolder sits one level too deep to match;
  under the older `/kaggle/input/<slug>/` layout it raises. Data directories are uploaded without manifests for the
  same reason, so the Kaggle copies cannot say what they are.
- **Kaggle staging is hard-linked to the caches** (`outputs/kaggle/retrieval-t4/pool`, `.../spectra`). The tools
  replace files atomically, so a rewritten prior leaves the staged copy stale with no sign.
- **The described store is frozen at the old structure rule.** Its accepted rows were described before the oxide
  rewrite; `build_retrieval_rows.py` re-describes only the rejected ones. Shards described with today's code would
  mix two rules in one store.
- **Scripts live inside `data/`**: `data/external/overlap-check/work/*.py` and `data/external/tims-bench/work/*.py`
  (the latter made `tims_subset.parquet`, the input of `build_timstof_eval.py`).

## Inventory

Status: **current** (read by the maintained path), **reference** (kept for a cited result or a backlog idea),
**superseded** (replaced; a deletion candidate), **staging** (a copy for upload). Sizes are `du` on 2026-11-12.
Licences marked *unverified* were not found in the repository's docs.

### `data/raw` and `data/external`

| Path | Size | What, source and licence | Built by | Read by | Status |
|---|---|---|---|---|---|
| `data/raw` | 2.9G | Competition `train.parquet`, `test.parquet`, `sample_submission.csv`; competition rules, no redistribution | `just download` (`scripts/tools/download_data.py`) | `prepare.py`, `predict.py`, evaluation builders | current |
| `external/coconut` | 237M | COCONUT 11-2026 CSV, CC0, downloaded 2026-11-02 (`source.txt`) | manual download | `pretrain.py`, `stage_pretraining_shards.py`, `build_retrieval_rows.py`, `novelty.py` (`paths.coconut`) | current |
| `external/pubchem` | 11G | PubChem Compound Extras: `CID-SMILES.gz` (1.5G), `CID-InChI-Key.gz` (7.4G), `CID-SID.gz` (2.0G), `CID-PMID.gz` (0.3G), md5 files; NCBI public data, licence *unverified* in docs; 2026-11-02 and 2026-11-11 | manual download | pool sampling (`paths.pubchem`), priors, `novelty.py` (InChI keys) | current |
| `external/gems` | 26G | GeMS (DreaMS) unlabelled spectra, MIT per the backlog note, Hugging Face `roman-bushuiev/GeMS`: `GeMS_A.hdf5` (23G), `rand500k` (2.1G), `rand50k` (0.2G) | manual download | `prepare_gems.py` only | A: reference once converted; rand files superseded |
| `external/pretraining-shards-125m` | 7.7G | Kaggle CPU kernel outputs describing the last 125M SMILES batch: `shards` 5.5G, `inputs.parquet` 1.5G, `dataset` 0.7G | `stage_pretraining_shards.py`, `describe_shard.py` (Kaggle) | `merge_pretraining_shards.py`, done 2026-11-07 | superseded (merged into the store) |
| `external/frigid` | 5.0G | FRIGID code (Apache-2.0) and checkpoints, extracted 2.5G plus the same tarball 2.5G; `tokenizer.json`, `lengths.npy` | manual download; `fit_frigid_lengths.py` | `paths.frigid_*`; `generation.frigid_samples` is 0 | reference; tarball superseded |
| `external/duallgd` | 4.0G | DualLGD code and checkpoints (1.1G) plus tarball (3.0G); licence *unverified* | manual download | nothing; [backlog](../backlog/untried-ideas.md) | reference; tarball superseded |
| `external/diffms` | 968M | DiffMS code (MIT) and checkpoints (0.2G) plus tarball (0.76G) | manual download | cited in [generation audit](../research/evaluation/generation-audit.md) | reference; tarball superseded |
| `external/reference` | 170M | EDM and MiDi source trees (own LICENSE files, *unverified*) | manual clone | nothing | reference |
| `external/tims-bench` | 2.2G | TIMS-Bench library spectra, CC BY 4.0: `all_sorted_library_spectra.parquet` (2.2G), `light.parquet`, `tims_subset.parquet` (2.4M), `work/*.py` | manual download; loose scripts in `work/` | `build_timstof_eval.py` reads `tims_subset.parquet` only | subset current; full file reference |
| `external/overlap-check` | 261M | GNPS library headers and TIMS-Bench tables for the overlap study, plus scripts and key tables in `work/`; per-library licences *unverified* | loose scripts in `work/` | cited in [external spectra](../research/external-spectra.md) | reference |
| `external/speed-verify` | 324K | Staging of `claverru/casmi-speed-code` | manual | nothing | superseded |

### `data/prepared`

| Path | Size | What | Built by | Inputs | Read by | Status |
|---|---|---|---|---|---|---|
| `structures-8b38dd6ea23b` | 181M | Labelled structures, new rule (graph optional): 273,615 rows, 4,096-bit fingerprints, graphs, labels. Revision `2227ec1`, dirty | `just prepare` (`write_structures`); priors by `build_retrieval_rows.py` (running) | `raw/train.parquet` | training, bank, `export.py`, `refresh_bundle_memory.py`, `novelty.py`, probes | current |
| `structures-8b38dd6ea23b-graph-only` | 220M | The same cache under the old rule (268,643 rows) with priors and `coordinates.npy`; renamed by hand today | `just prepare`, old code | same | the bundles' priors were copied from it | superseded |
| `structures-81bf221094c1` | 113M | 2,048-bit labelled structures of 2026-11-01, with `novel_structures.parquet` (cited) | `just prepare`, `just novelty`, old config | same | nothing | superseded |
| `spectra-9f0d26c510ae` | 2.0G | Labelled spectra: 2,539,608 rows, 100 peaks, `spectra.parquet`, lazily written `peak_hashes.npy` | `just prepare` (`build_spectra`) | `raw/train.parquet` | training, bank, probes | current |
| `spectra-9f0d26c510ae-timstof-before-gnps-fix` | 2.0G | The same cache before the GNPS timsTOF fix; its DreaMS files were deleted on 2026-11-07 | `just prepare`, old code | same | nothing | superseded |
| `described-8b38dd6ea23b` | 13G | The described store: 125.5M PubChem and COCONUT SMILES in parquet parts, accepted rows with keys, graphs and fingerprints, rejected rows kept; old structure rule | `merge_pretraining_shards.py` (Kaggle shards, about 30 h of CPU sessions in total) | `external/pubchem/CID-SMILES.gz`, `external/coconut`, shard outputs | `pretrain.py`, `stage_pretraining_shards.py`, `build_retrieval_rows.py`, analysis scripts | current, frozen |
| `pretraining-da70167cce11` | 7.9G | The structure pool: 85,762,833 structures, compact graph codes and fingerprint gaps (6.9G), plus pool priors (0.86G) and, when the running job ends, `retrieval/` | `merge_pretraining_shards.py` or `pretrain.py` from the store (37 min); priors by `write_database_priors.py` | described store, labelled keys | `pretrain.py`, `predict.py --pool`, probes | current |
| `pretraining-4a732d200b2c` | 1.1G | 5M pretraining cache, on-bit format (4,381,818) | same, `pretraining.pubchem_molecules` override | described store | short decoder pretrainings, `probe_pool_recalibration.py` | current for screens |
| `pretraining-4d3304373b54` | 304M | 1M pretraining cache (1,216,223) | same | described store | nothing since the decoder night | superseded |
| `gems-a` | 32G | GeMS-A as memory-mapped peaks: 41,951,922 spectra, manifest with source and clean settings | `prepare_gems.py` | `external/gems/GeMS_A.hdf5` | `pretrain_encoder.py` (`paths.gems`) | current |
| `gems-rand500k`, `gems-rand50k` | 385M, 39M | The same conversion of the two random subsets | `prepare_gems.py` | `external/gems/*rand*.hdf5` | early ELECTRA tests | superseded |
| `timstof-eval` | 1.1M | Test-like timsTOF set in competition format with a solution | `scripts/tools/build_timstof_eval.py` | `tims-bench/tims_subset.parquet`, structures and spectra caches | `just infer`, `just score`, board-like metric | current |
| `visible-test` | 2.4M | Visible test molecules with recovered solutions | `scripts/adhoc/build_visible_solution.py` | `raw/test.parquet`, spectra cache | rank-1 safety check | current |
| `visible-test-corrected` | 2.4M | The same with the electron-mass correction | `correct_electron_mass.py` (run `correct-visible-test`) | `visible-test` | visible-test check at hidden-test conditions | current |

### Bundles (`outputs/bundles`)

All eleven come from one checkpoint, `outputs/training/ft-gate-h/fold-0/checkpoints/last.ckpt`, exported at
`2227ec1` on 2026-11-10 by `just export`. They share `model.pt` by hard link (two files of 1.6G in total: the
exported one, and the `-full` one rewritten by `refresh_bundle_memory.py`), so the folder is 3.2G. All were built
against the old structures cache and none has retrieval rows.

| Bundle | Differs by | Status |
|---|---|---|
| `gate-scorer7-full` | Pre-ranker, linear scorer, bank refreshed with nothing held out; submitted 2026-11-11, **.293** | current submission |
| `gate-scorer7` | The same with fold 0 held out, for local evaluation | current evaluation |
| `gate-scorer6` | Pre-ranker with the MLP scorer | superseded |
| `gate-scorer4`, `gate-scorer4-full` | Larger scorer without the pre-ranker; the T4 timing run | superseded |
| `gate-scorer3`, `gate-scorer2`, `gate-scorer` | Earlier scorers; `gate-scorer2` was timed on T4 | superseded |
| `gate-retrieval` | Retrieval lists with a fixed ordering (`ordering.json`) | superseded |
| `opt-gate` | The plain export used for the T4 profile | superseded |
| `opt-gate-orig` | Symbolic links to `opt-gate` with an older `code/` | superseded |
| `predict-{orig,new,new2,fp16}.csv` | Submissions from the optimisation comparison | superseded |

### Kaggle datasets and staging (`outputs/kaggle`)

| Dataset (all private) | Local source | Staging | Used by | Status |
|---|---|---|---|---|
| `claverru/casmi-structure-pool` v1, 7.9 GB | `pretraining-da70167cce11`: graph files, gaps, hydrogens, four priors; no manifest | `retrieval-t4/pool` (hard links) | `casmi-inference-gate-scorer7`, the next submission | current; lacks retrieval rows |
| `claverru/casmi-gate-scorer7` v1, 1.6 GB | bundle `gate-scorer7-full` | `submission-gate-scorer7/dataset` | submission 1 (.293) | current |
| `claverru/casmi-train-spectra` v1, 2.0 GB | `spectra-9f0d26c510ae` | `retrieval-t4/spectra` (hard links) | the analogue search of `gate-scorer2/4`; `AnalogueIndex` no longer exists | superseded |
| `claverru/casmi-gate-scorer2`, `casmi-gate-scorer4` | bundles of the same names | `retrieval-t4/gate-scorer{2,4}` | timing kernel `casmi-retrieval-t4-timing` | superseded |
| `claverru/casmi-t4-profile` | bundle `opt-gate` with working-tree code | `t4-profile/dataset` | kernel `casmi-t4-inference-profile` | superseded |
| `claverru/casmi-novel-pool-probe` | files of the 5M cache | `novel-pool-probe/dataset` | kernels `casmi-novel-pool-probe`, `casmi-novel-pool-neighbours` | superseded |
| `claverru/casmi-pretraining-{smiles,15m,50m,55m,75m,125m}` and shard kernels | staged SMILES, code and wheels | only `external/pretraining-shards-125m/dataset` remains | the described store, merged | superseded |
| `claverru/casmi-speed-code` | `external/speed-verify` | the same | nothing | superseded |

Other items in `outputs/`: `backup-2026-11-05-before-refactor` (872K, a source copy; commit `4d0b485` is the
snapshot), `doc-snapshots` (20K), `kaggle-knee-datasets-to-delete.csv` (another competition's list), and
`analysis/database-membership` (3.2G of tables, of which `pool_provenance.parquet` 1.4G and
`pool_documentation.parquet` 0.3G are pipeline inputs). `outputs/training` (201G), `outputs/experiments` (14G) and
`outputs/profiling` (3.9G) are covered by [Run artifacts](../validation/run-artifacts.md), not by this plan.

## Design

### Registry

- **Where:** a new folder `docs/data/` with `INDEX.md` and `registry.md`, linked from `docs/INDEX.md` ("Checking what
  a data directory, bundle or Kaggle dataset is, what built it and whether it is current"). The "Data" section of
  [Run artifacts](../validation/run-artifacts.md) becomes a link to it, and the retention rule for data moves there.
- **Content:** the four tables above, one row per directory, bundle or dataset, with columns *Path or dataset*,
  *What*, *Source and licence*, *Built by (command)*, *Inputs*, *Read by*, *Status*. Kaggle rows add *Version and
  upload date* and *Local source*. Sizes and revisions are not copied in; they are in the manifests and `du`.
- **How it stays current:** two mechanisms, no generator.
  - One line in `AGENTS.md`: update the registry in the same change that adds, rebuilds, uploads, supersedes or
    deletes a data directory, bundle or Kaggle dataset.
  - `just data-check` fails when a directory under `data/external`, `data/prepared`, `outputs/bundles` or
    `outputs/kaggle` is not named in the registry, or a registry path does not exist.

### Cache versioning

One constant in `src/enveda_casmi/config.py`, beside `settings_hash`:

```python
RULE_VERSIONS = {"structures": 2, "described": 1, "pretraining": 1, "spectra": 2, "retrieval": 1}
```

A kind's version is raised in the same change that alters what its builder writes for the same settings. One line
in `AGENTS.md` states this. The hashes stay as they are, so every existing reference to `8b38dd6ea23b`,
`9f0d26c510ae` and `da70167cce11` stays valid.

| Property (`config.py`) | Name after | Today's directory becomes |
|---|---|---|
| `structures_dir` | `structures-v{structures}-{hash}` | `structures-v2-8b38dd6ea23b`; `-graph-only` is v1 |
| `described_dir` | `described-v{described}-{hash}` | `described-v1-8b38dd6ea23b` |
| `pretraining_dir` | `pretraining-v{described}.{pretraining}-{hash}` | `pretraining-v1.1-da70167cce11`, `-v1.1-4a732d200b2c` |
| `spectra_dir` | `spectra-v{spectra}-{hash}` | `spectra-v2-9f0d26c510ae`; `-before-gnps-fix` is v1 |
| `retrieval_dir` (new) | `retrieval-v{retrieval}-{hash of the structures and pretraining directory names}` | new |

Other code sites:

- `write_manifest` moves from `data/structures.py` to `provenance.py` and adds `kind`, `rule_version`, `inputs` (the
  names of the directories and source files read), `command` (`sys.argv`), `created`, and `git_dirty` beside
  `git_revision`. `prepare_gems.py` and `export.py` use it in place of their own JSON writes. The GeMS manifest
  records the spectra rule version, and bundle manifests record the structures directory name.
- `merge_pretraining_shards.py` and `stage_pretraining_shards.py` raise when `described` and `structures` versions
  differ, so new shards cannot mix rules in the store. Bringing the store to rule 2 means re-describing 125M SMILES
  (25-30 h of Kaggle CPU sessions); the data fixes plan leaves the decoder pool untouched, so this is not proposed.
- The builders' existing "manifest exists, skip" checks need no change: a raised version is a new name, and the
  build runs.
- No aliases or fallbacks. The one-time migration is a hand `mv` of six directories and adding `kind` and
  `rule_version` to their manifests. Rebuilding instead would cost about 40 min for the pool and minutes for the
  labelled caches, and is not needed.

### Pipeline inputs out of analysis scratch, and where retrieval rows live

One tool, `scripts/tools/build_retrieval.py`, owns one directory, `config.retrieval_dir`:

| File | Content | Replaces |
|---|---|---|
| `pool/keys.parquet` | Metric key, COCONUT flag and lowest CID per pool row, in pool order | `outputs/analysis/database-membership/pool_provenance.parquet` (`pool_provenance.py`) |
| `pool/{coconut,cids,substances,articles}.npy` | Pool priors | the four files in `pretraining-da70167cce11/` (`write_database_priors.py`, `documentation.py`) |
| `rows/` | Graphless retrieval rows: `structures.parquet`, masses, formulas, fingerprint gaps and their priors | `pretraining-da70167cce11/retrieval/` |
| `labelled/{coconut,cids,substances,articles}.npy` | Priors in labelled-structure order | the four files in the structures cache |
| `manifest.json` | `kind: retrieval`, the structures and pretraining directory names and row counts, source files with md5 | nothing today |

- `write_database_priors.py` and `build_retrieval_rows.py` are removed; the analysis scripts stay as the record of
  the [database-membership study](../research/encoder/database-membership.md) but nothing in the pipeline reads
  their outputs. Scratch for the decompressed PubChem tables stays under `TMPDIR`.
- The name hashes its inputs' directory names, so a new structures or pool version makes a new retrieval directory
  instead of reusing stale rows. This also fixes the row-order contract: the manifest names the pool it is aligned to.
- Readers: `RetrievalPool(pool, retrieval, ...)` takes both directories; `predict.py` gains `--retrieval`;
  `export.py` and `refresh_bundle_memory.py` copy priors from `retrieval_dir/labelled`; `fit_candidate_scorer.py`
  is unaffected; the probes that read priors (`probe_candidate_tables.py` and its chain) take the same directory.
- First population is by moving today's files (the running job's output and the pool priors), so no compute. The
  new tool is then verified once by building into a scratch name and comparing arrays. The key table step peaked at
  28 GB of RAM in `pool_provenance.py`; run it when no training is loading data.

### Kaggle mapping

- A Kaggle dataset is a flat copy of one local directory, with that directory's `manifest.json`. The registry row
  gives dataset, version, upload date and local source.

| Dataset | Local directory | Files |
|---|---|---|
| `claverru/casmi-structure-pool` (v2) | `pretraining-v1.1-da70167cce11` | graph codes, extras, counts, hydrogens, fingerprint gaps, manifest (6.9 GB) |
| `claverru/casmi-retrieval` (new) | `retrieval-v1-<hash>` | `pool/*.npy`, `rows/`, manifest; not `pool/keys.parquet` or `labelled/` (about 1 GB plus the rows) |
| `claverru/casmi-<bundle>` | `outputs/bundles/<bundle>` | the bundle without `inference.ipynb` |

- `inference.ipynb` reads every `manifest.json` under `/kaggle/input` and takes the one with `kind` `bundle`, `pool`
  and `retrieval`, replacing the two filename globs and the "leave the manifests out" rule.
- Staging stays in `outputs/kaggle/<purpose>/` with hard links. `data-check` compares each staged manifest with its
  source.

### `just data-check`

`scripts/tools/check_data.py`, reading names, JSON manifests, parquet metadata and `.npy` headers only (seconds, safe
beside training). For `configs/baseline.yaml` it reports:

1. **Missing:** a current cache directory or manifest that does not exist; a manifest whose `kind`, `rule_version`
   or settings differ from the config.
2. **Counts:** `model.memory_rows` against the spectra cache, `model.memory_structures` against the structures cache;
   pool priors against the pool's structure count; labelled priors against the structures count; rows priors
   against the rows table.
3. **Lineage:** the retrieval manifest's input names against the current structures and pretraining directories; a
   bundle whose recorded structures directory is not the current one; the GeMS manifest's clean settings and
   spectra rule version against the config; `described` behind `structures`.
4. **Provenance:** manifests with a null or dirty revision (warning).
5. **Registry:** unlisted directories and registry paths that do not exist (failure).
6. **Not current:** directories in `data/prepared` with a cache prefix that the config does not name, listed with
   sizes as pruning candidates (information).
7. **Staging:** a staged `manifest.json` that differs from its source, or staged files that are no longer hard links
   of the source files.

### Retention and pruning

- Nothing under `data/`, `outputs/bundles` or on Kaggle is deleted without your approval, per item.
- A superseded cache keeps its versioned name until it is deleted; hand-written suffixes are not used again.
- An artifact becomes a candidate when it is superseded and its replacement has been measured, or when a
  re-downloadable source has been converted. `data-check` lists the local candidates; the registry row is removed
  with the deletion and the reason is recorded in [Run artifacts](../validation/run-artifacts.md).
- Downloads behind backlog ideas are kept until the idea is closed.

## Deletion candidates (needs approval)

**Ready now, about 19 GB.** Nothing in the maintained path reads these.

| Item | Size | Why |
|---|---|---|
| `data/external/pretraining-shards-125m` | 7.7G | Merged into the store on 2026-11-07, as the earlier shard folders were; kernel outputs remain on Kaggle |
| Checkpoint tarballs: `frigid/ckpt/*.tar.gz` 2.5G, `duallgd/ckpt/*.tar.gz` 3.0G, `diffms/ckpt/*.tar.gz` 0.76G | 6.3G | Extracted copies sit beside them |
| `data/external/gems/GeMS_A1_DreaMS_rand{500k,50k}.hdf5` and `data/prepared/gems-rand{500k,50k}` | 2.7G | Test subsets; `gems-a` is the corpus |
| `data/prepared/spectra-9f0d26c510ae-timstof-before-gnps-fix` | 2.0G | Pre-fix spectra cache, unread since 2026-11-06 |
| `data/prepared/pretraining-4d3304373b54` | 304M | 1M cache; rebuilds from the store in about a minute |
| `data/prepared/structures-81bf221094c1` | 113M | 2,048-bit cache; only its 45 KB `novel_structures.parquet` is cited |
| Superseded bundles (`gate-retrieval`, `gate-scorer`, `-2`, `-3`, `-4`, `-4-full`, `-6`, `opt-gate`, `opt-gate-orig`, `predict-*.csv`) and staging `outputs/kaggle/{retrieval-t4/{spectra,gate-scorer2,gate-scorer4},t4-profile/dataset}` | about 50M | Hard links; removes clutter, not disk |
| `data/external/speed-verify`, `outputs/backup-2026-11-05-before-refactor`, `outputs/doc-snapshots`, `outputs/kaggle-knee-datasets-to-delete.csv` | 1.2M | Unreferenced; the backup is commit `4d0b485` |

**Behind a condition, about 30 GB.**

| Item | Size | Condition |
|---|---|---|
| `data/external/gems/GeMS_A.hdf5` | 23G | Converted to `gems-a`. Keep if the spectra rule may change before the deadline (re-download is 23 GB) |
| `outputs/analysis/database-membership/*.parquet` | 3.2G | After step 4 moves the pipeline inputs and the new tool is verified |
| `data/external/tims-bench/all_sorted_library_spectra.parquet` | 2.2G | If the timsTOF set will not be rebuilt from the full library; only `tims_subset.parquet` is read |
| `data/external/{duallgd,diffms,reference}` without the tarballs | 1.5G | When their backlog ideas are closed |
| `data/prepared/structures-8b38dd6ea23b-graph-only` | 220M | After A1-A4 of the [data fixes plan](data-fixes.md) are measured and accepted |

**Kaggle, remote.** `casmi-train-spectra`, `casmi-gate-scorer2`, `casmi-gate-scorer4`, `casmi-t4-profile`,
`casmi-novel-pool-probe`, `casmi-speed-code` and the `casmi-pretraining-*` shard datasets are superseded. The shard
kernels' outputs are the only remaining copy of the per-shard descriptions once the local shards go; the described
store holds the merged result.

## Sequence

| # | Step | Cost | Risk to running work |
|---|---|---|---|
| 1 | Write `docs/data/registry.md` and its indexes from the inventory; add the `AGENTS.md` line | Docs only | None |
| 2 | Commit the working tree (your call) | Minutes | None |
| 3 | Wait for `build_retrieval_rows` and `chain-a2.sh` to finish, and for nothing to be queued | Waiting | This is the gate for steps 4 and 5 |
| 4 | Versioned names: `RULE_VERSIONS`, the four properties, `write_manifest` in `provenance.py`, the two shard-tool guards; `mv` six directories and stamp their manifests; update `probe_pool_recalibration.py`'s hard-coded name | About an hour of code; no compute | A job that resolves a cache path after the `mv` fails. Do it only with no training, chain or pretraining resume running or queued |
| 5 | Retrieval cache: `retrieval_dir`, `build_retrieval.py`, readers (`RetrievalPool`, `predict.py`, `export.py`, `refresh_bundle_memory.py`, the probes); move today's files in; remove the two old tools | Half a day of code; no compute | Same as step 4; do both in one idle window |
| 6 | Verify the new tool once into a scratch name and compare arrays | About one `build_retrieval_rows` run on CPU; 28 GB of RAM for the key table | CPU and RAM only; run at `nice 19` beside training, not beside another data build |
| 7 | `check_data.py` and `just data-check`; run it | About two hours of code; seconds to run | None |
| 8 | Notebook discovery by manifest `kind`; refresh the submission bundle; upload `casmi-retrieval` and pool v2 | About 8 GB of upload; a CPU notebook run to confirm the mounts | None locally. Needed before the next submission, which needs the retrieval rows uploaded in any case |
| 9 | Delete the approved candidates; update the registry and Run artifacts | Minutes | None for the "ready now" list |
