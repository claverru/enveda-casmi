# Review 3 of fix pass 3

Scope: `git diff b9b0570 143b9ce` (pass 3) and a sweep of `git diff 926ec88 HEAD`. Read-only.

Checks run:
- `ruff check` passes on all 56 changed Python files; no file is less formatted than at 926ec88; `py_compile` passes; all 56 changed modules import from the fix tree (CPU, bytecode outside the tree).
- Small Polars reads on the live tables (roles-v2, bench suites, bench-ood-keys, the ranker roots' `molecules.parquet`, the suites' `partners.npy`, `decoder-clean-fold0-cache/ood_meta.parquet`, every annotation manifest), about 3,000 RDKit canonicalisations, 120 rows of the labelled fingerprint store. Nothing on the GPU; no chain was running.
- Each number is *measured* (counted on the live data with the fix tree's code) or *read* (from code only).
- The live tree equals 926ec88 on every file the batch touches (*measured*), so the batch applies cleanly.

## Status of the review-2 defects

| # | Item | Status |
|---|---|---|
| 1 | 18, strict GLACIER read | Rule fixed, one caller broken: defect 1. `seen_keys` on fold 0 returns the same 272,191 keys as 926ec88's; strict molecules outside MassSpecGym training are 86 (reframe), 116 (bench-multims2), 257 (massbank-2026-np + casmi2022), as at 926ec88 (*measured*, before the list filter). The stored fold-0 read of `glacier-roles` by the 926ec88 code has finite strict values on all three suites (.681 / .583 / .552), so with the same seen set fold 0 is never NaN and stored baseline strict reads stay comparable. Fold 1: reframe 0 (NaN), 85, 256 (*measured*) |
| 2 | 10, water-loss annotation | Kept by decision. See merge preconditions |
| 3 | 44, rolled partners | Fixed. On bench-multims2 / bench-ext / bench-ead the 299 / 254 / 235 stuck molecules are permuted among themselves, none keeps itself, none shares a metric key with its partner, highest Tanimoto .677 / .681 / .671, same result on a second call, other molecules untouched (*measured*). The `radius=2`, `BITS` literals equal `configs/baseline.yaml` (2, 4096) and reproduce the stored labelled fingerprints the training-time rule reads, 120 of 120 rows (*measured*) |
| 4 | 18, `profile_glacier_step.py` | Fixed. `None` instead of the prescribed `False`; both are falsy at every use (`finetune_glacier.py:580,586,730`) (*read*) |
| 5 | 4, fold-1 chain | Outside the tree, unchanged. Still to patch if that chain is restarted |
| 6 | 4, encoder OOD mask | Fixed. Fold 0: bench-multims2 741 → 556, reframe-timstof 503, massbank-2026-np 131; no SMILES gives a null key (*measured*). None of the 1,190 kept molecules is a multiplex side-source training structure, so the labelled-only filter loses nothing (*measured*) |
| 7 | 3 and 20, ranker `--exclude-keys` | Fixed. The set grows from 1,499 to 1,728 keys; `fold0-clean-ret/holdout` and `fold0-clean-e2e/holdout` drop 2,163 molecules instead of 1,989 (the 174); both e180 `--add-root` sets drop 0 under either rule (*measured*). No multiplex-source structure has raw keys (*measured*), so the labelled filter is complete |
| 8 | 9, calibration edit | Fixed. `fit_mist_calibration.py` equals 926ec88 |

## Defects

Four defects. Defect 1 blocks the batch; 2 to 4 do not.

### 1. Item 18 — `read_glacier_ood.py` passes its arguments one position off and raises
`scripts/adhoc/read_glacier_ood.py:78-87`, against `src/enveda_casmi/evaluation/glacier_ood.py:194-206`.

Pass 3 put `v14_held_out` back as the fifth parameter of `GlacierOODEvaluator.__init__` and left this call positional. `self.e180_molecules` (600) now lands in `v14_held_out`, `seed` in `e180_molecules`, `batch` in `seed`, `workers` in `batch`. `seen_keys` then calls `pl.read_parquet(600, ...)`, which raises `TypeError: argument 'sources': Object does not have a .read() method` (*measured*). Every run of the script fails at the evaluator, before any read, including the calls in the three GLACIER chain scripts (`glacier-clean-chain.py:174,217`, `glacier-frag-chain.py:231`, `glacier-fragsched-chain.py:231`). The other three call sites use keywords and are right.

Fix:

```python
        evaluator = GlacierOODEvaluator(
            fold_roles(load_config(self.config), self.fold),
            self.pack,
            self.prepared_root,
            self.e180_root,
            e180_molecules=self.e180_molecules,
            seed=self.seed,
            batch=self.batch,
            workers=self.workers,
        )
```

### 2. Item 46 — `build_joint_annotations.py --shortlist` does not check the cache it reads tokens from, and a refusal leaves an empty output folder
`scripts/adhoc/build_joint_annotations.py:237,255-257`.

- With `--shortlist`, only the shortlist's manifest is checked. The truth tokens still come from `--annotations`, indexed by the shortlist's `cache_position` (`annotate_chunk`, `:206-215`). A shortlist built on multiplex-v2 with an `--annotations` cache built on multiplex-v1 (`annotations-64-roles` stays on disk) passes the guard and copies tokens of other spectra: item 46 again, on this path (*read*).
- `cli.output.mkdir(parents=True, exist_ok=False)` at `:237` runs before either guard, so a refused build leaves an empty folder and the corrected rerun fails with `FileExistsError`.

Fix: check both folders in `run` before the folder is created, and drop the two later calls (`:90-92`, `:255-257`):

```python
    config, state = encoder_config(cli.encoder)
    for folder in (cli.annotations, cli.shortlist):
        if folder is not None:
            require_inputs(
                folder, config.spectra_dir, config.roles_dir, config.multiplex_dir
            )
    cli.output.mkdir(parents=True, exist_ok=False)
```

### 3. Pass 3 commits 12 bytecode files
`scripts/adhoc/__pycache__/` (9 files), `src/enveda_casmi/__pycache__/provenance.cpython-313.pyc`, `src/enveda_casmi/evaluation/__pycache__/` (2 files), all added in 143b9ce by its `py_compile` run. The fix tree has no `.gitignore`; the live one ignores `__pycache__/`.

Fix: `git rm -r --cached scripts/adhoc/__pycache__ src/enveda_casmi/__pycache__ src/enveda_casmi/evaluation/__pycache__`, and apply the batch to the live tree from `git diff 926ec88 HEAD -- . ':!*.pyc' ':!.review'`.

### 4. Item 10 — no version key separates annotation caches built before and after the water-loss change
`src/enveda_casmi/config.py:28-37`, `src/enveda_casmi/provenance.py:60-67`.

Item 10 changes what `build_mist_annotations.py` and `build_joint_annotations.py` write for the same settings. Both kinds are unregistered (`rule_version` is null in all 17 manifests on disk), and `require_inputs` compares folder names only. Today every annotation cache on disk is refused anyway: the one roles-era MIST cache was built on roles-v1 / multiplex-v1, and none of the 10 joint caches records a roles input (*measured*). A cache built by the live code on roles-v2 / multiplex-v2 before the merge would pass the guard with the old tokens; the only chain script found that would write one is `fold1-upstream.sh` (its `annotations-64-roles-fold1` does not exist yet).

Fix: register both kinds and refuse on the version.
- `config.py`: add `"mist-annotations": 2` and `"joint-annotations": 2` to `RULE_VERSIONS` (`write_manifest` then records them; `check_data.py` reads a fixed list of kinds and is unaffected).
- `provenance.require_inputs`, after `manifest` is read:

```python
    if manifest["rule_version"] != RULE_VERSIONS.get(manifest["kind"]):
        raise ValueError(
            f"{directory} was built under rule version {manifest['rule_version']}"
        )
```

No registered kind needs a bump: `fold_roles` gives the same role column as the live code on folds 0 to 4 (*measured*), and review-2's counts for items 32, 38 and 39 stand.

## Checks that passed

- `require_inputs` compares the right things. Manifest inputs are absolute paths for the config folders and relative ones for run folders; the guard compares base names, which carry the rule version and settings hash (`spectra-v3-9f0d26c510ae`, `roles-v2-b3578b55c159`, `multiplex-v2-e76d05f6bc97`), so it is independent of the data root and cannot confuse two versions. `build_mist_annotations.py` already records spectra, structures, roles and multiplex, and `build_joint_annotations.py` now records roles, so freshly built caches pass all three guards (*read*). In `train_joint_pipeline.py` and `finetune_mist.py` the guard runs before the output folder is made.
- Ranker `--config`: only read when `--exclude-keys` is given, so chains and kernels without it are unaffected; no module imports `train_crossencoder`; `options.json` is not read back by any code. The set is built once and passed to the main, `--add-root` and `--extra-root` pools. It changes training pools only, so there is no train / inference skew.
- Encoder OOD mask cost: `_load_suites` runs once per evaluator (`encoder_ood.py:87`; one evaluator per training callback and per `OODRead`), not per evaluation. The added canonicalisation took 33 s at nice 19, 27 s of it on the 131 massbank-2026-np molecules (*measured*).
- Encoder OOD after the mask: fold 0 loses bench-multims2 molecules for the first time (the pass-2 id mask dropped none of the 741, *measured*). Every per-molecule array (`positions`, `fingerprints`, `formulas`, `valid`, `reframe_place`, `w1_indices`) is built from the filtered `meta`, spectra are joined to the kept molecules before `spectrum_arrays`, and the one per-suite array (`banned`) is indexed by `suite_idx`, assigned before the filter (*read*, `encoder_ood.py:103-187,189-292,367-482`).
- `train_joint_pipeline.py --epoch-validation` on fold 0: all 587 molecules of `decoder-clean-fold0-cache/ood_meta.parquet` are still in the masked suites (*measured*), so `OODRead` does not raise.
- `distinct_partners` costs 2.5 s, 28.7 s and 2.0 s per `score` call on the three suites (*measured*).
- Whole-diff sweep: no stale caller of a changed signature other than defect 1; the removed names (`rolled_partners`, `glacier_ood.ROLES`) have no user; no pass-3 file is on a kernel path. Review-2's kernel reads stand: `predict_ranker.py` is unchanged, item 2 removes a skew (the kernel writes `deriv_rank` only for `derivatives` rankers), item 38 touches dimer adducts only, which are not test adducts.

## Merge preconditions (decisions already taken, not defects)

- Item 10: a kernel or `export_joint.py` bundle built from the merged tree with today's MIST or joint weights is skewed for `[M-H2O+H]+`, `[M-2H2O+H]+` and `[M-H2O-H]-`. Submissions use the pre-merge code snapshot until MIST and the joint are retrained.
- Item 46: after the merge `finetune_mist.py`, `build_joint_annotations.py` and `train_joint_pipeline.py` refuse every annotation cache on disk. Rebuild order: MIST annotations, MIST, joint annotations, joint.
- Encoder OOD reads on fold 0 change population (bench-multims2 741 → 556): re-read the reference encoder once before comparing new runs. Rolled cohort files (`*-rolled_true.parquet`) need rescoring, as review-2 said.
- Rankers trained before the merge with `--exclude-keys` saw the 174 structures; a cooldown from such a checkpoint keeps them.
- Folds 1 to 4: strict GLACIER reframe is NaN, the fold-1 encoder chain needs review-2's defect 5 patch, and `--epoch-validation` needs a per-fold cache.
- Item 11 (stores with `m/z <= 0` peaks) and item 12 (a `timstof-heldout` rebuild needs the roles bump) are unchanged from review-2.
