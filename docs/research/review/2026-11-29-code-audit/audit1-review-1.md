# Review 1 of fix pass 1

Scope: `git diff 926ec88 HEAD` (49a9ede, f93c8a2). Read-only. `ruff check` and a syntax parse pass on all 50 changed files. Data facts below come from the live repository's prepared tables (roles-v2, bench suites, multiplex-v2, timstof-heldout) and the Multiplex MGFs.

## Defects

### 1. Item 44 — rolled partners are the identity for most benchmark molecules
`scripts/adhoc/score_ood_benchmarks.py:290-293` (removed `cache.partners = rolled_partners(cache.size)`).

The cache's `partners.npy` only rolls molecules with `structure >= 0` (`scripts/adhoc/build_crossencoder_caches.py:178-185`); every other molecule keeps itself as partner. In the suites this script scores, that is 254 of 804 (bench-ext), 299 of 741 (bench-multims2) and 235 of 573 (bench-ead) molecules. Among the molecules `P1_tr` / `P1_all` are read on (`~massspecgym_train`): 254 of 627, 299 of 358, 235 of 280. For them `rolled_true` now scores the molecule's own query, so P1 is mostly the normal MRR. The removed ad-hoc permutation had no fixed points; the fix is worse than the finding.

Fix: in `Score.cli_cmd`, after `cache.open()`, roll the fixed points among themselves with the cache's own rule, keeping stored partners elsewhere:

```python
stuck = np.flatnonzero(cache.partners == np.arange(cache.size))
if len(stuck) > 1:
    partners = cache.partners.copy()
    partners[stuck] = stuck[roll_partners(bits[stuck], keys[stuck], ROLLED_SEED)]
    cache.partners = partners
```

with `keys = cache.molecules["metric_key"].to_numpy()` and `bits` the molecules' truth fingerprints computed from `cache.molecules["smiles"]` (`canonical_molecule` + `packed_fingerprint`, as `evaluation/encoder_ood.py:163-176` does). The structures table cannot supply them: 46 / 325 / 212 truths are absent from `structures.parquet`. Restore `ROLLED_SEED`. Alternatively fix the builder to roll all members and rebuild `partners.npy` in the three suites.

### 2. Item 12 — the rebuilt set drops 4 molecules, renames the rest and changes the roles builder's input
`scripts/tools/build_timstof_heldout.py:94-105` (filter) and `:117` (`molecule_id` from a dense rank after the filter).

On the current set the 15 ppm filter removes 38 of 1,112 spectra and leaves `h_113`, `h_172`, `h_255`, `h_303` with none. Consequences of a rebuild:
- `molecule_id` is ranked after the filter, so every molecule after `h_113` gets a new id. Stored reads keyed by `h_*` (`outputs/experiments/np-replay/heldout/reciprocal-ranks.parquet`: 332 rows, `molecule_id` `h_1`...) then join to the wrong molecules without an error.
- `scripts/tools/build_roles.py:115` reads `timstof-heldout/molecules.parquet` for `heldout_332`, which pins `inner_fold` and so `read` / `read_order`. A later roles rebuild writes a different table under the same `roles-v2-<hash>` name. The claim "item 12 needs no bump because the set is unregistered" misses this: the set is an input of the registered `roles` kind.

Fix:
- Assign `molecule_id` before the tolerance filter (`.with_columns(molecule_id=pl.format("h_{}", pl.col("structure").rank("dense")))` ahead of line 94) so surviving ids keep their names.
- Rebuild `timstof-heldout` only in the change that rebuilds roles with a raised `RULE_VERSIONS["roles"]` (item 24 needs that rebuild anyway). Until then keep the existing set. Keeping all 332 molecules in `molecules.parquet` while filtering only `test.parquet` would spare the roles input, but leaves four molecules without spectra; I did not check that every consumer of the set accepts that (a pack built on it would raise at `crossencoder/queries.py:137-138`).

### 3. Item 18 — `train_glacier_clean.py` still reads strict flags against fold 0
`scripts/adhoc/train_glacier_clean.py:161`, `:314`, `:580` build `GlacierOODEvaluator(batch=..., workers=...)` with the default `ROLES` path and `V14_HELD_OUT`, although the script has `--fold` (`:63`) and trains on `fold_roles(config, cli.fold)` (`:208`). On folds 1-4 its `ood/strict/*` reads are still wrong. `scripts/adhoc/read_glacier_ood.py:75` has the same fixed defaults. Only `finetune_glacier.py` was wired.

Fix: with the fold's role table the held-out anti-join in `seen_keys` adds nothing (the `held_out.parquet` that `finetune_glacier.py` passes is exactly that fold's hold-out, so both branches give the training role). Make `seen_keys(roles: pl.DataFrame)` return the training-role blocks only, drop `V14_HELD_OUT`, `ROLES` and the `v14_held_out` parameter from `evaluation/glacier_ood.py`, and pass `fold_roles(load_config(cli.config), cli.fold)` at the three `train_glacier_clean.py` sites, in `finetune_glacier.py:951` and in `read_glacier_ood.py` (replace `--roles` / `--v14-held-out` by `--config` / `--fold`). This also removes the fold-0 mismatch the fix introduced between `finetune_glacier.py` reads (own hold-out) and `read_glacier_ood.py` reads (v14 hold-out) of the same checkpoint.

### 4. Item 10 — new annotation rule against weights and caches trained on the old one
`src/enveda_casmi/mist/annotation.py:47-51`, `:106-110`.

`annotate` runs at inference (`modular/fingerprints.py:160`, `:214`, `inference/mist_features.py:115`) and at cache build (`build_mist_annotations.py`, `build_joint_annotations.py`, `label_gems_mist.py`). After the change, every existing MIST and joint checkpoint, and the joint-annotation cache that `train_joint_pipeline.py` trains from, carry the old tokens (fragment + H2O) for `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`, while inference produces the new ones. Nothing detects it: the caches are unregistered and the checkpoints carry no annotation mark. A kernel built from this tree with current weights feeds MIST tokens it was not trained on for those three adducts.

Fix: take item 10 out of this batch and land it in the change that rebuilds the three annotation caches and retrains MIST and the joint (the planned final joint). No other code change needed.

### 5. Item 9 — same dimer shift left in the standalone decoder fine-tune
`scripts/adhoc/finetune_decoder_standalone.py:211`: `(pl.col("neutral_mass") + pl.col("precursor_shift").cast(pl.Float64)).median()` over `all_rows`, which are `role_rows` training rows and so include `[2M+H]+`, `[2M+Na]+`, `[2M-H]-`.

Fix: divide the shift by the adduct multiplicity there as in `data/dataset.py:406-411`, e.g. `pl.col("neutral_mass") + pl.col("precursor_shift").cast(pl.Float64) / pl.col("adduct_id").replace_strict({index: MULTIPLES[name] for index, name in enumerate(ADDUCTS)}, default=1, return_dtype=pl.Float64)`. `fit_mist_calibration.py:155` has the same expression but only sees validation rows (test adducts), so it is unaffected.

### 6. Item 31 — `mist_fragments` assigns slots before the adduct filter
`src/enveda_casmi/modular/fingerprints.py:200-205`: `slots` is computed over all spectra of a molecule, then non-test adducts are dropped. A molecule whose first spectra are non-test adducts gets gapped slot ids, or no fragment rows at all when four of them come first, while training always sees slots 0..n-1.

Fix: filter first: `by_molecule = by_molecule[np.isin(spectra.adducts[by_molecule], TEST_ADDUCT_IDS)]` right after the `argsort` (line 197), then compute `owners`, `starts`, `slots` and drop the `np.isin` term from `kept`. No effect on current callers: `joint_novo.py`, `sample_crossencoder_novo.py` and `train_joint_pipeline.py` pass `group_spectra` output (already filtered), and `evaluate_joint_pipeline.py` and `sample_joint_novo_lists.py` pass validation rows (test adducts only). Low priority.

### 7. Item 4 — on folds 1-4 the reframe reads have no molecules
`src/enveda_casmi/evaluation/encoder_ood.py:107-109`.

Fold 0 is unchanged (checked: no molecule of the three suites has a training-role structure there). On folds 1-4 all 503 reframe-timstof and 442 bench-multims2 molecules are training (all pinned to `hash_fold` 0), so the read keeps 430 of 1,375 molecules and `ood/reframe_w0_mrr`, `ood/reframe_w0_cross_mrr`, `ood/reframe_w1_hit100` and `ood/reframe_timstof_*` are means of empty arrays: NaN in the log line and `ood-reads.jsonl`, with `ood/score` on a different population than fold 0. Traced by reading (`clean_peaks`, the reference and candidate loaders and `reframe_w0` / `reframe_w1` all accept an empty subset); not run.

Fix: leave the mask, and in `evaluate` emit the reframe keys and the per-subset keys only when the subset has molecules (skip `reframe_w0` / `reframe_w1` when `self.reframe_structures` is empty); the callback's print must then use `.get(..., float("nan"))` or drop the three reframe fields.

### 8. Item 13 — reflected donors can be the spectrum itself
`src/enveda_casmi/training/encoder_pretraining.py:63-66`: reflecting about rank 0 or `size - 1` maps `rank r, step 2r` back to `r`. With window 8 and batch 512 that is about 0.5 spectra per batch (ranks 1-4 at each edge, probability 1/16 each); `distinct` then blocks every replacement in that spectrum.

Fix: go the other way instead of reflecting:

```python
place = rank + steps * signs
outside = (place < 0) | (place >= size)
place = torch.where(outside, rank - steps * signs, place)
return order[place.clamp(0, size - 1)]
```

### 9. Item 16 — formatting-only churn in `score_ood_benchmarks.py`
Revert these hunks (`ruff format` output on lines the fix did not touch): the added blank line before `COHORT_13` (`:33`), the re-wrapped `name` and `tokens` fields (`:252-254`, `:266-268`), `base_cols | {...}` (`:363-364`), the `print_report(...)` call (`:374-376`), and `metrics[name] = {...}` plus the `include_ead` condition (`:389-393`). No other file has formatting-only edits.

No further defects.

## Checks that passed

- RULE_VERSIONS: no bump is needed for the code as committed. Directory names use only `structures`, `described`, `spectra`, `pretraining`, `retrieval`, `roles`, `multiplex` (`config.py:194-248`); manifests add `member-names`.
  - Items 1, 9, 10, 11 touch no builder of those kinds.
  - Item 12: see defect 2 (indirect, through the roles input, once the set is rebuilt).
  - Item 39 and item 32 (`build_multiplex_training.records`, not in the fixer's list): no output change. The fixer's check (no null `isomers` in roles-v2) does not prove it, since `max` hides nulls in mixed groups; the MGFs do: all 270,901 records carry `known isomers:` and `PEPMASS=`, and multiplex-v2 has no row with `count == 0`. The fixed-point loops in `without_key_conflicts` and `fold_roles` return the same tables wherever the old single pass did not raise.
  - Item 41 only guards a crash.
- Skip of 24 holds for this batch (GPU nearest-neighbour pass, roles rebuild, bump). It is not harmless: `crossencoder/training.py:262`, `glacier/list_read.py:167` and `evaluation/metrics.py:13` filter on `novel`, so novel and board-like reads are empty on folds 1-4. Record it in `docs/backlog/untried-ideas.md` as a blocker for fold 1-4 work.
- Skip of 42 holds: evaluation-only duplicate forward, no effect on values.
- Item 38: correct but without effect on current outputs. Query losses are `target - mz >= -47 Da` for test adducts, so bank bins below -100 Da were never looked up. The "analogue-match tables are stale" note in the fix report is wrong; no rebuild is needed.
- Items 1, 2, 3, 5, 6, 7, 8, 11, 14, 15, 17, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 33, 34, 35, 36, 37, 40, 43, 45 and the rest of 16, 18, 31, 44: the change fixes the finding, callers are updated, shapes and dtypes hold, and training and `predict_ranker.py` / `joint_novo.py` read the same code paths.
  - Items 15 and 30: checked by reading only; the Triton kernels were not compiled or run.
  - Item 7: the only other reader of `eligible(0, ...)` outside evaluation is `crossencoder/references.py:245`, a per-molecule diagnostic table, not an indexed store.
  - Item 14: no config under `configs/`, `outputs/kaggle`, `outputs/bundles` or `outputs/experiments` sets `precision: 16-mixed`, so the narrowed Literal breaks no existing bundle.
  - Item 28: `roles-v1-*` and `multiplex-v1-*` now show as `INFO not current`, not as failures.
  - Item 2: `--exclude derivatives` now also drops derivative-only candidates (the flag passes through `channel_enabled`), the same in training and in the kernel.
  - Item 21 changes logits of existing `--exclude match` checkpoints (they trained with the base term in the score).
  - Item 34 makes the ranker's de novo lists match `joint_novo.py`; packs sampled before it are without fragment tokens.
