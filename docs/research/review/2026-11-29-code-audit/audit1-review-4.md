# Review 4 of fix pass 4, and merge verdict for the batch

Scope: `git diff 143b9ce a91c3b9` (pass 4) and a last sweep of `git diff 926ec88 a91c3b9`. Read-only.

Checks run:
- `ruff check`, `ruff format --check` on exports of 926ec88 and a91c3b9 (`--no-cache`); syntax parse and import of all 56 changed modules from the a91c3b9 export (CPU, no bytecode written).
- `require_inputs` called on the 17 annotation manifests on disk and on six synthetic manifests; `inspect.signature(...).bind` on the `read_glacier_ood.py` call.
- Small Polars reads: adduct counts of `data/raw/test.parquet`, of the `timstof-heldout`, `timstof-eval`, `e180-replay` and `bench-ext` test tables, and of `annotations-64-roles`, `joint-annotations-64-clean-fold0` and `annotations-simulated-coconut`.
- `git apply --check` of the batch on the live tree (exit 0). Nothing on the GPU; no job was running at 12:48 (GPU at 6%, no Python process).
- Each number is *measured* or *read* (from code only).

## 1. Status of the review-3 defects

| # | Item | Status |
|---|---|---|
| 1 | 18, `read_glacier_ood.py` positional arguments | Fixed. The call binds `roles, pack, prepared_root, e180_root` by position and `e180_molecules, seed, batch, workers` by keyword against `GlacierOODEvaluator.__init__` (`glacier_ood.py:194-205`); `v14_held_out` keeps its default (*measured* with `signature.bind`). The other four construction sites (`train_glacier_clean.py:168,323,591`, `finetune_glacier.py:951`) are right. No live chain passes the removed `--roles` / `--v14-held-out` flags (*measured*, grep of `outputs/training/logs`) |
| 2 | 46, `build_joint_annotations.py --shortlist` | Fixed as prescribed. `run` checks `--annotations` and `--shortlist` at `:234-238`, before `mkdir` at `:239`; the two later calls are gone; nothing reads either folder before the guard. The script's own manifest records spectra, roles and multiplex (`:311-317`), so a fresh build passes as a later `--shortlist` |
| 3 | 12 committed bytecode files | Fixed. 0 tracked `.pyc` at a91c3b9; `git diff 926ec88 a91c3b9` contains none. See merge mechanics for the new `.gitignore` |
| 4 | 10, no version key on annotation caches | Fixed. See section 2 |

## 2. Rule-version check

Correct, and consistent with the other kinds.
- `config.py:37-38` registers `mist-annotations` and `joint-annotations` at 2. `write_manifest` records `RULE_VERSIONS.get(kind)` (`provenance.py:47`) and both builders pass their `KIND` without an override (`build_mist_annotations.py:230,298`, `build_joint_annotations.py:307`), so new manifests carry 2. This follows the AGENTS.md rule (the builder's output changed for the same settings, the entry was raised in the same change).
- `require_inputs` (`provenance.py:60-72`) refuses when the manifest's `rule_version` differs from the current version of the manifest's kind. Registered folder kinds carry the version in the folder name; these two live in free `--output` folders, so a check at read time is the equivalent.
- *Measured:* all 17 annotation manifests on disk are refused (version null). Synthetic manifests: version 2 with the three inputs passes; null and 1 are refused; version 2 without the roles input is refused; an unregistered kind with null version passes (None equals None).
- Nothing iterates `RULE_VERSIONS`; `check_data.py` reads a fixed list of kinds and `config.py` indexes by name (*read*). No registered kind needs a bump.
- Latent, unreachable today: called on a `pretraining` folder the check would refuse wrongly (its manifest stores the string `1.1`, `structures.py:508`). No caller passes one.

Readers (*read*, all `annotate` callers and every script with an annotation-folder option):

| Cache | Reader | Through the check |
|---|---|---|
| mist-annotations | `finetune_mist.py --annotations` | yes, `:778` |
| mist-annotations | `build_joint_annotations.py --annotations` (truth tokens in `annotate_chunk`) | yes, `:234-238` |
| mist-annotations | `finetune_mist.py --simulated` (`:792-796`, tokens loaded at `:386`) | no; harmless, see below |
| mist-annotations | `build_bit_radii.py`, `build_mist_decoys.py` | no; they read `rows.parquet` structure ids only, no tokens |
| joint-annotations | `train_joint_pipeline.py --annotations` (`JointDataset` loads from the folder `training_rows` checked) | yes, `:389` |
| joint-annotations | `build_joint_annotations.py --shortlist` | yes, `:234-238` |

`--simulated` is not a defect: the one such cache (`annotations-simulated-coconut`) holds 832,406 `[M+H]+` and 832,406 `[M-H]-` rows and no water-loss adduct (*measured*), so its tokens are the same under both rules; it carries its own structures and fingerprints, so item 46 does not apply; `simulate_glacier_pool.py` is no longer in the tree, so a guard would only make the path unusable.

## 3. The six ruff errors

All six are in 926ec88 too, in three files the batch does not touch (*measured*, identical output on both exports):
- `scripts/adhoc/build_topology_targets.py:103` SIM117
- `scripts/adhoc/finetune_iceberg_gen.py:4` F401, `:120` I001
- `scripts/adhoc/magma_labels_kernel.py:200,259,420` BLE001

None was introduced by the passes. `ruff format --check` flags the same 24 files on both exports, so no file became less formatted.

## 4. Whole-diff sweep

No further defects.

- Callers and imports: all 56 changed modules import from the a91c3b9 export. Changed signatures (`GlacierOODEvaluator`, `FinetuneModule`, `banned_rows` / `ban_pool`, `Encoded`, `training_set`, `mixed_plan`, `fused_top_scores`, `refresh_memory`, `blend_settings`) have no stale caller. Removed names (`rolled_partners`, `glacier_ood.ROLES`) have no user.
- Kernel paths:
  - `predict_ranker.py`, `inference/ranker_iceberg.py`, `inference/mist_features.py`: unchanged.
  - `joint_novo.py`: with no `--mist-weight` the weight is `blend.json`'s, else .5, as before (`queries.MIST_WEIGHT` is .5).
  - `store.py` derivative gates and `model.py` `centred`: the same code in training and in the kernel.
  - `library_shield.py`: `dir_gap` is taken against the next distinct metric key (`:169-191`), null second hit gives the full score, so single hits still promote.
  - GLACIER / ICEBERG `m/z > 0` masks: applied in training and inference alike; only negative-shift adducts are touched.
  - `mist/model.py` `COUNTS`: non-persistent buffer, same frequencies, old checkpoints load.
  - `modular/joint.py` `cross_own`: read from the saved config, else from the weights; old exports load.
  - `refresh_memory`: the restore is the same `encoder.train(was_training)` the joint trainer did itself; the Lightning hook runs with the model already in eval.
- Item 10 dose. The three water-loss adducts are test adducts (`docs/metadata/competition.md:48-49`), and the hidden test is timsTOF. Share of molecules with at least one water-loss spectrum (*measured*):

  | Set | Spectra | Molecules |
  |---|---|---|
  | `e180-replay` | 4,292 of 7,206 (59.6%) | 1,158 of 1,954 (59.3%) |
  | `timstof-eval` | 138 of 867 (15.9%) | 39 of 158 (24.7%) |
  | `timstof-heldout` | 39 of 1,112 (3.5%) | 25 of 332 (7.5%) |
  | `bench-ext` | 5 of 2,026 (0.2%) | 5 of 804 (0.6%) |
  | visible `test.parquet` (not a sample of the hidden set) | 0 of 1,213 | 0 of 400 |
  | MIST training cache `annotations-64-roles` | 20,212 of 1,555,651 rows (1.3%) | 4,555 of 219,877 structures |

  So the tokens today's MIST and joint weights were trained on are rare in training and common in timsTOF queries. After the merge, `modular/fingerprints.py:160,213` and `inference/mist_features.py:115` feed those weights the new tokens on up to 59% of molecules of the timsTOF sets. Review-3's precondition stands and is material: it is not a small-dose risk like item 11.
- Leftover churn: one cosmetic line. `scripts/tools/build_timstof_heldout.py:46` is a 151-character description line where the rest is wrapped at 88. Fix: split it into
  `"hidden test is, precursors within the adduct tolerance of the molecule's mass; "` and `"molecules.parquet keeps the library and metric key so replays "`. Non-blocking.

## Carried risks, not defects

- `build_joint_annotations.py --shortlist`: `cache_position` of the shortlist indexes the `--annotations` cache passed now. Two MIST caches on the same tables but with a different `--fold` or `--limit` both pass the guard and misalign. If wanted, in the shortlist branch compare `rows.parquet`'s (`cache_position`, `row`) pairs with the cache's (`position`, `row`) and raise on any anti-join row.
- `finetune_mist.py --radii` / `--decoys` are not checked against `--annotations`. Unused by the locked recipe (`--merged 16 --merged-fragments 64`).
- The Triton kernels changed by items 15 and 30 (`modeling/graph.py:171`, `modeling/search.py:32-33`) were read, never compiled: no review ran the GPU. The first GPU launch compiles them; confirm one local GPU run before a kernel push.
- `finetune_glacier.magma_run` indexes `["trained"]` (`:569`); a start checkpoint without that list raises `KeyError`. Checkpoints written by the 926ec88 code have it.
- Review-3's other preconditions stand: strict GLACIER reframe is NaN on folds 1-4, `--epoch-validation` needs a per-fold cache, item 24 (novel flags on folds 1-4) and item 42 are skipped.

## Merge verdict

**Merge, under the item-10 condition below.** All review-1, -2 and -3 defects are closed, pass 4 introduces none, and nothing in the 57-file diff is left broken.

Mechanics:
- Apply with `git diff 926ec88 a91c3b9 -- . ':!.review' ':!.gitignore'`. The live tree has its own `.gitignore` (already ignoring `__pycache__/` and `*.py[cod]`); the fix tree's two-line file must not replace it.
- *Measured* at 12:48: the live tree equals 926ec88 on all 57 files and `git apply --check` exits 0.
- Outside the tree, in the same change:
  - `outputs/training/logs/clean-encoder-fold1-chain.py:38-40`: `item.get(key, float("nan"))` before that chain is restarted (review-2 defect 5).
  - `docs/backlog/untried-ideas.md`: items 24 and 42. `docs/data/registry.md` (cache names): annotation caches carry their rule version in the manifest only, checked by `require_inputs`.
- Condition (item 10, kept by decision): from the merged tree, today's MIST and joint weights must not go into a kernel, an `export_joint.py` bundle or a deciding local read. Submissions keep the pre-merge code snapshot until MIST and the joint are retrained. Nothing in the code enforces this; the weights carry no annotation mark. The alternative is to leave `src/enveda_casmi/mist/annotation.py` at 926ec88 and land item 10 with the retrain (then with a bump of the two annotation kinds to 3): the user's call.
- Other kernel behaviour that rides with the next code snapshot: item 8 (tied library-shield hits are no longer promoted), item 11 (`m/z <= 0` peaks dropped, negative-shift adducts only), item 36 (only with an explicit `--mist-weight`).

## Rebuilds the merge forces

Refused by the code until rebuilt:
1. MIST annotation caches (`build_mist_annotations.py`): `annotations-64-roles` is refused by `finetune_mist.py` and `build_joint_annotations.py` (version null; built on roles-v1 / multiplex-v1).
2. Joint annotation caches (`build_joint_annotations.py`): `joint-annotations-64-clean-fold0` and the nine others are refused by `train_joint_pipeline.py`. Rebuild from 1.

Retrains those rebuilds imply, in order MIST annotations → MIST → joint annotations → joint:
3. The MIST fine-tune, for consistent water-loss tokens (1.3% of its rows). The current checkpoint still loads.
4. The joint (its cache copied truth tokens from a roles-v1 / multiplex-v1 MIST cache onto multiplex-v2 rows, item 46), then what persists its MIST-blended output: the `export_joint.py` bundle, the decoder prediction cache (`decoder-clean-fold0-cache`: `train_probs.npy`, `ood_probs.npy`) and the ranker's de novo packs (`sample_crossencoder_novo.py`).

Stale until redone, not refused:
5. Ranker list packs' `banned.npz` (`build_crossencoder_lists.py`, banned and own-reference steps): item 1 only takes effect on rebuild.
6. Reads on changed populations or rules, to re-read once before comparing: the reference encoder OOD read (bench-multims2 741 → 556), the 13 cohort `*-rolled_true.parquet` files, class-1 and board-like ranker reads (item 7), `score_ood_benchmarks.py` reference numbers (item 16).
7. Every local MIST, joint or de novo read with today's weights on a set with water-loss spectra (table in section 4): its numbers move after the merge and are skewed until 3 and 4 are done. References taken before the merge are not comparable on those sets.

Not to rebuild:
- Registered caches (structures, spectra, retrieval, roles, multiplex): no bump.
- `timstof-heldout`: only together with a `RULE_VERSIONS["roles"]` bump.
- GLACIER stores: 14 of 270,349 rows of `bench-multims2/predicted-gclean` hold an `m/z` 0 peak (review-2's count). ICEBERG stores were not measured; a negative `m/z` needs a fragment lighter than 35 Da under `[M-2H2O+H]+` or 19 Da under `[M-H2O-H]-`.
- GeMS MIST labels: `label_gems_mist.py` annotates `[M+H]+` only with its own routine, so item 10 does not change them (fix-pass-2 listed them wrongly).
- Analogue tables: nothing is persisted.
