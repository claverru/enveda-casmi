# Review 2 of fix passes 1 and 2

Scope: `git diff f93c8a2 b9b0570` (pass 2) and a sweep of `git diff 926ec88 HEAD`. Read-only.

Checks run:
- `ruff check` passes on all 53 changed Python files; no file is less formatted than at 926ec88; `py_compile` passes.
- Small Polars counts on the live tables (roles-v2, bench suites, bench-ood-keys, multiplex-v2, glacier-v14 `held_out.parquet`, the suites' `partners.npy`, the ranker roots' `molecules.parquet`), a memory-mapped sample of three GLACIER stores, and one RDKit canonicalisation of 1,375 benchmark SMILES. Nothing on the GPU.
- Each number below is marked *measured* (counted on the live data) or *read* (from code only).

## Status of the review-1 defects

| # | Item | Status |
|---|---|---|
| 1 | 44, rolled partners | Partly fixed. No molecule is scored against itself any more, but the similarity half is unmet: defect 3 |
| 2 | 12, timstof-heldout ids | Fixed. Ids are assigned before the filter, over the same structure set as the existing build, so surviving molecules keep their names (*read*). `spectrum_id` still renumbers; no stored read is keyed by it in the code |
| 3 | 18, glacier strict flags | Implemented exactly as review-1 prescribed. The prescription was wrong: defect 1 |
| 4 | 10, water-loss annotation | Not fixed. The code is still in the tree: defect 2 |
| 5 | 9, dimer shift | Fixed in `finetune_decoder_standalone.py`. The extra edit in `fit_mist_calibration.py` should be reverted: defect 8 |
| 6 | 31, slot assignment | Fixed. Slots are only block positions 0..3 in `JointModel.tokens` / `BitRefiner.memory`, and training builds them dense from 0, so filtering first is right (*read*) |
| 7 | 4, empty reframe on folds 1-4 | Fixed in the tree (`reframe_structures` is a list, the callback uses `.get`). A live chain outside the tree still indexes the keys: defect 5 |
| 8 | 13, donors | Fixed. `rank` is the inverse of `order`; a donor equals its own spectrum only when the batch is no larger than the donor window (*read*) |
| 9 | 16, formatting churn | Fixed. No formatting-only hunk is left against 926ec88 |

## Defects

Eight defects. How each bears on applying the batch:

| Defect | Bearing |
|---|---|
| 1 strict read, 2 item 10, 4 broken caller | Block the batch as it stands |
| 3 rolled partners | Fix before the next cohort report |
| 5 fold-1 chain | Patch outside the tree when the batch is applied |
| 6 encoder OOD mask, 7 ranker exclusion | Leaks that predate the batch and that its fixes leave in place; to schedule |
| 8 calibration edit | Non-blocking |

Defect 1 reverses both review-1's prescription and the third bullet of audit finding 18, so it is a decision for the user, not a routine revert.

### 1. Item 18 — `ood/strict/*` no longer excludes what glacier-v14 trained on, and is empty for reframe on folds 1-4
`src/enveda_casmi/evaluation/glacier_ood.py:52-55` (`seen_keys`), callers `scripts/adhoc/read_glacier_ood.py:56-59,74-83`, `scripts/adhoc/train_glacier_clean.py:151-154,165-169,320-324,588-592`, `scripts/adhoc/finetune_glacier.py:951-956`.

The strict read is the baseline gate: "compare baselines on `ood/strict/*` (unseen by both v14 and roles)", against `released`, `glacier-roles` and `glacier-v14` (`docs/ongoing/overnight-48h-queue.md:167,214`). Pass 2 dropped the v14 half and made the role half follow `--fold`. Molecules outside MassSpecGym training, before the list filter (*measured*):

| Suite part | n | strict at 926ec88 (v14 + fold-0 training) | strict now, fold 0 | strict now, fold 1 |
|---|---|---|---|---|
| reframe-timstof | 350 | 86 | 350 | 0 |
| bench-multims2 | 358 | 116 | 186 | 107 |
| massbank-2026-np + casmi2022 | 277 | 257 | 259 | 261 |
| e180-replay class 2 | 1,894 | 1,894 | 1,894 | 1,894 |

- Fold 0: strict on reframe is the full suite again (the no-op the first code review of this evaluator fixed). A strict read of glacier-v14 now includes 264 + 70 + 2 molecules it trained on, and stored baseline strict reads sit on a different population from new ones.
- Folds 1-4: reframe has no strict molecule, so `ood/strict/reframe_timstof_mrr` and `ood/strict/glacier_score` are NaN.
- The fold-aware table is also wrong for the recipe: on fold 1 every benchmark molecule it calls seen (350 / 251 / 16) is in `bench-ood-keys`, which `finetune_glacier.py --exclude-keys` and the MAGMa cache drop from training on every fold. The fixed fold-0 + v14 population at 926ec88 is valid on all folds for runs that use `--exclude-keys` (the locked recipe), and only for those.
- Operational: `read_glacier_ood.py` and `train_glacier_clean.py read` now require `--config`; the live chains call the former without it (`outputs/training/logs/glacier-clean-chain.py:174,217`, `glacier-frag-chain.py:231`, `glacier-fragsched-chain.py:231`).

Fix: drop the third part of item 18 and review-1 defect 3.
- `git checkout 926ec88 -- src/enveda_casmi/evaluation/glacier_ood.py scripts/adhoc/read_glacier_ood.py`, and restore the `read_glacier_ood.py` row of `scripts/adhoc/INDEX.md`.
- `scripts/adhoc/train_glacier_clean.py`: the three calls back to `GlacierOODEvaluator(batch=..., workers=...)`; remove `ReadRun.config` and `ReadRun.fold`.
- `scripts/adhoc/finetune_glacier.py:951-956` back to `GlacierOODEvaluator(cli.read_pack, batch=cli.read_batch, workers=cli.workers)`; remove `fold_roles` from the import at `:48`.
- Keep the rest of item 18 (`magma_run`, absolute-step warm-up).

If fold-aware flags are wanted for runs without `--exclude-keys`, the rule has to be v14-trained keys ∪ (fold training keys minus the structures `--exclude-keys` drops); that is new code, not this batch.

### 2. Item 10 — still open (review-1 defect 4)
`src/enveda_casmi/mist/annotation.py:47-51,106-110`. Pass 2 kept the change and wrote a rebuild list. Nothing in the tree stops current MIST and joint weights (trained on fragment + H2O tokens for `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`) from meeting the new tokens in `modular/fingerprints.py:160,213`, `inference/mist_features.py:115` and so `joint_novo.py`; a kernel built from this tree with today's weights is skewed for those three adducts.

Fix: `git checkout 926ec88 -- src/enveda_casmi/mist/annotation.py`, and record item 10 in `docs/backlog/untried-ideas.md` to land with the final joint (annotation caches, MIST and joint rebuilt in the same change).

### 3. Item 44 — redrawn partners skip the similarity rule and differ from the training-time control
`scripts/adhoc/score_ood_benchmarks.py:54-70`.

- The molecules redrawn are exactly those with `structure < 0`: 299 of 741 (bench-multims2), 254 of 804 (bench-ext), 235 of 573 (bench-ead); all were self-partners and none has `structure >= 0` (*measured*). So the clash loop never fires.
- They are 299 of 358, 254 of 627 and 235 of 280 of the molecules P1 is read on. Their partner is drawn with replacement from the labelled pool only, with no Tanimoto < .7 test. The training-time control (`worlds.roll_partners`) is a derangement within the split under different structure and Tanimoto < .7. Finding 44 asked for both conditions.
- Determinism is fine: a fresh `default_rng(ROLLED_SEED)` per suite, independent of the checkpoint.

Fix: review-1's rule. Replace `distinct_partners` by

```python
def distinct_partners(partners: np.ndarray, molecules: pl.DataFrame) -> np.ndarray:
    stuck = np.flatnonzero(partners == np.arange(len(partners)))
    if len(stuck) < 2:
        return partners
    settings = FingerprintConfig(radius=2, bits=BITS)
    bits = np.stack(
        [
            np.unpackbits(packed_fingerprint(canonical_molecule(text), settings))[:BITS]
            for text in molecules["smiles"].gather(stuck).to_list()
        ]
    )
    keys = molecules["metric_key"].to_numpy()[stuck]
    partners = partners.copy()
    partners[stuck] = stuck[roll_partners(bits, keys, ROLLED_SEED)]
    return partners
```

called as `distinct_partners(cache.partners, cache.molecules)` (imports: `roll_partners`, `BITS`, `FingerprintConfig`, `canonical_molecule`, `packed_fingerprint`; radius 2 is `configs/baseline.yaml`'s). Not run; `canonical_molecule` returns `None` for an unparsable SMILES, which this sketch does not guard.

Whatever the rule, the 13 cohort `*-rolled_true.parquet` files were written with the old permutation, and their world-0 rows predate item 7. P1 z-scores and W0 columns mix rules until the cohort is rescored.

### 4. Item 18 — `profile_glacier_step.py` calls the old `FinetuneModule` signature
`scripts/adhoc/profile_glacier_step.py:68`: `FinetuneModule(settings, None)` raises `TypeError`; pass 1 added the required `magma` argument (`finetune_glacier.py:577`).

Fix: `FinetuneModule(settings, None, False)`.

### 5. Item 4 — the live fold-1 encoder chain indexes the keys pass 2 made optional
`outputs/training/logs/clean-encoder-fold1-chain.py:38-40` (live repository, outside the tree): `short()` reads `item["ood/reframe_w0_mrr"]`, `..._cross_mrr` and `...w1_hit100`. On fold 1 the suites lose reframe, `evaluation/encoder_ood.py:454` omits those keys, and the chain raises `KeyError` after the training run, before its cooldowns.

Fix when the batch is applied: `item.get(key, float("nan"))` in `short()`. Its `REFERENCE` (a fold-0 read) is on another population either way.

### 6. Item 4 — the mask misses benchmark truths that are training structures
`src/enveda_casmi/evaluation/encoder_ood.py:93-109`. The mask uses the benchmark table's `structure` column. The evaluator's truth is `canonical_molecule(smiles)` (`:163`), and by that key 185 of 741 bench-multims2 molecules are fold-0 training-role structures with `structure = -1` in the table (tautomers of the labelled form; all outside MassSpecGym training, 52% of that subset). The id mask keeps all 185 on fold 0 and 203 on fold 1; reframe-timstof and massbank-2026-np have none (*measured*). `finetune_decoder_standalone.py:378-394` already drops them by canonical key, so the decoder and encoder OOD sets disagree.

Fix: mask by canonical key instead of id. In `_load_suites`, build `trained = set(fold_roles(self.config).filter(pl.col("role") == TRAINING_ROLE)["metric_key"].to_list())` and drop molecules whose `molecule_key(canonical_molecule(smiles))` is in it (filter `mols` before `specs` are joined at `:117`). This changes the fold-0 population (741 → 556 bench-multims2), so earlier encoder OOD reads, the np15 reference included, need one re-read. Beyond the audit's wording of finding 4; same leak class as finding 3.

### 7. Items 3 and 20 — the ranker's `--exclude-keys` still filters by metric key only
`src/enveda_casmi/crossencoder/batches.py:568-570` and the lines item 20 added at `:753-757`. Finding 3 fixed this rule in `finetune_glacier.py` only. Against `bench-ood-keys` (1,499 keys), 229 labelled structures have a raw key in the list but a metric-key block outside it. In the ranker roots the live chains train on (`fold0-clean-ret/holdout` and `fold0-clean-e2e/holdout`, 64,373 molecules each, `--read-fold -1`), the current rule drops 1,989 molecules and keeps 174 of those structures; the e180 `--add-root` has none (*measured*). The ranker keeps training on the 174.

Fix (either):
- Code: in `scripts/adhoc/train_crossencoder.py:515-519`, add to `excluded_keys` the metric-key block of every labelled role-table structure whose `raw_keys` blocks hit the list, as `finetune_glacier.training_rows` now does.
- Data: add those 229 blocks to `bench-ood-keys/keys.parquet` (registry update), which covers every per-key consumer.

### 8. Item 9 — revert the extra edit in `fit_mist_calibration.py`
`scripts/adhoc/fit_mist_calibration.py:14,54,157-163`. The expression is right, but `predict_validation` only sees `role_rows` validation rows, which are test adducts (`splits.py:257`), so the multiplicity is always 1 and the Platt fit is unchanged. It is a no-op edit outside the finding ("Make focused changes").

Fix: `git checkout f93c8a2 -- scripts/adhoc/fit_mist_calibration.py`. Non-blocking.

## Checks that passed

- Pass 2: `--config` / `--fold` wiring is internally correct (positional arguments line up, `load_config` and `fold_roles` are imported, `check_settings` is unaffected). The donor flip, the slot assignment, the heldout ids, the standalone decoder's dimer shift and the encoder-OOD empty-subset guards are right.
- Changed signatures: `training_set`, `mixed_plan`, `combined_plan`, `banned_rows` / `ban_pool`, `Encoded`, `blend_settings`, `fused_top_scores`, `refresh_memory`, `GlacierOODEvaluator` have no stale caller other than defect 4. `build_iceberg_gen_data.py:242` and `build_iceberg_finetune_data.py:125` call `finetune_glacier.training_rows` with a namespace lacking `fold`; that was already broken at 926ec88.
- Imports: ruff F-rules clean on the changed files (one unused `sys` in `finetune_iceberg_gen.py`, untouched by the batch).
- RULE_VERSIONS: no bump needed.
  - Item 32's new `max(heights) <= 0` guard changes nothing: multiplex-v2 has 254,990 rows, minimum `signal_level` 3.32, none non-finite, no null precursor (*measured*).
  - Item 38: `OFFSET` only feeds bin indices built in memory in `AnalogueIndex.__init__`; nothing persists them. `starts` grows by 290,000 int64 entries per index.
  - A timstof-heldout rebuild still needs the roles bump (review-1 defect 2); it is only in the fix report.
- Kernel paths (`predict_ranker.py`, `joint_novo.py`):
  - Item 36: no recent submission notebook passes `--mist-weight` (checked the three `gclean` notebooks), so behaviour is unchanged.
  - Item 21: no shipped ranker uses `--exclude match` (`submissions.yaml`).
  - Item 7: `predict_ranker.py:595` reads `eligible(CLASS_TWO, ...)` only.
  - Item 2 gates derivatives the same way in training and in the kernel.

## Carried risks, not defects

- Item 11 (GLACIER / ICEBERG `m/z <= 0`): rankers trained on existing stores see different kernel peaks where a zero-mass peak was stored. Same pattern as item 10 at a negligible dose, so it does not block: a stored peak at m/z 0 with positive height is in 14 of 270,349 rows of `bench-multims2/predicted-gclean`, 9 of 411,367 sampled rows of the fold-0 `predicted-gclean` store and 0 of 403,996 sampled rows of `predicted-roles` (*measured*, GLACIER stores only).
- `train_joint_pipeline.py --epoch-validation` on a fold above 0 now raises at start ("molecules differ from the OOD suites") against the hard-coded fold-0 cache (`:77`), where it used to read leaked molecules. It needs a per-fold cache path.
- `fold1-upstream.sh` started the fold-1 encoder at 10:36 on live code, so its `ood/score` early stop is finding 4's leaked read.
- `magma_run` infers a non-magma run from `embedder.int_to_feat_matrix` being trained; `--frozen embedder` on a non-magma run would be misread (no such run exists).
