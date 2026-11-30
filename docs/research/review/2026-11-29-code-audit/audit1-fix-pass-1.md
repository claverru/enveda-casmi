# Fix pass 1

Commits: 49a9ede (P0, P1), f93c8a2 (P2, P3) on top of 926ec88. ruff check and py_compile pass on every changed file. Nothing was run on data.

RULE_VERSIONS: no bump anywhere. None of the touched builders write a registered cache kind (structures, described, pretraining, spectra, retrieval, member-names, roles, multiplex).
- Item 1 changes `banned.npz` of the crossencoder list packs, not a registered kind.
- Item 9 is runtime only.
- Item 10 changes the unregistered mist-annotations and GeMS MIST label caches.
- Item 12 changes the unregistered timstof-heldout set.
- Item 39's `isomer_free` change would alter roles and multiplex output only for null `isomers`. I checked roles-v2: 0 nulls among 80,262 multiplex rows, so no output change.

Stale artifacts to rebuild by hand (no version key detects them): crossencoder lists (item 1), MIST annotation and GeMS label caches for water-loss adducts (item 10), `timstof-heldout` (item 12), ICEBERG and GLACIER stores containing m/z <= 0 peaks (item 11), analogue-match tables (item 38).

## P0

1. fixed. `crossencoder/worlds.py`: new `ban_pool`, `banned_rows(banked, pool, arrays, molecules, queries)`. Loose keys are now computed over the bank rows plus all query `source_row`s. Callers updated in `scripts/adhoc/build_crossencoder_lists.py` (two sites). Existing `banned.npz` files are stale and need rebuilding.
2. fixed. `crossencoder/store.py` `Lists.__init__`: both `deriv_rank` gates now require `derivatives`. Changes training and eval of any `derivatives=False` model on packs that carry `deriv_rank`.

## P1

3. fixed. `scripts/adhoc/finetune_glacier.py` `training_rows`: drops whole structures through `role_table` blocks, as `build_glacier_magma_cache.excluded_structures` does. The unused `raw_key` column is removed.
4. fixed. `evaluation/encoder_ood.py` `_load_suites`: masks out structures with the training role for the active fold (`fold_roles(config)`), instead of failing on fold != 0. Fold 0 is unchanged.
5. fixed. `modeling/memory.py` `refresh_memory`: eval mode for the refresh, then restores `training` in try/finally. `train_joint_pipeline.refreshed_bank` drops its own toggling. Bank embeddings built in the encoder-OOD callback no longer use dropout.
6. fixed. `scripts/adhoc/train_joint_pipeline.py`: `self.bank` is always built. `memory.reset()` runs before `load_side`. With `--frozen-encoder`, `refreshed_bank` refreshes once and then skips.
7. fixed. `crossencoder/store.py` `eligible(world 0)` now also requires `same_adduct`. This removes the 3,010 fold-0 molecules that have only a dimer or other-adduct reference from class-1 eval, so class1 and board_like read the same set whether or not `reference_peaks` is on. Class-1 metrics shift versus earlier runs.
8. fixed. `inference/library_shield.py` `apply_library_shield`: promotion also requires `hit["dir_gap"] > 0`. Behaviour change in the Kaggle kernel (library shield): tied isomers are no longer force-promoted.
9. fixed. `data/dataset.py` `MoleculeDataset`: `neutral_masses` adds `shifts / multiplicity` (`MULTIPLES` by adduct id, 1 for other). Precursors keep the full shift. Dimer neutral mass differs by about 0.00027 Da. Affects the formula-chain candidate window only marginally.
10. fixed. `mist/annotation.py` `assign`: water-loss adducts (`[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`) annotate fragments against the bare `[M+H]+` or `[M-H]-` ion mass (`WATER_LOSS_CARRIER`), so no `+H2O` is added. The MIST annotation cache, GeMS labels and the MIST model for those adducts change.
11. fixed. `glacier/model.py`: `intensities` masks `m/z <= 0` out of `valid`, `packed` and `packed_rows` drop `m/z <= 0`. `iceberg/model.py` `IntenGnn.forward`: `valid &= masses > 0`. Behaviour change in GLACIER and ICEBERG inference (Kaggle kernel included). GLACIER training masks the same peaks.
12. fixed. `scripts/tools/build_timstof_heldout.py`: filters by `ADDUCT_TOLERANCE_PPM` (15, as `build_e180_replay`; the finding said 20) after the electron correction. Existing `timstof-heldout` is stale.
13. fixed. `training/encoder_pretraining.py`: replacements allowed up to `precursor + spectra.precursor_margin`. Donor indices reflect and clamp at batch edges instead of wrapping. Changes the ELECTRA task, so pretraining runs are not comparable to earlier ones.
14. fixed. `training/runs.py` `ClippedModule`: returns when `gradient_clip_val is None`. `config.py`: `trainer.precision` no longer accepts `16-mixed` (every optimizer is fused AdamW and there is no GradScaler path). No config in the repo used it.
15. fixed. `modeling/graph.py` `_fused_edge_attn_kernel`: `pid_bi` cast to int64.

## P2

16. fixed. `scripts/adhoc/score_ood_benchmarks.py`:
    - `world_mrr` caps rank at 25 (`RANK_CAP`).
    - `P1_all` divides by `len(w1_mols)`.
    - NaN truth scores are dropped, so they count as misses.
    - Empty `per_mol` gives NaN for `P4_novZ`.

    Cohort reference numbers recorded before this fix are not comparable.
17. fixed. `glacier/list_read.py` `rows`: snapshots per-module training flags and restores them in try/finally.
18. fixed. `scripts/adhoc/finetune_glacier.py` and `evaluation/glacier_ood.py`:
    - `magma_run(cli)` reads the start checkpoint's `trained` list. A cooldown now infers the magma run without `--magma-cache` (energy filter, int_to_feat freeze and grad clip follow it). `--resume` of a magma checkpoint without `--magma-cache`, or the reverse, raises.
    - The warm-up factor uses the absolute step (`module.offset + step`), so resume mid-warm-up continues the warm-up.
    - `seen_keys` and `GlacierOODEvaluator` accept a roles DataFrame. `finetune_glacier` passes `fold_roles(config, cli.fold)` and its own `held_out.parquet`. For fold 0 this replaces the hardcoded `V14_HELD_OUT`, so the strict flags can shift slightly versus earlier reads.
19. fixed. `scripts/adhoc/train_crossencoder.py`: `EpochReads` is only constructed when reads are used (not cooldown, not `--skip-val` or `--read-fold -1`).
20. fixed. `crossencoder/batches.py` `mixed_plan` takes `excluded_keys` and applies it to main pools and extra molecules. `training.py` passes it.
21. fixed. `crossencoder/model.py`: `centred` is zeroed with `centred_feature` when match is excluded or dropped. Changes logits for `--exclude match` and `--drop match` runs.
22. fixed. `scripts/adhoc/replay_ranker_kernel.py` patches `matching.MEASURED_SPECTRA` along with `batches.MEASURED_SPECTRA`. `references.py` has the same import-by-name but is a build path, untouched.
23. fixed. `modular/joint.py` `JointModel.load` detects `cross_own` from the saved config or `.predictor.cross_own.` weights. `export_joint.py` and `export_retrieval.py` persist `cross_own` in config.yaml. Kaggle kernel: new exports carry the flag. Old exports are detected from the weights.
24. skipped. Novelty for folds 1-4 needs a per-fold nearest-neighbour pass over the multiplex fingerprints (GPU `nearest_similarity`) at roles-build time, stored in new roles columns. That means a roles rebuild plus a RULE_VERSIONS bump (all downstream dirs rename). I did not do that unasked. `role_rows` already avoids `novel` on folds > 0; only direct readers of `fold_roles(...).novel` are affected.
25. fixed. `scripts/pipeline/refresh_memory.py`: `memory.reset()` before `load_side`, refresh from `data.bank_set`.
26. fixed. `scripts/pipeline/pretrain_encoder.py`: a cooldown seeds with `config.seed + checkpoint global_step + 1`, so it does not replay the base run's batches.
27. fixed. `scripts/tools/score_e180_replay.py` and `np_replay.py` truncate guesses to `MAX_GUESSES`. In the e180 scorer, bootstrap draws with no class 2 rows are skipped.
28. fixed. `scripts/tools/check_data.py` checks the `roles` and `multiplex` caches and lists their prefixes among leftovers. The spectra-settings comparison now applies only when the manifest's `spectra` is a dict, because the roles manifest stores a name.
29. fixed. `training/losses.py` `rewired`: returns early when `size * size < 2`.
30. fixed. `modeling/search.py`: `fused_top_scores` returns None when `len(bank) < SAMPLE_STRIDE * k` (the caller falls back to dense). Kernel row and query offsets are int64.
31. fixed.
    - `scripts/adhoc/evaluate_joint_pipeline.py` uses `filtered_mist_fingerprints` and `apply_blend`, which keep encoder bits where MIST has no spectra or formulas.
    - `modular/fingerprints.py` `mist_fragments` filters non-test adducts and returns empty tensors for an empty batch.
32. fixed.
    - `build_bank_extra.py`: `order` is mapped from the `source` column, with no `frame["source"][0]` read.
    - `build_multiplex_training.py`: skips records with no `precursor_mz` or `max(heights) <= 0`.

## P3

33. fixed. `scripts/adhoc/train_crossencoder.py` and `crossencoder/training.py`: `added_masked` is built in the script with the same share (seed + 1) and passed to `training_set`.
34. fixed. `scripts/adhoc/sample_crossencoder_novo.py`:
    - Shards are concatenated for `range(ceil(n / chunk))` only, and skipped for an empty split.
    - Fragment states are computed and passed to `joint.tokens`. `Encoded` gains `spectra` and `has_mist`, filled in `crossencoder/queries.py`.
35. fixed. `crossencoder/batches.py` `combined_plan`: the concatenation includes an empty seed array.
36. fixed. `scripts/pipeline/joint_novo.py`: `--mist-weight` defaults to None and, when given, overrides blend.json. Kaggle kernel: the default behaviour is unchanged; an explicit flag now takes effect.
37. fixed. `modeling/formula_chain.py` `FormulaChain.score`: returns an empty array for empty candidates.
38. fixed. `inference/analogues.py`: `OFFSET` raised from 100 to 3000, so dimer losses below -100 Da keep their bins. Analogue-match tables and the Kaggle ranker input change for dimer adducts.
39. fixed. `.fill_null(False).all()` on `isomers == 0` in `build_roles.py` and `build_multiplex_training.py`. `without_key_conflicts` and `fold_roles` iterate to a fixed point. No output change on current data; previously a cascade raised.
40. fixed. `mist/model.py`: `COUNTS = 256`. The feature frequencies are unchanged (`ceil(log2)` is 8 for both) and the buffer is non-persistent.
41. fixed. `scripts/pipeline/build_retrieval.py`: guards empty `counts`.
42. skipped. The duplicate `backbone_tokens` call needs `encode_molecule` to return the precursor (7 call sites). It is a performance nit with no correctness effect.
43. fixed. `scripts/adhoc/train_glacier_clean.py`: `nvidia-smi --id=GPU-<uuid>` from the torch device properties.
44. fixed. `scripts/adhoc/score_ood_benchmarks.py`:
    - The ad-hoc `rolled_partners` is removed. The cache's own `partners.npy`, built by `roll_partners` (different structure, Tanimoto < 0.7), is used.
    - `--predicted-dir` replaces the GLACIER slot of `cache.forward` instead of index 0.

    `rolled_true` scores differ from earlier cohort runs.
45. fixed. `scripts/adhoc/read_decoder_baseline_ood.py`: scratch is `<output name>.cache`, so a shared stem no longer collides, and it is removed in try/finally.
