# Audit findings to fix (from the user, 2026-11-29)

## P0 — Active Data Leakage / Train–Inference Skew

1. Class-1 bank leakage in `banned_rows` (1,040 non-`exact_copy` holdout molecules / 3,717 unbanned duplicate bank spectra)
   * worlds.py:87-110 (`build_crossencoder_lists.py:231-236, 357-360`)
   * `bank_rows()` deduplicates spectra with `unique_peaks(..., keep="first")`, while `test.parquet` keeps all `eligible_spectra`. `banned_rows()` only builds `loose_keys` over `banked` (`owners >= 0`), so any query spectrum dropped by `unique_peaks` is skipped by `if item in keys` (line 107) and fails to ban its exact-peak twin in the bank. Confirmed on `fold0/holdout`: 1,040 non-`exact_copy` molecules leak 3,717 duplicate bank spectra into Class-1 kNN prior, spectral retrieval, `library_match`, and `reference_peaks`.
   * Fix: Compute `loose_keys` over the union of `banked` rows and all query `source_row`s before matching against `frame["row"]`.
2. `Lists.__init__` injects derivative candidates & `special` slots even when `derivatives=False`
   * store.py:282-297 vs predict_ranker.py:257-272
   * `candidates.py:426` always writes `deriv_rank` into `candidates-class{1,2,3}.parquet`. In `Lists.__init__`, lines 282 and 293 check `if world != 0 and "deriv_rank" in frame.columns:` without `derivatives and`, so `derivatives=False` models silently train and evaluate with derivative-only candidates and top-4 derivative `special` slots on any pack where derivatives were built — whereas `predict_ranker.py` only runs `write_derivatives` when `derivatives=True`.
   * Fix: Gate `store.py:282` and `store.py:293` on `if derivatives and world != 0 and "deriv_rank" in frame.columns:`.

## P1 — High-Impact Leakage, Silent Wrong Math & Train–Eval Skew

3. Per-row `--exclude-keys` in `finetune_glacier.py` leaks 2,050 training spectra across 174 OOD structures
   * finetune_glacier.py:208-216 (compare build_glacier_magma_cache.py:115-124)
   * Filters individual rows by `raw_key`/`metric_key[:14]` instead of dropping the entire canonical `structure` whenever any of its `raw_keys` hits `exclude_keys`. When a tautomer-canonicalized structure has multiple `raw_keys`, its other spectra stay in training (2,050 rows across 174 excluded structures on fold 0 + `bench-ood-keys`).
   * Fix: Drop full structures using `role_table(config)` (matching `build_glacier_magma_cache.py:excluded_structures`).
4. `EncoderOODEvaluator` leaks 68.7% of the OOD benchmark (100% of `reframe-timstof`) on any non-zero fold
   * encoder_ood.py:85-131, eval_encoder_ood.py:52-56
   * `roles.parquet` pins `bench-multims2` (442) and `reframe-timstof` (503) overlaps to `hash_fold == 0`, so `fold_roles(config, fold > 0)` puts all 945/1,375 structures directly into training and bank without `EncoderOODEvaluator` checking `config.validation.fold`.
   * Fix: Guard `EncoderOODEvaluator` against `fold != 0` or mask out `TRAINING_ROLE` structures for the active fold.
5. `refresh_memory` runs in `.train()` mode during `EncoderOODCallback.on_train_epoch_end`
   * memory.py:296-312, encoder_ood.py:490-494
   * `refresh_memory` uses `@torch.inference_mode()` but never switches `encoder` to `.eval()`. `EncoderOODCallback.on_train_epoch_end` calls it before `evaluator.evaluate()` calls `.eval()`, so when `dropout > 0`, all ~2.5M bank embeddings are computed with active dropout (and `varlen_attn` is disabled, slowing refresh).
   * Fix: Save/restore `encoder.training` with `encoder.eval()` in a `try/finally` inside `refresh_memory`.
6. `train_joint_pipeline.py --frozen-encoder` never builds `self.bank` or refreshes kNN memory, and calls `load_side` before `memory.reset()`
   * train_joint_pipeline.py:598-614
   * `on_fit_start` gates `self.bank = MoleculeDataset(...)` behind `if not self.cli.frozen_encoder:`, so `refreshed_bank()` is a permanent no-op despite the CLI doc promising a refresh; also `memory.load_side(..., spare_row)` runs before `memory.reset()`, crashing with `ValueError: spare row ... has an owner` on full-bank checkpoints.
   * Fix: Always initialize `self.bank` and refresh once on start (skipping only later epochs when frozen), and call `memory.reset()` before `memory.load_side()`.
7. `unlabelled_truths` strips Class-1 truth features on 44% of fold-0 Class-1 validation molecules only when `reference_peaks=True`
   * store.py:462-489, store.py:552-566, worlds.py:24,68
   * `worlds.py:68` marks dimers and `OTHER_ADDUCT` as `positive=True`, giving 15,359 holdout molecules `has_reference=True` with no unbanned test-adduct reference (`same_adduct=False`). `eligible(world=0)` keeps all 3,010 such fold-0 molecules in validation, while `reference_peaks=True` applies `unlabelled_truths` to wipe their Class-1 truth features — making `class1/mrr25` and `board_like_mrr25` incomparable across `reference_peaks=True/False`.
   * Fix: Restrict `banked_spectra`/`own_references` to `TEST_ADDUCT_IDS` and align `eligible(world=0)` with `same_adduct` (or skip `unlabelled_truths` during evaluation).
8. `apply_library_shield` promotes an arbitrary isomer on tied `direct >= 0.995` matches without checking `dir_gap`
   * library_shield.py:179-192, library_shield.py:291-300
   * `match_top_hits` computes `dir_gap = direct - sec_direct`, but `apply_library_shield` ignores it. When 2–5 distinct `metric_key`s share an identical spectrum (e.g., Multiplex `MAX_ISOMERS=5` in `bank_extra` or stereoisomers), an arbitrary tied isomer is promoted to rank 1 (`+10.0` logit) and suppresses ICEBERG reranking.
   * Fix: Require `hit["dir_gap"] > 0` (or `>= min_gap`) before forcing rank-1 promotion.
9. Dimer `neutral_mass` double-subtracts half an electron mass for 277,645 `enveda-180` spectra
   * dataset.py:400-401
   * `self.neutral_masses = rows["neutral_mass"].to_numpy() + shifts` adds the full `-ELECTRON_MASS` (`-0.0005486 Da`) to `[2M+H]+` and `[2M+Na]+` without dividing by adduct multiplicity (`2`), overshooting from `+0.00025 Da` to `-0.00028 Da`.
   * Fix: Divide `shifts` by adduct multiplicity when adjusting `neutral_masses` (keep full `shifts` on `precursors`).
10. MIST water-loss adducts (`[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`) hallucinate `+H2O`/`+2H2O` on every fragment token
   * mist/annotation.py:40-46, mist/annotation.py:96-111
   * `CARRIER_LOSS` omits all three water-loss adducts, so `assign()` only evaluates `values - ION_MASSES[adduct]`, adding `+17.003` / `+35.014` / `+19.018 Da` to every MS2 fragment peak and assigning wrong element counts (and dropping saturated fragments with `RDBE < 0`).
   * Fix: Annotate water-loss MS2 fragment ions as `[F+H]+`/`[F-H]-` subformulas of `M - k*H2O` (or include them in carrier-loss / dedicated offset handling).
11. Unphysical `m/z <= 0` predicted peaks survive inference in both ICEBERG (negative `m/z`) and GLACIER (`m/z = 0.0`)
   * iceberg/model.py:544-577, glacier/model.py:386-395, glacier/model.py:439-481
   * For negative-shift adducts (`[M-2H2O+H]+`, `[M-H2O-H]-`), ICEBERG buckets negative `m/z` into bin 0 and emits negative peaks (reproduced: down to `-8.998 Da`), while GLACIER clamps `m/z <= 0` to `0.0` without masking `valid` (reproduced: `m/z = 0.0` with intensity `0.1986`). Downstream stores and similarity functions keep these peaks.
   * Fix: Require `masses > 0` in `glacier/model.py:packed`/`packed_rows` and in `iceberg/model.py:IntenGnn.forward` `valid`.
12. `timstof-heldout` evaluation set never filters by precursor mass error (33 spectra > 20 ppm, up to 11,427 ppm)
   * build_timstof_heldout.py:72-92
   * Unlike `build_e180_replay.py` and `role_rows`, applies no precursor ppm filter; 17 of 332 molecules have spectra > 20 ppm (up to 11,427 ppm), making truths unreachable within the 10 ppm mass window.
   * Fix: Filter `error_ppm <= ADDUCT_TOLERANCE_PPM` after electron-mass correction.
13. ELECTRA encoder pretraining has a 100% deterministic shortcut on `mz >= precursor` (5.9% of GeMS-A peaks) + batch-boundary donor wrap-around
   * encoder_pretraining.py:54-63, encoder_pretraining.py:83-89
   * `drawn < precursors[:, None]` prevents any replacement peak at `mz >= precursor`, whereas `prepare_gems.py` retains real peaks up to `precursor + 2.0 Da` (5.90% of GeMS-A peaks are trivially `target == 0`). Also `(rank + steps * signs) % size` wraps the lowest-mass spectra to the highest-mass spectra at batch edges.
   * Fix: Allow `drawn <= precursors[:, None] + precursor_margin` (or mask `mz >= precursor` out of loss), and clamp/reflect donor indices into `[0, size - 1]`.
14. `ClippedModule.configure_gradient_clipping` clips un-unscaled gradients under `precision="16-mixed"` (and crashes if `gradient_clip_val is None`)
   * runs.py:126-131
   * With `AdamW(..., fused=True)`, Lightning skips `scaler.unscale_()` before `configure_gradient_clipping`, so `clip_grad_norm_` clips `GradScaler`-scaled gradients (shrinking effective grad norms by ~65,536× under `16-mixed`).
   * Fix: Guard `gradient_clip_val is None`, and scale/unscale or disallow `fused=True` under `16-mixed`.
15. 32-bit integer overflow in Triton `_fused_edge_attn_kernel` pointer arithmetic
   * graph.py:187
   * `base_bi = (b * size + i) * size * dim` overflows signed `int32` at `dim=512, size=60, sample_batch >= 1166` (or `dim=1024, sample_batch >= 583`), reachable via `sample_crossencoder_novo.py --sample-batch`.
   * Fix: Cast `pid_bi` / `(b * size + i)` to `tl.int64`.

## P2 — Medium-Impact Bugs (Metrics, Crashes, Broken Flags)

16. Multiple metric bugs in score_ood_benchmarks.py:71-72,130,153: `world_mrr` omits the `rank <= 25` cap (inflating `W1_MRR`/`W2_MRR`), `P1_all` divides `w1_mols` sum by `mols.height` instead of `len(w1_mols)` (understating `P1_all` by 51.7% on `bench-multims2`), NaN truth scores receive `rank = 1`, and empty `per_mol` crashes `P4_novZ`.
17. list_read.py:133-137: `ListRead.rows()` uses `model.train(was_training)` instead of per-module state snapshots, flipping frozen `.eval()` submodules (like `fragment_decoder`) into `.train()`.
18. finetune_glacier.py:579-580,716-737,760 & glacier_ood.py:56-66: Cooling down a `--magma-cache` checkpoint without re-passing `--magma-cache` crashes with `KeyError` (and misaligns the batch plan); resuming before warmup ends skips the remaining warmup; `glacier_ood.py:seen_keys()` hardcodes fold 0 instead of `fold_roles(config, fold)`.
19. train_crossencoder.py:60-66,678-691: `--resume` unconditionally instantiates `EpochReads` and reads `reads.jsonl`, crashing with `FileNotFoundError` when resuming `--skip-val` / `--read-fold -1` runs.
20. crossencoder/training.py:483-496 & batches.py:735-752: `--exclude-keys` is silently ignored whenever `--extra-root` is set.
21. crossencoder/model.py:545-547,569,671: `--exclude match` / `--drop match` zeros `matched` and `centred_feature`, but still returns and adds `self.base_scale * centred` into final logits.
22. replay_ranker_kernel.py:146,161 vs matching.py:9,171,242: Patches `batches.MEASURED_SPECTRA` for `--spectra 2` replays, leaving `matching.MEASURED_SPECTRA` stale at `1` (slicing 16 peaks instead of 32).
23. modular/joint.py:223-247 & export_joint.py:63-69: `cross_own` architecture flag is not auto-detected/persisted like `cross_residuals` (fails with `ValueError: weights differ` on config mismatch).
24. training/splits.py:207 & build_roles.py:262-282: `fold_roles` fills `novel=False` (and `nearest=None`) for 100% of hold-out molecules on folds 1–4.
25. refresh_memory.py:31-34: Refreshes from `train_set` instead of `bank_set` and calls `load_side` before `memory.reset()` (crashes on cross-fold checkpoints).
26. pretrain_encoder.py:51,58-62: `--cooldown-from` reuses the base run's exact RNG seed and replays epoch-0 batches.
27. score_e180_replay.py:72,168-172 & np_replay.py:381: Do not truncate guesses to `[:MAX_GUESSES]` (25); `score_e180_replay.py` bootstrap crashes with `TypeError` if any resample has 0 class-2 rows.
28. check_data.py:20,59-65: Omits `roles` and `multiplex` caches from `just data-check` despite both being in `RULE_VERSIONS`.
29. losses.py:32-34: `rewired()` crashes (`topk(2)` out of range) on 1-heavy-atom batches.
30. search.py:46,66-71: `fused_top_scores` crashes on small banks (`len(bank) < 4096`) and uses `int32` bank offsets (`rows * DEPTH`).
31. evaluate_joint_pipeline.py:391-405 & fingerprints.py:190-230: `evaluate_joint_pipeline.py` blends empty MIST rows unconditionally (scaling encoder bits down by `1 - w`); `mist_fragments` crashes on empty batches and doesn't filter non-test adducts.
32. build_bank_extra.py:483 & build_multiplex_training.py:164-182: Empty-chunk `IndexError` in `build_bank_extra.py`; missing `precursor_mz is None` / `peaks.max() <= 0` guards in `build_multiplex_training.py`.

## P3 — Latent Edge Cases & Minor Issues

33. crossencoder/training.py:417-421: `--mask-seen-share < 1.0` ignored for `--add-root`.
34. sample_crossencoder_novo.py:173,192-198: Globs stale higher-numbered shards on re-runs with larger `--chunk`, crashes on empty splits, and omits `joint.fragments`.
35. crossencoder/batches.py:682-684: `combined_plan` crashes (`np.concatenate([])`) if all `pools_b` are empty.
36. joint_novo.py:68-70,146-156: `--mist-weight` CLI flag is silently ignored whenever `blend.json` exists.
37. formula_chain.py:395-430: `FormulaChain.score` lacks an empty-`candidates` guard.
38. analogues.py:42-47,70-72: Neutral-loss bin table clips losses `< -100 Da` for dimer adducts.
39. build_roles.py:194 & build_multiplex_training.py:70: Polars `(pl.col("isomers") == 0).all()` evaluates `True` on `null`s; single-pass block conflict resolution in build_roles.py:321-333 / splits.py:154-165.
40. mist/model.py:14,167: `COUNTS = 255` (`0..254`) vs `uint8` max `255` (latent — current max H is 232).
41. build_retrieval.py:223: Unguarded `counts.max()` on empty extra rows.
42. encoder_ood.py:377-378: Runs `encoder.backbone_tokens(batch)` twice per batch.
43. train_glacier_clean.py:388: Passes logical CUDA device index to `nvidia-smi --id=` (breaks under `CUDA_VISIBLE_DEVICES` remapping).
44. score_ood_benchmarks.py:52-58,288,295-301: `rolled_partners` does not enforce `structures[i] != structures[p]` or Tanimoto `< 0.7`, and `--predicted-dir` overwrites `cache.forward[0]` unconditionally.
45. read_decoder_baseline_ood.py:98-142: Temp `.cache` directory lacks `try/finally` cleanup and collides on shared output stems.

## Verified clean (no change)

Core split isolation (`roles-v2` folds 0–4), `BondDiffusion`, `FormulaChain.decode`, `BitFusion`, Platt calibration (`fit_mist_calibration.py` ↔ `modular/fingerprints.py`), `glacier/joint_training.py`, `build_glacier_magma_cache.py`, `iceberg/graphs.py`, `inference/ranker_iceberg.py`, ranker train-vs-inference scalar/prior/memmap alignment (`predict_ranker.py` ↔ `stages.py` ↔ `batches.py`).
