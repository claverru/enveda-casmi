# Fix pass 2

Fixes the defects in review-1.md. ruff check and py_compile pass on every changed file. Nothing was run on data.

## Defects

1. Item 44, rolled partners. `scripts/adhoc/score_ood_benchmarks.py`: new `distinct_partners` (restores `ROLLED_SEED`), called in `Score.cli_cmd` after `cache.open()`. It keeps the cache's stored partner where that partner has `structure >= 0` and a different structure from the molecule. Every other molecule (stored partner is itself, or has `structure < 0`) gets a seeded random molecule from the `structure >= 0` pool whose structure differs. A molecule is never scored against itself, and a molecule with `structure < 0` is never a partner. Raises if the suite has fewer than two distinct valid structures.
2. Item 12, timstof-heldout. `scripts/tools/build_timstof_heldout.py`: `molecule_id` is assigned right after the join, before the ppm filter, so surviving molecules keep their ids. Molecules left with no spectra drop out because `molecules` is aggregated from the filtered frame. Nothing rebuilt. A rebuild of timstof-heldout must go together with a `RULE_VERSIONS["roles"]` bump, because `build_roles.py` reads `timstof-heldout/molecules.parquet` (`heldout_332`) and a rebuild changes the roles table under the same name.
3. Item 18, glacier strict flags. `evaluation/glacier_ood.py`: `seen_keys(roles: pl.DataFrame)` returns the training-role blocks only; `V14_HELD_OUT`, `ROLES` and the `v14_held_out` parameter are gone; `GlacierOODEvaluator` takes `roles` as its first argument. `fold_roles(load_config(config), fold)` is passed at the three `train_glacier_clean.py` sites (`ReadRun.cli_cmd`, `Reads.read`, `cooldown`), in `finetune_glacier.py` and in `read_glacier_ood.py`. `ReadRun` and `ReadCLI` gain `--config` / `--fold` (replacing `--roles` / `--v14-held-out`). `scripts/adhoc/INDEX.md` line updated.
4. Item 10, water-loss annotation. Kept as is. See the rebuild list.
5. Item 9, dimer shift. `scripts/adhoc/finetune_decoder_standalone.py` (`all_rows` group median) and `scripts/adhoc/fit_mist_calibration.py` (same expression; review found it unaffected, fixed for consistency): the shift is divided by the adduct multiplicity through a `MULTIPLICITY` map. rg found no other occurrence of the pattern.
6. Item 31, `mist_fragments`. `modular/fingerprints.py`: non-test adducts are dropped before owners, starts and slots are computed; the `isin` term left `kept`.
7. Item 4, folds 1-4. `evaluation/encoder_ood.py` `evaluate`: the three `ood/reframe_*` keys are computed only when `reframe_structures` is non-empty; per-subset keys are written only for subsets with valid molecules. The callback print uses `.get(..., nan)` for the reframe fields. Fold 0 output is unchanged.
8. Item 13, reflected donors. `training/encoder_pretraining.py` `donors`: an out-of-range placement flips to the other side (`rank - steps * signs`) instead of reflecting, so a donor is never the spectrum itself. The final clamp remains and only matters when the batch is smaller than the donor window.
9. Item 16, formatting. `scripts/adhoc/score_ood_benchmarks.py`: the six formatting-only hunks are reverted. The `GLACIER` import, `RANK_CAP` and the item-16 and item-44 logic stay.
10. Item 38: no change. It does not affect outputs.

## Rebuild list (item 10, water-loss annotation)

Every artifact built with the old `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-` fragment tokens must be rebuilt or retrained after this batch:
- MIST annotation caches (`build_mist_annotations.py` output)
- GeMS MIST label caches (`label_gems_mist.py`)
- MIST fine-tunes (all checkpoints)
- joint annotation caches (`build_joint_annotations.py` output)
- the joint checkpoint, and anything exported from it (`export_joint.py` bundles, retrieval exports)

Other stale artifacts from pass 1 are unchanged: crossencoder lists / `banned.npz` (item 1), ICEBERG and GLACIER stores with m/z <= 0 peaks (item 11), and timstof-heldout (item 12, with the roles bump above).
