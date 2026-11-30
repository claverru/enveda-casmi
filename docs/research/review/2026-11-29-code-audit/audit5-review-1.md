# Review 1 of fix pass 1 on bug list 5 (2026-11-30)

Scope: `git diff a2a53f8..HEAD`, 14 fix commits plus `483e864` (the user's review commit). Read-only review; checks ran on CPU (`nice 19`, 4 threads, peak RSS 5.3 GB). Review scripts: `.review/scratch/rv_*.py`.

## Verdicts

| # | Commit | Verdict | Timing class | Right? |
|---|---|---|---|---|
| 1 | ec36e70 | SAFE TO MERGE | BEFORE-PACKS (reads only) | yes |
| 2 | 490e04c | SAFE TO MERGE | KERNEL | yes |
| 3 | b444366 | SAFE TO MERGE | SAFE-NOW | yes |
| 4 | 95676a4 | SAFE TO MERGE | SAFE-NOW code, DATA-REBUILD to take effect | yes |
| 6 | 97251a0 | SAFE TO MERGE | SAFE-NOW | yes for real spectra; not bit-identical at the −3000 edge after 483e864 |
| 9 | 81cfece | SAFE TO MERGE | BEFORE-PACKS + KERNEL | yes |
| 10 | ddc1d59 | SAFE TO MERGE | SAFE-NOW | yes |
| 11 | 729d403 | SAFE TO MERGE | TRAINING (resumed encoder-pretraining cooldowns only) | yes |
| 12 | 0af7118 | SAFE TO MERGE | BEFORE-PACKS | yes; no upstream training path changes |
| 13 | 4526eca | SAFE TO MERGE | SAFE-NOW | yes |
| 14 | 6159b91 | SAFE TO MERGE | SAFE-NOW | yes |
| 16 | e8ff1c1 | SAFE TO MERGE | SAFE-NOW | yes |
| 17 | c8995fc | SAFE TO MERGE | SAFE-NOW | yes |
| 18 | f4588ca | SAFE TO MERGE | SAFE-NOW | yes |
| review | 483e864 | FIX NEEDED: reformat `crossencoder/analogue_match.py:134` (`ruff format --check` fails; the file was clean at baseline). Logic is correct | as the items it touches (#6, #9, #12, #17, #18) | yes, except the #6 edge below |

No commit needs HOLD. The only FIX NEEDED is formatting. Defects, notes and merge conditions:

1. **Formatting (483e864):** `src/enveda_casmi/crossencoder/analogue_match.py:134` is over the line length; `ruff format --check` fails on a file that was formatted at baseline. Reformat it.
2. **#2, derivative-channel rankers in class 1 (not shipped, decide):** the keep line no longer has `world != 0`, the special line still has it. For a `derivatives=True` ranker on a `*-deriv` pack, class-1 derivative-only rows are now kept as ordinary rows: baseline dropped them, sub 69 kept them and made the first four special. This matches the frozen definitive code exactly, and no shipped ranker has the channel. If the channel comes back, pick one behaviour.
3. **#9, merge conditions (not code defects):**
   - A kernel on this code must attach `claverru/casmi-pool-keys` and pass `--pool-keys`; `validate_inputs` now fails at start otherwise. No existing build script does this (`definitive-ranker.sh` is finished, `glacier-fixed-in-69.sh` ships sub 69's snapshot and is unaffected).
   - Ship it only with a ranker trained on a pack whose `candidates` ran on this code; a pre-#9 ranker would see priors on rows that had none in training.
4. **#2 against sub 69 at HEAD:** 490e04c restores the two places this bug changed and equals the definitive kernel; with #9 on top, derivative-only and novo-only rows that are pool members get pool priors that sub 69 left empty (95 of 6,075 and 45 of 2,668 derivative-only rows on the bench packs). Separately, baseline already parses derivative SMILES through `canonical_molecule` with the element filter where sub 69 used `Chem.MolFromSmiles` (2026-11-29 audit batch, also in the definitive kernel); this batch does not touch it.
5. **#9, shared registry:** `structures.parquet` is per set root, so a `candidates` rerun backfills priors for every pack under that root (the bench roots hold many); reads on sibling packs move too once `priors` reruns.
6. **Docs:** no stale text found. The `predict_ranker.py` entry in `scripts/pipeline/INDEX.md` mentions neither the derivatives stage (now unconditional) nor the pool-keys input; `docs/data/registry.md` lists `casmi-pool-keys` as used only by its check kernel. Update both when the first kernel ships with it.
7. **#6 after 483e864:** `_score_specs` now matches query coordinates in [−3000.01, −3000) that baseline dropped. No real fragment m/z or neutral loss reaches −3000, so outputs are the same in practice; the "identical for all finite inputs" claim no longer holds literally.

## Evidence per commit

### #2 — zero-shot derivatives (highest weight)

- Three-tree comparison (sub 69 snapshot `dataset-s65-v2-net/code`, frozen definitive code `definitive-ranker.state/code` + `dataset-definitive/code/scripts/pipeline/predict_ranker.py`, clone):
  - `store.py` keep line is the exact text of sub 69 and of the freeze patch.
  - `predict_ranker.py` differs from the definitive kernel's only by the `if True:` wrapper, the `--network` kernel patch (kept out of the tree, as before) and `--pool-keys` (#9). The `write_derivatives` call and its arguments (`worlds=(1,)`, `split=SPLIT`, `exclude_holdout_noncoc=False`) are the same as sub 69's.
  - `derivatives.py` differs from sub 69's only in the worker pool (fork → spawn with shared memory, #16 cleanup); thresholds and defaults are the same.
- `Lists` built by the four trees (snapshot, frozen, baseline, clone) on `bench-ext` and `bench-multims2`, packs `definitive` and `definitive-deriv`, three worlds (`rv_lists.py`, `rv_lists_cmp.py`), all arrays compared:

  | Case | clone vs sub 69 | clone vs frozen | clone vs baseline |
  |---|---|---|---|
  | `derivatives=False`, any pack, any world | identical | identical | derivative rows restored on `*-deriv` (e.g. bench-ext class 2: 82,015 → 88,136 rows) |
  | `derivatives=True`, classes 2 and 3 | identical | identical | identical |
  | `derivatives=True`, class 1 | `special` differs (872 and 880 rows) | identical | rows kept that baseline dropped |
  | pack without derivative rows | identical | identical | identical |

- Fold-0 `definitive` pack: 0 derivative rows in all three candidate files, so its training and reads do not change (confirmed by a projected scan). `roles-zderiv` and the bench `*-deriv` packs hold derivative rows in all three classes; reads and training of derivative-less rankers on them change, as the fixer says.
- The kernel writes derivatives for class 2 only, so class-1 lists at inference have none under either rule.
- Candidate side: `drawn_derivs` and `deriv_records` equal sub 69's (its stage lives in the snapshot's `scripts/adhoc/build_crossencoder_caches.py`) except for #9's priors argument; see note 4 above for the two differences from sub 69 that remain at HEAD.
- Ranker-only code; nothing the encoder, MIST, joint or GLACIER trainings read.

### #9 — pool priors by key

- Correctness: keys in `keys.parquet` are `k1` UInt64, `k2` UInt16, 85,762,833 rows = pool size; `key_codes` gives the same dtypes and keeps order, so `wanted.gather(place)` is right. `prior_features` column order (coconut, log CID with the 9.5 default, log1p substances, log1p articles) matches `pool_structures` and the `Structure` fields. Graph pool wins over retrieval rows by the anti-join. No duplicate keys among 215,132 sampled pool hits; the rows table has no null, malformed or duplicate keys.
- All call sites of `world_frame`, `molecule_entries`, `novo_records`, `deriv_records` pass the new positional `priors`; the only `Candidates` stage callers are `stages.py` and `predict_ranker.py`.
- Speed and memory (`rv_size9.py`, 4 threads, real pool): 200,000 keys 2.7 s, +1.5 GB peak; 3,000,000 keys (fold-0 scale) 11.8 s, +3.0 GB peak (5.3 GB total with the rows table loaded). Fine for the kernel; on the workstation the `candidates` stage needs about 3 GB more beside training.
- Kernel claim confirmed: `casmi-structure-pool` v2 has no `keys.parquet` (registry), `casmi-pool-keys` v1 exists and is the same file. 483e864 moves the failure to `validate_inputs`, before any stage runs.
- Size of the effect (`rv_deriv_pool.py`, class-2 lists of the bench `definitive-deriv` packs): of the prior-less derivative-only rows 95 of 6,075 (bench-ext) and 45 of 2,668 (bench-multims2) are in the pool; of novo-only rows 43 of 14,292 and 20 of 6,896. It touches 46 of 627 and 20 of 358 lists; one truth row.
- Timing: the registry is backfilled on a `candidates` rerun (`Registry.add`), then `priors` must rerun. Ranker-only.

### #12 — polarity rule

- Every `spectrum_polarity` call that passes modes: `crossencoder/worlds.py` (`banked_spectra`, `ban_pool` → `own_references` → `reference.npy`), `crossencoder/library_match.py` (`build_bank_peaks`, query peaks), `inference/analogues.py` (`reference_rows` → `AnalogueIndex.from_rows`). All are ranker set or pack stages. Calls without modes are unchanged (checked on 2.5M rows).
- No path into encoder, MIST, joint or GLACIER training, and no `RULE_VERSIONS` cache kind is touched: `data/spectra.py`'s arrays, shifts and features do not call the function.
- `rv_check12.py` on `labelled_spectra` (count > 0, 2,515,829 rows): 6,022 rows change, all with a known adduct; the 17,843 other-adduct rows keep the mode. 116 of 273,602 structures change polarity coverage (96 lose a side, 35 gain one).
- `adduct_id` is never negative (`fill_null(OTHER_ADDUCT)`), so 483e864's sentinel branch changes nothing on real data.
- The kernel writes an all-false `reference.npy`; the kernel changes only through library-match rankers' bank.

### #1

- `eligible` is the text of sub 69's snapshot. `trainable` still uses `same_adduct`, so it is not dead. Callers are reads and scoring only (`training.py:534`, `train_crossencoder.py:820`, `score_ood_benchmarks.py:329`, `references.py:247`, `build_crossencoder_caches.py:570`, `predict_ranker.py:617` for class 2). Training batches come from `trainable`.

### #4

- Script only; nothing imports it and nothing was written. Molecule id `m{structure}-{ingest_lib}` is the id `sets.py:102` uses; the validation split stays by structure key hash; features (`context_matrix`, fingerprint bits) are the ones `priors.py` applies. Memory grows with the molecule count (512 bytes each), not a concern.

### #6

- `matched` and `_score_specs` (97251a0): fixer's 200 random trials plus boundary probes around −3000 and 5000 in float32 and float64 (`rv_check6.py`) are identical to baseline; NaN, ±inf and 1e30 give zeros.
- 483e864's lower bound: see defect 4 (`rv_check6b.py`: −3000.008 and −3000.004 now score .5, baseline 0).
- `AnalogueIndex.load` and `write_references` have no caller; `from_rows` always passes precursors.

### #13

- Resume and cooldown call `module.load_state_dict` before `trainer.fit`, so `setup("fit")` runs after the weights load and the pack's table replaces the checkpoint's. `attach_inputs` also reloads `strength_weight` and `strength_bias` from the same file. Scoring and the kernel keep the checkpoint's table.

### #14

- Unusable rows were already masked to −1 after the lookup, so outputs are identical; `references.py:269` filters by `bank` first and the corrupted rows have `bank=0`.

### #10, #18 (read by the upstream trainings)

- #10: identical when a heavy atom is present (the reshape is the same); only the formerly crashing input changes.
- #18 (`rv_check18.py`, 12,546 key × shape × dtype × split cases against baseline and numpy, final HEAD): 10,698 identical in bytes, dtype, shape and type; no previously correct result changes; 624 formerly failing or wrong cases now match numpy; `True`, `None`, `...`, float scalars and 0-D float or bool arrays now raise where baseline returned a wrong row or a TypeError. No call site indexes a store with a slice plus fancy columns, so the new materialising branch is not on a hot path.
- The next MIST folds in `mist-local12.sh` run from the live tree: #10 and #18 give them identical inputs, #12 is not on their path.

### #3, #11, #16, #17

- #3: no `fusion_loss` anywhere in `src` or `scripts`; outputs identical.
- #11: seed differs only with both `--cooldown-from` and `--continue-from`; no running or queued job uses `pretrain_encoder.py`.
- #16: blocks are released on any failure, normal path unchanged.
- #17: `git diff -w` is 23 insertions and 2 deletions; the normal path is unchanged; cleanup drains `ready_q` and feeds `free_q` until the producer ends, which it does after its current chunk.

## Running jobs

- The review wrote nothing outside `.review/`: no bytecode caches were created under the snapshot or frozen code folders (checked by modification time).

- `finetune_mist.py` fold 2 (running) and the rest of `mist-local12.sh`: unaffected.
- `glacier-fixed-in-69.sh`: builds from sub 69's snapshot, unaffected.
- `definitive-ranker.sh` is finished; its freeze patches would fail on the merged tree and must not be reused.
