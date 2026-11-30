# Review 1 of fix pass 1 (2026-11-30)

Scope: `git diff 4353642..HEAD`, 18 commits (the 17 of the fix pass plus `36d7afe`, the user's cap change). Read-only;
checks ran on CPU (4 threads, nice 19). Scripts: `.review/scratch/r1_*.py`.

No commit needs a code fix. Two are held as planned (#9, #15). `RULE_VERSIONS` is untouched (`config.py` has no diff),
ruff passes on all changed files, no comments or docstrings were added.

## Verdicts

| # | Commit | Verdict | Fixer's classification |
|---|---|---|---|
| 1 | 0f22e9c | SAFE TO MERGE | Right (training only) |
| 3 | ec2063c | SAFE TO MERGE, goes in despite the table caveat | Right (training only) |
| 2 | b69cc1f + 36d7afe | SAFE TO MERGE | Right for b69cc1f alone; with 36d7afe no longer output-preserving for 54 labelled and 661 GeMS formulas (32 spectra in all) |
| 4 | 1b0d393 | SAFE TO MERGE | Right (output-preserving, checked on every raw row) |
| 5 | 39c11fa | SAFE TO MERGE | Right |
| 7 | 5df01fd | SAFE TO MERGE | Right (training only) |
| 8 | 607b36f | SAFE TO MERGE | Right |
| 6 | be19b3e | SAFE TO MERGE | Right (preserving below 5,000 Da) |
| 11 | 7b9e44d | SAFE TO MERGE | Right |
| 10 | e42f064 | SAFE TO MERGE | Right |
| 16 | e7c0f17 | SAFE TO MERGE | Right |
| 12 | 327f64f, 3c06737 | SAFE TO MERGE | Right; the guard is partial (below) |
| 14 | a9e1876 | SAFE TO MERGE | Eval-only in code, but it moves the fine-tune stop-rule reads |
| 17 | 29dcb11 | SAFE TO MERGE | Right |
| 9 | d2c4887 | HOLD | Right (inference on sm < 8); fp16 path never run |
| 15 | 4310e83 (+ guard in 36d7afe) | HOLD | Right (changes pack features and kernel queries) |

## 1. 0f22e9c — fragment loss on rows without an energy

- **Same input in both paths.** `joint_step` calls `model.embedding(batch)` once; `root`/`nodes` feed both
  `slot_states` → `fragment_loss` and `intensities` → `cosine_loss`. A null energy goes
  `fill_null(nan)` → `collate` (`torch.tensor(energies)`, untouched) → `sin/cos(NaN)` → `torch.where(isnan, collision_embed_merged)`.
  Run on CPU with the released weights: a NaN energy gives finite embeddings and a finite spectrum.
- **Targets of the new rows are valid.** In `magma-cache-all` the 273,026 null-energy rows have `boundary_count` 1–200
  (none 0, so no division by zero in `fragment_loss`; 200 = the decoder's slot count).
- **Plan and weighting unchanged.** `pass_batches` reads `index`, `atoms`, `structure`, `adduct`, `band`, `is_np`,
  `ingest_lib`; none change. `frag` is a mean over labelled rows times the same `FRAG_WEIGHT × frag_schedule`. The only
  side effect is the documented one: the 197,593 newly labelled rows are featurised from the tree SMILES (same canonical
  molecule, the atom order the masks index), as the other labelled rows already were. About 14% more Hungarian work a step.
- The removed stat `magma_rows_with_energy` has no reader.

## 2. ec2063c — electron mass on GLACIER targets

- **Convention.** `ConditionedGlacier` outputs true ion m/z: `adduct_mass_shifts` holds `ADDUCT_MASSES` (∓e⁻ included)
  and the bare ±e⁻ column. `mzs.npy` is raw. The MAGMa trees were matched on `mz + peak_shift` with the same table
  (`magma_labels_kernel.py:321–353`), and the encoder, MIST annotations and ranker references all use `mzs + peak_shift`.
  So the fix puts the intensity targets on the same peaks the fragment targets were built from.
- **Precursor m/z** plays no part: neither GLACIER pipeline reads the precursor or `precursor_shift`; the model's
  parent ion comes from the structure plus `ADDUCT_MASSES`. The residuals below are measured on that ion's peak.
- **Sign.** Positive rows of enveda-180 / enveda-np-examples get −e⁻, negative rows of mona, msdial, pluskal, riken,
  spectraverse get +e⁻, zeros stay zero. On all 1,870,732 cache rows the `JointBatches` shift equals `mass_corrections`
  on the spectra cache (0 differences; 610,104 at −e⁻, 233,036 at +e⁻). `ADDUCT_POSITIONS ⊆ ADDUCT_IDS`;
  `train_glacier_clean` passes `cache.spectra`, which has `ingest_lib`. Multiplex gets 0, correctly: its [M+H]+ precursor
  peak sits at −0.23 mDa.
- **The caveat is real** (median residual of the precursor-ion peak, mDa, before → after, up to 1,500 spectra each):

  | Library, adduct | Rows | Before | After | Read |
  |---|---|---|---|---|
  | enveda-180 [M+H]+ | 588,507 | +0.60 | +0.05 | fixed |
  | pluskal [M-H]- | 133,911 | −0.68 | −0.13 | fixed |
  | pluskal [M+CH2O2-H]- / [M+Cl]- | 73,806 | −0.78 / −0.71 | −0.24 / −0.16 | fixed |
  | msdial [M-H]- | 14,494 | −0.35 | +0.20 | mixed (QTOF, QFT uncorrected; ITFT, TOF, unnamed corrected) |
  | riken [M-H]- | 34,755 | −0.28 | +0.27 | mixed (QTOF uncorrected; QFT, ITFT corrected) |
  | spectraverse [M-H]- | 12,697 | −0.16 | +0.39 | mixed |
  | mona [M-H]- | 22,192 | −0.06 | +0.49 | wrong: already corrected in three of its four large instrument groups (ESI-QFT, 6,544 rows, is ambiguous at −0.22) |

- **Still goes in.** Of the 907,081 shifted test-adduct rows, 818k (enveda-180 and pluskal, 90%) are verifiably
  corrected; mona negative is 23,035 rows (2.5% of the shifted rows, 1.1% of all), moved 0.55 mDa the wrong way, which
  flips about 5% of its peaks across a 0.01 Da bin. Fixing the table is a separate change: it is shared with the MAGMa
  labels, the spectra consumers and the ranker references, so it means rebuilds, not a GLACIER-only patch.

## 3. b69cc1f + 36d7afe — MIST subformula caps

- **b69cc1f alone** changes no annotation: old vs new `annotate` is bit-identical on 4,300 real labelled rows (300 of them
  900–1,500 Da), and both callers of `subformula_table` (`assign`, `label_gems_mist._annotate_task`) guard the empty
  table. The `label_gems_mist` reorder writes the same values.
- **With 36d7afe (250k heavy, 10M rows) real formulas change to formula-only tokens:**

  | Set | Formulas over a cap | Mass range | Spectra affected |
  |---|---|---|---|
  | Labelled structures | 54 of 50,687 (4 heavy, 50 rows); 61 structures | 1,633–3,400 Da | 16 of 2,170,709 test-adduct rows |
  | Multiplex side structures | 0 of 12,810 | — | 0 |
  | GeMS pool | 661 of 2,573,590 (596 heavy, 65 rows) | 804–1,446 Da (5 below 1,000) | 16 of 41,951,922 spectra (17 candidate slots) |
  | Kaggle test | 0 | visible test precursors ≤ 460 Da | 0 |

  In the caches that exist today the count is smaller still: the current MIST cache `mist/annotations-64-roles-v2`
  has 7 of 1,571,736 rows with a capped true formula; `joint-annotations-64-v2` and `-64-clean-fold0` have 0 capped
  formulas among the truth and the encoder's 3 other candidates of every structure. For MIST training this is a
  handful of rows far above the test mass range: no effect worth a rebuild. Kaggle inference is untouched.
- **Rule version.** Strictly, `build_mist_annotations.py` now writes different tokens for those 7 rows under the same
  settings, which is what the `RULE_VERSIONS` rule covers (`mist-annotations`); the joint caches and their rule are
  unaffected. The table was left unchanged as ordered. This is a decision to confirm, not a code defect.
- **Memory is now bounded.** A table at the row cap retains 280 MB and peaks near 0.6 GB while it is built (measured:
  6.8M rows → 191 MB retained, 414 MB peak); the heavy stage is at most 250k × 10 int16. Eight cached tables are at
  most 2.2 GB a process, so 54 GB in theory across `label_gems_mist`'s 24 default workers; in practice tables above
  100 MB need formulas above about 1,500 Da and the GeMS pool ends at 1,517 Da (a 1,091 Da formula retains 53 MB). The reporter's 3.71M-heavy formula now returns before `np.indices`.

## 4. The rest

- **1b0d393 (#4).** Old vs new `spectrum_features` are identical in schema and values on all 2,539,608 train rows and
  the 1,213 test rows. No raw row has a non-finite precursor or energy, and the built `multiplex-v2`, `bank-extra-v2` and
  `spectra-v3` tables have none either, so no cache content changes and no rule bump is due. Synthetic NaN/inf
  precursor, inf energy and all-null columns give null mass, −1 energy, 0 span; the old code raised on all-null columns.
  `query_arrays` reads the raw `precursor_mz` column, so its finite filter is live.
- **39c11fa (#5).** The degree table is `nn.Embedding(8)` with no offset, in the released checkpoint too (8 × 256). A
  degree-9 Fe molecule now maps to 7 and runs through the released model on CPU with finite output. Degrees below 8 and
  non-negative counts are unchanged.
- **5df01fd (#7).** The released checkpoint's `instrument_embedder` is a fixed 4 × 4 identity (a one-hot); the slot
  order Orbitrap, QTOF, IT-FT, Unknown is the port's `INSTRUMENT_IDS`, documented from ms-pred in `forward-model-bets.md`.
  On fold 0 the change moves 45,285 rows from Unknown (51,806 capped rows a pass before) to Orbitrap. Multiplex is LC-ESI-Orbitrap positive, and inference maps that text
  to Orbitrap. The two ICEBERG builders that import `training_rows` drop Multiplex, so they are unaffected.
- **607b36f (#8).** `unfreeze` in a `finally` per chunk; no output effect.
- **be19b3e (#6).** Queries past the shorter index clamp to `starts[last]` and get length 0, so no crash. Only
  coordinates above 5,000 lose matches.
- **7b9e44d (#11).** 34 index forms against numpy and the old class: every form that worked is unchanged; out-of-range
  negatives and short masks now raise as numpy does; trailing fancy indices now match numpy.
- **e42f064 (#10).** An empty `Registry.table` joins and returns String columns; non-empty unchanged.
- **e7c0f17 (#16).** Bit-identical for finite positive masses (the column is cast to Float32 as before). NaN, zero and
  negative masses give inf and feature 1.0 instead of NaN or a large negative feature.
- **327f64f / 3c06737 (#12).** Correct for the misuse it targets, and the check runs before any file is touched.
  Two limits to know: a constant-run checkpoint whose step is below `--cooldown-steps` still passes, and resuming an
  already finished cooldown now raises instead of being a no-op.
- **a9e1876 (#14).** `merged` drops zero heights and sums duplicates as `list_read` does. The reads feed
  `finetune_glacier`'s stop rule, so reads before and after the merge must not share one history.

## 5. Held back

- **d2c4887 (#9).** Masses stay fp32 by construction; only activations go to fp16. No overflow is evident in the code,
  but the path was never run. If one occurred, `predict` would hide it: NaN heights win `topk` and are then zeroed by
  the `isfinite` filter, giving a silently empty spectrum. Before release, count non-finite values on a T4 once. Stores
  built on the 3090 stay bf16, so the kernel would score fp16 predictions against a ranker trained on bf16 ones.
- **4310e83 (#15).** The grouping equals a brute-force greedy split on 2,000 random cases and no group spans more than
  0.01. Two peaks of adjacent groups can still sit within 0.01 of each other. Packs and ranker must be rebuilt
  together. The empty guard added in 36d7afe is unreachable from `merged_peaks`, which returns early on empty input.

## Merge notes

- #1, #3, #7 and #14 change GLACIER fine-tune labels, targets, Multiplex conditioning and reads. They apply to new
  runs; a run started before the merge should not be resumed across it.
- Docs: `upstream-rebuild.md` records #1 and #7 but not #3 (targets move on 45% of the MAGMa cache rows) or #14
  (reads not comparable with earlier ones). Not blocking; worth one line each.
- Follow-up outside this batch: mona negative in `NEGATIVE_UNCORRECTED` (and the mixed riken, msdial, spectraverse
  negative entries).
