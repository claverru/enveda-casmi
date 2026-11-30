# Bug list from the user (2026-11-30). Measured numbers are the reporter's, not verified.

P0
1. GLACIER `--magma-cache` drops `energy IS NULL` from `fragment_loss` (scripts/adhoc/finetune_glacier.py:347, :711-753): `labelled = (matched & pl.col("energy").is_not_null()).fill_null(False)` excludes GNPS, most of SpectraVerse, 44% of MS-DIAL, Drug+/Masaryk from fragment_loss while supervising 99.94% of enveda-180. Reporter's fix: remove the energy condition (or drop --magma-cache). [Recipe suggestions in the report — e180 weight, np weight, pass caps, batch size, gating metric, always --mask-seen-forward — are NOT bugs and are out of scope.]
2. MIST `subformula_table` (src/enveda_casmi/mist/annotation.py:70-89) can allocate ~6 GB per high-mass multi-heteroatom formula (3.71M heavy combinations at 1,159 Da); lru_cache(maxsize=64) retains ~2.5 GB per entry. Reporter's fix: compute int(np.prod(counts[present]+1)) before np.indices, cap (e.g. 250,000) with empty annotation above the cap, shrink the cache (maxsize=8).

P1
3. Missing `mass_corrections` (±ELECTRON_MASS, peak_shift) on `target_mzs` in both GLACIER training pipelines: scripts/adhoc/finetune_glacier.py:203-274, 527-546 and src/enveda_casmi/glacier/joint_training.py:169-246 (train_glacier_clean.py). ConditionedGlacier predicts electron-corrected masses; cosine_loss uses 0.01 Da bins. Fix: apply the correction to target_mzs in SpectraBatches and JointBatches.
4. Non-finite precursor_mz (NaN) or collision_energy_ev (±inf), or all-null columns, poison whole molecules with NaN: src/enveda_casmi/data/spectra.py:67-101, modeling/encoder.py:50-66, crossencoder/peaks.py:212-220. Fix: cast adduct to pl.String and collision_energy_ev to pl.List(pl.Float64), require is_finite() on precursor_mz/energy/energy_span, fill_nan(None) on neutral_mass, sanitize precursors before the query_arrays mean.
5. GLACIER heavy-atom degree >= 8 → IndexError / CUDA assert: glacier/features.py:269-271,290; glacier/model.py:50,210,610-613. ELEMENTS allow Fe/Co/Si/As/Se/I; GraphNodeFeature uses nn.Embedding(8,...). Embedder.forward clamps max only. Fix: clamp degree to [0,7] in features.py:290 and values.long().clamp(0, COUNTS-1) in model.py:50.

P2
6. crossencoder/analogue_match.py:91-112 and inference/analogues.py:43-57,74-76: unbounded upper bin allocation (bank-peaks-v3 row 201855 precursor 2430333.0 allocates ~2 GB CPU + 1-2 GB GPU). Filter (vals >= -OFFSET) & (vals <= 5000.0); guard empty/negative bins in analogues.py.
7. finetune_glacier.py:53,296: SIDE_INSTRUMENT = "Unknown" but all Multiplex spectra are LC-ESI-Orbitrap. Change to "Orbitrap" (check the instrument vocabulary GLACIER conditions on).
8. crossencoder/peaks.py:362: gc.freeze() without gc.unfreeze() disables cyclic GC for later Kaggle stages. Remove it (or unfreeze after use).
9. glacier/model.py:71,406: unconditional bfloat16 autocast; on T4 (sm_75) bf16 is 1.70x slower than fp16 (18.02 s vs 10.58 s, 0.99999 cosine). Gate bf16 vs fp16 on torch.cuda.get_device_capability(device)[0] >= 8.
10. crossencoder/candidates.py:112-132: empty Registry.table crashes a Polars join (pl.Null vs pl.String). Add schema_overrides={"key": pl.String, "smiles": pl.String}.
11. data/dataset.py:251-267 Stacked.__getitem__: negative OOB wrap, unvalidated bool masks, trailing fancy-index crash. (May already be fixed in the baseline: check first.)
12. scripts/pipeline/pretrain.py:81-121, scripts/pipeline/pretrain_encoder.py:53-83: --cooldown-from with --resume/--continue-from silently clobber each other. Make them mutually exclusive (error).
13. finetune_glacier.py:636-637: embedder.int_to_feat_matrix silently frozen under --magma-cache.

P3
14. evaluation/glacier_ood.py:268-287: unmerged 20/40 eV peaks passed to match_statistics(); wrap with merged(...) as list_read.py does.
15. crossencoder/peaks.py:81: single-linkage np.diff chaining in merged_peaks collapses distinct peaks up to 0.1187 Da apart.
16. crossencoder/candidates.py:620 and store.py:314: mass_error NaN / divide-by-zero when molecule mass is NaN or 0.0.
17. scripts/adhoc/build_topology_targets.py:110-111: ruff SIM117 nested with.
