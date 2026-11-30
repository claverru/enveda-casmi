# Bug list 5 from the user (2026-11-30, second list of the day). Numbers are the reporter's, not verified.

## Already verified by me (main session)
- #1 is real: an uncommitted change made `Cache.eligible(world=0)` require `same_adduct`; `trainable()` is unchanged from sub 69's snapshot, so only reads (board_like etc.) are affected.
- #2 is real in the live tree (the definitive kernel had a freeze-time patch so it ran derivatives).
- #3: the joint loss structure (dead `getattr(outputs, "fusion_loss")`, no direct own_logits loss) is identical in commit cedd832 (Nov 20, joint-novo-roles era). Separately, the definitive joint's encoder differs architecturally from joint-novo-roles' (cross-spectrum `predictor.detector` transformer vs `predictor.own` single-spectrum head + kNN fusion; context 100 → 98 features; list-free formula chain head with Student-t 1.25 ppm vs Gaussian 2 ppm). Those are recipe/architecture choices, NOT bugs to change here.
- #5 is intentional (kernel code frozen before the batch so it matches its pack). No action.

## P0
1. crossencoder/store.py:556-565 `eligible(world=0)` adds `& self.same_adduct[molecules]`, dropping 40–60% of the hardest class-1 molecules from reads and inflating board_like_mrr25 (.6064 → .6479). Fix: revert to `found &= self.has_reference[molecules]`.
2. scripts/pipeline/predict_ranker.py:270-287 skips `write_derivatives` when `options["derivatives"] == False`; crossencoder/store.py:282-283 drops every `deriv_rank >= 0` row unless `derivatives=True` — losing sub 65's zero-shot derivative expansion (+.006 board) for checkpoints without derivative features. Fix: always write zero-shot derivative candidates at inference as sub 65/69 did (check sub 69's snapshot in outputs/kaggle/ranker-roles/dataset-s65-v2-net/code and the definitive kernel's freeze patch in outputs/training/logs/definitive-ranker.sh to match exactly), and decouple keeping `deriv_rank >= 0` rows from enabling derivative scalar features. Avoid adding a flag for a rejected alternative (AGENTS.md).
3. train_joint_pipeline.py:662-672 dead `fusion_loss` branch; `own_logits` unsupervised. Remove the dead branch. Do NOT add new losses (recipe change) — report what supervising own_logits would mean instead.
4. adducts.npz (priors-v2/v3): fit only on enveda-180 → water-loss adduct columns dead (bias -9.33, sigmoid floor), inverted AUC on 5/10 adducts for other libraries. fit_adduct_prior.py:39,150, crossencoder/priors.py:134-142. Fix the fitting script so it fits across all libraries (or water-loss adducts on non-enveda-180 libraries); do NOT refit or overwrite any data on disk — refitting is a data rebuild for later.
5. (intentional, skip)

## P1
6. inference/analogues.py:79-82,132,297-304 and crossencoder/analogue_match.py:133-138: non-finite query coordinates → negative-dimension crash (int64 wrap); AnalogueIndex.load() without precursors.npy breaks all neutral-loss matches. Fix: finite and range guard before `.long()`; track has_precursors or raise.
7. data/dataset.py:310-330, data/gems.py:27-46 `filter_grass()`: drops 69.3% of test peaks; training floor Uniform(0.005,0.015) vs eval 0.005; GeMS unfiltered. Also live encoder dropped signal_level + timstof (100 → 98) and uses OwnBitHead instead of the cross-spectrum BitPredictor. These are recipe/architecture: do NOT change; report evidence and what a change would affect.
8. Electron-mass / calibration skew: data/spectra.py:21-22,102-122 `NEGATIVE_UNCORRECTED` overcorrects spectraverse and mona negative MS2 peaks; GNPS timsTOF positive has uncorrected precursor_mz with corrected MS2; modeling/formula_chain.py:20-21,54-63 Student-t scale 1.25 ppm df 3 penalizes visible-test truths (uncorrected) by -1.335 nats median vs -0.556 under a 2 ppm Gaussian. The hidden test is electron-mass corrected per docs/metadata/competition.md. Fix data-side per-library corrections only if the evidence is clear and the change is confined; formula-head scale is recipe — report, do not change.
9. crossencoder/candidates.py:310-324,346-360: deriv_only and novo_only candidate records never look up the 85.8M pool for coconut/log_cid/substances/articles, so confirmed PubChem rows get log_cid 9.5 with non-zero depositors. Fix: look them up as the other records do.

## P2
10. mist/annotation.py:76-81 subformula_table crashes (IndexError) on 0-heavy-atom formulas (present empty). Guard.
11. scripts/pipeline/pretrain_encoder.py:62-67 `elif args.continue_from` skips resumed_step when resuming an interrupted cooldown (--cooldown-from + --continue-from). Change to `if` (check interplay with the guard added in the previous batch).
12. data/spectra.py:33-50 spectrum_polarity() prefers ionization_mode over a known adduct sign: 6,054 train rows flipped. Prefer the known adduct sign; ionization_mode only for OTHER_ADDUCT. (This changes training data: classify carefully.)
13. crossencoder/training.py:182 stale bit_table kept when resuming/fine-tuning on a different joint pack. Only skip when stage != "fit" or assert it matches.
14. crossencoder/batches.py:286 indexes reference_rows with corrupted labelled ids (bench-definitive/bench-ext structures.parquet has 1,576 charged pool structures with labelled ids 273,784..4,278,814) before masking by usable: guard with np.where(usable, labelled, 0). Report the corrupted-ids root cause in the builder; do not rebuild data.
15. GLACIER ENERGIES (20, 40) vs 60 eV test spectra; >16-spectra cap skew (Encode caps 16, query_arrays/adduct_patterns uncapped up to 621). Report; GLACIER recipe is undecided, do not change energies. Fix the cap inconsistency only if it is a plain bug.

## P3
16. crossencoder/derivatives.py:423-429 `_share()` allocations outside try/finally leak /dev/shm.
17. scripts/pipeline/label_gems_mist.py:355-379,485-688 SharedMemory blocks and Pool created outside try; consumer exception can deadlock producer.
18. data/dataset.py:233-276 Stacked.__getitem__ divergences on s[[]], s[True], s[...], 4-D non-adjacent fancy slices.
