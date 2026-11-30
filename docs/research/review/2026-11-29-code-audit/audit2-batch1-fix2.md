# Batch 1 fixes, pass 2 (baseline fae249a, pass 1 6df69de)

Smoke scripts: /tmp/scratchpad/batch1-smoke2 (s1_annotation.py, s1b_real.py, s2_blend_loss_aug.py, s3_guards.py). Run as
`PYTHONPATH=$PWD/src:$PWD CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python <script>` from the fixes2 tree (the .venv alone resolves enveda_casmi to the live repo). CPU only; nothing written under data/ or outputs/. No GPU run of train_joint_pipeline (JointModule not instantiated); its pieces were exercised separately.

## 1.1 Water-loss skip path (src/enveda_casmi/mist/annotation.py, assign)
Skip branch returns `np.zeros(mzs.shape, bool)`, `np.zeros((*mzs.shape, len(counts)), np.int16)`.
- s1_annotation.py (groups of 2-7 rows, O<k, H<2k, both polarities, plus an ok group): no crash; skipped groups 0 fragments, the ok group 6.
- s1b_real.py (real rows of joint-annotations-64-clean-fold0, labelled, truth formula with O<k or H<2k, several spectra per structure): `[M-2H2O+H]+` 79 rows, 15 structures with >1 spectrum: no crash, 0 fragments, CLS == M; `[M-H2O+H]+` 30 rows, 4 structures with >1 spectrum: same; `[M-H2O-H]-` has no such labelled row.

## 1.2 No re-stamping of old checkpoints
- train_joint_pipeline.py JointModule.__init__: the override of the rule is gone; `self.joint.fingerprint.require_annotation_rule()` right after `JointModel.released`. A rule-1 `--fingerprint` is refused (frozen or not); the unused `manifest_rule_version` import is gone. The cache is held to the current rule by `require_inputs` in `training_rows`.
- JointModule.on_load_checkpoint (`--resume` weights-only, Lightning full resume, `--cooldown-from`): raises unless `checkpoint["fingerprint_settings"].get("annotation_rule_version", 1)` equals the run's rule.
- finetune_mist.py FinetuneModule.on_load_checkpoint (reached by cooldown_start): same check on `checkpoint["mist"]["settings"]`.
- s3_guards.py: finetune cooldown with a rule-1 checkpoint -> "refused: checkpoint was trained on annotation rule 1, this run on rule 2"; rule 2 accepted. Joint hook: checkpoint without the field -> refused, with 2 -> accepted. Real MIST outputs/experiments/mist/finetune-merged-64-roles/cooldown/step-15792 loads as rule 1 and `require_annotation_rule` raises (the call train_joint_pipeline now makes).

## 2. Plain 0.5/0.5 blend, no Platt
- modular/joint.py: `MIST_WEIGHT = 0.5` is the one constant; `blend(bits, mist)` is the one formula. Removed BLEND_CONFIG, BLEND_EPS, blend_calibrated, load_blend, blend_by, `JointModel.blend`, the blend check in `JointModel.load`, `Switches.mist_weight`, the `mist_weight == 0` encoder-only branch and `JointModel.formula(formula_only)` / `SpectrumEncoder.encode_molecule(formula_only)` (modeling/encoder.py), the only users of which were the frozen-encoder + weight-1 corner (joint.py:391). No flag can produce it any more; the `encoded.bits is None` branch is gone.
- modular/fingerprints.py: `apply_blend(encoder_bits, fingerprints, has_mist)` and `blended_mist_fingerprints(...)` lose `blend_cfg` / `mist_weight`; molecules without MIST keep the encoder-bits fallback.
- crossencoder/queries.py: `MIST_WEIGHT` and the blend arguments removed (feeds predict_ranker encode, the crossencoder encode stage, sample_crossencoder_novo). scripts/pipeline/joint_novo.py: dead `mist_weight=` and `blend_cfg=` removed. sample_joint_novo_lists.py: `filtered_mist_fingerprints` + `apply_blend` (adds the no-MIST fallback). evaluate_joint_pipeline.py: `--mist-weight` removed, `apply_blend(bits, mist, present)`.
- train_joint_pipeline.py: `--blend` removed; OODRead no longer takes a blend and always blends; MIST optimizer group and `losses["fingerprint"]` depend only on `--frozen-mist`; `checkpoint["blend"]` no longer saved.
- export_joint.py, export_retrieval.py (`--blend` removed), finetune_decoder_standalone.py (`--blend` removed from cache and assemble, `blend.json` and the recorded blend gone): no blend.json written. scripts/adhoc/fit_mist_calibration.py (the Platt fitter) deleted with its INDEX row. Descriptions and both INDEX.md files updated.
- Old exports with blend.json are old weights, refused by the rule guard; nothing reads blend.json.
- s2_blend_loss_aug.py (tiny in-memory example, real `JointModel.forward` with stubbed encoder/MIST, 3 molecules, 5 MIST inputs, 4 candidates): training forward == 0.5 enc + 0.5 formula-mixed MIST (max abs diff 0.0); inference `apply_blend` == 0.5 enc + 0.5 mist on covered molecules, equals the training output on them, and the molecule without MIST returns the encoder bits exactly.

## 3. MIST loss in joint training: BCE at 0.1
train_joint_pipeline.py: `bit_bce` (probabilities clamped to [1e-6, 1-1e-6], mean over inputs and bits, the encoder BCE's convention) and `fingerprint_bce_loss(outputs, target)` = BCE(final) + ITERATIVE_WEIGHT (0.4, imported from finetune_mist) x sum over intermediate predictions of BCE against `target.view(n, -1, bits).amax(1)`: the structure and weights of `fingerprint_loss` / `iterative_loss`. Used in `losses["fingerprint"]` at FINGERPRINT_WEIGHT 0.1 on the truth annotation; the encoder bit BCE (0.1) is unchanged; finetune_mist's loss is unchanged and no longer imported by the joint.
s2: loss 1.4829516 == F.binary_cross_entropy(final) + 0.4 F.binary_cross_entropy(mid); gradients finite; saturated 0/1 probabilities stay finite.

## 4. Encoder input augmentation (joint training only)
- finetune_mist.py: the body of `augmented` is now `augment_intensities`; `augmented = torch.compile(augment_intensities)` keeps MIST's compiled call unchanged. Identical function, so same SPECTRUM_PROBABILITY 0.5, INTENSITY_JITTER 0.2, PEAK_DROP 0.1.
- train_joint_pipeline.py `augmented_peaks(batch)`, called once in `JointDataset.collate` right after `MoleculeDataset.collate` (CPU, in the loader workers; JointDataset is only built for training, OODRead and every evaluation use `spectrum_tensors` directly and never reach it). It runs `augment_intensities` on `batch["intensities"]` with a zero column prepended (the function reserves column 0 for MIST's CLS token; the encoder's peak columns carry no CLS, the precursor is a separate token in `peaks.py`, so every peak is augmentable and the precursor is untouched).
- Derived features: the encoder computes strengths inside `peaks.py` as intensities / row max (no precomputed ranks), so renormalisation after jitter and drop is automatic; the function's own renormalisation to 1 is harmless. A dropped peak must really leave the sequence (the packed layout sizes by `peak_tokens`), so its m/z is zeroed too (padding is `mzs <= 0`), and `peak_tokens` and `token_width` are recomputed from the new mask with the dataset's own `peak_tokens` / `token_layout`. The grass-floor augmentation of `filter_grass` still runs first; the new one acts on the surviving peaks.
- s2 on 64 real spectra (2 per molecule): 31 spectra changed (about half), 135 of 2,702 valid peaks dropped, zeroed intensity <=> zeroed m/z, unchanged spectra bit-identical, peak_tokens 2,766 -> 2,631 == recount, token_width recount equal, precursors untouched, max strength 1 in every spectrum. The only caller of `augmented_peaks` is `JointDataset.collate`; the eval path (`spectrum_tensors`, as OODRead uses) is deterministic and unaugmented (identical on two calls).
- Applies also under `--frozen-encoder` (the encoder bits then see augmented input, like MIST under `--frozen-mist`).

## Descriptions
train_joint_pipeline CLI (blend, MIST BCE, encoder augmentation), joint_novo, export_joint, export_retrieval, finetune_decoder_standalone (cache, train, assemble, group), sample_joint_novo_lists, scripts/adhoc/INDEX.md and scripts/pipeline/INDEX.md.

## Checks
`ruff check` clean on every changed file; `py_compile` and `--help` pass on train_joint_pipeline, finetune_mist, finetune_decoder_standalone (and assemble), sample_joint_novo_lists, evaluate_joint_pipeline, export_joint, export_retrieval, joint_novo, sample_crossencoder_novo, predict_ranker. Callers checked with rg: no remaining blend_cfg, mist_weight (blend), blend_by, load_blend, BLEND_CONFIG, blend.json, --blend or --mist-weight.

## Not done / flagged
- Not run: a GPU step of train_joint_pipeline (no GPU allowed); the compiled `losses` path with the new loss was checked eagerly only.
- Review items 4, 5, 7 (shortlist rule check, GLACIER overlay, docs) are untouched; docs/ is absent from this tree, so mentions of `--blend` / `--mist-weight` in live docs remain to fix at merge.
- A MIST bundle for retrieval (export_retrieval) from an existing rule-1 MIST is refused as before.
