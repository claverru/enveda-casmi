# Batch 1: MIST annotation and joint training (audit 2, 2026-11-29)

Fix these before the MIST and joint annotation caches are rebuilt.

## A. Incomplete water-loss annotation fix (mist/annotation.py:101-119)
`assign()` still enumerates `subformula_table(M)` instead of `M - k*H2O` for the water-loss adducts `[M-H2O+H]+` (k=1), `[M-2H2O+H]+` (k=2) and `[M-H2O-H]-` (k=1). It never rejects parent formulas with `O < k` or `H < 2k`. On 200 spectra per adduct, 3.8–6.2% of the assigned water-loss fragment peaks get physically impossible subformulas, with more O or H than the isolated `M - k*H2O` precursor ion holds.

Fix: for water-loss adducts, annotate fragment peaks as `[F+H]+` / `[F-H]-` subformulas of `M - k*H2O`, and skip the spectrum's fragments when `O < k` or `H < 2k`. Check how the precursor (CLS) token is built for these adducts so it stays consistent.

## B. Annotation rule version not recorded in checkpoints (#4)
`RULE_VERSIONS["mist-annotations"] = 2` blocks training on stale caches. But neither `Mist.settings` nor `JointModel` records or validates the annotation rule a checkpoint was trained on, at load, export or inference. Measured on `outputs/kaggle/joint-clean-fold0/dataset/joint.pt` (n=64 per adduct): cosine to truth drops −.011 on `[M-H2O+H]+`, −.016 on `[M-2H2O+H]+` and −.015 on `[M-H2O-H]-` under the new rule.

Fix:
- record `annotation_rule_version` in the MIST settings: in finetune_mist.py and in joint training and export, from the annotation cache manifest;
- everywhere MIST tokens are built for inference with a checkpoint (scripts/pipeline/joint_novo.py, predict_ranker.py's encode path, modular/fingerprints.py and the evaluation readers), refuse when the checkpoint's recorded version differs from `RULE_VERSIONS["mist-annotations"]`;
- treat a checkpoint without the field as version 1 (the old rule), which is refused. No dispatch to the old rule: old checkpoints are being retrained.

## C. Platt blend: train/inference mismatch (#3)
`JointModel.forward()` (modular/joint.py:373) trains the decoder on the uncalibrated 0.5/0.5 bit blend. `export_joint.py:78-79` writes a `blend.json` (Platt a .533, b −.601, w .55) fitted afterwards, and `joint_novo.py:148-160` samples the decoder on that calibrated blend. That shrinks high-confidence bits: .95 → .826, and bits above .9 fall from 14.6 to 8.7 per molecule.

Fix:
- the decoder must sample on exactly the blend it was trained on;
- record the training blend (mode, a, b, w) in the joint checkpoint;
- export writes it into the export, as a decoder-side blend distinct from any retrieval blend;
- joint_novo.py uses the recorded training blend for de novo sampling;
- the retrieval fingerprint (predict_ranker.py encode, the crossencoder encode stage) keeps reading `blend.json`.

Make the two roles explicit in names. If train_joint_pipeline.py can take a blend for training, keep that as the single source of truth for the decoder.

## D. `--shortlist` reuses stale `cache_position` (#10, build_joint_annotations.py:257-261)
The shortlist path copies `cache_position` indices without re-joining against `--annotations/rows.parquet`. So it silently copies wrong truth spectra if the row order or subset differs, the same class of bug as the Multiplex v1/v2 row mismatch.

Fix: re-join on the row key (and verify) instead of reusing positions.
