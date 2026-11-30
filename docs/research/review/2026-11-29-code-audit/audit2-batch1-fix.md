# Batch 1 fixes

Smoke scripts and outputs: /tmp/scratchpad/batch1-smoke/ (smoke_a..e.py). All CPU, no GPU, nothing written under data/ or outputs/.

## Rule version decision
`RULE_VERSIONS["mist-annotations"]` and `["joint-annotations"]` stay at 2. Every existing cache manifest (annotations*, joint-annotations*) has `rule_version: null`; none was ever built under 2, and version 2 only existed in the uncommitted tree (the carrier fix). Item A changes the rule before any v2 cache exists, so 2 is the one new rule. Caches built before this commit would say 2 yet use the carrier-only rule: none exist, so rebuild only after this commit.

## A. Water-loss annotation (src/enveda_casmi/mist/annotation.py)
- `WATER_LOSS` ({adduct: (carrier, k)}) replaces `WATER_LOSS_CARRIER`. `assign()` subtracts k H2O (O-k, H-2k) from the formula, enumerates `subformula_table(M - k*H2O)`, matches fragments as `[F+H]+`/`[F-H]-` of that, and returns no match when O<k or H<2k.
- CLS token stays M (neutral formula, adduct embedding says which ion); fragments are subformulas of M-kH2O, hence of M, so MIST's nested-pair features to CLS stay valid.
- Callers of annotate/assign unchanged (signature same): build_mist_annotations, build_joint_annotations, fingerprints, mist_features, sample_joint_novo_lists, probe_mist_formula_confidence.
- Smoke (50 real rows per adduct, mist annotations-64-roles rows, no mass correction): `[M-H2O+H]+` 251 fragments, 0 over M-kH2O; `[M-2H2O+H]+` 303, 0; `[M-H2O-H]-` 421, 0; CLS == M for all. Formula with O=0, k=2: no fragments; O=2: fragment assigned.
- Not changed: scripts/pipeline/label_gems_mist.py does its own subformula annotation with the released MIST (uses `subformula_table` on M directly); not in the four items, flagging it.

## B. Annotation rule in checkpoints
- `Mist(..., annotation_rule_version=1)` is stored in `settings`; checkpoints without it load as 1. `Mist.require_annotation_rule()` raises ValueError unless it equals `RULE_VERSIONS["mist-annotations"]`. `Mist.released(...)` defaults to the current rule (authors' weights are not trained on our caches).
- `provenance.manifest_rule_version(dir)` reads the manifest (null -> 1).
- Recorded: finetune_mist.py (FinetuneModule passes the annotations manifest version; `validate_simulated` refuses a simulated cache of another rule); train_joint_pipeline.py (sets fingerprint settings from the joint-annotations manifest; saved in `fingerprint_settings`).
- Refused at: `mist_fingerprints`, `mist_fragments` (modular/fingerprints.py; cover joint_novo, crossencoder queries, read_mist_read_fold, evaluate_joint_pipeline, fit_mist_calibration, finetune_decoder_standalone, sample_crossencoder_novo, in-training OOD read), `MistFeatures.features`, `sample_joint_novo_lists.judged_lists`, export_joint.py and export_retrieval.py (at export).
- Smoke: MIST `finetune-merged-64-roles/cooldown/step-15792/checkpoints/final.ckpt` loads as version 1; `require_annotation_rule`, `mist_fingerprints`, `mist_fragments` each raise "trained on annotation rule 1, ... rule 2". joint.pt's `fingerprint_settings` -> Mist -> refused; same settings with version 2 accepted. Training-checkpoint hook (stub) writes `fingerprint_settings["annotation_rule_version"]=2` and `Mist(**settings)` round-trips.

## C. One blend (coordinator's correction: fixed before joint training, used everywhere)
- train_joint_pipeline.py: `mist_weight` option removed; required `--blend` (json with mode, mist_a, mist_b, mist_weight, e.g. fit_mist_calibration.py on the pre-joint MIST). `JointModule.blend` is set on `JointModel.blend`; `JointModel.forward` uses `blend_by(self.blend, ...)`; Switches/OOD read/blend==0 logic read `blend["mist_weight"]`; `on_save_checkpoint` writes `checkpoint["blend"]`.
- modular/joint.py: `load_blend`, `blend_by`, `JointModel.blend`; `JointModel.load` refuses a checkpoint without `blend` (no default). `BLEND_CONFIG` is the single name; the retrieval/decoder split I had first introduced was removed.
- export_joint.py: `--blend` option dropped; writes `blend.json` from `joint.blend`, records it in the manifest; export_retrieval.py (no joint training) requires `--blend` and records it in its checkpoint.
- Readers: `crossencoder/queries.py` drops `blend.json` reading and passes `joint.blend` (retrieval encode stage, predict_ranker's encode, sample_crossencoder_novo); `joint_novo.py` uses `joint.blend` (`--mist-weight` removed); sample_joint_novo_lists.py uses it (`--mist-weight` removed); evaluate_joint_pipeline.py uses it for `--checkpoint` (`--mist-weight` only for `--released`, plain blend); finetune_decoder_standalone.py `assemble` takes the `--blend` the decoder trained on and records it.
- Smoke: `JointModel.load` on outputs/kaggle/joint-clean-fold0/dataset/joint.pt -> "records no fingerprint blend; retrain it". `blend_by` with raw .5 == old `blend` (allclose True). Blend json from the old export loads as `{'mode': 'prob', 'mist_a': .550, 'mist_b': -.601, 'mist_weight': .55}`. Checkpoint hook records it.
- Dose note: anything trained as before (raw .5) must now pass a json with mist_a 1, mist_b 0, mist_weight .5, mode prob.

## D. --shortlist re-join (scripts/adhoc/build_joint_annotations.py)
- `rejoined_rows(earlier, annotations)`: drops the copied `cache_position`, left-joins on `row` to `--annotations/rows.parquet`, refuses unmatched rows or other structure/adduct_id, and repeated rows in the cache; only candidates/structures/valid are copied from the shortlist; rows.parquet is written re-joined.
- Smoke (2,000 rows of joint-annotations-64-roles vs annotations-64-roles): same cache -> columns, order and positions identical; shuffled annotation rows -> positions change and every row still points at its own spectrum row; a 1,000-row subset -> ValueError.

## Checks
`.venv/bin/ruff check` on all changed files: clean (remaining repo-wide findings are pre-existing). `py_compile` and `--help` on finetune_mist, train_joint_pipeline, finetune_decoder_standalone, build_joint_annotations, sample_joint_novo_lists, evaluate_joint_pipeline, sample_crossencoder_novo, export_joint, export_retrieval, joint_novo, predict_ranker, build_mist_annotations: all run. Script indexes (scripts/adhoc, scripts/pipeline) updated; docs/ is absent from this copy, so docs/data/registry.md was not touched.
