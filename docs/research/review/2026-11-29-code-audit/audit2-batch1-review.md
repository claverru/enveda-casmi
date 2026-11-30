# Batch 1 review (baseline fae249a, fix 6df69de)

**Verdict: do not merge yet.** Two blocking defects (1 and 2). Both are small fixes. The rest of the fix is correct; the non-blocking items can ride along or follow.

Reviewer smokes (CPU only, fixes2 code asserted on the import path): `/tmp/scratchpad/batch1-review/` (`t1.py` to `t4.py`). Nothing written under `data/` or `outputs/`.

## Blocking

### 1. Water-loss skip path crashes on real data — `src/enveda_casmi/mist/annotation.py:109-110`
`annotate` calls `assign` with a 2-D `mzs[members]` (members × 50 peaks). The skip branch returns shapes `(members,)` and `(members, width)`, so lines 171-172 only broadcast when a (formula, adduct) group has exactly 1 or 50 members. Any other group size raises `ValueError: operands could not be broadcast together with shapes (3,) (3,50)`.

- Reproduced synthetically (`t1.py`: O<k, H<2k, both polarities) and on real rows (`t2.py`): 400 sampled labelled `[M-2H2O+H]+` rows crash.
- Real exposure (`t4.py`, labelled rows of `annotations-64-roles`): 93 `[M-2H2O+H]+` rows (3.6%) and 38 `[M-H2O+H]+` rows (0.2%) have a truth formula with O<k; 19 of those structures have more than one spectrum. So `build_mist_annotations.py` fails on the rebuild. `build_joint_annotations.py` (candidate formulas) and every inference path through `mist_fingerprints` or `MistFeatures.features` (several spectra per candidate formula) can hit it too, inside a kernel.
- The fixer's smoke used one row per formula, which is why it passed.

Fix:
```python
    if counts[0] < 0 or counts[OXYGEN] < 0:
        return np.zeros(mzs.shape, bool), np.zeros((*mzs.shape, len(counts)), np.int16)
```
Verified with that one-line change (`fixed_annotation.py`): no crash, 0 impossible fragments, results below.

### 2. Old checkpoints can be re-stamped as current (decisions B and C)
"Mismatches are refused, old checkpoints are refused" and "one blend fixed before joint training" do not hold on three training entry points:

- **`scripts/adhoc/train_joint_pipeline.py:584-586`** overwrites the `--fingerprint` MIST's recorded rule with the joint-annotations manifest value. The fixer followed finding B's wording here ("record ... from the annotation cache manifest"); the result still contradicts the decision. A rule-1 MIST is accepted and saved as rule 2. With `--frozen-mist` it is never retrained at all, which is the clear violation; without it the MIST is retrained on rule-2 tokens from a rule-1 start, which is the coordinator's call. It also records the `joint-annotations` counter where `require_annotation_rule` compares against the `mist-annotations` counter; they only agree while both are 2. Fix: replace the three lines with
  ```python
  self.joint.fingerprint.require_annotation_rule()
  ```
  (the cache is already held to the current rule by `require_inputs` in `training_rows`; the unused `manifest_rule_version` import goes). This refuses a rule-1 `--fingerprint` in both cases; if the unfrozen case should stay allowed, refuse only under `--frozen-mist` and record `RULE_VERSIONS["mist-annotations"]` otherwise.
- **`scripts/adhoc/train_joint_pipeline.py:796`** (`on_load_checkpoint`, reached by `--cooldown-from` at :907, weights-only `--resume` and Lightning's full resume) compares neither the blend nor the rule. A pre-fix joint checkpoint (raw .5 blend, old annotations) can be cooled down for a fraction of a pass and is saved with the new `--blend` and rule 2. Fix, at the top of the hook:
  ```python
  trained = checkpoint["fingerprint_settings"].get("annotation_rule_version", 1)
  current = self.joint.fingerprint.settings["annotation_rule_version"]
  if checkpoint.get("blend") != self.blend or trained != current:
      raise ValueError("checkpoint was trained on another fingerprint blend or annotation rule")
  ```
- **`scripts/adhoc/finetune_mist.py:885`** (`--cooldown-from`): `FinetuneModule` has no `on_load_checkpoint`, so a rule-1 MIST run can be cooled down on a rule-2 cache and saved as rule 2. Fix: add to `FinetuneModule`
  ```python
  def on_load_checkpoint(self, checkpoint: dict) -> None:
      trained = checkpoint["mist"]["settings"].get("annotation_rule_version", 1)
      if trained != self.model.settings["annotation_rule_version"]:
          raise ValueError("checkpoint was trained on another annotation rule")
  ```

Blocking because cooldown branches from existing base runs are routine here and this defeats the guard silently.

## Non-blocking defects

### 3. Blend skew in two corner paths
- `src/enveda_casmi/modular/joint.py:391-392`: with a frozen encoder and `mist_weight` 1 (`encoded.bits is None`) training returns the raw mixture, while inference applies the Platt transform (max difference .27 at a .533, b −.601). Fix: `return JointOutputs(encoded, weights, truth, blend_by(self.blend, mixed, mixed), fragments)`.
- `scripts/adhoc/sample_joint_novo_lists.py:246-254`: no fallback for molecules without MIST; they get `(1 − w) × bits` where `joint_novo.py` gives the encoder bits. Predates the fix. Fix: use `filtered_mist_fingerprints` and `apply_blend(bits, fingerprints, has_mist, joint.blend)` as `evaluate_joint_pipeline.py` does.

### 4. `--shortlist` cannot take any existing cache — `scripts/adhoc/build_joint_annotations.py:269-273`
Predates the fix. `require_inputs(cli.shortlist, ...)` refuses a shortlist whose manifest is not at the current joint-annotations rule, and all 10 existing joint caches have `rule_version: null` (confirmed: `joint-annotations-64-clean-fold0` is refused). The copied parts (rows, structures, candidates, valid) do not depend on the annotation rule. As it stands the joint rebuild needs a full GPU ranking pass. Does not block the merge; decide before the rebuild. Fix if reuse is wanted: check the shortlist's inputs but not its rule version (split `require_inputs` into the rule check and the inputs check, call only the latter for `cli.shortlist`).

The re-join itself works: `rejoined_rows(joint-annotations-64-clean-fold0 rows, annotations-64-roles)` refuses 5,572 rows (`t5.py`). All are Multiplex side rows (5,572 of the 5,583 side rows; structure differs on 5,557, adduct on 2,680); none of the 1,504,563 labelled rows is missing or contradicted. That is the Multiplex v1/v2 mismatch the check was written to catch (the cache was built on multiplex-v1, the joint cache on v2).

### 5. GLACIER dataset overlay now breaks at import — `src/enveda_casmi/mist/model.py:10, 293`
`scripts/tools/build_glacier_dataset.py:25-41` copies `mist/model.py`, `mist/annotation.py` and `inference/mist_features.py` into a code overlay, without `config.py`. `mist/model.py` now imports `RULE_VERSIONS` and reads `RULE_VERSIONS["mist-annotations"]` at import. If that overlay sits on a base bundle built from committed code (HEAD has no such key), the import fails. This is inferred from the script's description and reproduced only as a simulation (HEAD package with the overlay files copied over it: `KeyError: 'mist-annotations'`), not in a kernel. Also `build_glacier_dataset.py:126` packs the MIST without checking it, so an old MIST is refused only inside the kernel at `MistFeatures.features`.
- Only the `predict.py --glacier` stack is affected; `predict_ranker.py` ships the whole package. Non-blocking while that stack stays retired.
- Fix: add `Mist.load(...).require_annotation_rule()` before the save at `build_glacier_dataset.py:126`, and rebuild the base bundle from this commit before any new GLACIER dataset.

No GLACIER model, training or OOD file is touched by the commit.

### 6. Leftovers to remove (AGENTS.md: no legacy fallbacks)
- `src/enveda_casmi/modular/fingerprints.py:77-127`: `apply_blend`'s `blend_cfg=None` branch, its `mist_weight` parameter and the `.get(..., default)` reads; same parameters on `blended_mist_fingerprints`. Make `blend_cfg` required and call `blend_by`.
- `src/enveda_casmi/modular/joint.py:85-86`: `blend()` is then unused.
- `src/enveda_casmi/crossencoder/queries.py:40, 171` (`MIST_WEIGHT`) and `scripts/pipeline/joint_novo.py:148`: dead `mist_weight=` arguments.
- `scripts/adhoc/finetune_decoder_standalone.py:154, 1016-1027`: raw `json.loads`; use `load_blend`.
- `scripts/adhoc/fit_mist_calibration.py:354-359`: drop the trailing `w` argument with the parameter.

### 7. Docs at merge
`docs/` is absent from this copy. Seven live docs still mention `--mist-weight` or `export_joint.py --blend` (`docs/ongoing/clean-fold0-plan.md`, `overnight-48h-queue.md`, `encoder-mist-distill.md`, `INDEX.md`, `docs/research/encoder/joint-pipeline-next.md`, two under `docs/validation/runs/modular-pipeline/`).

## Checked and correct

1. **Blend, train vs inference.** `JointModel.forward` (`blend_by`) and inference (`apply_blend` → `blend_calibrated`) give identical values for mode prob and logodds with a, b ≠ identity (max difference 0.0, `t3.py`). In both, the Platt transform is applied to the formula-mixed MIST probabilities, then the blend; `fit_mist_calibration.py` fits at the same stage on covered molecules. Inference falls back to encoder bits for molecules without MIST; training never has such molecules (the MIST cache is filtered to `TEST_ADDUCT_IDS`, the joint rows inner-join it), so the adduct filter is a no-op there. `joint_novo.py`, the crossencoder encode stage (`predict_ranker.py`'s `Encode`), `sample_crossencoder_novo.py` and `evaluate_joint_pipeline.py --checkpoint` all read `joint.blend` from the checkpoint; `blend.json` is written by the exports and read by nothing. `train_joint_pipeline.py` fails without `--blend`; `JointModel.load` refuses a checkpoint without one.
2. **Callers.** No remaining reference to `blend_settings`, `--mist-weight` on removed CLIs, or `export_joint --blend` in `src/` or `scripts/`. `ruff check`, `py_compile` and `--help` pass on all changed files.
3. **Water-loss rule vs CLS** (with the fix of defect 1; real precursors and mass shifts, 400 rows per adduct, 168 for `[M-H2O-H]-`):

   | adduct | impossible fragments, old rule | new rule | CLS = M | precursor-ion peak annotated as M − kH2O |
   |---|---|---|---|---|
   | `[M-H2O+H]+` | 494 | 0 | all | 223 of 228 |
   | `[M-2H2O+H]+` | 950 | 0 | all | 232 of 254 (19 of the 400 rows are skipped: O < 2) |
   | `[M-H2O-H]-` | 73 | 0 | all | 74 of 74 |

   The seven other adducts are byte-identical between fae249a and the fix, and identical to the `annotations-64-roles` cache.
4. **RULE_VERSIONS.** Keeping both at 2 is right. All 17 existing mist- and joint-annotation manifests have `rule_version: null`; the entries exist only in the uncommitted tree; no builder is running. `manifest_rule_version` maps null to 1, which is refused.
5. **`scripts/pipeline/label_gems_mist.py`** (flagged by the fixer as unchanged): it runs the released MIST on its own subformula annotation, outside the four items and untouched by this commit. No action here.
6. **Kernel sources.** The fast-base kernel (`outputs/kaggle/submission-base-fast`, outside its code copies) passes neither `--mist-weight` nor `blend_settings`.
7. **Rule refusal.** `mist_fingerprints`, `mist_fragments`, `MistFeatures.features`, `judged_lists`, `export_joint.py` and `export_retrieval.py` refuse a rule-1 MIST; `validate_simulated` refuses an old simulated cache.
