# Batch 1 review, pass 2 (baseline fae249a, pass 1 6df69de, pass 2 32d136a)

**Verdict: do not merge yet.** One blocking defect (1), a two-line fix. One deviation from the stated requirement (2), to fix in the same pass or accept explicitly before the joint launch. Both blocking defects of the previous review are fixed, and the rest of the recipe is implemented as agreed.

Reviewer smokes (CPU, 4 threads, `PYTHONPATH=$PWD/src:$PWD`, the fixes2 import path asserted in each): `/tmp/scratchpad/batch1-review2/` (`r1` to `r7`). Nothing written under `data/` or `outputs/`. MIST numbers below are from the existing `finetune-merged-64-roles` cooldown MIST (merged inputs, 64 fragments; cosine + Tanimoto, the recipe the rebuilt MIST keeps) on 256 random structure × adduct inputs of its own training cache `annotations-64-roles`, merged as the joint feeds them (`r8`).

## Blocking

### 1. The BCE gives no gradient on the true bits MIST misses most — `scripts/adhoc/train_joint_pipeline.py:565-567`
`bit_bce` clamps the probabilities to [1e-6, 1 − 1e-6] before the log. MIST's outputs are products of two sigmoids, and the cosine-trained MIST puts 53% of all final bits below 1e-6. The clamp has zero gradient there, in float32 and bf16 alike.

| measured on the final level (`r8`) | value |
|---|---|
| true bits with p < 1e-6 | 644 of 12,349 (5.2%); lowest p 5.6e-12 |
| BCE gradient on those bits, current code | 0 |
| their share of the unclamped BCE gradient at the head (L1 over gate and predict logits) | 17.6% of all bits, 24.6% of the pull on true bits |
| share of the final-level loss value that is a flat constant (13.8 per bit) | 37.9% |
| zero bits lost to the upper clamp (p > 1 − 1e-6) | 0 |

The deep-supervision levels are barely affected (0, 0, 2 and 11 true bits below 1e-6).

So the term cannot raise the bits MIST is most wrong about, which is the calibration the recipe relies on. The encoder's BCE (`binary_cross_entropy_with_logits`) has no such floor.

MIST returns probabilities only (`Mist.predicted`, `mist/model.py:258`: `sigmoid(gate) * sigmoid(predict)` inside autocast), so BCE with logits is not available for the refined levels. Fix, keeping probabilities: clamp only where the log needs it.
```python
BCE_FLOOR = 1e-30


def bit_bce(probabilities: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    found = probabilities.float()
    return -(
        target * found.clamp_min(BCE_FLOOR).log()
        + (1 - target) * (1 - found).clamp_min(BCE_EPS).log()
    ).mean()
```
Verified (`r8`, `r6`; whole model under CPU bf16 autocast in `r2`): gradients equal the float32 log-space reference (`logsigmoid(gate) + logsigmoid(predict)`) within 3e-4 per bit, the 644 bits get their full gradient, per-logit gradient stays ≤ 1/N, and loss and gradients are finite in bf16 down to p = 0 (underflow) and at saturated 1. Final-level BCE on the sample .0250 (clamped: .0224). Compile-friendly: same tensor ops as now.

Blocking because the size is not marginal (a quarter of the pull on true bits is missing) and the final joint is trained once.

## Decide before the joint launch (fix in the same pass recommended)

### 2. Augmented embeddings are written into the kNN bank during the epoch — `scripts/adhoc/train_joint_pipeline.py:259-274`, `src/enveda_casmi/modeling/encoder.py:148`
In training, `neighbour_state` calls `memory.update(batch["spectrum_rows"], queries.detach(), ...)`, so each batch overwrites its spectra's bank rows with the embedding of the augmented spectrum. Those rows are read as kNN keys (prior and retrieval loss) by later batches until the next refresh. The refresh itself (`refresh_memory`, epoch start and before each OOD read), the OOD read, the exports and both kernels are unaugmented.

This is not new in kind: the grass-floor augmentation already went into those writes. It is larger now (`r5`, 512 bank spectra, `joint-clean-fold0` encoder, dropout 0):

| embedding written to the bank vs the clean one | mean cosine | 10th percentile |
|---|---|---|
| before pass 2 (grass floor) | .989 | .969 |
| now, all spectra | .976 | .938 |
| now, the jittered half | .962 | .901 |

The retrieval logits use sharpness 40, so 1 − cos .024 is about one logit. It contradicts "the memory path must stay unaugmented". It does not corrupt any evaluation, export or kernel.

Fix that keeps the bank free of the new augmentation (jittered spectra do not write their row; the rest behave as before), in `augmented_peaks`:
```python
    changed = (values != intensities).any(dim=1)
    ...
            "spectrum_rows": batch["spectrum_rows"].masked_fill(
                changed, torch.iinfo(torch.int64).max
            ),
```
`EmbeddingMemory.update` already treats rows beyond the bank as no-ops through the side-row path (`memory.py:253-261`; the joint always calls `load_side`). Checked on a stub (`r7`): masked rows and the spare row keep their values. `spectrum_rows` has no other reader. Cost: the jittered half of a batch keeps its epoch-start embedding until the next refresh.

Related, pre-existing: under `--frozen-encoder` the bank is refreshed once (`train_joint_pipeline.py:735-736`) while the writes continue, so its OOD reads see augmented rows. Not on the agreed recipe.

## Non-blocking

### 3. bf16 saturation at 1 — `src/enveda_casmi/mist/model.py:258-264`
Under bf16 autocast any p > .999 rounds to exactly 1 (3,758 final bits vs 110 in float32), so a zero bit predicted above .999 gets no gradient (gate 8, predict 8: gradient .50 in float32, 0 in bf16). This MIST has 1 such zero bit in the sample; with a bf16 head, 0.05% of the BCE gradient mass is lost (`r8`). Leave it. If the GPU smoke shows zero bits stuck near 1, compute `predicted` in float32 (`hidden.float()` under `torch.autocast(..., enabled=False)`); that changes every bf16 MIST run at rounding level.

### 4. Jitter scale differs from MIST's — `scripts/adhoc/train_joint_pipeline.py:261-263`
The same function and parameters (σ .2, drop .1, half the spectra) run on the encoder's linear intensities; MIST's intensities are square roots of relative heights (`mist/annotation.py`, `prepared_peaks`), the encoder's are the stored `ms2_normalized_intensities`. On MIST's scale the encoder's jitter is σ .1. If equal perturbation was meant, pass `intensities.sqrt()` and square the result. Otherwise no change.

### 5. Deleting `fit_mist_calibration.py`
Documented findings depend on it: `docs/ongoing/clean-fold0-plan.md` (lines 14, 59, 65, 116, 274-275: the Platt fit, a ≈ .552, b ≈ −.574, and its audit) and `docs/ongoing/overnight-48h-queue.md` (68, 515, 885, 892). The script is untracked in the live repository (`?? scripts/adhoc/fit_mist_calibration.py`), so no live commit contains it; fae249a exists only in the fixes2 repository. Keeping it is not an option either: it imports `BLEND_EPS` and passes a blend dict to `apply_blend`, both removed.

Do: delete it, but commit the live tree with the file first (the pre-merge snapshot), then have both docs cite `<that commit>:scripts/adhoc/fit_mist_calibration.py` and drop the two markdown links to the file in `clean-fold0-plan.md` (14, 116). The live file is identical to fae249a's.

### 6. Smaller items
- Still open from the previous review, untouched by pass 2: item 4 (`build_joint_annotations.py --shortlist` refuses every existing cache; decide before the joint-annotations rebuild) and item 5 (GLACIER dataset overlay).
- `finetune_decoder_standalone.py`: its prediction cache is not a versioned cache kind. A cache built before this change holds Platt-blended bits and `train` reads it without a check. Only relevant if the standalone decoder path is used again; rebuild the cache then.
- Kernels refuse an old export only at the first MIST call, after the encoder pass. Optional fail-fast: `joint.fingerprint.require_annotation_rule()` after `JointModel.load` at `scripts/pipeline/joint_novo.py:77` and `src/enveda_casmi/crossencoder/queries.py:53`.
- fixes2's `.gitignore` pattern `data` also ignores `src/enveda_casmi/data/`, so no commit or diff here can show a change in that package. It is identical to the live tree now (`diff -rq`), and pass 2 only imports `peak_tokens` from it. Keep in mind for later batches.
- At the start, 85% of the MIST BCE value comes from the four deep-supervision levels (.156, .114, .064, .031 at weight .4 against the final .025; total .171): they were trained on cosine alone, which fixes no probability scale. As specified; watch the per-level terms in the smoke.

## Checked and correct

1. **Previous blocking defect 1 (water-loss skip shapes).** `assign` returns `mzs.shape`-shaped arrays. Synthetic groups of 1 to 7 rows, both polarities, and 109 real labelled rows with O < k (19 structures with several spectra): no crash, 0 fragments, CLS = M. A 1-D call also returns matching shapes.
2. **Previous blocking defect 2 (re-stamping).** `train_joint_pipeline.py:608` refuses a rule-1 `--fingerprint`, frozen or not, and no longer overwrites the rule. `JointModule.on_load_checkpoint` (:814) and `FinetuneModule.on_load_checkpoint` (`finetune_mist.py:722`) refuse another rule; `cooldown_start`, the weights-only `--resume` and Lightning's resume all pass through them. Re-run under the right `PYTHONPATH`: a checkpoint without the field is refused, rule 2 accepted, the real `finetune-merged-64-roles` MIST loads as rule 1 and is refused. Every `Mist.load` / `JointModel.load` / `mist_weights` caller reaches `require_annotation_rule` before MIST runs (through `mist_fingerprints`, `mist_fragments`, `MistFeatures.features` or its own call). `AssembleJoint` packs a MIST without the check but keeps its recorded rule, so `export_joint` refuses it.
3. **Blend.** One constant (`MIST_WEIGHT = 0.5`) and one formula (`modular/joint.py:84-85`), used by `JointModel.forward` in training and by `apply_blend` in every read (OOD read, `joint_novo.py`, the crossencoder encode stage behind `predict_ranker.py`, `sample_joint_novo_lists.py`, `evaluate_joint_pipeline.py`, the standalone decoder cache). Molecules without MIST keep the encoder bits; training has none. Encoder bits are `logits.float().sigmoid()` in both. Formula weights are normalised in both.
4. **BCE.** Targets are the truth fingerprints per MIST input (`batch["fingerprints"][batch["mist_owners"]]`) on the truth-formula annotation, with the full input under `--fragment-cap`. Intermediate levels use the folded targets and `ITERATIVE_WEIGHT` .4, as `iterative_loss` does. Mean over inputs and bits, weight .1, off under `--frozen-mist`. `finetune_mist.py`'s loss is unchanged. Same `sum` over a generator as the code it replaces, so the compiled path sees nothing new in form.
5. **Augmentation.** Only `JointDataset.collate` calls it; `JointDataset` is built only for training. Dropped peaks get m/z 0 and leave the packed layout; `peak_tokens` and `token_width` are recomputed with the dataset's own functions and match a recount. The precursor token is untouched and stays at slot 0, also for a spectrum that loses every peak (5% of single-peak spectra; the layout handles it). Input tensors are not modified in place. Peaks per spectrum 21.6 → 20.6. Cost in a worker: 1.0 ms for 512 × 128, 3.7 ms for 1,024 × 256. No derived per-spectrum feature depends on the peak list (`signal_levels` comes from the base-peak intensity column). The search excludes the query's own structure, so no self-match issue.
6. **Removed code.** No caller or import of `blend_cfg`, `mist_weight`, `blend_by`, `blend_calibrated`, `load_blend`, `BLEND_CONFIG`, `blend.json`, `--blend`, `--mist-weight`, `formula_only` or `fit_mist_calibration` remains in `src/` or `scripts/`. Arity checked at every call site of `Switches`, `blend`, `apply_blend`, `blended_mist_fingerprints`, `OODRead` and `JointModel.formula`. `ruff check` passes on the 19 changed files that still exist; `--help` runs on the nine changed CLIs.
7. **Indexes.** `script_index check`: the pipeline index is current and every adhoc script is listed. Its remaining messages are not from this change: `scripts/tools/INDEX.md` is stale at the baseline too (same message on an export of fae249a), and the broken links are the absent `docs/`.

## Kernel paths (`scripts/pipeline/joint_novo.py`, `predict_ranker.py`)

No skew from pass 2: both call `blended_mist_fingerprints` with no blend argument, on unaugmented `spectrum_tensors`, with the no-MIST fallback. Differences from training that remain, all older than batch 1 and stated in the training CLI description:
- formula weights: kernels use the head plus kNN votes over the top list; training uses the cached candidates without votes;
- spectra: kernels use every spectrum (up to `MAX_SPECTRA`); training draws `--spectra-per-molecule`;
- precision: kernels run the encoder in float16 autocast and MIST in float32; training runs both in bf16;
- the bank: clean in kernels; see defect 2 for training.

New by design: the encoder sees augmented spectra in training only.

## GPU smoke of `train_joint_pipeline.py` after the merge

Needs the rebuilt rule-2 MIST and joint annotations. About 300 steps with `TORCH_LOGS=recompiles`, then one epoch boundary.
1. `compiled_losses` compiles and the recompile count is no higher than the last joint run's log.
2. `train/fingerprint` is finite at every logged step, starts near .1 × the MIST's BCE (about .017 here) and falls; no other term is NaN or jumps against `joint-novo-roles`' first steps.
3. MIST's weights move (parameter difference between step 0 and the first checkpoint > 0); with `--frozen-mist` they do not and the term is absent.
4. After defect 1's fix: on one fixed batch, the count of true bits with p < 1e-6 falls between step 0 and step 300. Also count zero bits at exactly 1.0 (defect 3).
5. Steps/s in `speed.txt` and `peak_cuda_gib` in `timing.json` are no worse than the last joint run on the same batch settings; GPU utilisation does not drop (loader not the bottleneck).
6. The augmentation is live: mean peaks per spectrum in training batches about 5% below the clean count, and two workers give different drops.
7. Bank refresh runs at the epoch start and the OOD read at the epoch end logs every `val/` metric, with `val/bit_recall` in the range of the last joint's first read.
8. The saved checkpoint has `fingerprint_settings.annotation_rule_version` 2 and no `blend` key; weights-only `--resume`, full resume and `--cooldown-from` start from it; a pre-fix joint checkpoint is refused by both.
9. `export_joint.py` on that checkpoint writes no `blend.json`, and `joint_novo.py` runs on a few molecules from the export.

## Live docs to edit at merge

- `docs/ongoing/clean-fold0-plan.md` (14, 59, 65, 70, 85, 116, 117, 122, 140, 274-280): Platt plan, `export_joint.py --blend`, `blend.json`, and the two links to `fit_mist_calibration.py` (cite the commit, see 5).
- `docs/ongoing/overnight-48h-queue.md` (68, 151, 285-288, 322, 387, 426, 515, 837, 885, 892): mark `--blend`, `--mist-weight` and `fit_mist_calibration.py` as removed; cite the commit.
- `docs/ongoing/encoder-mist-distill.md` (20, 30): `--mist-weight 0.5` in the recipe.
- `docs/ongoing/INDEX.md` (16): "`--mist-weight 0` skips MIST".
- `docs/ongoing/upstream-rebuild.md` (72-90; deleted 2026-12-03, durable parts in `docs/validation/runs/upstream-rebuild-reads.md`): record what landed (BCE form, augmentation, the decision on defect 2).
- `docs/research/encoder/joint-pipeline-next.md` (148): the `--mist-weight 1` arm can no longer be run.
- `docs/validation/runs/modular-pipeline/first-runs.md` (109) and `overnight-mist-arms.md` (118, 126, 127): run records; note the flag and `formula_only` are removed.
- No edit: `docs/data/registry.md` (129, 134, 234, 236, 239) and `docs/validation/submissions.yaml` (107) describe existing datasets and submissions that do contain `blend.json`.
- The live `scripts/adhoc/INDEX.md` (rows 64 and 69) and `scripts/pipeline/INDEX.md` take the fixes2 rows.
