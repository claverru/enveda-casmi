# MIST fine-tune: 64 subformulas and the joint failures (2026-11-15 → 16)

The merged-64 MIST that the joint model took, and the joint runs that failed on it; earlier arms in [MIST fine-tune](INDEX.md).

### 64 distinct subformulas, 20,000 steps (queued 2026-11-15)

- **Cache** `outputs/experiments/mist/annotations-64` (`--fragments 64`; at most 50 assigned peaks a spectrum, the
  annotation's candidate limit): 29.8 fragments a spectrum, 1.6 min, 5.2 GB RSS. On 400 training structures the
  union over a structure × adduct's spectra has 58.5 distinct subformulas (enveda-180 67); a 64 cap is full for 52%
  (enveda-180 67%), 32 for 74%. On validation-300 (201 inputs, median 2 spectra): 36.5 distinct on average, 54% above
  32, 28% above 48, so the larger cap changes most validation inputs too. Joint cache
  `outputs/experiments/modular-pipeline/joint-annotations-64` (1.8 min, 2.3 GB RSS, 4.1 GB of tokens).
- **Pair speed-up (inference only, numerically equivalent).** `Mist.pair_features` in eval runs the pair MLP only on
  the nested pairs between real tokens (one triangle), filling the rest with the MLP's output for a zero difference,
  which is what the old code computed for them; pairs with a padding token only feed masked keys or unused rows. Max
  difference to the old code 1.2e-6 (32 and 64 caps) and 2.0e-6 (per spectrum). On 400 structures only 21% (cap 32) and
  12.6% (cap 64) of the T² pair evaluations are such pairs. Training keeps the full per-pair path (identical output
  with the same seed): skipping pairs there would share dropout draws between (i, j) and (j, i) and across the
  constant pairs, a behaviour change. Measured on CPU, batch 64: training forward + backward with the skipping path
  7.04 → 4.23 s at 33 tokens and 21.8 → 11.2 s at 65 (not adopted); eval forward at 65 tokens 4.19 → 3.76 s (the
  layers dominate there). The control code copy has the same `mist` code.
- **Queued** in `outputs/training/queue-overnight.d` after `93c4r`:
  - `93c6-mist-merged-64.sh`: `STEPS=20000` at the top; `ANNOTATIONS=…/annotations-64 mist-variant-3.sh
    finetune-merged-64-20k "--steps $STEPS --merged 16 --merged-fragments 64"` (warm-up 500 and cosine over the steps,
    as `finetune_mist.py` does), guarded 2,000-step profile. 11.5 TFLOP a step against 4.05 at 33 tokens (measured 103
    ms): about 290 ms, 1.6 h plus the profile.
  - `93c7-mist-merged-64-readout.sh` (CPU, diagnostic): probe with the 66k, merged-32 and merged-64 checkpoints into
    `isomer-readout-merged-64` (`paired-vs-66k.json`, `paired-vs-merged-32.json`), `readout.py` into
    `fingerprint-gap-probes/merged-64-20k`.
  - `93c8-joint-e2e-merged-64-mist.sh`, ungated: the merged joint recipe with `joint-annotations-64`, run
    `joint-finetune-e2e-merged-64-mist`; logs 2,016 × 16 found against the merged-32, merged-20 and 66k joint runs.
    Joint step model from the three measured runs (170, 230, 325 ms at 11, 21, 33 tokens): 122 ms + 50 ms per training
    TFLOP of MIST, so about 0.7 s at 65 tokens, 10,515 steps in 2.0 h, about 2.5 h with the evaluation. Risk: the cap-32
    joint run used 17 GB of CUDA memory and the pair activations grow about 4× at 65 tokens; if its profile runs out of
    memory, the skipping pair path in training (behaviour change above) is the fix to approve.

### Joint runs killed at the end of epoch 0 (2026-11-15 23:00-23:49)

The merged-32 joint run was killed three times by the wrapper's RAM guard (available < 6 GB) at step 2,103, the
epoch-0 validation; the last attempt's validation finished (65 s, found .176) seconds before the kill. Host-side work
in that validation is small: 256 molecules, 624 spectra, 4 formulas, subformula tables ≤ 200 MB. The likely cause is
GPU memory, not host memory: under WSL2 the Windows driver's system-memory fallback serves CUDA allocations beyond
the 24 GB card from host RAM instead of failing. The cap-32 run held 17 GB of CUDA in training, and the validation ran
MIST still in training mode (only the decoder was switched to eval) at batch 512, materialising the full 33²
pair-feature tensors through the pair MLP on top; at cap 20 those are 2.5× smaller and validation fit. (On CPU the
same MIST call takes 5-6 GB at batch 512.) The merged-64 MIST fine-tune sits at 22.3 of 24.6 GB.

**Fix, training unchanged** (`train_joint_pipeline.py` `EpochValidation.measure`): MIST in eval mode for the
validation (the cheap nested-pair path; restored to train afterwards, which flipped the eval-loaded MIST to train
until 2026-11-20, [modular pipeline](../modular-pipeline/design.md#speed-up-2026-11-14)), MIST batch 64 instead of 512, and
`torch.cuda.empty_cache()` before and after. Validation runs under `fork_rng` with its own seeded generator, so the
training draws and the trained model do not change; the logged `val/*` rows now read MIST without dropout, as the
final evaluation always did. Not exercised on CPU (the joint model needs more than the 6 GB allowed tonight).

- Requeued: `outputs/training/queue-overnight.d/93c7a-joint-e2e-merged-32-step17k-mist.sh` (copy of `93c4u`, estimate
  3.0, deletes the failed run folder first, and logs available RAM and CUDA memory every 30 s to
  `modular-pipeline/joint-finetune-e2e-merged-32-step17k-mist-memory.log` to confirm or refute the cause).
- Merged-64 joint, requeued as `93c7b-joint-e2e-merged-64-mist.sh` (after `93c7a`): `JointModel.candidate_fingerprints`
  runs MIST in chunks of `PAIR_BUDGET // tokens²` rows (600,000 pair rows, the cap-32 load; 142 rows at 65 tokens),
  each under `torch.utils.checkpoint` (non-reentrant, RNG state preserved), when the input has more than 33 tokens
  and gradients are on; up to 33 tokens nothing changes (in src and the control copy). CPU check (12 rows × 65 tokens,
  chunks of 4, 4.1 GB): with dropout off the chunked outputs equal the unchunked ones exactly and the gradients within
  5e-6. With dropout on they differ: each chunk draws its own masks, so the masks are a different draw of the same
  distribution (like another seed), not the unchunked path's masks; bit-identical masks would need the full tensors
  that chunking avoids. Gate at its start: novel [M+H]+ isomer RR not lower than merged-32's (`paired-vs-merged-32.json`)
  and novel radius-1 recall of MIST higher (`merged-64-20k` against `merged-32-66k` `novel_radius.csv`); else "bar not
  met; skipping", exit 0. A 30-second RAM/CUDA log (`modular-pipeline/joint-finetune-e2e-merged-64-mist-memory.log`)
  stops the job above 23,000 MiB of CUDA. About 3.2 h (step about 0.85 s with the recompute).
- (Superseded) `93c8-joint-e2e-merged-64-mist.sh` moved to `queue-research.hold/`: at cap 64 the joint's own training step would
  need about 4× the cap-32 pair activations (B ≈ 560 inputs × 65² × 1,024 in bf16, about 4.8 GB a tensor), far beyond
  the card, so it would spill into host RAM in training, not only in validation. It needs a lower-memory MIST training
  step first (the pair-skipping path in training is a behaviour change, see above) or chunked MIST forward.

### Second failure of the merged-32 joint (93c7a, 2026-11-16 01:52-02:05) and its fixes

- **Wrong validation from a compiler bug in the eval pair path.** Epoch-0 validation read found .098 / bit recall .636
  against .234 / .764 for the same checkpoint on the old code. The fast eval `pair_features` built the pair tensor by
  `index_put` into an `expand`ed constant; eager PyTorch copies it, but under `torch.compile` (the joint compiles MIST
  with `dynamic=True`) the result was garbage: compiled against old code, max difference .999 on CPU, eager 1e-6.
  Rewritten as `index_put` into fresh zeros plus `torch.where` with the constant: compiled and eager both within 1.5e-6
  of the old code at caps 32 and 64. Affected only compiled eval MIST, which is the joint's per-epoch validation; the
  final evaluation, sampling, probe and readouts run MIST eagerly and the fine-tunes compile it in training mode, so
  no reported number other than 93c7a's validation was touched.
- **CUDA spill at the epoch boundary.** The memory log showed 21.5 GB of CUDA through training, 13 GB after validation,
  then available host RAM 18 → 9 → 8.6 GB at epoch-1 start and `CUDA driver error: device not ready` while allocating
  the (rows, tokens², 1,024) bf16 pair tensor: the cap-32 training step itself runs at the card's edge and spills into
  host memory. `JointModel.candidate_fingerprints` now chunks and checkpoints MIST above 21 tokens (caps 32 and 64;
  merged-20 and per-spectrum runs unchanged), `PAIR_BUDGET` 300,000 pair rows (275 rows a chunk at 33 tokens, 71 at
  65), in `src` and the control copy. Dropout masks are a different draw of the same distribution (accepted). CPU
  check with the compiled MIST: two chunked training steps run and backpropagate. Workers were already persistent.
- Requeued as `93c7a2-joint-e2e-merged-32-step17k-mist.sh` (estimate 2.6 steps/s for the recompute; the 30-second
  memory log now also stops the job above 23,000 MiB of CUDA). `93c7b` (merged-64 joint) uses the same code; its gate
  passes on the 93c7 readout (novel [M+H]+ isomer RR .650 against merged-32's .643, novel radius-1 recall of MIST .792
  against .768; against the 66k control +.037 all, +.033 novel).
- **Third failure (93c7a2, 02:28): host RAM at validation.** CUDA held at 13.3 GB with chunking, but available RAM
  fell 16.8 → 6.7 GB within a minute of validation starting (another agent's prefetch had taken about 10 GB from
  02:22). The per-epoch validation is logging only, so the run skips it: new `train_joint_pipeline.py
  --no-epoch-validation` (`epoch_validation`, default on; when off the validation set is not even built). Likely
  source of the ~10 GB, not verified: the first eval-mode MIST call compiles new dynamic-shape graphs with 4 inductor
  compile workers, beside the annotation and decoder-sampling work. Requeued as
  `93c7a4-joint-e2e-merged-32-step17k-mist.sh`; `93c7b` gets the same flag.
