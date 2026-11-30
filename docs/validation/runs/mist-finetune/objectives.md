# MIST fine-tune: objectives and the bit refiner (2026-11-15)

Objective and head arms of the [MIST fine-tune](recipe-and-readout.md).

## Radius 0-1 weighted objective (queued 2026-11-15)

Lever 2 of the [fingerprint gaps review](../../../research/review/2026-11-15-fingerprint-gaps.md#2-radius-0-1-weighted-objective),
after the radius-split oracle ([modular pipeline (0b)](../modular-pipeline/overnight-frozen-encoder.md#0b-radius-split-oracle-on-joint-finetune-2026-11-15-1210-1221-radius-0-1-carries-the-gap)):
true radius 0-1 bits give found@16 .542 against .287 and padding out the false bits .442, so radius 0-1 recall and
precision both matter. Same per-spectrum recipe as `finetune-all-adducts-66k`; only the loss changes.

**Design.**
- `scripts/adhoc/build_bit_radii.py` (reuses `evaluate_joint_pipeline.bit_radii`): for the 244,568 structures of the
  annotation cache, the on-bits whose smallest environment radius is 0 or 1, packed like `fingerprints.npy`
  (`outputs/experiments/mist/bit-radii/masks.npy`), and per bit the share of its on-occurrences at radius 0-1
  (`shares.npy`). 28 s, 1.3 GB RSS; radii match the stored fingerprints on every bit. Radius 0-1 is 62.3% of the
  on-bits (the review's "two thirds radius 2" is the other way round); 666 bits are at radius 0-1 in at least half
  their occurrences.
- `finetune_mist.py --radii … --radius-weight 2`: the final cosine and soft Tanimoto with per-bit weights inside the
  sums (cosine of √w·p against √w·t): 3 on the truth's radius 0-1 on-bits (missed positives), 1 on its radius-2
  on-bits, 1 + 2 × the bit's radius 0-1 share on off-bits (false bits of mostly radius 0-1 type cost up to 3; mean
  off-bit weight 1.35). The folded intermediate terms stay unweighted. The review's extra BCE on radius 0-1 on-bits is
  left out: one mechanism, and the weighted Tanimoto already penalises both kinds of error.
- `fingerprint-gap-probes/readout.py <out> <checkpoint>` replaces `merged.py`: it reads a merged or per-spectrum MIST
  by its settings and writes, against the 66k bits, recall by radius (novel, relatives), by radius × frequency ×
  neighbour share, and a precision table (top-64 false bits a molecule, false bits of mostly radius 0-1 type, radius
  0-1 hits, radius 0-1 precision = hits / (hits + those false bits)), for MIST alone and the mean with the encoder.
  On the 66k checkpoint it reproduces `66k/bits.npz` exactly. 66k novel: 35.3 false bits in the top 64, 19.8 of
  mostly radius 0-1 type, radius 0-1 precision .529 (mean with the encoder .507).

**CPU verification.** Weighted loss with all weights 1 equals the unweighted loss (2.07872 both). Six steps,
`--radius-weight 2`, 400 structures, batch 64: checkpoint written, 2.7 GB RSS; masks lie inside the on-bits, weights
3.0 / 1.0 / 1.35 mean on radius 0-1 on-bits / radius-2 on-bits / off-bits. The GPU step is the control's plus a few
elementwise ops: about 31 ms, 66,000 steps in about 35 minutes.

**Queued** in `outputs/training/queue-overnight.d`:
- `93a5-mist-radius-weighted.sh`: `mist-variant-3.sh finetune-radius-weighted-66k "--steps 66000 --radii
  outputs/experiments/mist/bit-radii --radius-weight 2"`, about 40 minutes with the profile.
- `93a6-mist-radius-weighted-readout.sh`, CPU, about 6 minutes: `probe_mist_isomers.py` (66k and weighted) into
  `outputs/experiments/mist/isomer-readout-radius-weighted` with `paired.json`, and `readout.py` into
  `fingerprint-gap-probes/radius-weighted-66k`; the radius, share and precision tables in the queue log.
- `93a7-joint-e2e-radius-weighted-mist.sh`: bar novel radius-1 recall of the mean with the encoder ≥ .77 (66k .742)
  and novel [M+H]+ isomer RR not lower (paired, true formula); relatives' radius-1 change logged beside it. Below
  the bar it logs "bar not met; skipping" and exits 0. Otherwise `GPU_FLOOR=60 MIST_CHECKPOINT=…/finetune-radius-weighted-66k/checkpoints/final.ckpt
  joint-variant-2.sh joint-finetune-e2e-radius-weighted-mist "" "" 5.68`, the control's exact recipe, about 50
  minutes; read against `joint-finetune-e2e-66k-mist` at novel found@16 +.02 on 2,016 × 16.

If the merged run passes, merged input plus this weighting is the follow-up; not built. The filler jobs
`93b-e2e-rank-loss-mist.sh`, `94-mist-pooled.sh` and `95-joint-pooled-mist.sh` moved to
`outputs/training/queue-research.hold/` (rank loss and output pooling are on the stop list).

## Same-formula isomer contrastive term (queued 2026-11-15)

Neither our MIST nor the public FPNet trains against same-formula isomers (FPNet's negatives are random pool
candidates, mostly of other formulas: [MIST](../../../research/encoder/mist.md#public-fpnet-on-the-same-isomers-2026-11-15)),
and isomer RR is the readout. GLACIER's listwise isomer term ([bet 1b](../../../research/encoder/forward-model-bets.md#bet-1b-isomer-contrastive-glacier-fine-tune-2026-11-14))
failed because its decoys were easy for the forward model; for MIST trained from the released weights they are not
(below).

**Design.**
- Decoys: `forward-models/glacier-decoys/decoys.parquet` (bet 1b's mining: per labelled structure outside the
  GLACIER fine-tune's held-out set, the 16 same-formula pool members with the highest Tanimoto to the truth; held-out
  keys, the validation-300 candidates and the 20k probe's negatives excluded by key). `scripts/adhoc/build_mist_decoys.py`
  turns them into packed fingerprints (`packed_fingerprint` of the stored SMILES, identical to the tautomer-canonical
  path on 1,000 of 1,000 and 35× faster) and per-structure slots, dropping decoys whose fingerprint equals the
  truth's, any held-out structure's or any validation-300 candidate's (29,685 excluded fingerprints; key exclusion
  alone left 2,495 decoys sharing a validation-300 candidate's fingerprint, now 0). Output
  `outputs/experiments/mist/isomer-decoys`: 3,798,755 decoys, 241,381 of 244,568 structures with decoys, 15.5 a
  structure; 2.1 minutes on 4 processes, 1.9 GB RSS, 1.9 GB on disk.
- `finetune_mist.py --decoys … --isomer-weight 0.5`: + 0.5 × the listwise softmax cross-entropy over the cosine of
  the final prediction to the truth's and its decoys' fingerprints (temperature .05, truth positive; samples without
  decoys left out). Per-spectrum `finetune-all-adducts-66k` recipe otherwise. Loader: 1.1 ms a batch of 256 on one
  worker with decoys against .26 without; the GPU adds an unpack and a cosine over 256 × 17 × 4,096, so about 33 ms
  a step and 37 minutes for 66,000 steps.
- Weight .5: on 18 training batches the released weights have isomer cross-entropy 2.09 (truth above its decoys
  37.5% of the time, reciprocal rank .525) against a base loss of 1.04, so the term starts at about half the loss.
  The 66k model reaches .42 on the same, in-sample, rows (truth on top 90%) from the base loss alone; the term asks
  for that margin out of sample.

**CPU verification.** Decoy fingerprints match `decoys.parquet`'s Tanimoto to the truth (6 structures checked); 0
used decoys share a validation-300 fingerprint. Six steps, batch 64, `--isomer-weight 0.5`: checkpoint written, 2.7
GB RSS. A first version loaded the decoys under the dataset's `fingerprints` key and so replaced the targets
(truth cosine .24 against .85); the calibration above caught it before queueing.

**Queued** after the radius-weighted jobs:
- `93b1-mist-isomer-contrastive.sh`: `mist-variant-3.sh finetune-isomer-contrastive-66k "--steps 66000 --decoys
  outputs/experiments/mist/isomer-decoys --isomer-weight 0.5"`, about 45 minutes with the profile.
- `93b2-mist-isomer-contrastive-readout.sh` (CPU, about 6 minutes): as 93a6, into
  `outputs/experiments/mist/isomer-readout-isomer-contrastive` and `fingerprint-gap-probes/isomer-contrastive-66k`.
- `93b3-joint-e2e-isomer-contrastive-mist.sh`: bar paired novel [M+H]+ isomer RR ≥ +.03 and novel radius-1 recall
  of the mean with the encoder not lower; radius 0-1 precision of the mean logged beside it. Otherwise "bar not met;
  skipping", exit 0; on a pass the control's joint recipe as `joint-finetune-e2e-isomer-contrastive-mist`.

## Bit refiner: self-attention across candidate bits (queued 2026-11-15)

**Idea and evidence.** Every fingerprint bit is an independent sigmoid today: MIST's `predicted` links bits only through
its linear unfolding cascade, the encoder's bit logits are independent, and only the encoder's detector lets the top-64
tokens attend to each other, which can gate a bit but never add one. Missed novel radius-1 bits sit at median rank 173
of the blend ([modular pipeline (0b)](../modular-pipeline/overnight-frozen-encoder.md#0b-radius-split-oracle-on-joint-finetune-2026-11-15-1210-1221-radius-0-1-carries-the-gap)),
inside a 256-bit candidate set; on the training inputs below the top 256 of the mean hold 88% of the true bits. Given
true radius 0-1 bits the decoder fills in radius 2 itself (found@16 .287 → .542), so bits depend on each other strongly
(radius-1 environments imply their radius-0 atoms; the formula bounds the atoms). The refiner learns that dependence
on the candidates.

**Design (first version: frozen inputs).**
- `enveda_casmi.modular.refiner.BitRefiner`: the top 256 bits of the mean of the encoder's and MIST's fingerprints,
  each a token of its bit embedding plus a linear map of (encoder logit, MIST logit, mean logit, the bit's radius 0-1
  share from `bit-radii/shares.npy`), and one formula token; a 3-layer pre-norm transformer, width 256, 4 heads; the
  refined logit is the mean's logit plus a zero-initialised head, so it starts at the mean. Bits outside the 256 keep
  the mean. No cross-attention to MIST fragment states or encoder peak states: neither is cached, and MIST's token
  states would be about 3 GB for the training set; the oracle's dependence is among bits.
- Training molecules: the 19,487 `probe-isomer-negatives-20k` structures. They are fold-0 training molecules that
  MIST's fine-tunes held out, so MIST 66k reads them out of sample; the encoder's kNN memory skips the molecule's own
  structure (its bit head saw them). `scripts/adhoc/build_refiner_inputs.py` writes their encoder probabilities
  (pooled over spectrum sets, as the probe reads validation), MIST 66k probabilities (mean over the ten MIST adducts'
  spectra, true formula), formulas, fingerprints and radius 0-1 masks. On 160 of them: cosine to the truth encoder
  .630, MIST .671, mean .688; top-64 recall .752 / .794 / .801. That build needs 8.5 GB of RAM, so it runs inside the
  GPU job, not on CPU now.
- `scripts/adhoc/train_bit_refiner.py`: BCE on the 256 candidates (with the radius 0-1 weights of the radius-weighted
  MIST, W = 2, only if that run passed its bar, else plain), 5% of the structures held out for per-5-epoch validation
  (recall, radius 0-1 recall, false bits of refined and mean), AdamW 3e-4, 200 warm-up steps, cosine, 3,000 steps of
  128 (about 20 passes), bf16.
- Readout `fingerprint-gap-probes/refiner_readout.py`: on validation-300's 140 molecules, the refiner on the cached
  encoder and 66k inputs (true formula), against the 66k mean: top-64 recall by radius (novel, relatives), false bits,
  radius 0-1 precision, cosine, and isomer RR by cosine to the candidates, paired. The isomer RR here is per
  structure over all adducts' spectra (the mean's novel .570), not the probe's [M+H]+ row.
- Joint: `evaluate_joint_pipeline.py` and `sample_joint_novo_lists.py --refiner refiner.pt` hand the decoder the refined
  fingerprint (top-1 formula of each list) in place of the blend. The first test is evaluation-only on
  `joint-finetune-e2e-66k-mist` (no retraining; its MIST and encoder are fine-tuned, so the refiner reads slightly
  shifted inputs).

**CPU verification.** Inputs on 160 structures (7,928 MIST spectra, 1 min). Refiner, 40 steps on them: runs, writes
`refiner.pt`, 2.0 GB RSS, .93 s a step at batch 32 on CPU. Readout with that refiner: runs in 25 s, 1.2 GB; its 66k-mean
rows reproduce `readout.py` (radius 1 .742, 34.4 false bits). `refined_fingerprints` handles empty formula lists; the
joint CLI parses `--refiner`. All gates tested on these outputs.

**Queued** (between the radius-weighted and isomer-contrastive jobs):
- `93a8-bit-refiner.sh` (GPU, about 15 minutes): inputs into `outputs/experiments/mist/refiner-inputs` (about 10
  minutes), then training into `outputs/experiments/mist/bit-refiner` (a few minutes).
- `93a8b-bit-refiner-readout.sh` (CPU, about 1 minute) into `fingerprint-gap-probes/bit-refiner`.
- `93a8c-joint-e2e-bit-refiner.sh`: bar novel radius-1 recall of the refined top 64 ≥ .77 (mean .742), false bits a
  novel molecule ≤ 30 (34.4), novel isomer RR not lower (paired). Below it "bar not met; skipping", exit 0. On a pass
  (GPU, about 25 minutes) the 480 evaluation into `joint-finetune-e2e-66k-mist/evaluation-refiner` and 2,016 × 16 into
  `novo-2016-refiner`, read against the same checkpoint's `evaluation` and `novo-2016` (novel found@16 .2065 on
  2,016). A pass then justifies a joint fine-tune with the refiner in the loop.

### Refiner v1 result and v2 (built, not queued)

v1 (93a8/93a8b, 2026-11-15 14:10): gate missed on radius-1 recall (.743 against .742), but on novel molecules radius-2
recall .416 → .454, radius 0-1 precision .507 → .563, false radius 0-1-type bits 22.1 → 17.5, cosine .687 → .695,
isomer RR +.014; relatives the same. Its decoder evaluation runs ungated (`93b2z`). Validation curve: val BCE lowest at
step 1,439 (.1648, recall .8084 against the mean's .7886), .1667 at 3,000: mildly over-fit on 18.5k structures. Candidate
coverage of the 66k mean on novel validation molecules: radius 1 .903 / .947 / .958 of true bits in the top 256 / 512 /
768, radius 2 .614 / .705 / .757.

v2 was built and CPU-checked, then dropped for [attention inside the encoder's head](../encoder-attention-head.md):
`finetune_mist.py --fold k` (2-fold cross-fit, structure index modulo 2), `build_refiner_inputs.py` (now the
cross-fit inputs: 120k cache structures, fold MISTs on the cached tokens, memory-mapped float16), `train_bit_refiner.py`
(K = 512, cross-attention to fold-MIST token states of up to 4 spectra computed on the fly), the refiner's
`fragments` / `candidates` settings (v1 `refiner.pt` still loads) and `--refiner` with fragments in the joint scripts.
Sized at about 1.3 GPU-h (two 33k-step fold MISTs 42 min, inputs about 20 min, training about 10 min).
