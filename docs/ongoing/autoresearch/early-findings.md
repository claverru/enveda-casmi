# Early findings, 2026-11-01 to 2026-11-02

Research queue, notes, audits and checks behind the [early iterations](early-iterations.md), on the validation before
its [change on 2026-11-02](../../validation/validation-protocol.md#history).

## Queue, from the research subagents

1. Concentrate t on 5-25 for most molecules; uniform spends few updates where recovery is decided.
2. Pair-level walk features on edges; a bond is a pair decision and atom features may miss it.
3. Low-floor noise: fewer fake bonds. Compare at equal information, because it makes t=20 easier.
4. Self-conditioning: feed the previous clean estimate back in. About 1.5 times step cost.

Warning: DualLGD reports strong numbers, but its code may leak atom order; 74% of bonds here join
consecutive indices, so any ordinal feature would flatter cliff tests.

## Notes

Conditioning research: 3 vs 2 hits of 128 at t=20 cannot separate right from wrong spectra, so the
test now adds t=15 and a paired loss on identical noise over up to 512 molecules. Next gate: true
fingerprint bits as tokens. If the decoder cannot use those, the decoder is the limit. Then
predicted bits, long decoder pretraining on structures, then guidance.

Bit prediction research: formula alone predicts 50.9% of top bits on held-out molecules, DreaMS kNN
54.3%, blend 57.0%, so the 50% MLP added nothing beyond the formula. Later leads: formula-residual
head, MIST 4M-aug checkpoint (MIT) as an input, subformula peak tokens. oracle-bits NP MRR was 0.017
on 59 molecules, so natural products remain unproven.

Natural products: 0 of 59 is not proof (41% likely at a 1.5% hit rate). They are not harder on size,
formula or neighbours, but have more fused aliphatic rings and more oxygen, and training barely
shows such chemistry: NP-like structures get 11% of draws. Queued: chemistry-based sampling weights,
and holding out all 245 NP structures in validation for a usable signal.

Loss weights must be set from gradient norms on the decoder, not loss values: at weight .1 the budget
loss read .06 but its gradient was 36 times the graph gradient, and validity fell from 70% to 8%.

Live DreaMS at batch 128 has VRAM slowdowns. On 2026-11-02, GPU power fell from about 340 W to 180 W
for 17 s mid-epoch, at 100% utilisation and 24.1 of 24.6 GB VRAM, and the fans eased off. The same
180 W pattern came with 46 s per step at batch 256. Probable cause, not proven: a batch overflows
VRAM and WSL spills into system memory instead of raising an out-of-memory error. It costs time, not
results, so watch power rather than utilisation.
Over 21 minutes, 22% of samples were low-power: ten 180 W episodes of 15-33 s at 100% utilisation, plus
about 2.5 minutes of validation, where utilisation swings between 0 and 100%.

Audit of 2026-11-02, by code reading and CPU checks; no GPU runs. Confirmed unless marked:
- Bit tokens, kNN prior and formula votes exist only in scratch code, so `predict.py` cannot load the
  model. A submission also needs the kNN index and pretrained DreaMS.
- Isomer weights depend on the formula, which the bit head never sees, so it inflates bits active in
  some isomer group. On 96 held-out molecules the on-bit sum was 92.6 vs 43.9 true, and top-64 hit rate
  .411 vs .438 for live-light-e5, at different epochs. Select tokens from an unweighted head.
- Formula tolerance is 10 ppm but the precursor filter is 20 ppm: 18 of 512 validation molecules have
  no listed formula, mostly riken. Only 0.1% of enveda spectra exceed 10 ppm.
- Plausible: 14% of true graphs have nonzero hydrogen budget, mostly -4, as S and P use fixed valences.
- DreaMS padding differs from the published model below 100 peaks: cosine .70 under 10 peaks. Harm is
  small, -.24 points of prior precision.
- `val/rank` uses mass-window rivals, while training and inference rivals share a formula.
- `SizeBatchSampler.__len__` drops about 9% of each epoch: 2,044 of about 2,237 batches.
- Charged, unsupported or oversized structures remove 2.2% of spectra, invisibly to validation.
Found consistent: noise and sampler, atom order, graph round trip, metric key, kNN leak, adduct and
formula maths, learning-rate schedule, masks, train/eval state.

Literature review of 2026-11-02, not rechecked: gold fingerprints reach 47-74% on published decoders
against our 5.5% at 5 epochs, so the decoder may be the first limit rather than spectrum information.
Molecule views: ours 1.4M, DiffMS 280M. Validation should exclude Tanimoto >= .7 neighbours; kNN gains
may not survive that. See `docs/backlog/untried-ideas.md`.

Draft refinement test on isomer-head-e5, 2026-11-02: only 64 of 499 validation molecules have a top-kNN
neighbour with identical heavy atoms; those drafts reach Tanimoto .71 and are never exact. With up to 4
drafts and 8 samples each, found was 12.5% from t=5, 9.4% from t=10, 3.1% from t=15 and 1.6% from t=20,
against 1.6% from pure noise and 1.6% from t=10 with the wrong spectrum. From t=5, 44% of valid samples
returned the draft. Counts are small: 8, 6, 2, 1 and 1 of 64.

Refactor of 2026-11-02: bit predictor, kNN prior and formula votes moved from scratch into `src`, with
tokens, encoder, bits and neighbours in their own modules. isomer-head-e5 reproduced top-bit precision
59.0% on the new code. Rerunning the cliff test on that checkpoint gave 0.8% exact from noise against
2.3% before, and 7.0% against 9.4% at t=20: at 128 molecules, those differences are sampling noise.
SAFE conversion is in `representations/safe.py`, stereo-free, with 3,000 of 3,000 canonical and random
round trips matching metric keys, 47 tokens, mean length 51, mean 5.6 fragments.

Relatives test on isomer-head-e5, 2026-11-02: 499 molecules, 32 samples, epoch 5 weights. Overall found
4.2%, MRR .0267. With a training relative at Tanimoto >= .7 (277): found 2.5%, top-bit precision 72.5%.
Without (222): found 6.3%, precision 47.4%. Hiding relatives from kNN: found 2.5% unchanged, precision
65.2%, formula top-1 .91 to .90. Natural products 0 of 59. Relatives stayed in training throughout.
Size confound: molecules without a relative are smaller, median 22 heavy atoms against 27, with 19%
against 5% under 15 atoms, so their higher found rate is not a sign of easier novel chemistry.

Bundle ablation on light-v2-e5, 499 molecules, switching each part off at evaluation: full model
fingerprint .0527, precision 55.7%, formula .81, rank 1.04. No kNN prior: .0725, 38.3%, others unchanged.
No context: .0615, 49.3%, .72, rank 2.19. No peak differences: .0535, 55.2%, .82, rank 1.28. Mean pooling:
.0529, 55.5%, no other change. Similarity loss: nearest-neighbour Tanimoto .264 vs .254 in light-e5,
random .124. This shows dependence, not what training would have reached without each part.

Electron mass by library, median precursor minus theoretical on [M+H]+: enveda-180 +.72 mDa,
enveda-np-examples +.69, against an electron mass of .55. massbank, mona, msdial and pluskal_ms2 sit at 0
with almost no spread, so those precursors look computed, not measured. gnps +.07, masaryk +.17,
spectraverse +.12, riken wide. Negative mode: enveda-180 +.26, enveda-np-examples +.17.

Fragment mass check, 2026-11-02: median fragment error against electron-corrected subformula ions, for
peaks with a single match within 3 mDa, precursor under 380, up to 1,500 spectra per library and adduct.
[M+H]+: enveda-180 +.47 mDa, enveda-np-examples +.45, others within -.14 to +.17. [M-H]-: enveda-180 +.03,
enveda-np-examples -.08, but pluskal_ms2 -.52, riken -.51, mona -.50, spectraverse -.38, msdial -.28,
gnps -.20. So Enveda positive fragments and many public negative fragments look uncorrected by about one
electron mass. Only the Enveda positive correction is official; the rest is inference.

Removed 2026-11-02: swap corruption, which cost about 40 points of validity and was never shown to help
refinement; attention pooling and the similarity loss, which did nothing in the ablation. Live table now
refreshes from all training spectra before each validation. Mass corrections apply at data loading.

predict.py now runs a light, live-kNN model on the visible test file with untrained weights: the bundle
holds the table, fingerprints and formulas, so inference needs no DreaMS. It must run under autocast,
because PyTorch's attention fast path returns NaN with the float pair mask.
