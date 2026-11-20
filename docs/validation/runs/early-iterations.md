# Early iterations, 2026-11-01 to 2026-11-02

First 5-epoch iterations on the graph decoder and the light encoder, with the research notes, audits and checks of
the same days. Goal: raise exact-structure recovery. Main measure: found rate from t=20 on 128 held-out molecules,
16 samples, true formula; also `val/found`, `val/mrr25` and held-out best Tanimoto from pure noise. Every run is 5
epochs from fresh weights with one main change; changes that do not help are reverted.

These runs use the validation before its [change on 2026-11-02](../validation-protocol.md#history) and do not compare
with later tables ([corrected validation](corrected-validation.md) onward).

## Baseline

`chained-rank-e20`, stopped at epoch 12. Held-out from t=5, t=10, t=20, t=50: found 92%, 41%, 2.3%, 0%. Best
Tanimoto from t=50: 0.20. Training molecules scored the same, so it underfits.

## Iterations

| Run | Change | t=10 found | t=20 found | Pure-noise Tanimoto | val/found | Decision |
|---|---|---|---|---|---|---|
| chained-rank-e20 | Baseline, 3 layers, latents | 41% | 2.3% | 0.20 | 0.4% | Reference |
| tokens-e5 | 5 epochs, 4 layers, tokens instead of latents | 27% | 0.8% | 0.18 | 0.4% | New 5-epoch reference; keep tokens |
| cycles-e5 | Cycle counts and six-walk feature | 27% | 0.8% | 0.18 | 0.6% | No effect on cliff, kept for now as it costs nothing |
| large-e5 | dim 256, edge 64, 5 layers, 8 heads, atom-pair batch limit | 44% | 1.6% | 0.19 | 0.8% | Keep: big gain at t=10; right and wrong spectra equal at t=20 |
| focus-e5 | 80% of molecules trained on t=5-25 | 48% | 2.3% | 0.21 | 1.4% | Keep: best so far, MRR .0124 at 5 epochs |
| pairs-e5 | Pair walk features on edges | 56% | 1.6% | 0.21 | 1.2% | Keep: t=10 and Tanimoto improved; t=20 is noise at 128 molecules |
| oracle-bits-e5 | True fingerprint bits as tokens, no spectrum | 73% | 10.9% | 0.35 | 7.2% | Gate passed: MRR .0723, 5.5% exact from noise, wrong bits 0.8%. Decoder works; spectrum information is the limit |
| predicted-bits-e5 | Predicted bits as tokens, half teacher-forced with 25% drop | 52% | 3.9% | 0.23 | 1.0% | Keep: paired gap 4.6% at t=20, t=15 found 17% vs 10% wrong; fingerprint loss .0575. NP MRR still 0 |
| formula-bits-e5 | Formula as input to bit predictor | 50% | 4.7% | 0.23 | 1.4% | Reverted: no gain, validation fingerprint loss worse at .0623 |
| knn-bits-e5 | Bits start from DreaMS nearest neighbours, head as residual | 52% | 6.2% | 0.25 | 1.6% | Keep: best real run. 1.6% exact from noise, wrong spectrum 1.6% at t=20, paired gap 6.1%, top-bit precision 54.6%. NP MRR 0 |
| profile-e5 | Full bit probability vector as global condition | 53% | 6.2% | 0.24 | 1.2% | Reverted: right-spectrum loss not better, formula match fell to 17% |
| warm-e5 | 10 cumulative epochs: oracle-bits-e5 decoder, then knn bits | 60% | 10.9% | 0.29 | 3.1% | Not comparable: broke the 5-epoch limit. MRR .0241, 3.1% exact from noise, formula match 31% |
| chain2-e5 | 15 cumulative epochs: continues warm-e5, sampler keeps last batch | 66% | 12.5% | 0.31 | 4.9% | Not comparable: broke the 5-epoch limit. MRR .0349, 3.9% exact from noise, wrong spectrum 4.7% at t=20, formula match 36% |
| chemistry-e5 | Fused aliphatic structures drawn 6x, other NP-like 2x | 28% | 0.8% | 0.19 | 0.4% | Inconclusive: formula loss blew up to 26 on 76 of 511 logged steps, formula top-1 fell from .67 to .37 and rank doubled. Gradient clipping let the spikes swamp the decoder updates |
| chemistry-bounded-e5 | log1p on formula loss, same sampling | 0% | 0% | 0 | 0% | Failed: collapsed from step 1400, paired gap 0. Spectrum token length 2446 vs 17 in knn-bits-e5, spread unchanged. Mixing layer has no output norm, so formula loss was a symptom |
| chemistry-norm-e5 | LayerNorm on encoder output, same sampling | 55% | 6.2% | 0.24 | 1.0% | Keep norm: collapse gone, formula loss peak .04, formula top-1 .73. Revert sampling: no gain over knn-bits-e5, NP MRR 0, MRR .0068 final, .0127 peak |
| teacher-e5 | True-bit share 100, 100, 75, 50, 25% across epochs | 56% | 3.1% | 0.24 | 1.6% | Inconclusive: t=20 right 3.1% vs wrong 4.7% is noise at 128 molecules. MRR .0114, rising at the end; fingerprint loss .0509, lowest so far |
| live-b128-e5 | Stopped at epoch 3 of 5. Live DreaMS at 1e-4, peak tokens, batch 128, pair limit 300k, hydrogen budget, connectivity input, formula vote | not run | not run | not run | 0% | Failed: valid 11% and MRR 0 after 2 epochs; formula top-1 .77. At batch 256 the same model ran out of VRAM and took 46 s per step |
| budget-b128-e5 | Stopped at epoch 3 of 5. Cached encoder, otherwise live-b128-e5 | not run | not run | not run | 0% | Failed: valid 8%, so the live encoder is not the cause. Budget gradient on the decoder 1.56 vs graph 0.044; sampler ends with 2 overvalent atoms per molecule against 0.05 for t=2 noise. Forcing the fragment input at sampling did not change validity (16 vs 18 of 96) |
| budget-light-e5 | Budget weight .001, cached encoder, batch 128, hydrogen budget, connectivity input, formula vote | 62% | 9.4% | 0.27 | 1.8% | Keep: best fresh 5-epoch run. Wrong spectrum 2.3% at t=20, 20% vs 8.6% at t=15, valid 77%, formula match 34%, formula top-1 .79. MRR .0166 peak, .0132 final; 0.8% exact from noise; NP MRR 0 |
| live-light-e5 | Stopped at epoch 4 of 5, step 8169; tested at epoch 3. Live DreaMS and peak tokens on budget-light-e5 | 59% | 3.1% | 0.26 | 2.0% | Keep: top-bit precision 56.6%, fingerprint .0489 and rank .072 are best so far, formula top-1 .82, valid 78%, paired gap 7.7% at t=20. MRR .0125. t=20 found is noise at 128 molecules |
| isomer-live-e5 | Stopped in epoch 3 of 5. Isomer-weighted bit loss on the token head, same-formula rank rivals, rank weight .025, pair limit 150k, allocator setting | not run | not run | not run | 0.6% | Reverted weighting on the token head: it miscalibrated bits, plain fingerprint loss .0658. Slowdowns gone: VRAM 15.3 GB, no 180 W episodes in 13.5 minutes |
| isomer-head-e5 | Isomer output separate from token head, weight .25; same-formula rank rivals, weight .025; validation at 10 ppm; full epochs; no epoch 5 validation row | 63% | 9.4% | 0.27 | 2.4% | Keep: best run. Top-bit precision 59.0%, 2.3% exact from noise, formula top-1 .89 and top-5 .95, fingerprint .0476, paired gap 8.8% at t=20, t=15 23% vs 14% wrong. MRR .0155, by count .0199; NP MRR 0 |
| swap-e5 | Stopped in epoch 4 of 5. Isomer-head setup plus 30% swap-corrupted low-noise training, Tier A rules and pair mask | not run | not run | not run | 0.4% | Sampling far behind isomer-head-e5: valid 28.6% vs 74.4% at epoch 3, MRR .0040 vs .0150, encoder level. Swap corruption removed (see below) |
| features-e5 | Stopped in epoch 3 of 5. Isomer-head setup plus Tier A, ring and neighbour inputs, 4x loss on small-ring bonds | not run | not run | not run | 1.0% | Inconclusive: MRR .0075, valid 57%, formula match 16%, 28% on valid samples at epoch 2 |
| light-e5 | No DreaMS: 2.4M peak encoder, live kNN table, ring and neighbour inputs, 4x small-ring loss, Tier A | 61% | 2.7% | 0.26 | 2.0% | Keep for iteration: top-bit precision 53.1%, t=15 21.5% vs 10.9% wrong, MRR .0150, valid 73%, formula match 33%, formula top-1 .83, fingerprint .0522, about 10 minutes per epoch |
| light-v2-e5 | light-e5 plus context in encoder, peak differences, similarity loss, attention pooling | 63% | 5.5% | 0.26 | 2.0% | No clear gain: top-bit precision 53.2%, MRR .0175, formula top-1 .81, fingerprint .0527, table 51% filled |

- Skeleton recovery ignoring bond orders equals exact recovery (27% and 27% at t=10), so bond orders and
  Kekulisation are not the barrier.
- More training helps: the 12-epoch run beat 5-epoch runs on the cliff at smaller size.

## Measurement

- 3 against 2 hits of 128 at t=20 cannot separate right from wrong spectra, so the cliff test adds t=15 and a paired
  loss on identical noise over up to 512 molecules.
- DualLGD reports strong numbers, but its code may leak atom order; 74% of bonds here join consecutive indices, so any
  ordinal feature would flatter cliff tests.
- Natural products: 0 of 59 is not proof (41% likely at a 1.5% hit rate). They are not harder on size, formula or
  neighbours, but have more fused aliphatic rings and more oxygen; NP-like structures got 11% of training draws.

## Research notes

- Bit prediction: formula alone predicts 50.9% of top bits on held-out molecules, DreaMS kNN 54.3%, blend 57.0%, so
  the 50% MLP added nothing beyond the formula. oracle-bits NP MRR was .017 on 59 molecules.
- Loss weights must be set from gradient norms on the decoder, not loss values: at weight .1 the budget loss read .06
  but its gradient was 36 times the graph gradient, and validity fell from 70% to 8%.
- Literature (2026-11-02, not rechecked): gold fingerprints reach 47-74% on published decoders against our 5.5% at 5
  epochs, so the decoder may be the first limit rather than spectrum information. Molecule views: ours 1.4M, DiffMS 280M.

## Live DreaMS VRAM slowdowns

Live DreaMS at batch 128: GPU power fell from about 340 W to 180 W for 15-33 s mid-epoch at 100% utilisation and
24.1 of 24.6 GB VRAM (ten episodes, 22% of samples over 21 minutes); the same pattern came with 46 s per step at batch
256. Probable cause, not proven: a batch overflows VRAM and WSL spills into system memory instead of raising an
out-of-memory error. It costs time, not results, so watch power rather than utilisation.

## Audit of 2026-11-02

By code reading and CPU checks; confirmed unless marked:
- Bit tokens, kNN prior and formula votes existed only in scratch code, so `predict.py` could not load the model
  (fixed by the refactor below).
- Isomer weights depend on the formula, which the bit head never sees, so it inflates bits active in some isomer
  group. On 96 held-out molecules the on-bit sum was 92.6 vs 43.9 true, and top-64 hit rate .411 vs .438 for
  live-light-e5. Select tokens from an unweighted head.
- Formula tolerance was 10 ppm but the precursor filter 20 ppm: 18 of 512 validation molecules had no listed formula,
  mostly riken. Only 0.1% of enveda spectra exceed 10 ppm.
- Plausible: 14% of true graphs have nonzero hydrogen budget, mostly -4, as S and P use fixed valences.
- DreaMS padding differs from the published model below 100 peaks: cosine .70 under 10 peaks. Harm is small, -.24
  points of prior precision.
- `val/rank` used mass-window rivals, while training and inference rivals share a formula.
- `SizeBatchSampler.__len__` dropped about 9% of each epoch: 2,044 of about 2,237 batches.
- Charged, unsupported or oversized structures remove 2.2% of spectra, invisibly to validation.

Found consistent: noise and sampler, atom order, graph round trip, metric key, kNN leak, adduct and formula maths,
learning-rate schedule, masks, train/eval state.

## Checks on isomer-head-e5 and light-v2-e5

- **Draft refinement:** only 64 of 499 validation molecules have a top-kNN neighbour with identical heavy atoms; those
  drafts reach Tanimoto .71 and are never exact. With up to 4 drafts and 8 samples each, found was 12.5% from t=5,
  9.4% from t=10, 3.1% from t=15 and 1.6% from t=20, against 1.6% from pure noise and 1.6% from t=10 with the wrong
  spectrum. From t=5, 44% of valid samples returned the draft. Counts are small: 8, 6, 2, 1 and 1 of 64.
- **Refactor reproduction:** bit predictor, kNN prior and formula votes moved from scratch into `src`. isomer-head-e5
  reproduced top-bit precision 59.0% on the new code; cliff 0.8% from noise against 2.3% and 7.0% against 9.4% at
  t=20, sampling noise at 128 molecules. SAFE conversion (`representations/safe.py`, stereo-free): 3,000 of 3,000
  canonical and random round trips match metric keys, 47 tokens, mean length 51, mean 5.6 fragments.
- **Relatives:** 499 molecules, 32 samples. Overall found 4.2%, MRR .0267. With a training relative at Tanimoto ≥ .7
  (277): found 2.5%, top-bit precision 72.5%. Without (222): found 6.3%, precision 47.4%. Hiding relatives from kNN:
  found 2.5% unchanged, precision 65.2%, formula top-1 .91 to .90. Size confound: molecules without a relative are
  smaller, median 22 heavy atoms against 27, 19% against 5% under 15 atoms, so their higher found rate is not a sign
  of easier novel chemistry.
- **Bundle ablation on light-v2-e5** (499 molecules, each part switched off at evaluation): full model fingerprint
  .0527, precision 55.7%, formula .81, rank 1.04. No kNN prior: .0725, 38.3%. No context: .0615, 49.3%, .72, rank
  2.19. No peak differences: .0535, 55.2%, .82, rank 1.28. Mean pooling: .0529, 55.5%. Similarity loss:
  nearest-neighbour Tanimoto .264 vs .254 in light-e5, random .124. This shows dependence, not what training would
  have reached without each part.

## Mass offsets by library

- **Electron mass**, median precursor minus theoretical on [M+H]+: enveda-180 +.72 mDa, enveda-np-examples +.69,
  against an electron mass of .55. massbank, mona, msdial and pluskal_ms2 sit at 0 with almost no spread, so those
  precursors look computed, not measured. gnps +.07, masaryk +.17, spectraverse +.12, riken wide. Negative mode:
  enveda-180 +.26, enveda-np-examples +.17.
- **Fragments**, median error against electron-corrected subformula ions (single match within 3 mDa, precursor under
  380, up to 1,500 spectra per library and adduct): [M+H]+ enveda-180 +.47 mDa, enveda-np-examples +.45, others
  within -.14 to +.17. [M-H]-: enveda-180 +.03, enveda-np-examples -.08, but pluskal_ms2 -.52, riken -.51, mona -.50,
  spectraverse -.38, msdial -.28, gnps -.20. So Enveda positive fragments and many public negative fragments look
  uncorrected by about one electron mass. Only the Enveda positive correction is official; the rest is inference.
  Mass corrections apply at data loading.

## Removed on 2026-11-02

Swap corruption, which cost about 40 points of validity and was never shown to help refinement; attention pooling and
the similarity loss, which did nothing in the ablation. The live table refreshes from all training spectra before
each validation. `predict.py` runs a light, live-kNN model with the bundle holding the table, fingerprints and
formulas, so inference needs no DreaMS; it must run under autocast, because PyTorch's attention fast path returns NaN
with the float pair mask.
