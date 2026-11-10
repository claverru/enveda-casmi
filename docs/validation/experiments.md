# Experiments

## Light graph diffusion, 2026-11-01

Run `light-f0`: `configs/baseline.yaml` as of this date, fold 0, seed 20261101, 10 epochs, no git
revision because nothing was committed. Dim 128, 2 encoder layers, 3 graph layers, 16 latents,
256 peaks, 50 diffusion steps. It took about 36 minutes on an RTX 3090.

Only the epoch 5 weights exist, because `ModelCheckpoint` monitored `val/mrr25` and stopped saving
once it stopped improving. `scripts/pipeline/train.py` now always saves the latest epoch. The
stopped run `light-f0-r2` reached one epoch and is not a result.

| Epoch | MRR@25 | Valid | Formula match | Formula top-1 | Formula top-5 | Graph loss |
|---|---|---|---|---|---|---|
| 1 | 0.000 | 19% | 3.6% | 39% | 66% | 0.208 |
| 5 | 0.004 | 48% | 15% | 64% | 84% | 0.206 |
| 10 | 0.001 | 49% | 16% | 68% | 86% | 0.200 |

These use 256 validation molecules and 16 samples. At 64 samples, epoch 5 scores 0.003 on
`val/mrr25` and 0.005 on `val/mrr25_count`.

### Why the score is near zero

The denoiser generates plausible graphs without using the spectrum. Scripts are in
[`scripts/adhoc`](../../scripts/adhoc/INDEX.md), on the epoch 5 weights.

- **The formula is not the bottleneck.** With the true formula, 1.6% of molecules are hit and the
  best Tanimoto averages 0.20, against 1.6% and 0.18 with predicted formulas. Hits are small
  molecules: 3 of 8 below 10 heavy atoms, 1 of 64 at 10 to 19, none of 184 at 20 or more.
- **The spectrum barely changes denoising.** At t=25 the validation loss is 0.1856 with the right
  spectrum and 0.1860 with another molecule's. Other noise levels agree.
- **It underfits rather than overfits.** Training graph loss stalls at 0.181 from epoch 2, and
  train and validation behave alike by noise level.
- **The denoiser works as a graph cleaner.** At t=1 it restores 94% of graphs exactly and 43% at
  t=5, but at t=25 it recovers only 33% of bonds and at t=40 almost none.
- **The encoder carries little structure.** Among the top predicted fingerprint bits, 37% are
  correct on validation against 30% for a constant predictor, and the model's loss is 0.0749
  against 0.0841. Peaks do reach the model: removing them doubles the formula error, from 0.76 to
  1.80 atoms per element.

The cause of the weak conditioning is not established. Candidates are an underpowered encoder,
latents that are averaged and shared with the other heads, and a loss dominated by high-noise
pairs whose entropy no spectrum can remove, because atoms of one element are interchangeable.
