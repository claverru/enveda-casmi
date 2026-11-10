# Sampled bit sets: why they help and what to try next

**Status, 2026-11-08.** Follow-up 1 ran as `sampledinfer-e5` and was behind at 16 samples ([fine-tuning
night](../../ongoing/autoresearch/finetuning-night.md)); follow-up 4 became [Pretraining bit
inputs](pretraining-bits.md). Follow-ups 2 and 3 were not run, and sampled training sets were not adopted.

Research of 2026-11-06 from the two runs' `metrics.csv` files.

## What the run changes

The variant `bits.py` (`/tmp/finetune-variants/sampled/enveda_casmi/modeling/bits.py`) computes
`scores = logits.detach() + log u − log(1−u)` in training only, then takes the top 64. Strength is the unperturbed
`sigmoid(logit)` of each chosen bit. The condition `logit + L > 0` with `L ~ Logistic(0, 1)` is an exact
Bernoulli(p) draw. Taking the top 64 of `logit + L` therefore draws Bernoulli bits whose logits share one offset
per row, chosen so that exactly 64 are on (a conditional-Poisson-style set). Logistic noise has a standard deviation
of π/√3 ≈ 1.8 logits. Bits near the cut-off (p ≈ .2, logit ≈ −1.4) are close to coin flips, bits above p ≈ .9 almost
always stay in, and bits ranked 65 to a few hundred enter carrying their low p.

## 1. Why it helps

### Evidence from the two runs (one seed each, spread about ±.015 MRR)

| Epoch | MRR ↑ sampled / incumbent | Found ↑ | Valid ↑ | Bit precision ↑ | Formula top-1 ↑ | Val graph loss ↓ | Train graph loss ↓ |
|---|---|---|---|---|---|---|---|
| 0 | .0251 / .0249 | 4.4 / 5.2% | 92.9 / 94.2% | .387 / .386 | .855 / .841 | .142 / .141 | .1324 / .1332 |
| 1 | .0413 / .0555 | 7.2 / 9.3% | 94.8 / 93.2% | .427 / .425 | .883 / .899 | .134 / .141 | .1309 / .1295 |
| 2 | .0676 / .0706 | 9.7 / 9.9% | 94.3 / 92.6% | .435 / .440 | .895 / .897 | .136 / .128 | .1282 / .1248 |
| 3 | .0938 / .0681 | 13.3 / 10.5% | 95.4 / 94.1% | .446 / .450 | .893 / .907 | .132 / .138 | .1205 / .1207 |

- **The gain is on the decoder side, not in the encoder.** At epoch 3, bit precision (.446 against .450) and formula
  top-1 (.893 against .907) are slightly behind. The "more encoder gradient through the peak tokens" mechanism
  would have to show up there, so it gets no support. recallfade2k3b-e5 showed that cleaner bits weaken the encoder.
  Noisier bits, by symmetry, could have strengthened it, but they did not do so measurably.
- **The sampled sets carry about the same information as the deterministic ones.** Training graph loss matches at
  epochs 3-4 (.1205 against .1207). The perturbation swaps tail tokens, not the confident core.
- **The curve looks like augmentation.** The run is behind on found at epochs 0-1 and ahead from epoch 3. That is the
  usual regularisation profile: slower fitting, then better generalisation.

### Likely mechanisms, most likely first

1. **Condition augmentation against memorising the set.** With deterministic top-64, each training molecule
   shows the decoder an almost fixed token set every epoch, so the decoder can learn that set to that graph.
   Sampling makes the set vary while keeping the graph target, so the decoder learns from the tokens that
   consistently predict structure. This is the cascaded-diffusion result: conditioning augmentation took FID
   from 5.84 to 2.79 at 16→64, and it helps most when the noise matches the upstream error. A Bernoulli draw
   from the encoder's own probabilities is that matched noise, to the extent the BCE-trained encoder is
   calibrated. MSNovelist uses the same idea and trains on fingerprints sampled from the predictor's error model.
2. **Calibration of `strength(p)`.** Deterministic sets only show p above the rank-64 cut-off, roughly .2 to 1.
   Sampled sets show p down to a few percent, paired with how often such bits are true. The one-dimensional
   `strength` slope, which only ever saw p = 1 in pretraining, then gets a well-spread input. The decoder learns
   to trust tokens in proportion to p, and that carries over to the deterministic inference set.
3. **Smoother conditional, more diverse samples.** A decoder trained on a distribution of sets for each graph is
   less overconfident, so its 16 samples from the fixed set may spread more. More distinct candidates means
   more found when ranking is by `rank_scores`, which ignores counts. Validation logs no distinct-candidate count,
   so this is unverified. It would show as found rising more than `mrr25_count`. The current numbers point that
   way but sit within noise: at epoch 3, `mrr25_count` is .0841 against `mrr25` .0938, while the incumbent had
   .0690 against .0681.
4. **Exposure to bits ranked 65 and beyond.** Bits ranked 65+ never reach the deterministic inference set, so
   exposure to them helps only through mechanisms 2 and 3. If inference also samples (proposal 1), it becomes
   direct.

### Literature

- **Gumbel top-k** (Kool et al. 2019; Vieira's note): top-k of `log w + Gumbel` samples k items without
  replacement, proportional to w. The logistic-on-logit form used here is the Bernoulli counterpart, with
  logistic = Gumbel − Gumbel. Both are valid. The logistic form matches the BCE head's independent-bit semantics,
  so there is no reason to switch to Plackett-Luce.
- **MARLIN** (arXiv 2607.04774):
  - Training: with p = .5, drop a fraction U(.1, .3) of the on-bits and add as many random off-bits. NPLIB1
    top-1/top-10 go from 13.20/16.19 to 15.19/20.42%.
  - Inference: every candidate is decoded from `f ⊙ b(c)`, an independent drop-only mask at .3, with 384 decodes
    per spectrum. Candidates are filtered by ppm, deduplicated by InChIKey block and ranked by Tanimoto to the
    predicted fingerprint, not by frequency. Removing this diversity takes 16.94/23.54 to 12.83/14.94%, the
    largest ablation in the paper.
- **MSNovelist** (Nat Methods 2022) trains on fingerprints sampled from cross-validated CSI:FingerID predictions,
  and found discrete inputs better than probabilities.
- **CADS** (Sadat et al., ICLR 2024) adds noise to the condition at inference, annealed to zero over sampling,
  to recover diversity in conditional diffusion. It needs no retraining. This is the image-diffusion analogue of
  per-sample bit sets.
- **StackGAN conditioning augmentation** (Zhang et al. 2017) samples the condition from a Gaussian around the text
  embedding in training. It is another instance of sampling the condition from a posterior instead of feeding a
  point estimate.

## 2. Follow-ups, ranked by expected value over cost

Each item is one change. Proposals 2-4 are 5-epoch fine-tunes from pretrain-5m-rewire against sampledbits-e5, the
new reference once it finishes. Proposal 1 can be tested first without training.

### 1. Per-sample bit sets at validation and inference (query diversity): highest value, lowest cost

- **Evidence.** MARLIN's conditioning diversity is its largest ablation (+4.1 top-1, +8.6 top-10). Since
  sampledbits-e5, the decoder is trained on exactly this distribution of sets, so sampling at inference is in
  distribution; it was not for the deterministic incumbent. CADS shows the same effect in image diffusion. Main
  MRR ranks by `rank_scores`, which uses the spectrum summary and each candidate's own fingerprint. It is blind to
  bit tokens and counts, so diversity converts directly into found. Only `mrr25_count` loses the vote signal.
- **Change.**
  - `bits.py`: drop the `if self.training:` guard so `tokens` always samples. The deterministic top-64 then
    survives nowhere, which keeps one behaviour.
  - `generation.py`: add a helper that both `sample_graphs` and `refine_drafts` call in place of
    `tokens.select(owned)`:
    ```python
    def sample_conditions(model, tokens, owned):
        spectrum = tokens.spectrum.select(owned)
        bits, padding = model.encoder.predictor.tokens(tokens.logits[owned], spectrum.values.dtype)
        return SpectrumTokens(
            torch.cat([spectrum.values, bits], dim=1),
            torch.cat([spectrum.padding, padding], dim=1),
        )
    ```
  - Each of the 16 (Kaggle 64) sample rows gets its own set, drawn once and held fixed through all diffusion
    steps, because it is built before `denoise_bonds`. The encoder's own eval-time bit tokens become unused by
    generation.
  - Add one validation log of distinct valid candidates per spectrum, which tests mechanism 3 on both
    checkpoints.
- **Cheapest test.** Validate the final sampledbits-e5 checkpoint twice, deterministic and per-sample, with three
  generation seeds each. Seeds are paired, because validation found varies more between sampling seeds than between
  molecules. If it wins, the 5-epoch run with the change doubles as a second training seed for sampledbits.
- **Risk.** Each sample's set is noisier than the mode, so per-sample fidelity and validity may drop. With only 16
  samples and found near 13%, the trade-off is less certain than at MARLIN's 384. If it comes out level, a
  half-strength draw (proposal 3's τ = .5 at inference only) is the fallback.

### 2. Bernoulli-sized sets instead of a fixed 64 (replaces the fixed k; only together with proposal 1)

- **Evidence.**
  - Every strong fingerprint generator feeds a count-calibrated on-bit set: FRIGID calibrates its threshold to
    match counts, and MS-BART and MARLIN threshold.
  - Pretraining shows the decoder about 35 tokens, while fixed top-64 shows about 35 false bits
    ([Bit conditioning](bit-conditioning.md)).
  - A true Bernoulli sample has about Σp on-bits, near the true count when the encoder is calibrated. Novel
    molecules average 41 true bits.
  - The current top-64 forces about 23 extra low-probability bits into every set.
- **Change** in `bits.py` `tokens`: after the noise, `chosen = scores.topk(TOP_BITS, dim=1)`,
  `padding = chosen.values <= 0`, `padding[:, 0] = False`, values multiplied by `~padding`. TOP_BITS becomes a
  cap of 64. Shapes stay fixed, so the compiled denoiser does not recompile.
- **Risk.** Without sampling, `logit > 0` means p > .5, which is far too few bits, so this is coherent only if
  proposal 1 is adopted. Fewer tokens lower recall. The prior report's untested fixed k = 40 is the deterministic
  variant of the same idea.

### 3. Noise temperature (one constant, training only)

- **Change.** `scores = logits.detach() + NOISE * (u.log() - (-u).log1p())`. Try NOISE = 2 first, then .5:
  τ = 0 (the incumbent) and τ = 1 bracket .5, so τ = 2 tells more. If proposal 1 wins, the same constant also sets
  inference.
- **Evidence.** Cascaded diffusion found the best augmentation level by sweeping it. τ = 1 is the calibrated
  posterior, so the literature predicts the optimum near 1. Expected value is moderate to low.
- **Risk.** At τ = 2, bits from ranks 100-300 enter often, so the decoder may learn to discount strength
  wholesale and lose the p signal that beat binary bits (binarybits-e5, logbias2-e5). At τ = .5, the
  augmentation weakens back toward the incumbent.

### 4. Sampled sets in decoder pretraining (needs re-pretraining; highest cost)

- **Change** in `pretraining.py` `bit_tokens`:
  - Replace the 25% drop and 25% uniform swaps with synthetic logits
    `a·fingerprint + b + bit_frequency_logit + σ·N(0, 1)`.
  - Then apply the same logistic top-64 (or proposal 2's sizing) with `strength = sigmoid(synthetic)`.
  - Fit a, b and σ to one logged histogram of the encoder's validation logits for true and false bits.
- **Evidence.** MARLIN's pretraining noise gives +2 top-1 and +4 top-10, and MSNovelist simulates predicted
  fingerprints. This also trains `strength` on p < 1 in pretraining, which fixes the untrained-slope issue in
  [Bit conditioning](bit-conditioning.md) at its source.
- **Risk and cost.** A full 5M pretraining, then the decoder benchmark with `--predicted`, then a fine-tune.
  Synthetic false bits drawn from bit frequency are still less coherent than the encoder's real false bits. Do
  this only after proposals 1-3 settle the token format.

### Not recommended

- **A larger fixed k (96 or 128) with sampling.** It adds only low-p tokens. Proposal 2 is the clean way to let
  the count vary.
- **CADS-style annealing** (sampled sets at high t, the mode at low t). It switches tokens inside `denoise_bonds`
  and adds a schedule knob. Consider it only if proposal 1 lowers validity while raising found.
- **Gumbel on log p** (Plackett-Luce) in place of logistic on the logit. It gives the same spirit with no
  expected gain.
- **Re-adding a teacher or fade** on top of sampling. Fades ended level, and teacher bits slow the encoder.

## 3. Cost of per-sample sets at inference

Nothing in the code makes it expensive:

- **No shared tokens to undo.** `tokens.select(owned)` already uses advanced indexing, so every sample row gets its
  own `[N, T, D]` copy.
- **No cache to invalidate.** The denoiser recomputes cross-attention keys and values from `tokens.values` in
  every layer and step (`graph.py` lines 251-259), and `condition(tokens.summary())` is per row. Per-sample bits
  change contents, not shapes or compute.
- **Small extra cost per sample batch.** One `[512, 4096]` uniform draw, one top-64 and one `[512, 64, D]`
  embedding lookup, negligible against the diffusion steps.
- **No recompiles.** The width stays 64, padded under proposal 2, so the dynamic-shape compile sees the same
  shapes.
- **Draw once per row.** The noise must be drawn once per row before `denoise_bonds`, never per step, or each
  trajectory would chase a moving condition.
- **Seeding.** It uses the torch RNG, as diffusion already does. Seed it alongside the NumPy generator for
  reproducible validation.
- **FRIGID path.** `sample_frigid` thresholds `tokens.logits` itself and is off (`frigid_samples: 0`). Its
  `refine_drafts` step should use the same helper.

## Sources

- MARLIN: https://arxiv.org/abs/2607.04774 (HTML v2: symmetric noise, conditioning diversity .3, ablations)
- Kool, van Hoof, Welling, Stochastic Beams and Where to Find Them (Gumbel top-k): https://arxiv.org/abs/1903.06059
- CADS, condition-annealed sampling: https://arxiv.org/abs/2310.17347
- Cascaded diffusion models, conditioning augmentation: https://arxiv.org/abs/2106.15282
- StackGAN conditioning augmentation: https://arxiv.org/abs/1612.03242
- MSNovelist: https://doi.org/10.1038/s41592-022-01486-3
- FRIGID: https://arxiv.org/abs/2604.16648 ; MS-BART: https://arxiv.org/abs/2510.20615
- Earlier repository report: [Bit conditioning](bit-conditioning.md)
