# Pretraining bit inputs that transfer to fine-tuning

**Status, 2026-11-08.** Design 1 was built as `pretrain-5m-simencoder`. It passed the benchmark gate (true found 60.0%
against 51.1%), but its fine-tunes ended level with the faded clean-bit decoder, and the champion adopted clean bits
in pretraining ([Bit pretraining](../../ongoing/autoresearch/bit-pretraining.md)). Designs 2-5 were not run.

Research of 2026-11-06 from the pretraining and encoder code, `scripts/adhoc/benchmark_decoder.py`, the runs from
pretrain-5m-rewire to the [fine-tuning night](../../ongoing/autoresearch/finetuning-night.md), and the
[bit conditioning](bit-conditioning.md) and [sampled bit sets](sampled-bits.md) notes.

## The mismatch

| | Pretraining now | Fine-tuning and inference |
|---|---|---|
| Active bit tokens | about 35 (others padded) | 64, never padded |
| True / false | about 19 / 16 (precision about .54) | about 29 / 35 (precision .45, recall about .85) |
| False bits | uniform over 4,096: implausible | the kNN prior's and head's errors: bits of similar molecules |
| Strength | always 1, so the slope of `strength` never trains | p from about .2 to 1, and the decoder uses it (binary bits were worst) |

The encoder's logits are `logit(kNN prior) + head` (`encoder.py`, `memory.prior`: 32 neighbours, softmax of
40 × similarity, clamped to [.01, .99]). Its false bits are other molecules' bits, weighted by similarity.

## 1. Literature and principle

| Work | Pretraining condition | Result |
|---|---|---|
| CoRe-Gen (2605.12980) | Decoder pretrained with frequency-aware corruption: bits split into 4 frequency buckets; drop and add weights from each bucket's training precision and recall; a sparsity-preserving swap of k ~ clip(Poisson(12), ·, 24) bits on a fraction p_corr of molecules. Schedule: 5 clean epochs, then a 5-epoch ramp, p_corr .3 → .6 | NPLIB1 top-1/top-10 21.49/35.42% against 14.77/23.93% without corruption-aware pretraining (+6.7/+11.5 points). The schedule is not ablated. Soft probabilities are fed at inference |
| MARLIN (2607.04774) | Symmetric noise: with p = .5, drop U(.1, .3) of the on-bits and add as many random ones | Top-1/top-10 13.20/16.19 → 15.19/20.42% |
| MSNovelist (Nat Methods 2022) | Simulated fingerprints: each training structure's fingerprint is sampled from cross-validated CSI:FingerID predictions (structure-disjoint, other folds). Correlated sampling, Dührkop's second method, gave identical results | Discrete input beat probabilistic. The paper reports no clean-only control |
| MS-BART (2510.20615) | Clean fingerprints: SELFIES denoising plus fingerprint → molecule translation; then fine-tuned on MIST predictions | Pretraining raises top-1 from 1.71 to 7.45% (translation only 6.23%, SELFIES denoising only 0.37%). Gold fingerprints give 73.5% |
| FRIGID, DiffMS | Clean fingerprints; FRIGID adds condition dropout of .25. At inference, FRIGID binarises at a count-matched threshold | DiffMS decoder pretraining raises top-1 from 2.22 to 8.34% |
| Cascaded diffusion (2106.15282) | Gaussian noise on the low-resolution condition, over a range of levels | FID 5.84 → 2.79 at 16→64. The gain is largest when the noise matches the upstream error |
| Tacotron 2 (1712.05884) | Vocoder trained on predicted against ground-truth mels | MOS 4.526 against 4.362 when synthesising from predicted mels |

Principle: train on the distribution of conditions the decoder will see, p(predicted | molecule). The gain grows
with how closely the simulation matches the real errors: random < frequency-aware (CoRe-Gen) < sampled from real
predictions (MSNovelist). Two further points apply here:

- Cover a range of noise levels, including clean, and let the input tell the decoder how reliable it is. In
  cascaded diffusion this is the augmentation level; here, a calibrated per-bit probability does that job.
- The end point matters more than the schedule. That is the scheduled-sampling result, and our fades also ended
  level.

## 2. Designs, ranked by expected transfer over cost

### 1. Simulated encoder: a calibrated posterior over a neighbour prior (recommended)

The simulation copies the encoder's own construction, `logit(kNN prior) + evidence`, and makes the strength an exact
posterior.

- **Prior.** Find the 32 nearest molecules by Tanimoto in a fixed fingerprint bank and take the prior as
  `softmax(40 × Tanimoto)`. Exclude identical fingerprints, as the encoder excludes its own structure. This reuses
  `NEIGHBOURS`, `SHARPNESS` and `PRIOR_RANGE`.
- **Evidence.** For each molecule, draw an evidence level a log-uniformly from [.5, 32]. The per-bit evidence is
  `e = a(2t − 1) + √(2a)·N(0, 1)`.
- **Probability.** `p = sigmoid(logit(prior) + e)`. With a variance of 2a, the posterior log-odds is exactly
  `prior + e`, so p is calibrated whenever the prior is. This is the binary case of the Bayesian Flow Networks
  sender distribution (Graves et al. 2023).
- **Tokens.** Top 64 by p, strength = p, no padding.
- **Range of a.** a → 0 is the kNN prior alone, like the encoder at its start. a = 32 is effectively the clean
  fingerprint, which keeps the true-fingerprint fidelity that carried into fine-tuning. Without a prior, a ≈ 6 gives
  precision .45 and recall .85; with the neighbour prior less is needed. The median a of 4 should land near the
  encoder's operating point.

What it does:

- Matches the encoder on count (64), precision across a range, the plausibility and correlation of false bits
  (neighbours' bits), and the meaning of strength (a calibrated probability, which a BCE-trained encoder also
  approximates).
- Trains the `strength` slope over (0, 1).
- Removes `DROP` and `FALSE_BITS` from pretraining and the padding branch.
- Makes the fine-tuning champion's blend start in distribution: at α = 1, the true bits arrive near strength 1.

Code (`training/pretraining.py`):

```python
BANK = 131072
EVIDENCE = (0.5, 32.0)

def bit_tokens(model, probabilities):
    predictor = model.encoder.predictor
    chosen = probabilities.topk(TOP_BITS, dim=1)
    values = predictor.embedding(chosen.indices) + predictor.strength(chosen.values.unsqueeze(-1).to(...))
    return SpectrumTokens(values, torch.zeros_like(chosen.indices, dtype=torch.bool))

def simulated_probabilities(fingerprints, bank, bank_counts):
    overlap = fingerprints.to(bank.dtype) @ bank.T
    similarity = overlap.float() / (fingerprints.sum(1, keepdim=True) + bank_counts - overlap.float())
    scores, found = similarity.masked_fill(similarity > 0.999, -1.0).topk(NEIGHBOURS, dim=1)
    weights = (scores * SHARPNESS).softmax(dim=1)
    prior = torch.einsum("bk,bkd->bd", weights, bank[found].float()).clamp(*PRIOR_RANGE)
    low, high = EVIDENCE
    evidence = low * (high / low) ** torch.rand(len(fingerprints), 1, device=fingerprints.device)
    signal = evidence * (2 * fingerprints - 1) + (2 * evidence).sqrt() * torch.randn_like(fingerprints)
    return (torch.logit(prior) + signal).sigmoid()
```

Wiring:

- `DecoderPretraining.__init__` loads `OnBits(pretraining_dir, bits)` for `BANK` sorted random rows (fixed seed),
  unpacks them to bfloat16 and registers `bank` and `bank_counts` as non-persistent buffers on the
  LightningModule, not on `MoleculeModel`, so checkpoints and `DECODER_PREFIXES` are unchanged.
- `pretraining_losses` calls `bit_tokens(model, simulated_probabilities(...))`.
- `BitPredictor.tokens` keeps its own top-64 and `strength(p)`. It is the same tokeniser and could call one shared
  function.
- Add two light logs at `LOG_STEPS`: synthetic top-64 precision and mean strength of the chosen bits.

Data, cost and risks:

- **Data.** A PubChem bank from the pretraining cache. It is fold-agnostic and leak-free (labelled keys are already
  removed). Loading 131k rows from the memory-mapped on-bits takes seconds.
- **Bank variant.** The labelled training-fold fingerprints (the encoder memory's real population, mostly natural
  products) are closer to inference. They tie pretraining to fold 0 and add fine-tuning data to pretraining, so use
  them only if PubChem neighbours prove too far (see the risks).
- **Compute.** The bank is 1 GB of GPU memory. Per step: one [B, 4096] × [4096, 131k] product (about .07 TFLOP), a
  top-32 and a [B, 32, 4096] gather. That is about 1-3% of a step. The bank is a fixed-shape buffer, so it does not
  recompile, and there is no in-place mutation under CUDA graphs. Total: re-pretrain (about 1 h 15 min), benchmark,
  fine-tune (about 45 min).
- **Risk: weaker true-fingerprint fidelity.** Capacity is spread over noise levels. MARLIN and CoRe-Gen gained on
  predicted fingerprints anyway. The a = 32 end keeps a clean regime. If true found drops more than about 5 points,
  raise the upper end of a, or add a CoRe-Gen-style ramp (design 5).
- **Risk: false bits not like the encoder's.** PubChem neighbours may be farther than the encoder's
  spectral neighbours. The encoder's errors also include head errors that are not neighbour bits. The logged
  synthetic precision shows the first; tune `EVIDENCE` so the median is about .45-.5 and the 10th percentile about
  .3.
- **Risk: decoder ignores strength.** The decoder might learn to trust strength more than the encoder deserves.
  Calibration by construction limits this, provided the encoder is roughly calibrated.

### 2. The same, with the bit-frequency marginal as the prior (cheap ablation and fallback)

- **Change.** `prior = bank.float().mean(0)` (no search), or `memory.marginal()`. Everything else is as in design 1.
  This is CoRe-Gen's frequency-aware corruption in calibrated form.
- **Cost.** Removes the kNN search from design 1.
- **What it tells.** Whether neighbour-plausible false bits matter beyond count, precision and strength matching.
- **Risk.** The false bits are generic frequent bits, which the decoder learns to discount cheaply. The encoder's
  structured errors stay out of distribution.

### 3. MSNovelist-style empirical simulation (only if design 1's strength histograms do not match)

- **Change.** Sample each bit's logit from the encoder's empirical out-of-fold logit distribution for that bit and
  truth value. Use per-bit histograms for frequent bits and CoRe-Gen frequency buckets for rare ones.
- **Data.** One encoder pass over fold-0 spectra from the champion, stored as a [4096, 2, bins] table (a Kaggle CPU
  notebook).
- **Risks.** Independent per-bit errors (MSNovelist found correlation did not matter). It ties pretraining to one
  encoder version and needs re-simulating as the encoder improves.

### 4. Count- and precision-matched random noise (constants only, lowest value)

- **Change.** 64 tokens, no padding: `DROP` about .12 so that about 29 true bits remain, and the rest uniformly
  random.
- **Strength.** Each true and false token's strength is drawn from Beta fits of the encoder's true and false top-64
  strengths.
- **Value.** It fixes count and strength but keeps implausible false bits. MARLIN's version of this gave +2 points.
  Design 1 dominates it at almost the same cost.

### 5. Pretraining-time fade (a modifier, not a design)

- **Change.** Clean first pass, then a ramp of the lower end of a's range, as in CoRe-Gen's 5 clean + 5 ramp epochs.
- **Evidence against using it first.** CoRe-Gen did not ablate the schedule. Our fine-tuning fades ended level
  (fade2k3 against noteacher within noise; fades ending in epoch 0 or 3 were level). Scheduled rewiring lost
  fidelity and fine-tuned level.
- **Use.** Only if design 1 loses true-fingerprint fidelity.

### Not recommended

- **Same-formula isomers as false bits.** It needs a formula-group index (cheap: `np.unique` over the formulas array,
  with inverse indices and offsets, in seconds). Random isomers share atoms, not substructure: their Tanimoto is
  low, unlike the encoder's spectral neighbours, and singleton formulas need a fallback.
- **Logistic-noise Bernoulli sets on top of design 1.** The Gaussian evidence is already the sampling noise. In
  fine-tuning, sampled sets were level once averaged.
- **Changing the strength input** (log-weight, binary, a pretrained-flat slope). In fine-tuning the additive
  `strength(p)` was best of three and the slope's initialisation did not matter. Design 1 trains it; keep it.

## 3. Evaluation protocol

Why the benchmark's predicted rows did not predict fine-tuning:

- It feeds predicted bits binarised at strength 1.
- It uses the encoder of an older checkpoint.
- It cannot measure adaptation.
- Its predicted found (about 5-6%) sits within the seed band (1.7 points).

Rewiring passed fine-tuning through adaptation, not zero-shot. A change to the condition distribution should show
zero-shot, though, because that is exactly what it targets.

**Recommended two-stage protocol:**

1. **Gate (no training, about 15 minutes).** Fix `benchmark_decoder.py --predicted` to:
   - use the probabilities, `predicted = logits.sigmoid()`, through the shared tokeniser (top 64, strength p), so
     the decoder gets fine-tuning's exact input;
   - pass the champion `fade2k3-e5` checkpoint as the encoder;
   - build the true row natively per decoder: the current clean tokens for old decoders,
     `simulated_probabilities` at a = 32 for the new one;
   - run 2 paired generation seeds on fold 0.

   Primary: predicted mean best Tanimoto (seed band about .014) and predicted valid. Then true found, which must not
   fall more than about 5 points. Pass: predicted Tanimoto above pretrain-5m-rewire by more than the band.
2. **Decision (about 45 minutes per run).** Run the 5-epoch fine-tune with the champion recipe (fade2k3) from the new
   decoder. Compare the epochs 3-4 average MRR and found with fade2k3-e5 (.0897, 12.0%). Then run the same with no
   teacher. If the matched pretraining makes the fade unnecessary (noteacher ≥ fade), remove the fade code. A gap
   under .015 MRR needs a second seed before acting.

## Sources

- CoRe-Gen: https://arxiv.org/abs/2605.12980 (Sec. 3.2, Table 5, Appendix A.3)
- MARLIN: https://arxiv.org/abs/2607.04774
- MSNovelist: https://www.biorxiv.org/content/10.1101/2021.07.06.450875v1.full ; https://doi.org/10.1038/s41592-022-01486-3
- MS-BART: https://arxiv.org/abs/2510.20615 (Table 2)
- FRIGID: https://arxiv.org/abs/2604.16648 ; DiffMS: https://arxiv.org/abs/2502.09571
- MS-GPT (decoder on oracle fingerprints, calibrated query bands at inference): https://arxiv.org/abs/2607.23607
- One small step with fingerprints: https://arxiv.org/abs/2508.04180
- Cascaded diffusion conditioning augmentation: https://arxiv.org/abs/2106.15282 ; Tacotron 2: https://arxiv.org/abs/1712.05884
- Scheduled sampling: https://arxiv.org/abs/1506.03099
- Bayesian Flow Networks (calibrated Gaussian sender for discrete data): https://arxiv.org/abs/2308.07037
- Earlier reports: [Bit conditioning](bit-conditioning.md), [Sampled bit sets](sampled-bits.md)
