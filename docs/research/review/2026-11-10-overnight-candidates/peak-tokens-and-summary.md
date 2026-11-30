> Part of [Overnight candidates, 2026-11-10](INDEX.md).

## 3. `ft-nopeak-h`: the decoder reads bit tokens only

**Hypothesis.** The pretrained decoder (`decoder-pass-1.pt`) conditioned on bit tokens only (`bit_tokens` in
`training/pretraining.py`). The up-to-128 spectrum tokens are a path it learned only during fine-tuning.

FRIGID works from fingerprints alone, and whether our decoder uses the peaks is unmeasured (backlog, peak-token
ablation). If p̂ is level, this is a removal that also cuts the cross-attention keys from about 192 to 64. If p̂
falls, the peaks carry structure beyond the bits, and the "isomer spectrum margin" idea gains a measured basis.

**Code spec** (`modeling/encoder.py`, `SpectrumEncoder.forward`). Build `ConditionedTokens(bits, bit_padding,
spectrum, logits, votes, retrieval, detection, chosen)`: bits and their padding only, without concatenating
`spectrum.values` or `spectrum.padding`.
- The formula head (`tokens.spectrum.summary()`), the detector's cross-attention and the kNN query are unchanged.
- `summary()` then pools the bit tokens only, as in pretraining.
- `ConditionedTokens.select` already selects `spectrum` separately.
- No keys change, so `W` loads as is.

**Cost.** Slightly faster: the cross-attention runs on 64 keys instead of about 192, in 5 layers and at every
sampling step.

**Expected** [est.]: p̂ −.005 to +.002.

**Read.** The removal rule. Report `formula_top1`, which should be unchanged, and found by size: peaks plausibly help
large molecules most.

**Queue line.**
```
ft-nopeak-h|E/nopeak|--paths.decoder-weights W|
```

## 4. `ft-nosum-h`: no mean-token summary in the denoiser's globals

**Hypothesis.** `globals_ += condition(tokens.summary())` adds the plain mean of all spectrum and bit tokens.
Cross-attention is query-dependent and can learn to ignore a false token. The mean cannot, and the globals modulate
every node and edge update.
- In pretraining the mean ran over true bits only, so it was a clean fingerprint embedding.
- In fine-tuning about half its bit share is false. The gate shrinks that share only partly (false .30).
- Without the summary, the globals still get token information through `global_nodes(summarise(nodes))` after each
  layer's cross-attention.

This removal tests whether the unconditional path costs p̂. If the gate's or `bias`'s gain sits mostly in the
summary, this run shows it.

**Code spec.**
- `modeling/graph.py`, `GraphDenoiser`: delete `self.condition` in `__init__` and the
  `globals_ = globals_ + self.condition(tokens.summary())` line in `forward`.
- Warm start: `nosum-warm-start.pt`, which is `W` without the keys `denoiser.condition.weight` and
  `denoiser.condition.bias`.
- `SpectrumTokens.summary` stays, since the formula head uses it.

**Cost.** Unchanged.

**Expected** [est.]: graph loss up at epoch 0, then recovering. The decoder relied on this path in pretraining.
p̂ −.004 to +.004.

**Read.**
- The removal rule.
- Watch the epoch-0 validation graph loss against the reference (about .139). If it is still more than .005 above at
  epoch 2, stop the run: the decoder cannot re-route.

**Queue line.**
```
ft-nosum-h|E/nosum|--paths.decoder-weights outputs/experiments/encoder-screen/nosum-warm-start.pt|
```
