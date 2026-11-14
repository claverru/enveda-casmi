# Where clean-fade2k3-peaks-rare-e5's rare recall comes from

**Status, 2026-11-08.** Proposal B ran as `clean-fade2k3-rare-cal-e5`: the best overall p̂ of the night (.0373,
relatives .0553), but novel p̂ .0135 against .0190, so not adopted, as section 5 expected ([rankless
night](../../ongoing/autoresearch/rankless-night.md)). Proposals A and C were not run.

Analysis of 2026-11-07, without GPU or model loading. Sources:
- Per-molecule validation rows, `outputs/training/<run>/fold-0/validation/epoch-{0..4}.parquet` of
  clean-fade2k3-dedup-peaks-e5 (incumbent) and clean-fade2k3-peaks-rare-e5 (rare); 503 fold-0 molecules, same
  molecules in the same order. Final epoch unless stated.
- Bit frequencies m from `data/prepared/structures-v1-8b38dd6ea23b/fingerprints.npy`, every fifth structure (as
  `EmbeddingMemory.marginal`); they reproduce the rows' `rare_bits` exactly. True bits per molecule split into
  bands from the same file.
- Code in each run's `code` folder; the only diff is `pos_weight = clamp(sqrt((1 − m)/m), 1, 10)` in the
  fingerprint BCE (`training/lightning.py`).

Scratch scripts `rare1.py` to `rare6.py` in the session scratchpad.

Definitions: novel = nearest training Tanimoto < .7 (217), relatives ≥ .7 (286). Rare = m < 5%. Sizes S < 20
atoms, M 20-29, L ≥ 30. Hits are counted inside the 64 tokens: hits = 64 · precision, rare hits = rare recall ·
rare bits, common hits = hits − rare hits.

Per-bit token lists are not saved, so band-level hit counts come from a least-squares fit of each molecule's
hits on its band counts. The ranking-against-features question needs the inference test in proposal A.

## Short answer

1. **The rare recall is a ranking shift that swaps common true bits for rare ones.** On novel molecules it adds
   +1.33 rare hits per molecule and removes −1.93 common hits, so net hits go −0.60. 83% of the rare gain is in
   the 1-5% band, where the incumbent's recall is .52 (bits near the cut-off). The < 1% band barely moves
   (recall .10 → .12), even though it has the largest weight; the incumbent misses those bits by a wide margin.
2. **Novel p̂ falls because of strength inflation, not the token swap.** The 30 novel molecules with any p̂ have
   almost the same tokens in both runs (+0.4 to +1.2 rare, −0.5 common). They lose p̂ 20 times and gain it 5
   times (sign test p ≈ .004). Their false-token strength rises from about .14 to .45. Across those molecules
   Δp̂ correlates with Δ false strength at −.37, and with Δ rare hits at only +.15. Most of the rare-recall gain
   lands on novel M and L molecules, which have p̂ ≈ 0 in both runs.
3. **The weighted BCE's optimum is the incumbent's logit plus log w per bit.** That is exactly 4,096 bias offsets
   of the bit head, so the shift needs no new features. log w is 2.30 for bits under 1%, 1.99 for 1-5%, 1.19 for
   5-20%, .37 for 20-50% and 0 for 50% and above. Above 1% this is about half the lift offset of
   clean-fade2k3-dedup-lift-e5 (−½ logit m), which lost novel p̂ (.0158 against .0176).
   - The net loss of hits also points to a ranking change. With calibrated probabilities, the top 64 by p
     maximise expected hits, so any offset loses hits; better features would have added them.
   - It is not yet proven: the inference test in proposal A decides it.
4. **The queued clean-fade2k3-rare-cal-e5 applies the right correction.** It sets q = p / (p + w(1 − p)), so
   logit q = logit p − log w, the exact inverse of the shift. It should bring false strength back to about .24 and
   novel p̂ back to about .019. A clear gain over the incumbent is unlikely: on the molecules that carry p̂, the
   selection changes by about one token.

## 1. What it gains

### Overall (final epoch)

| Metric | Incumbent dedup-peaks, novel | Rare, novel | Incumbent, relatives | Rare, relatives |
|---|---|---|---|---|
| p̂ ↑ | **.0190** | .0124 | .0479 | **.0481** |
| Found ↑ | **12.4%** | 7.8% | 16.8% | **17.1%** |
| Formula top-1 ↑ | .885 | **.903** | .923 | **.930** |
| Bit precision ↑ | **.356** | .346 | **.580** | .576 |
| Bit recall ↑ | **.567** | .552 | **.783** | .778 |
| Rare recall ↑ | .302 | **.359** | .664 | **.698** |
| Common recall ↑ | **.876** | .770 | **.940** | .877 |
| Rare hits per molecule ↑ | 6.76 | **8.09** | 18.48 | **19.47** |
| Common hits per molecule ↑ | **16.00** | 14.06 | **18.63** | 17.36 |
| False tokens per molecule ↓ | **41.24** | 41.85 | **26.89** | 27.16 |
| Strength true ↑ | .561 | **.742** | .700 | **.857** |
| Strength false ↓ | **.239** | .529 | **.277** | .584 |
| Σp / on-bits (1 = calibrated) | **.98** | 3.72 | **1.03** | 2.91 |

Novel molecules carry 22.7 rare and 18.3 common true bits on average.

### By frequency band (novel; fitted hits per true bit in the band)

| Band (bits in band; mean true per novel molecule) | log w | Incumbent recall ↑ | Rare recall ↑ | Change |
|---|---|---|---|---|
| < 1% (3,378; 12.4) | 2.30 | .104 | **.121** | +.018 per bit, +0.22 hits |
| 1-5% (586; 10.4) | 1.99 | .522 | **.628** | +.105 per bit, +1.09 hits |
| 5-20% (107; 7.5) | 1.19 | **.612** | .493 | −.119 per bit, −0.90 hits |
| ≥ 20% (25; 10.7) | .37 / 0 | **1.05** | .954 | −.099 per bit, −1.06 hits |

- **The rare gain is a 1-5% band effect.** Those bits sit around the incumbent's cut-off, and a 1-2 nat lift over
  common bits pushes them in.
- **The < 1% bits are not near the cut-off.** They all have the same weight (the cap), so the weight does not
  reorder them against each other, and a 2.3-nat lift still leaves almost all of them out.
- On relatives the fitted gain is +.03 per bit (< 1%) and +.04 per bit (1-5%). The common losses fall mostly on
  the ≥ 20% band (−.10 per bit).
- Molecules gaining rare hits: 55% of novel molecules gain, 29% are unchanged and 15% lose. Molecules losing
  common hits: 74%.
- By size (novel):

| Size | Rare-hit gain ↑ | Common-hit change | Rare recall: incumbent → rare ↑ |
|---|---|---|---|
| S (81) | +0.69 | −1.48 | .316 → .360 |
| M (103) | +1.90 | −1.94 | .308 → .386 |
| L (33) | +1.09 | −3.00 | .246 → .273 |

**The gain goes where p̂ is zero.** Novel M gains the most rare bits; its p̂ is .0061 for the incumbent against
.0018 for the rare run. Novel S, which holds 89% of novel p̂, gains the least.

## 2. What it gives up

- **Common true bits leave the 64.** It loses 1.93 per novel molecule (common recall .876 → .770) and 1.26 per
  relative (.940 → .877). Among the novel molecules the incumbent finds, common recall drops .957 → .917 while rare
  recall rises .609 → .671.
- **False tokens barely grow:** +0.60 per novel molecule, +0.27 per relative. Most of the common bits that leave
  are replaced by rare true bits.
- **All strengths inflate.** False-token strength more than doubles in every slice, and it already does so at
  epoch 0 (.508, Σp/on-bits 4.74), so the cause is the loss, not slow drift.

| Nearest band, size | n | Strength false: incumbent → rare ↓ | Strength true: incumbent → rare | p̂: incumbent → rare ↑ |
|---|---|---|---|---|
| < .5 S | 17 | .180 → .425 | .489 → .625 | 0 → .0037 |
| .5-.6 S | 32 | .167 → .426 | .490 → .648 | .0332 → .0234 |
| .6-.7 S | 32 | .177 → .429 | .556 → .744 | .0762 → .0527 |
| .5-.6 M | 36 | .254 → .558 | .551 → .743 | .0017 → 0 |
| .6-.7 M | 48 | .247 → .551 | .600 → .792 | .0117 → .0039 |
| Relatives S | 65 | .161 → .430 | .630 → .788 | .1625 → .1510 |
| Relatives M | 98 | .254 → .547 | .663 → .832 | .0204 → .0293 |

False strength cannot be split by band without the token lists. Most of the 41 false tokens on novel molecules are
rare bits, which get the largest log w. Proposal A measures the split.

## 3. Per molecule: who gains and who loses p̂ (novel)

| Group | n | p̂: incumbent → rare | Median atoms | Δ rare hits | Δ common hits | Δ hits | Δ strength false | Δ formula top-1 | Share of the novel p̂ change |
|---|---|---|---|---|---|---|---|---|---|
| Rare run higher | 5 | .050 → .125 | 10 | +0.40 | −0.60 | −0.20 | +.198 | +.20 | +.0017 |
| Rare run lower | 20 | .150 → .059 | 13 | +0.75 | −0.50 | +0.25 | +.250 | +.05 | −.0084 |
| Level, p̂ > 0 | 5 | .175 → .175 | 11 | +1.20 | −0.60 | +0.60 | +.195 | 0 | 0 |
| p̂ 0 in both | 187 | 0 → 0 | 24 | +1.42 | −2.16 | −0.74 | +.300 | +.01 | 0 |

- **The losers lost p̂ without losing hits.** They gained 0.25 hits and 0.75 rare hits, but their false strength
  rose by .25.
- **Correlations with Δp̂ over the 30 molecules with p̂ > 0 in either run:**

  | Change | Correlation with Δp̂ |
  |---|---|
  | Δ false strength | −.37 |
  | Δ formula top-1 | +.16 |
  | Δ rare hits | +.15 |
  | Δ common hits | −.11 |
  | Δ hits | +.08 |
  | Δ true strength | +.02 |

- **Relatives show no such pattern.** They gain p̂ 28 times and lose it 24 times, and relatives' p̂ is level
  (.0479 → .0481).
- **Inflated strengths hurt novel small molecules the most.** These molecules have 28 on-bits, so about 47 of
  their 64 tokens are false. The knngrad probe ([Novel truth rate](novel-truth-rate.md)) found that false tokens at
  strength 0 multiply novel found by 2.7, against 1.4 for relatives. Moving the false strength the other way, from
  .17 to .43, is the expected failure, and it is the one seen here.
- **The loss was there at every epoch, as was the recall gain.**

  | Epoch | p̂ novel ↑ (incumbent / rare) | Rare recall ↑ | Strength false ↓ |
  |---|---|---|---|
  | 1 | .0095 / .0101 | .253 / .297 | .245 / .533 |
  | 2 | .0101 / .0101 | .292 / .342 | .243 / .527 |
  | 3 | .0124 / .0089 | .302 / .353 | .241 / .533 |
  | 4 | .0190 / .0124 | .302 / .359 | .239 / .529 |

## 4. Ranking shift or better features

**The mechanism.** With positive weight w, BCE is minimised at σ(s) = wP / (wP + 1 − P), that is
s = logit P + log w_b. The bit head is `Linear(dim, 4096)` with a bias. The logsumexp − log n pooling and the
average over spectra keep a per-bit additive constant, and the prior's logit is added afterwards. So the head can
reach the weighted optimum with 4,096 bias changes and no change of features. The weighting also gives rare
positives up to 10 times the gradient, which can change what the peak readout learns. The data separate the two
only partly.

**For a ranking shift:**
- Net hits fall (−0.60 novel, −0.27 relatives). The rare hits gained are paid for by common hits.
- The gain sits in the band nearest the cut-off (1-5%). The < 1% band, which has the largest weight but is far
  from the cut-off, barely moves.
- Strength inflation of the expected size appears at epoch 0. A bias shift is learned fast, while a feature
  change would take longer.

**Against a pure ranking shift:**
- Formula top-1 rises (novel .885 → .903, relatives .923 → .930). The formula does not read the bit logits
  directly, so this is a feature-level side effect of the weighting.
- It does not show up as better bits.

**Decisive test:** proposal A. Add log w to the incumbent's logits before the top 64. If that reproduces novel
rare recall of about .36 and the swap of +1.3 rare against −1.9 common hits, the recall is ranking. Subtract
log w from the rare run's logits. If its rare recall stays above .302 at precision ≥ .356, the features improved.

## 5. Is rare-cal (q = p / (p + w(1 − p))) the right correction?

- **The correction is exact.** logit q = logit p − log w undoes the shift at the optimum, so q is the probability
  plain BCE would give with rare-run features. Tokens are still chosen by the inflated p, which keeps the swap.
  The fading teacher blends true bits into both scores and strengths, as before.
- **Expected outcome:**
  - False strength back to about .24 (S about .17) and true strength about .56.
  - The 1-5% tokens it admits arrive with low q: they were just below the incumbent's cut-off.
  - Novel p̂ back to about .019. The selection on the p̂-carrying molecules is within about one token of the
    incumbent's, so a large gain above .019 is unlikely. The +1.9 rare hits on novel M would have to start
    converting.
- **Watch the metric.** Validation still logs the inflated p as strength. To check calibration, compute strength
  from q, with `token_metrics.py` on the variant code.
- **It does not separate features from ranking, because it changes both.** Proposal A does.

## 6. Proposals

Each proposal is one change, judged on novel p̂. The bar is the incumbent's .0190. The paired standard error is
about .0034, so a gain below about .007 shows direction only.

### A. Inference-only re-ranking on saved checkpoints (no training; do first)

- **What to run:**
  - A variant `bits.py` `tokens()` that selects by logit + α · log w and keeps the strength σ(logit).
  - Validation bit metrics read from the same selection.
  - α ∈ {0, .5, 1} on clean-fade2k3-dedup-peaks-e5 `last.ckpt`.
  - The reverse on clean-fade2k3-peaks-rare-e5: select by logit − log w, strength σ(logit − log w).
  - Run `scripts/adhoc/token_metrics.py`, then `validate_checkpoint.py`, on a Kaggle CPU notebook. α = 0 is the
    same-draw baseline.
- **Mechanism:** isolates the ranking. At α = 1 the incumbent gets the rare run's selection rule with calibrated
  strengths and its own features.
- **Evidence:** section 4 (net hits fall, gain at the cut-off band). Section 3 shows the strength, not the
  selection, cost p̂.
- **Success criteria:**
  1. α = 1 reproduces novel rare recall ≥ .35 with about +1.3 rare / −1.9 common hits. That means it is ranking.
  2. Novel p̂ at α = 1 or .5 is ≥ the α = 0 rescore. That means adopt it as a one-line `tokens()` change: no loss
     change, no parameters, and rare-cal's retraining becomes unnecessary.
  3. If the rare checkpoint at −log w keeps rare recall > .302 at precision ≥ .356, the weighting improved the
     features. Then rare-cal (B) is the right carrier.

### B. Calibrated strengths: clean-fade2k3-rare-cal-e5 (queued)

- **Mechanism:** the exact inverse of the shift, applied to strength only (section 5).
- **Evidence:**
  - The losers' p̂ drop has no matching hit loss.
  - False strength correlates with Δp̂ at −.37.
  - The probe shows false strength is a ×2.7 lever on novel molecules.
- **Success criteria:**
  - Novel p̂ ≥ .0190, novel rare recall ≥ .34, and q-based false strength ≤ .26.
  - Novel p̂ in the .016-.019 range with recall .36 means the extra rare bits do not convert at today's decoder.
    Stop the rare-recall line and return to false-token suppression.

### C. Logit-adjusted BCE in place of the positive weight (only if A says ranking and the decoder needs to adapt)

- **What it is:** the fingerprint loss becomes BCE(s − log w, y) with unweighted gradients. Tokens are chosen by
  s, and strength is σ(s − log w).
- **Mechanism:** the same ranking shift and calibrated strengths as B at the optimum. Without the ×10 gradient on
  rare positives, the encoder's features train as in the incumbent, and the decoder fine-tunes on the shifted
  selection.
- **Why it replaces B:** it replaces the positive weight rather than adding to it, and it is the clean form of
  "weight the ranking, not the strength".
- **Success criteria:** novel p̂ above both B and A at α = 1. If it falls below B, the weighted gradient's feature
  effect (the formula top-1 gain) was what helped.

### Not recommended first

- **A milder or lower cap (for example 4):** the < 1% band gains nothing at w = 10 (+.018 per bit). Under B the
  cap only changes which < 1% false tokens enter. It is a second-order change.
- **A separate rare-token budget:** rare true bits are not blocked by the budget. The 1-5% ones enter with a
  1-2 nat lift, and the < 1% ones are far below any cut-off. A reserved budget would fill mostly with < 1% false
  tokens, since 3,378 bits compete for it.
