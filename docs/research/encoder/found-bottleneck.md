# What caps found at 13%

**Status, 2026-11-08.** Probe 1 ran as `scripts/adhoc/probe_bit_tokens.py` on knngrad: found 13.4% with predicted
tokens, 22.5% with false tokens padded, 22.9% with false tokens at strength 0, 16.5% with all true bits plus the most
probable false ones and 48.5% with true bits only ([rankless night](../../ongoing/autoresearch/rankless-night.md),
bit-token probe row). False tokens and missing true bits both cap found. Idea 1 ran as `gate-count` (rejected), idea 2
as `knngrad-live` (rejected) and idea 3 as `gate-focal2` (level, not adopted).

Investigation of 2026-11-06, without GPU, model loading or sampling. Local evidence comes from:
- the final-epoch and per-epoch rows of 12 fine-tune `metrics.csv` files;
- the six 485-row benchmark parquets in `outputs/benchmark/rows/`, joined with each structure's on-bit count and atom
  count (memory-mapped `fingerprints.npy`, 485 rows) and with the Morgan radius of each true bit and its share among
  same-formula labelled structures (RDKit on 485 SMILES, one thread, nice 19);
- the variant code in `/tmp/finetune-variants/knngrad/enveda_casmi/`, which is identical to
  `outputs/training/clean-fade2k3-knngrad-e5/code`.

Scratch scripts are in the session scratchpad: `val.py`, `epochs.py`, `bench.py`, `bits_info.py`.

## Short answer

1. **Top-64 precision is the wrong currency, so found does not follow it.** The same precision gain gives +5.5
   points of found in one pair of runs and −0.2 in another. Precision is dominated by bits the decoder gets almost
   for free once it knows the formula: radius 0/1 environments and bits that most same-formula isomers share. Above
   about .42, the extra true tokens are of that kind.
2. **Found lives in small molecules, and the encoder fills their 64 tokens mostly with false bits.** 49 of
   knngrad's 66 hits are molecules under 20 atoms. These have about 29 on-bits, so even a perfect top 64 holds 35
   false tokens. At today's precision (.30 on small molecules) the set is about 19 true and 45 false.
3. **The leading hypothesis is that missing discriminative bits and coherent false bits multiply.** With true bits
   the decoder finds 97% of small and 70% of medium molecules; with predicted bits it finds 34% and 7%. The ratio
   falls steeply with the bits a molecule needs. The encoder recalls about a quarter of radius-2 bits on novel
   molecules (`unfold-e5` probe), and those are the bits that pin down connectivity. Which of the two factors
   dominates cannot be told locally. Probe 1 settles it.
4. **Formula, novelty and false-token exposure in pretraining are not the cap.**
   - Formula costs at most about 1.5-2.5 points and does not track found across runs.
   - The novelty gap is real, but every encoder in the band sits at about the same split.
   - The clean decoder, which never saw a false token in pretraining, ends level with the simulated-encoder decoder
     after fine-tuning (13.1% each).
5. **The decoder is still learning when the 5 epochs end.** Found rises 0.8-1.6 points in the last epoch at flat
   precision in four of the five band runs. Part of the common plateau is the shared decoder budget, which the
   encoder cannot move.

## 1. Gap decomposition (local evidence)

### Where the 60 → 13 gap sits

Two different measurements are combined here, so the rows match only in sizes:
- **Benchmark:** decoder alone, true formula, 16 samples, no peak tokens. The decoder is pretrain-5m-simencoder,
  the best decoder benchmarked. The clean decoder has no benchmark run; pretrain-5m-rewire, the other decoder
  benchmarked, gives 51.1%.
- **Fine-tune:** knngrad validation, 503 molecules.

| Size (benchmark n / validation n) | On-bits (mean) | Radius 0 / 1 / 2 bits | Bits shared by ≥ half the isomers | True-bit found ↑ (benchmark) | Predicted-bit found ↑ (benchmark, zero-shot) | knngrad found ↑ (fine-tuned) | Share of the gap |
|---|---|---|---|---|---|---|---|
| small < 20 atoms (141 / 146) | 28.9 | 7.5 / 11.6 / 9.8 | 8.6 | 97.2% | 19.1% | 33.6% | about 39% |
| medium 20-29 (194 / 201) | 44.4 | 9.6 / 17.8 / 17.0 | 13.3 | 69.6% | 4.1% | 7.0% | about 53% |
| large ≥ 30 (150 / 156) | 60.8 | 10.7 / 24.5 / 25.5 | 25.5 | 12.7% | 2.0% | 1.9% | about 7% |
| all | 44.9 | 9.3 / 18.1 / 17.5 | 15.7 | 60.0% | 7.8% | 13.1% | 47 points |

"Shared" counts true bits present in at least half of the molecule's same-formula labelled structures. 19% of the
molecules have no labelled isomer, and for them the share is 0.

What the per-molecule rows show:
- **Predicted found is a strict subset of true found.** For simencoder, 38 molecules are found with both
  fingerprints, 253 only with the true one, 0 only with the predicted one. For rewire: 18, 230 and 1.
- **The ratio of predicted to true found collapses with the number of bits a molecule needs:**

| On-bits | ≤ 20 | 21-30 | 31-40 | 41-50 | 51-60 | 61-64 | > 64 |
|---|---|---|---|---|---|---|---|
| Molecules | 20 | 68 | 114 | 118 | 85 | 29 | 51 |
| True found ↑ | 100% | 93% | 86% | 70% | 27% | 10% | 2% |
| Predicted found ↑ | 30% | 21% | 11% | 4% | 1% | 0% | 0% |

- **Only the large molecules fail even with perfect bits.** Above about 50 on-bits, true-bit found falls too. Their
  share of the gap (7%) belongs to the decoder.
- **A rough model fits the rest.** knngrad's found relative to true-bit found is .35 for small molecules and .10 for
  medium ones. That is .35 ≈ q^9.8 and .10 ≈ q^17.0, with q ≈ .87-.90 per radius-2 bit. Each connectivity bit the
  molecule needs then multiplies its chance of being found by about .9. This is a two-point fit and only an intuition,
  but it explains why small gains in the right bits would compound and why gains in the wrong bits do nothing.

### Candidate causes

| Cause | Local evidence | Size of effect | Verdict |
|---|---|---|---|
| Formula errors | knngrad formula top-1 91.5%, top-5 96.6%, listed 99.8%. Draws put about 14.2 of 16 samples on the top formula (`unfold-e5` measurement). Across the band runs formula top-1 spans 89.9-92.2% while found stays 13.1-13.3%, and the run with the highest top-1 (contrast2, 92.2%) has the lowest found (12.1%) | At most 8.5% wrong × about 14% found ≈ 1.2 points, plus about 11% sample dilution on low-rate molecules ≈ .5-1.5 points | Not the cap; P0 measures it |
| Molecule size | 74% of hits are small. Large molecules fail even with true bits (12.7%) | Large: about 3 points of the gap, a decoder limit. Small and medium: about 44 points, conditioned on bits | Size sets the ceiling; within it, bits decide |
| Novelty | found novel 9.2% (217 molecules), relatives 16.1% (286). Novel molecules are *smaller* (relatives test), so within size the gap is larger than it looks. knngrad raised relatives' precision by .023 and found 2 more of them, and lost 2 novel ones | Real, about 7 points between the groups | Not what separates the band runs |
| False tokens (about 34 of 64 overall, about 45 of 64 on small molecules) | Small molecules have 29 on-bits, so even a perfect top 64 holds 35 false tokens; at precision .30 the set is about 19 true and 45 false. Mostly neighbour bits from the kNN prior, so they describe a coherent other molecule. bits128-e5 (more low-p tokens) was level, so *low-p* false tokens cost little; the high-p neighbour bits are untested | Unknown; probe conditions P1, P5 | Leading candidate 1 |
| Missing informative true bits (about 15 per molecule, recall@64 about .66) | Recall by Morgan radius .925 / .567 / .233 on novel molecules (`unfold-e5`); 75% of missed true bits have prior under .05. Medium molecules: about 23 true tokens on novel molecules, of which only about 4 of 17 radius-2 bits | Unknown; probe conditions P4, P6, P7 | Leading candidate 2 |
| Strength calibration | binarybits-e5 −1.4 points against probability strengths; logbias2-e5 level. The decoder uses p, but none of the three encodings changed found by more than about 1.5 points | Small at today's calibration; the oracle bound is unknown (P5) | Secondary |
| Decoder never saw false tokens in clean pretraining | Zero-shot predicted found was 7.8% for the simulated-encoder decoder against 3.9% for rewire, yet after fine-tuning simencoder-noteacher, clean-fade2k3 and knngrad all reach 13.1% | Erased by fine-tuning | Not the cap |
| Decoder budget (5 epochs) | Last-epoch found gains at flat precision: knngrad +1.6, e5 +1.2, simencoder-noteacher +1.4, hardrivals +0.8 points | About 1-2 points still to come at any precision | Common to every encoder |

### Why precision and found decouple

Final epoch, validation. "True tokens" is precision × 64.

| Run | Bit precision ↑ | Small precision ↑ (true tokens) | Medium precision ↑ (true tokens) | Found ↑ | Found small ↑ | Found medium ↑ | Formula top-1 ↑ |
|---|---|---|---|---|---|---|---|
| noknn | .378 | .254 (16.3) | .356 (22.8) | 6.6% | 19.2% | 2.0% | 87.3% |
| norank | .398 | .262 (16.8) | .374 (23.9) | 7.6% | 20.5% | 3.5% | 87.5% |
| hardrivals | .421 | .273 (17.5) | .397 (25.4) | 13.3% | 32.9% | 8.0% | 92.2% |
| contrast2 | .431 | .286 (18.3) | .408 (26.1) | 12.1% | 32.9% | 5.0% | 92.2% |
| clean-fade2k3 (e5) | .450 | .291 (18.6) | .423 (27.1) | 13.1% | 34.9% | 6.0% | 90.5% |
| simencoder-noteacher | .449 | .295 (18.9) | .420 (26.9) | 13.1% | 35.6% | 6.0% | 89.9% |
| knngrad-nohead | .458 | .295 (18.9) | .439 (28.1) | 13.1% | 32.9% | 7.5% | 90.7% |
| knngrad | .466 | .301 (19.3) | .446 (28.5) | 13.1% | 33.6% | 7.0% | 91.5% |

- **norank → e5** gains .029 / .049 / .076 precision (small / medium / large) and found rises 7.6% → 13.1%.
- **hardrivals → knngrad** gains .028 / .049 / .057 precision, almost the same profile, and found falls
  13.3% → 13.1%.
- Within the band, hardrivals finds the most medium molecules with 3 true tokens fewer than knngrad.

What the band runs share and norank and noknn lack is a trained retrieval space, or a contrast against
same-formula rivals. Both raise the tokens that are specific to this molecule. knngrad's extra precision comes from
retrieving relatives (relatives' precision +.023, novel +.008) and lands on bits that relatives and isomers share. The
hypothesis: found tracks the count of *discriminative* true tokens (isomer-specific, mostly radius 2), and that count
is similar across the band runs. Per-molecule validation rows (from the permol run on) plus probe 2 can test it.

Within-run trajectories agree: at epoch 2, precision .41-.45 gives found 9.1-11.3% with no order. From epoch 3 to 4
found rises at flat precision, which is the decoder.

## 2. Diagnostic GPU probes

Both probes extend `scripts/adhoc/benchmark_decoder.py --predicted`, which already samples with the true formula
and seeds every condition alike (paired).

Run them on the knngrad checkpoint with its own code, only when the GPU is idle (a fine-tune is running now):
`PYTHONPATH=outputs/training/clean-fade2k3-knngrad-e5/code python -m scripts.adhoc.benchmark_decoder <ckpt> <ckpt> --predicted`,
with `<ckpt>` = `outputs/training/clean-fade2k3-knngrad-e5/fold-0/checkpoints/last.ckpt` both times, so encoder,
memory and the fine-tuned decoder all come from one run.

Scale: 485 fold-0 validation structures, 16 samples each, one sampling seed.

### Required changes to the script (about 50 lines)

1. **Keep the peak tokens.** The fine-tuned decoder was trained on `[spectrum tokens | 64 bit tokens]`, but the
   script feeds bit tokens only. In the encoder loop, also keep `conditioned.spectrum.values[row]` and `.padding[row]`
   for each structure, padded to `MAX_TOKENS` = 128 with padding True. Each condition builds
   `SpectrumTokens(cat[spectrum, bits], cat[spectrum_padding, bit_padding])`. The denoiser reads only `values` and
   `padding`.
2. **Build bit tokens per condition.** One helper takes `indices`, `strengths` and `keep` and returns
   `embedding(indices) + strength(strengths)` with `padding = ~keep`. Always keep at least the first slot.
3. **Classify each true bit by radius.** Use RDKit `AdditionalOutput.AllocateBitInfoMap()` on each structure's
   SMILES and take the minimum radius per bit (485 molecules, under a second).
4. **Write richer rows.** Per molecule and condition: found, `truth_count` (the matching candidate's `count`, else 0),
   valid, kept, Tanimoto, the number of unpadded true and false bit tokens, size and on-bits. Report found and the
   mean of `truth_count / 16` overall and by size.

### Conditions

Notation: T is the true 0/1 fingerprint, p the encoder's probabilities, `top` the predicted top 64 by p. Added
true bits get strength 1; tokens from `top` keep their p. The formula is true and the peak tokens are present
throughout.

| # | Condition | Bit tokens | Isolates |
|---|---|---|---|
| P0 | pred | `top`, strength p, all kept: today's validation tokens | Reference. P0 against val found 13.1% is the formula cost |
| P1 | pred-clean | `top`, strength p, false tokens padded (keep = T[top]) | Damage from false tokens at today's information |
| P3 | true | top 64 of T + 1e-3·p (ties among more than 64 on-bits broken by p), strength 1, off-bits padded | The fine-tuned decoder's ceiling with complete, clean bits |
| P4 | recall-oracle | top 64 of p + 2T: every true bit first, then the encoder's highest-p false bits fill the remaining slots; strength 1 for added true bits, p otherwise | Damage from false tokens at complete information (P3 − P4), and the value of the missing bits at today's misinformation (P4 − P0) |
| P5 | strength-oracle | `top`, strength T[top] (1 true, 0 false), all kept | Whether the decoder could discount false tokens through strength if the encoder were calibrated |
| P6 | pred + radius 2 | top 64 of p + 2·T·(top or radius 2): all missing radius-2 true bits added at strength 1, evicting the lowest-p false tokens | Value of the connectivity bits |
| P7 | pred + radius 0/1 | the same with missing radius-0/1 true bits | Value of the atom and first-shell bits; compare per bit added with P6 |
| P8 (optional) | pred, no peaks | P0 with the spectrum tokens padded | How much the fine-tuned decoder reads the peak tokens at all |

Probe 1 is P0, P1, P3, P4 and P5, a 2 × 2 of information (today's recall or complete) against misinformation
(false tokens present or removed), plus the strength oracle. Probe 2 is P6, P7 and optionally P8, which ask which
missing bits carry the found.

### Runtime and power

- **Setup:** about 3-4 minutes (data setup, `refresh_memory` about 90 s, one encoder pass).
- **Sampling:** about 2-3 minutes per condition. The bits-only benchmark took about 2 minutes, and 192 tokens instead
  of 64 makes cross-attention somewhat heavier.
- **Total:** about 15 minutes for probe 1 and about 25-30 minutes for everything.
- **Power:** the paired SE of a found difference is about 1-1.5 points at 485 molecules. The effects at stake are
  5-40 points, so one seed is enough. `truth_count` gives a second, more sensitive readout.

### Expected values and what each outcome means

Expected values, by intuition: P0 about 14%, P3 about 40-55% (fine-tuning may have cost some clean-bit fidelity),
P1 about 20-30%, P4 about 25-40%.

| Outcome | Meaning | Encoder lever |
|---|---|---|
| P0 − 13.1 > 2.5 points | Formula costs more than estimated | Formula ranking, not bits; revisit the formula head |
| P1 − P0 ≥ 5 and P3 − P4 ≥ 5 | False tokens cap found, both at today's recall and at full recall | Fewer, better-separated tokens. Decide with P5: P5 ≈ P1 means the decoder can use strength, so calibrate (idea 2). P5 ≈ P0 means present tokens are used whatever their strength, so remove them (idea 1) |
| P4 − P0 ≥ 5 and P1 − P0 < 3 | Missing true bits cap found; false tokens are tolerated | Recall of the right bits (idea 3). P6 against P7, per bit added, says which: expect radius 2 to carry it |
| P1 and P4 both ≥ P0 + 5, P3 ≫ both | The factors multiply, as the q^n model says | Both; start with the larger single gap |
| P3 ≤ 25% | The fine-tuned decoder has lost clean-bit fidelity; the plateau is the decoder | No encoder change will lift found much; the lever is the decoder fine-tune |
| P8 ≈ P0 | Peak tokens carry no found; the bits are the encoder's only channel to the decoder | Spend encoder work on bits only |

Read every comparison by size too. If gains appear only in small molecules, the fixed 64-token set (35 or more
false tokens forced on small molecules) is implicated directly.

## 3. Encoder-side ideas (rankless, each a one-hour change)

Shared bar for success: final epoch (not averaged), fold 0, 5 epochs from pretrain-5m-clean with the knngrad
recipe, against knngrad (found 13.1%, 66 of 503; found small 33.6%; valid 95.3%; formula top-1 91.5%). A win needs
**final found ≥ 14.5% (at least 73 molecules) with valid ≥ 94.5% and formula top-1 ≥ 90%**, at any bit precision:
the aim is found per unit of precision. `PRECISION_BITS` stays 64 for comparability.

Add two free validation logs to every run: the mean Σp against the mean number of on-bits, and the mean strength of
true and of false tokens.

### Idea 1: count-matched token set (replaces the fixed 64), if P1 ≫ P0 and P5 ≈ P0

- **Why:** clean pretraining showed the decoder exactly n_on tokens (at most 64) with the rest padded. Fine-tuning
  forces 64 on every molecule, so small molecules, where 74% of found lives, get about 45 false tokens.
- **Change:** take the top 64 by score as today, keep the first k = round(Σ scores), clamped to 16-64, and pad the
  rest. Score is the teacher blend α·T + (1 − α)·p, so at α = 1 it reproduces the pretraining input exactly, and
  k = Σp is the expected on-bit count when p is calibrated.
- **Code** (`modeling/bits.py` `tokens`, about 5 lines):
  - `count = scores.sum(1, keepdim=True).round().clamp(16, TOP_BITS)`
  - `padding = torch.arange(TOP_BITS, device=scores.device) >= count`
  - `values = values * (~padding).unsqueeze(-1)`
  - `return values, padding`

  Shapes stay fixed, so nothing recompiles. Generation and the benchmark already respect the padding.
- **Success:** the shared bar plus found small ≥ 37% and Σp / n_on within .85-1.15.
- **Risk:** it removes the lowest-p false tokens, which bits128-e5 suggests matter little. If P1's gain comes from
  high-p neighbour bits, the gain will be a fraction of P1 − P0. bits40-e5 (fixed 40) had an encoder blow-up near the
  learning-rate peak, so watch the encoder losses at steps 3,500-4,500.

### Idea 2: decoder-shaped confidences (removes one detach), if P5 ≈ P1 ≫ P0

- **Why:** the BCE makes each p a per-bit frequency. The decoder needs p to say how far to trust *this token for
  this molecule*.
- **Change:** select with detached probabilities as today, but feed the strength from live probabilities, so the
  graph and hydrogen losses reach the logits of the 64 chosen bits. Like knngrad's removed detach on the prior, this
  lets the downstream loss train what it consumes. The selection itself stays detached.
- **Code** (`bits.py` `tokens`, about 4 lines):
  - `live = logits.sigmoid()`, blended with the teacher as `scores` is
  - `strengths = live.gather(1, chosen.indices)`
  - `strength(strengths)` in place of `chosen.values`
- **Success:** the shared bar, with the logged mean strength of false tokens falling and of true tokens rising
  against knngrad.
- **Risk:** the graph-loss gradient on those logits is probably much larger than the BCE's (p − t)/4096 per bit, so
  it may push the chosen p to extremes and decalibrate Σp. Check the gradient norms at step 500 before letting it run
  the full 5 epochs.

### Idea 3: focal BCE for the bit head (replaces the BCE), if P4 ≫ P0 and P6 > P7 per bit

- **Why:**
  - The missed bits are rare connectivity bits: 75% have a prior under .05, and the head pushes them lower.
  - The mean BCE over 4,096 bits is dominated by easy negatives.
  - Focal loss (γ = 2) down-weights the easy bits and lets the hard positives move.
  - It was ruled out only by a frozen-DreaMS CPU proxy judged on top-64 precision (.315 against .347), the metric
    this report finds misleading. De Waele found that focal loss raises retrieval hit rate while lowering
    fingerprint Tanimoto.
- **Change:** one line in `training/lightning.py` `losses`: `fingerprint = sigmoid_focal_loss(logits, target,
  gamma=2, alpha=-1).mean()` (from torchvision, or four lines of torch), on the same logits (head + differentiable
  prior).
- **Success:** the shared bar, accepting precision down to about .43. Diagnostic: recall@64 of true bits whose
  training marginal is under .01 (a rare-bit recall from `memory.marginal()`, about 3 lines) should rise.
- **Risk:** focal probabilities are under-confident on easy bits, which shifts the strength inputs. The decoder
  fine-tunes on them, but Σp-based ideas (idea 1) would then need recalibration, so do not combine the two in one
  run.

### Order

Run probe 1 first; it decides which idea to run, and the others then become unlikely to pay. If the GPU is free
before the probe can run, start with idea 1. It is the cleanest replacement, and its zero-teacher endpoint matches
pretraining exactly.

## Notes for the per-molecule validation rows (`fold-0/validation/epoch-N.parquet`, from knngrad-permol)

Join on structure with the radius and isomer-share columns computed here (`bits_info.py`). Then:
- Compare the found sets of two runs at equal precision. If they overlap little, found is set by *which* bits arrive,
  not how many.
- Fit found against true-token count within size classes.

Adding `truth_count`, the number of true tokens and Σp per molecule to those rows would make this a direct test of
the discriminative-bit hypothesis.
