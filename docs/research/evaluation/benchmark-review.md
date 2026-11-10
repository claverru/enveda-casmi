# Decoder benchmark review

**Status, 2026-11-08.** Adopted as policy: the benchmark is a filter, not a gate; only validity and large
true-fingerprint gaps carry into fine-tuning ([script index](../../../scripts/adhoc/INDEX.md)). Built from the
recommendations: per-molecule rows in `outputs/benchmark/rows/` (4), predicted rows with probability strengths (7,
[gate-baseline-rewire-5m](../../ongoing/autoresearch/bit-pretraining.md)) and fold-1 true rows by default (8). Not
built: the teacher-forced loss (6) and the check of 4-6 against the five fine-tuned decoders; [Decoder
metric](decoder-metric.md) carries the question on.

Review of 2026-11-06 from `scripts/adhoc/benchmark_decoder.py`, the logs in `outputs/benchmark/`, the
fine-tune `metrics.csv` files and the pretraining code copies under `outputs/training/pretrain-5m-*/code`.

**Short answer.** The benchmark is not a reliable gate for choosing between pretrained decoders. Validity transfers
almost one-to-one (5 of 5 decoders). True-fingerprint found and Tanimoto get the direction right only for large gaps:
2 of 4 comparisons, and both misses predicted a 7- to 12-point found change that did not happen. Predicted-fingerprint
found has never resolved a decoder difference, because all observed gaps are within its noise. No single metric
change is known to make the benchmark predictive. The cheapest candidates are per-molecule output, a truth hit rate,
and a sampling-free teacher-forced loss under predicted tokens. Each has to be checked against the five decoders
already fine-tuned. Until one of them passes that check, the 5-epoch fine-tune is the only gate for ranking decoders.

## 1. What each row measures

The script loads a reference fine-tuned checkpoint (now `fade2k3-e5`) for its config, its encoder and its kNN
memory. It replaces the decoder weights (`denoiser.*`, the bit `embedding` and `strength`) with each pretrained
decoder in turn. For each of the 485 fold-0 validation structures, it samples 16 graphs with the **true formula**.
The spectrum's peak tokens are never shown to the decoder; it sees only 64 bit tokens.

| Row | Decoder input | What it answers |
|---|---|---|
| `true` | The true fingerprint's on-bits (top 64 of the 0/1 vector), strength 1 | How well the decoder turns a perfect fingerprint and formula into the structure (fidelity ceiling) |
| `predicted` | The reference encoder's top 64 bits for that spectrum | How well the decoder copes, zero-shot, with the encoder's errors (bit precision about .45) |

| Column | Meaning |
|---|---|
| found | Share of structures where any of the 16 samples is the true molecule (same key). Candidates are not ranked |
| valid | Share of samples that parse, pass the plausibility filter and get a key |
| kept | Share of valid samples whose formula equals the input formula |
| tanimoto | For each structure, the best Tanimoto (on the 4,096-bit fingerprint) of any candidate to the truth, averaged over structures; 0 when no candidate |
| large rings, bridged | Share of valid samples with a ring of 7 or more atoms, or with a bridgehead atom. The truth has 4.5% and 4.9% |
| by size, natural products | found (and Tanimoto) restricted to small, medium and large formulas (141, 194 and 150 structures) or to the 59 natural products |

**Today's change.**
- `true` rows: the clean 0/1 fingerprint goes through `probability_tokens`. On-bits get strength 1 and off-bits are
  padded, which is identical to the old clean `bit_tokens`. Results reproduce: found 51.1% and 50.7% now against
  50.7% before; valid 93.7% and 93.8% against 93.5%.
- `predicted` rows: the 64 bits now carry the encoder's sigmoid probability as their strength (about .2 to 1), as in
  fine-tuning, instead of strength 1.
- Every condition is sampled with two seeds (`SAMPLING_SEEDS = 2`).

**Caveat on the new predicted rows.** Every existing decoder was pretrained with `strength = torch.ones(...)`. This
holds for the pretraining code of pretrain-5m-rewire, -norewire and -rewiresched (checked), and for the older
decoders ([Pretraining bit inputs](../bit-inputs/pretraining-bits.md), "the slope of `strength` never trains"). Only the sum `W·1 + b` of
`strength = Linear(1, dim)` was ever trained. For p < 1 the input shifts by `(p − 1)·W`, and `W` is mostly its random
initialisation (uniform ±1 per dimension). The predicted rows therefore now measure each decoder's zero-shot response
to an input it has never seen. That is a different question from fine-tuning, where the slope learns.

The finished run shows the effect. For pretrain-5m-rewire, predicted found fell to 3.9% and 4.5% (19 and 22
structures) from 5.2% and 5.8% with binarised bits. Tanimoto fell to .353 and .358 from .360 and .373, while valid
rose to 91.3% and 91.6% from 89.7% and 90.3%. The reference encoder also changed (`fade2k3-e5` instead of
`pretrained5mrewire-e5`; bit precision .449 against .443), so part of this shift may come from the encoder.

## 2. Benchmark against fine-tune outcomes

Fine-tune values are averages of epochs 3 and 4, with the final epoch in brackets. Validation uses 503 molecules,
16 samples. Benchmark rows use binarised predicted bits (the old protocol). Coconut and 5m used `pretrained5m-e5`'s
encoder; rewire, norewire and sched used `pretrained5mrewire-e5`'s.

| Decoder | Fine-tune run | True found ↑ | True Tanimoto ↑ | True valid ↑ | True small / medium / large found ↑ | Pred. found ↑ | Pred. Tanimoto ↑ | Pred. valid ↑ | FT MRR@25 ↑ | FT found ↑ | FT valid ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pretrain-coconut | pretrained-e5 (older code) | 19.6% | .536 | 93.6% | 59.6 / 5.2 / .7 | 3.5% | .321 | 92.7% | .0495 (.0423) | 6.9% | 95.2% |
| pretrain-5m | pretrained5m-e5 (pre-refactor code) | 38.6% | .695 | 96.9% | 84.4 / 33.0 / 2.7 | 5.8% | .368 | 95.5% | .0788 (.0739) | 9.9% | 96.8% |
| pretrain-5m | jointh-e5 (joint H in FT only) | same decoder | | | | | | | .0705 (.0692) | 9.3% | 96.5% |
| pretrain-5m-norewire | pretrained5mnorewire-e5 (teacher) | 42.3% | .719 | 96.7% | 88.7 / 39.2 / 2.7 | 6.0% | .374 | 94.7% | .0569 (.0590) | 8.6% | 96.4% |
| pretrain-5m-rewire | pretrained5mrewire-e5 (teacher) | 50.7% | .761 | 93.5% | 94.3 / 52.1 / 8.0 | 5.2% | .360 | 89.7% | .0767 (.0770) | 10.6% | 93.4% |
| pretrain-5m-rewire | pretrained5mrewire-noteacher-e5 | same | | | | | | | .0778 (.0875) | 11.4% | 94.3% |
| pretrain-5m-rewire | fade2k3-e5 | same | | | | | | | .0897 (.0910) | 12.0% | 95.3% |
| pretrain-5m-rewiresched | pretrained5mrewiresched-noteacher-e5 | 43.7% | .731 | 96.6% | 87.9 / 41.8 / 4.7 | 6.6% | .377 | 94.2% | .0748 (.0840) | 10.8% | 97.2% |

The comparisons below differ only, or mainly, in the decoder. FT MRR noise is about ±.015.

| Comparison | Benchmark says | Fine-tune result | True found / Tanimoto | Pred. found / Tanimoto | Validity |
|---|---|---|---|---|---|
| coconut → 5m (FT code also changed) | +19 found, +.16 Tanimoto, +3.3 valid | +.029 MRR, +3.0 found, +1.6 valid | ✓ | ✓ (+2.3 found, about 2 SE) | ✓ |
| norewire → rewire (same FT code) | +8.4 found, +.042 Tanimoto; pred. −.8 found, −.014 Tanimoto; −3.2 valid | +.020 MRR, +2.0 found, −3.0 valid | ✓ | ✗ (wrong sign, within noise) | ✓ 1:1 |
| rewire → rewiresched (no teacher) | −7.0 found, −.030 Tanimoto; pred. +1.4 found, +.017 Tanimoto; +3.1 valid | −.003 MRR (level), −.6 found, +2.9 valid | ✗ (big loss predicted, none) | ✗ or inconclusive (gain predicted, level) | ✓ 1:1 |
| 5m → rewire (FT code also changed) | +12.1 found, +.066 Tanimoto; −3.4 valid | −.002 to −.011 MRR (level), +.7 found, −3.4 valid | ✗ | level, level ✓ | ✓ 1:1 |

How the benchmark metrics track fine-tune results:
- **Validity tracks.** True valid lands within about a point of FT valid in every case, in order and in size. Predicted
  valid has the same order with gaps 1.5 times larger.
- **True found and Tanimoto track only large gaps.** Their gains are mostly in medium and large molecules: rewire
  adds 13 points on medium and 5 on large against norewire. FT found comes almost entirely from small molecules (FT
  small 24-34%, medium 3-7%, large about 1%), so most of a true-fingerprint gain never reaches MRR.
- **Predicted found and Tanimoto do not track.** They have never separated two 5M decoders (gaps of .2 to 1.4 points),
  and their sign was wrong or inconclusive in both clean pairs.
- **Ring shares, kept and the slices do not track.** Ring shares sit at 44-48% for every 5M decoder and are not
  decision-relevant. Kept ranges over 96-98%. The by-size and natural-product slices move as much between sampling
  seeds as between decoders: today, large found was 11.3% against 5.3% and natural products 32.2% against 40.7%
  across the two seeds of the same decoder.

With four usable pairs, two of them confounded by fine-tune code changes, no weighted combination of metrics can be
fitted. "Fidelity minus validity cost" fits rewire against norewire and rewiresched, but that is a story, not a model.

## 3. Statistical power (485 structures × 16 samples × 2 seeds)

The noise sources are molecules (485 fixed structures), sampling (the seed), and pretraining seed (one run per
decoder). A second sampling seed reduces only the sampling term. Paired standard errors assume the per-molecule
discordance stated; the per-molecule data needed to measure it is not saved.

| Metric (typical value) | SE, unpaired | SE, paired decoder difference | Sampling-seed spread seen | Pretraining-seed band (short runs) | Smallest decoder difference detectable (≈2.5 SE incl. pretraining seed) | Decoder gaps seen |
|---|---|---|---|---|---|---|
| True found (.51) | 2.3 pts | 1.4-2.0 pts (10-20% discordant) | .4 pts | 1.7 pts | about 5 pts | 3.7-12 |
| Predicted found (.04-.06, 20-30 hits) | .9-1.1 pts | about 1.0 pts | .6 pts | 1.6 vs 1.6 (level) | about 2.5-3 pts, half the mean | .2-1.4: never detectable |
| True Tanimoto (.76, per-molecule SD about .27) | .012 | about .007 | .007 | .014 | about .03 | .030-.066 |
| Predicted Tanimoto (.36, SD about .15, assumed) | .007 | about .004 | .005 | not measured | about .015-.02 | .006-.017 |
| Valid (.90-.97, 15,520 samples) | .2 pts binomial, about .3-.4 with molecule clustering | about .3 pts | .1-.3 pts | .3 pts | about 1 pt | 3-5: always detectable |

For scale, the fine-tune gate itself has an SD of about .015 MRR between identical runs, so one run against another
only resolves about .03 MRR. FT found at 503 molecules and 11% has an SE of 1.4 points.

## 4. Recommendations

| # | Change | Why | Cost |
|---|---|---|---|
| 1 | Keep true and predicted **valid** as a hard filter: reject a decoder that loses more than 1-2 points | The only metric that transfers 1:1 and is well powered | None |
| 2 | Keep **true found and Tanimoto** as a fidelity filter, not a ranking: only gaps of 5 or more points, or .03 or more, count | Large gaps transferred (coconut → 5m, norewire → rewire). Gaps of 7-12 points also failed to transfer twice, so a pass does not predict a fine-tune gain | None |
| 3 | Drop from decisions: predicted found by size and natural products, ring shares, kept. Keep ring shares in the log only for ring work | Under-powered (6-8 points of seed-to-seed swing) or flat across decoders | None; shorter lines |
| 4 | Write a **per-molecule parquet** (decoder, condition, seed, structure, size, natural product, found, truth sample count, best Tanimoto, valid count) and compare decoders by paired difference with a bootstrap SE | Turns eyeballed rates into paired tests and measures the discordance assumed in section 3 | About 15 lines; no runtime |
| 5 | Add a **truth hit rate** (truth samples ÷ samples) and a **truth rank by sample count** (reciprocal rank among candidates ordered by `count`) under both conditions | Continuous, uses all 16 samples, and is closer to MRR than any-hit found. Free from `Candidate.count` | A few lines; no runtime |
| 6 | Add a **sampling-free teacher-forced loss**: bond and hydrogen cross-entropy of the true graph at fixed steps (for example t = 5, 15, 25, 35) with fixed noise and no rewiring, under true and under predicted tokens | Deterministic and paired; every molecule contributes, so its SE is far below found's. It is what fine-tuning starts optimising. **Unvalidated:** score the five saved decoders and keep it only if it orders norewire < rewire ≈ rewiresched and coconut < 5m | About 40 lines; about 1 minute of GPU per decoder |
| 7 | Predicted rows: while the decoders being compared were all pretrained at strength 1, use strength 1 (the old binarised top 64), or report both. Use probability strengths only once every compared decoder trained its slope ([Pretraining bit inputs](../bit-inputs/pretraining-bits.md)) | Probability strengths go through an untrained slope; today's run lost about 1.3 points of found and gained 1.5 of valid from it, plus any effect of the new reference encoder. Mixing slope-trained and strength-1 decoders favours the former by construction | One more condition: about 2 min of sampling per seed and decoder |
| 8 | **One sampling seed**, and spend the time on molecules instead: run true rows on fold 0 plus fold 1 (485 + 1,024 structures) | Seed spread (.4 pts found, .007 Tanimoto, .1 valid) is well below the molecule term. 1,509 structures cut the true-row SE by 0.57×. Predicted rows stay at 485, since only fold 0 has an encoder | Saves 1 of the 2 passes; true rows cost about 3× (about 6 instead of 2 min per decoder) |
| 9 | Treat the benchmark as a **10-minute filter** (validity, gross fidelity loss). The **5-epoch fine-tune (epochs 3-4 average) is the only real gate** for ranking decoders. Add a second fine-tune seed when the gap is under .03 MRR. Shorter fine-tunes are not a substitute: rewiresched trailed at every epoch and finished level, and fade2k3 led early | No benchmark metric has yet predicted a fine-tune ranking between comparable 5M decoders | About 41 min per fine-tune (8.1 min an epoch), about 80 min with two seeds |

Once items 4-6 are in, the validation costs no new training. Rerun the benchmark on the five fine-tuned decoders
(coconut, 5m, norewire, rewire, rewiresched): about 50 min of GPU when it is free. Keep the per-molecule metric whose
paired differences order the decoders as the fine-tunes did.
