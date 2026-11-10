# Found against bit precision in the rankless fine-tunes

**Status, 2026-11-08.** Overtaken. Ideas 1 (`hard-isomer`) and 2 (`hard-detach`) were dropped when
`clean-fade2k3-knngrad-e5` removed the contrast, and the prediction that a heavier contrast lowers precision stopped
`hardrivals-w01` at launch ([rankless night](../../ongoing/autoresearch/rankless-night.md)). Validation gained recall,
rare-bit recall and true and false token strengths instead of the metrics in idea 3.

Analysis of 2026-11-06 from `outputs/training/clean-fade2k3-{e5,norank-e5,contrast2-e5,hardrivals-e5}/fold-0/metrics/metrics.csv`
and the variant code in `/tmp/finetune-variants/{champion,contrast2,hardrivals}/enveda_casmi/`. The
per-bit measurements were specified, not run ([last section](#measurements-not-run)).

## Short answer

1. **The found gain is not established; the precision loss is.** Validation has 503 molecules, so one molecule is
   0.2 points and the standard error of a found difference between two runs is about 2 points. Final found is 13.1%
   (champion) against 12.1% (contrast2); the epoch-2 leads (10.3 and 11.1 against 9.9%) are 2 and 6 molecules. What the
   contrast clearly does is restore what removing the rank loss cost (found 7.6% to about 12%) and lower bit
   precision by about .02 against the rank loss, in every epoch and in both contrast runs.
2. **The contrast damages the token head, not the representation.** The main head (`tokens.logits`, which picks the
   decoder's 64 tokens) has a 13% worse validation BCE, while its sibling heads on the *same features* are as good or
   better than the champion's. The rank loss never touched that head: it trained separate towers on the spectrum
   summary.
3. **Why: on the bits that decide the top 64, the contrast outweighs the BCE by about an order of magnitude**, and
   the cosine adds a term that pushes confident shared bits down. Hard rivals concentrate the softmax on near-twins and
   strengthen both effects, hence even lower precision.
4. **Why the decoder hardly cares:** with about 33 on-bits, top-64 precision is recall@64 × 33/64 (about 29 true bits
   against 27.6), so −.02 is about 1.2 true bits. The decoder is fine-tuned on this encoder's own tokens, and the bits
   lost are likely formula-implied or shared by the isomers, which carry little information once the formula is fixed.
   Late-epoch found gains come from decoder training (graph loss), not from bits: champion precision is flat from
   epoch 3 (.449 to .450) while found rises 11.9 to 13.1%.

## Local evidence (final epoch; hard rivals at epoch 3, still running)

| Metric | norank | champion (rank loss) | contrast2 | hardrivals (ep 3) |
| --- | --- | --- | --- | --- |
| found ↑ | 7.6% | 13.1% | 12.1% | 12.5% (champion ep 3 11.9%) |
| bit precision (top 64) ↑ | .398 | .450 | .431 | .421 (champion ep 3 .449) |
| val fingerprint BCE, main head ↓ | .0317 | **.0273** | .0308 | .0315 |
| val isomer BCE, isomer head ↓ (logged × .25; unweighted at validation) | .0105 | .0091 | **.0090** | .0091 |
| val folds BCE ↓ (logged × .25) | .0292 | .0282 | **.0279** | .0281 |
| val formula NLL ↓ | .0030 | .0023 | **.0021** | .0021 |
| formula top-1 ↑ | 87.5% | 90.5% | **92.3%** | 92.2% |

Training losses over steps 8k-10k tell the same story: main-head BCE .0284 (champion) against .0307 (contrast2) and
.0319 (hard rivals), while the isomer head's weighted BCE is .0308 against .0302 and .0311. The isomer head and the
token head are both linear maps of the same mean-pooled precursor features plus the same kNN prior logit, so equal
isomer, fold and formula losses mean the shared encoder is at least as good; only the head the contrast acts on is
worse. The contrast also does better than the rank loss for the formula head, probably because the rank loss's
towers sat on `spectrum.summary()`, the formula head's input, and competed with it.

The kNN prior is not involved: `neighbour_prior` queries with `precursor.detach()`, so the prior logits are fixed
targets for every bit loss, and all the distortion lives in the head's residual over the prior.

## Mechanism

Contrast2 is `CE(s · cos(p, f_k))` over the truth and 63 rivals, `p = sigmoid(prior + head)`, `s = exp(rank_scale)`
(starts at 14.3, learned; its current value would need a checkpoint read). Its gradient step on `p` is

`Δp ∝ (s/|p|) · [(t̂ − Σ_k w_k f̂_k) − (cos_t − Σ_k w_k cos_k) · p̂]`

- First term: bits only in the truth go up, bits only in the weighted rivals go down, shared bits roughly cancel.
  Sign-consistent with BCE, but with a much larger weight. With |p| about 5.5 and |t| about √33, a discriminative bit
  near p = .5 gets about .025 × 14 × .17 / 5.5 × .25 ≈ 2·10⁻³ per molecule in logit space, against the BCE's
  (p − t)/4096 ≈ 1.2·10⁻⁴. So on the 30-60 bits around the top-64 cutoff the head is trained mainly by the contrast,
  which rewards ranking the truth above its isomers, not getting each bit right.
- Second term (from normalising `p`): once the truth leads, every bit is pushed down in proportion to its
  probability, including confident true bits that the rivals share. In logit space this peaks around p ≈ .6-.7, which
  is where bits enter or leave the top 64.
- Generalisation: the head learns this by bit type. At validation it ranks "usually discriminative" bits higher
  (about half are false) and "usually shared" true bits lower, so recall@64 falls.
- Hard rivals share more bits with the truth, so the useful difference `t̂ − f̄̂` shrinks to a few bits, and the head
  has to inflate them: precision .413 against .424 at epoch 2, BCE .0317 against .0311. The queued
  `hardrivals-w01` (4× weight) should lower precision further, around .40, by this argument.
- The broken first contrast (Σ c·logit) had no normalisation and its logit gradient `t_i − f̄_i` never saturates, so
  it drove logits to extremes: precision .28-.32. Contrast2 is a bounded version of the same pressure.

## Is top-64 precision the right measure?

It is the right set (the decoder sees exactly the top 64, with strengths), but with about 33 on-bits it measures only
recall@64. It does not see how confident the 35 false tokens are, it weights large molecules more (precision .63
large, .29 small, mostly from the on-bit count), and it counts formula-implied bits that the decoder gets for free.
Three cheap validation additions would separate "worse bits" from "different bits": R-precision (top-n_on), the
strength-weighted precision of the 64 tokens (Σp·t / Σp), and isomer-weighted recall@64 with the training weights
`ISOMER_FLOOR + 4m(1−m)` of the molecule's formula group (validation formulas are in `formula_groups`, built from the
training structures; `index_isomers` returns before the weights when not training).

## Single-change ideas

### 1. Put the contrast on the isomer head (recommended first)

`training/lightning.py` `losses`: compute `similarity` from `model.predict_isomer_bits(tokens).float().sigmoid()`
instead of `logits.sigmoid()`. The isomer head is unused at inference (only the isomer BCE reads it), so the token head
goes back to pure BCE while the shared features still get the whole-molecule contrast, which is what the norank to
contrast2 jump in isomer, fold and formula losses shows they need. The contrast's job also matches the isomer head's.

- Expected: main-head BCE back to about .027-.028 and bit precision about .45, isomer, folds, formula and formula top-1
  at contrast2 levels, found at least 12-13%.
- Diagnostic either way: if precision recovers and found drops below about 11%, the decoder was profiting from the
  contrast-shaped token head, and idea 2 is the way forward. If both hold, the follow-up removal is
  `isomer_weight` 0 (the contrast replaces the isomer BCE).
- Combine with hard rivals only after this works; hard rivals then cost the token head nothing.

### 2. Keep it on the token head but detach the norm of the prediction

`similarity = (rivals @ p.unsqueeze(-1)).squeeze(-1) / (rivals.norm(dim=-1).clamp_min(1e-6) * p.norm(dim=-1, keepdim=True).detach())`.
Forward values equal the current cosine, so the loss, its scale and `rank_scale` are unchanged; the gradient loses the
`−(cos_t − c̄)·p̂` term, so confident shared true bits are no longer pushed down.

- Expected: precision part of the way back (about .44) with found kept. It isolates the radial term: if precision
  stays at .431, the cause is the contrast's weight on the discriminative bits, and idea 1 is the fix.

### 3. Judge with a metric that matches the decoder (measurement, needed for either)

Add R-precision, strength-weighted precision and isomer-weighted recall@64 to `validation_step` (same `topk` and
`gather` as `PRECISION_BITS`). The night's decisions are made on found differences of a few molecules; these metrics
are per-bit, so they have far less noise, and they say whether a precision drop lost redundant or informative bits.

## Measurements not run

To confirm on CPU (Kaggle notebook, or locally after the GPU is free, nice 19, 4 threads; the last checkpoints of
clean-fade2k3-e5 and contrast2 are 1.7 GB each with the memory table; about 300 validation molecules):

- per bit-frequency decile and per isomer-variance decile: precision and recall in the top 64, for both checkpoints;
- rank of true bits shared with all same-formula isomers against true discriminative bits;
- Σp, and the mean strength of true and false tokens (calibration);
- main-head against isomer-head top-64 precision within each checkpoint;
- `exp(rank_scale)` in the contrast2 checkpoint.

The mechanism predicts that contrast2 loses recall mostly on shared, high-frequency true bits and gains on
low-frequency, high-variance ones, with lower true-bit strengths.
