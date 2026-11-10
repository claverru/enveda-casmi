# Encoder head simplification

**Status, 2026-11-08.** C1 ran as `clean-fade2k3-knngrad-e5`, matched the rank-loss champion's found at higher bit
precision and was adopted, with A1 and A2 folded into it; A4 ran as `knngrad-onepool` and was rejected. The rankless
encoder was ported to `src` on 2026-11-07 ([rankless night](../../ongoing/autoresearch/rankless-night.md#result)).
Step 0's probe was not run.

Design note of 2026-11-06. Sources: `src/enveda_casmi/modeling/{bits,encoder,memory,model,peaks,tokens}.py`,
`training/{lightning,losses}.py`, `inference/generation.py` and `data/dataset.py` as of that date; variant code in
`/tmp/finetune-variants/{contrast2,hardrivals,hard-isomer,hard-detach,speccontrast}/`; validation rows of
`outputs/training/*/fold-0/metrics/metrics.csv`; the [token-head contrast](token-head-contrast.md),
[generation audit](../evaluation/generation-audit.md) and [light encoder](light-encoder-ideas.md) notes.

## Short answer

1. **The kNN prior does the work, and the rank loss mainly trains retrieval.** With `model.dim` 256 the memory
   query is `nn.Identity`, so the kNN key is just the normalised precursor token. Nothing trains that space directly,
   because `neighbour_prior` detaches it. Removing the rank loss mostly hurt the heads that add the prior, not the
   prior-free fold head. The kNN formula votes stopped helping too. So the rank loss (on `spectrum.summary()`,
   which reaches the precursor token through the mixer) was mostly keeping the retrieval space structured.
2. **Proposed C: one bit head plus a differentiable kNN prior, trained by the existing BCE.** Remove the detach.
   Recompute the 32 neighbour scores with gradient through the query. The fingerprint BCE then acts as a contrast
   over the neighbours actually retrieved, which is where the benefit lands, while the token head stays on plain BCE.
   This one change replaces the rank towers, the bit contrast and, if the removal tests agree, the isomer and fold
   heads. Encoder losses drop from five to two (fingerprint, formula).
3. **Isomer and fold heads have weak evidence.** The isomer head was adopted bundled with same-formula rank rivals
   and was never tested alone. The fold head's gain (+.004 precision, +.010 novel) is the size of the gap between two
   runs with the same encoder code. Remove each first, on the rankless incumbent (hardrivals).
4. **Rankless and encoder-side throughout.** No ranker scores the decoder's candidates; the rank towers and
   `rank_scores` are deleted, not reused. Decoder, pretraining and sampling stay fixed. Candidate ordering after the
   deletion is outside this note, so every step is judged on found, bit precision and formula top-1, not MRR.
5. **One pooled vector instead of two:** move the formula head onto the bit feature and leave the mixer output to
   the decoder only. **Keep the formula head and kNN votes as two sources.** The votes need no parameters, and C
   improves them for free.

## Where each piece's benefit comes from (local evidence)

Final epoch, fold 0, 503 molecules. "Fold BCE" is the prior-free head, so it measures what the shared feature holds
on its own. "Isomer BCE" is validated unweighted, so it works as a second prior-plus-linear head that the contrast
never touches.

| Run | found ↑ | top-64 precision ↑ | novel ↑ | token BCE ↓ | isomer BCE ↓ | fold BCE ↓ | formula top-1 ↑ |
|---|---|---|---|---|---|---|---|
| clean-fade2k3-e5 (champion, rank loss) | 13.1% | .450 | .331 | .0273 | .0091 | .0282 | 90.5% |
| norank | 7.6% | .398 | .297 | .0317 | .0105 | .0292 | 87.5% |
| noknn (marginal prior, no votes) | 6.6% | .378 | .298 | .0334 | .0119 | **.0278** | 87.3% |
| contrast2 (contrast on token head) | 12.1% | .431 | .314 | .0308 | **.0090** | .0279 | 92.3% |
| hardrivals | 13.3% | .421 | .300 | .0317 | .0090 | .0280 | 92.2% |

What this shows:

- **The prior-free information hardly moves.** Fold BCE spans .0278-.0292 across all five runs, and noknn is the
  best of them. What swings is everything that adds the prior: token BCE +16% without the rank loss, isomer BCE +15%.
  Precision falls .450 → .398 without the rank loss and .378 without the kNN. Without the rank loss, the kNN adds
  only .02 of precision against .07 with it.
- **The formula votes fail the same way.** Formula top-1 is 87.5% without the rank loss and 87.3% without the kNN,
  so the votes stop adding anything when the rank loss goes. The votes come from the same neighbours.
- **The prior is already most of the bit predictor.** CPU probe on `unfold-e5`: prior alone .4555 overall and .3358
  novel, against .4530 and .3396 for head plus prior. The 4096×256 residual head adds about nothing to top-64
  precision.
- **The contrast also trains retrieval.** In contrast2 and hardrivals the isomer head (same prior, same features,
  no contrast) matches the champion at .0090. So their prior is as good as the champion's; only the token head the
  contrast acts on is worse ([Contrast on the token head](token-head-contrast.md)).
- **Gradient paths today.** The precursor token (`peaks[:, 0]`) feeds three things: (a) the mean-pooled bit feature;
  (b) the mixer, through which `spectrum.summary()` feeds the formula head and rank towers and the mixed tokens
  feed the decoder; (c) the kNN query, detached. The rank loss reaches the token only through (b). That it still
  sets retrieval quality (point 1) suggests a whole-molecule contrastive signal is exactly what the retrieval space
  needs, and nothing currently applies one there directly.

Per-piece verdict:

| Piece | Original evidence | Still holds? | Verdict |
|---|---|---|---|
| kNN prior + votes | knn-bits-e5; rechecked by clean-fade2k3-noknn-e5 (−6.5 found, −.072 precision) | Yes | **Keep**. Make it trainable (C). |
| Rank towers + rank loss | norank: −5.5 found, −.052 precision | The signal is needed; the towers are not. contrast2 and hardrivals restore found with no towers | **Replace** the signal by C; delete the towers (rankless) |
| Isomer head (weight .25, weighted BCE) | isomer-head-e5 (59.0% against 56.6%), bundled with same-formula rank rivals, the 10 ppm validation change and full epochs, on the old validation; isomer-e5 (weight .5) level | Never isolated; measured before the kNN refresh, fade and clean decoder | **Remove-test** (A2). The contrast already weights by isomer-discriminating bits. |
| Fold head (weight .25) | unfold-e5 against massdefect-e5: precision .449 → .453, novel .328 → .338, one seed | pretrained5m-e5 (same encoder code, only the decoder differs) gave .449 and .3305, back at massdefect level. foldweight-e5 and fold4096-e5 (more prior-free weight) hurt. Fold logits at inference hurt | **Remove-test** (A1). Expect level. |
| Two pooled vectors | fusion-e5: adding the summary to the bit feature hurt (.419 against .430 at epoch 2) | Says nothing about the reverse, formula on the bit feature | **Merge-test** (A4) |
| Formula head + votes | votes: top-1 .71 → .78 (older setup); noknn −3.2 points with the prior confounded | Yes | **Keep both.** A learned merge would add parameters. C should improve the votes. |
| Token head BCE, unweighted | isomer-live-e5: weighting the token head miscalibrated bits | Yes. contrast2 confirms: any extra pressure on the token head costs precision | **Keep plain BCE** on the token head |
| 2-epoch fade | clean-fade3k3, clean-noteacher2 | Yes | Keep (not encoder-head scope) |

## The proposed design (C)

```
precursor token (per spectrum) ──► q = normalize(token)          ──► kNN over memory (32 nbrs, sharpness 40, gradient through q)
                               └─► f = mean_spectra LN(token)     ──► logits = W f + logit(prior(q))  ──► BCE (only bit loss)
                                                                 └─► formula head (Gaussian NLL)      [A4]
mixer(all peak tokens) ──► decoder cross-attention only
inference: tokens = top-64 of sigmoid(logits) (fade unchanged); formula = head + kNN votes; no candidate ranker
```

Why C covers the pieces it replaces:

- **Rank loss / contrast.** Let g_j be how well neighbour j's fingerprint explains the truth under the BCE. The BCE
  gradient on the query is then ∝ 40·Σ_j w_j (g_j − ḡ)·k_j: the query moves toward neighbours that explain the
  truth and away from those that don't. That is a soft InfoNCE whose negatives are the hard ones retrieval actually
  returns, in the exact space and with the exact weighting used at inference. The rank loss reached this space only
  indirectly, through the mixer.
- **Isomer weighting.** The neighbour-level gradient comes only from bits where neighbours disagree, so shared bits
  give no gradient. That is what `0.05 + 4m(1−m)` approximated per formula group. It also adapts per molecule, and
  leaves the token head's per-bit BCE untouched.
- **Folds.** Their stated job (`unfold-e5` row) was to make the shared feature carry structure without leaning on
  the prior. C trains the shared token's geometry directly.
- **Rank towers.** Their only training role, a whole-molecule contrastive signal, moves into the retrieval space.
  `rank_scale`, `spectrum_rank`, `candidate_rank`, `rank_scores` and `rank_fingerprints` all go, and nothing
  replaces them as a candidate ranker.

Support from the literature, briefly: REALM trains its query encoder through the marginal likelihood over retrieved
documents against a stale index refreshed now and then, which is exactly this memory's setup (refresh before each
validation, per-batch row updates). Memory-bank contrastive learning (Wu et al. 2018) trains queries against stale
keys without a momentum encoder. MassSpecGym results (De Waele et al., in [Light encoder ideas](light-encoder-ideas.md)) favour contrastive
over BCE embeddings for same-formula retrieval.

Counter-evidence and risks:

- The `light-v2-e5` similarity loss moved nearest-neighbour Tanimoto only .254 → .264. Its form is not recorded,
  and it ran on an older encoder.
- `sharpness-e5` showed that a learned retrieval scalar drifts on the stale, partly filled training memory. C keeps
  the sharpness fixed at 40 and trains only the query direction, so it cannot flatten everything with one global
  scalar, but it could learn to sit between neighbours. Watch the prior's own precision for that.
- `torch.clamp` in `PRIOR_RANGE` zeroes the gradient for bits outside .01-.99. That is harmless for bits no
  neighbour has, which no reweighting can change. If the signal turns out weak, the fallback is C2 below.

## Ordered single-change ablations (each a 5-epoch fine-tune from pretrain-5m-clean, fold 0)

Noise for the decisions: found ±2 points between two runs (503 molecules). Top-64 precision ±.004 overall and
±.008 novel, from unfold-e5 against pretrained5m-e5 with the same encoder code. Judge on the final epoch.

**Step 0 (no training, Kaggle CPU probe on existing checkpoints).** On champion, norank and contrast2, measure:
top-64 precision of the prior alone, top-1 of the vote-only formula, and the 32 neighbours' mean Tanimoto to the
truth. The retrieval hypothesis predicts prior-only precision of about .45 / .40
/ .45. If norank's prior is not clearly worse, C1 loses its rationale: go straight to A1-A2, then the queued
hard-isomer result. Also log `val/prior_precision` from here on: top 64 of `probabilities`, one `topk` and `gather`
beside `PRECISION_BITS` once `ConditionedTokens` carries the prior.

| # | Change (code) | Removes | Expected | Evidence |
|---|---|---|---|---|
| A1 | **No fold head.** Delete `BitPredictor.folds`, `FOLD_SIZES`, `FOLD_WEIGHT`, the `folds` target block in `losses`, `ConditionedTokens.folds` | 1 head, 1 loss | Level: precision within ±.005, novel ±.008, found ±2 | Gain was the size of run-to-run spread; more prior-free weight hurt |
| A2 | **No isomer head.** Delete `BitPredictor.isomer`, `predict_isomer_bits`, `ConditionedTokens.isomer`, the isomer loss, `trainer.isomer_weight`, `bit_weights` and the weight part of `index_isomers` (keep `formula_groups` and `isomers` for rivals) | 1 head, 1 loss, a dataset table | Level (precision ±.005). If it drops beyond .01, C must cover discriminative-bit weighting, which C1 does by construction | Never isolated; the rank loss already emphasises discriminative bits |
| A3 = C1 | **Differentiable kNN prior replacing the bit contrast (and any remaining rank code).** `memory.search` also returns the gathered memory rows (`slots.gather(1, order)`). In `neighbour_prior`: `queries = self.memory.encode(precursor)` with no detach; search and `update` take `queries.detach()`; recompute `scores = (queries.unsqueeze(1) * self.memory.embeddings[rows].float()).sum(-1).masked_fill(found < 0, EXCLUDED_SCORE)` and pass them to `prior`. Votes use `scores.detach()`. Delete the rank loss, `rank_scores`, `spectrum_rank`, `candidate_rank`, `rank_scale`, `RANK_*`, `trainer.rank_weight`, `rank_fingerprints`/`isomer_fingerprints` in `collate`, `val/rank_isomer`. No other inference change | Rank towers, rank loss, rival sampling, scale parameter | If retrieval is the mechanism: prior-only precision ≥ champion's, top-64 precision ≥ .445, token BCE about .027, formula top-1 ≥ 90%, found 12-14% | Point 1; contrast2's equal isomer-head BCE; REALM-style training |
| A4 | **One pooled feature.** `predict_formula` reads the mean LN(precursor) feature (expose it as `tokens.features` from `BitPredictor.logits`) instead of `spectrum.summary()`; delete `SpectrumTokens.summary` | The second pooled vector; the mixer then serves only the decoder | Formula top-1 level within ±1.5. The formula NLL then also shapes the retrieval space, so votes may gain | contrast2's formula gain once the rank loss left the summary suggests the two competed there; the precursor token already carries precursor m/z and adduct context |
| C2 (fallback, only if C1 gives precision < .44) | Replace C1's BCE path with an explicit retrieval loss on the same differentiable scores: `KL(softmax(Tanimoto(y, f_j)/τ) ‖ softmax(40·s_j))` over the 32 neighbours, τ about .05 | Same removals as C1 | Stronger, bounded query gradient | Additive by one loss term, hence fallback |

Notes on order and interaction:

- A1 and A2 run on the rankless incumbent (hardrivals: bit contrast on the token head, no towers). Their weak evidence makes a combined A1+A2 run a reasonable
  saving: if it is level, both go; if not, split them.
- C1 then runs on the reduced code, so it tests whether C alone does the job of rank loss + isomer + folds.
- C1 removes the token-head contrast as well, so the token head goes back to plain BCE; compare against both
  hardrivals (13.3%, .421) and the rank-loss champion (13.1%, .450).
- If A2 shows the isomer head matters, rerun that removal on top of C1 before restoring it,
  since C1 supplies the same discriminative weighting.
- A4 last, as it touches the formula path the other steps don't.
- The queued hard-isomer and hard-detach runs answer a different question: how to keep a bit contrast without hurting
  the token head. If C1 works they become moot. If C1 fails, hard-isomer's two-head design is the fallback structure,
  minus folds and rank towers.
- `speccontrast`/`hard-spec` (SupCon between spectra of the same molecule on the precursor token) also target the
  retrieval space. But the memory excludes same-structure rows, so same-molecule positives do not train the
  cross-structure neighbourhoods the prior uses. C1's targets do.

## End state if all pass

- **Removed:** `isomer` and `folds` heads, `spectrum_rank`, `candidate_rank`, `rank_scale`, the rank, isomer, fold
  and contrast losses, rival sampling and bit weights in the dataset, `trainer.rank_weight` and
  `trainer.isomer_weight`, `SpectrumTokens.summary`, `ConditionedTokens.isomer`/`folds`.
- **Kept:** one linear bit head on the kNN prior, the kNN memory (now trained through its query), the formula head
  (on the same feature) with kNN votes, the fade, top-64 tokens.
- **Losses:** encoder-side BCE + formula NLL; decoder losses unchanged.

What must be kept regardless: the kNN prior and votes, plain unweighted BCE on the token head, and a discriminative
signal on the retrieval space (C1 supplies it).
