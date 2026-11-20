# Listwise ranker against the version 5 union logit (2026-11-16)

Does a small listwise neural ranker beat the version 5 union logit on the open-regime union lists (top 25 plus
the leader's same-formula members) of the [class-2 COCONUT refit](class2-coconut-refit.md)? Same inputs, folds,
weighting and held-out molecules; the logit is the shipped submission 15 recipe (`new | old matched`).

**Verdict: no-go.** The ranker ties the logit everywhere it has enough rows (validation COCONUT truths +0.0,
mined held out −0.4, E180 0.0) and loses 3.0 on the 30 novel undocumented COCONUT truths. The lists have room
(the truth is listed but not first in 24% of validation class-2 union rows), so the limit is what the 13
features say, not the linear form over them. A neural ranker is worth trying again only with new per-candidate
or per-peak inputs, not on these features.

## Setup

- **Rows.** `union-new.parquet` (4,486 lists, 2.75M candidates), the same filter as `refit_coconut_class2.py
  --stage fit` (class-3 truths outside the head dropped). Fitted on validation and mined fitting lists that hold
  the truth; validation and mined fitting lists scored out of fold (5 folds by structure as the refit); mined held
  out and E180 lists scored by the all-row fit. Visible test has no union rows. Rows outside the union keep the
  `new | old matched` rank. The logit refitted inside the same script reproduces `new` on every union row
  (largest difference 0.0).
- **Weighting.** `union_weights_of` with class 2 at 80% COCONUT, per list, in the listwise loss.
- **Sampled softmax.** Mined fitting lists carry the truth plus 150 sampled members; each sampled negative's
  offset log(others / sampled) is added to its logit in the softmax denominator, as in the logit fit. The same
  offset weights the list context: it is added to the attention-pooling logits, and list means, spreads and rank
  fractions count each candidate exp(offset) times, so a sampled list's context estimates the full list's.
- **Inputs per candidate** (40): the 13 union features (`score`, `unscored`, `prior`, GLACIER statistics, MIST,
  databases) standardised on the training candidates; their weighted z-scores within the list; their weighted
  fraction of the list ranked above the candidate; log list size.
- **Model** (19.5k parameters): MLP 40 → 64 → 64 (GELU); 4-head attention pooling over the list (one key per
  head, 16-d values) giving a 64-d list context; score MLP over [candidate, context] → 64 → 1, plus a linear skip
  over the 13 standardised features. Listwise softmax cross-entropy, AdamW lr 2e-3, weight decay 1e-4, cosine
  decay, 30 epochs, steps of about 200k candidates (whole lists), seed 0.
- **Epoch count** picked on an inner 10% structure split of fold 0's training lists (`--stage profile`): inner
  MRR .844 at 5 epochs, .870 at 10-30, .867 at 40; logit .859 on the same 245 lists.
- **Cost.** 2.2-2.7 s an epoch on 4 threads, whole run (6 fits plus 6 logit fits) 7.5 min, 5.4 GB peak RSS. A
  forward pass over all 2.75M candidates takes about a second (estimated from the epoch time), so it would fit
  the Kaggle predict step.

## Result

Final inference order, MRR@25, paired by molecule; sd is the bootstrap by structure of the gap.

| MRR@25 | logit (`new \| old matched`) | listwise | gap, points | sd |
|---|---|---|---|---|
| validation class 2, COCONUT (322) ↑ | .740 | .740 | +0.0 | 0.5 |
| validation class 2, novel COCONUT (137) ↑ | .665 | .664 | −0.1 | 1.0 |
| validation class 2, novel undocumented COCONUT (30) ↑ | .491 | .461 | −3.0 | 3.2 |
| validation class 2, not COCONUT (668) ↑ | .675 | .674 | −0.1 | 0.4 |
| validation class 1, novel (26) ↑ | .754 | .754 | 0.0 | 0.0 |
| validation class 3, novel (470) ↑ | .174 | .173 | −0.1 | 0.1 |
| validation COCONUT metric (.17/.45/.38) ↑ | .415 | .401 | −1.4 | 1.6 |
| validation board-like (.22/.325/.455) ↑ | .413 | .412 | −0.1 | 0.3 |
| validation union rows (1,487) ↑ | | | −0.1 | 0.2 |
| mined held out, COCONUT (512) ↑ | .768 | .764 | −0.4 | 0.4 |
| mined held out, novel (188) ↑ | .747 | .740 | −0.7 | 0.8 |
| E180 replay, class 2 (1,894) ↑ | .189 | .189 | 0.0 | 0.1 |
| visible test (238) ↑ | 1.000 | 1.000 | 0.0 | 0.0 |

Go bar (≥ +1.5 on validation COCONUT truths and on mined held out, visible kept, not-COCONUT within 1): missed on
both gains.

**Headroom under the logit**, union rows only:

| Union rows | lists | truth listed | truth first | truth 2-25 | MRR when listed | rows changed by listwise |
|---|---|---|---|---|---|---|
| validation class 2 | 737 | 96% | 70% | 24% | .799 | 103 |
| validation class 3 | 742 | 30% | 24% | 6% | .879 | 11 |
| mined held out | 319 | 99% | 85% | 14% | .905 | 41 |
| E180 | 425 | 84% | 66% | 13% | .846 | 31 |

- **Nonlinearity and list context buy nothing here.** The ranker changes the rank in 14% of validation class-2
  union lists and the changes cancel. On the inner split it led by +1 point, inside the noise of 245 lists.
- **The loss on novel undocumented COCONUT is noise-sized** (30 molecules, sd 3.2) but points the same way as
  the mined novel rows (−0.7), so there is no hidden gain on the rows the board weighs most.
- The ranking stage still leaves the truth at ranks 2-25 in a quarter of validation class-2 lists; closing that
  needs evidence the 13 features do not carry (per-peak matching, a spectrum-structure scorer such as the
  [FLARE scorer](../flare-scorer.md)), not a stronger combiner. FLARE itself was a no go on the version 5 rows
  (+.002 class-2 COCONUT against a +.04 bar; its spectrum-blind control ranks a third of truths first), so new
  evidence has to come from somewhere other than another learned spectrum-structure scorer over the same candidates.

## Commands

From the repository root, `CUDA_VISIBLE_DEVICES=`, 4 threads, `nice -n 19`,
`PYTHONPATH=outputs/experiments/class2-coconut/code:.`; `outputs/experiments/class2-coconut/listwise/guard.sh
<log> <args>` wraps these with the 6 GB RSS and 14 GB available-memory kill.

- `python -m scripts.adhoc.probe_listwise_ranker --stage profile --epochs 40` (inner split, 2 min;
  `--limit 400` for a timing check).
- `python -m scripts.adhoc.probe_listwise_ranker --stage run` (7.5 min): `listwise/rows.parquet` (per-row
  reciprocal ranks: `logit`, `listwise` and the refit's columns), `listwise/report.json`, `listwise/ranker.pt`
  (all-row fit, standardisation and config).
