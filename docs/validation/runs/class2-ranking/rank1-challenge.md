# Rank-1 challenge judge (2026-11-16)

Can a gated pairwise judge, the idea of heliosli's M5 ([public notebooks](../../../research/public-notebooks.md#heliosli-494-new-public-dataset-read-2026-11-16)),
fix the class-2 loss inside the top 25 that the [class-2 board gap](../../../research/review/2026-11-16-class2-board-gap.md)
found? The judge compares rank 1 with each challenger at ranks 2..K of the submission-15 union order, using
per-candidate evidence. It is judged on the pool-row counterfactual. CPU only, saved tables, nothing trained on GPU,
nothing submitted. Code: `src/enveda_casmi/inference/challenge.py` and `scripts/adhoc/probe_rank1_challenge.py`, removed
with the old stack's judge on 2026-11-24 (in git history). Outputs:
`outputs/experiments/rank1-challenge/`.

**Verdict: keep under [accepting a change](../../validation-protocol.md#accepting-a-change), but it is
mostly the prior lever again, not new isomer evidence.**

- On the submission-15 order, the judge gains **+2.7 points (SE .9)** on validation class 2 at 80/20, **+2.8 (1.3)**
  on novel rows and **+2.9 (.8)** on held-out mined rows.
- Class 1 holds (.944 → .944, no swaps) and the visible test is untouched.
- It does not read the forward-model evidence. The union logit's own inputs give the same gain (+2.4 to +3.1).
  GLACIER, MIST, the fragment scorer and FLARE add at most about a point, and evidence alone is noise-level (+0.6, SE .5).
- What it learns is the pool-row prior correction: a judge with priors loses 5-7 points on plain library-prior
  truths.
- On top of the union refitted on pool-row truths (the board gap's first build), it still adds +2.4 on
  validation but only +1.0 (SE .7) on held-out mined rows.
- No GPU job is proposed. More forward-model evidence (ICEBERG for the challengers) is unlikely to help, because
  GLACIER, the fragment scorer and FLARE already add next to nothing beyond the union logit.

## Setup

- **Lists.** These are the open-regime union lists of `outputs/experiments/class2-coconut/union-new.parquet`:
  validation class 1/2/3 eligible, mined class 2. The base order is the union logit with submission 15's
  `union_weights` (`weights/submission-15/rerank.json`). Pool-row truths get the counterfactual union inputs of
  `probe_class2_pool_priors.py` (its `counterfactual()`, `--arm new`), and truths that the counterfactual loses
  are removed. Reconstruction against that probe: largest gap 0.0 on 3,307 rows, for both arms. Rows without a
  union keep the probe's value. The judge only acts in the open regime, so matched-regime lists (spectral cosine
  ≥ .90, the version 3 rule) are never touched.
- **Spectral-list rank 1 is never challenged.** Locally, a spectral-list rank 1 is the truth in 11 of 12
  open-regime class-1 lists and in 0 of 737 class-2 lists. A judge fitted on class 2 therefore swapped 8 of the
  12 class-1 lists (.944 → .61). On the board such lists are mostly class 1 [est.: .17 × .26 open × .92 against
  .45 × .74 × .05], so these lists are left alone. The rule costs about 1.6 points of the class-2 gain.
- **Per-candidate evidence**, as challenger minus rank 1, in groups:
  - `order`: union value, scorer score, unscored;
  - `flags`: in the spectral list, spectral cosine;
  - `priors`: pre-ranker prior, ChEBI, PubChemLite, annotations, COCONUT;
  - `glacier`: the 5 statistics;
  - `mist`: shipped `mist_cosine`, `blend_cosine`;
  - `merged`: merged-64 MIST cosines (`class2-merged-mist/union-new.parquet`);
  - `fragment`: fragment-grounded scorer, validation only;
  - `flare`: FLARE, validation only.

  Fragment and FLARE carry a missing flag. COCONUT comes from the scorer tables, then from the member cache: 98.5%
  of non-truth and 100% of truth candidates in the top 10.
- **Gate features**, per list: margin of rank 1 over rank 2, best spectral cosine, rank-1 COCONUT, log list size,
  and the share of the top 25 with rank 1's formula. Per pair: the challenger's place and whether it shares rank
  1's formula.
- **Fit.** Pairs are labelled "challenger is the truth" (1) against "rank 1 is the truth" (0) over ranks 2..10.
  The model is a logistic (Newton, L2 .01) or a GBDT (LightGBM: 7 leaves, 150 rounds, learning rate .05).
  - Rows: class-2 pool-row lists only, class 2 weighted 80% COCONUT, each list's weight split over its pairs.
  - Folds: validation plus mined fitting lists, 5-fold by structure (the refit's folds). The 1,478 mined lists
    with sampled members are left out, since their order is not the full list's.
  - Validation is scored out of fold, and mined held-out lists by the all-row fit. They are never fitted.
- **Decision.** Inside each training split, an inner 4-fold out-of-fold pass picks τ (.30-.95, or never) and K
  (2, 3, 4, 5, 7, 10) to maximise weighted MRR. The challenger with the highest probability above τ either swaps
  to rank 1 (the old rank 1 goes to rank 2) or is inserted at rank 2. On ties, the higher τ and smaller K win.
  The chosen values are τ ≈ .80-.875 and K = 7-10 for swap, and τ ≈ .3-.6 for insert.
- **Metrics.** Paired differences in MRR points, with standard errors clustered by structure.
  - Decision metric: pool-row validation class 2 at 80% COCONUT, all 990 eligible rows (rows outside the union are
    unchanged), its novel rows, and the 512 held-out mined rows.
  - Plain metrics: the same judge applied to shipped truths.
  - Guards: validation class-1 union rows (12) and class-3 union rows (742). The visible test has no union rows.
  - Fragment and FLARE configurations are fitted on validation only. Their held-out mined reads have those
    features missing, so they are not comparable.

## Results on the submission-15 order

Swap mode unless noted. Differences in points (SE). Swaps are counted right / wrong / neutral (neither rank 1 nor
the challenger is the truth) on validation class 2 (737 union lists) and held-out mined rows (319).

| Judge, evidence | Pool-row validation 80/20 ↑ | Pool-row novel 80/20 ↑ | Pool-row mined held out ↑ | Swaps validation | Swaps mined | Class 3 ↑ | Plain validation 80/20 ↑ | Plain mined ↑ |
|---|---|---|---|---|---|---|---|---|
| logistic, inference set (order, flags, priors, GLACIER, MIST, merged) | +2.69 (.88) | +2.83 (1.32) | +2.92 (.82) | 79 / 26 / 90 | 38 / 15 / 34 | −.60 | −6.38 (.90) | −4.79 |
| GBDT, inference set | +2.99 (.96) | +2.09 (1.24) | +3.19 (.76) | 85 / 31 / 107 | 35 / 9 / 34 | −.43 | −4.97 (.84) | −4.24 |
| logistic, inference set, insert at rank 2 | +.67 (.19) | +.67 (.26) | +.84 (.21) | 119 / 184 / 184 | 47 / 60 / 42 | .00 | −.07 (.15) | −.16 |
| logistic, shipped MIST only | +2.67 (.80) | +2.43 (1.21) | +2.83 (.81) | 67 / 27 / 99 | 37 / 15 / 31 | −1.10 | −6.68 | −5.18 |
| logistic, inference set without priors | +1.91 (.80) | +2.67 (1.11) | +1.51 (.78) | 87 / 37 / 106 | 29 / 19 / 31 | −.15 | −2.21 (.65) | −1.23 |
| GBDT, inference set without priors | +.18 (.80) | −1.06 (1.25) | +.89 (.80) | 66 / 41 / 109 | 27 / 22 / 38 | −.19 | −2.74 | −2.26 |
| logistic, evidence only (flags, GLACIER, MIST, merged) | +.64 (.50) | +.26 (.86) | +.41 (.52) | 57 / 23 / 83 | 12 / 9 / 17 | +.30 | −1.19 | −.20 |
| logistic, union logit inputs only (order, flags, priors) | +2.40 (.76) | +2.34 (1.17) | +2.82 (.82) | 58 / 30 / 108 | 37 / 15 / 34 | −1.23 | −7.45 | −5.16 |
| GBDT, union logit inputs only | +3.08 (.80) | +2.69 (1.05) | +2.95 (.76) | 68 / 18 / 77 | 33 / 9 / 35 | −.88 | −4.52 | −4.74 |
| logistic, inference set, validation fit | +3.42 (1.00) | +2.84 (1.39) | +2.48 (.81) | 96 / 38 / 117 | 37 / 17 / 28 | −.14 | −5.03 | −2.83 |
| logistic, full set (+ fragment, FLARE), validation fit | +3.79 (.95) | +3.16 (1.33) | (+2.31) | 97 / 32 / 93 | | −.11 | −3.81 (.85) | |
| GBDT, full set, validation fit | +2.66 (.88) | +1.20 (1.13) | (+2.41) | 89 / 43 / 113 | | −1.25 | −2.95 | |

- Class 1 is .944 → .944 for the inference-set and full-set logistic swap judges (no swaps). Some others go to
  .938, through one move.
- The validation levels for the pool-row 80/20 mix are 57.1 before and 59.8 after (logistic, inference set).

**Ablation** (validation fit, full set, logistic swap): the pool-row validation 80/20 gain when each group is
removed, against +3.79 with everything.

| Removed | Pool-row validation 80/20 ↑ | Novel ↑ | Plain validation ↑ |
|---|---|---|---|
| nothing | +3.79 (.95) | +3.16 | −3.81 |
| GLACIER | +3.48 (1.01) | +2.17 | −4.53 |
| shipped MIST | +3.44 (.94) | +3.06 | −4.02 |
| merged MIST | +2.23 (.85) | +2.91 | −4.72 |
| fragment scorer | +3.47 (.92) | +2.87 | −4.74 |
| FLARE | +3.01 (.91) | +3.52 | −3.92 |
| fragment and FLARE (inference set, validation fit) | +3.42 (1.00) | +2.84 | −5.03 |

- **Priors and the union logit's own inputs carry the judge.** On the novel rows, GLACIER, MIST, the fragment scorer
  and FLARE each move it by under a point (single-group removals from −1.6 to +.4). Merged MIST is the largest
  single piece (−1.6 points when removed); fragment and FLARE together give +.4.
- **The plain-truth loss is the price of the priors.** Without priors the plain loss shrinks from −6.4 to −2.2,
  and the pool-row gain drops from +2.7 to +1.9 (validation) and from +2.9 to +1.5 (held out). Insert mode is
  plain-neutral but gains under a point.

## Results on top of the union refitted on pool-row truths

`--order refitted`: the base order is the union logit refitted 5-fold on pool-row truths, which is the board gap's
first build (`union_fit`, class 2 at 80% COCONUT, held-out mined rows scored by the all-row fit). The refit alone
moves pool-row validation 80/20 from 57.1 to 59.0 and class 1 from .944 to .917; the judge leaves class 1 at .917.
"Total" is the refit plus the judge against the submission-15 order.

| Judge | Judge gain, validation 80/20 ↑ | Novel ↑ | Mined held out ↑ | Total validation ↑ | Total mined ↑ | Plain judge gain ↑ | Plain total ↑ |
|---|---|---|---|---|---|---|---|
| logistic, inference set | +2.40 (.82) | +2.74 (1.33) | +1.04 (.68) | +4.25 (.99) | +3.60 | −4.55 (.84) | −6.91 |
| GBDT, inference set | +2.45 (.96) | +2.48 (1.49) | +1.25 (.76) | +4.30 (1.11) | +3.81 | −4.11 | −6.47 |
| logistic, without priors | +1.75 (.55) | +2.85 (.97) | +.39 (.44) | +3.60 (.86) | +2.95 | +.09 (.43) | −2.28 |
| logistic, evidence only | +.64 (.40) | +.76 (.79) | +.03 (.41) | +2.49 (.83) | +2.59 | −.30 | −2.67 |
| GBDT, full set, validation fit | +2.86 (.72) | +3.00 (1.14) | (+.69) | +4.71 (.99) | | −1.18 | −3.55 |

- **On held-out mined rows the judge adds about +1 over the refit, against +2.4 on validation.** Its prior
  correction overlaps the refit's.
- The evidence-only and no-prior judges add nothing on held-out mined rows (+.0 to +.4).

## Submission 17 bundle

Approved by the user on 2026-11-16: the pool-row union refit plus the logistic judge without priors, swap mode,
with the spectral-list rule. Built locally on CPU; not uploaded, not submitted. The Submission session uploads and
submits it after submission 16's score is in.

**The judge uses shipped MIST only.** The approved judge was measured with merged-MIST cosines, which v10 does not
compute (its `mist.pt` is the shipped fine-tune). The shipped judge therefore drops the `merged` group: its groups
are order, flags, GLACIER and MIST.

### What changed against v10

| File | Change |
|---|---|
| `rerank.json` | `union_weights` refitted on all validation and mined fitting rows, with pool-row class-2 truths and class 2 at 80% COCONUT (`submission-17/union-weights.json`; mined held-out rows not fitted). It moves weight off the database priors: ChEBI 1.28 → −.40, PubChemLite .36 → −1.55, prior .053 → −.039, MIST cosine −.67 → 1.39. |
| `judge.json` (new) | `RankOneJudge`: logistic over 19 challenger-minus-rank-1 and gate features, swap, τ .875, K 10 (the cross-fit's all-row choice). Fitted on all fitting rows on top of the refitted union. |
| `code/enveda_casmi/inference/challenge.py` (new) | The judge, the pair features, `challenged_list`. |
| `code/enveda_casmi/inference/forward_rerank.py` | `ForwardReranker` loads `judge.json`. `unions()` returns per-candidate flags (`in_spectral`, `spectral_cosine` and COCONUT from the candidate table, or 0 / 0 / the pool flag for members outside it). `reordered()` calls `challenged()` right after the union order. Rule 6 (ICEBERG) stays absent. |
| `code/enveda_casmi/inference/formula_pool.py` | `members()` returns (smiles, key, prior, COCONUT flag). |
| `manifest.json` | Rule version 7, `rerank_sha256`, `judge_sha256`, the weight sources. The top-level `scorer_sha256` is corrected to the shipped `scorer.json`; v10's held v8's hash. |

Everything else is hard links of v10. The same change is mirrored into `src`
(`challenge.py`, `forward_rerank.py` before its ICEBERG channel, `formula_pool.py`), so `src`'s `ForwardReranker`
now needs a `judge.json` in its GLACIER folder. In `src`, the ICEBERG channel then receives `union_scores[order]`
in the judged order, which is no longer sorted. That path is not shipped and not checked.

### Checks (CPU)

- **(a) Bundle against probe.** `scripts/adhoc/check_rank1_bundle.py` runs the bundle's real
  `ForwardReranker.reordered` on 30 validation class-2 union lists: 15 that the offline judge swaps and 15 it
  leaves alone.
  - It uses the kernel code set: bundle code, then v11 code, then the notebook's `PLAIN` and `features.py`
    overwrites.
  - It uses the real formula pool, database members, candidate tables and scorer scores. GLACIER statistics and
    MIST cosines are looked up from the saved union table.
  - Result: the top 25 is the same in 30 of 30 lists. The 15 swapped lists all differ from the order without the
    judge. The union value matches the probe with a gap of 0.0 on every dumped list.
- **(b) Visible test.** It is unchanged by construction.
  - All 238 identified visible molecules have a best spectral cosine ≥ .957, and all 400 were strong matches in
    every GLACIER submission so far.
  - So `reranks()` is false for them, `reordered()` returns the scorer order before any union, and the judge
    never runs.
  - `scorer.json` is the same file as v10's.
  - Visible MRR stays 1.000. A full CPU predict was not run (pool and encoder exceed the CPU-session limits). The
    Submission session should confirm the visible lists or MRR in the kernel output.
- **(c) Cost.**
  - Judge step: 9.9 ms per open-regime union list (maximum 11.9 ms), single CPU thread, including formula keys of
    the head.
  - Memory: no new arrays beyond one small polars frame per list. The check's 5.0 GB peak is the formula pool and
    candidate tables, the same as v10.

### Expected effects (local, final weights; held-out mined rows never fitted)

| Read | Union refit + judge against submission 15 | Judge alone on top of the refit |
|---|---|---|
| pool-row validation class 2, 80/20 ↑ | +2.96 (SE .83) | +1.12 (.42) |
| pool-row novel 80/20 ↑ | | +2.39 (.72) |
| pool-row held-out mined ↑ | +3.03 | +.47 (.28) |
| plain (library-prior) validation 80/20 ↑ | −2.48 | −.12 (.25) |
| plain held-out mined ↑ | | −.10 |
| class 1 (12 open-regime union rows) | .944 → .917 (refit) | .917 → .917 (no swaps) |
| class 3 union rows ↑ | | −.23 |

- **Swaps.** On validation class 2: 48 right, 22 wrong, 79 neutral. On held-out mined rows: 5 right, 1 wrong,
  3 neutral.
- **Expected board effect.** Up where board class-2 truths look like pool rows, down for documented library-prior
  truths. Class 1 and the visible test are unchanged by the judge; the refit itself costs one of 12 open-regime
  class-1 lists locally.

## Reproduce

From the repository root, CPU, 4 threads, `nice -n 19`. Use the refit code copy with `challenge.py` placed into it:
`outputs/experiments/rank1-challenge/code` (copy `src/enveda_casmi/inference/challenge.py` into
`code/enveda_casmi/inference/` after changing it). Each run takes about 65 s, peak 4-5 GB.

```bash
export PYTHONPATH=outputs/experiments/rank1-challenge/code:. CUDA_VISIBLE_DEVICES= POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4
nice -n 19 .venv/bin/python -m scripts.adhoc.probe_rank1_challenge > outputs/experiments/rank1-challenge/run.log
nice -n 19 .venv/bin/python -m scripts.adhoc.probe_rank1_challenge --order refitted --output outputs/experiments/rank1-challenge/refitted > outputs/experiments/rank1-challenge/refitted.log
```

Submission 17 weights: `--order refitted --output outputs/experiments/rank1-challenge/submission-17 --configs
'["inference - priors, shipped MIST only"]' --kinds '["logistic"]' --modes '["swap"]' --dump`. Then, with the
kernel code set first on `PYTHONPATH`, run `.venv/bin/python scripts/adhoc/check_rank1_bundle.py`.

Outputs: `report.json` (every configuration, kind and mode: τ and K by fold, pool-row and plain summaries,
coefficients of the logistic swap judges), `rows.parquet` (per row and arm: chosen challenger, truth place before
and after), and `judge-<configuration>.json` (all-row logistic swap judges, `RankOneJudge.load`).
