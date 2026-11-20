# Gradient-boosted class-2 ranker (2026-11-16)

Build 2 of the [channel audit](../../../research/review/2026-11-15-channel-audit.md#build-order): a LightGBM open-regime
scorer over our 45 candidate features plus the public line's class-2 evidence features, replacing the linear + GELU
MLP 64 of the gated scorer. Fitted and judged on the [class-2 COCONUT refit](class2-coconut-refit.md) tables, with
the pool-row counterfactual of the [class-2 board gap](../../../research/review/2026-11-16-class2-board-gap.md) as the
decision set. CPU only; nothing submitted.

## Design

- **Rows.** The refit's tables: validation (4,248 rows, 2,016 molecules; 990 outside MassSpecGym train decide),
  mined COCONUT (4,157, 512 held out by structure), E180 replay and visible test as guards. Folds as the refit
  (validation 5-fold by structure, mined structures in their own folds, held out by the all-row fit).
- **Two worlds.** *Plain*: the tables as built. *Pool*: every class-2 truth of validation and mined rows takes the
  priors of a random pool row of its mass and COCONUT status and drawn database memberships, propagated through the
  pre-ranker list (it can leave the fingerprint list and the table), the scorer, the same-formula cap and the union
  (`probe_class2_pool_priors.py` rules, rebuilt on the tables). Every arm is fitted on the pool world and scored on both.
- **New per-candidate inputs** (`inference/boosted.py`): tuned fragment share (one-cut fragments weight 1, two-cut .6,
  linear intensity, 5 mDa, H −2..+3, up to 100 bonds); analogue sim⁶·Tanimoto (our analogue search is already
  polarity-matched, so this is the public polarity block's new term); own-structure shifted library similarity (the
  candidate's own reference in the analogue store, direct or precursor-shifted entropy, 0 when absent); log1p bank
  spectra of the candidate (evaluation bank for validation, full bank for the rest, 0 for class-2 and class-3 truths
  and for mined truths, as at inference).
- **Derived list features**: rank fraction and z of the main scores and the new inputs, minus-max of the new inputs,
  library × (1 − fingerprint rank), analogue × (1 − fingerprint rank), spectral × (1 − fingerprint rank), the library
  and analogue leaders' agreement with the fingerprint rank (per candidate and per list), library agreement × top
  library similarity, correlation of library similarity with fingerprint rank, log list size. 84 inputs in all.
- **Model.** LightGBM 4.6.0 (Kaggle v173), depth 6, 63 leaves, 500 rounds, lr .03, min leaf 80, L2 1, feature
  fraction .8, seed 0, with a listwise softmax objective with a null alternative (the conditional logit of
  `CandidateScorer`, so its score keeps the logit scale the version 3 leader and the union read). Class weights as
  the refit, class 2 at 80% COCONUT.
- **Arms.** `s15` submission 15 as shipped (out-of-fold scores of the refit; union logit fitted on plain rows);
  `s15_pool_union` the same scorer with the union refitted on pool rows; `mlp` the shipped MLP recipe refitted on pool
  rows; `gbdt_ours` LightGBM on our 45 features; `gbdt_all` LightGBM on all 84. Matched regime (best spectral cosine
  ≥ .90) keeps submission 15's linear scorer in every arm. The last three refit the union on pool rows.
- **Final order** as inference: open regime with GLACIER adducts reranked by the version 3 leader (shipped weights)
  and the version 5 union logit over the top 25 plus the leader formula's members. Heads, statistics, MIST cosines
  and members come from the refit's caches.

## Result: final order (2026-11-16 11:16)

Paired against `s15`, points; `pool` is the decision world (class-2 truths with pool-row priors), `plain` the tables as built. Report: `outputs/experiments/gbdt-class2/final-report.json`.

| Row | s15 (pool) | s15_pool_union | mlp | gbdt_ours | **gbdt_all** | gbdt_all, plain |
|---|---|---|---|---|---|---|
| validation class 2, 80% COCONUT ↑ | 0.577 | +2.3 | +5.0 | +2.7 | **+8.8** | -1.2 |
| validation class 2, novel ↑ | 0.486 | +1.3 | +2.6 | +3.1 | **+9.1** | -1.6 |
| validation class 2, novel undocumented COCONUT ↑ | 0.406 | +1.0 | +0.8 | -1.0 | **+0.7** | -5.7 |
| mined held out ↑ | 0.599 | +2.6 | +5.1 | +6.1 | **+10.1** | -1.9 |
| mined held out, novel ↑ | 0.564 | +2.6 | +5.1 | +5.3 | **+12.6** | -1.8 |
| validation class 1, novel ↑ | 0.754 | +0.0 | +0.0 | +0.0 | **+0.0** | +0.0 |
| validation class 3, novel ↑ | 0.173 | -0.1 | -0.1 | -0.6 | **-0.7** | -0.7 |
| E180 class 2 ↑ | 0.190 | +0.0 | -0.2 | -0.1 | **-0.2** | -0.2 |
| visible test ↑ | 1.000 | +0.0 | +0.0 | +0.0 | **+0.0** | +0.0 |

- The new public-line inputs carry the gain: `gbdt_ours` is at the MLP's level, `gbdt_all` adds about 6 points on pool rows.
- Cost on library-prior truths 1-2 points; class 1 and the visible test unchanged; class 3 −.7.
- Leader lock on library similarity ≥ .9 instead of encoder kNN cosine ≥ .90 (`gate-report.json`): undocumented class 2 .564 → .562, no gain; not pursued.
- Shippable weights (export stage, fitted on validation and mined fitting rows of the pool world, held-out mined rows never fitted): `outputs/experiments/gbdt-class2/weights/gbdt-all/` (`scorer.json` with the matched-regime linear scorer of submission 15 and the LightGBM open scorer, `rerank.json` with the union refitted on pool rows); top inputs by gain in `importance-gbdt-all.json` (fingerprint reciprocal, shifted library z, strong analogue z, de novo share, COCONUT, ...).
- Not done: the union-member GBDT and priors-out variant ([public gap ranking](../../../research/review/2026-11-16-public-gap-ranking.md) gap 1, second half); Kaggle inference wiring of `inference/boosted.py` (the four extras at predict time and the boosted open scorer).

## Submission 17 bundle (built 2026-11-16 12:10)

`outputs/kaggle/glacier-rerank-v12/dataset` → `claverru/casmi-glacier-v12`. Submission 16's kernel with this GLACIER
dataset in place of v10; everything else unchanged (joint `casmi-joint-novo-v4`, gated bundle, pool, retrieval).

- **What changes against v10.** `scorer.json`: matched regime of submission 15 (linear), open regime the `gbdt_all`
  LightGBM. `rerank.json`: version 3 leader weights unchanged, union weights refitted on the boosted scores. Code:
  `inference/boosted.py` (new); `inference/pipeline.py` is submission 13's plain pipeline plus, per candidate, the tuned
  fragment share (same worker pool as `explained`), labelled structure ids, the analogue ids, and the bank's spectra
  count per structure; `scripts/pipeline/predict.py` scores with `BoostedScorer` (the 45 features plus the four
  extras). v10's speed-overlay `analogues.py` and `retrieval.py` are removed, so the bundle's plain copies load.
- **Notebook change.** Drop the cell that writes the plain `analogues.py`, `retrieval.py` and `pipeline.py` (the first
  two equal the bundle's; `pipeline.py` must stay v12's). Keep the GLACIER featurization overwrite. LightGBM 4.6.0 is
  in the Kaggle v173 image.
- **Local check** (3090, kernel code set: bundle code then v12 code, 50 pseudo-hidden molecules with 6-16 spectra,
  `outputs/kaggle/pseudo-hidden-diagnostic`, de novo lists of its GPU run): v12 predict 117 s and 10.1 GB peak RSS
  against v10's 107 s and 10.1 GB; MRR .94 against .93 (one E180 class-2 molecule rank 2 → 1); top-1 identical on
  48 of 50, lists identical on 46. Outputs in the session scratchpad (`v12-check`, `v10-check`).
- **Expected effect** [est.]: class 2 +9 to +10 points on pool-row truths, −1 to −2 on library-prior truths, class 1
  and the visible test unchanged; about +.03 to +.045 on the board if the pool-row counterfactual describes the hidden
  class 2, about −.005 if hidden truths are documented library molecules. Novel undocumented COCONUT, the most
  board-like 30 rows, moved only +.7.

## Union-member GBDT (2026-11-16 12:55): small, not worth a submission alone

Stages `ufeatures` (evidence of the 13 union inputs plus the head evidence for the top 100 members per row by an
evidence-only prefilter logit, 442k candidates) and `ufit` (LightGBM over head plus members, 5-fold by structure,
fitted on pool-row truths). Report `outputs/experiments/gbdt-class2/union-gbdt-report-gbdt_all.json`. Points ± SE
against the `gbdt_all` final order:

| Variant | pool 80/20 ↑ | pool novel ↑ | pool mined held out ↑ | class 1 novel (26) ↑ | plain 80/20 ↑ | plain mined held out ↑ |
|---|---|---|---|---|---|---|
| union logit refit | +0.0 | +0.1 | +0.1 | 0 | −0.6 | −0.3 |
| union GBDT, priors in | +2.4 ± 0.8 | +3.4 ± 0.9 | +0.5 ± 0.5 | −5.6 ± 3.7 | −1.2 | −3.8 |
| union GBDT, priors out + additive prior (.11) | +2.0 | +3.3 | +0.4 | −5.6 | −1.7 | −3.3 |
| union GBDT, priors out | +1.3 | +2.9 | +0.5 | −7.0 | −4.2 | −4.2 |
| priors in, spectral leader kept | +1.4 ± 0.7 | +3.1 ± 0.9 | +0.2 ± 0.5 | 0.0 | −2.1 | −3.9 |
| priors out + prior, spectral leader kept | +1.1 | +3.0 | +0.2 | 0.0 | −2.4 | −3.4 |

- The union GBDT reorders open-regime class-1 lists whose leader is a spectral match; keeping the union-logit order
  where its leader is in the spectral list removes that cost.
- With the class-1 protection the gain is +1 to +3 points on validation pool rows and +0.2 on held-out mined rows,
  at −2 to −4 points on library-prior truths: about +.005 board at best. The head GBDT's union refit already carries
  most of what member evidence adds.
- Analogue variants (depth 200, one reference per structure, both) are level too ([analogue variants](analogue-variants.md)).

## Merged-64 MIST cosines as GBDT inputs (2026-11-16 13:40): mixed, not kept

`scripts/adhoc/probe_gbdt_mist.py`: MIST and blend cosines of every scorer-table candidate (1.25M, merged-64 MIST,
`outputs/experiments/gbdt-class2/table-mist.parquet`) plus their within-list rank, z and gap as 8 more inputs.
Scorer order, pool world, `gbdt_mist` against `gbdt_all`: class 2 80/20 −0.9, COCONUT truths −1.7, novel +1.7,
not-COCONUT +2.0, mined held out +0.4, class 1 +2.0, class 3 +1.6, E180 +1.2 points; plain world COCONUT −2.5.
The second fingerprint family helps non-COCONUT truths and costs COCONUT ones, the board's majority; not kept.

## Learning curve (2026-11-16 13:55): flat, more fitting rows will not help

`scripts/adhoc/probe_gbdt_curve.py`: `gbdt_all` refitted on a seeded 100% / 50% / 25% of the fitting structures
(validation and mined fitting rows), read on the same held-out folds at scorer order, pool world, against `s15`:
class 2 80/20 +10.5 / +9.5 / +10.0, novel +13.1 / +11.3 / +11.0, mined held out +11.1 / +11.5 / +10.6, mined held out
novel +13.7 / +13.1 / +11.9 points. The gain is already there at a quarter of the rows, so mining more pool-row
molecules is not a lever for this scorer. The most board-like rows (novel undocumented COCONUT, 30) stay at +1.5
to +1.9 in every arm.

## Version 3 leader refitted on pool-row truths (2026-11-16 14:20): no change

`scripts/adhoc/probe_gbdt_leader.py`: leader weights fitted on the head rows of the pool-world `gbdt_all` unions
(validation and mined fitting rows, 80% COCONUT): score .69 (shipped .69), entropy 4.84 (8.86), cosine 2.90 (2.88),
predicted matched 1.66 (2.55), measured explained .79 (1.51), strong absent −3.32 (−2.40). Union and final order
rerun with them: `gbdt_all` pool 80/20 .665 (+8.9 against s15, +8.8 with the shipped leader), mined held out .699
(+10.0, +10.1): the leader is not where the remaining loss sits.

## After submission 17: plain-fit GBDT with MIST cosines (2026-11-16 15:20)

Submission 17 (.398, −.011 against 16) refuted the pool-row decision world ([class-2 board gap](../../../research/review/2026-11-16-class2-board-gap.md#board-test-of-the-pool-row-counterfactual-2026-11-16-1440-refuted)).
Decisions now use the plain world in the final order and the board-like metric (novel undocumented class 2 with
class 1 and class 3 novel at board weights .17/.45/.38). On that metric 17's scorer read −.003 in the final order.

`scripts/adhoc/probe_gbdt_plain.py` (scorer order) and `probe_gbdt_plain_final.py` (fill, union, final order),
GBDT fitted on plain rows, union refitted on plain rows. Final order, plain world, against s15:

| Arm | board-like class 2 (359) | board-like metric | 80/20 | mined held out | mined held out, novel | class 3 novel |
|---|---|---|---|---|---|---|
| s15 | .519 | .444 | .726 | .768 | .744 | .173 |
| gbdt_plain | +2.2 ± 1.1 | .456 | +0.5 | +1.5 | +3.4 | +0.2 |
| gbdt_plain_mist (+ merged-64 MIST cosines, rank, z, gap) | **+6.7 ± 1.3** | **.480** | +1.7 | +2.7 | +4.6 | +0.8 |

Class 1, the visible test and E180 hold. Novel undocumented COCONUT (30 rows) −2.7 ± 3.3. Pool-world reads are
level. Candidate for submission 18 (bundle v13).
