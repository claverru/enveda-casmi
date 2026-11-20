# ICEBERG submissions (2026-11-19)

Three approved submissions on submission 19's fast base (`outputs/kaggle/submission-base-fast`: joint v4, GLACIER v14
scorer, union and gate unchanged) with the fine-tuned ICEBERG
([intensity fine-tune](../../research/encoder/forward-models.md#iceberg-intensity-fine-tune-2026-11-19)) switched on as
rule 6. They differ only in when ICEBERG may move rank 1. Order set by Research: agreement, confidence, frozen.
Files in `outputs/kaggle/submission-glacier-iceberg-ft/` ([registry](../../data/registry.md)).

## Term

Rule 6's scope ([Rule 6](../../research/encoder/forward-models.md#rule-6)): open-regime molecules (best spectral cosine
below .90) with an [M+H]+ spectrum, the row's instrument class (QTOF for timsTOF, Orbitrap otherwise), nearest of 20
and 40 eV, the top 25 of the final order (GLACIER's fused list, or the same-formula union order), no new candidates.

The raw term (`iceberg_share` × GLACIER entropy weight × ICEBERG entropy) is replaced by the z form of Main's blend:
`(w / (1 − w)) × GLACIER entropy weight × sd_G × z_I`, with w = `iceberg_share` = .3:

- **z_I:** ICEBERG entropy similarity z-scored over the top-25 candidates ICEBERG scored. It is 0 for a structure it
  cannot featurize, which is any structure whose predicted spectra are empty.
- **sd_G:** the standard deviation over the same candidates of GLACIER's entropy statistic, column 0 of the
  statistics matrix that `fused()` and the union use.
- This reproduces the order of (1 − w)·z_GLACIER + w·z_ICEBERG on the GLACIER part of the score. On [M+H]+ isomer RR
  that is +.021, and +.032 on novel molecules (Main's measurement).

| Version | Notebook | Rank 1 |
|---|---|---|
| agreement | `claverru/casmi-inference-iceberg-agreement` | confidence guard; when the leader is not pinned, it may change only if the new leader is also first among the top 25 by GLACIER entropy alone, otherwise ranks 2-25 are reordered |
| confidence | `claverru/casmi-inference-iceberg-confidence` | stays when its softmax probability under the ordering score is at least .5 (`iceberg_confident` .5); otherwise all 25 are reordered |
| frozen | `claverru/casmi-inference-iceberg-frozen` | never moves (`iceberg_confident` 0) |

Settings are merged into the GLACIER mount's `rerank.json` by each notebook: `iceberg_share`, `iceberg_confident`,
`iceberg_agreement`, `iceberg_batch` 8. Each reorder call prints `iceberg {molecules, top1_changed,
positions_changed}`.

## Checks

`claverru/casmi-iceberg-check-pseudo` runs on `casmi-pseudo-hidden-rerank` (389 of 400 molecules reranked) in one
session: one joint de novo pass, then five predicts. The sides are base, emptied (share 0), confidence, agreement and
frozen. ICEBERG spectra are cached on disk across sides through a check-only wrapper, so the emptied side carries the
ICEBERG cost. Breakage checks only:

- emptied identical to base on all 400;
- frozen with no rank-1 changes, and agreement at or below confidence;
- visible test .998 on each commit run;
- ICEBERG cost within the 9 h limit (submission 14's step added about 25 min);
- `ForwardReranker.load` warm-up passes on the T4.

## Results

| Version | Submission | Public | vs 19 (.431) |
|---|---|---|---|
| agreement | 28 | .434 | +.003 |
| confidence | 29 | **.442** | +.011 |
| frozen | 30 | .434 | +.003 |

ICEBERG helps on the board, and most of it comes from letting it move rank 1 under the .5 confidence guard;
the GLACIER-agreement rule blocks those moves and scores as frozen.

Stand-in check (`casmi-pseudo-hidden-rerank`, 400 molecules; ICEBERG scored 189 of them):

| Side | Rank-1 changes | Positions changed | MRR all | tims_ | e180_ | Predict | RAM peak |
|---|---|---|---|---|---|---|---|
| base | - | - | .738 | .956 | .596 | 2,999 s | 18.3 GiB |
| emptied | 0 | 4 (one list) | .738 | .956 | .596 | 3,215 s | 18.4 GiB |
| agreement | 2 | 2,287 | .742 | .956 | .601 | 2,965 s | 18.0 GiB |
| confidence | 5 | 2,294 | .742 | .956 | .601 | 2,983 s | 17.8 GiB |
| frozen | 0 | 2,283 | .739 | .956 | .597 | 2,825 s | 18.2 GiB |

- **Emptied against base:** 399 of 400 lists identical. The one difference is `e180_e_1517` at ranks 15–18, which ICEBERG did not touch (its own count is 0), so it is a near-tie order outside the term.
- **Expected rank-1 changes:** frozen has 0, and agreement (2) is at or below confidence (5).
- **ICEBERG cost:** about 3.6 min. The emptied side computed the spectra uncached and took 216 s more than base; later sides read the cache.
- **Stand-in against the board:** the stand-in matches the board's order. Agreement and confidence tie at .742 there because the 3 extra rank-1 changes in confidence do not move the MRR; on the board confidence is higher.

## Ten-adduct setups with the generator fine-tune (2026-11-20)

Three approved submissions with the generator-plus-intensity fine-tuned ICEBERG
([generator fine-tune](../../ongoing/iceberg-generator-finetune.md); `casmi-iceberg-finetuned` v3) on all ten test
adducts, as designed in the [setups review](../../research/review/2026-11-20-iceberg-submission-setups.md). GLACIER
stays on its four adducts; ICEBERG reads its own query list, and molecules without GLACIER spectra use ICEBERG's own
spread. Notebooks `claverru/casmi-inference-iceberg-gen-{ten,ten-share5,ten-statistics}`, built by
`outputs/kaggle/submission-glacier-iceberg-ft/make_notebooks.py`. No Kaggle stand-in check, because of the GPU-quota
rule. Instead, a local CPU check: on [M+H]+ alone the new channel reproduces submission 29's lists exactly, and ten
adducts, the no-GLACIER path and both forms ran on 7 stand-in molecules.

| Setup | Submission | Change from submission 29 | Public ↑ | vs 29 (.442) | Scoring |
|---|---|---|---|---|---|
| 1 | 32 | new ICEBERG, ten adducts | .438 | −.004 | 99 min |
| 2 | 33 | setup 1 with `iceberg_share` .5 | **.449** | **+.007** | 107 min |
| 3 | 34 | setup 1 with five statistics through GLACIER's weights, no rank-1 lock | .444 | +.002 | 103 min |

- **Dose wins.** At sub 29's share, the new ICEBERG on ten adducts is slightly below submission 29. Raising its
  share to .5 behind the same lock gives the best score so far. Removing the lock and adding the five statistics
  lands in between.
- Every commit run scored .998 on the visible test, where ICEBERG reached no molecule. The runs took 16-18 min, with
  predict at 481-498 s and RAM peaks of 16.8-17.2 GiB.
