# Board-like validation metric

Adopted 2026-11-12 as the main validation metric for the inference (candidate lists and scorer), replacing the full
class-weighted validation MRR@25. It is the only local measure that matched the first public leaderboard score.

## Definition

`board_like_mrr` in `src/enveda_casmi/evaluation/metrics.py`, on the per-row reciprocal ranks of the validation
candidate tables (`scripts/adhoc/probe_candidate_tables.py`, molecule × simulated class):

- keep only **novel** molecules (no close relative in the training structures, the tables' `novel` flag);
- in simulated class 2, keep only rows whose truth is **undocumented**: no PubMed articles (`documented` is false; the
  tables' flag from the labelled structures' `articles.npy`);
- average each class, then weight by the class prior .22 / .325 / .455.

`scripts/tools/fit_candidate_scorer.py` prints it cross-validated (`board_like`), and
`scripts/adhoc/probe_ranker_ablation.py` reports it first. Tables built before 2026-11-12 lack `documented`; it was
added to `probe-candidate-tables-s3-prerank` from its unified rows (`probe-spectral-dedup-prerank/rows.parquet`).

## Evidence

The first submission, `gate-scorer7-full`, scored **.293** on the public leaderboard. Its Kaggle run is sound: its
visible-test output scores .995, as it does locally ([submissions](timstof-eval-set/kaggle-readiness.md#submissions)).

| Same scorer, `probe-candidate-tables-s3-prerank`, 5-fold by structure | MRR@25 ↑ |
|---|---|
| full validation, weighted | .442 |
| **board-like** | **.301** |
| public leaderboard | .293 |

Simulated class-2 truths are always labelled structures, and those are well documented: mean log PubMed articles
2.23, against .23 for pool candidates; COCONUT .56 against .16. The scorer weights those priors. Hidden-test
molecules come from Enveda's isolation platforms, and many are undescribed. Class-2 breakdown (`gate-scorer7`'s
scorer, in sample):

| Simulated class 2 | rows | MRR@25 ↑ |
|---|---|---|
| all | 2,008 | .649 |
| truth with no PubMed articles | 770 | .570 |
| + novel (board-like) | 264 | .399 |
| + not in COCONUT | 197 | .368 |

Novel molecules give class 1 .695 and class 3 .097. The other candidate mixes (16/45/39, 28/20/52) give .31-.32 as well,
so the match does not hinge on the mix.

Second point (2026-11-12): `gate-a2-full` predicted .335 on the same rule (.323 → .335 on the a2 tables, +.012) and
scored .295 (+.002). The gain is one or two molecules in expectation, below the board's resolution, so the point
neither confirms nor contradicts the metric; the level (.30-.34 against .29-.30) stays consistent.

## Agreement across submissions

Each submission's local score on one footing (`probe-board-agreement`, `scripts/adhoc/probe_board_agreement.py`): its
own validation tables, its own scorer recipe refitted 5-fold, de novo-only truths of classes 2 and 3 with the unknown
priors they have at test (the [prior leak](../review/2026-11-12-failure-analysis.md#3-the-de-novo-prior-leak)
removed). Update this table with every submission.

| Submission | tables | recipe | realistic board-like ↑ | timsTOF set ↑ | public board ↑ |
|---|---|---|---|---|---|
| 1 `gate-scorer7-full` | `probe-candidate-tables-s3-prerank` | plain | .279 | .860 | .293 |
| 2 `gate-a2-full` | `probe-candidate-tables-a2`, clean rows only | plain | .310 (677 rows) | .908 | .295 |
| 3 `gate-512-full` | `probe-candidate-tables-512` | plain | .291 | .926 | .300 |
| 4 `gate-512-fixed-full` | `probe-candidate-tables-512-fixed` | board | .319 | pending | .320 |
| 5 `gate-512-b3-gated-full` | `probe-analogue-tables-512-b3` | two-regime ([levers](../encoder/analogue-channel.md#two-regime-scorer-with-analogue-features-2026-11-12)) | .372* (against .318 for the board recipe on the same tables) | .919 | .329 |

\* Measured by `scripts/adhoc/fit_gated_scorer.py`, not `probe_board_agreement.py`, so not on this table's realistic footing; read it as a paired gain (+.054 locally against +.009 on the board).

Submission 1 sits .014 below its board score, about two molecules of the public split. Submission 2's tables were
built on a reshuffled hold-out ([cause](../../data/data-rules.md#validation-hold-out-is-key-based));
its clean rows are the 312 molecules held out by both `ft-gate-h` (old hold-out, rebuilt exactly by
`scripts/adhoc/reconstruct_old_holdout.py`, 503 of 503 saved validation molecules found) and the a2 tables
(`probe-board-agreement-clean`). On those same molecules submission 1 scores .353 against .310: a small set (59 of the
312 are `enveda-np-examples`), so about ±.03, and the board has them level (.293, .295). The timsTOF set rose .066 over submissions 1-2 while the board moved .002: it tracks class 1 at
test conditions, not the board.

## Limits

- The a2 tables leak `ft-gate-h` training molecules (the cache rebuild reshuffled the hold-out, see
  [data fixes](../../data/data-rules.md#validation-hold-out-is-key-based)),
  so their .335 is optimistic; comparisons inside one set of tables stay valid.

- One leaderboard point; the board is about 125 molecules, so ±.03 is noise.
- The subset is small (264 class-2 rows), so differences under about .02 are not decisions.
- The timsTOF set stays the class-1 check at test conditions, and the visible test stays the rank-1 safety check.

## COCONUT split of the rerank versions (2026-11-15)

Lever 4, check 1 of the [gap review](../review/2026-11-15-gap-to-top.md#4-validation-repair): does the board-like
metric mislead because its class-2 rows are mostly non-COCONUT truths? `scripts/adhoc/probe_board_split.py`
(`joint-novo/code` on `PYTHONPATH`, CPU, 4 threads, about 6 min), output
`outputs/experiments/forward-models/board-split-512-b3/` (`rows.parquet`: per-row reciprocal ranks and the truth's
COCONUT flag from `retrieval-v1-62af54aa18f0/labelled/coconut.npy`). Every version refitted 5-fold by structure on
the probes' cached inputs, on the 990 molecules outside MassSpecGym (2,026 rows); the known board-like values are
reproduced (.348, .370, .388, .380, .391, .402, .415).

Group means (class 1 and class 3: novel rows):

| MRR@25 ↑ | rows | no rerank | v1 | v2 | v3 | v3 + bet 4 | v4 | v5 | v4 + joint | v5 + joint |
|---|---|---|---|---|---|---|---|---|---|---|
| class 1, novel | 26 | .735 | .720 | .757 | .742 | .742 | .742 | .761 | .754 | .754 |
| class 3, novel | 470 | .089 | .095 | .099 | .096 | .093 | .095 | .097 | .155 | .166 |
| class 2, novel undocumented (board-like) | 250 | .447 | .518 | .543 | .534 | .568 | .567 | .587 | .550 | .566 |
| … truth in COCONUT | 30 | .375 | .417 | .460 | .461 | .462 | .462 | .482 | .453 | .481 |
| … truth not in COCONUT | 220 | .457 | .531 | .554 | .544 | .582 | .581 | .602 | .563 | .578 |
| class 2, novel, COCONUT | 137 | .612 | .615 | .650 | .633 | .650 | .645 | .678 | .624 | .666 |
| class 2, all, COCONUT | 322 | .706 | .700 | .734 | .716 | .729 | .727 | .729 | .713 | .723 |

Candidate metrics against the board (v4 and the joint list not submitted). RMS: error of the gaps to v3 (no rerank,
v1, v2, v5) against the board's gaps.

| Metric ↑ | no rerank | v1 | v2 | v3 | v4 | v5 | v4 + joint | v5 + joint | RMS ↓ |
|---|---|---|---|---|---|---|---|---|---|
| **public board** | .329 | .323 | .364 | .368 | — | .369 | — | — | — |
| board-like (.22/.325/.455) | .347 | .370 | .388 | .380 | .391 | .402 | .415 | .426 | .019 |
| .17/.45/.38, board-like class 2 | .360 | .391 | .411 | .403 | .417 | .431 | .435 | .446 | .020 |
| .22/.325/.455, class 2 novel undocumented COCONUT | .324 | .337 | .361 | .357 | .357 | .368 | .384 | .398 | .013 |
| **.17/.45/.38, class 2 novel undocumented COCONUT** | .327 | .346 | .373 | **.370** | .370 | .383 | .391 | .408 | **.011** |
| .17/.45/.38, class 2 80% COCONUT, 20% not | .335 | .356 | .382 | .378 | .381 | .394 | .401 | .417 | .013 |
| .17/.45/.38, class 2 novel COCONUT (documented too) | .434 | .435 | .459 | .447 | .453 | .471 | .468 | .491 | .023 |
| .17/.45/.38, class 2 all COCONUT | .476 | .474 | .497 | .485 | .489 | .494 | .508 | .517 | .022 |

Bootstrap over structures (1,000 draws), sd of the paired gap: v5 − v3 .008 on board-like and .020 on the COCONUT
metric (30 rows); v4 + joint − v4 .007-.009 on every metric.

- **The COCONUT restriction tracks the board best**, on level and gaps: v3 .370 against .368; no rerank −.043
  against −.039; v2 +.003 against −.004 (board-like +.008); v5 +.013 against +.001 (board-like +.022). It halves
  the over-prediction but does not remove it, and with 30 rows its paired sd (.020) is larger than any gain it
  would have to decide. Keeping documented COCONUT truths (137 or 322 rows) loses the no-rerank gap (−.008 to
  −.013 against −.039) and over-rewards the priors.
- **v1 is not a class-2 question:** no metric gets its board loss (−.006 against no rerank); it came from
  displacing correct high-cosine leaders, which validation cannot see ([guards](../encoder/forward-models/glacier-rerank.md#version-2-fine-tuned-glacier-four-adducts)).
- **Bet 4 (same-formula union) gains only on non-COCONUT truths:** +.038 there, +.001 on COCONUT truths, so v4
  is predicted level with v3 on the board. **MIST** is flat in every group.
- **The priors (v4 → v5)** gain alike on both sides (+.020 COCONUT, +.021 not) and +.019 on 26 class-1 rows; the
  board's +.001 says the prior gain does not transfer, whatever the COCONUT split.
- **The joint de novo list** gains through class 3 (.095 → .155), not class 2 (COCONUT rows .462 → .453): +.021
  over v4 on the COCONUT metric (sd .007), +.025 for v5 + joint over v5. It survives the change of metric; its
  class-3 transfer to the board is unmeasured.
- **Adopted:** report the COCONUT metric (.17/.45/.38, class 2 = novel undocumented COCONUT truths) next to
  board-like for every rerank or ranking change; a change needs a gain on both, and no prior or membership feature
  is adopted on validation alone (lever 4, rule 3). The 30-row class 2 cannot decide gains under about .04 by
  itself; the timsTOF replay (lever 4, check 2) is the larger set.
