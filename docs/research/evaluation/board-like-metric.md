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
visible-test output scores .995, as it does locally ([submissions](timstof-eval-set.md#submissions)).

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
| 5 `gate-512-b3-gated-full` | `probe-analogue-tables-512-b3` | two-regime ([levers](../../ongoing/ranking-levers.md)) | .372* (against .318 for the board recipe on the same tables) | .919 | .329 |

\* Measured by `scripts/adhoc/fit_gated_scorer.py`, not `probe_board_agreement.py`, so not on this table's realistic footing; read it as a paired gain (+.054 locally against +.009 on the board).

Submission 1 sits .014 below its board score, about two molecules of the public split. Submission 2's tables were
built on a reshuffled hold-out ([cause](../../ongoing/data-fixes.md#validation-hold-out-reshuffled-by-the-cache-rebuild-now-key-based-2026-11-12));
its clean rows are the 312 molecules held out by both `ft-gate-h` (old hold-out, rebuilt exactly by
`scripts/adhoc/reconstruct_old_holdout.py`, 503 of 503 saved validation molecules found) and the a2 tables
(`probe-board-agreement-clean`). On those same molecules submission 1 scores .353 against .310: a small set (59 of the
312 are `enveda-np-examples`), so about ±.03, and the board has them level (.293, .295). The timsTOF set rose .066 over submissions 1-2 while the board moved .002: it tracks class 1 at
test conditions, not the board.

## Limits

- The a2 tables leak `ft-gate-h` training molecules (the cache rebuild reshuffled the hold-out, see
  [data fixes](../../ongoing/data-fixes.md#validation-hold-out-reshuffled-by-the-cache-rebuild-now-key-based-2026-11-12)),
  so their .335 is optimistic; comparisons inside one set of tables stay valid.

- One leaderboard point; the board is about 125 molecules, so ±.03 is noise.
- The subset is small (264 class-2 rows), so differences under about .02 are not decisions.
- The timsTOF set stays the class-1 check at test conditions, and the visible test stays the rank-1 safety check.
