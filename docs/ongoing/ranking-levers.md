# Ranking levers 2 and 3

Levers 2 and 3 of the [gap-to-top review](../research/review/2026-11-12-gap-to-top.md#ranked-levers), started
2026-11-12 evening: analogue propagation features back in the candidate scorer, and the rank-1 lock of the spectral
leader with a non-linear ranker below it. Lever 1 (forward model) is not started.

## Code

Developed in the code copy `outputs/experiments/levers/code/enveda_casmi` (on `PYTHONPATH`), because tonight's B3
and encoder-depth chains import `src` and fit the current scorer; merged into `src` once the queues finish.

- `inference/analogues.py` (also in `src`, inert until imported): the entropy-similarity analogue search of
  `gate-scorer4`, now reading its references from the bundle (`analogues/`: one bank spectrum per structure and
  polarity, timsTOF first, then most peaks; 368k spectra, 282 MB), written by
  `scripts/adhoc/write_analogue_references.py` (to move into `export.py` and `refresh_bundle_memory.py` at merge).
- `inference/ranking.py`: the ten analogue features (strong, linear, best, weighted, top; each also without
  analogues identical to the candidate) appended to `FEATURES`; `locked`: the spectral leader goes first when
  `leader_cosine` ≥ `LOCK` (.85).
- `inference/pipeline.py`: the analogue search after the fragment shares.

## Measurements

### Lock and ranker form on submission 4's tables

`probe-locked-ranker-512-fixed` (`scripts/adhoc/probe_locked_ranker.py`, tables
`probe-candidate-tables-512-fixed`, no analogue features, 5-fold by structure, board rows ×10):

| Ranker | lock | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |
|---|---|---|---|---|---|---|
| linear | — | .748 | .643 | .082 | .411 | .319 |
| linear | .85 | .812 | .596 | .080 | .409 | .333 |
| linear | .88 | .808 | .609 | .081 | .413 | .330 |
| linear | .90 | .799 | .618 | .082 | .414 | .331 |
| MLP 64 | — | .713 | .723 | .179 | .473 | .383 |
| MLP 64 | .85 | .768 | .630 | .143 | .439 | .372 |
| MLP 64 | .88 | .752 | .647 | .150 | .444 | .372 |
| MLP 64 | .90 | .741 | .660 | .155 | .448 | .374 |

- The lock gains .011-.014 board-like on the linear scorer; it moves class 1 up and costs class 2 on documented rows.
- The MLP gains .064 board-like without the lock, and the lock costs it .01. The MLP failed on test-like data before
  ([ranker capacity against domain](../research/evaluation/timstof-eval-set.md#ranker-capacity-against-domain)), so
  it is judged on the timsTOF set and the visible test before adoption.

### On the labelled-pretraining model's tables, with test-like checks

Validation tables `probe-analogue-tables-512-b3` (B3 tables plus the ten analogue features, store simulated as for
the spectral list); evaluation tables `probe-eval-tables-512-b3-levers-{timstof-eval,visible-test}` (real inference
with the code copy on `gate-512-b3-levers`). Scorers 5-fold on validation; fitted on every validation row for the
evaluation sets. Probes `probe-locked-ranker-512-b3{,-analogues}`; the gate rows from scratch scripts with the same
fit functions.

| Scorer | board-like ↑ | timsTOF set ↑ | `enveda-np-examples` (59) ↑ | spike-ins (99) ↑ | visible test ↑ |
|---|---|---|---|---|---|
| linear, current features (today's recipe) | .318 | .913 | .852 | .949 | 1.000 |
| + rank-1 lock at .90 | .333 | .849 | .739 | — | 1.000 |
| + analogue features | .352 | .861 | .915 | .829 | .935 |
| MLP 64 + analogue features | .408 | .844 | — | — | .212 |
| analogue features only below spectral top .90 (two linear scorers) | .332 | .920 | .882 | .943 | 1.000 |
| one linear scorer, analogue features zeroed at top ≥ .90 | .328 | .912 | .849 | .949 | 1.000 |
| **MLP 64 with analogue features below .90, current linear above** | **.372** | **.919** | **.896** | .933 | **1.000** |
| same, gate at .80 | .363 | .919 | .869 | .949 | 1.000 |
| same, gate at .95 | .381 | .899 | .939 | .876 | .989 |

- **The lock is rejected:** it costs the timsTOF set .06, mostly the natural products, whose high-cosine spectral
  leaders are wrong.
- **Analogue features and the MLP help only where no strong spectral match exists.** Added everywhere they break
  the cross-instrument spike-ins (class 1 at test) and the visible test; on the natural products they gain .06.
- **Candidate:** a two-regime scorer. Molecules whose best spectral match reaches cosine .90 keep today's linear
  scorer; the others are ranked by an MLP 64 with the analogue features. +.054 board-like, +.006 timsTOF, visible
  test intact. The gate was chosen on these evaluation sets from five values, so expect a little less.

### Shippable form

The code copy's `CandidateScorer` is now the two-regime scorer (`GATE` .90 on `spectral_top`; `matched`: linear over
the features without analogue columns; `open`: linear plus GELU MLP 64 over all 45 features); the lock is gone.
`scripts/adhoc/fit_gated_scorer.py` fits it (`fit-gated-scorer-512-b3/scorer.json`) and reproduces the table: 5-fold
board-like .372 (class 1 .816, class 2 .684, class 3 .136), timsTOF set .919, visible test 1.000.

Next, when the GPU is free (after stage 4, about 09:10 Friday): bundle `gate-512-b3` with nothing held out, analogue
references, the copy's code and this scorer; real inference on the timsTOF set and the visible test; submit; merge
into `src` (`fit_candidate_scorer.py` takes over the fit, `probe_candidate_tables.py` the analogue store,
`export.py` and `refresh_bundle_memory.py` the references).

## Decision rule

Adopt each change on board-like validation, provided the timsTOF set and the visible test do not drop.

**Shipped form measured (2026-11-13, 08:33):** `gate-512-b3-gated` (evaluation bank) through real inference:
timsTOF set .919, visible test 1.000. `gate-512-b3-gated-full` (nothing held out) sent to the Kaggle Inference
session for submission. **Public board .329** (2026-11-13, kernel `claverru/casmi-inference-gate-512-gated` v1, 25.7 min on a T4), +.009 over submission 4 (.320), against +.054 board-like locally: the direction holds, the size is about a sixth, within the board's ±.03 noise. Every visible-test top-1 matches submission 4; the lists share 14.5 of 25 guesses.
