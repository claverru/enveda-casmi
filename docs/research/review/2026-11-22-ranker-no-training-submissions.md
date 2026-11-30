# Ranker submissions without training (review, 2026-11-22)

Three board slots from the one-model ranker's existing pieces through `scripts/pipeline/predict_ranker.py`: the
fitted `fold0-full-e4` and `fold0-multiplex-e4`, the roles joint, GLACIER peaks. No training, no GPU. CPU reads on
the saved fold-0 scores only (4 threads, nice 19); nothing was pushed or submitted. Tags: **[board]**, **[local]**
(read today on disk), **[code]**, **[inference]**, **[est.]**. Context: [fold-0 fits](../../validation/runs/one-model-ranker/fold0-arms.md#first-fold-0-fits-queued-2026-11-22).

**Predates the 2026-11-24 fixes.** These fold-0 reads were taken on packs, lists and adduct priors built before the
[class-3, adduct and read fixes](../../validation/runs/one-model-ranker/implementation.md#class-3-fingerprint-ranks-2026-11-24), so their local numbers may be
inflated; board scores are unaffected.

## Verdict

**No inference-only change of these pieces reads worth .01. Slot 1 is the only one worth a slot: its sign is
supported, its centre (+.004) is under the .01 bar. Slots 2 and 3 are weak.**

| Slot | Change from submission 41 | Rating | Fold 0, class 2 ↑ | Public ↑ [est.] |
|---|---|---|---|---|
| 38, champion (stack with ICEBERG) | | | | .451 [board] |
| 41, `fold0-full-e4`, parent of all three | | | .818 | .442 [board] |
| 1 | pre-ranker depth 250 in place of 100 | worth a slot, under the .01 bar | +.5 to +2.1 points [inference] | +.002 to +.007 |
| 2 | 256 joint samples, same 25-candidate de novo list | weak | no read | −.004 to +.005 |
| 3 | de novo-only candidates need 3 draws of 64 | weak | +1.0 (+.5 to +3.1 by slice) | −.006 to +.004 |

- Slot 1 is the only change whose read gains class 2 while no class loses. It adds truths to the list; the other
  two move score between classes.
- The parent stays `fold0-full-e4`: `fold0-multiplex-e4` loses class 2 in every slice, the non-Enamine ones
  included (−1.7 to −2.4 points) [local].
- Two findings for the next training: [the de novo-driven class-1 loss is `enveda-180`](#class-1-the-de-novo-driven-loss-is-enveda-180)
  and [de novo-only candidates are a class trade](#de-novo-only-candidates-are-a-class-trade).
- Free check on every commit run: compare its `submission.csv` with
  `outputs/kaggle/ranker-roles/result-fold0-full-e4/submission.csv` and count the rank-1 changes.
- Sub 41's code folder (`ranker-roles/dataset-fold0-full-e4/code`) equals the working tree today (checked by
  diff). If the tree changes before a build, patch that folder instead of re-copying, so each slot stays one change.

## How the reads were made

`runs/fold0-full-e4/scores-fold0.parquet` joined to `fold0/holdout/packs/roles/candidates-class{1,2,3}.parquet` on
(molecule, world, sid), novel rows of inner fold 0, reciprocal rank as `read_ranker_fold0.py` (ties against the
truth, rank past 25 is 0). The full-list numbers reproduce `read-fold0.json` (board-like .624, class 1 .771, class 2
undocumented .818, class 3 .413).

- **De novo-only** candidate: drawn by the decoder, in neither the pre-ranker list nor the spectral list. Draws =
  `novo_share` × 64.
- **Removal reads** drop rows and re-rank the rest by the saved scores. A removed truth scores 0, so losses are
  exact. Gains are [inference]: the list reader would rescore the shorter list, and removing decoys can never lower a
  truth here, so these reads cannot fail the class-2 rule by construction.
- **Board-like** uses weights .22 / .325 / .455 on class 1 novel, class 2 novel undocumented, class 3 novel.
- The scripts were scratch files and are not kept.

## The board looks like fold 0's non-Enamine rows

The hidden set is timsTOF isolates, many undescribed; the visible set is 400 `enveda-180` training molecules
([competition notes](../../metadata/competition.md#hidden-test-set)). Fold 0 is 71% Enamine in classes 2 and 3.

| Fold-0 slice (novel) | Class 1 ↑ | Class 2 undocumented ↑ | Class 2 listed (all novel) ↑ | Class 3 ↑ | Class 3 listed ↑ | Board-like ↑ |
|---|---|---|---|---|---|---|
| Submission 41 on the board | | | | | | .442 [board] |
| All | .771 | .818 | .963 | .413 | .529 | .624 |
| Not Enamine | .908 | .711 | .949 | .275 | .351 | .556 |
| COCONUT | .903 | .412 (74 rows) | .959 | .108 | .167 | .381 |
| timsTOF, not Enamine | .844 (70 rows) | .545 (66 rows) | .870 | .076 | .109 | .397 |
| Nearest training structure under .5 | .860 | .687 | .899 | .131 | — | .472 |

Every estimate below is made on these slices, not on all of fold 0.

## Class 1: the de novo-driven loss is `enveda-180`

Class-1 lists where the truth leads the spectral list at cosine .9 or more [local]:

| Library | Lists | MRR@25 ↑ | Truth first ↑ | De novo-only candidate first ↓ |
|---|---|---|---|---|
| `enveda-180` | 480 | .745 | .567 | .296 |
| `gnps` | 498 | .966 | .938 | .024 |
| `pluskal_ms2` | 386 | .954 | .917 | .023 |
| `massbank`, `mona`, `msdial`, `riken`, `drug_plus`, `spectraverse` | 664 | .956 to 1.000 | .917 to 1.000 | .000 |

- Exact-copy rows: timsTOF Enamine .748 (448 rows), non-timsTOF .943 (231), timsTOF non-Enamine .839 (19). The
  fold-0 −13.5 and the visible .822 are the `enveda-180` rows. All class-1 `enveda-np-examples` rows read .941 (143), with no de novo-only winner.
- The winner on `enveda-180` is a de novo-only isomer drawn a median of 9 times. That is the ranker's class-3
  hedge: on Enamine rows the decoder draws the class-3 truth in 60% of lists.
- With every de novo-only candidate removed, non-Enamine class 1 gains only .7 points [inference]: the de novo
  hedge is not what costs class 1 outside `enveda-180`.
- **A timsTOF class-1 gap remains and is not sized.** timsTOF and `enveda-180` are nearly the same rows in fold 0.
  The rows that separate them, timsTOF non-Enamine, read low on few rows: class 1 .844 (70), leader lists .908
  (44, truth first .84), exact copies .839 (19), against .94 to .97 off timsTOF. Their winners are pool and
  labelled candidates, not de novo. The hidden set is timsTOF, so this read does not clear hidden class 1.

## De novo-only candidates are a class trade

A de novo-only candidate is first in 18% of class-1 lists, 9% of class-2 lists and 21% of class-3 lists that hold
the truth [local]. Removing them by draw count, change in points against the full list:

| Slice | Kept if drawn | Class 1 ↑ | Class 2 undocumented ↑ | Class 3 ↑ | Board-like ↑ |
|---|---|---|---|---|---|
| Submission 41 (full list) | every one | 0 | 0 | 0 | 0 |
| All | 3 times | +3.1 | +1.0 | −4.2 | −.9 |
| All | 9 times | +6.6 | +2.4 | −12.3 | −3.3 |
| All | never | +10.5 | +4.9 | −41.3 | −14.9 |
| Not Enamine | 3 times | +.2 | +1.0 | −3.6 | −1.3 |
| Not Enamine | 9 times | +.4 | +2.2 | −9.3 | −3.4 |
| COCONUT | 3 times | +.1 | +.5 | −2.0 | −.7 |
| timsTOF, not Enamine | 3 times | +.7 | +3.1 | −2.5 | −.0 |
| timsTOF, not Enamine | 9 times | +1.0 | +4.2 | −3.7 | −.1 |
| timsTOF, not Enamine | never | +1.0 | +4.3 | −7.6 | −1.8 |

- The class-1 gain is `enveda-180` only. On the non-Enamine slices the trade is class 2 against class 3, at zero or
  below on board weights.
- The ranker reads low-count truths well: class-3 truths drawn once score MRR .455 (356), twice .542 (320). Count
  order would put them last.
- Read the other way, each further tier of rarely drawn candidates costs class 2. That rejects a wider de novo
  list (every distinct sample of a larger draw) under the class-2 rule, as submission 39 did on the stack (−.008
  [board]).

## Slot 1: pre-ranker depth 250

- **Change.** The pool part of every list holds the pre-ranker's top 250, not 100. Spectral and de novo parts and
  the ranker are unchanged.
- **Why.** Every unlisted class-2 truth is a depth miss [local]:
  - 270 of 7,258 novel class-2 truths are unlisted. None of the 247 with a registry mass is more than 10 ppm off
    (the pool's mass window), so the pre-ranker cut them. 53 sit at positions 100-149 of the 150 the pool stage
    fetched.
  - Unlisted share by slice: all 3.7%, not Enamine 5.1%, nearest under .5 10.1%, timsTOF not Enamine 13.0% (25 of
    193, 5 of them at 100-149).
  - The ranker ranks deep truths: pre-ranker rank 50-99 MRR .565 (100 rows; not Enamine .483), rank 25-49 .548.
  - Deep decoys cost nothing: dropping pool-only rows at rank 50 or more moves class 1 +.08 and class 3 +.01 and
    loses class 2 .78.
  - On the old validation, pre-ranker 100 → 250 listed .934 → .960 of novel class-2 truths (COCONUT .957 → .974),
    39% of the misses ([list cuts](../../validation/runs/one-model-ranker/board-runs.md#step-3-results)).
- **Expected.** 38% of the misses at the slice's deep-truth MRR (.45 to .6): class 2 +.6 points on all of fold 0, +.9 not Enamine, +2.2 timsTOF
  not Enamine, +2.3 at nearest under .5, less .1 to .2 for the added decoys (the pruning read prices 50 ranks of
  them at about .07). Public +.002 to +.007, centre +.004 [inference]: one to three public truths newly listed.
  Classes 1 and 3 flat.
- **Risk.** Lists of about 285 against 135 scored in fold 0 and 64 trained. The rank scalar is 1 / (rank + 1), so
  ranks 100-249 give .010 to .004, just under the trained minimum [code, `store.Lists`]. COCONUT truths at rank
  25-99 read low (.09 to .16, 22 rows).
- **CPU read before submitting.** None: the fold-0 pack holds 150 fetched rows, and rows past 100 have no GLACIER
  peaks or scores. The commit run is the check: visible within .01 of .822 (all class 1; deep decoys should not
  move it).
- **Build.**
  1. `predict_ranker.py`: a `depth` field (default `DEPTH_LISTED`), passed to `Pool(depth=…)` and
     `Candidates(depth=…)`, and into `ranker_lists` as `options | {"depth": depth}` (the checkpoint's options say
     100 and `Lists` filters on it).
  2. `CKPT=outputs/experiments/one-model-ranker/runs/fold0-full-e4/checkpoints/last.ckpt
     outputs/kaggle/ranker-roles/build.sh fold0-full-e4-depth-250`, then add `"--depth", "250"` to the notebook's
     `predict_ranker` call.
  3. `ship.sh` waits for a fit line that a new run name never logs: build, push, then `finish.sh`. Its gate
     refuses a visible score under .90; override as for 41.
- **Time [est.].** Predict about 1,100 s against 546 (pool 173 → 350, candidates 96 → 200, GLACIER 217 → 460 for
  about 142k pairs at 311 pairs/s, score 11 → 25). Commit run about 28 min, scoring about 55 min. RAM as 41 (17.5
  GiB).

## Slot 2: 256 joint samples, same list size

- **Change.** `--samples 256` in the joint cell; the kernel still keeps the 25 most drawn.
- **Why.** The 25 cap binds in 58% of fold-0 class-2 lists, where ties among once-drawn candidates decide who is
  listed. A larger draw fills those places by share. The ranker can use them: one-draw truths read MRR .455. The list size and the
  share scale stay as trained.
- **Against.** Submission 13 was this change on the stack: −.003 [board], under one public molecule. A draw that
  finds more truths also finds steadier decoys; no read says which wins.
- **Expected.** −.004 to +.005, class 3 only [est.].
- **CPU read.** None: the saved fold-0 draws keep 25 candidates of 64 samples.
- **Build.** Copy 41's notebook, replace `"--samples", "64"` by `"256"`, assert one replacement. Visible about
  .82.
- **Time [est.].** Joint about 25-35 min against 524 s (submission 39 ran 16× the samples in 10× the time); predict
  546 s. Commit run about 40 min, scoring about 80 min.

## Slot 3: de novo-only candidates need 3 draws

- **Change.** Candidates that only the decoder proposed are listed only when drawn 3 times or more of 64.
- **Why.** Class 2 gains in every slice (+.5 to +3.1), most where the board is (timsTOF not Enamine +3.1).
- **Against.** Class 3 pays (−2.0 to −3.6 on the non-Enamine slices), and board-like is −1.3 to −.0 there. The
  class-1 gain is on `enveda-180` rows.
- **Expected.** −.006 to +.004 [inference]. A class-2-first move, not a board gain.
- **CPU read.** Done, table above. Visible should rise to about .84 (exact-copy rows +1.5); that checks the
  rescoring.
- **Build.** In `predict_ranker.py`, after the `candidates` stage and before `predicted`, rewrite each world's
  candidate file without rows where `novo`, `fingerprint_rank` < 0, `spectral_rank` < 0 and `novo_share` < 3/64,
  keeping row order. Not in `stage_novo`: that would also strip the de novo scalars from pool and labelled
  rows, which the read kept. `Lists` reads nothing else by row [code].
- **Time.** As 41: predict about 530 s, commit run 19 min, scoring about 36 min.

## Not proposed

| Idea | Why not |
|---|---|
| Wider de novo list or every distinct sample | Loses class 2 by the removal read; 39 lost .008 [board] |
| Training-size lists (64) at inference | Pruning the pool part loses class 2: −.8 at rank 50, −1.4 at rank 32 [local] |
| Score minus the rolled-query score | Class 1 −3.5, class 2 +.3, class 3 −.6 [local] |
| Bank-references store | Both runs have `reference_peaks` false: the store is passed but not read [code] |
| `fold0-multiplex-e4` as parent | Class 2 −1.7 to −2.4 in every slice [local] |
| Any class-1 fix | Needs training |
