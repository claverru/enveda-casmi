# Next three submissions (review, 2026-11-21)

Three slots on the champion, submission 36 (.450), from pieces already in its kernel: settings and code paths, no
new weights. Second pass: the user asked for bets that can move the board by .02 or more at higher variance; the
first pass's weak-match band and ICEBERG adduct arms are dropped ([smaller bets](#not-proposed)). Read-only review
of the [ledger](../../validation/submissions.yaml), the docs linked below and the build in
`outputs/kaggle/submission-glacier-iceberg-ft`; nothing was run. Tags: **[board]**, **[local]** (a read in our
docs), **[code]**, **[inference]**, **[est.]**.

## Verdict

1. **De novo at scale** (`novo-1024`). Parent 36. 1,024 joint samples in place of 64; the de novo list keeps every
   candidate drawn 3 times or more (up to 100, not the top 25); GLACIER reranks the scorer's top 100. Moves class 3
   (38% of the hidden set); class 2 pays for the extra de novo decoys. −.015 to +.03 [est.]. Scoring about 3.7 h.
2. **Forward models order unsure lists alone** (`forward-only`). Parent 36. Where the leader's probability is under
   .5, the top 25 are ordered by GLACIER's five statistics plus ICEBERG, without the scorer score and database
   terms. Moves classes 2 and 3 in a quarter to two fifths of open lists. −.02 to +.03 [est.]. Runtime as 36.
3. **Labelled decoys out of open lists** (`labelled-out`). Parent 36. In open lists every spectral-list structure
   except the best library match goes behind the rest. Classes 2 and 3 cannot have a labelled truth. Moves class 2
   (and 3) where a labelled isomer sits above the truth. −.005 to +.025 [est.]. Runtime as 36.

| Submission | Lists it changes, of about 124 public [est.] | Largest local read behind it | Public ↑ |
|---|---|---|---|
| 19, fast base | | | .431 |
| 33, and 35 below it in the sorted listing | | | .449 |
| **36, champion** | | | **.450** |
| 1, `novo-1024` | 47 class-3 molecules; every open list gets more de novo candidates | found .394 → .519 | |
| 2, `forward-only` | 24 to 40 unsure open lists | none against the fused order; .729 against the fingerprint's .458 | |
| 3, `labelled-out` | about 10 class-2 lists led by a labelled isomer, more with one above | class 2 .57 → .63 | |

One truth going from rank 2 to rank 1 is +.004, so +.02 is five such moves. None of the three was ever on the board:
sub 13 (256 samples) had no deeper rerank and a refitted union, and 17's rank-1 judge was not shipped [code].

## Slot 1: de novo at scale

- **Why.** With 1,024 samples and a GLACIER rerank of the unique candidates, found rises .394 → .519 (novel .338 →
  .452) and de novo MRR@25 .273 → .357 (novel .211 → .300), against the 64-sample list by count [local,
  [inference-time scaling](../../validation/runs/modular-pipeline/overnight-frozen-encoder.md#inference-time-scaling)]. In the union of
  that day, class 3 read .285 → .347 and class 2 .801 → .753; dropping de novo-only candidates drawn under 3 times
  gave .344 and .774, since 72% of the de novo candidates above a class-2 truth were drawn once or twice and 71 of 76
  class-3 truths five times or more [local, [MIST bottleneck](2026-11-15-mist-bottleneck.md)]. At board weights
  that is +.022 for class 3 and −.012 for class 2, +.010 net.
- **Calibration.** That doc's own board estimate for the gated list is +.003 to +.005; the
  [gap-to-top review](2026-11-15-gap-to-top.md#3-inference-time-scaling-for-de-novo) gives the whole lever +.02 to
  +.045. The local read used a GLACIER-ranked list, the `joint-finetune` checkpoint and the v5 union, not count
  order through today's scorer, so the mapping to this arm is [inference].
- **Why the kernel does not get it today.** `pipeline.py` keeps `texts[:guesses]`, the 25 most drawn, and GLACIER
  scores the scorer's top 25 [code]. Sub 13 raised the samples to 256 with a refitted union and read −.003 [board].
- **Depth belongs here, not alone.** Pool structures with the leader's formula are already scored by GLACIER at any
  scorer rank through the union, up to 2,000 [code]; a deeper head adds only de novo-only and other-formula
  candidates. Alone it read flat twice: depth 50 and 100 against 25, and 10 of 555 class-2 truths at 26-100 [local].
- **Build.** `overlay-novo-1024/` = a copy of `overlay/` plus (a) `enveda_casmi/inference/pipeline.py` from
  `submission-base-fast/code-tree`: the de novo loop takes the 25 most drawn as today, then every further candidate
  with count ≥ 3, up to 100 in count order; (b) `forward_rerank.py`: `IcebergChannel` reads a new `iceberg_depth`
  (25) instead of `depth`. Settings as 36 plus `"depth": 100, "iceberg_depth": 25` (the key also in `COMMON`). In
  `build_version`, replace `"--samples", "64"` by `"1024"` in the joint cell and assert one replacement.
- **Runtime.** Sampling is chunked by `sample_batch` 512, so memory does not grow [code], and time is linear (118 to
  131 samples/s at 256 and 1,024 on the 3090 [local]): the joint step goes from about 430 s to about 1.9 h on the two
  T4s. Predict gains a few minutes. Commit run about 2.2 h, scoring about 3.7 h of the 9 h [est.].
- **Checks.** Local CPU, a few stand-in molecules with a saved many-sample de novo file: valid lists, GLACIER on
  100, ICEBERG on 25. Commit run: joint time as estimated; visible at .99 or above (matched lists read the de novo
  columns too).
- **Risk.** The unrefitted scorer sees up to 100 de novo candidates; local class 2 fell 2.7 points even gated.

## Slot 2: forward models order unsure lists alone

- **Why.** On novel [M+H]+ isomer lists the fingerprint reads .458, fine-tuned GLACIER .707 and GLACIER with
  ICEBERG .729 [local, [bets](../encoder/forward-model-bets.md#bet-1-readouts),
  [generator fine-tune](../../validation/runs/iceberg-generator-finetune.md#final-model-and-reads-2026-11-20)]. Every hidden
  molecule is that kind, but the union weights were fitted where the fingerprint is at its best. Each step of
  forward-model volume on the board gained: GLACIER +.035, ICEBERG +.011, share .3 → .5 +.011 [board].
- **What is not read.** That compares the forward models with the fingerprint alone; the arm replaces the fused
  union order, which already holds GLACIER's five statistics. No doc reads forward-only against it.
- **Where.** Lists whose leader is under .5: 26% of class-2 unions and 43% of novel undocumented ones, with the
  truth first in .27 and .20 and at ranks 2-25 in .60 and .58 [local,
  [setups](2026-11-20-iceberg-submission-setups.md#what-the-saved-lists-say)]. Confident leaders stay, as 35 below
  33 asks [board]. That is 24 to 40 public lists, 14 to 24 with the truth waiting in the top 25 [inference].
- **Build.** `overlay-forward-only/` = a copy of `overlay/`; in `IcebergChannel.reordered` the plans also carry the
  list's five GLACIER weights unmasked. For a list that is not pinned and has GLACIER statistics, `fused` becomes
  `glacier @ full_weights + share / (1 − share) × spread × standard`; pinned lists and the 3% without GLACIER keep
  today's line. New key `iceberg_forward_only` in `COMMON` (false) and the loader; print the count of such lists.
  Runtime as 36: commit run about 18 min, scoring about 102 min.
- **Checks.** A read first, on `outputs/experiments/step5/sub21-shipped/work/union-new.parquet` with
  `rows.parquet` (CPU, saved statistics): in lists with a leader under .5, truth-first and MRR of GLACIER's
  five-statistic part alone against the shipped order, by class. Report it with the submission. Local CPU as for
  36: pinned lists equal 36's exactly; unsure lists keep their 25 members. Visible .998 (no open list).
- **Risk.** Local reads against it: a GLACIER order that threw the sample count away cost class 2 .801 → .753
  (slot 1's doc), and dropping the score drops the count for class-3 truths too; an evidence-only rank-1 judge
  gained only +.6 points; a GLACIER-only list lost .031 (sub 26, as new candidates) [local, board]. It also drops
  the database terms, where sub 17 lost .011 by turning them down, and 34 (five statistics, no lock) sat below 33.

## Slot 3: labelled decoys out of open lists

- **Why.** A spectral-list structure can only be a class-1 truth. On validation COCONUT truths the truth is found
  but not first in 114 of 322 lists, the top candidate is labelled in 60% of those (70% on mined rows), and over
  half of all candidates above the truth are labelled; without labelled competitors class 2 reads .63 against .57
  [local, [class-2 board gap](2026-11-16-class2-board-gap.md),
  [public gap ranking](2026-11-16-public-gap-ranking.md)]. That is up to +.027 at class 2's weight.
- **Why the scorer keeps them, and the weak point.** It was fitted where 26% of class-1 lists are open; on the
  timsTOF replay 9 of 156 are [local]. The best match is spared because it is the truth in 11 of 12 open class-1
  lists [local, [rank-1 challenge](../../validation/runs/class2-ranking/rank1-challenge.md)]. If the labelled
  competitor is mostly that best match, sparing it gives the gain away; the docs do not split it, the count does.
- **Build.** `overlay-labelled-out/` = a copy of `overlay/`, with one function in `forward_rerank.py` called on both
  return paths of `ForwardReranker.reordered`, after `self.iceberg.reordered`. For each `chosen` molecule: barred
  keys = `tables[m][0][i]` where `in_spectral` is 1 and `spectral_leader` is 0 (`FEATURES`); `found[m]` = entries
  whose key is not barred, then the barred ones. Bar by key, not SMILES: a spectral-list candidate under the
  scorer's top 25 comes back through `unions()` with the member-names text, so keep each list's text → key map
  (`smiles[m]` with `tables[m][0]`, and the `texts`, `keys` that `unions()` returns). Labelled structures beyond the
  25 of the spectral list carry no flag and stay. Print `labelled {lists, moved}`. Runtime as 36.
- **Checks.** A count first, on sub 21's shipped validation lists (36's encoder):
  `outputs/experiments/step5/sub21-shipped/work/head-new.parquet` (`in_spectral`, `spectral_leader`, `truth`,
  `class`) with `union-new.parquet`: labelled candidates above the truth in open lists, best match apart, by class.
  Report it with the submission. Local CPU: lists without a barred candidate equal 36's; tims_ at the champion's
  .956. Visible .998 with `moved` 0.
- **Risk.** An open class-1 list whose truth is not the best match loses it: under one public list at the replay's
  open share, up to two at validation's [est.].

## For the Submission session

- **Overlay trap.** `variant()` falls back to `overlay-sub33`, the 20/40 eV code. Every new `VERSIONS` entry needs
  its `OVERLAYS` entry, or it ships 33's code, not 36's [code, `make_notebooks.py`].
- Slot 1's commit run takes about 2.2 h of GPU quota; the weekly quota reset today [inference].

## Not proposed

- **Deeper ICEBERG window.** Its additive term (.9 per sd) cannot carry a rank-60 candidate to the top; it only
  matters once forward models own the order, and slot 2 keeps the window at 25 to change one thing.
- **Share near 1.** In the z form that is ICEBERG alone (.664 against GLACIER's .713); slot 2 uses both models.
- **Smaller bets from the first pass:** the .90 to .95 weak-match band through the open path (3 to 21 twin-led
  public lists), ICEBERG on [M+H]+ only (32 below 29). Slot 3 is the first pass's labelled-leader rule made bolder.
- **One-model ranker, new candidate lists, GLACIER on ten adducts.** Not in the kernel and at most .412; subs 25
  and 26 lost; [M+Na]+ reads below the fingerprint.
