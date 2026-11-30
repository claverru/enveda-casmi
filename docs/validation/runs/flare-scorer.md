# FLARE scorer

Reopened 2026-11-15 as lever 2 of the [gap review](../../research/review/2026-11-15-gap-to-top.md#2-native-class-2-evidence).
Design, licence, loss, fusion and the go/no-go bar: [research](../../research/encoder/flare-scorer.md).

## Steps

| Step | State |
|---|---|
| Design | done ([research](../../research/encoder/flare-scorer.md)) |
| Package `src/enveda_casmi/flare/` (peaks, graphs, data, model) | done |
| Training cache | done: `outputs/experiments/flare/cache` (below) |
| CPU checks (tiny cache, training, validation read, scoring, refit) | done (below) |
| GPU profile | done in the job (the first 600-step attempt read 76.8% GPU use, [job](#queued-job)) |
| First training, blind control, scoring, refit | done 2026-11-15 03:24-06:51 (`outputs/experiments/flare/job.log`) |
| Decision | **no go** (`outputs/experiments/flare/rerank/report.json`): refit gains class-2 COCONUT +.002, class-2 novel undocumented COCONUT (30 rows) −.011, board-tracking −.008, board-like −.003; the blind control alone reads +.089 over random on class-2 COCONUT |
| If go: version-3 confusers fine-tune, Kaggle inference path | not started |

## Cache

`scripts/adhoc/build_flare_cache.py`, 5.5 min on CPU (4 processes, guard at 15 GB; the COCONUT mining runs in its own
process because the pool tables take 8 GB), 1.3 GB on disk.

| Item | Value |
|---|---|
| Spectra with at least one annotated peak | 1,593,350 of 1,605,333; 23.5 annotated peaks on average (cap 32) |
| Molecules (structure × library) / structures | 281,431 / 244,464 |
| COCONUT-truth molecules | 42,279 |
| Tanimoto-hard decoys per molecule | 15.8 |
| COCONUT decoys per molecule | 6.9; 190,784 molecules have at least one |
| Molecules without any decoy (not trained on) | 926 |
| Graphs | 2,504,772 of 2,504,783 parsed |
| Training / held-out molecules (structure id divisible by 64) | 276,140 / 4,365 |

## CPU checks

- Tiny cache (2,000 structures) and 426 steps of batch 32: loss 2.76 → 2.50 (chance 2.77), checkpoints and
  `speed.txt` written.
- Loader: 2.6 ms a batch of 64 and 13.7 ms a batch of 256 in one process, so four workers feed about 290 batches of
  256 a second; not the limit.
- Model step on CPU: matrix products of the atom layers dominate (linear layers 43%), nothing pathological;
  3.39M parameters.
- Scoring on 12 validation rows (9,415 candidates, every one scored, 12 s on CPU) and the refit probe end to end
  (version 5 reproduced at .4024 board-like).

## Profile

No GPU number yet. Estimate from the operation count (about 1 TFLOP a step of 256 molecules, 103k atoms):
10-25 steps/s, so 30 epochs (32,340 steps) in 20-55 min. The job measures it and prints its own ETA.

## Queued job

`outputs/training/queue-research.hold/98-flare-scorer.sh`, self-contained, log `outputs/experiments/flare/job.log`:

1. stops if the GPU is busy or an output folder exists;
2. profile, 1,500 steps: sets the estimate from the last 200 steps; stops if GPU use over 30 s, read from the
   second speed window on, is under 80% (the first attempt, 600 steps at 10.5 steps/s, read 76.8% because the
   30 s window ran past the end of the profile; `profile-gpu-guard`);
3. training, 30 epochs of 1,078 steps (batch 256, AdamW 3e-4, warm-up 1,000, cosine, bf16), held-out read every
   epoch (`run/epochs.jsonl`); killed under 70% of the profiled speed, under 80% GPU use or after a 5-minute stall;
4. blind control, 5 epochs with rolled spectra, same guards;
5. scoring of the open-regime union of `bet4-mist-512-b3` with both checkpoints (GPU);
6. refit and decision (`probe_flare_rerank.py`, CPU, guard at 15 GB).

```
bash outputs/training/queue-research.hold/98-flare-scorer.sh
```

Expected 1-2 h in all: profile 3 min, training 20-55 min, control 4-10 min, scoring about 10 min, refit about 15 min.

## Reads to make

| Read | Where | Bar |
|---|---|---|
| Held-out truth-first rate among 16, COCONUT truths apart | `run/epochs.jsonl` | rising; no bar |
| Same with rolled spectra | `run/epochs.jsonl`, `blind` fields | at chance (.0625) |
| Class-2 MRR@25 on COCONUT-truth rows, version 5 + flare against version 5 | `rerank/report.json` | +.04 on 322 rows; 137 and 30-row subsets beside it |
| Board-tracking metric and board-like | same | not lower |
| Blind control's score alone against a random order; version 5 + blind against version 5 | same | no difference |

## First training (2026-11-15 05:45-06:51), no go

Profile 1,500 steps: 10.50 steps/s, GPU 99.0% (98.9% in training and the blind control). Training 30 epochs of
1,078 steps (51 min), blind control 5 epochs (9 min), scoring 2 min, refit under a minute. Log
`outputs/experiments/flare/job.log`; the first profile (600 steps, GPU check past the end) is in `profile-gpu-guard`.

Held-out truth-first among 16 (4,352 molecules, 663 with a COCONUT truth; chance .064), `run/epochs.jsonl`:

| Epoch | truth-first ↑ | COCONUT truth-first ↑ | MRR ↑ | COCONUT MRR ↑ | rolled spectra truth-first | COCONUT rolled |
|---|---|---|---|---|---|---|
| 1 | .235 | .143 | .432 | .337 | .159 | .112 |
| 2 | .499 | .234 | .657 | .426 | .152 | .155 |
| 3 | .604 | .326 | .736 | .508 | .155 | .223 |
| 5 | .666 | .360 | .780 | .549 | .159 | .253 |
| 10 | .728 | .463 | .824 | .620 | .174 | .308 |
| 15 | .759 | .508 | .846 | .666 | .186 | .345 |
| 20 | .786 | .558 | .862 | .695 | .196 | .370 |
| 25 | .793 | .563 | .869 | .706 | .199 | .377 |
| 30 | .798 | .564 | .872 | .707 | .202 | .388 |

Blind control (trained on rolled spectra), `blind/epochs.jsonl`: truth-first .186 / .240 / .284 / .320 / .331 over
5 epochs (COCONUT .095 / .163 / .213 / .250 / .258), still rising.

Refit (`rerank/report.json`, class-2 MRR@25, new weights):

| | version 5 | version 5 + flare | version 5 + blind | flare alone | blind alone | random |
|---|---|---|---|---|---|---|
| class 2, COCONUT (322) ↑ | .729 | .731 | .728 | .455 | .282 | .194 |
| class 2, novel, COCONUT (137) ↑ | .678 | .667 | .674 | .342 | .214 | .139 |
| class 2, novel undocumented, COCONUT (30) ↑ | .482 | .471 | .490 | .262 | .073 | .023 |
| class 2, not COCONUT (668) ↑ | .700 | .708 | .697 | .475 | .214 | .118 |
| board-like class 2 ↑ | .4305 | .4285 | .428 | .285 | .140 | .105 |

Decision: **no go**. Class-2 COCONUT gain +.002 (bar +.04), novel undocumented COCONUT −.011, board-tracking −.008,
board-like −.003. The scorer reads spectra (truth-first .80 against .20 rolled), but it adds nothing over version 5's
features. The control fails its own bar: trained without spectra, it still ranks .33 of truths first (COCONUT .26)
and scores .089 above random on class-2 COCONUT. The candidate structures carry a structure-only signal (the
COCONUT isomer negatives are separable from the truths without any spectrum), so part of the scorer's held-out read
is that prior, not spectrum matching.
