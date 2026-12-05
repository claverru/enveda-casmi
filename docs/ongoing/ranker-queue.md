# Ranker queue: night of 2026-12-03/04

Single-change ranker retrains against S94 (.466), times CET. Ideas and their evidence are in the
[backlog](../backlog/untried-ideas.md#ranker-retrains); finished ranker runs up to S97 are in the
[clean ranker line](../validation/runs/one-model-ranker/clean-ranker-line.md).

## Trained, with Submission: derivative-channel ranker `wt-deriv-full-blind` (B1)

- **Recipe:** S94's recipe plus `--derivatives`, trained on pack `definitive-deriv` (the kernel's derivative candidates
  built into the five packs beside de novo), inner fold 0 held out.
- **Build:** the training stage keeps the pack's non-COCONUT molecules as parents, as the kernel does (the old guard
  cut 48k of 274k labelled parents; dropping it moved rows per molecule 14.6 → 15.2 and truth-as-derivative 19.9% →
  21.6% on 2,000 pack-0 molecules), and the parent search runs on the GPU (picks equal to the CPU's up to ties).
- **Chain:** `outputs/training/logs/deriv-ranker.sh` as systemd user unit `deriv-ranker`, with RAM guard unit
  `deriv-ram-guard`, from a frozen worktree at 5f15b65 (removed 2026-12-04; the commit is in main). Restarted 22:28 after
  a WSL disk compaction.
- **Timeline:** trained 01:38–02:50 on 2026-12-04 (21,700 steps, final train loss about 1.28 against S94 inner-0's
  1.0, since the lists carry the derivative rows). Unit checkpoints in `outputs/kaggle/ranker-wt-deriv-full-blind-units`
  (sha256 prefixes 7c0fce17367c, f276605c3984, 217b7495a918, 0a90cf25686b, 09cb64273d88), handed to the Submission
  session at 02:55.
- **Fold-0 read** (`read_ranker_fold0.py` per pack: pack `definitive-deriv` for this run, `definitive` for
  `wt-full-blind-inner0`; molecule-weighted over the five packs, reports in `reads/deriv-ranker/compare/`). Local reads
  are not verdicts; the board decides.

  | Row | Rows | S94 inner-0 | Derivatives | Δ points | Truth listed |
  |---|---|---|---|---|---|
  | Board-like MRR@25 ↑ | 82,634 | .622 | .633 | +1.1 | .784 → .793 |
  | Class 1 novel MRR@25 ↑ | 16,230 | .808 | .835 | +2.7 | .990 → .990 |
  | Class 2 novel undocumented MRR@25 ↑ | 31,196 | .758 | .770 | +1.2 | .962 → .962 |
  | Class 3 novel MRR@25 ↑ | 35,208 | .435 | .438 | +0.3 | .558 → .577 |
  | timsTOF board-like MRR@25 ↑ | 62,564 | .637 | .648 | +1.1 | .809 → .814 |

  Every pack gains between +1.0 and +1.3 board-like points. The derivatives list 1.9 points more class-3 truths, but
  rank them low (+0.3).
- **Submission (approved by the user):** as soon as it is ready, parent S94, one ranker per unit. The Submission
  session prepares the kernel:
  - S94's snapshot plus a port of the training code's pool priors on de novo and derivative rows
    (`unlabelled_record` / `pool_key_priors` in `crossencoder/candidates.py`). The kernel snapshot gives these rows
    zero priors; 2.5% of derivative-only training rows carry priors.
  - A parity check of the kernel's derivative and candidate path against a training pack.
- **B7** (derivative follow-ups) waits for this ranker's board score.

## Overnight queue

Systemd user unit `overnight-queue` (script `outputs/training/logs/overnight-queue.sh`, steps file
`overnight-queue.steps`, watcher `overnight-watch.sh`). It waited for the derivative chain's "all done" (03:07) and started at 03:07; it
runs strictly serial, with no CPU or GPU overlap (OOM risk).

- **Each job:** one change on S94's inner-fold-0 recipe
  (`outputs/experiments/one-model-ranker/runs/wt-full-blind-inner0/options.json`): its caches, training, an
  optimizer-moment check that the new modules train, unit checkpoints in `outputs/kaggle/ranker-<run>-units`, and reads
  on inner fold 0 in `one-model-ranker/reads/overnight-queue`.
- **Worktrees:** one per idea under `~/src/`, all detached at 7ed438e; merged to main only after board
  scores, and not merged with each other before then.
- **Board:** each is compared against S94 (.466) after a kernel port by the Submission session. None is approved for
  submission yet.

| Idea | Worktree | Run | Change | Caches | ETA |
|---|---|---|---|---|---|
| B2 (closed: sub 100 .460, worktree removed 2026-12-04, branch `idea/b2-merged-tokens` kept) | — | `wt-merged-tokens-inner0` | merged unique-peak GLACIER tokens (`--merged-tokens`) | `build_crossencoder_caches merged-tokens`, about 2 min a pack | ~04:40 |
| B3 (closed: sub 101 .460, worktree, band caches and units deleted 2026-12-04, branch `idea/b3-band-match` kept) | — | `wt-band-match-inner0` | wide match with 3 energy bands (30/50 eV edges) and power-1 statistics (`--band-match`) | `wide-bands` and `wide-match --bands`, about 1 h | ~07:20 |
| LambdaRank (closed: sub 102 .455, worktree removed 2026-12-05, branch `idea/lambdarank-mrr` kept) | — | `wt-lambdarank-inner0` | loss mimicking the Kaggle metric (MRR@25): pairwise truth-vs-candidate RankNet terms weighted by the reciprocal-rank change at cutoff 25 (`--lambdarank`) | none | ~14:00 |


**Fold-0 reads** (`read_ranker_fold0.py` per pack against S94 inner-0's 2026-12-03 reads, molecule-weighted over the
five packs; reports in `reads/overnight-queue/compare/{b3,lambdarank}-pack*.md`). Local reads are not verdicts; the board
decides. The queue finished at 13:52 on 2026-12-04.

| Row | Rows | S94 inner-0 | B2 merged tokens | B3 band match | LambdaRank |
|---|---|---|---|---|---|
| Board-like MRR@25 ↑ | 35,208 | .622 | .618 (−0.4) | .627 (+0.5) | .617 (−0.5) |
| Class 1 novel MRR@25 ↑ | 16,230 | .808 | .796 (−1.2) | .815 (+0.7) | .795 (−1.3) |
| Class 2 novel undocumented MRR@25 ↑ | 31,196 | .758 | .753 (−0.6) | .768 (+0.9) | .752 (−0.6) |
| Class 3 novel MRR@25 ↑ | 35,208 | .435 | .435 (±0.0) | .436 (+0.1) | .436 (+0.1) |
| timsTOF board-like MRR@25 ↑ | 25,590 | .637 | .632 (−0.5) | .644 (+0.6) | .633 (−0.4) |

B3 gains board-like on every pack (+0.4 to +0.7); B2 loses on every pack (−0.2 to −0.7); LambdaRank loses on every pack
(−0.2 to −0.6), mostly on class 1 (−1.0 to −1.7). LambdaRank unit checkpoints are in
`outputs/kaggle/ranker-wt-lambdarank-inner0-units`; S94's kernel runs them unchanged.

B4-lite (`npx_v2` prior column) was taken out of the queue on 2026-12-04 at 12:15 and is back in the
[backlog](../backlog/untried-ideas.md#ranker-retrains).
