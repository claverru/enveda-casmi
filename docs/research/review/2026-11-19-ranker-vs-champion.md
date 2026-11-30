# Ranker against the champion, 2026-11-19

Why the one-model ranker and the champion stack differ by class, and what follows. Analysis only: CPU reads (inline
Polars) on saved scores and lists, plus one CPU scoring of four checkpoints on the replay lists
(`read_replay_class1.scored`, 4 threads; it reproduces .889, .907, .906, .918). Nothing trained, pushed or edited.
Tags: **[local]** measured today, **[docs]** from our docs, **[inference]** my arithmetic. Paths are under
`outputs/experiments/one-model-ranker/` unless given. Context: [diagnosis](../../validation/runs/one-model-ranker/board-diagnosis.md),
[class-1 replay](../../validation/runs/one-model-ranker/class1-replay.md), [design](../encoder/one-model-ranker-design.md).

## Verdicts

1. **Class 1 and class 2 turn on one decision: is a library leader at cosine .90 or more the truth?** The stack
   always says yes (its gate). The ranker answers with the rate of its training draw, about half.
2. **The champion does not rank class 1.** It returns the encoder's spectral order: .963 for plain spectral order
   against .968 for the fast base on the same 156 replay lists.
3. **The class-2 win is the stack locking a wrong leader, not better ranking.** The 48 novel class-2 rows with a
   decoy leader at .90 or more carry +27 points, about 70% of the win. On the other 301 rows the ranker is level.
4. **The class-1 losses left are close calls decided by that prior.** Which prior is right on the board depends on
   how often a hidden class-2 or class-3 query has such a twin. That is unmeasured for timsTOF natural products.
5. **The ranker has never been scored on timsTOF class 2 of the board's kind.** 345 of check 3's 349 rows come from
   other instruments, and the design's three external-truth sets were never built.
6. **Next:** build those sets and read the twin rate, then one board slot. No new arm before that; the reason is
   in [proposals](#proposals-in-order).

## 1. Class 1: the champion copies the spectral list

Replay, 156 of the 158 tims_ molecules; the other two have no listed truth on either side [local,
`replay-class1/candidates.parquet`, `outputs/kaggle/ranker-inference/held-full-e4/result-check/result/submission-base.csv`]:

- The gate fires (leader ≥ .90) on 147 lists; the base's order equals the spectral order on .946 of them, and the
  truth is that leader in 139.
- So the stack's class 1 is the encoder plus a fixed belief that a strong leader is the truth. The ranker
  re-decides every list, and its loss is the lists where it steps over the leader.

## 2. Class 2: the same decision, paid by the stack

Novel class-2 and class-3 rows of validation, `referenced-class1-e4` against sub 21, split by the stack's own
`spectral_top` [local, `outputs/experiments/step5/sub21-shipped/work/{rows,scores}.parquet`]. Sub 21 (.420) is
not the fast base (.431); the same .90 gate is assumed [docs].

| Rows | n | Ranker ↑ | Sub 21 ↑ | Points | Better / worse |
|---|---|---|---|---|---|
| Class 2, decoy leader ≥ .90 | 48 | .603 | .331 | +27.2 | 29 / 6 |
| Class 2, no such leader | 301 | .683 | .663 | +2.0 | 65 / 50 |
| Class 3, decoy leader ≥ .90 | 48 | .265 | .140 | +12.5 | 15 / 2 |
| Class 3, no such leader | 301 | .188 | .220 | −3.2 | 13 / 25 |

- Sub 21 puts the truth first on .125 of the class-2 leader rows. All 45 runs with validation scores show it: +14 to +34 points on the leader rows (49 by the ranker's own lists).
  The other rows read −2 to +2 on the pre-ranker lists and −10 to −4 on the old lists, which is the recall loss.
- The decoy leaders are real isomers: same formula, median Tanimoto .27 to .34 to the truth [local,
  `validation/fingerprints.npy`].

**How often a twin leads at .90 or more** [local]:

- Other instruments: .086 of novel non-COCONUT validation rows (232), .239 of novel COCONUT ones (117), .248 of the
  1,654 novel mined COCONUT rows.
- timsTOF: .139 of tier A's `enveda-180` class-2 training lists (8,623; .034 at .95). Other tier-A libraries: .252.
- timsTOF natural products: not measured.

**Runs on both reads** [local]. Class 1 is the tims_ replay; "truth first" is on the 49 class-2 leader rows.

| Run | Class 1 MRR ↑ | Leader rows, truth first ↑ | Leader rows, points | Other rows, points |
|---|---|---|---|---|
| Stack (fast base; sub 21) | .956 | .12 | 0 | 0 |
| `own-rows-class23-e4` | .918 | .31 | +17.3 | −1.0 |
| `referenced-class1-tier-a-e4` / `-e6` / `-e8` | .907 / .905 / .906 | .29 / .41 / .35 | +16.8 / +24.1 / +21.5 | −0.5 / +1.1 / +1.6 |
| `referenced-class1-e4` | .889 | .45 | +26.9 | +2.0 |
| `own-timstof-lists-e4` | .830 | .49 | +29.7 | +0.8 |
| `all-peak-lists-e4` | .822 | .41 | +23.6 | −0.3 |
| `full-e4` (old lists) | .840 | .37 | +21.0 | −6.6 |
| `labelled-means-referenced-e4` | .566 | .53 | +34.1 | +1.3 |

- The win and the loss sit on the same kind of list in every run. The order is not strict (`-e6` and
  `all-peak-lists-e4` break it), so both can rise together. The top arms put the truth first on 14 to 22 of 49 rows.
- **"Class 2 follows how often the class-2 lists are drawn" is not established.** The arms differ by 1 to 4 points
  on 349 rows, with 25 to 32 rows moving half a rank or more per pair, and `-e6` reaches +4.3 with no own rows.

## 3. Why the ranker steps over true leaders

Trainable lists of the training split at .17 / .45 / .38, against the replay [local,
`tier-a/packs/v4-preranker-100/candidates-class*.parquet`, `reference/own_rows.npy`]. The gap is the leader's
Bernoulli score minus the next candidate's.

| Leader ≥ .90 | Leader is the truth, training draw | Same, replay class 1 only | `own-rows-class23-e4` wins a true leader |
|---|---|---|---|
| Gap ≤ 10 | .24 | .78 (32 lists) | .72 |
| Gap 10 to 30 | .58 | .98 (42) | .81 to .90 |
| Gap > 30 | .86 | 1.00 (73) | 1.00 |
| All | .47 | .95 (147) | .91 |

- **The ranker follows its training posterior.** A decoy leader at .90 or more is in 18% of class-2 and 17% of
  class-3 training lists, and class 1 is .17 of the draw. With a wide fingerprint lead the ranker keeps the leader.
  With a small one it bets on class 2 or 3 and picks an unlabelled candidate.
- **The losses left are close calls.** In the 13 to 20 true leaders each of the four best arms loses, the gap is 0
  to 14 (34 in won lists), the margin over the second spectral candidate .02 to .06 (.12) and the de novo share
  .03 to .06 (.28). The winner is unlabelled in 38 to 64%. The doc finding ("leads on spectrum, fingerprint and de
  novo") describes `full-e4`, not these arms.
- **The training-list bug is fixed but beside the point here:** `store.unlabelled_truths` acts only with
  `--reference-peaks`; today's five arms run without measured peaks and use `Cache.trainable`'s same-adduct rule.
- **The replay column is not the board's posterior.** It holds class 1 only. With validation's twin rate and class 1
  at .17, a small-gap leader is the truth in about a quarter of board lists too [inference]. Then the ranker's
  bet is right and the stack's lock is wrong, and the reverse if hidden class 2 has few twins.

**Checked and set aside: the state of class-1 truths.** Tier A is held out of the fingerprint models, and its
class-1 truths fit the predicted fingerprint worse than replay truths at equal mass (−27 to −44 against −14 to
−22). Among spike-ins, seen structures read −14.3 with de novo share .78 (52) and held-out ones −23.7 and .23 (28).
But the ranker loses both groups alike (`referenced-class1-tier-a-e4`: .887 on seen, .905 on held-out), and the 59
np-examples are held out yet read −17.4, half of them near-copies. Seen-structure class-1 lists would be the right
construction and would not close the gap.

## 4. Other class-2 rows: a hypothesis, not a finding

Rows without a strong leader, truth listed, `referenced-class1-e4`, points against sub 21 (and against its old
scorer) [local]: undocumented non-COCONUT +9.1 (52 / 20; +8.1) on 143 rows, undocumented COCONUT −15.3 (4 / 14;
−12.4) on 25, documented −1.9 (9 / 11; −0.7) on 110.

- The sign holds in ten runs, but the cell is 25 rows and sub 21 is in sample there.
- It is not the stack's COCONUT refit (the old scorer wins it too), and the ranker does use priors: dropping them
  costs `full-e4` 19 points on documented rows and 6.5 on this cell.
- Candidate cause: tier A's truths. Of 13,809 class-2 training lists, 1,142 hold a COCONUT truth (8.3%), 38 of them
  on timsTOF. COCONUT membership is 1.8 times more common on truths than on decoys in tier A and 3.7 times on
  validation. `no-enamine-e4` did not move the cell (−18.0 against −17.7), so this stays open.

## Size on the board

[inference; class 1 is .156 of board score [docs]; classes 2 and 3 at the worlds' .45 and .38; `board_like` uses
.22 / .325 / .455]

| Term | Arithmetic | Board |
|---|---|---|
| Class 1, `own-rows-class23-e4` against the base | (.918 − .956) / .956 × .156 | −.006 |
| Class 1, `referenced-class1-e4` | (.889 − .956) / .956 × .156 | −.011 |
| Class 2 leader rows at a twin rate of 14% / 24% | .45 × rate × .27 | +.017 / +.029 |
| Class 3 leader rows at 14% | .38 × .14 × .125 | +.007 |

- These are upper bounds on other-instrument rows. On the 117 COCONUT rows the gain and the loss of section 4
  cancel: +2.8 (25 / 27) for `referenced-class1-e4`, −3.4 and −4.0 for the two best class-1 arms.
- So `referenced-class1-e4` should land between about .42 (no twins on the board) and at most .455 (natural-product
  twin rate), against sub 19's .431. Parity is the middle; nothing located is a sure .02.

## Proposals, in order

No gate, no share or weight change, one encoder.

1. **Build the design's three external-truth sets and score them:** natural-product replay (59), held-out 332, E180
   (500), by step 9 of the [implementation notes](../../validation/runs/one-model-ranker/implementation.md), about 1 h with
   its GPU stages [docs]. `replay_ranker_kernel.py` is wired to `timstof-eval` only.
   - Read: the share of timsTOF class-2 lists with a decoy leader at .90 or more, then `referenced-class1-e4` and
     `own-rows-class23-e4` against the stack's submissions on the same molecules, leader rows and the rest apart.
   - Many twins: the leader decision is the ranker's edge and `referenced-class1-e4` is the candidate. Few twins:
     the ranker has no located edge on timsTOF and `own-rows-class23-e4` is the safer arm, at parity.
2. **One board slot for the arm step 1 picks,** with the user's approval: the first ranker score since the list
   fix, and the only read of the board's own twin rate (about .42 against .455, from the table above).
3. **Only if twins are common: evidence for the close calls.** No input separates a re-measured truth from an isomer
   twin when the fingerprint lead is small, so the prior decides. The input that could is the labelled candidates'
   measured peaks against the query's. Three arms tried it and each learned a constructed cue (truths without
   spectra, half-size blocks). Retry it only on class-1 lists built by the kernel's own path from seen structures,
   where the truth keeps every bank spectrum; they replace the three class-1 list kinds.
   - Read: the 32 small-gap replay lists (.72 now), tims_ class 1, truth first on the class-2 leader rows.
4. **Open, not ordered: natural-product truths.** Tier A keeps 16,305 of the 19,487 molecules all three fine-tunes
   held out; the MassSpecGym block is the main cut [docs, `sets.blocked_structures`]. Count the COCONUT molecules
   among the 3,182 first. It matters only if step 1 shows the COCONUT loss on timsTOF.

Not proposed: more epochs, moving own rows between classes, faked priors for truths (submission 17), a class switch.
