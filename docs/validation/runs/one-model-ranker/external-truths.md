# Ranker on the external-truth sets (2026-11-19)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](../../../data/data-splits.md); the runs here used the old sets.

Step 1 of [ranker against the champion](../../../research/review/2026-11-19-ranker-vs-champion.md#proposals-in-order):
the design's three external-truth sets, the share of timsTOF lists with a decoy twin leading at .90 or more, and the
class-1 arms against the stack on the same molecules.

## Sets

`outputs/experiments/one-model-ranker/external/<source>`, pack `v4-preranker-100`, built by
`outputs/experiments/one-model-ranker/external-truths.sh`. Stages:
- `build_crossencoder_sets external`;
- `set`, `encode`, `pool`;
- `sample_crossencoder_novo --world masked`;
- `candidates`, `predicted`.

That took 17 min on the GPU and CPU together. Scoring is `external-score.sh`, which first writes an empty
`reference/own_rows.npy`, as the kernel does.

| Set | Molecules | Read as | Stack reference, per molecule |
|---|---|---|---|
| `np-replay` | 59 natural products (`enveda-np-examples`, timsTOF), all documented | class 2 by exclusion (own structure masked) | sub 21's kernel replay with truth exclusion (`np-replay/np59-fusion`, `v4-blend`, MRR .909) |
| `timstof-heldout` | 332 held-out timsTOF structures | class 2 by exclusion | sub 21 likewise (`np-replay/heldout`, `v4-blend`, .781) |
| `e180-replay` | the 242 E180 molecules of pseudo-hidden-400 (`external-data/e180-ph242`) | pool class (235 class 2, 7 class 3) | the fast base's pseudo-hidden output (`held-full-e4/.../submission-base.csv`, .139) |

Sub 21 and sub 19 (the fast base) both score .431 on the board. On no set did the truth's own structure reach the
spectral list.

## Twin rate: library leaders at .90 or more on timsTOF class 2

With the own structure masked, every spectral leader is a decoy. Every leader at .90 or more shared the truth's
formula on all three sets (17/17, 32/32, 9/9), so the twin rate is the leader rate.

| Set | Lists with a leader ≥ .90 |
|---|---|
| Natural products (59) | **.288** (17) |
| Held-out timsTOF (332) | .096 (32) |
| E180 (242) | .037 (9) |

The natural-product rate is above the 24% the review saw on other-instrument natural products. By the review's rule
("many twins"), the leader decision is the ranker's edge.

## Arms against the stack

Reciprocal rank within 25, points against the stack's per-molecule rank, better / worse counts.
`read_external_truths.py`, output `outputs/experiments/one-model-ranker/external-truths.json`.

| Run | Natural products 59, class 2 | Held-out 332, class 2 | E180, class 2 (235) | E180, class 3 (7) |
|---|---|---|---|---|
| **Stack (champion line)** | .909 | .781 | .143 | .000 |
| `referenced-class1-e4` (arm 3) | **.992 (+8.2, 9/1)** | **.879 (+9.8, 63/12)** | **.172 (+2.9, 21/5)** | .000 |
| `referenced-class1-tier-a-e4` (arm 4) | .959 (+5.0, 8/2) | .869 (+8.8, 61/16) | .169 (+2.5, 21/4) | .000 |
| `own-rows-class23-e4` (arm 5) | .987 (+7.8, 9/1) | .870 (+8.9, 61/15) | .169 (+2.6, 20/8) | .000 |

Leader rows (leader ≥ .90) against the other rows, for arm 3:

| Set | Leader rows: run vs stack | Other rows: run vs stack |
|---|---|---|
| Natural products | 1.000 vs .714 (+28.6, 8/0, n 17) | .988 vs .988 (0, 1/1, n 42) |
| Held-out 332 | .870 vs .620 (+24.9, 15/1, n 32) | .880 vs .798 (+8.1, 48/11, n 300) |
| E180 | .183 vs .231 (−4.8, 1/1, n 9) | .166 vs .136 (+3.1, 20/4, n 233) |

- **The ranker beats the stack on timsTOF class 2 in all three sets.** On the two timsTOF natural-product and
  held-out sets, most of the win is the leader rows, where the stack keeps the decoy twin. The gain sits where the
  review located it, and on timsTOF too.
- **Arm 3 is best on every set.** Arms 4 and 5 lead on the class-1 replay (.907, .918 against .889) but give back
  .4-3.2 points of class 2 here.
- **Caveat: the natural-product MRRs are high for class 2.** That is .99 for the ranker and .91 for the stack. All
  59 truths are documented, so their PubChem priors stay on as at inference; both sides see that.

## Pick

The read picks **`referenced-class1-e4`**. The twin rate on timsTOF natural products is high (.288), and arm 3 is
ahead of the stack on every external set: +8.2, +9.8 and +2.9 points on class 2. Against the fast base on the class-1
replay it reads .889 against .956. A board slot for it needs the user's approval.

## Board: `referenced-class1-e4` (submission 31, 2026-11-19)

| Read | Fast base (sub 19) | full-e4 (sub 27) | referenced-class1-e4 (sub 31) |
|---|---|---|---|
| Public board ↑ | **.431** | .356 | .412 |
| Visible test ↑ | **.998** | .793 | .957 |
| Pseudo-hidden all / tims_ / e180_ ↑ | **.462** / **.956** / .139 | .429 / .840 / .161 | .452 / .895 / **.162** |

The board read is .019 below the fast base. The estimate before submitting was about .44 (.42 to .455); the external timsTOF class-2 gains did not carry over at that size. Best board: sub 29, ICEBERG confidence, .442.
