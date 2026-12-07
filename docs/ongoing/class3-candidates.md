# Class-3 candidates for natural products

Started 2026-12-05. Question: where is the board score that is still missing, and can a candidate channel that needs no
upstream training reach it? Local reads are not verdicts; the open question below needs the board.

## Where the missing score sits

Fold-0 reads of the five packs (novel, not in MassSpecGym training, inner fold 0), natural-product (COCONUT) molecules
only, S94 inner-0 against native-v2 Base; class 2 is the undocumented part:

| Row | Class 1 | Class 2 undocumented | Class 3 |
|---|---|---|---|
| Lists | 1,121 | 344 | 1,699 |
| Truth listed ↑ | 1.00 | .89 | .14 |
| S94 MRR@25 ↑ | .828 | .536 | .110 |
| Base MRR@25 ↑ | .856 | .658 | .121 |
| Base MRR@25 when the truth is listed ↑ | .857 | .740 | .864 |
| Weighted MRR missing (Base, 22 / 32.5 / 45.5): truth not listed | .000 | .036 | .391 |
| Weighted MRR missing (Base): listed but misranked | .032 | .075 | .009 |

Weighted by class, S94 reads .406 and Base .457 on this slice (S94's board is .466; the all-molecule board-like read is
.622). Candidates hold .43 of the missing score and ranking .12.

## Derivative channel on S99's pack (free read)

S99's reads (`reads/deriv-ranker/`, pack `definitive-deriv`, derivative rows at today's settings, trained ranker)
against S94's on class 3:

| Slice | Lists | Truth listed: S94 → S99 ↑ | MRR@25: S94 → S99 ↑ |
|---|---|---|---|
| COCONUT novel | 1,699 | .14 → .32 | .110 → .194 |
| Enveda natural-product examples (inner fold 0) | 103 | .07 → .85 | .054 → .611 |
| COCONUT novel, nearest known structure below .40 | 230 | .02 → .06 | .010 → .038 |
| COCONUT novel, nearest .40–.55 | 562 | .10 → .22 | .068 → .122 |
| COCONUT novel, nearest .55–.70 | 907 | .20 → .44 | .161 → .278 |

The board never showed this: the channel gave +.006 zero-shot (sub 65) and −.022 trained (S99).

## Funnel on pack 0

`scripts/adhoc/check_class3_derivative_recall.py` (CPU, 4 workers, 4 min 18 s, peak about 5 GB), output
`outputs/experiments/one-model-ranker/reads/class3-candidates/derivative-funnel-pack0.parquet`. Parents are every
labelled structure and the COCONUT pool, as in the kernel; masked probabilities; the truth is matched by `metric_key`.
"Channel" is the list `write_derivatives` would write; rank is its Bernoulli order, before any ranker.

| Row | COCONUT novel (525 lists, 212 structures) | Enveda examples (430 lists, 60 structures) |
|---|---|---|
| Truth listed by de novo today ↑ | .11 | .01 |
| Some 1-step parent yields the truth, no cut (ceiling) ↑ | .62 | .92 |
| Such a parent among labelled structures outside `enveda-180` ↑ | .40 | .75 |
| Such a parent only in the COCONUT pool | .22 | .17 |
| Today (cosine ≥ .55, 40 parents, 20 rows): parent kept ↑ | .42 | .77 |
| Today: truth in the channel ↑ | .38 | .75 |
| Today: truth first / in the first 5 of the channel ↑ | .15 / .26 | .49 / .67 |
| Today: channel MRR over all lists ↑ | .207 | .568 |
| Today: rows a list | 14.3 | 17.0 |
| Wider (C8: ≥ .45, 100 parents, 35 rows): truth in the channel ↑ | .45 | .85 |
| Wider: truth first / in the first 5 ↑ | .15 / .30 | .48 / .74 |
| Wider: channel MRR over all lists ↑ | .222 | .586 |
| Wider: rows a list | 29.7 | 31.3 |

- **C8 (wider settings):** +8 points of truths in the channel for twice the rows, none of them first and +4 in the
  first five. Weak on its own.
- **B7 (neighbour edits), 1-step:** its parents (labelled, outside `enveda-180`) are a subset of the channel's index
  and reach .40. Its room is better parent choice (105 of 525 lists lose a productive parent at today's cut: 40 to the
  40-parent cap, 22 below .45 cosine) and 2-step edits, not measured.
- **Reach falls with distance:** ceiling .23 / .54 / .77 for nearest known structure below .40 / .40–.55 / .55–.70.

## Open question: does this reach exist on the hidden set?

Locally the channel alone would score about .21 MRR on natural-product class 3 (.57 on Enveda's examples) before any
ranker. At 45.5% class weight that is .09 or more of board score, against about .02 the board gives class 3 today.
Either hidden class-3 truths are rarely one edit from a known structure (locally each truth leaves a dense database
that keeps its siblings), or the kernel's ranker misplaces derivative rows. Local data cannot separate the two.

Board record: de novo is worth +.017 (sub 83 against 69) and zero-shot derivative rows +.006 (sub 65 against 53), about
.023 of the .455 that class 3 weighs (5%, about 3 of some 59 public class-3 molecules). The +.006 fits one truth listed
and ranked first as well as about 20 listed around rank 10–15 by a ranker that never trained on such rows.

A derivative-rows-only diagnostic slot (S94's kernel, lists cut to derivative-only rows in channel order) was declined
by the user on 2026-12-05: no diagnostic slots this close to the merger deadline.

## Next: derivative rows relabelled as de novo rows

No training. In the kernel a derivative-only row has every source flag off, a row type no training row has. Relabelled
as a de novo row seen in 1 of 64 samples it becomes a type the rankers already rank: on pack 0's class-3 truths that are
such rows, S94 inner-0 reads rank 1 .19, top 5 .78, MRR .43 and native-v2 Base .25 / .81 / .47, and such decoys lead
2.0% / 1.2% of class-1 lists (about 15 a list).

Local check ordered by the user and handed to Main on 2026-12-05: the 812 funnel molecules with derivative rows added,
unlabelled against relabelled, scored by the existing S94 inner-0 and Base checkpoints. It reads the class-1 and
class-2 lists led by a derivative row and the rank of derivative truths in class 3; it cannot show whether hidden
class-3 truths are among the derivative rows. A slot needs the user's OK.
