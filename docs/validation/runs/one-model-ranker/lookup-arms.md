# Ranker lookup arms (2026-11-19)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](../../../data/data-splits.md); the runs here used the old sets.

The class-1 lookup arms after the [ranker board runs](board-runs.md) table, in order, each with its design,
deciding read and result. The gate and stop rules are in the [diagnosis](board-diagnosis.md).

## Next GPU arm: own timsTOF references (`own-timstof-reference-e4`, proposed 2026-11-19)

One arm on top of `all-peak-matches-e4`, aimed at lookups. The COCONUT residual is −1.9 points on 117 rows, under .01
on the board, and its worst cell is 30 rows (3 / 16); the lookup residual is about .02 [inference]. CPU reads, inline:
`runs/all-peak-matches-e4/scores-heldout.parquet` with `tier-a/packs/v4-preranker-100/candidates-class1.parquet` and
`tier-a/reference/separation.parquet`; `outputs/kaggle/ranker-inference/result-notebook/submission.csv` with
`data/prepared/visible-test/solution.csv`; `tier-a/test.parquet` metadata.

**Why**
- **The lost copies have every piece of evidence and still lose.** In the 37 lost of 136 held-out copy lists the
  truth is the spectral leader (median .972), its measured peaks hit .971, it is first by fingerprint and the top de
  novo sample (share .457). The winner is an unlabelled same-formula de novo candidate in 31 (share .101, Bernoulli
  −46.7 against the truth's −20.8), an unlabelled pool row in 4, a labelled structure in 2.
- **It is a timsTOF habit.** 33 of the 37 are `enveda-180`: copy first is .58 there (46 of 79) and .93 elsewhere
  (53 of 57).
- **The visible test fails the same way.** In submission 27's visible output 82 of 238 truths are not first; the
  winner has the truth's formula in all 82 and is unlabelled in 71. tims_ was different (labelled winner in 28 of
  33), so reference peaks alone should move tims_ more than the visible test.
- **Training never shows a timsTOF query with its own timsTOF reference, except copies.** A class-1 list bans every
  own spectrum of the query's library, so the 4,119 `enveda-180` class-1 molecules keep other-library references
  only [inference, from the banned stage's rule]; 616 exact copies are the rest (about 1.5% of lists). In every other timsTOF list a labelled candidate is a
  decoy and, in class 3, the truth is an unlabelled de novo candidate.
- **Real second measurements exist.** 6,270 `enveda-180` molecules have two spectra of one adduct with the same first
  energy, nearly all a 20 eV spectrum beside a stepped 20/40/60 one (7,564 pairs). They are not duplicates: peak
  cosine median .888 (10th to 90th percentile .80 to .97), 12% share the banned stage's loose key, none is identical.

**Change**
- For each such molecule add one class-1-only list: one spectrum of the pair, drawn at random, stays in the bank as
  the truth's reference (exempt from the loose-key ban) and is left out of the query; everything else as the class-1
  world. The rows join the class-1 draw as eligible molecules, with no share parameter; the class-1 share stays .17.
- Untouched: the exact-copy quota, the existing lists, the held-out split's existing rows, the model, the flags.
- Open about the shift: timsTOF lists with an own reference go from 616 molecules to about 6,900 in the class-1 draw.
- Cost: the query changes, so the new rows need set, encode, pool, the class-1 de novo draw, candidates, predicted
  peaks (missing pairs only), match arrays and `own_rows`. About 1.5 to 2 h, most of it the de novo draw (Multiplex:
  8,033 molecules in 42 min), then one 7-minute training [inference].

**Deciding read**
- Up: held-out copy first (.728), and its `enveda-180` part (46 of 79); first on the new held-out own-reference lists.
- Not lower: no copy (.848), class-2 novel (.779), COCONUT (.734), class 3 (.406), check 3 (+2.9 / −1.9).
- Then the visible test through the check kernel. Risk: a close relative leading a class-2 timsTOF list is taken for
  the truth; class-2 novel and pseudo-hidden e180_ show it.

## `own-timstof-reference-e4`: a block-size shortcut (2026-11-19)

CPU reads, inline: `runs/own-timstof-reference-e4/scores-heldout{,-own,-own-baseline}.parquet` with
`tier-a-own-timstof/packs/v4-preranker-100/candidates-class1.parquet`, `reference/own_rows.npy`, `pair_rows.npy`,
`reference_mz.npy` and `reference/separation.parquet`.

**Why own-reference lists jumped while copies and no-copy lists fell**
- **The run learned the size of the truth's measured block, not its match.** An own-reference truth has one held-back
  spectrum, so its block holds 16 peaks or fewer in 96% of rows. Copies hold two spectra (16 or fewer in 9%), and so
  do labelled decoys (12%). A half-size block marks the truth.
- **The wins do not follow the evidence.** Own lists are won at .953 where the truth is not the spectral leader (86
  lists; `all-peak-matches-e4` .186) and at 1.000 with a spectral score of .7 to .8. The truth's median margin is
  +6.0 logits there, against +.44 on the 79 `enveda-180` copies.

  | Truth, held-out `enveda-180` | Own reference (726) | Exact copy (79) |
  |---|---|---|
  | Spectral score, median | .919 | .970 |
  | Spectral leader | .882 | 1.000 |
  | First by fingerprint | .817 | .975 |
  | De novo share, median | .328 | .625 |
  | Measured peaks that hit | .932 | .993 |
  | First, this run (`all-peak-matches-e4`) ↑ | .978 (.453) | .532 (.582) |

- **The old class-1 lists were diluted.** 5,541 own molecules joined 6,255 in the class-1 draw at the same .17, so
  each old list is drawn about half as often. Paired on the 933 held-out lists, 58 are newly lost and 14 newly won;
  the non-timsTOF no-copy lists fell most (.676 → .592, 33 lost, 7 won). The winners are unlabelled candidates, as
  before.
- **Nothing of the .978 reaches the test.** A hidden class-1 truth has all its library spectra in the bank, so its
  block is full-size.

**Run for the check kernel:** `all-peak-matches-e4`. It has the best real lookup reads (copy .728, no copy .848
against .676 and .802). The class-2 gain of this run (check 3 +4.7, COCONUT +0.1) is re-read after the fix below.

**Next GPU arm: `single-spectrum-blocks-e4`**
- **Change:** every measured block shows one bank spectrum, 16 peaks, for every labelled candidate, truth or decoy:
  the reference read keeps the first spectrum of each block and masks the second. It replaces the two-spectrum
  block, with fewer tokens. Same root (`tier-a-own-timstof`), pack and flags; no cache rebuild; one 7-minute training.
- **Why:** with equal blocks, an own-reference list can be won only on what a copy also has (leader, match,
  fingerprint), so the 5,541 lists teach the lookup the test asks for. No gate, nothing hand-coded.
- **Deciding read:** held-out copy first above `all-peak-matches-e4`'s .728 and its `enveda-180` part above 46 of
  79, with own-reference first now tracking the spectral score; no copy (.848) and check 3 (+2.9 / −1.9) not lower.
- **If own-reference first stays near .98 and copies do not rise,** the remaining cue is the query's make-up: 33% of
  own-reference queries have no stepped-energy spectrum, against 6% of regular `enveda-180` rows (own lists with the
  stepped spectrum held back are won at 1.000). Then the hold-back rule is rebuilt to leave the query's make-up
  unchanged.

## `single-spectrum-blocks-e4`: one bank spectrum per measured block (2026-11-19)

**Change (replacement, no flag):** every labelled candidate's measured block, truth or decoy, shows one bank spectrum
(16 peaks): `ListBatches.predicted` zeroes the second spectrum's places of measured blocks (`MEASURED_SPECTRA = 1`,
`store.py`), and `references.chosen_spectra` keeps one spectrum per block for stores built from now on. Stores on disk
are unchanged (the read masks them). A CPU check on 40 held-out lists a world found no peak in the second spectrum of
any measured block (class 1: 26 truth and 834 decoy blocks, 16.0 and 15.6 peaks in the first; class 2: 810 decoy
blocks). Same root `tier-a-own-timstof`, pack `v4-preranker-100`, `--reference-peaks`, 4 epochs (`queue/51`).
Re-scoring any earlier reference-peaks checkpoint now also sees single-spectrum blocks; their saved scores were made
with two.

| Read ↑ | `all-peak-matches-e4` | `own-timstof-reference-e4` | `single-spectrum-blocks-e4` |
|---|---|---|---|
| Check 3 all novel, points (better / worse) | +2.9 (88 / 72) | +4.7 (93 / 58) | **+5.2 (93 / 62)** |
| Check 3 COCONUT | −1.9 (23 / 34) | +0.1 (25 / 32) | **+2.8 (27 / 31)** |
| Check 3 documented | +0.5 (26 / 24) | +2.6 (25 / 20) | **+3.9 (28 / 18)** |
| Held-out class 1 first, copy (136) | .728 | .676 | **.743** |
| `enveda-180` copies first (79) | 46 | 42 | **51** |
| Other copies first (57) | **53** | 50 | 50 |
| Held-out class 1 first, no copy | **.848** | .802 | .814 |
| No copy, `enveda-180` | .956 | .939 | .956 |
| No copy, other libraries | **.688** | .597 | .603 |
| Held-out class 2 novel MRR | .779 | **.793** | .789 |
| Held-out class 2 COCONUT MRR | .734 | **.758** | .753 |
| Held-out class 3 MRR | **.406** | **.407** | .405 |
| Own-reference held-out lists first (726) | .453 | .978 | .894 |
| … truth is the spectral leader (640) | .489 | .981 | .928 |
| … truth is not the leader (86) | .186 | .953 | .640 |
| Validation board-like (class 1 on 24 rows) | .442 (.737) | .429 (.649) | .405 (.530) |

**Deciding read (reviewer's item 8): mixed, not passed.**
- Up as required: copy first .743 against .728, `enveda-180` copies 51 against 46 of 79. Own-reference first now
  follows the spectral evidence: .928 where the truth leads against .640 where it does not; it was .981 against .953.
  So the block-size shortcut is mostly gone.
- Not lower as required: check 3 rises again (all +5.2, COCONUT +2.8 by points, still 27 / 31 by counts).
- **Fails:** no copy falls from .848 to .814. All of the fall is in non-timsTOF no-copy lists (.688 → .603);
  `enveda-180` no-copy is unchanged (.956). That is the dilution of the old class-1 lists by the 5,541 own lists, which
  this change does not touch. Validation class 1 also falls (.530 on 24 rows).

## Next GPU arm: one class-1 list per structure (`one-class1-list-e4`, proposed 2026-11-19)

CPU reads, inline: `runs/{all-peak-matches-e4,single-spectrum-blocks-e4}/scores-heldout.parquet` with
`tier-a-own-timstof/packs/v4-preranker-100/candidates-class1.parquet`, `molecules.parquet` and
`reference/separation.parquet`.

**What the no-copy loss is**
- **A prior shift, confirmed as dilution.** On the 306 non-timsTOF no-copy lists the truth's margin falls by about
  .9 logits at every level of evidence (1.70 → .79 overall; measured hits above .9: first .925 → .862), 30 lists lost
  and 3 won. Their share of the class-1 draw fell from 25.5% to 13.5%.
- **It is not a board condition.** Every hidden query is timsTOF. The timsTOF no-copy lists hold (.961 → .961), and
  so do the 57 where the truth leads on another library's reference (.877 → .895). The "no copy not lower" read
  should have been split by instrument; non-timsTOF no-copy and validation's 24 class-1 rows are side reads.

**Class-1 draw, training split**

| Lists | Now | Share | After the change | Share |
|---|---|---|---|---|
| timsTOF, own reference | 5,541 | .471 | 5,541 | .597 |
| timsTOF, other-library reference | 3,691 | .314 | 1,214 | .131 |
| Other libraries | 1,584 | .135 | 1,584 | .171 |
| Exact copies | 942 | .080 | 942 | .101 |

**Change (replacement, no rebuild, one 7-minute training):** a structure has one class-1 list. Where an `enveda-180`
structure has an own-reference row, its other-library class-1 row (neither `own_reference` nor `exact_copy`) leaves
the class-1 eligibility of the training split: 2,477 lists. In those lists the truth leads the spectral list in 13%
and is listed in 46%, so they are the weaker lookup for a molecule that has a real one. No share or weight changes;
held-out scoring, root, pack and flags stay as in `single-spectrum-blocks-e4`.

**Deciding read**
- Up: non-timsTOF no-copy first above .603. Expect part of the way to .688, since the share returns to .171, not .255.
- Not lower: copy first (.743, `enveda-180` 51 of 79), own-reference first (.894), check 3 (+5.2 / +2.8), and the 57
  timsTOF lists where the truth leads on another library's reference (.895), the kind the removed lists trained.
- The kernel's visible test and pseudo-hidden tims_ on `all-peak-matches-e4` outrank this read when they arrive.

**Still open, and the larger lookup gap:** `enveda-180` copies are first in 51 of 79 while own-reference lists with
weaker evidence reach .928 where the truth leads. The query's make-up is not the cue (own lists with both a 20 eV and a
stepped spectrum: .972). In the 28 lost copies the truth is the top de novo sample (share .57); the winner is
unlabelled in 27 and a de novo candidate in 25 (the best unlabelled one has share .14).

## `one-class1-list-e4` result (2026-11-19)

The arm above, run as `queue/52-one-class1-list.sh` on `tier-a-own-timstof`, pack `v4-preranker-100`,
`--reference-peaks`, single-spectrum blocks. The training rule was verified on CPU (class-1 training pool 11,758 →
9,281, 2,477 dropped) and is **reverted**: the arm fails. Split read: `outputs/experiments/one-model-ranker/class1_split_read.py`
(timsTOF = `timstof_share` > .5; "truth leads spectral" = the class-1 spectral leader is the truth's structure).

| Held-out tier A ↑ | `single-spectrum-blocks-e4` | `one-class1-list-e4` |
|---|---|---|
| Copy first (136) | **.743** | .713 |
| `enveda-180` copies first (of 79) | **51** | 45 |
| No copy, timsTOF (488) | **.961** | .885 |
| No copy, non-timsTOF (306) | .588 | **.608** |
| No copy, other libraries (320) | .603 | **.619** |
| timsTOF no copy, truth leads spectral (57) | **.895** | .807 |
| Own-reference lists first (726; leader 640 / not 86) | .894 (.928 / .640) | .894 (649 of 726 in both runs, different lists) |
| Class 2 novel / COCONUT MRR | .789 / .753 | .789 / **.759** |
| Class 3 MRR | .405 | .406 |
| Check 3 all / COCONUT / documented (validation) | **+5.2** / **+2.8** / **+3.9** | +4.5 / +1.2 / +2.4 |
| Validation board-like (class 1, 24 rows) | .405 (.530) | .418 (.597) |

**Verdict: fails.** The "up" read barely moves: non-timsTOF no copy goes .588 → .608, short of .688. Every "not lower" read falls:
- copy first −3.0;
- `enveda-180` copies 51 → 45;
- the 57 timsTOF cross-library lists .895 → .807;
- timsTOF no copy .961 → .885, the board-relevant one.

The 2,477 dropped lists were what taught timsTOF queries to trust another library's reference, the risk named above. Dilution of non-timsTOF lists is not worth trading for that.

## Lost `enveda-180` copies: the cue, and the next arm (`own-reference-e4` on the current base, proposed 2026-11-19)

CPU reads, inline, on `single-spectrum-blocks-e4`'s `scores-heldout.parquet` with `tier-a-own-timstof`: pack
`v4-preranker-100` candidates of the three worlds, `structures.parquet`, `fingerprints.npy`, the predicted and
reference stores, `match_*.npy` and `raw_*.npy`. Held-out `enveda-180` rows only.

**The winner carries no cue of its own.** In the 28 lost copy lists it is the best remaining isomer: unlabelled (27),
a de novo sample (25), no priors, Bernoulli −43.6 against −63.6 for the runner-up of the 51 won lists, GLACIER peaks
hitting .80 against .69, Tanimoto .75 to the truth. The truth is ahead on every input (Bernoulli −20.7, de novo share
.57 against .11, spectral .969). `neighbour` is not it: on own-reference lists first is .92 at every level of the
runner-up's `neighbour`.

**The cue is on the truth: a copy looks like the class-2/3 leader the ranker has learned to pass over.**

| Spectral leader, held-out `enveda-180` | Class-2 decoy leader at ≥ .9, fingerprint-first, top de novo (55 of 1,131 lists) | Copy truth (79) |
|---|---|---|
| Labelled, same formula as the truth | all | all |
| Tanimoto to the truth, median | .667 | 1 |
| Bernoulli, median | −21.9 | −20.7 |
| De novo share, median | .594 | .625 |
| Encoder cosine (`spectral_score`), median | .940 (.958 in the 18 at ≥ .95) | .970 |
| Measured block: all 16 peaks hit | .62 (.78 at ≥ .95) | .92 |
| Block against one query spectrum, cosine on the tokens, median (75th percentile) | .939 (.969) | .985 (25th: .966) |
| Ranker puts the leader first | .24 (the truth .58) | .65 |

- In those 55 lists the truth is a pool row with Bernoulli −58.6 and de novo share .03, and the ranker finds it in
  58% by stepping over a leader that the fingerprint, the decoder and the measured peaks all back. The lost copies
  are the same move.
- Under the training draw a leader with this signature at ≥ .95 is the truth about half the time [inference; the
  decoy rate is `enveda-180`'s, applied to all lists]: copies are 1.4% of lists (81% show it), such decoys 1.6% of the
  class-2 and class-3 lists (83% of lists), own-reference truths add .6%. The ranker's .65 on copies is that
  posterior, not a failure to read the evidence.
- Nothing it sees separates the two: the encoder cosine differs by .01 to .03, the 16-peak block is matched against
  the merged peaks of all the query's spectra and hits in both, and intensities on 16 peaks overlap. `no-enamine-e4`
  lifting copies to .875 fits this: it removed these lists [inference].
- **Raw peaks at full resolution do separate them (R3-2, now run** on `tier-a/packs/v4a/analogue_numbers.npy` and
  `analogue_bits.npy`, the leader matched by Tanimoto ≥ .999, bit world 0 for copies and 1 for class 2):

  | Raw-peak similarity of the leader | n | Median | 10th | 90th | Highest | ≥ .99 |
  |---|---|---|---|---|---|---|
  | Copy truth | 79 | 1.000 | .980 | 1.000 | 1.000 | .81 |
  | Class-2 decoy leader with the signature (52 of 55 keyed) | 52 | .939 | .828 | .971 | .978 | 0 |
  | Class-2 decoy leader, encoder cosine ≥ .95 (30 of 32 keyed) | 30 | .964 | .938 | .975 | .991 | at most 3 lists |

  Over all 1,132 held-out `enveda-180` class-2 lists some analogue reaches .99 in .7% and .999 in .3%. The copies
  under .99 come from the search keeping one bank spectrum per structure and polarity, not the best pair.

**Arm: `own-reference-e4` on today's base** (the identity key that was queued as `queue/46` and dropped on my advice;
that advice was wrong: the key carries exactly this similarity). An addition, not a replacement.
- **Change:** `fit --own-reference` together with `--reference-peaks` on `tier-a-own-timstof`, pack
  `v4-preranker-100`, `single-spectrum-blocks-e4`'s flags: a candidate whose structure is one of the query's 8 nearest
  library spectra by raw peaks (Tanimoto ≥ .999) carries the key with its similarity. Main checks that the two flags
  compose and runs the `analogues` stage on this root first (the flag is not the `own_reference` column of
  `molecules.parquet`, which marks the held-back rows); the 16,305 original rows can reuse `v4a`'s arrays if the
  stage allows, the 6,267 own-reference rows are new. The encoder cosine stays: the 57 cross-library lists lean on it.
- **Why it fits the rules:** it changes what the model sees. A key at ≥ .99 sits on the truth in every copy list and
  on a decoy in under 1% of class-2 lists, so the lookup is learned from evidence; no share, weight, gate or override.
- **Deciding read:** `enveda-180` copies first above 51 of 79 and copy first above .743. Not lower: own-reference
  first (.894), the 57 timsTOF cross-library lists (.895), timsTOF no copy (.961), check 3 (+5.2 / +2.8).
- **If it works:** the best pair over the structure's bank rows in place of one spectrum per polarity (copies then
  read 1.000), and one removal run of the spectral scalars it supersedes.
- **Size:** it buys the visible test, whose lookups are exact copies. On the board it is worth as much as hidden
  lookups are exact copies; the kernel's tims_ split by source sizes that. A re-measured lookup (own-reference
  lists, key about .9) stays as ambiguous as an isomer twin (.94), and only the base rate decides it. Which molecules
  get an own-library reference in the class-1 world borders the mix rule and is the user's call.

### `own-reference-e4`: built and profiled, training held (2026-11-19 13:04)

- **Analogues:** tier A and validation reuse `v4a`'s arrays copied into pack `v4-preranker-100`. The stage reads
  only root-level molecules, spectra, bans and references, and those are the same molecules. On `tier-a-own-timstof`
  the first 16,305 rows are copied from tier A after checking that the molecules, `reference.npy` and `banned.npz`
  prefixes are equal. The 6,267 own-reference rows ran on the GPU at about 10 molecules/s (748 s).
- **Flags compose** (`queue/done/53a-own-reference-profile.sh`, `profile_crossencoder` now reports `analogue_moved`):
  `--own-reference` with `--reference-peaks` and single-spectrum blocks.
  - All 12 analogue parameters move (smallest .112).
  - Compiled step speed is 5.35/s against 5.57/s for the base (−4%), end to end 4.44/s against 4.50/s.
  - Loader wait is .001.
- **Training not run.** Main moved `53b-own-reference.sh` to `outputs/experiments/one-model-ranker/queue-held/` at
  13:04. Main's kernel-collapse diagnosis found training lists that label truths without bank spectra, so the arm
  waits for a rerun on the fixed lists. The job file is ready, and reads check 3, lookups, the class-1 split and
  own-reference first split by spectral leader.
