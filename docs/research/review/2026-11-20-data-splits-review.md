# Data splits plan, adversarial review, 2026-11-20

Challenge of [data splits](../../ongoing/data-splits.md). Read-only: docs, code, the two probe scripts and their
`summary.json`; nothing run, no parquet opened. Tags: **[code]**, **[local]** our docs and logs, **[inference]**,
**[est.]**. Counts taken from the background reports are their estimates, not mine.

## Verdict

The role table and the encoder hold-out are right. The plan around them is five changes behind one re-baseline, it
rests on a memorization read that does not cover the molecules it lets leak, and it gives the last-week refit no
local read. Board best is the champion stack (.449, sub 33); the ranker this split is built for is at .356 and
−.019 (subs 27, 31) [local]. Do the smallest part first.

## Challenges, ranked by plausible board cost

### 1. Five changes, one re-baseline, nothing comparable

- The plan changes at once: the split, every training length, Multiplex in four trainings plus the bank plus the
  ranker, the sealed sets, and a final refit. Every validation read since 11-09 is voided 24 days before the
  deadline (final submissions 2026-12-14 [local]).
- Only one item fixes a measured fault: the encoder fine-tune trained on tier A (truth listed .940 against .817,
  "part leak, part Enamine", the split unknown [local]).
- When the new chain reaches the board, a loss or gain cannot be assigned to split, length or Multiplex. This is
  the pattern of the ranker night (lesson 8: one located cause per run).
- **Change:** three steps, each with its own read. (a) Role table + encoder hold-out, Multiplex out everywhere,
  today's lengths. (b) Training-length runs. (c) Multiplex as one arm per training, last ("data size last lever").

### 2. Multiplex goes into the ranker against the plan's own label rule

- The joint and the shipped bank take no-isomer rows only, because positional labels are often wrong. The ranker
  takes all 8,033 replay molecules as truths, and its job in class 2 is ordering same-formula isomers.
- Nothing in `scripts/` or `src/` reads "known isomers" [code]; the replay build has no label filter. 42% of
  Multiplex spectra have 5 or more known isomers [local].
- The one measured arm, `full-multiplex-e4`: held-out class-2 novel .740 against .752, COCONUT .646 against .669;
  validation class 2 +1.0 [local]. As a default it becomes about 6,973 of about 28,500 lists [est.], Orbitrap
  positive, narrow conjugate chemistry, with no share setting left to hold it down.
- **Change:** ranker takes Multiplex replay molecules with no known isomer only, as an arm on the re-baselined
  ranker, not a default. Same rule in every training: one certainty rule, not a per-training table.

### 3. Natural-product loss is counted in structures, not in information

- The hold-out takes about 5,000-6,000 of about 8,400 labelled COCONUT structures outside MassSpecGym training
  [est., background reports]. The COCONUT structures it returns to training are inside MassSpecGym training, which
  the released MIST, GLACIER and ICEBERG weights already knew [inference].
- So until the last week every board slot ships encoder, MIST and joint without most of the natural products that
  are new to them, on a natural-product test. "Same as today" holds for the count only.
- The need for that many ranker lists is not measured; the read that measures it sits at step 5, after all the
  retraining.
- **Change:** run the half-against-all ranker read now, on today's tier A caches (two trainings, 12 min [local
  rate]), with equal step counts (half the lists at 4 epochs is also half the steps). Flat: the additions serve only
  as read rows (30 → about 300 novel COCONUT class-2 rows [est.]), so hold out a read-sized part. Rising: add the half.

### 4. The final refit ships without a read

- The refactor checked the refit on the sealed replay. The two-role default dissolves the sealed sets and puts
  nothing in their place; after the refit every labelled molecule is trained on.
- The ranker never sees a refit chain's inputs; lengths were picked on about 7.6% less data [est.].
- One board slot on about 124 public molecules (31% of about 400 [local]) is the only check, in the last week.
- **Change:** run the refit as soon as the joint length is picked, not in the last week, so it gets board slots as
  single-change diagnostics; name the two final picks now as refit and non-refit.

### 5. "Both memorize little" is narrower than stated

- **Clean:** truth similarity, about +.01; on a new spectrum of a trained structure it is +.080 against +.079
  unseen (ICEBERG, MSnLib) [local, `summary.json`].
- **Not readable:** margin and isomer RR. Decoys come from tier A's mined negatives [code, `probe.py`], so seen
  lists are easy before any fine-tune: released ICEBERG margin .168 seen against .053 unseen, RR .907 against .743
  (`enveda-180`) [local]. "Upper bound" is asserted, not shown; the +.03 excess is 60% of the unseen MSnLib
  margin (.053) [local].
- **Missing:** only [M+H]+, only Enamine and MSnLib. No natural-product group, no other adduct. Yet the molecules
  ICEBERG saw inside the new hold-out are exactly the COCONUT additions, so seen state lines up with the board's
  kind of truth.
- GLACIER was probed at 1.6 passes; the plan trains up to 4. Its probe has no new-spectrum group and does not
  check which structures the capped draw used [code].
- **Change:** either retrain ICEBERG on the roles at its picked 1 + 2 epochs (about 3 h [est.]), or rerun the probe
  with decoys mined the same way for both groups and a COCONUT group; rerun it on GLACIER's picked branch.
  With challenge 3's "flat" outcome there are no additions and the ICEBERG question disappears.

### 6. The read fold scatters the test-like rows

- Inner folds are by hash, so the 332 timsTOF and the 59 fall a fifth each into fold 0: about 66 and 12 [est.].
  Every hidden query is timsTOF (lesson 4), and lesson 3 asks for reads sized to the question.
- Preranking models hold out all five folds, so restricting their reads to fold 0 buys only the "at most 1 point"
  pick-bias guard [est.] at the price of 5× fewer scarce rows.
- **Change:** put the 332, the 59 and every held-out `enveda-np-examples` structure in fold 0 by rule.

## Smaller issues

- "Held out by every preranking training" is false for ICEBERG (the COCONUT additions), the pre-ranker and the
  champion fits (fitted on fold-0 validation tables) [local]. Say so in the roles table.
- The champion reference row has no clean local read: its scorer is in sample on the 332 and its models trained on
  the additions. State which rows carry it (the 332 / 59 slices out of fold, visible test, board).
- "The 332 and the 59 included" against "outside MassSpecGym's training fold": which rule wins is not stated.
- Read fold size is unchecked: about 2,100 non-Enamine in fold 0 [est.] against a nested 2,048; `enveda-np-examples`
  first may be about 10. Count before fixing 512 / 2,048.
- The Multiplex shared-formula cut may empty the training part (combinatorial conjugates share formulas); the plan
  has no fallback if the count is small.
- Multiplex in the shipped bank cannot be read locally; it is one single-change board slot, not part of the refit.
- Preranking K-fold "not closed": about 7 h a fold plus about 34 h of draws [est.], void at each joint swap, and a
  read from 12k to 23k lists says little about 270k mostly Enamine and MSnLib lists. Close it.
- Decoder pretraining never saw hold-out truths but did see board class-2 truths (pool rows); the plan drops this
  known reverse gap without a line.
- Today's fold 0 and the new inner fold 0 are different sets; keep a flag for today's 990 so one paired read
  against old numbers survives.
- The novel flag moves when Multiplex enters training: novel reads before and after are different rows.
