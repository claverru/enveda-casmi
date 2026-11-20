# Iteration lessons

Process rules learned the hard way. Each rule names the episode it comes from, so it can be checked against the evidence.

## From the one-model ranker (2026-11-18 to 19)

**The episode.** Over one night, 22 ranker arms trained against `full-e4`, and none beat it on validation board-like.
`full-e4` then scored .356 on the board, against sub 19's .431. The next day, six targeted runs fixed most of
the local defects (pre-ranker lists, reference peaks, all-peak matches, own-reference lists, single-spectrum blocks).
Evidence: [diagnosis](../ongoing/ranker-board-diagnosis.md), [runs](../ongoing/ranker-board-runs.md).

1. **Find the ceiling before running arms.** Before tuning a model, check that the truth is in its candidate list
   and that the evidence that would rank it is in its inputs. The night's arms all shared lists that missed a fifth of
   novel COCONUT truths and gave lookups no measured peaks, so no arm could move the board. Read the truth-listed share
   by row group (check 1) and what evidence the lost rows lack, first and on CPU.
2. **One aggregate metric hides its own blind spots.** Board-like dropped the documented novel class-2 rows, where the
   ranker lost, and held 24 class-1 rows. Before trusting a metric, list which rows it covers. Then read the
   decision paired against the incumbent on every row group that the board weighs (check 3), with better/worse counts.
3. **Size the read to the question.** A 24-row read cannot rank lookup changes; the 933 held-out class-1 lists can.
   When a small read and a large one disagree (validation class 1 against held-out lookups), trust the large one.
4. **Split "not lower" reads by what the board contains.** Every hidden query is timsTOF. A drop that sits only in
   non-timsTOF rows is not a board condition (`single-spectrum-blocks-e4`), and a gain that sits only in them is not
   a board gain (`one-class1-list-e4` raised non-timsTOF no-copy and lost timsTOF no-copy).
5. **A sudden jump is a shortcut until shown otherwise.** `own-timstof-reference-e4` went .453 → .978 on
   own-reference lists because the truth's block was half-size. When a read jumps, check that wins follow the
   evidence: split them by whether the truth leads on spectrum, and look for a feature that differs between truth and
   decoys by construction.
6. **Ask what the training draw now teaches.** Adding lists at a fixed class share dilutes every other list in that
   class. Read the share of each list type before and after (reviewer's dilution read).
7. **Heed the closest proxy of the hidden set before submitting.** The visible test (.793 against .998) was the
   clearest warning of sub 27's loss, and it was overruled by validation board-like. A ranker run needs the visible
   test at .99 or above before it counts.
8. **Diagnose with the board result, then fix the cause.** The .356 was the most informative result of the episode
   because it was turned into located causes with sizes. Each later run targeted one of them.
