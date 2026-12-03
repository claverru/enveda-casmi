# One-model ranker fold-0 arms (2026-11-22 → 23)

The first fold-0 fits and the arm queue after the fold-0 ICEBERG store, with the night's results. Arm designs and
builds: [Multiplex and priors](fold0-multiplex-priors.md), [class-1 exact matches](fold0-class1-exact-matches.md);
the forward-model leak: [fold-0 forward leak](fold0-forward-leak.md); kernel stages: [fold-0 kernel](fold0-kernel.md);
the role-table GLACIER runs: [GLACIER-roles runs](fold0-glacier-roles.md). Sets and commands:
[ranker fold-0 sets](../../../ongoing/ranker-fold0.md).

Queue text as written on 2026-11-23:

The experiment queue once the fold-0 ICEBERG store finishes (about 04:40, 2026-11-23). Only the one-model ranker is
iterated. Ideas come from the [backlog](../../../backlog/untried-ideas.md#retrieval); training the ranker inside the joint
fine-tune is left out for now (user).

**Predates the 2026-11-24 fixes.** These fold-0 reads were taken on packs, lists and adduct priors built before the
[class-3, adduct and read fixes](implementation.md#class-3-fingerprint-ranks-2026-11-24), so their local numbers may be
inflated; board scores are unaffected.

## First fold-0 fits (queued 2026-11-22)

`outputs/training/logs/ranker-chain.sh` (user: train the ranker stack once GLACIER is done) waits for the hold-out
GLACIER store and references, pauses the ICEBERG build (it resumes from its chunks), then fits and scores
`runs/fold0-full-e4` (GLACIER peaks, 4 epochs, read on inner fold 0) and `runs/fold0-multiplex-e4` (the same plus
`--extra-root fold0/multiplex`), then resumes ICEBERG.

- **`fold0-full-e4`** (fit 12:33-12:50, 4,119 steps at 5.15/s; read `runs/fold0-full-e4/read-fold0.json`), MRR@25 on
  inner fold 0 against the base order, paired by molecule: board-like .624 against .481 (+14.2 ± .3); class 2 novel
  undocumented .818 against .494 (+32.5 ± .5); class 3 novel .413 against .357 (+5.6 ± .3); class 1 novel .771 against
  .719 (+5.2 ± .5), but class 1 with an exact copy .815 against .950 (−13.5 ± 1.1; timsTOF −20.5 ± 1.4). The ranker
  demotes exact library matches, the failure sub 27 showed on the visible test (.793).
- **`fold0-multiplex-e4`** (fit 12:53-13:09; `runs/fold0-multiplex-e4/read-fold0.json`), paired against
  `fold0-full-e4`: board-like level (−.0 ± .1; timsTOF +.2 ± .1); class 1 novel +2.2 ± .2 (exact copy +2.3 ± .6, still
  −11.1 against the base); class 2 novel undocumented −1.9 ± .2; class 3 +.2 ± .1. The Multiplex truths trade class 2
  for class 1.
- **Score average of the two (CPU read, 2026-11-22).** The mean of the two runs' `score` per candidate, paired against
  `fold0-full-e4`: board-like +.2 ± .1, class 1 novel +1.4 ± .2 (exact copy +1.6 ± .5), class 2 novel undocumented
  −.8 ± .1, class 3 +.3 ± .1. It sits between the two runs rather than taking the better of each, and it loses class 2,
  so it was not submitted.
- **Board (2026-11-22):** `fold0-full-e4` public .442 (visible .822), GLACIER peaks only: +.011 over the best stack
  without ICEBERG (19 and 21, .431), +.030 over the tier-A one-model ranker (31, .412), −.009 against the champion
  (38, .451, with ICEBERG). `fold0-multiplex-e4` public .440 (visible .863), −.002 against `fold0-full-e4`, as fold 0's board-like tie said. Pre-ranker depth on `fold0-full-e4` (43-45): 150 .441, 250 .439, 500 .442 (above 41 by less than .001): flat, so deeper pool lists add nothing on the board. The user dropped the stack refit on this
  result; the ICEBERG arms of this ranker are next once the hold-out ICEBERG store is built.

## Rules for every arm

- Parent: the best run so far, starting from `fold0-full-e4` (sub 41, public .442).
- Second submission (user, 2026-11-22): at 08:00 the best arm not yet submitted; if two promising arms come from different angles, combine them in one run first, even if it lands a bit after 08:00.
- Target (user, 2026-11-22): beat the champion stack (sub 38, .451), starting with the first ICEBERG arm; the stack's ICEBERG steps gave +.011 to +.018 over the same base (19 → 29 → 33).
- Read: `read_ranker_fold0.py` on inner fold 0, paired by molecule against the parent. Keep an arm when board-like rises
  and class 2 novel undocumented does not fall.
- Also show these slices:
  - lists whose best spectral cosine is under .90, where ICEBERG's gain came from in the stack;
  - class 1 exact copies, which a confident leader must not lose.
- Fits take about 17-25 min. CPU work beside a fit runs at 4 threads and nice 19.

## Lessons from the stack's ICEBERG submissions

| Sub | Change | Public ↑ | Use in ranker training |
|---|---|---|---|
| 14, 29 | released ICEBERG (14), then the generator fine-tune (29) | 14: −.004 against its parent; 29: .442, +.011 over 19 | the store uses the fine-tune (`iceberg-gen/inten`) |
| 29 → 33 | ICEBERG share .3 → .5 | .442 → .449 | ICEBERG is worth as much as GLACIER: give it a full peak view beside GLACIER |
| 33 → 35 | lock on confident leaders removed | below .449 | read class 1 exact copies; ICEBERG must not move confident leaders |
| 37 | forward models alone on unsure lists | .432 | ICEBERG adds to the priors, never replaces them; class 2 first |
| 33 → 36 | own collision energy | +.001 | held for later (user, 2026-11-22): exact own energy costs about 15 h more ICEBERG ([backlog](../../../backlog/untried-ideas.md#retrieval)) |

## GPU queue

| # | Arm | Change from parent | Code needed | Cost |
|---|---|---|---|---|
| 1 | `fold0-iceberg-e4` | `--forward-models '["glacier", "iceberg"]'` after `assemble` of the hold-out ICEBERG store | none | about 25 min |
| 2 | Multiplex without the de novo lesson | Multiplex truths stop teaching that the de novo leader wins ([closed](../../../backlog/closed-ideas.md#retrieval-and-ranking)): Multiplex as class-1 lists only, or Multiplex class-2 lists given same-formula rivals | built (2026-11-22): the second, by keeping the label's close isomers; it barely changes the lists. Built 2026-11-23: a third route, `--extra-novo-blind` ([arm 2](fold0-multiplex-priors.md#arm-2-multiplex-without-the-de-novo-lesson)) | about 25 min |
| 3 | Class-1 exact matches | `--reference-peaks` (measured peaks for labelled candidates), then `--own-reference` (timsTOF class-1 lists with their own second measurement) | reference peaks with ICEBERG built and checked on CPU (2026-11-22); own-reference rows: CPU stages built, GPU stages listed ([arm 3](fold0-class1-exact-matches.md#arm-3-class-1-exact-matches)) | (i) about 25 min; (ii) about 4-5 h of GPU builds (2.4 h more for the `--own-reference` flag), then about 30 min a fit |
| 4 | Depositor priors | PubChem `SID-Map` depositor classes as candidate prior columns: `spectral` (MoNA, MassBank and both NIST sources, allowed by the host, D/760328), `patents`, `medchem`, `vendors`, `natural_products`, `metabolomes` | built 2026-11-22 with 4b behind `--extra-priors` ([arms 4 and 4b](fold0-multiplex-priors.md#arms-4-and-4b-depositor-and-adduct-pattern-priors)). The earlier held read put the classes near chance and `spectral` as a likely leak ([depositor priors](../../../research/encoder/depositor-priors.md)); the user runs it anyway, the board decides | one fit with 4b, about 25 min |
| 4b | Adduct-pattern prior | log-likelihood of the molecule's observed adducts, and of its absent ones, under a model of each candidate, as candidate prior columns learned by the ranker (the public version gained +.003 at ranks 2-25 and lost .039 gated onto rank 1; [public pass](../../../research/review/2026-11-22-public-pass.md)) | built 2026-11-22 with 4 ([arms 4 and 4b](fold0-multiplex-priors.md#arms-4-and-4b-depositor-and-adduct-pattern-priors)) | same fit |
| 5 | Rank, then rerank the top 25 | two heads in one training: head 1 ranks the list, head 2 adds a residual on its top 25 (ICEBERG tokens there) | new model code | a day of code [est.], then a fit |


Item 4's CPU work runs beside items 1-3.

Commands below use `X=outputs/experiments/one-model-ranker`, `F=$X/fold0`, `N=roles`,
`J=outputs/kaggle/joint-novo-roles/dataset`, `G=outputs/experiments/forward-models`,
`P="nice -n 19 uv run --locked python -m scripts.adhoc"`. Add `--forward-models '["glacier", "iceberg"]'` to a fit when
arm 1 is kept.

## Run order tonight (2026-11-22/23)

`outputs/training/logs/arm1-chain.sh` (arm 1 after the hold-out ICEBERG store), then `arms23-chain.sh`:
`fold0-iceberg-reference-e4` (arm 3(i): ICEBERG beside GLACIER plus `--reference-peaks`, aimed at the class-1 exact-copy
loss) then `fold0-iceberg-priors-e4` (arms 4 and 4b: depositor and adduct-pattern priors, `--extra-priors`), then `fold0-multiplex-rivals-iceberg-e4` (arm 2 on the ICEBERG parent; its CPU check moved the de novo lesson
little, .550 → .529 top-de-novo truths, so it is the filler). Reads use `--common-lists`, paired against
`fold0-iceberg-e4` and `fold0-full-e4`. Arm 3(ii) (own-reference rows, about 4-5 h GPU, up to 56% of the class-1 draw)
is held unless reference peaks leave the exact-copy loss in place. Arms 4 and 4b run as one fit, `fold0-iceberg-priors-e4`.


### Results

- **`fold0-iceberg-e4` (arm 1, kept; 04:31-05:07, fit 32 min, 7,718 steps):** paired against `fold0-full-e4` on inner
  fold 0: board-like .630 against .624 (+.7 ± .1; timsTOF +1.1 ± .1); class 2 novel undocumented .821 against .818
  (+.2 ± .2); class 1 novel +1.9 ± .2 (exact copy .849 against .815, +3.4 ± .7, still −10.1 against the base); class 3
  +.4 ± .1; lists with best spectral score under .9: board-like +.7 ± .1. The gain sits mostly in class 1, not in the
  unsure class-2 lists where ICEBERG paid in the stack. Shipped as the night's first submission (05:03).
- **`fold0-iceberg-reference-e4` (arm 3(i), kept, new parent; fit 05:07-05:40):** `--reference-peaks` beside ICEBERG,
  the first run where measured reference peaks reach the batch (the copy bug fixed tonight). Paired against
  `fold0-iceberg-e4` on common lists: board-like .656 against .631 (+2.6 ± .1; timsTOF +4.4 ± .2); class 1 novel .904
  against .793 (+11.1 ± .4; exact copy .906 against .849, +5.7 ± 1.0; no exact copy +12.1 ± .5); class 2 novel
  undocumented +.1 ± .2; class 3 +.2 ± .1.
- **`fold0-iceberg-priors-e4` (arms 4 and 4b, kept; fit 05:45-06:17):** depositor and adduct-pattern priors on the
  ICEBERG parent. Against `fold0-iceberg-e4`: board-like +.3 ± .1 (timsTOF +.2 ± .1); class 2 novel undocumented .830
  against .821 (+.9 ± .2), class 2 novel +1.1 ± .2; class 3 +.3 ± .1; class 1 novel −.6 ± .2 (exact copy −1.3 ± .6).
  The first arm to move class 2; it costs class 1 a little, which reference peaks cover.
- **`fold0-iceberg-reference-priors-e4` (combination, kept, best so far; fit 06:21-06:54):** reference peaks plus the
  priors. Against `fold0-iceberg-reference-e4` on common lists: board-like .660 against .656 (+.3 ± .1; timsTOF +.3 ±
  .1); class 2 novel undocumented .826 against .822 (+.5 ± .2); class 3 +.4 ± .1; class 1 novel level (−.1 ± .2) but
  exact copies −2.0 ± .6 (.886 against .906). Against the night's start (`fold0-full-e4`, sub 41's model): board-like
  .624 → .660.
- **Then (`arms-e-chain.sh`):** `fold0-combined-multiplex-blind-e4`, the combination plus Multiplex lists with their de
  novo inputs zeroed (`--extra-novo-blind`), read against the combination.
- **`fold0-combined-multiplex-blind-e4` (not kept; fit 06:59-07:30):** the combination plus Multiplex lists with
  their de novo inputs zeroed. Against the combination: board-like −.5 ± .1 (timsTOF −.7 ± .1), class 2 novel
  undocumented −1.8 ± .2, exact copies +2.0 ± .5, class 3 +.3 ± .1. Multiplex lists cost class 2 even without the de
  novo inputs, so the loss is not only the de novo lesson.
- **08:00 pick:** `fold0-iceberg-reference-priors-e4`, sent to Submission at 07:36. Next: `fold0-iceberg-reference-adducts-e4`
  (the combination without the depositor columns), read against it.
- **Earlier plan (`arms-d-chain.sh`):** the priors arm on the ICEBERG parent; if it is kept, the combination
  `fold0-iceberg-reference-priors-e4` (reference peaks plus priors), read against `fold0-iceberg-reference-e4`.
