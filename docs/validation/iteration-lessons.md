# Iteration lessons

Process rules learned the hard way. Each rule names the episode it comes from, so it can be checked against the evidence.

## From the one-model ranker (2026-11-18 to 19)

**The episode.** Over one night, 22 ranker arms trained against `full-e4`, and none beat it on validation board-like.
`full-e4` then scored .356 on the board, against sub 19's .431. The next day, six targeted runs fixed most of
the local defects (pre-ranker lists, reference peaks, all-peak matches, own-reference lists, single-spectrum blocks).
Evidence: [diagnosis](runs/one-model-ranker/board-diagnosis.md), [runs](runs/one-model-ranker/board-runs.md).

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
   clearest warning of sub 27's loss, and it was overruled by validation board-like. *2026-11-27 amendment:* do **not**
   apply a `.99+` visible-test floor to the one-model ranker — `data/raw/test.parquet` is 400 synthetic `train.parquet`
   `enveda-180` rows, where our top rankers (`s65` `.455`, `s53` `.449`) score `.827`/`.830` visible while `.996–1.000`
   visible runs (`s56/s57/s59/s60/s66/s67`) drop to `.405–.426` LB; use the 2-stage external OOD framework in
   [ood-validation.md](../research/evaluation/ranker-board-calibration/ood-validation.md#why-standard-local-mrr-and-testparquet-fail)
   instead.
8. **Diagnose with the board result, then fix the cause.** The .356 was the most informative result of the episode
   because it was turned into located causes with sizes. Each later run targeted one of them.

## From the ranker input factorial (2026-11-28)

**The episode.** Subs 69–73 crossed two retrieval joint models (each with its own bank extra) with two rankers, each
paired with the GLACIER store its training peaks came from. Same kernel otherwise (priors-v2, zero-shot derivatives,
`--network`). Public scores, entries in the [ledger](submissions.yaml):

| Retrieval joint ↓ / ranker → | `fold0-priors-e4` (s53) + `casmi-glacier-v14` | `w12-clean-ret-r1` (R1) + `casmi-glacier-roles` |
|---|---|---|
| `casmi-joint-novo-roles` | 69: **.455** | 71: .440 |
| `casmi-joint-clean-fold0` | 73: .447 | 70: .443 |
| `casmi-joint-novo-roles`, GLACIER swapped to `glacier-roles` | 72: .414 | |

9. **A ranker ships only on the inputs it was trained on.** Its checkpoint is bound to the GLACIER store that made
   its training peaks and to the retrieval joint model (and bank extra) that made its training lists. Feeding s53's
   checkpoint `glacier-roles` peaks cost .041 (72 vs 69); moving it onto the clean joint model cost .008 (73 vs 69).
   R1 likewise did better on its own clean lists (70 vs 71). Never swap a GLACIER store, joint model or bank extra under
   a trained ranker as a "free" improvement; a new upstream component needs a ranker retrained on its outputs.
10. **Compare rankers only on their matched packs.** Matched, s53 beats R1 by .012 (69 vs 70). The off-diagonal corners
    (71, 73) measure the mismatch, not the ranker, and splitting a confounded submission with them answers nothing
    about the component. Plan a split as a matched pair: the new ranker on its own inputs against the incumbent on its
    own.
11. **The visible test did not see these losses.** Sub 72 read .822 visible against 69's .825, yet lost .041 on the
    board; the clean-joint subs read .868–.878 visible and lost. Commit-run visible only catches breakage (rule 7).
    The Stage B OOD gate called sub 68's loss but predicted a gain for D1-1 (3P_ME +1.05 against s53's +.52), which
    scored .443 against s53's .449; it is a signal, not a submission decision.
12. **Check code against the joint model before pushing.** The live code cannot load `casmi-joint-novo-roles`
    (encoder context 100 vs 98); sub 68's code snapshot (`casmi-ranker-track-a-e4`) loads it and both the R1 and s53
    checkpoints. A kernel that combines a roles-era joint model with a live-trained ranker uses that snapshot.

## From the upstream rebuild (2026-11-29 to 30)

**The episode.** Subs 79, 80 and 81 put the rebuilt fold-0 GLACIER and then the rebuilt joint under sub 69's recipe; all
three lost ([reads and board results](runs/upstream-rebuild-reads.md#glacier-in-69-and-the-definitive-kernel-2026-11-30)):
sub 79 (new GLACIER store and a ranker retrained on it) .425, sub 80 (the mask-seen twin) .409, sub 81 (definitive kernel)
.412, against sub 69's .455.

13. **A ranker retrained on identical inputs swings the board by ±.010–.020** (user, 2026-11-30): `glacier-roles` +
    `joint-novo-roles` gave subs 58 / 68 / 71 at .421 / .432 / .440; `--mask-seen-forward` was +.004 in 75 vs 76 and −.016
    in 79 vs 80. Sub 81's −.013 against 79 is inside that band. A single-slot difference under about .02 that includes a
    ranker retrain is not a decision; the 5-fold ranker ensemble is the planned way to cut this variance.
14. **Separate what a slot changes.** Sub 79 changed GLACIER, its store and the ranker's training pack at once, so its −.030
    cannot be assigned to the GLACIER. Sub 80 split the mask-seen variable only; sub 81 kept 79's GLACIER and changed the
    joint, so 81 vs 79 isolates the joint.
15. **Local gates did not track these swaps.** Only list recall (reframe Hit@100) followed the board; the GLACIER score,
    decoder p̂ and ranker 3P_ME / 4P_ME did not, and sub 81 lost despite a local board-like MRR@25 of .648 (79's ranker:
    `clean hold-outs`, `bench exclusions`, `dropped rows` also lost on the board.

## From S110 (S94++ v2) board drop (2026-12-06)

**The episode.** `S110` (`s94pp-v2-inner0`, `c985aa7`, single `inner0` ranker/unit, `rrf_k=0`) beat `S94` on 11/12 `native-gate` slices and Pack-0 Board-like (`+0.0069` over 5 packs), yet scored `.451` public LB (`-0.015` vs `S94 .466`, `-0.019` vs `S98 .470`). Forensic audit ruled out packaging/inference bugs (`unit{0..4}` bit tables, `POOL_KEYS=False`, feature builders, `40/40` parity, and `10/10` visible predictions match training cleanly).

16. **`enveda-180`-heavy Pack-0 gains hide out-of-distribution collapse.** Pack-0 novel lists are `70%` `enveda-180`; `S110` went `+135` net Rank-1 on `e180` while going `-23` on `non-e180` and losing `-.0141` Board-like (`-.0262` W1) across 5 packs on `riken/mb/mona/msdial`. Never override `W0_tnoec_non_e180_5p` (`.8703 -> .8250`) or `W0_coc_p0` (`.8576 -> .8356`) failures with `e180`-skewed Board-like aggregates; `81.2%` (`39/48`) of `S110`'s Pack-0 `W0 non-e180` regressions discarded a bank truth (`100%` spectral hit) for a non-bank same-formula isomer.
17. **Measure the zero-shot derivative path and bank stealing on the actual Kaggle distribution.** Training with `ABSENT_PRIOR_SHARE=0.10` (`gate4_c2u_shift_mean = -0.0762`) penalized zero-shot `fp_055` derivatives invisible to Pack-0, cutting `Class 3 novel COCONUT` MRR@25 by `-.0109` (`-.0465` on derivative truths), while `S110` also collapsed `rolled` priors (`W1 2d .443 -> .277`), regressed on single-energy (`-26` net R1) / 1-scan (`-22`) spectra, and raised `C2-3 timsTOF r1_bank` steal (`.067 -> .076`). Require **`non-e180` 5-pack Board-like**, **`riken/mb/mona/msdial`**, **`C2-3 timsTOF r1_bank`**, and **zero-shot `fp_055` Class-3 novel COCONUT** as hard Go/No-Go gates.
18. **Final 5-fold decision rule on `S111` (`S94++ v3`):** `S111` fixed `56.8%` of `S110`'s `non-e180` regressions and surged `+.0509` on `riken/mb/mona/msdial`, but flags `W0_e180 = .8322`, `r1_bank = .083`, `shift_mean = +.1547`, and `non-e180 timsTOF -.0010` vs `S94`. Go on `v3` 5-fold only if `S111 >= .468` (plus clean `fp_055` Gate A2/A3); at `.465-.467` hold/hybrid only; at `<= .464` hard rollback to `S98 (.470)`.
