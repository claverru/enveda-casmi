# Split refactor, 2026-11-20

> Superseded by the decided spec [data splits](../../ongoing/data-splits.md) (2026-11-20); kept as background.

A full redesign of how the labelled data is split and used. It replaces the same day's
[split design](2026-11-20-split-design.md), which kept validation fixed; here past numbers stop being comparable and
there is one re-baseline. Read-only: docs, code and logs; nothing run, no parquet opened. Tags: **[code]**,
**[local]** our docs and logs, **[reported]** third party, **[inference]** my reasoning, **[est.]** estimate.
Preranking = every model that makes candidates or ranker inputs. Ranking = the one-model ranker.

## Verdict

- **Adopt the sketch's shape:** one role table by structure, three roles (sealed, hold-out, training), validation
  and tier A merged into one hold-out of about 20,000. The ranker's read grows from 990 molecules to the whole
  hold-out; the price is a pick bias of about 1 point on a fifth of it.
- **Four changes to the sketch:**
  1. **Keep today's held-out members; no redraw.** Today's checkpoints and stores stay valid on about 17,000 of them.
  2. **Weight by natural products, not timsTOF.** Non-Enamine timsTOF is drug-like GNPS; add COCONUT structures.
  3. **One read fold.** Fold 0 serves preranking picks and ranker arms; the full cross-fit only before a board slot.
  4. **Sealed means sealed.** No arm, rate or checkpoint is picked on the 59, the 332 or E180 again.
- **MassSpecGym is handled by membership:** the hold-out is drawn outside its training fold; every filter goes.
- **Refit the shipped preranking models on everything once, in the last week;** the ranker is not retrained.
- **Extra GPU over the training-length plan:** ICEBERG (about 3 h plus a 6-8 h store) only if the ranker keeps its
  peaks; 35 min per ranker decision; 10-12 h for the refit.
- **Every count here is an estimate from three ratios on disk;** the first migration step is the real count.

## What each training needs, and where today fails

Ranked by plausible board cost [inference]; no size is measured.

| # | Training | Needs | Fails today |
|---|---|---|---|
| 1 | Ranker, training lists | Inputs out of sample as at test; truths of the board's kind | The encoder start trained on tier A, so lists are cleaner than test: novel class-2 truth listed .940 against .817 on validation, de novo found .502 against .327 (part leak, part Enamine) [local]. 61% Enamine, about 1,500 natural-product truths [est.]. 3,687 held-out molecules unusable (MassSpecGym training) [local] |
| 2 | Ranker, decision reads | Enough rows per class, on molecules nothing was fitted to | 990 molecules: 24 / 206 / 349 novel rows, 30 COCONUT rows. Arms differ by 0.1-1.5 points where class 1 moves 18.7 points on 24 rows. So arms were picked on the sealed sets: +3 to +10 points there, −.019 on the board (sub 31) [local] |
| 3 | MIST, GLACIER, ICEBERG reads and picks | Held-out molecules their released starting weights never saw | 140 of validation-300 left after the filter. ICEBERG stops early on 4,000 tier A structures, the ranker's training molecules [local] |
| 4 | Encoder fine-tune, joint: reads and cooldown picks | A fixed nested set, paired by molecule | 503 / 2,008 are sound, but the joint's MIST starts from MassSpecGym weights and half these molecules are in its training fold [inference]. The training-length rerun as written repeats the encoder leak [code: the trainer has no hold-out flag] |
| 5 | Shipped models | As much data as possible | 21,377 structures held out (7.8%); about 4,700 (MassSpecGym training) buy the ranker nothing [inference] |
| 6 | Sealed checks | Never fitted or picked on | The 332 sit inside validation; stack scorers were fitted on them, ranker arms picked on them [local] |

GeMS-A and decoder pretraining need nothing from the split: no labelled spectrum or structure enters them [local].

## Design

### Roles

One parquet in `data/prepared/` with a registry entry: metric key, raw InChIKey first blocks, role, inner fold,
flags (Enamine, COCONUT, `enveda-np-examples`, timsTOF, novel). Matched by metric key and raw block, as
`finetune_glacier.training_rows` does [code]; the stricter role wins a conflict. Built once, no seeded draw over ids.

| Role | Members | Used for | Trained on by |
|---|---|---|---|
| Sealed | The 332 fold-0 timsTOF structures (244 GNPS, 60 `enveda-np-examples`, 28 Enveda-180 [local]), frozen. E180 replay, spike-in spectra and the visible test are external | Exact-kernel replay before a board slot; nothing is picked or fitted | Nothing, ranker and refit included |
| Hold-out | About 20,500 structures [est.], rule below, inner fold 0-4 | Preranking reads and picks (fold 0); ranker training and reads | The ranker only |
| Training | Everything else, with all of MassSpecGym's training fold and the spike-in structures | Preranking training | Every preranking training |

### Changes after review (2026-11-20)

- **Multiplex joins the data (user).** The Multiplex Synthesis Library
  ([audit](../external-spectra.md#multiplex-synthesis-library); CC0; 80,262 structures not in our labelled data,
  about 203k test-adduct spectra, positive Orbitrap only, positional labels often wrong) is added. Proposed roles: its
  8,033 replay molecules (pool rows, the board's class-2 kind) in the hold-out, the rest in training. Rows by
  label certainty, from the "known isomers: n" in the record names (proposal, not decided): formula targets take
  every row; the joint fine-tune, the forward models (GLACIER, ICEBERG) and the exact-structure parts take only rows
  with no known isomer (66,885 spectra, 25%); the fingerprint targets (encoder fine-tune, MIST) take every row or only
  the unambiguous ones, to settle on one read. A per-row certainty flag in the role table carries it.
- **Two roles, not three (Research session proposal, not yet decided).** The 332 join the hold-out and the ranker
  cross-fits on them; E180 and the spike-ins stay external replays.

### Hold-out members (a one-time rule)

1. Today's held-out structures (fold-0 validation and tier A) outside MassSpecGym's training fold and outside
   sealed: about 16,300 tier A molecules and about 800 of validation's 990 [est.].
2. Added from today's training molecules: every COCONUT structure outside MassSpecGym's training fold, not a
   spike-in structure, with an odd hash digit: about 3,000-4,000 [est.]. `enveda-np-examples` follow this rule.

No Enamine is added or released. Consequences [est. from 190 / 512, 990 / 2,008 and 3,687 / 20,000; count first]:

| | Today | After |
|---|---|---|
| Molecules the ranker can use | 16,305, plus 990 as a read | about 20,500 |
| Natural-product (COCONUT) truths among them | about 1,500, plus about 400 | about 5,000-6,000 |
| Enamine | 10,000 (61% of tier A) | 10,000 (about 49%) |
| `enveda-np-examples` (245 or 251 structures by source [local]) | 10 | to count: all have public spectra [local], so many may be in MassSpecGym training; if few remain, the sealed 60 stay the only test-platform read |
| Novel undocumented COCONUT class-2 rows to read | 30 | about 300 |
| Structures preranking never trains on; COCONUT ones | 21,377 (7.8%); up to 5,186 (4,157 + 1,029) [local] | about 20,800 (7.6%); about 5,000-6,000 |

- **COCONUT, not timsTOF.** The 26,534 GNPS `ToF` spectra are ion-mobility and ReFRAME records, "positive-mode
  drug-like", and on the 332 "GNPS and Enveda-180 timsTOF queries behave like the synthetic replay, not like the
  board's natural-product class 2" [local, bit pretraining, sub 18 diagnosis]. The earlier report's 1,850 additions
  were these. Enamine supplies the instrument, COCONUT the chemistry.
- **Kept members, kept Enamine.** Current GLACIER, MIST, ICEBERG and joint checkpoints, and today's ICEBERG store,
  stay valid on the kept molecules until each retrain; a redraw voids them at once. Worlds without Enamine truths
  read −2.2 points on validation class 2 [local, `no-enamine-e4`]; holding out 10,000 of 181,874 costs nothing.
- **The odd half** holds preranking's natural-product loss at today's level while the ranker's natural-product
  lists triple. It is membership, set once, not an arm.
- **MassSpecGym.** `sets.blocked_structures`, the `eligible` flag, the 990 and the validation-300 filter go. A
  class-2 or class-3 test molecule has no public spectrum, so it is outside MassSpecGym too [inference].
- **Seen state after the change.** A hold-out truth is unseen by the encoder fine-tune, joint, MIST, GLACIER and
  ICEBERG, starting weights included. Not fixed: decoder pretraining never saw it (labelled structures stay out of
  its cache [local]), while a board class-2 truth is a pool row it did see; fixing that needs a cache rebuild and
  about 14 h a pass, and E180 stays its only read. Class-1 test truths are seen by every model and hold-out ones
  are not; checked 2026-11-19 and set aside [local].

### One hold-out for preranking reads and the ranker

- **Read fold: fold 0.** Preranking reads use its non-Enamine molecules, `enveda-np-examples` first, then hash rank
  (today's `held_ranks` rule), nested 512 / 2,048 of about 2,100 [est.]. Cooldown picks and ICEBERG's early
  stopping read there. Folds 1-4 never see a pick.
- **Size of the bias.** Each of four models picks one of 6-9 neighbouring cooldown points on up to 2,048 molecules:
  at most about 1 point of optimism on fold 0 [est.], a fifth of the ranker's lists; every later preranking arm
  read there adds to it. The leak it replaces is 12 points (.940 against .817).
- **Free check.** The folds are one hash draw, so at each cross-fit the ranker's out-of-fold read on fold 0 is
  set against the spread among folds 1-4. A separate validation set would hold the ranker's read at 990 molecules.

### Ranker cross-fit

- The inner fold comes from other digits of `split_hash`; the fold config goes, `split_hash` stays.
- **Arm:** train on folds 1-4, read fold 0. One training, about 6 min (376 s for 4 epochs on 14,277 lists [local]);
  the read is about 4,100 molecules against 990.
- **Decision before a board slot:** five trainings, about 35 min; each molecule is read by the model that did not
  train on it. These are ranker trainings on fixed caches, not the upstream K-fold on the design's kill list.
- **Shipped ranker:** one training on all five folds at the fixed epoch count; the sealed replay is its check.
- **Prior-dropout rate:** read on the hold-out's undocumented class-2 rows, out of fold, not on the sealed sets.

## What it removes

- `validation.fold_count`, `folds`, `libraries`, `held_out`; the fold argument of `fold_rows` (about 40 call sites
  in 35 files [code]).
- `held_out.parquet` and the `--held-out` flag of 11 scripts: `finetune_glacier`, the MIST annotation and decoy
  builders, the ICEBERG data builders, `build_crossencoder_lists`, `build_flare_cache`, `mine_glacier_decoys` and
  the two fine-tune reads [code].
- Tier A as a saved seeded draw, its 14,277 / 2,028 split, tier B and the `control` stage.
- The MassSpecGym block and its filters; the ranker's validation set; ICEBERG's own stopping fold.
- Picks on sealed sets: the prior-dropout rule on the 59 / 332 / E180, `REFIT_EXCLUDE` refits.

## What the shipped models lose, and the final refit

- **Loss while iterating:** about 20,800 structures (7.6%), about a quarter of the labelled COCONUT structures
  [est.]; the same as today.
- **Refit: yes, once, in the last week.** Encoder fine-tune, MIST, GLACIER, joint and ICEBERG retrain on training
  plus hold-out at their picked lengths; sealed stays out; the ranker is not retrained. This is the usual stacking
  recipe [reported, Wolpert 1992]. The ranker's inputs stay out-of-sample-like because a class-2 or class-3 test
  molecule is unseen by any model, refit or not.
- **Its read:** the sealed replay, refit against not, then one board slot with that single change (user's
  approval). The two final picks can be the pair; final submissions close 2026-12-14 [local].
- **Not earlier:** every preranking change would need two chains. **Risk:** lengths were picked on 7.6% less data.

## Costs

Hours are [est.] unless marked. "Plan" = the [training-length plan](../../ongoing/training-length.md).

| Item | GPU | Extra over the plan |
|---|---|---|
| GLACIER, MIST, encoder fine-tune, joint runs | as the plan (about 2, 2, 1.2 and 4 h plus cooldowns) | none |
| Decoder second pass; GeMS-A | 12.6 h + 1.3 h; — | none, both split-blind |
| ICEBERG generator and intensity at the measured 1 and 2 epochs | about 3 h (46 and 45 min an epoch [local]) | **all; only if the ranker keeps ICEBERG peaks** |
| ICEBERG store for the hold-out | 6-8 h (8 h logged in fp32 for 22,236 molecules, TF32 +40% [local]; Main counts about 12 h) | same condition |
| Joint pack, lists, de novo draws; GLACIER store | about 9 h, 5 of them GPU (7 h for tier A); about 2 h (1.5 h [local]) | due at the joint and GLACIER swaps anyway |
| Ranker arm / decision | 6 min / 35 min | +29 min a decision |
| Final refit; code | 10-12 h; about one day, no GPU | all, once |

- **No longer comparable:** every validation read since 2026-11-09 (503 / 2,008, validation-300, the 990, the
  1,620-row table and its .420 bar, tier A held-out reads). **Still comparable:** exact-kernel replays on the
  sealed sets, the visible test and the board.
- **The one re-baseline:** each model's cooldown branch at today's length from its training-length run; ICEBERG's
  current checkpoint on fold 0's kept members; the ranker's current recipe (`referenced-class1-e4`) cross-fit once.
  The champion stack's scorer was fitted on fold-0 validation tables, so its rows are the sealed replays and the board.

## Migration order

1. **Now, GPU:** the decoder second pass; it does not depend on the split.
2. **Counts on CPU:** hold-out candidates by library, COCONUT, Enamine, timsTOF and MassSpecGym fold;
   `enveda-np-examples` outside MassSpecGym training; sealed overlap; MAGMa labels of molecules returning to training.
3. **Role table, registry entry, code,** before any other training-length launch. A GLACIER or MIST run on the
   old lists trains on the additions and its picked branch ships as is; an encoder run repeats the tier A leak.
4. **Training-length runs in the plan's order** (GLACIER and MIST, encoder fine-tune, joint), reads on fold 0.
5. **ICEBERG retrain and store,** if today's ICEBERG arms keep its peaks in the ranker.
6. **Hold-out caches** on the new chain, the ranker re-baseline (five trainings), then arms on fold 0.
7. **Sealed replay, then a board slot.** In the last week, the refit and its board slot.
