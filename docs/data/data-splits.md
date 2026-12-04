# Data splits and data per training (from 2026-11-20)

The one split every training uses from now on, replacing the fold-0 validation draw, tier A (`held_out.parquet`),
the per-script `--held-out` flags and the read-time MassSpecGym filters. Decided 2026-11-20 by the Research session
on the user's request ("we need to put our shit together"). Hold-out = hash fold 0 of 5 (user: K = 5, and the ranker needs more lists, so no step-0 read). Review: [challenges](../research/review/2026-11-20-data-splits-review.md) (adopted: Multiplex label rule in the ranker, narrower memorization claim, refit board check, test-like rows in the read fold; not adopted: staging, user 2026-11-20). Background: [split design](../research/review/2026-11-20-split-design.md),
[split refactor](../research/review/2026-11-20-split-refactor.md),
[data per training](../research/review/2026-11-20-data-per-training.md). Where they disagree, this page wins.

Vocabulary: **preranking trainings** make candidates or ranker inputs; **ranking trainings** is the one-model ranker.

## Roles

One table, `data/prepared/roles-<hash>/roles.parquet` (registry entry), keyed by structure, metric key and raw
InChIKey first block; built once by rule, no seeded draw over ids. One function in `training/lightning.py` reads it;
every training script uses it.

| Role | Members | Used by |
|---|---|---|
| **Hold-out** | Hash fold 0 of 5 (today's `split_hash` % 5, so today's validation, the 332 timsTOF held-out and the 59 natural products are in it; user: slices, no sealed role), whole: 54,650 labelled, MassSpecGym training structures included and flagged (user, 2026-11-20; see [MassSpecGym flag](#massspecgym-flag)), plus Multiplex's 8,033 replay molecules (pool rows, external). Built: `data/prepared/roles-v1-b3578b55c159/roles.parquet` (`scripts/tools/build_roles.py`). Inner fold 0-4 by hash | held out by the encoder screen, MIST and joint (GLACIER and ICEBERG: shipped checkpoints for now, see below); the ranker trains and reads on it |
| **Training** | Folds 1-4 (the 4 hold-out structures whose InChIKey first block also lies in training move here), plus Multiplex's training part (below) | preranking trainings |

- **Read fold** = hold-out inner fold 0, labelled members only, with the 332 timsTOF held-out and the 59 natural
  products placed in it by rule (a hash would leave about 66 and 12), `enveda-np-examples` first, then non-Enamine,
  nested 512 / 2,048: every preranking read, cooldown pick and ranker arm read. MassSpecGym is a flag, not a filter
  (below).
- <a id="massspecgym-flag"></a>**MassSpecGym flag (user, 2026-11-20).** The released MIST, GLACIER and ICEBERG
  weights trained on MassSpecGym's training fold; 4,533 of fold 0's structures are in it, among them 230 of the 250
  `enveda-np-examples`, 51 of the 59 and 127 of the 332. Moving them to training would have emptied the test-like
  sets, and the encoder screen does not start from MassSpecGym weights, so they stay in the hold-out, flagged:
  - encoder screen: ignores the flag;
  - MIST and joint: their deciding slices exclude flagged rows; the test-like sets (the 332, the 59,
    `enveda-np-examples`) are reported beside them as their own slice;
  - ranker: flagged structures are truths only in the class-1 world (at test, class-1 truths have public spectra,
    many of them MassSpecGym molecules), never in class-2 or class-3 lists; this narrows today's
    `sets.blocked_structures`.
- **Preranking K-fold later:** folds 1-4 are the other four folds; the models trained now are fold 0's. Tier A
  structures outside fold 0 return to training.
- **Slices:** every hold-out row carries flags (library, timsTOF, `enveda-np-examples`, COCONUT, undocumented, novel,
  Multiplex, Enamine, membership of the 332 and the 59) so each read reports the subsets that matter for its
  decision; the 332 and the 59 are named slices, not a separate role.
- **Validate only what decides (user, 2026-11-20):** each training validates only on its deciding slice(s) below,
  nested in read order; nothing else is validated per checkpoint. Other slices are read once, on the picked model,
  only if a decision needs them. **Each training decides on the slice closest to its job on the board:**
  - Encoder screen and MIST, for bits (and formula): **novel, non-Enamine** (MIST also outside MassSpecGym); bits matter for unseen structures
    (classes 2-3), where chemistry like the board's matters most.
  - Encoder screen, for retrieval only: **timsTOF queries**; class-1 lookups match the board's timsTOF spectra
    against library spectra.
  - Joint: **novel non-Enamine outside MassSpecGym**, the same slice as MIST, with natural products beside it (novel
    natural products are only 915 in the hold-out and 201 in the read fold, too few for the deciding read).
  - GLACIER and the ICEBERG intensity network: **COCONUT truths**, per adduct; the ICEBERG generator decides on
    fragment coverage of the truth (its gap read) on the same slice; they separate isomers among class-2 candidates, about 80%
    COCONUT on the board [local estimate].
  - Ranker: **board-like** (novel plus undocumented class 2), with timsTOF beside it.
  - Sizes: encoder bits and formula on all novel non-Enamine read-fold molecules, retrieval on the first 2,048
    timsTOF queries in read order; MIST on its deciding slice (1,592 with lists); joint de novo on the deciding 512.
  - **The joint also reads its encoder and MIST:** it trains them with the decoder loss, so their formula, bits and
    retrieval can fall. Each joint read adds the encoder and MIST reads above (their deciding slices only); a joint run is kept only if de novo rises without them falling clearly. The encoder and MIST stay
    unfrozen: freezing was level on de novo (found@16 .294 against .297, [modular pipeline](../validation/runs/modular-pipeline/overnight-frozen-encoder.md#1-frozen-encoder-0003-0044-passes-new-base)),
    and retrieval from the jointly trained encoder was the whole +.022 of submission 19 on the board.
- **Enamine stays in the ranker's lists:** fold 0 is about 70% `enveda-180` [est.], tier A was about 61%; the arm
  without Enamine truths (`no-enamine-e4`) read board-like −4.2 ([ranker follow-ups](../validation/runs/one-model-ranker/tier-a-followups.md)).
- E180 replay, TIMS-Bench spike-ins and the visible test stay external replays; nothing is picked on them.
- **Multiplex training part:** Multiplex structures not in the replay set and **not sharing a formula with a replay
  molecule** (wrong positional labels would otherwise leak replay truths; count first). Per-row label certainty flag
  from "known isomers: n" in the record name.

## Data per training

| Training | Trains on | Holds out | Reads / picks length on | K-fold later |
|---|---|---|---|---|
| GeMS-A encoder pretraining | external unlabelled spectra | nothing | through the encoder fine-tune | No |
| Decoder pretraining | PubChem + COCONUT structures not labelled | nothing | decoder benchmark (moves from fold-1 structures to the training role) | No |
| Labelled encoder fine-tune (the encoder screen) | training role, every library; Multiplex: formula target every row, bit target no-isomer rows (user: bit targets in the encoder screen too) | hold-out (fixes today's tier A leak) | read fold: formula top-1, bit recall, true mass, retrieval || Possible: folds 1-4 later |
| MIST fine-tune | training role, test adducts; Multiplex no-isomer rows | hold-out | read fold: novel isomer RR || Possible: folds 1-4 later |
| Joint fine-tune | MIST's rows with a decoder graph; Multiplex no-isomer rows only | hold-out | read fold: novel p̂, p̂, true mass at 2,016 × 16 || Possible: folds 1-4 later |
| GLACIER fine-tune | now: the shipped checkpoint. Pending: training role, test adducts; Multiplex none (no energy; only its missing-energy band, which the ranker never asks) | pending: hold-out in the length run; all-data retrain undecided | read fold: isomer RR, `enveda-180` entropy | No |
| ICEBERG, two trainings: fragment generator, then intensity network on the picked generator's fragments | now: the shipped checkpoints. Pending: training role, rows with an energy and a MAGMa tree; Multiplex impossible (no energy, no MAGMa trees) | pending: hold-out in each length run; all-data retrain undecided | read fold: isomer RR per adduct | No |
| Pre-ranker, champion stack fits | frozen as they are | — | — | No |
| **One-model ranker** | hold-out lists, three worlds; Multiplex replay molecules with no known isomer only, in the class-2 world, as an arm against without (the all-8,033 arm read −1.2 novel, −2.3 COCONUT on held-out class 2) | — | arms and submissions: train folds 1-4, read fold 0 (the five-fold cross-fit was dropped, user 2026-11-24: never run, and every submission shipped a fold-0 model) | Inner folds only |

- **Update (user, 2026-11-23):** GLACIER now trains on the training role and feeds ranker training
  ([GLACIER fine-tune](../validation/runs/glacier-finetune.md)); ICEBERG is inference-only, trained once on almost
  everything with a minimal hold-out ([training length](../validation/length-recipe.md)). The rest of this item is the 2026-11-20 rule.
- **GLACIER and ICEBERG (user):** for now the shipped checkpoints stay, for every cache and the ranker. They held out
  only today's validation and tier A, so they saw most of fold 0; their truth-similarity leak measured about .01.
  **Pending, last:** their training-length runs holding out the hold-out (length and read), ICEBERG as two runs
  (generator first, then the intensity network on its fragments; a new generator means a new intensity run), then
  maybe the shipped versions retrained on everything (undecided).
- **No final refit for encoder, MIST and joint (user):** they are preranking K-fold candidates, so the fold-0
  models ship as trained (80% of the labelled data); a later preranking K-fold trains folds 1-4.
- **Bank, kNN memory, analogue store:** membership follows the role while training (training role only) and every
  labelled spectrum at shipping. Planned, not yet shipped (the roles joint's bank is labelled-only, 2,490,309 spectra;
  the host allows Multiplex as an inference-time reference, D/757307): Multiplex enters the shipped bank with its no-isomer rows only: a
  public library can make a test molecule class 1, while rows with known positional isomers would give confident
  wrong lookups. No local read can measure it (every validation truth is labelled).
- **Preranking K-fold:** open for later, on the same 5 folds. Forward models stay trained once; only the encoder →
  MIST → joint chain would fold (about 7 h a fold, plus de novo draws and predicted-peak stores for every molecule).

## Evidence: forward-model memorization (2026-11-20)

Same probe for both (`outputs/experiments/forward-models/{iceberg,glacier}-memorization/probe.py`, about 15 min GPU):
one spectrum per structure outside MassSpecGym training, truth plus the 15 most similar same-formula pool
structures, entropy similarity at the spectrum's energy. Fine-tuned minus released weights (the released saw none of
these structures), [M+H]+, 600 molecules a group; trained-on minus unseen = memorization.

| Fine-tuned − released, [M+H]+ | truth similarity ↑ | best-decoy margin ↑ | isomer RR ↑ |
|---|---|---|---|
| ICEBERG `enveda-180`, trained on / unseen | +.141 / +.132 | +.091 / +.062 | +.051 / +.116 |
| ICEBERG MSnLib, trained on / unseen | +.091 / +.079 | +.060 / +.028 | +.042 / +.089 |
| GLACIER `enveda-180`, trained on / unseen | +.169 / +.158 | +.126 / +.080 | +.067 / +.112 |
| GLACIER MSnLib, trained on / unseen | +.094 / +.085 | +.069 / +.032 | +.041 / +.059 |

Read only the truth-similarity column: both models score the true spectrum about .01 better on structures they
trained on than their gain on unseen ones, and not at all better on a new spectrum of a trained structure (ICEBERG
MSnLib). The margin and RR columns compare lists with different decoys, so they are not readable as memorization.
Limits: [M+H]+ only, Enamine and MSnLib only (not natural products), GLACIER at 1.6 passes.
Details:
[ICEBERG memorization read](../validation/runs/iceberg-generator-finetune.md#memorization-read-2026-11-20).

## What goes

`validation.folds`, the fold argument, `fold_rows`' seeded draw (the hash folds live on in the role table), `held_out.parquet` and the
`--held-out` flag of every script, `sets.blocked_structures` and the read-time "outside MassSpecGym training"
filters (the 990, validation-300). All validation reads since 2026-11-09 stop being comparable: re-baseline once
on the read fold. The board and the external replays stay comparable.

## Roadmap (user, 2026-11-20)

1. **Preranking, fold 0:** encoder screen, MIST, joint on the new roles, as below (GLACIER and ICEBERG keep their
   shipped checkpoints).
2. **Ranking:** train and iterate the one-model ranker on fold 0's lists.
3. **Maybe, preranking folds 1-4:** encoder screen, MIST and joint on the other four folds, at fold 0's picked lengths,
   for out-of-fold lists on every labelled molecule.
4. **Ranking** again, on the larger lists.
5. **Maybe, later:** retrain GLACIER and ICEBERG (length runs on the new roles), then ranking again.

## Order (phase 1)

Steps 1-5 are done; step 6 is GLACIER (done 2026-11-23, [GLACIER fine-tune](../validation/runs/glacier-finetune.md)) and ICEBERG (pending, [training length](../validation/length-recipe.md)).

1. **CPU:** build the role table; count the Multiplex shared-formula cut and the hold-out's library, timsTOF, Enamine and natural-product shares.
2. **Code:** the role function and the removals above, in one change.
2a. **Before any run (user, 2026-11-20):** finish the running CPU builds; profile and optimize the three runs
   ([speed audit](../engineering/training-speed-2026-11-20.md)); Research's review of the optimizations; the scoped cleanup of the split change;
   then a separate refactor that shares the optimization code across trainings (model-specific ones stay
   with their model). Research reviews both refactors; one commit at the end, before step 3.
3. **Training-length runs on the new roles** ([plan](../validation/length-recipe.md)): the encoder screen first (it leaked) and MIST,
   then the decoder's second pass and cooldown (user, 2026-11-20; the joint takes it only if the decoder benchmark's
   novel p̂ on the deciding slice beats `pretrain-full-t512-cool`), then joint.
4. **Hold-out caches:** de novo draws, GLACIER and ICEBERG stores for fold 0 from the shipped forward models (about
   2.5× today's tier A caches; 3.9× by molecules, [ranker fold-0 sets](../validation/runs/one-model-ranker/fold0-sets.md#cost)).
5. **Ranker re-baseline** on the new caches.
6. **Pending, last:** GLACIER and ICEBERG training-length runs on the new roles; whether they then retrain on
   everything is undecided.

## Results

- **Role table v1 (Main, 2026-11-20, flagged rows kept):** hold-out 54,646 labelled (4 moved to training for a shared
  InChIKey first block) plus 8,033 Multiplex replay; all of the 332 and the 59 held out; `massspecgym_train` 4,533 in
  the hold-out, 1,004 in the read fold; read fold 11,187 labelled; novel non-Enamine outside MassSpecGym in the read
  fold 1,635; novel natural products 2,162 in the hold-out, 503 in the read fold. Multiplex: 83,049 structures, 2,787
  labelled (keep their hash role), 14,197 cut for sharing a formula with a replay molecule, 58,032 to training, 7,230
  isomer-free in every record. Leak check on the training rows (1,793,581 rows, 215,385 structures): no overlap with
  the hold-out by structure, metric key or InChIKey first block; the bank holds no hold-out structure.

## Fold-0 zero-waste allocation (plan, 2026-11-27)

Plan of 2026-11-27 (the [phases that ran](../validation/runs/clean-fold0-phases.md); the Platt blend it names was removed on 2026-11-29): every compliant row either trains or validates out of distribution.

- **Upstream training (`folds 1–4` + full Multiplex):** Labelled `training` (`218,969` structures) + reclaimed `multiplex-v2` `training` (`~80,262` structures / `~255k` spectra, reclaiming `8,033` `hold-out` + `14,197` `cut` minus any `ik14` conflict with labelled `fold 0`; `+6,128` `isomer_free` structures, `+77%`).
- **Ranker OOF training (`50,609` → `64,338` mols, `+27.1%`):** All 5 inner folds (`0..4`) of `fold0/holdout` minus the `905` structures (`1,989` mols) overlapping `bench-{multims2,ext,ead}` (`62,384` mols) **+ `1,954` Bruker timsTOF molecules (`7,206` spectra) from `data/prepared/e180-replay` (Zenodo CC BY 4.0)**.
- **Shipped `--bank-extra` (`bank-extra-v2`):** Extend `bank-extra-v1` with the `7,206` Bruker timsTOF spectra (`1,954` structures) from `e180-replay` at test inference.
- **Unified external OOD validation (`bench-multims2` + `bench-ext`, confirmed on `bench-ead`):** **Both upstream models and the Ranker validate directly on the external OOD decider subsets** (`in_roles_train = 0`) instead of `fold0/holdout` `inner_fold = 0`—aligning every checkpoint pick with Public LB and keeping 100% of `fold0/holdout` untouched for Ranker OOF training.

Every compliant dataset row serves **either training or external OOD validation**—zero rows sit idle:

| Partition / Source | Structures & Molecules | Used For | Leakage & Hygiene Guarantees |
|---|---|---|---|
| **Labelled `training` (`folds 1–4`)** | `218,969` structures (`20,413` COCONUT, `190` `np_examples`, `146,517` `enveda-180`; `215,744` with valid Decoder graph) | **Upstream training:** GLACIER, MIST, Clean Encoder, Standalone Decoder, training-time kNN bank | **0 overlap** with `fold 0` hold-out by structure, `metric_key`, or raw `inchikey14` block; `in_roles_train = 0` across `bench-multims2`, `reframe-timstof`, `massbank-2026-np`, `bench-ead`. |
| **Multiplex `training` (`roles-v2` / `multiplex-v2`)** | `~80,262` structures (`~255k` spectra; `~14,110` `isomer_free` structures, reclaiming `8,033` `hold-out` + `14,197` `cut`) | **Upstream training:** Clean Encoder (formula on all rows; bits & retrieval on `isomer_free`) + Standalone Decoder (`isomer_free` graphs) | Reclaimed because `fold0/multiplex` is retired from both Ranker training (`s42` `−.002` LB) and validation (`Multiplex ∩ bench-* = 0` by `ik14`). Any `ik14` conflict with labelled `fold 0` stays excluded; labelled `fold 0` is unchanged, keeping `glacier-roles` and `finetune-merged-64-roles` 100% valid. |
| **Labelled `hold-out` (`fold 0`, non-bench)** | `53,741` structures / **`62,384` ranker mols** across **all `inner_fold 0..4`** (minus `905` `bench-*` `ik14` structures / `1,989` mols) | **Ranker OOF training** (`massspecgym_train` truths in World 0 only) + 2-scalar MIST Platt calibration (`a, b`) | **100% untouched** by upstream weights, upstream training kNN banks, AND upstream early stopping (since upstream validates on external OOD). Purges the `636` `bench-*` structures that leaked into `s41–s67` Ranker training. |
| **`e180-replay` (`data/prepared/e180-replay`)** | **`1,954` Bruker timsTOF molecules** (`7,206` test-adduct spectra, Zenodo CC BY 4.0) | **Ranker OOF training** (`62,384 + 1,954 = 64,338` total OOF mols, `+27.1%` vs `s53`) **+ shipped `--bank-extra` (`bank-extra-v2`)** | Absent from `train.parquet` (100% OOF from all upstream models and training banks) and **`0` `ik14` overlap** with `bench-{multims2,ext,ead}`. |
| **External OOD benchmarks (`bench-{multims2,ext,ead}`)** | `1,499` unique `metric_key`s (`741` MM2, `804` EXT, `573` EAD) | **All upstream & downstream validation:** `MM2 + EXT` (minus `34` `casmi2022` train keys for upstream) selects checkpoints; untouched `EAD` confirms before submission | **100% `ik14`-disjoint** from upstream training (`MM2`, `reframe-timstof`, `massbank-2026-np`, `EAD`) and 100% `ik14`-disjoint from Ranker OOF training (`0` overlap). |

### Bench contamination by alternative keys (2026-11-27)

**Bench contamination (found 2026-11-27 by the Phase 3 review, checked).** No bench molecule's `metric_key` block is a
training structure, as `in_roles_train = 0` says. Against the training structures' alternative keys (`raw_keys` in
`roles-v2`, other tautomers and stereo forms), though:

| Bench | Molecules matching a training structure |
|---|---|
| `bench-multims2` | 172 of 741 |
| `bench-ext` | 34 |
| `bench-ead` | 137 of 573 |

`bench-multims2` keys are also often not the canonical tautomer key the decoder's sampler produces. The encoder pick
stands, because np15 and the base trained on the same structures. The ranker's training data is unaffected
(hold-out only). Absolute OOD reads are inflated, though, so the Phase 4 gates are also reported on the subset without
these molecules. The decoder's OOD read set excludes them (587 molecules, not ~839).
