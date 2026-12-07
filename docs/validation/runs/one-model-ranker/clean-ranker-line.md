# Clean ranker line: S90 to S97 (2026-12-01 to 03)

The one-model ranker runs that led from the clean ranker (S90) to the five-inner-ranker kernel (S95), moved from the
ranker queue on 2026-12-03. Every ranker here trains on the five `definitive` fold packs of the
[upstream rebuild](../upstream-rebuild-reads.md) with inner fold 0 held out unless stated, and is read on inner fold 0
of all five packs (`outputs/training/logs/clean_read.py`, `wide_shortcut.py`; truths missing from the list count as
0, so the numbers are true MRR). Board scores and kernels are in the [ledger](../../submissions.yaml); closed
conclusions in [closed ideas](../../../backlog/closed-ideas.md#retrieval-and-ranking).

## Clean ranker (S90)

After S86–88 lost on the board (2026-12-02): one model on all five fold packs, inner fold 0 held out in each, with no
encoder tokens, enveda-180 dropped from classes 2 and 3, structure-balanced sampling, attention dropout back and prior
drop 0.5. Otherwise R_0's recipe: 4 epochs, cosine, seed 20261116, 9,253 steps, 30 min.

- Run `outputs/experiments/one-model-ranker/runs/clean-ranker`, queue `outputs/training/logs/clean-queue.sh`, reads
  over `reads/clean-ranker/`.
- The reference is R_0–R_4 on the same molecules; those rankers never saw the pack they are read on.

| Slice (MRR@25 / top-1) ↑ | R_0–R_4 | Clean ranker |
|---|---|---|
| Class 1 | .719 / .608 | .854 / .771 |
| Class 1, no exact copy | .685 / .571 | .831 / .736 |
| Class 2 undocumented | .845 / .773 | .715 / .566 |
| Class 2 undocumented, COCONUT | .613 / .515 | .612 / .520 |
| Class 2 undocumented, enveda-180 | .870 / .807 | .714 / .557 |
| Class 3 | .438 / .365 | .418 / .337 |
| Class 3, COCONUT | .108 / .094 | .118 / .108 |
| Class 3, enveda-180 | .489 / .406 | .458 / .362 |

## Two-stage ranker (S91)

The user's rank-then-rerank design (arm 5 of the fold-0 queue,
[GPU queue](fold0-arms.md#gpu-queue)), built 2026-12-01/02:

- `fit --two-stage K`: one shared model. Pass 1 ranks every candidate with no GLACIER tokens; pass 2 re-reads pass 1's
  top K with them. The loss is listwise on both passes, pass 2 only when the truth made the top K. The output is pass
  2's order on the top K, then pass 1's.
- Reviewed by reviewer. Checkpoints carry a `two_stage_top` buffer, so one-pass code refuses them.
- First queue `outputs/training/logs/two-stage-queue.sh` (jobs `two-stage-jobs.txt`): R_0's recipe on folds 1–4, read
  on fold 0's inner fold 0 against R_0, after a `--drop predicted` diagnostic of R_0; superseded by the clean recipe.
- **Clean two-stage, K 40** (`runs/clean-ts-k40`, `clean-two-stage.sh`, submitted as S91): the clean recipe plus
  `--two-stage 40`, with the multi-pack validation each epoch (board-like .601, .627, .630, .628), 37 min. Paired
  against the clean one-pass ranker, MRR@25 / top-1 ↑:

  | Slice | One-pass | Two-stage K 40 |
  |---|---|---|
  | Class 1 | .854 / .771 | .887 / .816 |
  | Class 1, no exact copy | .831 / .736 | .870 / .789 |
  | Class 2 undocumented | .715 / .566 | .775 / .662 |
  | Class 2 undocumented, COCONUT | .612 / .520 | .593 / .497 |
  | Class 2 undocumented, enveda-180 | .714 / .557 | .788 / .676 |
  | Class 3 | .418 / .337 | .398 / .312 |
  | Class 3, COCONUT | .118 / .108 | .122 / .117 |
  | Class 3, enveda-180 | .458 / .362 | .426 / .320 |
- **Clean two-stage, mixed K** (`runs/clean-ts-kmix`, `clean-ts-kmix.sh`, not submitted): `--two-stage 64
  --train-tops '[25,40,64]'` (K drawn per training step, 64 at inference), board-like .607, .622, .629 by epoch, 41
  min. Against K 40, MRR@25 / top-1 ↑: class 1 .885 / .814 (.887 / .816), class 2 undocumented .753 / .625 (.775 /
  .662), COCONUT .592 / .480 (.593 / .497), enveda-180 .764 / .636 (.788 / .676), class 3 .413 / .329 (.398 / .312),
  COCONUT .120 / .111 (.122 / .117), enveda-180 .447 / .346 (.426 / .320).
- S91 lost on the board (.373 against S90's .417); the form is closed
  ([why](../../../backlog/closed-ideas.md#retrieval-and-ranking)).

## Blind instrument (S92)

`runs/clean-blind`, `clean-blind.sh`, 2026-12-02, trained on a rented Vast 4090 (destroyed). The clean ranker's recipe
plus `--blind-instrument`, which zeroes the instrument shares, the energy mean/minimum/maximum, the spectrum count and
the timsTOF share in the condition vector (adducts and precursor m/z stay) and drops the instrument embedding from the
GLACIER peak tokens; GLACIER rows are still looked up by the real instrument.

- The energy and count columns were added after a review showed they alone still predict class 1 at .67 on 80% of
  test molecules under the clean sampler; the spectrum count still leaks a little through the number of raw spectrum
  slots.
- A single-change board test of the timsTOF→class-1 shortcut. It replaced the held S92 plan (S90 with the instrument
  flipped at inference). Sent to the board without local reads (user); its reads are in the wide match table below.

## Wide GLACIER store and wide match statistics

Built 2026-12-02 after the [GLACIER sqrt retrain](../glacier-finetune.md#fold-0-sqrt-retrain-2026-12-02-no-go) was
dropped: what the stores lacked was the peak budget, not new GLACIER weights.

- **Wide store:** every fold gets one from its `glacier-fold{k}-fixed`: the 100 strongest peaks at each of 20, 40 and
  60 eV per pair (`build_crossencoder_caches.py wide-predicted`, into each hold-out's `predicted-wide/`). Jobs
  `outputs/training/logs/wide-store.sh ROOT SHARDS FOLD...` (shards, assembly, then the chunks are deleted); Vast
  machines got code, venv and inputs with `wide-store-vast.sh push HOST PORT FOLD...` and returned `predicted-wide/`
  with `pull`. About 500 MB of inputs and 16-17 GB of output a fold. Rate: 9.5M pairs at 20 and 40 eV took 2 h 10 min
  on the 3090; three energies cost 1.5x.
- **`--wide-match`:** 16 scalars a candidate go into the scalar token, `small_mlp(16)` (`crossencoder/model.py`
  `wide_match_in`). The scalar token is built in both two-stage passes, so pass 1 also sees GLACIER-derived scalars.
- **The 16 scalars:** per condition, the `glacier_ood` gate's scoring (`inference/forward_rerank.py`
  `match_statistics` on the merged spectrum of all 300 peaks with sqrt heights): entropy similarity, cosine, matched
  share, explained share, strong-absent share; then each energy's own entropy similarity. Mean and maximum over the
  molecule's conditions.
- **Precomputed:** a wide store is about 21 GB a fold, so it is never read at training time. `build_crossencoder_caches.py wide-match`
  (`crossencoder/wide_match.py`) scores every (molecule, sid) of a pack's three candidate files once on CPU (about 0.2
  ms per pair and condition; 8.6M pairs and 1.5 conditions on fold 0) into `<pack>/wide-match.parquet`. `Lists` joins
  it, and a missing candidate raises. Rows hidden by `--mask-seen-forward` or `--forward-drop`, a dropped predicted
  family and rolled reads get zeros.
- **Kernel:** `predict_ranker.py` runs GLACIER once at 20/40/60 eV, slices the tokens and computes the 16 scalars with
  the same functions.
- **Review (reviewer, 2026-12-02):** fixed: two-stage pass 2 gathers `wide_match` for its top K (`CANDIDATE_KEYS`), and
  the builder prints how many pair-conditions had no predicted peaks. Open: `score_ood_benchmarks.py --predicted-dir`
  swaps the GLACIER peaks but still reads the pack's GLACIER table.
- **Table check:** ranking full class-2/3 lists by `wide_0` alone (mean merged entropy) gives MRR .545-.570 on folds
  0, 1 and 3, against about .041 at random. This only shows the build works: the lists include MassSpecGym-train
  truths the released GLACIER saw.

## Wide match arms

`runs/clean-blind-wide`, `runs/clean-wide`, queue `outputs/training/logs/wide-ranker-queue.sh`, local 3090,
2026-12-02: the clean recipe plus `--wide-match`, with and without `--blind-instrument`, MRR@25 ↑ (novel, not
MassSpecGym-train; each fold's GLACIER held its fold's structures out):

| Slice | S90 clean ranker (board .417) | clean-blind (S92) | clean-wide | clean-blind-wide |
|---|---|---|---|---|
| Class 1 | .854 | .831 | .878 | .810 |
| Class 1, no exact copy | .831 | .801 | .860 | .776 |
| Class 2 undocumented | .715 | .744 | .733 | .740 |
| Class 2 undocumented, COCONUT | .612 | .605 | .598 | .584 |
| Class 2 undocumented, enveda-180 | .714 | .753 | .736 | .748 |
| Class 3 | .418 | .429 | .422 | .432 |
| Class 3, COCONUT | .118 | .117 | .119 | .117 |
| Class 1, timsTOF | .849 | .817 | .882 | .791 |
| Classes 2-3, timsTOF | .583 | .608 | .595 | .608 |
| Classes 2-3 timsTOF: rank 1 is a bank structure ↓ | .144 | .104 | .141 | .098 |
| Classes 2-3 not timsTOF: rank 1 is a bank structure ↓ | .051 | .055 | .050 | .052 |

- Blinding works as intended but only partly: on timsTOF classes 2-3 the wrong bank pick at rank 1 falls .144 to .104
  (non-timsTOF .051) and MRR rises .583 to .608; timsTOF class 1 pays (.849 to .817).
- Wide match helps the instrument-aware ranker on class 1 (+.024) and enveda-180 class 2 (+.022) but not COCONUT (.612
  to .598), the slice it was meant for; on the blind ranker it adds nothing.
- **Clean blind, no enveda-180** (`runs/clean-blind-no-e180`, `clean-blind-no-e180.sh`): clean-blind plus
  `--drop-class1-libraries`, which takes enveda-180 out of class 1 as well. On fold 0's sampler a timsTOF query's chance
  of being a class-1 draw falls from .543 to .120 (R_0-R_4: .053); the class-1 pool loses 2,648 molecules and timsTOF
  spectra drop from 11.1% to 5.8% of draws. Stopped by the user at about step 8,100 of 9,250 (no reads), replaced by
  clean full.

## Clean full (S93)

`runs/clean-full-blind` (`outputs/training/logs/clean-full.sh blind`), trained 2026-12-02 22:30-23:18 (14,845 steps,
final loss .48), checkpoint sha `a028e684…`: clean-blind-no-e180's recipe plus `--wide-match` and `--whole-lists`
(which also turns off matched draws), one pass.

- New code: the class-1 pool keeps molecules with no same-adduct own reference; `store.py` `trainable` applies that
  filter only with `--reference-peaks`. Trainable non-enveda-180 class-1 molecules outside inner fold 0 go from about
  11.1-12.2k to 11.9-13.0k per pack (about +760, +6.5%).
- Extra GLACIER peaks as tokens were left out: fold 4's wide store was missing then.

| Slice (MRR@25) ↑ | S90 | S92 | clean-wide | S93 (clean-full-blind) |
|---|---|---|---|---|
| Class 1 | .854 | .831 | .878 | .809 |
| Class 2 undocumented | .715 | .744 | .733 | .759 |
| Class 2 undocumented, COCONUT | .612 | .605 | .598 | .548 |
| Class 2 undocumented, enveda-180 | .714 | .753 | .736 | .769 |
| Class 3 | .418 | .429 | .422 | .434 |
| Class 1, timsTOF | .849 | .817 | .882 | .785 |
| Classes 2-3, timsTOF | .583 | .608 | .595 | .621 |
| Classes 2-3 timsTOF: rank 1 is a bank structure ↓ | .144 | .104 | .141 | .074 |
| Classes 2-3 not timsTOF: rank 1 is a bank structure ↓ | .051 | .055 | .050 | .073 |

The wrong bank pick at rank 1 on timsTOF classes 2-3 falls to the non-timsTOF level (.074 against .073), so timsTOF no
longer pushes toward library structures. On the board S92 scored .417, below S90 (.417) by less than .001, and S93 .445.

## Wide peak tokens (S94)

`--wide-tokens` (code first on branch `wide-tokens`, worktree `../enveda-CASMI-wide-tokens`): the GLACIER peak tokens
become the 16 strongest peaks at each of 20, 40 and 60 eV (48 a condition instead of 32), sliced from the wide store
into `predicted-wide-tokens/` (`build_crossencoder_caches.py wide-tokens`); a third energy embedding row; batch sizing
counts the wider stream.

- Combines only with GLACIER alone, without `--reference-peaks` or `--energy-bands`.
- CPU smoke check on fold 0: batches of [lists, candidates, conditions, 48], 60 eV peaks differ from 20 eV on 97% of
  positions, all three energy rows and `wide_match_in` move.
- Kernel: the 48 tokens are slices of the wide prediction the S93 kernel already runs, so one GLACIER pass.
- S93 beat S92 on the board (.445 against .417), so the fold rankers use S93's recipe plus `--wide-tokens`.
  Inner-fold ranker 0 alone went to the board as S94 (.466).

## Fold and inner-fold rankers (S95–S97)

- **Leave-one-pack-out fold rankers** (`wide-tokens-fold-rankers.sh`, runs `wt-full-blind-r0..4`, 2026-12-03
  04:22-09:03): R_k trains on the four packs other than k with inner fold 0 held out as well, about 12k steps and 53
  min each (16 of 25 pack-by-inner-fold cells), read on inner fold 0 of pack k; unit k averages the four R_j with j ≠ k
  (S89's layout). Not submitted: each model saw 64% of the data, and the set changed data share, tokens and ensembling
  at once against S93 (user, 2026-12-03).
- **Inner-fold rankers** (`wide-tokens-inner-rankers.sh`, runs `wt-full-blind-inner0..4`, from 2026-12-03 09:08):
  ranker k trains on all five packs except inner fold k (20 of 25 cells, S93's size), so every ranker sees every unit's
  joint and all five can score every unit. Inner fold 0 also holds the 332 held-out and 59 NP molecules, so rankers 1-4
  train on them. S94's recipe file is `runs/wt-full-blind-inner0/options.json`.
- **Board order** (user, 2026-12-03, to the Submission session at 12:50), three slots on the five-inner-ranker kernel:
  A (S95) the ensemble as prepared (logit mean per unit, rank fusion across units); B (S96) A with
  `--member-temperature 0.5` (each list's score is the log mean over the unit's five rankers of softmax(logit / 0.5));
  C (S97) B with the probability merge across units, one softmax(logit / 0.5) average over all 25 rankers. T = 0.5 came
  from the knee-abnormality board optimum (τ 0.4-0.45, 0.5 second) and S93's logit scale (pack-0 class-2 top-1 gap
  median 1.68, top-1 softmax median .76 at T = 1). Patch `outputs/kaggle/member-temperature.patch` for the kernel
  snapshot's `predict_ranker.py`. Board: S95 .470, S96 .469, S97 .465
  ([ensemble ideas](../../../backlog/untried-ideas.md#ensemble-and-merge)).

## Single-change retrains on S94 (S99–S102)

Night of 2026-12-03/04: one change each on S94's inner-fold-0 recipe (`runs/wt-full-blind-inner0/options.json`), one
worktree an idea, run strictly serial (systemd units `deriv-ranker` then `overnight-queue`), unit checkpoints in
`outputs/kaggle/ranker-<run>-units`, reads in `one-model-ranker/reads/{deriv-ranker,overnight-queue}/compare/`. Fold-0
reads are `read_ranker_fold0.py` per pack, molecule-weighted over the five packs, against S94 inner-0's 2026-12-03 reads.
Every one lost on the board; the reasons are in [closed ideas](../../../backlog/closed-ideas.md).

| Row | S94 inner-0 | B1 derivatives (S99) | B2 merged tokens (S100) | B3 band match (S101) | LambdaRank (S102) |
|---|---|---|---|---|---|
| Board-like MRR@25 ↑ | .622 | .633 | .618 | .627 | .617 |
| Class 1 novel MRR@25 ↑ | .808 | .835 | .796 | .815 | .795 |
| Class 2 novel undocumented MRR@25 ↑ | .758 | .770 | .753 | .768 | .752 |
| Class 3 novel MRR@25 ↑ | .435 | .438 | .435 | .436 | .436 |
| timsTOF board-like MRR@25 ↑ | .637 | .648 | .632 | .644 | .633 |
| Public ↑ (S94 .466, S98 .470) | .466 | .444 | .460 | .460 | .455 |

- **B1** (`wt-deriv-full-blind`): `--derivatives` on pack `definitive-deriv` (the kernel's derivative candidates built
  into the packs beside de novo), training parents kept to the pack's non-COCONUT molecules as in the kernel, parent
  search on the GPU; 21,700 steps, final train loss about 1.28 against S94's 1.0. It listed 1.9 points more class-3
  truths but ranked them low (+0.3).
- **B2** (`--merged-tokens`): 20/40/60 eV GLACIER peaks merged within 0.01 Da, top 48 by summed sqrt height; every pack
  −0.2 to −0.7.
- **B3** (`--band-match`): wide match per query energy band (30 and 50 eV edges), power-1 statistics; every pack +0.4
  to +0.7.
- **LambdaRank** (`--lambdarank`): pairwise truth-against-candidate RankNet terms weighted by the reciprocal-rank change
  at cutoff 25, in place of the listwise loss; every pack −0.2 to −0.6, mostly class 1.
