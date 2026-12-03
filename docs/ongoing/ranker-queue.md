# One-model ranker queue (from 2026-11-23)

What is still open on the one-model ranker's fold-0 queue. Ideas come from the
[backlog](../backlog/untried-ideas.md#retrieval); training the ranker inside the joint fine-tune is left out for now
(user). Finished arms, builds and reads are in the [one-model ranker run logs](../validation/runs/one-model-ranker/INDEX.md):
[fold-0 arms](../validation/runs/one-model-ranker/fold0-arms.md),
[role-table GLACIER runs](../validation/runs/one-model-ranker/fold0-glacier-roles.md) and
[library match, analogue match and the sub 50-55 board reads](../validation/runs/one-model-ranker/libmatch-analogue.md)
(subs 50-55, ranker B, library match, analogue match, the lever-3 recall gate).

**Status (2026-11-30):** the one-model ranker line is now carried by the packs and rankers of the
[fold-0 upstream rebuild](upstream-rebuild.md); the arms below were not run and stay open.

**Predates the 2026-11-24 fixes.** Every fold-0 ranker read before them was taken on packs, lists and adduct priors built
before the [class-3, adduct and read fixes](../validation/runs/one-model-ranker/implementation.md#class-3-fingerprint-ranks-2026-11-24),
so its local numbers may be inflated; board scores are unaffected.

## Open

- **Arm 3(ii), own timsTOF references on fold 0:** CPU rows built (`$F/holdout-own-rows`), GPU stages and fit not run;
  held unless reference peaks leave the exact-copy loss in place
  ([design and commands](../validation/runs/one-model-ranker/fold0-class1-exact-matches.md#ii-own-timstof-references-on-fold-0)).
- **Arm 5, rank then rerank the top 25:** two heads in one training (head 1 ranks the list, head 2 adds a residual on
  its top 25, ICEBERG tokens there); new model code, about a day [est.] ([GPU queue](../validation/runs/one-model-ranker/fold0-arms.md#gpu-queue)).
  **Running 2026-12-01/02 as the two-stage ranker (user's design):**
  - `fit --two-stage K`: one shared model. Pass 1 ranks every candidate with no GLACIER tokens; pass 2 re-reads pass 1's top K with them. The loss is listwise on both passes, pass 2 only when the truth made the top K. The output is pass 2's order on the top K, then pass 1's.
  - Reviewed by reviewer. Checkpoints carry a `two_stage_top` buffer, so one-pass code refuses them.
  - Queue `outputs/training/logs/two-stage-queue.sh` with jobs `two-stage-jobs.txt`: R_0's recipe on folds 1–4, read on fold 0's inner fold 0 against R_0, after a `--drop predicted` diagnostic of R_0.
- **Kernel and board:** the outside reference spectra as bank rows shipped in sub 52 ([bank refresh](bank-refresh.md)); later the MIST formula judge, which changes the joint's inputs and needs the whole
  fold-0 set chain rebuilt (about a day) before a refit ([kernel and board](../validation/runs/one-model-ranker/fold0-kernel.md#kernel-and-board)).
- **Lever 3, 1-step biosynthetic derivatives:** the recall gate cleared on CPU (137 / 329 missing fold-0 class-3 novel COCONUT truths have a 1-step parent; [read](../validation/runs/one-model-ranker/libmatch-analogue.md#library-match-analogue-match-and-the-recall-gate-2026-11-25)); derivative candidates went to the board as sub 65 ([ledger](../validation/submissions.yaml)).
- **Clean ranker (2026-12-02, after S86–88 lost on the board):** one model on all five fold packs, inner fold 0 held out in each, with no encoder tokens, enveda-180 dropped from classes 2 and 3, structure-balanced sampling, attention dropout back and prior drop 0.5. Otherwise R_0's recipe: 4 epochs, cosine, seed 20261116, 9,253 steps, 30 min.
  - Run `outputs/experiments/one-model-ranker/runs/clean-ranker`, queue `outputs/training/logs/clean-queue.sh`.
  - Reads: `outputs/training/logs/clean_read.py` over `reads/clean-ranker/`. Truths missing from the list count as 0, so the numbers are true MRR.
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
  - **Clean two-stage, K 40 (`runs/clean-ts-k40`, `clean-two-stage.sh`):** the same recipe plus `--two-stage 40`, with the new multi-pack validation each epoch (board-like .601, .627, .630, .628), 37 min. Paired read against the clean one-pass ranker, MRR@25 / top-1 ↑:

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
  - **Clean blind-instrument (`runs/clean-blind`, `clean-blind.sh`, 2026-12-02, trained on a rented Vast 4090, now destroyed; submitted as S92):** the clean ranker's recipe plus `--blind-instrument`, which zeroes the instrument shares, the energy mean/minimum/maximum, the spectrum count and the timsTOF share in the condition vector (adducts and precursor m/z stay) and drops the instrument embedding from the GLACIER peak tokens; GLACIER rows are still looked up by the real instrument. The energy and count columns were added after a review showed they alone still predict class 1 at .67 on 80% of test molecules under the clean sampler; the spectrum count still leaks a little through the number of raw spectrum slots. It is a single-change board test of the timsTOF→class-1 shortcut ([backlog item 4](../backlog/closed-ideas.md#retrieval-and-ranking)). It replaces S92 (S90 with the instrument flipped at inference, held). Sent straight to the board without local reads (user); its later reads are in the wide match table below.
  - **Wide match arms (`runs/clean-blind-wide`, `runs/clean-wide`, queue `outputs/training/logs/wide-ranker-queue.sh`, local 3090, 2026-12-02):** the clean recipe plus `--wide-match`, with and without `--blind-instrument`. They train back to back while S92 scores; S92 picks which base goes on. The queue pulls the fold 2 and 4 tables from the Vast hosts first.
    - Inner-fold-0 reads of all five packs (novel, not MassSpecGym-train; each fold's GLACIER held its fold's structures out), MRR@25 ↑ (`clean_read.py`, `wide_shortcut.py`):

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
    - Blinding works as intended but only partly: on timsTOF classes 2-3 the wrong bank pick at rank 1 falls .144 to .104 (non-timsTOF .051) and MRR rises .583 to .608; timsTOF class 1 pays (.849 to .817).
    - Wide match helps the instrument-aware ranker on class 1 (+.024) and enveda-180 class 2 (+.022) but not COCONUT (.612 to .598), the slice it was meant for; on the blind ranker it adds nothing (class 2 undocumented .744 to .740, class 1 .831 to .810).
    - Table check: ranking full class-2/3 lists by `wide_0` alone (mean merged entropy) gives MRR .545-.570 on folds 0, 1 and 3, against about .041 at random. This only shows the build works: the lists include MassSpecGym-train truths the released GLACIER saw.
  - **Clean blind, no enveda-180 (`runs/clean-blind-no-e180`, `clean-blind-no-e180.sh`, local 3090, 2026-12-02):** clean-blind plus `--drop-class1-libraries`, which takes enveda-180 out of class 1 as well, so it trains in no class.
    - On fold 0's sampler, a timsTOF query's chance of being a class-1 draw falls from .543 to .120 (R_0-R_4: .053).
    - The class-1 pool loses 2,648 molecules, and timsTOF spectra drop from 11.1% to 5.8% of draws.
    - Stopped by the user at step about 8,100 of 9,250 (no reads), replaced by clean full below.
  - **Clean full (`runs/clean-full` or `runs/clean-full-blind`, `outputs/training/logs/clean-full.sh visible|blind`, trained 2026-12-02 with the instrument hidden as `runs/clean-full-blind`, approved as S93):** clean-blind-no-e180's recipe with the instrument kept or hidden as S92 decides, plus `--wide-match` and `--whole-lists` (which also turns off matched draws), one pass.
    - New code: the class-1 pool keeps molecules with no same-adduct own reference. `store.py` `trainable` now applies that filter only with `--reference-peaks`, the only feature that needs it.
    - Effect: trainable non-enveda-180 class-1 molecules outside inner fold 0 (truth in the class-1 list) go from about 11.1-12.2k to 11.9-13.0k per pack, about +760 (+6.5%). Most molecules without a same-adduct reference have no class-1 list anyway.
    - Extra GLACIER peaks as tokens are left out: fold 4's wide store is missing.
    - Trained 22:30-23:18 (14,845 steps, final loss .48), sent to Submission as S93 (checkpoint sha `a028e684…`). Inner-fold-0 reads of all five packs, MRR@25 ↑ (`clean_read.py`, `wide_shortcut.py`), against S90, S92 (clean-blind) and clean-wide:

      | Slice | S90 | S92 | clean-wide | S93 (clean-full-blind) |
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
    - The shortcut check: the wrong bank pick at rank 1 on timsTOF classes 2-3 falls to the non-timsTOF level (.074 against .073), so timsTOF no longer pushes toward library structures. S92 scored .417 on the board, below S90 (.417) by less than .001.
  - **Wide peak tokens (`--wide-tokens`, code in worktree `../enveda-CASMI-wide-tokens`, branch `wide-tokens`, 2026-12-02, not trained):** the GLACIER peak tokens become the 16 strongest peaks at each of 20, 40 and 60 eV (48 a condition instead of 32), sliced from the wide store into `predicted-wide-tokens/` (`build_crossencoder_caches.py wide-tokens`); a third energy embedding row; batch sizing counts the wider stream.
    - Combines only with GLACIER alone, without `--reference-peaks` or `--energy-bands`.
    - Token stores: folds 0-3 built; fold 4 waits for its wide store rebuild (`wide-store-fold4-queue.sh`, then `wide-tokens-fold4.sh`).
    - CPU smoke check on fold 0: batches of [lists, candidates, conditions, 48], 60 eV peaks differ from 20 eV on 97% of positions, all three energy rows and `wide_match_in` move.
    - Kernel: the 48 tokens are slices of the wide prediction Submission is porting for S93, so this needs one GLACIER pass instead of two.
    - S93 won the board pick (.445 against S92's .417), so the fold rankers use S93's recipe plus `--wide-tokens`.
    - **Leave-one-pack-out fold rankers (`wide-tokens-fold-rankers.sh`, runs `wt-full-blind-r0..4`, 2026-12-03 04:22-09:03):** R_k trains on the four packs other than k with inner fold 0 held out as well, about 12k steps and 53 min each, so 16 of 25 pack-by-inner-fold cells; it is read on inner fold 0 of pack k. Unit k averages the four R_j with j != k (S89's layout, whose fold rankers held out both too). Not submitted: each model saw 64% of the data and the set changes data share, tokens and ensembling at once against S93, so the inner-fold set below replaces it (user, 2026-12-03).
    - **Inner-fold rankers (`wide-tokens-inner-rankers.sh`, runs `wt-full-blind-inner0..4`, started 2026-12-03 09:08):** ranker k trains on all five packs except inner fold k (20 of 25 cells, S93's size), so every ranker sees every unit's joint and all five can score every unit; reads on inner fold k of every pack run after the five trainings. Inner fold 0 also holds the 332 held-out and 59 NP molecules, so rankers 1-4 train on them. Leaving pack k out on top of an inner-fold hold-out only removed data; this replaces that layout.
      - Board order (user, 2026-12-03, sent to the Submission session at 12:50): three slots on the five-inner-ranker kernel. A is the ensemble as prepared (logit mean per unit, rank fusion across units). B is A with `--member-temperature 0.5` (each list's score is log mean over the unit's five rankers of softmax(logit / 0.5)). C is B with the probability merge across units, one softmax(logit / 0.5) average over all 25 rankers. T = 0.5 comes from the knee-abnormality board optimum (τ 0.4-0.45, 0.5 second) and S93's logit scale (pack-0 class-2 top-1 gap median 1.68, top-1 softmax median .76 at T = 1). Patch `outputs/kaggle/member-temperature.patch` for the kernel snapshot's `predict_ranker.py` ([backlog item 6](../backlog/untried-ideas.md#top-priority-class-3-recall-and-natural-product-ranking-2026-12-03)).
    - **Derivative-channel ranker (`deriv-ranker.sh`, unit `deriv-ranker`, frozen worktree `../enveda-CASMI-deriv` at 5f15b65, started 2026-12-03 13:47, restarted 17:40 after an OOM):** S93's recipe plus `--derivatives` on pack `definitive-deriv` (the kernel's derivative candidates built into the five packs, added beside de novo), inner fold 0 held out; plus `--wide-tokens` if S94 beats S93 on the board (`wt-deriv-full-blind`, else `deriv-full-blind`). Board pick: S94 (.466 vs .445), so `wt-deriv-full-blind`. Derivatives match the kernel's: the training stage no longer drops the pack's non-COCONUT molecules from the parents (that guard cut 48k of 274k labelled parents; on 2,000 pack-0 molecules dropping it moves rows per molecule 14.6 → 15.2 and truth-as-derivative 19.9% → 21.6%), and the parent search runs on the GPU (picks equal to the CPU's up to ties). Candidates, priors, references and the GLACIER stores (wide store seeded from each set's `predicted-wide`) wait for its end. Reads on inner fold 0 of every pack into `reads/deriv-ranker/`. Isolates the derivative channel against the base's board score ([backlog item 1](../backlog/untried-ideas.md#top-priority-class-3-recall-and-natural-product-ranking-2026-12-03)).
  - **Clean two-stage, mixed K (`runs/clean-ts-kmix`, `clean-ts-kmix.sh`):** `--two-stage 64 --train-tops '[25,40,64]'` (K drawn per training step, 64 at inference), board-like .607, .622, .629 by epoch, 41 min. Against K 40, MRR@25 / top-1 ↑: class 1 .885 / .814 (.887 / .816), class 2 undocumented .753 / .625 (.775 / .662), COCONUT .592 / .480 (.593 / .497), enveda-180 .764 / .636 (.788 / .676), class 3 .413 / .329 (.398 / .312), COCONUT .120 / .111 (.122 / .117), enveda-180 .447 / .346 (.426 / .320). Not submitted.
