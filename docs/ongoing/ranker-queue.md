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
