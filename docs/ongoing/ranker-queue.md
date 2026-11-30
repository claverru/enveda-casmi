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
- **Kernel and board:** the outside reference spectra as bank rows shipped in sub 52 ([bank refresh](bank-refresh.md)); later the MIST formula judge, which changes the joint's inputs and needs the whole
  fold-0 set chain rebuilt (about a day) before a refit ([kernel and board](../validation/runs/one-model-ranker/fold0-kernel.md#kernel-and-board)).
- **Lever 3, 1-step biosynthetic derivatives:** the recall gate cleared on CPU (137 / 329 missing fold-0 class-3 novel COCONUT truths have a 1-step parent; [read](../validation/runs/one-model-ranker/libmatch-analogue.md#library-match-analogue-match-and-the-recall-gate-2026-11-25)); derivative candidates went to the board as sub 65 ([ledger](../validation/submissions.yaml)).
