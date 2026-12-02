# GLACIER sqrt retrain

Top-priority backlog item 1 ([GLACIER: sqrt targets, enveda-180 token, bigger peak budget](../backlog/untried-ideas.md#top-priority-glacier-and-ranker-training-fixes-2026-12-02)),
fold 0 first.

## Fold 0 (finished 2026-12-02 15:13; no-go)

- Run `forward-models/glacier-fold0-sqrt`, systemd unit `glacier-fold0-sqrt`, script
  `outputs/training/logs/glacier-fold0-sqrt.sh`: the fixed fold recipe (released `glacier-msg`, `--magma-cache
  magma-cache-all`, fragment learning rate 1e-4, 1.0 pass, then a 0.5-pass cooldown) with square-rooted targets and
  the training-only enveda-180 instrument token. Started 14:02 at about 15 steps/s, so about 47 min a pass; expected
  end with the reads about 15:30.
- Gate reads into `forward-models/reads-sqrt-gate`: 16 peaks at 20, 40 eV; 100 peaks at 20, 40, 60 eV as is and
  squared back (`--power 2`).
- Go for folds 1-4: at 100 peaks, strict glacier score above .588 (the post-hoc sqrt read of `glacier-fold0-fixed`)
  with e180 timsTOF not below .609. Otherwise build only the wider stores from the current fold GLACIERs.
- After a go: the wider store layout (current 16 at 20 and 40 eV kept as a slice), squared heights, then folds 1-4
  (about 3 h each on the 3090) and the ranker retrain.

## Fold-0 result

Training 14:02-14:52, cooldown to 15:08, reads to 15:13. Checkpoint
`glacier-fold0-sqrt/cooldown/step-42281-0.5/checkpoints/final.ckpt`, export `glacier-fold0-sqrt/export/glacier.pt`.
The enveda-180 column of the atom encoder moved away from QTOF's (cosine .76 after training; QTOF's own column moved
.91 from the released one).

Gate reads (`forward-models/reads-sqrt-gate`), glacier score / strict / reframe timsTOF / ext NP / e180 timsTOF ↑:

| Read | Score | Strict | reframe | ext NP | e180 |
|---|---|---|---|---|---|
| `glacier-fold0-fixed`, 16 peaks at 20, 40 eV (today's store) | .586 | .566 | .577 | .592 | .596 |
| new, 16 peaks at 20, 40 eV | .590 | .567 | .593 | .574 | .610 |
| `glacier-fold0-fixed`, 100 peaks at 20, 40, 60 eV | .599 | .580 | .589 | .606 | .609 |
| the same, post-hoc sqrt (the bar) | .604 | .588 | .599 | .615 | .593 |
| new, 100 peaks at 20, 40, 60 eV | .598 | .588 | .598 | .589 | .617 |
| new, the same squared back | .589 | .585 | .586 | .572 | .625 |

Audit with own diagnostic (`diag_np_part34.py`, copied to the session scratchpad with the model path as a
parameter; fold-0 inner-fold-0 undocumented class 2, truth against the best same-formula rival, entropy preference at
100 peaks unless noted). The new model's native output is sqrt-space, so its native row compares with the old model's
post-hoc sqrt row:

| Slice | Old native | Old post-hoc sqrt | New native | New squared |
|---|---|---|---|---|
| COCONUT, ranker wrong (n=52) | 61.5% | 73.1% | 65.4% | 71.2% |
| COCONUT, all (n=104) | 71.2% | 74.0% | 69.2% | 74.0% |
| enveda-180 (n=26) | 57.7% | 53.8% | 57.7% | 57.7% |
| COCONUT ranker wrong, 16 peaks at 20, 40 eV | 57.7% | | 67.3% | |
| COCONUT ranker right, 16 peaks at 20, 40 eV | 80.8% | | 71.2% | |

- QTOF token: on reframe timsTOF (n=29) scoring as Orbitrap still beats QTOF, entropy .512 against .546 before and .503
  against .530 now; on fold-0 COCONUT QTOF lists (n=29) preference fell from 69.0% to 51.7%.
- Untargeted checks held: breakpoint recall .646 against .646 on COCONUT; [M+Na]+ preference rose (52.9% to 76.5%),
  [M-H]- fell (66.7% to 50.0%), all small slices.
- Verdict: sqrt training does not beat reading the old model in sqrt space, the gate's strict score only ties the bar
  (.588), and the enveda-180 token did not remove the QTOF penalty. Folds 1-4 are not worth training on this recipe.
- The ranker already square-roots stored predicted heights (`crossencoder/model.py` `height_in(height.sqrt())`), so
  the post-hoc sqrt gain is largely in place; what the stores lack is the budget: 100 peaks at 20, 40 and 60 eV read
  +.014 strict over today's 16 at 20 and 40 eV on the current fold GLACIERs, with no retrain.

## Wide store (2026-12-02, building)

The retrain is dropped ([why](../research/encoder/forward-models/assessment.md#fold-0-sqrt-retrain-why-it-did-not-help-2026-12-02)).
The sqrt-target and enveda-180-token code was reverted (never committed), so `glacier-fold0-sqrt`'s five-column
checkpoint no longer loads on the live tree. Instead every fold gets a wide store from its current `glacier-fold{k}-fixed` pick: the 100 strongest peaks at each of
20, 40 and 60 eV per pair (`build_crossencoder_caches.py wide-predicted`, into each hold-out's `predicted-wide/`),
for match statistics the ranker reads beside its 32 peak tokens.

- Jobs: `outputs/training/logs/wide-store.sh ROOT SHARDS FOLD...` (shards, then assembly, then the store chunks are
  deleted); Vast machines get code, venv and inputs with `wide-store-vast.sh push HOST PORT FOLD...` and return
  `predicted-wide/` with `pull`. About 500 MB of inputs and 16-17 GB of output a fold.
- Measured local rate before: 9.5M pairs at 20 and 40 eV in 2 h 10 min on the 3090; three energies cost 1.5x.

### Wide match statistics (2026-12-02, written, tables building)

- **Ranker option `--wide-match`:** 16 scalars a candidate go into the scalar token, `small_mlp(16)` (`crossencoder/model.py` `wide_match_in`). The scalar token is built in both two-stage passes, so **pass 1 now also sees GLACIER-derived scalars**; pass 2 still adds the 32 peak tokens.
- **What the 16 scalars are:** per condition, the `glacier_ood` gate's scoring (`inference/forward_rerank.py` `match_statistics` on the `merged` spectrum of all 300 peaks with sqrt heights): entropy similarity, cosine, matched share, explained share, strong-absent share. Then each energy's own entropy similarity. The mean and the maximum are taken over the molecule's conditions. This is the scoring behind the .588 strict gate read at 100 peaks, 20/40/60 eV, sqrt.
- **Precomputed, not read in training:** a wide store is about 21 GB a fold, so it is never read at training time. `build_crossencoder_caches.py wide-match` (`crossencoder/wide_match.py`) scores every (molecule, sid) of a pack's three candidate files once, on CPU (about 0.2 ms per pair and condition, 8.6M pairs and 1.5 conditions on fold 0). It writes `<pack>/wide-match.parquet`. `Lists` joins it, and a missing candidate raises.
- **Masking:** rows hidden by `--mask-seen-forward` or `--forward-drop`, a dropped predicted family, and rolled reads get zeros.
- **Jobs:** `outputs/training/logs/wide-match.sh ROOT WORKERS FOLD...` waits for each fold's `wide-store: done fold k`, then builds the table. Running in tmux `match` on both Vast hosts (folds 1-2 and 3-4, 96 workers) and as `wide-match-local` (fold 0, 16 workers); watcher `wide-match-watch.sh`.
- **Review (reviewer, 2026-12-02):** fixed: two-stage pass 2 now gathers `wide_match` for its top K (`CANDIDATE_KEYS`), and the builder prints how many pair-conditions had no predicted peaks. Open: `score_ood_benchmarks.py --predicted-dir` swaps the GLACIER peaks but still reads the pack's GLACIER table.
- **Next:** pull the tables and stores; sanity-read the truth's rank by the merged entropy; train the one-pass clean recipe without the instrument input plus `--wide-match` ([backlog item 4](../backlog/untried-ideas.md#top-priority-glacier-and-ranker-training-fixes-2026-12-02)); two-stage is parked after S91. The kernel side (`predict_ranker.py`) runs GLACIER once at 20/40/60 eV, slices the 32 tokens and computes the 16 scalars with the same functions.
