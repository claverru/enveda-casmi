# Fold-0 upstream rebuild (2026-11-29)

This plan rebuilds GLACIER, the encoder, MIST and the joint on fold 0 after the 2026-11-29 board results and code audits,
then trains folds 1–4 on the same fixed recipe ([per-fold recipe](#per-fold-recipe-5-fold-symmetric)). It replaces section 0
and the later waves of the [48-hour queue](../validation/runs/post-phase-3-queue/INDEX.md). Why it was started, every step's
reads, the definitive-joint recipe, the breakage gate and the board results of subs 79, 80 and 81 are in the
[reads and board results](../validation/runs/upstream-rebuild-reads.md); GLACIER's recipe changes and reads are in the
[GLACIER fine-tune log](../validation/runs/glacier-finetune.md#fold-0-rebuild-recipe-and-reads-2026-11-29).

**GPU order (user, 2026-11-29; updated 2026-11-30):**
1. the fold-0 queue: GLACIER arms and cooldowns, encoder, MIST, GLACIER winner, joint smoke (done);
2. the GLACIER-in-69 branch (memorization read, store on sub 69's lists, matched ranker), then its slot (done: subs 79, 80);
3. the fold-0 definitive joint and its breakage gate (done), the fold-0 ranker packs and the joint's submission (done: sub 81);
4. folds 1–4: encoder, MIST and joint (running); folds 1–4 GLACIER dropped (user, 2026-11-30 ~10:40).

Board results do not hold the GPU. Every submission needs the user's approval; approved so far: GLACIER-in-69, the
definitive-joint kernel (both submitted) and the fixed-GLACIER-in-69 submission once its commit run passes. Nothing else.
Crashes are fixed and resumed; loss bursts are diagnosed, fixed and continued.

## Current state

**2026-12-01: all five fold packs are done** (`one-model-ranker/fold{1..4}-definitive`, `fold0-definitive-v2`, pack
`definitive`, each with its fold's joint, GLACIER store and references; unified queue `logs/queue_folds.py` over the 3090
and three Vast 4090s, finished 17:14; Vast machines destroyed). Next: the five fold rankers, trained locally by the user.
`train_crossencoder.py fit` now takes `--add-roots` (more training packs) and `--val-root` (a whole pack as the
validation read); every batch uses its own pack's `bit-embedding.npz`, and a multi-pack checkpoint loads the scored pack's
table at scoring time, so any kernel running a fold ranker must ship this `training.py`. Profile (R_0, sub 53's recipe,
4 training packs): data-bound on disk reads (about 72 GB of hot arrays against about 19 GB of page cache); `--workers 16`
gives about 4.4 steps/s (75–96% GPU), so 20,681 steps take about 78 min per ranker plus four whole-pack validation reads
(not timed).

Updated 2026-11-30. Fold-0 steps 1–8 are done, exports included ([step reads](../validation/runs/upstream-rebuild-reads.md#step-reads)).
Sub 69 (.455) is still the best submission; subs 79 / 80 / 81 scored .425 / .409 / .412
([board results](../validation/runs/upstream-rebuild-reads.md#glacier-in-69-and-the-definitive-kernel-2026-11-30)).
Ranker-retrain noise of ±.010–.020 puts sub 81's −.013 against 79 inside the band, and the upstream reads hold against
their references, so the fold queue continues on the current recipe
([lesson 13](../validation/iteration-lessons.md#from-the-upstream-rebuild-2026-11-29-to-30)).

- **Fixed GLACIER retrain 2026-11-30 (gcloud L4 VM, user):** `glacier-fold0-fixed`, the fold-0 recipe (fragment LR 1e-4, `--magma-cache magma-cache-all`, 2.0 passes, reads at 1.0 and 2.0, 0.5-pass cooldowns from both) on the `merge` branch of the fix batch (#1, #3, #7, #14 in). Started 11:13 CET at 7.4 steps/s (3090: ~14), so about 5 h with cooldowns; checkpoints copied back to `outputs/experiments/forward-models/glacier-fold0-fixed` every 10 min. The fixed reads are not comparable with `glacier-fold0-all`'s: re-read that and v14 on the fixed code before choosing (running on the VM, `forward-models/reads-fixed-code`). Then on the VM (user): pick the cooldown with the higher `ood/strict/glacier_score`, build its store on sub 69's hold-out lists with sub 69's code, and train the unmasked s53-recipe ranker `s53-recipe-glacier-fold0-fixed` with sub 79's exact flags; results copied back for the parity checks and kernel here (expected ~21:00). Kernel chain `logs/glacier-fixed-in-69.sh` (GLACIER-in-69 steps: export to `outputs/kaggle/glacier-fold0-fixed/dataset`, parity, build `s69-glacier-fixed`, datasets `casmi-glacier-fold0-fixed` and `casmi-ranker-s69-glacier-fixed`, push, commit run); **submission approved by the user (2026-11-30)**, handed to the Submission session once the commit run passes.

- **Folds 1–4 MIST on Vast.ai (RTX 4090, user, 2026-11-30 12:04 CET):** the fold script's exact annotation, 12-pass and
  cooldown commands on the fix-batch `merge` branch, folds 1–4 in turn (`/workspace/vast-mist.sh`); each fold's annotations
  and run are copied back to `outputs/experiments/mist/`, so the local `folds-1-4.sh` skips them. The first Vast MIST folds
  collapsed: **never compile the whole MIST model on the Vast 4090**; run it through `finetune_mist_vast.py` (per-component
  compile) and joints with `TORCHDYNAMO_DISABLE=1`
  ([diagnosis](../engineering/mist-compile-vast-4090.md)). MIST folds 1–2 retrain locally, 3–4 on Vast; the dispatcher reruns
  all four joints.
- **Job-level dispatch 2026-11-30 12:38 (user, replaces the fold split below):** `logs/dispatch_folds.py` hands each fold's jobs — `enc{k}` (encoder 6 epochs + cooldown) and `joint{k}` (joint annotations, probe, 4 epochs, cooldown) — to whichever GPU frees first (local 3090 or the Vast 4090 once its MIST chain ends), encoders first (they unlock the joints), copying the encoder and MIST outputs to the machine that needs them and finished Vast outputs back (state `logs/dispatch-state.json`, job scripts and logs in `logs/dispatch-jobs/` and `/workspace/outputs/dispatch-jobs/`). GLACIER stays out until it is decided. Expected end ~21:15.
- **Scripts** (`outputs/training/logs/`): `folds-1-4.sh` (waits for `definitive-ranker.done`, `definitive-gate.failed` or
  `folds.go`; encoder 6 epochs + 0.5 cooldown with `--trainer.limit-val-batches 1`, MIST annotations and 12 passes +
  cooldown, joint annotations, joint 4 epochs + one-epoch cooldown with `--no-epoch-validation`; restarted without GLACIER,
  the old version is `logs/folds-1-4.with-glacier.sh`), `folds-1-2.sh`, `dispatch_folds.py`, `definitive-joint.sh`,
  `definitive-exports.sh`. Queue log: `logs/definitive-queue.log`.
- **Audit fixes:** the 2026-11-30 bug-fix batch enters the live tree after the step-7 code freeze; the fixed GLACIER retrain
  runs on its `merge` branch. What is applied, held as a patch and open (diffusion hydrogen mask, derivatives spawn pool,
  GLACIER fp16 on sm < 8, greedy peak groups, the electron-mass table for negatives) is in the
  [fix status](../research/review/2026-11-29-code-audit/fix-status-2026-11-30.md).

## Open decisions

- Which fixed-GLACIER cooldown to ship (the one with the higher `ood/strict/glacier_score`, user) and its board slot against
  sub 69; the fixed reads are not comparable with `glacier-fold0-all`'s or v14's, which are re-read on the fixed code first.
- Whether to build the 5-fold ranker ensemble (the planned way to cut retrain noise) once folds 1–4 are done.
- When the deferred patches are applied: the diffusion mask and spawn pool only with every draw and the kernel regenerated
  together; #15 only with packs, store and ranker rebuilt together.
- If a later GLACIER check loses to sub 69: test the `--mask-seen-forward` ranker on the same store first (it lost in sub 80
  on `glacier-fold0-all`); the intensity-only GLACIER follow-up is not run.

## GLACIER-in-69 check (procedure)

Build a store for the GLACIER on sub 69's lists and train the matched s53-recipe ranker (unmasked). Before the slot, read
memorization with `read_glacier_lists --world 1` (MassSpecGym against the rest), so a World-0 memorization gap under the
unmasked s53 recipe is not read as a GLACIER failure; if MassSpecGym molecules are still ahead of the rest, also train the
same recipe with `--mask-seen-forward` (about 13 min) and choose between the two.

## Per-fold recipe (5-fold symmetric)

Every fold k runs the same fixed recipe. Fold 0 makes the only two local picks once: the encoder epoch count E
(from step 2) and GLACIER's fragment rate and pass count P (from the [GLACIER arms and winner](../validation/runs/glacier-finetune.md#arms-and-winner-finetune_glacierpy---fold-0---magma-cache-forward-modelsmagma-cache-all)). Fold 0 then takes its checkpoint
at E and P plus the fixed cooldown, which matches folds 1–4 because training streams are seeded and reads have
no side effect on training.

| Model | Fixed recipe (folds 0–4) | Breakage check only |
|---|---|---|
| Encoder | listfree, from `pre-512-gems-3p-cool`, lr 2e-4, E epochs + 0.5-epoch cooldown; folds 1–4 without `--ood-val` and with `--trainer.limit-val-batches 1`, so the kNN memory still refreshes every epoch as `--ood-val` does on fold 0 | post-cooldown fold-k read |
| MIST | `build_mist_annotations --fold k` (rule 2) → `finetune_mist --fold k --merged 16 --merged-fragments 64`, 12 passes + 0.1-pass cooldown | `train/loss`, fold-k `isomer_rr` |
| GLACIER (folds 1–4 dropped, user 2026-11-30) | `finetune_glacier --fold k --magma-cache magma-cache-all`, the fold-0 fragment rate, `--passes P --min-passes P --read-every P` + 0.5-pass cooldown | `train/cosine`, e180 timsTOF (unseen on every fold); never reframe |
| Joint | the [definitive joint](../validation/runs/upstream-rebuild-reads.md#definitive-joint-recipe), epoch 4 + one-epoch cooldown; folds 1–4 with `--no-epoch-validation` | fold 0: the 15-min gate; folds 1–4: a fold-k hold-out check |

On folds 1–4 the bench OOD sets collapse to 227–244 molecules with no reframe/timsTOF, so nothing is picked there.

## Constraints

- **Old MIST and joint weights:** they must not be served or used for deciding reads from the merged tree until
  retrained. The water-loss annotation changed, and the version guards refuse old caches and checkpoints. Existing
  kernels keep their own code snapshots.
- **Parked:**
  - decoder pretraining on a shuffled PubChem pool (audit 2 #8);
  - the ELECTRA pretraining shortcut (#13);
  - MIST on dimer adducts (267,130 rows, 2,501 new structures; it needs a dimer annotation rule).

- **Sub 82 (fixed GLACIER, 2026-11-30) public .417:** −.008 against sub 79 (.425, unfixed `glacier-fold0-all`) and −.038 against sub 69 (.455). Inside the ±.010–.020 ranker-retrain band: the bug-fix GLACIER neither recovers v14 nor clearly hurts. Every ranker retrained since sub 69 (79, 80, 81, 82) lands at .409–.425 whatever the GLACIER or joint.
- **GLACIER for folds 1–4 (user, 2026-11-30): the fixed recipe** — the bug-fixed code, fragment LR 1e-4, MAGMa cache, 1.0 pass + 0.5-pass cooldown (the fold-0 pick), queued with its stores in `logs/queue_folds.py` via `logs/queue-commands.json`.
