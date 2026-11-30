# Training-length recipe: constant rate, then cooldown branches

How every model's training length is measured since 2026-11-20 (user): one run at a constant rate, then short cooldown
branches from its best checkpoints, the way the ICEBERG stages were measured
([generator](runs/iceberg-generator-finetune.md#stage-1-run), [final pick](runs/iceberg-generator-finetune.md#final-model-and-reads-2026-11-20)).
Which lengths are measured and what is left: [status of every model's length](#status-of-every-models-length); the role-table runs:
[role-table length runs](runs/role-table-length-runs.md).

## Recipe

- **Constant run.** A short linear warm-up fixed in steps (about 2-5% of the first epoch, not a fraction of the
  run, so it does not grow with the run's length; the joint's .2 of 5 epochs would be a whole epoch), then the
  script's current peak rate held constant. Every run keeps a warm-up: all start from trained weights, and Adam's
  first steps with empty moment estimates would jolt them; it is not tuned. A full checkpoint
  (weights and optimizer state) at every cooldown point below.
- **Read every checkpoint (user, 2026-11-20).** Each checkpoint of the constant run gets the full read (deciding
  slice plus the others) as it is written. Stop the constant run once two checkpoints in a row read below the best
  (one is not enough: consecutive reads differ by about ±.015 on 512 molecules).
- **Cool down only the best two.** From the best and the second-best checkpoint: linear decay to zero over a tenth
  of an epoch, then the same read. The better branch is the model, used as is, with no retraining; on a tie inside
  the read's noise, the shorter one. Two branches, not one, because a constant-rate read can misrank neighbours
  (ICEBERG's intensity read did not: epoch 1 led at the constant rate and after cooldown). Copy
  `finetune_iceberg_gen.py`'s `constant_optimizers` and `cooldown` engine; the fine-tune trainer behind `just train`
  needs the same branch option as the pretrainers' `--cooldown-from`.
- **Grain.** Checkpoints as in the runs table below (its "cooldown points" column).
- **The length budget is not a cap.** If the best checkpoint is the last one, resume the constant run from its full
  checkpoint and keep reading checkpoints until the stop rule fires; nothing restarts.
- **Code.** Constant plus cooldown replaces the cosine schedule in `finetune_glacier.py`, `finetune_mist.py` and
  `train_joint_pipeline.py`, because the picked model is a cooldown branch.

## Runs

| Model | Script | Constant run | Cooldown points | Read (paired, same molecules) | Rough cost |
|---|---|---|---|---|---|
| GLACIER | `finetune_glacier.py` | up to 4 passes of the 1.44M capped rows (today about 1.6) | every half pass | `read_glacier_finetune.py`: [M+H]+ isomer RR all and novel, [M-H]- RR, `enveda-180` truth entropy | at most about 6.5 h [est., 74 min a pass from the 72k-step run's 1 h 58 min, plus cooldowns] |
| MIST | `finetune_mist.py` | up to 28 epochs | every 2 epochs from 4 | novel isomer RR on validation (the read behind the 14 epochs), all isomer RR beside it | about 2 h plus cooldowns [est., 0.32 s a step on merged-64] |
| Labelled encoder fine-tune | `just train --trainer.encoder-only` from `pre-512-gems-3p-cool` | up to 16 epochs (user), constant 2e-4 (the 4e-4 run went unstable at epoch 4: train loss .124 → .152, formula top-1 .807 → .639; user: rerun at a lower rate) | every epoch from 3 | formula top-1, bit recall and true mass, `val/retrieval`; novel split beside | about 1.9 h plus reads and two cooldowns [est., about 7 min an epoch] |
| ICEBERG generator (last) | `finetune_iceberg_gen.py train` | up to 3 epochs | every quarter epoch through epoch 1, then every half | truth fragment coverage (gap) on COCONUT truths | at most about 3 h, plus about 2 h of graphs for the intensity stage [est., 46 min an epoch] |
| ICEBERG intensity (last, on the picked generator) | `finetune_iceberg_inten_adducts.py` | up to 4 epochs | every half epoch | isomer RR on COCONUT truths, per adduct | at most about 3 h [est., 33 min an epoch] |
| Joint fine-tune | `train_joint_pipeline.py` | up to 12 epochs (user) | every epoch from 2 | novel p̂, p̂ and true mass at 2,016 × 16, paired by molecule; plus the joint encoder's retrieval read | about 5 h plus reads and two cooldowns [est., about 25 min an epoch] |

Use each model's data, hold-out and read subset from [data splits](../data/data-splits.md) (role table built). Profile and state an ETA
before each launch.

## Status of every model's length

Table of 2026-11-24, updated 2026-11-30 below it. Chain of submission 33: GeMS-A encoder pretraining → labelled encoder fine-tune (`encoder-screen-512-gems-3p`) →
joint fine-tune (with MIST and the full-cache decoder) → kernel; GLACIER and ICEBERG beside it.

| Training | Length today | Measured? | In this plan |
|---|---|---|---|
| GeMS-A encoder pretraining | one pass at 3 × 256, two at 512, plus cooldown | **Yes**, constant runs with cooldown branches ([pass count](runs/encoder-pretraining.md#pass-count-and-annealing-2026-11-10)) | no |
| ICEBERG generator and intensity | 1 and 2 epochs | **Yes**, this method ([final pick](runs/iceberg-generator-finetune.md#final-model-and-reads-2026-11-20)) | no |
| One-model ranker | 4 epochs, cosine | Partly: a 4-16 epoch sweep on the old tier-A pack decided on 24 class-1 rows (class 2 peaked at 8) ([sweep](runs/one-model-ranker/tier-a-followups.md)) | measured 2026-11-23: best at epoch 8 + half-epoch cooldown, level with 4 epochs cosine on board-like but class 2 +1.3 ± .2, class 1 −1.7 ± .3 outside MassSpecGym ([ranker queue](runs/one-model-ranker/fold0-glacier-roles.md#ranker-on-the-role-table-glacier-2026-11-23-evening)) | done |
| Full-cache decoder pretraining | two passes, cooldown from step 1,500k (2026-11-21) | **Yes**: pass 2 with in-loop reads and a cooldown, +.037 p̂ over the pass-1 cooldown ([role-table runs](runs/role-table-length-runs.md); pass 1: [full-cache pretraining](runs/full-cache-pretraining.md)) | done |
| Labelled encoder fine-tune | role table: constant 2e-4, epoch 7 + cooldown (2026-11-20) | **Yes**, this method ([role-table runs](runs/role-table-length-runs.md)); the 5-epoch 4e-4 screen budget stays for comparisons | done |
| MIST fine-tune | role table: constant 1e-4, pass 12 + cooldown (2026-11-20) | **Yes**, this method ([role-table runs](runs/role-table-length-runs.md)) | done |
| GLACIER fine-tune | role table: pass 1 + half-pass cooldown (2026-11-23) | **Yes**, this method ([GLACIER fine-tune](runs/glacier-finetune.md#length-run-and-pick)) | done |
| Joint fine-tune | role table: constant 1e-4, epoch 4 + one-epoch cooldown (2026-11-21) | **Yes**, this method ([role-table runs](runs/role-table-length-runs.md)), before the [fixes](runs/role-table-length-runs.md#cooldown-and-joint-sampler-fixes-2026-11-24) | done; rerun after the fixes |

The encoder screen as a comparison tool keeps its 5-epoch budget; only the checkpoint that feeds the joint model is
measured.


Picks since the 2026-11-29 [upstream rebuild](../ongoing/upstream-rebuild.md) (measured on fold 0, applied unchanged to folds 1-4):

- **Encoder:** `clean-encoder-fold0-v2`, E = 5 epochs + 0.5-epoch cooldown (picked on `ood/score`).
- **MIST:** 12 passes + 0.1-pass cooldown.
- **GLACIER:** fragment-module rate 1e-4, P = 2.0 passes + 0.5-pass cooldown (stop rule fired at 2.0), replacing the pass 1 + half-pass pick of 2026-11-23.
- **Joint:** the definitive joint, epoch 4 + one-epoch cooldown, retrained after the 2026-11-24 fixes (so the "rerun after the fixes" of the table is done).
- **ICEBERG** stays pending, last.

### What was left (2026-11-24)

- **ICEBERG** (pending, last). The user's plan (2026-11-23): GLACIER feeds ranker training (fold 0 now, five folds
  later), so it trains on the role table's training role; ICEBERG is inference-only, trained once on almost everything
  with a minimal hold-out to pick its checkpoint. ICEBERG is two runs, each with its own length and stop: the fragment
  generator (read: truth fragment coverage), then the intensity network on the picked generator's fragments (read:
  isomer RR). GLACIER's run, pick and iteration: [GLACIER fine-tune](runs/glacier-finetune.md) (picked
  2026-11-23: pass 1 + half-pass cooldown).
- **Joint and fine-tune cooldowns:** the picks in [role-table length runs](runs/role-table-length-runs.md)
  were trained before the 2026-11-24 fixes.

The 2026-11-24 fixes are in [role-table length runs](runs/role-table-length-runs.md#cooldown-and-joint-sampler-fixes-2026-11-24).
