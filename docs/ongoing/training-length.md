# Training length of every model (from 2026-11-20)

Measure how long to train each model the way the ICEBERG stages were measured
([generator](iceberg-generator-finetune.md#stage-1-run), [final pick](iceberg-generator-finetune.md#final-model-and-reads-2026-11-20)):
one run at a constant rate, then short cooldown branches from its checkpoints. Requested by the user on 2026-11-20.

## Every training and its status

Chain of submission 33: GeMS-A encoder pretraining → labelled encoder fine-tune (`encoder-screen-512-gems-3p`) →
joint fine-tune (with MIST and the full-cache decoder) → kernel; GLACIER and ICEBERG beside it.

| Training | Length today | Measured? | In this plan |
|---|---|---|---|
| GeMS-A encoder pretraining | one pass at 3 × 256, two at 512, plus cooldown | **Yes**, constant runs with cooldown branches ([pass count](../validation/runs/encoder-pretraining.md#pass-count-and-annealing-2026-11-10)) | no |
| ICEBERG generator and intensity | 1 and 2 epochs | **Yes**, this method ([final pick](iceberg-generator-finetune.md#final-model-and-reads-2026-11-20)) | no |
| One-model ranker | 4 epochs | **Yes**, full runs at 4, 8, 12, 16 ([sweep](ranker-followups.md)); not shipped | no |
| Full-cache decoder pretraining | one pass plus cooldown | **Partly**: pass 1 still falling at its end (graph .0957 → .0935 over the last 175k steps) ([full-cache pretraining](../validation/runs/full-cache-pretraining.md)) | no (user, 2026-11-20): the joint fine-tune trains the decoder further |
| Labelled encoder fine-tune | 5 epochs at 4e-4 (the screen budget) | No; the shipped joint model starts from this checkpoint | yes |
| MIST fine-tune | 14 epochs, cosine | **Partly**: peak of a 66k-step cosine run, at a still-high rate | yes |
| GLACIER fine-tune | 72,000 steps, cosine | No; still rising at the end | yes |
| Joint fine-tune | 5 epochs, cosine | No | yes |

The encoder screen as a comparison tool keeps its 5-epoch budget; only the checkpoint that feeds the joint model is
measured.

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
| Labelled encoder fine-tune | `just train --trainer.encoder-only` from `pre-512-gems-3p-cool` | up to 16 epochs (user) | every epoch from 3 | formula top-1, bit recall and true mass, `val/retrieval`; novel split beside | about 1.9 h plus reads and two cooldowns [est., about 7 min an epoch] |
| ICEBERG generator (last) | `finetune_iceberg_gen.py train` | up to 3 epochs | every quarter epoch through epoch 1, then every half | truth fragment coverage (gap) on COCONUT truths | at most about 3 h, plus about 2 h of graphs for the intensity stage [est., 46 min an epoch] |
| ICEBERG intensity (last, on the picked generator) | `finetune_iceberg_inten_adducts.py` | up to 4 epochs | every half epoch | isomer RR on COCONUT truths, per adduct | at most about 3 h [est., 33 min an epoch] |
| Joint fine-tune | `train_joint_pipeline.py` | up to 12 epochs (user) | every epoch from 2 | novel p̂, p̂ and true mass at 2,016 × 16, paired by molecule; plus the joint encoder's retrieval read | about 5 h plus reads and two cooldowns [est., about 25 min an epoch] |

Use each model's data, hold-out and read subset from [data splits](data-splits.md) (role table built). Profile and state an ETA
before each launch.

## Order

Follows [data splits](data-splits.md#order-phase-1):

1. **Labelled encoder fine-tune** (it leaked tier A), then **MIST**.
2. **Joint fine-tune**, from the picked encoder and MIST and today's decoder (`pretrain-full-t512-cool`).
3. **GLACIER** and **ICEBERG** last: pending, the shipped checkpoints stay until then. ICEBERG is two runs, each with
   its own length and stop: the fragment generator (read: truth fragment coverage), then the intensity network on the
   picked generator's fragments (read: isomer RR). Whether the picked lengths then retrain on everything is undecided.

## Results

None yet.
