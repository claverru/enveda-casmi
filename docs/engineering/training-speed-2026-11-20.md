# Training-speed audit of the three length runs (2026-11-20)

Read-only audit (code and docs, nothing run) of the encoder screen, the MIST fine-tune and the joint fine-tune of
[training length](../ongoing/training-length.md), before their constant-rate runs. History of the fixes:
[training speed](training-speed.md). Tags: [code] read in the current files, [local] measured on this machine
(by whom is stated), [inference] reasoned from code, [est.] not measured. Equivalence: **eq** = same numbers to
rounding, **beh** = behaviour-changing, needs a read first.

**Verdict.** The training steps are already optimized; no equivalent change moves a step by more than about 10%.
The time left is around the steps: the encoder screen's validation (45 of its 99 minutes) and the checkpoints'
second copy. MIST and the joint are bound by MIST's pair network on the GPU, and the only large lever there
changes dropout draws. Two plan numbers are off: MIST at 28 epochs is about 3.6 h, not 2 h; the joint about 5.3 h.

## 1. Encoder screen (`just train --trainer.encoder_only true`)

Now [local, Main]: 1,682 steps × 0.122 s = 3.4 min, validation 2.8 min, 8.9 GB; 16 epochs ≈ 99 min, 45 of them
validation, plus checkpoints.

| # | Change | Saving | Equiv. | Effort |
|---|---|---|---|---|
| 1 | Cache `candidate_formulas` by mass and run `ranked_formulas` off the main thread (or once at epoch end in a pool); today `encoder_rows` loops 13,764 molecules in Python while the GPU idles | 0.5-1.5 min an epoch [est.] | eq (bitwise, pure function of mass and the head outputs) | small |
| 2 | Feed the bank refresh from loader workers or a prefetch thread: `refresh_memory` collates 1,240 batches of 2,048 spectra on the main thread between GPU calls | 0.2-0.5 min an epoch [est.] | eq | small |
| 3 | `save_last="link"` in `train.py`: `save_last=True` writes a second full 3.2 GB copy every epoch | about 5 s and 3.2 GB of disk and RAM buffer an epoch [local: 3.2 GB in 4.7 s, profile run of Nov 18]; 52 GB of disk over 16 epochs | eq | one word |
| 4 | Skip in encoder-only validation what is not logged: `token_auc`, the gate fields, the second `predict_formula`, graph tensors in the collate (bonds B × W² int64, pinned and copied each batch, unused by the encoder) | seconds an epoch [est.] | eq for the logged metrics; the parquet loses the gate columns | small |
| 5 | Validation batch 512 instead of 128 (forward only, memory is there) | under 15 s an epoch [est.]; GPU forward is the small part | per-molecule metrics eq; `val/retrieval` and the `val/*` losses are means of batch means, so their weighting shifts in the 3rd-4th decimal | small |
| 6 | Compiled losses in validation | under 10 s an epoch [est.] | eq, but the earlier attempt hit a dynamo guard bug under inference mode ([training speed](training-speed.md#fine-tuning-what-was-fixed)) | risky, skip |

- **Not available:** validating or refreshing less often. The refresh runs in `on_validation_start` [code], it is
  what the checkpoint's bank holds (checkpoints are written after validation), and a stale bank changes the read.
  The whole-fold read is the user's rule.
- **Per-slice logging added today:** 9 frames × 9 means once an epoch; negligible [code].
- **Step (0.122 s):** nothing equivalent left. kNN search over the 2.54M × 512 bank is eager with one host sync a
  chunk (the overflow check) and its share of the step at width 512 is not measured; the 46.5 ms step and 24.5 s
  refresh in [training speed](training-speed.md#optimisation-pass-2026-11-10) are older, smaller-model numbers.
- **Checkpoint RAM:** Lightning's `_atomic_save` serializes into memory first [code], so each save holds about
  3.2 GB of host RAM (2.6 GB of it the bf16 bank), twice an epoch today. Stripping the bank as the joint does
  (`REBUILT_BUFFERS`) would be eq only with a refresh at resume, cooldown and joint start: not for this run.

### Validation (task 3)

The 168 s is a bank refresh plus 108 eager batches of 128 molecules; the split was not logged. Expected [est.]:
refresh 40-80 s (it scaled with the encoder width), GPU forward of the 108 batches 10-20 s, the rest host Python:
`formula_votes` and `ranked_formulas` per molecule, 13 `.tolist()` calls and a dict per molecule a batch. That
makes rows 1 and 2 the order to try; together they could take the read from 2.8 to about 1.5 min [est.], 20 min
over 16 epochs. **Measure first in epoch 0** (no code): the gap between the training bar ending and the validation
bar starting is the refresh; the validation bar's rate times 108 is the loop; `nvidia-smi` under 50% during the
loop confirms it is host-bound.

## 2. MIST fine-tune (`finetune_mist.py`, merged-64)

Now [local, earlier runs]: 0.31-0.32 s a step, 99.7% GPU, 22.3 of 24.6 GB. 1,443 batches a pass on the old split
(fewer on the role table) × 28 × 0.32 s ≈ **3.6 h**, not the plan's "about 2 h" [inference].

| # | Change | Saving | Equiv. | Effort |
|---|---|---|---|---|
| 1 | Training pair path on one triangle of nested real pairs (the eval path): the pair MLP on 65² pairs a row is about 90% of the FLOPs [inference] | about 1.5-1.9× a step, 1.3-1.7 h [est.; CPU 21.8 → 11.2 s at 65 tokens] | **beh**: (i, j) and (j, i) share dropout draws ([MIST fine-tune](../validation/runs/mist-finetune.md)) | small, needs a read |
| 2 | Launch with the justfile's environment (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`); the script is not a `just` recipe, so only its launcher sets them [code] | none when all is well; avoids the 6× WSL spill at 22.3 GB and a full `/tmp` | eq | launcher |
| 3 | `save_last="link"` | 0.5 s and 288 MB a checkpoint [local] | eq | one word |

- Nothing else: batches are a constant 256 × 65, so the static compile never recompiles; loader 5.7 ms a batch
  on one of 4 workers [local, doc]; no in-loop validation; logs every 100 steps; fused AdamW, bf16, compiled
  model, augmentation and loss [code].
- The read (`read_mist_read_fold.py`) defaults to CPU with 4 threads. A checkpoint lands every 2 passes (about 15
  min); if a read takes longer, the stop rule lags the run. Time the first read.

## 3. Joint fine-tune (`train_joint_pipeline.py`)

Now [local, `joint-finetune-e2e-merged-64-carrier`]: 1.33-1.35 steps a second (0.75 s), 2,103 steps an epoch ≈
26 min, peak 13.0 GB, epoch validation about 65 s, checkpoint 1.69 GB in 3.7 s; 12 epochs ≈ 5.3 h. MIST is about
0.58 s of the step (doc model: 122 ms + 50 ms per MIST TFLOP).

| # | Change | Saving | Equiv. | Effort |
|---|---|---|---|---|
| 1 | Triangle pair path in training (MIST row 1) | about 0.25 s a step, 1.5-2 h [est.] | **beh** | with MIST's read |
| 2 | Gradient-checkpoint only part of MIST's chunks: above 21 tokens every chunk of 71 rows is checkpointed, so MIST's forward runs twice (`candidate_fingerprints`); 11 GB of the card are free | up to 0.07 s a step, about 30 min, for half the chunks at about +4 GB [est.] | eq (`preserve_rng_state`) | small, needs a memory profile; all chunks would not fit |
| 3 | `--epoch-validation false` if every checkpoint gets the 2,016 × 16 read from `evaluate_joint_pipeline.py` anyway: the in-loop one is 256 evenly spaced molecules × 16, four metrics, no slices, logging only | 65 s an epoch, 13 min | eq for training (forked RNG) | flag |
| 4 | `save_last="link"` | 3.7 s and 1.69 GB an epoch; 20 GB over 12 | eq | one word |
| 5 | Launch environment as MIST row 2 | protection only | eq | launcher |

- Already there [code]: compiled losses and denoiser (`dynamic=True`), compiled MIST, fused AdamW in three
  groups, bf16, size-sorted pair-capped batches, 8 pinned persistent workers, logs every 10 steps, the bank
  stripped from checkpoints, the merge done in the loader.
- Not checked: whether the 8 workers keep up (the collate merges 4 candidates × up to 64 fragments a molecule in
  NumPy). `speed.txt` and `nvidia-smi` in the first 200 steps show it; raise `--workers` if the GPU dips.

## Inventory of what is applied

| Optimization | Encoder screen | MIST | Joint | Elsewhere |
|---|---|---|---|---|
| `torch.compile` | losses, `dynamic=True`; validation eager | model, augmentation, loss; static shapes | losses, denoiser, MIST, `dynamic=True` | decoder pretraining `reduce-overhead` (CUDA graphs); GeMS and ranker `dynamic=True` |
| Compiler settings (`recompile_limit` 32, `specialize_float`, no duck shapes, no shape padding) | yes | defaults | yes | pretrainers |
| bf16 autocast | yes | yes | yes | all trainers; fp16 at inference |
| TF32 | no | no | no | ICEBERG predictor, ranker (`matmul_precision high`); about zero gain under bf16 [inference] |
| Fused AdamW, clip in the module | yes | yes | yes | all |
| Loader | 12 workers, pinned, persistent, mmap caches | 4 workers, pinned, persistent, prefetch 4, mmap | 8 workers, pinned, persistent, mmap | — |
| Batching | size-sorted pools, pair cap, `MIN_BATCH` 2 | constant | as the screen | atom budget in ICEBERG |
| Packed peak encoder, view-split attention, float32 `encode_mz` | yes | — | yes | GeMS |
| Fused kNN search, bf16 bank, eager memory ops | yes | — | yes | — |
| Gradient checkpointing | — | — | MIST above 21 tokens | — |
| CUDA graphs | no (memory write in the step) | no (GPU-bound) | no | decoder pretraining |
| `expandable_segments`, `TMPDIR`, inductor cache | justfile | launcher only | launcher only | queue scripts, kernel |
| Per-step logs | every 10 | every 100 | every 10 | — |
| Host syncs in the step | one a search chunk | none | one a search chunk; `speed.txt` every 100 | — |
| Validation shortcuts | none | none in loop | 256 molecules, cached batches | GPU nearest Tanimoto, packed votes |

## Order

1. All three: `save_last="link"` and the launch environment.
2. Encoder screen: measure the validation split in epoch 0, then rows 1-2 if the loop is host-bound.
3. MIST and joint: decide on the triangle pair path with one paired read (it is the only lever above 10%); if
   not, the joint's partial checkpointing after a memory profile.

## Measured and applied (Main, 2026-11-20)

Profiled on small slices on the 3090 (32k-structure joint subset, a few hundred steps, 128-molecule draw shards,
2,500-8,700 GLACIER pairs); throwaway outputs deleted. Every change below is exact or rounding-level.

| Job | Before | After | What changed |
|---|---|---|---|
| Joint step | 0.78 s, then 1.1-1.25 s after every epoch validation | 0.78 s throughout (1.32 / 1.29 steps/s before / after) | `EpochValidation.measure` ended with `joint.fingerprint.train()`. The joint loads MIST in eval mode and Lightning keeps it ("55 modules in eval mode"), so joint v4 trained MIST in eval mode: no MIST dropout, the triangle pair path. The flip sent MIST to the full 65² dropout path. `measure` now restores every module's mode |
| Joint recompiles | `GLOBAL_STATE changed: num_threads` on every compiled graph | none | torch's pin-memory thread calls `set_num_threads(1)` process-wide; the joint's `--threads` now defaults to 1; MIST chunk inputs are cloned (storage offset 0) |
| Joint epoch validation | 52 s (256 de novo) | 76 s with de novo on the deciding 512, the encoder read and the MIST read | per-checkpoint reads on the deciding slices only |
| Encoder step (with Multiplex) | 0.190 s (0.122 without Multiplex) | 0.145 s, 2,121 steps, 5.1 min an epoch | the side-row skip in `EmbeddingMemory.update` used a boolean index (a host sync and a graph break each step); side rows now write back the current value of a spare hold-out row (`load_side(..., spare_row)`) |
| Encoder validation | 2.8 min (whole read fold) | reads 9 s plus the bank refresh 75 s | reads on the deciding slices; `refresh_memory` builds its batches in loader workers (`RefreshBatches`) |
| MIST step | 0.31-0.33 s, 1,316 steps a pass, 22.8 GB | unchanged | GPU 99-100%, no recompiles; max-autotune GEMMs gave 0.3077 against 0.3078 s for 4 min more compile; inputs are full (median 63 of 65 tokens). Only the triangle pair path is left (behaviour) |
| MIST read (deciding 1,592) | 7-8 min CPU (whole read fold) | 91 s CPU, 8 threads | deciding slice only; `IsomerRead` shared with the joint's epoch validation |
| Cooldown branches | — | joint: 180 s end to end | the joint branch restores the rebuilt memory buffers (`on_load_checkpoint`) and reads on the GPU |
| GLACIER store | 679 pairs/s, GPU ~22% | 943 pairs/s with `--shards 2` (1,012 with 3) | host-bound in the prediction thread (featurization is 2.2 ms a structure); compile, larger batches and 16 workers did not help; `predicted --shard i --shards n`, assembled once with `--shards 1`; batch default 256 |
| De novo draws | 0.64 s a molecule (Nov 18) | 0.23-0.45 s a molecule, GPU 97% at 344 W | compiled denoiser, fp16; nothing equivalent left |
| Joint annotation build | — | 75 s for 32k structures (about 9 min for the full cache) | — |

Also applied: `save_last="link"` in the three trainers.

**Shared code (2026-11-20 refactor), in `training/runs.py`:** `configure_process(threads)` (thread count, the
expandable-segments allocator, the justfile's `TMPDIR` and inductor cache as defaults; called by `train.py`,
`finetune_mist.py`, `train_joint_pipeline.py`, the cache builders, the de novo samplers and the reads),
`constant_schedule` / `linear_decay`, `cooldown_start` (weights and AdamW state, through `on_load_checkpoint`) and
`cooldown_steps`, `COOLDOWN_SEED`, `LOADER_THREADS`. Model-specific settings stay with their model: ICEBERG's TF32
and atom budget, GLACIER's allocator call and `--shards`, MIST's and the denoiser's compile.
