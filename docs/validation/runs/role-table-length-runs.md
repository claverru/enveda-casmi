# Role-table length runs (2026-11-20 → 23)

The training-length runs on the role table, in the order of [data splits](../../data/data-splits.md#order-phase-1), each with
the [recipe](../length-recipe.md): the labelled encoder fine-tune and MIST, the decoder's second pass, the joint
fine-tune and the step-4 chain to the fold-0 ranker sets. GLACIER's run is in [GLACIER fine-tune](glacier-finetune.md).

**Predates the 2026-11-24 fixes.** The joint runs and the fine-tune cooldowns below were trained before the
[teacher-fade and joint-sampler fixes](role-table-length-runs.md#cooldown-and-joint-sampler-fixes-2026-11-24), and the
encoder and joint validation reads before the [measured-adduct fix for validation and timsTOF queries](../../data/data-rules.md#rules),
so their local reads may be inflated; the board scores of submissions built on them are unaffected.

1. **Labelled encoder fine-tune** (it leaked tier A), then **MIST**. The first run, `encoder-screen-roles` at a constant
   4e-4, destabilized at epoch 4 (formula top-1 .807 → .639, train loss .124 → .152); stopped by the user, checkpoints
   deleted. Rerun at a constant 2e-4 since 2026-11-20 18:43: `outputs/training/encoder-screen-roles-2e-4`
   (`train.py --validation.subset encoder --validation.molecules 100000 --trainer.encoder-only --trainer.learning-rate
   0.0002 --trainer.epochs 16`, from `pre-512-gems-3p-cool`).
   Stopped at epoch 8 by the stop rule (formula top-1 .887 → .872 → .856, top-5 and retrieval two reads below their
   bests, bits flat). Cooldowns (a tenth of an epoch to zero) from epochs 6 and 7; **picked: epoch 7 + cooldown**
   (`cooldown/epoch-epoch=7/final.ckpt`): formula top-1 .893, top-5 .967, bit recall .591, true mass .395, bit
   precision .397, timsTOF retrieval 3.954 (epoch 6 + cooldown: .885, .967, .589, .389, .396, 3.936). The 4e-4 run's
   best was .813 / .928 / .567 / .373 / .380 / 4.044. **MIST** since 19:47: `outputs/experiments/mist/finetune-merged-64-roles`
   (`finetune_mist.py --annotations annotations-64-roles --epochs 28 --merged 16 --merged-fragments 64`, constant 1e-4
   after 500 warm-up steps, a full checkpoint every 2 passes); each checkpoint read by `read_mist_read_fold.py` into
   `mist-read-fold/reads/finetune-merged-64-roles/`.
   Isomer RR on the deciding slice (all adducts pooled / [M+H]+), every 2 passes: .640/.671, .643/.669, .657/.685,
   .665/.698, .666/.693, **.667**/.695 (pass 12), .656/.693, .664/.691; stopped at pass 16 by the stop rule.
   Cooldowns: pass 12 → .672/.699, pass 10 → .669/.693. **Picked: pass 12 + cooldown**
   (`finetune-merged-64-roles/cooldown/step-15792/checkpoints/final.ckpt`). On the 324 deciding molecules the old
   MIST (`finetune-merged-64-20k`) never trained on, it reads .611 against the new pass 10's .602; its .820 on the
   whole slice comes from the 1,268 it trained on (.873).
2. **Decoder pass 2 (user, 2026-11-20), before the joint:** `pretrain.py --run-id pretrain-full-t512 --resume
   --pretraining.epochs 2` continues pass 1 on its schedule (rate 2e-4 → 1e-4; pass 1's graph loss was still
   falling, .0957 → .0935 over its last 175k steps), then a cooldown branch `pretrain-full-t512-cool2` from the pass
   end at 1e-4. About 12.6 h plus 1.3 h. The pick is de novo p̂ with the true fingerprint and formula on the joint's
   deciding slice (`evaluation/decoder_read.py`): pretraining writes it every 100k steps and at the end to
   `decoder-reads.jsonl`, and `read_decoder_novo.py` reads the pass-1 baselines (`decoder-pass-1.pt`,
   `pretrain-full-t512-cool/decoder.pt`). The joint takes the pass-2 cooldown only if it beats the pass-1 cooldown
   beyond noise; otherwise today's. Baselines (`pretrain-full-t512/decoder-reads-baselines.jsonl`): the first read (pass-1 end .620,
   cooldown .732) left the diffusion's bond marginals at the uniform default, because `read_decoder_novo.py` built a
   fresh model and loaded only the decoder weights; it is invalid (kept as `decoder-reads-baselines-uniform-marginals.jsonl`).
   The script and the chain's pick now load `load_bond_marginals(config.pretraining_dir)`, as pretraining does; the
   corrected pass-1 end read (CPU) is p̂ .719, found .948; the cooldown's corrected value comes from the chain's pick read. Pass 2's in-loop reads were always correct (step 800k: p̂ .754, found .955; 900k: .762, .956; 1,000k .764; 1,100k .784; 1,200k .790; 1,300k .798; 1,400k .807, found .962; 1,500k .812, .965; pass end (step 1,551,610) .803, .960). Decoder (user, 2026-11-21): the cooldown from 1,500k (`pretrain-full-t512-cool2-s1500000`), taken without the paired test; the 1,400k cooldown is not run. Result: p̂ .833, found .967 (from .812 before the cooldown); today's pass-1 cooldown re-read with the marginals is .796, so pass 2 + cooldown gains +.037 ± .0035 paired on the 1,024 molecules. The joint started from it 2026-11-21 11:58. Joint stop rule (user, 13:50): at least 6 epochs, then two epochs in a row below the best (counted from epoch 2), at most 12; every epoch's checkpoint is kept (`save_top_k=-1`). Result: novel p̂ (deciding 512 × 16) .075, .079, .090, .081, .091, .068 for epochs 1-6; the encoder side diverged from step 9,500 (formula loss about ×6, retrieval up; epoch 6 encoder formula top-1 .686, retrieval 4.03 → 5.03), so the joint was stopped at 14:45 during epoch 7. Cooldowns (190 steps): epoch 5 → p̂ .082, found .231; epoch 3 → p̂ .087, found .258, joint formula top-1 .901, encoder formula top-1 .900, encoder bit recall .570, timsTOF retrieval 3.943 (picked encoder alone: .893, .591, 3.954). **Picked: epoch 3 + cooldown** (`joint-roles/cooldown/step-5703/checkpoints/final.ckpt`). Superseded the same day (user: train the joint again): rerun as `joint-roles-1e-4` with `--learning-rate 1e-4` for the encoder and decoder (MIST stays at 1e-4), everything else unchanged; started 15:3x, the same rule (6 to 12 epochs, cooldowns from the best two, pick by p̂), with every loss term watched (`outputs/training/logs/loss-watch.py`). Step 4's partial fold-0 hold-out set (built from the 2e-4 pick) was deleted; step 4 waits for the new pick. The 2e-4 run and its export (`outputs/kaggle/joint-novo-roles-2e-4`) are kept for comparison. Result at 1e-4: novel p̂ .075, .091, .089, .095, .087, .089 for epochs 1-6, losses stable until a formula burst at step 9,760 (.005 → .085), so epoch 6 fell on the encoder side (formula top-1 .821, retrieval 4.36) and the stop rule fired after it. A one-epoch cooldown is tried beside the 0.1-epoch one (user, 18:15: try it), both from epoch 4 (`joint-roles-1e-4/cooldown-epoch/step-7604` and `cooldown/step-7604`); the pick is the better by p̂. The cooldown from epoch 2 is not run (user). Result: 0.1-epoch cooldown p̂ .093, found .250, RR .177, encoder formula top-1 .897, retrieval 3.944, MIST isomer RR .653; one-epoch cooldown p̂ .102, found .241, RR .182, encoder formula top-1 .897, retrieval 3.970, MIST isomer RR .666. **Picked: epoch 4 + one-epoch cooldown** (`joint-roles-1e-4/cooldown-epoch/step-7604/checkpoints/final.ckpt`, 18:43); step 4 started on it. It is cooled down from the run's own config (`--model.memory-structures 268643`; `configs/baseline.yaml` now counts 273,615 and the checkpoint would not load). The end read ran on CPU because Lightning moves the module off the GPU after `fit`; `DecoderReads.record` now moves it to CUDA, and the pass-end value was read on GPU from `decoder.pt` with `read_decoder_novo.py`.  Pass 2 resumed 2026-11-20 21:58 (step 775,829). Stop rule (user): two reads in a row below
   the best (pass-1 end .719 counts; the controller started from the invalid .620, which changes no decision since the 800k and 900k reads both beat .719), at most the full pass; `outputs/training/logs/pass2-controller.py` copies each
   read step's checkpoint to `checkpoints/step-<N>.ckpt`, stops the run when the rule fires and runs 80k-step cooldowns
   `pretrain-full-t512-cool2-s<N>` from the best two read points at the schedule's rate there (4e-4 × .5^(step / 775,898)). The run's `config.yaml` was upgraded to the new schema (validation subset, warm-up
   steps; the original is `config-pass-1.yaml`).
3. **Joint fine-tune**, queued 2026-11-20 22:18 by `outputs/training/logs/night-chain.py` after the pass-2 controller:
   the decoder pick (each pass-2 cooldown and today's read per molecule; the best pass-2 cooldown is taken if its paired
   p̂ gain exceeds 2 standard errors), then `train_joint_pipeline.py --spectra-per-molecule 16` into
   `modular-pipeline/joint-roles` (constant encoder and decoder rate 2e-4 from the encoder screen's config, MIST 1e-4),
   p̂ on the deciding 512 each epoch with the stop rule counted from epoch 2 and a 12-epoch budget, then cooldowns from the
   best two epochs and the pick by p̂. From the picked encoder, MIST and decoder; its annotations (`build_joint_annotations.py`)
   are rebuilt from the picked encoder, whose formula shortlist they hold.
   **Step 4 (user, 2026-11-20: does not wait for the user):** `outputs/training/logs/step4-chain.sh` waits for the night
   chain, exports the picked joint (`export_joint.py` into `outputs/kaggle/joint-novo-roles/dataset`, pack `roles`), runs
   the fold-0 slice check, then the [fold-0 ranker set](one-model-ranker/fold0-sets.md#commands) stages for the hold-out and Multiplex
   sets (encode, pool, masked and class-1 de novo, candidates, GLACIER with two shards, ICEBERG, references); a failure
   stops the chain at that stage.

## Cooldown and joint-sampler fixes (2026-11-24)

- Cooldown branches and weights-only resumes restarted the fingerprint teacher fade at step 0, so fine-tune and joint
  cooldowns annealed on about 85-100% true fingerprints. `cooldown_start` now returns the branch step and the fade
  continues from it (`step_offset`).
- The joint script's `EpochSampler` never received the epoch (Lightning looks only at `batch_sampler.sampler`), so
  every joint epoch redrew the same weighted sample with replacement. `JointModule.on_train_epoch_start` now sets the
  absolute epoch. Joint runs and fine-tune cooldowns before this date carry both effects.
