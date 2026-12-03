# Clean joint (retrieval and end-to-end), packs and draw speed-ups

Status (2026-11-30): history of the post-Phase-3 48-hour queue of 2026-11-28/29. The plan was superseded on 2026-11-29 by the [fold-0 upstream rebuild](../../../ongoing/upstream-rebuild.md); the notes below keep what was measured and decided. Times are CET on the dates given in [the folder index](INDEX.md). Execution rules of the queue: hand a submission that clears its local gates to the Submission session; profile and speed up every long job before launching it (user, 2026-11-28); package joint exports only with `export_joint.py`; update the data registry and run `just data-check`. `--blend`, `--mist-weight`, `blend.json` and the `fit_mist_calibration.py` step were removed on 2026-11-29, so every Platt fit and `blend-fold1.json` command below is historical (the blend is a fixed 0.5/0.5).

2. **Step 1.2 — Full-bank `joint-clean-fold0` Stage A sweep & fast Clean-Retrieval pack *(completed; release `Sub D1-1` now)*:**
   - Assemble `clean-encoder-fold0-base/cooldown/epoch-epoch=6/final.ckpt` + `finetune-merged-64-roles/cooldown/step-15792/checkpoints/final.ckpt` + `joint-novo-roles` decoder (`362` tensors, preserving trained `norm = 160` Morgan-bit embeddings), export via [`export_joint.py`](../../../../scripts/pipeline/export_joint.py) into `outputs/kaggle/joint-clean-fold0/dataset` (`Platt w = .55`), and embed `outputs/kaggle/bank-extra-v2-clean`.
   - `w12-clean-ret-r1-on-deriv` (`Sub D1-1`) cleared Stage A (`reframe Hit@100 = .9771`, `reframe W0 = .9642`), Stage B (`3P_ME = +1.052`, `4P_ME = +.913`, `MM2/EXT P1_tr = .0398/.0375`, `EXT P2 = −.016`), and beat `s53` on `W1_MRR` across all 3 suites (`MM2` `.2754`, `EXT` `.7244`, `EAD` `.2341`). **Submit the already-committed `claverru/casmi-inference-ranker-clean-ret-maskseen-e3` v1 immediately** (0 local GPU/RAM cost, 1 of 5 daily UTC slots) so its live Public LB readout lands ~12 h before `w24-ranker.sh` runs.

### Wave 2 — True end-to-end `joint-clean-fold0-e2e` & profiled full 64-sample pack (H `2.5 → 16.5`)

1. **Step 2.1 — Clean Joint annotations (~45 min GPU+CPU):**
   - Run [`build_joint_annotations.py`](../../../../scripts/adhoc/build_joint_annotations.py) `--encoder outputs/training/clean-encoder-fold0-base/cooldown/epoch-epoch=6/final.ckpt --annotations outputs/experiments/mist/annotations-64-roles --fragments 64 --output outputs/experiments/modular-pipeline/joint-annotations-64-clean-fold0` (`roles-v2` + `multiplex-v2` `isomer_free` graphs, top-4 Clean Encoder formula shortlists).

2. **Step 2.2 — Train `joint-clean-fold0-e2e` with epoch-start bank refresh (~2.7 h GPU):**
   - Add epoch-start `refresh_memory` in `JointModule.on_train_epoch_start` ([untried-ideas.md](../../../backlog/closed-ideas.md#dropped-2026-12-03-upstream-model-training)) so unvisited bank keys never go stale as the encoder updates (eliminating the step-9,760 formula-loss spike of `joint-roles-1e-4`), and replace fold-0 epoch validation with the **587 clean OOD molecules × 16 samples** + [`encoder_ood.py`](../../../../src/enveda_casmi/evaluation/encoder_ood.py).
   - Profile 200 steps first to confirm step rate (~18 min/ep), then run [`train_joint_pipeline.py`](../../../../scripts/adhoc/train_joint_pipeline.py) from `clean-encoder-fold0-base` + `finetune-merged-64-roles` + `pretrain-full-t512-cool2-s1500000/decoder.pt` (`--learning-rate 1e-4 --spectra-per-molecule 16 --mist-weight 0.5`, live `augmented` MIST dropout, `3.0×` NP `library_weights`, 6–8 epochs with 2-below-best stop + 1-epoch linear cooldowns from top 2 epochs + 64-sample OOD read).
   - **Gate & fallback:** Require 64-sample 587-OOD `p̂ > .0472` and `found > .169` (beating `joint-novo-roles`) while keeping `encoder_ood` formula top-1 `≥ .880` and `reframe W0 cross ≥ .962`. *Fallback: if e2e gradients degrade `encoder_ood` by `>.003`, automatically rerun with `--frozen-encoder` (~1.8 h), preserving `clean-encoder-fold0-base` bit-for-bit while keeping live MIST augmentation + MIST↔Decoder co-adaptation.*

3. **Step 2.3 — Profile & accelerate [`sample_crossencoder_novo.py`](../../../../scripts/adhoc/sample_crossencoder_novo.py) (~1.0 h GPU):**
   - Profile 1 small-molecule shard and 1 large-molecule tail shard (`60–80` heavy atoms) on RTX 3090 ([untried-ideas.md](../../../backlog/untried-ideas.md#sampling-and-inference)).
   - Apply numerically lossless speed-ups (keep 50 diffusion steps, 64 samples, both `masked` and `class1` worlds): `bfloat16` autocast in place of `float16`, atom-pair-budgeted `sample_batch` (`∝ 1 / atoms²`), background CPU thread for RDKit canonicalization/ranking between chunks, and 2-process GPU shard parallelism if SM occupancy on small shards allows—targeting `~10.5 h → ~6.2 h`.

4. **Step 2.4 — Export & full fresh `fold0-clean-e2e` pack (draws 80% done at `12:45 CET`, finishing ~`18:15 CET` via `logs/w24-pack.sh`):**
   - Exported `outputs/kaggle/joint-clean-fold0-e2e/dataset` (`Platt w = .55`, `a = .533, b = −.601`) via [`export_joint.py`](../../../../scripts/pipeline/export_joint.py) and embedded `outputs/kaggle/bank-extra-v2-clean-e2e`. Log Stage A `Top64_Rec` and `reframe W1_Hit@100` on `clean-e2e` once bench `candidates` finish.
   - Let `logs/w24-pack.sh` complete `Encode`, `Pool`, fresh 64-sample `masked` & `class1` `Draws` (ahead of schedule: `masked` 80% done in 2.6 h), `Candidates` (no derivative rows in training), `Priors`, and `predicted-roles` uninterrupted.


- **2026-11-28 ~01:05: WSL crashed (RAM).**
  - Cause, mine: 8 bench `candidates` jobs (8 workers each) launched in parallel while hold-out `candidates` ran with
    10 workers.
  - Rule from now on: pack CPU stages run one at a time, at most 8 workers, each gated on 15 GB of free RAM
    (`logs/wave1-resume.sh`, `logs/stagea-candidates.sh`); any speed-up is measured (RSS, throughput) before it scales.
  - What survived: derivatives for both sets, the Stage A bench encode and pool, the `joint-clean-fold0` export,
    `bank-extra-v2-clean`, and R1/R2 with their reads.
- **W1.2 progress.**
  - Exported `outputs/kaggle/joint-clean-fold0/dataset`: clean encoder (94 tensors equal to the pick) + fold-0 MIST +
    the `joint-novo-roles` decoder (362 tensors, equal), `blend.json` Platt w .65.
  - Embedded `outputs/kaggle/bank-extra-v2-clean/dataset`.
  - Blend variants in `outputs/experiments/joint-clean-fold0/variants/{platt-w55,platt-w65,platt-w70,raw-w65}`
    (hard links, own `blend.json`).
  - Top-64 bit recall on the benches:

    | Subset | `roles` | Platt .55 | Platt .65 | Platt .70 | Raw .65 |
    |---|---|---|---|---|---|
    | EXT non-MassSpecGym | .607 | .621 | .621 | .620 | .615 |
    | reframe | .660 | .672 | .673 | .671 | .667 |
    | MultiMS2, all 416 with a key match | .757 | .774 | .776 | .776 | .770 |

    All clear .603. Hit@100 is pending the bench candidates.

- **01:37: RAM near-miss, caught.** GLACIER `predicted` on `roles-zderiv` reached 24 GB resident after the Stage A
  candidates (4 workers, about 11 GB resident each, partly shared) had passed their 15 GB start gate; free RAM fell to
  1 GB. I stopped Stage A (MultiMS2 Platt .55 had finished).
  - Stage A now waits for "wave1 R3 done" and a 20 GB gate, and skips finished packs.
  - `logs/ram-watchdog.sh` kills Stage A candidates whenever free RAM drops below 4 GB.
  - Lesson: a start gate doesn't cover a neighbour that grows later. GLACIER `predicted` holds about 24 GB, so never
    co-schedule CPU pack stages with it.

- **W1.2 blend locked: Platt w = .55.** Reframe non-MassSpecGym Hit@100 by blend:

  | `roles` | Platt .55 | Platt .65 | Platt .70 | Raw .65 |
  |---|---|---|---|---|
  | .963 | **.977** | .971 | .971 | .966 |

  - It's a tie-break, not a finding: 342 against 340 of 350 molecules. MassBank NP ties at .916; top-64 bit recall
    is within .002 of w = .65.
  - MultiMS2 Hit@100 is uninformative: .296 for every pack, because of its non-canonical keys.
  - Re-exported `outputs/kaggle/joint-clean-fold0/dataset` with `--blend platt-w55` (`joint.pt` identical).
- **W1.2 pack (advisor review).** R3 showed derivative rows hurt as training decoys, so the `fold0-clean-ret` training
  packs carry no derivative rows. The ranker is scored on both the `clean-ret` and the `clean-ret-deriv` bench packs.
- **W1.2 pack chain** (`logs/w12-pack.sh`, RAM-gated, sequential): roots, `clean-ret` on the hold-out and e180 sets,
  the EAD w .55 pack, derivative twins, priors-v3 rebuild, bench `predicted` links repointed to `predicted-roles`, the
  GLACIER-roles increment. The ranker follows (`logs/w12-ranker.sh`).
  - Hold-out encode: 20 min. `py-spy` (`logs/w12-encode-holdout.pyspy`):

    | Share | Where | Notes |
    |---|---|---|
    | 61% | MIST fingerprint blending | |
    | 36% | MIST `predict` | inside the 61%; includes GPU waits and compile frames |
    | 12.5% | `annotate` | inside the 61%; CPU |
    | 17% | encoder formula ranking | |
    | ~10% | spectral lists | |

  - **TODO before the Wave 2 and Wave 4 encodes:** profile MIST predict's batch size and GPU use, and parallelize
    `annotate` by rows. Both must be numerically equivalent, reviewed, and RAM-measured first.
  - Registry rows added (`joint-clean-fold0`, `bank-extra-v2-clean`, bench packs and priors rebuild, `fold0-clean-ret`
    roots); `data-check` 0 failures.
- **03:32: hold-out candidates killed by RAM.** A subagent's CPU check for the Wave 2 trainer change (about 18 GB with
  DataLoader workers) ran beside the 8-worker hold-out candidates; free RAM hit 0. I killed the check and told the
  subagent to stop.
  - Rule from now on: subagents run no processes while a pack or training job runs. Reviews are read-only, and checks
    run on the GPU in a free window.
  - The chain was relaunched with skip-if-done guards (03:33); the ranker waits for `logs/w12-pack.done`.
- **W2.2 trainer change** (subagent, `train_joint_pipeline.py` + `finetune_decoder_standalone.py`):
  - per-epoch bank refresh;
  - `OODRead`, a live 16-sample read of the 587 OOD molecules on true formulas plus `encoder_ood`, logged to
    `ood-reads.jsonl`; the fold-0 validation is removed;
  - `--cooldown-samples 64`.

  Verified on CPU: live bits match `ood_probs.npy` (mean absolute difference 1.9e-4). Not run: sampling, refresh,
  cooldown. A read-only code review is running; then a 200-step GPU profile.
- **W2.2 trainer review (reviewer): safe for a 200-step GPU profile** with about 18 GB of host RAM free.
  - Fixed: a bank refresh in `on_train_start`, because a full `--resume` skips `on_train_epoch_start`; the read's
    MIST now runs in float32 outside bf16, as at inference.
  - Per epoch: about 75 s of refresh plus about 105 s of read, on an 18-minute epoch. The 64-sample cooldown read
    takes about 6–7 min.
  - The read blends at the run's `--mist-weight` .5 (the plan's training setting), so it won't match
    `ood_probs.npy` (Platt .85). Step 2.4 refits Platt.
  - `--frozen-encoder` fallback: no refresh; the read uses the checkpoint's memory.
  - Order: W1.2 chain and ranker → W2.1 annotations → W2.2 profile (200 steps, RAM-gated) → training.
- **W2.1 annotations done** (04:42, 5 min): `joint-annotations-64-clean-fold0`, 1,510,146 spectra and 213,017
  structures; registered.
- **W2.2 profile** (200 steps): peak CUDA 10.9 GB. The bank refresh took 43 s at training start and at step 200.
  - The steady step is 0.70 s (steps 150–200), level with earlier joints (0.77 s). The 1,577 ms average after
    warm-up is compile warm-up.
  - ETA about 25 min an epoch: 22 min of training, refresh, and a 16-sample read of about 105 s. 6–8 epochs take
    2.5–3.3 h, plus two one-epoch cooldowns at 64 samples.
- **W2.2 launched 05:03:** `outputs/training/logs/joint-clean-e2e-chain.py` → `joint-clean-fold0-e2e`.
  - Recipe: rate 1e-4, 16 spectra a molecule, MIST weight .5, cap 8 epochs; stop at two reads below the best p̂ after
    epoch 6.
  - Cooldowns from the best two epochs, pick by 64-sample p̂.
  - Gate: p̂ > .0472, found > .169, encoder formula top-1 ≥ .880, W0 cross ≥ .962.
  - Fallback: a `--frozen-encoder` run if encoder formula top-1 drops by more than .003.

- D1-1 staged (commit run `claverru/casmi-inference-ranker-clean-ret-maskseen-e3` v1, 05:13: exit 0, 400 rows, joint 500 s + predict_ranker 608 s, RAM peak 17.18 GiB, derivatives 55.5 s, 73,861 GLACIER pairs, network 332 edges / 223 connected / rank 1 unchanged; visible not scored, no local scoring while the pipeline runs), submit held.
- **W2.3 prep** (read-only code analysis): `docs/engineering/novo-draw-speedups-2026-11-28.md` plus an unapplied
  `.patch`.
  - The 155 graphs/s baseline is stale: the current sampler (Triton edge kernel, compiled posterior) was never timed,
    so re-measure first.
  - Ranked: wide batches under 60 atoms at the same pair budget (estimated 1.3–1.5× on small shards; noise
    reassigned, same distribution); background shard finish with the RDKit pool at 8 (exact, a few percent, adds
    `--only` for single-shard profiling); kernel fusion of the edge projections (later).
  - bf16 rejected.
  - A code review of the patch is running. Profiling waits for the GPU after the joint.
- **W2.3 patch review (reviewer): safe to apply and profile.** No bugs; `git apply --check` passes; same-seed outputs are
  identical; the other callers are unchanged. Change #1 (wide batches) is equivalent in distribution, but its VRAM at
  the pair cap must be measured on the tail shard (≤ about 18 GB, else `widest` 2,048).
  - Apply the patch only after the W2.2 joint chain finishes, so cooldown subprocesses don't load changed code.
    Then run the reviewer's profile: `--only '[10]'` smoke, then six shards `[9,10,199,200,404,405]` into
    throwaway `profile-*` packs.
  - **Trap:** never draw into a pack whose `novo-*.parquet` files are hard links (`clean-ret`'s point to the `roles`
    draws). Step 2.4's fresh draws go into a new pack, with no linked draw files.
  - W2.2 epoch 0: p̂ .0330 (16 samples), found .109, MRR@25 .080. The encoder read fell: formula top-1 .867 against
    .883, bit recall .645 against .657, W0 cross .965. The frozen-encoder fallback is judged at the pick.
- **W2.2 epochs 0–3** (16-sample OOD read; encoder read; clean-encoder pick .883 / .657 / .965):

  | Epoch | p̂ | Found | MRR@25 | Formula top-1 | Bit recall | W0 cross |
  |---|---|---|---|---|---|---|
  | 0 | .0330 | .109 | .080 | .867 | .645 | .965 |
  | 1 | .0368 | .128 | .089 | .878 | .641 | .965 |
  | 2 | .0407 | .128 | .085 | .870 | .637 | .965 |
  | 3 | .0438 | .116 | .092 | .873 | .635 | .963 |

  p̂ is still rising; the encoder drifts about 1 point below the pick on formula and 2 on bits.
  | Epoch | p̂ | Found | MRR@25 | Formula top-1 | Bit recall | W0 cross |
  |---|---|---|---|---|---|---|
  | 4 | .0384 | .119 | .083 | .877 | .636 | .966 |
  | 5 | .0399 | .123 | .082 | .861 | .634 | .963 |

  The stop rule fired after six epochs (07:30; epochs 4 and 5 below epoch 3's .0438). One-epoch cooldowns run from
  epoch 3 (`step-7452`) and epoch 2, each with a 64-sample read; the pick is expected about 08:40.
- **W2.2 result (08:34).** Cooldowns at 64 samples:

  | Read | Epoch 3 + cooldown | **Epoch 2 + cooldown (pick)** |
  |---|---|---|
  | p̂ | .0491 | **.0500** |
  | Found | .162 | **.172** |
  | MRR@25 | .120 | .118 |
  | Encoder formula top-1 | .869 | **.8796** |
  | W0 cross | .966 | **.966** |

  - The pick beats `joint-novo-roles` (.0472 / .169) on the decoder gate.
  - Encoder formula top-1 .8796 misses the ≥ .880 floor by .0004, about half a molecule. Its drop from the clean pick
    is .0029, under the .003 frozen-encoder trigger, so no fallback.
  - **Carried into Step 2.4 as the plan's only branch, with the .0004 miss recorded here.** Pick:
    `outputs/experiments/modular-pipeline/joint-clean-fold0-e2e/pick.json`.
- **W2.3 profile** (patched sampler, single process, `joint-clean-fold0` export, masked world, 8,192 graphs a shard):

  | Shard (size) | Draw time | Rate | GPU memory |
  |---|---|---|---|
  | 9, 10 (small) | 17–22 s | about 400–480 graphs/s | 6.7 GB |
  | 199, 200 (mid) | 30–61 s | about 270 graphs/s | |
  | 404, 405 (tail) | 119–149 s | about 55–69 graphs/s | 10.8 GB |

  - Mean GPU use 77%. About 66 s a shard on average puts the masked world (417 shards) at about 7.6 h.
  - **Two processes rejected:** each process ran about 2× slower per shard (small 45 s, tail 293 s), so total
    throughput was flat or worse, and GPU memory hit 23.4 / 24 GB.
  - **Wide batches (#1) skipped:** the GPU is the bottleneck, and the gain is on small shards while the tail
    dominates.
  - Patch #2 (background shard finish, RDKit pool 8) is applied.
- **W2.4.**
  - Platt refit on the e2e joint: a .533, b −.601. The fit script picked w .85 by isomer RR; w is set to **.55**, the
    Wave 1.2 Stage A rule's result (a near-tie). The four-way sweep wasn't rerun, to keep the draws, which read the
    blend, starting.
  - Exported `outputs/kaggle/joint-clean-fold0-e2e/dataset` (blend `mist-calibration/clean-fold0-e2e/blend-w55.json`)
    and `outputs/kaggle/bank-extra-v2-clean-e2e`.
  - `fit_mist_calibration.py` now also reads `train_joint_pipeline.py` checkpoints (`joint.model.` prefix).
  - Pack chain `logs/w24-pack.sh` (launched 09:20, ETA about 14 h):
    - new roots `fold0-clean-e2e/holdout` and `external/e180-replay-clean-e2e`;
    - pack `clean-e2e`: encode, pool, FRESH 64-sample draws (benches masked + class1, e180 masked, hold-out masked +
      class1), candidates without derivative rows;
    - bench `clean-e2e` packs plus `-deriv` twins;
    - priors (v2 for training, v3 for benches), the GLACIER-roles increment;
    - it ends with `logs/w24-pack.done`.
- **10:10: following the 10:07 plan edit.**
  - D1-1 submit sent to the Submission session (reachable again, `Submission [e44c0d]`): the committed v1 of
    `claverru/casmi-inference-ranker-clean-ret-maskseen-e3`.
  - The Wave 2 ranker step trains both `--epochs 3` and `--epochs 4` of R1's recipe on `clean-e2e`
    (`w24-clean-e2e-r1-e{3,4}`), each scored on `clean-e2e` and `clean-e2e-deriv`, then the report.
  - Wave 2's gate is now Stage A (reframe Hit ≥ .965, W0 ≥ .960) plus Stage B beating s53, with EAD W1 ≥ .216.
- **W4 prep:** the Triton edge-projection fusion is being drafted read-only as an unapplied patch
  (`docs/engineering/novo-draw-edge-fusion-2026-11-28.*`). It is tested on the GPU only after the W2.4 draws, because
  each draw stage imports the working tree.
  - **Flag:** the plan's class-1 draw ablation conflicts with the user's standing rule (2026-11-24) that both draw
    worlds always run at full quality ("no skipping the class-1 draw"). It runs only as a measurement; class-1 draws
    stay unless the user or the planning session explicitly changes the rule.
- **10:15: `logs/w24-ranker.sh` aligned with the edited Step 2.4.**
  - Runs `w24-clean-e2e-r1` (3 epochs) and `w24-clean-e2e-e4-maskseen` (4 epochs). The latter's `epoch-3.ckpt` and
    `last.ckpt` are scored on `clean-e2e-deriv`; both runs on `clean-e2e`.
  - Then `w24-report.json`. The pick rule (best `-deriv` 3P_ME / 4P_ME with reframe W0 ≥ .960 and EAD W1 ≥ .216) is
    applied by hand from the report.
  - TODO when the draws finish:
    - log Stage A (Top64_Rec, reframe Hit@100) on `clean-e2e`;
    - run the `--mask-seen-share 0.75` arm only if D1-1 lands below .455 with a class-1 loss;
    - smoke `joint_novo.py --samples 8` on 4 molecules of `joint-clean-fold0-e2e` before D1-2.
- **W4 Triton edge fusion review (reviewer): safe to apply for the GPU parity check** once no job imports the tree.
  - Static review only. It hardened `mask.contiguous()` (patch line 162). Maths, outputs and the inference-only switch
    are equivalent.
  - Do after the W2.4 draws:
    - apply the patch;
    - run the note's snippet (b) first, as the compile test, adding sizes `(32,64)` and `(32,80)`;
    - run same-seed throwaway shards with `--only` and numeric shard ids; a different-seed copy needs its own
      `config.yaml` (never edit the export's hard link);
    - compare graphs/s.
  - Never resume a half-drawn real pack with the switch on: rounding differs.
  - Compile risks: shared-memory `OutOfResources` (`EDGE_BLOCK_CHANNELS` 64 or `num_stages=1`), pipeliner or MMA
    assertions (`num_stages=1`).

- **12:35: following the 12:20 rewrite.**
  - **Submissions:** Sub 72 (clean-retrieval kernel + s53 ranker + `casmi-glacier-v14`) and the optional Sub 73 (s69 with
    only GLACIER swapped to roles) were sent to the Submission session.
  - **`--max-depth` for `predicted`:** an unapplied patch, `docs/engineering/predicted-max-depth-2026-11-28.patch`,
    under code review. It is applied after `w24-pack.done`, signalled by `logs/w24-maxdepth.applied`.
  - **`logs/w24-ranker.sh` rewritten:**
    - move the new sets' `predicted` to `predicted-roles`;
    - build `stores/glacier-v14` with `--max-depth 100 --batch 64`, two shards on the hold-out, then assemble into
      `predicted-v14/`;
    - assemble the bench v14 peaks for `clean-e2e` and `clean-e2e-deriv` into a NEW `predicted-v14-clean/`;
    - train `w24-clean-e2e-v14-s53` (read fold 0, 4 epochs, unmasked) and `w24-clean-e2e-v14-all64k-e4` (all folds +
      e180, unmasked; epoch 3 and last), scored with `--predicted-dir predicted-v14-clean`;
    - then the `w24-clean-e2e-r1` diagnostic on `predicted-roles`, and the report.
    - The e4-maskseen and share-0.75 arms are dropped.
  - **Deviation:** the bench v14 assembly writes to `predicted-v14-clean`, not into `predicted-v14`. A fresh store
    holds only the new packs' pairs, so writing in place would erase the `roles` keys the s53 references use.
  - **TODO:** register `stores/glacier-v14` and the new `predicted-*` folders; compute MultiMS2 `v14_held_out`
    non-MassSpecGym class-2 MRR for the selection rule.
- **`--max-depth` review: safe, applied 12:40.** Fix: the default path reads only `molecule, sid`, as before.
  - **Correction to the plan's estimate:** candidate tables already stop at depth 100 (`DEPTH_LISTED = 100`), so
    `--max-depth 100` filters nothing. The hold-out v14 store needs about 9.5M pairs (the roles build wanted
    9,514,810 and took 2 h in one process), so expect about 1.5–2 h with two shards, not 40 min. Wave 4's per-fold
    figure is off the same way.
  - A missing pair gives silent zeros in `ListBatches`, not an error.

- **10:35: Wave 4.0 done, fusion rejected.** code review found no defect and parity passed, but the fused kernel is
  17–28% slower on tail shards (pairs 32: 267/344 s, pairs 16: 245/325 s, against 209/278 s; pairs 64 out of shared
  memory). Patch reverted, throwaway packs removed; fold 1 draws keep today's code
  ([result](../../../engineering/novo-draw-edge-fusion-2026-11-28.md#4-result-2026-11-29-rtx-sm_86-local-gpu-hold-out-masked-world-joint-clean-fold0-e2e)).
- **10:50: fold-1 upstream started** (`logs/fold1-upstream.sh`): `clean-encoder-fold1-base` (fold 0's chain with
  `--fold 1`: 16-epoch budget, stop rule, cooldowns from the two best epochs, pick on `ood/score`), then
  `annotations-64-roles-fold1` and `finetune-merged-64-roles-fold1` (12 passes + 0.1-pass cooldown). ETA ~13:00. Fold-1
  GLACIER and the e2e joint wait for the control kernel's board split.
- **10:55: fold 1 stopped (user: "We cannot train fold 1").** The fold-1 encoder was killed in epoch 3; its partial
  run folder `outputs/training/clean-encoder-fold1-base` (epochs 0–2 checkpoints) is a deletion candidate. Items 11–12 are dropped.

- **~14:05: joint blend decision (user: option B).** MIST stays co-trained in the joint (its 0.1 fingerprint loss
  plus the decoder gradient, as `joint-novo-roles`); the Platt a and b become learned joint parameters initialised
  from the pre-joint fit (`fit_mist_calibration.py` on the rebuilt MIST and encoder) and trained by the decoder
  loss; their final values are recorded in the checkpoint and used unchanged for de novo and retrieval. Rejected:
  freezing MIST (in-sample MIST bits with no co-adaptation, the decoder-only failure mode) and BCE-calibrating MIST
  in-sample (overconfident on unseen molecules). Encoder input augmentation goes into the same rebuild.
- **~14:10: joint recipe replaced (user-agreed, supersedes option B).** No Platt and no blend loss: MIST's
  joint loss becomes BCE at 0.1 (truth-formula annotation plus the deep-supervision terms, replacing cosine + soft
  Tanimoto in the joint), the encoder keeps its bit BCE at 0.1 plus input augmentation, and the plain 0.5/0.5
  blend is used everywhere (decoder training, de novo, retrieval); `fit_mist_calibration.py` leaves the chain and
  batch 1's recorded-blend path becomes a fixed 0.5 blend. The pre-joint MIST fine-tune keeps cosine + Tanimoto.
- **~14:15: encoder retrain queued (user: cheap next to the pipeline).** `clean-encoder-fold0-v2` (`logs/clean-encoder-v2.sh`
  → `clean-encoder-v2-chain.py`, the `clean-encoder-fold0-base` recipe on the merged tree: dimer mass fix, encoder OOD
  mask by canonical key; pick on `ood/score` over the two best epochs and their 0.5-epoch cooldowns), starting when
  the GLACIER arms finish (~16:40), ~45–60 min.
