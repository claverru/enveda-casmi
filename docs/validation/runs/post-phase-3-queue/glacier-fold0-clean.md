# GLACIER fold-0 clean fine-tune (steps 2.5a-2.5c) and the D1-2 submissions

Status (2026-11-30): history of the post-Phase-3 48-hour queue of 2026-11-28/29. The plan was superseded on 2026-11-29 by the [fold-0 upstream rebuild](../../../ongoing/upstream-rebuild.md); the notes below keep what was measured and decided. Times are CET on the dates given in [the folder index](INDEX.md). Execution rules of the queue: hand a submission that clears its local gates to the Submission session; profile and speed up every long job before launching it (user, 2026-11-28); package joint exports only with `export_joint.py`; update the data registry and run `just data-check`. `--blend`, `--mist-weight`, `blend.json` and the `fit_mist_calibration.py` step were removed on 2026-11-29, so every Platt fit and `blend-fold1.json` command below is historical (the blend is a fixed 0.5/0.5).

5. **Step 2.5 — Settled 5-Fold-Compatible GLACIER Fine-Tuning Recipe (`glacier-fold0-clean`), 2-Shard Store & Matched Ranker (~4.2 h GPU after `w24-pack.done`; prep read-only during draws):**
   - **Step 2.5a — External OOD Decider [`glacier_ood.py`](../../../../src/enveda_casmi/evaluation/glacier_ood.py) + [`read_glacier_ood.py`](../../../../scripts/adhoc/read_glacier_ood.py) *(written & reviewed at `13:45`; ~25 s/read at `batch 128`)*:**
     - Add `--exclude-keys` (`data/prepared/bench-ood-keys/keys.parquet`, `1,499` `ik14` keys) to [`finetune_glacier.py`](../../../../scripts/adhoc/finetune_glacier.py) (`training_rows`: filter `~raw_key.is_in(excluded) & ~metric_key.str.slice(0,14).is_in(excluded)`; drops `0` structures on Fold 0 and `~905` = `0.4%` on Folds `1..4`) so the exact same external OOD evaluator is **100% leak-free across all 5 folds (`0..4`)**:
       1. **`reframe_timstof` (`bench-ext`, `~massspecgym_train` Class-2 molecules with same-formula decoys):** Bruker `timsTOF` natural products/drugs across `[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Na]+`, `[M+NH4]+`.
       2. **`ext_np` (`bench-multims2` + `massbank-2026-np` + `casmi2022`, `~massspecgym_train` Class-2 molecules):** external COCONUT natural products & blind CASMI challenge molecules across positive + negative mode.
       3. **`e180_timstof` (`external/e180-replay-clean-e2e`, fixed seeded `600` Class-2 molecules stratified across `[M+H]+` and `[M-H]-`):** pure Bruker `timsTOF` unseen structures (`0%` in `train.parquet`).
     - **Scoring & Decider (`ood/glacier_score` for checkpoint selection; `ood/strict/glacier_score` for baseline comparison):**
       - On fixed `clean-e2e` `truth + top-24 Bernoulli` same-formula isomer lists (held identical across all folds `0..4`), predict the store representation (`strongest` 16 peaks at `20` and `40 eV`, `--read-batch 128`) and compute isomer reciprocal rank:
         $$\text{ood/glacier\_score} = 0.45 \cdot \text{MRR}_{\text{reframe\_timstof}} + 0.35 \cdot \text{MRR}_{\text{ext\_np}} + 0.20 \cdot \text{MRR}_{\text{e180\_timstof}}$$
       - **Why these weights:** **65% Bruker `timsTOF`** (`0.45 + 0.20`) matching the 100% `timsTOF` test instrument while keeping **80% Natural Products / Challenge sets** (`0.45 + 0.35` vs `0.20` `enveda-180`), so if later passes overfit synthetic `enveda-180` chemistry at the expense of natural products ([glacier-finetune.md](../../../validation/runs/glacier-finetune.md#natural-products-plateau-at-pass-1)), `ood/glacier_score` turns down immediately. **Right after `w24-pack.done` (before training)**, run [`read_glacier_ood.py`](../../../../scripts/adhoc/read_glacier_ood.py) (`--batch 128`) on `released`, `glacier-roles`, and `glacier-v14` (< 2 min) and compare baselines on **`ood/strict/*`** (unseen by both `v14` and `roles`); within `glacier-foldK-clean`, use full **`ood/glacier_score`** (`100%` unseen across all 5 folds, smaller `SE ≈ ±.0035`) for early stopping and cooldown picks, and hold out **`bench-ead`** (`--ead`) untouched for one final confirmation on the winner.
   - **Step 2.5b — Fine-tune `glacier-fold0-clean` straight from `glacier-msg/best.ckpt` via [`finetune_glacier.py`](../../../../scripts/adhoc/finetune_glacier.py) (~2.0 h GPU; park `train_glacier_clean.py` from-scratch detour):**
     1. **Update [`finetune_glacier.py`](../../../../scripts/adhoc/finetune_glacier.py) (~40 lines, reviewed before `w24-pack.done`):** replace `ListRead` (`coconut novel`) with `GlacierOODEvaluator(pack=cli.read_pack, batch=cli.read_batch, workers=cli.workers)` (`DECIDING = "ood/glacier_score"`), add `--exclude-keys: Path | None`, `--min-passes: float = 1.0`, `fused=torch.cuda.is_available() and self.cli.device == "gpu"` in `AdamW`, skip unused `released_*` buffer copies when `released_decay <= 0`, and export `glacier.pt` on the picked cooldown. *(`train_glacier_clean.py` stays parked; the unfrozen `fragment_decoder` runs as Step 2.5b′.)*
     2. **Fixed proven settings (from all prior GLACIER ablations):** `--released outputs/experiments/forward-models/weights/glacier-msg/best.ckpt --fold 0 --exclude-keys data/prepared/bench-ood-keys/keys.parquet --batch-size 32 --learning-rate 1e-4 --warmup 1000 --per-group 4 --np-weight 1.0 --e180-weight 1.0 --read-every 0.5 --read-batch 128` (`~1.33M` capped rows/pass = `~41,435` steps/pass; profile 200 steps first to confirm `≥ 670 spectra/s` ≈ `~30–33 min/pass`).
     3. **Constant exploration + smart early stopping ([length-recipe.md](../../../validation/length-recipe.md)):** Save a full checkpoint (`weights + AdamW + step`) and run `GlacierOODEvaluator` (`~25 s`) every `0.5` pass (`~15–16 min`). Enforce `--min-passes 1.0` burn-in (`[M-H]-` and `timsTOF` mature past `1.0` pass at `batch 32`), then stop once **`2` consecutive `0.5`-pass reads fall below the best `ood/glacier_score`** (hard cap `--passes 5.0`, user 2026-11-28).
     4. **Cooldown branches:** From the **top 2 constant checkpoints** by `ood/glacier_score`, run linear decay to zero over **`--cooldown-passes 0.5`** (`~20,717` steps ≈ `16 min` each; also check `0.25` pass on the #1 checkpoint, `8 min`, in case `0.5` softens NP slices). Pick the branch maximizing `ood/glacier_score` (verifying `ood/strict/glacier_score` beats `glacier-roles` and matches/beats `glacier-v14`), confirm once on untouched `bench-ead` (`--ead`), and export `outputs/kaggle/glacier-fold0-clean/dataset/glacier.pt`.
   - **Step 2.5b′ — Fragment-decoder arm `glacier-fold0-clean-frag` (user, 2026-11-28 16:00; ~3–5 h GPU after 2.5b):** the same recipe, rows, seed, batch plan, reads, stop rule, 5-pass cap and cooldowns as 2.5b, plus `--magma-cache outputs/experiments/forward-models/glacier-clean/magma-cache`: `fragment_decoder`, `frag_card_mapper` and `formula_mapper` train (decoder in train mode) with ms-pred's Hungarian fragment loss × `.1` on the MAGMa boundary targets of rows with a tree (featurised from the tree's SMILES); other rows keep the intensity loss only. No teacher-forced MAGMa intensity term. Chain `outputs/training/logs/glacier-frag-chain.py` starts when 2.5b's chain logs `chain done`, checks at the first checkpoint that the decoder weights moved, confirms on `bench-ead`, exports `outputs/kaggle/glacier-fold0-clean-frag/dataset/glacier.pt` and writes `outputs/experiments/forward-models/glacier-fold0-winner.json` (2.5b vs 2.5b′ on `ood/glacier_score`). **Step 2.5c uses the winner.** Evidence: ICEBERG's generator fine-tune on the same MAGMa labels raised `[M+H]+` isomer RR .630 → .664 and novel .578 → .643 ([ICEBERG generator fine-tune](../../../validation/runs/iceberg-generator-finetune.md#final-model-and-reads-2026-11-20)); `glacier-msg` trained this decoder on `[M+H]+` only.
   - **Step 2.5c — 2-Shard Store at `batch 128` (~1.6 h GPU for `~9.5M` pairs) & Matched Ranker Check (~35 min GPU) → `Sub D1-2`:**
     1. Build `stores/<winner>` (from `glacier-fold0-winner.json`) at **`--batch 128`** (consistent with `--read-batch 128` and the kernel's `--glacier-batch 128`, `.9996` spectrum cosine vs `batch 64`, 2 shards on hold-out under the 20 GB RAM gate ≈ `1.5–1.8 h` GPU for the `~9.5M` `DEPTH_LISTED = 100` pairs) and assemble into a fresh `predicted-gclean/` on `fold0-clean-e2e/holdout`, `e180-replay-clean-e2e`, and `bench-{multims2,ext,ead}` (`clean-e2e` and `clean-e2e-deriv`, preserving existing `predicted-roles` untouched).
     2. Check how much of `glacier-msg`'s initial Fold-0 `World 0` `[M+H]+` memorization faded after `~60k–100k` `batch-32` steps (`read_glacier_lists.py --world 1` `massspecgym` vs non-`massspecgym`, ~30 s), and train **both** `w24-gclean-maskseen` (`--mask-seen-forward`, `4` epochs cosine, scoring `epoch-3.ckpt` and `last.ckpt`) **and** `w24-gclean-unmasked` (`--mask-seen-forward` OFF, `4` epochs cosine, scoring `epoch-3.ckpt` and `last.ckpt`; plus `--mask-seen-share 0.5` only if Stage B and `W0` split) on `predicted-gclean` (~15 min each; keep `w24-clean-e2e-r1` on `predicted-roles` as baseline control).
     3. **Gate & `Sub D1-2` (uses 5th UTC slot tonight before `01:00 CET`, or first fresh slot after):** Pick the checkpoint beating `D1-1` (`w12-clean-ret-r1-on-deriv`) on `-deriv` `W1_MRR` (`MM2`, `EXT`, `reframe`, `EAD`) **and** non-MassSpecGym `W0_MRR` while holding `reframe Hit@100 ≥ .965`, `reframe W0 ≥ .966`, `3P_ME > +.50`, `4P_ME > +.50`, `EXT P2 ≤ +.06`, `P1_tr ≤ .045`. Smoke-test unified `joint_novo.py --samples 8` on 4 molecules, upload `claverru/casmi-glacier-fold0-clean` + `claverru/casmi-joint-clean-fold0-e2e` + `claverru/casmi-bank-extra-v2-clean-e2e`, and **delegate `Sub D1-2`** (`--glacier-batch 128`, ~19 min T4×2).


> [!IMPORTANT]
> **RESOLVED BY USER & RESEARCHER REVIEW (13:35) — Settled 5-Fold-Compatible GLACIER Fine-Tuning Recipe (`finetune_glacier.py` + `GlacierOODEvaluator`; park from-scratch `train_glacier_clean.py`):**
> - **Locked design (no `glacier-v14` fallback, and NO from-scratch MAGMa detour):**
>   1. **Keep and use your `13:45` reviewed `src/enveda_casmi/evaluation/glacier_ood.py` + `scripts/adhoc/read_glacier_ood.py`** (`--batch 128`, ~25 s/read). Use `ood/strict/*` for the head-to-head gate against `released`, `glacier-roles`, and `glacier-v14`, full `ood/glacier_score` (`100%` unseen across all 5 folds) for early stopping & cooldown selection, and `evaluate_ead` (`--ead`) once on the winner.
>   2. **Park `joint_training.py` / `build_glacier_magma_cache.py` / `train_glacier_clean.py` (do NOT run the from-scratch MAGMa build):** `massspecgym_train` has `0%` overlap with GLACIER validation, Ranker validation, and Ranker `Class 2/3` training, so warm-starting straight from `glacier-msg/best.ckpt` via **`scripts/adhoc/finetune_glacier.py`** is 100% 5-fold compatible (`--fold K --exclude-keys data/prepared/bench-ood-keys/keys.parquet`), avoids the cold-start / raw-vs-sqrt target / Hungarian overhead risks, and reproduces `v14`'s proven **`batch_size = 32, lr = 1e-4, warmup = 1000, per_group = 4, np_weight = 1.0, e180_weight = 1.0`** regime (`~30–33 min/pass` with `fused=True` AdamW).
>   3. **Keep `constant LR + smart early stopping + cooldown` ([length-recipe.md](../../../validation/length-recipe.md)):** Read `GlacierOODEvaluator` every `0.5` pass (`--min-passes 1.0`, `patience = 2` on `ood/glacier_score`, capped at `--passes 5.0`), then run **`0.5`-pass linear cooldowns** from the top 2 checkpoints (+ `0.25`-pass check on #1).
> - **Immediate read-only prep while `w24-pack.sh` finishes (~`18:15 CET`, `0` spawned GPU/heavy CPU processes until `w24-pack.done`):**
>   1. Wire `GlacierOODEvaluator`, `--exclude-keys`, `--min-passes 1.0`, `fused=True` AdamW, and `glacier.pt` export into `scripts/adhoc/finetune_glacier.py` (~40 lines) and review read-only.
>   2. After `w24-pack.done`: run `read_glacier_ood.py --batch 128` on `released`, `glacier-roles`, and `glacier-v14` (< 2 min) → profile 200 steps & run `glacier-fold0-clean` (~2.0 h) → build 2-shard `stores/glacier-fold0-clean` (`--batch 128`, ~1.6 h for `~9.5M` pairs) into `predicted-gclean/` → test masked vs unmasked 4-epoch cosine Ranker on `predicted-gclean` (~30 min) → ship **`Sub D1-2`** (`--glacier-batch 128`, 5th UTC slot tonight or first fresh slot after `01:00 CET`). Carry the exact recipe into `Fold 1` & `Fold 2` (`Wave 4`).


- **12:55: following the 12:48 rewrite** (GLACIER-v14 rejected by the user; fix GLACIER cleanly, Step 2.5).
  - Cancelled the queued v14 store and ranker chain (`logs/w24-ranker.sh` killed; nothing of it had run).
  - The `--max-depth` patch stays applied; it filters nothing at depth 100 (see 12:40), so the clean store also needs
    about 9.5M pairs.
  - Prep during the draws, with no local processes and new files where possible, so the pack chain's
    GLACIER-roles `predicted` step is undisturbed: the forward OOD scorer (2.5a), the `glacier-clean-fold0` trainer
    and MAGMa cache (2.5b), and the b32-cos72k schedule option. Each gets a code review before its first GPU run.
- **13:00, Step 2.5 implementation started** (two subagents, write-only, no processes):
  - (A) the `glacier-clean-fold0` from-scratch trainer: fold-0 MAGMa cache builder, unfrozen fragment decoder, ported
    ms-pred joint loss with Hungarian frag loss, 200-step profile mode, `glacier.pt` export. It downloads
    `claverru/casmi-magma-labels`.
  - (B) the forward OOD scorer (slices unseen by v14, roles and msg) and a b32 cosine-72k schedule option in
    `finetune_glacier.py`.
  - Both get code reviews, then run on the GPU after `w24-pack.done`: cache, 200-step profile, full train, ablation,
    OOD reads, gate.
  - Lesson: when requeueing a script, kill every copy by name (four `w24-ranker.sh` copies were left waiting).
- **13:05: Step 2.5 rewritten at 12:59.** Both subagents were re-briefed:
  - scorer: `GlacierOODEvaluator` in `src/enveda_casmi/evaluation/glacier_ood.py`; three suites; `ood/glacier_score`
    weighted .45 / .35 / .20; strictly-unseen mask; EAD as the separate confirmation; the cosine ablation dropped;
  - trainer: a cache over every non-bench-key row, filtered by `--fold`; constant LR with early stopping on
    `ood/glacier_score` (minimum 1.5 passes, two reads below the best) and cooldown branches (0.5 pass from the top 2,
    0.25 pass from the top 1); `magma_floor` .10; batch 32 vs 64 profile; the unfrozen-decoder `finetune_glacier.py`
    fallback.
- **13:45: Step 2.5 code written (not run)**, both under read-only code review.
  - `src/enveda_casmi/evaluation/glacier_ood.py` + `scripts/adhoc/read_glacier_ood.py`. It needs `clean-e2e` candidates
    (after the pack). "Seen by v14" is derived from `held_out.parquet` and the roles keys; the strict mask also excludes
    `in_roles_train`.
  - `src/enveda_casmi/glacier/joint_training.py`, `scripts/adhoc/build_glacier_magma_cache.py`,
    `scripts/adhoc/train_glacier_clean.py` (`profile`, `train`, `cooldown`, `read`, `export`).
  - MAGMa labels downloaded to `data/external/magma-labels-download` (11 GB).
  - Open review points: raw 100-peak intensity targets against ms-pred's sqrt top-50; InChI round-trip SMILES; the
    Hungarian step's cost. The unfrozen `--from-released` fallback is not implemented (about 10 lines, if needed).
  - Registry rows added for `joint-clean-fold0-e2e` and `bank-extra-v2-clean-e2e`; `data-check` 0 failures.
- **GlacierOODEvaluator review (reviewer): sound as the decider, after one standalone read.**
  - Fixed: the missing same-formula filter (molecules without a decoy now drop, so n falls below about 337 / 460);
    the strict mask (it was a no-op; it now excludes v14-trained and role-table training structures by metric and raw
    keys); the empty-suite NaN; mode and RNG restore.
  - **Before training:** run `scripts/adhoc/read_glacier_ood.py` on the released weights, `glacier-roles` and
    `glacier-v14` once, after `w24-pack.done` (it needs the `clean-e2e` candidates). Check n, strict n, list sizes and
    all-zero truth predictions.
  - Compare baselines on `ood/strict/` only.
  - Similarity is `forward_rerank`'s entropy, not `matching.py`'s.
  - The fallback `finetune_glacier.py` lacks `--exclude-keys`.

- **13:50: Step 2.5b code written to the revised plan (13:36). Under code review; not run yet.**
  - `finetune_glacier.py`:
    - `GlacierOODEvaluator` replaces `ListRead`; `ood/glacier_score` decides.
    - `--exclude-keys`: raw key or role-table `metric_key[:14]`, nulls filled; counts go to `data.json`.
    - `--min-passes 1.0`.
    - Fused AdamW on GPU.
    - No `released_*` buffers when `released_decay` is 0.
  - Chain `outputs/training/logs/glacier-clean-chain.py`:
    - Waits for `w24-pack.done`, then runs the reference reads (released, `glacier-roles`, `glacier-v14`; batch 128).
    - Constant run capped at 5.0 passes (user, 15:40), with a rate check at step 300: abort below 670 spectra/s.
    - Cooldowns: 0.5 pass from the top 2 and 0.25 pass from the top 1; pick by `ood/glacier_score`.
    - `--ead` confirmation reads of the pick and the references; strict gate (pick > roles, ≥ v14).
    - Exports `outputs/kaggle/glacier-fold0-clean/dataset/glacier.pt` in `build_glacier_dataset.py`'s format.
    - Logs to `wave2.log`.
  - Next: Step 2.5c (depth-100 store at batch 64, mask check, the two rankers plus the control).
- **14:25: code review fixes applied; `glacier-clean-chain.py` is launched and waiting on `w24-pack.done`** (PID in `logs/glacier-clean-chain.pid`).
  - Fixed: the cooldown candidate's `checkpoint` path was being overwritten by the read's name.
  - Fixed: there was no tqdm bar under file stdout, so the rate gate never fired. `TQDMProgressBar(refresh_rate=50)` is added and the rate now comes from a 2,000-step polled window.
  - Fixed: a relaunch after an abort would fail on the step-0 read.
  - Fixed: instrument labels were gathered before the exclusion filter (latent on fold 0, live on folds 1–4). The redundant `metric_key` join is dropped, since rows already carry it.
  - The export still runs on a FAILED gate; Step 2.5c checks the verdict in `wave2.log` first.

- **16:00: Step 2.5b′ added (user): fine-tune GLACIER's fragment decoder too, as a fold-0 arm after 2.5b.**
  - MAGMa cache built 15:48–15:5x with 4 workers (135 tasks, 12 s each single-process; 1.84M of 1.88M rows after
    exclusion have a tree).
  - `finetune_glacier.py --magma-cache` and `glacier-frag-chain.py` written.
  - code review fixes:
    - Rows whose tree SMILES ms-pred redrew (`prepared` differs) train intensity-only on their own SMILES.
    - The chain's log names no longer overwrite 2.5b's.
    - `moved()` catches any error and stops the trainer.
    - The winner file is written after the export.
    - The fragment loss sits outside the `ValueError` skip.
  - Live since 16:07; the default path is identical, so 2.5b is unaffected.
  - Fold-0 coverage: 1,384,392 of 1,519,583 training rows get targets; 99,311 redrawn, 35,880 without a tree.
  - Smoke test (direct step script; reads need the pack's `clean-e2e` suites): 120 steps, 0 skipped, all three
    modules and `root_module` move.
  - Profile on the GPU shared with the class-1 draws, in s/step:

    | Step | s/step ↓ |
    |---|---|
    | intensity-only | .135 |
    | fragment, layer loop | .257 |
    | fragment, layers stacked (applied, exact) | .191 |
    | stacked + `torch.compile` (not applied) | .184 |

    Hungarian costs 4 ms/step.
  - Standalone estimate: about 47 min/pass, so 2.5b′ takes about 4–5.5 h with cooldowns.
  - 16:20: the chain is launched, PID in `logs/glacier-frag-chain.pid`. It waits for 2.5b's chain to exit with
    `chain done`.
- **18:33: the `w24` pack is done** (draws to 17:14, CPU stages 17:14–18:33), with no failures. 2.5b's chain started at
  18:34 with the reference reads. ETA: 2.5b ends about 23:00–23:30, 2.5b′ about 03:30–04:30, then 2.5c. Speed-ups for
  the `candidates` stage are in the backlog (Sampling and inference).
- **20:15, user decision: 2.5c takes the GLACIER winner even if its bench-ead strict gate fails against roles**
  ("we have seen in many submissions that roles wasn't doing great"). The strict verdict is reported, not blocking;
  2.5c's matched-ranker gate against D1-1 decides. Reads so far: 1.5 + 0.5 cooldown .633 score / .609 strict
  (roles .616 / .620, v14 .624 / .595).
- **20:30: Step 2.5c chain written** (`outputs/training/logs/w25c-chain.sh`, not launched; under code review). It waits for
  2.5b′'s chain, reads the winner file, moves the hold-out and e180 roles peaks to `predicted-roles`, builds the
  winner's store into `predicted-gclean` (2 hold-out shards, shard 1 stopped below 4 GB free and rerun after), runs the
  four memorization list reads, trains `w24-gclean-maskseen`, `w24-gclean-unmasked` and the control
  `w24-clean-e2e-r1`, scores each on both packs, and writes `logs/w25c-report.log`.
  - Done by hand after the chain: the gate against D1-1, the `--mask-seen-share 0.5` arm if Stage B and W0 split,
    the smoke test, the uploads and the Sub D1-2 handoff.
- **20:21: 2.5b done.** Pick `step-62031 + 0.5-pass cooldown`: `ood/glacier_score` .633 (roles .616, v14 .624), strict
  .610 (roles .621: **gate FAILED**, not blocking per the 20:15 decision). Bench-ead MRR .480 against roles .494 and
  v14 .499, the loss in negative mode (.225 against .283). Exported `outputs/kaggle/glacier-fold0-clean/dataset/glacier.pt`.
  2.5b′ started 20:20 at 526 spectra/s (2.5b: 768), about 48 min a pass.
- **20:45: 2.5c chain launched** (PID in `logs/w25c-chain.pid`) after the code review. Fixes applied: fallback to the
  intensity-only pick when 2.5b′ ends without a winner, shard failures left to the assemble, fit restart clears a
  partial run, logged RAM gates (the list reads gated and non-fatal), bench links restored on exit, an 8 GB shard
  watchdog, resumable scores. End state: hold-out and e180 `predicted` → `predicted-gclean`, benches →
  `predicted-roles`; later rankers on the new store must pass `--predicted-dir predicted-gclean`.
- **21:55, user: 2.5b′'s third cooldown is 1.0 pass from the top checkpoint, in place of 0.25.** The chain was relaunched
  (PID 1870112, `WAIT_PID` holds it until the running 0.5-pass cooldown from `step-41354` ends; the old parent was
  killed, the trainer kept running). Constant run ended by the stop rule at 2.0 passes, best 1.0 pass .621 / strict .595.
- **23:16: 2.5b′ done; winner `glacier-fold0-clean` (intensity-only).** B's pick `step-41354 + 1.0-pass cooldown`:
  .626 / strict .606 against A's .633 / .610. B's cooldowns: 1.0+0.5 .624 / .621, 1.5+0.5 .614 / .600. Bench-ead MRR
  .484 against A .480, roles .494, v14 .499. The fragment loss lifted negative mode (.340 against A .225, roles .283)
  and e180 (+.005 to .011), and cost ext NP (−.013) and reframe (−.008). 2.5c started 23:16 on A's model.
- **23:21: the 8 GB watchdog stopped hold-out shard 1** (two shards: about 15 GB parent + 8 × 3 GB workers each).
  The shards now run one after the other, about 80 min each at 104 s per 100k-pair chunk, so the hold-out store ends
  about 02:10 and the 2.5c report about 03:30–04:00.
- **00:25, user instructions (GLACIER fragment decoder, fold 0):**
  1. **Stationary-fragment test (running, `logs/glacier-stationary.sh`):** 0.5-pass intensity-only cooldowns from
     2.5b′'s constant `step-41354` (.6205) and `step-62031` (.6186), without `--magma-cache`, the decoder frozen in
     eval, Adam moments carried for the 183 trained tensors of 260 (`FinetuneModule.carried`). Output
     `forward-models/glacier-fold0-clean-frag-stationary`. Started 00:29 beside the 2.5c store, 6 loader workers.
  2. **Step 2.5b″ `glacier-fold0-clean-fragsched`** (`logs/glacier-fragsched-chain.py`, waits for item 1): `--magma-cache`
     now means fragment loss .1 × .9^((step − 2500) // 2500) with no floor, intensities from an eval-mode fragment
     pass, embedder table frozen, rows without energy dropped, gradients clipped at 5; its cooldowns keep the decoder
     frozen in eval. Same reads, stop rule and cooldowns (0.5, 0.5, 1.0) as 2.5b′; writes
     `glacier-fold0-winner-fragsched.json` (against 2.5b). Under code review.
  3. Only if ext NP / reframe still plateau at pass 1.0 after item 2: `--np-weight 2.0` (or `--e180-weight 0.5`) as a
     separate arm. Each pass is 49.6% enveda-180 and 21.7% NP rows.
  - A new winner needs its own store and rankers after 2.5c (about 3.5 h).
- **00:45, user: get GLACIER right first, then continue the queue on the best GLACIER of today.** The 2.5c chain is
  stopped (hold-out shard 0 done and shard 1 partly in `stores/glacier-fold0-clean`, restartable; bench links back on
  `predicted-roles`; hold-out and e180 `predicted` point at the partial `predicted-gclean`). Order now: stationary
  cooldowns → 2.5b″ (+ the NP-weight arm only if NP and reframe still plateau at pass 1.0) → pick the best of 2.5b,
  2.5b′, the stationary cooldowns and 2.5b″ on `ood/glacier_score` → write it to `glacier-fold0-winner.json` →
  relaunch `logs/w25c-chain.sh` → the rest of the queue.
- **00:50: 2.5b″ review (reviewer) fixes applied** before its start:
  - Lightning refuses `gradient_clip_val` with fused AdamW under bf16, which would crash the first step. Clipping
    now runs in `on_before_optimizer_step` (`clip_grad_norm_` at 5 over the trained tensors).
  - `eval_fragments` now calls the inference path `model.fragments` with the decoder in eval (float32, no autocast),
    restored by `try/finally`.
  - Smoke test, 60 steps on the live file at step 6000: no skips; decoder, card mapper, formula mapper and graph
    encoder all move (max change 3.4e-3 to 4.2e-3); decoder back in train mode; embedder table frozen. 0.136 s/step
    beside the stationary cooldown.
  - Review note: the decay barely slows the decoder itself (Adam renormalises a gradient that has no other source);
    it shifts the graph encoder toward the intensity loss. Only the frozen-decoder cooldowns give stationary fragments.
  - At launch, check `data.json` for `capped_rows_missing_energy: 0`.
- **01:03: stationary cooldowns done.** From `step-41354`: .629 / strict .627 (best strict today, above roles .621; e180
  .595). From `step-62031`: .606 / .594. 2.5b″ started 01:03: 221,966 rows without energy dropped,
  `capped_rows_missing_energy` 0, 1,188,499 rows with MAGMa targets, 36,939 batches a pass.
- **04:05: 2.5b″ constant run ended by the stop rule at 4.5 passes.** Reads (score / strict): 0.5 .587 / .554, 1.0
  .597 / .574, 1.5 .607 / .585, 2.0 .610 / .600, 2.5 .622 / .608, 3.0 .620 / .601, **3.5 .634 / .612** (ext NP .620,
  e180 .595), 4.0 .629 / .629, 4.5 .614 / .606. The gains came after the fragment weight had decayed (×.08 by 1.5
  passes). Item 4 (NP weight) is not run: ext NP and reframe kept rising past pass 1.0 (ext NP .569 → .620).
  Cooldowns from `step-129290` (0.5, 1.0) and `step-147760` (0.5), decoder frozen.
- **05:00: today's GLACIER is `glacier-fold0-clean-fragsched` (2.5b″).** Pick `step-147760 + 0.5-pass cooldown`:
  `ood/glacier_score` .638, strict .628 (gate PASSED against roles .621 and v14 .595), reframe .673, ext NP .596, e180
  .632. Other cooldowns: 3.5+0.5 .623, 3.5+1.0 .615. Best of today: A .633, stationary .629, B .626, 2.5b″ constant
  3.5 .634.
  - Caveat: bench-ead (MultiMS2 ZenoTOF EAD, not CID) falls to .445 (strict .378) against A .480 and roles .494, mostly in
    `[M+H]+` (.474 against .514) and other positive adducts (.362 against .557). It was read as confirmation, not a
    gate; 2.5c's ranker gate includes EAD W1.
  - `glacier-fold0-winner.json` now names it (2.5b's file kept as `glacier-fold0-winner-2.5b.json`); 2.5c relaunched
    05:00 (store `stores/glacier-fold0-clean-fragsched`, about 2 h with the shards in series).

- **07:00: 2.5c hold-out store done** (9,464,579 pairs, shard 1 stopped by the 8 GB watchdog and rerun after shard 0);
  e180 and bench stores, list reads, then the three rankers follow.
- **07:19: 2.5c list reads** (`read_glacier_lists --world 1`, hold-out `clean-e2e`, RR): on molecules outside
  MassSpecGym the pick beats released (COCONUT novel .424 vs .363, other novel .613 vs .437, timsTOF .508 vs .470);
  with MassSpecGym molecules included released leads on novel (.534 vs .519, .579 vs .548), its memorization of its
  training set. Ranker `w24-gclean-maskseen` started 07:19.
- **07:30–07:59: D1-2 submissions (user order, 07:30: "send first ranker and unmasked for submission as soon as
  they're in").** Uploaded `casmi-glacier-fold0-clean-fragsched`, `casmi-bank-extra-v2-clean-e2e`,
  `casmi-joint-clean-fold0-e2e`; CPU smoke of the e2e `joint_novo.py --samples 8` on 4 test molecules passed.
  Kernels `casmi-inference-ranker-gclean-maskseen` and `-unmasked` (`ranker-roles/d12/build.py`, `stage.sh`: D1-1's
  kernel with the unified e2e joint, e2e bank, the new GLACIER and the matched ranker) handed to the Submission session.
- **07:59: 2.5c OOD scores (last.ckpt, pack `clean-e2e` / `-deriv`).** maskseen 3P_ME +1.181 / +1.219, 4P_ME +.746 /
  +.674, EXT P2 −.379 / −.284, EAD 3P −.943 / −.096; unmasked 3P_ME +.827 / +1.021, 4P_ME +.319 / +.377, EXT P2 +.011 /
  +.104, EAD 3P +.639 / +.062; D1-1 (R1) +.945 / +1.052, +.934 / +.913, −.100 / −.016, −.141 / −.224. Both fail the
  reframe Hit@100 guardrail (.949 < .965, a property of the e2e lists) and P1 ≤ .045; maskseen also fails rfW0 (.961).
  The user's order sends both anyway; the board decides. Control `w24-clean-e2e-r1` started 07:59.
- **08:13: 2.5c chain done** (`one-model-ranker/logs/w25c-report.log`). Control `w24-clean-e2e-r1` (glacier-roles
  peaks, 3 epochs, mask-seen) on the same e2e lists: 3P_ME +1.177 / +1.344, 4P_ME +1.029 / +1.044, rfW0 .950, EXT P2
  −.359 / −.220, EAD 3P −1.235 / −.355. Stage B favours maskseen and W0 favours unmasked, so the `--mask-seen-share
  0.5` arm `w24-gclean-share05` (`logs/w25c-share05.sh`, 4 epochs) started 08:16.
- **08:30: Wave 3.1 blocked, Wave 3.2 queued.** The MIST formula judge checkpoint
  (`mist-formula-judge/run/checkpoints/final.ckpt`) was removed in the 2026-11-20 cleanup (`deletion-candidates.md`),
  and it was trained on the pre-role-table split, so the zero-retrain test cannot run; a fold-0-clean judge rebuild
  waits behind Wave 3.2. Wave 3.2 (`logs/w32-analogue.sh`) uses `--analogue-match` (the cross-mass 0.05–200 Da
  stage that `predict_ranker.py` serves; arm D's `--analogues` is not servable): analogue-match caches on the
  benches (profiled first), e180 and hold-out with `bank-peaks-v3` (same 2,490,309 bank spectra as the e2e export),
  then `w32-gclean-anamatch` on the 2.5c recipe chosen from the board (`logs/w32-recipe`).
- **08:32: `w24-gclean-share05` scored** (last, `clean-e2e` / `-deriv`): 3P_ME +1.049 / +.864, 4P_ME +.433 / +.209,
  rfW0 .976, EXT P2 −.057 / +.071, EAD 3P −.901 / −.431. It sits between the two arms on W0 and below both on `-deriv`
  3P_ME and 4P_ME, so it does not replace either; not submitted. Wave 3.2 analogue-match caches started 08:32.

- **08:40: Sub 75 (D1-2 gclean-maskseen) public .397** (−.046 vs 70, −.058 vs 69; visible .860). Sub 76 (unmasked)
  scores ~09:05. D1-2 changed the joint (e2e for de novo and retrieval), GLACIER and the ranker at once. Staged the
  one-change diagnostic `casmi-inference-ranker-gclean-control` (same e2e kernel, `casmi-glacier-roles` peaks, 2.5c
  control ranker `w24-clean-e2e-r1`, sha `ab4729b9…`): against 75 only GLACIER and its matched ranker change. Commit
  run only; submitting it needs the user's approval.
- **09:05: Sub 76 (gclean-unmasked) public .393** (−.004 vs 75, −.050 vs 70). Masking is not the cause: both D1-2
  rankers lose about .05 to D1-1, so the loss sits in what they share (the e2e joint for de novo and retrieval, or
  `glacier-fold0-clean-fragsched` with its store). The held control kernel (`gclean-control`, commit run complete
  09:02, 400 rows) splits the two on the board once approved. Wave 3.2's ranker takes the maskseen recipe (75 > 76).
- **09:45: Wave 3.2 `w32-gclean-anamatch` (maskseen + `--analogue-match`) fails the strict gate on one condition.**
  `-deriv` 3P_ME +1.686 (maskseen +1.219), 4P_ME +1.222 (+.674), EXT P2 −.328, EAD 3P +.584 (−.096); reframe W0 .950
  against .961 (−.011, allowed .003). No D1-3. These are the same local columns that ranked sub 75 above D1-1, so they
  are not board evidence.
- **10:00: local checks on the D1-2 loss (no slot).** GLACIER export serves as trained: re-predicting 256 stored bench
  pairs with the kernel code and `glacier.pt` gives spectral cosine .996–.999 mean to the store, the same as the
  training checkpoint through the store's own loader (run-to-run bf16/batch noise; glacier code identical). The de novo
  blend matches the pack (both read `blend.json`, w .55). Visible MRR@25 (`visible-test-corrected`): 70 .878, 75 .860,
  76 .872, control .847; rank-1 changes control vs 70: 65, vs 75: 68. Fold 1 waits for the control's board split
  (the e2e joint or the new GLACIER); Wave 4.0 runs meanwhile.

- **11:00: control approved (user: "Ok go")** and handed to the Submission session: `gclean-control` (e2e joint +
  glacier-roles + `w24-clean-e2e-r1`). Near .40 puts the D1-2 loss on the e2e joint, near .44 on the new GLACIER.
- **11:11: old joint + new GLACIER arm (user-approved "Ok"), `logs/w26-cleanret-gclean.sh`.** Completes the 2×2 with
  sub 77: `fold0-clean-ret` hold-out and e180 roles peaks moved to `predicted-roles`, `predicted-gclean` built from
  `stores/glacier-fold0-clean-fragsched` (2.8M missing hold-out pairs), bench `predicted-gclean` rebuilt with the
  `clean-platt-w55` packs added; ranker `w26-cleanret-gclean-r1` on D1-1's R1 recipe; scores; all `predicted` links
  restored to `predicted-roles` at the end. Kernel: D1-1's with the GLACIER swapped, submit held.

- **~14:00: upstream rebuild plan (user-agreed).** GLACIER: fold-compatible v14 with fragment fine-tuning
  (`finetune_glacier.py`: fold-0 hold-out the only exclusion, missing-energy rows kept for intensity, isomer-free
  Multiplex rows, fragment modules in their own LR group with ms-pred decay on LR and loss, strict score decides,
  reads on the `roles` pack; MAGMa cache `forward-models/magma-cache-all`, rule 2, unfiltered). Reference reads on
  `roles` (score / strict): released .494 / .484, glacier-roles .572 / .562, v14 .581 / .553. Smoke: hold-out
  overlap 0, 45,285 Multiplex rows, 9.5 it/s. Arms `glacier-fold0-all-frag{1e-4,3e-4}` (1 pass each) started
  13:51 (`logs/glacier-all-arms.sh`). MIST/joint chain after the batch-1 fixes merge: MIST on rule-2 annotations
  (roles-v2 + multiplex-v2), Platt blend fitted pre-joint and fixed for training and serving, joint annotations
  rebuilt, joint e2e on the `joint-novo-roles` recipe with encoder input augmentation (MIST's jitter and peak drop
  applied to the encoder's spectra; user: in the rebuild itself).

