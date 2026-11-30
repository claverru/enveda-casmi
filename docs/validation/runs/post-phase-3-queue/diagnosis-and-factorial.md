# Diagnosis, the s65-s73 factorial and the direction change

Status (2026-11-30): history of the post-Phase-3 48-hour queue of 2026-11-28/29. The plan was superseded on 2026-11-29 by the [fold-0 upstream rebuild](../../../ongoing/upstream-rebuild.md); the notes below keep what was measured and decided. Times are CET on the dates given in [the folder index](INDEX.md). Execution rules of the queue: hand a submission that clears its local gates to the Submission session; profile and speed up every long job before launching it (user, 2026-11-28); package joint exports only with `export_joint.py`; update the data registry and run `just data-check`. `--blend`, `--mist-weight`, `blend.json` and the `fit_mist_calibration.py` step were removed on 2026-11-29, so every Platt fit and `blend-fold1.json` command below is historical (the blend is a fixed 0.5/0.5).

## 1. Verified diagnosis from Phases 1–3 (why the plan pivots here)

### 1.1 Phase 1 (`track-a-roles-oof64k-e4`) — Downstream `glacier-roles` Stage B failure
- **Measured facts** (`score_ood_benchmarks.py`, `--predicted-dir predicted-roles`):
  - Rescoring `s53` (`fold0-priors-e4`, `.449` LB) on leak-free `predicted-roles` instead of `predicted-v14` drops `3P_ME` from `+.516` to **`+.235`** (`4P_ME: +.519 → +.305`, `MM2 P3: +.020 → +.009`, `EXT P2: +.045 → +.062`) because pre-split `glacier-v14` saw ~73–80% of `MM2` `raw_train` structures ([ood-validation.md](../../../research/evaluation/ranker-board-calibration/ood-validation.md)). Any `glacier-roles` ranker must be gated against `s53` on the **same** `predicted-roles` peak store (`+.235` / `+.305`).
  - Even on `predicted-roles`, `track-a-roles-oof64k-e4` (`last.ckpt`) regressed across all four Stage B pillars (`3P_ME = −.704`, `4P_ME = −.833`, `EAD 3P = −1.151`: `MM2/EXT P1_tr` rose `.040/.043 → .061/.055`, `EXT P2` rose `+.062 → +.250`, `MM2/EXT P3` fell `+.009/+.081 → +.006/+.067`, `MM2 P4` fell `+.340 → +.020`), matching `s58` (`.421` LB) and `v3ctrl` (`−.339` `3P_ME`).
- **Root causes to resolve in Wave 1 before training any downstream Track B ranker:**
  1. **Unmasked `glacier-roles` world asymmetry (`mask_seen_forward = False`):** `World 1` (`Class 2`) is 100% OOF under `glacier-roles`, whereas `World 0` (`Class 1`) retains `11,078` `massspecgym_train` truths memorized by `glacier-msg/best.ckpt`, teaching the ranker to downweight GLACIER peaks in `World 1` (`P3` ↓), lean harder on priors (`P1_tr` ↑), and inflate `World 0 − World 1` top-two margins (`EXT P2` ↑).
  2. **Step-count overshoot (`5,147` vs `4,119` steps at `lr = 3e-4`):** Training 4 epochs across all 5 inner folds (`--read-fold -1`) + `e180-replay` ran `1.25×` `s53`'s optimizer steps; `epoch-2.ckpt` (`2,572`) and `epoch-3.ckpt` (`3,858` ≈ `s53`) are saved on disk and unread.
  3. **Class-3 `fingerprint_rank = 0` shift:** Promoting a wrong pool isomer to `fingerprint_rank = 0` when stripping `truth` in `Class 3` (`38%` of batches) depressed `MM2 P4` across `s60` (`+.017`), `s67` (`+.062`), and `track-a` (`+.020`) vs `s53/s41/s42` (`+.34–.36`).

### 1.2 Phase 2 (`clean-encoder-fold0-base`) — Upstream OOD gate passed
- Pick `outputs/training/clean-encoder-fold0-base/cooldown/epoch-epoch=6/final.ckpt` (`CONTEXT_SCALARS = 2`, 8-step `listfree` `FormulaChain`, `roles-v2` + `multiplex-v2`, `np_weight = 1.0`) beat `clean-encoder-fold0-np15` ep9 cooldown on [`encoder_ood.py`](../../../../src/enveda_casmi/evaluation/encoder_ood.py): formula top-1 **`.883`** vs `.872`, bit recall **`.657`** vs `.653`, rare recall **`.476`** vs `.475`, cross-instrument `reframe W0` **`.965`** vs `.958`, score **`.770`** vs `.762`.

### 1.3 Phase 3 (`decoder-clean-fold0` & `2×2` cross-reads) — Why static cached Decoder finetuning failed
- **Measured `2×2` OOD matrix** (`587` clean OOD molecules, 64 samples, true formulas):
  - `joint-novo-roles` decoder + `roles` bench bits (`w = .50` raw, full `273.6k` bank): **`p̂ = .0472`, `found = .1687`, `MRR@25 = .1169`** (`Top64_Rec = .5990`).
  - `joint-novo-roles` decoder + `cache` bits (`w = .85` Platt, `219.0k` train-only bank): **`p̂ = .0434`, `found = .1482`, `MRR@25 = .0991`** (`Top64_Rec = .5952`).
  - `decoder-clean-fold0` (ep2 cooldown) + `roles` bench bits: **`p̂ = .0391`, `found = .1465`, `MRR@25 = .1010`**.
  - `decoder-clean-fold0` (ep2 cooldown) + `cache` bits: **`p̂ = .0385`, `found = .1567`, `MRR@25 = .0939`** (`--bit-noise 1.0` trailed at `.026–.034`).
- **Two verified causes:**
  1. **Bit-cache handicaps (`−.0038` `p̂`, `−2.05 pp` `found`):** `CachePredictions` built `ood_probs.npy` against only the `218,969` `folds 1–4` structures (missing `54,646` `fold 0` reference rows present in exported `273,615`-structure banks), and `fit_mist_calibration.py` picked `mist_weight = 0.85` on isomer RR alone (leaving only `15%` Clean Encoder weight; calibration BCE peaked at `w = 0.70`, and `v3` at `w = 0.65` hit `Top64_Rec = .6036`).
  2. **Static in-sample Decoder training (`−.0049` to `−.0081` `p̂`):** `train_probs.npy` has in-sample `BCE = .0157`, `Top64_Rec = 85.5%`, and `false_mass@64 = 3.93` vs OOD `.0361 / 59.5% / 9.29`, with uniform `1.0` structure weights (~70% `enveda-180` + `Multiplex` synthetics). By contrast, [`train_joint_pipeline.py`](../../../../scripts/adhoc/train_joint_pipeline.py) (`joint-novo-roles`, [role-table-length-runs.md](../../../validation/runs/role-table-length-runs.md)) ran live MIST dropout (`augmented`), no-vote formula mixtures, `3.0×` NP `library_weights`, and end-to-end decoder gradients into MIST + Encoder.

---

## 2. Resolved 2x2 factorial (`Submissions 65, 68-73`) — why `glacier-roles` lost & why we fix GLACIER cleanly instead of reverting to `v14`

`Submissions 68–73` ([submissions.yaml](../../../validation/submissions.yaml); 4 of 5 UTC slots used today, **1 slot left before `01:00 CET`**) completed the full factorial across Retrieval Joint, Ranker, and GLACIER:

| Sub | Retrieval (`predict_ranker --joint`) | Ranker + Forward Peaks | Visible MRR | Public LB | Controlled Delta |
|---|---|---|---:|---:|---|
| **65** | `joint-novo-roles` + `bank-extra-v1` | `s53` (`fold0-priors-e4`) + `glacier-v14` *(leaky)* | `.827` | **`.455`** | Pre-roles baseline |
| **69** | `joint-novo-roles` + `bank-extra-v2-roles` | `s53` (`fold0-priors-e4`) + `glacier-v14` *(leaky)* | `.825` | **`.455`** | **`s69 − s65 = .000`** (aux v2 + `--network` neutral) |
| **73** | **`joint-clean-fold0`** + **`bank-extra-v2-clean`** | `s53` (`fold0-priors-e4`) + `glacier-v14` *(leaky)* | `.868` | **`.447`** | **`s73 − s69 = −.008`** (list swap under un-retrained `s53`) |
| **72** | `joint-novo-roles` + `bank-extra-v2-roles` | `s53` (`fold0-priors-e4`) + **`glacier-roles`** | `.822` | **`.414`** | **`s72 − s69 = −.041`** (GLACIER swap under un-retrained `s53`) |
| **68** | `joint-novo-roles` + `bank-extra-v2-roles` | `track-a` (`4ep` unmasked) + `glacier-roles` | `.876` | **`.432`** | **`s68 − s69 = −.023`** (`3P_ME = −.538`) |
| **71** | `joint-novo-roles` + `bank-extra-v2-roles` | `R1` (`3ep --mask-seen-forward`) + `glacier-roles` | `.870` | **`.440`** | **`s71 − s68 = +.008`**, **`s71 − s69 = −.015`** |
| **70** | **`joint-clean-fold0`** + **`bank-extra-v2-clean`** | `R1` (`3ep --mask-seen-forward`) + `glacier-roles` | `.878` | **`.443`** | **`s70 − s71 = +.003`** (Clean Joint helps matched Ranker!) |

- **Two structural lessons from the completed `2×2` (`s69 .455`, `s73 .447`, `s71 .440`, `s70 .443`, `s72 .414`):**
  1. **Never swap retrieval lists or GLACIER peaks under an existing Ranker without retraining:** swapping lists under `s53` cost `−.008` (`s73` vs `s69`), and swapping GLACIER peaks under `s53` cost `−.041` (`s72` vs `s69`), whereas on its own matched lists Clean Joint gained `+.003` (`s70` vs `s71`). Every new GLACIER must be judged through a Ranker trained on its own peaks and `clean-e2e` lists.
  2. **Matched (`s69 .455` vs `s70 .443`), `{s53 + glacier-v14}` beats `{R1 + glacier-roles}` by `+.012` LB (`+.015` on identical lists, `s69` vs `s71`).**
- **Why reverting to `glacier-v14` is REJECTED (user decision, 12:40):**
  - `glacier-v14` (`glacier-finetune-all-adducts-tail`, built `2026-11-14` pre-roles) **violates the 5-fold split**: it trained on **73.4% of Fold 0** and ~91% of Folds 1–4 (excluding only `21,377` pre-roles molecules). Relying on `v14` creates a permanent Ranker train/test mismatch (73–91% memorized training truths vs 0% seen hidden test `Class 2/3`), contaminates `905 / 1,499` external benchmark keys in `bench-{multims2,ext,ead}`, wastes `21.4k` structures, and provides zero per-fold forward diversity.
- **What actually broke `glacier-roles` — synthesized from every GLACIER run on record ([glacier-finetune.md](../../../validation/runs/glacier-finetune.md), [forward-model-bets.md](../../../research/encoder/forward-model-bets.md#bet-1-readouts), `glacier-np-fold0`):**
  1. **Wrong validation decider (`list_read.py` `coconut novel`) stopped `constant + cooldown` prematurely:**
     - `constant + cooldown` ([length-recipe.md](../../../validation/length-recipe.md)) was **not** the flaw — direct cosine decay guesses a fixed horizon blindly, whereas `constant + smart early stopping + cooldown` adapts automatically *when the decider matches the test task*.
     - In [`glacier/list_read.py`](../../../../src/enveda_casmi/glacier/list_read.py), `DECIDING = "coconut novel"` (`1,688` Fold-0 molecules) was **~97% GNPS/MoNA/RIKEN Orbitrap & Waters QTOF `[M+H]+`** (`coconut timsTOF` was only `134 / 4,292 = 3.1%`, and `[M-H]-` wasn't tracked separately). That Orbitrap `[M+H]+` slice plateaued at `0.5–1.0` pass and triggered early stop at pass `2.0`, while `coconut timsTOF` jumped `.618 → .644` at pass `2.0`, `other novel` rose `.554 → .599`, and in `v14`'s `72k`-step `batch-32` run `[M-H]-` isomer RR jumped `.491 → .572` (`+8.1 pp`) in the final `17,895`-step decay tail!
  2. **`4×` training-batch jump (`32 → 128`) without LR scaling (`4.6×` fewer steps) & non-fused AdamW:**
     - `glacier-v14` fine-tuned straight from `glacier-msg/best.ckpt` at **`batch_size = 32, lr = 1e-4` (`45,093` steps/pass → `72,000` steps)**. `glacier-roles` jumped to `batch_size = 128` at unscaled `lr = 1e-4` (`10,358` steps/pass → `15,537` steps; `lr = 2e-4` at `batch 128` did not recover NP RR in [glacier-finetune.md](../../../validation/runs/glacier-finetune.md#iteration-arms)). With the `2026-11-23` `F.embedding` + sync-free `cosine_loss` speed-ups already in `src/enveda_casmi/glacier/` (+ `fused=True` AdamW), **`batch_size = 32, lr = 1e-4` runs at `≥ 670 spectra/s` = only `~30–33 min/pass`** (`2.95×` faster than on `2026-11-14`), so we keep `batch_size = 32` directly!
  3. **What is already settled by negative experiments (do NOT re-tune):**
     - Warm-starting straight from `glacier-msg/best.ckpt` is clean and **5-fold compatible** (`massspecgym_train` has **0% overlap** with GLACIER validation, Ranker validation, and Ranker `Class 2/3` training; freezing `root_module` lost `−5.1 pp`; `WiSE-FT` and checkpoint averaging lost; `--per-structure 9`, uncapped `--per-group`, `--np-weight 2.0`, and isomer-contrastive loss all lost; **`0.5`-pass cooldown** beat `0.1` and `0.25` cooldowns by `+.013–.027`). *(Unfreezing `fragment_decoder` on `claverru/casmi-magma-labels` is recorded in [untried-ideas.md](../../../backlog/untried-ideas.md) as a follow-up only if negative/minor adducts leave headroom.)*

---

Standing reminders:
- Pass `--predicted-dir` to `score_ood_benchmarks.py` explicitly: the benches' `predicted` links point at `predicted-roles-s61`.
- The Submission session was unreachable on 2026-11-27, so hand submissions to a subagent, which reuses `outputs/kaggle/ranker-roles/push.sh`.
- code review (effort high) before running any big implementation.
- Another session may edit this plan (user, 2026-11-28 01:15). Re-read it whenever it changes and follow the newest version; my own notes go only in this log.
- Profile before every multi-hour job.


- **Factorial complete (subs 72, 73; four of five slots used today, one left):**

  | Lists | s53 + GLACIER-v14 | R1 + GLACIER-roles |
  |---|---|---|
  | `joint-novo-roles` | **.455** (69) | .440 (71) |
  | clean joint | .447 (73) | .443 (70) |

  - Sub 72 (s53 checkpoint on `casmi-glacier-roles`) scored **.414**, −.041 against 69.
  - Every ranker scores best on the lists and peak store it trained on. A GLACIER swap without retraining costs .041;
    a joint swap costs .003–.008.
  - Matched, s53 beats R1 by .012.
  - For Step 2.5: a new GLACIER is worth it only with a ranker retrained on its own peaks, and must be judged that
    way, never swapped under an existing ranker.

- **12:46: subs 72 and 73 submitted** (Submission numbered them by submit order, so the plan's labels are swapped).
  - Sub 72 = the GLACIER split, s69 on `casmi-glacier-roles` b128 (kernel
    `claverru/casmi-inference-ranker-s69-glacier-roles`, visible .822).
  - Sub 73 = the fourth corner, D1-1's clean kernel + s53 + `casmi-glacier-v14` b64 (kernel
    `claverru/casmi-inference-ranker-clean-ret-s53`, visible .868).
  - Scores due about 13:25. Four of five slots used today.

- **12:15: direction change (user).** Filtering training data has lost on the board every time; GLACIER v14 must be
  reproduced fold-compatibly (fold-0 hold-out the only exclusion; schedule not considered the cause) and the joint
  fixed the same way, both only after the audit bug fixes land. `w26` stopped during the bench stores (hold-out and
  e180 `predicted-gclean` complete; links restored to `predicted-roles`). Fix loop in `../enveda-CASMI-fixes`
  (Sonnet fix → code review, `.review/`): pass 1 fixed 43/45, review 1 found 9 defects, pass 2 running.
- **13:05: audit fix batch merged into the live tree** (57 files, `enveda-CASMI-fixes` commits 49a9ede..a91c3b9, four
  Sonnet fix passes and four code reviews; record in [code audits](../../../research/review/2026-11-29-code-audit/INDEX.md)). The Triton
  int64 change compiles and matches the old kernel exactly. Condition: today's MIST and joint weights must not be
  served or read from the merged tree until both are retrained (water-loss annotation change); every MIST and joint
  annotation cache on disk is now refused (`rule_version` 2). Forced rebuild order: MIST annotations → MIST → joint
  annotations → joint → bundle, decoder prediction cache and ranker de novo packs. SAFE deletions done (155 GiB,
  `docs/data/deletion-audit-2026-11-29.md`).

- **Standing rule (user, 14:35): fold 0 first, without rush.** The queue's aim is to improve the pieces we have.
  - If GLACIER or any other upstream piece needs more iterations on fold 0, iterate. Don't move on to the next fold.
  - Folds 1+ (Wave 4.1–4.2) start only once the final fold-0 recipe of every upstream model is settled and locked:
    GLACIER, MIST, encoder and joint.
  - The ranker is not locked: its recipe may change once more OOF data arrives from the later folds.
  - The hour windows in the tables are estimates, not deadlines. This overrides Step 3.2's "skip `--analogues` if < 20 h
    remain for Fold 1".

