# Clean fold-0 pipeline phases (2026-11-27)

**Status (2026-11-30): plan superseded, results kept.** The 2026-11-27 plan below was executed through Phase 3 only: Track A failed Stage B (submission 68, public .432), the clean encoder was picked, and the standalone decoder failed its gate. The follow-up was the [48-hour queue](post-phase-3-queue/INDEX.md) and then the [upstream rebuild](../../ongoing/upstream-rebuild.md), which replaced the Platt blend with a fixed 0.5/0.5 blend. The zero-waste data allocation is in [data splits](../../data/data-splits.md#fold-0-zero-waste-allocation-plan-2026-11-27) and the provenance of released and stage-1 weights in [weight provenance](../../data/weight-provenance.md).

> [!WARNING]
> **Platt path removed on 2026-11-29.** `--blend`, `blend.json` and [`fit_mist_calibration.py`](../../../scripts/adhoc/fit_mist_calibration.py) no longer exist in the live code (the script is kept as a frozen record and does not run against it). Encode and retrieval use a fixed 0.5/0.5 blend of encoder bits and MIST (encoder only for molecules without MIST); `export_joint.py` has no `--blend`. Platt references below are historical.

## Settled summary (2026-11-27)

2. **Reuse 4 of 6 heavy upstream trainings (0 GPU hours):** Keep split-blind Stage-1 `outputs/training/pre-512-gems-3p-cool/encoder.pt`, split-blind Stage-1 `outputs/training/pretrain-full-t512-cool2-s1500000/decoder.pt`, Fold-0 GLACIER `outputs/experiments/forward-models/glacier-roles/cooldown/step-10358-0.5`, and Fold-0 MIST `outputs/experiments/mist/finetune-merged-64-roles/cooldown/step-15792`.
3. **Mandatory MIST Platt scaling + profiled Standalone Decoder finetuning:**
   - Fit 2-parameter **Platt scaling** `p_mist_cal = σ(a · logit(p_mist) + b)` on OOF MIST probabilities (`calibrated = True` enforced in [`fit_mist_calibration.py`](../../../scripts/adhoc/fit_mist_calibration.py); previously `a ≈ 0.552, b ≈ −0.574` cut MIST BCE `0.0337` → `0.0268`, but `fit_mist_calibration.py` let `calibrated = False` overwrite `blend.json`) and save `blend.json` into [`export_joint.py`](../../../scripts/pipeline/export_joint.py) so Decoder training, `joint_novo`, `Encode`, and `predict_ranker` all share identical Platt-scaled blends.
   - Precompute 1 pass of `Clean Encoder + Platt-scaled MIST` bit predictions across all `~229.5k` training graphs (~15 min GPU) rather than running frozen upstream weights every epoch; **profile and accelerate** the standalone Decoder trainer first (~20 min); then finetune only `GraphDenoiser` + `predictor.embedding`/`strength` (~30 min GPU).
4. **Single ranker now; 5-ranker ensemble parked:** Train **one** 4-epoch cosine ranker per upstream pack across all `64,338` OOF molecules (`limit_val_batches = 0`, validated post-epoch on `bench-multims2` + `bench-ext`). Training 5 rankers is parked until 5 folds are trained upstream (`folds 0..4`).
5. **Asynchronous submission delegation:** Immediately hand each prepared submission to the **Submission session** (user, 2026-11-27) and continue working on the rest of the plan without waiting on Kaggle.

The zero-waste data allocation (item 1 of the original summary) moved to [data splits](../../data/data-splits.md#fold-0-zero-waste-allocation-plan-2026-11-27).


## 3. Root-cause diagnosis (`s53` → `s67`), architectures & external OOD deciders

1. **Why `s61` (`joint-roles-electra-e2e-dca`, `.406` LB) failed Stage A:** `encoder-screen-roles-electra-e2e-diag` kept `LEGACY_CONTEXT_SCALARS = 4` (`signal_levels` + `timstof` in [`SpectrumBackbone`](../../../src/enveda_casmi/modeling/encoder.py)) while [`queries.py`](../../../src/enveda_casmi/crossencoder/queries.py) dropped `s53`'s `timstof = 0` search override, isolating timsTOF queries from Orbitrap/QTOF bank references (`reframe-timstof` W1-eligible `Hit@100`: `96.29%` → `67.71%`). Validating Encoder directly on external OOD (`bench-multims2` + `reframe-timstof` + `massbank-2026-np`) catches this immediately in epoch 1.
2. **Why `v3` (`s66` `.405`, `s67` `.416`, `v3ctrl` Ridge OOS `.429`) passed Stage A yet failed Stage B:**
   - `CONTEXT_SCALARS = 2` (`energies, energy_spans` only) fixed cross-instrument recall (`reframe-timstof` `Hit@100 = 96.57%`, `W0_MRR = 0.9748`).
   - However: (a) `np_weight > 1` + `pluskal_ms2: 2.0` degraded every upstream model; (b) `fit_mist_calibration.py` discarded Platt scaling (`mist_a = 1.0, mist_b = 0.0` in `blend.json`) and `export_retrieval.py` skipped Decoder finetuning, mismatching bit probabilities against `joint-novo-roles`'s old Nov 22 de novo draws and bit embeddings (`v3ctrl` `3P_ME(13) = −0.3394` vs `s53` `+0.5155`); and (c) in-model `--library-match` + `priors-v3` (18 cols) + `np_weight = 1.5` blew up `EXT P2_zm12` to `+0.7838`.

```mermaid
flowchart TD
    GEMS["GeMS-A (41.9M unlabelled MS2) pre-512-gems-3p-cool (KEEP)"] --> ENC["Clean Fold-0 Encoder (TRAIN ~45m) CONTEXT_SCALARS=2, 8-step listfree FormulaChain + full Multiplex"]
    MSG_M["MassSpecGym + 78M sim mist_msg_aug.ckpt"] --> MIST["Fold-0 MIST (KEEP) finetune-merged-64-roles step-15792"]
    ENC --> PLATT["Platt-Scaled MIST + Encoder Blend (fit_mist_calibration.py, calibrated=True) σ(a·logit(p_mist)+b) blended with Encoder"]
    MIST --> PLATT
    PLATT --> PRED["Precompute 1x Cached Bit Predictions (~15m) ~229.5k Fold-0 training graphs + OOD val"]
    PUB["PubChem + COCONUT (85.8M graphs) pretrain-full-t512-cool2-s1500000 (KEEP)"] --> DEC["Standalone Decoder Finetune (PROFILE + TRAIN ~30m) GraphDenoiser + bit tokens on cached predictions"]
    PRED --> DEC
    PLATT --> EXP["Assembled Joint Export (export_joint.py --blend) Zero upstream drift + blend.json + matched bit tokens"]
    DEC --> EXP
    MSG_G["MassSpecGym sim glacier-msg/best.ckpt"] --> GLAC["Fold-0 GLACIER (KEEP) glacier-roles step-10358-0.5"]
    EXP --> PACK["Fold-0 Clean OOF Pack + e180-replay + zderiv (64,338 OOF mols: 62,384 holdout + 1,954 e180)"]
    GLAC --> PACK
    PACK --> RANK["One-Model Ranker (TRAIN ~23m) s53 arch, 4e cosine, 64,338 OOF mols + bank-extra-v2 + zderiv + network"]
```

| Model & Stage | Selected Architecture & Action | Exact Training Data (`fold = 0` held out) | Unified External OOD Decider Validation (`in_roles_train = 0`) |
|---|---|---|---|
| **1. GLACIER** *(1-fold finetune)* | **KEEP `glacier-roles` `step-10358-0.5`** (0 h; [GLACIER fine-tune](glacier-finetune.md)). 10 test adducts, `np_weight = 1.0`. | Labelled `training` (`1.33M` spectra, `212,884` structures, 10 test adducts, `≤20 ppm`, `≥5` peaks, cap `4` / band). | *(Future 5-fold runs)* **`bench-multims2` (`358` `~msg_train` multi-energy COCONUT lists) + `massbank-2026-np` (`131` unseen COCONUT lists)** (`489` lists). |
| **2. MIST** *(1-fold finetune)* | **KEEP `finetune-merged-64-roles` `step-15792`** (0 h; [role-table runs](role-table-length-runs.md)). `ScaledMIST` (`72.3M`), `merged = 16`, `64` subformulas, `np_weight = 1.0` **+ mandatory 2-param Platt scaling `(a, b)`**. | Labelled `training` (10 test adducts, `≤20 ppm`, `per_group = 4`) + `multiplex-v1` `isomer_free` training rows; Platt `(a, b)` fitted on OOF non-`msg_train` `fold0/holdout`. | *(Future 5-fold runs & blend check)* **`bench-multims2` (`358` `~msg_train`) + `massbank-2026-np` (`131` unseen NPs) + `reframe-timstof` (`350` `~msg_train`)** (`839` OOD isomer lists). |
| **3a. Encoder Pretrain** *(ELECTRA Stage 1)* | **KEEP `pre-512-gems-3p-cool/encoder.pt`** (0 h; adapted via `adapt_pretrained_context`). Restore donor-peak ELECTRA in [`encoder_pretraining.py`](../../../src/enveda_casmi/training/encoder_pretraining.py). | `GeMS-A` (`41.94M` unlabelled positive MS2 spectra). | Measured downstream through Stage 2 external OOD. |
| **3b. Encoder Finetune** *(1-fold Stage 2)* | **TRAIN `clean-encoder-fold0-base` (~45 min GPU):** `LightPeakEncoder` (`d = 512, L = 3, H = 8`, QK-norm, **`CONTEXT_SCALARS = 2`**, `cross_residuals = False`) + 8-step `listfree` `FormulaChain` + `OwnBitHead` + `BitFusion` + live `EmbeddingMemory`. Constant `2e-4` + `0.5`-ep cooldown. | Labelled `training` (`218,969` structures, all libraries & dimers, `baseline.yaml` `3.0×` NP libs, `np_weight = 1.0`) **+ reclaimed `multiplex-v2` `training` (`~80.3k` structures / `~255k` spectra; formula on all, bits/retrieval on `~14.1k` `isomer_free`)**. | **`bench-multims2` (`741`) + `reframe-timstof` (`503`) + `massbank-2026-np` (`131`)** (`1,375` pure OOD molecules, ~10 s/epoch after bank refresh): formula top-1, bit recall, and live `reframe-timstof` `W0_MRR` / `W1_Hit@100`. |
| **4a. Decoder Pretrain** *(Stage 1)* | **KEEP `pretrain-full-t512-cool2-s1500000/decoder.pt`** (0 h). `GraphDenoiser` (`d = 512, edge = 64, L = 5, H = 8`, `44.8M`), 50-step `BondDiffusion`. | `pretraining-v1.1` (`85.76M` PubChem + COCONUT neutral graphs `≤80` atoms, `0%` overlap with `train.parquet`). | Graph-valid `~msg_train` OOD graphs (`bench-multims2` + `reframe-timstof` + `massbank-2026-np`). |
| **4b. Standalone Decoder Finetune** *(on cached `Encoder + Platt-scaled MIST`)* | **PROFILE + ACCELERATE first (~20 min), then TRAIN `decoder-clean-fold0` (~30 min GPU):** Precompute 1 pass of `blend_calibrated(Encoder, Platt(MIST))` `4,096`-bit predictions (~15 min GPU) rather than running frozen upstream weights in the loop; finetune **only** `GraphDenoiser` + `predictor.embedding`/`strength`, then package `{Clean Encoder + MIST + blend.json + Finetuned Decoder}` via [`export_joint.py`](../../../scripts/pipeline/export_joint.py). | **All `~229.5k` graph-valid Fold-0 training structures:** `215,744` labelled (`Platt-calibrated blend`, or `1.0 * Encoder` on dimer-only structures) **+ `~13,800` reclaimed `multiplex-v2` `isomer_free` graphs**. | **`~839` `~msg_train` graph-valid OOD molecules** (`bench-multims2` `358` + `reframe-timstof` `350` + `massbank-2026-np` `131`; 16 samples/epoch ~25 s, 64 samples on top-2 cooldowns). |
| **5. One-Model Ranker** *(OOF downstream)* | **TRAIN 1 ranker (~23 min GPU):** `s53` arch (`Width = 256, H = 4, L = 4` + `2` Reader blocks + `0.05 * Bernoulli`), 4-epoch cosine, `lr = 3e-4`, coupled **`prior_width = 16`** (`priors-v2`), `prior_drop = 0.3`, `matched_share = 0.3`, `peak_drop = 0.3`, `family_drop = 0.1`, GLACIER peaks only, depth 100 (`limit_val_batches = 0`). | **`64,338` OOF molecules (`+27.1%` over `s53`):** all `62,384` non-OOD-overlapping `fold0/holdout` mols across `inner_fold 0..4` **+ `1,954` Bruker timsTOF mols from `e180-replay`** (`massspecgym_train` truths in World 0 only). | **External OOD `bench-multims2` + `bench-ext`** (full 4-mode recipe: `normal`, `rolled_true`, `nopred`, `nopriors`, ~90 s GPU), confirmed once on untouched **`bench-ead`**. |

---

## 4. Sequential execution, profiling & OOD validation plan

### Phase 0 — Permanent OOD benchmarks, Multiplex reclamation, `e180-replay` OOF + `bank-extra-v2`, & true `s65` (`.455`) baseline (~55 min)

1. **Promote `/tmp/bench-{multims2,ext,ead}` to `data/prepared/`** (~10 min CPU/disk): Move all three benchmark directories under `data/prepared/`, register in [registry.md](../../data/registry.md), and save the `905`-key `bench_ood_keys` (`ik14` union of `MM2 ∪ EXT ∪ EAD`) exclusion set.
2. **Reclaim Multiplex `hold-out` + `cut` into `roles-v2` & `multiplex-v2` + build `bank-extra-v2`** (~30 min CPU + GPU novelty pass):
   - Bump `RULE_VERSIONS["roles"]` and `RULE_VERSIONS["multiplex"]` in [`config.py`](../../../src/enveda_casmi/config.py) so all non-labelled-conflict Multiplex structures enter `role = training` (`~80,262` structures, `~14,110` `isomer_free`) while keeping labelled `fold = 0` bit-for-bit identical.
   - Extend [`build_bank_extra.py`](../../../scripts/tools/build_bank_extra.py) (`data/prepared/bank-extra-v2`) with the `7,206` Bruker timsTOF spectra (`1,954` structures) of `data/prepared/e180-replay`, build the `e180-replay` Ranker OOF set, update [registry.md](../../data/registry.md), and verify `just data-check --config configs/baseline.yaml`.
3. **Score true `s65` (`roles-zderiv`, `.455` LB) on `bench-multims2`, `bench-ext`, and `bench-ead`** (~15 min CPU + incremental GLACIER GPU): Build `packs/roles-zderiv` (`deriv_rank` rows kept, `derivatives = False`) and run all 4 OOD modes (`normal`, `rolled_true` with explicit `rolled=True`, `nopred`, `nopriors`) so `.455` sits in the Stage A / Stage B reference cohort.

### Phase 1 — Track A: fast win on `joint-novo-roles` with `64,338` OOF molecules + `bank-extra-v2` (~1.2 h total)

1. **Rebuild `fold0/holdout/packs/roles` (+ reuse `external/e180-replay-roles`) Class-3 candidates & attach `priors-v2`** (~45 min CPU + ~2 min GPU): `outputs/experiments/one-model-ranker/external/e180-replay-roles` already has `joint-novo-roles` `pool`, `novo`, and GLACIER stores on disk; rerun fixed [`candidates.py`](../../../src/enveda_casmi/crossencoder/candidates.py) + `priors-v2` (16 cols) on both `fold0/holdout` and `e180-replay-roles` (keeping `bank-extra-v2` out of local OOF packs and passing it only at test inference via `predict_ranker.py --bank-extra`), and embed `bank-extra-v2` with `joint-novo-roles`.
2. **Train single 4-epoch cosine `s53`-recipe ranker on all `64,338` OOF molecules** (~23 min GPU, `limit_val_batches = 0`): Train across `62,384` non-OOD `fold0/holdout` molecules + `1,954` `e180-replay` Bruker timsTOF molecules (`+27.1%` OOF data, zero OOD benchmark leakage), comparing `glacier-v14` vs `glacier-roles` cleanly on external OOD Stage B `4P_ME`.
3. **External OOD validation (`bench-multims2` + `bench-ext`) & Stage C confirmation (`bench-ead`)** (~5 min GPU): Verify additive gain of `bank-extra-v2` + `zderiv` (`+.006` LB in `s65`) + `--network` (`+.001` LB in `s64`, rank-1 locked), requiring `3P_ME` / `4P_ME` to beat `s53`/`s65`, positive `P3`, and `blk_norm ≤ 102.0`.
4. **Delegate Submission 1 & continue immediately:** Hand off to the **Submission session** to package, push, monitor, and log Submission 1, and **immediately proceed to Phase 2** without waiting on Kaggle.

### Phase 2 — Code cleanup & clean fold-0 encoder validated on external OOD (~50 min GPU)

1. **Code cleanup (~5 min):** Restore donor-peak ELECTRA in [`encoder_pretraining.py`](../../../src/enveda_casmi/training/encoder_pretraining.py) and [`pretrain_encoder.py`](../../../scripts/pipeline/pretrain_encoder.py), drop `gems_labels` from [`config.py`](../../../src/enveda_casmi/config.py) / [`baseline.yaml`](../../../configs/baseline.yaml), delete `configs/clean_encoder.yaml`, and refresh [`scripts/pipeline/INDEX.md`](../../../scripts/pipeline/INDEX.md).
2. **Train `clean-encoder-fold0-base` (~45 min RTX 3090):** [`train.py`](../../../scripts/pipeline/train.py) from `pre-512-gems-3p-cool/encoder.pt` on `configs/baseline.yaml` (`roles-v2` + `multiplex-v2`, `--model.formula-head listfree --trainer.encoder-only --trainer.learning-rate 0.0002`, `CONTEXT_SCALARS = 2`, `np_weight = 1.0`, `cross_residuals = False`), validating per epoch directly on **`bench-multims2` + `reframe-timstof` + `massbank-2026-np`** (`1,375` OOD mols), 2-below-best stop + `0.5`-ep cooldowns on top 2 epochs.
3. **Encoder External OOD Gate:** Require OOD formula top-1 & bit recall to match/beat `clean-encoder-fold0-np15` while clearing `reframe-timstof` recall (`W0_MRR ≥ 0.970`, `W1_Hit@100 ≥ 96.3%`). *(Implementation guardrail: during `W0_MRR` evaluation only, embed the `fold 0` Orbitrap/QTOF reference spectra of `reframe-timstof` alongside the `folds 1–4` memory with `banned` exact copies masked, while keeping the Encoder's training memory strictly `folds 1–4`.)*

### Phase 3 — Platt-scaled MIST blend & profiled Standalone Decoder finetuning (~1.5 h total vs ~4.2 h Joint)

1. **Fit 2-parameter MIST Platt scaling & precompute 1× cached predictions (~20 min GPU):**
   - Run [`fit_mist_calibration.py`](../../../scripts/adhoc/fit_mist_calibration.py) for picked `clean-encoder-fold0-base` + `finetune-merged-64-roles` on OOF non-`msg_train` `fold0/holdout` molecules **with `calibrated = True` enforced** (`p_mist_cal = σ(a · logit(p_mist) + b)` blended with Clean Encoder via `blend_calibrated`, sweeping `mist_weight ∈ [0.25..0.85]` since `a < 1` softens raw MIST logits), writing `blend.json` (`mist_a, mist_b, mist_weight, mode`).
   - Run one pass of Clean Encoder (own structure masked out of training-only kNN memory) + Platt-scaled MIST using `blend.json` (`1.0 * Encoder` fallback on dimer-only/non-MIST structures) to cache `float16` `4,096`-bit probabilities for all `~229.5k` graph-valid Fold-0 training structures (`215,744` labelled + `~13,800` `isomer_free` Multiplex) plus the `~839` `~msg_train` external OOD decider graphs (`bench-multims2` + `reframe-timstof` + `massbank-2026-np`).
2. **Mandatory profile & accelerate pass BEFORE full training (~20 min):** Because standalone Decoder finetuning (`GraphDenoiser` + `predictor.embedding`/`strength` from `pretrain-full-t512-cool2-s1500000/decoder.pt`) has **never been run by itself**:
   - Profile a 400-step slice (`torch.profiler` + `speed.txt` + `nvidia-smi` + `peak_cuda_gib`) on the cached Platt-scaled predictions.
   - Verify and accelerate: compiled `GraphDenoiser` + compiled `graph_losses` with zero dynamic-shape recompile storms (`threads = 1`, size-bucketed pair-capped graph batches), DataLoader worker saturation (`GPU busy ≥ 85%`), `save_last = "link"`, and fast external-OOD-only validation (`~839` molecules). Record measured `ms/step` and exact ETA before launching full training.
3. **Train `decoder-clean-fold0` (~25–35 min RTX 3090):** Finetune `GraphDenoiser` + `predictor.embedding`/`strength` on the cached Platt-scaled `MIST + Encoder` predictions (6–10 epochs with 2-below-best stop on external OOD `~msg_train` `p̂`, then 1-epoch linear cooldowns from top 2 epochs and 64-sample OOD read beating `joint-novo-roles`; optionally check `--bit-noise 1.0` in one 25-min OOD ablation since `folds 1–4` cached predictions are in-sample for Encoder/MIST). Clean Encoder and Fold-0 MIST stay 100% untouched.
4. **Assemble & export via [`export_joint.py`](../../../scripts/pipeline/export_joint.py) `--blend` (~15 min GPU) + Early Stage-A OOD Gate (~20 min GPU):** Package `{clean-encoder-fold0-base + finetune-merged-64-roles + decoder-clean-fold0 + blend.json}` into `outputs/kaggle/joint-clean-fold0/dataset`, re-embed `bank-extra-v2`, and verify `bench-ext` + `bench-multims2` Stage A (`reframe-timstof` `W1_Hit@100 ≥ 96.3%`, `W0_MRR ≥ 0.969`) before building the full hold-out pack.

### Phase 4 — Clean fold-0 + `e180-replay` OOF pack, single ranker & external OOD selection (~8.5–9.2 h total)

1. **Profile & accelerate `sample_crossencoder_novo.py` (~20 min), then build `fold0-clean/holdout` + `e180-replay` pack (~7.2–8.2 h GPU + 1.2 h CPU):** Run `encode` (automatically applying `blend.json` Platt scaling), `pool`, 64-sample `masked` and `class1` de novo draws, fixed Class-3 `candidates`, `priors-v2` (16 cols), and incremental `glacier-roles` `predicted` for new de novo keys only, reporting measured `graphs/s` and ETA up front.
2. **Train single Clean OOF Ranker on all `64,338` OOF molecules (~23 min GPU, `limit_val_batches = 0`):** Exact `s53` 4-epoch cosine recipe (`prior_width = 16`, coupled priors, GLACIER peaks only, `62,384` non-OOD `fold0/holdout` + `1,954` `e180-replay` Bruker timsTOF molecules). Optional single-factor ablations (~23 min each, tested one at a time on `4P` only after base clears): (i) training with `zderiv` candidates (`derivatives = False`), (ii) `--mask-seen-forward --forward-drop 0.05` on `massspecgym_train` Class-1 lists.
3. **Stage B (`bench-multims2` + `bench-ext`, full 4-mode recipe) & Stage C (`bench-ead`) Gates (~5 min GPU):** Must beat `s53`, `s65`, and Track A on cross-pack `3P_ME` and `3P_zt1_ME`, with positive `P3`, `blk_norm ≤ 102.0`, no OOD MRR floor drop, and positive confirmation on untouched `bench-ead`.
4. **Delegate Submission 2 & continue immediately:** As soon as the Track B checkpoint and re-embedded `bank-extra-v2` clear Stage C, hand Submission 2 to the **Submission session** and immediately continue to the Dual-Joint blend / next wave of the plan.

---

## 5. Submission sequence & parked 5-fold roadmap

**Delegation rule:** Never block the main research/training loop on Kaggle uploads, kernel commits, or leaderboard scoring (~60 min per run). Whenever a submission candidate is prepared and clears its local gates, **hand it off immediately to the Submission session** (passing the exact checkpoint paths, mounted datasets, CLI flags, visible smoke check requirements, and [registry.md](../../data/registry.md) / [submissions.yaml](../submissions.yaml) update instructions), while the main agent keeps working uninterrupted on the rest of the plan.

| Priority | Submission Candidate | What It Ships | Est. Kaggle Runtime | Expected Public LB Impact (vs `s65` `.455`) |
|---:|---|---|---:|---|
| **1 (After Phase 1)** | **Track A: `roles` Fixed-Pack `64.3k`-OOF Cosine Ranker + `bank-extra-v2` + `zderiv` + `network`** | `joint-novo-roles` + `bank-extra-v2` (`+7,206` `e180` timsTOF refs) + single 4e-cosine ranker trained on `64,338` OOF mols (`62,384` non-OOD holdout + `1,954` `e180-replay`, Class-3-fixed `roles` pack, `priors-v2`) + `zderiv` + `--network`. | ~20 min (`~17.4 GiB` RAM) | **`+.004` to `+.009`** (`.459–.464`): combines `+27.1%` OOF data (incl. `1,954` Bruker timsTOF) + `bank-extra-v2` + Class-3 fix + `priors-v2` + `zderiv` + `network`, zero upstream risk. |
| **2 (After Phase 4)** | **Track B: `joint-clean-fold0` (Clean Encoder + Platt-Scaled MIST + Standalone Decoder) + `glacier-roles` + `64.3k`-OOF Ranker + `bank-extra-v2` + `zderiv` + `network`** | Exported `joint-clean-fold0` (`CONTEXT_SCALARS = 2` encoder + 8-step `listfree` `FormulaChain` + full Multiplex + Platt-scaled `finetune-merged-64-roles` via `blend.json` + standalone-finetuned `decoder-clean-fold0`) + re-embedded `bank-extra-v2` + `glacier-roles` + `64,338`-mol 4e-cosine ranker + `zderiv` + `--network`. | ~21 min (`~17.6 GiB` RAM) | **`+.010` to `+.024`** (`.465–.479`): zero upstream drift, Platt-calibrated MIST + Encoder probabilities matched across Decoder & Ranker, cross-instrument kNN recall, `+77%` `isomer_free` Multiplex, and `+27.1%` leak-free OOF training. |
| **3 (Dual-Joint / Parked 5-Fold)** | **Track A + Track B Dual-Joint Blend → Parked 5-Fold Upstream + 5-Ranker Ensemble** | Immediate: pool de novo + `zderiv` candidates across `joint-novo-roles` and `joint-clean-fold0` and average standardized logits of their two rankers (~38 min T4×2). **Parked next wave:** once Track B confirms on LB, train `folds 1..4` of upstream models (validated on `MM2 + EXT`) to unlock 100% full-dataset OOF lists (`~312k` mols) and the **5-fold upstream + 5-ranker ensemble** (~105 min T4×2, well within 9 h). | ~38 min (2-joint) / ~105 min (5-fold) | **`+.015` to `+.030`** (`.470–.485`) for final 2026-12-14 selection. |

---

## Progress

### Phase 0 (done 2026-11-27)

- The three benches and `bench-ood-keys` are in `data/prepared/`.
- `roles-v2`, `multiplex-v2` and `bank-extra-v2` are built and registered.
- s65-zderiv is scored on all three benches.

### Phase 1, Track A (2026-11-27, failed Stage B, not submitted)

**Pack.** `fold0/holdout/packs/roles` was rebuilt by `outputs/experiments/one-model-ranker/logs/track-a-pack.sh`:
- encode with sub 53's snapshot code;
- pool;
- the Nov 22 `joint-novo-roles` draws, linked;
- fixed class-3 candidates;
- priors-v2 on both sets;
- GLACIER-roles peaks (260 new pairs).

Two fixes to the drafted command: pool and candidates take no `--joint`, and `outputs/bundles/gate-512-b3-gated-full`
(the stages' `--structures` default) was restored ([registry](../../data/registry.md)).

**bank-extra-v2 for `joint-novo-roles`.** `outputs/kaggle/bank-extra-v2-roles` was embedded with sub 65's kernel
package. That package reproduces `casmi-bank-extra-roles` bit for bit on v1, whereas the live encoder can't load
`joint-novo-roles`.

**Ranker.** `runs/track-a-roles-oof64k-e4`:
- s53's options with `--read-fold -1` (all inner folds), `--prior-width 16` coupled, cosine over 4 epochs;
- `--exclude-keys bench-ood-keys`, `--add-roots external/e180-replay-roles` (then `--add-root`);
- 1,286 steps an epoch (s53: 1,029), 18 min.

**OOD read** (`score_ood_benchmarks.py`, peaks from `predicted-roles`, `last.ckpt`):

| Model | 3P_ME ↑ | 4P_ME ↑ | EXT P2 ↓ | EAD 3P ↑ | blk_norm |
|---|---|---|---|---|---|
| s53 (its own v14 peaks, stored) | +.516 | +.519 | +.045 | +.335 | |
| s53 with `predicted-roles` | +.235 | +.305 | +.062 | | |
| Track A, `roles` | −.704 | −.833 | +.250 | −1.151 | 101.64 |
| Track A, `roles-deriv` (zderiv) | −.538 | −.786 | +.347 | −.715 | 101.64 |

Track A misses the gate (beat s53 and s65 on 3P and 4P) on every suite, even against s53 on the same peak store, so
submission 1 is not handed off. P3 is positive and blk_norm is within 102. The loss is the EXT P2 blow-up (top-two
margin), the same signature as v3.

Handed to the Submission session anyway (user, 2026-11-27 ~23:20: "we will lose the slot today, and it will serve us to validate the gate"); its board score tests the Stage B gate.

Board (submission 68, 2026-11-27): public .432, −.023 against s65 (.455) and −.017 against s53 (.449), as the Stage B gate predicted; visible .876 (s65 .827) did not carry over.

The stored reference scores used each model's own peak store: rescoring s53 with `predicted-v14` reproduces its
metrics (+.517 against +.516). The `predicted` links of `bench-multims2` and `bench-ext` point at
`predicted-roles-s61`, so always pass `--predicted-dir`.

### Phase 2 (started 2026-11-27 20:24)

**Code cleanup (2.1).** Already done: ELECTRA with donor peaks restored, `gems_labels` and `configs/clean_encoder.yaml` gone.

**OOD validator** (`src/enveda_casmi/evaluation/encoder_ood.py`, new). It crashed on its first run, then a reviewer
review fixed:
- five bench molecules with elements outside the formula table, now excluded from every mean;
- `BitGaps.gap_offsets`;
- W1 candidates missing the 4.28M `retrieval/rows` structures;
- duplicate and truth-copy decoys in W1;
- W1 scoring on CPU in float64;
- W0 as a global search over a copy of the bank (now mass-windowed, with reference rows restored after the read);
- stop-rule history lost on resume.

It also added `ood/reframe_w0_cross_mrr`. Because `bench-ext/banned.npz` is empty and every reframe query has a
labelled timsTOF near-copy, `reframe_w0_mrr` is near-copy retrieval and works only as a collapse check. The cross read
masks the query's own timsTOF references and covers 245 of the 503 molecules.

W1 here is an encoder-only Bernoulli proxy, not the ranker-scored Stage A list, so the plan's .970 / 96.3% gates
compare only against np15 read by the same script. Stop rule: two epochs below the best `ood/score`, the mean of
formula top-1 and bit recall.

**Reference** (`outputs/training/ood-eval/np15-epoch-epoch=9.json`, `clean-encoder-fold0-np15` epoch 9 cooldown):

| Read | Value |
|---|---|
| Formula top-1 ↑ | .872 |
| Bit recall ↑ | .653 |
| Rare recall ↑ | .475 |
| W0 ↑ | .996 |
| W0 cross ↑ | .958 |
| W1@100 ↑ | .534 |
| Score ↑ | .762 |

One read takes 5 s, and building the evaluator about 2 min.

**Profile.** 9.3 steps/s at 81% GPU, about 45 s of bank refresh and validation per epoch.

**Run.** `clean-encoder-fold0-base` via `outputs/training/logs/clean-encoder-chain.py`, log
`outputs/training/logs/clean-encoder.log`:
1. `configs/baseline.yaml` (roles-v2 and multiplex-v2, `np_weight` 1.0, no `pluskal_ms2`/`msdial` weights), started
   from `pre-512-gems-3p-cool/encoder.pt`, list-free head, encoder only, rate 2e-4, `--ood-val`, 16-epoch cap;
2. half-epoch cooldowns from the best two epochs by `ood/score`;
3. pick by `ood/score` into `pick.json`.

**Result (21:00).** The stop rule fired at epoch 6, with the best score at epoch 4: .7626, then .7609 and .7620.

| Read | np15 epoch 9 cooldown | Epoch 4 | Epoch 4 + 0.5 cooldown | Epoch 6 | **Epoch 6 + 0.5 cooldown (pick)** |
|---|---|---|---|---|---|
| Formula top-1 ↑ | .872 | .871 | .874 | .870 | **.883** |
| Bit recall ↑ | .653 | .654 | .656 | .654 | **.657** |
| Rare recall ↑ | .475 | .473 | .473 | .474 | .476 |
| W0 cross ↑ | .958 | .961 | .962 | .964 | **.965** |
| W1@100 ↑ | .534 | .529 | .517 | .549 | .529 |
| Score ↑ | .762 | .763 | .765 | .762 | **.770** |

**Gate 2.3: passed.** Formula top-1 and bit recall beat np15, and W0 is .996.

Pick: `outputs/training/clean-encoder-fold0-base/cooldown/epoch-epoch=6/final.ckpt`.

**Bench contamination (found 2026-11-27 by the Phase 3 review, checked).** No bench molecule's `metric_key` block is a
training structure, as `in_roles_train = 0` says. Against the training structures' alternative keys (`raw_keys` in
`roles-v2`, other tautomers and stereo forms), though:

| Bench | Molecules matching a training structure |
|---|---|
| `bench-multims2` | 172 of 741 |
| `bench-ext` | 34 |
| `bench-ead` | 137 of 573 |

`bench-multims2` keys are also often not the canonical tautomer key the decoder's sampler produces. The encoder pick
stands, because np15 and the base trained on the same structures. The ranker's training data is unaffected
(hold-out only). Absolute OOD reads are inflated, though, so the Phase 4 gates are also reported on the subset without
these molecules. The decoder's OOD read set excludes them (587 molecules, not ~839).

### Phase 3 (2026-11-27)

**Review.** A code review fixed:
- `fit_mist_calibration.py`: it fit on the 503 deciding fold-0 molecules with a dead MassSpecGym filter; it read
  peaks through a `scripts.` import; it wrote `blend.json` even on a bad fit;
- `finetune_decoder_standalone.py`: out-of-bank Multiplex ids; OOD molecules with elements outside the formula table;
  silent missing weight keys; `every_graph`; 3 GB checkpoints.

It confirmed that the optimizer holds only the 362 decoder tensors, and that `export_joint --blend`, `joint_novo` and
Encode apply `blend.json` the same way.

**Platt fit** (`outputs/experiments/mist-calibration/clean-fold0`, 495 molecules):
- a = .550, b = −.601;
- MIST BCE .0354 raw, .0282 calibrated;
- the picked blend is the probability mode with MIST weight .85, the top of the sweep range (isomer RR .612 against the
  encoder's .462).

**Cache** (`outputs/training/decoder-clean-fold0-cache`, 24 min): 226,223 training structures, 223,675 of them with
MIST, and 587 OOD molecules after dropping 210 with a training or MassSpecGym-train key.

**Profile.** 58 ms a step at about 92% GPU in steady state, 1.9 min per epoch. The first profile's 394 ms was compile
warm-up: one recompile per atom-count bucket, about 10 in all.

**Decoder `decoder-clean-fold0`.** The stop rule fired at epoch 4. One-epoch cooldowns from the best two epochs,
read at 64 samples. The baseline is `joint-novo-roles`' decoder with its own class-2 bits from the bench `roles` packs,
read on the same 587 molecules with true formulas (`scripts/adhoc/read_decoder_baseline_ood.py`).

| Read (587 OOD molecules) | `joint-novo-roles`, 64 | Epoch 2 + cooldown, 64 (pick) | Epoch 0 + cooldown, 64 | Epochs 0–4 at 16 samples |
|---|---|---|---|---|
| p̂ ↑ | **.0472** | .0385 | .0362 | .035–.039 |
| Found ↑ | **.169** | .157 | .148 | .10–.12 |
| MRR@25 ↑ | **.117** | .094 | .095 | .075–.082 |
| MultiMS2 p̂ ↑ | **.099** | .075 | .071 | |
| reframe p̂ ↑ | **.046** | .038 | .035 | |
| MassBank NP p̂ ↑ | .002 | .005 | .006 | |

**Gate (beat `joint-novo-roles`): failed.** Fine-tuning is flat on OOD from epoch 0 on. Next in the plan: the optional
`--bit-noise 1.0` ablation (`decoder-clean-fold0-bitnoise1`), because the cached training bits are in-sample for the
encoder and MIST.

**Bit-noise ablation** (`decoder-clean-fold0-bitnoise1`, `--bit-noise 1.0`). The noise now runs eagerly before the
compiled step, because compiling `noised_bits` crashed inductor. Stopped by hand at epoch 7: p̂ .026–.034 at 16
samples, below the run without noise.

**Cross reads** (64 samples, 587 OOD molecules, true formulas; `read_decoder_baseline_ood.py --decoder/--bits`):

| p̂ ↑ | `joint-novo-roles` bits (bench `roles` packs) | New calibrated bits (cache) |
|---|---|---|
| `joint-novo-roles` decoder | **.0472** | .0434 |
| Standalone `decoder-clean-fold0` pick | .0391 | .0385 |

The standalone fine-tune costs .005–.008 p̂ whichever bits it reads. The calibrated clean bits cost
`joint-novo-roles`' decoder .004 and the standalone decoder about nothing. The gate failure is mostly the decoder:
fine-tuning on one fixed, in-sample bit vector per structure gives a worse decoder than the joint-trained one, and bit
noise doesn't fix it. Phase 4's pack would draw with this decoder, so it is blocked on this gate.

**Follow-up queue (2026-11-28):** Continuation after Phase 3 (Submission 69 spec + 4-wave 48-hour queue fixing `glacier-roles` Stage B, running live E2E Clean Joint + profiled 64-sample draws, and scaling to Folds 1–2 multi-fold upstream) is in [post-phase-3 queue](post-phase-3-queue/INDEX.md).
