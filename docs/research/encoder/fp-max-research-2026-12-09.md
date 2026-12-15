# FP-Max Research: Maximizing Out-of-Distribution Morgan 4,096 Fingerprints (Fold 0)

Research audit for `E-293` (`idea/fp-max-union`, worktree `../enveda-CASMI-fp-max`, local RTX 3090 24 GB) covering encoder fingerprint bottlenecks, fresh standalone MIST fine-tuning from `mist_msg_aug.ckpt`, Phase-0 slice failure modes, and a ranked overnight experiment plan keeping fold-0 hold-out 100% clean for downstream ranker and decoder training.

All statements below are explicitly separated into **Verified facts** (backed by code lines, run logs, checkpoints, or CPU diagnostics) and **Hypotheses / recommendations**.

---

## 2026-12-09 — Encoder Bottlenecks, Fresh MIST Diagnosis, and Ranked Overnight Plan

### 1. Encoder FP Bottlenecks & Clean Architectural / Training Wins

#### 1.1 Exact baseline state (`joint-definitive-fold0/dataset/joint.pt`) — Verified facts

Inspected `outputs/kaggle/joint-definitive-fold0/dataset/joint.pt` directly:

- **Encoder + formula (`21,896,491` params, 111 keys):** `dim=512`, `peak_layers=3`, `heads=8`, `dropout=0.0`, `formula_head="listfree"`, `cross_residuals=False`, `cross_own=False`, `memory_rows=2,539,608`, `memory_structures=273,615`.
- **Stage-3 trainer config stored in `joint.pt`:** `batch_size=128`, `learning_rate=2e-4`, `weight_decay=0.01`, `retrieval_weight=0.025`, `library_weights={enveda-np-examples, gnps, riken, massbank, mona: 3.0}`, `np_weight=1.0`.
- **MIST (`71,975,168` params, 84 keys):** `hidden=1024`, `layers=4`, `heads=16`, `refinements=4`, `dropout=0.1`, `elements=10`, `merged=True`, `merged_fragments=64`, `cross_residuals=False`, `annotation_rule_version=2`.
- **`BitFusion` weights in `joint.pt` (`src/enveda_casmi/modeling/bits.py:78-127`):** `cos_gate=False`, `raw_knn=0.5378` (`w_knn = softplus(0.5378) = 0.9978`), `raw_smooth=-0.6604` (`tau = sigmoid(-0.6604) = 0.3407`).

#### 1.2 Peak augmentation & multi-spectrum sampling — Verified facts

- **`FpMaxDataset`** (`scripts/adhoc/train_fp_max.py:219-229`) subclasses `JointDataset` (`scripts/adhoc/train_joint_pipeline.py:256-354`) with `SPECTRA_PER_MOLECULE=16`, `fragments=False`, `merge=64`, which subclasses `MoleculeDataset(..., training=True, side=True)` (`src/enveda_casmi/data/dataset.py:460-626`).
- **Multi-spectrum sampling (`dataset.py:563-574`):** for each molecule, `MoleculeDataset.__getitem__` selects one library group using `config.trainer.library_weights` (3.0× for `enveda-np-examples`, `gnps`, `riken`, `massbank`, `mona`) and draws `limit = min(random.geometric(0.25), 16)` spectra without replacement (25% single-spectrum, mean ~4). `JointDataset.collate` (`train_joint_pipeline.py:286-295`) merges that exact drawn subset into MIST's `merged-64` token set.
- **Encoder peak augmentation (`dataset.py:380-427, 590-594`):** `MoleculeDataset.collate` calls `spectrum_tensors(..., augment=True)`, which runs **only** `filter_grass(..., augment=True)` — a random intensity floor `Uniform(0.005, 0.015)` with the top 5 peaks protected (`PROTECTED_PEAKS = 5`).
- **No peak drop, intensity jitter, or m/z jitter on encoder peaks:** **none** of `train_fp_max.py`, `train_joint_pipeline.py`, or `scripts/pipeline/train.py` apply peak drop, intensity jitter, or m/z jitter to encoder inputs. `augmented(...)` (`scripts/adhoc/finetune_mist.py:485-498`: 50% of spectra, σ=0.2 log-normal intensity jitter, 10% fragment drop) is applied **exclusively** to `batch["mist_intensities"]` (`train_joint_pipeline.py:629-633`, `train_fp_max.py:337-345`).
- **Prior history & bank-poisoning caveat:**
  - Heavy encoder augmentation `E3` (`augment-cap150`: ±3 ppm offset, 1 ppm peak jitter, 15% drop, σ=0.2 noise, 0–5 added peaks, 150-peak cap) was **closed** (`docs/backlog/closed-ideas.md:275-276`, `docs/validation/runs/overnight-2026-11-17.md:181-185, 280-296`: novel recall `+.006`, within ±1 pt control spread, embedding flat).
  - Audit 2 Batch 1 pass 2 added a lighter `augmented_peaks` (`augment_intensities` on encoder peaks in `JointDataset.collate`, `docs/research/review/2026-11-29-code-audit/audit2-batch1-fix2.md:30-35`) and reverted it as untested before the definitive joint (`docs/validation/runs/upstream-rebuild-reads.md:63-64`).
  - Audit 2 Review 2 (`audit2-batch1-review2.md:42-65, 72-74`) proved two requirements if light encoder intensity/peak augmentation is ever re-enabled: (i) `memory.update` (`encoder.py:148`) writes augmented embeddings into the live kNN bank, dropping same-spectrum cosine `1.0 -> 0.962` (fix: set `spectrum_rows` to `int64.max` on augmented rows so `memory.update` skips them via the `side_fingerprints` no-op path in `memory.py:253-261`), and (ii) linear-intensity σ=0.2 corresponds to sqrt-intensity σ=0.1.

#### 1.3 Formula conditioning in `BitPredictor` — Verified facts & assessment

- **Current code state:** `BitPredictor` (`src/enveda_casmi/modeling/bits.py:130-157`) takes **zero** formula input; `OwnBitHead` (`bits.py:16-75`) uses static `head.bias = -4.5`. In `encoder_pass` (`src/enveda_casmi/modular/fp_union.py:57-90`), `formula_state` is computed after `BitPredictor.fusion` purely for MIST candidate weighting. Only Stage-B2 `BitRefiner` (`fp_union.py:351, 393`) reads `formula.float().log1p()` on the top 256 bits.
- **Closed / level prior attempts (do NOT repeat):**
  - `formbias` (`docs/validation/runs/encoder-screen.md:61`): linear per-bit bias from predicted formula → **level** (novel prec `.350` vs `.351`, recall `.558` vs `.559`, rare `.293` vs `.295`).
  - `encoder-screen-roles-formula-conditioned-bits` (`docs/validation/runs/encoder-roles-queue.md:10-12, 34`): FiLM on per-peak tokens from detached `FormulaChain` posterior → **closed** (`isomer_rr -.003 ± .005`, `calibrated true_mass +.001 ± .001`, `formula top-1 -.011`, `timsTOF retrieval 4.008` vs `3.937`; `formula_film` removed in `modular/joint.py:29`).
  - `formula-bits-e5` (`docs/research/encoder/light-encoder-ideas.md:147`): global formula input, no gain.
- **Nuance (`docs/research/encoder/novel-signal.md:33, 118-165`):** a non-linear 2-layer formula MLP (38 features: counts, log counts, presence, DBE, H/C, O/C, N/C) stacked on encoder logits with predicted top-1 formula did add `+0.0064 ± 0.0012` precision and `+0.033 ± 0.005` rare recall, concentrated on heteroatom bits (S `.667 -> .933`, Cl/F/Br `.85–.93 -> 1.0`, P `.432 -> .716`).
- **Phase-0 / v3 Ep-1 evidence on why this is low priority for the union:**
  - `enc` is already *higher* on `novel_coconut/N_free` (`.5495`, `f1 .952`) than on `novel_coconut/with_N` (`.5294`, `f1 .843`).
  - MIST already receives exact subformula element tokens, and `BitRefiner` already receives `formula.log1p()` in Stage B2. Per `AGENTS.md`, we should not add an overlapping component inside Stage-A `BitPredictor` unless standalone encoder bits (without MIST) need heteroatom repair; if ever tested later, it must be a detached post-fusion zero-init 2-layer MLP (not linear `formbias` or `formula_film`).

#### 1.4 Five concrete encoder bottlenecks in `SpectrumEncoder` + `train_fp_max.py` — Verified facts

| # | Bottleneck | Exact code / measured evidence |
|---|---|---|
| **B1** | **`BitFusion` has `cos_gate=False` and `w_knn` drifts UP on Stage A** | `joint.pt` has `cross_own=False` → `BitFusion(cos_gate=False)` (`bits.py:79-127, 138`): `raw_knn=0.5378` (`w_knn=0.9978`), `raw_smooth=-0.6604` (`tau=0.3407`). After `run-v3` Epoch 1 (`outputs/experiments/fp-max/run-v3/checkpoints/best.ckpt`): `raw_knn=0.5858` (**`w_knn=1.0283` UP**), `raw_smooth=-0.7108` (**`tau=0.3294` DOWN**). Despite `KNN_DROPOUT=0.25` (`train_fp_max.py:78`), at eval `BitFusion` applies full constant `w_knn=1.03` even when `cos_max` is low (`out86_tz` nearest-train Tanimoto `.397`; `nc/hard_knn` `<.65`), where `overnight-2026-11-17.md:194-212` proved the kNN prior actively hurts (`lik median rank 19,157` vs `6,941` below nearest `.4`; `1,375` vs `768` on `.4–.6`). `BitFusion(cos_gate=True)` (`cos_scale`, `smooth_cos_scale`, zero-init, `bits.py:84-119`) is already implemented. (`closed-ideas.md:241-242` closed `diffknn`, which bundled differentiable kNN + `cross_own`; standalone `cos_gate` without diff-kNN was never tested.) |
| **B2** | **`self.mixing` (cross-spectrum attention) is disconnected from `OwnBitHead`** | `OwnBitHead.molecule_logits` (`bits.py:62-75`, `fp_union.py:73`) scores each spectrum independently and averages logits. `self.mixing` (`encoder.py:80-127`, top `MAX_TOKENS=128` peaks across spectra) feeds **only** `FormulaChain` (`FORMULA_WEIGHT=0.1`). Zero-init `cross_own` (`bits.py:134-137`, already persisted by `joint.py:218-236` and `export_joint.py:71`) was only ever run inside closed `diffknn`, never standalone. |
| **B3** | **Stage-A `L_fp(base)` (`BASE_WEIGHT=1.0` vs `ENCODER_WEIGHT=0.5`) is shadowed by memorized frozen MIST** | In `train_fp_max.py:72-76, 335-385`, on 65% of molecules (no fragment drop) × 85% (no MIST drop) = 55% of training molecules, frozen `joint.pt` MIST is memorized on Stage-A training structures, driving `train/base` far below `L_fp(enc)` (`run-v3/metrics/metrics.csv` step 2329: `train/base=0.231` vs unscaled `L_fp(enc)=0.312`) and attenuating gradients into `z_enc`. Even so, `run-v3` Epoch 1 (`run-v3/fp-reads.jsonl` line 2, step 2335) lifted `enc` across almost every slice (`novel_coconut .5382 -> .5598` +2.16, `nc/N_free .5495 -> .5736` +2.41, `novel_other .6585 -> .6820` +2.35, `bench133 .5735 -> .5997` +2.62, `out86_tz .4580 -> .4684` +1.04) and lifted `base` (`novel_coconut .6076 -> .6124` +0.48, `bench133 .6784 -> .6832` +0.48, `out86_tz .4989 -> .4988` flat), while `enc` stagnated on `nc/mass_gt_500` (`.5550 -> .5534`, even as `formula_top1` jumped `.7143 -> .7516`). Running standalone encoder FP training (`BASE_WEIGHT=0.0, ENCODER_WEIGHT=1.0`) eliminates memorized-MIST shadowing **and** drops frozen MIST from Stage A, cutting step time ~2.5× (`~10.7 min/ep -> ~4–5 min/ep`). |
| **B4** | **Zero dropout, 100× weaker weight decay, and no EMA/SWA** | `joint.pt` has `model.dropout=0.0` (note `attention.py:151` disables `varlen_attn` if attention dropout > 0, so dropout should sit in `OwnBitHead`'s hidden layer / FFN, not attention). `train_fp_max.py:66` sets `WEIGHT_DECAY=1e-4` (100× below `configs/baseline.yaml:51` `0.01`), and uses neither EMA nor checkpoint averaging (`encoder-roles-queue.md:73-86` showed checkpoint averaging lifted formula, true mass, and rare recall). |
| **B5** | **Loss balance (`retrieval_weight=0.025`)** | `train/retrieval ≈ 0.084–0.108` vs `train/base + train/encoder ≈ 0.39–0.75` (~15–20% share; healthy at Epoch 1, monitor `hard_knn` and bank drift in later epochs). |

---

### 2. Fresh Standalone MIST from `mist_msg_aug.ckpt` & Phase-0 Failure Diagnosis

#### 2.1 Exact recipe, speed, and peak pass of `finetune-merged-64-roles` / `roles-v2` — Verified facts

- **Command** (`outputs/training/logs/mist-local.sh:32,37`, `docs/validation/runs/upstream-rebuild-reads.md:43-44, 153`, `docs/validation/runs/role-table-length-runs.md:21-30`):
  ```bash
  scripts/adhoc/finetune_mist.py \
    --released data/external/mist/mist_msg_aug.ckpt \
    --annotations annotations-64-roles-v2 \
    --fold 0 --epochs 12 --merged 16 --merged-fragments 64
  ```
  Defaults (`finetune_mist.py:41-49, 100-170`): `batch_size=256`, `lr=1e-4`, `warmup=500`, `weight_decay=1e-6`, `per_group=4`, `np_weight=1.0`, `e180_weight=1.0`, `clip=5.0`, `bf16-mixed`, loss = `1.0 cosine + 0.1 soft Tanimoto + 0.4 iterative` (**zero BCE**, `finetune_mist.py:516-525`), followed by `--cooldown-from ... --cooldown-fraction 0.1` (`134` steps).
- **Measured speed on RTX 3090** (`outputs/training/logs/mist-v2.log:12-14,38`, `mist-v2-cooldown.log:38`): `1,345` batches/pass (`344,555` units/pass), **`3.25 it/s` (`308 ms/step`) → `6.9 min/pass`** (`16,140` steps / 12 passes in `1 h 23 min 14 s`; 0.1-pass cooldown in `43 s`).
- **Peak pass trajectory (`outputs/experiments/mist-read-fold/reads/finetune-merged-64-roles/`):** all-adducts / `[M+H]+` isomer RR every 2 passes: pass 2 `.6401 / .6712`, pass 4 `.6432 / .6691`, pass 6 `.6570 / .6847`, pass 8 `.6654 / .6976`, pass 10 `.6660 / .6934`, **pass 12 `.6670 / .6954` (peak)**, pass 14 `.6555 / .6932`, pass 16 `.6638 / .6911`. Cooldown from pass 12: `.6718 / .6985` (v1 roles) and `.669 / .696` (v2 rule-2). Joint co-training in `joint-definitive-fold0` eroded standalone MIST slightly to `.665 / .687` (`outputs/training/logs/definitive-mist-read.log:6,10`).

#### 2.2 CRITICAL LEAK AUDIT of `outputs/experiments/fp-max/caches/mist-annot-f0-64/` — Verified facts

`mist-annot-f0-64` (`manifest.json`: `1,571,736` rows, `225,997` structures, rule v2, `mean_fragments=29.48`) was audited against every hold-out and benchmark block set (CPU check, exact match by both `metric_key[:14]` and `raw_keys`):

| Overlap target | `mist-annot-f0-64` (225,997 structs / 1,571,736 rows) | `joint-annot-f0-64` (223,725 structs / 1,549,077 rows) |
|---|---:|---:|
| Fold-0 hold-out structure IDs | **0 structs / 0 spectra** | **0 structs / 0 spectra** |
| Fold-0 hold-out blocks (`metric_key` ∪ `raw_keys`) | **0 structs / 0 spectra** | **0 structs / 0 spectra** |
| `bench133` cohort blocks | **0 structs / 0 spectra** | **0 structs / 0 spectra** |
| `bench-main` blocks | **15 structs / 69 spectra (LEAK)** | 13 structs / 60 spectra |
| `bench-ead-confirm` blocks | **38 structs / 802 spectra (LEAK)** | 38 structs / 802 spectra |
| **Union (`holdout ∪ bench-main ∪ bench-ead-confirm ∪ 133`)** | **42 structs / 818 spectra** | **40 structs / 809 spectra** |

- **Clean for fold-0 downstream ranker & decoder:** `mist-annot-f0-64` has **0** overlap with fold-0 hold-out structures or blocks (and **0** overlap with `bench133`).
- **Guardrail bug in `finetune_mist.py:797-807`:** unlike `train_fp_max.py:153-183` (which drops all 40 banned structures / 809 spectra at runtime via `leak_free`), `finetune_mist.py` only asserts zero overlap with fold-0 hold-out `structure` IDs and does **not** filter `bench-main` or `bench-ead-confirm` blocks. Before running standalone MIST fine-tuning on `mist-annot-f0-64`, those **42 banned structures (818 spectra)** must be dropped so `bench-main` and `bench-ead-confirm` stay 100% leak-free.

#### 2.3 Comparison of all `finetune_mist.py` levers — Verified facts

| Lever | Status | Verified evidence |
|---|---|---|
| `--simulated 0.5` (`annotations-simulated-coconut`) | **CLOSED (harmful)** | Novel `[M+H]+` isomer RR **−4.6 ± 3.3 pts** (`.617 -> .571`, `docs/validation/runs/mist-finetune/recipe-and-readout.md:155-161`). |
| `--radius-weight 2` | **CLOSED (harmful)** | `[M+H]+` all `−1.75 ± 1.62`, novel **`−2.62 ± 2.69`** (`outputs/experiments/mist/isomer-readout-radius-weighted/paired.json`; Class C in `rejection-audit.md:81`). |
| `--isomer-weight 0.5` | **CLOSED (harmful + incompatible)** | `[M+H]+` all `+0.64 ± 1.86`, novel **`−1.42 ± 2.79`**, predicted formula **`−2.59 ± 2.61`** (`isomer-readout-isomer-contrastive/paired.json`); incompatible with `--merged` (`finetune_mist.py:827-830`). |
| `--topology 0.1` | **CLOSED (harmful)** | Fingerprint loss `+.04 to +.06` worse throughout; `[M+H]+` `.758 -> .745`, `[M-H]-` `.569 -> .476` (`overnight-2026-11-17.md:356-401`). |
| `--rank-weight` | **CLOSED (level)** | `+0.7 ± 1.8` all, `+0.8 ± 3.0` novel (`recipe-and-readout.md:155-163`). |
| **`--np-weight` + `--e180-weight` (+ new `n_free` weight)** | **HIGH LEVERAGE (misread earlier — see below)** | Unweighted `mist-annot-f0-64` (`339,312` `structure × adduct` units): **`e180_only = 59.42%`**, **`is_np = 12.68%`**, **`n_free = 9.30%`**, **`is_np & n_free = 6.69%`**, and among `[M+H]+` (`60.34%` of units) only **`4.5%` are N-free**. Slicing `outputs/experiments/mist-read-fold/reads/compare-train2/molecules.parquet` (where `np-fold0` ran aggressive `effective_np_share = 50.17%`, `e180 = 26.67%`, `other = 23.16%`) reveals **why it was wrongly rejected at pass 10** (table below). |
| **Adding BCE (`BCE_WEIGHT = 0.5`, `BCE_FLOOR = 1e-30`, fp32 `predicted()`)** | **HIGH LEVERAGE (never tested standalone)** | Standalone `finetune_mist.py:516-525` has **zero BCE** (reverted in Audit 2 before definitive joint). Audit 2 Review 2 (`audit2-batch1-review2.md:9-38, 69-70`) proved clamping `p` at `1e-6` kills 24.6% of BCE gradient on missed true bits (5.2% of true bits have `p < 1e-6` from `sigmoid × sigmoid`) and bf16 saturates `p > 0.999` to `1.0` — therefore `Mist.predicted()` must run in fp32 with `BCE_FLOOR = 1e-30`. |
| **Variable merge-size subsampling + stronger `PEAK_DROP`** | **HIGH LEVERAGE (never tested)** | Currently `--merged 16` **always** merges up to 16 capped spectra (`finetune_mist.py:300-307`), and `augment_intensities` (`finetune_mist.py:44-46, 485-496`) drops only `10%` of fragments on `50%` of spectra. Sampling single-spectrum inputs 30% of the time + raising `PEAK_DROP` to `0.20` directly matches `out86_tz` (`nSp = 1.0`) and regularizes replicated NP units. |
| **`Mist.with_cross_residuals()`** (`mist/model.py:210-217`) | **UNTESTED STANDALONE (43,008 params)** | Zero-change at init (`max Δ = 0.0028`); cheap optional add-on after testing reweighting + BCE + subsampling. |

**Key discovery from `outputs/experiments/mist-read-fold/reads/compare-train2/molecules.parquet` (isomer RR):**

| Slice (`scope`) | `np-fold0` pass 4 (`step-5924` cd) | `np-fold0` pass 10 (`step-14810` cd) | `roles` pass 12 (`step-15792` cd) | Finding |
|---|---:|---:|---:|---|
| `novel_coconut` (`[M+H]+`, n=140) | **`.5181`** | `.4806` | `.5056` | **Pass 4 beat `roles` p12 by `+1.25 pts`**, then collapsed `−3.75 pts` by pass 10 from NP memorization! |
| `n_free_novel_coc` (`[M+H]+`, n=50) | **`.3983`** | `.3734` | `.3785` | **Pass 4 beat `roles` p12 by `+1.98 pts`**, then collapsed `−2.49 pts` by pass 10! |
| `novel_coconut` (all adducts, n=185) | **`.4763`** | `.4375` | `.4742` | **Pass 4 beat `roles` p12 by `+0.21 pts`**, then collapsed `−3.88 pts` by pass 10! |
| `non_coconut` (all adducts, n=1,406) | `.6662` | `.6852` | **`.6983`** | Over-aggressive 50% NP share starved `non_coconut` (`88.4%` of overall `all`). |
| `all` (all adducts, n=1,591) | `.6441` | `.6564` | **`.6722`** | Overall `all` hid the pass-4 NP win and pass-10 NP collapse. |

#### 2.4 Why MIST scores poorly on `out86_tz` (`.4722`) and `novel_coconut/N_free` (`.5618`) vs `novel_other` (`.7795`) — Verified facts

Full Phase-0 slice diagnostics across all 2,992 molecules (`outputs/experiments/fp-max/phase0/`):

| Slice | n | `has_mist` | `capH/R` | Mass | `N=0` | `nSp` | `expl` | `frg` | `mFrg` | `0frg` | `[M+H]+` | `[M-H]-` | `Na/NH4/H2O` | Nearest-train Tan (mean / `<.5`) | MIST cos | MIST BCE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `novel_other` | 2,000 | 1.000 | 0 | 331 | 1% | 5.5 | 0.915 | 35.8 | 52.6 | 0.0% | 75% | 18% | 2 / 1 / 0% | `.586` (11.0%) | `.7795` | `.0254` |
| `novel_coconut` | 859 | 1.000 | 0 | 367 | 44% | 6.4 | 0.767 | 21.2 | 31.9 | 1.9% | 54% | 25% | 7 / 3 / 3% | `.542` (32.4%) | `.5814` | `.0429` |
| `nc/with_N` | 484 | 1.000 | 0 | 377 | 0% | 6.5 | 0.824 | 23.2 | 35.6 | 1.4% | 69% | 17% | 6 / 1 / 1% | — | `.5966` | `.0429` |
| **`nc/N_free`** | 375 | 1.000 | 0 | 354 | **100%** | 6.4 | **0.694** | **18.6** | **27.0** | **2.4%** | **35%** | **36%** | **8 / 7 / 5%** | — | **`.5618`** | `.0429` |
| `nc/mass>500` | 161 | 1.000 | 0 | 645 | 41% | 7.6 | 0.852 | 25.1 | 38.1 | 0.0% | 62% | 17% | 7 / 6 / 0% | — | `.5591` | `.0653` |
| **`133/out86_tz`** | 19 | 1.000 | 0 | 317 | **84%** | **1.0** | **0.945** | **42.8** | 42.8 | 0.0% | **100%** | 0% | 0 / 0 / 0% | **`.397` (84.2%)** | **`.4722`** | **`.0597`** |
| `133/in86_tz_np` | 40 | 1.000 | 0 | 325 | 12% | 3.0 | 0.921 | 16.1 | 26.9 | 0.0% | 70% | 27% | 1 / 0 / 2% | `.586` (27.5%) | `.6692` | `.0286` |
| `133/f0_np_ex_clean` | 39 | 1.000 | 0 | 291 | 49% | 2.5 | 0.801 | 34.2 | 36.9 | 0.0% | 78% | 15% | 3 / 0 / 1% | `.702` (5.1%) | `.8040` | `.0173` |
| `133/f0_large_np` | 35 | 1.000 | 0 | 490 | 40% | 7.0 | 0.858 | 28.2 | 42.6 | 0.0% | 62% | 13% | 13 / 7 / 2% | `.525` (31.4%) | `.6198` | `.0535` |

**Ruled out:** `has_mist = 1.000` everywhere; `HEAVY_CAP`/`ROWS_CAP` hits = **0** across all 2,992 molecules; `out86_tz` has `formula_top1 = 1.000` (19/19), `100% [M+H]+`, `expl = 0.945` (higher than `novel_other` `0.915`), and `frg = 42.8` (higher than `novel_other` `35.8`).

**Verified root causes on `out86_tz` (n=19, MIST `.4722`, `bce .0597`):**

1. **Extreme structural novelty:** nearest training Tanimoto mean **`.397`** (median `.396`, **`84.2% < 0.50`**, `94.7% < 0.65`), vs `novel_other` `.586` (`11.0% < 0.50`) and `f0_np_ex_clean` `.702` (`5.1% < 0.50`).
2. **19× N-free `[M+H]+` domain shift:** `16/19` (84%) of `out86_tz` are N-free CHO terpenoids/polyketides (CASMI 2022) measured as `[M+H]+`, whereas only **`4.5%`** of `[M+H]+` units in `mist-annot-f0-64` (and `1%` of `novel_other`) are N-free. On `out86_tz`, the 3 N-containing molecules average `.570` MIST cosine vs **`.454`** on the 16 N-free CHO molecules (where `C_x H_y O_z` subformula tokens are heavily isomer-degenerate).
3. **Severe cosine-only overconfidence:** per-cohort Platt fits reveal a steep monotonic collapse in calibration with novelty:
   - `f0_np_ex_clean`: Platt `(0.709, -0.206)`, `fp>.9 = 2.4`, `fn<.01 = 5.6`, `cos .8040 -> .8073`, `bce .0173 -> .0150`
   - `in86_tz_np`: Platt `(0.647, -0.489)`, `fp>.9 = 2.2`, `fn<.01 = 9.3`, `cos .6692 -> .6776`, `bce .0286 -> .0245`
   - `f0_large_np`: Platt `(0.544, -0.679)`, `fp>.9 = 3.1`, `fn<.01 = 20.2`, `cos .6198 -> .6271`, `bce .0535 -> .0417`
   - **`out86_tz`**: Platt **`(0.439, -1.365)`**, `fp>.9 = 6.7` confident false bits, `fn<.01 = 21.6 / 45.2` (48% of true bits crushed below `0.01`), `falseM = 16.8`, `bce .0597 -> .0417`. Platt scaling alone lifts `out86_tz` MIST cosine **`.4722 -> .4916` (`+1.94 pts`)**!
4. **Single-spectrum mismatch:** `out86_tz` has `nSp = 1.0` (`mFrg = 42.8`), whereas `finetune_mist.py --merged 16` trains exclusively on merged multi-spectrum units (`novel_other` `nSp = 5.5`, `mFrg = 52.6`).

**Verified root causes on `novel_coconut/N_free` (n=375, MIST `.5618` vs `with_N` `.5966`, `−3.48 pts` despite `f1 = 95.2%` vs `84.3%`):**

1. **Adduct shift + sparse/poor fragmentation:** only `35% [M+H]+` (`36% [M-H]-`, `8% [M+Na]+`, `7% [M+NH4]+`, `5% [M-H2O+H]+`), dropping `expl` to `0.694` (`with_N 0.824`, `novel_other 0.915`) and halving `mFrg` to `27.0` (`35.6` / `52.6`) with `2.4%` zero-fragment molecules. Per-adduct breakdown inside `nc/N_free`: `[M+Na]+` `expl=0.529, frg=16.5`; `[M+K]+` `expl=0.522`; `[M+H]+` `expl=0.611, frg=17.0, zero_frg=14.7%` (across all 1,120 N-free `[M+H]+` holdout spectra, `21.6%` have zero fragments; `43.8%` of those have 0 peaks ≤ precursor+1 Da, and even at 100 ppm `74.0%` remain zero — genuine sparse fragmentation, not a ppm bug).
2. **Training starvation:** `is_np & n_free` is only `6.69%` of unweighted `mist-annot-f0-64`.

---

### 3. Ranked Overnight Experiment Plan (Local RTX 3090, 100% Fold-0 Clean)

All recommendations are **hypotheses grounded in the verified findings above**, avoid every closed idea in `docs/backlog/closed-ideas.md`, follow `AGENTS.md` (replace rather than stack overlapping components), and preserve 100% fold-0 cleanliness for downstream ranker and decoder training. Wait for the currently running `run-v3` chain (`outputs/experiments/fp-max/run-v3/`) to finish first so its `base` and `stage_b` numbers serve as the exact baseline.

| Rank | Run | GPU-h (3090) | Concrete recipe (replaces, does not overlap) | Expected gain (`novel_coconut` / `bench133` / `out86_tz` cos) | Kill / stop gate |
|---|---|---:|---|---|---|
| **1** | **Fresh Leak-Free NP/N-Free + BCE MIST (`mist-v2-np-bce`)** | **0.8–1.0 h** | Start fresh from `data/external/mist/mist_msg_aug.ckpt` on `mist-annot-f0-64` **with the 42 banned structures (818 spectra) dropped**. Moderate reweighting: `np_weight=2.5`, `n_free_factor=2.0`, `e180_weight=0.4` (~32% NP, ~25% N-free, ~30% e180 — avoids `np-fold0`'s 50% `non_coconut` starvation). Loss: `1.0 cosine + 0.25 soft Tanimoto + 0.5 BCE(floor=1e-30) + 0.4 iterative`, with `Mist.predicted()` computed in fp32. Stochastic merge size (30% single-spectrum + 70% merged-16) + `PEAK_DROP=0.20` + `weight_decay=1e-4`. Run `eval_fp_max.py` (strict bank) every pass for passes 4–10 (`~7 min/pass`), early stop on `novel_coconut + bench133`, then 0.5-pass cosine cooldown (`~3.5 min`). **Replaces `joint.pt` MIST.** | **MIST arm:** `+1.5 to +3.0 pts` on `novel_coconut`, `nc/N_free`, `out86_tz` (fixing Platt overconfidence `0.44–0.64 -> ~0.9`, N-free starvation, and single-scan shift) → **Union:** **`+0.8 to +1.5 pts`** (`+1.0 to +1.8 pts/GPU-h`). | Promote only if MIST `novel_coconut >= .595`, `out86_tz >= .490`, `bce <= .035`, and `novel_other >= .773`. |
| **2** | **Unshadowed Standalone FP-Max Encoder (`enc-v4`, `cos_gate=True`)** | **0.7–1.0 h** | Start from `joint.pt`, enable `BitFusion(cos_gate=True)` (`cos_scale`, `smooth_cos_scale` zero-init, **without** diff-kNN — directly fixes B1 where `w_knn` drifted up to `1.0283`). Train with `ENCODER_WEIGHT=1.0`, `BASE_WEIGHT=0.0` (drops frozen memorized MIST from Stage A → fixes B3 shadowing + **~2.5× faster**, `~4–5 min/epoch`), `OwnBitHead` hidden dropout `0.1` (leaving `varlen_attn` fast), `weight_decay=1e-2`, EMA (`0.998`), and optional light encoder peak aug (`10%` drop + σ=0.1 sqrt jitter with `spectrum_rows` masked to `int64.max` on augmented rows per Audit 2 Review 2). 6–8 epochs + 0.5-ep cooldown (`~40–50 min`). **Replaces `v3` Stage-A encoder.** | **Encoder arm:** `+1.0 to +2.0 pts` over `v3` `enc` (especially `hard_knn`, `out86_tz`, `mass_gt_500`) → **Union:** **`+0.4 to +0.8 pts`** (`+0.5 to +0.9 pts/GPU-h`). | Promote only if `enc` beats `v3` `enc` on both `novel_coconut/hard_knn` and `bench133`, and paired union beats `v3` `base`. |
| **3** | **5-Fold Cross-Fitted Stage B (`ContextGate` + `BitRefiner`) on Run 1 + Run 2** | **0.25 h** | Pair Run 1 MIST + Run 2 Encoder into `train_fp_max_stage_b.py` across the `29,714` clean fold-0 hold-out structures, **5-fold cross-fitted by metric-key block** (`~4.3 min` single cache build + `~10 min` for 5 B1+B2 folds). Let `ContextGate` exploit `expl`, `mFrg`, `cos_max`, and adduct shares; let `BitRefiner` exploit calibrated logits + `formula.log1p()` + radius-0/1 shares. **Replaces static `base` union.** | **Union:** **`+0.3 to +0.6 pts`** on top of Run 1 + Run 2 (`+1.2 to +2.4 pts/GPU-h`) while guaranteeing OOF predictions on all `29,714` hold-out structures. | Existing strict gate: strictly improves both `novel_coconut/hard_knn` and `bench133` cos over `base`. |
| **4 (opt.)** | **Isolated Architecture Upgrade (pick ONE only if Runs 1–3 clear gates)** | **0.8–1.0 h** | **4a (`cross_own=True` without diff-kNN on Run 2 recipe, ~45 min):** enables zero-init cross-spectrum `OwnBitHead` on `self.mixing` (`spectrum.values`) so multi-CE/multi-adduct peaks interact directly for FP bits (fixes B2, cleanly isolated from closed `diffknn`). **OR 4b (`Mist.with_cross_residuals()` on Run 1 recipe, ~55 min):** 43k-param depth mixers across MIST's 4 pair-attention layers (untested standalone). | `+0.2 to +0.5 pts` union cosine on multi-spectrum (`4a`) or deep fragment interaction (`4b`) slices. | Promote only if `>= +0.25 pts` on both `novel_coconut` and `bench133` with zero `novel_other` regression. |

#### Downstream Cleanliness Guarantee (Fold-0 Ranker & Decoder Safety)

| Component | Fold-0 hold-out structures | `bench-main` / `bench-ead-confirm` / `bench133` blocks | Downstream OOF safety for ranker & decoder |
|---|---:|---:|---|
| **Run 1 (`mist-v2-np-bce`)** | **0** (verified `mist-annot-f0-64`) | **0** (after dropping 42 banned structs / 818 spectra in `finetune_mist.py`) | **100% clean** — never sees any fold-0 hold-out or benchmark block. |
| **Run 2 (`enc-v4`)** | **0** (`leak_free` on `joint-annot-f0-64`, `remaining_overlap: 0`) | **0** (`40` structs / `809` spectra dropped; strict kNN bank excludes all `54,688` hold-out/banned structs) | **100% clean** — encoder weights and kNN bank never see fold-0 hold-out or benchmark blocks. |
| **Run 3 (5-fold cross-fitted Stage B)** | Fitted **out-of-fold** across 5 metric-key block folds of the `29,714` clean hold-out structures | **0** (`suite_block_overlap: 0`, `stage_a_block_overlap: 0`) | **100% OOF clean** — each fold-0 hold-out molecule's Stage-B prediction for ranker / OOF decoder training comes strictly from the fold that excluded its InChIKey block; eval suites & `bench133` are excluded from all 5 folds. |
