# FP-Max fold-0 pilot

Status (2026-12-09): v1 and v2 stopped after one epoch and archived; v3 (frozen MIST + encoder FP-Max Stage A, strictly out-of-sample Stage B) passed the smoke/profile gate and is running in `outputs/experiments/fp-max/run-v3/`.
Worktree `enveda-CASMI-fp-max`, branch `idea/fp-max-union`.

FP-Max fine-tunes the joint-definitive fold-0 encoder (formula chain and kNN memory included) for fingerprints only against frozen merged-64 MIST, with no decoder in the graph, and fits out-of-sample calibration and bit refinement in Stage B.

## v1 and v2 results (archived)

- **v1** (`outputs/experiments/fp-max/run-v1-archived/`, stopped after epoch 1): trained an in-sample `CalibratedUnionHead` alongside encoder + MIST. `enc` jumped +2.1–2.4 pts across every suite (`novel_coconut .5381 → .5592`, `novel_other .6585 → .6822`, `bench133 .5735 → .5978`) and fixed `blend` rose `.6043 → .6093`, but the union head collapsed (`.6034 → .5835`) because MIST is memorised on Stage-A molecules (`mist_scale .55 → 1.04`, `alpha .70 → .81`).
- **v2** (`outputs/experiments/fp-max/run-v2-archived/`, stopped after epoch 1, ~21 min/ep): froze Piece 1 (`base`) and trained a 1.49 M-param `CrossModalBridge` (`3e-4` LR) alongside encoder (`3e-5`) and MIST (`1e-5`, eval mode).
  - `enc` jumped across every slice: `novel_coconut .5382 → .5600` (+2.18), `hard_knn +2.14`, `N_free +2.40`, `novel_other +2.24`, `bench133 .5735 → .6005` (+2.70), `out86_tz .4580 → .4711` (+1.31), `f0_large_np +1.50`.
  - `base` jumped to `novel_coconut .6119` (+0.43), `novel_other .7802` (+0.55), `bench133 .6822` (+0.38).
  - Two failure modes: (1) `CrossModalBridge` memorised Stage A (`train/delta` exploded to 2.94 logits; `novel_other +1.12` but `novel_coconut -0.22`, `N_free -1.09`, `out86_tz -2.73`), and (2) fine-tuning `joint.pt`'s already-converged MIST in `.eval()` (zero dropout) with 4× NP weights overfit OOD identically in v1 and v2 (`out86_tz -1.99 / -1.80`, `f0_large_np -0.91 / -0.82`, `bce .0429 → .0449`).
  - v3 freezes `joint.pt`'s MIST in Stage A, drops the in-sample bridge, and selects on `base` (`novel_coconut` cosine).

## v3 design

- **Start**: `outputs/kaggle/joint-definitive-fold0/dataset/joint.pt` (`JointModel.load`). The denoiser and the diffusion are set to `None`. MIST stays frozen (`requires_grad_(False)`, `.eval()`, chunked under `torch.no_grad()` + `bf16` autocast, compiled with `Mist.compile(dynamic=True)`). MIST's prediction heads keep bf16 matmuls but take sigmoids and products in fp32.
- **Piece 1, frozen dual-space union** (`src/enveda_casmi/modular/fp_union.py`):
  `z_enc' = z_enc`, `z_mist' = .642 logit(clip(p_mist, 1e-4)) − .417` (Phase 0 out-of-fold Platt fit);
  `z_prob = logit((1 − α) σ(z_enc') + α σ(z_mist'))` (OR-like), `z_log = (1 − α) z_enc' + α z_mist'` (AND-like);
  `z_base = (1 − γ) z_prob + γ z_log` with α .60, γ .25.
- **Loss**: L_fp(p, y) = (1 − cos) + .25 (1 − soft Tanimoto) + .5 BCE (float32, from logits). Stage A minimises `1.0 L_fp(base) + .5 L_fp(encoder) + .1 formula NLL + retrieval`. Frozen MIST outputs are mixed by the live formula softmax so the formula head receives union gradients too.
- **Guards**: kNN bank dropout .25 a molecule; MIST modality dropout 15% (`z_base = z_enc'`); MIST fragment drop on 35% of molecules (after intensity augmentation, non-precursor tokens on the frozen MIST input zeroed at a rate drawn in `[.50, .85]`, so the encoder learns to cover MIST's misses from raw peaks); kNN memory rebuilt every epoch from the strict bank; abort on a non-finite loss or gradient norm.
- **Data**: `joint-annot-f0-64` rows; training rows whose metric key or raw-key block is banned (fold-0 hold-out, bench-main, bench-ead-confirm, the 133) dropped (`40` structures / `809` spectra dropped, `223,685` structures / `1,548,268` spectra kept, `remaining_overlap: 0`). Fresh per-structure draws each epoch (enveda-180 non-NP .25, COCONUT / np-examples 4, other 1; × 2.5 N-free, × 1.5 non-[M+H]+, × 1.5 mass > 450; clamped to `[.25, 10]`).
- **Stage A optimisation** (`scripts/adhoc/train_fp_max.py`): AdamW fused, lr 3e-5, decay 1e-4, bf16-mixed, clip 2; 300 warm-up steps, then constant for up to 8 epochs. Reads (`base`, `blend`, `enc`, `mist`) at step 0 and every epoch end on the strict bank; a new best `base` novel COCONUT cosine saves a full resumable `best.ckpt`, two reads without one stop the run. `--cooldown-from best.ckpt` branches a 0.5-epoch linear decay to zero into `final_cooldown.ckpt`. `export_joint.py` cannot take these checkpoints.
- **Stage B** (`scripts/adhoc/train_fp_max_stage_b.py`), strictly out of sample on the frozen Stage-A checkpoint:
  - Molecules: fold-0 hold-out `novel & ~massspecgym_train`, one per structure (most spectra), minus every structure whose metric-key or raw-key block overlaps the eval suites, bench-main, bench-ead-confirm or the 133 (`32,610 − 2,896 = 29,714` clean structures, 0 overlap with eval suites and Stage A asserted). 90/10 train / inner validation by metric-key block.
  - Cache: encoder and frozen MIST run once on the strict bank (`cache.npz`: `encoder_logits` float16; `mist`, `context`, `formula` float32; `truth` bool).
  - B1 `ContextGate`: four calibration scalars (from 1 / 0 / .642 / −.417) and a context MLP (17 → 32 GELU → α, γ, starting at .65 / .25; adduct shares unscaled in `[0, 1]`, continuous scalars standardised on B-train with floor .1 and clipped to `[−5, 5]`): `z_b1 = (1 − γ) z_prob + γ z_log`, encoder alone without MIST. AdamW 3e-3, batch 1,024.
  - B2 `BitRefiner`: B1's top-256 bits as tokens (bit embedding + calibrated encoder, MIST and B1 logits, radius-0/1 share from `outputs/experiments/mist/bit-radii/shares.npy`, bank marginal logit) plus a formula and a context token; 2 pre-norm transformer layers (width 256, 4 heads, dropout .2); zero-initialised residual on the top-256 logits. B1 frozen; AdamW 3e-4, decay 1e-2, batch 256.
  - Both minimise L_fp and keep the best inner-validation cosine (patience 4 / 3).
  - Selection: `eval_fp_max.py --stage-b` starts from `base` and promotes to `stage_b1` / `stage_b2` only if it strictly improves both `novel_coconut/hard_knn` and `bench133` cosine (`report.json` `winner`). Note: if Stage B is later used as input to train a downstream ranker or OOF decoder on fold-0 hold-out, cross-fit Stage B across the 5 inner folds (~5 min) to keep hold-out predictions out of sample.

## Evaluation harness

`scripts/adhoc/eval_fp_max.py` reads three suites, fed through the raw Kaggle spectrum path (`spectrum_features`).

- **Strict bank**: every fold-0 hold-out structure and every labelled structure whose metric key or raw-key block is a banned block is out of the kNN bank (`54,688` structures, `505,292` spectra of the exported bank masked; a trained checkpoint's bank is rebuilt without them via `bank_memory(..., held=excluded)`). Every suite molecule searches with `spectrum_structures = −2`.
- Fold-0 strictly novel COCONUT: `novel & ~massspecgym_train & coconut`, one molecule per structure (most spectra), 859. Slices: `with_N`, `N_free`, `hard_knn` (`nearest` < .65), `mass > 500`, `non-[M+H]+`.
- Fold-0 strictly novel non-COCONUT: 2,000 drawn with seed 20261209 (class-2 guardrail).
- The 133 zero-leak class-3 rows (`out86_tz` 19, `in86_tz_np` 40, `f0_np_ex_clean` 39, `f0_large_np` 35).

**End-count gate** (`decode_fp_max_bench.py`): frozen `decoder-inpaint-oof-cooldown` decoder (128 condition bits, graph-inpaint worktree first on `PYTHONPATH`) draws the gate's mixed-fold0 arm (32 flat + 32 retrieved-scaffold inpainting draws) for `blend`, `base`, `stage_b1`, `stage_b2`. CleavageRanker v2 reorders each arm's own top 25 under S117's gates. `--draws` ranks `eval_msgpt.py` outputs (`stage_fp_max_msgpt.py` stages the Stage-B winner).

## Phase 0 (strict bank)

`outputs/experiments/fp-max/phase0/` (`report.json`, `bench133.npz`, `decode/decode.json`, `baseline.json`). Static control: Platt a .642, b −.417, MIST weight .75, fitted on 2,837 non-133 rows.

| Arm | novel COCONUT cos ↑ | novel other cos ↑ | 133 cos ↑ | 133 exact hits ↑ | CRv2 rank-1 ↑ | CRv2 rank-1–3 ↑ | own-list MRR@25 after CRv2 ↑ |
|---|---|---|---|---|---|---|---|
| enc | .5382 | .6585 | .5729 | 30 | 11 | 20 | .117 |
| mist | .5814 | .7795 | .6676 | 47 | 31 | 38 | .266 |
| blend 0.5/0.5 | .6043 | .7764 | .6747 | 46 | 26 | 33 | .230 |
| static | .6049 | .7821 | .6814 | 47 | 31 | 36 | .259 |

## v3 smoke test and profile

Verified in `outputs/experiments/fp-max/v3-smoke/`:

- **Speed and memory** (160 steps with step-0 and step-160 reads): **`246.4 ms/step`** after warmup (`-59%` vs v2's `600.9 ms`), **`5.56 GiB`** peak VRAM, `45.4 s` strict-bank refresh, `20.8 s` suite read → **`~10.7 min/epoch`** (`2,335` steps).
- **Weights and leaks**: strict load from `joint.pt` (195 loaded, 362 skipped, 0 unmatched); 0 non-finite losses/gradients; after 160 steps `enc_changed = 108/111`, **`mist_changed = 0/84`**; Stage A `remaining_overlap: 0`; Stage B `29,714` clean structures (`suite_block_overlap: 0`, `stage_a_block_overlap: 0`).
- **160-step read**: `base` rose `novel_coconut .6076 → .6095` (`best.ckpt` saved), `bench133 .6784 → .6799`, `out86_tz .4990 → .5004`; `mist` stayed unchanged (`novel_coconut .5815 → .5813`, `bench133 .6671 → .6671`).
- **Stage B 500-row + `eval_fp_max.py`**: `4.3 s` encode (`~4.3 min` for 29.7k), B1 `bench133 .6815` / `f0_np_ex_clean .8051`, B2 `novel_other .7893` / `bench133 .6818` / `f0_np_ex_clean .8112`, `eval_fp_max.py` `88 s`, `ruff check` + `format` clean.

## Launch

`outputs/experiments/fp-max/chain-v3.sh`, detached:
`setsid nohup outputs/experiments/fp-max/chain-v3.sh > outputs/experiments/fp-max/chain-v3.out 2>&1 &`.
ETA: **`~1.1–2.0 h` total** (Stage A 3–8 epochs at `~10.7 min/epoch` = `0.5–1.4 h`, 0.5-epoch cooldown `~5.5 min`, Stage B 29,714 rows `~7 min`, `eval_fp_max.py` `~1.5 min`, 4-arm E-288 decode + CRv2 `~12 min`, E-289 MS-GPT + CRv2 `~5 min`).
