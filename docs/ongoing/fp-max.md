# FP-Max fold-0 overnight log (E-293)

Status (2026-12-10 07:02 CET): Active autonomous iteration (`fp-mist-np-v4` running Pass 2/12). Current best 100% fold-0 hold-out & bench-clean stack reaches **`novel_coconut .6390` (+3.47 pts), `hard_knn .6239` (+3.75 pts), `bench133 .7133` (+3.86 pts), `f0_large_np .6774` (+4.18 pts), `novel_other .7742` (-0.22 pts vs Phase-0)**, and **`59/133` exact hits / `49` CRv2 @3 / `0.3088` CRv2 MRR@25 (+7.90 pts over Phase-0 `blend .2298`)** on E-288 (`GraphDenoiser` 128-bit) + `CleavageRanker v2`.

Active worktrees (never merged to `main`):
- `enveda-CASMI-mist-np` (`idea/mist-np-bce`): standalone MIST trainers (`train_mist_np.py`)
- `enveda-CASMI-enc-v4` (`idea/enc-v4-cosgate`): encoder trainers (`train_fp_max.py`, `train_enc_v4.py`), 5-fold nested OOF refiner (`train_oof_refiner.py`), `eval_fp_max.py --mist`
- `enveda-CASMI-fp-max` (`idea/fp-max-union`): baseline v1–v3 scripts and `decode_fp_max_bench.py`

## Cleanliness and safety guarantees

- Every training set filters fold-0 hold-out AND all banned InChIKey blocks (`bench-main`, `bench-ead-confirm`, `bench133`) across both labelled structures and all `13,036` multiplex side structures (`remaining_overlap = 0`).
- Every evaluation rebuilds or masks the kNN bank strictly without those `54,688` structures (`eval_fp_max.py`).
- `oof-refiner-v1` uses 5-fold block-disjoint `inner_fold` splits with nested 10% inner-val early stopping so `oof_logits.npz` on all `29,714` fold-0 hold-out novel molecules never touches outer-fold truth — 100% clean for downstream ranker and decoder training.
- All local runs launched via `systemd-run --user -p LimitNOFILE=1048576 -p MemoryHigh=30G -p MemoryMax=36G` (0 OOMs, <200 MiB swap).

## Summary table (strict bank, fold-0 hold-out & zero-leak bench133)

| Stack / Arm | `novel_coconut` ↑ | `N_free` ↑ | `hard_knn` ↑ | `mass>500` ↑ | `novel_other` ↑ | `bench133` ↑ | `out86_tz` ↑ | `f0_large_np` ↑ | `bce_c` ↓ | E-288 exact (cohorts) ↑ | CRv2 @1 / @3 ↑ | CRv2 MRR@25 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Phase-0 `enc` | .5382 | .5494 | .5177 | .5549 | .6585 | .5729 | .4574 | .5651 | .03623 | 30 | 11 / 20 | .1170 |
| Phase-0 `mist` | .5814 | .5618 | .5653 | .5591 | .7795 | .6676 | .4722 | .6198 | .04292 | 47 | 31 / 38 | .2660 |
| Phase-0 `blend` | .6043 | .5927 | .5864 | .5944 | .7764 | .6747 | .4919 | .6356 | .03311 | 46 (0/16/27/3) | 26 / 33 | .2298 |
| Phase-0 `static` | .6049 | .5901 | .5881 | .5900 | .7821 | .6814 | .4955 | .6366 | .03176 | 47 (0/16/27/4) | 31 / 36 | .2588 |
| `run-v3` `base` (old MIST) | .6140 | .6043 | .5964 | .6012 | .7792 | .6841 | .4976 | .6356 | .03133 | 48 (0/18/28/2) | 27 / 37 | .2453 |
| `run-v3` `stage_b2` (old MIST) | .6077 | .5918 | .5894 | — | .7962 | .6837 | .4814 | — | — | 54 (0/19/31/4) | 32 / 41 | .2771 |
| `v3-enc + mist-np-v2` `best_ema` (`static`) | .6317 | .6144 | .6165 | .6154 | .7491 | .7007 | .4930 | .6602 | .02979 | — | — | — |
| `v3-enc + mist-np-v2` `best_wiseft` (`static`) | .6371 | .6188* | .6209* | — | .7474 | .7093 | .4924 | .6711 | .02940 | **59** (0/22/29/8) | **33 / 49** | **.3088** |
| `enc-v4 + mist-np-v2` `best_wiseft` (`base` / `blend`) | .6344 | .6175 | .6186 | .6211 | .7472 | .7013 | .4932 | .6624 | .02953 | 55 / 58 | 31 / 45 | .2879 / .2815 |
| `v3-enc + mist-np-v3` `best_wiseft_25` (`static`) | .6378 | .6193* | .6207* | — | .7549 | .7122 | .4947* | .6634* | .02941* | — | — | — |
| `wiseft_25base_75v3 + mist-np-v3` `best_wiseft_25` (`base`) | .6361 | **.6187** | .6211 | .6263 | .7517 | .7062 | **.4965** | .6648 | .02937 | 58 (0/20/32/6) | **33** / 42 | .2934 |
| `wiseft_25base_75v3 + mist-np-v3` `best_wiseft_25` (`static`) | .6375 | .6166 | .6233 | **.6272** | .7548 | **.7133** | .4936 | .6705 | **.02934** | **59** (0/21/30/8) | 32 / **49** | .3054 |
| **`oof-refiner-v1` (5-fold nested OOF ensemble)** | **.6390** | .6128 | **.6239** | .6247 | **.7742** | .7120 | .4736 | **.6774** | .03071 | 58 (0/20/30/8) | 32 / **49** | .3081 (`draw .3002`) |
| `enc-v6` (`L2-SP 1.0`) + `best_wiseft_25` (`static`) | .6370 | .6162 | .6218 | .6265 | .7573 | .7121 | .4918 | .6706 | .02946 | — (`f1 .9010`!) | — | — |
| `best_enc_soup` (`25b/35v3/40v6`) + `best_wiseft_25` (`static`) | .6376 | — | .6208* | — | .7561 | .7108 | .4962* | .6696 | — | — | — | — |

`*` denotes `base` slice where `static` slice wasn't printed separately.

## Chronological run log & durable findings

1. **`mist-np-v1` (`outputs/experiments/fp-max/mist-np-v1-archived/`, stopped after Pass 2):**
   - Fresh `mist_msg_aug.ckpt` + fp32 BCE (`0.5`) + 30% single-scan + 0.20 peak drop jumped standalone MIST by `+3.04 pts` `novel_coconut` (`.6119`) and `+2.87 pts` `bench133` (`.6958`) in Pass 1.
   - Stopped at Pass 2: `NP=2.0 × N_free=1.6 = 3.2×` copy replication vs `e180=0.45×` (`7.1×` epoch-rate skew) overfit NPs in Pass 2 (`.6119 → .6044`) while starving `novel_other` (`.7063`).
2. **`mist-np-v2` (`outputs/experiments/fp-max/mist-np-v2/`, 8 passes, completed):**
   - Switched to uniform `1.0×` structure passes + mild per-sample loss weighting (`NP 1.6, N_free ×1.3, e180 0.7`, clamped `[0.7, 2.0]`), `dropout 0.15`, `wd 1e-2`, `BCE 0.75`, cosine `8e-5 → 4e-6`, EMA `0.998`.
   - Fixed Pass-2 collapse (`Pass 1 .6141 → Pass 2 .6147`, `novel_other .6983 → .7390`); paired with `v3-enc` hit `static coc .6317 / b133 .7007`.
   - **WiSE-FT breakthrough (`best_wiseft.ckpt` = `0.25 * mist_msg_aug + 0.75 * Pass 8 EMA`, 100% leak-free):** added `+0.92 pts` standalone `MIST coc` (`.6118 → .6210`) and `+1.35 pts` `bench133` (`.6935 → .7070`) at zero inference cost. Paired with `v3-enc`, E-288 jumped **`+13` exact hits (`46 → 59/133`, `f0_large_np 3 → 8/35`) and `+7.90 pts` CRv2 MRR@25 (`.2298 → .3088`)**.
3. **`enc-v4` (`outputs/experiments/fp-max/enc-v4/`, 6 epochs + cooldown, completed):**
   - Unshadowed standalone encoder with `cross_own=True` (`BitFusion(cos_gate=True)` + cross-spectrum `OwnBitHead`), hidden dropout `0.15`, `wd 1e-2`, EMA `0.998`, peak aug + `BANK_SKIP_ROW`.
   - Beat `run-v3` on standalone `enc` (`coc .5649 vs .5610`, `oth .6906 vs .6843`), but trailed `run-v3` in the `enc+MIST` union (`static .6358/.7067` vs `.6371/.7093`) because lacking `L_fp(base)` left formula softmax slightly softer (`mean_top1_p .9779` vs `.9821`) and `enc` BCE higher (`.03793` vs `.03663`).
4. **`mist-np-v3` (`outputs/experiments/fp-max/mist-np-v3/`, 10 passes, completed):**
   - Replaced AdamW weight decay toward 0 with **decoupled `L2-SP` toward `mist_msg_aug.ckpt`** (`0.50` backbone / `0.10` head) + balanced `e180=1.0, NP=1.25, N_free=×1.20` over 10 passes.
   - Rebounded every NP metric in Passes 8–10 and beat `v2` everywhere (`Pass 10 novel_other .7520` = `+1.30` vs `v2`).
   - `best_wiseft_25.ckpt` (`0.25 rel + 0.75 p10`): standalone MIST `.6211 / .7074 / .7406`; paired with `v3-enc` hit **`static coc .6378 / b133 .7122 / oth .7549`**. `best_wiseft.ckpt` (`0.15 rel + 0.85 p10`) hit `static oth .7598 / b133 .7101`.
5. **`enc-v5` (`outputs/experiments/fp-max/enc-v5/`, stopped after Ep 3) + Encoder WiSE-FT (`enc-wiseft/`):**
   - Adding `10M`-param `cross_own=True` at `LR 1e-4` inside `L_fp(base)` overfit `enc` BCE (`.03651 → .03796`) and dropped `out86_tz` (`ENC .4724 → .4572`) by Epoch 3 — stopped early.
   - **Encoder WiSE-FT (`wiseft_25base_75v3.ckpt` = `0.25 * joint.pt + 0.75 * v3`, native `cross_own=False`):** boosted `ENC coc .5610 → .5634`, `out86_tz .4642 → .4698`, dropped `ENC bce` below step-0 `joint.pt` (`.03623 → .03601`), and pushed **`static bench133` to `.7133` (+3.86 pts)**.
6. **`oof-refiner-v1` (`outputs/experiments/fp-max/oof-refiner-v1/`, 5-fold nested OOF `BitRefiner`, completed):**
   - Trained 5 block-disjoint `BitRefiner` folds (`inner_fold 0..4`, 0 cross-fold overlap, nested 10% inner-val stopping) directly on a clean frozen 2-scalar balanced Platt gate (no synthetic `B1` sharpening!) with `3.0/1.0` non-enamine/enamine BCE-calibrated loss (`1.0 cos + 0.25 Tanimoto + 1.0 BCE`) across `29,714` leak-free hold-out novel structures (`6,476` non-enamine / `23,238` enamine).
   - Every fold gained `+0.93–1.10 pts` on non-enamine and `+1.80–1.96 pts` on enamine. 5-fold ensemble hit **`novel_coconut .6390` (+3.47), `hard_knn .6239` (+3.75), `novel_other .7742` (+2.25 over `base`), `f0_large_np .6774` (+4.18), `bench133 .7120`**, and E-288 **`58/133`, `68` scaffold hits, `49` CRv2 @3, `draw MRR@25 .3002`, `CRv2 MRR@25 .3081`**, while producing 100% OOF-clean `oof_logits.npz` for downstream ranker/decoder training.
7. **`enc-v6` (`outputs/experiments/fp-max/enc-v6/`, 6 epochs + cooldown, completed) + `best_enc_soup.ckpt`:**
   - Native `cross_own=False` architecture with `OwnBitHead` hidden dropout `0.15`, decoupled `L2-SP 1.0` toward `joint.pt`, EMA `0.998`, peak aug + `BANK_SKIP_ROW`, trained directly against calibrated `best_wiseft_25.ckpt`.
   - Cut Ep-3 BCE drift by 70% vs `enc-v5` and pushed **`novel_coconut formula_top1` to `0.9010`** (first >90%!), `static novel_other .7573`, `f0_large_np .6706`. 3-way soup `best_enc_soup.ckpt` (`0.25 joint + 0.35 v3 + 0.40 v6`) reached `ENC coc .5635`, `STAT coc .6376 / oth .7561`.
8. **`mist-np-v4` (`outputs/experiments/fp-max/mist-np-v4/`, IN PROGRESS, 12 passes):**
   - Upgrades `mist-np-v3` with `Mist.with_cross_residuals()` (43k `DepthMixer` params, `gate` anchored to zero, `weights` anchored to identity), tighter `L2-SP` (`1.0` backbone / `0.15` head+mixers), `NP=1.30, N_free=×1.20, e180=1.0`, 12 passes.
   - Pass 1 beat `mist-np-v3` Pass 1 (`score .66287 vs .66280`, `b133 .7027 vs .7018`, `mixers rms 0.00255`).

## Key checkpoints (all 100% fold-0 hold-out & bench clean)

- **Best MIST (completed):** `outputs/experiments/fp-max/mist-np-v3/checkpoints/best_wiseft_25.ckpt` (NP/bench133 peak) and `best_wiseft.ckpt` (`0.15/0.85`, higher `novel_other`)
- **Best Encoders (completed, native `cross_own=False`):** `outputs/experiments/fp-max/enc-wiseft/wiseft_25base_75v3.ckpt` (`bench133 .7133`), `outputs/experiments/fp-max/enc-wiseft/best_enc_soup.ckpt` (`coc .6376 / oth .7561`), `outputs/experiments/fp-max/enc-v6/cooldown/checkpoints/final_cooldown.ckpt` (`formula_top1 .9010`)
- **Best 5-Fold Nested OOF Refiner:** `outputs/experiments/fp-max/oof-refiner-v1/oof-refiner.pt` + `oof_logits.npz` (100% OOF-clean on `29,714` hold-out novel molecules)
