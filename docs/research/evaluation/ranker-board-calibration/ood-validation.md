# One-model ranker OOD validation and board calibration (2026-11-27)

**Status, 2026-11-27.** Current canonical validation guide for the one-model ranker. Supersedes the 2026-11-26 3-gate rule in [fold0-and-e180-history.md](fold0-and-e180-history.md) after `s62` (`.422`), `s63` (`.441`), `s66` (`.405`), `s67` (`.416`), and `ls002` falsified raw-scale and `e180`-only gates. All leaderboard scores below come from [submissions.yaml](../../../validation/submissions.yaml); dataset provenance, scoring commands, and code traps live in [engineering-and-repro.md](engineering-and-repro.md).

## Actionable 2-stage validation procedure

Evaluating a one-model ranker (or an upstream encoder / joint / retrieval / de novo change feeding it) requires **two sequential stages** on external OOD suites (`bench-multims2` MultiMS2 CID + `bench-ext` = `reframe-timstof` + `casmi2022` + `massbank-2026-np`). Run post-hoc over saved `checkpoints/epoch-<n>.ckpt` files (1–2 min GPU; zero training-loop edits).

1. **Stage A — Upstream OOD recall gate (mandatory whenever encoder, joint, retrieval, or de novo changes):**
   - Check `W1_Hit@100` (and `W0_MRR`) on `reframe-timstof` (503 Bruker timsTOF molecules), `casmi2022` (170), `massbank-2026-np` (131), and MultiMS2 CID (741).
   - **Rule:** Reject immediately if `reframe-timstof` `W1_Hit@100` or `W0_MRR` drops materially below the `roles` baseline (`s53`: `96.29%` W1-eligible / `67.00%` all-mol Hit@100, `0.9692` W0 MRR). Stage B calibration pillars cannot detect an upstream recall collapse (e.g., `s61` `e2e-dca` `.406` LB lost `−28.57 pp` W1-eligible timsTOF Hit@100).
2. **Stage B — Temperature-invariant non-MRR calibration composite (4 forward passes: `normal`, `rolled_true`, `nopred`, `nopriors`):**
   - Compute zero-weight equal-average sign-aligned z-scores across `bench-multims2` + `bench-ext` against the 13-model MM2+EXT reference cohort (`s53`, `s41`, `s63`, `s42`, `s50`, `s60`, `s56`, `s62`, `s58`, `s67`, `s59`, `s61`, `s57`; use the 12-model cohort excluding `s61` for same-encoder `4P` and EAD checks):
     - **Cross-pack / cross-encoder comparison:** use the **pack-independent 3-pillar composite (`3P` or `3P_zt1`)** = equal average of signed z-scores `(-P1_tr, -P2 [or -P2b], +P3)` because `P4` shifts across de novo packs.
     - **Same-pack ranker comparison:** use **`4P` / `4P_zt1`** = `(-P1_tr, -P2 [or -P2b], +P3, +P4)` (strongest ordering inside `n=12` and `Modern-9`).
   - **Decision rule:** Require the candidate to beat or match `s53` (`3P_ME(13) = +0.5155`, `4P_ME(13) = +0.5190`) without failing any guardrail below.
3. **Anti-Goodhart guardrails and hold-out discipline:**
   - **Never optimize `P1` or `P2` directly** as training losses or unconstrained selection targets: random noise drives `P1` to zero, and inflating W0 spectral weights or shrinking W1 dispersion games `P2` without ranking skill.
   - **Pair with accuracy / `P3` tie-breakers and OOD MRR floor:** require positive `P3` (`W1_dPred_MRR` — the ranker must actually use predicted peaks) and no collapse in OOD `W1_MRR` or `W0_MRR` (blocks undertrained checkpoints like `s62` ep2 `.422`, which beat `s53` on `e180` OOD NLL `1.806` yet dropped `−.027` LB and had the lowest `P3` on both MM2 `+0.0071` and EXT `+0.0689` among `roles` runs except `s57`).
   - **Keep MultiMS2 EAD (`bench-ead`, 573 mols) strictly held out** during iteration and hyperparameter tuning. Because EAD uses different fragmentation physics (12/16/24 eV electron-activated dissociation vs 20/40/60 eV CID), reserve it as a final zero-tuning confirmation check before submitting. Never leak any external benchmark spectra into training or kNN banks.

## Why standard local MRR and `test.parquet` fail

- **`fold0/holdout` MRR anti-correlates with Public LB:** across all 16 real submissions with saved `scores-fold0.parquet` (`s65` `.455` through `s47` `.402`), `W0_MRR` (`ρ = −0.3870`, `r = −0.480`), `W1_MRR` (`ρ = −0.2075`, `r = −0.206`), and `W2_MRR` (`ρ = −0.0780`) are all negative; on `truly_clean` board-like (`s41–s59`), `ρ = −0.733` ([fold0-and-e180-history.md](fold0-and-e180-history.md#why-pure-mrr-fails)).
- **Standard OOD `W1_MRR` also fails / anti-correlates among same-pack rankers:** on Combined `MM2+EXT` (`n=12`), `W1_MRR` correlates **negatively** with LB (`ρ = −0.4764`, `r = −0.549`; `Modern-9`: `ρ = −0.5356`, `avg_raw ρ = −0.7113`, `p = 0.032`; `EAD n=12`: `ρ = −0.3292`). Over-trained or shortcut-heavy rankers (`s56`, `s57`, `s59`, `s67`) score as high or higher on OOD `W1_MRR` (`s57` EXT `0.7428` vs `s53` `0.7145`) by leaning harder on in-distribution priors and query-spectrum shortcuts that break on the hidden timsTOF natural-product distribution.
- **`data/raw/test.parquet` is NOT the hidden test set:** it holds 400 synthetic `train.parquet` (`enveda-180`) molecules (1,213 spectra) swapped out at Kaggle rerun ([competition.md](../../../metadata/competition.md)). Never gate rankers on `visible ≥ 0.99`: the top two rankers score `.827` (`s65`, `.455` LB) and `.830` (`s53`, `.449` LB) visible, whereas `s56/s57/s59/s60/s66/s67` hit `.996–1.000` visible while falling to `.405–.426` LB.

## Pillar definitions and temperature invariance

All score parquets have zero score ties with truth (`max_ties = 0` across all suites and models). Within-list `sd` uses `ddof=0` (sensitivity check on Combined `MM2+EXT` `n=12/13`: `ddof=0` vs `ddof=1` gives identical `ρ` to 4 decimals and `|Δr| ≤ 0.0001`). World eligibility is identical across all models in a suite: `W1` and `W2` score **exact** `massspecgym_train == False` molecules (MM2 `358`, EXT `627`, EAD `280`), while `W0` scores bank-present molecules (`structure ≥ 0` with a valid W0 list: MM2 `333`, EXT `550`, EAD `317`). Scaling MRR by world-eligible `w_n` vs all-suite `n_total` leaves all correlations identical.

| Pillar | Metric | Exact definition | Direction | What it measures |
|---|---|---|---:|---|
| **P1** | `W2_rolled_true_MRR` | MRR on `*-rolled_true.parquet` (`world == 2`, `rolled=True`). Reported over truth-present mols (`P1_tr`: MM2 `41`/`54`/`37`, EXT `269`/`334`, EAD `8`/`14` by pack) and all mols (`P1_all`). | **Lower ↓** (`-z`) | Prior/metadata memorization when query spectra are mismatched (on `structure ≥ 0`) or list scalars are zeroed (`structure == -1`; see [partners.npy caveat](engineering-and-repro.md#verified-code-and-gpu-engineering-traps)). |
| **P2** | `W0mW1_zm12` | `mean_mol((s1 − s2)/sd \| W0) − mean_mol((s1 − s2)/sd \| W1)` on `normal` (`n ≥ 2, sd > 0`, unpaired world means; `s1, s2` = top-1, top-2 scores). | **Lower ↓** (`-z`) | Relative W0-vs-W1 top-gap over-sharpening (library-match / shortcut inflation on Class 1 vs open Class 2). |
| **P2b** | `W0mW1_ztop1` | `mean_mol((s1 − mu)/sd \| W0) − mean_mol((s1 − mu)/sd \| W1)` on `normal`. | **Lower ↓** (`-z`) | Alternative scale-free W0-vs-W1 peak-z sharpness; stronger on fold 0 and EAD. |
| **P3** | `W1_dPred_MRR` | `W1_MRR(normal) − W1_MRR(nopred)` (`drop=["predicted"]`). | **Higher ↑** (`+z`) | Genuine reliance on GLACIER forward-predicted fragment peaks in Class 2. |
| **P3b** | `W1_nopred_Top1` | Top-1 accuracy on `*-nopred.parquet` (`world == 1`). | **Lower ↓** (`-z`) | How much the ranker coasts on priors/encoder alone without predicted peaks (especially clean on EAD). |
| **P4** | `W1_np_novoZGap` | `mean_mol(mean(z \| novo) − mean(z \| ~novo))` on `*-nopriors.parquet` (`world == 1`), `z = (score − mu)/sd` within molecule, over mols with both `novo` and `~novo` candidates (MM2 `358`, EXT `622`, EAD `280` on `roles`). | **Higher ↑** (`+z`) | Spectral preference for de novo structures without priors. **Pack-dependent**: shifts when de novo generator changes. |

**Composite construction:** `z_then_avg` (primary) z-scores each `(suite, pillar)` across evaluated models, applies the sign `(-P1_tr, -P2 [or -P2b], +P3 [or -P3b], +P4)`, and averages equally with zero fitted weights; `avg_raw_then_z` averages raw pillar values across suites before z-scoring.

**Why temperature invariance is mandatory (`ls002` verification on fold 0, 13,309 mols):** `fold0-v14-priors-ls002-e4` (`label_smoothing=0.02`, 4e cosine) shrinks raw `W0_range` from `22.402` (`s53`) to **`8.438`** (**−62.3%**, `0.377×`) and `W1_range` from `23.399` to **`8.438`** (**−63.9%**, `0.361×`), completely breaking raw range/margin gates. Meanwhile, temperature-invariant metrics remain stable: `P2_zm12 = -0.0594` (`s53` `-0.0188`, `s53_repro` `+0.0244`), `P2b_ztop1 = -0.1870` (`s53` `-0.2129`, `s53_repro` `-0.1861`), `P1_tr = 0.0366` (`s53` `0.0372`), and `W1_MRR = 0.6886` (`s53` `0.6903`).

## Verified evidence across OOD suites and fold 0

**Evaluated cohorts (exact `submissions.yaml` Public LB):**
- **`n=12` (MM2, EXT, EAD):** `s53 (.449)`, `s41 (.442)`, `s63 (.441)`, `s42 (.440)`, `s50 (.432)`, `s60 (.426)`, `s56 (.426)`, `s62 (.422)`, `s58 (.421)`, `s67 (.416)`, `s59 (.414)`, `s57 (.405)` (65 non-tied LB pairs; only tie is `s56 = s60 = .426`).
- **`n=13` (MM2, EXT):** adds `s61 (.406, e2e-dca)` (77 non-tied LB pairs; note `s57 .405 < s61 .406`). `s61` has no EAD pack.
- **`Modern-9`:** `s53, s63, s60, s56, s62, s58, s67, s59, s57` (35 non-tied LB pairs; all recent priors-on runs).
- **Exclusions:** `s65 (.455)` is excluded from OOD `n=12/13` because its `/tmp/bench-{multims2,ext}/scores/s65-*` files are bit-identical copies (`max abs diff = 0.0`) of `s53-*` on `roles` (missing `rolled_true`), not the zero-shot-deriv pack shipped on Kaggle. Unsubmitted `v3ctrl` (`v3-s53-control-e4`) is diagnostic-only and excluded from all LB correlations.

### Single-metric correlations across suites (`ρ (p)`, `r`)

| Metric | MM2 `n=12` | MM2 `n=13` | EXT `n=12` | EXT `n=13` | Comb MM2+EXT `n=12` (`z_avg`) | Comb MM2+EXT `n=13` (`z_avg`) | Modern-9 `n=9` (`z_avg`) | EAD `n=12` | 3-Suite `n=12` (`z_avg`) |
|---|---|---|---|---|---|---|---|---|---|
| `W0_MRR` | `+0.0806` (.80) `r=+.116` | `+0.1981` (.52) | `+0.2102` (.51) | `+0.3686` (.22) | `+0.1016` (.75) `r=+.213` | `+0.2393` (.43) | `−0.3264` (.39) | `−0.2032` (.53) | `−0.0806` (.80) |
| `W1_MRR` | `−0.0490` (.88) `r=−.143` | `+0.1651` (.59) | `−0.4343` (.16) `r=−.566` | `−0.1926` (.53) | **`−0.4764`** (.12) `r=−.549` | `+0.0605` (.84) | **`−0.5356`** (.14; avg `−0.7113` p=.032) | `−0.3292` (.30) | `−0.4588` (.13) |
| `W1_Hit@100` | `0.0000` (1.0) | `+0.0386` (.90) | `−0.2450` (.44) | `+0.0800` (.80) `r=+.426` | `−0.2073` (.52) | `+0.1060` (.73) | `−0.0115` (.98) | `+0.2073` (.52) | `−0.2073` (.52) |
| `W2_MRR` | `−0.1716` (.59) | `−0.1018` (.74) | `+0.0140` (.97) | `−0.0578` (.85) | `−0.1086` (.74) | `−0.1100` (.72) | `+0.4435` (.23) | `−0.2172` (.50) | `−0.0666` (.84) |
| `W0_range` | `−0.5709` (.053) | `−0.4457` (.13) | `−0.5990` (.040) | `−0.4319` (.14) | `−0.5569` (.060) | `−0.4732` (.10) | `−0.5941` (.092) | `−0.5464` (.066) | `−0.5569` (.060) |
| **P1 `W2_rt_MRR` (truth)** | **`−0.6130`** (.034) `r=−.487` | **`−0.6465`** (.017) `r=−.581` | **`−0.7075`** (.010) `r=−.680` | **`−0.6080`** (.028) `r=−.589` | **`−0.6515`** (.022) `r=−.625` | **`−0.6658`** (.013) `r=−.645` | `−0.5858` (.097) `r=−.525` | `−0.3608` (.25) `r=−.214` | **`−0.6130`** (.034) `r=−.522` |
| **P1 `W2_rt_MRR` (all)** | **`−0.6060`** (.037) `r=−.506` | **`−0.6135`** (.026) `r=−.563` | **`−0.7461`** (.0053) `r=−.706` | **`−0.6080`** (.028) `r=−.603` | **`−0.7145`** (.0090; avg `−0.7951` p=.002) | **`−0.6685`** (.0125) | `−0.6527` (.057) | `−0.3783` (.23) | **`−0.6305`** (.028; avg `−0.7881`) |
| **P2 `W0mW1_zm12`** | `−0.3818` (.22) `r=−.365` | `−0.3714` (.21) `r=−.351` | **`−0.6725`** (.017) `r=−.578` | **`−0.6492`** (.016) `r=−.495` | `−0.4974` (.100; avg `−0.5674`) | `−0.4842` (.094; avg `−0.5612`) | `−0.2845` (.46) | `−0.3328` (.29) `r=−.375` | **`−0.5779`** (.049) `r=−.503` |
| **P2b `W0mW1_ztop1`** | `−0.5394` (.070) `r=−.607` | `−0.5172` (.070) `r=−.574` | `−0.4133` (.18) `r=−.435` | `−0.4759` (.10) `r=−.380` | `−0.5744` (.051) `r=−.610` | **`−0.5722`** (.041) `r=−.559` | `−0.4017` (.28) `r=−.516` | `−0.4974` (.100) `r=−.479` | **`−0.6270`** (.029) `r=−.603` |
| **P3 `W1_dPred_MRR`** | `+0.3187` (.31) `r=+.427` | `+0.3989` (.18) `r=+.434` | `+0.5674` (.054) `r=+.696` | `+0.2971` (.32) `r=+.134` | `+0.4799` (.11) `r=+.590` | `+0.2283` (.45) `r=+.330` | `+0.5439` (.13) `r=+.659` | `+0.2697` (.40) `r=+.196` | `+0.4694` (.12) `r=+.516` |
| **P3b `W1_nopred_Top1`** | `−0.5331` (.074) `r=−.528` | `−0.2508` (.41) | **`−0.6292`** (.028) `r=−.731` | `−0.3448` (.25) | **`−0.7474`** (.0052) `r=−.841` | `−0.3719` (.21) | `−0.6025` (.086) `r=−.822` | `−0.5548` (.061) `r=−.628` | **`−0.6526`** (.021) `r=−.833` |
| **P4 `W1_np_novoZGap`** | **`+0.5849`** (.046) `r=+.676` | `+0.2834` (.35) `r=+.241` | `+0.5324` (.075) `r=+.471` | `+0.5007` (.081) `r=+.449` | `+0.5289` (.077) `r=+.587` | `+0.3549` (.23) `r=+.375` | `+0.3766` (.32) `r=+.432` | **`+0.7180`** (.0085) `r=+.704` | **`+0.5990`** (.040) `r=+.640` |

**100% sign consistency across all 3 suites AND all 3 `bench-ext` sub-libraries (`n=12` / `n=13`):**
- `reframe-timstof` (503 Bruker timsTOF): `W1_MRR` `−0.102 / +0.080`, `P1_tr` **`−0.771 / −0.608`**, `P2` **`−0.620 / −0.638`**, `P2b` `−0.399 / −0.465`, `P3` `+0.280 / +0.072`, `P4` **`+0.662 / +0.619`** → `3P` **`+0.9562`** (`p=1.18e-6`, PW `93.8%`) / `+0.6217` (`p=.023`); `4P` **`+0.9352`** (`p=8.06e-6`, PW `90.8%`) / `+0.5832` (`p=.036`).
- `casmi2022` (170 Orbitrap): `W1_MRR` `−0.343 / −0.184`, `P1_tr` **`−0.623 / −0.638`**, `P2` **`−0.588 / −0.597`**, `P2b` `−0.427 / −0.338`, `P3` `+0.067 / +0.127`, `P4` `+0.214 / +0.234` → `3P` `+0.5639` (`p=.056`) / `+0.6300` (`p=.021`); `4P` `+0.5569` / `+0.5062`.
- `massbank-2026-np` (131 QFT/QTOF NPs, no W0 so `P2=NaN`): `W1_MRR` `−0.581 / −0.649`, `P1_tr` `−0.393 / −0.474`, `P3` **`+0.673 / +0.583`**, `P3b` `−0.646 / −0.658`, `P4` `+0.025 / +0.028` → `2P(-P1,+P3)` **`+0.6025`** (`p=.038`) / `+0.5805` (`p=.038`); `3P(-P1,+P3,+P4)` `+0.5674` / `+0.5254`.

### Zero-weight equal-average sign-aligned composites (`z_then_avg`; `avg_raw_then_z` in parens)

| Evaluation Set | `4P (-P1t,-P2,+P3,+P4)` | `4P_zt1 (-P1t,-P2b,+P3,+P4)` | `3P (-P1t,-P2,+P3)` (pack-indep) | `3P_zt1 (-P1t,-P2b,+P3)` (pack-indep) | `3P_EAD (-P1t,-P2b,-P3b)` |
|---|---|---|---|---|---|
| **MM2 alone (`n=12`)** | `ρ=+0.8056` (`1.56e-3`), `r=+.8090`, `τ=+.626`, PW `81.5%` (53/65) | `ρ=+0.7776` (`2.91e-3`), `r=+.8264`, `τ=+.565`, PW `78.5%` (51/65) | `ρ=+0.6970` (`1.18e-2`), `r=+.6691`, `τ=+.473`, PW `73.8%` (48/65) | `ρ=+0.7356` (`6.40e-3`), `r=+.7311`, `τ=+.504`, PW `75.4%` (49/65) | `ρ=+0.6445` (`2.37e-2`), `r=+.6892`, `τ=+.443`, PW `72.3%` (47/65) |
| **MM2 alone (`n=13`)** | `ρ=+0.7510` (`3.09e-3`), `r=+.7257`, `τ=+.555`, PW `77.9%` (60/77) | `ρ=+0.7565` (`2.76e-3`), `r=+.7477`, `τ=+.529`, PW `76.6%` (59/77) | `ρ=+0.7125` (`6.27e-3`), `r=+.7083`, `τ=+.477`, PW `74.0%` (57/77) | `ρ=+0.7648` (`2.32e-3`), `r=+.7600`, `τ=+.555`, PW `77.9%` (60/77) | `ρ=+0.5887` (`3.43e-2`), `r=+.6236`, `τ=+.374`, PW `68.8%` (53/77) |
| **EXT alone (`n=12`)** | `ρ=+0.8511` (`4.46e-4`), `r=+.8484`, `τ=+.626`, PW `81.5%` (53/65) | `ρ=+0.8581` (`3.55e-4`), `r=+.8589`, `τ=+.657`, PW `83.1%` (54/65) | **`ρ=+0.9107`** (`3.85e-5`), `r=+.8845`, `τ=+.748`, PW `87.7%` (57/65) | **`ρ=+0.9107`** (`3.85e-5`), `r=+.8839`, `τ=+.748`, PW `87.7%` (57/65) | **`ρ=+0.9072`** (`4.63e-5`), `r=+.8935`, `τ=+.748`, PW `87.7%` (57/65) |
| **EXT alone (`n=13`)** | `ρ=+0.6025` (`2.93e-2`), `r=+.5952`, `τ=+.452`, PW `72.7%` (56/77) | `ρ=+0.6080` (`2.75e-2`), `r=+.5969`, `τ=+.477`, PW `74.0%` (57/77) | `ρ=+0.5915` (`3.32e-2`), `r=+.5639`, `τ=+.452`, PW `72.7%` (56/77) | `ρ=+0.6162` (`2.49e-2`), `r=+.5511`, `τ=+.503`, PW `75.3%` (58/77) | `ρ=+0.4979` (`8.33e-2`), `r=+.4044`, `τ=+.400`, PW `70.1%` (54/77) |
| **Comb MM2+EXT (`n=12`)** | **`ρ=+0.9037`** (`5.54e-5`), `r=+.8534`, `τ=+.748`, PW `87.7%` (57/65) *(avg: `+0.8932`, `r=+.879`)* | **`ρ=+0.9177`** (`2.59e-5`), `r=+.8723`, `τ=+.779`, PW `89.2%` (58/65) *(avg: `+0.9072`, `r=+.889`)* | **`ρ=+0.8371`** (`6.82e-4`), `r=+.8425`, `τ=+.657`, PW `83.1%` (54/65) *(avg: `+0.8862`, `r=+.885`, PW `87.7%`)* | **`ρ=+0.8371`** (`6.82e-4`), `r=+.8721`, `τ=+.657`, PW `83.1%` (54/65) *(avg: `+0.8652`, `r=+.894`)* | **`ρ=+0.8652`** (`2.79e-4`), `r=+.8984`, `τ=+.718`, PW `86.2%` (56/65) *(avg: `+0.8862`, `r=+.946` `3.44e-6`)* |
| **Comb MM2+EXT (`n=13`)** | `ρ=+0.7538` (`2.92e-3`), `r=+.6807`, `τ=+.607`, PW `80.5%` (62/77) *(avg: `+0.7015`)* | `ρ=+0.7703` (`2.06e-3`), `r=+.7055`, `τ=+.632`, PW `81.8%` (63/77) *(avg: `+0.7180`)* | **`ρ=+0.7510`** (`3.09e-3`), `r=+.7237`, `τ=+.555`, PW `77.9%` (60/77) *(avg: **`+0.8033`** `9.42e-4`, PW `81.8%`)* | **`ρ=+0.7923`** (`1.24e-3`), `r=+.7605`, `τ=+.607`, PW `80.5%` (62/77) *(avg: `+0.7785`)* | `ρ=+0.5970` (`3.12e-2`), `r=+.5962`, `τ=+.452`, PW `72.7%` (56/77) |
| **Modern-9 (`n=9`, MM2+EXT)** | **`ρ=+0.9038`** (`8.27e-4`), `r=+.9016`, `τ=+.761`, PW `88.6%` (31/35) *(avg: `+0.8870`, `r=+.918`)* | **`ρ=+0.9540`** (`6.58e-5`), `r=+.9387`, `τ=+.873`, PW **`94.3%`** (33/35) *(avg: `+0.9540`, `r=+.951`)* | `ρ=+0.8368` (`4.91e-3`), `r=+.8550`, `τ=+.704`, PW `85.7%` (30/35) *(avg: `+0.8368`, `r=+.921`)* | `ρ=+0.7950` (`1.04e-2`), `r=+.9098`, `τ=+.704`, PW `85.7%` (30/35) *(avg: `+0.8703`, `r=+.947`)* | **`ρ=+0.8954`** (`1.10e-3`), `r=+.9345`, `τ=+.817`, PW `91.4%` (32/35) *(avg: `+0.9372`, `r=+.982` `2.43e-6`)* |
| **EAD alone (`n=12`, zero-tuning)** | `ρ=+0.6200` (`3.15e-2`), `r=+.6062`, `τ=+.473`, PW `73.8%` (48/65) | `ρ=+0.6830` (`1.44e-2`), `r=+.6618`, `τ=+.473`, PW `73.8%` (48/65) | `ρ=+0.5044` (`9.45e-2`), `r=+.3856`, `τ=+.321`, PW `66.2%` (43/65) | `ρ=+0.5569` (`6.00e-2`), `r=+.4583`, `τ=+.382`, PW `69.2%` (45/65) | **`ρ=+0.7145`** (`9.02e-3`), `r=+.6563`, `τ=+.565`, PW `78.5%` (51/65) *(4P_EAD: `+0.7951` `1.99e-3`, PW `80.0%`)* |
| **3-Suite MM2+EXT+EAD (`n=12`)** | `ρ=+0.8511` (`4.46e-4`), `r=+.8027`, `τ=+.657`, PW `83.1%` (54/65) *(avg: `+0.8616`, `r=+.845`)* | `ρ=+0.8581` (`3.55e-4`), `r=+.8287`, `τ=+.687`, PW `84.6%` (55/65) *(avg: **`+0.9002`** `6.59e-5`, PW `87.7%`)* | `ρ=+0.7881` (`2.33e-3`), `r=+.7387`, `τ=+.595`, PW `80.0%` (52/65) *(avg: `+0.8722` `2.16e-4`, PW `84.6%`)* | `ρ=+0.7986` (`1.84e-3`), `r=+.7821`, `τ=+.595`, PW `80.0%` (52/65) *(avg: `+0.8441`)* | **`ρ=+0.8862`** (`1.24e-4`), `r=+.8535`, `τ=+.748`, PW `87.7%` (57/65) *(avg: **`+0.9072`** `4.63e-5`, `r=+.917`)* |

### Strict Ridge LOOCV (`alpha=5`, standardized inside each fold, Combined MM2+EXT)

| Spec | `n` | MAE | RMSE | `ρ` (`p`) | `r` (`p`) | `τ` | PW | `s67` pred (`.416`) | `s61` pred (`.406`) | `v3ctrl` OOS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4P` per-suite (8 feats) | 12 | **`0.00662`** | **`0.00757`** | **`+0.8792`** (`1.65e-4`) | **`+0.8047`** (`1.59e-3`) | `+0.7176` | `86.2%` | **`0.4179`** | OOS `0.4455` | **`0.4289`** |
| `4P` avg-raw (4 feats) | 12 | `0.00665` | `0.00770` | `+0.8511` (`4.46e-4`) | `+0.8002` (`1.77e-3`) | `+0.6870` | `84.6%` | `0.4173` | OOS `0.4426` | `0.4270` |
| `4P_zt1` per-suite (8 feats) | 12 | `0.00654` | `0.00725` | `+0.8021` (`1.70e-3`) | `+0.8219` (`1.04e-3`) | `+0.6260` | `81.5%` | `0.4178` | OOS `0.4449` | `0.4286` |
| `3P` avg-raw (3 feats) | 12 | `0.00688` | `0.00835` | `+0.7986` (`1.84e-3`) | `+0.7590` (`4.20e-3`) | `+0.6260` | `81.5%` | `0.4161` | OOS `0.4368` | `0.4264` |
| `3P` per-suite (6 feats) | 12 | `0.00713` | `0.00839` | `+0.7951` (`1.99e-3`) | `+0.7542` (`4.60e-3`) | `+0.6260` | `81.5%` | `0.4175` | OOS `0.4375` | `0.4282` |
| `4P` per-suite (8 feats) | 13 | `0.01064` | `0.01448` | `+0.4017` (`1.74e-1`) | `+0.3096` (`3.03e-1`) | `+0.3484` | `67.5%` | `0.4113` | LOOCV `0.4455` | `0.4239` |
| `3P` per-suite (6 feats) | 13 | `0.00950` | `0.01255` | `+0.4897` (`8.94e-2`) | `+0.4439` (`1.29e-1`) | `+0.4000` | `70.1%` | `0.4112` | LOOCV `0.4375` | `0.4241` |
| `3P_zt1` per-suite (6 feats) | 13 | `0.00940` | `0.01229` | `+0.5172` (`7.03e-2`) | `+0.4723` (`1.03e-1`) | `+0.3742` | `68.8%` | `0.4123` | LOOCV `0.4363` | `0.4230` |

### Fold-0 saved-score replication (`outputs/experiments/one-model-ranker/runs/`, 13,309 mols; `s61` 13,286)

All 16 real submissions exist on disk (`s65` lacks the `rolled` column, giving `n=16` non-rolled / `n=15` with rolled `P1`):
- **`n=16` (119 non-tied pairs):** `W0_MRR` `ρ=−0.3870` (`p=.139`, `r=−.480`), `W1_MRR` `ρ=−0.2075` (`p=.441`, `r=−.206`), `W2_MRR` `ρ=−0.0780` (`p=.774`), `W0_range` `ρ=−0.6387` (`p=7.74e-3`, `r=−.554`), **`P2_zm12`** `ρ=−0.6225` (`p=1.00e-2`, `r=−.585`, `τ=−.494`, PW `74.8%`), **`P2b_ztop1`** **`ρ=−0.6976`** (`p=2.66e-3`, `r=−.643`, `τ=−.561`, PW `78.2%`).
- **`n=15` (excl. `s65`, 104 non-tied pairs):** `W0_MRR` `ρ=−0.3342`, `W1_MRR` `ρ=−0.2252`, `W2_MRR` `ρ=−0.2860`, `P1_tr` `ρ=−0.5827` (`p=.0226`, `r=−.467`), `P1_all` `ρ=−0.6023` (`p=.0175`, `r=−.487`), `P2_zm12` `ρ=−0.5523` (`p=.0328`, `r=−.541`), `P2b_ztop1` `ρ=−0.6327` (`p=.0114`, `r=−.583`), sign-aligned `2P (-P1t,-P2)` **`ρ=+0.6238`** (`p=.0130`, `r=+0.6552`, `τ=+0.459`, PW `73.1%`), `2P_zt1 (-P1t,-P2b)` **`ρ=+0.6309`** (`p=.0117`, `r=+0.6725`, `τ=+0.459`, PW `73.1%`).

## Boundary analysis and diagnostics

### 1. `s61` (`0.406`, `e2e-dca` 3rd encoder): Stage A timsTOF recall collapse and `P4` pack-dependence

| Subset (`n_total`, `w1_n`) | Model (Pack) | `W0_MRR` (all) | `W1_Hit@100` (all / W1-elig) | `W1_MRR` (all / W1-elig / truth) | `P1_tr` | `P2_zm12` | `P3_all` | `P4_novZ` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **EXT `reframe-timstof`** (503, 350) | `s53` (`roles`) | `0.9692` | `67.00%` / **`96.29%`** (337) | `0.5678` / `0.8160` / `0.8475` | `0.0434` | `+0.0553` | `+0.0709` | `+0.1010` |
| | `s61` (`e2e-dca`) | **`0.6859`** (`−.2833`) | **`47.12%`** (`−19.88 pp`) / **`67.71%`** (`−28.57 pp`, 237) | **`0.3477`** / **`0.4997`** / `0.7379` | `0.0396` | `+0.4130` | `+0.0998` | `+0.0103` |
| | `s67` (`v3`) | `0.9940` | `67.20%` / `96.57%` (338) | `0.5735` / `0.8242` / `0.8535` | `0.0580` | `+0.8610` | `+0.0760` | `−0.1121` |
| | `v3ctrl` (`v3`) | `0.9748` | `67.20%` / `96.57%` (338) | `0.5766` / `0.8286` / `0.8581` | `0.0512` | `−0.0331` | `+0.0737` | `−0.0744` |
| **EXT `casmi2022`** (170, 146) | `s53` / `s61` | `0.2580` / `0.1853` | `61.76%` (`71.92%`, 105) / `57.65%` (`67.12%`, 98) | `0.3456` / `0.3327` (`0.4024` / `0.3874`) | `.0396` / `.0711` | `+.2709` / `+.4214` | `+.0348` / `+.0337` | `−.3474` / `−.4759` |
| **EXT `massbank-2026-np`** (131, 131) | `s53` / `s61` | `0` / `0` (no W0) | `90.08%` (118) / `91.60%` (120) | `0.7911` / `0.8422` (`tr: .8782 / .9194`) | `.0875` / `.2500` | `NaN` | `+.0921` / `+.0714` | `−1.0239` / `−.9846` |
| **MM2 `holdout` / `unseen`** (442 / 299) | `s53` / `s61` | `.6488` / `.6310` | `13.35%` (59) / `15.72%` (47) *(both)* | `.1260/.1369` vs `.1277/.1202` | `.0427/.0456` vs `.0689/.0643` | `−.8214` / `−.8310` | `+.0014/+.0213` vs `+.0006/+.0135` | `−.5023/+.5062` vs `−.3501/+.7911` |

- **Why Stage A is mandatory:** On `reframe-timstof`, `s61` drops **−28.57 pp** W1-eligible Hit@100 (`−19.88 pp` all-mol) and **−0.2833** `W0_MRR` vs `s53`. Because Stage B pillars do not include recall, Ridge LOOCV on `n=13` predicts `s61 ≈ 0.436–0.446` (vs true `0.406`), dragging `n=13` Ridge `ρ` down from `+0.879` (`n=12`) to `+0.402–+0.517`.
- **Why `3P` beats `4P` across packs (Top-5 vs Bottom-8 separation on `n=13`, `z_then_avg`):** Top-5 (`s53, s41, s63, s42, s50`, LB `.432–.449`) vs Bottom-8 (`s60, s56, s62, s58, s67, s59, s61, s57`, LB `.405–.426`):
  - **`3P` (pack-independent):** **5/5 CLEAN SEPARATION** — `min(Top5) = +0.3145 (s63) > max(Bot8) = +0.1334 (s61)`. Order: `s41, s50, s53, s42, s63 | s61, s60, s58, s59, s56, s62, s57, s67`.
  - **`3P_zt1` (pack-independent):** **5/5 CLEAN SEPARATION** — `min(Top5) = +0.3082 (s63) > max(Bot8) = +0.1083 (s61)`. Order: `s41, s50, s53, s42, s63 | s61, s60, s58, s56, s59, s62, s67, s57`.
  - **`4P` / `4P_zt1`:** **4/5 (broken by `s61` `P4` pack shift)** — `s61`'s `e2e-dca` de novo pack yields MM2 `P4 = +0.6030` (highest of all 14 models, `+0.263` over `s53`), pushing `s61` (`+0.3285 / +0.3096`) above `s63` (`+0.2566 / +0.2518`).

### 2. Unsubmitted `v3ctrl` (`v3-s53-control-e4`) diagnostic

Diagnostic-only (not submitted, excluded from LB `n`): `v3ctrl` trains `s53`'s recipe on Clean Pack `v3` without `--library-match` or `--np-weight 1.5`. It passes Stage A (`reframe-timstof` Hit@100 `96.57%`, W0 `0.9748`) and recovers `P2` (`MM2 +0.0081`, `EXT -0.0104` vs `s67` `+0.1098 / +0.7838`), **yet still scores poorly in Stage B**: `3P_ME(13) = -0.3394`, `4P_ME(13) = -0.3433`, Ridge OOS pred `0.426–0.429` (far below `s53` `+0.5155 / +0.5190`, LB `.449`). The verified gap is driven by elevated `P1_tr` (MM2 `0.0727` vs `s53` `0.0442`; EXT `0.0536` vs `0.0433`) and degraded `P4` (MM2 `+0.1888` vs `+0.3400`; EXT `-0.3662` vs `-0.2321`). **Hypothesis (untested on LB):** removing libmatch and `np_weight` was not enough to close the `v3` vs `roles` OOD generalization gap; the remaining shift lies in the `v3` pack itself (Clean Encoder / `glacier-roles` / 18-col `priors-v3`).

## Complete per-model reference tables

In D1–D3, `W0_MRR`, `W1_MRR`, `W1_Hit`, `W2_MRR`, `P3_dPr`, and `P3b_np1` report `world-eligible / all-suite` denominators (`w_n / n_total`: MM2 `333, 358 / 741`; EXT `550, 627 / 804`; EAD `317, 280 / 573`).

### D1. MultiMS2 CID (`bench-multims2`: 741 mols; `w0=333, w1=w2=358`)

| Model | LB | Pack | `W0_MRR` | `W1_MRR` | `W1_Hit` | `W2_MRR` | `P1_tr` | `P1_all` | `P2_zm12` | `P2b_zt1` | `P3_dPr` | `P3b_np1` | `P4_novZ` | `W0_rng` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s53` | .449 | `roles` | .8611/.3870 | .2699/.1304 | .2961/.1430 | .0860/.0415 | .0442 | .0024 | -0.0358 | -0.1567 | +.0196/+.0095 | .2318/.1120 | +0.3400 | 21.224 |
| `s41` | .442 | `roles` | .8909/.4004 | .2693/.1301 | .2961/.1430 | .0714/.0345 | .0325 | .0018 | -0.1250 | -0.2911 | +.0188/+.0091 | .2318/.1120 | +0.3596 | 19.469 |
| `s63` | .441 | `roles` | .8728/.3922 | .2657/.1284 | .2961/.1430 | .0862/.0417 | .0388 | .0021 | -0.0371 | -0.1240 | +.0163/+.0079 | .2318/.1120 | +0.2343 | 21.376 |
| `s42` | .440 | `roles` | .9083/.4082 | .2605/.1258 | .2961/.1430 | .0722/.0349 | .0338 | .0019 | -0.1188 | -0.2718 | +.0112/+.0054 | .2318/.1120 | +0.3369 | 21.112 |
| `s50` | .432 | `roles` | .9112/.4095 | .2693/.1301 | .2961/.1430 | .0709/.0343 | .0284 | .0016 | -0.1807 | -0.3239 | +.0122/+.0059 | .2402/.1161 | +0.2827 | 20.696 |
| `s60` | .426 | `roles-deriv` | .8362/.3758 | .2897/.1400 | .3128/.1511 | .1157/.0559 | .0379 | .0028 | -0.0133 | -0.0184 | +.0220/+.0106 | .2486/.1201 | +0.0174 | 18.918 |
| `s56` | .426 | `roles` | .8495/.3818 | .2732/.1320 | .2961/.1430 | .0779/.0376 | .0504 | .0028 | -0.0125 | +0.0212 | +.0141/+.0068 | .2430/.1174 | +0.0584 | 21.614 |
| `s62` | .422 | `roles` | .8869/.3986 | .2731/.1319 | .2961/.1430 | .0787/.0380 | .0615 | .0034 | +0.0064 | -0.0599 | +.0071/+.0034 | .2570/.1242 | +0.3734 | 18.302 |
| `s58` | .421 | `roles` | .8745/.3930 | .2693/.1301 | .2961/.1430 | .0804/.0388 | .0744 | .0041 | -0.1429 | -0.1793 | +.0139/+.0067 | .2430/.1174 | -0.1067 | 21.566 |
| `s67` | .416 | `v3` | .8214/.3691 | .2676/.1293 | .2961/.1430 | .0885/.0428 | .0520 | .0029 | +0.1098 | +0.0035 | +.0140/+.0067 | .2318/.1120 | +0.0618 | 22.049 |
| `s59` | .414 | `roles` | .9068/.4075 | .2757/.1332 | .2961/.1430 | .0776/.0375 | .0493 | .0027 | +0.0248 | -0.0395 | +.0215/+.0104 | .2374/.1147 | -0.0703 | 21.615 |
| `s61` | .406 | `e2e-dca` | .8375/.3764 | .2581/.1247 | .2961/.1430 | .0772/.0373 | .0669 | .0033 | -0.0349 | -0.0975 | +.0121/+.0058 | .2235/.1080 | **+0.6030** | 20.920 |
| `s57` | .405 | `roles` | .8844/.3975 | .2639/.1275 | .2961/.1430 | .0823/.0397 | .0453 | .0025 | -0.0667 | -0.0433 | +.0027/+.0013 | .2458/.1188 | +0.0891 | 22.420 |
| `v3ctrl` | — | `v3` | .8383/.3767 | .2603/.1257 | .2961/.1430 | .0889/.0429 | .0727 | .0040 | +0.0081 | -0.0847 | +.0140/+.0068 | .2235/.1080 | +0.1888 | 22.407 |

### D2. External Suite (`bench-ext`: 804 mols; `w0=550, w1=w2=627`)

| Model | LB | Pack | `W0_MRR` | `W1_MRR` | `W1_Hit` | `W2_MRR` | `P1_tr` | `P1_all` | `P2_zm12` | `P2b_zt1` | `P3_dPr` | `P3b_np1` | `P4_novZ` | `W0_rng` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s53` | .449 | `roles` | .9661/.6609 | .7145/.5572 | .8931/.6965 | .2958/.2307 | .0433 | .0145 | +0.0453 | +0.2504 | +.0855/+.0667 | .5407/.4216 | -0.2321 | 21.052 |
| `s41` | .442 | `roles` | .9779/.6690 | .7311/.5701 | .8931/.6965 | .2547/.1986 | .0274 | .0092 | +0.0861 | +0.3534 | +.0906/+.0707 | .5582/.4353 | -0.1239 | 19.461 |
| `s63` | .441 | `roles` | .9695/.6632 | .7168/.5590 | .8931/.6965 | .2888/.2253 | .0484 | .0162 | +0.0364 | +0.2480 | +.0791/+.0617 | .5598/.4366 | -0.2804 | 21.194 |
| `s42` | .440 | `roles` | .9806/.6708 | .7097/.5535 | .8931/.6965 | .2740/.2137 | .0316 | .0106 | +0.2251 | +0.3954 | +.0721/+.0563 | .5582/.4353 | -0.1623 | 20.649 |
| `s50` | .432 | `roles` | .9870/.6752 | .7284/.5680 | .8931/.6965 | .2512/.1959 | .0310 | .0104 | +0.1657 | +0.3417 | +.0741/+.0578 | .5774/.4502 | -0.0429 | 21.013 |
| `s60` | .426 | `roles-deriv` | .9887/.6763 | .7135/.5564 | .8947/.6978 | .3460/.2699 | .0385 | .0160 | +0.8614 | +0.9404 | +.0795/+.0620 | .5502/.4291 | -0.3486 | 21.532 |
| `s56` | .426 | `roles` | .9741/.6664 | .7272/.5671 | .8931/.6965 | .2651/.2067 | .0573 | .0192 | +0.3972 | +0.2638 | +.0730/+.0569 | .5758/.4490 | -0.3849 | 22.730 |
| `s62` | .422 | `roles` | .9702/.6637 | .7077/.5519 | .8931/.6965 | .2806/.2188 | .0550 | .0184 | +0.1309 | +0.3067 | +.0689/+.0537 | .5518/.4303 | -0.1298 | 18.145 |
| `s58` | .421 | `roles` | .9755/.6673 | .7265/.5665 | .8931/.6965 | .2811/.2192 | .0547 | .0183 | +0.1154 | +0.1770 | +.0790/+.0616 | .5598/.4366 | -0.5247 | 21.531 |
| `s67` | .416 | `v3` | .9849/.6737 | .7285/.5681 | .8963/.6990 | .3103/.2420 | .0585 | .0196 | +0.7838 | +0.7538 | +.0760/+.0592 | .5726/.4465 | -0.3768 | 23.978 |
| `s59` | .414 | `roles` | .9613/.6576 | .7350/.5732 | .8931/.6965 | .2629/.2050 | .0641 | .0214 | +0.5153 | +0.6290 | +.0756/+.0589 | .5869/.4577 | -0.4354 | 22.053 |
| `s61` | .406 | `e2e-dca` | **.6846/.4683** | **.5451/.4251** | **.7257/.5659** | .2921/.2278 | .0447 | .0149 | +0.2564 | +0.4080 | +.1041/+.0812 | .3589/.2799 | -0.3054 | 20.923 |
| `s57` | .405 | `roles` | .9660/.6608 | .7428/.5793 | .8931/.6965 | .2720/.2121 | .0535 | .0179 | +0.4240 | +0.5146 | +.0587/+.0458 | .6188/.4826 | -0.2724 | 22.405 |
| `v3ctrl` | — | `v3` | .9693/.6631 | .7268/.5668 | .8963/.6990 | .3159/.2464 | .0536 | .0179 | -0.0104 | +0.1353 | +.0785/+.0612 | .5630/.4391 | -0.3662 | 22.372 |

### D3. MultiMS2 EAD Hold-Out (`bench-ead`: 573 mols; `w0=317, w1=w2=280`, `n=12` + `v3ctrl`)

| Model | LB | Pack | `W0_MRR` | `W1_MRR` | `W1_Hit` | `W2_MRR` | `P1_tr` | `P1_all` | `P2_zm12` | `P2b_zt1` | `P3_dPr` | `P3b_np1` | `P4_novZ` | `W0_rng` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s53` | .449 | `roles` | .7211/.3989 | .2157/.1054 | .2750/.1344 | .0174/.0085 | .0341 | .0005 | -0.0534 | -0.0154 | +.0448/+.0219 | .1536/.0750 | -0.8545 | 17.243 |
| `s41` | .442 | `roles` | .7655/.4235 | .2239/.1094 | .2750/.1344 | .0177/.0087 | .0318 | .0004 | -0.1884 | -0.1270 | +.0526/+.0257 | .1464/.0716 | -0.8299 | 15.522 |
| `s63` | .441 | `roles` | .7326/.4053 | .2118/.1035 | .2750/.1344 | .0164/.0080 | .0548 | .0008 | -0.0385 | -0.0047 | +.0420/+.0205 | .1500/.0733 | -0.8915 | 17.365 |
| `s42` | .440 | `roles` | .8098/.4480 | .2106/.1029 | .2750/.1344 | .0179/.0087 | .0364 | .0005 | -0.1589 | -0.1108 | +.0395/+.0193 | .1464/.0716 | -0.7334 | 17.263 |
| `s50` | .432 | `roles` | .8169/.4519 | .2193/.1072 | .2750/.1344 | .0223/.0109 | .0298 | .0004 | -0.2270 | -0.2321 | +.0332/+.0162 | .1643/.0803 | -0.8778 | 16.747 |
| `s60` | .426 | `roles-deriv` | .7179/.3972 | .2378/.1162 | .2929/.1431 | .0263/.0129 | .0264 | .0006 | +0.0111 | +0.0388 | +.0391/+.0191 | .1750/.0855 | -0.9852 | 16.135 |
| `s56` | .426 | `roles` | .7548/.4176 | .2259/.1104 | .2750/.1344 | .0208/.0102 | .0426 | .0006 | -0.0468 | -0.0069 | +.0477/+.0233 | .1536/.0750 | -1.0197 | 17.002 |
| `s62` | .422 | `roles` | .7535/.4168 | .2089/.1021 | .2750/.1344 | .0175/.0086 | .0377 | .0005 | +0.0633 | +0.0540 | +.0260/+.0127 | .1643/.0803 | -0.7978 | 13.947 |
| `s58` | .421 | `roles` | .7470/.4132 | .2179/.1065 | .2750/.1344 | .0201/.0098 | .0585 | .0008 | -0.0944 | -0.0370 | +.0373/+.0182 | .1607/.0785 | -1.1253 | 17.415 |
| `s67` | .416 | `v3` | .7264/.4019 | .2235/.1092 | .2714/.1326 | .0208/.0102 | .0525 | .0007 | +0.0354 | +0.0459 | +.0390/+.0191 | .1679/.0820 | -1.0502 | 18.610 |
| `s59` | .414 | `roles` | .7969/.4409 | .2221/.1085 | .2750/.1344 | .0168/.0082 | .0442 | .0006 | -0.0450 | -0.0262 | +.0489/+.0239 | .1500/.0733 | -1.2231 | 17.518 |
| `s57` | .405 | `roles` | .8146/.4506 | .2348/.1148 | .2750/.1344 | .0190/.0093 | .0352 | .0005 | -0.0807 | +0.0549 | +.0419/+.0205 | .1750/.0855 | -1.0364 | 17.528 |
| `v3ctrl` | — | `v3` | .7510/.4155 | .2161/.1056 | .2714/.1326 | .0171/.0084 | .0307 | .0004 | -0.0046 | +0.0433 | +.0455/+.0222 | .1536/.0750 | -1.0585 | 18.506 |

### D4. Composite scores (`z_then_avg`) and Fold-0 reference

| Model | LB | `3P_ME(13)` | `3Pzt1_ME(13)` | `4P_ME(13)` | `4Pzt1_ME(13)` | `3P_3s(12)` | `4P_3s(12)` | Fold0 `W1_MRR` | Fold0 `P1_tr` | Fold0 `P2_zm12` | Fold0 `P2b_zt1` | Fold0 `W0_rng` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s65` | .455 | — | — | — | — | — | — | .6879 | N/A | -0.0199 | -0.2524 | 22.414 |
| `s53` | .449 | +0.5155 | +0.5650 | +0.5190 | +0.5561 | +0.4921 | +0.5412 | .6903 | .0372 | -0.0188 | -0.2129 | 22.402 |
| `s41` | .442 | +1.1226 | +1.1224 | +1.0886 | +1.0884 | +1.2424 | +1.1938 | .6792 | .0285 | +0.0072 | -0.1946 | 21.340 |
| `s63` | .441 | +0.3145 | +0.3082 | +0.2566 | +0.2518 | +0.0412 | +0.0993 | .6891 | .0348 | -0.0217 | -0.2218 | 22.702 |
| `s42` | .440 | +0.4147 | +0.4555 | +0.5073 | +0.5379 | +0.4049 | +0.5892 | .6657 | .0407 | +0.0870 | -0.1267 | 23.200 |
| `s50` | .432 | +0.7260 | +0.7119 | +0.8191 | +0.8085 | +0.6810 | +0.7548 | .6782 | .0401 | +0.1189 | -0.0299 | 24.425 |
| `s60` | .426 | +0.0748 | -0.0481 | -0.1235 | -0.2157 | +0.0970 | -0.0639 | .6852 | .0348 | +0.2419 | -0.0109 | 23.446 |
| `s56` | .426 | -0.4148 | -0.3666 | -0.4992 | -0.4631 | -0.2215 | -0.3252 | .6939 | .0518 | +0.3096 | +0.0581 | 24.512 |
| `s62` | .422 | -0.6755 | -0.6669 | -0.2569 | -0.2505 | -0.8572 | -0.3583 | .6891 | .0425 | +0.0504 | -0.1258 | 20.321 |
| `s58` | .421 | -0.1221 | -0.1736 | -0.5149 | -0.5536 | -0.3120 | -0.6228 | .6884 | .0608 | +0.0544 | -0.1101 | 24.634 |
| `s67` | .416 | -0.9274 | -0.7157 | -0.8738 | -0.7151 | -0.8992 | -0.8451 | .6760 | .0426 | +0.3286 | +0.1304 | 24.564 |
| `s59` | .414 | -0.3866 | -0.3728 | -0.6064 | -0.5961 | -0.1922 | -0.5197 | .6960 | .0494 | +0.4448 | +0.2032 | 25.222 |
| `s46` | .410 | — | — | — | — | — | — | .6827 | .0585 | +0.0269 | -0.1687 | 26.672 |
| `s61` | .406 | +0.1334 | +0.1083 | +0.3285 | +0.3096 | N/A | N/A | .6776 | .0379 | +0.0596 | -0.1143 | 22.074 |
| `s57` | .405 | -0.7753 | -0.9274 | -0.6443 | -0.7584 | -0.4765 | -0.4432 | .6927 | .0423 | +0.5077 | +0.2545 | 25.306 |
| `s47` | .402 | — | — | — | — | — | — | .6946 | .0446 | +0.2217 | +0.0106 | 25.567 |
| `v3ctrl` | — | -0.3394 | -0.2471 | -0.3433 | -0.2741 | -0.1268 | -0.2015 | .6757 | .0477 | +0.0413 | -0.1167 | 23.764 |
| `ls002` | — | — | — | — | — | — | — | .6886 | .0366 | -0.0594 | -0.1870 | **8.438** |
