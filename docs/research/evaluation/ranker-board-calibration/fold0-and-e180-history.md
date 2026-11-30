# One-model ranker local reads against the board (2026-11-25)

**Superseded, 2026-11-27.** Historical calibration study across subs 27, 31, and 41–60 on `fold0/holdout`, `fold0/multiplex`, and `e180-replay-roles`. Current validation guidance is the 2-stage external OOD framework in [ood-validation.md](ood-validation.md). The 2026-11-26 3-gate rule and Action #2 below were superseded after `s62` (epoch-2, `.422` LB, best `e180` OOD NLL `1.806`), `s66`/`s67` (`.405`/`.416`, beat `s53` on `e180` W1/overconf/NLL), `s63` (`drop_timstof`, `.441`, `−.008` vs `s53`), and `ls002` (`label_smoothing=0.02`, shrinking raw `W0_range` by `−62.3%` without fixing OOD generalization).

Calibration of local metrics against the public leaderboard across all **22 one-model ranker submissions** (subs 27, 31, 41–60 in [submissions.yaml](../../../validation/submissions.yaml)), accounting for the different upstream models and training subsets behind each submission. Companion to the stack calibration ([local-board-calibration.md](../local-board-calibration.md), subs 1–22) and the library-match audit ([2026-11-25-libmatch-submission-audit.md](../../review/2026-11-25-libmatch-submission-audit.md)).

## Verdict

1. **No pure MRR@25 metric on any currently scored local dataset correlates positively with the public leaderboard across the fold-0 era (`s41–s60`).** We tested four independent benchmarks and stress tests:
   - **`fold0/holdout` (80+ slices, clean/timsTOF/W0–W2):** `truly_clean` board-like correlates **negatively** (`r = −0.674, p = 0.023`; `ρ = −0.683, p = 0.021`), as do `heldout_332` timsTOF (`r = −0.658`), `np_59` (`r = −0.431`), `depositor.spectral == 0` (`r = −0.367`), `W2` realistic `min_fp_rank == 0` (`r = −0.462`), high mass (`≥ 450`, `≥ 600`), non-`[M+H]+`, merged CE, and low `nearest`.
   - **`fold0/holdout` OOD feature-shift stress tests (10 models, 120 clean non-`enveda-180` W1):** still **negative** under masked unpublished-truth priors (`unpub_truth`, `r = −0.415`), dropped predicted peaks (`pred_drop`, `r = −0.450`), and both combined with 50% predicted-peak noise (`combo_ood`, `r = −0.521`).
   - **External `fold0/multiplex` (643 unseen Orbitrap molecules, 12 models):** flat overall (`r = +0.247`); within trained priors-on models `W1 novel` flips `s53` (`0.665`) above `s56/s57/s58/s59` (`0.644–0.663`), but Multiplex still fails on `s53` vs `s41` (reversed Orbitrap `vendors`/adducts) and ICEBERG (`s46/s47/s54/s55` look strong on Orbitrap).
   - **External `e180-replay-roles` (1,954 unseen external Bruker timsTOF molecules, 8 models):** **all 8 models tie within `0.004` on W1 (`0.200–0.204`, `r = −0.267`) and stay flat/negative on W2 (`r = −0.108`)** — 11× narrower than LB's `0.044` spread (`0.405–0.449`). The dataset has 0 Class-1, 0 COCONUT/NP, and a 1.7% decoy-twin rate (vs 28.8% on timsTOF NPs).
2. **Withdrawn: the `c2_mrr + c2_margin` linear predictor (`LB_hat`) failed out of sample on Sub 60.** Fitted on `s27, s31, s41–s59` (`LOOCV r = +0.856`), it predicted **`.444`** for Sub 60 (`fold0-v14-all-cosine-e4`) against actual public **`.426`** (`+0.018` miss). Adding derivative candidates changed list size (`139.5` vs `128.9` candidates/list on World 1) and shifted `c2_margin` down (`14.76 → 13.92`), fooling the fitted formula. Do **not** use a fitted regression on `fold0/holdout` to predict LB.
3. **What actually separated the winners (`s53 .449`, `s41 .442`, `s42 .440`) from every losing fold-0 run — two distinct mechanisms:**
   - **Mechanism A — Over-optimization / sharpening (`s46, s47, s50, s56, s57, s58, s59`):** every one of these 7 runs trained past 4e cosine (`blk_norm 102.62–106.70` vs `101.41–101.52` for `s41/s42/s53`), driving logit margins up across **all three datasets** (`fold0` `W0 all margin` **`r = −0.920, ρ = −0.942`**; `e180-replay-roles` `W1 margin` `r = −0.676`; `multiplex` priors-on `W1 margin` `r = −0.791`) and inverting OOD calibration: on `e180-replay-roles`, `s41` (`1.904`) and `s53` (`1.905`) achieve the **lowest OOD NLL** despite having worse in-distribution NLL on `fold0/holdout` (`nll_gap` `ρ = −0.743`, `mrr_gap` `ρ = −0.802`, `e180` error confidence `pmax_wrong` `r = −0.707`).
   - **Mechanism B — Feature / candidate-set dilution in `s60` (`.426`):** inspecting shared-backbone norms only (`164` identical-shape tensors across all 11 checkpoints) shows `s60` had the **same** backbone norm as `s53` (`blk_norm 101.53` vs `101.52`; its higher total `w_norm` came from `+202k` extra input-layer parameters). Instead, `s60` lost locally on **clean W1 MRR** (`−1.68` pts on 356 shared clean, `−3.6` pts clean COCONUT, `−4.3` pts clean `mass ≥ 450`, of which `1.02` pts came from derivative decoys) and posted the **worst W1 MRR (`0.696` listed) and worst OOD NLL (`2.048` vs `s53` `1.905`) on `e180-replay-roles`**.
   - **Live-code control (`fold0-priors-e4-repro`):** reproduced `s53`'s weights, margins, and `e180-replay-roles` scores (`0.202` W1 ALL, `1.907` NLL), ruling out silent live-code drift.
4. **Honest bottom line:** No single local MRR benchmark currently predicts public LB for the one-model ranker. The only remaining untested data axis matching the hidden test's spread is **real Bruker timsTOF natural products with realistic Class-1/decoy-twin rates** (`timstof-eval` 99 plant/plasma spike-ins + `np-replay` 59 NPs with `bank-extra`, not yet forward-predicted on `joint-novo-roles`). Until such a benchmark exists, use **OOD NLL (`e180-replay-roles`), clean W1 MRR (no regression vs `s53`), and backbone-norm / margin guardrails** together — never `fold0/holdout` MRR alone.

## Submission and leak matrix

Every one-model ranker submission and the training sets of its constituent models:

| Subs | Public LB | Visible ↑ | Joint / Encoder | GLACIER | ICEBERG | Ranker training data & schedule |
|---|---:|---:|---|---|---|---|
| `27` (`full-e4`) | `.356` | `.793` | `joint-v4` (held out `tier-a` + old `val`) | `v14` (held out `held_out.parquet` 21,377) | none | `tier-a` train (`14,277`), Bernoulli 250, `4e cosine` |
| `31` (`referenced-class1-e4`) | `.412` | `.957` | `joint-v4` | `v14` | none | `tier-a-own-timstof`, pre-ranker 100, `4e cosine` |
| `41` (`fold0-full-e4`) | `.442` | `.822` | `joint-roles` (held out all `fold0`) | `v14` (saw 73.4% of `fold0`), old code b64 | none | `fold0/holdout` folds 1–4, `4e cosine` (`4,119` steps) |
| `42` (`fold0-multiplex-e4`) | `.440` | `.863` | `joint-roles` | `v14` | none | `fold0/holdout` + `fold0/multiplex` folds 1–4, `4e cosine` (`4,028` steps) |
| `43, 44, 45` (depth 250/500/150) | `.439, .442, .441` | `.829–.830` | `joint-roles` | `v14` | none | `s41` checkpoint, inference-only depth sweep |
| `46` (`fold0-iceberg-e4`) | `.410` | `.856` | `joint-roles` | `v14` | `iceberg-gen` (saw 73.4% of `fold0`), in-model tokens | `fold0/holdout` folds 1–4, `4e cosine` (`7,718` steps = 2× `s41`) |
| `47` (`fold0-iceberg-ref-priors-e4`) | `.402` | `.809` | `joint-roles` | `v14` | `iceberg-gen`, in-model tokens | `s46` + `reference_peaks` (class-2/1 shortcut mismatch) + extra priors, `7,718` steps |
| `48, 49` (ICEBERG rerank / champion) | `.429, .431` | `.817, .824` | `joint-roles` | `v14` (`49`: live bf16 code) | post-ranker rerank | `s41` checkpoint, inference-only ICEBERG rerank |
| `50` (`glacier-roles-bands-e8`) | `.432` | `.942` | `joint-roles` | `glacier-roles` (0% non-MSG `fold0` leak), b128 | none | `fold0/holdout` folds 1–4, match stats + energy bands, `8e constant` (`8,240` steps) |
| `51, 52` (GLACIER live / +bank-extra) | `.441, .442` | `.824, .823` | `joint-roles` | `v14`, live bf16 code | none | `s41` checkpoint; `52` adds `bank-extra` |
| `53` (`fold0-priors-e4`) | **`.449`** | `.830` | `joint-roles` | `v14`, live bf16 code | none | `fold0/holdout` folds 1–4 + `depositors` & `adducts` priors, `4e cosine` (`4,119` steps) |
| `54, 55` (max blend / L1 open blend) | `.420, .430` | `.818, .830` | `joint-roles` | `v14` | blended into GLACIER store | `s52` (`54`) and `s53` (`55`) checkpoints, inference-only peak blends |
| `56` (`libmatch-cool-e3-0.5`) | `.426` | `1.000` | `joint-roles` | `glacier-roles`, b128 | none | `fold0/holdout` folds 1–4 + priors + `library_match`, `3e const + 0.5 cool` (`3,609` steps) |
| `57` (`libmatch-anamatch-e6`) | `.405` | `1.000` | `joint-roles` | `glacier-roles`, b128 | none | `s56` + `analogue_match`, `6e constant` (`6,186` steps) |
| `58` (`glacier-roles-priors-e4-0.5`) | `.421` | `.849` | `joint-roles` | `glacier-roles`, b128 | none | `fold0/holdout` folds 1–4 + priors (no libmatch), `4e const + 0.5 cool` (`4,631` steps) |
| `59` (`v14-libmatch-cool-e6-0.5`) | `.414` | `1.000` | `joint-roles` | `v14`, live bf16 code | none | `fold0/holdout-v14` folds 1–4 + priors + `library_match`, `6e const + 0.5 cool` (`6,702` steps) |
| `60` (`v14-all-cosine-e4`) | `.426` | `.996` | `joint-roles` | `v14`, live bf16 code | none | `fold0/holdout-v14-deriv` folds 1–4 + priors + `libmatch` (.25 drop) + `derivatives` (.50 drop) + `bands` + `match_statistics`, `4e cosine` (`4,213` steps) |

### Clean evaluation intersections

- **All 12 trained models (`s27, s31, s41, s42, s46, s47, s50, s53, s56, s57, s58, s59`):** **356 molecules** (367 `(metric_key, library)` pairs) in `validation ∩ fold0_inner0` that are in `glacier-v14/held_out.parquet`, outside `iceberg-gen` training, outside `massspecgym_train`, and outside `tier-a` training.
- **10 fold-0 trained models (`s41–s59`):** **1,530 `truly_clean` molecules** in `fold0/holdout` inner fold 0 (`in glacier-v14 held_out & ~iceberg_train & ~massspecgym_train`; 882 novel).
- **External non-`train.parquet` set (`fold0/multiplex`, inner fold 0):** **643 class-2 molecules** (314 novel) with **0% overlap** with `train.parquet`, `glacier-v14`, `glacier-roles`, `iceberg-gen`, `massspecgym_train`, `joint-roles`, and `s42` training folds 1–4.

## Why pure MRR fails

### 1. `fold0/holdout` is inverted across every slice (`s41–s59`)

Evaluated on saved `scores-fold0.parquet` files (all 10 trained fold-0 models share the exact same 13,309 inner-fold-0 molecules and 29,424 scored lists):

| Slice on `fold0/holdout` | Lists | Pearson `r` vs LB | Spearman `ρ` vs LB | `s41` (`.442`) | `s53` (`.449`) | `s58` (`.421`) | `s56` (`.426`) | `s59` (`.414`) | `s57` (`.405`) | `s47` (`.402`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard board-like (`novel & ~msg`) | 17,028 | **−0.665** | **−0.673** | `.612` | `.616` | `.610` | `.623` | `.622` | `.627` | `.657` |
| `truly_clean` board-like (1,530 mols) | 1,961 | **−0.727** | **−0.733** | `.550` | `.557` | `.564` | `.566` | `.569` | `.573` | `.576` |
| `truly_clean` C1 novel | 513 | −0.665 | −0.758 | `.812` | `.820` | `.826` | `.843` | `.832` | `.859` | `.906` |
| `truly_clean` C2 novel undoc | 566 | −0.436 | −0.297 | `.752` | `.764` | `.778` | `.779` | `.778` | `.777` | `.762` |
| `truly_clean` C2 COCONUT | 438 | −0.378 | −0.442 | `.841` | `.917` | `.924` | `.917` | `.921` | `.924` | `.904` |
| `truly_clean` C2 `depositor.spectral == 0` | 955 | −0.269 | −0.139 | `.860` | `.856` | `.865` | `.868` | `.867` | `.866` | `.853` |
| `truly_clean` C2 `neighbour < 0.4` (bank-novel) | 1,015 | −0.469 | −0.394 | `.878` | `.894` | `.905` | `.900` | `.900` | `.903` | `.891` |
| `truly_clean` C2 `heldout_332` (timsTOF) | 358 | −0.621 | −0.455 | `.878` | `.873` | `.887` | `.890` | `.891` | `.884` | `.883` |
| `truly_clean` C3 novel | 882 | −0.427 | −0.406 | `.280` | `.282` | `.284` | `.281` | `.292` | `.290` | `.284` |
| `truly_clean` C3 `min_fp_rank == 0` (no rank-0 shortcut) | 595 | −0.077 | +0.018 | `.153` | `.146` | `.151` | `.146` | `.153` | `.156` | `.145` |
| C2 `enveda-180` (`~msg`) | 7,217 | −0.624 | **−0.891** | `.857` | `.860` | `.861` | `.864` | `.864` | `.866` | `.867` |
| 356 shared clean (`val ∩ fold0`, W1) — 10 fold-0 | 356 | −0.324 | −0.176 | `.837` | `.886` | `.887` | `.887` | `.891` | `.884` | `.872` |
| 356 shared clean (`val ∩ fold0`, W1) — **all 12** (incl. `s27, s31`) | 356 | **+0.565** | +0.224 | `.837` | `.886` | `.887` | `.887` | `.891` | `.884` | `.872` |

Every single one of the 5 major board regressions (`s41→s46`, `s46→s47`, `s53→s58`, `s53→s59`, `s56→s57`) went **up** on `truly_clean` and **down** on LB. Specific `fold0/holdout` artifacts confirmed directly in the data:

- **`depositor.spectral` leak on `train.parquet` truths:** on `truly_clean` W1, truths with `depositor.spectral == 1` jump `+12` points (`.833 → .948–.953`) once extra priors turn on, whereas truths with `depositor.spectral == 0` stay flat (`.860 → .856–.868`).
- **Missing `fingerprint_rank == 0` shortcut in Class 3:** 59.4% of class-3 lists in `fold0/holdout/packs/roles` lack rank 0 (fixed in code 2026-11-24, pack not rebuilt); on the 40.6% with rank 0, MRR drops from `.575` to `.176`.
- **Shared IID distribution with training folds 1–4:** even after filtering out every known leak (`truly_clean`, `depositor.spectral == 0`, `neighbour < 0.4`, `fp0` C3, every library, every adduct, and `b_rank >= 2/5/20`), models that train harder or add `fold0`-specific features still score higher on `fold0/holdout` inner fold 0.

### 2. Visible test (`submission.csv`)

Across all 21 one-model ranker submissions, visible MRR@25 correlates negatively with LB: `r = −0.116, ρ = −0.097` (all 21); `r = −0.409, ρ = −0.202` (19 fold-0 subs). All three `library_match` runs (`s56, s57, s59`) score `1.000` visible while landing at `.405–.426` on LB.

### 3. External `fold0/multiplex` (643 unseen Orbitrap molecules, 12 scored submissions)

Scored on `fold0/multiplex` inner fold 0 (using each submission's exact Kaggle code snapshot and checkpoint, with `bank-peaks-roles` only — excluding `bank-extra` so Multiplex does not leak into its own references — and matching GLACIER stores `predicted-shipped-glacier` vs `predicted` plus `blend.py` for `s54`/`s55`):

| Slice (`fold0/multiplex`, `inner_fold == 0`) | N | `r` (12) | `r` (no-priors) | `r` (priors) | `s41` (`.442`) | `s42`* (`.440`) | `s50` (`.432`) | `s54` (`.420`) | `s46` (`.410`) | `s53` (`.449`) | `s55` (`.430`) | `s56` (`.426`) | `s58` (`.421`) | `s59` (`.414`) | `s57` (`.405`) | `s47` (`.402`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1 ALL` | 643 | +0.247 | +0.484 | −0.591 | `.747` | `.776` | `.738` | `.744` | `.743` | `.705` | `.709` | `.708` | `.703` | `.713` | `.707` | `.722` |
| `W1 novel` | 314 | +0.265 | +0.331 | −0.065 | `.684` | `.723` | `.676` | `.686` | `.687` | **`.665`** | `.667` | `.663` | `.644` | `.657` | `.651` | `.684` |
| `W1 coconut` | 33 | −0.095 | −0.674 | **+0.645** | `.700` | `.738` | `.726` | `.710` | `.793` | `.785` | `.778` | `.805` | `.796` | `.778` | `.728` | `.749` |
| `W1 ALL margin` | 643 | −0.475 | −0.051 | **−0.791** | `10.27` | `11.09` | `11.00` | `10.04` | `11.06` | `9.96` | `10.04` | `9.85` | `10.68` | `11.20` | `11.13` | `10.80` |

*\*`s42` trained on Multiplex folds 1–4 so it adapts to Multiplex's Orbitrap/chemistry domain.*

- **Why Multiplex is flat overall:** Multiplex truths have *reversed* depositor priors compared to `fold0/holdout` (`vendors`: `9.03` truth vs `11.20` decoy; `medchem`: `0.292` vs `0.392`), `adducts.npz` has AUC `0.41–0.50` on non-`enveda-180` Orbitrap positive adducts (`priors/fit.json`), and **ICEBERG is strong on Orbitrap** (`s46`, `s47`, `s54`, `s55` do not suffer their timsTOF LB penalty). As a result, every priors-on model loses `~4` points vs `s41` on Multiplex (except on the 33 COCONUT rows, where `s53` gains `+8.5` pts over `s41`).
- **Where Multiplex does agree with LB:**
  - **Within trained non-ICEBERG priors-on (`s53, s56, s58, s59, s57`):** `W1 novel` flips `s53` to **#1** (`.665` vs `s56 .663`, `s59 .657`, `s57 .651`, `s58 .644`), reversing `fold0/holdout` where `s53` ranked last behind all four. Head-to-head on `s53` vs `s58`, `s53` wins on `novel` (`0.70` vs `0.45`), `spectral == 0` (`0.02` vs `0.16`), harder `fp_rank` (`6.85` vs `3.63`), and lower `nearest` (`0.68` vs `0.74`).
  - **Direct forward-model check on unseen Multiplex (`inner_fold == 0`, 643 mols, sqrt-cosine MRR@25):** `glacier-v14` (`.4360`, truth–decoy gap `.3850`) > `glacier-roles` (`.4304`, gap `.3789`) > `iceberg` (`.4165`, gap `.3443`). `glacier-v14` trained on 15% more structures (`244,504` vs `212,825`).

### 4. `fold0/holdout` OOD feature-shift stress tests (10 models)

To test whether `fold0/holdout`'s anti-correlation comes from in-distribution publication priors or forward-model accuracy, we scored 10 fold-0 models (each under its own Kaggle snapshot) on 120 clean non-`enveda-180` W1 molecules (60 COCONUT + 60 other) under three perturbations: `unpub_truth` (zeroing `substances/articles/chebi/pubchemlite/annotations/spectral/patents/medchem/vendors` and setting `log_cid = 0.95` on the truth while keeping decoy priors intact), `pred_drop` (`excluded(..., ["predicted"])`), and `combo_ood` (`unpub_truth` + 50% predicted-peak dropout + height/m/z noise).

| Condition (120 clean non-`e180` W1) | `r` vs LB | `ρ` vs LB | `s53` (`.449`) | `s41` (`.442`) | `s42` (`.440`) | `s50` (`.432`) | `s56` (`.426`) | `s60` (`.426`) | `s58` (`.421`) | `s59` (`.414`) | `s46` (`.410`) | `s57` (`.405`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `normal` MRR | −0.384 | −0.340 | `.890` | `.859` | `.823` | `.858` | `.909` | `.867` | `.899` | `.908` | `.848` | `.906` |
| `unpub_truth` MRR | −0.415 | −0.377 | `.834` | `.838` | `.809` | `.789` | `.848` | `.820` | `.823` | `.859` | `.831` | `.853` |
| `pred_drop` MRR | −0.450 | −0.498 | `.802` | `.744` | `.717` | `.723` | `.825` | `.790` | `.826` | `.831` | `.755` | `.821` |
| `combo_ood` MRR | **−0.521** | **−0.523** | `.660` | `.634` | `.627` | `.686` | `.735` | `.676` | `.689` | `.725` | `.657` | `.693` |

Even with publication priors masked and predicted peaks dropped or corrupted, `s56/s57/s58/s59` still outperform `s53/s41` on `fold0/holdout` — proving the `fold0/holdout` inversion is not caused by publication-prior leakage or forward-peak quality alone, but by overfitting to `train.parquet` query spectra/encoder tokens.

### 5. External `e180-replay-roles` (1,954 unseen external Bruker timsTOF molecules, 8 models)

Evaluated on `outputs/experiments/one-model-ranker/external/e180-replay-roles/scores/` (1,894 class-2 + 60 class-3 unseen Bruker timsTOF molecules, 0% overlap with `train.parquet`, `roles.parquet`, `glacier-v14`, `glacier-roles`, and `iceberg-gen`):

| Metric (`e180-replay-roles`) | N | `r` vs LB | `ρ` vs LB | `s41` (`.442`) | `s50` (`.432`) | `s53` (`.449`) | `s56` (`.426`) | `s57` (`.405`) | `s58` (`.421`) | `s59` (`.414`) | `s60` (`.426`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1 ALL` MRR (unlisted=0) | 1,954 | −0.267 | −0.228 | `.202` | `.204` | `.202` | `.204` | `.204` | `.201` | `.203` | `.200` |
| `W1 LISTED` MRR | 558 | −0.209 | −0.228 | `.706` | `.713` | `.707` | `.715` | `.713` | `.703` | `.710` | `.696` |
| `W2 ALL` MRR (Class 3, unlisted=0) | 1,954 | −0.108 | −0.024 | `.109` | `.104` | `.110` | `.108` | `.109` | `.108` | `.111` | `.117` |
| `W1 documented` MRR (unlisted=0) | 49 | **+0.628** | **+0.743** | `.349` | `.333` | `.321` | `.315` | `.314` | `.307` | `.310` | `.322` |
| `W1 LISTED` **OOD NLL** ↓ | 558 | −0.266 | −0.371 | **1.904** | 2.003 | **1.905** | 1.923 | 1.971 | 1.921 | 1.922 | 2.048 |
| `W1 LISTED` `pmax_wrong` ↓ | 558 | **−0.707** | −0.539 | `.473` | `.510` | `.486` | `.500` | `.540` | `.485` | `.500` | `.489` |
| `W1 LISTED` `margin` | 558 | **−0.676** | **−0.635** | `12.91` | `15.17` | `13.49` | `13.53` | `14.88` | `15.06` | `15.22` | `13.78` |
| `nll_gap` (`e180 − fold0_clean`) ↓ | 558 | **−0.619** | **−0.743** | `1.098` | `1.199` | `1.288` | `1.323` | `1.350` | `1.328` | `1.336` | `1.361` |
| `mrr_gap` (`fold0_clean − e180`) ↓ | 558 | −0.472 | **−0.802** | `.145` | `.141` | `.181` | `.182` | `.182` | `.193` | `.186` | `.182` |

- **All 8 models are practically tied on unseen synthetic timsTOF (`0.200–0.204`, spread `0.004` vs `0.044` on LB):** `e180-replay-roles` contains 0 Class-1 molecules, 0 COCONUT/natural products, 97.5% undocumented synthetic compounds, and only 1.7% decoy twins (`best_spec ≥ 0.90`, vs 28.8% on timsTOF natural products).
- **OOD NLL inverts cleanly from `fold0/holdout`:** on `fold0/holdout` clean W1, `s56–s59` beat `s53` (`0.617`) and `s41` (`0.806`) on NLL (`0.586–0.620`). On external `e180-replay-roles`, **`s41` (`1.904`) and `s53` (`1.905`) achieve the two lowest OOD NLLs**, while `s60` (`2.048`), `s50` (`2.003`), and `s57` (`1.971`) degrade worst. Among all priors-on models, `s53` ranks **#1** on `e180` NLL, `nll_wrong` (`4.597`), `nll_gap`, and `mrr_gap`.

## What correlates with the board

### 1. In-distribution logit blow-up / over-sharpening (`s41–s59`)

Decomposing raw logits (`score` and `rolled`) and checkpoint weights across the 10 fold-0 trained submissions shows a strong, monotone anti-correlation between in-distribution logit separation and LB:

| Metric | Scope | Pearson `r` | `p`-value | Spearman `ρ` | `p`-value | Direction |
|---|---|---:|---:|---:|---:|---|
| `c1_t_minus_d` (`score_truth − score_decoy`, W0 novel `~msg`) | 10 fold-0 | **−0.932** | `0.00009` | **−0.927** | `0.00011` | Lower margin → higher LB |
| `tc_margin` (`score_truth − mean_score`, 1,530 `truly_clean` W0–2) | 10 fold-0 | **−0.904** | `0.00034` | **−0.903** | `0.00034` | Lower margin → higher LB |
| `all_c1_t_vs_roll` (`score_truth − rolled_truth`, W0 novel `~msg`) | 10 fold-0 | **−0.886** | `0.00064` | **−0.915** | `0.00020` | Lower gap → higher LB |
| `c2_margin` (`score_truth − mean_score`, 356 shared clean W1) | 10 fold-0 | **−0.814** | `0.00416` | **−0.867** | `0.00117` | **5/5 exact order in priors-on; 4/4 in priors-off** |
| `w_norm` (L2 norm of all checkpoint weight tensors) | 10 fold-0 | **−0.762** | `0.0104` | **−0.685** | `0.0289` | Smaller weights → higher LB |
| `tc_c2_corr_bern` (corr of ranker logit with `bernoulli`) | 10 fold-0 | **+0.699** | `0.0245` | **+0.661** | `0.0376` | Closer to upstream prior → higher LB |
| `c2_overconf` (`mean(p_max) − top1`, 356 shared clean W1) | All 12 | **−0.647** | `0.0230` | **−0.517** | `0.085` | Less overconfident → higher LB |
| `c2_wrong_nll` (NLL on `rank > 1` misses, 356 shared clean W1) | All 12 / 10 fold-0 | **−0.683 / −0.179** | `0.014` | −0.329 / −0.030 | — | Only proper loss that keeps negative sign inside `s41–s59` |

### 2. Out-of-sample test of the fitted OLS formula on Sub 60 (failed)

On `s27, s31, s41–s59`, an OLS fit on the **356 strictly leak-free shared clean molecules** (`LB_hat = 0.3871 + 0.3474 * c2_mrr − 0.0176 * c2_margin`) gave `LOOCV r = +0.856 (p = 0.0004), ρ = +0.636, RMSE = .0123`. **Tested out of sample on Sub 60 (`fold0-v14-all-cosine-e4`), it failed:** it predicted **`.444`** against actual public **`.426`** (`+0.018` miss).

Why it failed: Sub 60's `holdout-v14-deriv` lists held `139.5` candidates/list (vs `128.9` in `s41–s59`), which lowered `c2_margin` (`14.76 → 13.92`, or `14.24` on `s53`'s candidate subset) without improving LB, exposing the fragility of fitting a 2-parameter regression on 12 points. The regression formula is **withdrawn**.

Updated univariate correlations across all **11** trained fold-0 submissions (`s41–s60`):
- `c1_t_minus_d`: **`r = −0.927 (p = 0.00004), ρ = −0.888 (p = 0.00026)`**
- `c1_t_vs_roll`: **`r = −0.880 (p = 0.00035), ρ = −0.888 (p = 0.00026)`**
- `tc_margin` (1,530 clean): `r = −0.868 (p = 0.00054), ρ = −0.834 (p = 0.00143)`
- `c2_margin` (356 clean): `r = −0.779 (p = 0.00472), ρ = −0.838 (p = 0.00127)`
- `w_norm`: `r = −0.758 (p = 0.00683), ρ = −0.656 (p = 0.02838)`
- `tc_bl` (1,530 clean board-like MRR): `r = −0.674 (p = 0.02300), ρ = −0.683 (p = 0.02063)`
- `c2_mrr` (356 clean W1): `r = −0.321 (p = 0.336), ρ = −0.251`

Per-submission table (all 13 trained ranker submissions + live-code `s53` repro):

| Sub | Public LB | `c2_mrr` (356) | `c2_margin` (356) | `tc_margin` (1,530) | `c1_t_minus_d` | `c1_t_vs_roll` | `w_norm` | Eff. LR integral |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s27` | `.356` | `.725` | `15.94` | — | — | — | `167.97` | `0.18` |
| `s31` | `.412` | `.811` | `13.63` | — | — | — | `168.08` | `0.25` |
| `s41` | `.442` | `.837` | `13.22` | `13.91` | `14.19` | `14.53` | `168.18` | `0.62` |
| `s42` | `.440` | `.824` | `13.52` | `14.75` | `15.98` | `15.04` | `168.15` | `0.60` |
| `s53` | **`.449`** | `.886` | `14.76` | `14.91` | `14.85` | `14.41` | `168.38` | `0.62` |
| `s53-repro` (unsubmitted) | — | `.877` | `14.35` | — | `14.96` | `14.44` | `168.40` | `0.62` |
| `s50` | `.432` | `.829` | `15.00` | `15.93` | `16.47` | `17.58` | `171.84` | `2.47` |
| `s56` | `.426` | `.887` | `14.97` | `15.48` | `16.18` | `17.14` | `169.73` | `1.01` |
| `s60` (`all-cosine-e4`, **OOS**) | `.426` | `.869` | `13.92` | `14.71` | `15.95` | `15.92` | `170.27` | `0.63` |
| `s58` | `.421` | `.887` | `15.40` | `15.91` | `16.07` | `15.71` | `169.57` | `1.31` |
| `s59` | `.414` | `.891` | `15.82` | `16.63` | `17.84` | `18.56` | `171.30` | `1.93` |
| `s46` | `.410` | `.837` | `15.38` | `16.54` | `17.72` | `17.74` | `170.23` | `1.16` |
| `s57` | `.405` | `.884` | `16.20` | `17.13` | `18.37` | `18.35` | `171.87` | `1.86` |
| `s47` | `.402` | `.872` | `15.77` | `16.67` | `18.80` | `18.95` | `171.25` | `1.16` |

### 3. Physical mechanism — two distinct failure modes separated by shared-backbone norms

Comparing only the **164 identical-shape parameter tensors shared across all 11 checkpoints** (`blk_norm` = transformer blocks, `head_norm` = readout head) separates the 8 losing fold-0 runs into two mechanisms:

| Group | Subs | `blk_norm` | `head_norm` | `W0 all margin` | `e180` NLL ↓ | Mechanism |
|---|---|---:|---:|---:|---:|---|
| Top 3 (`.440–.449`) | `s53, s41, s42` | `101.41–101.52` | `29.96–30.08` | `13.99–15.20` | `1.904–1.905` | 4e cosine, clean feature set |
| Over-trained / constant LR (`.402–.432`) | `s50, s56, s57, s58, s59, s46, s47` | **`102.62–106.70`** | **`30.60–32.25`** | **`15.53–18.06`** | `1.921–2.003` | 1.6×–4.0× higher effective LR integral (constant/cooldown or 2× ICEBERG steps); over-sharpens on `train.parquet` query spectra |
| Cosine + all features (`.426`) | `s60` | `101.53` *(same as `s53`)* | `30.10` | `15.51` | **`2.048`** *(worst)* | Higher total `w_norm` came only from `+202k` extra input-layer params; loss is feature/candidate dilution (`−1.68` pts 356 clean W1, `−3.6` pts clean COCONUT, `−1.1` pts listed `e180`, worst OOD NLL) |

### 4. Inference-only submissions (`s43–45, s48–49, s51–52, s54–55`)

- **Depth (`s43–45`) and infra/bank-extra (`s51–52`):** all flat within `±.003` of `s41` (`.439–.442`).
- **Inference-only ICEBERG (`s48 .429`, `s49 .431`, `s54 .420`, `s55 .430`):** share identical checkpoints with `s41`/`s53`, so weight norms and unblended margins do not separate them. `s49` read negative on `truly_clean` (`−.002`; [fold0-forward-leak.md](../../../validation/runs/one-model-ranker/fold0-forward-leak.md)), and `s54` read slightly negative on `fold0/multiplex` (`−.003` all, `−.006` undoc), while `s55` was flat on Orbitrap Multiplex (`0.709` vs `s53` `0.705`) because ICEBERG's failure is timsTOF-specific.

## Non-MRR proxy search (2026-11-26)

Because we only need a reliable pre-submission signal — not necessarily MRR@25 — we systematically screened 5 families of single, zero-parameter proxies (alternative rank cutoffs `Hit@1/2/3/5/10/25`, `MRR@5`, `NDCG@25`, `AUC`, `mean_logrank`, tail ranks `q90/q95`, `rank2to5_given_miss`; calibration/NLL/optimal-`T`/entropy/overconfidence/noise-MRR; `rolled`-query gaps; unlabeled decoy prior biases; and cross-dataset gaps) across `fold0/holdout` (11 models), external `e180-replay-roles` (8 models), and external `fold0/multiplex` (10 models).

### What still failed

- **No alternative rank cutoff fixes the MRR@25 inversion:** `Hit@1` (`hoW0c ρ = −0.724`), `Hit@3` (`hoW1c −0.584`), `Hit@5` (`hoW1c −0.569`, `e180W1 −0.382`), `NDCG@25` (`hoW1c −0.282`, `e180W1 −0.359`), and `mean_logrank` (`hoW1c +0.342`, `e180W1 +0.455`) all remain flat or inverted on both `fold0/holdout` and `e180-replay-roles`.
- **Only ranking-tail metric with consistent positive sign on both external sets:** `rank2to5_given_miss` (when rank 1 is wrong, keeping truth in ranks 2–5): `e180W2 r = +0.665 (ρ = +0.587)`, `mpxW1 r = +0.388 (ρ = +0.406)`.

### Three zero-parameter proxies that pass cross-dataset & key-pair checks

| Proxy | Direction | Dataset (N) | `r` (`p`) | `ρ` (`p`) | Pairs (`\|ΔLB\|≥.005`) | Key pairs (`53>41`, `53>60`) | Cross-dataset sign match |
|---|---|---|---:|---:|---:|---|---|
| **`hoW0c_roll_t_gap`** (`score_truth − rolled_truth`, W0 clean) | Lower ↓ | `fold0` (11) | **−0.898** (`0.0002`) | **−0.843** (`0.0011`) | **44/51 (86%)** | **10/10** (`53>41` ✓, `53>60` ✓) | `hoW1c`: `r = −0.676, ρ = −0.692` (9/10 key pairs) |
| **`e180W1_overconf`** (`mean(p_max) − Hit@1`) | Lower ↓ | `e180-roles` (8) | −0.655 (`0.078`) | **−0.719** (`0.045`) | **22/27 (81%)** | **8/8** (`53>41` ✓, `53>60` ✓) | `hoW1c` (13 models incl. `s27/s31`): `ρ = −0.462`; paired `ent_wrong` positive on **all 3 sets** (`e180 r = +0.784, p = 0.021`; `mpx r = +0.550` #1; `hoW1c r = +0.403`) |
| **`e180W1_dec_zbias_coconut`** / **`_natural_products`** *(unlabeled!)* | Higher ↑ | `e180-roles` (8) | **+0.721** (`0.044`) / `+0.702` | **+0.755** (`0.031`) / `+0.659` | **21/27 (78%)** | **8/8** (`53>41` ✓, `53>60` ✓) | `mpx`: `r = +0.457, ρ = +0.394` (`s46 = −0.030`); `fold0` `timstof==0`: `r = +0.445, ρ = +0.383` (**all 3 sets**) |

Per-model values (all 11 trained fold-0 submissions + live-code control `s53-repro`):

| Sub | Public LB | `hoW0c_roll_t_gap` ↓ | `e180_overconf` ↓ | `e180_ent_wrong` ↑ | `e180_zCoc` ↑ | `e180_zNP` ↑ | `mpx_ent_wrong` ↑ | `mpx_zCoc` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s53`** | **`.449`** | **`13.07`** | **`0.059`** | `1.792` | **`+0.617`** | **`+0.652`** | `1.562` | `+0.249` |
| **`s41`** | **`.442`** | **`13.14`** | **`0.061`** | **`1.842`** | **`+0.610`** | **`+0.582`** | `1.510` | `+0.234` |
| `s42` | `.440` | **`12.95`** | — | — | — | — | `1.634` | `+0.087` |
| `s50` | `.432` | `16.04` | `0.099` | `1.687` | `+0.409` | `+0.385` | `1.508` | `+0.075` |
| `s56` | `.426` | `15.19` | `0.067` | `1.714` | `+0.509` | `+0.523` | `1.499` | `+0.274` |
| `s60` | `.426` | `15.14` | `0.068` | `1.714` | `+0.449` | `+0.488` | — | — |
| `s58` | `.421` | `14.67` | `0.067` | `1.770` | `+0.584` | `+0.597` | `1.542` | `+0.172` |
| `s59` | `.414` | `17.65` | `0.080` | `1.713` | **`−0.034`** | **`−0.017`** | `1.297` | `+0.155` |
| `s46` | `.410` | `16.44` | — | — | — | — | `1.555` | **`−0.030`** |
| `s57` | `.405` | `17.87` | `0.108` | `1.574` | `+0.226` | `+0.248` | `1.302` | `+0.094` |
| `s47` | `.402` | `17.09` | — | — | — | — | `1.501` | `+0.143` |
| `s53-repro` | *(live)* | `13.58` | `0.064` | `1.786` | `+0.717` | `+0.763` | — | — |

- **Zero-weight rank average `RankAvg(−e180_overconf, +e180_zCoc)`** across the 8 `e180`-scored models achieves **`ρ = +0.778 (p = 0.023), τ = +0.618`, `22/27` pairs**, ordering `s53 (.449) > s41 (.442) > s58 > s56 > s60 > s50 > s59 (.414) > s57 (.405)`.
- **Why `e180_zCoc` / `e180_zNP` separates so sharply (modeling discovery):** in `fold0/holdout`, `condition_vector[:, -1]` passes `timstof` directly while 82% of timsTOF rows are synthetic `enveda-180` (`P(coconut | timstof=1) = 0.108` vs `0.443` for `timstof=0`, and `fold0` `enveda-180` is 77% `[M+H]+` / 18% `[M-H]-`). Every ranker flips its COCONUT decoy z-bias by `−0.75σ` on `fold0` `enveda-180` (`+0.47 → −0.28`). On external `e180-replay-roles` (which is 80% non-`[M+H]+` adducts: 38.5% `[M-H2O+H]+`, 14.7% `[M+NH4]+`, 14.5% `[M-2H2O+H]+`, typical of hydroxylated natural products), `s53` (`+0.617`) and `s41` (`+0.610`) preserve positive natural-product preference, whereas longer/constant-LR and multi-feature runs erode it (`s60 +0.449`, `s50 +0.409`, `s57 +0.226`, `s59 −0.034`).
- **Anti-Goodhart caveat:** `hoW0c_roll_t_gap`, `e180_overconf`, and `e180_zCoc` are **pre-submission decision gates, not training/inference objectives** (scaling logits down or blindly boosting COCONUT can game them without real skill, and early weak models `s27/s31` also have low `roll_t_gap`). Always pair them with a clean MRR / OOD NLL skill floor.

## Next actions

*(Superseded on 2026-11-27; see [ood-validation.md](ood-validation.md#actionable-2-stage-validation-procedure) for current 2-stage validation.)*

1. **Use a 3-gate pre-submission decision rule (0 GPU cost on saved caches; 3/3 top runs & `s53-repro` pass, 8/8 losing trained fold-0 runs rejected):**
   - **Gate 1 (Skill floor — blocks weak models like `s27/s31` and candidate dilution like `s60`):** `356 shared clean W1 MRR ≥ 0.885` (match `s53`), `e180-replay-roles` W1 LISTED MRR `≥ 0.705`, and `e180-replay-roles` W1 NLL `≤ 1.91`.
   - **Gate 2 (OOD calibration & query-overfitting ceiling):** `hoW0c_roll_t_gap ≤ 14.0` (`s41/s42/s53/repro = 12.95–13.58`; all 8 losers `14.67–17.87`), `e180W1_overconf ≤ 0.065` (`s53/s41/repro = 0.059–0.064`; all losers `0.067–0.108`), `e180W1_ent_wrong ≥ 1.78`, and `blk_norm ≤ 102`.
   - **Gate 3 (External timsTOF natural-product prior retention — unlabeled):** `e180W1_dec_zbias_coconut ≥ 0.60` and `e180W1_dec_zbias_natural_products ≥ 0.58` (`s53/s41/repro ≥ +0.61/+0.58`; all 6 `e180`-scored losers `< 0.60`, down to `−0.034`).
2. **Test the direct modeling lever uncovered by Gate 3:** drop/mask the `timstof` feature in `condition_vector` and/or lower `e180_weight` on `s53`'s 4e cosine recipe so the ranker stops learning the spurious `timstof=1 ⇒ not natural product` shortcut (`−0.75σ` shift).
3. **Score the one remaining untested external timsTOF axis when a GPU slot opens (~2 min GPU):** complete forward predictions and score `s41–s60` on **`timstof-eval`** (99 real Bruker timsTOF plant/plasma spike-in Class-1 queries + 59 `enveda-np-examples` NPs with `bank-extra`), where Class-1 cross-instrument lookups and a 28.8% NP decoy-twin rate actually exist.

## Sources

- Submissions and board scores: [docs/validation/submissions.yaml](../../../validation/submissions.yaml), `outputs/kaggle/ranker-roles/ship-v14-libmatch-cool-e6-05.log` (sub 59 = `.414`).
- Fold-0 score parquets: `outputs/experiments/one-model-ranker/runs/*/scores-fold0.parquet`, `runs/best-epoch-bands-e8.parquet`, `runs/fold0-v14-libmatch-cool-e6-0.5/scores-heldout-last.parquet`, `runs/{full-e4,referenced-class1-e4}/scores-validation.parquet`.
- External timsTOF scores: `outputs/experiments/one-model-ranker/external/e180-replay-roles/scores/*.parquet`.
- Checkpoints & code snapshots: `outputs/kaggle/ranker-roles/dataset-*/`, `outputs/kaggle/ranker-inference/dataset*/`.
- Clean split records: `outputs/experiments/forward-models/glacier-finetune-all-adducts-tail/held_out.parquet`, `outputs/experiments/forward-models/iceberg-gen/data/rows.parquet`, `outputs/experiments/one-model-ranker/fold0/holdout/molecules.parquet`, `outputs/experiments/one-model-ranker/validation/molecules.parquet`, `outputs/experiments/one-model-ranker/fold0/multiplex/`.
