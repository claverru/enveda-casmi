# Library match, analogue match and the sub 50-55 board reads (2026-11-23 to 25)

Finished fold-0 ranker runs and board reads moved from the [ranker queue](../../../ongoing/ranker-queue.md). Sets and fixes: [fold-0 sets](../../../ongoing/ranker-fold0.md), [implementation](implementation.md#class-3-fingerprint-ranks-2026-11-24); earlier fold-0 arms: [role-table GLACIER runs](fold0-glacier-roles.md). Audit of these submissions: [libmatch submission audit](../../../research/review/2026-11-25-libmatch-submission-audit.md).

## Where it stands (2026-11-23 evening, as written then)

- Latest board candidate: `fold0-glacier-roles-bands-constant` epoch 8 (energy bands and match statistics on the
  role-table GLACIER), submission 50, public .432 against .442 for submission 41 (`fold0-full-e4`)
  ([runs](fold0-glacier-roles.md)).
- Ranker B (`fold0-glacier-roles-bands-priors`, bands plus `--extra-priors`): best checkpoint constant epoch 8, in-loop
  board-like .6143 against A's .6141; its cooldown (e8, half an epoch) .6080. Paired read against A not run yet.
- Submission 52 (sub 41 plus the [bank extra](../../../ongoing/bank-refresh.md)), public .442, is the board base for the next slots.
- Submission 53 is sub 52 with `fold0-priors-e4`: 41's recipe plus depositor and adduct priors, no reference peaks
  or ICEBERG. On clean fold 0 against 41 it read board-like +.5 ± .3 and class 2 novel undocumented +1.2 ± .7
  ([forward leak](fold0-forward-leak.md)). Board: visible .830 (52: .823), rank 1
  changed on 32 of 400 against 52, public **.449**, +.007 against 52 and −.002 against sub 38 (.451). It is the best
  one-model ranker so far, so the priors are now always on in the ranker code. The kernel's priors stage took 714 s, all of it
  reading the 838 MB parquet (0.8 s locally), so speed it up before the next priors kernel.
- Submission 54 is sub 52 with GLACIER and ICEBERG peaks blended per 16-peak energy block (max-normalised):
  visible .818, rank 1 changed on 47 of 400, public **.420**, −.022 against 52. Averaging the forward models' peaks
  hurts a ranker trained on GLACIER peaks alone. The L1 version on sub 53 (L1 GLACIER + L1 ICEBERG², ICEBERG on open
  lists only, two-pass scoring) is submission 55, submitted 2026-11-24 21:03: visible .830 (53: .830), 2 of 400 lists
  open, rank 1 unchanged against 53; public **.430**, −.019 against 53. Inference-only ICEBERG peak blends are closed
  for the one-model ranker (subs 49, 54, 55 all lost .011-.022).

## Library match, analogue match and the recall gate (2026-11-25)


- **Direct raw-peak library matching (`--library-match`, run 2026-11-25):** `crossencoder/library_match.py`, `build_crossencoder_caches.py {bank-peaks,library-match}`, `train_crossencoder.py fit --library-match`, `export_bank_extra.py` (`bank_peaks/`), and `predict_ranker.py --bank-peaks`. Seven per-candidate raw-peak spectral entropy features (`direct`, `same_adduct`, `shifted`, `query_mean`, `matched_peaks`, `exactness`, `gap`) across all allowed `train + bank-extra` spectra, without overwriting GLACIER peaks. Built `bank-peaks-roles/bank_peaks/` (25 s, 1.5 GB), `bank-extra-roles/dataset/bank_peaks/` (4 s, 65 MB), and `fold0/holdout/packs/roles/library-match.parquet` (73 s, 21 MB).
  - **Constant LR (`fold0-libmatch-constant` + `-r5`, `PATIENCE=4`):** in-loop unbiased `board_like_mrr25` across epochs 1–7: `.5954, .6128, .6151 (best), .6132, .6037, .6100, .6056` (stop at 7).
  - **Cooldowns from Epoch 3:** **0.5-epoch (`fold0-libmatch-cool-e3-0.5`) `.6233` (pick)** vs 1.0-epoch (`fold0-libmatch-cool-e3-1.0`) `.6152`.
  - **Unbiased paired read (`novel & ~massspecgym_train`, 17,028 lists / 7,258 molecules; `read-unbiased-vs-roles.json`), `fold0-libmatch-cool-e3-0.5` vs `best-epoch-baseline-e8`:** board-like **`+1.5 ± 0.2`** (`.623` vs `.608`, and `+.9` over `bands-e8` `.614`); class 1 novel **`+4.5 ± 0.5`** (exact copy **`+10.6 ± 0.9`** to **`.998`**, timsTOF **`1.000`**; no copy **`+3.0 ± 0.5`** to `.711`); class 2 novel undoc **`+1.3 ± 0.2`** (`.825`); class 3 novel **`+0.2 ± 0.1`** (`.410`). TimsTOF board-like **`+1.8 ± 0.2`** (`.639`); best spectral score `< 0.9` board-like **`+1.4 ± 0.2`** (`.605`).
  - **Truly clean paired read (`held_out.parquet & ~massspecgym_train`, 1,961 lists / 882 molecules) vs sub 53 (`fold0-priors-e4`, `.449`):** board-like **`+0.9 ± 0.4`** (`.566` vs `.557`), exact copy **`+20.2 ± 3.5`** (`1.000` vs `.798`, 65/65 ranked #1), class 2 novel undoc **`+1.5 ± 0.8`** (`.779` vs `.764`), class 2 novel all **`+1.5 ± 0.6`** (`.837` vs `.822`), class 3 **`-0.1 ± 0.4`** (`.281`). Ready for local visible replay and Kaggle packaging (`casmi-glacier-roles` + `bank_peaks` dataset).
- **Cross-mass library analogue propagation (`--analogue-match`, run 2026-11-25 on top of `--library-match`):** `crossencoder/analogue_match.py`, `build_crossencoder_caches.py analogue-match`, `train_crossencoder.py fit --analogue-match`, and `predict_ranker.py` (reuses `--bank-peaks` + `bank_extra`'s `bank_peaks/` — zero new Kaggle datasets). Strictly cross-mass (`0.05..200 Da`, top-80 foreign analogues, 1 rep per structure × polarity), 11 per-candidate scalars (`ap3/6/1_for`, `best_tan_for`, `wmean_tan_for`, `top1_tan_for`, 24-edit biochemical mass-shift `chem_ap3_for` / `chem_sim_for`, plus list-relative `ap3/6_for_gap`, `ap3_for_rr`; 10% family dropout in training). Built `fold0/holdout/packs/roles/analogue-match.parquet` in 15.9 min (`206 MB`, 8.81M rows; standalone `ap3_for` class-2 novel undoc MRR@25 `.335`).
  - **Constant LR (`fold0-libmatch-anamatch-constant`, `PATIENCE=4`):** in-loop unbiased `board_like_mrr25` epochs 1–10: `.6030, .6174, .6148, .6213, .6085, .6273 (best), .6245, .6252, .6042, .6206` (stop at 10). Cooldown `cool-e6-0.5` read `.6153` (lifted C3 to `.422` but overfit C1 no-copy), so **Epoch 6 (`epoch-6.ckpt`) is the pick**.
  - **Unbiased paired read (`novel & ~massspecgym_train`, 17,028 lists / 7,258 molecules; `read-unbiased-vs-libmatch.json`), `epoch-6` vs `fold0-libmatch-cool-e3-0.5` / `baseline-e8`:** board-like **`.627`** (**`+0.4 ± 0.1`** vs `libmatch-cool-0.5`, **`+1.9 ± 0.2`** vs `baseline-e8`), timsTOF **`.642`** (`+0.3 ± 0.1` / `+2.1 ± 0.2`), class 1 exact copy **`.998`** (`1.000` timsTOF), class 1 no copy **`.714`** (`+0.4 ± 0.4` / `+3.4 ± 0.6`), class 2 novel undoc **`.826`** (`+0.5 ± 0.2` timsTOF vs `libmatch-cool-0.5`, `+1.4 ± 0.2` vs `baseline-e8`), class 3 novel **`.417`** (**`+0.6 ± 0.2`** vs `libmatch-cool-0.5`, **`+2.0 ± 0.6`** on novel COCONUT class 3 `.106 → .126`).
  - **Truly clean paired read (`882` molecules) vs sub 53 (`fold0-priors-e4`, `.449`):** board-like **`.573`** (**`+1.6 ± 0.5`** vs sub 53, up from `libmatch-cool-0.5`'s `+0.9 ± 0.4`), exact copy **`1.000`** (`+20.2 ± 3.5`), class 1 no copy **`.838`** (`+1.5 ± 1.0`), class 2 novel undoc **`.777`** (`+1.3 ± 0.8`), class 3 novel **`.290`** (`+0.8 ± 0.5`).
- **Lever #3 recall gate (CPU, 2026-11-25):** strict 1-step biosynthetic transforms (`±OH, ±Me, ±Ac, ±H2, ±H2O, ±CO2, ±sugar, ±prenyl, ±OMe`, terminal-H guarded) find a 1-step parent in `train ∪ COCONUT` for **137 / 329 (41.6%)** of our missing fold-0 class-3 novel COCONUT truths (lifting potential recall from `16.7%` → `51.4%`), vs only `3.8%` on missing non-COCONUT truths. Gate cleared; queued for Wave B.
