# Native ranker design (2026-12-04)

Historical: the design behind the closed [native ranker line](native-ranker-line.md) (S103–S109); every native ranker lost to the token ranker on the board. Code paths below point at the tree of 2026-12-04.

> [!IMPORTANT]
> **Status:** Swarm-verified against the live codebase, all 5 `fold{0..4}-definitive` caches, `data/raw/test.parquet`, and CPU PyTorch autograd/shape/FLOP/VRAM checks with **zero open defects**.
>
> **Core principles:**
> 1. **Information-safe native DL inputs:** Preserve every non-derivable physical, retrieval, and chemical signal in a clean deep-learning representation (`formula_match`, `in_spectral/spectral_score`, `in_novo/novo_share`, `mass_error`, `adduct_ll`, spectral-gated `E_spec`, full 4,096-d `(p, log p, log(1−p))` fingerprint interaction with step-0 Bernoulli parity) while dropping legacy GBDT/stacker crutches (`wide_match[16]`, `*_reciprocal`, `top64`, `condition[21]`, `raw_rank/slot`, `encoder`, `--derivatives` training features).
> 2. **Tier 1 (`predicted-merged-tokens/`) is the sole architecture:** Live probing of `ConditionedGlacier` proved Tier-2 `hidden`/`root` is severely contaminated by `instrument_embedder`, diverges across 20/40/60 eV fragment trees, and fans out 1-to-26 across H-shifts. Tier 1 (`predicted-merged-tokens/`) is already on disk across all 5 folds (`0` extra GPU cache hours, `0` extra Kaggle GLACIER pass) and beats `wide_match` on W1 COCONUT.
> 3. **Optional Phase-1 pretraining:** Standalone direct training on clean non-`enveda-180` packs (Section 4) is the complete default path. **Phase-1 pure-physics pretraining (Section 5) is explicitly optional.** Upstream models remain frozen for Dec 7.

---

## System Overview

```mermaid
flowchart TD
    QRaw["Query Stratified Peaks R=64: (m/z, measured NL, sqrt I, CE band, adduct; q_class routing only)"] --> SpecEnc["Stage A: 1D Spectrum Transformer (2L, D=256, fp64 Fourier, pairwise dm+adduct+CE bias)"]
    SpecEnc --> QMem["Query Latents Q: (B, R, 256) + dm_bias"]

    CandFrag["Candidate Peaks (B, C, M<=3, K=48): predicted-merged-tokens/ (m/z, cand NL, h20/40/60)"] --> DiffKernel["Stage B: Bidirectional fp32 Kernel (2-tier m(r) routing, 14 RBFs, alpha recall + beta strong-absent)"]
    QMem --> DiffKernel
    DiffKernel --> PairInit["2D Pair Tensor Z0: (B, C, R, 64)"]
    DiffKernel --> RevCand["Reverse Precision State rev_cand_state: (B, C, 256)"]

    FP["Full 4,096-d (p, log p, log 1-p) + Candidate Bits + frozen bit_table (179.7k params, fp32 bmm)"] --> CandInit["Candidate State S0: (B, C, 256)"]
    FP --> BernSkip["Un-squashed center_max Bernoulli Skip: beta_bern * cal_bern_c"]
    RevCand --> CandInit
    Prov["Provenance[8]: in_spec, spec_score, in_novo, novo_share, mass_err, formula_match, adduct_ll[2]"] --> CandInit
    Prov --> ESpec["Spectral-Gated Edge Bias: E_spec = Tanimoto(b_i,b_j) * spec_score_j.clamp(0)"]

    PairInit --> AxialLoop["Stage C: 4x Axial Evoformer (Row Attn + FiLM -> Col Attn + NULL sink -> Pool -> Set Attn + E_spec)"]
    CandInit --> AxialLoop
    ESpec --> AxialLoop

    AxialLoop --> SPhys["Pure-Physics State S_phys: (B, C, 256)"]
    SPhys --> PhysLogit["s_phys = phys_head(S_phys) + beta_bern * cal_bern_c (L_phys, 0 extra passes)"]
    BernSkip --> PhysLogit

    SPhys --> PriorReader["Stage D: 2x Cross-Candidate PriorReader on (S_phys, db_priors[14], phys_gap, phys_prob)"]
    DBPriors["External DB Metadata: db_priors[14] (list-level prior_drop=0.50, ABSENT_PRIORS preserved)"] --> PriorReader
    PhysLogit --> FinalScore["s_final = s_phys + active * delta_prior"]
    PriorReader --> FinalScore

    LPeak["Train-Only Dedicated C=1 Pass: masked q_sqrt_h -> SpecEnc -> Kernel(C=1) -> Block0 RowAttn -> L_peak"] -.->|"0 decoy leak, 0 ranking shift"| SpecEnc
    OptPre["OPTIONAL Section 5: Phase-1 Pure-Physics Pretraining (5 OOF packs incl. e180, 0 priors)"] -.->|"Optional init"| AxialLoop
```

---

## 1. Feature-by-Feature Information-Retention Audit

Every incumbent S94/S98 input was audited against `src/enveda_casmi/crossencoder/` and live `fold0..4-definitive` holdout packs (`28,492` non-`enveda-180` mols, `6.47M` candidate rows across W0/W1/W2) + `data/raw/test.parquet` (`400` mols, `1,213` spectra) so **no non-derivable signal is silently lost**.

### 1.1 Query Inputs

| Incumbent Input | Code Ref | Empirical / Structural Audit | Verdict |
|---|---|---|---|
| `raw_mz`, `raw_height` | [peaks.py](src/enveda_casmi/crossencoder/peaks.py#L108-L110), [L179-L197](src/enveda_casmi/crossencoder/peaks.py#L179-L197) | Top-4-spectra selection drops `≥ 1` CE band on `46.8%` of multi-band COCONUT and covers only `84.36%` of `match_mz` sqrt-mass in `128` tokens. | **RE-REPRESENT** → `R = 64` `(slot, CE_band)`-stratified, within-bucket `0.01 Da`-merged peaks (`88.34%` sqrt-mass / `95.25%` linear-mass of `match_mz` in `2×` fewer tokens) + per-peak measured `precursor_mz`. |
| `raw_rank`, `raw_slot` | [peaks.py](src/enveda_casmi/crossencoder/peaks.py#L110-L111), [L198-L199](src/enveda_casmi/crossencoder/peaks.py#L198-L199) | `raw_rank` is redundant given continuous `sqrt(h)` + 1D Spec-Attn; `raw_slot` (`0..3`) leaks spectrum count. | **DROP** |
| `raw_class` | [peaks.py](src/enveda_casmi/crossencoder/peaks.py#L112), [batches.py](src/enveda_casmi/crossencoder/batches.py#L207-L209) | Encodes `adduct * 4 + inst` (`0..39`). Instrument leaks library; adduct is ionization physics; `(adduct, inst)` is needed only for multi-slot kernel routing. | **RE-REPRESENT** → split into `q_adduct` (`0..10`, enters `spec_encoder`) and `q_class` (`-1` or `0..39`, **kernel slot-routing only**, never embedded). |
| `match_mz/height/class`, `match_band_*` | [peaks.py](src/enveda_casmi/crossencoder/peaks.py#L114-L178) | Fed only fixed-`0.01 Da` `peak_matches` / `wide_match`. `K = 48 × R = 64` beats `300 × 256` `wide_match` on W1 COCONUT (`0.2727` vs `0.2563` entropy MRR@25). | **DROP** |
| `condition` (`21-d`) | [store.py](src/enveda_casmi/crossencoder/store.py#L47-L51), [peaks.py](src/enveda_casmi/crossencoder/peaks.py#L204-L221) | `[0:10]` GLACIER adduct fracs, `[10]` non-GLACIER frac (`0.0` on all holdout & `test.parquet`), `[11:19]` + `[20]` already zeroed by `BLINDED_FEATURES`, `[19]` broken averaged `precursor_mz/1000` (`63.4%` wrong). Adduct distribution is fully preserved by per-peak `q_adduct` + `adduct_ll`. | **DROP** |
| `probabilities` (`4,096`) | [batches.py](src/enveda_casmi/crossencoder/batches.py#L194) | Blended 0.5 encoder + 0.5 MIST (`BIT_WORLDS = (0, 1, 1)`). Core non-derivable signal. | **KEEP-AS-NATIVE-DL** (full 4,096-d `(p, log p, log(1−p))` in `fp_interaction`). |
| `top64` flags + `bit_table` | [model.py](src/enveda_casmi/crossencoder/model.py#L687-L703) | `top64` discards 98.4% of bits; `bit_table` `(4096, 512)` is **`0.9956` cosine-aligned** (`std = 0.0015`) across folds 0–4. | **RE-REPRESENT** → drop `top64`; project all 4,096 query-modulated bit channels through `bit_table @ W_e` (`512 → 64`, `32.8k` params). |
| `top_formulas.npy` | [candidates.py](src/enveda_casmi/crossencoder/candidates.py#L693) | Upstream formula-head + kNN vote hash; enters via `formula_match`. | **KEEP-AS-NATIVE-DL** (via `formula_match` in `provenance[8]`). |
| Encoder tokens (`peaks.npy`, `128×512`) | [batches.py](src/enveda_casmi/crossencoder/batches.py#L167-L173) | Closed failure (`S90 +.006` LB when dropped; carries `e180`/instrument shift). | **DROP** |

### 1.2 Candidate Inputs — Peaks, Fingerprints, All 10 `SCALARS`, All 16 `PRIORS` & Derivatives

| Incumbent Input | Code Ref | Empirical / Structural Audit | Verdict |
|---|---|---|---|
| `fingerprints` (`4,096` bits) | [batches.py](src/enveda_casmi/crossencoder/batches.py#L432-L433) | Core molecular structure representation. | **KEEP-AS-NATIVE-DL** |
| `bernoulli_scores` + `match_features[4]` | [matching.py](src/enveda_casmi/crossencoder/matching.py#L35-L51) | Bernoulli (`.473` board-like alone) is linear in `(log p, log(1−p))`; `match_features[4]` are nonlinear ratios dividing by `√|b|`, `|b|`, `‖p‖`, `Σp` (standalone W1 COCONUT MRR@25: `bern 0.3143`, `cos 0.2889`, `prec 0.2886`, `rec 0.2509`). | **RE-REPRESENT** inside `fp_interaction` (§2.3): positive per-bit calibrated Bernoulli + exact `fp32` ratios + un-squashed `beta_bern * cal_bern_c` skip into `s_phys`. |
| GLACIER tokens (`predicted-merged-tokens/` vs `predicted-wide-tokens/`) | [store.py](src/enveda_casmi/crossencoder/store.py#L144), [batches.py](src/enveda_casmi/crossencoder/batches.py#L235-L287) | `predicted-merged-tokens/` (`48` merged peaks × `3` CEs, **already on disk across all 5 folds**, `99.3%` filled) retains `91.0%` linear / `71.3%` sqrt mass vs `predicted-wide-tokens/`'s `79.4%` / `47.4%`. | **KEEP-AS-NATIVE-DL** (`predicted-merged-tokens/` only; **DROP** `predicted-wide-tokens/` and fixed-`0.01 Da` `predicted_match_features`). |
| `wide_match[16]` | [wide_match.py](src/enveda_casmi/crossencoder/wide_match.py#L45-L68) | On W1 COCONUT, `K = 48 merged × R = 64` has `r = 0.974` cosine / `r = 0.949` entropy correlation with `300 × 256` `wide_match` and **beats** it (`0.2727` vs `0.2563` entropy MRR@25; `0.2593` vs `0.2476` cosine). Bidirectional kernel also adds NL, CE-band, and `±H` matching + `strong_absent` precision. | **DROP** (zero info loss; saves `~7–10 min` Kaggle CPU). |
| `SCALARS[0]` `in_spectral` | [store.py](src/enveda_casmi/crossencoder/store.py#L329) | Clean absent/present boundary (`89.1%` absent vs `10.9%` present, `min(ss|in_s) = 0.1678`, `0` violations across `6.47M` rows). | **KEEP-AS-NATIVE-DL** (`provenance[0]`; zeroed on `rolled=True`). |
| `SCALARS[1]` `spectral_score` | [extra.py](src/enveda_casmi/crossencoder/extra.py#L107) | Max bank spectrum-embedding cosine — 100% non-derivable from peaks/bits. | **KEEP-AS-NATIVE-DL** (`provenance[1]` + `E_spec`; zeroed on `rolled=True`). |
| `SCALARS[2]` `spectral_reciprocal` | [store.py](src/enveda_casmi/crossencoder/store.py#L331) | `0` rank-order violations across `710,484` spectral rows; Set-Attn sees all `spectral_score` directly. | **DROP** |
| `SCALARS[3]` `fingerprint_reciprocal` | [store.py](src/enveda_casmi/crossencoder/store.py#L332-L336) | **Leaks 4 DB priors** (`substances +0.763`, `log_cid +0.238`, `coconut +0.158`, `articles +0.082`) from `preranker.json` past `prior_drop`. | **DROP (MANDATORY)** |
| `SCALARS[4]` `in_novo` | [store.py](src/enveda_casmi/crossencoder/store.py#L337) | Clean absent/present flag (`min(ns|in_n) = 0.015625`, `0` violations across `6.47M` rows). | **KEEP-AS-NATIVE-DL** (`provenance[2]`; zeroed on `novo_blind` or `rolled=True`). |
| `SCALARS[5]` `novo_share` | [candidates.py](src/enveda_casmi/crossencoder/candidates.py#L387) | Autoregressive graph-decoder posterior share — 100% non-derivable from peaks/bits. | **KEEP-AS-NATIVE-DL** (`provenance[3]`; zeroed on `novo_blind` or `rolled=True`). |
| `SCALARS[6]` `novo_reciprocal` | [store.py](src/enveda_casmi/crossencoder/store.py#L339) | `86%` ties at `count = 1` (arbitrary tie-break noise). | **DROP** |
| `SCALARS[7]` `mass_error` | [store.py](src/enveda_casmi/crossencoder/store.py#L340-L344) | Verified `molecules["mass"] == median(measured neutral_mass)` (`max_abs_diff = 0.0` across `64,246` fold0 mols, zero truth leak). Unsigned `min(abs_ppm/10, 1)`: truth `0.066` vs diff-formula decoy `0.334`; finer than `0.003 Da` kernel. (Never `signed_ppm`: `−0.62 ppm` timsTOF shift.) | **KEEP-AS-NATIVE-DL** (`provenance[4]`; zeroed on `rolled=True`). |
| `SCALARS[8]` `formula_match` | [candidates.py](src/enveda_casmi/crossencoder/candidates.py#L693) | `78.4%` W0 / `78.9%` W1 / `72.7%` W2 lists have `> 1` formula (`avg 25.6` wrong-formula decoys/list). Separates truth vs diff-formula decoy **`92.9% vs 2.6%` (W0), `78.9% vs 7.3%` (W1), `97.2% vs 1.1%` (W2)** — non-recoverable from Morgan bits! *(Never add un-gated `same_formula(i,j)` edge bias: verified `95.5%` W1 / `96.9%` W2 query-blind list-centrality shortcut!)* | **KEEP-AS-NATIVE-DL** (`provenance[5]`; zeroed on `rolled=True`). |
| `SCALARS[9]` `neighbour` | [candidates.py](src/enveda_casmi/crossencoder/candidates.py#L668-L676) | Helps (`+0.0016` MRR@25) specifically when `max_ss >= 0.85` (truth `0.396` vs decoy `0.295`). *(Never add un-gated `Tanimoto(b_i,b_j)`: verified `71.45%` query-blind cluster-centrality shortcut!)* | **RE-REPRESENT** → spectral-gated pairwise Set-Attn bias `E_spec[i,j] = Tanimoto(b_i, b_j) * spectral_score_j.clamp(min=0) * (i != j)` (`4` params/layer, strictly `0` when `spectral_score_j <= 0` or `rolled=True`). |
| `PRIORS[0:8]` + `DEPOSITOR_CLASSES[0:6]` (`14-d`) | [store.py](src/enveda_casmi/crossencoder/store.py#L54-L63), [priors.py](src/enveda_casmi/crossencoder/priors.py#L16-L23) | Non-derivable external DB world knowledge (`+.007` LB S53; keep `bank` here since `31.3%` W0 truths have `bank=1 & in_spectral=0`). | **KEEP-AS-NATIVE-DL** — **Late `PriorReader` ONLY** (`db_priors[14]`), banned from 2D physics tower, list-level `prior_drop = 0.50`. |
| `adduct_present`, `adduct_absent` (`priors[..., 14:16]`) | [priors.py](src/enveda_casmi/crossencoder/priors.py#L134-L142), [L302-L306](src/enveda_casmi/crossencoder/priors.py#L302-L306) | Pure ionization physics (`blind_counts=True` when `blind_instrument=True`; never masked by `prior_masked`). W1 (`n=3000`): `truth − decoy_mean = +0.0434` (`75.0%` positive) vs `−0.0093` on rolled partner. | **KEEP-AS-NATIVE-DL** — move into physical **`provenance[6:8]`** (decoupled from `--exclude priors`; zeroed on `rolled=True`). |
| `derivatives` training features vs zero-shot pool | [predict_ranker.py](scripts/pipeline/predict_ranker.py#L282-L294) | Training features caused `S99 −.022`; zero-shot candidate pool at inference gave `+.006` (S65–S98). | **DROP** training features; **KEEP** unconditional zero-shot `write_derivatives` at inference. |

### 1.3 Why Tier 2 (GLACIER `hidden`/`root`) Is Cut

Live CPU probing of `glacier-fold0-fixed/dataset/glacier.pt` ([glacier/training.py](src/enveda_casmi/glacier/training.py#L84-L119), [glacier/model.py](src/enveda_casmi/glacier/model.py#L349-L398)) proved three disqualifying blockers:
1. **Severe `instrument_embedder` contamination (breaks instrument blinding):** `instrument_embedder` is a `(4, 4)` orthogonal matrix (`L2 = 1.4142`) concatenated to every atom node before Graphormer. On real molecules, `||root(mol0, Orbitrap) − root(mol0, QTOF)|| = 0.6796` exceeds the inter-molecule distance `||root(mol0, Orbitrap) − root(mol1, Orbitrap)|| = 0.6758` (coumarin vs quercetin), and `(Orb − QTOF)` is `0.7941` cosine-aligned across distinct molecules — making `instrument_id` linearly separable from both `root` and `hidden`.
2. **3-energy pass structural divergence:** `ConditionedGlacier` runs 3 separate passes (`20/40/60 eV`) with energy entering before `breakpoints()`, producing `45%` non-overlapping fragment trees (`|20 ∩ 60| = 109` vs `|20 ∪ 40 ∪ 60| = 198`) and `||root(20) − root(60)|| = 0.7357`.
3. **1-to-26 many-to-many H-shift fan-out:** `output_map` maps each fragment slot to `26` `(charge × H-shift)` peaks (`−6H..+6H`) and `packed_rows()` merges colliding `m/z` across fragments, so no 1-to-1 `hidden_k ↔ peak_k` alignment exists.

**Decision:** Ship **Tier 1 (`predicted-merged-tokens/`)** as the definitive, instrument-clean architecture.

---

## 2. Native Data Contract, Multi-Condition Routing & Fingerprint Interaction

### 2.1 Additive Energy-Stratified Query Cache (`~2 min` CPU / 5 packs, `< 300 MB`, Zero `RULE_VERSIONS` Bump)

Built identically in training and `predict_ranker.py` from `spectra` + `condition_slots.npy`:
- **Primary buckets `(slot_m, ce_band)`:** Match each spectrum to `condition_slots` (exact `(adduct_idx, inst_idx)` first, else same `adduct_idx`), bucket by `(slot_m, ce_band)` with `ce_band ∈ {0: e ≤ 0 unk, 1: 0 < e ≤ 30, 2: 30 < e ≤ 50, 3: e > 50}`, base-peak-normalize each spectrum, `0.01 Da`-merge keeping max intensity and that peak's exact **measured `spectra["precursor_mz"]`** ([peaks.py](src/enveda_casmi/crossencoder/peaks.py#L106); `100.00%` finite & `> 0` across all `415,397` holdout spectra and `data/raw/test.parquet`).
- **Capped fallback bucket `(-1, 0)` for unmapped spectra (`> 3`rd adduct or non-GLACIER `OTHER`):** First `0.01 Da`-merge separately per distinct `(adduct_str, ce_band)` (never cross-merging different `precursor_mz` values), then pool into **one** fallback bucket sorted by relative height with `cap(fallback) = 8` whenever primary buckets exist (water-filling unused quota back to primary buckets), or `cap = 64` if `0` primary buckets exist.
- **Stored `(N_mol, 64)` arrays:** `strat_mz.npy` (`f32`), `strat_precursor_mz.npy` (`f32`), `strat_height.npy` (`f16`), `strat_ce_band.npy` (`i8`), `strat_adduct.npy` (`i8`: `0..9` GLACIER, `10` `OTHER`, `-1` pad), `strat_class.npy` (`i16`: `0..39` or `-1`).
- **Query neutral loss (`fp32`, identical in train & serve — zero `mol_mass` truth leak):**
  $$\text{NL}_r = \max(0,\; \text{q\_precursor\_mz}_r - \text{q\_mz}_r) \cdot \mathbb{I}[\text{q\_valid}_r]$$

### 2.2 Multi-Condition `M ≤ 3` Routing & Adduct-Order Fix

On `fold2-definitive/holdout`, `40.8%` of molecules have `2–3` condition slots (`38.4%` have `2–3` distinct adducts; `12.7%` have same adduct across different instruments), and under `rolled=True`, `27.70%` of partners have `M_partner > M_orig`.
- **2-tier dynamic GPU slot routing (`_align_query_slots`):** Never store static `0..2` indices in query caches (OOB-crashes under `rolled=True`). Match dynamically on GPU against `batch["slots"]` `(B, M, 2)`:
  1. Primary: exact `q_class == slot_class` (`slot_adduct * 4 + slot_inst`, covers `92.8%` of spectra, matching Orbitrap→Orbitrap & QTOF→QTOF).
  2. Fallback: same-adduct `q_adduct == slot_adduct` (`3.4%`, plus exact fragment `m/z` on `rolled=True`).
  3. Unmapped (`> 3`rd adduct, `q_adduct == 10`, or rolled polarity mismatch): `q_has_slot = False` → participates in Stage A & Axial blocks, routes 100% to candidate-NULL sink `k = 0`.
- **CRITICAL ADDUCT-ORDER FIX:** [chemistry.py](src/enveda_casmi/chemistry.py#L13-L24) puts `[M+NH4]+` at index 1 and `[M+Na]+` at index 4, whereas `GLACIER_ADDUCTS` ([store.py](src/enveda_casmi/crossencoder/store.py#L44)) puts `[M+Na]+` at index 1 and `[M+NH4]+` at index 4 (**`4.955 Da` bug** if indexed positionally!). Always register:
  ```python
  adduct_shifts = torch.tensor([ADDUCT_SHIFTS[n] for n in GLACIER_ADDUCTS], dtype=torch.float64)
  ```
  (agrees with `glacier.training.ADDUCT_MASSES` to `≤ 2.7e-6 Da`). Compute candidate NL in `fp64 → fp32` strictly from each candidate's own `cand_mass` (`structures.parquet` `mass`, `cache.masses[sids]`):
  $$\text{cand\_prec}_{b,c,m} = \text{cand\_mass}_{b,c} + \text{adduct\_shifts}[\text{slot\_adduct}_{b,m}], \quad \text{c\_nl} = \max(0, \text{cand\_prec} - \text{c\_mz})$$

### 2.3 Low-Parameter `fp_interaction` (`179,733` Params, Exact Step-0 Bernoulli Parity)

Replaces unconstrained `4096 → 256` projections (`6.3M` overfitting bomb) and S94's `match_features[4]` + `bernoulli_scores` + `top64` flags with **`179,733` params** executed entirely in **`fp32`** (`autocast(enabled=False)`):
1. **Calibrated log-likelihood & Cauchy–Schwarz geometry (`12,288` params, `wd = 1e-2` decaying toward `0`):**
   - `p = probs.float().clamp(1e-6, 1 - 1e-6)`, `lp = p.log()`, `lm = (1 - p).log()`.
   - Positive per-bit trust weights initialized at **exact `1.0`** (cannot flip sign to memorize scaffolds): `w_tp, w_fn, w_dot = exp(delta_w_{tp,fn,dot}.clamp(-1.5, 1.5))`.
   - `tp_ll = (b * (w_tp * lp)[:, None]).sum(-1)`, `fn_ll = (w_fn * lm).sum(-1, keepdim=True) - (b * (w_fn * lm)[:, None]).sum(-1)`, `cal_bern = tp_ll + fn_ll` (**exact `bernoulli_scores` at step 0!**), plus uncalibrated `raw_bern`.
   - **Subtract-`max` list-centering (`center_max`, invariant to appending zero-shot derivative tail candidates):**
     `peak = where(has_any, x.masked_fill(~listed, -inf).amax(1, keepdim=True), 0.0)`, `x_c = (x - peak).masked_fill(~listed, 0.0)` applied to `raw_bern, cal_bern, tp_ll, fn_ll` (`≤ 0`, clean for `(x / 100.0).clamp(min=-5.0)`).
   - **Exact `fp32` ratios (`6` dims):** `cosine`, exact Cauchy–Schwarz `cal_cosine = (b * (w_dot * p)[:, None]).sum(-1) / (sqrt((b * w_dot).sum(-1)) * sqrt((p^2 * w_dot).sum(-1))).clamp(min=1e-6) ∈ [0, 1]`, `precision = dot / max(count, 1)`, `recall = dot / p_sum`, `soft_jaccard = dot / (count + p_sum - dot)`, `log_count = log(max(count, 1)) / 5`. Combined with 4 scaled margins → `fp_scalars` `(B, C, 10)`.
2. **Fused `fp32` `torch.bmm` over frozen `bit_table` (`32,768` params, zero `(B, C, 4096)` temporaries):**
   - `U = self.bit_proj(bit_table.float())` (`Linear(512, 64, bias=False)` → `(4096, 64)`).
   - `lp_s, lm_s = lp.clamp(min=-10.0) / 10.0, lm.clamp(min=-10.0) / 10.0`.
   - `W_q = cat([p[..., None] * U[None], lp_s[..., None] * U[None], lm_s[..., None] * U[None]], dim=-1)` `(B, 4096, 192)`.
   - `bp_U, blp_U, blm_U = torch.bmm(bits, W_q).chunk(3, dim=-1)` → 4 normalized channels `[z_tp, z_fn, z_llp, z_llm]` (`256 d`) + `fp_scalars` (`10 d`) → `LN(266)` → `MLP(266 → 256 → 256)` → `fp_state`.
   - `drop_match = True` zeroes **both** `fp_state` and `cal_bern_c`.
3. **Un-squashed Bernoulli margin skip:** Add `self.beta_bern * cal_bern_c` (`beta_bern` init `0.05`, `phys_head[-1]` zero-init) directly into `s_phys` in `fp32`, preserving exact `0` vs `−250 nat` margins past `cand_norm` → **at step 0, `s_phys == s_final == 0.05 * bernoulli_scores` (`.473` board-like MRR)**.

### 2.4 Unified Batch Tensor Contract & Downstream Caller Updates

| Batch Key (`rolled_*` on query keys if `rolled`) | Shape | Dtype | Notes |
|---|---|---|---|
| `q_mz`, `q_precursor_mz` | `(B, 64)` | `float32` | `q_nl = (q_precursor_mz - q_mz).clamp(min=0)` in `fp32`. |
| `q_height` | `(B, 64)` | `float16` | GPU `sqrt(clamp(min=0))` in `fp32`. |
| `q_ce_band` | `(B, 64)` | `int8`→`long` | `{0: unk, 1: ≤30, 2: 30–50, 3: >50}`. |
| `q_adduct` | `(B, 64)` | `int8`→`long` | `0..9` GLACIER, `10` `OTHER`, `-1` pad (`q_valid = q_adduct >= 0`). |
| `q_class` | `(B, 64)` | `int16`→`long` | `0..39` or `-1`; **kernel routing only, never in `spec_encoder`**. |
| `probabilities` | `(B, 4096)` | `float16`→`fp32` | World-specific via `BIT_WORLDS = (0, 1, 1)`. |
| `fingerprints` | `(B, C, 512)` | `uint8` | Unpacked on GPU to `fp32` `(B, C, 4096)` for `fp_interaction` + `E_spec`. |
| `listed` | `(B, C)` | `bool` | Valid candidate mask. |
| `slots` | `(B, M, 2)` | `int8`→`long` | `M ∈ {1, 2, 3}`; `slots[..., 0]` adduct `0..9/-1`, `slots[..., 1]` inst `0..3/-1`. |
| `cand_mass` | `(B, C)` | `float64` | From `cache.masses[sids]` ([store.py](src/enveda_casmi/crossencoder/store.py#L571)); `0` new disk bytes. |
| `predicted_mz` | `(B, C, M, 48)` | `float32` | From `predicted-merged-tokens/` (`hide_forward` zeroes hidden rows). |
| `predicted_height` | `(B, C, M, 48, 3)` | `float16`→`fp32` | Linear merged `(h20, h40, h60)` (`max = 2.0` from sum-merging; GPU `sqrt(clamp(min=0))`). |
| `provenance` | `(B, C, 8)` | `float32` | `[in_spectral, spectral_score, in_novo, novo_share, mass_error, formula_match, adduct_present, adduct_absent]`; all `8` zeroed on `rolled=True`; `[2:4]` zeroed on `novo_blind`. |
| `db_priors` | `(B, C, 14)` | `float32` | Always emitted (`zeros` + `drops[:, PRIORS_FAMILY]=True` if `"priors"` excluded). `ABSENT_PRIORS_14` on `prior_masked` rows. |
| `drops` | `(B, F)` | `bool` | `PRIORS_FAMILY` (list-level `prior_drop = 0.50` / `multiplex`), `PREDICTED_FAMILY` (`forward_drop = 0.08`). |

**Required downstream caller updates:**
- **Decouple `SetPriors` (`adduct_ll`) from `"priors" in cache.exclude`:** Always instantiate `self.extra = SetPriors(...)` in `store.py` and always run `write_set_priors` in `predict_ranker.py` (`~3–5 s`/unit) so `provenance[..., 6:8]` (`adduct_ll`) is never silently dropped under `--exclude priors`.
- Update `training.py:excluded()` (`"novo"` → `batch["provenance"][..., 2:4] = 0.0`; `"match"` → `batch["drop_match"] = True`), `predict_ranker.py` (`batch["scalars"]` → `batch["provenance"]`, preserving indices `0:2`), and `CANDIDATE_KEYS` (`"provenance", "db_priors", "cand_mass"`).
- Register `bit_table` `(4096, 512)` as a **`persistent=False` buffer** on `NativeEvoformerRanker` (remove deleted `strength_weight`/`strength_bias` from `attach_inputs` / `use_table` / `setup`); on Kaggle, `Encode` already writes `packs/joint/bit-embedding.npz` per unit, loaded automatically via `attach_inputs` on all checkpoints (retiring `unit_checkpoints.py` 5× duplication).

---

## 3. 2D Evoformer Backbone, Bidirectional Kernel & Numeric Precision

### 3.1 Stage A — 1D Query Spectrum Transformer (`(B, R, 256)`)
- **Inputs:** `encode_mz_fp64(q_mz, q_nl)` (`48` log-spaced frequencies down to `0.005 Da`, turns in `fp64`) + `[q_sqrt_h_in, q_h_in]` (replaced on `mask_peak_idx` by learned `mask_h_embed`, with `q_sqrt_h_in = q_sqrt_h.masked_fill(mask_peak_idx, 0.0)`) + `ce_embed(4)` + `adduct_embed(11)` — zero `q_class`, zero instrument/slot IDs.
- **Layers:** `2×` Pre-LN Transformer (`D = 256, H = 4, D_ff = 512` SwiGLU, QK-Norm) with pairwise `dm_bias` `(B, 4, R, R)` built from `encode_mz_fp64(|q_mz_i − q_mz_j|)` + `[same_adduct, same_ce]` (`98 → 32 → 4`, separating intra-adduct NL ladders from cross-adduct Na/H shifts).
- **Empty-query NaN guard:** Live data contains rare `0`-peak molecules (`3` on `fold2-definitive`). All `R`-axis attentions and pools unmask slot `0` on all-empty rows (`safe_q[:, 0] |= ~has_any_q[:, 0]`) before `-inf` masking, then zero outputs by `q_valid` / `has_any_q`.

### 3.2 Stage B — Bidirectional Multi-Condition Peak–Fragment Kernel (`(B, C, R, 64)` + `(B, C, 256)`)
- **Disjoint partition factorization (strictly 4D, zero 5D tensors):** Because each query peak `r` maps to at most one slot `m(r) ∈ 0..M-1`, the `(R × M·K)` alignment packs into **one 4D `fp32` logit tensor `A` `(B, C, R, K)`**.
  - Encode per-slot candidate fragments `v_frags[m]` `(B, C, K, 64)` from `[encode_mz_fp64(c_mz_m), encode_mz_fp64(c_nl_m), c_h_ce_m(3)] + slot_adduct_embed(slot_adduct[:, m])`.
  - Gather scalar `c_mz_r, c_nl_r, c_valid_r, c_h_r` `(B, C, R, K)` along `m = q_slot_idx`, where `c_h_r` mixes `(h20, h40, h60)` via learned `ce_weights = softmax(ce_mix_logits, dim=-1)` `(4, 3)` physically initialized as `{0 unk: [0,0,0], 1 ≤30: [2,0,-2], 2 30-50: [0,2,0], 3 >50: [-2,0,2]}`.
  - Evaluate `8` mass RBFs (`δ ∈ {0, 0, 0, 0, ±1.007825, ±2.015650}`, learnable `σ` init `{0.003, 0.01, 0.03, 0.10, 0.015×4}`, clamped `[0.001, 0.5]`) + `6` NL RBFs (`δ ∈ {0, 0, 0, 0, ±1.007825}`) in **`fp32`** inside `checkpoint(..., use_reentrant=False)` (zero 5D RBF activation VRAM).
  - **Distant-peak leakage fix & proximity-gated semantic tie-breaker:** Initialize `b_match = -10.0` (distant unmatched peaks give `48 * exp(-10) = 0.0022`, `alpha_0 = 0.998`), `w_mz = [5, 4, 2.5, 1.5, 3, 3, 1.5, 1.5]`, `w_nl = [3, 2.5, 1.5, 1, 1.5, 1.5]`, `w_h_match = 1.0`, zero-init NULL heads, plus bounded semantic tie-breaker `(2.0 * tanh(sem_dot / 4.0)) * g_prox` (`g_prox = max_s g_s ∈ [0, 1]`, preventing non-physical matches).
- **Forward direction `alpha` (Query → Cand, recall / `measured_explained`):**
  - `softmax` over `k ∈ 0..K` with cand-NULL sink `k = 0`. Aggregate `matched_frag` `(B, C, R, 64)` via `M ≤ 3` 4D `einsum`s. Zero-mask clipped residuals (`dm_clip = (dm.abs().clamp(max=0.2)/0.2) * pair_valid`) to prevent `0 * inf = NaN` and distant-peak noise.
  - Project `[q_dp(64), matched_frag(64), 10 soft match + reverse agreement scalars]` (`138 → 64`) → `Z0` `(B, C, R, 64)`.
- **Reverse direction `beta` (Cand → Query, precision / `strong_absent`, per active slot `m ∈ 0..M-1`):**
  - **Multi-band present-MAX (zero `1/N_bands` dilution, single-CE safe):** Compute `band_present_m` `(B, 4)` from `q_ce_band` over `in_m`, then take the **max across measured bands**:
    `c_h_slot_m = (c_h_ce[:, :, m] @ ce_weights.T).masked_fill(~band_present_m[:, None, None, :], -inf).amax(dim=-1)` (zeroed if `~slot_has_q`). A `60 eV` fragment gets full weight `0.87` whether `60 eV` was measured alone or alongside `20/40 eV`, and `0.016` if only `20 eV` was measured.
  - `softmax` over `r ∈ 0..R` with query-NULL sink `r = 0` → `beta_0_m` is each fragment's continuous unexplained probability. Back-project `rev_mass_at_r` & `rev_h_at_r` into `Z0` (always computed in both `parts()` and `peak_recon_forward()` for exact `Z0` parity!).
  - Pool per-fragment reverse latents `u_m` (`4`-query attention pool over `K`) + `6` differentiable slot-level precision/absence expectations (soft `predicted_matched`, intensity²-weighted `strong_absent`, hit rate, soft cosine, matched `Δm`, `slot_has_rev_m`) into `slot_vec_m` `(B, C, 256)`.
  - Aggregate across active slots via **both mean and `-inf`-masked max** (`rev_max = slot_stack.masked_fill(~slot_mask, -inf).amax(dim=2)`, zeroed when `~any_rev` — zero negative-channel truncation!) → `rev_out(512 → 256)` → `rev_cand_state` `(B, C, 256)`.

### 3.3 Stage C — 4× Axial Evoformer Blocks (Strictly 4D SDPA, Zero Alignment Traps)
1. **Row Attention (`D_p = 64, H_p = 4, D_h = 16`, QK-Norm):** Zero-init FiLM from `SiLU(S)` on **Blocks 1–3** (Block 0 runs candidate-local Pre-LN without FiLM so `peak_recon_forward` reuses it cleanly). Project `dm_bias` `(B, 4, R, R)` via learned per-block `row_bias_w` `(4,)` to `(B, 1, R, R)` and reshape `q, k, v` to strictly 4D `(B, C*4, R, 16)` (`580×` less `dm_bias` VRAM, native Cutlass broadcasting).
2. **Column Attention (`D_p = 64, H_p = 4, D_h = 16`, QK-Norm + 1 NULL Sink):** Strictly 4D `(B*R, 4, C, 16)`. Prepend `[k_sink, v_sink]` and pad key length to **`K_pad = ((C + 1 + 7) // 8) * 8`** (masking dummy pads `False`, sink index `0` always `True`) so `C + 1` stays 8-aligned for CUTLASS `efficient_attention` and NaN-proof on empty lists.
3. **Pair SwiGLU (`64 → 192 → 64`)** → **4-aspect `pool_2d_to_1d` (`fp32` softmax over `R`)** → **Candidate-Set Attention (`D = 256, H = 4, D_ff = 512`, QK-Norm + `E_spec` edge bias via zero-init per-head `edge_scale`)**. Per-list `DropPath` (`0.0 → 0.10` linear across blocks, broadcast `(B, 1, ...)` — never per-candidate inside listwise softmax).

### 3.4 Stage D — Pure-Physics Readout + Late 2-Layer Listwise Prior Reader
- Compute `s_phys = phys_head(LN(S_phys)) + beta_bern * cal_bern_c` in **`fp32`** before priors touch the network. Do **not** detach `S_phys` into `prior_reader`.
- Derive `phys_gap = ((s_phys - max_listed(s_phys)).clamp(min=-20) / 10)` and `phys_prob = softmax_listed(s_phys)` in `fp32`.
- Embed `batch["db_priors"]` `(B, C, 14)` gated strictly **list-level** via `active = (~batch["drops"][:, PRIORS_FAMILY]).float()[:, None]` (NEVER zero-mask `t_prior` per row on `prior_masked` / `ABSENT_PRIORS` rows!).
- Fuse `[LN(S_phys), t_prior, phys_gap, phys_prob]` (`514 → 256`) through `2×` Cross-Candidate `SelfAttnLayer`s (`D = 256, H = 4, D_ff = 512`) → zero-init `prior_head` × `active` → `s_final = s_phys + delta_prior`. Under `prior_drop`, `s_final == s_phys` bitwise.

### 3.5 Numeric Precision Discipline

| Module / Operation | Dtype | Guard | Rationale |
|---|---|---|---|
| `encode_mz_fp64` (`48` freqs down to `0.005 Da`) | **`fp64` turns → `fp32` sin/cos** | `autocast(enabled=False)` | Prevents `0.20 rad` `fp32` phase error / `8 Da` `bf16` ULP at `m/z = 2000`. |
| `q_nl`, `cand_prec`, `c_nl`, `|q_mz_i − q_mz_j|` | **`fp64`** (`cand_mass + shift`) / **`fp32`** diffs | `autocast(enabled=False)` | `bf16` ULP = `2.0 Da` at `m/z = 500` (`667×` coarser than `σ = 0.003 Da`); `fp32` ULP = `3e-5 Da`. |
| `BidirectionalPeakKernel` RBFs, `A`, `alpha`, `beta`, soft stats | **`fp32`** | `autocast(enabled=False)` | Prevents `σ = 0.003 Da` quantization & `exp(-10)` underflow. |
| `fp_interaction` (all scalars + fused `torch.bmm`) + `E_spec` | **`fp32`** | `autocast(enabled=False)` | `4,096`-bit log-likelihood sums reach `−3000` (`bf16` ULP = `16.0` destroys `0.5`-nat isomer margins). |
| Stage A/C/D Transformers, Axial blocks, FFNs | **`bf16`** (3090 `sm86`) / **`fp32`** (Kaggle T4 `sm75`) | `autocast("cuda", bf16, enabled=cap[0]>=8)` | Tensor Core speed on 3090; overflow-free `fp32` on T4 ([predict_ranker.py](scripts/pipeline/predict_ranker.py#L644)). |
| `s_phys`, `delta_prior`, `s_final`, `peak_pred`, losses, EMA | **`fp32`** | `autocast(enabled=False)` | Exact ranking logits & gradient stability. |

### 3.6 Verified Comment-Free PyTorch Forward Pseudocode

```python
class NativeEvoformerRanker(nn.Module):
    def _align_query_slots(self, q_class, q_adduct, q_valid, slots):
        slot_adduct = slots[..., 0].long()
        slot_inst = slots[..., 1].long()
        slot_valid = slot_adduct >= 0
        slot_class = torch.where(slot_valid, slot_adduct * N_INST + slot_inst, -2)
        exact = (q_class.unsqueeze(-1) == slot_class.unsqueeze(1)) & slot_valid.unsqueeze(1)
        by_add = (q_adduct.unsqueeze(-1) == slot_adduct.unsqueeze(1)) & slot_valid.unsqueeze(1)
        m_mat = torch.where(exact.any(dim=-1, keepdim=True), exact, by_add) & q_valid.unsqueeze(-1)
        return m_mat.long().argmax(dim=-1), m_mat.any(dim=-1), slot_adduct.clamp(min=0), slot_valid

    def _query_inputs(self, batch, prefix):
        q_mz = batch[prefix + "q_mz"].float()
        q_prec = torch.nan_to_num(batch[prefix + "q_precursor_mz"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        q_adduct_raw = batch[prefix + "q_adduct"].long()
        q_valid = q_adduct_raw >= 0
        q_nl = (q_prec - q_mz).clamp(min=0.0) * q_valid.float()
        q_sqrt_h = batch[prefix + "q_height"].float().clamp(min=0.0).sqrt() * q_valid.float()
        q_ce_band = batch[prefix + "q_ce_band"].long().clamp(0, N_CE_BANDS - 1)
        return q_mz, q_nl, q_sqrt_h, q_ce_band, q_adduct_raw.clamp(0, N_ADDUCTS), batch[prefix + "q_class"].long(), q_valid

    def _cand_peaks(self, c_mz, c_height, cand_mass, slot_adduct, slot_valid, listed, pred_dropped):
        c_mz = c_mz.float()
        c_h_ce = c_height.float().clamp(min=0.0).sqrt()
        c_frag_valid = (
            listed[:, :, None, None]
            & slot_valid[:, None, :, None]
            & (c_h_ce.amax(dim=-1) > 0)
            & (c_mz > 0)
            & (~pred_dropped[:, None, None, None])
        )
        with torch.autocast(c_mz.device.type, enabled=False):
            cand_prec = cand_mass.double()[:, :, None] + self.adduct_shifts[slot_adduct][:, None, :]
            c_nl = (cand_prec.unsqueeze(-1) - c_mz.double()).clamp(min=0.0).float() * c_frag_valid.float()
        return c_mz, c_nl, c_h_ce, c_frag_valid

    def _spectral_edge_bias(self, bits, spectral_score, listed):
        c = listed.shape[1]
        with torch.autocast(bits.device.type, enabled=False):
            shared = bits @ bits.transpose(1, 2)
            cnt = bits.sum(dim=-1)
            tan = shared / (cnt.unsqueeze(2) + cnt.unsqueeze(1) - shared).clamp(min=1.0)
            eye = torch.eye(c, dtype=torch.bool, device=bits.device).unsqueeze(0)
            valid_pair = listed.unsqueeze(2) & listed.unsqueeze(1) & (~eye)
            return (tan * spectral_score.float().clamp(min=0.0).unsqueeze(1)).masked_fill(~valid_pair, 0.0)

    def parts(self, batch, rolled=False):
        prefix = "rolled_" if rolled else ""
        listed = batch["listed"]
        q_mz, q_nl, q_sqrt_h, q_ce_band, q_adduct, q_class, q_valid = self._query_inputs(batch, prefix)
        q_lat, dm_bias, q_sqrt_h_in = self.spec_encoder(q_mz, q_nl, q_sqrt_h, q_ce_band, q_adduct, q_valid, None)
        q_slot_idx, q_has_slot, slot_adduct, slot_valid = self._align_query_slots(q_class, q_adduct, q_valid, batch["slots"])
        c_mz, c_nl, c_h_ce, c_frag_valid = self._cand_peaks(
            batch["predicted_mz"], batch["predicted_height"], batch["cand_mass"],
            slot_adduct, slot_valid, listed, batch["drops"][:, PREDICTED_FAMILY],
        )
        z, rev_cand_state = self.diff_peak_kernel(
            q_lat, q_mz, q_nl, q_sqrt_h_in, q_ce_band, q_slot_idx, q_has_slot, q_valid,
            c_mz, c_nl, c_h_ce, c_frag_valid, slot_adduct, listed, compute_cand_summary=True,
        )
        with torch.autocast(q_mz.device.type, enabled=False):
            bits = unpacked(batch["fingerprints"])
        fp_state, cal_bern_c = self.fp_interaction(
            batch[prefix + "probabilities"], bits, self.bit_table, listed, drop_match=batch.get("drop_match", False)
        )
        prov = torch.zeros_like(batch["provenance"].float()) if rolled else batch["provenance"].float()
        e_spec = self._spectral_edge_bias(bits, prov[..., 1], listed)
        prov_state = self.prov_in(prov.to(fp_state.dtype)) * listed.unsqueeze(-1).to(fp_state.dtype)
        s = self.cand_norm(fp_state + rev_cand_state + prov_state) * listed.unsqueeze(-1).to(fp_state.dtype)

        for blk in self.axial_blocks:
            z = blk.row_attn(z, s if blk.use_film else None, dm_bias, q_valid, listed)
            z = blk.col_attn_with_null_sink(z, listed, q_valid)
            z = (z + blk.drop_path(blk.pair_ffn(blk.pair_norm(z)))) * (listed[:, :, None] & q_valid[:, None, :]).unsqueeze(-1).to(z.dtype)
            s = (s + blk.drop_path(blk.pool_2d_to_1d(z, q_valid, listed))) * listed.unsqueeze(-1).to(s.dtype)
            s = blk.cand_set(s, listed, edge_scalar=e_spec)

        with torch.autocast(s.device.type, enabled=False):
            s_phys = (self.phys_head(self.phys_norm(s.float())).squeeze(-1) + self.beta_bern * cal_bern_c).masked_fill(~listed, -torch.inf)
            has_any = listed.any(dim=1, keepdim=True)
            phys_peak = torch.where(has_any, s_phys.amax(dim=1, keepdim=True), 0.0)
            phys_gap = ((s_phys - phys_peak).clamp(min=-20.0) / 10.0).masked_fill(~listed, 0.0)
            phys_prob = torch.softmax(s_phys.masked_fill(~listed, -1e9), dim=1).masked_fill(~listed, 0.0)

        active = (~batch["drops"][:, PRIORS_FAMILY]).float()[:, None]
        t_prior = self.prior_in(batch["db_priors"].to(s.dtype)) * (active.unsqueeze(-1) * listed.unsqueeze(-1)).to(s.dtype)
        h = self.prior_fuse(
            torch.cat([self.prior_s_norm(s), t_prior, phys_gap.unsqueeze(-1).to(s.dtype), phys_prob.unsqueeze(-1).to(s.dtype)], dim=-1)
        ) * listed.unsqueeze(-1).to(s.dtype)
        for rblk in self.prior_reader:
            h = rblk(h, listed)
        with torch.autocast(h.device.type, enabled=False):
            delta_prior = (self.prior_head(self.prior_out_norm(h.float())).squeeze(-1) * active).masked_fill(~listed, 0.0)
            s_final = (s_phys + delta_prior).masked_fill(~listed, -torch.inf)
        return s_final, s_phys

    def peak_recon_forward(self, batch, mask_peak_idx):
        truth = batch["truth"]
        rows = torch.arange(len(truth), device=truth.device)
        t_idx = truth.clamp(min=0)
        listed_y = (truth >= 0).unsqueeze(1)
        q_mz, q_nl, q_sqrt_h, q_ce_band, q_adduct, q_class, q_valid = self._query_inputs(batch, "")
        q_lat, dm_bias, q_sqrt_h_in = self.spec_encoder(q_mz, q_nl, q_sqrt_h, q_ce_band, q_adduct, q_valid, mask_peak_idx)
        q_slot_idx, q_has_slot, slot_adduct, slot_valid = self._align_query_slots(q_class, q_adduct, q_valid, batch["slots"])
        c_mz, c_nl, c_h_ce, c_frag_valid = self._cand_peaks(
            batch["predicted_mz"][rows, t_idx].unsqueeze(1),
            batch["predicted_height"][rows, t_idx].unsqueeze(1),
            batch["cand_mass"][rows, t_idx].unsqueeze(1),
            slot_adduct, slot_valid, listed_y, batch["drops"][:, PREDICTED_FAMILY],
        )
        z0_y, _ = self.diff_peak_kernel(
            q_lat, q_mz, q_nl, q_sqrt_h_in, q_ce_band, q_slot_idx, q_has_slot, q_valid,
            c_mz, c_nl, c_h_ce, c_frag_valid, slot_adduct, listed_y, compute_cand_summary=False,
        )
        z_local_y = self.axial_blocks[0].row_attn(z0_y, None, dm_bias, q_valid, listed_y).squeeze(1)
        with torch.autocast(z_local_y.device.type, enabled=False):
            peak_pred = self.peak_recon_head(z_local_y.float()).squeeze(-1)
        peak_slot_has_frags = c_frag_valid.squeeze(1).any(dim=-1).gather(1, q_slot_idx)
        peak_loss_mask = (
            mask_peak_idx & q_valid & q_has_slot & listed_y
            & (~batch["drops"][:, PREDICTED_FAMILY]).unsqueeze(1)
            & (q_valid.sum(dim=1, keepdim=True) >= 8) & peak_slot_has_frags
        )
        return peak_pred, peak_loss_mask

    def forward(self, batch, rolled=False):
        return self.parts(batch, rolled=rolled)[0]
```

---

## 4. Standalone Direct Training, Losses, Quadratic Batching & Hygiene

### 4.1 Multi-Task Objective (Zero Decoy Leakage, Zero Ranking Shift)

$$\mathcal{L} = \mathcal{L}_{\text{rank}}(s_{\text{final}}, y) + 0.25\,\mathcal{L}_{\text{rank}}(s_{\text{phys}}, y) + \lambda_{\text{peak}}\,\mathcal{L}_{\text{peak}}$$

1. **Main & Pure-Physics Ranking (`L_rank` in `fp32`):** Default listwise cross-entropy over `listed` candidates. *(If LambdaRank wins in `wt-lambdarank-inner0`, use `lambdarank_loss` for **both** `L_main` and `L_phys` at `λ_phys = 0.25` — never mix raw CE with LambdaRank's `4–5×` smaller magnitude.)*
2. **Dedicated `C = 1` Candidate-Local `L_peak` (`λ_peak = 0.15`, ablate vs `0.0` on inner-0):**
   - `parts()` runs with `mask_peak_idx = None` (zero ranking intensity shift).
   - `peak_recon_forward()` masks `15%` of valid query peaks on GPU (`mask_peak_idx = (rand < 0.15) & q_valid`), replaces `q_sqrt_h` with `mask_h_embed` (and zeroes `q_sqrt_h_in`), computes `C = 1` `diff_peak_kernel(..., compute_cand_summary=False)` (retaining `Z0` reverse features 9–10 with `max|ΔZ0| = 0.0`), and runs candidate-local `axial_blocks[0].row_attn(s=None)` → `peak_recon_head`. Autograd-verified: `|∂L_peak/∂decoy| = 0`, `|∂L_peak/∂q_height[masked]| = 0`, cost `≤ 2.1%` FLOPs.
   - **NaN-safe reduction:** `(F.smooth_l1_loss(peak_pred, q_sqrt_h, beta=0.1, reduction="none") * peak_loss_mask).sum() / peak_loss_mask.sum().clamp(min=1)`.

### 4.2 Input Dropouts, Optimizer Groups & Hygiene

- **Disable `FAMILY_DROP` double-drop:** Set `FAMILY_DROP = 0.0` (live [batches.py](src/enveda_casmi/crossencoder/batches.py#L436-L439) `0.1` would inflate `prior_drop` to `0.55` and double-drop `forward_drop`). Drive `drops[:, PRIORS_FAMILY]` solely by `prior_drop = 0.50` (+ `multiplex`/`--exclude priors`) and `drops[:, PREDICTED_FAMILY]` solely by IID `forward_drop = 0.08` (sharing `hidden` with `hide_forward`; keep `mask_seen_forward = False`, `S80 −.016`).
- **Deterministic CPU input dropouts in `ListBatches.__getitem__` (`training=True` only, keeping `forward` pure for `torch.compile`):**
  1. CE-band dropout: `p = 0.15` on `≥ 2`-band mols drops 1 band (only if `≥ 1` peak remains); `p = 0.05` on known-CE mols remaps `q_ce_band → 0`.
  2. Query peak dropout: `p = 0.10` when `n_valid >= 4`, always preserving `argmax(q_height)`.
  3. Candidate fragment dropout: `p = 0.10` zeroing `predicted_mz` and `predicted_height` post-`hide_forward`.
- **S99 `ABSENT_PRIORS` invariant:** In W2, `P(truth | prior_masked) = 1.0000`, while `99.55%` of `novo_only` decoys and `11.1%` of W1 truths naturally carry `ABSENT_PRIORS_14 = (0, 0.95, 0, ..., 0)`. Keep `ABSENT_PRIORS_14` untouched on `prior_masked` rows; mask priors **strictly list-level** via `prior_drop = 0.50`.
- **2-group AdamW (`lr = 3e-4`, `betas = (0.9, 0.98)`, 5% warmup + cosine, grad clip `1.0`, `fused = True`):**
  - `wd = 1e-2`: all `ndim >= 2` linear matrices (excluding `nn.Embedding`) **plus explicitly `fp_interaction.delta_w_{tp,fn,dot}` `(4096,)`** (decays per-bit trust weights toward `w = 1.0`).
  - `wd = 0.0`: biases, norms, embeddings, `mask_h_embed`, `k_sink/v_sink`, `edge_scale`, `row_bias_w`, `beta_bern`, and **all `diff_peak_kernel` physics scalars** (`log_sigma`, `delta_*`, `b_match`, `w_*`, `ce_mix_logits` — `wd > 0` would shrink `σ = 0.003 Da` toward `1.0 Da`!).
- **Dual-seed fix & `fp32` EMA:** Compute `run_seed = self.seed + max(self.read_fold, 0)` once and pass to **both** `L.seed_everything` ([train_crossencoder.py](scripts/adhoc/train_crossencoder.py#L489)) **and** `training_set` ([L699](scripts/adhoc/train_crossencoder.py#L699), [L761](scripts/adhoc/train_crossencoder.py#L761)); add `"seed"` to `TRAINING_ONLY`. Track `fp32` EMA (`d_eff(t) = min(0.999, (1+t)/(10+t))`) for validation & export.
- **Stripped inference checkpoints (`13.84 MB`/fold → `69.2 MB` total for 5 folds across all 5 units):** Strip optimizer/scheduler/callback state; retain `peak_recon_head` (`4,353` params = `17.4 KiB`) so `load_from_checkpoint(..., strict=True)` works with zero flags; store 2D+ linear weights (`6.32M`) in `fp16` and all 1D/norms/`delta_w`/kernel/heads (`299.6k`) in `fp32`; `bit_table` is `persistent=False`.

### 4.3 Quadratic-Safe Batching Formula (Verified on All 5 Packs)

Measured across `fold{0..4}-definitive` (`101,403` trainable-union draws/epoch): clean W0/W1/W2 have `C_med = 126–128`, `C_max = 150`; Kaggle W1 with zero-shot derivatives reaches `C_max = 170` (`padded 176`); stress depths `200`/`250` reach `272`/`320`. Replace S94's linear `TOKEN_BUDGET = 200_000` and sort key (`conditions * 100_000 + counts` → `counts * 10 + conditions`) with:

```python
def evo_batch_cost(B: int, C: int, M: int) -> int:
    return B * (6 * C * C + 1200 * C + 220 * C * M)
```

- **RTX 3090 bf16 train:** `TRAIN_BUDGET = 6_000_000`, `MAX_BATCH = 32` → **`5,475` steps/ep (`21,900` steps/4ep, `mean B = 18.52`)**, matching S94's schedule while keeping worst-case `M = 3` VRAM flat across `C ∈ [64..320]` (`≤ 5.31 GiB` mem-eff / `≤ 7.10 GiB` full Math fallback).
- **Kaggle T4 FP32 infer:** `T4_INFER_BUDGET = 2_400_000`, `MAX_BATCH = 8` → flat worst-case `M = 3` FP32 VRAM `≤ 1.22 GiB` even at `C = 320` under full Math fallback.

---

## 5. Optional Extension: Phase-1 Pure-Physics Pretraining (`OPTIONAL`)

> [!NOTE]
> **Explicitly OPTIONAL — not required for standalone v1.** Consider only post-merger (Dec 8–14) if standalone reads show capacity headroom and GPU schedule allows.

If activated, fix four verified traps:
1. **Zero cross-fold `ik14` leak:** Hold out ALL `inner_fold == 0` `ik14`s across all 5 packs + `bench-ood-keys` expanded via `role_table` `raw_keys`.
2. **OOF GLACIER & `e180` cap:** Never predict all `274k` with one GLACIER (80% seen). Source fragments strictly from each structure's own OOF outer-fold `glacier-fold{k}-fixed`, and cap `enveda-180 ≤ 50%` of Phase-1 draws (`100%` timsTOF, `99.98%` non-COCONUT).
3. **Multiplex isomer filter:** Only `13,358` (`16.6%`) of `80,262` Multiplex structures are `isomer_free` (`83.4%` are mixed-isomer wells). Restrict strictly to `isomer_free` (`≤ 10%` draws) or omit.
4. **Zero-cache-build shortcut (`~2.5–4 h` on 3090):** Instead of building a `10–15 h` brand-new `274k × 40` GLACIER cache (which also lacks OOF `probabilities.npy`), pretrain the physics core (`0` priors, `0` provenance, `L_phys + L_peak`) directly on the **5 existing OOF `fold{0..4}-definitive` packs** (`~213k` non-`inner0` mols including `e180`, with OOF `probabilities.npy` and OOF `predicted-merged-tokens/` already on disk), then adapt on clean non-`e180` packs (`0.2×` LR on physics core, `1.0×` on `PriorReader`).

---

## 6. Reconciled Parameters, Compute Budgets, Guardrails & Verification Gates

### 6.1 Exact Layer-by-Layer Parameter Tally (`6,621,576` Total vs S98 `6.51 M`)

| Module | Sub-breakdown | Params | Share |
|---|---|---:|---:|
| `spec_encoder` | `mz_nl_in` 49.4k + `h_in` 16.8k + embeds/norms 4.9k + `bias_mlp` 3.3k + `2× SelfAttn(256, 512)` 1,317.9k | `1,392,548` | 21.0% |
| `diff_peak_kernel` | `frag_proj`/norms 13.3k + `q_to_pair`/sem/nulls 21.9k + 42 scalars + `z_proj` 9.0k + reverse path (`rev_frag_proj` 9.1k, `rev_pool` 4.4k, `rev_stat` 17.1k, `rev_out` 131.8k) | `206,700` | 3.1% |
| `fp_interaction` + `beta_bern` | `delta_w_{tp,fn,dot}` 12,288 + `bit_proj(512→64)` 32,768 + `LN(266)` 532 + `fp_mlp(266→256→256)` 134,144 + `beta_bern` 1 | `179,733` | 2.7% |
| `prov_in` + `cand_norm` | `MLP(8→64→256)` 17,216 + `LN(256)` 512 | `17,728` | 0.3% |
| `axial_blocks` (`×4`) | Block 0 (no FiLM) `800,520`; Blocks 1–3 (`+row_film` 32.9k ea.) `3 × 833,416` (`Row` 16.8k + `Col` 17.0k + `PairSwiGLU` 37.3k + `Pool` 70.3k + `CandSet` 658.9k) | `3,300,768` | 49.8% |
| `phys_norm` + `phys_head` | `LN(256)` 512 + `MLP(256→64→1)` 16,513 | `17,025` | 0.3% |
| `prior_reader` + fusion/heads | `prior_in(14→128→256)` 34.9k + `prior_fuse(514→256)` 132.4k + `2× SelfAttn(256, 512)` 1,317.9k + norms/head 17.5k | `1,502,721` | 22.7% |
| `peak_recon_head` (retained for `strict=True`) | `LN(64)` 128 + `MLP(64→64→1)` 4,225 (`17.4 KiB`) | `4,353` | 0.1% |
| **Total (`bit_table` `persistent=False`)** | **`6.32M` `fp16` + `299.6k` `fp32` → `13.84 MB`/fold (`69.2 MB` for 5 folds across all 5 units)** | **`6,621,576`** | **100%** |

### 6.2 Worst-Case FLOPs, VRAM & Wall-Time Budget

| Metric | Incumbent S98 | Native 2D Evoformer (Tier 1) | Ensembled S98 + Native 2D (Kaggle) |
|---|---|---|---|
| Stripped ckpt storage (5×5 Kaggle) | `2.04 GiB` (`0.86 GiB` stripped) | **`69.2 MB`** (`5` folds × `13.84 MB`, per-unit `bit-embedding.npz`) | `~0.93 GiB` total |
| Fwd GFLOPs (`B=16, C=144, M=1..3`) | `~1,066` (`66.6 GF/mol`) | **`165.1 – 180.2`** (`10.3–11.3 GF/mol`; `+2.1%` `L_peak`) | — |
| 3090 Train VRAM (`C ∈ [64..320], M=3`) | `~10–13 GiB` | **`≤ 5.31 GiB`** (`mem-eff`) / **`≤ 7.10 GiB`** (full Math) | — |
| 3090 Train Time / inner fold (`4 ep`) | `~66.5 min` | **`~30–50 min`** (`~55 min` worst-case Math; `~2.5–4.2 h` for 5 folds) | — |
| Kaggle T4 FP32 VRAM (`C ∈ [152..320], M=3`) | `~2–3 GiB` | **`≤ 0.84 GiB`** (`C=176`) / **`≤ 1.22 GiB`** (`C=320` full Math) | Peak unchanged (sequential family `score`) |
| Kaggle T4×2 Ranker Score (5 units × 5 folds) | `~10–13 min` | **`~10–20 min`** (upper bound `~30 min`) | `~25–40 min` (sequential per-family `score` + unit fusion) |
| Total Kaggle Pipeline (`540 min` cap) | `~225 min` (`~17.3 GiB` RAM) | **`~217–235 min`** (`> 295 min` headroom, skips `wide_match`) | **`~243–265 min`** (`> 265 min` headroom, `~17.3 GiB` RAM) |

### 6.3 Non-Negotiable Repo Guardrails

1. **Unconditional zero-shot derivatives at inference:** Keep `write_derivatives` unconditional ([predict_ranker.py](scripts/pipeline/predict_ranker.py#L282-L294) / S95 `:314`); never train with `--derivatives` (`S99 −.022`).
2. **Unify `main` vs S95 `predict_ranker.py` first:** Port S95's `--checkpoints`, `wide_peaks`, `--network`, `--scored`, `TRAINING_ONLY` to `main` before adding `NativeEvoformerRanker`; add `"seed"` and new training-only flags to `TRAINING_ONLY`, and run cross-family ensembling via sequential per-family `score` passes (since `--checkpoints` enforces uniform `options`).
3. **Exact `GLACIER_ADDUCT_SHIFTS` ordering:** Always index via `[ADDUCT_SHIFTS[n] for n in GLACIER_ADDUCTS]` (`chemistry.py` vs `store.py` differ by `4.955 Da` on `[M+Na]+`/`[M+NH4]+`).
4. **Measured precursor mass (zero truth leak):** Query NL uses per-spectrum `spectra["precursor_mz"]` ([peaks.py](src/enveda_casmi/crossencoder/peaks.py#L106)); candidate NL uses candidate's own `cand_mass + GLACIER_ADDUCT_SHIFTS[slot_adduct]`.
5. **`RULE_VERSIONS` untouched:** Never bump `RULE_VERSIONS` in [config.py](src/enveda_casmi/config.py#L28-L39). Write additive cache files, update [docs/data/registry.md](docs/data/registry.md), and run `just data-check --config configs/baseline.yaml`.
6. **Closed failures stay closed ([closed-ideas.md](docs/backlog/closed-ideas.md)):** No `--derivatives` training (`S99`), `two_stage` (`S91`), candidate-isolated `decoupled_priors` (`v3-decoupled-e4`), `encoder` tokens (`S90`), `reference_peaks` (`S47`), `iceberg` (`S49/54/55`), `mask_seen_forward` (`S80`), `library_match` (`S56/60/74`), `analogue_match`/`analogues` (`S57/78`), `multiplex --extra-root` (`S42`), `probability` merge (`S87/97`), or `signed_ppm`.

### 6.4 Definitive 8-Gate Pre-Submit Verification Suite

1. **Primary OOF + OOD MRR@25:** 5-pack `read_ranker_fold0.py` + `bench-definitive` board-like MRR@25, W1 undoc COCONUT MRR@25, and W1 undoc COCONUT `r1_bank` (must beat S95's `21.7%`).
2. **S99 Prior-Inversion Logit-Gap Check:** On W1 COCONUT lists (plain & with zero-shot derivatives), `median(logit[absent_prior]) − median(logit[catalogued]) <= 0` and derivative-only R1 on undoc COCONUT `<< 10.8%`.
3. **Pure-Physics (`prior_drop = 1` / `s_phys`) & `rolled = True` Spectral Gain:** `s_phys` matches/beats S95 `--drop priors`, and `class2/novel_spectrum_gain = novel_mrr25 − novel_rolled_mrr25` improves strictly (confirming zero `adduct_ll` leak into `rolled`).
4. **Same-Formula Isomer R1:** Track R1 specifically on W0/W1 COCONUT lists where truth and top rival share `formulas` (`97%` error bucket).
5. **Instrument-Blinding / `timstof-heldout` Gate:** Classes 2–3 timsTOF vs non-timsTOF `rank-1 is bank` gap `<= 0.015`, plus non-regressing MRR on `timstof-heldout` (`332`) & `np-replay` (`59`).
6. **Fold Diversity & Cross-Family Orthogonality:** Pairwise weight cosine across `inner0..4` `< 0.70` (vs S95's `0.90`) and rank-1 disagreement vs S98 materially wider than intra-S95 spread.
7. **40-Molecule Train/Serve Parity:** Exact cache match (`strat_*`, `merged_tokens`, `db_priors[14]`, `provenance[8]`) and `max|Δlogit| < 1e-4` between training loader and Kaggle `predict_ranker.py` on 40 `fold0` holdout mols.
8. **Worst-Case `C_max` FP32 T4 Smoke & Registry Gate:** Profile `C = 176, M = 3` and `C = 272, M = 3` in FP32 (`autocast(enabled=False)`), verifying `< 3.0 GiB` VRAM, zero NaNs under `forward_drop` / unmapped adducts / `rolled=True`, unit score time `< 6 min`, and `just data-check --config configs/baseline.yaml` (`0` failures).
