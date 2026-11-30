# OOD benchmark datasets, reproducibility, and engineering traps (2026-11-27)

Companion to [ood-validation.md](ood-validation.md). Records exact external dataset provenance, temporary vs permanent storage status, evaluation recipes, verified code/GPU traps, and active validation wiring.

## External dataset inventory and provenance

`data/raw/train.parquet` holds `275,810` unique `inchikey14` entries (including fold-0 hold-out and non-roles structures); `in_roles_train` tracks actual fold-0 encoder/ranker training overlap. PubChemLite (`pubchemlite > 0`) is joined from each suite's `structures.parquet` on `metric_key == key`.

| Suite / Subset | Mols (`scored`) | W0 / W1 / W2 | Specs (mean/med/max) | Polarity (mol: pos/neg/both; spec: pos/neg) | Top Adducts | Instrument & CE (eV) | COCONUT | PubChemLite (`>0`, in tbl) | Documented / Novel | `in_roles_train` / `raw_train` / `msg_train` / `bank(struct≥0)` |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| **MM2 Overall** | **741** (`647`) | 333 / 358 / 358 | **2,631** (3.55/3/10) | 427/126/188; 1,678/953 | `[M+H]+` 1586, `[M-H]-` 898, `[M+Cl]-` 55, `[M-H2O+H]+` 41, `[M+Na]+` 33 | qTof (2,631); 20/40/60 eV (100%) | 626 (84.5%) | 189 (25.5%, 416) | 246 (33.2%) / 541 (73.0%) | **0** / 669 / 383 / 442 |
| ├─ `multims2-holdout` | 442 (`348`) | 333 / 59 / 59 | 1,573 (3.56/3/10) | 261/73/108; 1,029/544 | `[M+H]+` 972, `[M-H]-` 514, `[M+Cl]-` 30 | qTof; 20/40/60 eV | 363 (82.1%) | 173 (39.1%, 363) | 246 (55.7%) / 242 (54.8%) | **0** / 442 / 383 / 442 |
| └─ `multims2-unseen` | 299 (`299`) | 0 / 299 / 299 | 1,058 (3.54/3/9) | 166/53/80; 649/409 | `[M+H]+` 614, `[M-H]-` 384, `[M+Cl]-` 25 | qTof; 20/40/60 eV | 263 (88.0%) | 16 (5.4%, 53) | 0 (0.0%) / 299 (100.0%) | **0** / 227 / 0 / 0 |
| **EXT Overall** | **804** (`804`) | 550 / 627 / 627 | **2,026** (2.52/1/16) | 711/29/64; 1,588/438 | `[M+H]+` 1523, `[M-H]-` 438, `[M+Na]+` 52, `[M+NH4]+` 7 | LC-ESI-QFT 1230, timsTOF 624, Orbitrap 170, QTOF 2; CE on 1232/2026 | 402 (50.0%) | 586 (72.9%, 754) | 467 (58.1%) / 665 (82.7%) | **35** / 549 / 177 / 550 |
| ├─ `reframe-timstof` | 503 (`503`) | 503 / 350 / 350 | 624 (1.24/1/7) | 503/0/0; 624/0 | `[M+H]+` 559, `[M+Na]+` 52, `[M+NH4]+` 7, `[M-H2O+H]+` 5 | timsTOF (624); CE missing (0/624) | 253 (50.3%) | 408 (81.1%, 501) | 423 (84.1%) / 368 (73.2%) | **0** / 503 / 153 / 503 |
| ├─ `casmi2022` | 170 (`170`) | 47 / 146 / 146 | 170 (1.00/1/1) | 170/0/0; 170/0 | `[M+H]+` 170 | Orbitrap (170); CE missing (0/170) | 39 (22.9%) | 66 (38.8%, 132) | 44 (25.9%) / 166 (97.6%) | **35** / 46 / 24 / 47 |
| └─ `massbank-2026-np` | 131 (`131`) | 0 / 131 / 131 | 1,232 (9.40/9/16) | 38/29/64; 794/438 | `[M+H]+` 794, `[M-H]-` 438 | LC-ESI-QFT 1230, QTOF 2; CE 6.0–280.4 (med 62.3) | 110 (84.0%) | 112 (85.5%, 121) | 0 (0.0%) / 131 (100.0%) | **0** / **0** / **0** / **0** |
| **EAD Overall** | **573** (`556`) | 317 / 280 / 280 | **1,278** (2.23/2/7) | 496/33/44; 1,180/98 | `[M+H]+` 1115, `[M-H]-` 87, `[M-H2O+H]+` 29, `[M+Na]+` 27 | qTof EAD (1,278); 12/16/24 eV (100%) | 474 (82.7%) | 153 (26.7%, 360) | 187 (32.6%) / 421 (73.5%) | **0** / 520 / 293 / 338 |
| ├─ `ead-holdout` | 338 (`321`) | 317 / 45 / 45 | 750 (2.22/2/7) | 297/21/20; 695/55 | `[M+H]+` 654, `[M-H]-` 49, `[M-H2O+H]+` 18 | qTof EAD; 12/16/24 eV | 269 (79.6%) | 145 (42.9%, 323) | 187 (55.3%) / 186 (55.0%) | **0** / 338 / 293 / 338 |
| └─ `ead-unseen` | 235 (`235`) | 0 / 235 / 235 | 528 (2.25/2/4) | 199/12/24; 485/43 | `[M+H]+` 461, `[M-H]-` 38, `[M-H2O+H]+` 11 | qTof EAD; 12/16/24 eV | 205 (87.2%) | 8 (3.4%, 37) | 0 (0.0%) / 235 (100.0%) | **0** / 182 / 0 / 0 |

- **Cross-suite `metric_key` overlaps:** `MM2 ∩ EAD = 562` (same MultiMS2 molecules measured under CID 20/40/60 eV vs EAD 12/16/24 eV — OOD fragmentation physics), `MM2 ∩ EXT = 54`, `EAD ∩ EXT = 45`. Source libraries inside MM2/EAD: MM2 = NEXUS 725, SELLECK 11, MSMLS 5; EAD = NEXUS 566, SELLECK 6, MSMLS 1.
- **Unscored holdout rows:** 94 `multims2-holdout` and 17 `ead-holdout` molecules have `massspecgym_train == True` and no W0 entry, yielding `647/741` (MM2) and `556/573` (EAD) uniquely scored molecules (`804/804` on EXT).
- **`raw_train` vs `in_roles_train`:** In `multims2-unseen` (299) and `ead-unseen` (235), `in_roles_train = 0` and `in_bank = False` (0% in fold-0 training or bank); `227/299` (MM2) and `182/235` (EAD) match `inchikey14` entries in `data/raw/train.parquet` (predominantly `gnps` rows outside the roles-table train/bank split), while `72/299` (MM2), `53/235` (EAD), and `131/131` (`massbank-2026-np`) are completely outside `data/raw/train.parquet`.

### Permanent vs ephemeral storage status

- **Permanent raw downloads (already registered in [docs/data/registry.md](../../../data/registry.md)):**
  - `data/external/multims2/` (Zenodo 17417089, `MultiMS2-0.0.1.zip` 23.8 MB + unpacked `zamboni-lab-MultiMS2-b6e1db2/`): CC0 1.0 data / MIT code.
  - `data/external/casmi2022/` (`casmi2022.tar.gz` 455.7 MB + unpacked `casmi2022/`): licence *unverified* — **local evaluation only, never train**.
  - `data/external/tims-bench/` (CC BY 4.0), `data/external/massbank-2026.03/` (per-record CC BY or CC BY-NC — **evaluation only, do not train on CC BY-NC**), `data/external/gnps-all/`.
- **Ephemeral `/tmp/bench-*` caches (NOT registered in `registry.md`, NOT checked by `just data-check`, lost on reboot):**
  - `/tmp/bench-multims2` (755 MB), `/tmp/bench-ext` (1.5 GB), `/tmp/bench-ead` (404 MB) — each holds `molecules.parquet`, `test.parquet`, `structures.parquet`, `packs/{roles,roles-deriv,v3,e2e-dca}/candidates-class{1,2,3}.parquet` (`e2e-dca` absent on EAD), `priors/`, `priors-v3/`, `predicted-*/`, and `scores/<model>-<mode>.parquet`.
  - Helper scratch dirs: `/tmp/bench-s61` (3.3 GB), `/tmp/bench-ckpts` (825 MB), `/tmp/bench-sets`, `/tmp/bench-bundle`, `/tmp/bench-glacier-v14`, `/tmp/bench-store-v14`.
- **Promotion rule (unexecuted next step):** Before using these benchmarks in automated training or deleting `/tmp/`, move permanent caches under `data/prepared/`, add them to [docs/data/registry.md](../../../data/registry.md), and run `just data-check --config configs/baseline.yaml` in the same change.

## Exact evaluation recipe

1. **Pack mapping (verified by exact per-world row counts on disk):**
   - `roles`: `s41, s42, s50, s53, s56, s57, s58, s59, s62, s63` (note `s57` and `s59` use `roles`, NOT `roles-deriv`).
   - `roles-deriv`: `s60`.
   - `v3`: `s67` and unsubmitted `v3ctrl`.
   - `e2e-dca`: `s61` (MM2 and EXT only; no EAD pack).
   - *(Note: `/tmp/bench-{multims2,ext}/scores/s65-*` are bit-identical copies of `s53-*` on `roles` without `rolled_true` and do not reflect Kaggle sub 65's zero-shot-deriv candidate pack.)*
2. **Required scoring passes per checkpoint:** score all three worlds (`world in {0, 1, 2}`) with `ListBatches` across four modes (plus optional `nonovo`):
   - `normal`: standard `model(batch, rolled=False)`.
   - `rolled_true`: `ListBatches(..., roll=True)` **with explicit `model(batch, rolled=True)`** (required for `P1`).
   - `nopred`: `drop=["predicted"]` (required for `P3` / `P3b`).
   - `nopriors`: `drop=["priors"]` (required for `P4`, joining `novo` from the model's pack `candidates-class2.parquet`).
3. **Compute Stage A and Stage B:** check `W1_Hit@100` and `W0_MRR` per library (Stage A), then z-score `P1_tr`, `P2`/`P2b`, `P3`/`P3b`, `P4` across the reference cohort and average with signs `(-P1_tr, -P2/-P2b, +P3/-P3b, +P4)` (`3P` cross-pack, `4P` same-pack).

## Verified code and GPU engineering traps

1. **`rolled=True` silent failure bug** (`src/enveda_casmi/crossencoder/batches.py:465-468`, `model.py:542-564, 579-580, 655, 665, 682-707`):
   - `ListBatches(..., roll=True)` attaches `rolled_*` query keys **alongside** the normal unprefixed keys.
   - `Ranker.forward` / `parts` / `world_parts` default to `rolled=False` (`prefix = ""`), **silently ignoring** all `rolled_*` tensors and scoring normal queries with no error. Verified on MM2: `*-rolled.parquet` is bit-identical (`max abs diff = 0.0`) to `*-normal.parquet`, whereas `*-rolled_true.parquet` differs by up to `24.53` on `s53` (and saved `fold0` `rolled` differs from `score` by `37.65–42.92`).
   - Passing `rolled=True` sets `prefix = "rolled_"`, reads `rolled_*` query tensors, sets `zeroed = bool(prefix)` in `scalar_tokens` (zeroing `scalars`, `library_match`, `analogue_match`, `derivatives` and suppressing `margin_term`/`world_leader`), keeps `priors`, `fingerprints`, and `predicted_*`, and recomputes `match_features`/`bernoulli_scores` from `rolled_probabilities`.
2. **`partners.npy` self-partner subtlety on unseen external molecules** (`scripts/adhoc/build_crossencoder_caches.py:178-185`, `src/enveda_casmi/crossencoder/worlds.py:230-256`):
   - `SetCaches` initializes `partners = np.arange(molecules.height)` and only runs `roll_partners()` (Tanimoto `< 0.7` derangement) on `molecules["structure"] >= 0` (labelled/bank structures).
   - Verified directly on disk: `exact_match(structure < 0 == self_partner)` is **`True`** across all three external caches (MM2 `299/741`, EXT `254/804`, EAD `235/573`).
   - Consequence: under `rolled=True` (`P1 W2_rolled_true_MRR`), bank-present external molecules (`structure >= 0`) receive a mismatched partner's query spectra plus zeroed list scalars, whereas unseen external molecules (`structure == -1`) keep their **own** query spectra/probabilities with list scalars zeroed (unlike `fold0/holdout`, where every molecule has `structure >= 0`). Do not describe external `W2_rolled_true_MRR` as purely mismatched-spectrum scoring on `structure == -1` rows.
3. **RDKit `TautomerEnumerator` hang on cyclic peptides in `parsed_novo`** (`src/enveda_casmi/crossencoder/candidates.py:34, 196-278`, `src/enveda_casmi/chemistry.py:12, 90-103`):
   - `parsed_novo()` spawns `multiprocessing.get_context("fork").Pool(workers)` + `pool.imap(parsed_part, ...)` (`PARSE_CHUNK = 256`), where `parsed_part()` calls `canonical_molecule()` → unbounded `rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)` (unlike `parsed_deriv_part()` which calls `Chem.MolFromSmiles`).
   - Giant cyclic peptides (e.g., from `massbank-2026-np`) cause combinatorial tautomer explosion and hang fork workers indefinitely. Workaround when building packs: pre-lookup candidate SMILES against existing `structures.parquet` to bypass `canonical_molecule` (~4.5 s).
4. **`torch._inductor` dynamic-shape recompile storm and 2-process 24 GB VRAM thrash** (`scripts/pipeline/joint_novo.py:166`, `src/enveda_casmi/training/runs.py:23, 108-123`):
   - `joint_novo.py:166` calls `compile_denoiser(joint.model)` (`torch.compile(..., dynamic=True)`, `RECOMPILE_LIMIT = 32`). On `e2e-dca` (`casmi-joint-electra-e2e-dca`), variable molecule sizes trigger repeated inductor recompiles, and running 2 `joint_novo` processes concurrently on a 24 GB RTX 3090 thrashes VRAM (each holds 2.6 GB `memory_embeddings.npy`, joint + MIST weights, and diffusion buffers).
   - Mitigation: run `joint_novo` sequentially (1 process on 24 GB) and bypass/disable `compile_denoiser` on small OOD benchmarks when recompile overhead dominates.
5. **`priors-v3` (18 cols) vs 16/8-col `prior_width` slicing and mandatory priors refresh** (`src/enveda_casmi/crossencoder/priors.py:16-28, 47-51, 251-287, 303-308`, `store.py:48-57, 72, 182-190`, `model.py:396-401`):
   - Base `PRIORS` = 8 cols (`coconut..bank`); `+ SetPriors` (`EXTRA_WIDTH = 8`: 6 depositors + 2 adduct terms) = 16 cols (`DEFAULT_PRIOR_WIDTH`); `+ V3_WIDTH = 2` (`npx_v2` 5-fold OOF LightGBM z-score clamped `±5.0`, `e180_only_non_np` masked to 0 when `masked | ~bank`) = **18 cols**.
   - `Ranker.prior_inputs()` raises `ValueError` if `available < self.prior_width` (`validate_prior_width`) and slices `priors[..., :self.prior_width]` when `available > self.prior_width`, so one 18-col `priors-v3` cache scores 18-, 16-, and 8-col checkpoints cleanly.
   - Because `SetPriors.__init__` raises `ValueError("misses structures or molecules: rerun priors")` if any key in `root/structures.parquet` is absent from `root/priors/structures.parquet`, re-run `write_set_priors()` after adding any new pack (`v3`, `e2e-dca`, `roles-deriv`) that appends structures via `Registry.save()`.

## Active validation wiring

- **Current `training.py` behavior** (`src/enveda_casmi/crossencoder/training.py:66, 206-214, 244-319, 468-482`, `scripts/adhoc/train_crossencoder.py:41-42, 51-88, 577-584`): `MONITOR = "class2/novel_mrr25"` (`save_top_k=0, save_last=True`) and `EpochReads` early-stops on `board_like_mrr25` (`PATIENCE = 4`) while saving `checkpoints/epoch-<n>.ckpt` every epoch. `validation_step` runs `rolled=True` **only** on `dataloader_idx == 1` (World 1), never runs `rolled=True` on World 2 (`P1`), never runs `drop=["predicted"]` (`P3`), and never computes z-scored logit spreads (`P2`/`P4`).
- **Recommended workflow now:** Keep training untouched and run the 2-stage OOD evaluation **post-hoc** over saved `checkpoints/epoch-<n>.ckpt` files on `bench-multims2` + `bench-ext` (1–2 min GPU, zero training overhead).
- **Future Lightning integration (unexecuted):** Promote `bench-multims2` and `bench-ext` (keeping `bench-ead` strictly held out) to `data/prepared/`, register them in `docs/data/registry.md` (`just data-check`), and add a lightweight end-of-epoch callback running the 4 Stage B passes (`normal`, `rolled_true`, `nopred`, `nopriors`).
