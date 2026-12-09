# MS-GPT natural-product SAFE adaptation (`E-289`)

Worktree `../enveda-CASMI-msgpt`, branch `idea/msgpt-np-safe`. Adapts the 150.1M Apache-2.0 SAFE conditional molecule-language model (`data/external/msgpt/ms_gpt_mlm.pt`, zero spectra / zero NIST) to natural products, Class-3 encoder-like bit noise and scaffold-first SAFE ordering, followed by an out-of-fold bank-masked predicted-FP LoRA (`r=16`). Nothing is uploaded or submitted.

Status 2026-12-09: Stage 2B trained on Vast.ai (RTX 4090); `run-np/msgpt.pt` and `run-oof/msgpt.pt` are local and verified. The 133-molecule gate evaluations with `scripts/adhoc/eval_msgpt.py` ran for both stages (`outputs/experiments/msgpt-np/gate-np/results.json`, `gate-oof/results.json`, and the GraphDenoiser + MS-GPT rank union in `gate-oof/rank_union_gpu.json`; not yet written up here). S118 (S117 + `run-oof/msgpt.pt` pooled into each unit's `--novo` shares) is built and smoke-checked locally, not uploaded ([S118 Kaggle step](#s118-kaggle-step-2026-12-09)).

## Assets and prior team variants (`data/external/msgpt/ORIGIN.md`)

Downloaded from `centralyds/casmi-msgpt` (`data/external/msgpt/`, registered in `docs/data/registry.md`):

- `ms_gpt_mlm.pt` (600 MB): 150.1M conditional SAFE GPT-2 model from `nielsr/MS-GPT-MLM` (`VIKI623/MS-GPT`, Apache-2.0), pretrained purely on PubChem structures with clean 4,096-bit r=2 Morgan fingerprints (up to 256 active bits) and molecular formula.
- `ms_gpt_mlm_ad.pt`: `ms_gpt_mlm.pt` with the authors' public NPLIB1 posterior LoRA (`r=4, alpha=8`) merged in (`K-58448177`, flat on LB).
- `ms_gpt_mlm_b3a2.pt`: `ms_gpt_mlm.pt` with teammate's MIST-`rk1` OOF posterior LoRA (`r=4, alpha=8`, 12,000 steps on the 38 conditioning-path linears) merged in (`K-58508881`, tested as 1 row at rank 4, flat on LB).
- `msgpt_plain.py` / `msgpt_dn.py` / `msgpt_tokenizer.json`: plain PyTorch port and SAFE tokenizer; re-implemented in `src/enveda_casmi/modeling/msgpt.py` and verified to 262/262 exact tensors against `ms_gpt_mlm.pt` (`outputs/experiments/msgpt-np/smoke/check.json`).

## Phase 1 stock benchmark (`outputs/experiments/msgpt-np/phase1-stock/`)

Exact same 133 bank-masked zero-leak natural products, dual-key-masked reference index (`outputs/experiments/decoder-inpaint/reference`) and 64-draw protocol as `../enveda-CASMI-graph-inpaint/docs/ongoing/decoder-inpaint.md`. Units 1–4 trained on the 74 `f0_*` molecules (0 of the 59 bench molecules), so 5-fold arms are clean on the 59 bench molecules only.

| Arm (64 draws, seed 42) | `out86_tz` 19 ↑ | `in86_tz_np` 40 ↑ | Bench 59 ↑ | `f0_np_ex_clean` 39 ↑ | `f0_large_np` 35 ↑ | All 133 ↑ |
|---|---|---|---|---|---|---|
| `stock/oracle-fp` | 18 (94.7%) | 39 (97.5%) | 57 (96.6%) | 39 (100.0%) | 27 (77.1%) | 123 (92.5%) |
| `stock/oracle` | 16 (84.2%) | 39 (97.5%) | 55 (93.2%) | 39 (100.0%) | 26 (74.3%) | 120 (90.2%) |
| `stock/flat-fold0` | 0 (0.0%) | 9 (22.5%) | 9 (15.3%) | 16 (41.0%) | 1 (2.9%) | 26 (19.5%) |
| `stock/prefix-fold0` | 0 (0.0%) | 10 (25.0%) | 10 (16.9%) | 16 (41.0%) | 1 (2.9%) | 27 (20.3%) |
| `stock/flat-5fold` | 0 (0.0%) | 10 (25.0%) | 10 (16.9%) | 35 (leaked) | 13 (leaked) | 58 (leaked) |
| `stock/prefix-5fold` | 0 (0.0%) | 10 (25.0%) | 10 (16.9%) | 33 (leaked) | 13 (leaked) | 56 (leaked) |
| `nplib1-adapter/flat-fold0` | 0 (0.0%) | 12 (30.0%) | 12 (20.3%) | — | — | — |
| `nplib1-adapter/flat-5fold` | 0 (0.0%) | 11 (27.5%) | 11 (18.6%) | — | — | — |
| `mist-oof-adapter/flat-fold0` | 0 (0.0%) | 13 (32.5%) | 13 (22.0%) | — | — | — |
| `mist-oof-adapter/flat-5fold` | 0 (0.0%) | 12 (30.0%) | 12 (20.3%) | — | — | — |
| Ref: `GraphDenoiser flat-fold0` | 0 (0.0%) | 15 (37.5%) | 15 (25.4%) | 24 (61.5%) | 2 (5.7%) | 41 (30.8%) |

- **Ceiling vs noisy-FP cliff:** On oracle FPs, `ms_gpt_mlm.pt` already recovers 123/133 (92.5%) including 18/19 `out86_tz` terpenoids and 27/35 `f0_large_np` (+25.7pp over `GraphDenoiser` oracle 18/35), with 0.0% 8–11-membered rings on `in86_tz_np` and 7.2% on `f0_large_np`. Under predicted fold-0 FPs, formula fidelity drops from 85.2% to 12% and exact recall collapses 92.5% → 19.5%.
- **Noisy-FP adaptation responds strongly:** Even teammate's tiny `r=4` MIST-`rk1` adapter (`b3a2`, trained on a different weaker reader) lifts `in86_tz_np` from 9/40 (22.5%) to 13/40 (32.5%, +10pp) and lifts own-list MRR on `in86_tz_np` from .111 to .228 (`rank.json`).
- **Complementarity vs `GraphDenoiser` (`phase1-top64/draws.parquet`):**
  - All 133 (fold-0 FP): `GraphDenoiser` 41 vs `stock/prefix-fold0` 27 → 24 shared, 17 GD-only, **3 MS-only** (union 44).
  - Clean Bench 59 (fold-0 FP): `GraphDenoiser` 15 vs `mist-oof-adapter` 13 → 11 shared, 4 GD-only, **2 MS-only** (union 17).
  - Clean Bench 59 (5-fold FP): `GraphDenoiser` 16 vs `mist-oof-adapter` 12 → 9 shared, 7 GD-only, **3 MS-only** (union 19).
- **CleavageRanker v2 (`rank.json`):** Own-list MRR@25 moves .111 → .113 (`stock/flat-fold0`), .130 → .136 (`stock/prefix-fold0`), .228 → .228 (`mist-oof-adapter/flat-fold0`) on `in86_tz_np`; on S117 tail (59 bench), S98 already lists all 40 `in86_tz_np` truths (.5821), while `stock/oracle-fp` recovers 17/19 `out86_tz` truths when appended to seats 21–25 (.5821 → .5965).

## Phase 2 implementation and smoke checks

- **Scaffold-first SAFE data builder (`scripts/adhoc/build_msgpt_safe_data.py`, `src/enveda_casmi/data/safe.py`):**
  - Stage 1 `np`: COCONUT (~690k × 4) + `described-np-v2-8b38dd6ea23b` (1,645,447 rows, of which 1,088,666 are `>500 Da`, × 2) + `np67m cnt>=2` (3.5M × 1, weighted 3× above 500 Da) ≈ **~9.5M sequences** (~37,000 steps at batch 256).
  - Stage 2 `oof`: ranker hold-outs 1–4 labelled structures (256,550 × 4 ≈ **~1.03M sequences**, ~4,000 steps at batch 256) with bank-masked predicted bits (`packs/definitive/probabilities.npy`, world 1).
  - Exclusions: 53,482 keys and 53,293 element-graph hashes covering fold-0 hold-out, `bench-main`, `bench-ead-confirm` and all 133 benchmark molecules (asserted 0 overlap).
  - **Smoke & large-molecule checks:**
    - `data-smoke` (2 workers): `np` 9,573 mols / 14,285 rows in 4.3 s (`1,154 mols/s/worker`), `oof` 19,471 mols / 77,884 rows in 24.9 s (`402 mols/s/worker`), 0 unencodable, 0 long, 0 round-trip failures, 0 excluded overlap.
    - Large NPs (`>= 35` heavy, `>500 Da`, n=1,000): **1,000/1,000 ok** (0 unencodable, 0 long, 0 round-trip; tokens 70/80/91/98/102 vs `MAX_TOKENS=254`).
    - Very large NPs (`>800 Da`, 56–60 heavy, n=597): **597/597 ok** (max 150 tokens vs 254).
- **Two-stage trainer (`scripts/adhoc/train_msgpt_np.py`, `src/enveda_casmi/training/msgpt.py`):**
  - Stage 1 (`np`): full 150.1M fine-tuning, lr `1e-4`, 2,000-step warmup, linear decay to 0, Class-3 calibrated `encoder_like` bit noise (matching `decoder-inpaint.md`, 15% clean batches), fixed `scatter_add_` so padded zero-value bit 0 never overwrites active bit 0.
  - Stage 2 (`oof`): `r=16, alpha=32` LoRA (1.39M params across the 38 conditioning-path linear layers), lr `2e-4`, 256-step warmup, linear decay to 0, merged back into standard `msgpt.pt` layout.
  - **Smoke (`outputs/experiments/msgpt-np/smoke/check.json`):** Both stages ran 3 steps end-to-end and wrote valid `msgpt.pt` checkpoints: `np` 286/286 trainable params with finite nonzero grads (norm 12.28), all 262 saved tensors changed and finite; `oof` 76/76 LoRA params finite, 26 packed conditioning tensors changed (corresponding to all 38 split linears), `changed_outside_lora: []`.

## Stage 2B training run (2026-12-09, `outputs/experiments/msgpt-np/`)

Vast instance: RTX 4090 24 GB (vetted 4,396 img/s at ~400 W, no SW power cap), EPYC 7642 96 vCPU, $0.49/h; about 4.6 h and $2.25 to the end of training. Code at `662536d` plus the builder change below (the remote copy had no `.git`, so the manifests' `git_revision` is null).

- **Stores (`data/{np,oof}/manifest.json`, 32 workers):** `np` 5,245,847 molecules (COCONUT 431,370, described-NP 1,460,914, np67m 3,353,563) → 8,000,871 rows in 22.9 min; `oof` 251,015 molecules → 1,004,060 rows in 3.8 min. `excluded_overlap` 0 in both, 0 unencodable, 0 long; 630 and 28 round-trip drops.
- **Builder change:** the first build stopped on `17 excluded keys escaped the graph hash`. These molecules are dropped by their key anyway, so `build_msgpt_safe_data.py` now records them in `dropped.key_only` (17 in `np`, 28 in `oof`) and keeps the final key-overlap check.
- **Batch 128, not 256:** batch 256 ran out of memory on the 24 GB card at step ~30. Batch 128 peaks at 18.5 GiB on the longest rows (199 tokens, 256 active bits). Same learning rates and warmups, so Stage 1 took 62,507 updates instead of 31,254.
- **Stage 1 `np` (`run-np`):** 62,507 steps in 2.68 h (6.49 steps/s, 99% GPU). Mean loss per 2,000 steps: .94 (first 1,000) → .38 (2k) → .25 (10k) → .21 (30k) → .20 (last 12k); no NaNs.
- **Stage 2 `oof` (`run-oof`):** 7,845 steps in 14 min (9.26 steps/s), 1.4M LoRA parameters. Mean loss per 1,000 steps .261 → .233; no NaNs.
- **Checkpoints:** both load with `weights_only=True` and `MsGpt.from_checkpoint`, with 262/262 finite tensors. `run-np` changes all 262 tensors against `ms_gpt_mlm.pt`; `run-oof` changes the 26 packed conditioning tensors against `run-np`. The remote log is in `logs/stage2b-remote.log`.

## S118 Kaggle step (2026-12-09)

`scripts/pipeline/msgpt_novo.py` runs after each unit's `joint_novo` in the S117 notebook. It re-encodes the share's molecules with the unit's encoder + MIST (the same blended fingerprint and `FORMULA_TOP` lists as `joint_novo`), draws 64 flat soft-query MS-GPT samples per molecule (`adapted/flat-fold0` sampling of `eval_msgpt.py`, seed 42; fp16 on the T4, bf16 on Ampere; non-finite logits abort), and pools the valid structures whose formula is in the molecule's `FORMULA_TOP` list or whose exact mass is within the joint's 10 ppm `mass_tolerance_ppm` (MS-GPT is only softly formula-conditioned; 24.4% of its `gate-oof` top-25 rows had another formula) into the share by molecule key: counts are added, lists reordered by count then first appearance, `samples` 64 + 64. Molecules without a formula list keep their row. The notebook overlays `msgpt.py` and `msgpt_novo.py` onto each unit's own joint code, since the five joint snapshots differ from the worktree in the spectra, encoder and joint modules. On the 10-molecule visible slice, worktree and snapshot code give the same fingerprints (max |Δ| 1.2e-7) and formula lists. Any exit code, a 1,500 s per-unit timeout or an invalid share restores the `joint_novo` shares (`scripts/adhoc/build_msgpt_notebook.py`). Dataset `outputs/kaggle/msgpt-np-v1`, notebook `outputs/kaggle/ranker-roles/notebook-wt-blind-inner-rrfk0-cleavage-msgpt`.

10-molecule visible-slice smoke (fold-0 joint, RTX 3090, after `Conv1D` was made autocast-native so attention and KV caches stay fp16; before it they ran fp32 at 5.81 GiB):

| Run | Draws | Valid | New structures | S117 top-25 entries dropped / new / moved | Encode VRAM | Sample VRAM | Encode s | Sample s |
|---|---|---|---|---|---|---|---|---|
| fp16 | 640 | 632 (626 fit formula or mass) | 92 | 15 / 54 / – | 5.34 GiB | 3.56 GiB | 8 | 8 |

The merged shares keep the `joint_novo` schema (`group` UInt32), have `samples` 128 and no nulls, keep every `joint_novo` SMILES, and pass `predict_ranker.stage_novo` from S117's ranker code. The notebook block, run locally, pools in 23.8 s; with a 5 s timeout it kills the process and restores the share byte-identical. Only two of the ten molecules had `joint_novo` lists longer than 25, so drops happen there; elsewhere MS-GPT fills empty seats.

## Stage 2B Vast.ai runbook (as planned)

Target host per `.agents/skills/gpu-vast/SKILL.md`: **`1× RTX PRO 6000 WS/S` (96 GB VRAM, 600 W stock power, >= 32 vCPUs, >= 100 GB disk, ~$1.73/hr)** with PyTorch template `cd01fef018f5123708641836aaedffc7`.

1. **Vet host (~1 min):** run `vet_host.py`; verify ~7,700 img/s at ~540 W with no SW Power Cap and scaling CPU memory copy.
2. **Sync code & inputs (~10–15 min over 16 Gbps):** rsync `../enveda-CASMI-msgpt` + copy `data/external/msgpt/`, `data/external/coconut/`, `data/prepared/described-np-v2-8b38dd6ea23b/`, `data/prepared/structures-v2-8b38dd6ea23b/structures.parquet`, `data/external/np67m/`, `outputs/experiments/one-model-ranker/fold{0..4}-definitive*/holdout/{molecules.parquet,packs/definitive/probabilities.npy}`, `outputs/experiments/team-merge/bench-{main,ead-confirm}/metadata.parquet`, `outputs/experiments/decoder-inpaint/reference/excluded.json`.
3. **Build full SAFE stores on Vast 32 vCPUs (~10–15 min):**
   ```bash
   ulimit -n 1048576
   PYTHONPATH=src:. uv run python scripts/adhoc/build_msgpt_safe_data.py \
     --output outputs/experiments/msgpt-np/data --workers 32
   ```
4. **Profile 100 steps first, then launch Stage 1 (~37k steps, est. ~3–5 h on PRO 6000 96 GB bf16, batch 256):**
   ```bash
   PYTHONPATH=src:. uv run python scripts/adhoc/train_msgpt_np.py \
     --stage np --start data/external/msgpt/ms_gpt_mlm.pt \
     --output outputs/experiments/msgpt-np/run-np --batch 256 --workers 8
   ```
5. **Stage 2 OOF LoRA (~4k steps, est. ~25–45 min):**
   ```bash
   PYTHONPATH=src:. uv run python scripts/adhoc/train_msgpt_np.py \
     --stage oof --start outputs/experiments/msgpt-np/run-np/msgpt.pt \
     --output outputs/experiments/msgpt-np/run-oof --batch 256 --workers 8
   ```
6. **Pull back `run-np/msgpt.pt` and `run-oof/msgpt.pt` (delete `checkpoints/last.ckpt`), destroy the Vast instance immediately, and evaluate locally on the 133 zero-leak NPs with `scripts/adhoc/eval_msgpt.py` (gate: >= +8pp over `mist-oof-adapter` / stock on `in86_tz_np` and clear gains on `f0_large_np` / `out86_tz`).**
   - **Estimated total Vast.ai time & cost:** ~4.5–6.5 h × `$1.73/hr` ≈ **$8–$12**.
