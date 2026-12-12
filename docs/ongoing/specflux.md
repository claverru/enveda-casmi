# SpecFlux v2 (`E-297`)

Clean-sheet, 5-fold, zero-leak, pure-2D-inference forward MS/MS spectrum predictor (`24.78M` params) in `src/enveda_casmi/specflux/`.

## Architecture & Data

- **Warm-start backbone (`20.45M`):** `GraphEncoder` (`L=6, D=384, D_e=64`) loaded from `outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt`, extended to `max_atoms=96` (dynamic buckets `16..96` step 8), `OTHER` heavy-element slot with exact isotope mass, and zero-init `nn.Embedding(5, 384)` for formal charges `[-2..+2]`.
- **Cleavage & chemistry (`specflux/chemistry.py`):** `Chem.RemoveHs` once before graph & SMARTS extraction; deterministic lability-sorted 1/2-cut cleavage (`<=384` + precursor token `0`); 18 tight SMARTS-gated NL operators (12 small NLs, 4 pyranose sugars, 2 phenolic acyl ketenes `coumaroyl C9H6O2` / `caffeoyl C9H6O3`); dedicated `adduct_dissoc` (`NUM_NL_SLOTS=20`) fragment curve for `[M+NH4]+ -> [M+H]+`, `[M+CH2O2-H]- -> [M-H]-`, and `[M+Cl]- -> [M-H]-` (no `[M+Na]+`/`[M+K]+` protonated precursor); 10 monomer test adducts only (all 338k dimers dropped, `multiplex-v2` joined via offset-stacked `structures-v2`); CPU `2 mDa` single-linkage scatter clustering.
- **Model (`specflux/model.py`):** 2-layer FiLM `ChargeField` (SDPA attention), linear `SubgraphPool` (`[mean(S), sum(alpha*h), mean(G\S)]`, no `max(S)`), SDPA `FragSetTransformer` (`D=256, 8` heads), sparse `ChannelABHead` (`K_act<=2,048`) with log-space flux (`log_a0`, `log_amp`, `log_p_car`, `log_p_dh`, `F.logsigmoid` breakdown curves, shift-invariant `max_log_e` normalization) and vectorized `evaluate_energies`, hard-masked exclusive `ChannelCHead` (`top-2,048` frag + `top-1,024` NL subformulas per fold, suppressed init `-3.5`), query-only `EnergyDepthClassifier` (`CID` + `EAD` grids) for missing CE, NaN-free `fp32` `scatter_add_` with ghost-free `p_sqrt` (`SQRT_EPS=1e-12`, `SQRT_SHIFT=1e-6`), `grad_checkpointing=False` default, and fold-by-fold CPU `fp16` backbone caching + layout caching + batched DMA transfers in `inference.py`/`eval_specflux.py` (`SpecFluxPredictor.load` fails closed on missing `vocab_c`).
- **Losses & scoring (`specflux/losses.py`, `specflux/scoring.py`):** `O(P_pred log P_obs)` `searchsorted` 2-neighbor Gaussian routing (`sigma_mz = max(15 ppm, 10 mDa)`) + analytical unmatched JS term, `SmoothL1(p_sqrt, y_sqrt)`, multi-CE `L_ramp`, Channel-C `c_sqrt_mass` penalty, and `z(SpecFlux)` scoring (`ent_sqrt + 0.5*ent_lin + 0.25*FluxCorr_dE`).

## CLIs & Calibrated RTX 3090 Launch Commands

1. `python -m scripts.pipeline.train_specflux prepare --fold 0` (`~1.7 min`, measured `1m42s`)
2. `python -m scripts.pipeline.train_specflux train-stage1 --fold 0 --batch-size 96 --outputs-root outputs` (`~65-75 min` for 4 epochs × 250k on RTX 3090; measured `260-548.8 bundles/s`, `<= 8.89 GB` VRAM)
3. `python -m scripts.pipeline.train_specflux mine-stage2 --fold 0 --stage1-bundle outputs/training/specflux-v2-f0-s1/stage1.pt` (`~35-45 min` for 60k bundles on RTX 3090)
4. `python -m scripts.pipeline.train_specflux train-stage2 --fold 0 --stage1-bundle outputs/training/specflux-v2-f0-s1/stage1.pt --outputs-root outputs` (`~35-45 min` for 1 epoch × 60k on RTX 3090; `<= 8.65 GB` VRAM)
5. `python -m scripts.pipeline.eval_specflux --checkpoints outputs/training/specflux-v2-f0-s2/stage2.pt --ead --swapped --check-batch-invariance` (`~2 min` per fold on RTX 3090; measured `1m55s`)
6. `python -m scripts.pipeline.export_specflux --checkpoints outputs/training/specflux-v2-f0-s2/stage2.pt --output-dir outputs/exported/specflux-v2-f0 --fp16 --verify` (`< 5 s`; measured `3.28 s`, `47.484 MB` `fold-0.pt`)
