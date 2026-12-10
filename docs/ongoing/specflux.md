# SpecFlux v2 (`E-297`)

Clean-sheet, 5-fold, zero-leak, pure-2D-inference forward MS/MS spectrum predictor (`24.78M` params) in `src/enveda_casmi/specflux/`.

## Architecture & Data

- **Warm-start backbone (`20.45M`):** `GraphEncoder` (`L=6, D=384, D_e=64`) loaded from `outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt`, extended to `max_atoms=96` (dynamic buckets `16..96` step 8), `OTHER` heavy-element slot with exact isotope mass, and zero-init `nn.Embedding(5, 384)` for formal charges `[-2..+2]`.
- **Cleavage & chemistry (`specflux/chemistry.py`):** `Chem.RemoveHs` once before graph & SMARTS extraction; deterministic lability-sorted 1/2-cut cleavage (`<=384` + precursor token `0`); 18 tight SMARTS-gated NL operators (12 small NLs, 4 pyranose sugars, 2 phenolic acyl ketenes `coumaroyl C9H6O2` / `caffeoyl C9H6O3`); dedicated `adduct_dissoc` (`NUM_NL_SLOTS=20`) fragment curve for `[M+NH4]+ -> [M+H]+`, `[M+CH2O2-H]- -> [M-H]-`, and `[M+Cl]- -> [M-H]-` (no `[M+Na]+`/`[M+K]+` protonated precursor); 10 monomer test adducts only (all 338k dimers dropped, `multiplex-v2` joined via offset-stacked `structures-v2`); CPU `2 mDa` single-linkage scatter clustering.
- **Model (`specflux/model.py`):** 2-layer FiLM `ChargeField`, linear `SubgraphPool` (`[mean(S), sum(alpha*h), mean(G\S)]`, no `max(S)`), gradient-checkpointed `FragSetTransformer` (`D=256, 8` heads), sparse `ChannelABHead` (`K_act<=2,048`) with peak-normalized modality-scaled breakdown curves, hard-masked exclusive `ChannelCHead` (`top-2,048` frag + `top-1,024` NL subformulas per fold), query-only `EnergyDepthClassifier` (`CID` + `EAD` grids) for missing CE, NaN-free `fp32` `scatter_add_` / cloglog hurdle with ghost-free `p_sqrt`, and fold-by-fold CPU `fp16` backbone caching in `eval_specflux.py` (`SpecFluxPredictor.load` fails closed on missing `vocab_c`).
- **Losses & scoring (`specflux/losses.py`, `specflux/scoring.py`):** `O(P_pred log P_obs)` `searchsorted` 2-neighbor Gaussian routing (`sigma_mz = max(15 ppm, 10 mDa)`) + analytical unmatched JS term, `SmoothL1(p_sqrt, y_sqrt)`, floor-censored `FocalBCE`, multi-CE `L_ramp`, Stage-2 self-mined `K<=8` hard isomers with learnable `tau_learn >= 0.03`, and `z(SpecFlux)` scoring with floor-gated capped `LLR_exist`.

## CLIs & Launch Commands (GPU Ready)

1. `python -m scripts.pipeline.train_specflux prepare --fold 0` (`~2 min` CPU/GPU)
2. `python -m scripts.pipeline.train_specflux train-stage1 --fold 0 --batch-size 96 --outputs-root outputs` (`~5.5 h` RTX 4090 / `~2.5 h` H100)
3. `python -m scripts.pipeline.train_specflux mine-stage2 --fold 0 --stage1-bundle outputs/training/specflux-v2-f0-s1/stage1.pt` (`~20 min` RTX 4090 / `~10 min` H100)
4. `python -m scripts.pipeline.train_specflux train-stage2 --fold 0 --stage1-bundle outputs/training/specflux-v2-f0-s1/stage1.pt --outputs-root outputs` (`~2.0 h` RTX 4090 / `~0.9 h` H100)
5. `python -m scripts.pipeline.eval_specflux --checkpoints outputs/training/specflux-v2-f0-s2/stage2.pt --ead --swapped --check-batch-invariance` (`~3 min` GPU)
6. `python -m scripts.pipeline.export_specflux --checkpoints outputs/training/specflux-v2-f0-s2/stage2.pt --output-dir outputs/exported/specflux-v2-f0 --fp16 --verify` (`< 10 s`)
