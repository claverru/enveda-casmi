# FP-Max fold-0 pilot

Status (2026-12-09): v1 stopped after one epoch and archived; v2 (two-stage) passed the smoke and profile gate and is ready to launch.
Worktree `enveda-CASMI-fp-max`, branch `idea/fp-max-union`.

FP-Max fine-tunes the joint-definitive fold-0 encoder (formula chain and kNN memory included) and its merged-64 MIST
together for fingerprints only, with no decoder in the graph, and learns how to combine them.

## v1 result (archived)

`outputs/experiments/fp-max/run-v1-archived/` (launched 20:26, stopped after the epoch-1 read). v1 trained an
in-sample `CalibratedUnionHead` (per-branch calibration, a context gate with a rank-16 per-bit term, a per-bit bias)
with the backbones.

| Novel COCONUT cos ↑ | Step 0 | Epoch 1 |
|---|---|---|
| union head | .6034 | .5835 |
| blend 0.5/0.5 | .6043 | .6093 |
| MIST | .5814 | .5837 |
| encoder | .5381 | .5592 |

The encoder gained 2.1–2.4 points on every suite and the fixed blend rose .6043 → .6093, but the union head collapsed
to MIST's level: on training molecules MIST is memorised, so the head undid the out-of-fold Platt scaling
(MIST scale plus its mean per-bit residual .55 → 1.04) and moved its MIST weight from .70 to about .81. Any gate or calibration fitted on Stage A's
own training molecules repeats this; v2 freezes them in Stage A and fits them out of sample in Stage B.

## v2 design

- **Start**: `outputs/kaggle/joint-definitive-fold0/dataset/joint.pt` (`JointModel.load`). The denoiser and the
  diffusion are set to `None`. MIST stays in eval mode (dropout off) while it trains, as in `train_joint_pipeline.py`,
  whose `Mist.load()` returns it in eval mode; train mode runs the dense 65×65 pair MLP and crashes Inductor's
  partitioner (`Node fma_32 was invalid, but is output`). The whole loss, MIST included, compiles as one graph. MIST's
  prediction heads keep bf16 matmuls but take their sigmoids and products in fp32.
- **Piece 1, dual-space union** (`src/enveda_casmi/modular/fp_union.py`, frozen in Stage A):
  `z_enc' = z_enc`, `z_mist' = .642 logit(clip(p_mist, 1e-4)) − .417` (the Phase 0 out-of-fold Platt fit);
  `z_prob = logit((1 − α) σ(z_enc') + α σ(z_mist'))` (OR-like), `z_log = (1 − α) z_enc' + α z_mist'` (AND-like);
  `z_base = (1 − γ) z_prob + γ z_log` with α .60, γ .25. No trainable parameter, so the in-sample collapse cannot happen.
- **Piece 2, `CrossModalBridge`** (trained in Stage A, about 1.5 M parameters, output starts at exactly zero):
  `Mist.with_hidden = True` returns MIST's hidden state with its four levels through the compiled `nn.Module`
  `candidate_fingerprints` path (`Mist.states` stays uncompiled for evaluation), and the hidden states are formula-mixed with the same weights and shares as the levels.
  Eight learned slots, conditioned on `Linear(LN(hidden) ⊕ log1p(formula mixture))`, cross-attend once (pre-norm, 4
  heads, dropout .2, residual FFN 256 → 512 → 256) to the encoder's spectrum tokens (512 → 256). The mean slot plus
  kNN top-1 similarity, formula top-1 and formula entropy go through LN → 259 → 128 → GELU → dropout .25 → a
  zero-initialised 128 → 4,096 layer: `Δ`. `z_bridge = z_base + Δ` on full-union rows; `Δ = 0` when a modality is
  dropped or MIST is absent. The formula mixture is the softmax over the cached candidates in training and the formula
  list's probabilities at evaluation, never the truth alone.
- **Loss**: L_fp(p, y) = (1 − cos) + .25 (1 − soft Tanimoto) + .5 BCE (float32, from logits). Stage A minimises
  L_fp(bridge) + .5 L_fp(base) + .35 L_fp(encoder) + .35 [L_fp(MIST mixture) + .4 folded intermediate cosine]
  + .1 formula NLL + .025 retrieval.
- **Guards**: kNN bank dropout .25 a molecule; modality dropout 15% MIST dropped (`z_base = z_enc'`), 15% encoder
  dropped (`z_base = z_mist'`), 70% full; MIST fragment drop on 35% of molecules, independent of modality dropout
  (after the MIST intensity augmentation, each non-precursor token zeroed with a per-molecule rate drawn in
  [.50, .85]; the encoder's peaks untouched); kNN memory rebuilt every epoch from the strict bank; abort on a
  non-finite loss or gradient norm.
- **Data**: `joint-annot-f0-64` rows; training rows whose metric key or raw-key block is banned (fold-0 hold-out,
  bench-main, bench-ead-confirm, the 133) dropped, with an independent recount. Fresh per-structure draws each epoch
  (enveda-180 non-NP .25, COCONUT / np-examples 4, other 1; × 2.5 N-free, × 1.5 non-[M+H]+, × 1.5 mass > 450; clamped
  to [.25, 10]).
- **Stage A optimisation** (`scripts/adhoc/train_fp_max.py`): AdamW fused, decay 1e-4, bf16-mixed, clip 2; encoder
  and formula chain 3e-5, MIST 1e-5, bridge 3e-4; 300 warm-up steps, then constant for up to 8 epochs. Reads (bridge,
  base, blend, enc, mist) at step 0 and every epoch end on the strict bank; a new best bridge novel COCONUT cosine
  saves a full resumable `best.ckpt`, two reads without one stop the run. `--cooldown-from best.ckpt` branches a
  0.5-epoch linear decay to zero into `final_cooldown.ckpt`. `export_joint.py` cannot take these checkpoints.
- **Stage B** (`scripts/adhoc/train_fp_max_stage_b.py`), strictly out of sample on the frozen Stage-A checkpoint:
  - Molecules: fold-0 hold-out `novel & ~massspecgym_train`, one per structure (most spectra), minus every structure
    whose metric-key or raw-key block is a block of the eval suites (their structures' role blocks and the 133's keys),
    bench-main or bench-ead-confirm. Zero block overlap with those and with Stage A's leak-free training rows is
    asserted. 90/10 train / inner validation by metric-key block.
  - Cache: the checkpoint's encoder, MIST and bridge run once on the strict bank (`cache.npz`: `encoder_logits` and
    `delta` float16; `mist`, `context` and `formula` float32; `truth` bool).
  - B1 `ContextGate`: four calibration scalars (from 1 / 0 / .642 / −.417) and a context MLP (17 → 32 GELU → α, γ, β,
    starting at .65 / .25 / 1 with β ∈ (0, 2); adduct shares left in [0, 1], continuous scalars standardised on B-train
    with floor .1 and clipped to [−5, 5]): `z_b1 = (1 − γ) z_prob + γ z_log + β Δ`, α and β 0 without MIST. AdamW 3e-3,
    batch 1,024.
  - B2 `BitRefiner`: B1's top-256 bits as tokens (bit embedding + calibrated encoder, MIST, B1 and Δ logits, the
    radius-0/1 share from `outputs/experiments/mist/bit-radii/shares.npy`, the bank marginal logit) plus a formula and
    a context token; 2 pre-norm transformer layers (width 256, 4 heads, dropout .2); a zero-initialised residual on the
    top-256 logits. B1 frozen; AdamW 3e-4, decay 1e-2, batch 256.
  - Both minimise L_fp and keep the best inner-validation cosine (patience 4 / 3).
  - Selection: `eval_fp_max.py --stage-b` adds `stage_b1` and `stage_b2`; `stage_b2` wins only if it beats `stage_b1`
    on novel COCONUT hard_knn and on bench133 cosine (`report.json` `winner`).

## Evaluation harness

`scripts/adhoc/eval_fp_max.py` reads three suites, fed through the raw Kaggle spectrum path (`spectrum_features`).

- **Strict bank**: every fold-0 hold-out structure, and every labelled structure whose metric key or raw-key block is
  a banned block, is out of the kNN bank: 54,688 structures, 505,292 spectra of the exported bank masked; a trained
  checkpoint's bank is rebuilt without them (`bank_memory(..., held=excluded)`), and the trainer's bank is the same.
  Every suite molecule searches with `spectrum_structures = −2`.
- Fold-0 strictly novel COCONUT: `novel & ~massspecgym_train & coconut`, one molecule per structure (the most spectra),
  859. Slices: with_N, N_free, hard_knn (`nearest` < .65), mass > 500, non-[M+H]+ (`non_protonated` > 0).
- Fold-0 strictly novel non-COCONUT: 2,000 drawn with seed 20261209 (class-2 guardrail).
- The 133 zero-leak class-3 rows (`out86_tz` 19, `in86_tz_np` 40, `f0_np_ex_clean` 39, `f0_large_np` 35), built
  with the decoder-inpaint gate's cohort code.

Arms: enc, mist, blend 0.5/0.5, base (Piece 1), the static Platt + blend control, bridge for a trained checkpoint,
stage_b1 / stage_b2 with `--stage-b`. It reports mean and median cosine, top-64 and top-128 bit recall, BCE and
formula top-1, and writes each arm's 133 fingerprints and formula lists to `bench133.npz`.

**End-count gate** (`decode_fp_max_bench.py`): the frozen `decoder-inpaint-oof-cooldown` decoder (128 condition
bits, graph-inpaint worktree first on `PYTHONPATH`) draws the gate's mixed-fold0 arm (32 flat + 32 retrieved-scaffold
inpainting draws) for each arm. CleavageRanker v2 (`outputs/kaggle/cleavage-ranker-v2/dataset/cleavage-ranker.pt`,
the packaged copy of `outputs/training/cleavage-ranker-v2` with its graph config) reorders each arm's own top 25 by
draw count under S117's gates. It reports exact hits over all draws, post-CRv2 rank-1 and rank-1–3 hits and own-list
MRR@25 before and after CRv2, by cohort. `--draws` ranks an `eval_msgpt.py` output instead;
`stage_fp_max_msgpt.py` builds MSGPT inputs from one arm (phase1-stock's cohort and formula draws, the arm's
fingerprints).

**Parity**: the first Phase 0 read used the gate's world (exported bank, only the 133's keys masked, hold-out
molecules excluding their own structure). It reproduced the gate's 133 cosines (max difference .0005), and its blend
arm decoded 49 exact hits (0 / 17 / 29 / 3) against the gate's mixed-fold0 48 (0 / 16 / 29 / 3), scaffold 58 against
59, CRv2 own-list MRR@25 .253 against .252. Kept in `outputs/experiments/fp-max/phase0-gate-world/`.

## Phase 0 (strict bank)

`outputs/experiments/fp-max/phase0/` (`report.json`, `bench133.npz`, `decode/decode.json`, `baseline.json`). Static
control: Platt a .642, b −.417, MIST weight .75 (both cross-fit halves agree), fitted on 2,837 non-133 rows.

| Arm | novel COCONUT cos ↑ | novel other cos ↑ | 133 cos ↑ | 133 exact hits ↑ | CRv2 rank-1 ↑ | CRv2 rank-1–3 ↑ | own-list MRR@25 after CRv2 ↑ |
|---|---|---|---|---|---|---|---|
| enc | .5382 | .6585 | .5729 | 30 | 11 | 20 | .117 |
| mist | .5814 | .7795 | .6676 | 47 | 31 | 38 | .266 |
| blend 0.5/0.5 | .6043 | .7764 | .6747 | 46 | 26 | 33 | .230 |
| head at init | .6034 | .7674 | .6737 | 44 | 29 | 32 | .242 |
| static | .6049 | .7821 | .6814 | 47 | 31 | 36 | .259 |

The strict bank costs the encoder about .01 cosine against the gate's world (blend novel COCONUT .6089 → .6043, 133
.6806 → .6747). Exact hits by cohort (`out86_tz` / `in86_tz_np` / `f0_np_ex_clean` / `f0_large_np`): blend 0 / 16 /
27 / 3, mist 0 / 16 / 28 / 3, static 0 / 16 / 27 / 4. Decoder draws are sampled, so arms within about 3 hits are
not separable.

## v2 smoke test and profile

Verified in `outputs/experiments/fp-max/v2-smoke/` (step-0 and step-160 reads) and `outputs/experiments/fp-max/v2-smoke-fixed/` (post-compile fix, Stage B 500-row smoke, `eval_fp_max.py --stage-b`, `stage_fp_max_msgpt.py`).

- **Speed and memory** (`v2-smoke-fixed`, 160 steps, `Mist.with_hidden = True` + `joint.fingerprint.compile(dynamic=True)`): **`600.9 ms/step`** after warmup, **`8.59 GiB`** peak VRAM, **`48.2 s`** strict-bank refresh, **`19–31 s`** suite read → **`~24.6 min/epoch`** (`2,335` steps). Compiling `Mist.states` as a bound method was ignored inside `checkpoint` (`915 ms/step`); switching to `nn.Module.compile` via `Mist.with_hidden = True` cut step time by 34%.
- **Weights and leaks**: strict load from `joint.pt` (195 loaded, 362 decoder tensors skipped, 0 unmatched; 27 bridge tensors, 1.49 M params); 0 non-finite losses or gradients; after 160 steps all branches updated (`enc` 108/111, `mist` 84/84, `bridge` 27/27 nonzero); Stage A kept 223,685 structures / 1,548,268 spectra (40 banned structures dropped, `remaining_overlap: 0`).
- **Stage-A 160-step read** (`v2-smoke`, strict bank, 0 masked): step-0 `bridge == base` (`novel_coconut .6076`, `novel_other .7747`, `bench133 .6784`, `out86_tz .4989`); by step 160 `enc` moved `.5382 → .5461`, `base` `.6076 → .6093`, `bridge` `novel_other .7747 → .7808` and `bench133 .6784 → .6806`.
- **Stage-B 500-row smoke + eval + MS-GPT staging** (`v2-smoke-fixed`): `32,610` candidates − `2,896` dropped for eval/bench blocks = **`29,714`** clean Stage-B structures (`suite_block_overlap: 0`, `stage_a_block_overlap: 0`); 500 rows encoded in **`4.4 s`** (`~4.4 min` extrapolated to all 29,714); B1 (`val_cos .7686 → .7687`, `bench133 .6812`, `f0_np_ex_clean .8084`) and B2 (`val_cos .7687 → .7710`, `novel_other .7873`, `f0_np_ex_clean .8106`) ran cleanly; `eval_fp_max.py --stage-b` finished in `88 s` and selected `stage_b1`; `stage_fp_max_msgpt.py` verified 133/133 cohort alignment.

## Launch

Ready to run: `outputs/experiments/fp-max/chain-v2.sh`, detached:
`setsid nohup outputs/experiments/fp-max/chain-v2.sh > outputs/experiments/fp-max/chain-v2.out 2>&1 &`.
ETA: **`~1.9–4.0 h` total** (Stage A 3–8 epochs at `~24.6 min/epoch` = `1.2–3.3 h`, 0.5-epoch cooldown `~13 min`, Stage B 29,714 rows `~7 min`, `eval_fp_max.py` `~1.5 min`, 5-arm E-288 decode + CRv2 `~15 min`, E-289 MS-GPT + CRv2 `~5 min`).
It trains Stage A into `outputs/experiments/fp-max/run-v2/` (resuming from `last.ckpt` on a rerun), branches the
cooldown from `best.ckpt` into `run-v2/cooldown/`, trains Stage B into `run-v2/cooldown/stage-b/`, reads all arms with
`eval_fp_max.py --stage-b` into `run-v2/cooldown/gate/`, runs the decoder and CRv2 gate on `blend`, `base`, `bridge`,
`stage_b1` and `stage_b2` (E-288), and stages the Stage-B winner for `eval_msgpt.py` and ranks its draws (E-289).
