# FP-Max fold-0 pilot

Status (2026-12-09): built, Phase 0 read in the strict bank, smoke-tested and profiled; waiting for the go to launch. Worktree
`enveda-CASMI-fp-max`, branch `idea/fp-max-union`.

FP-Max fine-tunes the joint-definitive fold-0 encoder (formula chain and kNN memory included) and its merged-64 MIST
together for fingerprints only, with no decoder in the graph. A learned `CalibratedUnionHead` replaces the fixed
0.5/0.5 probability blend.

## Design

- **Start**: `outputs/kaggle/joint-definitive-fold0/dataset/joint.pt` (`JointModel.load`). The denoiser and the
  diffusion are set to `None`, so they carry no parameters and no gradients.
- **Union head** (`src/enveda_casmi/modular/fp_union.py`):
  - Calibrated branches: `z_enc' = (a_enc + r_enc) z_enc + b_enc` and `z_mist' = (a_mist + r_mist) logit(clip(p_mist, 1e-4)) + b_mist`.
    The scalars start at 1 / 0 and .55 / −.60. The 4,096-bit residuals `r` act on the scale and start at zero.
  - Per-bit bias: `b_union` (4,096, zero) is the head's only one.
  - Gate: an MLP (17 → 64 GELU → 1 + 16) gives `α_base` and rank-16 coefficients on a random 16 × 4,096 basis.
    `α = σ(α_base + coefficients · basis)`. The output layer starts at zero with bias logit(.70), so α starts at .70 for
    every bit and the basis still gets gradients. α is 0 without MIST.
  - Gate inputs: the ten test-adduct shares of the molecule's spectra, log(mass / 500), log1p of the mean peaks per spectrum,
    MIST's explained intensity, log1p of MIST's assigned fragments, the mean kNN top-1 cosine and the formula top-1
    probability and entropy. Explained intensity is the assigned fragment intensity over the spectrum's prepared
    intensity. Fragments are counted per spectrum, averaged per molecule and per candidate, then weighted by the
    formula weights.
  - Shared code: `candidate_diagnostics`, `spectrum_context` and `context_features` build these inputs in training
    and evaluation. Training weights the candidates by the softmax over the cached four (truth + top 3). Evaluation
    uses the formula list's probabilities, which include kNN votes. Known mismatch: training lists always hold the
    truth and carry no votes, so the formula features and the weighted explained intensity are more confident in
    training than at evaluation (formula top-1 is .89 on novel COCONUT). Noted, not changed.
  - Union: `z = (1 − α) z_enc' + α z_mist' + b_union`.
- **Loss**: L_fp(p, y) = (1 − cos) + .25 (1 − soft Tanimoto) + .5 BCE (float32, from logits). The total is
  L_fp(union) + .35 L_fp(encoder fused logits) + .35 [L_fp(MIST's formula mixture) + .4 folded intermediate cosine]
  + .1 formula NLL + .025 retrieval (the config's weight). Unset values were taken from the joint-definitive recipe:
  formula .1, retrieval .025, 16 MIST spectra a molecule, merged 64 fragments.
- **Guards**:
  - kNN bank dropout (.25 a molecule): the molecule's spectra are marked `empty` before `BitFusion`, so its fused
    logits are its own logits. Its kNN similarity feature is 0. The retrieval loss and `memory.update` still run.
  - Modality dropout per molecule: 15% α = 0 (MIST dropped), 15% α = 1 (encoder dropped), 70% full union.
  - kNN memory: rebuilt at the start of every epoch from the strict bank (below), as `train_joint_pipeline.py`
    does. Own structures are excluded from search in training.
  - Abort on a non-finite loss or gradient norm.
- **Data**:
  - Spectra: `joint-annot-f0-64` rows, real spectra only.
  - Leaks: training rows whose metric key, or any raw-key block of their role-table entry, is a banned block (fold-0
    hold-out, bench-main, bench-ead-confirm, the 133) are dropped at row selection. An independent recount of the kept
    rows' blocks must find no banned one, or the run stops.
  - Draws: fresh per-structure draws each epoch through `sample_weights()` → `SizeBatchSampler`. Weights are
    enveda-180 non-NP .25, COCONUT / np-examples 4, other 1; × 2.5 N-free, × 1.5 any non-[M+H]+ spectrum,
    × 1.5 mass > 450; clamped to [.25, 10].
- **Optimisation**:
  - AdamW: backbones (encoder + formula chain + MIST) 3e-5, head 3e-4, weight decay 1e-4, fused; bf16-mixed, clip 2.
  - Schedule: 300 linear warm-up steps, then a constant rate for up to 8 epochs.
  - Reads: `eval_fp_max.py`'s read (union, enc, mist, blend) at step 0 and every epoch end, on the freshly refreshed
    strict bank (`fp-reads.jsonl`). A new best union novel COCONUT cosine saves a full resumable `best.ckpt`; the
    step-0 read seeds it. Two reads in a row without a new best stop the run (patience 2). The best, the stale count
    and the last read step are stored in every checkpoint.
  - Cooldown: `--cooldown-from best.ckpt` branches a 0.5-epoch linear decay to 0 (AdamW moments from best.ckpt,
    sampler seed + 1000, no in-run reads) into `final_cooldown.ckpt`, which the full gate then reads.
  - Resume: `--resume` takes a full checkpoint; the sampler restarts at the saved epoch and skips the batches already
    drawn.
  - `export_joint.py` cannot take `best.ckpt` or `final_cooldown.ckpt` (no union head, no Kaggle bank); packaging a
    winner needs its own step.
  - MIST's prediction heads keep bf16 matmuls but take their sigmoids and products in fp32, so the calibrator sees
    unquantised probabilities near 1.
  - Compilation: the loss is compiled as one graph except `candidate_fingerprints`, which runs MIST's own compiled
    module outside it. Inside the outer graph, the gradient from the formula softmax through MIST's checkpointed
    outputs crashed Inductor's partitioner (`Node fma_32 was invalid, but is output`).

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

It reports mean and median cosine, top-64 and top-128 bit recall, BCE and formula top-1, and writes each arm's 133
fingerprints and formula lists to `bench133.npz`.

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

## Smoke test and profile

`outputs/experiments/fp-max/profile-200/` (200 steps with reads), `compile-check/` (160 steps, no reads, quiet
machine), `cooldown-smoke/` (20 cooldown steps from `profile-200`'s `best.ckpt`, then the gate's `eval_fp_max.py`).

- Load: 195 tensors loaded, 362 decoder tensors skipped, 0 unmatched; head new (12 tensors, 80,085 parameters).
- Leaks: 40 structures (809 spectra) dropped, 223,685 kept; recount overlap 0. Bank: 54,688 structures excluded.
- Draws: 2,335 steps an epoch; weighted shares NP .50, N-free .41, non-[M+H]+ .68, heavy .31, enveda-180-only .15
  (uniform .08 / .07 / .47 / .08 / .63).
- Step 0: the in-run read matches strict Phase 0 within .0006 on every arm (union = head at init .6034).
- 200 steps: no non-finite loss or gradient; union novel COCONUT .6034 → .6051, 133 .6740 → .6787 (new best at step
  200). Every MIST and formula-chain tensor and 94 of 97 encoder tensors changed; the gate's zero-initialised output
  layer reached .023, `mist_shift` −.60 → −.587.
- Speed: 892-909 ms a step after warm-up with the GPU at 99% (compute-bound), peak 10.2 GiB. Bank refresh 46-49 s, read
  35 s. The joint-definitive pipeline ran 700-740 ms a step on this 3090 with its decoder; the gap is unexplained.
  MIST takes about 60% of a step. Tried without gain: MIST compiled as its own graph, larger MIST chunks (900k pairs),
  uniform draws; MIST unchunked runs out of memory. The GPU showed 30-40% use from another (Windows-side) client
  during several timings.
- Cooldown branch and the gate's eval of a trainer checkpoint both run (`final_cooldown.ckpt` → union arm read).

## Launch

`outputs/experiments/fp-max/chain.sh`, detached:
`setsid nohup outputs/experiments/fp-max/chain.sh > outputs/experiments/fp-max/chain.out 2>&1 &`.
It trains into `outputs/experiments/fp-max/run/` (resuming from `last.ckpt` on a rerun), branches the cooldown from
`best.ckpt` into `run/cooldown/`, reads it with `eval_fp_max.py`, runs the decoder and CRv2 gate, and, if
`msgpt-np/run-oof/msgpt.pt` exists by then, stages the union arm for `eval_msgpt.py` and ranks its draws.

ETA: about 36.5 min an epoch (2,335 × .904 s + refresh + read). Early stopping ends the constant phase after 3 to 8
epochs (1.8-4.9 h); the cooldown adds about 21 min and the gate about 16 min (plus MSGPT if present): 2.4-5.5 h in
all.
