# Night artifacts audit, 2026-11-11

Question: are the bad results of the [2026-11-10/11 night](../../validation/runs/width-512-night.md) code artifacts or
model effects? Scope: the code copies `qknorm`, `encrate`, `qkclip`, `sgdec` under
`outputs/experiments/encoder-screen/`, today's refactor (`git diff HEAD -- src scripts`), the warm-start builder and
the 512 decoder pretraining. CPU only (4 threads, a few batches); nothing was run on the GPU and no code, queue or
config was changed.

## Verdict

No bug was found that explains the 512 results. The collapse, the weaker formula head at 4e-4 and the p̂ gap to
`ft-gate-h` are model or recipe effects on the evidence below. One real defect was found (the infinite formula
loss), but it is not specific to 512 and it does not change training. Two statements in the night log are wrong and
are corrected here.

## Findings, ranked

### 1. Infinite formula loss: every single-molecule batch, at any width (confirmed trigger, mechanism open; low impact)

- **Where:** `training/lightning.py:210` (`chosen_nll(...)` inside the compiled `losses`), `training/losses.py:15-24`,
  batches from `data/dataset.py:490-510` (`SizeBatchSampler.batches`).
- **Trigger, confirmed:** the sampler was replayed on the CPU (seed 20261101, 512 `MoleculeModel` built first, then
  the sampler; it reproduces the run's epoch length of 2,276). In the five epochs of a 512 run exactly one logged
  batch (`batch_index % 10 == 0`) holds a single molecule: epoch 2, batch 40, global step 4,592, written to the CSV
  row at step 4,599. It is dataset index 260,534 (structure 268,625, C55H84O25, 80 atoms, 513 formula choices), the
  remainder at the end of a size-sorted pool (`MAX_BATCH_PAIRS // 80**2` = 23 a batch). The same replay at 256
  (3 or 6 layers) gives 15 single-molecule batches, none at a logged index, which matches `ft-gate-h`,
  `encoder-screen-pre-wsd-cool1` and `ft-deep6-h` showing no infinity.
- **Not 512-specific:** 81 earlier runs carry the same isolated `inf` in `train/formula`, all at width 256 or below
  (for example step 4,809 in 17 encoder screens, 9,019 in the `clean-fade*` family, 6,149 in `ft-clean`). The step
  depends only on the architecture.
- **The night log's premise is wrong:** 256 and 512 runs do not share a batch order. `MoleculeModel.__init__` draws
  from the torch generator before the sampler does, so the order changes with every architecture change (epoch
  length 2,274 at 256 against 2,276 at 512 in the metrics files).
- **Effect on training:** none visible. The runs continue, so the gradients are finite; `inf` with finite gradients
  is the signature of the true formula scoring −∞ while another candidate stays finite, which gives that molecule a
  zero formula gradient (checked on `chosen_nll` directly). About 6 steps of 11,380 at 512 and 15 at 256 lose their
  formula gradient. Do not use it as a stop rule.
- **Mechanism, not found:** the eager CPU replay of that batch from `encoder-screen-pre-wide512-qk-2p-cool` gives a
  formula loss of exactly 0 in fp32 and under bf16 autocast (true score −3,204, the maximum; no non-finite value
  anywhere). So the infinity comes from the compiled CUDA path on a batch of one molecule (size-1 specialisation of
  `torch.compile(self.losses, dynamic=True)`). Inductor's CPU backend fails to compile this function, so it could not
  be reproduced without the GPU. **GPU check, 2026-11-11:** on dataset index 260,534 alone, eager `losses` gives a
  formula loss of 0.0 and `compiled_losses` gives inf; a two-molecule batch gives 0.0 both ways, and fingerprint and
  retrieval agree. So `torch.compile(dynamic=True)` mishandles the batch-size-1 case of `chosen_nll`.
- **Related, cosmetic:** CSV rows are written at steps ≡ 9 (mod 10) but hold the values of the last batch with
  `batch_index % 10 == 0`, up to 9 steps earlier (7 in epoch 2 at 512). Step numbers quoted from the CSV are late by
  that much.

### 2. Formula head: unanchored means for absent elements (design weakness, any width; plausible, small)

- **Where:** `modeling/model.py:22-27`, `training/lightning.py:206-210`.
- **What:** the softmax over candidates only sees differences, so the head drifts to means of −4 to −7 (−40 to −70
  atoms) for F, P, Cl, Br, I with log-variances of −3 to −5. Every candidate score is −700 to −3,200 and the ranking
  is the difference of large numbers. Same at 256 (`ft-gate-h`) and 512.
- **Ruled out as the 512 deficit:** fp32 against bf16 on 384 molecules changes head top-1 by 1 of 384 at 256 and 0 of
  384 at 512; predicted counts move by .01 atoms (median) and at most .23.

### 3. Packed cross-attention initialisation at token width 512 (plausible, negligible)

- **Where:** `modeling/graph.py:167-177`; PyTorch packs q, k, v into `in_proj_weight` when `kdim == embed_dim`.
- **What:** Xavier bound .054 for the packed 1,536 × 512 matrix against .077 (q) and .088 (k, v) with separate
  weights at token width 256. Only the starting scale of `pretrain-5m-t512` differs; its graph loss at 10-20k steps
  (.121) matches the full-cache run (.123).

### 4. Half-precision hazards outside tonight's runs (plausible)

- `scripts/pipeline/predict.py:63-73` runs fp16 autocast. An unnormalised 512 encoder has layer-0 logits of 5.7M
  (fp16 overflows at 65,504) and would give non-finite attention; QK-normalised and 256 encoders (max logit 154 and
  1,860) are inside the range.
- Rounding q and k to bf16 shifts the unnormalised 512 layer-0 logits by 40 (median) to 1,000 (99th percentile)
  units, yet the attention argmax agrees on 98% of rows and the layer output moves by 2-3% (256: .2%; QK 512: .5%).
  So bf16 is not what collapses the unnormalised 512 screens.

## Ruled out

| Suspicion | Check | Result |
|---|---|---|
| Warm start misses keys at 512 | `wide512-qk-warm-start.pt` against a fresh 512 `MoleculeModel` from `qknorm` | 447 of 488 keys; the 41 missing are the gate network (38) and the three diffusion buffers, as in the 256 recipe. No unexpected keys, no shape mismatch, all 362 decoder keys equal `pretrain-5m-t512/decoder.pt`, every other key equals the screen checkpoint, `query_norms` and `key_norms` present |
| 512 bank broken | same file | 2,539,608 × 512 bf16 rows, 1,817,414 owners set, unit norms; no `memory.query` key left |
| Decoder pretraining trained something else | `training/pretraining.py`, `decoder.pt` keys | 359 `denoiser.*` keys plus bit embedding and strength at width 512; the cross-attention is the packed `in_proj_weight`, read as q, k, v by `projection_weights` in training and sampling alike |
| 5M cache format | `data/dataset.py` `OnBitGraphs` | same `graph_tensors` and `graph_hydrogens` as the fine-tune; the fine-tune starts at hydrogens .023 and valence .002 |
| Packed encoder or QK norms differ between training and evaluation | CPU fallback path with the trained 512 weights | sensible outputs (head top-1 .94-.99 on training batches), so the varlen and padded paths agree at head width 64 |
| `formula_votes`, fused search at depth 512 | read against the previous code | same selection and weights; the kernel loops over depth in blocks of 32 and falls back on overflow |
| `encrate`, `qkclip`, `sgdec` copies | diffs against `src` and `qknorm` | only the intended lines differ |
| bf16 in the formula head | finding 2 | no effect |

## What explains the symptoms

- **Collapse without QK norm, and of `ft-wide512-qk-h` at 4e-4:** no code cause found; rate-sensitive model
  behaviour (the same warm start is stable at 2e-4 and with the backbone at 2e-4).
- **Formula head at 4e-4:** the training formula loss rises to .004-.011 from step 1,200 in `ft-wide512-qk-h` and
  stays at .0011-.0015 in `ft-wide512-qk-lr2-h` (`ft-gate-h` .0015-.0019). Rate, not arithmetic.
- **p̂ .0483 against .0667:** `ft-wide512-qk-lr2-h` is ahead of `ft-gate-h` on the encoder side (true mass .527
  against .513, formula top-1 .944 against .934) and level on validation graph loss (.126 against .133), but its
  samples are less often valid (.953 against .967) and less often keep the formula (.922 against .946). The loss is
  on the decoder's sampling, where the two runs differ by the pretraining data (5M against the full cache). Only
  `ft-wsd-5m-h` separates that from width.

## Method

Scripts were temporary (session scratchpad): sampler replay, formula-path replay of the reconstructed batches,
key comparison, and fp32 against bf16 comparisons of layer-0 attention and of the formula head. Checkpoints:
`encoder-screen-pre-wide512-qk-2p-cool`, `ft-wide512-qk-lr2-h`, `ft-gate-h`, and the encoders `pre-wsd-cool1`,
`pre-wide512-cool`, `pre-wide512-qk-2p-cool`.
