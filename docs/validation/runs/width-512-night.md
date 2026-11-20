# Width-512 night, 2026-11-10/11

Run-by-run results of the night that made the 512-wide encoder work: QK norm, two GeMS-A passes and a stage-3 peak of
2e-4, against matched 5M decoders at token widths 512 and 256. The conclusions and recipe are in
[Encoder width 512](../../research/encoder/width-512.md); the formula-head diagnosis in
[QK norm at width 512](../../research/encoder/qk-norm-width.md); the code audit in
[night artifacts](../../research/review/2026-11-11-night-artifacts.md); the pool tower in
[pool memory retrieval](../../research/encoder/pool-memory-retrieval.md#e1-result-2026-11-11-gate-1-fails).

Comparisons are paired by molecule on the final epoch, 503 molecules × 16 samples unless marked 2,008 × 32. The stage-2
control is `encoder-screen-pre-wsd-cool1` (3 × 256, no QK norm; novel precision .369, rare recall .334, true mass
.363, false strength .252). The night's incumbent was `ft-fixed-h` (p̂ .0634; same-code twin `ft-gate-h` .0667), both
on the full-cache decoder, which no run here used.

## Runs

| Run | Change | Result |
|---|---|---|
| `pre-wide512-qk` and cooldown | One GeMS-A pass at `model.dim` 512 with QK norm | Detection accuracy / loss at the pass end .9739 / .0735 (3 × 256 .9691 / .0863; 512 without QK norm .9706 / .0821; 6 × 256 .9728 / .0763); after cooldown .9760 / .0678 (3 × 256 .9717 / .0790; 512 without QK .9738 / .0737). Bounding the logits also helps pretraining |
| `encoder-screen-pre-wide512-qk-cool` | Stage-2 screen of the 1-pass QK encoder, 512-wide bank, 4e-4 | Stable but behind the control: novel precision −.0057 ± .0015, true mass −.0076 ± .0016, rare recall −.0136 ± .0037, formula top-1 −.0599 ± .0091 (.840 against .903). Training formula loss stayed near .008 where the 256 screen reached .004 |
| `encoder-screen-pre-wide512-cool-clip` | q and k norms clipped to a logit bound of 50 on the unnormalised 512 encoder (code copy `qkclip`) | Collapsed at about step 1,950 (fingerprint .033 → .045, formula .006 → .009). Bounding layer-0 logits does not prevent the collapse from that encoder's geometry; clip pretraining dropped |
| `pre-wide512-qk-2p` and cooldown | Second GeMS pass at constant 4e-4 via `pretrain_encoder --continue-from pass-1.ckpt` (resumes exactly: step 81,929, loss .0738) | End of pass 2 .9759 / .0682 |
| `encoder-screen-pre-wide512-qk-2p-cool` | Stage-2 screen of the 2-pass QK encoder | Ahead of 3 × 256 from epoch 0: novel precision +.0013 ± .0016, true mass +.0102 ± .0018, rare recall +.0068 ± .0038, false strength +.0065 ± .0016, formula −.021 ± .008. Against the 1-pass screen: precision +.0070 ± .0016, true mass +.0178 ± .0019, rare recall +.0204 ± .0039, formula +.039 ± .009. The 512 encoder was underfit after one pass |
| `pretrain-5m-t512` | 5M cache `pretraining-v1.1-4a732d200b2c`, token width 512, 3 passes, 122,190 steps, 4e-4 schedule, 2 h at 16 steps a second | Graph loss .158 (0-10k) → .121 (10-20k) → .103 (pass 1 end) → .101 (pass 2) |
| `ft-wide512-qk-h` | Stage 3: 2-pass QK screen + `pretrain-5m-t512`, peak 4e-4 | Formula-loss jump at step 1,590 (300-step means .0015 → .0069 → .0098; `ft-gate-h` .0014-.0018 throughout), then collapse at about step 3,450 (fingerprint .022 → .048, formula .005 → .011); epoch 1 bit precision .270, p̂ .0029. Stopped |
| `ft-wide512-qk-lr2-h` | Same warm start, peak 2e-4 | Stable (fingerprint .018-.022, formula .0007-.0015 through step 4,800). Final p̂ .0483, novel .0269, found .169, true mass .527. Against `ft-gate-h` (different decoder data and rate): p̂ −.0184 ± .0046, true mass +.0145 ± .0030; the gap sits in sampling (validity .953 against .967, formula kept .922 against .946) |
| `ft-wide512-qk-enc-h` | Backbone (`peaks`, `context`, `adduct`, 9.88M parameters) at 2e-4, the rest (60.96M) at 4e-4 (code copy `encrate`) | Stable, final p̂ .0431. Against `lr2-h`: p̂ −.0052 ± .0032, formula top-1 −.020 ± .008 (novel −.046 ± .014). The fragile part at 512 is the formula path (mixing layer and formula head), not only the backbone |
| `pretrain-5m-t256`, `ft-wsd-5m-h` | 256 control: `encoder-screen-pre-wsd-cool1` + 5M decoder at token width 256, 4e-4 | p̂ .0454, novel .0232. `lr2-h` − it: p̂ +.0030 ± .0038, true mass +.0137 ± .0030. Against `ft-gate-h`: p̂ −.0214 ± .0042, the [full-cache decoder's value](full-cache-pretraining.md#full-cache-against-5m-at-matched-encoders) |
| `pre-256-qk`, cooldown, `encoder-screen-pre-256-qk-cool` | QK norm at 256 | GeMS end of pass .9697 / .0844 (no QK .9691 / .0863). Screen against the control: novel precision −.0036 ± .0016, true mass −.0025 ± .0017, rare recall −.0054 ± .0037, formula −.018 ± .007. QK norm costs about .02 of formula top-1 at either width; not adopted at 256 |
| `ft-wsd-5m-lr2-h` | 256 control at a 2e-4 peak | p̂ .0456, novel .0209; rate effect at 256 +.0002 ± .0025. `lr2-h` − it: p̂ +.0027 ± .0034, novel +.0060 ± .0047, true mass +.0182 ± .0029, formula +.012 ± .008 |
| `rv-ft-wide512-qk-lr2-h`, `rv-ft-wsd-5m-lr2-h` | Re-validation at 2,008 × 32 | p̂ .0474 against .0422: **+.0051 ± .0015**, relatives +.0075 ± .0023, novel +.0024 ± .0018, true mass +.0144 ± .0016, formula −.007 ± .005 |
| `ws-wsd2p-5m`, `ft-wsd2p-5m-lr2-h` | Matched 2-pass 256 control (`encoder-screen-pre-wsd-cool2` + 5M decoder, 2e-4) | 503: p̂ .0466; 2,008 × 32: p̂ .0404. `rv-ft-wide512-qk-lr2-h` − it: **p̂ +.0070 ± .0015**, relatives +.0104 ± .0023, novel +.0029 ± .0017. The 512 gain is width |
| `pool-tower` | E1 of pool memory retrieval: frozen query, new structure tower | Gate 1 fails: novel weighted Tanimoto .181 against .249 for the training memory |

## Checks

- **Decoder at `model.dim` 512:** `GraphLayer.cross` is `nn.MultiheadAttention(dim, kdim=token_dim, vdim=token_dim)`;
  with equal widths PyTorch registers one fused `in_proj_weight` and leaves `q_proj_weight`, `k_proj_weight` and
  `v_proj_weight` as `None`, so every 512 decoder job crashed at its first step. Fixed by taking q, k, v from
  `in_proj_weight.chunk(3)` at equal widths (now `projection_weights` in `modeling/graph.py`).
- **Bank width:** `EmbeddingMemory` stores `model.dim`-wide rows with no projection (the frozen random 512 → 256
  `memory.query` removed); fused search at depth 512 gives the plain search's values, 16.5 against 20.3 ms per
  256-query chunk.
- **Decoder-path equivalence:** `eqv-gate` (the `ft-gate-h` recipe on the night's code, 700 steps) matched graph
  (.443 against .442) and hydrogen losses; `eqv-gate-rv` (re-validation of `ft-gate-h` on that code) p̂ +.0012 ±
  .0009 against the original code. So `ft-deep6-h`'s slow epoch 0 came from its 6-layer warm start.
- **Warm starts:** `scripts/adhoc/build_warm_start.py` builds a stage-3 warm start from a screen checkpoint (minus
  `diffusion.*` and the detector) plus a decoder file; it reproduces `deep6-warm-start.pt` key for key. The warm start
  must keep `encoder.memory.*`.

## Stop rule for a 512 fine-tune

Stop when the 300-step mean of `train/fingerprint` is at or above .035 in two consecutive windows after step 1,500
(healthy .020-.024, collapsed .045-.054). A formula mean above .005 is an early warning, about 1,860 steps ahead of
the collapse in `ft-wide512-qk-h`, not a stop. Ignore isolated infinite formula losses (single-molecule batches,
[night artifacts](../../research/review/2026-11-11-night-artifacts.md)).

Stop fine-tunes with SIGKILL: a SIGTERM-stopped fine-tune survived 10 minutes holding 12 GB of GPU memory, kept alive
by its RDKit spawn pool.

## Stability candidates not run

Stage-3 stability candidates had the 2e-4 run collapsed; it did not. Built as a code copy from `qknorm`
(`outputs/experiments/encoder-screen/sgdec`): the decoder and detector read detached spectrum tokens, the formula head
stays attached. Proposed, not built: `qkmix` (per-head QK LayerNorm on the mixing layer and the detector's attention)
and `encrate4` (backbone at .25× the rate).
