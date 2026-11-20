# Encoder width 512

A 512-wide spectrum encoder (3 peak layers, 8 heads of 64) raises p̂ over the 256-wide one once three things are
in place: QK-normalised peak attention, two GeMS-A passes and a stage-3 peak learning rate of 2e-4. Evidence from
the night of 2026-11-10/11 ([run log](../../validation/runs/width-512-night.md)); every number below is from
that log unless linked otherwise.

## Result

At matched 5M decoders (`pretrain-5m-t512` and `pretrain-5m-t256`, the same 5M cache and schedule at token widths 512
and 256), both fine-tunes at a 2e-4 peak, re-validated at 2,008 × 32:

| `ft-wide512-qk-lr2-h` against | p̂ | novel p̂ | relatives p̂ | true mass |
|---|---|---|---|---|
| `ft-wsd-5m-lr2-h` (256, one GeMS pass) | +.0051 ± .0015 | +.0024 ± .0018 | +.0075 ± .0023 | +.0144 ± .0016 |
| `ft-wsd2p-5m-lr2-h` (256, two GeMS passes) | **+.0070 ± .0015** | +.0029 ± .0017 | +.0104 ± .0023 | +.0136 ± .0016 |

p̂ levels: .0474 (512), .0422 and .0404 (256). The gain is width, not pretraining length: at 256 a second GeMS pass
is level (stage 2: `encoder-screen-pre-wsd-cool2`; stage 3: the second row) and the rate makes no difference
(`ft-wsd-5m-lr2-h` − `ft-wsd-5m-h`, 4e-4: p̂ +.0002 ± .0025). Unlike depth (6 layers, level on p̂,
[encoder pretraining](../../validation/runs/encoder-pretraining.md)), the true-mass gain reaches p̂, mostly on relatives.

## Recipe

1. **GeMS-A pretraining:** `model.dim` 512, QK norm, two passes at a constant 4e-4 (`pass_decay` 1.0; the second via
   `pretrain_encoder --continue-from …/pass-1.ckpt`), then an 8,192-step cooldown from 4e-4 to 0. About 2 h on the
   packed encoder. Runs `pre-wide512-qk`, `pre-wide512-qk-2p`, `pre-wide512-qk-2p-cool`.
2. **Stage 2:** the encoder-only screen at the usual 4e-4 (`encoder-screen-pre-wide512-qk-2p-cool`, stable).
3. **Stage 3:** warm start from the screen plus a decoder pretrained at token width 512
   (`scripts/adhoc/build_warm_start.py`), fine-tune at a **2e-4** peak (`ft-wide512-qk-lr2-h`).
4. **KNN memory:** the bank rows are `model.dim` wide (512); the frozen random 512 → 256 projection is gone
   (2026-11-10, in `src/`).
5. **Code:** QK norm is a per-head `nn.LayerNorm(head_dim)` on the queries and keys of every peak layer, cast back to
   the value dtype so `varlen_attn` still applies (`modeling/peaks.py` `query_norms`, `key_norms`;
   `modeling/attention.py` `packed_attention`). **Adopted 2026-11-12:** moved from the code copy
   `outputs/experiments/encoder-screen/qknorm` into `src/` unconditionally, with `configs/baseline.yaml` at
   `model.dim` 512, `trainer.learning_rate` 2e-4 and `encoder_pretraining` two passes at a constant rate
   (`epochs` 2, `pass_decay` 1.0). Checkpoints without QK norm (every 256 run, `ft-gate-h`) no longer load in
   `src/`; their bundles keep their own code.

## Why each piece

| Piece | Without it | Evidence |
|---|---|---|
| QK norm | Every 512 fine-tune collapses at a random step 1,500-3,500: GeMS pretraining at 512 drives layer-0 attention logits to about 5.8M (256: about 2,000) with 28% one-hot rows, and the layers above go uniform | `encoder-screen-pre-wide512-cool` (4e-4), `-lr2` (2e-4), the plain-search and original-code reruns; [QK norm at width 512](qk-norm-width.md) |
| Not logit clipping | Clipping q and k to a logit bound of 50 on the unnormalised encoder still collapsed at step ~1,950 | `encoder-screen-pre-wide512-cool-clip` |
| Two GeMS passes | One pass: stable but behind 256 on every bit metric (novel precision −.006, rare recall −.014, formula −.060) | `encoder-screen-pre-wide512-qk-cool` against `-qk-2p-cool`: rare recall +.020 ± .004, formula +.039 ± .009 |
| Stage-3 peak 2e-4 | At 4e-4 the fine-tune collapses at step ~3,450, after a formula-loss jump at ~1,600 | `ft-wide512-qk-h` |
| The whole model at 2e-4 | Backbone at 2e-4 with the rest at 4e-4 is worse (p̂ −.0052 ± .0032, formula −.020 ± .008): the formula path (mixing layer, formula head) is the fragile part | `ft-wide512-qk-enc-h` (code copy `encrate`) |

## Costs and open points

- **QK norm costs formula top-1** at either width: about −.02 in the screens (256: `encoder-screen-pre-256-qk-cool`
  −.018 ± .007). It pays only where it buys stability (512); at 256 it is not adopted.
- **The decoder at token width 512** learns the same as at 256 in pretraining (5M losses equal), so the stage-3 gain
  is the encoder's.
- **Not yet tried:** QK norm on the mixing layer and detector (`qkmix`), stop-gradient from the decoder into the
  spectrum tokens (`sgdec`, built, unrun). The full-cache decoder at token width 512 is built
  (`pretrain-full-t512-cool`, [full-cache pretraining](../../validation/runs/full-cache-pretraining.md#pretrain-full-t512-and-cooldown-token-width-512))
  and is the 512 line's decoder.
- **Stop rule** for a 512 fine-tune: [width-512 night](../../validation/runs/width-512-night.md#stop-rule-for-a-512-fine-tune).
- **Prediction:** `predict.py` runs fp16; an unnormalised 512 encoder (logits in the millions) would overflow there,
  the QK-norm one does not ([night artifacts](../review/2026-11-11-night-artifacts.md)).
