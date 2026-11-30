> Part of [Overnight candidates, 2026-11-10](INDEX.md).

## Round 3: plateau

**Status, 2026-11-10 05:30.** Two variants built on the `fixed` base and CPU-checked; nothing queued or launched. CPU
work ran at nice 19 on 4 threads with no GPU. Scripts are in the session scratchpad `variants3/`: `apply_declr.py`,
`apply_replay.py`, `build.py`, `check2.py`, `check3.py`, `timing3.py`, `compare.py`, logs `log-*.txt`. The curve
readers are `r3_curves.py`, `r3_rows.py`, `r3_paired.py` and `r3_norms.py` in the scratchpad.

### Why every fine-tune ends at the same level

The bits are set by the warm start, the decoder side has nothing left to read, and the shared schedule removes any
early lead. The 503 read is not hiding a large effect. With pool retrieval left to the user, the remaining lever is
what the decoder learns during the fine-tune. Every run re-heats it on 268k structures above its pretraining rate.

| Candidate | Verdict | Evidence (final epoch unless stated; 503 molecules paired against `ft-fixed-h`) |
|---|---|---|
| Warm start dominates the bits | **Yes** | Final true mass .5116-.5141 in all 7 unfrozen runs (fixed .5126); Δ true mass −.0010 to +.0015. The fine-tune's own bit gain comes at epochs 0-1 (+.010 of +.015) and is the same in every run. Encoder-side additions led and were absorbed: `xscore` +.0080 at epoch 1, +.0013 at the end (p̂ −.0060 ± .0033); `live` +.0040 at epoch 2, +.0015 at the end. Only `frozen` moved the bits (−.019), and p̂ followed the transfer slope. The graph loss does not reach the bits (tokens use detached scores), so the BCE optimum from this warm start fixes them |
| Decoder is the bottleneck | **As a reader of tokens, no** | Zero-initialised decoder-side additions barely moved: veto head weight norms .09-.16 per layer, biases ≤ .03; the free detector's weight norm .07. The fixed gate's centre fell from .30 to .08, which opens it. The graph loss gives these paths no consistent gradient, so the decoder already uses what the tokens carry |
| 503 read too coarse | **No** | Final p̂ ranges .0620-.0667 across the 6 unfrozen variants, inside one paired SE (.003). Per-molecule truth-rate correlation with `ft-fixed-h` is .89 at epoch 0 and .92 at epoch 4: the runs converge on the same molecules. The gate's 2,008-molecule re-validation confirmed level (+.0004 ± .0013) |
| Schedule pins the outcome | **Yes, for the decoder** | Warmup .2 is exactly epoch 0 (2,276 of 11,380 steps), so the rate peaks at 4e-4 as the teacher reaches 0. p̂ falls from epoch 0 to 1 in 8 of 8 runs (−.002 to −.012) while found rises. Validation graph loss bottoms at epoch 1 (.116) and climbs to .131-.133 by epoch 4 in `fixed`, `free`, `gate` and `frozen`, while training graph loss stays at .110-.112: the gap grows from .004 to .021, with the encoder frozen too. Decoder pretraining ended at 2e-4 (`pretrain-full-d512` pass 1), and each fine-tune shows 268k structures about 5 times at up to 1.8× that rate. Early p̂ leads (veto +.011 and gate +.0075 at epoch 0) shrink to ≤ ±.003 as the cosine reaches 0 |

Closed by the same data:
- **Train-validation token mismatch.** Training BCE falls from .0227 to .0209 while validation stays at .0234-.0229,
  so later decoder batches see slightly cleaner tokens. But `frozen`, whose tokens do not drift, lost exactly what its
  bits predict (−.006). The mismatch costs nothing measurable.
- **Within-run gains on relatives only.** Across runs, the epoch 0 → 4 gain is +25% on novel and +22% on relatives.
  Both slices rise together.

### Variants

Both are fresh 5-epoch fine-tunes from `clean-warm-start.pt` with `--trainer.detection-weight 0`, read against
`ft-fixed-h`. Neither changes the model, so the warm start loads with the same missing keys as `fixed` (the unused
detector) and no unexpected ones. No new warm start is needed.

| Run | Change | Mechanism tested |
|---|---|---|
| `ft-declr-h` | `configure_optimizers` puts the decoder (`DECODER_PREFIXES`: `denoiser.*`, `encoder.predictor.embedding`, `encoder.predictor.strength`; 44.8M parameters) in a second AdamW group at 0.25× the rate. The decoder peaks at 1e-4, where a second pretraining pass would have ended; the encoder, formula head and rest keep 4e-4 | The re-heat: is the epoch-1 dip and the growing generalisation gap costing p̂? |
| `ft-replay-h` | Each training step adds a decoder-pretraining batch from the 85.8M-structure cache (`config.pretraining_dir`, the data `decoder-pass-1.pt` was trained on), with the pretraining tokens (`bit_tokens`: true top 64, strength 1). The batch holds a quarter of the fine-tune's molecules: up to 32, and a quarter of `MAX_BATCH_PAIRS`. Its graph losses are weighted ¼, so each replay molecule counts like a fine-tune molecule. `ReplayBatches` (an infinite `IterableDataset` in `data/dataset.py`) draws 1,024 random structures, drops one-atom molecules, and takes those no wider than the first. It runs in 2 persistent workers with pinned memory | Forgetting: does fine-tuning at full rate narrow the decoder's chemistry? 84% of novel validation molecules have a ≥ .7 neighbour in the pool the decoder was pretrained on. Replay keeps that prior while the full rate keeps the adaptation to predicted bits. It is not retrieval: replay structures are random and never conditioned on the query |

The two read together: `declr` changes the rate, `replay` the data. If `declr` loses and `replay` gains, the decoder
needs the rate but forgets chemistry. If both lose, the decoder's fine-tune adaptation is what is still short, and
the next step is the opposite direction.

### CPU checks

Baseline for equality: `variants2/out-base.pt` (the `fixed` code, same seed and batch).

| Check | `declr` | `replay` |
|---|---|---|
| Warm-start load (strict=False) | Unexpected none; missing only `encoder.predictor.detection` and `.detector`, as `fixed` | Same |
| Equal to `fixed` at init (eval) | Exactly equal: values, padding, spectrum tokens, bit logits, gate, chosen, formula, graph and hydrogen logits | Exactly equal (same list) |
| Variant mechanism | Two groups cover every parameter once (372 decoder tensors, 107 others); decoder-group names all match `DECODER_PREFIXES`. Over the full 11,380-step schedule, decoder/encoder rate ratio .2500 at steps 0, 1,138, 2,276 (peak 4e-4 / 1e-4), 5,690, 9,104 and 11,379 | `on_fit_start` (real warm start, structures, pool) takes 3-6 s, main RSS +2.2 GiB. Workers have 0.01 GiB private dirty memory each (the rest is shared copy-on-write). Over 300 batches: mean 29.3 molecules (2-32), width median 24 (7-72), ≤ 37,500 pairs. Mean molecules by width: 30.6 (≤ 20 atoms), 32.0 (20-30), 29.3 (30-40), 15.7 (40-60), 7.6 (60-80). `next()` takes 3.5 ms median and 11.5 ms max after warm-up |
| Gradients | bf16 train loss finite, all gradients finite (as `fixed`) | Same, plus: the replay loss (.0254 at init) is finite and its gradients reach only decoder parameters. A full `training_step` on a synthetic batch (pool graphs plus spectra) adds the replay term; total 1.15, all gradients finite |
| `torch.compile(dynamic=True)` | Encoder matches eager (3.8e-6, 2 batch sizes); backward finite | Encoder as for `declr`. Denoiser compiled across fine-tune tokens (192) and replay tokens (64, plain `SpectrumTokens`) and back: max difference from eager 1.1e-5 / 1.3e-5 / 1.1e-5; compiled replay backward finite |
| Cost | Unchanged: about 40 min, like `ft-fixed-h` | At width 30, an 8-molecule replay step takes .158 of a 32-molecule fine-tune decoder step (fp32 CPU, fwd+bwd). The decoder is about 80% of a step, so expect about +13%, roughly 45 min. GPU memory adds about 16% of decoder activations (peak was 7-8 GiB of 24) |

### Queue lines

```
ft-declr-h|outputs/experiments/encoder-screen/declr|--paths.decoder-weights outputs/experiments/encoder-screen/clean-warm-start.pt --trainer.detection-weight 0|
ft-replay-h|outputs/experiments/encoder-screen/replay|--paths.decoder-weights outputs/experiments/encoder-screen/clean-warm-start.pt --trainer.detection-weight 0|
```

Run `ft-replay-h` first if only one fits before 09:30: it targets novel molecules directly and keeps the decoder's
rate.

### Expected effect and read rule

Read at 503 molecules, paired against `ft-fixed-h`, final epoch. For both, the bits must stay level (true mass within
±.003), since neither touches the encoder's rate or loss. Accept at z ≥ 3 on p̂. Reject at z ≤ −2. Otherwise
re-validate at 2,008 × 32 against `rv-ft-fixed-h` when p̂ or novel p̂ is ≥ 0, and adopt at p̂ ≥ +2 SE with novel ≥ −1 SE.

- **`ft-declr-h`** [est.]: p̂ −.004 to +.006, novel p̂ more likely up than relatives.
  - Mechanism read: there should be no epoch-1 dip, and validation graph loss should stay near .12, not climb to .13.
  - If p̂ falls by ≥ 2 SE with the gap closed, the decoder's fine-tune adaptation is under-trained, not over-heated.
    The rate direction then reverses.
- **`ft-replay-h`** [est.]: p̂ level to +.005, with most of it on novel molecules.
  - Mechanism read: the validation graph-loss gap should be smaller than `ft-fixed-h`'s .021. `train/replay` should
    stay near its starting level (about .025 weighted).
  - Stop rule: stop if `train/graph` sits more than .005 above `ft-fixed-h` at matching steps for 500 steps after
    epoch 1. That would mean the replay is fighting the fine-tune.
  - If p̂ is level but novel p̂ is up ≥ 1 SE, re-validate. Novel p̂ at 503 is not readable on its own
    ([Metric transfer §6](../../evaluation/metric-transfer.md#6-when-the-503-molecule-read-is-enough)).
