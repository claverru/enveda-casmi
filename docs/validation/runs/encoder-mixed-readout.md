# Encoder bits read from the mixed tokens (queued 2026-11-15)

Merged multi-spectrum input lifted MIST's isomer rank .705 → .740 ([MIST fine-tune](mist-finetune/simulated-and-merged.md#merged-multi-spectrum-input-queued-2026-11-15)).
Our encoder's bits come from the per-spectrum backbone tokens: each peak scores every bit, log-mean-exp within a
spectrum, mean across the molecule's spectra, plus the kNN prior. The cross-spectrum `mixing` layer feeds only the
decoder tokens and the bit detector. The 11-08 fusion screen that read bits across spectra lost bits through its
pooling (one log-mean-exp over all molecule tokens, a mixture), not through the mixing
([screen round 2](../../research/encoder/screen-round-2.md), [novel bit misses E2](../../research/encoder/novel-bit-misses.md)).
This screen keeps today's pooling and changes only the input of the per-peak logits.

## Design

- Config `model.bit_readout: separate | mixed`, default `separate` (today's behaviour; old checkpoints and configs load
  unchanged, no new weights). The losing option gets removed after the screen.
- `SpectrumEncoder.mixed_memory` returns the decoder's `SpectrumTokens` (unchanged) and the readout tokens: for
  `mixed`, the mixing layer's residual-stream output (before the encoder's final `norm`; the predictor applies its own)
  scattered back to each token's source spectrum and position. `assemble` now also returns each token's slot, so the
  mapping survives the `MAX_TOKENS = 128` cap.
- Tokens dropped by the cap keep their unmixed backbone token, so the pooled set of peaks is the same as today and only
  the kept tokens are mixed. No spectrum loses all its tokens in practice (below), so no spectrum-level fallback is
  needed.
- `BitPredictor.logits` (base pooling, the 256-candidate attention detector) and the peak-target `peak_logits` read the
  readout tokens; `JointModel.formula` in the joint pipeline does the same, so a `mixed` encoder fine-tunes as trained.

## Checks (CPU, 2026-11-15)

- Validation (2,048 requested, 2,016 molecules): 24.3 % of molecules exceed 128 tokens (47.7 % of multi-spectrum
  ones; median width 82, p90 230). Training draws: 53.4 %. In the capped validation molecules 0 of 2,038 spectra lose
  every token (each keeps at least one), and 49.6 % of tokens are mixed, the rest fall back.
- 12 multi-spectrum validation molecules (6 capped), GeMS-A encoder weights: readout equals a per-molecule reference
  (mixing over the molecule's top-128 tokens, scattered back) to 6e-7; with the mixing layer's output projections
  zeroed, `mixed` and `separate` logits match exactly; decoder memory identical between modes; backward reaches the
  mixing layer from the bit loss (gradient norm .19 vs 0 at initialisation in `separate`, where the zero-initialised
  detector residual blocks it).
- Step cost: CPU forward + backward of the bit path on 32 molecules 2.94 s vs 2.52 s; in the screen the formula and
  retrieval losses already backpropagate through the mixing layer, so the GPU step should change little.

## Queued job

`outputs/training/queue-overnight.d/93c4t-encoder-screen-mixed-readout.sh`, after `93c4s` on the overnight dispatcher:
`encoder-screen-gems.sh` (GeMS-A `pre-512-gems-3p-cool`, encoder-only, 4e-4, 2,048 validation, 5 epochs), run
`encoder-screen-512-gems-3p-mixed-readout`, `--model.bit-readout mixed`, about 33 min. It appends `compare_screens.py`
at epochs 3 and 4 against `encoder-screen-512-gems-3p` and `encoder-screen-512-gems-3p-attention-head` (same code
without the change) to `outputs/training/queue-overnight-joint.log`.

Bars ([protocol §3](../../research/encoder/experiment-protocol.md#3-protocol)) against the attention-head run: stop at
epoch 3 on bit recall ≤ −.002 all and novel; go at epoch 4 on bit recall ≥ +.004 all and ≥ +.005 novel, with the
final-epoch guards; anything else is a tie and `mixed` is removed.

## Result (2026-11-15 23:34): no go

Epoch 4, 2,016 molecules paired against `encoder-screen-512-gems-3p-attention-head` (same code, separate readout):
bit recall −.006 ± .001, novel −.009 ± .002, novel precision −.006 ± .002, true mass −.007, formula top-1 −.009.
Reading the bits from the mixed tokens, with the per-spectrum pooling kept, loses bits like the 11-08 fusion run
did; the cross-spectrum gain that merged input gave MIST does not carry to the encoder's prior-dominated readout.
`model.bit_readout: mixed` is to be removed (left in place overnight because running jobs import this code).
