> Part of [Overnight candidates, 2026-11-10](INDEX.md).

## 5. `ft-teach-h` (gate wins only)

This variant is already specified in [the review](../2026-11-09-code-and-direction.md#tonight-fine-tuning-front-the-bit-token-interface)
and deferred until the gate's direction is clear. If the gate is adopted, it is the natural replacement for the
strength teacher:
- the teacher's label leaks into the detector's input for 2 of 5 epochs (review finding 12);
- the dose response rewards exactly the regime it trains, with predicted tokens and false ones closed.

Read it by the addition rule against `ft-gate-h`.

```
ft-teach-h|E/teach|--paths.decoder-weights W|
```

## 6. `ft-nogate-h` (gate level only)

**Hypothesis.** If the learned gate is level with the fixed one, neither earns its place:
- the old gate's slope and centre open fully (false tokens at .90, true at .98);
- the detector adds no information beyond the strength.

Removing both leaves tokens = embedding + Linear(p), which is the strength-only path the decoder reads anyway.

**Code spec** (copy of `fixed`).
- `modeling/bits.py`: delete `gate_slope`, `gate_centre`, `detector` and `detection`. In `tokens`, drop the gating,
  and return `detection=None` with the values unscaled.
- `training/lightning.py`: delete the `detection` loss term and the gate rows (`gate_true`, `gate_false`, `gate_auc`,
  `false_closed`, `true_closed`) in `validation_step` and `on_validation_epoch_end`. `strength_auc` stays, reading
  `tokens.chosen`.
- Warm start: `nogate-warm-start.pt`, which is `W` without the `encoder.predictor.gate_*` keys (the detector keys are
  absent from `W`).

**Cost.** About 2.1M fewer parameters; slightly faster.

**Expected**: level.

**Read.** The removal rule against `ft-fixed-h`. If it is level, adopt the removal, since it also simplifies
`bias`-style follow-ups.

```
ft-nogate-h|E/nogate|--paths.decoder-weights outputs/experiments/encoder-screen/nogate-warm-start.pt|
```
