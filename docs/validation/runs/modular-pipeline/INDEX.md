# Modular joint pipeline

The joint formula → MIST → decoder fine-tune (encoder formula head, MIST, structure-only pretrained decoder trained end to end), started 2026-11-14. The role-table joint runs are in [role-table length runs](../role-table-length-runs.md).

| Read when | Document |
|---|---|
| Reading how the joint pipeline is built: design (decoder conditioning, hard selections, loss, data), steps and variants, per-epoch validation, the 2026-11-14 profile and speed-up, results summary, commands and code | [Design, profile and commands](design.md) |
| Reading the first full joint fine-tune, how the joint de novo list enters the submission (leakage, CPU pipeline, commands, results), variant A (fragment cap 3), variant B (prior only), teacher fade, the no-MIST control and MIST on all spectra | [First runs and variants](first-runs.md) |
| Reading the 2026-11-14/15 overnight queue's setup and first runs: the 2,016 × 16 baseline, the oracle ladder and sample curve, the radius-split oracle (radius 0-1 carries the gap), the frozen encoder (new base), inference-time scaling and the 256-sample refit lists | [Overnight queue: oracles, frozen encoder, inference scaling](overnight-frozen-encoder.md) |
| Reading the overnight MIST arms on the frozen encoder: decoder loss stopped before MIST, fragment tokens for the decoder, the frozen encoder and MIST control, MIST on all spectra, the MIST-only fingerprint and MIST with a bit-ranking loss | [Overnight queue: MIST arms](overnight-mist-arms.md) |
