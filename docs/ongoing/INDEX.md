# Ongoing work

Work in progress only; finished plans move their findings to [validation](../validation/INDEX.md), [research](../research/INDEX.md),
[engineering](../engineering/INDEX.md) or [data](../data/INDEX.md) and are deleted.

| Read when | Document |
|---|---|
| Coordinating the 3-way team merge (`S98` + `CentralyDS` + `BarryZhou`): teammate audits, leak-free merge validation, and slot proposals | [Team merge](../merge/INDEX.md) |
| Deciding where the missing board score sits by class on natural-product molecules, how many class-3 truths the 1-step derivative channel can list (oracle ceiling, today's and wider C8 cuts, B7 parent sets, rows added) and the proposed derivative-rows-only board diagnostic | [Class-3 candidates](class3-candidates.md) ([funnel](class3-candidates.md#funnel-on-pack-0), [open question](class3-candidates.md#open-question-does-this-reach-exist-on-the-hidden-set)) |
| Launching or reading the self-supervised GraphEncoder pretraining (within-formula cleaved-subgraph isomer InfoNCE): split, cleavage view, batch layout, schedule, profile and launch command | [Graph encoder isomer pretraining](graph-isomer-pretraining.md) |
| Launching or reading the peak-indexed cleavage-grounded top-25 isomer ranker (CleavageRanker): cleavage engine, S98 out-of-fold rival lists (data-v4), v2 forward-fragment head and axial peak contrast, v1 and v2 results (fusion with S98, swapped/blind controls), evaluation suites, profile and launch command | [CleavageRanker](cleavage-ranker.md) |
| Launching or reading the FP-Max fold-0 pilot (fingerprint-only fine-tune of the encoder against frozen MIST through a frozen dual-space union + out-of-sample Stage B gate and bit refiner; v1 and v2 archive): design, strict bank world, Phase 0 baselines, decoder and CleavageRanker gate, profile and launch chain | [FP-Max](fp-max.md) |
| Reading the stock MS-GPT Phase 1 baseline on the 133 zero-leak NPs (oracle ceiling vs noisy-FP cliff, adapter reads, GraphDenoiser complementarity), smoke checks, and Stage 2B Vast.ai adaptation runbook (`E-289`) | [MS-GPT NP SAFE adaptation](msgpt-np.md) |
| Launching or reading the graph decoder's scaffold-inpainting pilot: the 133 zero-leak NP benchmark and its Phase 1 arms (five-unit mean fingerprint, retrieved-scaffold inpainting, the f0 leak), 128 condition bits, encoder-like bit noise, the NP cache, the out-of-fold cooldown, smoke test, launch and gate commands, the no-go gate result | [Decoder scaffold inpainting](decoder-inpaint.md) ([Phase 1](decoder-inpaint.md#phase-1-frozen-weights-top_bits-64-2026-12-09-commit-4f11e4d), [launch](decoder-inpaint.md#launch-and-gate), [gate result](decoder-inpaint.md#gate-result-2026-12-09)) |
