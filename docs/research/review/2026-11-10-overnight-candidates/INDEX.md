# Overnight candidates, 2026-11-10 (fine-tuning front)

Proposals for the fine-tuning queue after the 2026-11-10 gate re-validation (status 2026-11-09 23:40: nothing built or
launched), split from one document of 526 lines.

| Read when | Document |
|---|---|
| Wanting the short answer, the proposal list and the shared setup (queue timing, bars, controls) before any single candidate | [Overview](overview.md) |
| Reading the graph-conditioned token veto in every denoiser layer (`ft-veto-h`) or the neighbour provenance codes on bit tokens (`ft-prov-h`) | [Veto and provenance](veto-and-provenance.md) |
| Reading the decoder-reads-bit-tokens-only candidate (`ft-nopeak-h`) or the removal of the mean-token summary from the denoiser's globals (`ft-nosum-h`) | [Peak tokens and summary](peak-tokens-and-summary.md) |
| Reading the teacher candidate (`ft-teach-h`, gate wins only) or the gate-level-only candidate (`ft-nogate-h`) | [Teacher and gate](teacher-and-gate.md) |
| Choosing run order by gate outcome, or reading round 2 on encoder bit quality | [Order and round 2](order-and-round-2.md) ([order](order-and-round-2.md#order), [round 2](order-and-round-2.md#round-2-encoder-bit-quality)) |
| Reading round 3 on the plateau | [Round 3: plateau](round-3-plateau.md) |
