# Ongoing work

Work in progress only; finished plans move their findings to [validation](../validation/INDEX.md), [research](../research/INDEX.md),
[engineering](../engineering/INDEX.md) or [data](../data/INDEX.md) and are deleted.

| Read when | Document |
|---|---|
| Coordinating the 3-way team merge (`S98` + `CentralyDS` + `BarryZhou`): teammate audits, leak-free merge validation, and slot proposals | [Team merge](../merge/INDEX.md) |
| Checking tonight's ranker work (2026-12-03/04): the running derivative-channel ranker `wt-deriv-full-blind` (B1) with its systemd units, worktree, timeline and approved submission, and the overnight single-change queue against S94 (systemd unit `overnight-queue`, worktrees and runs for merged tokens, band match, `npx_v2` prior, LambdaRank loss) | [Ranker queue](ranker-queue.md) ([derivative ranker](ranker-queue.md#running-derivative-channel-ranker-wt-deriv-full-blind-b1), [overnight queue](ranker-queue.md#overnight-queue)) |
| Building or reviewing the deep-learning-native ranker (2D evoformer: energy-stratified query peaks, bidirectional peak-fragment kernel, fingerprint interaction, late prior reader, `L_peak`, EMA): worktree, code map, caches, profiling and next steps | [Native ranker](native-ranker.md) |
| Deciding where the missing board score sits by class on natural-product molecules, how many class-3 truths the 1-step derivative channel can list (oracle ceiling, today's and wider C8 cuts, B7 parent sets, rows added) and the proposed derivative-rows-only board diagnostic | [Class-3 candidates](class3-candidates.md) ([funnel](class3-candidates.md#funnel-on-pack-0), [open question](class3-candidates.md#open-question-does-this-reach-exist-on-the-hidden-set)) |
| Looking up the native ranker's agreed design: inputs kept, re-represented or dropped, tensor contract, kernel physics, losses, batching, parameter tally | [Native ranker design](native-ranker-design.md) |
