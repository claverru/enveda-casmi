# Post-Phase-3 48-hour queue (2026-11-28 to 2026-11-30)

Run logs of the queue that followed the clean fold-0 plan's Phases 1-3, superseded on 2026-11-29 by the
[fold-0 upstream rebuild](../../../ongoing/upstream-rebuild.md). Times are CET on 2026-11-28 unless a later date is
stated in the entry.

| Read when | Document |
|---|---|
| Asking why `glacier-roles` lost on Stage B, why the e2e decoder cache failed, what the s65-s73 factorial showed, why reverting to `glacier-v14` was rejected, what broke `glacier-roles` (wrong decider, batch jump), and the 12:15 direction change | [Diagnosis and factorial](diagnosis-and-factorial.md) |
| Reading ranker arms R1-R5 (`--mask-seen-forward`, `--drop-seen-w0`, `--mask-seen-share`, derivative decoys), the W0 guardrail table, the D1-1 board read (sub 70) and what it says about the Stage A and B gates, subs 75-77 gate misses | [Ranker arms and gates](ranker-arms-and-gates.md) |
| Reading the GLACIER fold-0 clean fine-tune (OOD decider weights, 2.5b, fragment arms 2.5b' and 2.5b'', stationary cooldowns), the 2.5c store, list reads and rankers, the D1-2 submissions (subs 75, 76) and the GLACIER arm of the 2x2 | [GLACIER fold-0 clean](glacier-fold0-clean.md) |
| Reading the clean joint (Platt blend choice, `joint-clean-fold0`, `joint-clean-fold0-e2e` epochs and cooldown reads), the `w24` pack chain, the RAM crashes and their rules, the novo draw profile, Triton fusion rejection and the 14:05-14:15 joint recipe decisions | [Clean joint and packs](clean-joint-and-packs.md) |
