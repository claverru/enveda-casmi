# Code audits, 2026-11-29

Working records of the three audit fix loops, moved here from the deleted `enveda-CASMI-fixes{,2,3}` clones (2026-11-30). The commits that held each fix live only in those clones; the merged code is in the live tree.

| Read when | Document |
|---|---|
| Checking what the first 45-item audit found (P0 to P3, merged into the live tree 2026-11-29 13:05) | [Audit 1 findings](audit1-findings.md) |
| Tracing how an audit-1 item was fixed: passes 1–4 (findings 1–15, 16–45, then review defects) | [Pass 1](audit1-fix-pass-1.md), [pass 2](audit1-fix-pass-2.md), [pass 3](audit1-fix-pass-3.md), [pass 4](audit1-fix-pass-4.md) |
| Checking the code reviews of audit 1 and the merge verdict | [Review 1](audit1-review-1.md), [review 2](audit1-review-2.md), [review 3](audit1-review-3.md), [review 4 and merge verdict](audit1-review-4.md) |
| Checking audit 2 batch 1 (MIST water-loss annotation, joint training): findings, fixes, reviews; MIST BCE and encoder augmentation in the joint were built here and left out of the definitive joint | [Findings](audit2-batch1-findings.md), [fix](audit2-batch1-fix.md), [fix pass 2](audit2-batch1-fix2.md), [review](audit2-batch1-review.md), [review 2](audit2-batch1-review2.md) |
| Deciding when to apply the deferred diffusion zero-marginal hydrogen fix (changes de novo draws) and the derivatives spawn pool; patches in `outputs/training/logs/deferred-fixes/` | [Fix review 3](audit3-review.md) |
| Checking the 2026-11-30 bug list (GLACIER null-energy fragment loss, electron-mass targets, MIST subformula RAM caps, non-finite inputs, GLACIER degree clamp, Multiplex instrument and the P2/P3 items): the list, the fix pass with measurements and output classes, the code review; #9 fp16 on T4 and #15 peak merging held | [Bug list](audit4-bugs.md), [fix pass](audit4-fix-pass-1.md), [review](audit4-review-1.md) |
| Checking which audit fixes are applied, deferred or held as patches (2026-11-30): the 00:30 batch, the pack out-of-memory spawn-pool revert, the 15-fix batch's effect on GLACIER training and reads, MIST subformula caps, electron-mass table, `RULE_VERSIONS` decision | [Fix status](fix-status-2026-11-30.md) |
| Checking the second 2026-11-30 bug list (class-1 read inflation, zero-shot derivatives, adduct prior, pool priors for derivative candidates, reference polarity, analogue guards and the rest): the list, the fix pass with timing classes, the code review | [Bug list](audit5-bugs.md), [fix pass](audit5-fix-pass-1.md), [review](audit5-review-1.md) |
| Checking the fold-aware role tables for folds 1–4 (`scripts/tools/build_fold_roles.py`, `build_crossencoder_lists.py --fold`, float16 similarity): the code review, expected counts and the GPU gate it asked for | [Fold roles review](fold-roles-review.md) |
