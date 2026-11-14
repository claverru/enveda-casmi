# Forward-model bets (overnight 2026-11-13 → 14)

Started 2026-11-13 23:50, the user's overnight direction: big levers for the encoder and ranking from GLACIER, no
more data, epochs or small tuning. Plan and bars: [forward-model bets](../research/encoder/forward-model-bets.md).

| Bet | State |
|---|---|
| 1. Fine-tune GLACIER on our spectra (all test adducts, both polarities, timsTOF) | running since 00:38 Nov 14 (restarted after replacing the port's 100-step reachability loop with exact boolean matrix squaring; GPU use 60–80% → 76–94%): `scripts/adhoc/finetune_glacier.py` → `outputs/experiments/forward-models/glacier-finetune-all-adducts` (72,000 steps, batch 32, LR 1e-4 cosine, 21,377 held-out structures, 1.44M capped rows per pass; ~0.10 s/step, ~2 h); step-0 reads in `finetune-reads/step-0` ([M+H]+ outside MassSpecGym .643, novel .596 at 2 energies) |
| 2. Learned comparator in spectrum space | **closed, no go** (2026-11-14 07:40, fine-tuned GLACIER spectra). (a) validation-300 isomer RR: learned .623 against entropy .615 (+.008, bar +.03), linear .620, crossed .622; outside MassSpecGym training +.009 (novel outside, 77 molecules, +.035). (b) as the gated-scorer feature on validation-512-b3: board-like .377 against .376 with entropy and .377 with the linear five statistics (.342 without GLACIER); board class-2 paired +.005 [−.009, .019] over entropy, +.002 [−.012, .016] over linear. The five statistics in a linear fusion carry the signal; `comparator/scorer-finetuned`, `comparator/gate-finetuned-vs-*` |
| 3. GLACIER-simulated memory rows | **closed, no go** (2026-11-14 11:45). 416,232 COCONUT structures, 1.66M spectra (fine-tuned GLACIER, [M+H]+ and [M-H]-, 20/40 eV) added to the frozen `encoder-screen-512-gems-3p-simulated` memory at weight 1: bit recall novel .604 → .522, relative .822 → .762, all .717 → .647; fingerprint hit@10 novel .287 → .259 (median rank 155 → 318); rare recall novel .360 → .308; memory hit@1 −.003; formula top-1 .906 → .908. The simulated rows pull the prior towards wrong neighbours. True mass came out NaN with the extra rows and the weight-.25 variant crashed with a CUDA illegal memory access in the next validation (not rerun: at weight 1 the loss is 8 points, against a +1 point bar). `simulated-memory-screen/summary.json` |
| 1b. Isomer-contrastive GLACIER fine-tune (listwise over same-formula pool decoys, from the final weights) | **closed, no go** (2026-11-14 08:37; 12,000 steps × 16 spectra × 8 candidates, K 7, temperature .05, anchor 1, LR 5e-5, 70 min). Against the starting weights, outside MassSpecGym training: [M+H]+ isomer RR .710 against .713, novel .705 against .707; [M-H]- .470 against .572 (18 molecules); [M+Na]+ .525 against .455 (26 molecules, still below the fingerprint's .669); `enveda-180` truth entropy [M+H]+ .691 against .705, [M-H]- .495 against .530. Training put the truth on top of its 7 decoys for 81% of spectra by step 200 and 88% at the end: the pool decoys were easy from the start, and the ranking term traded realism for nothing on the readout's isomers. `glacier-finetune-isomer-contrast`, `finetune-reads/contrast-final` |
| 4. GLACIER on every same-formula pool candidate, fused with the shortlist | headroom: 80 truths (58 board, all class 2) share the v2 top-1's formula but sit outside the top 25; oracle board-like .388 → .463. `probe_formula_wide_rerank.py`, cap 2,000 members per formula (keeps 62% of those truths), started 08:37 at 102 pairs/s, stopped and restarted 10:05 on the optimized port (566 pairs/s, [speed](../research/encoder/forward-models.md#port-on-the-3090-2026-11-14); `queue-bet4-fast.sh`, about 40 min) → `formula-wide-512-b3/report-2000.json`; [design](../research/encoder/forward-models.md#same-formula-pool-candidates-2026-11-14) |
| GLACIER rerank in the submission | v1 public .323 (sub 8, −.006); v2 (fine-tuned, four adducts, validation .388) public **.364** (sub 9, +.035 over sub 7); v3 (library matches kept in scorer order, validation .380) public **.368** (sub 10, best); [GLACIER rerank](glacier-rerank.md) |

## Bet 1 readouts (`read_glacier_finetune.py`, energies 20/40, validation-300 molecules outside MassSpecGym training; timsTOF rows from the held-out structures)

| Read | Released | step 17,649 | step 36,080 | step 54,105 | final (72,000) |
|---|---|---|---|---|---|
| [M+H]+ isomer RR ↑ (fingerprint .588) | .643 | .683 | .703 | 0.710 | 0.713 |
| [M+H]+ isomer RR, novel ↑ (fingerprint .458) | .596 | .678 | .697 | 0.702 | 0.707 |
| [M-H]- isomer RR ↑, 18 molecules (fingerprint .376) | .423 | .468 | .515 | 0.491 | 0.572 |
| [M+Na]+ isomer RR ↑, 26 molecules (fingerprint .669) | .375 | .538 | .420 | 0.459 | 0.455 |
| `enveda-180` [M+H]+ truth entropy similarity ↑ | .544 | .678 | .696 | 0.702 | 0.705 |
| `enveda-180` [M-H]- truth entropy similarity ↑ | .194 | .488 | .515 | 0.528 | 0.530 |

Kill test passed at 30 minutes. Final: every go bar met except [M+Na]+ (.455 against the fingerprint's .669), so sodium stays off GLACIER.

The first run saved checkpoints on a 30-minute timer only, so its final weights (step 72,000) were lost and its
`last.ckpt` is step 54,105. `finetune_glacier.py` now saves `final.ckpt` at the end and takes `--initial` /
`--start-step`; the cosine tail (steps 54,105–72,000, same batch plan and schedule, fresh AdamW state) runs as
`glacier-finetune-all-adducts-tail`, and bets 3 and 2 read its `final.ckpt`.
