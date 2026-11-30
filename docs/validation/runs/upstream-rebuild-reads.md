# Fold-0 upstream rebuild: reads and board results (2026-11-29 to 30)

Results of the [upstream rebuild](../../ongoing/upstream-rebuild.md) (plan, current state and open decisions live there).
GLACIER's arms, winner and reference reads are in the [GLACIER fine-tune log](glacier-finetune.md#fold-0-rebuild-recipe-and-reads-2026-11-29);
the lessons for planning slots are in [iteration lessons](../iteration-lessons.md#from-the-upstream-rebuild-2026-11-29-to-30).

## Why the rebuild

**The clean upstream line lost on most board swaps.** Sub 69 (.455: `joint-novo-roles`, leaky `glacier-v14`, ranker s53) is
still the best submission.

| Swap | Board change |
|---|---|
| clean retrieval joint (matched R1 ranker) | +.003 (70 vs 71); the −.012 of 70 vs 69 is R1 + glacier-roles against s53 + glacier-v14 |
| glacier-roles under the unretrained s53 ranker | −.041 (72 vs 69) |
| e2e joint + bank | −.037 (77 vs 70, matched rankers) |
| `glacier-fold0-clean-fragsched` | −.009 (75 vs 77), confounded: 4-epoch against 3-epoch rankers |

**Data filters.** Every filter we added (clean hold-outs, bench exclusions, dropped rows) has lost on the board. The rebuild
keeps only the role table's fold-0 hold-out, which 5-fold compatibility requires.

**Bugs found in the e2e joint:**
- its decoder trained on the raw 0.5/0.5 bit blend but was served a Platt-calibrated .55 blend, and the encoder and MIST
  weights were shaped for the raw one;
- its annotation cache joined multiplex-v1 MIST annotations to multiplex-v2 rows by row number (152 of 167,974 shared ids
  match): 5,572 Multiplex side rows of 1,510,146 (0.37%) got another molecule's truth tokens, no labelled row was affected,
  so it is a minor contributor.

The 45-item code audit was merged at 13:05; batch 1 of the second audit (MIST annotation and joint) was merged without MIST
BCE and encoder augmentation ([records](../../research/review/2026-11-29-code-audit/INDEX.md)).

**Local gates.** Only list recall (reframe Hit@100) tracked the board. The GLACIER score, decoder p̂ and ranker 3P_ME / 4P_ME
did not, so each rebuilt model is decided by a one-change board slot.

## Step reads

| Step | Recipe and changes | Result |
|---|---|---|
| Encoder | `clean-encoder-fold0-v2`: the `clean-encoder-fold0-base` recipe on the merged tree (dimer mass fix, OOD mask by canonical key), picked on `ood/score` over the two best epochs and their 0.5-epoch cooldowns; reference: `clean-encoder-fold0-base` epoch 6 + cooldown re-read on the fixed mask (`logs/clean-encoder-v2.sh`) | **Pick epoch 5 + cooldown** (E = 5): score .730, formula top-1 .854, bits .606, rare .399, W0× .969, W1 Hit@100 .537; reference .737 / .866 / .607 / .399 / .965 / .526 |
| MIST annotations | `build_mist_annotations.py` on roles-v2 + multiplex-v2 with the completed water-loss rule (rule version 2) | `mist/annotations-64-roles-v2`, 1,571,736 rows, 225,997 structures |
| MIST | `finetune_mist.py`, 12 passes + 0.1-pass cooldown, test adducts and isomer-free Multiplex; the checkpoint records the annotation rule version | done 19:53 (`mist/finetune-merged-64-roles-v2/cooldown`): isomer RR .669, [M+H]+ .696 (v1 .672 / .699) |
| Joint annotations | `build_joint_annotations.py` from the encoder and MIST (version-guarded, row join on the same Multiplex version) | done 19:59 (`modular-pipeline/joint-annotations-64-v2`); 300-step smoke passed 20:28 (1.19 s/step, v1 1.33) |
| Joint e2e (definitive) | `train_joint_pipeline.py` on the `joint-novo-roles` recipe with only the bugs fixed ([recipe](#definitive-joint-recipe)) | done 22:57 (`joint-definitive-fold0/cooldown-epoch/step-7812`). Epoch reads at 16 samples, p̂ .032 / .038 / .040 / .045. Cooldown read, 64 samples, 587 OOD molecules: p̂ .0468, found .177, MRR@25 .117 (`joint-novo-roles` .0472 / .169 / .117); MultiMS2 p̂ .072 (.099), reframe .053 (.046), MassBank NP .005 (.002); encoder side formula top-1 .864, bits .587, rare .365, W0 .996, W1 Hit@100 .480 (encoder v2 alone .854 / .606 / .399 / .996 / .537) |

## Definitive joint recipe

The joint is trained once, as the definitive joint: `joint-novo-roles`' recipe on today's fixed code, with no new
experiments (user, 2026-11-29: the time to iterate on joints ends here).

- **Kept from `joint-novo-roles`:**
  - lr 1e-4, 16 spectra per molecule, co-trained MIST with its own loss (cosine + soft Tanimoto + 0.4 × iterative, at
    0.1), the encoder's bit BCE at 0.1;
  - the plain 0.5/0.5 blend, identical in decoder training, de novo and retrieval;
  - a fixed schedule: epoch 4 + a one-epoch linear cooldown, with no re-picking of an earlier epoch on OOD reads.
- **Bugs fixed against it:**
  - the 2026-11-24 sampler bug (every epoch redrew the same sample) and the teacher-fade restart in cooldowns;
  - the water-loss MIST annotations (rule 2, with guards refusing rule-1 caches and checkpoints);
  - the Multiplex row join (multiplex-v2 on both sides, joined by row key);
  - the 2026-11-29 audit fixes (eval-mode memory refresh, dimer neutral mass and the rest).
- **Considered and left out:** MIST BCE inside the joint and encoder input augmentation. Both were built and then reverted
  before training; they are untested on the board and the definitive joint carries no untested change.
- **No Platt:** no `blend.json` calibration and no blend loss. The winner's raw blend was already identical in training and
  serving; only the e2e line's post-hoc Platt fit broke that.

## Breakage gate (2026-11-29 night)

Exports done 22:59. Gate **passed** 23:30 on MultiMS2 against the `roles` pack: class-3 Hit@64 .064 (.070), class-1 truth
spectral score .894 (.867), class-2 truth-vs-best Bernoulli median −31.4 nats (−23.9), MIST isomer RR .665 (.669), encoder
reads as in the step table. Two false failures on the way: a RAM watchdog (`one-model-ranker/logs/ram-watchdog.sh`, kills
bench `candidates` under 4 GB free) killed MultiMS2 candidates at 4 workers (now 1 worker, 2 min, 15.6 GB), and a draw-row
check compared with the old 741-molecule draw (draws skip MassSpecGym-train molecules: 358). Review fixes: bench polarity
coding in the new MultiMS2 and EAD roots (class 1 had lost 110 and 21 molecules), crash vs gate-fail split, GLACIER-in-69
waits for the gate and releases `definitive-pack.hold`.

What the gate compares, against the encoder v2, the rebuilt MIST and `joint-novo-roles` (breakage only: pass goes on to the
pack and the board slot, fail stops the chain for debugging with no rerun of a joint variant): encoder bit and rare recall,
`ood/bit_bce` and the truth-vs-all Bernoulli margin, reframe Hit@100 and W0, class-1 `spectral_score` (these caught sub 77's
encoder erosion: margin −6.4 to −10.3 nats, spectral score .6945 → .6859), MIST isomer RR, and novel MultiMS2 class-3 Hit@64
(`joint-novo-roles` 7.0%). The `joint-novo-roles` baseline comes from its saved packs and logs: the merged tree's
annotation-rule guard refuses to run it.

## GLACIER-in-69 and the definitive kernel (2026-11-30)

- **Store and ranker:** store on the hold-out done 01:48 (9,514,797 pairs, 0 non-physical peaks). Memorization read:
  MassSpecGym leads by +.012 (coconut +.057, other −.033), so both rankers were trained on the s53 recipe (4,119 steps):
  board-like MRR@25 unmasked .6064, mask-seen .6069. Pick: unmasked (GLACIER-only swap against sub 69). Parity checks passed;
  datasets `casmi-glacier-fold0-all`, `casmi-ranker-s69-glacier-all(-maskseen)` live; commit run pushed 02:31. Commit run v1
  02:51: 400 rows, visible .847 (69: .825), rank 1 changed on 73 of 400 against 69, RAM 17.09 GiB.
- **Sub 79 public .425, −.030 against 69 (.455).** Confounded: GLACIER, store and a ranker retrained on the Nov 27 roles
  pack changed together. The definitive kernel kept `glacier-fold0-all`, so definitive vs 79 isolates the joint (and set
  fixes).
- **Sub 80 public .409** (the mask-seen twin, `outputs/kaggle/ranker-roles/notebook-s69-glacier-all-maskseen`, the sub 79
  single-variable split): −.016 against 79 and −.046 against 69 (visible .838, 46 rank-1 changes against 79). Mask-seen does
  not rescue `glacier-fold0-all`; the −.030 of 79 sits on that GLACIER and its ranker. The intensity-only GLACIER follow-up
  was not run.
- **Sub 81 (definitive kernel) public .412:** −.013 against sub 79 (.425, same GLACIER `glacier-fold0-all`, sub 69's joint,
  bank and code) and −.043 against sub 69. The rebuilt upstream (definitive joint with encoder v2 and MIST v2, its bank, the
  rebuilt sets, the frozen live code, the matched s53-recipe ranker) loses to `joint-novo-roles`' line despite local
  board-like MRR@25 .648 (79's ranker: .606). The breakage gate's MultiMS2 reads pointed the same way (p̂ .072 vs .099,
  class-3 Hit@64 .064 vs .070, class-2 margin −31.4 vs −23.9 nats) but were below its breakage bar.
