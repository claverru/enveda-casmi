# One-model ranker follow-ups (drafted 2026-11-18)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](../../../data/data-splits.md); the runs here used the old sets.

Unified list from the [data review](../../../research/review/2026-11-18-ranker-data.md) and the
[ranking literature review](../../../research/review/2026-11-18-ranking-literature.md). Every arm is one change against
the design's `full` run on the same caches, which runs first; no one-model run exists yet. Sizes are not measured.
Reads: held-out novel class-2 MRR@25 and own minus rolled against `full`; class 1 and 3 as breakage checks; the board
decides.

First, `full` at three training lengths (user's request, 2026-11-18): 4, 8 and 12 epochs, same caches and settings.
The arms below run against the best of them.

**Epoch sweep result (2026-11-18, tier A v4 pack, compiled, seed 20261116).** Validation decision read on 1,620 rows (sub 21 .420):

| Epochs | Board-like | Class 1 (24 rows) | Class 2 (206) | Class 3 (349) | Train time |
|---|---|---|---|---|---|
| 4 | **.449** | **.798** | .565 | .197 | 376 s |
| 8 | .446 | .756 | **.588** | .195 | 649 s |
| 12 | .439 | .725 | .578 | **.202** | 909 s |
| 16 | .436 | .714 | .581 | .199 | 1,034 s |

Board-like falls with length, driven by class 1 (24 rows); class 2 peaks at 8. The arms run at 4 epochs (highest board-like). Runs: `outputs/experiments/one-model-ranker/runs/full-e{4,8,12,16}`.

**Kaggle pseudo-hidden-400 check (2026-11-19, Submission; `full-e4` against the fast base on the same de novo lists).**

| Subset | Ranker | Fast base |
|---|---|---|
| All 400 | .429 | .462 |
| tims_ (158) | .840 | .956 |
| e180_ (242) | .161 | .139 |

- **Run cost:** `predict_ranker` took 854 s on visible-size input (GLACIER 475 s, pool 174 s, candidates 134 s); peak RAM 17.1 GiB. The run was clean on T4×2 with `--member-names`.
- **Reading:** the ranker gains on novel molecules and loses class-1 lookups. This matches the tier-A held-out class-1 top-1: .610 with an exact copy of the query in the bank, against .838 without one.
- **`class1-double-e4` on the same lists (2026-11-19 01:25, sweep kernel `claverru/casmi-ranker-sweep`):** all .434 against .429; tims_ .856 against .840 (np-examples .901, spike-ins with a timsTOF reference .770, without .848); e180_ .158 against .161. Predict 904 s. It replaces `full-e4` as the 06:30 hand-off default. It is still .028 below the fast base on all 400.
- **`class1-double-world-leader-e4` (sweep 2, fresh code snapshot, 02:40):** all .433 against class1-double's .4341, which the new snapshot reproduces exactly. tims_ .849 (np-examples .888, spike-ins with a timsTOF reference .768, without .844); e180_ .161. It does not replace `class1-double-e4`.

**Arm results (4 epochs, validation decision read; control `full-e4` .449)**

| Arm | Board-like | Class 1 | Class 2 | Class 3 | Verdict |
|---|---|---|---|---|---|
| 1 No Enamine truths (`no-enamine-e4`) | .407 | .611 (5 / 10 vs sub 21) | .543 | .212 | Worse: −4.2 points; class 2 −2.2, class 1 −18.7 on 24 rows, class 3 +1.5 |
| 2 Fingerprint-free stream B0 (`fingerprint-free-e4`, `--exclude flags,match`) | .423 | .748 | .527 | .191 | Worse: −2.6 points; class 2 −3.8, class 1 −5.0, class 3 −0.6; held-out class-2 novel .718 against .752 |
| 3 B0 plus reader loss B (`fingerprint-free-reader-loss-e4`) | .417 | .728 | .523 | .191 | Worse than B0 by 0.6 and than `full` by 3.2 points; the reader loss adds nothing |
| 4 Prior tower G (`prior-tower-e4`), scale 1 / .5 | .448 / .447 | .798 / .785 | .566 / .565 | .195 / .198 | Level with `full` at both scales (−0.1 and −0.3 points); closed, priors stay in the stream |
| 5 List frequency of predicted peaks E (`peak-frequency-e4`) | .444 | .772 | .569 | .197 | Below `full` by 0.5 points; class 2 +0.4, class 1 −2.6 on 24 rows, class 3 level. Profile 0.96x |
| R2-1 Spectral margin (`spectral-margin-e4`: exactness and the gap to the best other spectral candidate) | .434 | .744 | .557 | .196 | Worse by 1.5 points, and held-out class 1 unchanged (first .803 against .805, exact copy .625 against .610); the input is not the gap. Next: class-1 world share doubled (`class1-double-e4`) |
| R2 Encoder-free (`encoder-free-e4`, `--exclude encoder`) | .445 | .798 | .554 | .196 | Below `full` by 0.4 points (class 2 −1.1; held-out class-2 novel .742 against .752); the encoder tokens stay |
| R2 Class-1 share doubled (`class1-double-e4`, `--class-weights [.29, .385, .325]`) | .439 | .778 | .556 | .192 | Validation −1.0, but held-out class 1 first .827 against .805 (exact copy .706 against .610, no copy .848 against .838); class-2 novel .747 against .752, class 3 .387 against .395. Pseudo-hidden rerun requested |
| R2 Spectral margin on an additive path (`spectral-additive-e4`) | 0.432 | 0.747 | 0.549 | 0.197 | Held-out class 1 first .795 against .805 (exact copy .596); the learned margin scale stayed at .053 from .05, so the path did not take |
| R2 Discriminative bit tokens (`discriminative-bits-e4`) | .444 | .783 | .560 | .196 | Below `full` by 0.5 points on validation; held-out class-2 novel .758 against .752, class 3 level, class 1 first .797 against .805 |
| R2 World head (`world-head-e4`, `--world-head`, weight .1) | .437 | .750 | .557 | .200 | Held-out class 1 first .811 (exact copy .640). The head collapsed to never predicting class 1 (validation accuracy 0 on class 1, 1 on classes 2 and 3). On read 5's 122 lists the truth comes first in 8.2%, against 18.9% for `class1-double-e4` and 0 for `full-e4` (all 447 leader lists: .740, .758, .727) |
| R2 World head, balanced BCE (`world-head-balanced-e4`, pos weight 4.88) | .450 | .798 | .569 | .197 | +0.1 against `full`. The head is near chance: world accuracy .563 on class 1, .607 on classes 2 and 3. Held-out class 1 first .808 (exact copy .662). Next: the same with the leader score and gap as head inputs |
| R2 World head with leader inputs (`world-head-leader-e4`) | .452 | .803 | .570 | .198 | +0.3 against `full`, the best validation read. The head is still near chance (.639 on class 1, .558 on classes 2 and 3): the class-1 world has the truth leading in only 48% of lists, so the world is a weak target. Held-out class 1 first .805 (exact copy .669). Next: combined with `class1-double` |
| R2 Class-1 share doubled plus world head with leader inputs (`class1-double-world-leader-e4`, pos weight 2.45) | .453 | .839 | .560 | .190 | Best validation read so far (+0.4 against `full`). Held-out class 1 first .833 (exact copy .676), class-2 novel .755, class 3 .386. Pseudo-hidden sweep requested |
| R2 Leader head (`leader-head-e4`: the same head and inputs, target 'the top spectral candidate is the truth', pos weight 11.2) | .437 | .755 | .558 | .198 | Below `full` and `world-head-leader-e4` on validation. Held-out class 1 first .815 (exact copy .676), class-2 novel .751. Not sent to the sweep |

**Round 2 reads (2026-11-19)**

- **Read 1, tims_ by source** (Submission; ranker against the fast base): enveda-np-examples (59) .891 against 1.000; spike-ins with a timsTOF reference in train (23) .755 against .935; spike-ins with only other-instrument references (76) .826 against .929. The class-1 loss is general, not only exact copies.
- **Read 2, held-out class-1 lists:** exact-copy truths are the spectral leader in 136 of 136 (median score .979, 37.5% at ≥ .99); without a copy the truth leads in 39%, is listed in 65%, median .708 against .863 for the leader.
- **Read 3, `full-e4` with one family dropped at scoring** (board-like; class 1 / 2 / 3):
  - none: .449 (.798 / .565 / .197);
  - predicted: .390 (.698 / .479 / .178);
  - flags: .446 (.777 / .572 / .195);
  - encoder: .450 (.800 / .565 / .198);
  - priors: .421 (.679 / .552 / .204);
  - depth 100: .440 (.798 / .538 / .197).

  The GLACIER predicted peaks carry the win (−5.9 points without them), then the priors (−2.8), then depth beyond 100 (−0.9 through class 2). The encoder tokens add nothing (+0.1 without them) and the flags little (−0.4).
- **Read 4, spectral leaders on held-out tier A:**

  | Leader | n | Median score | Share ≥ .95 | Share ≥ .99 | Median gap to the second |
  |---|---|---|---|---|---|
  | Class-1 truth | 447 | .968 | .642 | .242 | .187 |
  | Class-1 decoy | 486 | .804 | .084 | .016 | .021 |
  | Class-2 decoy | 1,942 | .781 | .084 | .009 | .028 |

  They separate, so `spectral-margin-e4` (exactness plus the gap to the best other spectral candidate) replaces `spectral-exactness-e4`.
- **Read 5, what beats a leading class-1 truth (`full-e4`, held out):** 122 of the 447 lists whose truth leads the spectral list rank something else first (53 exact copies). The winners are same-formula isomers (98.4%) at a median Tanimoto of .689 to the truth (17% at ≥ .9). 76% are outside the spectral list and 25% are bank-labelled. Median Bernoulli rank is 2, and de novo found 58% of them. Their predicted-peak hit share is .523, against the truth's .531. The truth's median gap to the second spectral candidate is .077 in these lists, against .187 overall. So the loss is not label noise: fingerprint-close isomers that GLACIER cannot tell apart from the truth outvote a spectral leader with a narrow margin.
- **Depth read (`full-e4` scored on a validation pack rebuilt at depth 400, `v4-d400`):**
  - board-like by depth: 100 → .440, 250 (the trained depth) → .449, 400 → .451;
  - class 2 by depth: .538, .565, .571;
  - rows without a listed truth: 613, 584, 572.

  Depth 400 adds 48% GLACIER pairs (174,846 on 367,614), about 30 min on the hidden run, for 0.2 points; not used in the morning kernel.

| # | Arm | Change | Cost | Tonight | Source |
|---|---|---|---|---|---|
| 1 | No Enamine truths | Class-2 and class-3 worlds draw no Enamine truths (`training_plan`) | One training, no code | Train | [data 2](../../../research/review/2026-11-18-ranker-data.md#2-class-2-and-class-3-worlds-without-enamine-truths) |
| 2 | Fingerprint-free stream (B0) | Fingerprint only in the additive term: match features, centred score, `fingerprint_reciprocal` and flags out of the stream | About 1 h code, one training | Train | [literature B](../../../research/review/2026-11-18-ranking-literature.md#b-a-fingerprint-free-stream-with-its-own-loss) |
| 3 | Reader loss (B) | B0 plus a listwise loss on the reader logit alone | One training after B0 | Train | same |
| 4 | Priors on their own term (G) | Priors leave the stream for an additive head; scale set at scoring by two board slots. Departs from design §3 | About 1 h code, one training | Train | [literature G](../../../research/review/2026-11-18-ranking-literature.md#g-priors-on-an-additive-tower-scale-read-on-the-board) |
| 5 | List frequency of predicted peaks (E) | Each predicted peak gets the share of list candidates predicting it; each raw peak the share explaining it | Profile, then one training | Train if the profile is fast | [literature E](../../../research/review/2026-11-18-ranking-literature.md#e-list-frequency-of-predicted-peaks) |
| 6 | Analogue tokens with analogue hard decoys (D) | Query's 8 nearest library spectra as memory tokens keyed by Tanimoto; 8 of 31 hard slots go to wrong candidates with top `sim³ × Tanimoto` | Half a day code, about 1 h GPU search | Build | [literature D](../../../research/review/2026-11-18-ranking-literature.md#d-query-keyed-analogue-tokens-with-analogue-hard-decoys) |
| 7 | Library-wide masked lists before D | Up to 60,000 natural-product library lists with relatives masked, priors and `bank` off, as D's first stage | Half a day code after D and B0 | Build | [data 1](../../../research/review/2026-11-18-ranker-data.md#1-library-wide-relative-masked-lists-as-the-start-of-arm-d) |
| 8 | Multiplex truths | 8,122 pool-row structures (CC0) no upstream model saw, added as training truths | Half a day code, about 2 h GPU | Build | [data 3](../../../research/review/2026-11-18-ranker-data.md#3-multiplex-truths-that-no-upstream-model-saw) |

## After the queue: iteration loop (user's instructions, 2026-11-18)

1. **Ask early.** When the last two queued experiments are running, Main sends the Research session every result so
   far, so the next arms are ready before the GPU goes idle.
2. **Research sends a researcher at high effort** with those results; its goal is good follow-ups:
   - **Exploit** each successful arm with smart follow-ups.
   - **Explore** with ideas reasoned from the evidence gathered, not guesses.
   - **Combine** two successful arms that change completely different parts of the ranker.
   - **Merge** two similar successful arms into one idea that captures both in essence.
3. **Main queues the new arms** and the loop repeats. Keep experiments running until at least 10:00 CET.

## Morning submission (approved by the user, 2026-11-18)

- A submission must be fully scored on Kaggle by 09:00 CET on 2026-11-19. Hidden scoring took 89-116 min on the
  fast base, plus the commit run, so the hand-off is due by 05:00 CET at the latest.
- By then, Main picks the most promising arm so far and tells the Submission session to build the bundle and submit
  it. The approval covers this one submission.
- The loop above continues during and after the submission.

Rounds 2 and 3 are in [rounds 2 and 3](tier-a-rounds-2-3.md), round 4 in [round 4](tier-a-round-4.md).
