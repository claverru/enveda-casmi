# One-model ranker follow-ups (drafted 2026-11-18)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](data-splits.md); the runs here used the old sets.

Unified list from the [data review](../research/review/2026-11-18-ranker-data.md) and the
[ranking literature review](../research/review/2026-11-18-ranking-literature.md). Every arm is one change against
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
| 1 | No Enamine truths | Class-2 and class-3 worlds draw no Enamine truths (`training_plan`) | One training, no code | Train | [data 2](../research/review/2026-11-18-ranker-data.md#2-class-2-and-class-3-worlds-without-enamine-truths) |
| 2 | Fingerprint-free stream (B0) | Fingerprint only in the additive term: match features, centred score, `fingerprint_reciprocal` and flags out of the stream | About 1 h code, one training | Train | [literature B](../research/review/2026-11-18-ranking-literature.md#b-a-fingerprint-free-stream-with-its-own-loss) |
| 3 | Reader loss (B) | B0 plus a listwise loss on the reader logit alone | One training after B0 | Train | same |
| 4 | Priors on their own term (G) | Priors leave the stream for an additive head; scale set at scoring by two board slots. Departs from design §3 | About 1 h code, one training | Train | [literature G](../research/review/2026-11-18-ranking-literature.md#g-priors-on-an-additive-tower-scale-read-on-the-board) |
| 5 | List frequency of predicted peaks (E) | Each predicted peak gets the share of list candidates predicting it; each raw peak the share explaining it | Profile, then one training | Train if the profile is fast | [literature E](../research/review/2026-11-18-ranking-literature.md#e-list-frequency-of-predicted-peaks) |
| 6 | Analogue tokens with analogue hard decoys (D) | Query's 8 nearest library spectra as memory tokens keyed by Tanimoto; 8 of 31 hard slots go to wrong candidates with top `sim³ × Tanimoto` | Half a day code, about 1 h GPU search | Build | [literature D](../research/review/2026-11-18-ranking-literature.md#d-query-keyed-analogue-tokens-with-analogue-hard-decoys) |
| 7 | Library-wide masked lists before D | Up to 60,000 natural-product library lists with relatives masked, priors and `bank` off, as D's first stage | Half a day code after D and B0 | Build | [data 1](../research/review/2026-11-18-ranker-data.md#1-library-wide-relative-masked-lists-as-the-start-of-arm-d) |
| 8 | Multiplex truths | 8,122 pool-row structures (CC0) no upstream model saw, added as training truths | Half a day code, about 2 h GPU | Build | [data 3](../research/review/2026-11-18-ranker-data.md#3-multiplex-truths-that-no-upstream-model-saw) |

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

## Round 2 (2026-11-19)

Read-only round: code, docs, run logs and `metrics.csv`; nothing run, no parquet opened. Tags: **[code]**, **[local]**
(on disk or in our docs), **[reported]**, **[inference]**. Every arm is one change against `full-e4`, 4 epochs, same
caches and seed.

### Why an exact library copy does not come first

- **The ranker and the stack see the same number.** The stack's ≥ .90 is `spectral_top`, the best joint-encoder
  memory cosine (`inference/ranking.py:243`, `forward_rerank.py:447-450`). The ranker gets that cosine per candidate
  as `spectral_score`, with `in_spectral` and `spectral_reciprocal` (`store.SCALARS`). Neither side matches raw peaks
  against the candidate's own library spectrum: a labelled candidate's stream holds GLACIER's predicted peaks only
  (`model.readouts`) [code]. What the stack adds is a hard switch at .90 (the rerank and union run only below it) and
  the list forms `spectral_gap`, `leader_cosine`, `leader_margin` [code].
- **`bank` is not a match flag.** It means "labelled structure" and is forced off for the truth in the class-2 and
  class-3 worlds (`candidates.py:410`), where the truth is never in the spectral list either. So in 83% of training
  lists `bank` = 1 and `in_spectral` = 1 mark certain decoys [code]. Exact copies are 942 of 6,255 class-1 molecules
  (`logs/banned-tier-a.log`), about 2.6% of lists [local, inference].
- **The failure is trained in by Enamine class-2/3 lists.** `no-enamine-e4` changed no input and moved held-out truth
  first with an exact copy from .610 to .875 (without a copy .838 → .809) [local, `metrics.csv`]. Exact-copy molecules
  are by construction those with no other reference (`copyable`, `build_crossencoder_lists.py:165-166`), so mostly
  single-library `enveda-180` [code, inference]. The same molecules train in class 2/3 with a close relative leading
  the spectral list as a decoy; one raw cosine in a 15-input scalar token does not separate "own spectrum" from
  "relative at .9x" [inference]. Do not revive `no-enamine-e4`: its gain may be "timsTOF means class 1".
- **tims_ is mostly this.** It is 99 spike-ins (new spectra) and 59 `enveda-np-examples` [local, timsTOF set]. The fast
  base's .956 is impossible unless those 59 score about 1, so their own spectra are in the kernel bank: exact copies.
  59 × about .3 lost / 158 ≈ .11, the whole −11.6 points [inference]. Whether hidden class 1 holds
  copies is unknown: the spike-ins match their references at median cosine .966, not 1, and the visible test is all
  exact copies [local]. Without copies the board-relevant read is "without a copy" (.838 held-out; validation .798
  against sub 21's .684) and the defect costs nothing; with only copies it costs about .22 × .3 ≈ .06 [inference].
- **No kernel mismatch found [code].** `predict_ranker.py` scores every molecule from the class-2 files, built with
  nothing masked; `SpectralIndex.lists` and the training's `ExcludingSpectralIndex.excluding` compute the same score
  (best cosine over the query's spectra and the structure's bank rows, same mass window). So a kernel lookup has the
  class-1 world's inputs, and an own bank spectrum makes it the exact-copy case.
- **Open check.** Queries are embedded with the timsTOF input at 0 (`queries.encode_batch`) [code]; if bank rows keep
  their flag, a timsTOF copy scores below 1.

### Reads first (CPU or 30 s of GPU, no training)

1. tims_ by source for both sides of the pseudo-hidden run: 59 `enveda-np-examples` against 99 spike-ins. This says
   whether the loss is exact copies only.
2. Held-out class-1 exact-copy lists (136): the truth's `spectral_rank` and `spectral_score`, the leader's score and
   which candidate `full-e4` puts first (`candidates-class1.parquet`, `score --split heldout`). If the truth is not
   the spectral leader, the encoder cannot see the copy and `spectral-exactness-e4` is void.
3. Attribution of the novel win on `full-e4`: `score --drop` for each of `predicted`, `flags`, `encoder`, `priors`,
   and `--depth 100`, each through `read_ranker_decision`. The family dropout was built for this (`novo` is not in
   it, so dropping it at scoring is out of distribution).

### Arms, ranked by expected board value

| # | Run | Side | Kind | Kernel-ready | Board value [inference] |
|---|---|---|---|---|---|
| 1 | `spectral-exactness-e4` | Class-1 lookups | Trainer only (`Lists.scalars`) | Yes | 0 to +.06, by the share of copies in hidden class 1; about +.11 on tims_ |
| 2 | `discriminative-bits-e4` | Novel | Model only | Yes | −.005 to +.015 (classes 2 and 3 are 78% of the weight) |
| 3 | `own-reference-token-e4` | Class-1 lookups | Model, on arm D's caches | No: `predict_ranker.py` has no analogue stage | As 1, and it also works where the encoder cosine cannot |
| 4 | `bit-noise-calibrated-e4` | Novel | Flag only | Yes | 0 to +.01 |

**1. Spectral score at identity resolution (`spectral-exactness-e4`).**
- **Change.** `store.SCALARS` gains `spectral_exactness` = −log10(1 − min(score, 1) + .001) / 3 for spectral
  candidates (the clip matters: fp16 bank cosines can pass 1), 0 otherwise, computed in `store.Lists.__init__` from the cached `spectral_score`. Append it at the end
  so `NOVO_SCALARS` and `FINGERPRINT_RECIPROCAL` keep their places; `scalar_in` follows `len(SCALARS)`; the rolled
  pass already zeroes every scalar. No threshold, no cache change.
- **Cost.** About 10 lines; one training (about 376 s).
- **Read.** Held-out truth first with an exact copy ↑ (136) and without ↑ (797); tims_ by source ↑, e180_ not lower.
  Validation class 1 is 24 rows built with `--exact-share 0`: breakage only.
- **Risks.** Void if read 2 shows the copy below the leader. The list gap stays the reader's job; if exact copies stay
  below the no-copy level, go to `own-reference-token-e4`, not to a hand gap.
- **Follow-up only if it helps and leaves a gap (`copy-share-e4`).** `batches.epoch_draw` draws the 942 exact-copy
  molecules at .37 of class-1 lists (tims_'s mix) against .15; trainer only. A higher `EXACT_COPY_SHARE` instead
  would rebuild `banned.npz`, encode, the class-1 draw and candidates.

**2. Bit tokens on the bits that split the list (`discriminative-bits-e4`).**
- **Change.** `model.Ranker.readouts`: `probabilities.topk(TOP_BITS)` becomes the top 64 by
  `|logit p| × s × (1 − s)`, with `s` the share of listed candidates that have the bit (from `bits`, already
  unpacked there). `top.values` is then the selection score, so the strength term and the `pad` test must gather
  `probabilities` at the chosen ids; flags as now. It replaces the selection; nothing is added.
- **Why.** The stream's fingerprint view carries class 2: taking it out cost 3.8 points, and the reader loss did not
  recover it [local]. Today's 64 tokens are bits predicted present [code]; a list cut by the Bernoulli score shares
  most of them, and a bit predicted absent that a candidate has is never a token [inference].
- **Cost.** About 15 lines; one training.
- **Read.** Validation class 2 ↑ and class 3 ↑, board-like ↑; held-out class-2 novel own minus rolled; e180_ ↑.
- **Risks.** `s` is taken over 64 hard rows in training and whole lists at scoring (arm E's risk); low-probability
  strengths are new to `bit_in`.

**3. The candidate's own library spectrum by raw peaks (`own-reference-token-e4`).**
- **Change.** Arm D's analogue search is raw-peak and model-free, and in the class-1 world it holds the truth's own
  reference (similarity 1 for an exact copy), but `model.analogue_inputs` masks identity (`tanimoto < SAME`). This arm
  keeps only identity: one key variant, reached where Tanimoto ≥ .999; no analogue bands, and `batches.hard_rows`
  keeps `full-e4`'s hard lists. It is the data review's gap 4 (the stack's `library_shifted`, second input by gain).
- **Cost.** About 1 h of code after D's tier-A caches; one training. The kernel needs an analogue stage, as D does.
- **Read.** As 1; class 2 not lower (labelled decoys carry the token, the truth never does there).
- **Risks.** Only the query's 8 nearest library spectra have a token; Enamine isomers may be close in raw peaks too.
- **Merge.** If this and D both hold, D with a seventh identity band is one idea.

**4. Bit noise at the calibrated rate (`bit-noise-calibrated-e4`).**
- **Change.** `calibrate_crossencoder_bit_noise --pack v4` (CPU), then `fit --bit-noise <rate>`. No code.
- **Why.** Tier A is much easier than validation: class-2 novel truth listed .940 against .817, de novo found .502
  against .327 [local]. The design names calibrated noise as the first answer.
- **Read.** Validation class 2 ↑ and class 3 ↑, board-like ↑.
- **Risks.** A guessed .5 came out level on the first head [local, postmortem].

**Combinations.** Stream inputs (1, 2, 3, E, D), output terms (G) and training data (Multiplex, 4) are different
parts: combine winners across groups, not within. Class 3 is 45.5% of the board weight and sits 1.2 points below
sub 21 (27 better, 27 worse); no arm here targets it, and e180_ is Enamine, so read 3 comes before stacking on the
novel win.

### Morning pick (hand-off 06:30 CET)

Main's 06:30 hand-off supersedes the 05:00 of [Morning submission](#morning-submission-approved-by-the-user-2026-11-18).

**`full-e4`, unless `spectral-exactness-e4` is ready.** `full-e4` is the only run with a clean pseudo-hidden kernel
run (854 s, 17.1 GiB) and has the highest validation board-like of every finished run (.449 against .407, .423,
.417). The kernel must already build every input, so D and `own-reference-token-e4` cannot go. A kernel-ready arm
replaces `full-e4` only if its training and a clean pseudo-hidden rerun on the same de novo lists finish by 06:00
and All 400 reads above .429; `spectral-exactness-e4` is the one to try first, since it removes the known exact-copy

## Round 3 (2026-11-19)

Read-only round: code, docs, `metrics.csv`, `decision.json`, `stage0-lists.json`, queue scripts; nothing run, no
parquet opened. Tags as in Round 2, whose morning pick it supersedes. "Read 5" is Round 2's; this round's are R3-n.

### Base

**`class1-double-e4`, unless the 02:40 sweep puts `class1-double-world-leader-e4` above it on all 400 and on tims_.**
- It is the only run with a pseudo-hidden gain (all .434 against .429, tims_ .856 against .840), and it lifts held-out
  class 1 first .805 → .827 and exact copy .610 → .706 [local]. Flags: `--class-weights '[.29,.385,.325]'`.
- The head adds +1.4 on validation over it (.439 → .453), about 1.3 of that from class 1 on 24 rows (.778 → .839;
  class 2 .556 → .560, class 3 .192 → .190). Its accuracy is near chance (.58 / .60) and held-out exact copy falls
  .706 → .676 [local]. The sweep has to earn it; no arm below builds on the head. Its flags, only if picked:
  `--world-head --world-leader --world-pos-weight 2.45`.
- `full-multiplex-e4` and `analogues-e4` are queued with `full-e4`'s flags (`queue/40-multiplex.sh`, `45-arm-d.sh`)
  [code]: read them against `full-e4`, not against the base.

### Where the room is

| Class | Board weight | Validation MRR ↑ | Novel truth listed ↑ | Room: (listed − MRR) × weight |
|---|---|---|---|---|
| 1 | .22 | .798 (24 rows) | .996 (held-out) | about .02, from the 10-point tims_ gap to the fast base |
| 2 | .325 | .565 | .817 | .08 |
| 3 | .455 | .197 | .257 | .027 |

- **Class 3 has no ranker-side arm worth .02.** A found truth already ranks at .197 / .257 ≈ .77 on validation, as on
  held-out (.395 / .502 = .79) and near sub 21 (.209 / .257 ≈ .81) [local; inference: listed shares are by molecule,
  MRR by row]. The lever is de novo recall, the decoder's, outside this queue; R3-3 confirms or reopens it.
- **Natural products are the weak rows in every class** (held-out `coconut_mrr25` / `other_mrr25`, `full-e4`): class 1
  .767 / .898, class 2 .669 / .797, class 3 .083 / .458; `class1-double-e4` lowers class-2 COCONUT to .645 [local,
  `metrics.csv`; row counts not logged]. Every arm reports it per class. No arm reweights to them (a share sweep).
- **Novel class 2: no trainer-side follow-up on predicted peaks (−5.9 when dropped) tonight.** E was level, and read 5
  has GLACIER's hit share equal for truth and winner. The exploit on the queue is data: Multiplex truths are unseen
  pool rows, the e180_ kind. R3-4 says whether a comparing stage would have anything to compare.
- **Below the bar, not queued:** calibrated bit noise (Round 2's arm 4), 0 to +.01. The lists and de novo scalars
  would stay clean, so the estimate stands.

### Reads first (CPU, no training)

- **R3-1, tims_ loss anatomy** (Submission; the sweep kernel's lists that the ranker loses and the fast base wins,
  by source): is the truth the spectral leader, at what score and gap; the winner's label, formula, Bernoulli rank
  and de novo flag. Truth leads and loses: arm 1 applies. Truth does not lead: both sides read the same cosine
  (Round 2), so name the stack input that put the truth first; that input is the next arm.
- **R3-2, own-reference separation, the gate of arm 1** (`packs/v4a/analogue_numbers.npy`, `analogue_bits.npy`,
  registry fingerprints). Take the raw-peak similarity of each list's best identity entry (Tanimoto ≥ .999 to one of
  the 8 analogues; 0 if none): the truth's on the 447 held-out class-1 leader lists, the best decoy's on held-out
  class 2. Set the threshold that 8% of the class-2 decoys pass. Pass: more than 64% of the truths are above it
  (read 4's encoder cosine gives 64% at 8%); report read 5's 122 apart (`runs/read5-leader-lists.parquet`). Fail:
  arm 1 is void in both forms and class 1 has no input-side arm left.
- **R3-3, class 3 on the decision rows** (349): truth found, MRR given found, rank among de novo candidates only.
- **R3-4, do isomers' predictions differ?** (`predicted_mz.npy`; held-out class-2 lists lost to a same-formula
  candidate): overlap of the truth's and the winner's 16 strongest peaks, and whether the peaks only one of them
  has hit a measured peak. Mostly identical: GLACIER is the limit, not the ranker.
- **R3-5, Multiplex yield** (`candidates-class2.parquet` of its pack): truths listed, the arm's real training size.

### Round 3 arms, ranked by expected board value

| # | Run | Side | Kind | Kernel-ready | Board value [inference] |
|---|---|---|---|---|---|
| 1 | `own-reference-e4`, then `reference-peaks-e4` | Class 1 | Model on `v4a`; then caches | No | 0 to +.02 |
| 2 | `class1-double-multiplex-e4` | Class 2, base's class 1 | Flags only | Yes | Multiplex's gain, 0 to +.02 |
| 3 | `analogues-identity-e4` | Classes 1 and 2 | Model on `v4a` | No | D's gain plus arm 1's, if D reads up |

**1. The candidate's own library spectrum at peak level (one idea, two costs).**
- **Why.** Both scalar forms of the lookup evidence failed (`spectral-margin-e4` −1.5; the additive scale stayed at
  .05), and both distribution changes moved exact copies [local]. The family the model demonstrably reads is peak
  tokens with match bits [local, read 3]. 75% of read 5's winners are unlabelled and can never carry one [inference].
- **Probe, `own-reference-e4`** (Round 2's [arm 3](#arms-ranked-by-expected-board-value), runnable once
  `arm D caches done` is logged). `model.Ranker.analogue_inputs`: `reach` keeps `tanimoto >= SAME` instead of masking
  it, one key variant. `batches.hard_rows`: no analogue slots, so the lists are the base's. A `fit --own-reference`
  flag loads the analogue arrays. About 20 lines; one training (about 7 min) on pack `v4a` with the base flags.
- **Full form, `reference-peaks-e4`** (design milestone 2 item 1, cut to the spectral list). Each spectral candidate
  carries the 16 strongest peaks of the bank spectrum behind its `spectral_score`, in the predicted-peak token
  format: match bit against the query's raw peaks, a kind embedding, same-adduct and same-instrument flags.
  Files: `worlds.ExcludingSpectralIndex.excluding` and `inference/retrieval.SpectralIndex.lists` return the best row;
  `lists.spectral_frame` and `candidates.world_frame` store it; `store.Cache` and `batches.ListBatches` read the
  bank peaks; `model.py` builds the tokens beside `predicted_tokens`, with a family `reference` in `FAMILIES`.
  Cost: about a day of code; `encode` (tier A 458 s) and `candidates` again on both sets; ≤ 25 × 16 more tokens a
  list. Build it if R3-2 passes and the probe moves the leader lists, or R3-2 passes and the probe does not take.
- **Read.** Held-out class 1 first, exact copy and no copy; truth first on read 5's 122 and on the 447 (base 18.9%
  and .758); class-2 novel and COCONUT not lower; then tims_ by source.
- **Risks.** Only the 8 nearest bank spectra have a key, and a relative's own spectrum carries one in classes 2 and
  3 (R3-2 measures both). The kernel has no analogue stage (`predict_ranker.py`) [code]: tell Submission when R3-2
  passes, not when the arm does.
- **Merge, if it works.** `class1-double` and the head say "this list is a lookup" through the mix and a target; the
  reference says it per candidate. Rerun at `full-e4`'s mix without the head: if held-out class 1 holds, the
  doubling (class 2 −.9 on validation, COCONUT −2.4 held-out) and the head are removed.

**2. The base with Multiplex truths (`class1-double-multiplex-e4`).**
- **Change.** The base flags plus `--extra-root $X/external/multiplex --extra-share .25`. No code; the world mix and
  the training truths are different parts (`batches.mixed_plan` takes `weights`) [code].
- **Cost.** One training. Queue it right behind `full-multiplex-e4`, before arm D, without waiting for that verdict.
- **Read.** Against the base: validation class 2 and board-like, held-out class-2 novel and COCONUT, class 1 not
  lower. Keep it only if `full-multiplex-e4` is also above `full-e4` on class 2.
- **Risks.** A low R3-5 means a small set drawn with replacement. Synthetic conjugates, Orbitrap, positive only.

**3. Arm D with the identity band (`analogues-identity-e4`), only if `analogues-e4` is above `full-e4`.**
- **Change.** `store.ANALOGUE_BANDS` 6 → 7 and a sixth edge at `SAME` in `model.ANALOGUE_EDGES`;
  `model.analogue_inputs` no longer masks `tanimoto >= SAME`. It merges D with arm 1's probe.
- **Cost.** About 10 lines; one training on `v4a` with `--analogues` and `full-e4`'s flags, so that it reads against
  `analogues-e4` with one change.
- **Read.** Arm 1's class-1 reads; validation class 2 and held-out class-2 novel and COCONUT not below `analogues-e4`.
- **Risks.** The identity key can stand in for D's bands on labelled candidates; the kernel stage is D's.
  `fit` rejects `--analogues` with `--extra-root` [code], so D or arm 1 with Multiplex needs the `analogues` stage on
  that set and the guard lifted.

### Round 3 morning pick (hand-off 06:30 CET)

- **The pick is the 02:40 sweep's winner** of `class1-double-e4` and `class1-double-world-leader-e4`.
- **Only arm 2 can still replace it**, if the Multiplex chain keeps to its estimate: `mx-novo` to about 03:05,
  `mx-candidates` (CPU) to 03:35, `mx-predicted` to 04:20, `full-multiplex-e4` by 04:30, arm 2 by 04:40, its
  pseudo-hidden rerun by 05:20 [inference, tier A's rates]. Rule as in Round 2: all 400 above the pick, tims_ not
  lower. Arms 1 and 3 need a kernel stage and cannot go.
- **The GPU is idle during `mx-candidates`** (CPU only), and `run mx-predicted` has no `gpu_free` [code, `lib.sh`]:
  anything launched into that window must end before `mx-predicted` starts. No arm of this round fits it.

### Round 3 reads (Main, 2026-11-19 02:20)

- **R3-3, class 3 on validation (990 class-3 lists, all rows):**
  - The truth is found in .327 of the lists.
  - Given found, MRR is .793 for `full-e4` and .778 for `class1-double-e4`; on the novel rows (121), .702 and .687.
  - Among de novo candidates the ranker puts the truth first in .716 (`full-e4`), against .642 by the decoder's count.
  - The room is de novo recall, as the round said.
- **R3-4, isomer predictions (held-out class-2 lists that `full-e4` loses to a same-formula candidate, 545, first condition):**
  - A median .812 of the truth's predicted peaks are also predicted for the winner (≥ .8 in half the lists).
  - Peaks only the truth predicts hit a measured peak in .281 of cases, peaks only the winner predicts in .316.
  - GLACIER does not separate these isomers; the limit is the forward model, not the ranker.
- **R3-1, tims_ losses (Submission, `class1-double-e4` against the fast base, existing outputs only):**
  - In 33 of the 158 molecules the fast base ranks the truth higher. By source: np-examples 10, spike-ins with a timsTOF reference 8, spike-ins without one 15.
  - The base has the truth first in 30 of them, and the truth is in the ranker's 25 in all 33.
  - The ranker's top-1 is a same-formula isomer in all 33. It is labelled (gate-bundle structures) in 28, in the de novo list in 15, and an unlabelled de novo pick in only 1. All 33 truths are labelled.
  - So on tims_ the loss is a reorder among labelled isomers, unlike read 5's mostly unlabelled winners on tier A.
  - Whether the truth leads the spectral list is not in the saved outputs; it would need a kernel run that dumps the lists.
- **R3-5, Multiplex yield:** the truth is listed for 6,973 of 8,033 molecules (.868); only those lists train. The truth comes through the fingerprint list in 6,969, through de novo in 2,809 (about 40%), and never through the spectral list. Mean list size is 276.

**Morning pick, final (user, 03:15):** `full-e4`. The class-1 doubling is an arbitrary setting of the world mix, not a fix for its cause, so it does not go to the board; `class1-double-multiplex-e4` is cancelled. The class-1 lookup loss stays open for an arm that changes what the model sees.

**Round 3 results (full-e4's mix)**

| Run | Board-like | Class 1 | Class 2 | Class 3 | Notes |
|---|---|---|---|---|---|
| `full-multiplex-e4` (`--extra-root` Multiplex, share .25) | .444 | .756 | .575 | .199 | Validation class 2 +1.0 (61 better / 47 worse against sub 21's 58 / 48), class 1 −4.2 on 24 rows. Held-out class 1 first .824 against .805, class-2 novel .740 against .752, class-2 COCONUT .646 against .669, class 3 .400 against .395 |

## Round 4 (2026-11-19)

Read-only round: code, docs, logs and queue scripts; nothing run, no parquet or array opened. Tags as in Round 2. Rules of
03:15: every arm is one change against `full-e4` at its mix, and it changes what the model sees.

### Why `own-reference-e4` keyed 11 of 300 lists

- **The 300 is not a class-1 count.** Validation has 46 class-1 molecules after `pin` (`pin-validation.log`,
  `arm-candidates-v4a-validation.log`) [local], and `Analogues` leaves the class-1 slots of every other molecule empty
  (`build_crossencoder_caches.py:489`) [code]. A slice of 300 of the 990 holds about 14 that can key, so 11 is high
  coverage; if it held all 46, it is 24% [inference]. The arm is not doomed on this number.
- **R4-0 (CPU, seconds), before reading the arm:** lists with a truth key over `cache.eligible(0, …)` on validation (46)
  and held-out tier A (933, 136 copies), with the key's similarity. This is R3-2, which has no result yet.
- **Real limits [code].** The 8 slots are the best of all labelled structures within ±200 Da by direct or shifted
  similarity (`analogues.WINDOW`), so relatives compete with the own reference. Each structure has one bank spectrum per
  polarity (`reference_rows`), not the row nearest the query's adduct. In classes 2 and 3 a key sits only on decoys.

### Where the evidence is missing

- **Class 1.** The loss is a reorder among labelled isomers (R3-1), and both scalar forms of the encoder cosine failed
  [local]. No labelled candidate is compared with the query peak by peak: its stream holds GLACIER's prediction only
  (`model.readouts`) [code]. Peak tokens with match bits are what the model reads (−5.9 points dropped) [local].
- **Class 2.** Nothing derived from GLACIER can split R3-4's pairs. Two sources are independent of it. Measured spectra
  of labelled decoys: a labelled isomer leads 46-69% of the rows where a COCONUT truth is beaten, and class 2 reads .63
  against .57 without labelled competitors [local, public gap]. Combinatorial fragments (the stack's `explained`,
  dropped by the design): +.037 on board class-2 rows as a feature, never tried on top of GLACIER; against it, FLARE
  gave +.2 points and late interaction is on the kill list [local].
- **Class 3.** No ranker arm (R3-3).
- **Only one arm clears .02 on the evidence in hand.** The two reads after it open an arm only if they show a difference.

### The arm: a labelled candidate shows its measured peaks in place of GLACIER's prediction (`reference-peaks-e4`)

- **Board value [inference].** 0 to +.04: the tims_ gap to the fast base is .116 × .22 of weight, plus the labelled
  decoys of class 2. Not kernel-ready: the kernel needs a static store and a lookup, no search stage.
- **Change.** Tokens are replaced, none added: design milestone 2 item 1, cut to "same adduct, else the prediction".
  - Stage `references` (`build_crossencoder_caches.py`, CPU, after `set`): from `memory_owners.npy` and the spectra
    memmaps (as `AnalogueIndex.from_rows`), per bank structure and condition class the two spectra of that adduct with
    the most peaks, the class's instrument first, 16 strongest peaks each. It writes the predicted store's layout
    (`peaks.py`): `reference/pair_rows.npy` (structures × `CONDITION_CLASSES`), `reference_mz.npy`,
    `reference_height.npy`, `reference_instrument.npy`, and `own_rows.npy` (molecules × classes: the truth's rows
    outside `banned.npz`, so an exact copy keeps its query spectrum).
  - `batches.ListBatches.predicted`: a row with `lists.bank` and a reference for the slot's class reads that store (the
    class-1 truth through `own_rows`) and returns `measured`. `structures["labelled"]` gives a sid's bank structure
    (`candidates.Registry.table`) [code; check it is `memory_owners`' id space].
  - `model.Ranker.predicted_tokens`: `energy_embedding` gets a third id for measured blocks, whose instrument embedding
    is the reference's own; `peak_matches` is unchanged. Flag `fit --reference-peaks`.
- **Worlds and rolled pass.** The truth of classes 2 and 3 has no `bank` flag (`candidates.py:413`) and keeps GLACIER;
  bans touch only the molecule's own structure (`worlds.banned_rows`), so decoys need no per-molecule rows [code]. The
  rolled pass keeps the peaks and recomputes the match bits against the partner, as for predictions.
- **Cost.** About 150 lines, CPU minutes on both sets, no extra token, one training. The kernel needs the store as a
  dataset file and skips GLACIER for those pairs: tell Submission once R4-1 leaves the arm open.
- **R4-1, printed by the stage.** Held-out class 1: the share of truths that get a same-adduct block, with and without
  a copy; the hit share of the truth's block against the labelled decoys', there and in class 2. The arm is closed
  only if few no-copy truths get a block or the hit shares do not differ.
- **Deciding read (held-out, not validation's 24 rows).** Class 1 first ↑ with a copy (.610), not lower without
  (.838); truth first ↑ on read 5's 122 (0) and the 447 (.727); class-2 novel (.752) and COCONUT (.669) not lower,
  with fewer lost lists won by a labelled candidate; then tims_ by source against .956.
- **Risks.**
  - For a no-copy truth the block swaps a same-condition prediction for a spectrum that is often from another
    instrument: hit@1 .564 across instruments against .934 within one kind [local, data review gap 4]. If no-copy
    falls, the fallback is the measured block beside the prediction (32 more tokens on labelled rows).
  - Measured blocks sit on the truth only in class 1 (17% of lists) and on decoys elsewhere, the `bank` trap; here
    the match bits differ. A close relative's measured spectrum also hits many of the query's peaks.
- **With `own-reference-e4`'s held-out read.** Up: this is its exploit (every labelled candidate, peaks instead of one
  key). Flat: still run it unless R4-1 closes it, since a key is not the family the model reads.

### Reads that could open a class-2 arm (CPU, no training)

- **R4-2, fragments on R3-4's 545 lists.** `fragments.fragment_masses` for truth and winner (≤ 2 cuts, H −2..+2,
  proton or adduct carrier): the measured intensity that only one of them explains, as R3-4 did for GLACIER. If the
  truth explains more, the arm is a candidate-keyed flag on each raw-peak memory token (`Attention.project_memory`, as
  the bit flags), from a CPU stage over about 4M tier-A structures [inference] that must be profiled first.
- **R4-3, match-bit correctness.** A predicted peak is matched only against the 4 × 32 token peaks (`store.RAW_SPECTRA`,
  `RAW_PEAKS_EACH`); cleaning keeps 100 (`max_peaks`), the hidden set has up to 16 spectra a molecule, and the stack
  matched every spectrum whole at its own energy (`forward_rerank.candidate_statistics`) [code, local]. Read: the share
  of the truth's predicted peaks that hit only a dropped peak, on validation. If material, `peaks.query_arrays` writes
  every cleaned peak for `model.peak_matches`; tokens are unchanged, and the kernel reuses `set`.

### Combinations and merges

- `own-reference-e4` and `analogues-e4` both up: Round 3's `analogues-identity-e4`. The arm above then replaces its
  identity band (the same evidence at peak level); D's bands are a different part, so D plus the arm.
- The arm up: one removal run of the three spectral scalars it supersedes.
- Prior dropout and bit noise are training-side, so the better of them combines with the arm. `full-multiplex-e4` is
  not a success to stack: held-out class-2 novel −1.2 and COCONUT −2.3 points [local].

### Round 4 reads and build (2026-11-19, 09:00–09:40)

Scripts: `build_crossencoder_caches.py references` (store and R4-1) and `read_ranker_round4.py` (R4-0, R4-2, R4-3, lookup
gate). All CPU.

- **R4-0, truth keys** (`keys`, analogues of v4a's bit world 0, Tanimoto ≥ SAME to the truth):
  - Held-out tier A: all 136 copies are keyed (median similarity .999, key in first place in 134). Of the 797 no-copy
    lists, 342 are keyed (.429, median .832).
  - Validation: 22 of 46 (.478, median .884).
  - So `own-reference-e4`'s 11 of 300 was a slice effect. The key reaches every copy.
- **Reference store** (`references`, pack v4): tier A has 357,199 structure × class blocks wanted, 257,109 with a
  same-adduct spectrum; 23,876 own blocks wanted, 4,174 with a spectrum outside `banned.npz`. Validation has 16,941 and
  12,247, 1,429 and 94. Files in `<set>/reference/`; per-list R4-1 rows in `reference/separation.parquet`.
- **R4-1, held-out tier A** (hit share: the block's peaks within .01 of a same-class peak token; best decoy is the
  labelled decoy with the highest share):

| Lists | n | Own block | Truth measured ↑ | Truth GLACIER | Best decoy measured | Best decoy GLACIER | Truth above best decoy, measured ↑ | Same, GLACIER only |
|---|---|---|---|---|---|---|---|---|
| Class 1, copy | 136 | 1.00 | .988 | .556 | .512 | .436 | .939 | .694 |
| Class 1, no copy | 797 | .383 | .696 | .541 | .525 | .450 | .760 | .636 |
| Class 2, COCONUT | 340 | — | — | .345 | .405 | .317 | .432 | .469 |
| Class 2, other | 1,688 | — | — | .591 | .533 | .459 | .596 | .698 |

  - In class 2, "truth above best decoy" compares the truth's GLACIER block with the decoys' measured blocks.
  - Validation reads the same way: 46 class-1 lists, all with an own block, truth .463 against best decoy .450.
  - **The arm stays open.** The doc's two closing conditions both fail. The hit shares differ strongly: copies go from
    .69 to .94 truth-above-decoy, no copies from .64 to .76. No-copy coverage is 38%, which is not few.
  - **The risk is in class 2.** Measured decoy blocks beat the truth's prediction more often, by 4 points on COCONUT and
    10 on the other lists. This is the `bank` trap the risks list names; the deciding read must show class 2 not lower.
- **R4-2, fragments on R3-4's 545 lists** (`fragments`, ≤ 2 cuts, H −2..+2, √intensity weights):
  - The truth explains .577 of the peak tokens and the winner .578. Only-truth .020, only-winner .020.
  - The truth explains more in 31% of lists, the winner in 22%, ties in 47%.
  - **No class-2 fragment arm**: combinatorial fragments do not separate these isomers either.
- **R4-3, match bits against dropped peaks** (`dropped`, validation, truth's GLACIER peaks over every condition, 40,601
  peaks):
  - .353 hit a peak token; .442 hit some cleaned peak of a same-condition spectrum.
  - So .089 of the predicted peaks, a fifth of all hits (.201), match only peaks that the 4 × 32 tokens drop.
  - **Material.** The R4-3 arm (match `model.peak_matches` against every cleaned peak; tokens unchanged) is open. It is
    not built.
- **`reference-peaks-e4`, queued** as runner jobs `47a-reference-peaks-smoke.sh` and then `47b-reference-peaks.sh`.
  - **Smoke** (profiler on tier A, compiled and eager): passes if the measured energy row moves, compiled steps/s and
    end-to-end steps/s are within 10% of `full-e4`'s profiles (4.94 and 4.34), and loader wait is under .05. Otherwise
    47b skips.
  - **Arm:** `arm reference-peaks-e4 v4 --reference-peaks`, then a held-out score and the lookup gate
    (`lookups.json`, full-e4 .610 / .838 / class-2 novel .752 / COCONUT .669 / class 3 .395).
  - **Code:** `references.py`, `ListBatches.predicted` (measured blocks and their instruments), `Ranker` (a third
    energy id, own instrument for measured blocks), and `fit --reference-peaks`.
  - Not in the kernel yet.

**Submission 27 (2026-11-19 04:21 CET, `claverru/casmi-inference-ranker` v1, `full-e4`):** commit run about 22 min (joint_novo 488 s, predict_ranker 776 s, RAM peak 17.5 GiB). The visible test reads .793, against .998 for the fast base. The visible test is exact-copy class-1 lookups, so this is the class-1 weakness at full scale. **Public .356**, .075 below submission 19 (.431); hidden scoring 43 min.

**What the board says.**
- Validation board-like (+2.9 points over sub 21) had the wrong sign.
- The pseudo-hidden check (−3.3 against the fast base) had the right sign but less than half the size.
- The visible test (.793 against .998) was the closest warning.
- Superseded by [ranker-board-diagnosis.md](ranker-board-diagnosis.md): class-1 lookups explain only about .02-.03; the larger part (about .04) is novel COCONUT class-2 truths missing from the ranker lists (listed .786 against .940 in sub 21's).
- Until a ranker run closes the visible-test gap, no ranker run goes to the board, and validation board-like cannot rank ranker runs on its own.
