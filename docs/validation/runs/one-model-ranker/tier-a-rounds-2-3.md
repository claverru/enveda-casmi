# One-model ranker follow-ups: rounds 2 and 3 (2026-11-19)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](../../../data/data-splits.md); the runs here used the old sets.

Rounds 2 and 3 of the tier-A [follow-ups](tier-a-followups.md); round 4 is in [round 4](tier-a-round-4.md).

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

Main's 06:30 hand-off supersedes the 05:00 of [Morning submission](tier-a-followups.md#morning-submission-approved-by-the-user-2026-11-18).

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
