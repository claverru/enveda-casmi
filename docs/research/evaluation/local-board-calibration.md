# Local reads against the board: calibration

Written 2026-11-17 20:30 CET, read-only: every number is quoted from docs, JSON reports and logs; nothing was run.
Tags: **[board]** public leaderboard, **[local]** our reports, **[inferred]** my arithmetic or reasoning, not a
recorded number. Sources: [submissions](timstof-eval-set/kaggle-readiness.md#submissions),
[submissions.yaml](../../validation/submissions.yaml) (stops at 17), [board-like metric](board-like-metric.md),
[natural-product replay](np-replay.md), [sub 18 diagnosis](../../validation/submissions/sub18-diagnosis.md),
[sub 18 audit](../../validation/submissions/submission-18-audit.md),
[class-2 board gap](../review/2026-11-16-class2-board-gap.md),
[direction memo](../review/2026-11-16-direction-memo.md),
[cross-encoder validation](cross-encoder-validation.md#which-local-read-predicted-the-board).

Diagnostics 20, 21 and 22 were still pending at the time of writing (submitted 18:50-19:01 UTC). Their
[predictions](#what-each-read-predicts-for-diagnostics-20-22) are written down below so they can be scored when
they land.

## Verdict

- **No local read orders subs 16-19, and none can be built from what is on disk and shown to.** The board has
  19 > 16 > 17 > 18 (.431, .409, .398, .373). The 332 held-out timsTOF set has 18 ≈ 19 > 16; the natural-product
  slices have 16 first; E180 has 18 > 16; validation had 18 far ahead on tables that did not match the kernel.
- **The 332 set did not "call" sub 19.** It is right on 19 against 16 and wrong on 18 against 16, with 18 and 19
  level (.789, .788) where the board separates them by .058. One of three.
- **Two different failures are mixed in "local reads misjudge the board":**
  1. **Sub 19 is a resolution problem, not a wrong read.** Every local read said "level within 1-4 molecules";
     the board says +.022, which is about 2.7 rank-1 molecules of its 124 [inferred]. Neither side resolves it.
  2. **Sub 18 is a coverage problem** [inferred]. Two recorded attributions exist and neither is confirmed. NP 59
     splits its −.054 into v5 de novo −.008, the retrieval swap −.024 and the ranker −.030 more, on 3-4 molecules.
     E180's 60 class-3 molecules put the v5 de novo model at −.025, about 1.5 molecules, and no other replay set
     has class 3. Sub 22 tests only the de novo part; no pending diagnostic separates the v5 encoder's retrieval
     from the mismatched ranker.
- **Main cause of the gap:** every replay set is class 2 by exclusion on library molecules, sits at .78-.93 where
  the board's class 2 is about .43, and holds no class 3 (E180's 60 synthetic molecules aside). The local sets measure losses on easy, documented
  truths; the board's moves come from hard class-2 truths and from class 3. In-sample scorers add a second,
  recorded bias: refits read +.01 to +.05 on validation and transfer at zero to a sixth.
- **What still tracks:** validation board-like on plain rows for **model** changes (sign right on every measured
  one, size about 1×), and the visible test for class-1 damage. That record is itself on trial with sub 22, where
  validation found reads +.0065 for v5. Nothing tracks retrieval swaps, or refits whose gain comes from priors,
  memberships or scorer capacity; the one refit that transferred (3 → 4, at .7×) changed the row weighting.
- **Recommendation:** stop gating on any single local number. Use local reads as regression alarms per slice,
  and let the board decide, one change per submission, on moves of about .02 or more.

## Calibration table

Board resolution: 31% of about 400 molecules is about 124; one molecule from unranked to rank 1 is .008 [inferred].
Deltas are child minus parent. "Clean" means one change between the pair.

### Subs 15-22

| Pair | Change | Clean | Board ↑ | Validation board-like ↑ | E180 (500) ↑ | NP 59 ↑ | Held-out 332 ↑ | … NP 60 ↑ | … GNPS 244 ↑ | … E180 28 ↑ | Spike-ins 99 ↑ | Visible ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 → 16 | merged-64 joint (de novo) | yes | **+.020** | found@16 +2.1 points; estimate +.003 to +.008 | — | +.003 (1 / 0) | — | — | — | — | — | top-1 identical |
| 16 → 17 | LightGBM open scorer on pool-row truths with its union refit (+ score-preserving speed-ups; whether the rank-1 judge is in v12 was not verified) | nearly | **−.011** | −.003; class 2 80/20 −.012; class 3 −.007; pool world +.088 | class 2 −.002 (1,894) | −.081 (0 / 7) | — | — | — | — | — | top-1 identical |
| 16 → 18 | five changes: v5 de novo, joint retrieval, blend, pre-ranker and union refit, v8 scorer | **no** | **−.036** | +.034 (.460; invalid, [tables did not match the kernel](../../validation/submissions/submission-18-audit.md)) | +.022 (45 / 19); class 2 +.029; class 3 −.025 | −.054 (1 / 6) | +.012 (29 / 23) | −.032 | +.016 | +.074 | −.010 on all 158 | rank 1 same for 98.8-100% |
| 16 → 19 | joint v4 retrieval with blend, and ranker refit | **no** (two) | **+.022** | not on one footing | — | — | +.011 (30 / 17) | −.019 (4 / 4) | +.007 (19 / 13) | +.107 (7 / 0) | −.024 (1 / 5) | .998 against 1.000 |
| 16 → 21 | retrieval swap only | yes | pending | — | +.005 (30 / 17); class 2 +.007; class 3 −.002 | −.024 (2 / 3) | +.004 (24 / 15) | −.023 | +.006 | +.048 | −.012 (1 / 3) | 1.000 |
| 21 → 19 | ranker refit only | yes | pending | −.001 out of fold; COCONUT metric +.013; class 1 novel −.012; class 3 novel +.004; mined held out +.018 | — | — | +.007 (19 / 12) | +.004 | +.001 | +.059 | −.012 | — |
| 16 → 20 | MIST-only retrieval | yes | pending | — | — | −.006 (3 / 2) | +.013 (28 / 17) | −.003 | +.010 | +.074 | −.022 (2 / 9 on all 158) | .994 |
| 16 → 22 | v5 de novo only | yes | pending | found@64 +.0065 | −.005 (27 / 30); class 2 −.001; class 3 −.025 | −.008 (0 / 1) | — | — | — | — | +.002 on all 158 | 1.000 |

Reading notes:

- **Sub 19's local reads are of a twin, not the shipped kernel** [local, `v4blend/judge.json`]: the judged refit
  left the 332 out of the fit and ran through sub 18's kernel code; the shipped weights were fitted on all rows.
  An exact replay of shipped sub 19 on the 332 would be in sample.
- **The in-sample asymmetry runs against sub 19 on the 332.** Sub 16's v10 scorer was fitted on fold-0 validation
  tables that include these molecules; the judged refit was not. So both the 332 set's +.011 and the natural-product slice's −.019 are biased toward sub 16 [inferred].
- **Two natural-product sets are mixed in [np-replay.md](np-replay.md)'s table:** subs 15-18 are the 59-molecule
  set (sub 16 .933); sub 19's .903 is the 60-molecule slice of the held-out set (sub 16 .922 there). The columns
  above keep them apart.
- **Blank cells are replays that were never run**; see [replays](#replays-that-fill-the-table).

### Sign agreement on subs 15-19

Against sub 16, measured board moves only (15, 17, 18, 19):

| Read | Pairs read | Sign right | Magnitude against the board |
|---|---|---|---|
| NP 59 / NP 60 slice | 4 | 3 (misses 19) | 15: a seventh; 17: 7×; 18: 1.5×; 19: opposite. No stable ratio |
| Held-out 332, all | 2 | 1 (misses 18) | 19: half; 18: opposite |
| … GNPS 244 | 2 | 1 (misses 18) | 19: a third |
| … E180 28 | 2 | 1 (misses 18) | 5× on 28 molecules |
| E180 replay | 2 | 1: 17 right but level (−.002 on 1,894 class-2 molecules); 18 opposite (500) | — |
| Spike-ins 99 | 2 | 1 (misses 19) | class 1 only |
| Validation board-like | 3 | 2 (15 → 16 by found@16, 17); 18 invalid | 16: under-read 3-6×; 17: a quarter |
| Visible test | 4 | 0 informative: saturated at .998-1.000 | — |

Across the ten pairs of 15-19 the natural-product replay gets 6 orders right (it has 17 below 18 and 15, and 19
below 16 and 15) [inferred; it mixes the 59 set for 15-18 with the 60 slice for 19]. The 332 set gets 1 of 3.

### Subs 1-14, from the recorded table

Taken from [cross-encoder validation](cross-encoder-validation.md#which-local-read-predicted-the-board) and the
[submissions table](timstof-eval-set/kaggle-readiness.md#submissions); not rebuilt.

| Pair | Kind | Clean | Board ↑ | Board-like ↑ | Other read ↑ |
|---|---|---|---|---|---|
| 1 → 2 | lists, pre-ranker and scorer refit | no | +.002 | +.012 | timsTOF set +.048 |
| 2 → 3 | width-512 model | yes | +.005 | −.019 (.310 on 677 rows → .291; different tables) | timsTOF set +.018 |
| 3 → 4 | scorer (board weighting, gap features) | yes | **+.020** | +.028 | — |
| 4 → 5 | spectral list alone | yes | −.164 | not recorded | visible 1.000 |
| 4 → 6 | COCONUT and labelled first | yes | −.014 | not recorded | visible 1.000 |
| 4 → 7 | model `ft-512-b3` and two-regime scorer | no | +.009 | +.054 | timsTOF set +.006 |
| 7 → 8 | GLACIER, MassSpecGym weights | yes | −.006 | +.022 | visible −.031 (22 of 400 top-1 changed) |
| 7 → 9 | fine-tuned GLACIER | yes | **+.035** | +.040 | visible −.008 |
| 9 → 10 | keep strong matches | yes | +.004 | −.008 | — |
| 10 → 11 | union, MIST cosines, memberships | no | +.001 | +.011 | COCONUT metric +.013 |
| 11 → 12 | joint de novo list (+ refit on it) | nearly | **+.017** | +.013 to +.024, all class 3 | — |
| 12 → 13 | 256 samples, union refit | nearly | −.003 | +.009 | — |
| 12 → 14 | ICEBERG term | yes | −.004 | not found in the sources read | — |
| 12 → 15 | merged-20 joint and class-2 refit | no | +.003 | −.013 | COCONUT metric +.007, mined +.026 |

- **Board moves larger than one molecule on clean pairs:** 3 → 4, 7 → 9, 11 → 12, 15 → 16, 16 → 17. Board-like
  (or found, for 15 → 16) has the sign right on all five. Size: .7× to 1.2× on 3 → 4, 7 → 9 and 11 → 12; 16 was
  under-read 3-6×.
- **Board-like false positives are all refits or feature additions fitted on validation rows:** 2, 7, 11, 13
  read +.009 to +.054 and transferred zero to a sixth.
- **The old 158-molecule timsTOF set** rose .066 over subs 1-3 while the board moved .007: it tracks class 1 at
  test conditions only.

## Hypotheses against the evidence

### 1. Hidden-test composition

| | If true, the data would show | What it shows | Verdict |
|---|---|---|---|
| Class mix | Reads confined to one class miss moves in the others; the score splits unevenly | Board score splits about .15 class 1, .19 class 2, .05 class 3 at shares .17/.45/.38 [est., as its source] ([arithmetic](../review/2026-11-16-class2-board-gap.md#1-hidden-class-2-mrr-from-the-board)). NP 59, the 332 and the mined rows are class 2 only; spike-ins class 1 only; class 3 exists only in validation (470 novel rows, few timsTOF) and E180 (60) | **Supported.** No timsTOF replay sees class 3, which is 38-45% of molecules |
| Natural products against others | Natural-product slices order the board; synthetic and GNPS slices do not | 16 against 18: NP 59 and NP 60 right, GNPS 244, E180 28 and E180 500 wrong. 16 against 19: NP 60 wrong, GNPS and E180 28 right | **Half supported.** Natural-product slices catch regressions (17, 18) and cannot show a gain (19) |
| Adducts | The misleading set gains on adducts the board lacks | E180's gain for sub 18 sits on `[M+H]+` (.547 → .653, 101 molecules), the board's main adduct (48% of Enveda natural-product spectra); water-loss and ammonium molecules are near zero in both kernels | **Rejected** as the reason E180 misleads. E180 misleads through molecule type: synthetic, undocumented, truth reached for 28% |
| Documented or not | A ranker that discounts priors gains | Sub 17 did exactly that and lost .011 | **Rejected**: hidden class-2 truths behave like prior-carrying molecules, though less so than NP 59 (−.081 there) |

### 2. Scorers in-sample on fold-0 validation

- **If true:** validation gains of refits overstate; held-out gains of the same refits are smaller; replays on
  fold-0 molecules favour the kernel whose ranker was fitted on them.
- **Shows:** refits 2, 7, 11, 13 read +.009 to +.054 and moved the board −.003 to +.009. NP 59, the 332 and 6
  spike-in structures are fold-0 molecules, in sample for every scorer since `gate-scorer`. The one refit judged
  out of sample (sub 19's) reads −.001 board-like out of fold, +.007 on the 332.
- **Verdict: supported, for validation reads of refits.** It does not explain subs 18 or 19: sub 18's +.034 was
  a table bug, and for sub 19 the bias pointed against the kernel that won.

### 3. Priors and documentation bias

- **If true:** changes that lean on priors over-read locally, and the pool-row world orders the board.
- **Shows:** memberships (sub 11) read +.011 and gave +.001. But the pool-row world failed outright: sub 17 read
  +.088 there and lost .011.
- **Verdict: one-directional.** Prior-leaning gains do not transfer, and prior-discounting loses. The local sets
  are more documented than the board (all 60 natural products are documented standards), so they exaggerate
  both: sub 17's loss reads 7× too large on NP 59.

### 4. Molecule types the local sets lack

- **If true:** local levels sit far above the board's on the same class, and local sets have little room to gain.
- **Shows:** NP 59 reads .933 and the NP 60 slice .922, against about .43 for the board's class 2. 51 of the 60
  are MassSpecGym training molecules. At .92, four to six molecules are not at rank 1, so the set can register
  losses and almost no gains: sub 19's refit is 4 better / 4 worse there. On the slices with room (GNPS .742,
  E180 28 .769) sub 19 gains.
- **Verdict: supported, and it is the main reason sub 19 read "level".** The board's class 2 is closer to our
  hard slices in level and to the natural products in chemistry; no set has both.

### 5. Gains concentrated in a class the local sets do not hold

- **If true:** de novo changes move the board with no replay moving; a de novo regression passes every replay.
- **Shows:** the two clean de novo changes are two of the four largest clean board gains (+.017, +.020), and 16
  was under-read 3-6×. On E180's 60 class-3 molecules, every kernel with the v5 de novo model reads .015 and
  every v4 kernel .038-.040 (A .040, D .038; B, C, E .015). That is about 1.5 molecules. The diagnosis sized it
  at −.004 on the board from the de novo-only read; if the board's class 3 (about .05 of score) fell by the same
  share it would be −.02 to −.03 [inferred]. Validation said the opposite (found@64 +.0065).
- **Verdict: plausible and untested; sub 22 decides.** If 22 lands at .39 or below, most of sub 18's drop is
  class 3 and no timsTOF replay could have seen it.

### 6. Local-set construction artefacts

- **Own-structure exclusion:** the truth stays a labelled row with library priors and, for natural products,
  spectra GLACIER and MIST started from. This makes the replay class 2 easy (.78-.93). Supported as a level
  problem; see 4.
- **Table and kernel mismatch:** sub 18's validation read used another encoder's `blend_cosine` and a scorer that
  was not shipped. Confirmed; fixed by exact-kernel replays and the parity check.
- **Re-deposits and banks:** recorded for the early scorers (validation class-1 cosine .981 against .966 on
  timsTOF); no evidence it bears on 16-19.
- **Verdict:** real for sub 18's validation number; for the rest it reduces to hypothesis 4.

### 7. Noise

- **If true:** board moves are of the size of a few molecules and local paired counts are of the same size.
- **Shows:** +.022 is about 2.7 molecules, −.011 about 1.4, −.036 about 4.5 [inferred]. Sub 19 changes about 14%
  of ranks on the 332 (30 better / 17 worse), which scales to about 11 / 6 on 124 public molecules [inferred]: a
  net of a few molecules with a spread of the same size. The local slices decide on 4 / 4, 1 / 5 and 7 / 0.
- **Verdict: supported for 16 → 17 and 16 → 19, not for 16 → 18.** A single pair under two molecules cannot rank
  the reads, and four pairs cannot either.

## What each read predicts for diagnostics 20-22

Board for sub 16 is .409 and for sub 19 .431.

| Diagnostic | Natural-product replay says | Held-out 332 says | Other | What it settles |
|---|---|---|---|---|
| 21, retrieval swap only | below 16 (−.024, 2 / 3) | level or just above (+.004) | spike-ins −.012 | Near .43: the swap carries sub 19 and the refit is noise. Near .41: the refit carries it, the first refit to transfer |
| 20, MIST-only retrieval | level (−.006) | above 16 (+.013), best of the swaps | spike-ins −.022, visible .994 | Whether the 332 set's ranking of retrieval variants means anything; above 21 would say class-1 losses are cheap on the board |
| 22, v5 de novo only | level (−.008, one molecule) | not run | E180 class 3 −.025; validation found +.0065 | At .39 or below: sub 18 was mostly class 3. At .405-.415: sub 18's loss was retrieval and ranker, as NP 59 said |

## Recommendation

### A local evaluation that would have ordered 16-19

**None can be shown to, and I do not expect one from existing sets.** Reasons: four submissions give six pairs, of
which two are confounded and two are under two molecules; the hard class-2 natural products and timsTOF class 3
that carry the board's moves are in no local set.

A re-weighting can be made to fit: .75 × NP 60 + .25 × E180 28 gives sub 19 +.013 and sub 18 −.005 against
sub 16 [inferred]. It is two constraints fitted with two weights on 88 molecules; do not adopt it.

The candidate worth building, **untested until calibrated on subs 15-22**:

1. **Exact-kernel replay on the 332 in three worlds**, reported as slices, never as one number:
   - class 2 by exclusion (exists);
   - **class 3: the truth also dropped from the fingerprint list, pool and union** (new; it is the only way to
     read de novo and ranker changes on timsTOF natural products and GNPS molecules);
   - class 1: no exclusion, the query spectra themselves out of the bank (the spike-ins already cover part).
2. **Every ranker judged on it is fitted with the 332 left out** (`REFIT_EXCLUDE` exists), the incumbent's too,
   so both sides are out of sample.
3. **Read losses per slice as alarms**: natural products for class-2 regressions, spike-ins and visible for
   class 1, the class-3 world for de novo. A candidate with no alarm goes to the board.
4. **Later, not now:** 5-fold models would hold out all 250 `enveda-np-examples` structures; they stay documented
   standards at .9, so the ceiling problem remains.

### Using the board at 5 submissions a day

- **One change per submission, parent fixed.** Sub 18 cost a day because five changes went together; 20-22 are
  the pattern to keep. A two-part candidate goes as its parts (as 21 does for 19), not as the sum.
- **Reading a board move:** one molecule is .008 [inferred], so a single read under about two molecules does not
  separate two kernels. That matches the standing rule of working only on levers worth .02 or more: such a move is
  readable in one submission; a smaller one is a tie, settled by simplicity or a slice alarm.
- **Most information per slot:**
  1. **No de novo on the current best** (prepared as `submission-gate-512-joint-v4-no-novo`, never submitted;
     rebuild on sub 19). It pins the class-3 contribution, now known only as .03-.065, and with sub 5's
     spectral-only .156 splits the board into three class terms. Every lever's size depends on it.
  2. **Spectral list only on the joint encoder** (sub 5's diagnostic, redone): the class-1 term under the new
     retrieval, which the spike-ins put at −.012 to −.024.
  3. **Each new model alone** (de novo model, retrieval encoder, MIST) against the best, as 22 does.
- **Order the day:** slots 1-3 single-change candidates, slot 4 a decomposition diagnostic, slot 5 the
  combination of what the previous day's singles confirmed.
- **Do not tune knobs on the board.** The public line's 59 one-knob arms moved it ±1 molecule non-monotonically;
  spend slots on structural changes only.
- **Record every board read in the table above** with the local slices beside it; after about ten clean pairs
  the slices can be weighted on evidence.

### Replays that fill the table

All from the repository root. Timings are from log and file timestamps [inferred].

**Scoring only** (CPU, 4 threads, about 1 minute; no predict):

```bash
W=outputs/experiments/sub18-diagnosis
nice -n 19 uv run --locked python -m scripts.tools.score_e180_replay --replay $W/e180-500 \
  --submissions $W/submission-A-sub16.csv,$W/submission-B-sub18.csv,$W/submission-C-v5-only.csv,$W/submission-D-retrieval-only.csv,$W/submission-E-sub18-v10-union.csv \
  --output outputs/experiments/local-board-calibration/e180
```

It gives the five kernels by class, novel, adduct and polarity with the paired bootstrap, which shows where the v5
class-3 loss sits. `$W/e180-500` has the set's files but no `manifest.json`; if the tool asks for it, point
`--replay` at `data/prepared/e180-replay` (the 500 are a subset; unlisted molecules then need filtering).

Slices of the 332 by adduct, mass, COCONUT, documented and novel for the seven kernels already replayed need no
predict either, but no script exists: join `outputs/experiments/np-replay/heldout/reciprocal-ranks.parquet` and
`outputs/experiments/joint-retrieval/v4blend/judge-heldout/reciprocal-ranks.parquet` with
`data/prepared/timstof-heldout/molecules.parquet` and group.

**Predict replays.** These are not CPU jobs: `np_replay.py` runs each kernel's joint step and predict on the local
GPU, which is busy. Run them when it frees, one at a time, or on one Kaggle T4 notebook. Six kernels on the 332 took
about 70 min (13:55-15:05, two joint steps), five on the 59 about 15 min.

1. **Subs 15, 17 and the sub 22 kernel on the 332** (fills the blank held-out cells; three predicts, one new joint
   step for sub 15's `joint-novo-v3`; about 40 min GPU). Write `outputs/experiments/np-replay/heldout-fill.json`:

   ```json
   [{"name": "sub16", "code": "outputs/kaggle/submission-gate-512-joint-v4-coconut/result/code", "bundle": "outputs/bundles/gate-512-b3-gated-full", "glacier": "outputs/kaggle/glacier-rerank-v10/dataset", "scorer": "outputs/kaggle/glacier-rerank-v10/dataset/scorer.json", "joint": "outputs/kaggle/joint-novo-v4/dataset", "joint_script": "outputs/experiments/joint-retrieval/kernel/scripts/pipeline/joint_novo.py"},
    {"name": "sub15", "code": "outputs/kaggle/submission-gate-512-joint-v3-coconut/result/code", "bundle": "outputs/bundles/gate-512-b3-gated-full", "glacier": "outputs/kaggle/glacier-rerank-v10/dataset", "scorer": "outputs/kaggle/glacier-rerank-v10/dataset/scorer.json", "joint": "outputs/kaggle/joint-novo-v3/dataset", "joint_script": "outputs/experiments/joint-retrieval/kernel/scripts/pipeline/joint_novo.py"},
    {"name": "sub17", "code": "outputs/kaggle/submission-gate-512-joint-v4-gbdt/result/code", "bundle": "outputs/bundles/gate-512-b3-gated-full", "glacier": "outputs/kaggle/glacier-rerank-v12/dataset", "scorer": "outputs/kaggle/glacier-rerank-v12/dataset/scorer.json", "joint": "outputs/kaggle/joint-novo-v4/dataset", "joint_script": "outputs/experiments/joint-retrieval/kernel/scripts/pipeline/joint_novo.py"},
    {"name": "v5-only", "code": "outputs/kaggle/submission-gate-512-joint-v4-coconut/result/code", "bundle": "outputs/bundles/gate-512-b3-gated-full", "glacier": "outputs/kaggle/glacier-rerank-v10/dataset", "scorer": "outputs/kaggle/glacier-rerank-v10/dataset/scorer.json", "joint": "outputs/experiments/np-replay/joint-v5-patched", "joint_script": "outputs/experiments/joint-retrieval/kernel/scripts/pipeline/joint_novo.py"}]
   ```

   ```bash
   PYTHONPATH=src:. timeout 150m .venv/bin/python -m scripts.tools.np_replay run --kernels outputs/experiments/np-replay/heldout-fill.json --data data/prepared/timstof-heldout --output outputs/experiments/np-replay/heldout-fill
   ```

   Sub 16 is listed first as the reference and reruns (about 12 min); check the `joint` path of the v5 entry against
   the `v5-bits` entry of `outputs/experiments/np-replay/heldout.json` before launching.
2. **Shipped sub 19 on NP 59** (about 10 min GPU): the same command without `--data`, with one more entry after
   sub 16: `code` `outputs/kaggle/submission-gate-512-joint-v4-blend-refit/result/code`, `bundle`
   `outputs/bundles/joint-retrieval-merged-64`, `glacier` `outputs/kaggle/glacier-rerank-v14/dataset` and `scorer` its
   `scorer.json`, `joint` `outputs/kaggle/joint-novo-v4/dataset`. On the
   332 this kernel is in sample.
3. **Subs 17 and 19 on E180 500** (class-3 reads; two predicts, joint v4 lists reused; about 20 min GPU): the
   `predict` function of `outputs/experiments/sub18-diagnosis/chain.sh` with
   `predict F-sub17 <patch-free copy of sub 17's result/code> $R/outputs/bundles/gate-512-b3-gated-full $R/outputs/kaggle/glacier-rerank-v12/dataset $R/outputs/kaggle/glacier-rerank-v12/dataset/scorer.json $W/novo-v4.parquet`
   and the sub 19 entry of item 2 on `$W/code-blend`; then the scoring command above with the two CSVs added.
4. **Sub 16's ranker refitted with the 332 left out** (removes the in-sample asymmetry): `refit_coconut_class2.py`
   with `REFIT_EXCLUDE` on v10's own tables (CPU, about 10 min with cached GLACIER features, as the shipped-fit
   rerun), then one predict on the 332 (about 12 min GPU). The exact environment is in
   `outputs/experiments/joint-retrieval/v4blend/handover.sh`.
5. **Class-3 world on the 332**: needs a patch to `np_replay.py` (truth also out of the fingerprint list, pool and
   union), then subs 16, 18, 19 and v5-only: about half a day of code and 50 min GPU.
