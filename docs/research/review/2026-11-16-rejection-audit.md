# Rejection audit, 2026-11-16

Every rejected or closed experiment from 2026-11-12 to 2026-11-16, re-read under the new
[acceptance rule](../../validation/validation-protocol.md#accepting-a-change). A change is kept when its decision
metric has a positive point estimate in every group. A trade-off goes to the shipping condition, which is 64 de novo
samples and then the submitted ranking. It is not rejected on a go bar. Sources: `docs/ongoing/`, this folder,
`docs/research/encoder/` and `docs/validation/runs/`. Where a doc gave no result, I read the run outputs and
`outputs/training/queue-overnight-joint.log`. Older rejections (before 11-12, from the gate-era fine-tunes) are
summarised in one table at the end. Read-only: nothing was run.

Classes:
- **A**: wrongly rejected. The decision metric rose in every group, and the reason given was a bar or noise.
- **B**: a trade-off that should have gone to the shipping-condition check.
- **C**: correctly rejected.
- **D**: can't tell from the numbers available.

## Verdict

- **Which proxy we gate on matters more than the bar.** The clearest case is the merged-spectra MIST (20 tokens).
  It failed its isomer-RR gate on 11-15 13:30: novel −.020, all +.014, relatives +.056. The joint run was skipped.
  It was later run ungated (`93b5`) and gave novel found@16 .222 against .2065 for the 66k control. That line now
  holds the best joint model, merged-64. Two isomer-RR or radius-recall gates skipped decoder runs with the same
  sign pattern: the isomer-contrastive MIST and the bit refiner. The opposite failure also happened. The attention
  head passed its screen (bit recall +.008 / novel +.006), then lost found@16 in the joint run (−.016, novel −.018).
  The screen and probe metrics fail in both directions. Only found@16 → 64 → board-like decides.
- **Seven class A and five class B, plus merged-20, which was already revived.** Most of the A items are small (+.003 to +.006 found@16) or were measured on a
  proxy. Two are large and cheap to revive: the fragment-grounded scorer and the MIST formula judge. One run already
  ranks the merged line's biggest trade-off at the shipping condition: `93g`, cross-fit against merged-20 at 64
  samples. It is running now.
- **Local gains transfer to the board at a fraction.** Fine-tuned GLACIER transferred about 90%. The bet-4 union
  and version 5 transferred about 0%. The [class-2 board gap](2026-11-16-class2-board-gap.md) shows why: class-2
  validation truths carry library priors that board truths lack. So the ranking items below should be re-read on
  the pool-row counterfactual set, not on board-like.

## A and B, ranked by expected value over cost

| # | Idea | Class | Evidence | Revive | Cost |
|---|---|---|---|---|---|
| 1 | **Fragment-grounded scorer as a ranking feature** (11-13) | A | Gated scorer: board-like .372 → .387, board class 2 .480 → .517, paired +.037 [+.017, +.058] on 359 rows. The score alone .355 met go branch (a) (≥ .34). Stopped by the user for the rank-loss screen, which went out of memory. Never integrated | `outputs/training/probe-fragment-scorer/scorer.pt` exists. Build its tokens for the current union lists. Add the score as a version-5 union-logit feature in the class-2 COCONUT refit. Read COCONUT truths, novel undocumented and **the pool-row counterfactual set**; guards are the timsTOF set and visible test. FLARE (the larger form) was +.002 on version 5, so GLACIER may already carry part of this | CPU, about 2 h |
| 2 | **MIST formula judge in the joint formula step** (11-14) | A, passed, never integrated | Formula top-1 on 1,860: encoder .902 → encoder + judge .930, novel .875 → .905, > 512 candidates .776 → .822. Passed every bar. Parked as "about +.01 found; fold in at packaging" | `outputs/experiments/mist-formula-judge/run/checkpoints`. Rank the joint model's top-4 formulas with encoder + judge. Evaluate `joint-finetune-e2e-merged-64-mist` at 2,016 × 16, then 64 samples | GPU about 30 min, plus wiring |
| 3 | **Simulated-fragment encoder stage in the joint line** (11-13/14) | A | Screen against no stage, 2,016 molecules: bit recall +.006, novel +.009 ± .002, true mass +.011 / +.013, isomer RR all +.023, novel +.021 ± .007, relatives +.024. Fine-tune found 19.7% against 17.3%. Called "between the bars". The run log keeps it in the recipe, but the joint pipeline and every later screen use `encoder-screen-512-gems-3p` without it | `outputs/training/encoder-screen-512-gems-3p-simulated/fold-0/checkpoints/last.ckpt`. Joint e2e with the merged-64 recipe and this encoder (`ENCODER_CHECKPOINT`), against merged-64 at 2,016 × 16, then 64 samples. Caveat: the attention head also gained on the screen and lost in the joint run | GPU about 1.5 h |
| 4 | **Simulated COCONUT spectra in the MIST fine-tune** (11-15) | B | Rejected on the MIST probe: novel isomer RR −4.6 ± 3.3. **The decoder read was run but never documented** (`joint-finetune-e2e-sim-coconut-mist/novo-2016`). Against the 66k-MIST control at 2,016 × 16: found .2882 / .2075 / .3606 against .2827 / .2065 / .3512 (all +.0055, novel +.001, relatives +.009). p̂ .1124 against .1152 (−.003), MRR .2055 against .2048 | First the 64-sample check on the existing checkpoint. If it holds, try `--simulated-share` in the merged-64 MIST recipe (20,000 steps) | GPU 20 min for 64 samples; 3.5 h for MIST plus joint |
| 5 | **Bit-ranking loss in the MIST fine-tune** (11-15) | A | MIST isomer RR +0.7 ± 1.8 (novel +0.8 ± 3.0). Decoder on it, frozen, 2,016 × 16: found .287 / .222 / .345 against .284 / .218 / .344 (+.003 / +.004 / +.001), p̂ +.001, MRR +.004. Called "level", then put on the stop list. Its e2e run (`91b`) was stopped by the GPU guard, with no result. The 480 read was lower (.269 against .287), but the 2,016 read is the decision set | `outputs/experiments/mist/finetune-rank-loss/checkpoints/final.ckpt` is per-spectrum MIST at 22k steps, so it is superseded as a checkpoint. Revive as `--rank-weight 0.1` on the merged-64 recipe, then the joint run | GPU about 3.3 h |
| 6 | **Cross-fitted MIST** (11-16) | B, in progress | Found@16 .2961 against merged-20 .2917 (+.0045 ± .0079), novel +.0084 ± .0109, relatives +.0009. p̂ .099 against .130 (−.031 ± .003). The log still prints "no go" against the +.015 bar, while the [bit-noise doc](../../validation/runs/bit-noise.md) reads it correctly as a trade-off | `93g` (2,016 × 64, merged-20 against cross-fit) is running; settle it there | running |
| 7 | **Bit refiner v1, evaluation-only** (11-15) | B | Probe: novel radius-2 recall .416 → .454, radius 0-1 precision .507 → .563, isomer RR +.014; radius-1 .743 against .742 failed its .77 gate. **The decoder read exists and is undocumented** (`joint-finetune-e2e-66k-mist/novo-2016-refiner` against `novo-2016`): found .2803 / .2034 / .3493 against .2827 / .2065 / .3512 (−.002 / −.003 / −.002). p̂ .1223 / .088 / .1531 against .1152 / .0822 / .1448 (+.007 / +.006 / +.008). MRR +.005 / +.000 / +.010. v2 was dropped for the attention head, which then lost in its joint run | `outputs/experiments/mist/bit-refiner/refiner.pt` was trained on 66k inputs. Retrain it on merged-64 inputs (v1 recipe, about 15 min), then evaluate merged-64 at 64 samples | GPU about 45 min |
| 8 | **Same-formula isomer contrastive term in MIST** (11-15) | B | Read from `isomer-readout-isomer-contrastive/paired.json`; not in the doc. Isomer RR all +.006 ± .019, novel −.014 ± .028, relatives +.032 ± .023. Novel radius 1 .737 against .742, radius 2 +.006, radius 0-1 precision .516 against .507. This is merged-20's sign pattern, and merged-20 transferred. The joint run was skipped by the gate | `outputs/experiments/mist/finetune-isomer-contrastive-66k/checkpoints/final.ckpt`. Joint e2e against `joint-finetune-e2e-66k-mist`; if it gains, add it to the merged-64 recipe | GPU about 1 h |
| 9 | **Radius 0-1 presence indicator** (round-2 credit CPU test, 11-15) | B | 143 molecules. At .25: novel radius 1 .770 → .805, share 0-.3 band .531 → .594, radius 2 .490 → .351, novel RR .598 → .597, relatives RR .825 → .845. At .1 the gains are half as large at a third of the radius-2 cost. The spectrum credit itself is C: credit minus blind is level or negative | No checkpoint needed: re-weight the merged-64 fingerprint before the decoder, evaluation-only, at 2,016 × 16 for .1 and .25 | GPU about 40 min |
| 10 | **Learned spectrum comparator** (bet 2, 11-14) | A, small | Isomer RR .623 against entropy .615 (+.008), outside MassSpecGym +.009, novel outside +.035 (77). Board-like .377 against .376, class 2 +.005 [−.009, .019] over entropy and +.002 over linear. Bar +.03 | `outputs/experiments/forward-models/comparator/`. Add it as a feature of the next union refit, read on the pool-row set | CPU < 1 h |
| 11 | **`generated listed` union feature** (11-15) | A, small | On version 5: board-like .426 → .427, class 2 .566 → .570, weighted level. On version 4: −.001 | Include it in the next union refit | CPU, minutes |
| 12 | **MIST on all spectra in the joint fine-tune** (`--spectra-per-molecule 4`, 11-15) | A, superseded | Found .295 / .219 / .364 against .291 / .219 / .356 (novel level), outside MassSpecGym +.009, p̂ +.006, MRR +.003. Rejected under the +.015 bar at +29% step time | Do not revive: merged MIST reads every spectrum of the molecule by design | none |

**Combinations.** Items 3, 4, 5 and 8 change different parts: the encoder, the MIST data, the MIST loss term, and
another MIST loss term. Each can go on the merged-64 recipe on its own, and none was screened against another.
Run them one at a time on merged-64, and combine only the winners. Items 1, 10 and 11 are features of the same union
logit: fit them together in one refit, each read with and without. Item 9 is a fingerprint re-weighting, and so is
item 7 (it re-scores bits). Read them separately on merged-64, because both move radius 1 against radius 2.

**Weak decision metrics.** These were decided on a proxy when found@16 or board-like was what mattered:
- MIST isomer RR on 77 novel molecules (SE about .03) decided items 4, 8 and the merged-20 gate. It is the wrong
  sign for merged-20.
- Screen bit recall decided the attention head and all its variants. The head was +.008 on the screen and −.016
  found@16 in the joint run.
- Radius-1 recall gates on 140 molecules decided items 7 and 9 and the radius-weighted MIST.
- Board-like on validation rows decided items 1, 10 and 11. It rewards library priors that board truths lack.
  FLARE and the listwise ranker were C on board-like and should get the same pool-row re-read before they are
  called closed for good.

## Full table, 2026-11-12 to 2026-11-16

| Idea (run) | Date | Decision metric | New vs base (n) | Guards | Stated reason | Class |
|---|---|---|---|---|---|---|
| Merged multi-spectrum MIST, 20 tokens (`finetune-merged-spectra-66k`) | 11-15 | Novel [M+H]+ isomer RR (proxy) | .596 against .617 (−.020 ± .031; 77); all +.014, relatives +.056 | Novel radius 1 +.024, radius 2 +.035 | "no go on its bar", joint skipped | B, later revived: joint found .292 / .222, now the line |
| Merged-32 joint at MIST step 17.5k (`93c7a4`) | 11-16 | Found@16, 2,016 × 16 | .275 against merged-20 .292; novel .222 tied; relatives .322 against .354 | p̂ .123 against .130 | no go | C |
| Merged-64 joint (`93e`) | 11-16 | Found@16 | .3125 against .2917 (+.021 ± .008), novel +.025 ± .011 | p̂ +.016 | go | kept |
| Cross-fitted MIST (`93d`) | 11-16 | Found@16 | +.0045 ± .0079 / +.0084 ± .0109 / +.0009 | p̂ −.031 ± .003 | "no go" in the log; trade-off in the doc | B (`93g` running) |
| Bit noise in the joint fine-tune (`93f`) | 11-16 | Found@16 | crashed at start (`joint-finetune-e2e-bit-noise.log`) | — | failed | D: fix and run |
| Blend alternatives (logit, geometric, max, min, \|diff\|; `bit-noise.md`) | 11-16 | Within-64 AUC, top-64 recall (140) | Logit mean recall .709 against .708; \|diff\| + product AUC .881 against .877 | — | "not the lever" | D: no group split, no SE, no decoder read |
| Simulated COCONUT MIST (`finetune-sim-coconut-66k`) | 11-15 | Novel isomer RR | −4.6 ± 3.3 (77); all −2.4 ± 2.2 | Joint found +.0055 / +.001 / +.009, p̂ −.003 (undocumented) | "no go on its own bar" | B (item 4) |
| Rank-loss MIST (`finetune-rank-loss`) | 11-15 | Found@16, frozen-MIST decoder | +.003 / +.004 / +.001 (2,016) | MIST RR +.7 / +.8; 480 lower | "level" | A (item 5) |
| 66k against 22k MIST | 11-15 | Isomer RR | −1.3 ± 2.0 for 22k | — | level; 66k kept as control | kept |
| Radius 0-1 weighted MIST (`finetune-radius-weighted-66k`) | 11-15 | Novel radius-1 recall of the mean (≥ .77) and novel RR | Radius 1 .747 against .742 (+.005); RR −.018 / −.026 / −.007 (paired.json) | Radius 2 −.010 | bar not met | C: RR fell in every group |
| Isomer contrastive MIST (`finetune-isomer-contrastive-66k`) | 11-15 | Novel RR ≥ +.03 | +.006 / −.014 / +.032 | Radius 1 −.005, radius 2 +.006 | bar not met | B (item 8) |
| Bit refiner v1 (`bit-refiner`) | 11-15 | Novel radius 1 ≥ .77, false bits ≤ 30 | .743, 33.9 | Radius 2 +.039, RR +.014; decoder: found −.002 to −.003, p̂ +.006 to +.008 | bar not met; v2 dropped | B (item 7) |
| Attention head in the encoder (`-attention-head`) | 11-15 | Screen bit recall (proxy) | +.008 ± .001 / novel +.006 ± .002 | Rank read all +.0067, novel −.0016, relatives +.0143 | go on the screen; rank read "below the bar" | **C on the decision metric**: joint found .2669 against .2827 (−.016), novel −.018, relatives −.014 (`93b2z5`, undocumented) |
| Head with K = 512 / 128 / 4 layers / grouped queries | 11-15 | Screen bit recall against the head | −.007 / −.002 / −.006 / −.026 (novel −.007 / −.002 / −.008 / −.029) | Formula top-1 −.042 / −.009 / −.033 / −.093 | no go; depth and grouped results only in the log | C |
| Mixed readout (`-mixed-readout`) | 11-15 | Screen bit recall against the head | −.006 ± .001, novel −.009 ± .002 | Formula −.009 | no go | C |
| Peak-substructure targets (`-peak-targets`) | 11-15 | Share 0-.3 band and novel radius 1 | Band −.005, radius 1 −.009 against the head; −.010 / −.015 against base | Bit recall −.006 / −.007 | stop | C |
| Round-2 credit, spectrum credit | 11-15 | Novel radius 1, band (143) | credit − blind level or negative at every μ; radius 2 falls | RR level to −.02 | no go | C |
| Round-2 presence indicator, .1 / .25 | 11-15 | Same | Radius 1 +.021 / +.035, band +.034 / +.063 | Radius 2 −.056 / −.139; RR level | "not this lever" | B (item 9) |
| Frozen encoder (`joint-finetune-frozen-encoder`) | 11-15 | Found ≥ .285 | .294 against .297, novel level | 21% faster | passes | kept |
| Decoder loss stopped before MIST | 11-15 | Found, within ±.015 | −.003 / +.006 / −.011 | p̂ +.002 | level, adopted as the cheaper path | kept |
| Fragment tokens into the decoder | 11-15 | Found +.03 | Against its frozen-MIST control: −.002 / −.001 / −.002 | p̂ −.003 | no go | C (level-negative) |
| MIST-only fingerprint | 11-15 | Found | −.020 / −.010 / −.029 | — | no go | C |
| MIST on all spectra in the joint fine-tune | 11-15 | Found +.015 | +.004 / .000 / +.008 | p̂ +.006, +29% step time | level, not adopted | A, superseded by merged input (item 12) |
| Fragment cap 3 | 11-14 | Found (480) | .279 against .287, novel .221 against .248 | — | no go | C |
| Prior only, no bit head | 11-14 | Found (480) | .267 against .287, novel .204 against .248 | p̂ level | no go | C |
| Teacher fade | 11-14 | Found (480) | .271 against .287, novel .204 against .248 | epoch-2 collapse | no go | C |
| MIST memory offset (experiment 6) | 11-14 | Isomer RR (201) | .675 / .561 against .678 / .569; mean with offset .668 / .562 | Recall +.011 | closed | C |
| MIST formula judge (experiment 5) | 11-14 | Formula top-1 | .930 against .902, novel .905 against .875 | — | passed; "fold in at packaging" | A, not integrated (item 2) |
| Formula-only screen; full formula list | 11-14 | Formula top-1 (absolute bars) | Final epoch not documented. Formula-only has epochs 0-4 on disk; the full list has epochs 0-1 only | — | — | D: read epoch-4 formula top-1 all / novel / > 512 candidates |
| Scaled kernel: 1,024 samples plus GLACIER rerank | 11-15 | Board-like, version 5 (480) | .470 against .471; class 2 −.080, class 3 +.054 | COCONUT metric −.033 | no go | C. The class-3 gain needs a de novo gate; lead open |
| 256 samples | 11-15 | Board-like | .435 against .426 | COCONUT +.009 | go, submitted | kept |
| ICEBERG entropy term (submission 14) | 11-15 | Board | .382 against .386 | — | stays out of 15 | C (single-board read, under one molecule) |
| FLARE scorer | 11-15 | Class-2 COCONUT MRR (bar +.04) | .731 against .729; novel COCONUT −.011, novel undocumented −.011 | Board-like −.002 | no go | C on these rows. Re-read on the pool-row set before closing it for good |
| Listwise neural ranker | 11-16 | Union-logit MRR | validation COCONUT +0.0, held-out mined −0.4 | — | no go | C |
| Class-2 COCONUT refit | 11-16 | COCONUT metric, held-out mined | +.007, +2.6 | Board-like −.013, non-COCONUT −2.9 | go, shipped | kept |
| Edit-aware neighbours | 11-15 | Novel radius 1, share 0 | Best realistic .735 against .742 | — | no go | C |
| Learned comparator (bet 2) | 11-14 | Isomer RR, board-like | +.008 / +.009 / novel outside +.035; board-like +.001 | — | bar +.03 | A, small (item 10) |
| Isomer-contrastive GLACIER (bet 1b) | 11-14 | Isomer RR | .710 against .713, novel .705 against .707 | [M-H]- .470 against .572 | no go | C |
| GLACIER-simulated memory rows (bet 3) | 11-14 | Bit recall | novel .604 → .522 | hit@10 down | no go | C |
| GLACIER for [M+Na]+ | 11-14 | Isomer RR | .455 against the fingerprint's .669 | — | sodium stays off | C |
| `generated listed` feature | 11-15 | Board-like | version 5 +.001, class 2 +.004; version 4 −.001 | — | "adds nothing", closed | A, small (item 11) |
| Fragment-grounded scorer | 11-13 | Board class 2 (bar +.04) | +.037 [+.017, +.058] on 359; board-like +.015; score alone .355 (go branch (a) ≥ .34) | timsTOF and visible test not checked | stopped by the user, not integrated | **A** (item 1) |
| Simulated isomer families for the fragment scorer | 11-13 | Board class 2 | +.038 against +.038 | — | adds nothing | C (level) |
| Simulated-fragment stage | 11-13/14 | Screen novel bit recall, isomer RR | +.009 ± .002, novel RR +.021 ± .007; every group positive | Every no-regression row passes; fine-tune found 19.7% against 17.3% | "between the bars"; left out of the joint line | **A** (item 3) |
| Stage variants: COCONUT draw, energy-aware, body-only, per-peak targets, merged stage, simulated in the screen, gentler screen | 11-13/14 | Screen against run 1 | All negative in every group (for example energy-aware −.017 true mass, −.014 novel RR) | — | real loss | C |
| Prior dropout; learned, fixed and retrained prior weight; sibling term; isomer likelihood | 11-14 | Screen bit recall | Prior dropout −.005 / −.002 at epoch 4; sibling −.039 / −.034; isomer likelihood −.079 | Isomer likelihood broke calibration | stopped | C. The fixed-temperature isomer-likelihood retry was never run (D) |
| 4M one pass; 6 passes; light sibling term; identity head | 11-13/14 | — | stopped before a read, or never run | — | data size last, or superseded | D |
| Rank-loss encoder screen | 11-13 | — | out of GPU memory at step 1,970 | — | closed | D |
| Rank-1 lock of the spectral leader | 11-12 | Board-like | +.011 to +.015 | timsTOF set −.06, `enveda-np-examples` .852 → .739 | rejected | C: a needed guard fell clearly. The "strong matches kept" form shipped in version 3 |
| Linear scorer cross-fitted on folds 1-4 | 11-12/13 | timsTOF set, validation | level on timsTOF, slightly lower on validation | — | no-go | C |
| Released MIST-CF as the formula step | 11-14 | Formula top-1 | .79 against .855 | — | closed | C |
| FPNet beside MIST | 11-15 | Isomer RR | rank fusion lowers MIST (.685, novel .614) | — | worse | C |

## Older rejections (before 2026-11-12), superseded architecture

These come from the gate-era fine-tunes, judged on p̂ at 32 samples with MRR from sample counts and no ranker.
The joint pipeline replaced that decoder conditioning, so none is worth reviving as it stands. Three are worth a
line because the point estimate was positive:

| Idea | Numbers | Reason given | Class |
|---|---|---|---|
| `pool` readout (encoder screen, 11-08) | Bits level; formula top-1 +.007 ± .005 | "adds a log-mean-exp without a bit gain" | A, small; the formula head is now the joint formula step, so it could matter there |
| `ppm` features (11-08) | Bits ±.002; timsTOF slice precision .506 against .504, formula .949 against .915 (59) | level, not adopted | D: the slice is too small |
| Rare-bit calibration (`clean-fade2k3-rare-cal-e5`) | Overall p̂ up; novel p̂ .0135 against .0190 | not adopted | C: novel p̂ fell |

Every other pre-11-12 item in the [closed ideas](../../backlog/closed-ideas.md) list falls into one of three groups:
- level with a negative component, such as `graded` (−.002 / +.001) and `tied`;
- clearly negative, such as `signed`, `fpkey`, `nomix` via `ft-nomix`, `ft-nopeak-h` and the deeper light encoder;
- never read.

## Gaps in the record

- Not written into the docs: the attention-head joint result (`93b2z5`), the simulated-COCONUT joint result, the
  refiner's decoder read, the isomer-contrastive and radius-weighted MIST readouts, and the depth and grouped head
  screens. They are in `outputs/training/queue-overnight-joint.log` and the run folders named above.
- Bars still written into queued or held jobs that reject a positive result under the new rule:
  - experiment protocol §3 tie rule (+.004 / +.005, "not adopted") and step 4 (+.010);
  - `93b2z5` variant choice (+.002);
  - peak-target stop (band gain under +.015);
  - round-2 credit (+.02 found@32);
  - FLARE (+.04);
  - formula screens (absolute bars);
  - the `93a4`, `93a7`, `93a8c` and `93b3` gate scripts ("bar not met; skipping").

  The [bit-noise reading](../../validation/runs/bit-noise.md#reading-the-result) already follows the new rule.
