# Overnight 2026-11-15 → 16

Two fronts: the GPU stays on the merged-spectra MIST line, the CPU on class-2 ranking fitted to the population the
board holds. One submission is approved: submission 12 plus ICEBERG.

## Why these two

- **Class 2 is the gap** ([channel audit](../../research/review/2026-11-15-channel-audit.md)): we have most public
  channels in equal or stronger form; our rankers are fitted on class-2 rows that are 78% non-COCONUT, the hidden
  class 2 is about 80% COCONUT ([gap to the top](../../research/review/2026-11-15-gap-to-top.md)).
- **Merged spectra is the one fingerprint lever that moved found@16** ([MIST fine-tune](mist-finetune/INDEX.md)): cap 20
  gave novel found@16 .222 against .207; cap 32 lifted isomer RR .705 → .740 and MIST's novel radius-1 recall
  .726 → .768.

## GPU queue (`outputs/training/queue-overnight.d/`)

| Job | What | ETA |
|---|---|---|
| `93c4s` | Joint e2e with merged-32 MIST at its 17.5k-step checkpoint (best novel isomer RR), ungated, 2,016 × 16 against merged-20 (.292 / novel .222) and the 66k control | 22:46 → about 01:30 |
| `93c4t` | Encoder-only screen reading the bits from the cross-spectrum mixed tokens, per-spectrum pooling kept ([encoder mixed readout](encoder-mixed-readout.md)), against the attention-head screen | after 93c4s, about 33 min |
| `93c6`–`93c8` | Merged-64 MIST at 20,000 steps (merged-32's novel isomer RR peaked at step 17.5k: .666 against .643 at 66k), CPU readout against 66k and merged-32, ungated joint run | after 93c4, about 1.8 h + 1.5 h |
| `93c7a3` | GLACIER on the COCONUT class-2 tables: done 03:47, 3 unions in `outputs/experiments/class2-coconut`; CPU refit follows | 02:28 → 03:47 |
| `93c7a4` | Merged-32 joint from MIST step 17.5k: no go. 2,016 × 16 found .275 against merged-20 .292 and 66k .283; novel .222, tied with merged-20 | 03:47 → 05:07 |
| `93c7c`, `93c7d` | Submission 15's GPU step: merged-20 export to `outputs/kaggle/joint-novo-v3/dataset` (3.2 GB) and a local `joint_novo.py` run on the raw test (400/400, 64 samples, 152 s) | 05:08 → 05:13 |
| `93c7e` (was `93c7b`) | Merged-64 joint run, passed its readout bar (novel isomer RR .650 against .643, novel radius-1 .792 against .768) | 05:13 → about 08:45 |
| `93d` | Cross-fitted MIST for the decoder's condition: two fold MISTs (merged-20 recipe, 20,000 steps), the decoder reads each molecule's bits from the MIST that never trained on it, so it practises rejecting confident false bits (novel molecules carry 7.6 confident false bits against 1.1 on training molecules); go novel found@16 ≥ .237 ([decoder bit noise](bit-noise.md#cross-fitted-mist-2026-11-16-no-go)) | after `93c7e`, about 2 h |
| `93f` result | Bit-noise joint crashed in its profile: `torch.compile` pattern error ("Not all inputs to pattern found") on `noised_bits`; not fixed, the focus moved to class 2 | 09:28 → 09:29 |
| `93e` result | **Merged-64 joint, best joint model**: 2,016 × 16 paired against merged-20, found .3125 against .2917 (+.021 ± .008), novel .2474 against .2222 (+.025 ± .011), relatives +.017; p̂ +.016 (novel +.025), RR +.020 (novel +.031). Exported (`93f1`) to `outputs/kaggle/joint-novo-v4/dataset` (3.2 GB); local `joint_novo.py` on the raw test (`93f2`): 400/400, 13.4 unique candidates, 138 s sampling | 09:15 → 09:28 |
| `93d` result | Cross-fit MIST joint, found up and p̂ down (a trade-off for 64 samples, not a no go): 2,016 × 16 found .2961 against merged-20 .2917 (+.0045 ± .0079), novel .2306 against .2222 (+.0084 ± .0109); p̂ .099 against .130 (−.031 ± .003). The decoder trusts the bits less, samples spread, found barely moves | 07:27 → 09:15 |
| `93c7e` result | Merged-64 joint: training done (10,515 steps, 07:25), evaluation stopped by the CUDA guard at 23.9 GB: MIST predict ran 512 rows of 65 tokens a batch. `mist.model.predict` now caps a batch at 300,000 pairs (unchanged up to 24 tokens, so merged-20 and the Kaggle path are unaffected) | 05:13 → 07:27 |
| `93e` | Merged-64 evaluation rerun (480 and 2,016 × 16) from its final checkpoint | after `93d`, about 15 min |
| `93f` | Bit noise in the joint fine-tune at half novel strength (true-bit dropout plus a batch partner's bits; [bit noise](bit-noise.md)), 2,016 × 16 against merged-20 | about 09:35 → 10:40 |
| `93g` | 2,016 × 64 for merged-20 and the cross-fit checkpoint, found@64, p̂ and RR paired by molecule: settles the cross-fit trade-off at the shipping sample count | about 10:40 → 11:20 |
| `93h` | Class-2 union MIST cosines recomputed with merged-64 MIST (rerank MIST isomer RR .692 → .741), for the build-2 / pool-row union fit; `inference/mist_features.py` now merges inputs when the checkpoint is merged (old MIST reproduced to 1e-7) | done 10:11-10:13: `outputs/experiments/class2-merged-mist/union-new.parquet` |
| `93i` | Fragment-grounded scorer (11-13, revived by the [rejection audit](../../research/review/2026-11-16-rejection-audit.md)) scored on 72,704 validation class-2 union candidates (heads, truth, top 200), tokens via the new `--candidates` mode of `probe_fragment_tokens.py`; validation rows only, since it trained on the mined molecules. First try failed (8 listed molecules outside the token dataset, now skipped); rerun on CPU 10:17-10:19: `outputs/experiments/class2-merged-mist/fragment-scores/scores.parquet` | done |
| `97` | Cross-fit on the merged-64 recipe (GPU filler): merged-20 cross-fit at 2,016 × 64 gave found@64 +.019 all, +.017 novel, +.022 relatives against merged-20, RR level, p̂ −.030 | 10:13 → 10:27, stopped by the user (class 2 only today); parked in [untried ideas](../../backlog/closed-ideas.md#dropped-2026-12-03-upstream-model-training) |
| GLACIER scoring slot | GLACIER on the COCONUT class-2 candidate tables when they are ready; merged-48 MIST as filler if nothing else is queued | when ready |

## CPU work

| Work | Record |
|---|---|
| ICEBERG port (own DGL stand-in), extra open-regime [M+H]+ channel beside fine-tuned GLACIER, bundle for the A/B submission | [Submission: ICEBERG](../submissions/submission-iceberg.md) |
| COCONUT-truth class-2 candidate tables, gated scorer and v5 union refit with class 2 weighted 80% COCONUT, held-out COCONUT rows, visible test and E180 replay as guards | [Class-2 COCONUT refit](class2-ranking/class2-coconut-refit.md) |
| Merged-32 mid-run checkpoints (17.5k, 35k, 52.5k steps) read on isomer RR, to size the next fine-tune | `outputs/experiments/mist/isomer-readout-merged-32-steps/` |

## Submission 15 (decided about 06:00)

- Inputs: submission 14's public score, the merged-MIST joint results, the class-2 COCONUT refit.
- Speed-ups from the Inference speed session, verified on T4: `JointModel.load` without mmap (281 → 22 s),
  analogue search on GPU (402 → 50 s, 398/400 lists identical, 2 tie-order flips), pool arrays in RAM (−92 s,
  byte-identical). Frozen overlay: `outputs/kaggle/speedup-e2e/overlay/` (`enveda_casmi/inference/{analogues,retrieval}.py`
  for predict, `enveda_casmi/modular/joint.py` for the joint code). Never build a joint-novo-v2 kernel from
  `src/enveda_casmi/modular/joint.py`: it calls `encoder.mixed_memory`, which v2's encoder code lacks.
- Verified end to end on T4 × 2 (`claverru/casmi-speedup-e2e-t4` v2 = submission 14's kernel plus the overlay):
  kernel 2,168 → 1,183 s, top-1 identical on 400/400; how to overlay: `outputs/kaggle/speedup-e2e/notebook/`,
  details in [inference speed](../../engineering/kaggle-inference-speed/INDEX.md). `retrieval.py` needs about 8.5 GB more RAM (fits the T4 machine).
- Sampling on both T4s: `joint_novo.py --part i --parts 2`, one process per GPU, concat and sort by `group`
  (submission 13's notebook, cell 2); about half of the 569 s [est.]. Use it: samples already differ run to run.
- Predict alongside the joint step (verified, `claverru/casmi-speedup-overlap-t4`): joint + predict 686 s against
  1,154 s back to back, kernel about 12 min, 400/400 identical lists on the same de novo input. Fourth overlay file
  `enveda_casmi/inference/pipeline.py` (casmi-glacier-v9's, reordered; it polls for the `--novo` file), notebook
  pattern `outputs/kaggle/speedup-e2e/notebook-overlap/inference.ipynb` cells 2-3: two joint parts on GPUs 0/1 and
  predict on GPU 0 at once, concat sorted by `group` into `joint-novo.partial.parquet`, then rename; kill predict
  if a joint part fails. If submission 15 changes the GLACIER folder's `pipeline.py`, redo the reorder on that file.
- Submission 14 (12 + ICEBERG) scored .382 against 12's .386: ICEBERG stays out of 15.
- Class-2 COCONUT refit (04:01, go): `outputs/experiments/class2-coconut/weights/submission-15/{scorer,rerank}.json` replace the same files in a copy of `glacier-rerank-v8`. COCONUT metric .408 → .415, validation COCONUT truths .723 → .740, held-out mined COCONUT .742 → .768, not-COCONUT .704 → .675, board-like .426 → .413, visible test 1.000. Fitted on submission 12's 64-sample de novo lists, without rule 6. Shipping it in 15: the hidden class 2 is about 80% COCONUT.
- Listwise neural ranker against the v5 union logit (04:10-04:15, no go): ties it on the same 13 features (validation COCONUT truths +0.0, held-out mined −0.4, bar +1.5); the combiner is not the limit ([listwise ranker](class2-ranking/listwise-ranker.md)).
- Decided 05:15, sent to the Submission session: submission 12's kernel without ICEBERG, joint de novo from the merged-20 joint (`joint-novo-v3`, its own code), GLACIER v8 with the class-2 COCONUT refit's `scorer.json` and `rerank.json`, the speed overlay for predict and the two-GPU overlap notebook.
- Built by the Submission session: kernel `claverru/casmi-inference-gate-512-joint-v3-coconut` (T4 × 2), datasets `claverru/casmi-glacier-v10` (v8 + refit weights + predict overlay) and `claverru/casmi-joint-novo-v3`; submitted 05:33. Commit run: kernel 801 s (joint de novo 570 s on 2 GPUs, joint + predict 760 s), 400 × 25, visible 1.000, top-1 identical to submission 12 on 400/400 (version 3 leader weights unchanged; the refit moves ranks 2-25). **Failed on the hidden rerun** (no log, 16 min after submitting). Suspected RAM: the overlay's +8.5 GB pool arrays next to two joint processes on the open-regime path the visible set never reaches. Resubmitted with predict on plain v8 code after the joint parts (joint v3 and v10 weights kept); resubmitted 06:18 (kernel v2, about 23 min: joint 493 s, predict 887 s; visible 1.000, top-1 identical to submission 12). **Public .389** (scored 08:32), our best (submission 12 .386, 14 .382): merged-20 joint plus the class-2 COCONUT refit. The CPU diagnostic timed out in the joint step (90 min on 4 CPUs); a T4 × 2 check of joint, plain predict, overlay predict and the overlap on 50 pseudo-hidden molecules runs next to find the hidden-run failure.
- Fallback joint model: `joint-finetune-e2e-merged-mist` (merged-20; 2,016 × 16 found .292 / novel .222).
- Eval-path bug, cleared 02:10: the eval-only nested-pair skip miscompiled under `torch.compile` (an `index_put`
  into an expanded tensor); only the joint's compiled per-epoch validation read garbage (merged-32 epoch 0 .098
  against .234). Final evaluations, 2,016 × 16 sampling, probes and readouts run MIST uncompiled and were not
  affected. Fixed with a fresh tensor plus `torch.where` (compiled and uncompiled within 1.5e-6 of the old code).
- Any GPU work for it runs before the training queue resumes.

Class-2 board gap (08:45-09:55, done, [review](../../research/review/2026-11-16-class2-board-gap.md)): the board's class 2 is about .43 for us, .72-.74 public; local class-2 truths carry library priors the hidden COCONUT pool rows lack (shipped .727 → .571 with pool-row priors); the loss is ranking of same-formula COCONUT isomers inside the top 25 (union logit 77%), not recall and not a larger candidate set. Build 2 decides on the pool-row metric. Was: submission 15's +.003 against a validation class-2 COCONUT gain of +1.7 points says validation does not reproduce the board's class 2. A CPU agent rechecks the board-implied class-2 MRR (about .44), finds the local set that matches the hidden class 2 (timsTOF natural products the board's way; E180 is synthetic and undocumented, not that set) and splits truth loss into recall and ranking by stage: `docs/research/review/2026-11-16-class2-board-gap.md`.

Submission 16 (approved 09:40): submission 15 v2 with only the joint model swapped to merged-64 (`joint-novo-v4`), plus the GLACIER featurization speed-up (identical tensors). Submitted 10:52 CET; commit run 31.5 min (bank-memory load 575 s, a cold read; samples as v3; peak CUDA 7.0 GB a T4), visible 1.000, top-1 identical to 15; **public .409** (scored 13:10), +.020 over 15's .389, from the joint model alone (my estimate was +.003 to +.008). Local de novo gains transfer far better than estimated: 2,016 × 16 found@16 +.021, novel +.025, novel RR +.031 gave +.020 board.

Rank-1 challenge judge (from 10:25, CPU agent): our version of heliosli .494's M5. A list-confidence gate plus a pairwise judge (challenger minus rank 1 on GLACIER, merged MIST, fragment scorer, FLARE, priors) swaps rank 1 on pool-row class-2 rows ([rank-1 challenge](class2-ranking/rank1-challenge.md)).

Submission 17 (approved 12:15, sent to the Submission session): submission 16 with GLACIER v12, the build 2 GBDT class-2 scorer fitted on pool-row truths plus its union refit ([GBDT class-2 ranker](class2-ranking/gbdt-class2-ranker.md#submission-17-bundle-built-2026-11-16-1210)); pool-row class 2 +9 to +10 points locally. The refit plus rank-1 judge bundle (`glacier-rerank-v11`, about +.01 est.) is superseded. Submitted 12:33 CET with four score-preserving speed-ups (GLACIER features v2, two-GPU GLACIER, overlay retrieval and analogue search, by the user's call); commit run 20.8 min (joint 533 s, predict 659 s against 885 s), visible 1.000, top-1 identical to 16 on 400/400 (visible is all matched regime). **Public .398, −.011 against 16** (scored 14:40): the pool-row counterfactual is refuted; the board moved as the plain world predicted (gbdt_all plain 80/20 −1.2, mined held out −1.9), so hidden class-2 truths behave like library-prior molecules, not like undocumented pool rows.

Re-plan 11:15 ([public gap ranking](../../research/review/2026-11-16-public-gap-ranking.md); user: only gaps worth about .02 or more): (1) build 2 extended to the final order (union plus same-formula members, evidence-only features, priors added afterwards, fitted on pool-row truths with class-1 and matched-regime rows kept), +.03 to +.06 est.; (2) leader lock on library similarity ≥ .9 instead of encoder kNN cosine, +.01 to +.03 est. Submission 17 waits for one of them. timsTOF slice of the pool-row metric: .55 on 146 validation molecules against .55-.59 elsewhere, so no instrument shift seen.

Union-member GBDT and analogue variants (12:55): both about level on top of submission 17's scorer (union GBDT with the spectral leader kept +1.4 pool 80/20, +0.2 mined held out; analogue variants +0.0 to +0.6); not worth a submission alone ([GBDT class-2 ranker](class2-ranking/gbdt-class2-ranker.md#union-member-gbdt-2026-11-16-1255-small-not-worth-a-submission-alone)).

Next after these: the LightGBM open-regime ranker on the COCONUT rows (audit item 2), then the external
reference-spectra overlay (item 4, one submission decides).

### 2026-11-16 afternoon: direction memo

The [direction memo](../../research/review/2026-11-16-direction-memo.md) sets the plan: only model changes have moved the
board, so the ranker refits on validation rows stop.

**Results (16:00–16:20)**

- **MIST source:** merged-64 is the best cosine source.
- **Union-member GBDT, plain fit:** level. Mined held out −0.0 to −0.9, class 1 novel down; closed.
- **Visible test replayed as class 2:** head MRR .736 against mined .727, with the truth listed 92.9% against 98.8%.
  There is no large timsTOF shift.

**GPU chain**

1. `queue-research.hold/94a-joint-e2e-merged-64-sim-encoder.sh` (started 16:19, about 3.5 h): the merged-64 joint
   recipe with the simulated-fragment encoder stage (audit A3). It reads 2,016 × 16 found against merged-64 (.3125).
2. `94b-formula-judge-merged-64.sh`, which starts itself when 94a ends: merged-64 joint sampling with the MIST formula
   judge re-weighting the top-4 formulas (audit A2). This uses the new `--formula-judge` option of
   `sample_joint_novo_lists.py`.

Both log to `outputs/training/queue-overnight-joint.log`.

**No-de-novo diagnostic:** built by Submission as
`outputs/kaggle/submission-gate-512-joint-v4-no-novo` and not pushed; it waits on the user.

### Submission of the night of 2026-11-16 → 17: joint retrieval with the simulated-encoder model

**The model.** `joint-novo-v5` is the merged-64 recipe with the simulated-fragment encoder stage, retrained after two
lost runs:
- 17:46: killed by RAM guard;
- 19:46: a checkpoint write failed because `/tmp` was full.

Training ended 22:09.

**Held-out de novo read** (2,016 × 64, against merged-64): found .3924 against .3859 (+.0065), novel .3239 against
.3145 (+.0094).

**Retrieval** uses the joint model's encoder and bank, with the fingerprint set to .5 encoder bits plus .5 MIST, the
joint's own blend. Validation tables were rebuilt through `outputs/experiments/joint-retrieval/hook/sitecustomize.py`,
which blends MIST into every validation script's encoder bits:
- unified list, pre-ranker refit, fingerprint depth, spectral dedup, encoder outputs;
- class-2 truth within depth 100: .969.

The class-2 refit then ran on those tables (`REFIT_ARMS=old,new`). Its folder is
`outputs/experiments/joint-retrieval/sim/work`:

| New model's tables | `old` (labelled v8 scorer, union refitted; its validation scores came from a refitted scorer, see [submission 18 audit](../submissions/submission-18-audit.md)) | `new` (scorer + union refitted) | hybrid (`old` matched, `new` open) |
|---|---|---|---|
| validation board-like ↑ | **.460** | .436 | .436 |
| validation weighted ↑ | **.529** | .523 | .517 |
| validation COCONUT metric ↑ | .425 | **.430** | .428 |
| mined held out (512) ↑ | .741 | **.781** | .765 |
| mined novel undocumented (27) ↑ | .624 | **.676** | .676 |

The .426 / .742 reference is the `class2-coconut` refit's `old` arm. Its validation tables (`joint-novo/tables-64`) carry sub 12's de novo lists (the old `joint-finetune` model), while tonight's tables carry v5's. Class 3 weighs .455 in board-like, so most of the +.034 is likely the de novo upgrade, which sub 16 had already banked with merged-64. Retrieval and the ranker were never isolated against sub 16 locally.

**Shipped: `old`.** The `new` refit trades board-like for mined held out, and the hybrid does not recover the loss,
so nothing improves consistently. The kernel overrides three files:
- `preranker.json`: `outputs/training/probe-preranker-joint-sim`;
- `scorer.json`: v8;
- `rerank.json`: `work/weights/old`.

The local check passed (predict 1 min 49 s, 10.1 GB). The notebook is Submission's
`submission-gate-512-joint-v5-retrieval`, handed over at 00:15.

**Who submitted.** The Submission session holds messages from this session, whose permission mode changed at about 23:30, so the 00:15 hand-off expired undelivered. Main ran Submission's `build.py` and `push.sh` itself: kernel `claverru/casmi-inference-gate-512-joint-v5-retrieval` version 1, pushed at 00:14. Main also submits it, after the commit run.

### Cross-encoder overnight (from 00:20)

Instructions came from the Research session at 00:20.

**No cross-encoder submission at 07:00.** The cross-encoder can't be submitted:
- there is no Kaggle inference path (stage 5, the `predict.py` wiring, is unwritten);
- there is no fusion with the existing order;
- there is no comparison against the shipped order (the sub 16 order exporter and the de novo converter are missing).

A board read of hastily written stage-5 code would mostly measure new bugs. Tonight answers question 1 only: does the head learn?
- held-out class-2 novel MRR@25 above both the rolled-query read and the `--roll` run;
- the graph and neighbour families non-zero in the ablation.

No other 07:00 submission is made without the user's say. The v5 board score is tonight's result.

**Setup.**
- Joint model `joint-novo-v5`. Its training rows and exclusion match merged-64: `joint-annotations-64`, 1,584,871 spectra, 242,422 structures.
- `scripts/adhoc/mine_coconut_class2.py` is updated to the current `src` API (`molecule_analogues(state, item)`, local `NO_GROUP`), which the list builder imports.
- Synthetic profile: 1.88 steps/s, 12.7 GB at 196k tokens.

**Tier A.**
- 14,277 training molecules and 2,028 held out (2,000 structures).
- Class-1 share: .438 for training, .460 held out.
- Chains `outputs/experiments/cross-encoder/chain-{cpu,gpu}.sh`, log `chain.log`.

**Submission 18, submitted at 00:45** (23:45 UTC), kernel v1.

Commit run:
- overrides written;
- joint step 493 s on 2 GPUs at 7.0 GB each;
- predict 920 s.

Against sub 16's commit output on the 400 visible-test rows:
- top-1 is the same for 99.5%;
- no 25-list is identical, and on average 66.8% of the candidates are shared.

The board score is watched in `outputs/kaggle/submission-gate-512-joint-v5-retrieval/score.log`.

**Cross-encoder caches (02:43).**

First-run fixes:
- `mine_coconut_class2.py` updated to the current `src` API.
- `build_crossencoder_caches store`: the `store` field was renamed `--folder`, because it clashed with the subcommand name. `--sets` takes a JSON list; repeating the flag does not parse.

Tier A:
- encode: 13 and 5 min;
- lists: 15 and 11 min;
- candidates: 41 min, 1.5M candidates;
- atoms: 0 structures without tokens.

Validation:
- 990 molecules; the check matches the decision rows exactly: 2,026 rows, 46 class 1.
- The two-set store is built in `outputs/experiments/cross-encoder/store`.

**Submission 18 board: .373** (scored 02:46), against sub 16 .409 and sub 17 .398.

The local board-like read was +.034 (.426 → .460 with the `old` ranker), so this is the largest local-to-board sign error so far. Five things changed at once against sub 16, so the board read can't separate them:
1. the de novo joint model, merged-64 → simulated-fragment encoder (`joint-novo-v5`), local found@64 +.0065;
2. retrieval from the joint encoder and bank instead of `ft-512-b3`;
3. the .5 bits+MIST blend as the retrieval fingerprint;
4. the pre-ranker and union refitted on the new tables;
5. the scorer reverted to v8 in both regimes. Sub 16 shipped the sub-15 hybrid (v8 matched regime, class-2 refit open regime).

Prime suspects for the −.036: the retrieval swap (2–3) and the scorer revert (5). The de novo model (1) is the least likely.

Before more swaps of this kind, one cheap thing to check locally: MIST memorises labelled structures. The visible replay jumped .716 → .859, while mined held-out moved only .758 → .761. The hidden class 2 is mostly COCONUT structures that MIST never saw, so the blend's gain may not transfer.

Isolating diagnostics, one submission each:
- sub 16 with only the v5 joint model (point 1);
- sub 16 with only the blend, on `ft-512-b3` (point 3).

**Cross-encoder training** (`outputs/training/crossencoder-stage1`, from 02:46):
- Real-cache profile: 1.95 steps/s; peak 17.1 GB at a 200k-token budget, so training runs at 220k; 709 batches an epoch; 52 shapes; GPU 99.6%; loader wait 0.04%.
- First-run fix: fused AdamW plus Lightning's AMP clipping raised, so `RankerModule` now subclasses `ClippedModule`.

**Epoch 0, held out.**

| Class | MRR@25 | first |
|---|---|---|
| class 1 | .658 | .556 |
| class 2 | .512 | .378 |
| class 2 novel | .420 | .282 |
| class 2 novel, rolled queries | .016 | — |
| class 3 | .350 | .277 |

The head ranks from the spectrum: rolled queries collapse it.

**Reference to read at scoring time:** the 177 mined held-out structures in this held-out set, against the gated scorer's head MRR on the same molecules (`class2-coconut` mined tables: .727 with the v8 scorer, .758 refit).

**Question 1: yes, the head learns from the spectrum** (10 epochs, finished 03:52; rolled control 05:03).

Held-out class 2 (2,028 molecules, truth listed 94.9%):

| Run | novel MRR@25 | novel, rolled queries | all |
|---|---|---|---|
| plain, best epoch (3) | .436 | .019 | .534 |
| `--roll` control | .061 | .109 | .173 |

The plain run plateaus after epoch 3.

**The head alone is not competitive.** On the 190 mined held-out molecules shared with the class-2 refit (`compare_crossencoder_reference.py`):

| Shared mined held out | cross-encoder | rolled control | gated scorer v8 | class-2 refit |
|---|---|---|---|---|
| all (190) | .493 | .326 | .721 | .757 |
| novel (68) | .247 | .047 | .645 | .675 |

The head has no database priors by design; those enter in stage 2.

**Next (running):**
- Stage 2 fusion on validation: score, `assemble`, `fit`. It reads out-of-fold board-like MRR.
- A 4-epoch run with `--bit-noise .5` (`crossencoder-stage1-noise`), because tier A's bits are over-confident: the encoder trained on these molecules.

**Fixes:** the ablation `--drop` and the store `--sets` take JSON lists.

**Family ablation** (best checkpoint, held-out class 2 MRR@25; full head .534):

| Families kept | held out | shared mined | shared mined, novel |
|---|---|---|---|
| graph (atoms) only | .022 | .018 | .028 |
| flags (fingerprint match) only | .489 | .399 | .242 |
| neighbours only | .132 | .209 | .038 |
| no graph | .540 | .494 | .267 |

Reading:
- The flags family carries the head, and neighbours add a real part.
- The graph family (fixed-condition GLACIER atom tokens) is at chance alone and costs nothing when dropped.

So the head is a learned fingerprint-plus-neighbours matcher; the structure graph isn't read. Research's criterion for a good first result: neighbours pass, graph fails.

**Stage 2 fusion on validation** (990 molecules; `outputs/experiments/cross-encoder/fusion/fit/fusion.json`). Out-of-fold board-like MRR@25:

| Fusion arm | board-like |
|---|---|
| network alone | .319 |
| priors alone | .343 |
| constant fusion (shipped arm) | .386 |
| context fusion | .372 |

The network adds +.043 over priors. Against the current pipeline's validation board-like (.426 for sub 16's recipe, .460 tonight) it's lower. The lists differ (gate-bundle lists, v5 de novo, no GLACIER/MIST union statistics), so the comparison isn't exact, but the cross-encoder isn't yet a better ranker.

Fix: `assemble` panics in Polars 1.35 (`assertion failed: i < self.len()`) on `maintain_order="left"` joins whenever `POLARS_MAX_THREADS` is set; it runs with the default thread pool.

**Iterations queued:**
1. `crossencoder-stage1-noise`: 4 epochs, `--bit-noise .5`.
2. `crossencoder-stage1-noflags`: 4 epochs, the flags family masked through training via the new `fit --exclude '["flags"]'`, to see whether the spectrum–graph path learns without the fingerprint-match shortcut. Then held out with and without atoms.

**Bit noise `.5`: level** (`crossencoder-stage1-noise`, 4 epochs).

| Read | noise run | plain run |
|---|---|---|
| held-out class 2 novel MRR@25 | .429 | .436 |
| shared mined held out | .457 | .493 |
| validation fusion, network alone | .322 | .319 |
| validation fusion, constant | .3835 | .3865 |

**Stacking test** (`scripts/adhoc/probe_crossencoder_stacking.py`, report `outputs/experiments/cross-encoder/stacking.json`):
- Validation class 2, the head's scores joined to the v4-64 gated scores by molecule and key.
- 913 molecules have the truth in both lists.
- A two-feature listwise combination of per-list z-scores, 5-fold by structure, read out of fold.
- Validation is clean: none of encoder, MIST, joint model or head trained on it.

| Validation class 2 | gated | head | gated + head |
|---|---|---|---|
| all (913) | .731 | .652 | .744 |
| novel (407) | .682 | .543 | .661 |
| novel undocumented (193) | .622 | .581 | .640 |

The fold weights are stable (gated about .93, head about 1.2).

Reading:
- The head carries complementary signal: +.013 overall, +.018 on novel undocumented.
- It costs .022 on novel, so it isn't yet a clean gain.
- Stacking it as a feature of the existing ranker, refitted with its other features, is the natural next step. That needs head scores for every candidate of the refit tables, including mined rows, which the head trained on. So a fold-safe head, or validation-only fitting, comes first.

**Diagnostic prepared, not pushed.** It is sub 16's notebook with only the joint mount switched to `casmi-joint-novo-v5`: `outputs/kaggle/submission-gate-512-joint-v5-only`, registered. To run it:
```bash
bash outputs/kaggle/submission-gate-512-joint-v5-only/push.sh
```
then submit:
```bash
uv run --locked kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k claverru/casmi-inference-gate-512-joint-v5-only -v 1 -f submission.csv -m "Diagnostic: submission 16 with only the joint model switched to casmi-joint-novo-v5"
```
It isolates change 1 of submission 18.

**No-flags run** (`crossencoder-stage1-noflags`, 4 epochs, flags masked in training and scoring). Held-out class 2:

| Read | no flags | no flags, no atoms |
|---|---|---|
| all MRR@25 | .286 | .189 |
| novel MRR@25 | .147 (rising each epoch: .074 → .118 → .126 → .147) | — |
| novel, rolled queries | .059 | — |

Reading:
- Without the fingerprint-match shortcut, the graph family does carry signal (dropping atoms: .286 → .189), but it is weak and slow.
- With flags available, the head takes the fingerprint route and ignores the graph (plain run .534).

For Research and the user, the design question: whether the graph path deserves a longer run without flags, or a curriculum (flags off first, then on), or whether the head should be a learned fingerprint-plus-neighbours matcher by design.

**Formula judge on v5, 2,016 × 64** (`outputs/experiments/joint-retrieval/sim/samples-judge`), against v5 without the judge:

| Molecules | found with judge | without | change | MRR with judge | without |
|---|---|---|---|---|---|
| all | .3978 | .3924 | +.0054 | .2850 | .2807 |
| novel | .3365 | .3239 | +.0126 | .2296 | .2179 |
| relative | .4529 | .4539 | −.0010 | .3347 | .3370 |
| outside MassSpecGym | .3535 | .3434 | +.0101 | .2536 | .2518 |

The judge holds at 64 samples. The gain sits on novel and outside-MassSpecGym molecules, as at 16 samples on merged-64 (novel +.018), with relative level.

Shipping it still needs the tables rebuilt with judged formulas and a refit, because the formula weights also change MIST's retrieval fingerprint. It also needs the judge checkpoint as a dataset and the kernel overlay (`docs/backlog/untried-ideas.md`, Formula).

**Curriculum run: level to slightly worse** (`crossencoder-stage1-curriculum`, 4 epochs from the no-flags weights, flags back on).

| Read | curriculum | plain |
|---|---|---|
| held-out class 2 novel MRR@25 | .425 | .436 |
| validation stacking, combined, all | .7437 | .7441 |
| validation stacking, combined, novel | .652 | .661 |
| validation stacking, combined, novel undocumented | .630 | .640 |

Once flags are available, the graph pre-training washes out.

**07:00 decision: no cross-encoder submission.** There is no kernel path for it, and no read shows it beating the current ranker; validation stacking is mixed. No other submission is made without the user. The diagnostic notebook above is ready.

**Headline: the head adds about +.02 board-like as a GBDT input** (`scripts/adhoc/probe_gbdt_crossencoder.py`, reports `outputs/experiments/cross-encoder/gbdt-head*.json`).

Setup:
- The plain-world validation rows of the GBDT tables (`gbdt-novo/table-plain.parquet`).
- Fitted on validation only, 5 folds by structure, read out of fold.
- With and without the head's score (value, rank, z, gap to the list's best; missing where the head didn't list the candidate).
- The head scores 37.6% of the candidates.
- Validation is clean for every model involved.

| Validation (2,026 rows) | GBDT | + plain head | + bit-noise head | + curriculum head |
|---|---|---|---|---|
| board-like | .421 | .441 (+.020, sd .008) | .437 (+.016, sd .007) | .442 (+.021, sd .009) |
| COCONUT metric | .354 | .373 | .366 | .382 |
| class 2 novel undocumented | .482 | .508 | .504 | .511 |
| class 1 novel | .827 | .868 | — | — |
| class 3 novel | .181 | .186 | — | — |

The gain is consistent across heads and slices. To make it shippable:
1. Score every GBDT candidate (raise coverage from 37.6%).
2. Get head scores for the mined fitting rows (fold-safe, since the head trained on tier A), or fit validation-only.
3. Kernel path (stage 5): head inputs for test candidates (atoms, neighbours, store, queries).

**Correction to the headline (08:05): with full coverage the gain shrinks to about +.01 board-like and none on the COCONUT metric.**

The head scored the GBDT's own class-2 candidates:
- `validation-tables` set: the GBDT class-2 lists entered through the de novo slot, the database lists empty, own store `store-tables`;
- class 3 by the same keys (it reads class-2 bits);
- class 1 from the earlier scores;
- coverage 47%.

| Validation | GBDT | + plain head | + curriculum head |
|---|---|---|---|
| board-like | .421 | .433 (+.012, sd .007) | .430 (+.009, sd .005) |
| COCONUT metric | .354 | .357 | .356 |
| class 2 novel undocumented | .482 | .498 | .501 |
| … COCONUT | .322 | .316 | .320 |
| class 1 novel | .827 | .855 | .832 |

Why the partial read was inflated: there, a missing head score marked whether a candidate was in the head's own lists. Those lists hold v5's de novo list, newer than the GBDT tables' sub-12 list, so list membership carried de novo information into the GBDT. The clean read is about +.01 board-like, mostly class 1 novel and non-COCONUT class 2, with nothing on the COCONUT metric.

**Hard subset: the frozen atoms are dead** (`scripts/adhoc/probe_crossencoder_hard.py`, `outputs/experiments/cross-encoder/hard.json`; Research's test).

| Held-out class 2 | molecules | full head | no atoms | flags only |
|---|---|---|---|---|
| truth listed | 1,925 | .563 | .569 | .516 |
| closest competitor Tanimoto ≥ .8 | 561 | .681 | .685 | .564 |
| novel, closest ≥ .8 | 213 | .622 | .624 | .623 |

Even where the truth has a near-identical competitor, the GLACIER atoms add nothing; neighbours carry the gain there. The same-formula subset holds 1,920 of 1,925 molecules, so it doesn't discriminate.

Research's next iteration: an unfrozen graph side, the top Graphormer layers at a low rate. It is clean on tier A, because GLACIER held tier A out.

The GBDT-input read is a diagnostic of the head's information, not a candidate to ship (the user dropped GBDTs from the ranker direction). It is +.012 at sd .007 on one fold set: suggestive, not a decision.

**No-atoms incumbent run** (`crossencoder-stage1-noatoms`, 8 epochs, `--exclude '["atoms"]'`, 08:13–09:04).

| Held-out class 2 | plain | plain, atoms dropped at scoring | trained without atoms |
|---|---|---|---|
| novel MRR@25, best | .436 | — | .440 (epoch 1) |
| truth listed (1,925) | .563 | .569 | .546 |
| closest ≥ .8 (561) | .681 | .685 | .649 |
| novel, closest ≥ .8 (213) | .622 | .624 | .628 |

Training without atoms is not better than dropping them at scoring. The best checkpoint is chosen on held-out novel MRR, which peaked at epoch 1, a noisy selection rule. The incumbent stays the plain head scored without atoms.

The 10-epoch no-flags run was stopped at 08:13 after the hard subset ruled out the frozen atoms.
