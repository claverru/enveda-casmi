# Natural-product replay: the check before a submission

Adopted 2026-11-17 as a regression check: every kernel goes through this replay against the current best kernel
before it is proposed for a submission. It was the first local read to put submission 16 above 18, as the board did;
the validation tables and the [E180 replay](timstof-eval-set/e180-replay.md#e180-replay-set) both ranked sub 18 higher. It does
not order the board in general: sub 17 comes last here and second on the board
([diagnosis](../../validation/submissions/sub18-diagnosis.md#replay-of-submissions-15-18-and-joint-encoder-retrieval-variants-1216)).

| | sub 15 | sub 16 | sub 17 | sub 18 | sub 19 |
|---|---|---|---|---|---|
| board ↑ | .389 | .409 | .398 | .373 | .431 |
| natural-product replay ↑ | .930 | .933 | .852 | .879 | .903 |
| held-out timsTOF, all 332 ↑ | — | .777 | — | .789 | .788 |
| E180 class 2 ↑ | — | .152 | — | .181 | — |

Sub 19 is its second miss: below sub 16 here, +.022 above it on the board. Its replay numbers are not like-for-like
with subs 15-18. They come from the 60 natural products of `timstof-heldout` (the 59 plus one), run on the judged-fit
twin kernel (sub 18's code, weights fitted without the 332), not the shipped one. No local set has ordered all of 16, 17, 18
and 19 correctly; read it as one signal among several, not a gate.

So a kernel that loses natural products here is suspect, and needs a reason to expect gains elsewhere (class 1,
class 3, non-natural-product class 2) before it is submitted. A kernel level with the incumbent here is not shown to be
better on the board.

## What it runs

- **Set:** `data/prepared/np-replay`, the 59 fold-0 `enveda-np-examples` molecules of the
  [timsTOF set](timstof-eval-set/INDEX.md): timsTOF natural products held out of the fold-0 checkpoints.
- **Class 2 by exclusion:** the kernel's bank holds these molecules' own spectra. The tool patches a copy of each
  kernel's predict code (`TRUTH_EXCLUDE`) so each molecule's own structure is excluded:
  - from the kNN prior;
  - from the spectral list;
  - from the analogue store, by grouping the store by structure.

  The truth stays reachable through the fingerprint list and the pool, as for a hidden class-2 molecule. The joint
  step runs with `--exclude-truths`.
- **Exact kernels:** `code` is the kernel's assembled predict code. The commit run saves it as
  `outputs/kaggle/<notebook>/result/code`. Feature tables rebuilt outside the kernel do not count; that mismatch is
  what sub 18 shipped on.

## How to run it

```bash
uv run --locked python -m scripts.tools.np_replay run --kernels kernels.json --output outputs/experiments/np-replay/<name>
```

`kernels.json` is a list; the first entry is the reference:

```json
[{"name": "sub16",
  "code": "outputs/kaggle/submission-gate-512-joint-v4-coconut/result/code",
  "bundle": "outputs/bundles/gate-512-b3-gated-full",
  "glacier": "outputs/kaggle/glacier-rerank-v10/dataset",
  "scorer": "outputs/kaggle/glacier-rerank-v10/dataset/scorer.json",
  "joint": "outputs/kaggle/joint-novo-v4/dataset",
  "joint_script": "outputs/experiments/joint-retrieval/kernel/scripts/pipeline/joint_novo.py"}]
```

It writes `report.json`, with MRR@25, top-1 and the molecules each kernel wins or loses against the first, plus
`reciprocal-ranks.parquet`. Joint steps shared by several kernels run once.

Predicts run two at a time, each started only with 20 GB free. Each predict holds about 7 GB, and its fragment step
spawns workers of up to 5 GB each. Three at once without a fragment cache ran out of memory on 2026-11-17. On the
RTX 3090, with 39 GB of RAM, five kernels took about 15 minutes.

## Reading it

- **Read the order and the molecules won or lost, not the gap sizes.** There are 59 molecules, and the set is easy:
  sub 16 scores .933 here against about .49 on the board's class 2.
- **The scorers are in-sample here.** Every candidate scorer since `gate-scorer` was fitted on the fold-0
  validation tables, which include these molecules
  ([caveat](timstof-eval-set/set-and-results.md#caveats-found-2026-11-11-evening)). Kernels whose ranker was fitted on other
  tables are compared under the same bias, not without it.
- **It tests natural-product class 2 only.** Keep the visible test as the rank-1 check and the
  [board-like metric](board-like-metric.md) for model work.
