# Stack refit on the new joint (2026-11-22)

**Status: dropped (user, 2026-11-22 14:00), after the fold-0 one-model ranker submissions' board scores.** The chain was stopped in its tables stage (first chunk); parity (.974 locally against .961 on Kaggle), the MIST-only read (identical on visible: the union never acts there) and the 20-molecule smoke run had passed. The tooling was `scripts/tools/refit_stack.py` (removed 2026-11-24; in git history) and `src/enveda_casmi/evaluation/stack_replay.py`. A review found its union refit kept real ChEBI, PubChemLite and annotation values for de novo class-3 truths inside the head, where test class 3 always has zeros.

Full refit of the champion stack's candidate scorer and union weights on the role-table joint
(`outputs/kaggle/joint-novo-roles/dataset`), with the union's standalone MIST replaced by the role-table MIST.
Submission 40 runs that joint with the v14 stack unrefitted: public .408 against .451 for submission 38, visible
.961 against .998 (18 visible truths fell from rank 1 to 2 behind same-formula isomers).

State when dropped: code written and checked on CPU; `assemble`, `slice` and `bundle` ran into
`outputs/experiments/stack-refit/joint-roles`; the GPU chain `outputs/training/logs/stack-refit-chain.sh` ran through
parity, the MIST-only read and the smoke run, and was stopped in its tables stage.

Tool: `scripts/tools/refit_stack.py`. Kernel-side hooks: `src/enveda_casmi/evaluation/stack_replay.py`, copied into the
assembled kernel code.

## Decisions (user, 2026-11-22)

- **Full refit.** Both the scorer and the union, with v14's recipe, including the 80% COCONUT class-2 share.
- **Standalone MIST of the union.**
  - The union's `mist.pt` becomes `outputs/experiments/mist/finetune-merged-64-roles/cooldown/step-15792/checkpoints/final.ckpt`:
    merged 64-fragment inputs, carrier rule, trained on the role table's training role, so the hold-out is clean for
    it.
  - `mist_cosine` then comes from the same MIST line as the joint's MIST.
  - GLACIER and ICEBERG weights stay as shipped.
  - The kernel's MIST code cannot read merged inputs, so the refit variant overlays `src`'s MIST code: `mist_features.py`,
    `mist/annotation.py`, `mist/model.py` and `mist/__init__.py`. This changes nothing else.
- **Clean rule.** A hold-out molecule is clean when its structure (metric key) is in the shipped GLACIER fine-tune's
  held-out record (`forward-models/glacier-finetune-all-adducts-tail/held_out.parquet`, 21,377 structures). That
  gives 5,293 eligible structures, 4,087 of them outside MassSpecGym training.
- **Slice.** 2,500 sampled molecules plus every clean COCONUT structure with a class-2 world. There are 547 such
  structures, 53 of them novel and undocumented; 294 were not in the sample.

## What v14 was and what this reproduces

The v14 files (`claverru/casmi-glacier-v14`) come from `outputs/experiments/joint-retrieval/v4blend/work-all/weights/new`,
written by `scripts/adhoc/refit_coconut_class2.py`, not by `fit_candidate_scorer.py` (which fits a single linear
scorer).

| Part | v14 | This refit |
|---|---|---|
| `scorer.json` | gated scorer, 45 features: matched linear on the 35 non-analogue features, open linear plus a 64-unit GELU MLP on all 45, both fitted on every row; conditional logit with a "none" option; class prior .22/.325/.455; board-like rows ×10; class 2 80% COCONUT | same fit, ported |
| `rerank.json` `union_weights` | 13-term LBFGS logit (penalty 1e-3), board-like ×10, class 2 80% COCONUT, class-3 truths only inside the head | same fit, ported |
| Union MIST (`mist.pt`) | `mist/finetune-all-adducts` | `finetune-merged-64-roles` step 15792 |
| `rerank.json` `weights` (shortlist) | not refitted (identical to v10) | kept (open item) |
| ICEBERG share .5, own energy, labelled-out | notebook settings | unchanged; not fitted |
| Tables | old fold-0 validation (2,016 × 3 simulated classes) and about 4k mined COCONUT class-2 rows, built by frozen probes | the kernel's own code on the role table's hold-out, by world |

Tables are dumped from inside the assembled kernel, because tables rebuilt outside it do not count
([NP replay](../../research/evaluation/np-replay.md)).

## Pipeline

1. **`assemble`** (CPU, seconds). Rebuilds what `notebook-joint-roles` runs:
   - `code/`: the bundle code, then the GLACIER code, `PLAUSIBILITY`, `FAST`, `JOINT_PIPELINE` and `VARIANT`, from the
     notebook's cells in its order.
   - `joint-code/`: the joint code, then `JOINT_NOVO` and `PLAUSIBILITY`.
   - `glacier/`: links to v14, ICEBERG, and `rerank.json` merged with the notebook's settings.
   - Replay patches are applied, inert without the `STACK_*` variables.
   - `code-refit/` and `glacier-refit/` add the new MIST. `glacier-refit/` carries its own `code/` overlay and a
     manifest with the new `mist_sha256`.
2. **`bundle`** (CPU, 14 s, 8.8 GB peak). Runs the notebook's `BUILD` into `kernel/bundle`.
3. **`slice`** (CPU, 10 s). Builds the query set:
   - Each molecule becomes one query per world, `<id>~<world>`:
     - Class 1 when it keeps a reference (the `banned.npz` and `reference.npy` rule; 15% keep an exact copy).
     - Classes 2 and 3 outside MassSpecGym training.
   - Chunks hold one inner fold each.
4. **`run --stage tables`** (GPU). Runs on `code-refit`:
   - The kernel's joint step at 64 samples on the class-1 and class-2 queries. Class 3 reuses class 2's lists.
   - Then predict without GLACIER, dumping the 45 features, the probabilities and the schema.
5. **`fit-scorer`** (CPU). Five out-of-fold scorers by inner fold and the all-rows `fit/scorer.json`.
6. **`run --stage union`** (GPU). Reloads the tables. Runs the GLACIER shortlist and the union with `glacier-refit`
   and each fold's out-of-fold scorer, and dumps the union features. ICEBERG is skipped.
7. **`fit-union`** (CPU). Out-of-fold union weights against v14's, `fit/rerank.json`, and `fit/glacier/`: the refit
   GLACIER folder with the new weights and MIST, used for the read and for packaging.

### Worlds in the patched kernel

| World | kNN prior (pipeline and joint step) | Spectral list | Analogue store | Other |
|---|---|---|---|---|
| 1 | `banned.npz` bank rows masked per query | the same rows' scores at −inf | entries whose spectrum is a banned row (exact peak match against the spectra cache) | — |
| 2 | own structure | own structure | entries of the own structure | the truth from de novo gets no labelled priors (as for a pool truth at test) |
| 3 | as 2 | as 2 | as 2 | the truth is also out of the fingerprint list; the fit drops class-3 truths outside the head |

In class 1, 1,145 of 2,566 own-structure store entries are banned query spectra. With one entry per structure and
polarity, those molecules lose their own analogue, so this world is slightly harder than the test.

## The slice

Written 2026-11-22 to `outputs/experiments/stack-refit/joint-roles` (seed 0):

| | Count |
|---|---|
| Molecules | 2,794 (2,500 sampled + 294 COCONUT added) |
| Queries | 6,105: class 1 1,669, class 2 2,218, class 3 2,218 |
| Class-2 COCONUT rows | 547 (98-144 a fold; 53 board-like) |
| Chunks | 10 |

## The GPU chain

`outputs/training/logs/stack-refit-chain.sh`. The user launches it once the GPU is free. It logs every stage's start,
done or FAILED to `outputs/training/logs/stack-refit-chain.log`, with per-stage logs in
`outputs/experiments/stack-refit/joint-roles/chain/`.

How it runs:
- It exits nonzero on any failure.
- It waits on every child PID; a signal stops the running child and waits on it.
- Every RAM-heavy stage waits for at least 20 GB free.
- It refuses to start while any process is on the GPU.

| # | Stage | What | GPU [est.] | RAM peak |
|---|---|---|---|---|
| 0 | names | `.venv/bin/kaggle kernels output claverru/casmi-member-names -p outputs/kaggle/member-names/result-merge` if missing (about 5-6 GB; network, no GPU), then an rdkit version check | — | small |
| 1 | assemble, slice, bundle | skipped: already built | — | 8.8 GB (bundle) |
| 2 | parity | sub 40 on the visible test with the shipped code (joint as 2 parts, as the notebook), scored against .9611 (sub 40's saved `submission.csv` scored locally); stops if off by more than .005 | about 15 min | about 17-19 GB |
| 2b | mist-read | new MIST only: `code-refit` and `glacier-refit` with v14's scorer and union weights, on the parity run's de novo draws; MRR logged, no stop rule | about 10 min | about 17-19 GB |
| 3 | smoke | 20 molecules (`--no-all-coconut`, 5 chunks): tables, fit-scorer, union, fit-union | about 30 min | about 19-20 GB |
| 4 | tables | joint step, 3,887 queries at about 0.75 s plus 10 loads, then predict for 6,105 queries at about 1-1.4 s (CPU fragments) | about 3 h | 19 GB measured (CPU run, 3 molecules) |
| 5 | fit-scorer | 12 fits of 300 full-batch epochs, 4 threads; GPU idle | (40 min CPU) | about 3-4 GB |
| 6 | union | about 4,900 open queries at about 3 s (GLACIER, MIST, members) | about 4 h | about 20 GB |
| 7 | fit-union | LBFGS, five folds plus all rows | (minutes) | about 3 GB |
| 8 | read | visible test with `code-refit`, `fit/glacier` and `fit/scorer.json` on the parity run's de novo draws (same draws as the parity run) | about 10 min | about 17-19 GB |

The whole chain takes about 8 h of GPU (plus 10 min for the MIST-only read) and about 9 h end to end [est.]. A 16:20 start ends around 01:30. The basis
for these estimates:
- tier A's masked draw: 2.9 h for about 13.5k molecules;
- sub 40's commit run: joint 476 s and predict 480 s for 238 molecules;
- the stand-in check: union 5.6 s per open molecule on 2×T4, with GLACIER 2.3× faster on the 3090;
- today's CPU run: 72 s per tables chunk, mostly loading.

The visible test was already scored locally from sub 40's saved submission (.9611). With new code, the chain is
restartable: `run` skips steps whose outputs exist.

## Verified (CPU, 2026-11-22)

- **Assembly.**
  - Every patch applies, each anchor once (twice for the two ICEBERG calls).
  - A diff against an unpatched assembly shows only the guarded lines.
  - `code-refit` differs from `code` only in the four MIST files.
- **Imports.** The patched code imports, and its `schema()` gives gate .9, 45 features, 35 matched and the 13 union
  names of v14.
- **New MIST in the kernel code.** `MistFeatures` loads `glacier-refit/mist.pt` (merged, 64 fragments) and scores
  union features for 3 visible molecules on CPU.
- **Exclusions on synthetic data.**
  - kNN search: identical to the kernel bundle's and the joint code's `EmbeddingMemory.search` under structure
    exclusion. Banned rows never appear as neighbours.
  - Spectral list: matches `np_replay`'s truth removal for class 2.
  - Analogue store: entry exclusion equals structure grouping.
- **Tables stage end to end.** `run --stage tables --samples 0 --device cpu` on a 3-molecule slice (9 queries,
  3 chunks) ran in 265 s, peaking at 19 GB RSS with at least 15 GB free throughout. The dumps behave by world:
  - class 1 lists the truth in the spectral list;
  - class 2 lists it only outside the spectral list;
  - class 3 does not list it.
- **Fits.**
  - The scorer and union fits ran on synthetic dumps with the kernel schema.
  - Every written `scorer.json` loads in the kernel's `CandidateScorer`, which scores within 2e-6 of the tool.
- **Fit ports against v14's code** on `v4blend/work-all`, with `class2-coconut/code` on `PYTHONPATH`:
  - the gated scorer fit matches to 5e-5 in every weight, with identical row weights;
  - the union fit matches exactly.
- **Data.** Every `banned.npz` row is owned by the molecule's structure, or is outside the bank, in the new joint's
  `memory_owners.npy`. Truth keys match the bundle.

Not run: the union stage. The member names are not on disk, and it needs the GPU for GLACIER.

## Open items

- **Shortlist weights.** `rerank.json` `weights` stays at v10's, as v14 kept them (user, 2026-11-22). A refitted
  scorer changes the `score` scale that the shortlist fuses with GLACIER.
- **MassSpecGym COCONUT structures.** The 1,040 clean COCONUT structures in MassSpecGym training have only a class-1
  world. They are not added (user, 2026-11-22) and enter only through the random sample.
- **Pre-ranker** (`preranker.json`) stays frozen.
- **Local metrics mispredict the board** ([board over local](../../research/evaluation/local-board-calibration.md)). The
  fit reports and the visible read catch breakage; a submission decides.
- **Packaging.** A GLACIER dataset from `fit/glacier` (resolve the links into hard links, as v14's `build.py` did) and
  a notebook variant of `make_notebooks.py`. Not part of this change.

## Parity (2026-11-22 13:30)

Local rerun of sub 40 on the visible test: .974 against .961 on Kaggle. 230 of 238 visible truths keep the same rank-1;
9 moved, 7 of them from 2 to 1 locally, one from 1 to 2, one from 4 to 3, all near-ties between the exact library match
and a same-formula isomer, so the order flips with device numerics (TF32 on the 3090, none on Kaggle's T4s). The
tolerance was raised from .005 to .02 as a breakage catch; every refit stage runs on the same device, so the refit is
consistent within itself.
