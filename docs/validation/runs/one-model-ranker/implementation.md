# One-model ranker: implementation (milestone 1 code and stage 0)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](../../../data/data-splits.md); the runs here used the old sets. The new sets, the fold-based fit and score, and the shared predicted-peak stores are in [ranker fold-0 sets](../../../ongoing/ranker-fold0.md); the `select`, `validation`, `pin`, `check` and `control` stages named below are gone.

Code for the [one-model ranker design](../../../research/encoder/one-model-ranker-design.md) (sections 1-7; milestone 2 is not built). Written 2026-11-18
without GPU or real data: only `ruff`, `--help` of every script, and CPU runs on synthetic tensors and a tiny synthetic
set (24 molecules, 300 structures: world-first plan, hard lists, batches, forward and backward, rolled queries, step-0
order equal to the Bernoulli order, candidate base scores) ran. Everything that reads the real caches, the joint model,
GLACIER or Lightning is untested. The first cross-encoder's code is replaced in place; it is untracked in git, so its
last state is kept in `outputs/backups/crossencoder-first-2026-11-18.tgz` (the `crossencoder/` package and the old
cross-encoder scripts). The first cross-encoder's [implementation](../cross-encoder-implementation.md) and
[postmortem](../../../research/review/2026-11-17-cross-encoder-postmortem.md) describe that code.

The milestone-1 file list, the review fixes, the tier-A run order with its costs, the tier-A arms (analogues, Multiplex
truths, world head, own reference) and the guesses at the design are in
[implementation history](implementation-history.md).

## Layout

- **Set directory** (joint-free, keyed by molecule and structure): `molecules.parquet`, `test.parquet`, `banned.npz`;
  `reference.npy`, `raw_mz.npy`, `raw_height.npy`, `raw_rank.npy`, `raw_slot.npy`, `raw_class.npy`, `condition_slots.npy`,
  `condition_vector.npy`, `partners.npy`; the registry `structures.parquet` and `fingerprints.npy` (append-only);
  `predicted/` and `predicted-iceberg/` (`pair_rows.npy`, `predicted_mz.npy`, `predicted_height.npy`), copied from the
  shared store (`stores/glacier`, `stores/iceberg`, keyed by structure key x condition class; [ranker fold-0 sets](../../../ongoing/ranker-fold0.md#design)).
- **Pack** `<set>/packs/<name>/` (one per joint model): `probabilities.npy`, `peaks.npy`, `peak_counts.npy`,
  `bit-embedding.npz`, `top_formulas.npy`, `spectral-class{1,2}.parquet`, `fingerprint-class{1,2}.parquet`,
  `novo-masked-<split>.parquet`, `novo-class1-<split>.parquet` (one file per split drawn; `candidates` reads them all) with
  their shards in `novo-shards/`, `pool-shards-<fetched depth>/`, `candidates-class{1,2,3}.parquet`.
- A joint swap is a new pack name (`encode`, `pool`, `novo`, `candidates`) and `predicted` for the structures it adds.

## Settings and defaults

| Setting | Default | Where |
|---|---|---|
| Worlds class 1 / 2 / 3 | .17 / .45 / .38, drawn before the molecule | `store.CLASS_WEIGHTS` |
| Hard list | truth + the 31 best non-special candidates by base score (independent of the truth's score) + all spectral and de novo + random fill to 64 (union if larger) | `store.HARD_LIST`, `HARD_NEAREST`; `--whole-lists` for the control |
| Prior-matched decoy lists | 30% of class-2 lists, when at least 4 decoys are as documented as the truth | `store.MATCHED_SHARE`, `MATCHED_MINIMUM` |
| Prior dropout r | .3 | `--prior-drop` |
| Extra candidate priors | always on: depositor classes and adduct pattern (+.007 on the board, submission 53, .449). Every set needs its `priors` stage before the cache loads, and the kernel needs `--priors`. The prior-tower arm is removed | `crossencoder/priors.py` (`EXTRA_PRIORS`) |
| Family dropout, peak-token dropout | 10% per list, 30% per token | `training.FAMILY_DROP`, `PEAK_DROP` |
| List depth | 250 distinct structures built (the pool search fetches 1.5 x 250 and `candidates` removes duplicates by key), read at `--depth` 100, 200 or 250 | `pool --depth`, `store.OVERFETCH`, `fit --depth` |
| Conditions per molecule | 3 (adduct, instrument class), GLACIER's ten adducts | `store.CONDITIONS` |
| Predicted peaks | 16 strongest at 20 and 40 eV, per condition | `store.PREDICTED_EACH`, `ENERGIES` |
| Raw peaks | up to 4 spectra of 32, the best spectrum of every condition first; each peak carries its condition class (adduct x instrument) | `store.RAW_SPECTRA`, `RAW_PEAKS_EACH`, `raw_class.npy` |
| Match tolerance | .01 Da, against the query's raw peaks of the same condition class as the predicted peak | `store.MATCH_TOLERANCE` |
| Model | width 256, 4 heads, 4 blocks, 2 reader layers, logit = reader (zero-initialised) + a · Bernoulli (a starts at .05) | `model.py` |
| Training | 4 epochs, 3e-4, bf16, token budget 200,000 (now counts the query-memory tokens too, so the same number gives smaller batches than before; stage 0c re-sets it), validation once after the last epoch | `train_crossencoder.py fit` |

`--exclude` takes families from `predicted, flags, encoder, priors, novo`. An excluded family is not loaded or built at all (no predicted-peak tokens, no encoder tokens in the memory, no flag keys, no prior token); `novo` zeroes the three de novo scalars. The run's exclusion is saved in its options and applies to `score`; `score --drop` still masks a family of a model trained with it.

## Class-3 fingerprint ranks (2026-11-24)

`class_three` removed the truth without shifting the fingerprint ranks below it, so 75% of class-3 lists had no rank-0
candidate (none in classes 1 and 2), a shortcut the list-wide reader can use and the test never shows. Ranks below the
truth now move up by one, as `unlabelled_truths` does for spectral ranks. Packs built before this (all of
`one-model-ranker/fold0/*/packs`) carry the gap: rebuild the `candidates` stage before reading class 3 or training on
it. `read_ranker_fold0.py` now drops `massspecgym_train` molecules from its novel rows and board-like read, as
`training.py` does. `eligible_spectra` (`crossencoder/sets.py`) now takes the measured adduct and precursor
(`measured_spectra`), not the training-row correction that gave loose spectra the exact truth mass: lists and the
adduct prior built before this need `build_crossencoder_lists.py` and `fit_adduct_prior.py` rerun.

## Open items

**Status (2026-11-30):** these items were written on 2026-11-18, before any real run. Since then the code ran end to end: tier-A and fold-0 builds and fits ([run logs](INDEX.md)) and the kernel path (`predict_ranker.py`, shipped in every ranker submission since sub 38); the tier-A items (select, bar rows, external groups) belong to sets that the [role-table hold-out](../../../ongoing/ranker-fold0.md) replaced. Read the list as the record of what was unmeasured then; still open work is in the [ranker queue](../../../ongoing/ranker-queue.md).

- **Real-data run.** Nothing past the synthetic checks ran. Expect fixes at the first real build, most likely in
  `encode` (spectral queries inside the joint memory), `candidates` (formula layout of the top-formula hash, the
  structure-source ids of v4's bank) and `predicted` (a structure GLACIER cannot featurize yields a zero row, read as
  an absent family).
- **Bar rows.** `read_ranker_decision` raises unless every one of the 1,620 rows of sub 21 joins a molecule of the
  validation set and the novel counts are 24, 206, 349. The validation set is built from the plain final rows (990
  molecules); the 1,620 rows cover 791 molecules. If rows are missing the filter that separates the two is the open
  question the design flags.
- **Prior-matched decoys beyond the cut** (design §3, second half) is not built: lists with fewer than 4 matched decoys
  train as normal hard lists, and stage 0a counts how many there are.
- **External-truth sets** are scripted (step 9) and unrun. Assumptions: E180's 500 is a seeded draw of the 1,954 molecules
  (no earlier selection of 500 exists in the repository), so only about 15 of them are pool class 3; the natural products
  and the 332 are read as class 2 by exclusion (own structure masked), E180 by its pool class; unlabelled truths (E180)
  have structure -1, are their own rolled partner, and the rolled read there equals the own read; no molecule of an
  external set has a class-1 draw, though one with bank spectra for its structure still gets a class-1 list that is never read.
- **Tier A and the external groups.** `Select` does not exclude the structures of the natural-product replay, the 332 and
  the E180 replay from tier A (the design's §3 asks for it); `external --tier-a` counts the overlap by metric key. Not
  fixed here.
- **Class-1 de novo as banned rows out of the kNN prior (open question for Research).** The class-1 draw removes the rows
  of `banned.npz` from the encoder's prior while the truth's other spectra stay; kept as built. Whether the draw matches
  what inference sees for a structure with a reference is not settled.
- **Class 3 repeats found truths** (review bug 7) stays as the design chose it.
- **The new attention block is unmeasured.** Its mask is (molecules, 1, candidates x stream, 385) booleans a forward;
  memory and speed need stage 0c, and `--tokens` needs re-setting because the budget now counts memory tokens.
- **Validation is one read.** A crashed run has no read; the last checkpoint is written only at the end.
- **Reuse of the comparator store** (620,858 structures) for predicted peaks is not wired. The ranker's own stores are shared across sets since 2026-11-20 ([ranker fold-0 sets](../../../ongoing/ranker-fold0.md#design)).
- **Kernel path written** (`scripts/pipeline/predict_ranker.py`, 2026-11-18). It replaces predict.py's retrieval, scorer, GLACIER rerank and union. A CPU smoke check on 8 visible-test molecules with a random ranker wrote a valid submission in 3 min 10 s, with a peak RSS of 16.7 GB. The pseudo-hidden run, the GPU paths on T4 and the `--member-names` branch are not yet run. Debt: a pipeline script imports `scripts.adhoc.build_crossencoder_caches` (the stage classes) and, through it, `mine_coconut_class2`; these belong in `src` once the path is kept. **Milestone 2** is not started.
- `inference/retrieval.py` and `pipeline.py` are untouched (the shipped kernel path); `BernoulliCut` plugs into
  `PoolIndex` in their place.
- Spectral lists come from `joint.model.encoder.memory` of the kernel dataset folder (`joint.pt` plus bank memory), not from
  `v4bits/as-finetune.ckpt`.

## Training speed-ups from past work (2026-11-18)

These were chosen from a read of past speed work. Applied:

- **Whole loss compiled** with `dynamic=True` and `runs.configure_compiler()` (`training.step_loss`), as the other loops do. The profiler uses the same function. Bit noise (`Ranker.with_noise`) now runs eagerly before the compiled loss, because `noised_bits` crashed under compile on 2026-11-15.
- **Last block on the readout token only.** Its self-attention queries, cross-attention and feed-forward are cut to token 0, and the other tokens serve only as keys and values. This is the MIST last-layer trick, and the output is the same up to rounding.
- **`model.fourier` range-reduced in float64, trig in float32**, as in `modeling/peaks.encode_mz` (the GeMS fix, 42.6 to 36.6 ms a step).
- **Checks:** Fourier and the readout-only block both match the old code to within 7e-7. On the synthetic batch with bit noise .3, compiled ran as one graph at 197 ms a step against 226 ms eager, with peak memory 8.2 GB against 9.2 GB (`profile-synthetic-gpu{,-compiled}.json`). Recompiles on real batches are unmeasured.

Not applied:
- Packed varlen attention of the stream, because varlen runs without dropout and the stream's padding share is unmeasured.
- `expandable_segments` is already set in every launch script.

Open compile risks:
- One-molecule tail batches.
- The boolean cross mask probably forces the memory-efficient kernel, whose backward took 3x its forward in a past profile.
