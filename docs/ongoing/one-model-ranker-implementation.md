# One-model ranker: implementation (milestone 1 code and stage 0)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](data-splits.md); the runs here used the old sets.

Code for the [one-model ranker design](one-model-ranker.md) (sections 1-7; milestone 2 is not built). Written 2026-11-18
without GPU or real data: only `ruff`, `--help` of every script, and CPU runs on synthetic tensors and a tiny synthetic
set (24 molecules, 300 structures: world-first plan, hard lists, batches, forward and backward, rolled queries, step-0
order equal to the Bernoulli order, candidate base scores) ran. Everything that reads the real caches, the joint model,
GLACIER or Lightning is untested. The first cross-encoder's code is replaced in place; it is untracked in git, so its
last state is kept in `outputs/backups/crossencoder-first-2026-11-18.tgz` (the `crossencoder/` package and the old
cross-encoder scripts). The first cross-encoder's [implementation](../validation/runs/cross-encoder-implementation.md) and
[postmortem](../research/review/2026-11-17-cross-encoder-postmortem.md) describe that code.

## Files changed

| File | Change |
|---|---|
| `src/enveda_casmi/crossencoder/store.py` | Rewritten: constants, file layout (set, pack, predicted store), `Lists` (depth cut, scalar matrix, base scores) and `Cache` readers |
| `.../model.py` | Rewritten: `Ranker` (candidate stream of readout, scalar token and predicted-peak tokens; query memory of raw peaks, encoder tokens, condition token and flagged bit tokens; 4 blocks; 2-layer list reader; Bernoulli output term); `Attention` and `Block` kept |
| `.../batches.py` | Rewritten: world-first `training_plan` with realised shares, hard lists, prior-matched decoy lists, token-budget batching on predicted-peak tokens, `ListBatches` with rolled query |
| `.../training.py` | `RankerModule` on the new batch; family exclusion by name; per-epoch world shares logged; three held-out worlds as validation sets |
| `.../candidates.py` | Extendable `Registry` (loaded and saved, so ids survive a joint swap; mass, database members), list scalars, class-3 truth without priors or bank flag, Bernoulli base score, neighbour Tanimoto |
| `.../peaks.py` | New: raw peak tokens and conditions per molecule, GLACIER predicted-peak store (chunks, restartable, assembled) |
| `.../lists.py` | New: spectral lists with the world's exclusions, pool lists cut by the plain Bernoulli score (`BernoulliCut`) |
| `.../queries.py` | `blended_bits` returns `Encoded` (adds the spectral-search queries); neighbour spectrum store removed |
| `.../metrics.py` | `board_like` moved here (the metric survives `fusion.py`) |
| `.../bits.py` | `load_bits` reads the pack's probabilities |
| `.../atoms.py`, `neighbours.py`, `fusion.py` | Deleted |
| `scripts/adhoc/build_crossencoder_caches.py` | Rewritten: stages `set`, `encode`, `pool`, `names`, `candidates`, `predicted`; `candidates` takes `--members` and `--member-names` (stored names read in place of decoding the pool rows); the pool masses run on the stage's device |
| `scripts/pipeline/predict_ranker.py` | New: the kernel path. The test molecules become a truth-less set and run the training stages for the class-2 world (Encode, Pool, Candidates, GLACIER peaks), with the base's `joint_novo.py` lists (64 samples, top 25 by count) as the de novo draw; the ranker's top 25 go into `submission.csv`. Hand-off: `outputs/kaggle/ranker-inference/HANDOFF.md` |
| `scripts/adhoc/build_crossencoder_lists.py` | Stages `encode`, `lists`, `windows` removed (they used the gate bundle's encoder and pre-ranker); `select`, `banned` kept |
| `scripts/adhoc/build_crossencoder_sets.py` | `check` reads `reference.npy` |
| `scripts/adhoc/sample_crossencoder_novo.py` | `--world masked` or `class1`, every molecule, into the pack |
| `scripts/adhoc/train_crossencoder.py` | `fit` and `score` on the new model; `--prior-drop`, `--depth`, `--whole-lists`, `--exclude`; `roll`, `init`, `store` removed |
| `scripts/adhoc/profile_crossencoder.py` | New synthetic and real batches, `--device cpu` for shape checks |
| `scripts/adhoc/read_ranker_lists.py`, `measure_glacier_rate.py`, `read_ranker_decision.py` | New: stage 0a, stage 0b, the decision read |
| `scripts/adhoc/calibrate_crossencoder_bit_noise.py`, `check_crossencoder_bit_flags.py` | `--pack` added |
| `scripts/adhoc/fit_crossencoder_fusion.py`, `probe_crossencoder_seen.py` | Deleted (fusion and atom tokens are gone) |
| `scripts/adhoc/build_crossencoder_sets.py` | `external` stage added: set directories of the three external-truth groups |
| `scripts/adhoc/INDEX.md` | Rows updated |

`compare_crossencoder_reference.py` and `probe_gbdt_crossencoder.py` already failed to import (`inference.ranking.GATE`)
before this change and are untouched.

## Review fixes (2026-11-18)

Fixes to the first implementation after its review. Checked on CPU only: imports and `--help` of every script, a synthetic
24-molecule set (300 structures; hard lists, batches, forward and backward with every family exclusion, rolled queries),
the old and new cross-attention block on random weights (largest difference 5e-7 in eval mode), `peak_matches` and
`query_arrays` on small hand-made inputs, the pool shards and the list dedupe on mocks, the decision read and `compare`
on fabricated scores, and the `external` stage on the three real replay sets (with `nearest_other` stubbed). Nothing
ran on the real caches or the GPU; memory and speed of the new block are unmeasured (stage 0c).

| Finding | Fix |
|---|---|
| Decision read crash | The rows' String `molecule` column is dropped before the (structure, library) join; counts 24 / 206 / 349 kept (the real `rows.parquet` passes the assertion). The read also took `board_like` from `metrics.py` at the training world weights .17 / .45 / .38, which gives .4377 for sub 21 against the .420 bar; it now uses the board class weights .22 / .325 / .455 (`evaluation.metrics.board_like_mrr`) and sub 21 reads .4204. |
| Match bit ignored adduct and spectrum | Each raw peak stores its condition class (`raw_class.npy`, adduct x instrument); a predicted peak matches only raw peaks of its own condition class; the up to four query spectra are the best spectrum of each condition (by peak count) first, then the strongest others. Rolled queries match the partner's peaks of the molecule's own classes. |
| Hard lists centred on the truth | The 31 (and, in matched lists, the 63) are the top candidates by base score, whatever the truth's score. |
| Rolled read half rolled | The ten list scalars (in-list flags, scores, reciprocal ranks of the spectral, fingerprint and de novo lists, de novo share, mass error, formula match, neighbour) are zeroed in the rolled pass: all are derived from the query. The review named eight of them; fingerprint rank and mass error are zeroed too because the query decides them. |
| Depth counted duplicates | The pool search fetches 1.5 x depth (`store.OVERFETCH`); `candidates` gives each distinct structure key one fingerprint rank, in list order, and stops at 250 distinct. `inference/retrieval.py` is unchanged. |
| Ranks beyond depth | `fingerprint_reciprocal` is 0 for a rank at or beyond the read depth. |
| Validation every epoch | Once, after the last epoch (`val_check_interval` removed); the world shares of every epoch are logged then as `train/share_<class>_epoch<n>`. |
| Shared memory copied per candidate | Per block, the keys and values of the 257 shared memory tokens and the 64 top bits (each with flag 0 and flag 1, 128 keys) are computed once per molecule; each candidate masks the keys of the flag it does not have. One softmax over the same key set as before, so it is the same function (not two softmaxes), and no per-candidate copy. `stream_tokens` adds the memory tokens of each molecule, so the same `--tokens` now gives smaller batches. |
| Excluded families computed | `Ranker(exclude)`, `Cache(exclude)` and the batches skip the family altogether; token budget and plan shapes follow. |
| Pool stage | One pass per 256 molecules in mass order, both worlds' probabilities as 512 queries (equal masses sit together after the mass sort, so a candidate is decoded once); shards in `pool-shards-<depth>/` that a restart skips; the world files are assembled from them. Scoring runs on the GPU (`--device cuda`, the default); the fingerprint decoding stays on CPU. On validation, 71 s against 201 s on CPU. The lists match the CPU ones as sets on 987 of 990 molecules per world (99.999% of ids); about 580 differ only in order, probably among candidates with identical fingerprints. |
| Candidates stage | Nearly all its time went to RDKit: pool rows decoded to SMILES and keys (canonical tautomer) on 3 workers, once per world and again on every rerun, and the de novo SMILES parsed one by one in the main process. Now the pool rows of both worlds are decoded once into `<set>/pool-names-<pool>-<retrieval>.parquet` (only rows not in it are decoded, so a joint swap or rerun reuses it), the de novo SMILES of both worlds are parsed once in a process pool, and `--workers` defaults to 12 (each worker adds 100-170 MB of private memory). Validation: 513 s on the first build (316,109 pool names decoded; the candidate loops take 9 s), against more than 1,281 s on the old code. The old code also crashed at the registry save: `fill_null(0.0)` on the boolean member columns, now cast first. |
| GLACIER rate (stage 0b) | On validation (20,000 pairs, RTX 3090, Ryzen 9 9950X3D): 604 pairs/s at batch 64 and 621 at 256 with 8 featurization workers, and 545 with 16. This is the fast estimate, so tier A takes about 1.5 h; the chain uses batch 256 (`glacier-rate-*.json`). |
| Sample batch | `sample_crossencoder_novo --sample-batch`: 1,024 took 236 s on validation's heaviest chunk against 229 s at the joint's 512, and 2,048 crashed at 24 GB. The GPU is saturated; 512 stays. |
| De novo draw | Shards of 128 molecules (`--chunk`, boundaries fixed on the split's list, seeded per chunk), skipped on restart; one output file per world and split. The encoder pass runs per chunk and no longer computes the spectral queries. |
| Duplicate work | `Cache` is passed into `RankerModule`; `Lists.frame` removed. |
| Spectral queries once per molecule (optional) | `Encode`'s second world reuses the first world's backbone queries (no third backbone pass); MIST and the formula lists depend on the world's kNN prior and are not shared. |
| External-truth sets | `build_crossencoder_sets.py external` and `train_crossencoder.py compare`, commands in step 9 of the run order. |

## Layout

- **Set directory** (joint-free, keyed by molecule and structure): `molecules.parquet`, `test.parquet`, `banned.npz`;
  `reference.npy`, `raw_mz.npy`, `raw_height.npy`, `raw_rank.npy`, `raw_slot.npy`, `raw_class.npy`, `condition_slots.npy`,
  `condition_vector.npy`, `partners.npy`; the registry `structures.parquet` and `fingerprints.npy` (append-only);
  `predicted/` (`pair_rows.npy`, `predicted_mz.npy`, `predicted_height.npy`, chunks).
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
| Family dropout, peak-token dropout | 10% per list, 30% per token | `training.FAMILY_DROP`, `PEAK_DROP` |
| List depth | 250 distinct structures built (the pool search fetches 1.5 x 250 and `candidates` removes duplicates by key), read at `--depth` 100, 200 or 250 | `pool --depth`, `store.OVERFETCH`, `fit --depth` |
| Conditions per molecule | 3 (adduct, instrument class), GLACIER's ten adducts | `store.CONDITIONS` |
| Predicted peaks | 16 strongest at 20 and 40 eV, per condition | `store.PREDICTED_EACH`, `ENERGIES` |
| Raw peaks | up to 4 spectra of 32, the best spectrum of every condition first; each peak carries its condition class (adduct x instrument) | `store.RAW_SPECTRA`, `RAW_PEAKS_EACH`, `raw_class.npy` |
| Match tolerance | .01 Da, against the query's raw peaks of the same condition class as the predicted peak | `store.MATCH_TOLERANCE` |
| Model | width 256, 4 heads, 4 blocks, 2 reader layers, logit = reader (zero-initialised) + a · Bernoulli (a starts at .05) | `model.py` |
| Training | 4 epochs, 3e-4, bf16, token budget 200,000 (now counts the query-memory tokens too, so the same number gives smaller batches than before; stage 0c re-sets it), validation once after the last epoch | `train_crossencoder.py fit` |

`--exclude` takes families from `predicted, flags, encoder, priors, novo`. An excluded family is not loaded or built at all (no predicted-peak tokens, no encoder tokens in the memory, no flag keys, no prior token); `novo` zeroes the three de novo scalars. The run's exclusion is saved in its options and applies to `score`; `score --drop` still masks a family of a model trained with it.

## Run order and cost

`X=outputs/experiments/one-model-ranker`, `J=outputs/kaggle/joint-novo-v4/dataset`, `P="uv run --locked python -m scripts.adhoc"`,
`G=outputs/experiments/forward-models`. Costs are the design's estimates ([iteration loop](one-model-ranker.md#6-iteration-loop)).
The GPU is the user's to schedule; none of this has run.

1. **Sets** (CPU, minutes). Reuse the molecules of the first cross-encoder's sets and rebuild the banned rows on v4's bank:
   ```
   OLD=outputs/experiments/cross-encoder; mkdir -p $X/tier-a $X/validation
   cp $OLD/tier-a/{molecules.parquet,test.parquet} $X/tier-a/
   cp $OLD/validation/{molecules.parquet,test.parquet} $X/validation/
   $P.build_crossencoder_lists banned --output $X/tier-a --joint $J
   $P.build_crossencoder_lists banned --output $X/validation --joint $J --exact-share 0
   $P.build_crossencoder_sets pin --output $X/validation --joint $J
   ```
2. **Stage 0a** (CPU, once the per-set stages of step 3 have run for a pack): `$P.read_ranker_lists --sets '["'$X'/tier-a","'$X'/validation"]' --pack v4 --output $X/stage0-lists.json`.
3. **Per set** (`S` = `$X/tier-a` then `$X/validation`; pack `v4`):
   ```
   $P.build_crossencoder_caches set --output $S --joint $J                       # CPU, minutes
   $P.build_crossencoder_caches encode --output $S --pack v4 --joint $J          # GPU, 15 min tier A
   $P.build_crossencoder_caches pool --output $S --pack v4                       # GPU scoring, depth 250 (validation 71 s)
   $P.sample_crossencoder_novo --output $S --pack v4 --joint $J --world masked   # GPU, about 2.9 h tier A; shards of 128 molecules, restartable
   $P.sample_crossencoder_novo --output $S --pack v4 --joint $J --world class1   # GPU, about 1.3 h tier A
   $P.build_crossencoder_caches candidates --output $S --pack v4                 # CPU, 12 workers; pool names cached in the set
   $P.build_crossencoder_caches predicted --output $S --packs '["v4"]' \
     --released $G/weights/glacier-msg/best.ckpt \
     --checkpoint $G/glacier-finetune-all-adducts-tail/checkpoints/final.ckpt --batch 256   # GPU, about 1.5 h tier A at 621 pairs/s
   ```
   Validation and replays are under 40 minutes for the predicted peaks. The first build is about a day, 6-12 h of it GPU.
4. **Stage 0b** (GPU, minutes): `$P.measure_glacier_rate --root $X/tier-a --released ... --checkpoint ... --output $X/glacier-rate.json`.
5. **Stage 0c**: `$P.profile_crossencoder --device cpu --output $X/profile-synthetic.json` (shape check), then on the GPU
   `--output $X/profile-synthetic-gpu.json` and `--root $X/tier-a --pack v4 --output $X/profile-real.json` (add `--compile`
   for the compile read). Apply every speed-up before the first run.
6. **Optional gap reads**: `check_crossencoder_bit_flags` and `calibrate_crossencoder_bit_noise` with `--pack v4`.
7. **Trainings** (about 20-25 min each plus about 1 min a scored set), each `$P.train_crossencoder fit --root $X/tier-a --pack v4 --output $X/runs/<name>`:
   - `control`: `--exclude '["predicted","priors","novo"]' --prior-drop 0`
   - `control-priors`: `--exclude '["predicted","novo"]'`
   - `full`: defaults
   - `prior-0`, `prior-15`, `prior-50`: `--prior-drop 0`, `.15`, `.5`
   - `whole-lists`: `--whole-lists`
8. **Decision read** (per run, GPU 1 min then CPU):
   ```
   $P.train_crossencoder score --root $X/validation --pack v4 --split validation \
     --checkpoint $X/runs/full/checkpoints/last.ckpt --output $X/runs/full/scores-validation.parquet
   $P.read_ranker_decision --scores $X/runs/full/scores-validation.parquet --validation $X/validation \
     --output $X/runs/full/decision.json
   ```
   Held-out reads: `score --split heldout` on the tier A set.
9. **External truths for the prior-dropout rate** (design §3 and §5; the code is written, nothing has run). `N` is each group's name; the
   split of a set is its name:
   ```
   for N in np-replay timstof-heldout e180-replay; do
     E=$X/external/$N; M=0; [ $N = e180-replay ] && M=500
     $P.build_crossencoder_sets external --source $N --output $E --molecules $M --tier-a $X/tier-a   # CPU, minutes (nearest labelled Tanimoto for the first two)
     $P.build_crossencoder_caches set --output $E --joint $J                                     # CPU
     $P.build_crossencoder_caches encode --output $E --pack v4 --joint $J                        # GPU, minutes
     $P.build_crossencoder_caches pool --output $E --pack v4                                     # GPU
     $P.sample_crossencoder_novo --output $E --pack v4 --joint $J --world masked                 # GPU
     $P.build_crossencoder_caches candidates --output $E --pack v4                               # CPU
     $P.build_crossencoder_caches predicted --output $E --packs '["v4"]' --released ... --checkpoint ...   # GPU
   done
   ```
   Then, for every run of the rate screen (`prior-0`, `prior-15`, `full` at .3, `prior-50`) and every group:
   ```
   $P.train_crossencoder score --root $X/external/$N --pack v4 --split $N --checkpoint $X/runs/<run>/checkpoints/last.ckpt \
     --output $X/runs/<run>/scores-$N.parquet
   $P.train_crossencoder compare --root $X/external/$N --baseline $X/runs/prior-0/scores-$N.parquet \
     --scores '["'$X'/runs/prior-15/scores-'$N'.parquet", ...]' --tolerance 2 --output $X/runs/prior-rate-$N.json
   ```
   `--tolerance` 2 for `np-replay`, 5 for `timstof-heldout`, none for `e180-replay`. The read gives, per run, the
   reciprocal-rank mean, the points against r = 0 and the better / worse counts overall and by class (E180: its pool class
   2 and 3 rows are read in the class-2 and class-3 world), and `passes` when better minus worse is not below minus the
   tolerance. The rate chosen is the largest that passes on both.

## Open items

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
- **Reuse of the comparator store** (620,858 structures) for predicted peaks is not wired; the store is per set.
- **Kernel path written** (`scripts/pipeline/predict_ranker.py`, 2026-11-18). It replaces predict.py's retrieval, scorer, GLACIER rerank and union. A CPU smoke check on 8 visible-test molecules with a random ranker wrote a valid submission in 3 min 10 s, with a peak RSS of 16.7 GB. The pseudo-hidden run, the GPU paths on T4 and the `--member-names` branch are not yet run. Debt: a pipeline script imports `scripts.adhoc.build_crossencoder_caches` (the stage classes) and, through it, `mine_coconut_class2`; these belong in `src` once the path is kept. **Milestone 2** is not started.
- `inference/retrieval.py` and `pipeline.py` are untouched (the shipped kernel path); `BernoulliCut` plugs into
  `PoolIndex` in their place.
- Spectral lists come from `joint.model.encoder.memory` of the kernel dataset folder (`joint.pt` plus bank memory), not from
  `v4bits/as-finetune.ckpt`.

## Arm D (analogues)

Query-keyed analogue tokens and analogue hard decoys ([spec](../research/review/2026-11-18-ranking-literature.md#d-query-keyed-analogue-tokens-with-analogue-hard-decoys)). Everything is off by default: no new parameter, column, file or random draw unless `--analogues` is set, and the old checkpoints load unchanged.

- **Stage `analogues`** (`build_crossencoder_caches.py`, between `pool` and `candidates`): per molecule and bit world, the 8 nearest bank spectra by `AnalogueIndex.from_rows` and `molecule_analogues` (one bank spectrum per structure and polarity), searched per polarity of the query's spectra so each analogue keeps its polarity. Class 1 (only molecules with a reference) drops the molecule's `banned.npz` rows: rows banned by the same set of molecules form one search group and each molecule drops all groups containing it, so molecules that share banned rows each lose their own; class 2 drops the truth's structure; class 3 reads class 2. Both classes come from one search per spectrum (`analogue_worlds`, one mask per class). Writes `analogue_numbers.npy` (molecules x 2 x 8 x 3: similarity, mass shift = query minus analogue neutral mass, positive polarity) and `analogue_bits.npy` (molecules x 2 x 8 x 512 packed fingerprints) to the pack. Restartable by chunks of 256 (`analogue_progress.npy`; delete it to rebuild). `candidates` and `Cache(analogues=True)` raise unless the progress equals the molecule count. Reads `joint/memory_owners.npy` and the joint config only, no model.
- **`candidates`**: when the pack has those files, `finished` adds `analogue` = max over the 8 analogues of similarity^3 x Tanimoto, identical structures (Tanimoto >= .999) zeroed. Other columns are unchanged (checked on 16 molecules).
- **Hard lists**: with `--analogues`, 8 of the 31 hard slots go to the wrong candidates (not spectral, de novo or truth) with the highest `analogue` (only those above 0), the rest of the 31 by Bernoulli; list sizes are unchanged.
- **Model**: 8 memory tokens (similarity and its cube, mass shift through a Fourier layer, polarity, rank). A candidate reaches each through its Tanimoto to that analogue, computed in float32 on the GPU from the packed bits and banded into 6 bands (edges .2 .35 .5 .65 .8); each band is a key variant of the token through `Attention.project_memory`'s flag mechanism. Identity (>= .999) and empty analogues are masked. Family `analogues` (`drops[:, 4]`, 10 percent per list) masks all analogue keys. `FAMILY_COUNT` is 5, but the existing four drops draw as before, so default runs sample identically; the arm's own drop is drawn afterwards. The rolled pass reads the partner's analogues (`rolled_analogue_*`).
- **Not combined** with `--extra-root` (the extra cache has no analogue files): `fit` raises at start, before the output folder is made. `neighbour` stays.
- **Token budget**: with the arm on, `stream_tokens` and `memory_tokens` add 48 keys a molecule (8 analogues x 6 bands), so batches are smaller by that share.
- **Profiling**: `profile_crossencoder --analogues` (synthetic or real; drops are `FAMILY_COUNT` wide). CPU synthetic step checked, 6.52M against 6.43M parameters.

Commands (CPU needs `CUDA_VISIBLE_DEVICES=`; the index otherwise goes to the GPU):

```
X=outputs/experiments/one-model-ranker; J=outputs/kaggle/joint-novo-v4/dataset; P="uv run --locked python -m scripts.adhoc"
for S in $X/validation $X/tier-a; do
  cp $S/packs/v4/candidates-class1.parquet $S/packs/v4/candidates-class1.parquet.bak   # likewise class2, class3
  $P.build_crossencoder_caches analogues --output $S --pack v4 --joint $J
  env CUDA_VISIBLE_DEVICES= nice -n 10 $P.build_crossencoder_caches candidates --output $S --pack v4
done
R=$X/runs/analogues-e4
$P.train_crossencoder fit --root $X/tier-a --pack v4 --output $R --epochs 4 --compile --analogues
$P.train_crossencoder score --root $X/validation --pack v4 --split validation --checkpoint $R/checkpoints/last.ckpt --output $R/scores-validation.parquet
```

Score reads `analogues` from the checkpoint's options. Run validation first (about 1 min on CPU).

Checked on CPU with the first 16 validation molecules (a scratch copy, since removed): the stage ran (13.6 s wall, index build included), no banned row claimed by two molecules, class-1 analogues only for molecules with a reference and the own structure's other spectrum present in class 1 and absent in class 2; `finished` with and without analogues gave identical other columns; real hard lists contain the 8 top-analogue wrong candidates; forward, backward and three AdamW steps on real batches moved all 12 analogue parameters (the reader's logit is zero-initialised, so the gradient is exactly zero only before its first step, and was nonzero here at step 0 with random weights); with the analogue family dropped, the output equals the arm-off model to 1.2e-7 on shared weights; the rolled pass differs from the own pass. Re-run after the review fixes on a fresh 16-molecule copy: the stage matched the earlier per-class searches exactly (no shared banned rows in the sample; the grouping was also checked on a synthetic overlap: each molecule drops exactly its own rows), partial progress raises, rolled pass differs, analogue weights moved, dropped-family output equals arm-off to 1.2e-7. Unmeasured: GPU memory and speed (the cross mask grows by 48 keys over 385 + 128), compile, and the search on a GPU.

Search rate (4 CPU threads, nice 19, 16 molecules, 134 spectrum searches): 13.4 ms a spectrum search, 0.11 s a molecule for both worlds. Searches counted as spectra (up to 16 a molecule) for class 2 plus class 1 for molecules with a reference: tier A 123,590 (16,305 molecules, 5.3 spectra each, 44 percent with a reference), validation 3,850. At the CPU rate that is 28 min and 52 s; at the 41 ms a search of the T4 figure in the spec 84 min and 2.6 min. The 16-molecule sample is small, so treat the GPU slot as 1 to 1.5 h for tier A.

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

## Guesses at the design's intent

- Hard-list size above 64: the list keeps every spectral and de novo candidate and the truth, so it grows to the union.
- The 31 hard candidates are the best non-special ones by the list's Bernoulli base score; the rest of the 64 is a random fill.
- "At least as documented": `coconut + log1p(substances) + log1p(articles) + chebi + pubchemlite + annotations` not below
  the truth's.
- A query adduct outside GLACIER's ten gets no condition slot, so its spectra add no predicted tokens (a molecule with
  none has the family absent).
- Rolled queries replace probabilities, raw peaks, encoder tokens and the condition token and recompute the match bits
  against the partner's peaks; list scalars are zeroed; candidate lists, predicted-peak m/z and the conditions of the
  predicted tokens stay the molecule's own.
- Control run: `novo` removes the three de novo scalars, not the de novo candidates from the lists.
- Class 1 has its own unmasked de novo draw (molecules with a reference); classes 2 and 3 share the masked draw; the
  truth of class 2 and 3 lists has no bank flag (its spectra are out), and in class 3 no priors.
- A "pair" in the GLACIER rate is one (structure, condition) at two energies, reported also as spectra/s.
- Base-score features and the output term use the list cut's Bernoulli (same clamp, float32); the output scale `a` is a
  learned scalar, not a per-list z-score.

## Multiplex truths arm (2026-11-18)

Arm 3 of the [ranker data review](../research/review/2026-11-18-ranker-data.md): class-2-world truths from the Multiplex
Synthesis Library, no upstream model saw them. Code written and the CPU stages run; the GPU stages and the training have
not run.

- `scripts/tools/build_multiplex_replay.py` applies `build_e180_replay.py`'s rules (test adducts mass-checked within 15 ppm,
  at least 5 peaks, at most 16 spectra a molecule, m/z kept as published: the GNPS positive precursors already sit at theory, so the electron-mass correction of the other replays is not applied) to the four `.mgf` files
  and keeps the structures that are pool rows and not labelled. The spectra carry no collision energy; the instrument is
  `LC-ESI-Orbitrap`. Output `data/prepared/multiplex-replay`: 8,033 molecules (all pool rows; the review counted 8,122 before the peak, adduct and 15 ppm filters) and 24,025 spectra (19,140 [M+H]+, 2,025 [M+NH4]+, 1,566 [M+Na]+, 1,142 [M-H2O+H]+, 140 [M-2H2O+H]+, 12 [M+K]+); 1,111 documented, 5,080 novel, 462 COCONUT. No overlap with tier A. Rebuilt with rule version 2 (median [M+H]+ precursor error +0.18 ppm against theory; version 1 sat 2 ppm off). The set at `outputs/experiments/one-model-ranker/external/multiplex` was rebuilt through `external` and `set` on the new data.
- `build_crossencoder_sets.py external --source multiplex` writes the set directory (split `multiplex`, library
  `multiplex`, class 2, structure -1 for every molecule, as E180's unlabelled truths).
- `train_crossencoder.py fit --extra-root <set> [--extra-pack <name>] [--extra-share .25]`: each epoch keeps full's
  draws (same total, world shares .17/.45/.38), and 25% of the class-2 draws come from the extra set, sampled without
  replacement (with replacement only if more are asked than the set holds), replacing the same number of tier-A class-2
  draws, so the extra set never outweighs tier A's class 2 (`batches.mixed_plan`, `training.training_set`, `Mixed`). The
  batches of both sets are interleaved within each epoch, never across epochs. Extra lists run with the priors family
  always dropped (`drops[:, 3]`), no prior-matched decoy lists, and the candidates of the label's formula at Tanimoto .8
  or more to the label (the label itself excepted) masked out of the softmax of the listwise loss and of the reader loss
  (`batches.isomers_of_truth`, `training.training_loss`; they still sit in the list the reader sees). The hard 31
  nearest of an extra list skip those masked rows and backfill from the next nearest. Options record `extra_root`,
  `extra_pack` and `extra_share`; without `--extra-root` nothing changes. `--prior-tower` and `--analogues` are rejected
  with `--extra-root` (the bank prior would leak through the tower's bank flag). Validation still reads the main set only.
- The `candidates` stage empties truth-less lists for every training-only split (`store.TRAINING_SPLITS`: train and
  multiplex), so `predicted` skips them. `encode` still runs two identical passes on truth-less sets (not fixed).
- CPU checks on synthetic stand-ins (the set has no lists yet, and tier A was left alone): the isomer mask masked the 5
  planted isomers and never the truth; the hard rows of the extra list held none of them and the 31 nearest unmasked
  rows, 64 rows in all (without the fix: all 5 isomers took slots). A plan of 20,000 tier-A and 8,033 extra molecules,
  3 epochs: 982 steps against full's 984 (the two sources batch separately), world shares .171/.448/.381 against
  .170/.449/.382, the extra share of class-2 draws .250, no repeats within an epoch, extra batches spread through each epoch.
  The real-set `ListBatches` path is unrun until the set has its caches.

Remaining GPU commands (`X=outputs/experiments/one-model-ranker`, `E=$X/external/multiplex`, `J`, `G`, `P` as in the run
order; the CPU `set` stage ran already):
```
$P.build_crossencoder_caches encode --output $E --pack v4 --joint $J                         # GPU, 15 min at tier A rates, so under 10 min
$P.build_crossencoder_caches pool --output $E --pack v4                                      # GPU scoring, about 2 min
$P.sample_crossencoder_novo --output $E --pack v4 --joint $J --world masked                  # GPU, about 1 h
$P.build_crossencoder_caches candidates --output $E --pack v4                                # CPU, 12 workers
$P.build_crossencoder_caches predicted --output $E --packs '["v4"]' \
  --released $G/weights/glacier-msg/best.ckpt \
  --checkpoint $G/glacier-finetune-all-adducts-tail/checkpoints/final.ckpt --batch 256        # GPU, about 45 min
$P.train_crossencoder fit --root $X/tier-a --pack v4 --extra-root $E --extra-share .25 --output $X/runs/full-multiplex   # same steps as full, so full's time
```
Estimates: the design's masked draw 1 h and predictions 45 min for 8,122 molecules; encode and pool scale tier A's 15 min
and validation's 71 s. Total about 2 h of GPU, then one training.

## World head arm (2026-11-19)

`--world-head` (weight `--world-weight`, default .1) adds an MLP on the masked mean of the listed candidates' readouts in `Reader`; its sigmoid goes through a linear layer into one extra token (always attended) appended to the readout sequence before the reader blocks, and is dropped from the per-candidate logits. `Ranker.world_parts` returns scores, reader logits and the world logit (`parts` is unchanged); `training_loss` adds `world_weight` x BCE(world logit, `worlds == 0`) only with the head on. Validation logs `class{n}/world_accuracy`. Inference and head-off runs are unchanged; the full-e4 checkpoint loads strictly. CPU check on a synthetic batch: two AdamW steps, all 170 parameters move, loss finite. Command: `train_crossencoder fit --root outputs/experiments/one-model-ranker/tier-a --pack v4 --output outputs/experiments/one-model-ranker/runs/world-head-e4 --epochs 4 --compile --world-head`.

## Own-reference arm (2026-11-19)

`--own-reference` (probe of Round 3 arm 1) keeps only identity from arm D's analogue memory tokens: the same 8 tokens per query (`analogue_in`, shift, polarity, rank, kind), one key variant (`analogue_band` has one row) reached by a candidate whose Tanimoto to that analogue is at least `SAME`, no bands. `batches.hard_rows` has no analogue slots, so the hard lists are `full-e4`'s; the token budget counts the 8 tokens (`memory_tokens(..., own_reference)`). It needs the pack's `analogues` stage (`v4a`); `Cache(..., own_reference=True)` loads the arrays. Options record `own_reference`, read with `options.get`. The flag is rejected with `--analogues` and with `--extra-root` before the output folder is made. `profile_crossencoder --own-reference` profiles it. Flag off and `--analogues` are unchanged; the `full-e4` checkpoint loads strictly.

CPU checks on validation `v4a` (4 threads): two AdamW steps on a real batch of 20 lists, all 12 own-reference parameters move, loss finite. Class-1 identity keys over 300 validation lists: 11 lists have a candidate reaching a key (12 candidates), and the truth is one of them in 10.

Command: `train_crossencoder fit --root outputs/experiments/one-model-ranker/tier-a --pack v4a --output outputs/experiments/one-model-ranker/runs/own-reference-e4 --epochs 4 --compile --own-reference`.
