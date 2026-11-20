# Cross-encoder review (stages 0 and 1, before the first run)

Read-only review, 2026-11-16, of the [cross-encoder implementation](../../validation/runs/cross-encoder-implementation.md) against the
[design](2026-11-16-deep-ranker-design.md) and the
[protocol](../evaluation/cross-encoder-validation.md). Nothing was run: files read, `ruff check` (passes) only.
**CONFIRMED** = traced in code; **PLAUSIBLE** = mechanism traced, size or trigger not measured. Paths are under
`src/enveda_casmi/crossencoder/` unless they start with `scripts/`.

Counts: 7 high, 10 medium, 8 low. One finding (2) needed a design decision; the outcome column records the fixes applied afterwards, still unrun (ruff and `py_compile` only).

## Ranked findings

| # | Severity | Status | Where | Finding | Outcome |
|---|---|---|---|---|---|
| 1 | High | CONFIRMED | `model.py:250-255`, `scripts/adhoc/train_crossencoder.py:163-164` | The fingerprint-match token is not part of any dropped family: the "graph only" and "neighbours only" arms still read the fingerprint match, so question 1's family ablation passes by construction | Fixed: `model.py` masks stream position 1 with `~drops[..., 2]`; the flags family now drops the match token with the flags |
| 2 | High | CONFIRMED (share PLAUSIBLE) | `worlds.py:106-115`, `batches.py:175-179`, `training.py:190-204` | The class-1 world has an own reference only for multi-library structures and the 15% exact copies; every other "class 1" row is a class-2 row. Class-1 share in training and `class1/first_no_copy` are wrong | Fixed at the spectrum level: `banned` stage bans only the query spectra and their re-deposits, own remaining spectra stay as references; class-1 rows = molecules with a reference of a query polarity plus drawn exact copies (15% of class-1 rows); `Cache.reference`, `present`, `listed`, assemble use it. Class-1 share to be reported by the first run |
| 3 | High | CONFIRMED (size PLAUSIBLE) | `batches.py:122-124`, `model.py:185-199`, `scripts/adhoc/profile_crossencoder.py:59,98-100` | Atoms padded to the batch maximum (bucket 100 in most batches) and 72 neighbour slots always: about 174 stream tokens a pair against about 70 real, 2.4x the design's token count; the profiler cannot show it | Fixed: length-bucketed batches (chunks of 50, sorted by bucket and dual polarity), buckets 24/32/48/64/100, polarity-compact neighbours, profiler on 40 distinct real batches with the shape histogram |
| 4 | High | CONFIRMED | `candidates.py:86-102,224`, `scripts/adhoc/fit_crossencoder_fusion.py:107` | In worlds 2 and 3 the truth keeps `labelled = 1`, and in world 3 its database priors: the fusion fits a flag the hidden class-2 and class-3 truths never carry | Fixed in `assemble`: truth `labelled = 0` in classes 2 and 3, the six database priors of the class-3 truth set to missing |
| 5 | High | CONFIRMED | `scripts/adhoc/fit_crossencoder_fusion.py:343` | `cum_count() + 1` starts at 2 (polars 1.35.2): the submission 16 reference never has a rank 1 and its MRR is about halved | Fixed: `pl.int_range(1, pl.len() + 1).over("row")` |
| 6 | High | CONFIRMED by API contract | `fusion.py:97-99`, `scripts/adhoc/fit_crossencoder_fusion.py:292-316,425-431` | Candidate order inside a row comes from joins without `maintain_order`; `top_keys` maps score positions to keys of another ordering, and `reciprocal_of` attaches left-join output to `rows` by position. Reads A-E can be silently wrong | Fixed: `maintain_order="left"` on every join, keys carried through `pack` (`Table.keys`), `top_keys` reads them, tie order against the truth, a height check in `reciprocal_of` |
| 7 | High | CONFIRMED | `metrics.py:20-29`, `fusion.py:217-220`, `model.py:131-132` | Ties rank in the truth's favour (`scores > own`), and the logit leaves the reader in bf16 (steps of .03-.06 at magnitude 4-16): a constant network or a zero-weight fusion scores rank 1 everywhere | Fixed: reader's last norm and logit in fp32; ranks count ties against the truth in `metrics.truth_ranks` and `fusion.ranks_of` |
| 8 | Medium | CONFIRMED | `scripts/adhoc/build_crossencoder_lists.py:117-124` | `select` reads an `adduct` string column that `labelled_spectra` does not have: the first stage crashes | Fixed: `adduct_id` with `POSITIVE_ADDUCT_IDS` and `NEGATIVE_ADDUCT_IDS` |
| 9 | Medium | CONFIRMED | `scripts/adhoc/sample_crossencoder_novo.py:71-73`, `candidates.py:70-106` | De novo candidates are not capped at 25: up to 64 enter the list, the union passes 150 and differs from inference | Fixed in the sampler: `rank_by_count(..., guesses)` (25) before writing `novo.parquet` |
| 10 | Medium | CONFIRMED | `candidates.py:34-48` | The registry keeps the first record of a key: a de novo record with empty priors shadows the pool record of the same structure in every other molecule's list | Fixed: `Registry.add` replaces empty stored priors by informed ones and a missing labelled id by a known one |
| 11 | Medium | CONFIRMED (size PLAUSIBLE) | `training.py:76-96,190-205`, `scripts/adhoc/train_crossencoder.py:93` | Validation runs 3 worlds x 2 passes on about 2,000 x 150 pairs every epoch: about as many forward pairs as the epoch's training. Class 3 repeats the class-2 streams | Fixed: class 3 is read from the class-2 readouts with the truth removed from the list unless generated, rolled pass for class 2 only, evaluation batches sorted by mass; `score` keeps both passes in all worlds (one run) |
| 12 | Medium | CONFIRMED | `batches.py:122-128`, `training.py:171-180` | Batches carry padded atom tokens (105-125 MB); prefetch 8 x 6 workers holds about 5 GB in shared memory, plus about 3 GB per validation loader | Fixed: flat atom rows shipped with `atom_index` and scattered on the GPU (after the atom projection), prefetch 2 |
| 13 | Medium | CONFIRMED | `neighbours.py:51-54`, `batches.py:38-46` | Five neighbours are stored regardless of polarity; after the polarity mask and the exclusion fewer than 4 can remain | Fixed: neighbour tables per polarity (structure, 2, 5) over structures with a reference spectrum of that polarity |
| 14 | Medium | CONFIRMED | `scripts/adhoc/fit_crossencoder_fusion.py:395` | `read` always takes the context arm as the final order, also when `fit` shipped the constant fusion | Fixed: `read` takes `fusion.json["shipped"]` |
| 15 | Medium | CONFIRMED | `scripts/adhoc/build_crossencoder_lists.py:48-60,218,243,257`, `build_crossencoder_caches.py:105-108` | `--threads` is never applied (`mine.encode` and `mine.lists` are called past `cli_cmd`), `nearest_other` and pool decoding (`DECODE_WORKERS` = cores - 2) use every core while training runs | Fixed: `torch.set_num_threads(--threads)` in every stage, `retrieval.DECODE_WORKERS = --workers` in `candidates`, `encode` and `lists`; Polars cannot change after import, so the run order sets `POLARS_MAX_THREADS` |
| 16 | Medium | PLAUSIBLE | `model.py:37-46,250` | The match features are computed under bf16 autocast: the dot over 4,096 bits is rounded to 8 bits, cosine steps of about .003 | Fixed: match features in fp32 with autocast off, the dot as an exact elementwise product and sum |
| 17 | Medium | PLAUSIBLE | `batches.py:34-35` | Worlds 2 and 3 exclude by structure id only; a neighbour at Tanimoto 1 under another key (tautomer form) stays, and the protocol's assertion is not written | Fixed: in worlds 2 and 3 the truth candidate drops neighbours at similarity 1, and the loader raises if one is kept in evaluation |
| 18 | Low | CONFIRMED | `worlds.py:232-258` | `roll_partners` is a derangement only at the start; swaps can leave a self-partner or an invalid partner, with no final check | Fixed: rounds of swaps until every partner is another structure below Tanimoto .7, an error otherwise |
| 19 | Low | PLAUSIBLE | `queries.py:102-128`, `scripts/adhoc/build_crossencoder_caches.py:342-353` | Alignments assumed, not asserted: spectra groups against `molecules`, store rows against the labelled frame | Fixed: `blended_bits` raises on a molecule-order mismatch, `Store` raises when its rows are not all labelled spectra and builds `compact` from the frame |
| 20 | Low | CONFIRMED | `model.py:98-112` | The 64 bit tokens of each pair go through the key/value projection in every layer although only the flag differs | Fixed: base keys and values projected once per layer, the two flag vectors projected once and added by gather |
| 21 | Low | PLAUSIBLE | `neighbours.py:13-16` | Tanimoto in bf16: shared counts above 256 bits are rounded | Fixed: `neighbours.dense` in fp16 |
| 22 | Low | CONFIRMED | `scripts/adhoc/profile_crossencoder.py:98-103,209-236` | The real-cache step is timed on the first batch only; `wait_share` is loader time, not GPU idle time | Fixed: step timed over `--distinct` real batches, utilisation sampled from `nvidia-smi` beside the wait share |
| 23 | Low | CONFIRMED | several | Dead code and speculative options | Fixed: all listed items removed (`Common.threads` now used) |
| 24 | Low | CONFIRMED | `scripts/adhoc/build_crossencoder_lists.py:44`, `build_crossencoder_caches.py:90` | The bundle default (`gate-512-b3-gated-full`) is repeated in four stages; one missed `--bundle` mixes encoders | Fixed: `store.BUNDLE` is the one default |
| 25 | Low | CONFIRMED | `scripts/adhoc/fit_crossencoder_fusion.py:126-160`, `training.py:190-204` | Rows without candidates vanish from `assemble` and from the held-out denominators instead of scoring 0 | Fixed: `assemble` builds the (molecule, class) grid from `molecules`, rows without candidates score 0 |

## Detail and fixes

### 1. Match token outside the families (High)

`model.py:250-255` always builds the match token from the candidate's bits and the query probabilities and
`model.py:259-263` always allows stream positions 0 and 1. `drops[..., 2]` only zeroes the flag embedding
(`model.py:226`). So `score --drop neighbours flags` ("graph only") still holds cosine, precision and recall of the
candidate fingerprint.

- Failure: the frozen graph tower does not align (the design's main risk), yet "graph only" reads far above rolled
  because the match token is the fingerprint list's signal. The stage-1 gate "graph and neighbour families each
  non-zero" passes.
- Fix: make the match token a member of the flag family: `allowed[..., 1] = ~drops[..., 2]`. Family dropout in
  training then drops both together, which the single-family arms need.

### 2. Class-1 world without a reference (High, design decision)

`banned_rows` (`worlds.py:106-115`) bans every bank row of the molecule's (structure, library) pair plus loose-key
copies in other libraries. A reference survives only when another library holds the structure. `training_plan`
(`batches.py:175-179`) counts a molecule as class-1 capable when the truth is anywhere in the class-1 list, which the
fingerprint list satisfies for nearly every labelled truth.

- Failure: a single-library molecule drawn into world 0 has no own spectrum in the kNN prior, the spectral list or
  the neighbours (`own = -1`). It is a class-2 row. The third of training meant for class 1 shrinks to the
  multi-library share plus the 15% exact copies, and `class1/first_no_copy`, which the protocol expects near 1.0,
  is diluted by class-2 rows and reads as a class-1 failure.
- Fix now: class-1 eligibility = `cache.own[item]` has a row in a query polarity; use it in `training_plan` and in
  world 0 of `evaluation_sets` and `Score`.
- Decision needed: if the eligible share is small, the design's "the truth's bank spectra other than the query's"
  needs a split of the molecule's own spectra into query and reference. That changes the query caches (peak tokens
  per world) and `select`. Count multi-library tier A structures first.

### 3. Padding dominates the stream (High)

- `batches.py:122-124`: one atom bucket per batch from the largest of 2,048 candidates. Lists are mass windows, so
  the largest molecule of 32 sets it; one molecule above 64 heavy atoms puts the batch at 100. Mean real atoms are
  about 28.
- `model.py:185-199`: 4 x 2 x 9 = 72 neighbour tokens always; a single-polarity query masks 36 of them.
- Stream length 2 + 100 + 72 = 174 against about 2 + 28 + 36 = 66 real: about 356k tokens a step against the design's
  150k, and self-attention cost goes with the square.
- The profiler hides it: the synthetic batch uses bucket 64 with every neighbour present
  (`profile_crossencoder.py:59,137-139`), and the real-cache step timing reuses the first batch (`:98-100`).
- Fix: batch by size. In `training_plan` shuffle, cut into chunks of about 50 batches, sort each chunk by the
  list's largest atom count, slice into batches, shuffle the batches. Finer buckets (24, 32, 48, 64, 100). Emit the
  neighbour tensor with the batch's polarity count (1 or 2), active polarity first, and pass the polarity id for the
  embedding. Sort evaluation molecules by mass before `evaluation_plan`. Profile on at least 40 distinct real
  batches and record the bucket histogram.

### 4. Truth keeps its library flag and priors (High)

`novo_records` (`candidates.py:86-102`) and `molecule_entries` (`:139-142`) give the truth its labelled id and
labelled priors in every world; `assemble` turns it into `labelled = 1` (`fit_crossencoder_fusion.py:107`).
`class_three` (`candidates.py:235-243`) clears only the list ranks.

- Failure: in the class-2 world every truth is labelled while most candidates are pool rows, so the fusion puts a
  positive weight on `labelled`; a hidden class-2 truth is never labelled. In class 3 the truth is the only de novo
  candidate with COCONUT, CID, substance and article values; hidden class-3 truths are in no database.
- Fix: in `assemble`, for truth rows set `labelled = 0` in worlds 2 and 3, and in world 3 also the six database
  priors to their missing values (`log_cid` 9.5, others 0).

### 5. Reference ranks start at 2 (High)

`rank=pl.col("key").cum_count().over("row") + 1`: `cum_count` is 1-based in polars 1.35.2. Read A compares the fusion
against a reference whose best reciprocal rank is 1/2, and `top_one_changes` finds no reference top-1.
Fix: drop the `+ 1`, or `pl.int_range(1, pl.len() + 1).over("row")`.

### 6. Row order through joins (High)

- `fusion.pack` (`fusion.py:97-99`): `candidates.join(...)` has the default `maintain_order="none"`; the stable
  sort by slot keeps whatever order the join returned inside a row.
- `top_keys` (`fit_crossencoder_fusion.py:292-316`) reads the keys in parquet order and indexes them with score
  positions from `pack`.
- `reciprocal_of` (`:425-431`) returns a left join's column and the caller attaches it to `rows` by position.
- Failure: `ranked.parquet` names the wrong key at a rank, so every read built from it (A-E, top-1 changes) is
  wrong while `oof.parquet` (from `ranks_of`) stays right.
- Fix: `maintain_order="left"` on the three joins, and carry `key` through `pack` (a list of keys per row in packed
  order) so `top_keys` does not rebuild the order.

### 7. Ties and bf16 logits (High)

`truth_ranks` and `ranks_of` count only strictly greater scores. The reader's last `nn.Linear` runs under autocast,
so the logit is bf16 before `.float()` (`model.py:131-132,272`).

- Failure: near-identical isomers get equal logits and the truth takes the better rank; a collapsed network (all
  candidates equal) reports truth first 1.0; the prior-only fusion at its zero initialisation ranks every truth
  first.
- Fix: compute the final norm and logit in float32 (`torch.autocast("cuda", enabled=False)` around
  `Reader`'s last two lines, input `.float()`); rank with ties against the truth: `1 + (scores > own).sum() +
  ((scores == own) & listed).sum() - 1`, the same in `fusion.ranks_of`.

### 8. `select` crashes on `adduct` (Medium)

`spectra.parquet` has `adduct_id` only (`scripts/pipeline/prepare.py:68-81`). Fix:
`pl.col("adduct_id").is_in(POSITIVE_ADDUCT_IDS).any()` and the same with `NEGATIVE_ADDUCT_IDS` from
`enveda_casmi.data.spectra`.

### 9. De novo list not capped (Medium)

`rank_by_count(item.candidates, len(item.candidates))` keeps every unique sample; inference keeps
`config.generation.guesses` (25, `inference/pipeline.py:160`). Held-out class-3 lists get up to 64 de novo
candidates and the union passes 150. Fix: cut to `guesses` in `novo_records`.

### 10. Registry priors by first sight (Medium)

`Registry.add` returns the existing sid without looking at the record. A structure first met as a de novo sample
outside the labelled set is stored with priors (0, 9.5, 0, 0); a later molecule that lists it from the pool reads
those empty priors from `structures.parquet`. Fix: when a key is met again with `log_cid != MISSING_CID` or
`coconut > 0` and the stored priors are empty, replace them.

### 11. Validation as costly as training (Medium)

Per epoch: about 547 training steps of 2,048 pairs; validation 3 worlds x 125 batches x 2 passes of up to 2,400
pairs, at bucket 100. About 1.8M forward pairs against 1.1M trained.

- Class 3 is class 2 minus the truth (`class_three`): same bits, same exclusion, so the per-candidate streams are
  identical and only the reader differs. Score class 3 from the class-2 readouts with the truth masked from
  `listed`.
- The protocol needs the rolled pass for class 2 only.
- Together with finding 3's size sorting this cuts validation to about a third.

### 12. Batch size in RAM (Medium)

Atoms are padded in the worker: 2,048 x 100 x 256 fp16 = 105 MB a training batch, 123 MB a validation batch.
`prefetch_factor=8` with 6 workers holds 48 batches. Fix: ship the flat atom rows (`cache.atoms[run_positions]`,
about 57k x 256 fp16 = 29 MB) with `atom_sizes` and scatter them into the padded tensor on the GPU; prefetch 2.
The H2D copy drops by the same factor.

### 13. Fewer than 4 neighbours (Medium)

`nearest_labelled` ranks all bank structures. A positive-only query masks every neighbour without a positive
spectrum (`batches.py:38-41`), so the 5 stored can leave 2 or 3. Fix: store 5 per polarity (restrict `targets` to
structures with a store row in that polarity; `neighbour_ids` becomes (structures, 2, 5)).

### 14. `read` ignores the shipped arm (Medium)

`final = "context" if "context" in arms else "constant"`: `ranked.parquet` always holds both. Read
`fusion.json["shipped"]`.

### 15. CPU caps not applied (Medium)

`mine.encode` and `mine.lists` are called directly, so `MineCLI.cli_cmd`'s `torch.set_num_threads` never runs;
`Select` calls `mine.nearest_other` (bf16 matmul over 273,615 structures) with every core; `Candidates` decodes pool
rows with `retrieval.DECODE_WORKERS` = cores - 2. Fix: `torch.set_num_threads(self.threads)` at the top of each
`cli_cmd`, `retrieval.DECODE_WORKERS = workers` in `Candidates` as `mine.tables` does.

### 16. Match features in bf16 (Medium, PLAUSIBLE)

`torch.einsum` lowers to `bmm`, which autocast runs in bf16: the probabilities and the dot (about 30-60) keep 8
bits. Two isomers one bit apart differ by about 1-2% of the dot; the rounding is up to .4%. Fix: compute
`match_features` with autocast disabled (it is 32 x 64 x 4,096 floats).

### 17. Tanimoto-1 neighbours under another key (Medium, PLAUSIBLE)

The exclusion is `ids == structure`. A bank structure with the same fingerprint and another metric key keeps its
spectrum in a class-2 row. Fix: in worlds 2 and 3 also drop neighbours of the truth candidate with similarity 1,
and write the protocol's assertion (truth's best kept neighbour below 1) in the loader's evaluation path.

### 18-25. Low

- **18.** After the sweeps assert `partners != arange`, different structures and Tanimoto below .7 for all; loop
  until none is invalid.
- **19.** `blended_bits`: raise when `groups["molecule_id"] != molecules["molecule_id"]` (as `mine.encode` does).
  `Store`: build `compact` from `frame["row"]`, not from `rows`, or assert they are equal.
- **20.** The flag is added after the norm and the projection is linear: project the (molecule, 64) base tokens and
  the two flag vectors once per layer and add by broadcast. Saves a 256 → 512 linear on 131k tokens a layer.
- **21.** Use `.half()` in `neighbours.dense` (exact to 2,048 bits).
- **22.** Time the step over many real batches; report GPU utilisation from `nvidia-smi` beside `wait_share`.
- **23.** Dead: `metrics.weighted_mrr` (duplicate of `fusion.board_like`), `fusion.reciprocal` (duplicate of
  `metrics.reciprocal`), `model.FAMILIES`, `build_crossencoder_lists.CLASSES`, `build_crossencoder_caches.FOLDS`,
  `Exclusion.banned`, `Common.threads` until finding 15. Speculative options to remove now that the names are
  resolved: `--chebi`, `--pubchemlite`, the three column options of `reference`.
- **24.** One constant for the bundle, or read it from the set directory written by `select`.
- **25.** Left-join `rows` from `kept` so a molecule without candidates stays with reciprocal rank 0.

## Checked and found correct

- Attention masks: boolean `allowed` broadcast as `[:, None, None, :]`; readout and match always allowed, bit 0
  never padded, so no all-masked row. The reader masks padded candidates; scores are filled with −inf after `.float()`.
- Bit flags: `np.packbits` is MSB-first; `unpacked`, `bit_flags` (`7 - (id & 7)`) and `EmbeddingMemory.unpack` agree.
- Bit tokens equal `bit_tokens` of `training/pretraining.py` (`TOP_BITS` 64, embedding + strength, pad at 0).
- Listwise loss ignores padded candidates and rows without a listed truth. Family dropout, peak dropout and bit noise
  are off at evaluation. `noised_bits` accepts the per-molecule strength tensor.
- Worlds: class 2 masks the own structure in the kNN prior (`EmbeddingMemory.search`), the spectral list
  (`mine.encode`) and the neighbours (loader); the de novo sampler masks it the same way and otherwise matches
  `scripts/pipeline/joint_novo.py`. Memory slots are spectra rows (`refresh_memory`), so `banned` rows match slots.
- `masked_search` reproduces `search` and lets a later row of an owner through when the earlier one is banned.
- The patches of `mine.encode` restore on exit and `mine.encode` uses no workers. `Exclusion.installed` restores.
- Split and folds by structure id: one structure per metric key, and the metric key is the InChIKey first block.
- Partners are drawn inside each split. Seeds: plan by `seed`, batch draws by `(seed, index)`.
- Store slots 1-8 are the 8 strongest peaks (peaks are stored by falling intensity; slot 0 is the precursor token).
- Fusion: gains bounded by 3, 14 and 38 parameters, out-of-fold by structure, class weights .17/.45/.38 with 80/20
  inside class 2, board-like filter as `fit_candidate_scorer.py`.
- GLACIER calls (`FeatureBatches`, `conditioned_collate`, `ConditionedGlacier.embedding`, `load_finetuned`),
  `StructureSources`, `RetrievalPool`, `SpectralIndex`, `reference_rows`, `spectrum_tensors`, `mixed_memory` match
  their signatures.
- No comments or docstrings; one loss log a step.

## Resolved guesses

| Guess | Resolved |
|---|---|
| `metric_key` | InChIKey first 14 characters of the canonical molecule (`chemistry.molecule_key`); one labelled structure id per key (`structures.parquet` row = structure id, as `mine.truth_ids` reads it) |
| `members.parquet` columns | `metric_key`, `chebi`, `lipidmaps`, `pubchemlite` (booleans), `annotations`, `smiles` (`scripts/tools/build_database_members.py`). The defaults are right |
| MassSpecGym training fold | `outputs/experiments/forward-models/massspecgym/labels.parquet`, columns `inchikey` and `fold`; training = `fold == "train"`, keyed by `inchikey[:14]` (`scripts/adhoc/evaluate_joint_pipeline.py:261-266`). `select --blocked` expects a `metric_key` column: read this file and derive the key instead |
| `labelled_spectra` columns | `row`, `count`, `ingest_lib`, `precursor_mz`, `neutral_mass`, `energy`, `energy_span`, `signal_level`, `timstof`, `adduct_id`, `structure`, `metric_key`, `fold`, `mass`; no `adduct` |
| Lists encoder | The shipped pipeline also builds the spectral and fingerprint lists from the bundle's `MoleculeModel` (`inference/pipeline.py`), the joint model only the de novo list: lists from a bundle and query tokens from the joint export are consistent with inference |
| `reference_rows` | One row per (structure, polarity), timsTOF first then peak count; columns `row`, `structure`, `positive`. The own class-1 reference in `Store` uses the same preference, not the design's "cross-instrument preferred" |
| Joint bank owners | `memory_owners.npy` is indexed by spectra row with the labelled structure id, −1 outside the bank |

Not resolved: which bundle is current for the lists (`store.BUNDLE` is the single default) and the class-1 share of tier A (decided by the
`banned` stage, printed there and by `store`). Written after the review, same day, unreviewed and unrun: the validation-set adapter (`build_crossencoder_sets.py`, which also took the body of `select` into `crossencoder/sets.py`
and gave `banned` an `--exact-share`), the control set, the bit-noise recalibration, the bit-flag check and the seen-structure probe; the head's noise draw moved into `crossencoder/bits.py`.
Still blocked: the submission 16 reference rows ([implementation note](../../validation/runs/cross-encoder-implementation.md#blocked)).
The MassSpecGym fold is implemented as resolved above (`select --blocked` defaults to that parquet, `fold == "train"`, `inchikey[:14]`).

## Second review (2026-11-16)

Read-only review of what changed after the first review: whole-list training (`candidates.py`, `batches.py`, `store.py`,
the profiler and the cache builder), the shared spectrum projection, and the new `sets.py`, `bits.py`,
`build_crossencoder_sets.py`, `calibrate_crossencoder_bit_noise.py`, `check_crossencoder_bit_flags.py`,
`probe_crossencoder_seen.py`. Nothing was run: files read, parquet footers read for column names, `ruff check` (passes).
Same tags as above. The outcome column records the fixes applied afterwards, still unrun (`ruff` and `py_compile` only); finding 11 was skipped.

Counts: 2 high, 6 medium, 5 low. Finding 1 needs a design change (batches by token budget, not by molecule count); the rest
are local fixes.

### Ranked findings

| # | Severity | Status | Where | Finding | Outcome |
|---|---|---|---|---|---|
| 1 | High | Mechanism CONFIRMED, size PLAUSIBLE (estimate) | `batches.py:192-233`, `scripts/adhoc/train_crossencoder.py:53`, `scripts/adhoc/profile_crossencoder.py:60-67`, `model.py:107-130` | 32 molecules a step with whole lists does not fit 24 GB, and the token count of a batch varies about 4x at a fixed molecule count. The default synthetic profile is itself above the card | Fixed: batches are filled by a padded-token budget (`--tokens`, default 200k; candidates x stream width of the padded shapes, windows of 1,600 sorted by atom bucket, slots and length), for training, validation and `score`; `Fit.batch`, `--batch` and `EVALUATION_MOLECULES` are gone; the profiler builds the real plan, measures peak memory on its heaviest and median batches (before the cycled batches are on the GPU) and sizes the synthetic batch from the budget; budget to be tuned from the profile; design and note rescaled to 30-45 min a run |
| 2 | High | CONFIRMED | `scripts/adhoc/build_crossencoder_lists.py:82-85,109-112` | `select --mined` defaults to a path that does not exist and the stage skips it silently: the 452 mined held-out structures are not forced into the held-out split and most of them train | Fixed: `--mined` defaults to `class2-coconut/queries/molecules.parquet`, is not optional, a missing file raises, the kept count is printed |
| 3 | Medium | CONFIRMED | `scripts/adhoc/build_crossencoder_lists.py:96-100` | `select` filters the tier A source on `metric_key`, a column it does not have (`structure`, `library` only): the first command of the run order crashes | Fixed: tier A is filtered after the join on `structure` through `sets.blocked_structures`; `--blocked` is a required-with-default path |
| 4 | Medium | PLAUSIBLE | `sets.py:27-32`, `scripts/adhoc/build_crossencoder_lists.py:97-100`, `scripts/adhoc/build_crossencoder_sets.py:78-80,106-107` | MassSpecGym training is matched by metric key only; the decision rows (`eligible`) and the earlier tier A counts used the raw InChIKey block as well. Tier A silently keeps the raw-key matches; `validation` raises if one exists among the 2,016 | Fixed: `sets.blocked_structures` matches the raw `inchikey14` first block and the metric key (the decision rows' `eligible`); used by `select`, `validation` (which now selects on the rows' `eligible` flag and reports the disagreeing molecules) and `control` (new `--blocked`) |
| 5 | Medium | CONFIRMED (effect PLAUSIBLE) | `scripts/adhoc/profile_crossencoder.py:200-222`, `training.py:66-67`, `batches.py:101,119` | With `--compile` the list width (up to 16 values in training), the atom width (5), the polarity slots (2) and the flat atom count (any) all vary: the profiler times recompilations as steps, and training can pass the recompile limit and fall back to eager without an error | Fixed: with `--compile` the profiler runs every timed batch once before timing, counts the compiled graphs and skips the end-to-end read; `allow_recompiles` raises the recompile limits to 512 in the profiler and in training; whether to keep compile is decided by the real-batch profile |
| 6 | Medium | CONFIRMED | `scripts/adhoc/profile_crossencoder.py:108-117,200-222` | The real-cache profile reads peak memory on 40 random batches with all 40 parked on the GPU: it can miss the largest shape (OOM mid-run) and over-reads the step by about 3 GB | Fixed: peak memory is read on the plan's largest batches by tokens, pairs and a memory proxy and on its median, one batch at a time, before the 40 timed batches are uploaded |
| 7 | Medium | CONFIRMED | `scripts/adhoc/profile_crossencoder.py:120-121` | The profiler writes its report without creating the folder; `outputs/experiments/cross-encoder/` does not exist, so step 0 ends in `FileNotFoundError` after the GPU run and prints nothing | Fixed: the folder is created at the start and the report is printed before it is written |
| 8 | Medium | CONFIRMED | `docs/validation/runs/cross-encoder-implementation.md:21,159-160,195` | The note still describes the 64-candidate training choice and 5 x 2 compile shapes, and line 43 keeps 15 minutes a run; a reader sizing the run from it gets the wrong batch and time | Fixed: files table, decisions, blocked, run order, estimates, step 0 and 8 rewritten for whole lists and the token budget; the design doc's training row and loss paragraph follow |
| 9 | Low | CONFIRMED | `batches.py:225-229` | The remainder of each chunk is dropped from the top of the sort key: the molecules lost each epoch are always the largest atom bucket, dual polarity, longest lists of the last chunk | Fixed: the remainder of each window stays a short batch (no molecule is dropped) |
| 10 | Low | PLAUSIBLE | `bits.py:49-64` | Calibration and the bit-flag check draw noise partners from random batches of 32; training partners share an atom bucket and list length, and bit-noise.md calibrated with size-sorted partners | Fixed: `noised_batches` orders the set by truth bit count (with random tie-breaks) and shuffles whole batches, so partners have similar size as in training |
| 11 | Low | CONFIRMED (size traced) | `scripts/adhoc/build_crossencoder_sets.py:135-143` | The control set excludes the tier A source and the structures of the validation rows, not the towers' own held-out list (`fold_rows`' `held`, 2,048 molecules): one of the about 32 held-out molecules outside the 2,016 rows can be drawn as "seen" | Skipped: under one molecule in 2,000 [est.], and the columns of the towers' `held_out.parquet` cannot be read without loading data; the exclusion stays tier A source plus validation structures |
| 12 | Low | CONFIRMED | `scripts/adhoc/profile_crossencoder.py:61-63,175-186` | The profiler defaults to 152 candidates and reports no list-width histogram; training lists have no de novo candidates (at most 125, padded to 128) | Fixed: `--candidates` defaults to 128; list widths and molecules per batch are in `shapes_of` and the plan summary |
| 13 | Low | CONFIRMED | `scripts/adhoc/calibrate_crossencoder_bit_noise.py:56`, `check_crossencoder_bit_flags.py:160`, `probe_crossencoder_seen.py:175` | The three new CPU scripts never call `torch.set_num_threads` and have no `--threads` (first-review finding 15 not carried over): without the environment prefix they take every core beside a training run. `MEMORY_OWNERS` and the local config default are also repeated in three and four scripts | Fixed: `--threads` (default 4) and `torch.set_num_threads` in the three scripts, output folder created; `MEMORY_OWNERS` lives in `store.py` and the config default is `sets.LOCAL_CONFIG` in the lists, sets and caches scripts |

### Findings and fixes

**1. Step memory (high; redesign).** The stream of a pair is `2 + atom bucket + 36 x polarity slots` tokens and every
padded pair runs the four blocks. Activations kept for the backward pass, per stream token and block: six fp32 width-256
tensors (residual sums and layer norms run in fp32 under autocast), the feed-forward's three width-1,024 bf16 tensors
(linear, GELU, dropout), and the attention projections: about 15 KB, 60 KB over four blocks. On top, per pair and block,
the cross-attention keys and values are materialised for 192 memory tokens (`model.py:113-126`, the 128 shared peak keys
are expanded per candidate) and the flag shifts for 64: about 0.3 MB a pair and block. The neighbour store sits on the
same card (up to 3.4 GB).

| Batch (32 molecules) | Stream tokens | Estimate |
|---|---|---|
| 128 wide, bucket 32, one polarity (70 a pair) | 287k | 17 GB + 5 GB keys, values and inputs + store: about 24-26 GB |
| 128 wide, bucket 48, one polarity (86) | 352k | about 29 GB |
| Profiler default: 152 wide, bucket 64, one polarity (102) | 496k | about 39 GB |
| 128 wide, bucket 100, two polarities (174) | 713k | above 50 GB |

Add about 2 GB a block if `scaled_dot_product_attention` takes the path that materialises the weights (boolean mask,
dropout). Failure: `profile_crossencoder` with its defaults stops with an out-of-memory error; with a smaller `--batch`
picked on typical batches, training stops at the first bucket-100, dual-polarity batch, minutes into a detached run. The
design's 6 steps/s at 32 molecules does not hold either: at about 200k tokens a step a 10-epoch run is nearer 30-45 min
than 15 [est.].

Fix: cut batches by token budget instead of molecule count. In `training_plan`, after the sort inside a chunk, fill each
batch while `molecules x padded width x (2 + bucket + 36 x slots)` stays under a budget (start near 200k tokens, set by the
profile); replace `Fit.batch` and the profiler's `--batch` by that budget, no molecule-count option left. The loss is
already a mean over molecules and `self.log` passes the batch size. `val_check_interval` stays `steps // epochs`. Sort key
and chunks are unchanged, so nothing else moves. Smaller levers if the budget is still tight: `torch.utils.checkpoint`
around each block (about a quarter of the activations for one extra forward), and in-place dropout in `feed_forward`.

**2. Mined held-out structures dropped (high).** `Select.mined` defaults to
`outputs/experiments/class2-coconut/mined/molecules.parquet`; that folder holds `tables.parquet`, `lists.parquet` and
`encoder.npz`, the molecules are in `outputs/experiments/class2-coconut/queries/molecules.parquet` (as
`refit_coconut_class2.mined_rows` reads them). With `self.mined.exists()` false the set stays empty and 2,000 structures
are drawn at random. Failure: about 400 of the 452 mined held-out structures land in training, so the "mined held out
(512)" second opinion of question 2 is read in sample, and it is found after 3.5 h of lists and caches. Fix: default to
the `queries` path, drop the `exists()` branch (a missing file should raise) and print the number of mined structures
kept.

**3. `select` crashes (medium).** `outputs/training/probe-isomer-negatives-20k/molecules.parquet` has the columns
`structure` and `library` (`mine_isomer_negatives.py:222-233`); `chosen.filter(~pl.col("metric_key")...)` raises
`ColumnNotFoundError`. Fix: filter after the join, as `validation` does:
`spectra = chosen_spectra(eligible_spectra(config), chosen).filter(~pl.col("metric_key").is_in(keys.implode()))`, and
make `--blocked` required-with-default (the `None` branch is a rejected alternative).

**4. MassSpecGym match by one key (medium).** `eligible` in the decision rows is
`probe_forward_rerank.membership`: a structure is in training if the raw `inchikey14` of any of its spectra **or** its
metric key is in the training fold; forward-model-bets.md counts tier A the same way (3,687 of 20,000 out). The new code
matches the metric key only. Failure A: tier A keeps the molecules whose deposited key, but not the canonical one, is in
MassSpecGym training, structures the MassSpecGym starting weights of MIST and GLACIER saw, inside the set that is meant
to be clean for both towers. Failure B: if one such structure is among the 2,016, `validation` finds more than 990 and
raises. Fix: one function in `sets.py` that returns the blocked structures from both keys (`inchikey14` is read for the
set's rows only, in the same scan as `write_set`), used by `select`; `validation` selects on the rows' `eligible` flag
(the definition of the decision rows) and keeps the labels file as the reported cross-check instead of the selector.

**5. Compile and shapes (medium).** A training batch has a list width in multiples of 8 up to 128, one of 5 atom widths,
1 or 2 polarity slots and a flat atom tensor of arbitrary length. `torch.compile(self.model)` without `dynamic` compiles
a static graph, recompiles as dynamic on the first change and specialises again on slots = 1. Failure A (profiler):
`time_step` warms up 10 steps and then times 40 over 40 distinct batches, so 30 batches are first seen inside the timed
window and their recompilations are counted as steps; `--compile` on the synthetic profile (one shape) shows a gain
training will not see. Failure B (training): past the recompile limit (8) the frame runs eager with one warning in a
detached log. Fix: in the profiler warm up over every distinct batch before timing when `--compile` is set and report
the number of compiled graphs; keep compile only if the real-batch profile gains with at most a handful of graphs, else
delete the option from `Fit` and the module.

**6. Profile memory read (medium).** `batches` keeps `--distinct` real batches on the GPU (about 65-85 MB each, 3 GB at
40) and `memory_gib` is the peak over them; the plan is shuffled, so the heaviest shape is in the sample by chance only.
Fix: with finding 1, build the profile's batches from the plan's largest and median token counts explicitly, keep them
on the CPU and move one at a time, and report the peak of the largest beside the median.

**7. Report folder (medium).** `self.output.write_text(text)` comes before `print(text)` and nothing creates the parent.
Fix: `self.output.parent.mkdir(parents=True, exist_ok=True)` at the start of `cli_cmd`, and print before writing.

**8. Implementation note stale (medium).** Files table (`candidates.py`: "training choice of 64"), Decisions ("Candidate
choice for training (64)"), Blocked ("`torch.compile` meets up to 5 atom widths times 2 polarity slots") and the run order's
"training about 15 min a run". Update them with the fixes above.

**9. Dropped remainder (low).** `range(0, len(ranked) - batch + 1, batch)` drops the last `len % batch` entries of the
sorted chunk. Full chunks divide exactly; the last chunk loses up to 31 molecules, always those with the highest key.
Fix: keep the remainder as a short batch (free with token-budget batches).

**10. Noise partners (low).** `noised_batches` shuffles the set and cuts 32; `noised_bits` then injects a random
batch-mate. In training the mates share an atom bucket and list length, and bit-noise.md used the size-sorted neighbour.
A larger partner injects more false mass, so the calibrated strength can be off by a step. Fix: order the set by truth
bit count before cutting batches (shuffle only whole batches).

**11. Control exclusion (low).** `fold_rows` trains on every structure outside `held` (2,048 molecules), so the rest of
fold 0 is seen and the control pool is right except for the held-out molecules missing from the 2,016 rows: under one
molecule expected in 2,000 [est.], which does not move the reads. Exact fix: exclude the structures of the fine-tunes'
`held_out.parquet` (the list the towers used) in place of the two frames.

**12. Profiler defaults (low).** Default `--candidates` to 128 for the training shape and add the list widths to
`shapes_of`.

**13. Threads and duplicates (low).** Failure: `check_crossencoder_bit_flags` launched without `OMP_NUM_THREADS=4` runs its
4,096-wide products on every core while training reads its loader. Fix: a `--threads` field (default 4) and
`torch.set_num_threads` in the three scripts, as every other stage has. Move `MEMORY_OWNERS` and the config default into
`store.py` and `sets.py` (`sets.LOCAL_CONFIG` exists).

### Checked and sound

- **Whole lists.** Training lists without the truth are emptied at build (`candidates.py:211-214`) and filtered again in
  the plan (`Cache.listed`); padded candidates are masked in the reader's attention and filled with −inf before the
  softmax; a padded pair always has the readout and one bit token allowed, so no NaN. No positional input exists in the
  stream or the reader, so the list's retrieval-rank order (the truth is not moved to the front) does not reach the model.
  `Lists` needs rows sorted by molecule: the builder sorts. Batch draws are seeded by the global batch index, so they
  differ by epoch.
- **Shared projection.** No reference to separate peak or store projections is left; the optimiser takes
  `model.parameters()`; checkpoints hold `spectrum_in` and `spectrum_norm` once, the store buffers are not persistent
  and the compiled wrapper is not a submodule. Both inputs are fp16 and rely on autocast, which every caller sets.
- **Bit noise.** One draw per forward, before the top 64, and the same noised probabilities feed the flags and the
  match features; off in evaluation, `score` and validation (`self.training`); the per-molecule strength broadcasts in
  `noised_bits`; `top_statistics` is the statistic of `outputs/experiments/bit-noise/calibrate.py` (recall over the
  truth's bits, false mass, false at p ≥ .5 in the top 64).
- **Validation adapter.** Decision rows carry `source`, `class`, `structure`, `library`, `novel`, `documented`,
  `coconut`, `eligible`; flags join on (structure, library); 990 molecules and 2,026 rows are enforced; `pin` leaves
  exactly the decision class-1 molecules with a reference and raises otherwise. Tier A is fold-0 training, disjoint from
  validation by structure, and structure ids are one per metric key. Own structure is out of the kNN prior, the spectral
  list and every candidate's neighbours in classes 2 and 3.
- **Probe and control.** Positives are listed truths, negatives same-formula pool rows of the fingerprint list
  (`labelled < 0`, not de novo), folds by structure, the probe fitted on the control and scored on tier A.
- **Calls and commands.** `noised_bits`, `nearest_other`, `mine.encode` and `mine.lists`, `labelled_spectra` columns,
  `run_places` and `run_positions`, `training_set`, `evaluation_plan`, `config.spectra.min_peaks`, and the stage names and
  options of the run order match the code (finding 7 is the one path that fails). No comments or docstrings; one loss log a step.
