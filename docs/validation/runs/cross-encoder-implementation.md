# Cross-encoder implementation (stages 0 and 1)

Superseded 2026-11-18: the code below was replaced in place by the [one-model ranker](../../ongoing/one-model-ranker-implementation.md) (atoms, neighbours and fusion removed; last state in `outputs/backups/crossencoder-first-2026-11-18.tgz`). Commands and file roles here describe the first cross-encoder.

Code for the [deep-ranker design](../../research/review/2026-11-16-deep-ranker-design.md) and its
[validation protocol](../../research/evaluation/cross-encoder-validation.md): the profiling harness (stage 0), the caches, the head,
the training and the fusion fitter (stages 1 and 2), and the validation and control sets, the bit-noise recalibration, the bit-flag check and the seen-structure
probe that the plan needs before stages 2 and 3. Written 2026-11-16 without running anything and revised the same day after both [reviews](../../research/review/2026-11-16-cross-encoder-review.md) (every finding fixed or skipped with a reason, outcomes there): only `ruff check`, `ruff format`
and `python -m py_compile` ran on the new files, no data, model or GPU was touched, so every command below is untested. Existing
files outside `crossencoder/` and the cross-encoder scripts are untouched; the edits they need are under [pending edits](#pending-edits-to-existing-files).

## Files created

| File | Role |
|---|---|
| `src/enveda_casmi/crossencoder/store.py` | Cache layout (file names, constants) and the `Cache` and `Lists` readers |
| `src/enveda_casmi/crossencoder/model.py` | The head: candidate stream (readout, fingerprint-match token, atoms, 36 neighbour tokens a polarity slot) with 4 pre-norm blocks of self-attention, cross-attention to the query tokens (shared peaks, per-candidate flagged bits) and FFN, width 256, 4 heads; candidate reader layer; flags, match features and bit noise on the GPU; SDPA with padding masks |
| `src/enveda_casmi/crossencoder/batches.py` | Loader: whole candidate lists for training and evaluation, padded to a multiple of 8 (≤ 152), batches cut by a padded-token budget (`TOKEN_BUDGET`, 200k stream tokens: molecules sorted by atom bucket, polarity slots and list length inside windows of 1,600, then filled until candidates x stream width reaches the budget; the remainder of a window stays a short batch), flat atom rows with atom buckets 24/32/48/64/100, polarity-compact neighbour rows with the own-structure exclusion, family dropout, rolled partners, the 1 : 2 world plan; evaluation batches use the same budget |
| `src/enveda_casmi/crossencoder/training.py` | Lightning module (bf16 autocast, fused AdamW, warm-up and cosine, optional compile with the recompile limit raised to 512), held-out metrics per epoch (class 3 read from the class-2 readouts), loaders with prefetch 2 |
| `src/enveda_casmi/crossencoder/metrics.py` | Listwise loss, truth ranks (ties against the truth), reciprocal rank |
| `src/enveda_casmi/crossencoder/worlds.py` | Class-1 world at the spectrum level (query rows and their loose-key re-deposits out of the kNN search and the spectral list, own references), the seeded derangement, query frame |
| `src/enveda_casmi/crossencoder/queries.py` | Joint-model encoding: blended merged-64 probabilities per world, mixed peak tokens, neighbour spectrum tokens, bit embedding |
| `src/enveda_casmi/crossencoder/candidates.py` | Merges spectral, fingerprint and de novo lists into candidate tables over one structure registry, whole lists; class 3 |
| `src/enveda_casmi/crossencoder/atoms.py` | GLACIER atom tokens (fp16 memmap, start and count arrays) |
| `src/enveda_casmi/crossencoder/neighbours.py` | Five nearest labelled structures per polarity by Tanimoto on the GPU, own structure first |
| `src/enveda_casmi/crossencoder/fusion.py` | The context fusion (38 parameters) and the constant one (14): dense tables, L-BFGS fit, 5-fold by structure, L2 path, coverage mask |
| `scripts/adhoc/profile_crossencoder.py` | Stage 0: step, loader and end-to-end timing, memory, optional `torch.profiler` |
| `src/enveda_casmi/crossencoder/sets.py` | The set layout shared by every set builder: eligible labelled spectra, `molecule_table`, `write_set` (`molecules.parquet`, `test.parquet`), the MassSpecGym and validation-row paths |
| `src/enveda_casmi/crossencoder/bits.py` | The bit-noise operator under the training draw (`noised`, called by the model and by the two bit scripts), class-2 bits of a set with the truth's bits, top-64 statistics under noise |
| `scripts/adhoc/build_crossencoder_lists.py` | `select`, `banned` (`--exact-share`), `encode`, `lists`, `windows`: tier A molecules, held-out split, class-1 and class-2 lists by importing `mine_coconut_class2.py` |
| `scripts/adhoc/build_crossencoder_sets.py` | `validation` (the 990 decision molecules as a set directory), `pin` (class 1 held to the 46 decision rows), `control` (2,000 tier B molecules), `check` (rebuilt rows against the decision rows) |
| `scripts/adhoc/calibrate_crossencoder_bit_noise.py` | The `--bit-noise` strength that makes noised in-sample bits match tier A and validation bits |
| `scripts/adhoc/check_crossencoder_bit_flags.py` | Truth leads by flagged bits and by bit cosine, per set, clean and noised |
| `scripts/adhoc/probe_crossencoder_seen.py` | Linear seen-structure probe on frozen GLACIER atom tokens, tier B control against tier A |
| `scripts/adhoc/sample_crossencoder_novo.py` | Merged-64 de novo lists for the held-out molecules with the own structure masked |
| `scripts/adhoc/build_crossencoder_caches.py` | `candidates`, `atoms`, `neighbours`, `queries`, `store` |
| `scripts/adhoc/train_crossencoder.py` | `fit` (including `--roll`, `--bit-noise`) and `score` (own and rolled queries) |
| `scripts/adhoc/fit_crossencoder_fusion.py` | `assemble`, `fit`, `reference`, `read` |

## Run order

Paths: `SET=outputs/experiments/cross-encoder/tier-a`, `VAL=outputs/experiments/cross-encoder/validation`,
`CTRL=outputs/experiments/cross-encoder/tier-b-control`, `STORE=outputs/experiments/cross-encoder/store`, `JOINT` = the
`scripts.pipeline.export_joint` folder of the merged-64 joint model. CPU stages run with `CUDA_VISIBLE_DEVICES= POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 nice -n 19` (`--threads` limits torch and `--workers` the pool decoding; Polars reads its limit only at import, hence the variable).
Estimates are the design's for tier A (lists about 2.5 h CPU, atoms about 0.5 h, joint caches about 15 min GPU, training about 30-45 min a run at 200k tokens a step [est.]: the design's 6 steps/s at 32 molecules did not hold with whole lists) and
[est.] for the validation and control sets, scaled from the rates of the [class-2 refit](class2-ranking/class2-coconut-refit.md) and the visible-test sampling rate (138 s per 400 molecules).
Check the GPU first; nothing below shares it with a training run. `R` stands for `uv run --locked python -m scripts.adhoc`.

0. Profile the step on synthetic batches (`--tokens` of padded stream tokens, `--candidates 128`, `--atoms`, `--polarities`), then again on real caches once step 7 exists: peak memory on the plan's heaviest batches (largest tokens, largest pairs, largest memory proxy) and its median, the plan's distinct shapes, steps/s on 40 distinct real batches cycled (with `--compile` every batch runs once before timing and the compiled graphs are counted; the end-to-end read is skipped), list-width and atom-width histograms, utilisation from `nvidia-smi`. Start at `--tokens 200000`, raise or lower it until the heaviest batch fits the card with margin (the peak is read before the cycled batches are on the GPU), and pass the same value to step 8; apply every speed-up before step 8:
   `R.profile_crossencoder --output outputs/experiments/cross-encoder/profile-synthetic.json`
   (add `--compile`, `--trace outputs/experiments/cross-encoder/trace.json`, `--bit-noise 1.0`), and with
   `--root $SET --store $STORE --workers 6 --output .../profile-real.json`.
1. Molecules and spectra (CPU): `R.build_crossencoder_lists select --output $SET` (`--blocked` defaults to the MassSpecGym labels, fold `train`, matched by the raw InChIKey first block and the metric key; `--mined` defaults to `outputs/experiments/class2-coconut/queries/molecules.parquet` and a missing file is an error; it prints the mined held-out structures kept),
   then the class-1 world: `R.build_crossencoder_lists banned --output $SET --joint $JOINT`. It prints, per split, the molecules, those with a reference spectrum,
   the exact copies and the class-1 share: **the first run must report this class-1 share** (`store` prints it again from `own.npy`); if it is small the class-1 arm
   of training and validation is thin and the 1 : 2 plan falls back to class 2 for the rest.
   - 1v. The validation set (CPU, about 5 min [est.]): `R.build_crossencoder_sets validation --output $VAL` (990 molecules outside the MassSpecGym fold, flags carried from the plain final rows, report `validation.json`; raises on any other count), then
     `R.build_crossencoder_lists banned --output $VAL --joint $JOINT --exact-share 0` (no exact copies) and `R.build_crossencoder_sets pin --output $VAL --joint $JOINT` (about 3 min [est.]): `banned` alone would make every molecule with any
     surviving own bank spectrum a class-1 row (other libraries outside the 2,016 molecules, spectra the filters dropped), so `pin` bans all bank rows of the structure for every molecule that is not a class-1 row of the decision rows (46) and raises, with `validation-pin.json`, if one of those 46 keeps no reference of a query polarity. Run it before step 2v.
2. Lists (CPU, about 2.5 h): `R.build_crossencoder_lists encode --output $SET --world class2`, same with `class1`, then
   `lists --world class2`, `lists --world class1`, `windows`.
   - 2v. The same five commands with `--output $VAL` (about 15 min [est.]); every list is rebuilt on the current bundle, none is read from `tables-64`.
3. De novo lists of the held-out molecules (GPU, about 12 min):
   `R.sample_crossencoder_novo --output $SET --joint $JOINT`.
   - 3v. `R.sample_crossencoder_novo --output $VAL --joint $JOINT --split validation` (GPU, about 6 min [est.]: 990 molecules at the visible-test rate). The saved draw is the validation set's one merged-64 64-sample list; it is also the list the submission 16 reference must use (step 12).
4. Candidates (CPU): `R.build_crossencoder_caches candidates --output $SET`.
   - 4v. The same with `--output $VAL` (about 5 min [est.]).
5. Atoms (GPU): `R.build_crossencoder_caches atoms --output $SET --released <GLACIER best.ckpt> --checkpoint <fine-tuned ten-adduct checkpoint>`.
   - 5v. The same with `--output $VAL` (about 8 min [est.]: about 150k structures).
6. Neighbours (GPU): `R.build_crossencoder_caches neighbours --output $SET --joint $JOINT`.
   - 6v. The same with `--output $VAL`.
7. Queries (GPU, about 15 min for tier A): `R.build_crossencoder_caches queries --output $SET --joint $JOINT`; the validation set's (7v, about 5 min [est.]) with `--output $VAL`; then the store over every set that is scored or trained on:
   `R.build_crossencoder_caches store --sets '["'$SET'","'$VAL'"]' --folder $STORE --joint $JOINT`. The tuple takes a JSON list, because repeating `--sets` does not parse (always every set that is trained or scored: a rebuilt store renumbers its rows and rewrites each given set's `own.npy`, the checkpoint holds neither; rebuild before step 8, not after).
   - 7v. Then `R.build_crossencoder_sets check --output $VAL`: the rebuilt molecules and rows per class against the decision rows, `validation-check.json`; it raises unless there are 990 molecules and 2,026 rows (`pin` already holds the 46 class-1 rows; the JSON counts any molecule that still differs).
   - 7b. Bit-flag check, tier A against validation (CPU, about 5 min [est.]): `R.check_crossencoder_bit_flags --sets $SET --sets $VAL --bit-noise 0.5 --output outputs/experiments/cross-encoder/bit-flags-a-validation.json`.
     Reads, clean (the `--bit-noise .5` of bit-noise.md until step 11b gives a value), how often the truth leads by flagged bits and by bit cosine on tier A against validation; if tier A is cleaner, calibrate noise for it with step 11b (`--source $SET --references $VAL`) and pass the value to step 8.
8. Train (GPU, user-launched, detached): `R.train_crossencoder fit --root $SET --store $STORE --output outputs/training/crossencoder-stage1`,
   and the control `... fit ... --roll --output outputs/training/crossencoder-stage1-rolled`. Dotted options: `--epochs`, `--bit-noise`,
   `--compile`, `--workers`, `--tokens` (the budget from step 0; the same value cuts the validation batches).
9. Score the held-out set and the validation set with both runs: `R.train_crossencoder score --root $SET --store $STORE --checkpoint <run>/checkpoints/best.ckpt --split heldout`
   and `... score --root $VAL --store $STORE --checkpoint <run>/checkpoints/best.ckpt --split validation`.
   The columns `score` and `rolled` are the trained network on own and rolled queries.
10. Stage 2 (CPU, after steps 1v-7v and the validation scores): `R.fit_crossencoder_fusion assemble --root $VAL --scores <validation scores parquet> --split validation --output <dir>`,
    `fit --inputs <dir> --output <fit dir> --test <visible-test rows.parquet>`, `reference --order <shipped order parquet> --output <reference.parquet>` (blocked on step 12),
    `read --inputs <dir> --fitted <fit dir> --reference <reference.parquet> --controls <rolled fit>/oof.parquet --output <read.json>`.
    Rerun `assemble --column rolled` and `fit` for the rolled-query arm; rerun the whole chain on the visible test and the spike-ins for the class-1 guards
    (`read` prints top-1 changes against the reference per class).
11. Before stage 3 (and step 8 if step 7b asks for noise on tier A): the tier B control set and its reads.
    - 11a. The set (CPU and GPU, about 1 h in all [est.]): `R.build_crossencoder_sets control --output $CTRL` (2,000 molecules by seed from the labelled structures outside tier A and validation, with `novel` by `nearest_other`, about 3 min),
      `R.build_crossencoder_lists banned --output $CTRL --joint $JOINT --exact-share 0`, `encode` and `lists` for `class1` and `class2` with `--output $CTRL` (about 25 min),
      `R.build_crossencoder_caches candidates --output $CTRL` (about 10 min), `atoms --output $CTRL ...` (as step 5, about 20 min; the probe needs them) and `queries --output $CTRL --joint $JOINT` (about 8 min). No de novo list, neighbours or store.
    - 11b. Bit-noise recalibration (CPU, about 3 min [est.]): `R.calibrate_crossencoder_bit_noise --source $CTRL --references $SET --references $VAL --output outputs/experiments/cross-encoder/bit-noise.json`.
      `bit_noise` in the report is the value of `--bit-noise` of step 8's `fit`; the report also gives the best strength against each reference alone.
    - 11c. Bit-flag check with tier B, before and after noise (CPU, about 8 min [est.]): `R.check_crossencoder_bit_flags --sets $SET --sets $CTRL --sets $VAL --bit-noise <bit_noise of 11b> --output outputs/experiments/cross-encoder/bit-flags.json`.
    - 11d. Seen-structure probe (CPU, about 10 min [est.]): `R.probe_crossencoder_seen --tier-b $CTRL --tier-a $SET --output outputs/experiments/cross-encoder/seen-probe.json`.
12. Submission 16 reference rows (**blocked on compute**): `R.fit_crossencoder_fusion reference --order <order.parquet> --output <reference.parquet>` is the builder of the reference from an order with the columns `molecule_id` (`m<structure>-<library>`, the set's ids), `class` (`class 1`, `class 2`, `class 3`), `key`, `score` and optionally `member` (a same-formula union member, for read B).
    The order itself needs the shipped recipe (submission 15's `new | old matched` scorer and union, GLACIER v10) run on the validation molecules with the merged-64 de novo list of step 3v, see [blocked](#blocked).

Question 1 of the protocol reads from the held-out run's logged `class2/novel_mrr25` against `class2/novel_rolled_mrr25` (class 2 only) and against the `--roll`
run; the family ablation is `score --drop neighbours flags` (graph only), `--drop atoms neighbours` (flags only), `--drop atoms flags` (neighbours only) and
`--drop atoms` (no graph); the flags family includes the fingerprint-match token, each with `--output`, read as the network arm of `assemble` and `fit`.

## Decisions

- **Probabilities cached whole.** Per (molecule, world) the 4,096 blended probabilities as fp16, not the top-64 ids, because bit noise acts before the top 64,
  the flags and the match token. Class 3 reads the class-2 bits (own structure masked in both).
- **Peak tokens** are the encoder's own mixed memory (`mixed_memory`, at most 128 of width 512, strongest first), not 4 × 32 peaks in groups of four averaged.
- **Bit tokens** use the joint predictor's frozen bit embedding and strength layer (512), projected to 256 by a trained linear; flags are a trained 2-way embedding
  added after a layer norm so the keys of the 64 bit tokens are materialised per candidate (one copy of 64 keys and values a pair), the peak keys once a molecule.
- **Neighbour store** at width 512 (about 3.4 GB at 368k spectra), not 256, projected by a trained linear like the peaks; built only for the rows the neighbour tables
  name. A neighbour spectrum is the mean token plus the 8 strongest peaks (slots 1-8 of the single-spectrum mixed tokens). The analogue store is rebuilt from the
  joint bank's `memory_owners.npy` with `reference_rows`, assumed equal to the shipped bundle's.
- **Neighbours** 5 stored per structure and polarity (over the structures with a reference spectrum of that polarity), one exclusion leaves 4; the tensor carries the
  batch's polarity slots (1 or 2, active polarity first, the side id embedded), a single-polarity query has 36 neighbour tokens, not 72. Classes 2 and 3 drop the molecule's own
  structure and, for the truth candidate, any neighbour at Tanimoto 1 under another key (evaluation raises if one is kept); class 1 replaces the own entry by the molecule's own
  reference of that polarity. The exact-copy molecules exclude nothing in class 1, so the query's own spectrum is in the kNN prior, the spectral list and the neighbours.
- **Class-1 world** at the spectrum level, as the design intends ("the truth's bank spectra other than the query's stay in the store"): per molecule `banned.npz` holds its query
  spectra (the rows of `test.parquet`) and every other row of the structure whose loose key (`probe_spectral_dedup.py`'s rule: corrected precursor and top-5 peaks rounded to .01,
  same cached arrays) equals a query's; its remaining own spectra stay in the kNN prior, the spectral list and the neighbour store, and the best of them per polarity
  (timsTOF, then peak count) is the own reference (`own.npy`). A molecule is a class-1 row when it has a reference of a query polarity; a structure with one spectrum cannot be, except
  through the exact copy. The exact copies are 15% of the class-1 rows (`quota = .15 / .85 x` the genuine class-1 molecules), drawn by the `banned` stage among the molecules that
  have no reference but a query spectrum in the bank, and they ban nothing. Each molecule has a unique negative structure id (-3 - index) so the kNN search can look its banned rows up
  (`Exclusion`, `masked_search`: a copy of `EmbeddingMemory.search` with the extra mask). `mine_coconut_class2.encode` is reused by patching `truth_ids`, `SpectralIndex` and
  `EmbeddingMemory.search` for the duration of the call. Training, validation, `score` and `assemble` keep class 1 only for these molecules. The query caches need no other change: the mixed peak
  tokens do not read the kNN prior, the class-1 probabilities read `banned.npz`.
- **Atom tokens** under one fixed condition ([M+H]+, missing energy, Orbitrap) from the fine-tuned conditioned GLACIER; structures outside 3-100 heavy atoms or that fail
  featurization have no atom tokens (count 0) and read as a dropped family.
- **Family dropout** per pair: atoms and neighbours are masked from the stream, flags are zeroed and the fingerprint-match token masked (one family), peaks are masked from that pair's cross-attention. Peak tokens are also
  dropped at random at 30% each step in training.
- **Bit noise**: `--bit-noise S` draws a strength per molecule and step from U(S/2, S) and applies `noised_bits` of `modular/joint.py` (true bits dropped at .2 S, a batch
  partner's bits injected by max at .25 S); `bits.noised` is the one function of that draw, called by the head and by the two bit scripts. 0 is off.
  `calibrate_crossencoder_bit_noise.py` scans S under that same draw (0 to 1.5 in steps of .05, 4 draws a molecule) on the class-2 probabilities of the in-sample control set
  and compares, for novel and relative molecules apart, the top-64 recall, false mass and confident false tokens (p ≥ .5) of bit-noise.md's calibration with the same statistics on tier A and on validation
  (squared relative gaps, the mean over the three statistics and two strata). The output `bit_noise` is the S with the smallest mean gap to both references at equal weight; the
  best S against each reference alone is reported beside it, so a disagreement between tier A and validation is visible and not averaged away. Truth-first by bit cosine is the
  bit-flag check, not the calibration target.
- **Validation set** = a set directory in tier A's layout, built by `build_crossencoder_sets validation` from the plain final rows of the 2,016 validation molecules (`source == validation`):
  reused are their identity and flags (`novel`, `documented`, `coconut` as carried, not recomputed: `mine.nearest_other` measures against every labelled structure, the tables used the nearest
  training structure, and recomputing would move the 26 / 470 / 250 board-like rows) and the raw spectra of those molecules in `train.parquet`; the 990 outside the MassSpecGym fold come from the
  labels file and must equal the rows' `eligible` flag (raises otherwise). Everything else is rebuilt by the shared stages on the current bundle and the merged-64 joint model:
  banned rows and own references (`banned --exact-share 0`, then `build_crossencoder_sets pin`: no exact copies, and class 1 is pinned to the decision rows' 46 molecules, the others get every bank row of their structure banned,
  because the bank also holds other libraries outside the 2,016 molecules and spectra the filters dropped, which `banned` alone would turn into extra class-1 rows), the spectral and fingerprint lists, the de novo list (`sample_crossencoder_novo --split validation`, 64 samples), candidates, atoms, neighbours, queries.
  Not reused: `tables-64`, the unified rows and `joint-novo/v4-64` (submission 12's joint list; the only merged-64 validation draw on disk is `novo-2016/novo-16.parquet`, 16 samples),
  and the `s15` reciprocal ranks in `final-rows-plain.parquet`, which are not the submission 16 reference. The bank is complete (`export_joint.bank_memory` holds out nothing), so
  validation structures have their other-library spectra there, as at inference. `build_crossencoder_sets check` reports the rebuilt rows per class against the decision rows (990 / 990 and the 46 class-1 rows) and
  raises unless there are 990 molecules and 2,026 rows; a decision class-1 molecule whose reference does not survive (deduplicated by peak hash in the bank, or of the other polarity) stops `pin` first. The validation spectra are not de-duplicated by peak hash within a structure as `probe_same_molecule.validation_spectra` does.
- **Control set (tier B)**: 2,000 (structure, library) molecules by seed from the labelled structures that are neither in the tier A source (`probe-isomer-negatives-20k`) nor validation, with test-adduct
  spectra of at least `min_peaks`, split `control`, `novel` by `nearest_other`, class-1 and class-2 worlds, no de novo list. It is the in-sample twin of the design for the bit reads and the probe;
  stage 3's 100k tier B builder is not written.
- **Bit-flag check** (`check_crossencoder_bit_flags.py`): per set, in the class-2 world and over the molecules whose truth is listed (2,000 by seed a set), the share of molecules where the truth has strictly more of
  the 64 flagged bits (`bit_flags` of the model, padded tokens excluded) than any other candidate, and strictly the highest bit cosine (`match_features`), ties against the truth, plus the share of the
  64 flagged bits the truth has and the share of its bits that are flagged; in the whole list and in the database candidates only (spectral or fingerprint list, so the sets with and without a de novo list
  compare), for all, novel and COCONUT molecules; clean and under the bit noise (two seeded draws). The 32.6% / 26.2% of the refit are leads among the scorer table's candidates of another encoder, so only the
  differences between sets here are comparable with them.
- **Seen-structure probe** (`probe_crossencoder_seen.py`): positives are the truths of the control set's molecules (GLACIER fitted them), negatives their same-formula pool decoys (`labelled < 0`, in the fingerprint list, not de novo;
  a labelled decoy is seen too), each structure the mean of its atom tokens, structures without atom tokens skipped; a standardised, class-balanced L2 logistic probe, read out of fold (5 folds by structure) on the control set and with the probe
  fitted on all of it on tier A's truths and their own pool decoys. Reported per set: AUC, the share of molecules whose truth outscores every decoy, the median score of truths and of decoys, and for tier A the
  position of its truths and decoys between the control's decoys (0) and truths (1). Tier A truths near the control's truths read as the chemistry of labelled molecules; near its decoys, as a memorisation signature.
- **Rolled partner**: a seeded cyclic derangement repaired by rounds of swaps until every partner has a different structure and a truth Tanimoto below .7, an error otherwise (`roll_partners`); polarity and
  neighbours stay the molecule's own. Used for the rolled-trained control (`--roll`) and the `rolled` score column.
- **Whole lists in training and evaluation**: every candidate of a molecule's list (up to 152, padded to a multiple of 8; no de novo candidates in training lists), molecules whose truth is not listed in a world have no training rows in it. Held-out sets keep every candidate, de novo ones included.
- **Batches by token budget**: a batch is filled with molecules until candidates x padded stream width (2 + atom bucket + 36 per polarity slot, the shapes the loader builds) reaches `--tokens` (default 200k; memory of the head grows with stream tokens and pairs, and the token count of a 32-molecule batch varies about 4x). The loss is a mean over molecules, so batches of different sizes weigh molecules equally per batch; `val_check_interval` stays `steps // epochs`. The number of distinct padded shapes is bounded by 16 list widths x 5 atom buckets x 2 slots plus the transition batches of each window; the profiler reports the count of the real plan.
- **MassSpecGym match**: a structure is out when the raw `inchikey14` first block of any of its spectra or its metric key is in the MassSpecGym training fold (`sets.blocked_structures`), as the decision rows' `eligible` does; tier A, tier B and validation use it, validation selects on the rows' `eligible` flag and reports the molecules where the two disagree.
- **Training plan**: each epoch visits every training molecule once, its world drawn class 1 : class 2 = 1 : 2 among the worlds where the truth is listed (class 1 needs a reference);
  the molecules are shuffled, cut into windows of 1,600, sorted inside a window by the atom bucket of the list's largest structure, dual polarity and list length, filled into batches by the token budget and the batches shuffled.
  Validation once per epoch on the held-out molecules, batched by the same budget: class 1 once, class 2 with and without rolled queries, class 3 from the class-2 readouts with the truth removed from the list
  unless the de novo list has it; the best class-2 novel MRR@25 is kept. A held-out molecule whose truth is not listed counts
  0 in the ranks and is excluded from the loss.
- **Held-out set**: the mined held-out structures plus a seeded draw up to 2,000 structures from tier A, split by structure; novel = nearest other labelled structure below
  Tanimoto .7 (as `mine_coconut_class2.select`).
- **De novo lists** (top 25 by `rank_by_count`, as inference) for the held-out molecules come from a new sampler that masks the own structure in the encoder's kNN prior, because `joint_novo.py` fixes the structure id to
  -2 for every spectrum, which would give class-1 bits. One draw serves the three worlds.
- **Ranks**: truth ranks count equal scores against the truth, in the network metrics and in `fusion.ranks_of`; `top_keys` orders ties the same way; every join feeding `ranked.parquet`
  keeps the left order and the packed table carries the keys.
- **Fusion**: in classes 2 and 3 the truth is not `labelled`, and in class 3 it has none of the six database priors (missing values, `log_cid` 9.5), as hidden truths do;
  rows without candidates stay in `rows.parquet` and score 0; the reference ranks start at 1; priors and lists standardised on validation; fitted on all plain rows (not only board-like ones) with class weights .17/.45/.38 and 80/20 COCONUT inside class 2;
  L-BFGS in float64, penalty path 0 to 10 on the context slopes, the largest penalty within 1e-4 nats of the best out-of-fold loss; the context fusion ships only when its out-of-fold
  board-like MRR@25 beats the constant one; a context value is dropped when fewer than half of the test values lie inside validation's 5-95% range.
  `neighbour_tanimoto` is the largest Tanimoto between a candidate and the top 5 spectral candidates (identical structures excluded); `non_protonated` is the share outside
  [M+H]+ and [M-H]-.
- **Speed**: bf16 autocast (the reader's logit and the match features in fp32), fused AdamW, TF32 matmuls, `scaled_dot_product_attention` with boolean masks, lists padded to multiples of 8,
  five atom buckets and token-budget batches so `--compile` sees a bounded set of shapes, flat atom rows scattered on the GPU, bit keys and values projected once a layer with the flag shifts added by gather, the
  neighbour store and the bit table resident on the GPU, loader workers with prefetch 2. Compile stays an option until the profile shows its gain.

## Blocked

- **Nothing was run.** Shapes, argument names and the interplay with the existing modules (`mine_coconut_class2.encode` patched for class 1, `EncoderOutputs` fields,
  `Glacier.embedding`, `reference_rows`) are checked by reading only; expect a first-run fix list. Stage 0's synthetic profile is the first thing to run. The validation and control set builders, the
  bit scripts and the probe are the same: `ruff` and `py_compile` only.
- **Submission 16 reference rows** do not exist, and it is the one piece that stays blocked on compute. `reference` (step 12) converts a finished order (`molecule_id`, `class`, `key`, `score`, optional `member`) into
  `reference.parquet`; reads B and C need the `member` column and a second reference. The order needs the shipped recipe on the validation set's merged-64 list `$VAL/novo.parquet` (step 3v; its columns are `molecule_id`, `novo_smiles`, `novo_counts`, `samples`, not the `structure`, `library`, `novo_keys` that `probe_joint_novo_tables.py --novo` reads, so a conversion is also unwritten) and the set's own lists:
  a candidate table per molecule, the gated scorer, GLACIER and MIST statistics and the same-formula union, and the union logit, none of it cheap. The pieces exist, run on `tables-64`: `probe_joint_novo_tables.py --novo` writes the
  tables for another de novo list, `refit_coconut_class2.py` reads its tables from `REFIT_JOINT`, `probe_gbdt_plain_final.py` from `GBDT_TABLES`, and `probe_gbdt_class2.scorer_stage` raises on a candidate without a saved
  submission-15 score, which every new merged-64 de novo candidate is. One link is missing: `final_stage` keeps reciprocal ranks only (`final-rows-*.parquet`), so an exporter of the top 25 keys, the final scores and the union membership
  of each (molecule, class) must be written when the compute exists. Until then reads A-E and the top-1 changes have no reference; the `s15` arm of `final-rows-plain.parquet` is not a substitute (submission 12's list).
- **Lists bundle**: `store.BUNDLE` (`gate-512-b3-gated-full`, as in `mine_coconut_class2.py`) is the one default of every stage; the design asks for the current bundle, so pass `--bundle` to all of them.
- **Risks the fixes add, unrun**: the `banned` stage and `Store` both rebuild `own` from `banked_spectra`, so they must see the same joint folder; the class-1 share may be small (see run order, step 1) and the
  validation class-1 rows may not all keep a reference (`pin` raises, step 7v reports); `torch.compile` meets the batch shapes of the plan (up to 160 classes plus transition batches, limit 512 graphs; keep the option only if the real-batch profile gains with a bounded graph count, else delete it); the 200k-token default is a guess until step 0 reads the heaviest batch; the flag-shift keys and the flat atom scatter are new code paths of the head;
  the 12-minute de novo estimate and the 40-batch profile are guesses; every `[est.]` of the validation and control steps is a scaling from other runs.
- **Not built**: the neighbour-exclusion assertions (by construction in the loader, not asserted), stage 3's 100k tier B builder and its in-training use of the recalibrated noise (the control set serves the reads), stage 3 onwards,
  class-1 guard sets (visible test, spike-ins) beyond running the same chain on them.
- **De novo lists in training** are absent by design (held-out and validation sets only); class-3 training is not run.

## Pending edits to existing files

The two index edits below are applied (2026-11-16); the rest are standing rules.

- `docs/ongoing/INDEX.md`, new rows at the top of the table (the second for the review note):

  ```
  | Following the implementation of the spectrum-graph cross-encoder ranker (stages 0 and 1 of the deep-ranker plan): files, run order from the stage-0 profile to the rolled-control training and the fusion fit, decisions, blocked items | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | Reviewing the cross-encoder implementation before its first run: 38 findings in two reviews (25 and 13) with the outcome of each fix, the resolved guesses | [Cross-encoder review](../../research/review/2026-11-16-cross-encoder-review.md) |
  ```

- `scripts/adhoc/INDEX.md`, six rows (alphabetical by script; the questions are the CLI descriptions) and, appended after them, the four rows of the validation, control, bit-noise and probe scripts (applied, same format):

  ```
  | [build_crossencoder_caches.py](build_crossencoder_caches.py) | What does the cross-encoder read for a set of molecules? Stages `candidates` (candidate tables of the three worlds over one structure registry, whole lists, the seeded derangement), `atoms` (GLACIER atom tokens), `neighbours` (five nearest labelled structures per polarity by Tanimoto), `queries` (joint-model blended probabilities per world, mixed peak tokens, bit embedding) and `store` (neighbour spectrum tokens, each molecule's own class-1 reference and the class-1 share) | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | [build_crossencoder_lists.py](build_crossencoder_lists.py) | Which molecules and candidate lists does the cross-encoder train and hold out on? Stages `select` (tier A molecules, COCONUT and not, pool held-out split), `banned` (class-1 world at the spectrum level: banned rows, references, the exact-copy draw, the class-1 share), `encode` and `lists` (class 1 and class 2, by importing `mine_coconut_class2.py`), `windows` (structures within 10 ppm) | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | [fit_crossencoder_fusion.py](fit_crossencoder_fusion.py) | Does the network improve the final order, and does the query context earn its parameters? Stages `assemble`, `fit` (38-parameter context fusion and 14-parameter constant fusion, 5-fold by structure, L2 path, coverage check), `reference` (shipped order as reference rows) and `read` (reads A-E, controls, top-1 changes) | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | [profile_crossencoder.py](profile_crossencoder.py) | How fast can the cross-encoder train? Stage 0: step, loader and end-to-end timing on synthetic batches or 40 distinct cached batches, memory, atom-width histogram, wait share and GPU utilisation, optional `torch.profiler` | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | [sample_crossencoder_novo.py](sample_crossencoder_novo.py) | What de novo candidates does the joint model give the held-out molecules without their own structure in the kNN prior? Merged-64 recipe, 64 samples cut to the top 25, one draw for every world | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | [train_crossencoder.py](train_crossencoder.py) | Does the cross-encoder head learn to read spectra, against a head trained on rolled spectra? Lightning training with `--roll` and `--bit-noise`, per-epoch held-out metrics (class 3 from the class-2 readouts), and scoring of a split with own and rolled queries | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | [build_crossencoder_sets.py](build_crossencoder_sets.py) | Which molecules does the cross-encoder validate and control on? Stages `validation` (the 990 decision molecules outside MassSpecGym training as a set directory, flags carried from the plain final rows), `control` (2,000 tier B molecules outside tier A and validation, the in-sample twin) and `check` (rebuilt rows per class against the decision rows) | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | [calibrate_crossencoder_bit_noise.py](calibrate_crossencoder_bit_noise.py) | Which `--bit-noise` makes in-sample bits read like held-out bits? Scans the strength under the training draw on the control set's class-2 bits and matches top-64 recall, false mass and confident false tokens of novel and relative molecules to tier A and validation | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | [check_crossencoder_bit_flags.py](check_crossencoder_bit_flags.py) | Does the truth lead by its flagged bits more often in sample than held out? Per set, clean and noised: truth leads by flagged bits and by bit cosine, shares of flagged bits, in the whole list and in database candidates | [Cross-encoder implementation](cross-encoder-implementation.md) |
  | [probe_crossencoder_seen.py](probe_crossencoder_seen.py) | Do frozen GLACIER atom tokens carry a seen-structure signature? Linear probe of tier B truths against same-formula pool decoys, scored on tier A truths and decoys | [Cross-encoder implementation](cross-encoder-implementation.md) |
  ```

- `docs/data/registry.md`: no row while the caches stay under `outputs/experiments/cross-encoder/` (`just data-check` scans `data/external`, `data/prepared`, `outputs/bundles`
  and `outputs/kaggle`). Add one row per cache directory (`tier-a`, `validation`, `tier-b-control`, `store`) if they move under `data/prepared`, with this note as the builder reference.
- `RULE_VERSIONS` in `src/enveda_casmi/config.py`: no change. The new caches are not named by config hashes; add a `"crossencoder": 1` entry only when they move into
  `data/prepared` under the versioned naming.
- `docs/ongoing/INDEX.md` and this note stay in sync with the stage results; on finishing stage 1, preserve the findings in the design doc and delete this entry.
- Existing scripts: none outside the cross-encoder files is extended. `scripts/adhoc/mine_coconut_class2.py` is imported (`encode`, `lists`, `nearest_other`, `structure_holder`, constants), so renaming
  any of those breaks `build_crossencoder_lists.py`.
