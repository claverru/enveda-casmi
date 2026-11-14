# Stage-4 chain efficiency review, 2026-11-12

Read-only review of `outputs/experiments/stage4/queue-stage4.sh` before its first run on all 14,839 fold-0
validation-library molecules. Nothing was edited or run on the GPU. Timings come from tonight's 2,021-molecule chain
(`outputs/training/logs/chain-512.log` and the per-job logs' progress bars) scaled by 7.34; two CPU timings were taken
on 200 SMILES. `train_stage4.py` has never run, so its time is a flop estimate, not a measurement.

## Verdict

The chain should take about 4 h 35 as queued, and about 3 h 30 with the equivalent fixes below. One fix carries most
of it: `probe_candidate_tables.py` re-runs RDKit tautomer canonicalisation, single-threaded, on generated SMILES that
generation already fingerprinted (44 of the table job's 70 minutes, with the GPU and 31 cores idle). De novo
generation (71 min) is the largest stage and has no result-preserving cut. No step exceeds 39 GB, but
`probe_unified_list.py` reaches about 21 GB and `probe_candidate_tables.py` about 18 GB, so neither should share the
machine with another large job (13 GB is in use tonight).

## Time by stage at 14.8k molecules

| Stage | 2,021 molecules | 14.8k as queued | Where the time goes |
|---|---|---|---|
| `ft-512-x0` | 46 min | 46 min | training; validation stays at 512 molecules |
| `probe_unified_list` | 12:09 | ~80 min | de novo 71 (36 s per 128 molecules, GPU-bound), bank 1.5, pool fingerprint list 3, rest 4 |
| `probe_preranker` | 4:47 | 5 min | capped at 2,048 molecules; bank 1.5, windows 2 |
| `probe_fingerprint_depth` | 3:37 | ~12 min | bank 1.5, pool lists ~10 (CPU bit decoding, GPU waits) |
| `probe_spectral_dedup` | 1:46 | ~3 min | bank 1.5 |
| `probe_candidate_tables` | 11:42 | ~70 min | structures loop 44, pool decoding ~10 (30 workers), fragments 6 (28 workers), tables loop 5, bank 1.5 |
| `train_stage4` | never run | ~35 min (±2×) | ~1,530 steps × 5 epochs at 16 rows × 96 candidates × 96 tokens; bank 1.5, table reads 2 |
| `fit_candidate_scorer` | 0:14 | ~2 min | 6 full-batch fits, 4 threads |
| export, refresh | 2 min | 2 min | bank refresh |
| `run_bundle_evaluation` × 2 | 5:26 each | ~15 min | each refits the scorer (~2 min) and runs both inferences |

## Fixes, ranked

Line numbers refer to the repository scripts and to the code copy `outputs/experiments/stage4/code/enveda_casmi`.

| # | Fix | Where | Saved | Equivalent | Risk |
|---|---|---|---|---|---|
| 1 | Stop re-canonicalising generated SMILES in the structures loop | `scripts/adhoc/probe_candidate_tables.py:92-95`, `:204-214` | ~42 min | exact | low |
| 2 | Build the kNN bank once per checkpoint | `build_banks` calls: `probe_unified_list.py:401`, `probe_preranker.py:78`, `probe_fingerprint_depth.py:73`, `probe_spectral_dedup.py:71`, `probe_candidate_tables.py:139`, `train_stage4.py:191` | ~7.5 min | rounding | low to medium |
| 3 | Decode pool bits without the dense float32 CPU detour | `data/dataset.py:93-104`, `inference/retrieval.py:207-217`, `:322` | ~6 min | exact | medium (inference path) |
| 4 | Run `probe_preranker` beside `probe_unified_list` | `queue-stage4.sh` (the two `job` lines after `ft-512-x0`) | ~5 min | exact | medium (shares the GPU with generation) |
| 5 | Reuse the queue's scorer in both evaluations | `scripts/adhoc/run_bundle_evaluation.py:52-66` | ~4 min | exact | low |
| 6 | Move the per-row table loop into the worker pool | `scripts/adhoc/probe_candidate_tables.py:236-272` | ~4 min | exact | low to medium |
| 7 | Cache the pool gap offsets in the unified fingerprint list | `scripts/adhoc/probe_pool_prior.py:249-252` | ~2 min | exact | low |
| 8 | Project the spectrum keys and values once per molecule in the head | `modeling/ranker.py:27-31`, `modeling/attention.py:70`, `scripts/adhoc/train_stage4.py:121-123` | ~3-5 min | rounding | medium (unmeasured) |
| 9 | Score the linear and head bundles from one candidate pass | `scripts/pipeline/predict.py:46-56`, `run_bundle_evaluation.py:78-106` | ~5 min | exact | medium |

### 1. Generated SMILES are canonicalised twice

`fingerprint_bits` calls `canonical_molecule` (RDKit tautomer canonicalisation) for each of the 25 listed de novo
candidates of every molecule, in the main process. Measured at 9.6 ms per SMILES on 195 of tonight's generated SMILES
(fingerprint 0.03 ms, parse and formula 0.08 ms), which matches the loop's 179 ms per molecule (6:01 for 2,021). At
14.8k that is 44 minutes on one core. Generation already computed the same bits from the same SMILES
(`inference/generation.py:65-73`, `Candidate.bits`), and `probe_unified_list.py:223-229` holds them, then drops them.

- Preferred: write each candidate's on-bit indices as a `novo_bits` list column in the unified `rows.parquet`
  (`probe_unified_list.py:315-334`); the depth and dedup probes copy rows with `with_columns`, so the column carries
  through, and the table probe reads it instead of calling `fingerprint_bits`. The loop drops to under a minute.
- Smaller change: map `fingerprint_bits` over the unique SMILES in the existing spawn pool before the loop (~2 min).

### 2. The bank is rebuilt six times

Every script encodes the 2.4M bank spectra again (1,184 batches, 1:33 each) for the same checkpoint and the same
held-out set. Save `memory.embeddings` and `memory.owners` after the first build (about 2.6 GB in bf16) and load them
in the other five. The same GPU and code give the same values up to bf16 kernel nondeterminism. `last.ckpt` may
already hold this bank (validation refreshes it before the final save, and `load_module` only strips `owners`), but
that needs one `allclose` check before relying on it.

### 3. Pool bit decoding is CPU-bound

`BitGaps.fingerprints` builds a dense float32 array (512 MB per 32,768 candidates), `RetrievalPool.joined` copies it,
then it is sent to the GPU. This is about 0.2 s per chunk with the GPU idle: ~10 minutes of the depth probe at 14.8k
and most of the pre-ranker's 2-minute window loop. Decoding as uint8 without the `joined` copy when every id is a
graph row, or on the GPU as `probe_pool_prior.pool_fingerprints` does, gives the same bits. Callers that use the
array directly need a `.float()` (`probe_preranker.py:122`) or already convert (`retrieval.py:342`,
`ranking.py:148`).

### 4, 5, 9. Queue order and evaluations

- `probe_preranker` depends only on the checkpoint, so it can start in the background when `probe_unified_list`
  starts. It is CPU-bound and takes about 4 GB of VRAM beside generation.
- `fit_candidate_scorer` (CPU, 4 threads) can likewise run beside `train_stage4`.
- `run_bundle_evaluation` refits the scorer from the tables each time; the fit is deterministic, so both refits
  reproduce `fit-scorer-x0-512/scorer.json`. A `--scorer` option that skips the fit saves both.
- The two evaluations differ only in `ranker.pt`: generation, lists and fragments are computed twice with the same
  seed. One inference pass that writes both submissions would halve the 11 minutes of inference.

### 6, 7. Smaller loops

- The tables loop builds one Polars frame per row in the main process (102 rows/s; 31k rows at 14.8k).
- `pool_fingerprints` recomputes `count_offsets` over all 85.8M gap counts (0.7 GB) on every chunk. The unified
  fingerprint list it serves is also overwritten later by `probe_fingerprint_depth`, as the unified spectral list is
  by `probe_spectral_dedup`; both survive only in the unified `summary.md`.

### 8. Stage-4 head

- `train_stage4.py:122-123` passes `values[owners]`, so `cross_attention` projects each molecule's 128 spectrum
  tokens once per candidate (96 times) in both layers: about 15% of the forward flops.
- `molecule_tokens` (`train_stage4.py:93-102`) collates and encodes the frozen spectra on the main thread at every
  step; each molecule is encoded about 20 times over the run. Caching the tokens costs 1.9 GB of VRAM.
- Measure the first run before changing either: the 35-minute estimate is not a measurement.

## What cannot be cut without changing results

De novo generation: 32 samples × 50 steps for 14.8k molecules, already overlapped with RDKit workers. Fewer samples,
fewer steps, or larger molecule batches (better size bucketing, different random draws) all change the lists.

A restructure would recover about 40 more minutes: the pre-ranker, depth lists, dedup lists, pool decoding and
fragment scoring of spectral and fingerprint candidates do not depend on de novo output and could run while the GPU
generates. It needs the row files split by list and shares 32 cores between two jobs; not a change for this run.

## Peak RAM at 14.8k molecules

| Step | Peak | Main terms |
|---|---|---|
| `ft-512-x0` | as tonight's fine-tunes | unchanged by the held-out size |
| `probe_unified_list` | ~21 GB | de novo bits kept as float32, 16 KB × 26 candidates × 14.8k = 6.4 GB (`:223-229`); `labelled.cpu()`, 273,615 × 4,096 float32 = 4.5 GB (`:269`); 16 persistent RDKit workers ~4 GB; pool masses and orders 2 GB; process 3 GB |
| `probe_preranker` | ~9 GB | 12.9M window rows × 9 float64 twice; constant at 2,048 molecules |
| `probe_fingerprint_depth` | ~8 GB | pool masses, order and offsets 4-5 GB; 0.5 GB chunks |
| `probe_spectral_dedup` | ~5 GB | |
| `probe_candidate_tables` | ~18 GB | pool bits: ~1.25M unique rows × 4,096 bool = 5.1 GB, doubled while `np.concatenate` runs (`inference/ranking.py:146-151`); generated bits 1.5 GB; 30 decode workers up to ~5 GB transient; 28 fragment workers ~3.5 GB; tables 2.6 GB |
| `train_stage4` | ~10 GB | 4M-row tables sorted and re-ranked (copies of 1.3 GB), bits dictionary ~1 GB |
| `fit_candidate_scorer` | ~5 GB | |
| evaluations | as tonight | |

Scaling used: 171,144 unique pool candidates and 545,944 table rows at 2,021 molecules.

Two cheap reductions, both exact:

- `probe_unified_list.py`: keep `np.packbits` of each candidate's bits (0.2 GB) or compute `novo_scores` when the
  batch is generated, and index `labelled` on the GPU for the listed structures instead of copying all of it. Peak
  falls to about 10 GB.
- `inference/ranking.py:146-151`: fill a preallocated boolean array instead of concatenating a list. Peak falls by
  5 GB.

## Checked and fine

- Nothing is quadratic in molecules: windows are searched on sorted masses, lists are batched by 64 molecules, and
  the per-molecule Python loops (spectral lists, loose keys, evaluation rows) take seconds at 14.8k.
- `--validation.molecules 2048` keeps the pre-ranker table at 12.9M rows; with `$ALL` it would be 95M rows.
- Labelled-bit unpacking stays in uint8 on the GPU (2.4 GB for 150k structures).
- `export` under `PYTHONPATH=$CODE` copies the stage-4 code copy into the bundle, so `gate-x0-head` finds `head.py`.
- `formulas.candidate_formulas` is cached and takes under 3 ms; generation is not waiting on it.

## Applied 2026-11-12 evening

- Fix 1, the smaller variant: `probe_candidate_tables.py` computes the generated candidates' fingerprints once per
  (key, SMILES) in the spawn pool before the structures loop; checked identical to the serial call.
- The unified-list RAM fix: `probe_unified_list.py` keeps de novo bits packed (`np.packbits`, unpacked to float32
  per molecule; the generation bits are float32 0/1, so exact) and gathers spectral neighbours' bits on the GPU
  per molecule instead of copying the whole labelled bit matrix to the CPU.
- Fix 2, exact variant: `probe_same_molecule.cached_banks` builds the kNN bank once per checkpoint and bank rows
  and saves the bank slots (`outputs/training/banks/`); the six chain scripts load it. Round-trip checked identical.
- `probe_unified_list.py` builds the de novo lists only; the spectral and fingerprint lists it used to build were
  overwritten by `probe_spectral_dedup.py` and `probe_fingerprint_depth.py`. Toy-input check of the row assembly.
- Not applied: fixes 3-9 and the table-probe concatenation (rounding-level, medium risk, or a few minutes each).
- Per-depth evaluation chains dropped from the encoder-depth queue: stage 4 evaluates the chosen depth.
