# Kaggle inference speed: the hidden run

What the hidden-size run costs and where its time goes, after the [verified speed-ups](verified.md).

## Hidden run

The scored rerun takes 1.5-2 h more than the visible commit run: submission 15 v2's kernel ran 23 min (joint 493 s,
plain predict 887 s) and scored 2 h 15 min after submitting; submissions 13 and 14 show the same gap. The visible set
never reaches the open regime; on the hidden set nearly every molecule is gated into the GLACIER formula-union rerank
(up to 2,000 pool members a molecule through graph decoding, canonical SMILES, GLACIER at two energies, MIST and the
match statistics).

`claverru/casmi-pseudo-hidden-diagnostic-gpu` (Submission session, T4 × 2, 50 molecules with 6-16 spectra,
`claverru/casmi-pseudo-hidden`, gate 1.01, `outputs/kaggle/pseudo-hidden-diagnostic/result-gpu`):

| Step | Seconds | Peak GPU 0, GiB | Min MemAvailable, GB ↑ |
|---|---:|---:|---:|
| Joint, two GPUs | 320 | 7.1 | 15.3 |
| Plain predict | 1,038 | 8.1 | 22.0 |
| Overlay predict | 895 | 8.1 | 14.4 |
| Overlay predict alongside the joint step | 1,052 | 14.5 | 6.2 |

In both predicts the union shards take 8 min 10 s for 50 molecules (3 shards), mostly GLACIER prediction at
165-195 structure requests a second, so 400 molecules scale to the 2 h. That rate matches GLACIER's per-molecule
featurization in pure Python (all-pairs path loop) on the 4 loader workers, with the GPU waiting.

### Hidden size, predict after the joint step

`claverru/casmi-hidden-sequential-t4` (2026-11-16, T4 × 2, `outputs/kaggle/hidden-repro/result-sequential`): v1's
notebook on `claverru/casmi-pseudo-hidden-400` with the gate forced to 1.01 and the vectorized GLACIER features
(version 1), predict (the overlay code) launched after the joint parts are merged. It completed: joint 570 s, predict
3,636 s, together 4,217 s (70 min). Peak GPU 11.2 GiB (the joint step), lowest MemAvailable 12.8 GB during predict.

| Predict stage | s ↓ |
|---|---:|
| GLACIER reorder, all | 3,002 |
| GLACIER model `predict` (9,253 batches of 64, GPU 0) | 1,617 |
| Formula members, graph names | 744 |
| `molecule_candidates` | 619 |
| Match statistics (241,509 calls) | 241 |
| Pool structures | 208 |
| MIST features | 178 |
| Canonical SMILES | 85 |

During predict GPU 0 averaged 63% busy, GPU 1 idle and the CPUs about 50%; GLACIER ran at 160-218 requests/s, as
before the featurization change, so the model step is the limit.

### GLACIER on both GPUs

`claverru/casmi-glacier-gpu-check-t4` (T4 × 2, `outputs/kaggle/glacier-gpu-check`): `predict_conditioned` on 24,000
rows (6,000 bundle structures, `[M+H]+` and `[M-H]-`, 20 and 40 eV, QTOF), after a warm-up.

| Setup | Rows/s ↑ | Identical rows | Peak GiB, GPU 0 / 1 |
|---|---:|---:|---|
| Batch 64, one T4 (shipped) | 344.5 | 24,000 | 1.55 / 0 |
| Batch 64, two T4s (`multi.py`) | 604.4 | 24,000 | 1.56 / 0.94 |
| Batch 256, one T4 | 329.2 | 1,354 | 4.03 / - |
| Batch 256, two T4s | 608.7 | 1,354 | 4.03 / 4.02 |

Batches alternate between the two GPUs, each with its own model copy, so every row is computed as before. A larger
batch gains nothing and changes the predictions (padding and bf16), so it stays at 64. `predicted_batches` in
`src/enveda_casmi/glacier/model.py` now uses every visible GPU. As shipped code (`claverru/casmi-glacier-src-check-t4`,
shipped and new `model.py` in separate processes, the same 24,000 rows): identical 24,000 of 24,000, 347.3 → 597.3
rows/s, GPU 1 peak 0.94 GiB. Predict must see both GPUs, so it runs only after the joint step.

Inside `predict` (`claverru/casmi-glacier-profile-t4`, `outputs/kaggle/glacier-profile`, one T4, 100 batches of 64
from 1,600 bundle structures): 164.9 ms a batch, of which intensities 59%, breakpoints 27%, `patterns` 9%, embedding
5%. CUDA time ≈ CPU time, so the GPU is busy with real work. Matrix products run in fp32 SGEMM (`volta_sgemm`) and, in
the bf16-autocast intensities, through `magma_sgemmEx` (30% of CUDA time): the T4 has no bf16 tensor cores, and bf16
attention falls back to the math path (19%). Exact speed-ups beyond the second GPU are exhausted; fp16 tensor cores
would change the predictions.

fp16 (`claverru/casmi-glacier-fp16-check-t4`, `outputs/kaggle/glacier-fp16-check`, one T4, 7,140 rows: 1,600 bundle
structures and the true structures of the 400 stand-in molecules; shifts are of the five match statistics against
those molecules' 740 measured spectra under the listed adducts):

| Variant | Rows/s ↑ | Cosine to shipped, mean / min | Statistic shift, mean / p99 |
|---|---:|---|---|
| Shipped (fp32, bf16 intensities) | 396 | 1 / 1 | 0 |
| fp16 intensities | 675 | 0.99999 / 0.9991 | 0.0004 / 0.002-0.011 (`strong_absent` p99 0.0625, one peak in 16) |
| fp16 embedding and intensities | 690 | 0.99922 / 0.866 | 0.001-0.006 / up to 0.048 |

fp16 everywhere overflows in `breakpoints` (the mask constant). The embedding variant is rejected. Ranking check of fp16
intensities on the 400 stand-in molecules (`claverru/casmi-glacier-fp16-ranking-t4`, `outputs/kaggle/glacier-fp16-ranking`,
submission 17's code, gate forced, both rerank passes in one predict, 296,063 GLACIER requests each): GLACIER 917 s
shipped against 811 s fp16 on two GPUs (323 against 365 requests/s). Top-1 identical on 398 of 400, top-5 sets on 396,
whole top-25 lists on 298. Not adopted: with two GPUs GLACIER is bound by CPU featurization (about 6.3 ms a structure on
2 physical cores), so fp16 gains 12% for changed lists.

### Scored runs

| Submission | Speed changes | Submit to score ↓ |
|---|---|---|
| 15 v2 | joint load fix, two joint parts | 2 h 15 min |
| 16 | 15 + GLACIER features v1; commit run's joint load 575 s | 2 h 15-17 min (09:52:54 to 12:10 UTC) |
| 17 | 16 + features v2, two-GPU GLACIER, GPU analogue search, resident pool arrays | 1 h 47-49 min (11:33:38 to 13:20-13:22 UTC) |

Submission 17 is 28-30 min faster than 16, against about 18 min estimated from the four changes; the rest fits 16's
slow joint read (8 min) recurring in its rerun. Its public score fell from .409 to .398 with the class-2 GBDT scorer
change that came in the same submission; the speed changes are identical in output except near-tied analogue order.

### Where the hidden run's extra hour could go

Submit-to-score time minus the visible commit run: 2 h 00 (submission 13), 1 h 45 (14), 1 h 52 (15). The forced-gate
stand-in accounts for about 55 min of that, leaving about an hour unmeasured. Tested so far:

- Cold reads: `claverru/casmi-cold-read-check-cpu` (`outputs/kaggle/cold-read-check`) read every file submission 17
  mounts once, 16.6 GB in 56 s (157-365 MB/s). Not the gap.
- Input size: 2,500 hidden spectra against the stand-in's 1,745 grow only the stages that scale with spectra (match
  statistics, MIST features, analogue search: 470 s in the stand-in), about 3-4 min.
- CPU speed group: `outputs/kaggle/cpu-speed-check`, three copies, all landed on Xeon @ 2.20 GHz (2 threads a core),
  so the slow group was not sampled. Per item on one core: `graph_names` on random pool ids, memory-mapped, 81-118 ms;
  GLACIER `safe_features` 6.1-6.5 ms; `candidate_key` on the decoded SMILES 2.5-2.7 ms; `canonical_smiles` 0.5 ms; a
  match-statistics pair 0.22-0.26 ms. Pool-member names cost the scattered graph reads, not the tautomer key; the earlier
  resident-arrays check ran the shipped code second on a warm page cache. Redone cold in two notebooks (`members-fix-check`,
  60 formulas, 104,961 members, identical checksums): memory-mapped 203 s (AMD EPYC 7B12), resident 327 s (Xeon
  2.20 GHz), so no gain from RAM. Skipping the unused fingerprint decode in `CompactGraphs.tensors` (same notebook,
  stub run first): 319.8 against 274.3 s, no gain. A formula's members are nearly contiguous in the pool, so their reads
  are cheap; the 100 ms per id is for random ids only. Member names are CPU-bound, about 5 ms of CPU a member (tautomer
  key about 2.6, graph to SMILES about 0.6, graph assembly the rest) on 2 physical cores.
- Profiles (`claverru/casmi-rerank-cpu-profile-cpu`, `outputs/kaggle/rerank-cpu-profile`, AMD EPYC 7B12, one process).
  `FormulaPool.members` on 12 true formulas, 21,836 members in 115.7 s: `canonical_tautomer` 50.3 s, reading the two
  structures parquet files for a few rows about 37-40 s (fixed per call), `MolToInchiKey` 6.2 s, `molecule_from_graph`
  4.6 s, graph assembly 2.3 s. GLACIER loader work (`FeatureBatches.__getitem__`) on 3,000 member structures, 10.9 s
  (3.6 ms each): `graphormer_input` 7.3 s cumulative, `atom_features` 2.1, the `canonical_smiles` re-check 1.0,
  `hop_paths` 0.9, `bond_features` 0.8, collate 0.4. With two GPUs both stages are CPU-bound on the same 2 cores, so
  overlapping them gains nothing.
- The stand-in under-loads the rerank. `reordered` skips molecules with no spectrum under GLACIER's listed adducts
  (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`), so even with the gate forced only 197 of the 400 molecules are
  reranked: 147 of the 158 timsTOF eval molecules but 50 of the 242 E180 replay molecules, mostly `[M-H2O+H]+` and
  `[M+NH4]+`. All-timsTOF hidden data should look like the timsTOF part, about 370 of 400 reranked, so the rerank
  (3,002 s in the stand-in) scales about 1.9 times, roughly 45 min more: most of the unmeasured hour.

### GLACIER featurization

`src/enveda_casmi/glacier/features.py` now computes the shortest paths with SciPy's BFS and the parents and multi-hop
edge paths with array gathers, in place of the per-source BFS and the per-pair Python path walk.
`claverru/casmi-glacier-featurize-check-cpu` (`outputs/kaggle/glacier-featurize-check`, 4,000 bundle structures,
mean 24.9 heavy atoms, walk 14, hops 10): every feature tensor is identical (4,000 of 4,000, dtype and shape
included), at 2.5-2.6 times the speed on one core:

| CPU | Original, structures/s | Vectorized, structures/s ↑ |
|---|---:|---:|
| Xeon @ 2.20 GHz, run 1 | 57.6 | 142.5 |
| run 2 | 80.7 | 213.3 |

What is left is spread over RDKit parsing, atom features and the remaining gathers; no single step dominates.

Version 2 (`claverru/casmi-glacier-featurize-v2-cpu`, `outputs/kaggle/glacier-featurize-check/features_v2.py`, now in
`src`): one SMILES parse a structure, copied for the kekulized form, and the BFS distances by matrix products in place
of SciPy's `csgraph` (whose input validation cost about 0.7 ms a call). Identical to version 1 on 4,000 of 4,000,
152.8 → 175.8 structures/s on one core.

### CPU costs inside the rerank

`claverru/casmi-rerank-cpu-costs-cpu` (`outputs/kaggle/rerank-cpu-costs`, Xeon @ 2.20 GHz, one core, 4,000 bundle
structures, vectorized GLACIER features):

| Step, per structure | ms ↓ |
|---|---:|
| GLACIER `safe_features` | 6.60 |
| `canonical_smiles` | 0.53 |
| MIST `candidate_bits` | 0.39 |
| `smiles_key` | 0.38 |
| `heavy_atoms` | 0.18 |

A 4-worker spawn pool costs 3.6 s to start against 0.06 s for fork; the union starts its pools again in every shard.

Vectorized match statistics (`outputs/kaggle/match-statistics-check`, 40 measured spectra against 2,000 others each)
were not adopted: 208 against 239 µs a pair, and 111 of 80,000 rows differ by up to 1/16 in `strong_absent`, where tied
heights at the top-16 cut sort differently.

### Union members

`claverru/casmi-union-size-check-cpu` (`outputs/kaggle/union-size-check`, Xeon @ 2.20 GHz, 4 CPUs): `FormulaPool.members`
on the true formulas of the 400 stand-in molecules (391 with a formula key, 333 distinct) returns 603,530 members
(median 2,000 a molecule, the cap; 248 molecules at the cap), 498,624 distinct structures, in 2,074 s after a 7.6 s
load. Pool members are decoded from their graphs with an InChIKey each (17 ms a structure in
[the pool keys check](measurements.md#stored-pool-inchikeys), plus 13 ms of scattered graph reads off the mount), on
`DECODE_WORKERS` = CPUs − 2 = 2 workers. Split (`claverru/casmi-union-split-check-cpu`): `graph_names` 1,892 of 1,957 s (474,030 pool members), prior reads
5 s. Resident graph arrays with 4 decode workers in place of 2 (`claverru/casmi-members-fix-check-cpu`, 60 formulas,
104,961 members) are identical but no faster (256 against 241 s), so not adopted.

Reach (`claverru/casmi-union-reach-size-cpu`, `outputs/kaggle/union-reach-size`): of 90,317,818 formula-pool entries,
69,161,922 are in some formula's top 2,000 by prior (65,306,451 of the 85,762,833 pool entries). The store covers all
entries instead, so it does not depend on the prior weights or the cap.

#### Stored member names

`scripts/tools/build_member_names.py` writes every entry's name in `FormulaPool` order: labelled and rows names
copied from their `structures.parquet`, pool names from the shipped `decoded_chunk` (SMILES of the decoded graph,
metric key of that SMILES), so they equal what `members` computes now. The files are `keys.npy` (S14, empty when
unnamed), `offsets.npy` and `smiles.npy` (UTF-8 bytes), manifest kind `member-names` rule 1. `FormulaPool.members`
then reads names from the memory-mapped store (`inference/member_names.py`), replacing the graph decoding and both
parquet reads; `predict.py --names` passes the folder, and `FormulaPool.load` checks its length.

Build rate (`claverru/casmi-member-names-probe-cpu`, Xeon @ 2.20 GHz, 4 CPUs, 4 fork workers): 40,960 pool entries
in 121 s, 338 a second; 61 bytes an entry, about 5.5 GB in all. The pool is sorted by heavy-atom count (shard means
13.6 to 80 at the end), and naming cost grows about as its cube on the heavy end (Xeon shards cost 0.7 to 0.9 times
shard 00's cube-scaled rate; EPYC 7B12 about 0.5). Shards 00 to 06 have equal counts (7,039 s to 37,408 s); global ids
60,307,598 on are 20 shards (`claverru/casmi-member-names-{07..26}-cpu`, `heavy-bounds.json`) of equal cost under a 2.5
power, which took 12,256 s to 38,417 s (shard 26, 10.7 h, under the 12 h limit). 162.7 notebook hours in all, five at a
time from `queue.sh`, 2026-11-16 15:46 to 2026-11-18 05:53. A rebuild should split by cube cost.

`claverru/casmi-member-names` (merge, 80 s for 23 parts): 90,317,777 of 90,317,818 entries named (41 graphs do not
decode, unnamed in the shipped code too), 3.96 GB of SMILES. `MemberNames.load` refuses a store built with another
RDKit version than the running one (2026.03.3 in the current Kaggle image, which neither notebook pins).

Exact check (`claverru/casmi-member-names-check-cpu`, Xeon, `make_check.py`): on the 333 stand-in formulas the stored
`members` equals the shipped one (498,634 members, same sha256); 320 s against 1,989 s, load 10.9 s.

End to end (`claverru/casmi-member-names-e2e-t4`, T4 × 2, `make_gpu.py`, submission 17's code with the store, gate
forced, 400 stand-in molecules): rerank 1,574 s against 2,088 s for the fp16 run's shipped pass, so 514 s saved on 197
reranked molecules, about 16 min on the roughly 370 of a hidden run [est.]. Top-1 and top-5 sets identical on 400 of
400, candidate sets identical on 400; 121 lists swap order within ranks 6 to 25. That run also grouped union shards by
formula, which cut GLACIER requests by only 1.3% (292,102 against 296,063) and left union time unchanged (1,351 s
against 1,342 s), so the grouping is dropped and the swaps are put down to its batch composition. The overlay
(`member-names/overlay/`, v12 code plus the store) is exact by the CPU check. The stored `members` still spends 320 s
on 333 formulas in per-formula reads; one sorted lookup a shard is the next step if that matters.

### Joint load in submission 16

Submission 16's commit run spent 575 s in the joint "memory" stage (both parts), against 96 s for submission 15 and 91
s for the 400-molecule run, both on `casmi-joint-novo-v3`; the v4 files are the same size. Read later from a CPU
notebook (`claverru/casmi-joint-read-check-cpu`, `outputs/kaggle/joint-read-check`, sequential reads, about 1.5 h after
the upload), v4 reads like v3: `joint.pt` 4.1 s, `memory_embeddings.npy` 22.2 s (117 MB/s), against v3's 4.2 and
28.4 s. The 575 s was a slow read of the freshly uploaded dataset, not a property of v4.

### Submission 15 v1's failure

Submission 15 v1 (overlay predict alongside the joint step) failed the hidden rerun about 16 min after submitting,
with no log. Reproduced at hidden size: `claverru/casmi-hidden-repro-v1-t4` (2026-11-16, T4 × 2,
`outputs/kaggle/hidden-repro`, v1's notebook on `claverru/casmi-pseudo-hidden-400`: 400 molecules, 1,745 timsTOF
spectra, 1-16 a molecule, median 4, gate 1.01) failed after about 9 min with joint exit codes [1, 0]. Joint part 0
ran out of CUDA memory in `sample_graphs` (`denoise_bonds`), asking for 1.76 GiB with 1.42 of 14.56 GiB free, while
predict, waiting for the de novo file, held 8.43 GiB of GPU 0. Joint sampling alone peaks at 11.2 GiB at 400 molecules
(GPU 1). Free host RAM fell to 5.5 GB but held. Predict must not share a GPU with the joint step: it runs after the
joint parts are merged (`result-v1-oom/`).
