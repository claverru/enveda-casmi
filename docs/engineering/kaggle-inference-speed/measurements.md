# Kaggle inference speed: stage measurements

Single-stage measurements behind the [verified speed-ups](verified.md).

## Submission 12 baseline

Kernel log `outputs/kaggle/submission-gate-512-joint-novo/result/casmi-inference-gate-512-joint-novo.log`, 8,970 s
in all, one of the two T4s used:

| Step | Seconds ↓ | Notes |
|---|---:|---|
| Wheels and setup | 30 | |
| Joint: load, bank rows, memory rebuild | 7,454 | Scattered memory-mapped reads of the bank peaks off the mount; the read fix brought it to 546-612 s per GPU ([memory rebuild](../../validation/submissions/submission-bet4-mist.md#memory-rebuild)) |
| Joint: encode | 5 | |
| Joint: 64 samples | 515 | Includes the cold `torch.compile` (about 75 s on a T4, [T4 profile](../../research/review/2026-11-10-optimisation/kaggle-t4-profile.md)) |
| Predict | 902 | Split by stage in [predict profile on the T4](#predict-profile-on-the-t4) |

## Predict profile on the T4

`claverru/casmi-predict-profile-t4` v1 (2026-11-15, T4 × 2, Intel Xeon @ 2.00 GHz, 4 CPUs, 31 GB): submission 12's
predict (bundle `casmi-gate-512-gated` code with the `casmi-glacier-v6` overlay, its de novo parquet, all 400
visible molecules) with wall-clock timers around 42 functions (`outputs/kaggle/predict-profile`,
`result-t4-mmap/result/predict-profile.json`). Predict 907 s (submission 12: 902 s), imports 48 s.

| Stage | Seconds ↓ | Notes |
|---|---:|---|
| Analogue search | 424 | NumPy entropy matching of up to 32 spectra a molecule against 368,871 reference spectra (30 M peaks), 4 forked workers, GPUs idle |
| Fingerprint list | 159 | Of which 104 s reading pool fingerprints by id from the memory-mapped 4.2 GB `fingerprint_gaps.npy` and 36 s reading pool priors; preranker 0.1 s |
| Pool structures | 106 | Graph-to-SMILES decoding of the listed pool structures (`RetrievalPool.names`, forked RDKit workers) |
| Pool init | 43 | Of which pool masses 8 s, compact graphs 5 s |
| De novo SMILES described | 27 | 6,648 calls |
| Analogue index load | 12 | Index build over the 30 M peaks |
| `torch.load` | 11 | 4 calls |
| GLACIER load | 5 | Visible test reranks no molecule; the hidden test adds the GLACIER rerank |
| Encoder, spectral list, scorer, tables | < 8 | |

Worker pools map for 630 s in all, inside the stages above (analogues, pool names, fragment shares). Sequential
reads off the mount run at 380-530 MB/s (4.2 GB gaps in 10.8 s), so the 104 s of scattered fingerprint reads would
take about 11 s as one sequential load.

## RAM loads of the pool

`claverru/casmi-predict-profile-ram-t4` v1: the same run with every memory-mapped input over 50 MB under
`/kaggle/input` read once into RAM (8.5 GB: pool gaps 4.16, graph codes 2.21, extras 0.62, priors 1.11, extension
gaps 0.22). Same CPU model and GPUs. The submission is byte-identical to the baseline.

| Stage | Memory maps, s | RAM, s ↓ |
|---|---:|---:|
| `molecule_candidates` | 898 | 806 |
| Pool fingerprint reads | 104 | 68 |
| Pool prior reads | 36 | 7 |
| Pool masses | 8 | 4 |
| The RAM loads themselves | 0 | 23 |

The 68 s left in the fingerprint reads is the gap decoding in `BitGaps.fingerprints`, not I/O.

## Stored pool InChIKeys

InChIKey generation is 333 of 345 s of graph decoding per 20,000 pool structures (`claverru/casmi-pool-keys-check-cpu`
v2, Xeon @ 2.20 GHz), so stored keys would save about 95 of predict's 97 s of pool decoding [est.]. Not equivalent: 18
of 48,000 random pool structures (0.04%) decode to a SMILES whose key differs from the stored one, tautomers and
aromaticity changed by the graph round trip (`claverru/casmi-pool-keys-equality-cpu` v1,
`outputs/kaggle/pool-keys/result`). Closed.

## GPU analogue search

`claverru/casmi-analogue-gpu-check-t4` v1 (T4 × 2, `outputs/kaggle/analogue-gpu-check/result`): the bundle's NumPy
search (4 forked workers) against the torch port on one T4, all 400 visible molecules, same reference index (368,871
spectra) and structure masses from `model.pt`.

| | NumPy, 4 CPU workers | Torch, one T4 ↓ |
|---|---:|---:|
| Index load, s | 11.5 | 10.9 |
| Search, s | 402.3 | 49.6 |

Analogue lists are identical for 398 of 400 molecules and the similarities agree to 1.2e-15; molecules 158 and 299
differ in order, which `index_add_` summation order can flip between near-equal similarities. The search still runs
one query spectrum at a time (about 41 ms each); batching spectra is the next step if it matters.

## Joint load

Submission 14's commit run (`claverru/casmi-inference-gate-512-joint-novo-iceberg` v1, on `casmi-joint-novo-v2` with
the shipped bank memory) still spent 590 s in the joint step's "memory" stage, which times everything from the
config to the loaded memory. `claverru/casmi-joint-load-check-t4` v1 (T4 × 2,
`outputs/kaggle/joint-load-check/result`) timed each step in a fresh process, cold, on `casmi-joint-novo-v2` as the
kernel does, then with a plain read of the same checkpoint from `casmi-joint-novo` (another file, also cold):

| Step, s | `torch.load(mmap=True)` | Plain read ↓ |
|---|---:|---:|
| `torch.load` | 15.4 | 3.1 |
| `load_state_dict` | 211.1 | 0.1 |
| Imports | 31.7 | 9.1 |
| `np.load` of the 2.6 GB embeddings | 13.2 (cold) | 0.9 (warm) |
| sha256 of `joint.pt` | 1.6 | 1.6 |
| Total | 281.3 | 21.7 |

The memory-mapped checkpoint is faulted in page by page from the mount while `load_state_dict` copies it.
`JointModel.load` now reads it plainly. The embeddings themselves load at about 200 MB/s cold.

## Shipped bank memory

`scripts/pipeline/export_joint.py` packages a joint checkpoint into a Kaggle dataset folder and embeds the whole bank
there once (the former `rebuilt_memory` of `joint_novo.py`, float16 autocast, embeddings written through the bfloat16
buffer then cast to float16, as in the kernel). `joint_novo.py` loads `memory_embeddings.npy` (2,539,608 × 512
float16, 2.6 GB) and `memory_owners.npy` instead of rebuilding them, so the folder no longer needs the bank spectra.
Every export rebuilds the memory (94 s), so a new joint checkpoint, spectra cache or bank rule only needs a new
export; AGENTS.md makes `export_joint.py` the only way to package one. `load_memory` stops when `joint.pt` does not
hash to the manifest's `checkpoint_sha256`, so a checkpoint swapped into an old folder fails instead of reading
another encoder's bank.

Run it with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The export batches the bank by tokens (262,144
peak tokens, at most 32,768 spectra, since varlen attention fails with an invalid argument at about 87,000
sequences):

| 3090, 2,490,309 spectra, 133.7 M tokens | Fixed 2,048 spectra a batch | Token budget ↓ |
|---|---|---|
| Batches | 1,216 | 514 |
| Memory loop, s ↓ | 724 of 1,216 batches in 124, slowing to 3.5 a second (stopped) | 94 |
| GPU busy, % ↑ | 61-76 | 94-97 |
| VRAM used, GB ↓ | 24 (reserved 27.4 GiB in the probe, spilling to system RAM under WSL) | 9.7 |

Probe (median of 3 repeats a shape): CPU batch building takes 1-14 ms
against 13-350 ms on the GPU. Throughput is token-bound at about 1.5 M tokens a second from 90 k tokens up, and
0.9 M at 12 k tokens. Without expandable segments, a 827 k-token batch took 2.7 s instead of about 0.55 s,
because changing batch shapes fragment the cache until it spills.

- First export: the submission 12 and 13 checkpoint (`modular-pipeline/joint-finetune/checkpoints/final.ckpt`,
  config of `encoder-screen-512-gems-3p/fold-0/checkpoints/last.ckpt`) into `outputs/kaggle/joint-novo-v2/dataset`
  (3.2 GB, no bank spectra; 2,490,309 owned rows of unit norm, 49,299 unused rows zero). Not uploaded, and the
  kernel's load time is not measured yet.
- A kernel on this folder mounts its `code/` directly; submission 13's overlay of `glacier-v8/joint-code/` would
  bring back the old rebuild.

## Ranker priors read

`predict_ranker.py`'s priors stage (`write_set_priors`) took 309, 714, 314 and 1,630 s on submissions 47, 53, 55 and 56,
with identical code and inputs; locally it takes about 1 s. It scans the 838 MB `depositors.parquet` of
`casmi-ranker-priors` (98,677,259 rows, 14-character key plus six depositor counts) with a semi-join on the set's keys.

`claverru/casmi-priors-read-probe` (Kaggle CPU, Intel Xeon @ 2.20 GHz, 4 cores, polars 1.35.2; the 37,746 bank-extra keys):

| Read of a cold file | Time, s ↓ |
|---|---:|
| Polars semi-join straight from `/kaggle/input` | 303.6 |
| `shutil.copyfile` to `/tmp` | 7.8 |
| The same semi-join on the local copy | 3.9 |
| The direct semi-join once the file is cached | 2.8 |

The cost is polars' memory-mapped access to an uncached file on the mount, not the join. From 2026-11-25,
`outputs/kaggle/ranker-roles/build.sh` copies the priors folder to `/tmp/ranker-priors` before `predict_ranker.py`
and passes that copy as `--priors`; the output is unchanged.
