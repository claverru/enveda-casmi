# Submission candidate: same-formula pool and MIST (2026-11-14)

Version 4 of the GLACIER rerank: version 3 (matched regime in scorer order) plus the same-formula pool candidates
(bet 4) and the fine-tuned MIST fingerprint as features of one open-regime conditional logit. Results:
[forward models](../../research/encoder/forward-models/glacier-rerank.md#version-4-same-formula-pool-and-mist-2026-11-14).

| Step | State |
|---|---|
| Refit on the 990 validation molecules (CPU) | done: v3 + bet 4 + MIST .391 board-like, v3 + bet 4 .390, v3 + MIST .380, v3 .380 |
| Gate (best variant ≥ .390) | passed by v3 + bet 4 + MIST (.3908); bet 4 alone .3899 |
| Inference (`predict.py`, `forward_rerank.py`, `formula_pool.py`, `mist_features.py`) | done |
| Dataset folder `outputs/kaggle/glacier-rerank-v4/dataset` | built (987 MB) |
| End-to-end CPU check on visible-test molecules | done: four molecules through the open path (gate forced to 1.01), valid submission; members match the probe exactly |
| Runtime estimate | about 11 s per open-regime molecule on a T4 [est.]: 30-75 min on top of version 3's 25 min |
| Kaggle dataset and submission | `claverru/casmi-glacier-v4` uploaded; kernel cancelled at 5 min on request, never submitted. Superseded by version 5 (ChEBI and PubChemLite memberships, board-like .402): `claverru/casmi-glacier-v5`, kernel `claverru/casmi-inference-gate-512-glacier-v5` running as submission 11 |

## Commands

Refit (CPU, about 5 minutes with the caches of `formula-wide-512-b3`; overlay = levers code copy plus
`src/enveda_casmi/mist`, the levers code lacks MIST):

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=<overlay>:. nice -n 19 .venv/bin/python \
  scripts/adhoc/probe_bet4_mist_rerank.py --config outputs/training/probe-analogue-tables-512-b3/config.yaml \
  --rerank outputs/experiments/forward-models/rerank-512-b3-finetuned \
  --wide outputs/experiments/forward-models/formula-wide-512-b3 \
  --tables outputs/training/probe-analogue-tables-512-b3 \
  --preranker outputs/training/probe-preranker-512-b3/preranker.json \
  --encoder outputs/training/ft-512-b3/fold-0/checkpoints/last.ckpt \
  --mist outputs/experiments/mist/finetune-all-adducts/checkpoints/final.ckpt \
  --output outputs/experiments/forward-models/bet4-mist-512-b3
```

Dataset folder: `scripts/tools/build_glacier_dataset.py` with `--mist`, `--pool-keys
outputs/experiments/forward-models/formula-wide-512-b3/pool_keys.npy`, `--pool
data/prepared/pretraining-v1.1-da70167cce11`, `--weights` the version 3 weights and `--union-weights` the
"v3 + bet 4 + MIST" weights of `bet4-mist-512-b3/report.json` (command in the folder's `manifest.json`).

## Kaggle session (needs the user's approval)

- Dataset `claverru/casmi-glacier-v4` from `outputs/kaggle/glacier-rerank-v4/dataset` (987 MB), staged with hard
  links as `submission-gate-512-glacier-v3/upload.sh` did.
- Notebook: the version 3 `inference.ipynb` unchanged; `dataset_sources` `claverru/casmi-gate-512-gated`,
  `claverru/casmi-structure-pool`, `claverru/casmi-retrieval`, `claverru/casmi-glacier-v4` (only one glacier
  mount), GPU on, internet off.
- The pool mount must be `pretraining-v1.1-da70167cce11`; `FormulaPool.load` stops if `pool_keys.npy` does not
  match its row count.

## Joint de novo list: submission 12 and the next lists (2026-11-15)

Submission 12 (`claverru/casmi-inference-gate-512-joint-novo` v1): the joint model's 64-sample de novo list
(`scripts/pipeline/joint_novo.py`) in place of the decoder list, GLACIER v6 (version 4 rule and gated scorer
refitted on the joint lists). Public **.386** (submission 11 .369); visible MRR 1.000; top-1 unchanged on all 400
molecules against submission 11, about 12 joint candidates in each top 25 (4 before). Kernel 149.5 min: joint step
134 min (memory rebuild 124, encode 5 s, 64 samples 8.6 min), predict 15 min (GLACIER skipped).

### Memory rebuild

The bank peaks (`mzs.npy`, `intensities.npy`, 1 GB each) were memory-mapped from the dataset mount and read in
bank order, which scatters 400-byte rows across the files: the first 200 of 1,216 batches took 97 min (5-40 s
each), the rest sped up as the page cache filled (0.38 s a batch at the end, still rising). `rebuilt_memory` now
loads both arrays into RAM in one sequential read and encodes the bank sorted by peak count, so each batch pads to
a short width (memory rows are written by row id, so the order does not change the result).

Measured on a Kaggle CPU notebook reading the same mount (`claverru/casmi-memory-io-cpu`, staging
`outputs/kaggle/joint-list-refits/memory-io`, 2,490,309 bank spectra, 1,216 batches):

| Step | Seconds ↓ |
|---|---|
| bank rows | 19.6 |
| old reads, memory-mapped in bank order, first 30 batches | 189.7 (6.3 a batch, as in the kernel) |
| both arrays into RAM | 8.7 |
| every batch's tensors from RAM, by peak count | 1.7 |

Sorting by peak count cuts the padded tokens to 52.7% (131 M against 249 M). With the reads gone, the GPU part is
at most the kernel's last rate (0.38 s a batch, 7.7 min) times that share: under 5 min [est.]. **Measured on
the T4 in the scaled commit run: 577 and 582 s (9.6 min) on the two GPUs, against 124 min.** The fixed
`joint_novo.py` ships in `claverru/casmi-glacier-v7` `joint-code/`, so `claverru/casmi-joint-novo` stays at v1.

Since 2026-11-15 the kernel no longer rebuilds the memory: `scripts/pipeline/export_joint.py` ships the bank
embeddings ([shipped bank memory](../../engineering/kaggle-inference-speed/measurements.md#shipped-bank-memory)).

### Refits on other de novo lists

Kaggle CPU kernels on dataset `claverru/casmi-joint-list-refits` (staging `outputs/kaggle/joint-list-refits`, the
inputs of `probe_joint_novo_tables.py`, `probe_joint_novo_rerank.py` and `probe_joint_v5_rerank.py`; GLACIER pairs
seeded from `v4-16` and `v4-64`):

- `claverru/casmi-joint-refit-256-cpu`: tables and version 4 on `joint-novo/samples/novo-256.parquet` (2,016
  molecules), then version 5 against `v4-64` on the 990 molecules outside MassSpecGym.
- `claverru/casmi-joint-refit-scaled-cpu`: the same on the 480 molecules of `joint-finetune/scaled-sampling`
  (tables restricted to them): `novo-64` by frequency, `ranked-64` and `ranked-1024` (GLACIER-reranked lists of
  `probe_joint_scaled_rerank.py`, in reranked order, counts kept), version 5 on the three.

v2 of the scaled kernel stopped at `ranked-64`: the reranked lists bring open-regime molecules outside the 742 of
the cached encoder probabilities, and no encoder checkpoint was mounted. v3 of both kernels (07:27) mounts
`claverru/casmi-ft-512-b3-encoder`. On 2026-11-15 the refits moved to a local run
(`outputs/experiments/joint-list-refits-local`), so the Kaggle v3 results are not used.

**Scaled lists, local (2026-11-15 08:34-09:17, CPU, `run.py scaled` + `scaled-1024`), version 5 on the 480
molecules (rows outside MassSpecGym train), `scaled/result/v5/report.json`:**

| List | board-like ↑ | COCONUT metric ↑ | class 2 ↑ | class 3 ↑ | novel ↑ |
|---|---|---|---|---|---|
| `novo-64` by frequency | **.471** | **.321** | **.614** | .196 | **.448** |
| `ranked-64` | .465 | .315 | .583 | .204 | .444 |
| `ranked-1024` | .470 | .289 | .534 | **.250** | .444 |

Verdict: **no go** for the scaled kernel. The GLACIER rerank of the de novo list duplicates version 3's own GLACIER
features (ranked-64 −.006 board-like). 1,024 samples trade class 2 for class 3 (−.080 / +.054): the extra de novo
candidates displace retrieval truths, and the COCONUT metric drops −.033. On test the lists are about 4× more
concentrated (160 unique candidates against 610), so the class-3 gain would be smaller still.
`casmi-inference-gate-512-joint-scaled` is not submitted. Open lead: the class-3 gain without the class-2 loss
needs a gate on when de novo candidates may outrank retrieval.

**256 samples, local (09:19-09:45, `run.py 256`), version 5 on the 990 molecules outside MassSpecGym train,
`256/result/v5/report.json`:**

| List | board-like ↑ | COCONUT metric ↑ | class 2 ↑ | class 3 ↑ | novel ↑ |
|---|---|---|---|---|---|
| `v4-64` (submission 12) | .426 | .408 | **.566** | .166 | .430 |
| `v4-256` by frequency | **.435** | **.417** | .563 | **.190** | **.439** |

Bootstrap sd of the gap: .0046 board-like, .0045 COCONUT metric. Verdict: **go**, submitted as the first
discretionary submission of 2026-11-15 (256 samples, count order, version 5 weights of `v4-256`).

### Cost of 1,024 samples with the GLACIER rerank

Per test molecule, from the validation lists of `joint-finetune/scaled-sampling` (610 unique candidates, 947
structure-condition pairs at 1,024 samples):

- **Sampling, measured on the T4:** submission 12 drew 400 × 64 in 514.5 s with compilation, 49.8 samples a
  second. The 3090 rate is flat from 64 to 1,024 samples (118-131 a second), so 1,024 samples take about 20.6 s
  a molecule on a T4: 137 min for 400 on one, 69 min on two. The earlier 31 s assumed the 4.0× ratio of
  `predict.py`; the joint sampler runs at 2.6× the 3090's time.
- **GLACIER, not measured on a T4 with the optimised port:** 566 pairs a second on the 3090 (478 with
  featurization); a quarter of that is 140 a second [est.], or 164-283 from the old port's T4 to 3090 ratio
  (29-51 measured in submissions 8 and 9 against 102). 379,000 pairs: 22-45 min on one T4, 11-23 on two.
- **Fixed parts:** memory rebuild under 5 min [est.], loading and encoding about 1 min, predict 15 min (GLACIER
  skipped on the visible molecules).

| T4s | Total [est.] | Limit |
|---|---|---|
| two | 1.7-1.9 h | 9 h |
| one | 3.0-3.4 h | 9 h |

**It fits on one T4.** Two T4s need the kernel to get the T4 × 2 accelerator, and both processes share the
machine's 4 CPUs (SMILES decoding in the sampler, GLACIER featurization about 3.4 ms a structure, 14 CPU-min in
all), so the two-T4 figure may lose part of its halving.

### Kernel for 1,024 samples with the GLACIER rerank (commit run, no submission)

`claverru/casmi-inference-gate-512-joint-scaled` (staging `outputs/kaggle/submission-gate-512-joint-scaled`,
machine `NvidiaTeslaT4`, the T4 × 2 that submission 12 already ran on with one GPU idle):

- **Joint step** (`scripts/pipeline/joint_novo.py`, shipped in `claverru/casmi-glacier-v7` `joint-code/` so the
  2.7 GB `casmi-joint-novo` stays at v1): one process per GPU (`--part`, `--parts`, two featurization workers
  each), each rebuilds the memory (the fixed read), encodes and samples its share of the molecules at 1,024, then
  reranks every unique candidate with the fine-tuned GLACIER exactly as `probe_joint_scaled_rerank.py` (five
  statistics against the measured spectra of the four listed adducts, averaged; log share; 1 / count rank;
  molecules without a listed spectrum keep the count order). Frozen weights `novo_rerank.json`, fitted on all
  480 molecules (`claverru/casmi-scaled-rerank-weights-cpu`): entropy 20.35, cosine −.31, predicted matched 4.77,
  measured explained .55, strong absent −2.60, log share .84, 1 / rank 1.11 (fold 0 of the probe: 20.36, .18,
  5.61, −.25, −1.83, .90, .96). The parts are merged in test order (`group`); the list keeps every candidate in
  reranked order with its count.
- **Predict:** GLACIER v7 = v6 (joint 64-sample rerank weights, joint gated scorer) with the version 5 code and
  ChEBI and PubChemLite membership, union weights of `probe_joint_v5_rerank.py` "version 5" on `v4-64` (.426).
  If the 1,024 refit (`ranked-1024`) wins, its "version 5" all-row weights replace these before the push.
- `upload.sh dataset` uploads GLACIER v7; `upload.sh kernel` pushes and polls.

Commit run v1 (2026-11-15, 06:05-07:50, about 105 min end to end, no submission): two GPUs found, 200 molecules
each, every molecule at 1,024 samples, 400 rows of 25 guesses, no nulls, **visible MRR 1.000**. Top-1 is
unchanged against submission 12 on all 400 molecules; every list differs below it.

| Step | GPU 0 | GPU 1 |
|---|---|---|
| memory rebuild, s | 577 | 582 |
| encode, s | 3 | 3 |
| 1,024 samples, s | 3,942 | 4,205 |
| GLACIER rerank, s | 496 | 370 |
| GLACIER pairs | 40,306 | 34,047 |

Joint step 5,194 s (86.6 min, the slower part), predict 962 s. Sampling runs at 19.7-21.0 s a molecule, as
estimated. The test molecules carry far fewer listed-adduct pairs than the validation lists (187 a molecule against
947), and GLACIER runs at 81-92 pairs a second per GPU with the two processes sharing the 4 CPUs.

**Why test has 187 pairs a molecule against 947.** The test lists are much more concentrated, not capped:

- The sampler does not explain it. It is the same checkpoint and the same generation config; the only difference is
  float16 autocast on test against bfloat16 on validation. Every unique candidate is reranked (no cap; candidates
  whose SMILES fail to canonicalize keep empty statistics), and pairs are deduplicated by structure and condition.
- Unique candidates a molecule at 1,024 samples: test 160.5 (median 121) against validation 609.5 (median 779). For
  test molecules with an [M+H]+ or [M+Na]+ spectrum it is 160.5 (median 123, 371 molecules); without one, 161.2
  (median 87, 29 molecules). Test is 3-4 times lower in each mass bin (200-300 Da: 119 against 316; 300-400 Da:
  176 against 641).
- The adduct mix does not explain it. 98.3% of test molecules have a listed-adduct spectrum (validation 95%), and
  each has 2.96 listed spectra.
- Concentration: the most-sampled candidate takes 52% of the samples on test against 20% on validation, the same
  for visible (51%) and hidden (53%) molecules.
- **Cause: the kNN memory finds the structure or a close relative in the bank.** All 238 visible truths are in
  `train.parquet` (inchikey14). The test pipeline searches the memory with no own-structure exclusion (unknown
  structure), and the decoder's most-sampled candidate is the truth for 231 of them (truth in the list for all 238).
  The hidden molecules are just as concentrated. The test chemistry matches the enveda-180 timsTOF library, which
  holds 1.15 M of the train spectra, while the 480 validation molecules come only from GNPS, RIKEN, MoNA, MassBank
  and enveda-np-examples (none from enveda-180), with their own structure excluded from the memory.
- Consequence: the validation gain of 1,024 samples plus the rerank (+.084 MRR) was measured on diffuse lists. On
  test, the extra samples mainly add tail candidates below a dominant top-1 (top-1 is unchanged on all 400 against
  submission 12).

### Kernel for 256 samples in count order (submission 13)

`claverru/casmi-inference-gate-512-joint-256` v1 (staging `outputs/kaggle/submission-gate-512-joint-256`, T4 × 2):
`scripts/pipeline/joint_novo.py` without the GLACIER rerank of the de novo list (every unique candidate in count
order, as submission 12), 256 samples, one share per GPU, the fixed memory rebuild; predict with GLACIER v8 =
v7 with the version 5 union weights of `v4-256` (`claverru/casmi-glacier-v8` v1).

Run (2026-11-15, 09:51-10:55, 46 min of kernel time): two GPUs, 200 molecules each, 256 samples on every
molecule, 400 rows of 25 guesses, no nulls, **visible MRR 1.000**. Top-1 is unchanged against submission 12 on all
400 molecules; every list differs below it.

| Step | GPU 0 | GPU 1 |
|---|---|---|
| memory rebuild, s | 546 | 612 |
| encode, s | 3 | 3 |
| 256 samples, s | 993 | 1,111 |

Joint step 1,761 s (29 min), predict 956 s (16 min). Submitted 2026-11-15 09:56:31 (Kaggle time), scored by 12:42 (about 2 h 46 min, against at most 2 h 41 min
for submission 12's 150-min kernel): **public LB .383**, against .386 for submission 12. The local gain
(+.009 board-like, +.009 COCONUT metric) does not show on the public LB.
