# Run artifacts

Which run weights, caches and external downloads still exist, after the disk cleanup of 2026-11-07 (approved by the
user; `/` went from 366G to 191G used). The script is `outputs/tasks/disk-cleanup.sh` and the deleted checkpoint
paths are listed in `outputs/tasks/disk-cleanup-checkpoints.txt`. Runs started after 2026-11-07 are not covered.

## Retention rule

Past runs are deleted only with the user's approval, and then only `fold-0/checkpoints/last.ckpt` (about 1.6 GiB;
`checkpoints/last.ckpt` for `train.py` runs from 2026-11-20, which no longer write a `fold-0/` folder).
`config.yaml`, `manifest.json`, `code/`, `fold-0/metrics/`, `fold-0/validation/` and `outputs/training/logs/` are kept
for every run (a few hundred KB to a few MB each), so results and variant code stay recoverable.

## Run checkpoints

- **Deleted:** `last.ckpt` of 114 runs (149.6 GiB), every run whose result is recorded in
  the [run logs](runs/INDEX.md) or [Experiments](experiments.md) and is rejected, stopped, broken, level or
  superseded (including `light-f0`'s `best.ckpt`). Six day-one runs had no doc row and no `code/` folder:
  `balanced-e40`, `chained-rank-e40`, `fixed-decoder-e40`, `valence-e40`, `dreams-cached-b256`, `dreams-cached-v2`.
- **Kept:** the incumbent chain `clean-fade2k3-{dedup-peaks,dedup-lift,gate-dedup,distill-gate,knngrad-distill,knngrad,hardrivals}-e5`,
  the rank-loss champion `clean-fade2k3-e5`, `fade2k3-e5` (reference encoder of
  `scripts/adhoc/benchmark_decoder.py --predicted`), and four close runs kept for rescores, unions or ensembles:
  `clean-fade2k3-{gate-mass,gate-sharp,gate-focal2,contrast2}-e5`.
- Checkpoints saved before 2026-11-05 need their removed config keys dropped to load
  ([script index](../../scripts/adhoc/INDEX.md)).

## Pretrained decoders

Every `decoder.pt` was kept: the six 5M decoders (`pretrain-5m{,-rewire,-norewire,-rewiresched,-simencoder,-clean}`),
the short decoder-night ones and `pretrain-coconut`. Nine `pretrain-short-*` folders hold only a 35-39 byte
placeholder. `outputs/training/pretrain-5m-rewire/code` is the last copy of `src` with DreaMS. Decoders pretrained
before 2026-11-07 no longer load in `src`, because the hydrogen classes changed shape
([Closed backlog ideas](../backlog/closed-ideas.md)).

## Data

What each data directory, bundle and Kaggle dataset is, and whether it is current, is in the
[data registry](../data/registry.md). This section records deletions.

| Deleted on 2026-11-07 | Why it could go |
|---|---|
| `embeddings.npy`, `knn_scores.npy`, `knn_structures.npy` in `data/prepared/spectra-v1-9f0d26c510ae/` | DreaMS embeddings and frozen-kNN files; their code was removed on 2026-11-05. The rest of that pre-fix spectra cache is kept |
| `data/external/pretraining-shards-{5m,15m,50m,55m,75m}` | Merged into the described store `data/prepared/described-v1-8b38dd6ea23b`; the kernel outputs stay on Kaggle |
| `data/external/dreams`, `data/external/mist`, `data/external/massspecgym` | DreaMS and the MIST encoder are closed; MassSpecGym is 98-99.5% in our training data. `data/external/mist` was downloaded again on 2026-11-14 ([MIST](../research/encoder/mist.md)) |
| `data/prepared/pretraining-ce36e1c1745f-partial` | Empty folder of an aborted build |
| `fingerprint_on_bits.npy` and `fingerprint_on_bit_offsets.npy` in `outputs/kaggle/novel-pool-probe/dataset/` | Copies of the 5M cache's files, uploaded as `claverru/casmi-novel-pool-probe` |

Kept: the 1M, 5M and 75M pretraining caches, the described store, the current structures and spectra caches, the
old 2,048-bit `structures-v1-81bf221094c1` (its `novel_structures.parquet` is cited), `data/external/{pubchem,frigid,coconut,pretraining-shards-125m}`,
and the downloads behind untried backlog ideas: `data/external/{duallgd,diffms,gems,reference}` and
`data/external/overlap-check/dl`. `uv cache prune` ran; the inductor cache stays (see
[Training speed](../engineering/training-speed.md#disk) for `/tmp`).
