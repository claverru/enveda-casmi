# MAGMa fragment labels for the whole training set

Training labels for the [ICEBERG generator fine-tune](../ongoing/iceberg-generator-finetune.md), built 2026-11-19
on the Research session's request. Every row of the competition `train.parquet` with an adduct ms-pred knows is
labelled, without any split: a training applies its hold-out at training time (now the role table of
[data splits](../ongoing/data-splits.md)).

## What runs

ms-pred (MIT) at `e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6`, downloaded in the notebook. The two steps of
`data_scripts/dag/run_magma.sh` for `msg_all`: `run_magma.py --max-peaks 50 --ppm-diff 20` and
`01_assign_subformulae.py --use-all`. Code: [magma_labels_kernel.py](../../scripts/adhoc/magma_labels_kernel.py)
(the kernel), [stage_magma_labels.py](../../scripts/adhoc/stage_magma_labels.py) (kernel folders),
[launch_magma_kernel.sh](../../scripts/adhoc/launch_magma_kernel.sh) (push, re-roll for an AMD EPYC host, watch).

- **Same functions:** the kernel calls ms-pred's own `magma_augmentation`, `process_spec_file` and `get_output_dict`
  on each spectrum's ms-pred text (`spec_to_ms_str`). It writes with `PredSpecDB` and `HDF5Dataset` as the scripts
  do. `spec_files.hdf5` is not stored in the full run; each spectrum's text is built in memory.
- **Spec names:** `train.parquet` has no `spectrum_id`, so spectra are `casmi{row}` (the raw row index, as in the
  intensity fine-tune). The kernel asserts 2,539,608 rows.
- **Peaks:** the prepared-spectra selection the intensity fine-tune's targets came from (m/z > 0 and up to precursor
  + 2, top 100 by intensity, float32), with the float32 precursor. ms-pred then keeps peaks up to precursor + 1,
  max-normalises, takes the square root and keeps the top 50 above .001. Rows left with no peaks are skipped.
- **Adducts:** mapped by composition, each shift checked against ms-pred's `ion2mass` (under 1e-3 Da):
  `[M+CH2O2-H]-` → `[M+CHO2]-`, `[M-2H2O+H]+` → `[M+H-2H2O]+`. Same name: `[M+H]+`, `[M+Na]+`, `[M+K]+`, `[M]+`,
  `[M+NH4]+`, `[M-H2O+H]+`, `[M-H]-`, `[M+Cl]-`, `[M-H2O-H]-`. That is 2,185,695 of 2,539,608 rows; dimers,
  `[M+C2H4O2-H]-` and the rare rest are counted as skipped.
- **Energy:** mean of `collision_energy_ev`, rounded, clipped at 1 eV (the intensity fine-tune's rule). The 337,443
  rows without one get the `nan` key.
- **Instrument:** `instrument_class` folded to Orbitrap (IT-FT and Unknown included) or QTOF (timsTOF included).
- **Shards:** md5 of `inchikey` modulo 5. Parts of about 10,000 spectra (whole structures) are written as they finish.
  A session stops starting parts after 11 h; a rerun with the earlier output attached skips finished parts. When all
  parts are done they are merged into one `magma_outputs/magma_tree.hdf5` (manifest rebuilt with ms-pred's own
  functions) and one `subformulae/no_subform.hdf5`.
- **Timeout:** 600 s of fragment generation a structure (slowest seen: 64 s stock, 16 s fast).
- **Packages:** RDKit 2026.3.3 (env-cuda's), pathos; dgl, torch_scatter and similar packages ms-pred imports but these
  steps never call are stand-ins.

## Speed-ups (exact)

- **One fragment engine per structure:** about 9 spectra per structure, so `FragmentEngine.generate_fragments` and
  `get_frag_masses` run once per structure. Identical structure × adduct × energy × peaks reuse one tree.
- **WL hash:** `wl_hash` depends only on the fragment bitmask, so it is cached per engine. Its second iteration always
  repeats the first (the loop never updates `cur_hashes`), so it runs once. `claverru/casmi-magma-profile-engine`
  (AMD EPYC 7B12, 4 workers, 1,000 random structures): fragment tables identical in content and order for all
  1,000, generation 1,671 s → 420 s of CPU (3.98×, 3.8-4.5× at every size band).
- **Workers:** 4 on the 4-vCPU hosts. 6 and 8 doubled generation CPU time from contention and were not faster
  (2.38, 1.52, 2.14 structures/s on different 1,000-structure samples).

## Profile (2026-11-19, before the WL-hash speed-up)

`claverru/casmi-magma-profile-w4`, AMD EPYC 7B12, 4 workers, 1,000 random structures (7,973 spectra):

| Measure ↓ | Value |
|---|---|
| Throughput | 19.0 spectra/s, 2.38 structures/s |
| Fragment generation | 93% of CPU; median .94 s, 99th percentile 13.6 s, max 64 s a structure |
| Matching and subformulae | .015 s a spectrum |
| Writer (main process) | 75 s of 420 s |
| Labelled | 7,615; no matched peak 357; no usable peaks 1; parse 0; timeout 0 |
| Peak memory | 3.3 GB a worker |
| Output | 5.2 KB tree and 9.9 KB subformula JSON a spectrum |

## Equality with stock ms-pred

`claverru/casmi-magma-profile-equality` (Xeon, 196 random spectra): our pipeline against stock `run_magma.py` and
`01_assign_subformulae.py`, stock run twice with `PYTHONHASHSEED` 0 and 1.

| Pair | Tree items differing (strict) ↓ | Trees differing, row order ignored ↓ | Subformula entries differing ↓ |
|---|---|---|---|
| stock 0 vs stock 1 | 28 of 736 | 0 of 184 | 0 of 196 |
| stock 0 vs ours | 30 of 736 | 0 of 184 | 0 of 196 |
| stock 1 vs ours | 30 of 736 | 0 of 184 | 0 of 196 |

Strict differences are row orders within a tree: `run_magma.py` builds each tree from `list(set(tree_nodes))` over
hash strings, so the order follows the process's string-hash seed, and stock's pathos pool forces `spawn`, so every
stock run draws fresh seeds. Research accepted this on 2026-11-19; no row sorting. Stock in the notebook needs the
stand-in modules in its spawned workers (a `sitecustomize.py` on `PYTHONPATH`); without them the pool respawns
crashing workers forever, which hung the first profile notebooks.

## Results

All five shards ran on AMD EPYC 7B12 (4 workers) on 2026-11-19, each complete in one session: 12.97 notebook-hours,
2.4-2.9 h and 42-50 spectra/s a shard.

| Shard | Rows in | Rows with peaks ↑ | Trees ↑ | No tree ↓ | No peaks ↓ | Parse ↓ | Timeout ↓ |
|---|---|---|---|---|---|---|---|
| 0 | 516,585 | 444,485 | 415,614 | 28,631 | 2,479 | 0 | 0 |
| 1 | 509,280 | 436,029 | 410,763 | 25,065 | 2,491 | 8 | 3 |
| 2 | 499,932 | 426,547 | 401,078 | 25,289 | 2,369 | 0 | 0 |
| 3 | 500,993 | 428,996 | 402,598 | 26,224 | 2,350 | 5 | 0 |
| 4 | 512,818 | 438,589 | 409,889 | 28,530 | 2,309 | 0 | 0 |
| Total | 2,539,608 | 2,174,646 | 2,039,942 | 133,739 | 11,998 | 13 | 3 |

353,913 rows have an adduct ms-pred does not know (mostly `[2M+Na]+`, `[2M+H]+`, `[2M-H]-`). "No tree" means no
peak matched a fragment within 20 ppm; "no peaks" counts rows with no peak before or after ms-pred's filters. Every
row with peaks (2,174,646) has a `no_subform.hdf5` entry and a `labels.tsv` row; 321,662 of them carry the `nan`
energy. Each shard is about 6.1 GB (2.1 GB of trees, 4.0 GB of subformulae).

Published 2026-11-19 as the private Kaggle dataset `claverru/casmi-magma-labels` v1 (each `shard-N/` uploaded as a
zip of about 620 MB, extracted by Kaggle to the layout above; sizes checked against the local files).
