# Fold-0 ranker in the kernel (2026-11-22 → 23)

The kernel side of the [fold-0 arms](fold0-arms.md): the ICEBERG stage of `predict_ranker.py` with its store check and
T4 runtime, board-only items, and the visible-test replay that located the reference-peak loss in the class-2 world.

## Kernel ICEBERG stage

Built 2026-11-22 (CPU only). `predict_ranker.py` reads `forward_models` from the checkpoint's options (default
`["glacier"]`) and runs one stage per model, after `candidates`: `predicted` (GLACIER, as before) and `iceberg`.
The ICEBERG stage uses the store build's own code: `wanted_pairs` (every candidate of the three worlds × its
molecule's condition classes), `predict_missing` with `iceberg_predictor` (TF32 switch, instrument-class dedupe,
now with a per-batch progress bar) at batch 128, then `assemble` into `<work>/predicted-iceberg/`, which `Cache`
loads beside `predicted/`.

- **Flags:** `--iceberg <iceberg.pt>` (required when the checkpoint lists iceberg; the run stops otherwise) and
  `--iceberg-batch` (128, as the fold-0 store). On Kaggle: mount `claverru/casmi-iceberg-finetuned` (manifest kind
  `iceberg`, the store's `iceberg.pt`, sha `03d0610e...`) and pass `single("iceberg") / "iceberg.pt"`, as sub 38's
  notebook does. The ranker notebooks (`outputs/kaggle/ranker-roles/`) still lack that mount and flag.
- **Check against the store** (`scripts/adhoc/check_kernel_iceberg.py`, CPU fp32): the kernel's `predicted_peaks` on a
  scratch set of 105 (structure, condition class) pairs read from `stores/iceberg` (83 fold-0 hold-out structures, 35
  of the 40 classes, both polarities, all four instrument classes). Each energy block's 16 peaks matched within
  .005 Da:

  | Comparison | Cosine mean ↑ | Cosine 1st pct ↑ | Cosine min ↑ | Peaks matched ↑ | Height error mean ↓ |
  |---|---:|---:|---:|---:|---:|
  | Stage on CPU (fp32) vs store (3090, TF32) | .997 | .949 | .929 | 98.2% | .0025 |
  | Same, matrix inputs rounded to TF32 on CPU (`--tf32`) | .998 | .956 | .921 | 98.7% | .0016 |
  | Control: against the store's other instrument (`--control`, 23 pairs) | .840 | .195 | .118 | 67.5% | .106 |

  The gap is precision, the size of the documented TF32-vs-fp32 gap (entropy similarity .997 mean, .96 1st
  percentile); mimicking TF32 narrows it. Differences are swaps at the 16th peak; in one inspected pair the store
  held one m/z as two peaks where the CPU merged them at the 4-decimal rounding. A T4 has no TF32, so the kernel's
  tokens differ from training's by about this much.
- **Not run:** the GLACIER branch after the refactor (read, not executed), ranker scoring with a two-model checkpoint
  (none exists before `fold0-iceberg-e4`), and T4 memory at batch 128 with the 4,096-atom budget (8-10 GB on the 3090
  with `expandable_segments`, which the notebook sets; the T4 has 15 GB).

### T4 runtime [est.]

- **Pairs.** On the visible test (400 molecules, all QTOF, 1.28 condition classes a molecule) the fold0-full-e4
  kernel log asked 67,516 GLACIER pairs. These are also the ICEBERG pairs: 135k spectra, about 132 candidates a class.
  The hidden test is timsTOF only, so there is no instrument dedupe. The closest sets by origin have more classes a
  molecule: np-replay 1.98 (59 molecules), timstof-heldout 1.44 (332), fold-0 hold-out 1.54. At 2 classes that is
  about 106k pairs (211k spectra); at the cap of 3, 158k pairs (317k spectra).
- **Rate on one T4: 50-105 spectra/s.**
  - The low end scales the 3090's fp32 210/s by the T4's fp32 throughput and bandwidth (.23-.34 of the 3090) over
    the 83% of wall time spent in GPU kernels.
  - The high end is the GLACIER ratio. The Kaggle T4 took 216 s for the 67,516 pairs (313 pairs/s), against 604 on
    the 3090 (`glacier-rate-b64.json`: batch 64, 8 workers; the kernel uses 4), a ratio of .52.
  - The tree expansion's host syncs make Kaggle's CPU count as well.
- **Stage time.** Visible 21-45 min. Hidden 34-70 min at 2 classes, 50-105 min at 3. With the two T4s through
  `predict_missing`'s `shard`/`shards` (not built), these halve to 17-35 and 25-53 min.
- **Budget.** The limit is 9 h a notebook ([competition](../../../metadata/competition.md)). Today's kernel takes about 18 min
  on the visible test (joint 524 s, ranker 546 s), so the worst case is about 2 h before the other stages grow on the
  hidden set.
- **CPU.** 3.7 spectra/s at 4 threads (210 spectra in 58 s), so the stage needs the GPU.

## Kernel and board

- Board-only, no training: outside reference spectra as bank rows, which the public notebooks lose .007 without
  ([public pass](../../../research/review/2026-11-22-public-pass.md)). Our shipped bank is labelled-only (2,490,309 spectra).
  Sources: all of Multiplex (the host allows it as an inference-time reference, D/757307), MassBank 2026.03 (about 2,900
  test-adduct spectra) and the GNPS delta.
  Built on CPU, kernel option written, GPU embed pending: [bank refresh](../../../ongoing/bank-refresh.md). It cannot be read on fold 0.
- Later: the MIST formula judge. It changes the joint's inputs, so it needs the whole fold-0 set chain rebuilt (about a
  day) before a refit.

### Reference peaks in the kernel's class-2 world (2026-11-23 09:05)

Sub 46 (`fold0-iceberg-e4`) scored public .410 and sub 47 (`fold0-iceberg-reference-priors-e4`) visible .809, against
.442 and .822 for sub 41. A local replay of `predict_ranker.py` on the visible test (238 molecules, 3090, the
kernel's own joint-novo shares, the bank store; `outputs/kaggle/ranker-roles/replay-visible/`) reproduces the kernels
(.811 / .809, .857 / .856, .822 / .822; rank 1 equal on 229-235 of 238), so the kernel path matches training's code.

| Checkpoint | Visible ↑ | All measured blocks blanked ↑ | Only the truths' blocks blanked ↑ |
|---|---|---|---|
| `fold0-full-e4` (sub 41) | .822 | | |
| `fold0-reference-priors-e4` | .781 | .809 | .805 |
| `fold0-iceberg-e4` (sub 46) | .857 | | |
| `fold0-iceberg-reference-e4` | .825 | .938 | .938 |
| `fold0-iceberg-priors-e4` | .846 | | |
| `fold0-iceberg-reference-priors-e4` (sub 47) | .811 | .913 | .910 |

The loss sits on the truth's own measured block: every visible truth has a bank block in a query class. Candidates
(`candidates.py`, `bank = labelled and not (truth and world > 0)`) never give the truth a measured block in the class-2
and class-3 worlds, so there every measured candidate is a negative. The kernel scores every molecule in the class-2
world, so a class-1 molecule's matching truth block reads as a negative. The fold-0 class-1 read is in world 0, where the
truth gets `own_rows`, and could not see it. Checked and equal: bank and training reference blocks (first 16 peaks,
instrument 0; 36,232 shared random blocks identical), and the kernel's structure priors (max difference 0 on 18,716
shared keys). The kernel's 309 s priors stage is the 838 MB parquet read from `/kaggle/input`; it takes 0.8 s locally.
