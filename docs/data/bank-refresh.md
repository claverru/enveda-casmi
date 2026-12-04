# Bank refresh: outside reference spectra for the ranker kernel

Board-only idea from the [public pass](../research/review/2026-11-22-public-pass.md) (public notebooks lose .007
without outside references; [ranker queue](../validation/runs/one-model-ranker/fold0-kernel.md#kernel-and-board)). Our shipped bank is the 2,490,309
labelled spectra of `casmi-joint-novo-roles`. This adds outside spectra as extra bank rows at inference and extends
the structure set the ranker's lists draw from. It cannot be read on fold 0.

**Status (2026-11-30): shipped and finished as an idea.** The bank extra has been in every ranker kernel since sub 52
(below). `data/prepared/bank-extra-v1` and `outputs/kaggle/bank-extra-roles` were deleted on 2026-11-29 and 2026-11-27;
the current builds are `bank-extra-v2` (`outputs/kaggle/bank-extra-v2-roles`) and the one exported for each joint by
`export_bank_extra.py` ([data registry](registry.md)). This page stays as the reference for how the extra rows
are built and consumed (counts below are those of v1); no work on it is open. Moved from `docs/ongoing/` on
2026-12-03.

Status at the first build (2026-11-23):
- CPU build done.
- Kernel option written and off by default.
- Checked on CPU with random embeddings: the batch layout, `ExtraBank.load` and its refusals, the list merge, and
  `extend_sources`.
- Board read (2026-11-24): sub 52 is sub 51 plus `--bank-extra` (datasets `casmi-bank-extra-roles`,
  `casmi-ranker-fold0-full-e4-bank-extra`). It ran end to end in 18 min with 0.5 GiB more RAM. Visible .823 against
  51's .824, with rank 1 changed on 1 of 400 lists and 88 lists different. Public .442: +.001 against 51, and level
  with 41 when rounded but sorting just above it. A small gain with no loss, so later ranker kernels keep it.

## What is built

`data/prepared/bank-extra-v1` (`scripts/tools/build_bank_extra.py`, CPU, about 20 min at 4 processes; 552 MB with the `side/` structure cache):

- **Sources, in dedupe order:**
  1. Multiplex Synthesis Library, all four FILTERED partitions and every role (hold-out and cut included). The host
     allows it as an inference-time reference library (D/757307).
  2. MassBank 2026.03, `MS2` records only. Source:
     `https://github.com/MassBank/MassBank-data/releases/download/2026.03/MassBank_NISTformat.msp`, 137,309,196 bytes,
     matching the 2026-11-14 copy. Licence: per record CC BY or CC BY-NC.
  3. GNPS `ALL_GNPS_NO_PROPOGATED.mgf`, the export of 2026-03-29 (956,358 spectra, all MS2), downloaded 2026-11-22
     from `https://external.gnps2.org/gnpslibrary/ALL_GNPS_NO_PROPOGATED.mgf` to `data/external/gnps-all`. Two parts
     are left out: `LIBRARYQUALITY` 4 (in silico, 3,065) and `GNPS-NIST14-MATCHES` (5,763, labels from NIST14 library
     hits). Licence: GNPS-contributed spectra default to CC0, and imported libraries keep their own; per-library
     licences are *unverified*.
- **Cleaning, the spectra cache's rules:**
  - adduct mapped to one of the 13 named adducts (GNPS `NAME` suffix or MassBank `Precursor_type`, brackets and
    charge stripped, then a fixed table);
  - at least 5 raw peaks, then `clean_peaks`: m/z above 0 and up to precursor + 2, top 100 by intensity, intensities
    relative to the base peak;
  - at least `min_peaks` (5) kept;
  - `corrected_adducts`, then precursor error within 20 ppm against the structure mass.
- **Field conventions, as train stores each library:**
  - MassBank: energy in eV, with NCE and percent values converted as NCE × precursor / 500; base peak missing. On
    the 73,948 bank-matched records where both sides have an energy, the parsed value is within .15 eV of train's on
    56,153 (76%). The rest are mostly ramps and other conversions; only 2,256 MassBank rows are kept.
  - GNPS: no energy; base peak is the raw maximum. Instrument is `SOURCE_INSTRUMENT` without its ion-source prefix
    (`ESI-Orbitrap` → `Orbitrap`, `LC-ESI-ToF` → `ToF`), which gives train's timsTOF flag.
  - Multiplex: as `build_multiplex_training.py` (Orbitrap, no energy).
  - Electron-mass shifts: none, since no source is in the uncorrected lists.
- **Deduplication by the loose key:** precursor and the five most intense peaks, rounded to 0.01. Ties in intensity are
  broken by m/z on both sides. The repo's `loose_keys` breaks them by array order, which picked other peaks on 118 of
  3,000 sampled bank rows, mostly RIKEN's integer intensities. A row is dropped when its key matches any of the 2,539,608 labelled
  spectra (by stored precursor, whatever the label), or an earlier extra row of the same structure (Multiplex, then
  MassBank, then GNPS).
  - The second rule is per structure because Multiplex lists one spectrum under each of its candidate positional
    isomers.
  - On the training-role Multiplex rows, 167,974 spectra carry only 36,066 keys. A global first-wins dedupe kept
    16,501 of 58,172 structures; it would also pick one isomer arbitrarily and give it a strong match.
  - Kept, the isomers tie in the spectral list and the ranker separates them.
- **Isomer cap (coordinator's decision, 2026-11-23):** a spectrum listed under more than 5 structures
  (`MAX_ISOMERS`) is dropped. Such a spectrum carries no identity information and would flood the spectral list.
  - Before the cap, the 76,818 keys of the per-structure build carried 1 structure for 49,988 keys, 2-9 for 24,292,
    10-24 for 1,977 and 25 or more for 561, at most 451.
  - The cap removes 77,971 spectra on 5,665 keys, all but one of them Multiplex.
  - 40,558 structures lose every spectrum, 40,454 of them new. Their structures leave the set.
  - Builds compared: global first-wins dedupe, 76,818 spectra and 26,012 new structures; per structure, 185,767 and
    78,200; per structure with the cap (current), 107,796 and 37,746.
- **Structures:** one per metric key.
  - A labelled key keeps its labelled id, so its spectra become extra rows of a labelled structure.
  - A new key gets id 273,615 + k, with fingerprints and formulas from `write_structures` (the labelled cache's rule)
    and the four database priors of its pool or retrieval row (zeros when absent), as a pool candidate would carry.
- **Measured-peak store:** the kernel's `bank-references` store (hard links from `casmi-ranker-fold0-full-e4`) plus new
  blocks for every (structure, GLACIER adduct) pair with no block yet, one block per instrument class, chosen as
  `BankReferences` does. Existing blocks are untouched. `pair_rows` covers the new ids.

## Counts

Stages: records parsed with a known adduct, a SMILES and at least 5 raw peaks → at least 5 cleaned peaks → key not
in the bank. "Kept" counts rows after the structure, ppm, per-structure dedupe and isomer cap steps.

| Source | Records | ≥ 5 peaks | Not in bank | Kept spectra ↑ | Structures | New structures ↑ | New, outside the pool |
|---|---|---|---|---|---|---|---|
| Multiplex | 270,899 | 270,887 | 260,551 | 87,790 | 40,192 | 37,569 | 30,745 |
| MassBank 2026.03 | 78,566 | 78,341 | 3,077 | 2,256 | 405 | 131 | 6 |
| GNPS | 692,421 | 676,608 | 23,819 | 17,750 | 8,935 | 47 | 28 |
| Total | 1,041,886 | 1,025,836 | 287,447 | 107,796 | 49,243 | 37,746 | 30,779 |

- **Collapse against the bank:** 96% of MassBank and 96.5% of GNPS rows match a labelled spectrum, so the parse
  reproduces train's peaks. GNPS adds new spectra of labelled structures, mainly MSnLib (13,608) and MassBank (590);
  it adds almost no structures.
- **Coverage:** 107,633 of the 107,796 rows are on test adducts; the rest are dimers.
- **Measured-peak store:** 51,719 new (structure, adduct) pairs, giving 206,876 blocks, all with a spectrum.
  `pair_rows` becomes (311,361, 40) and the block count goes from 1,648,232 to 1,855,108.

Kept spectra by test adduct:

| Adduct | Multiplex | MassBank | GNPS |
|---|---|---|---|
| `[M+H]+` | 55,104 | 1,431 | 9,518 |
| `[M+NH4]+` | 16,596 | 0 | 386 |
| `[M+Na]+` | 8,050 | 18 | 618 |
| `[M-H2O+H]+` | 6,396 | 0 | 629 |
| `[M-2H2O+H]+` | 1,517 | 0 | 64 |
| `[M+K]+` | 127 | 0 | 78 |
| `[M-H]-` | 0 | 800 | 4,288 |
| `[M+CH2O2-H]-` | 0 | 7 | 1,363 |
| `[M+Cl]-` | 0 | 0 | 641 |
| `[M-H2O-H]-` | 0 | 0 | 2 |
| dimers (`[2M-H]-`, `[2M+Na]+`, `[2M+H]+`) | 0 | 0 | 163 |

Full per-library counts are in `data/prepared/bank-extra-v1/counts.json`.

## How the kernel consumes it

- **GPU embed** (`scripts/pipeline/export_bank_extra.py`):
  - embeds every extra row with the joint export's encoder exactly as `export_joint.py` embeds the bank:
    `backbone_tokens(...)[3]`, `memory.encode`, float16 autocast, bfloat16 then float16 storage;
  - writes `embeddings.npy` and `owners.npy`;
  - hard-links `structures.parquet`, `fingerprints.npy`, `formulas.npy` and `reference/`;
  - the manifest records the joint's `checkpoint_sha256` and the structure offset.
- **Kernel** (`predict_ranker.py --bank-extra <dir> --references <dir>`, off by default):
  - The field `bank_extra` sits on `Packed` in `build_crossencoder_caches.py`, so Encode, Pool and Candidates receive
    it. The code is in `enveda_casmi/crossencoder/extra.py`.
  - **Encode:** the joint's kNN memory is left as shipped, so `probabilities.npy` and the kNN prior do not change. A
    second `SpectralIndex` over the extra rows gives each molecule its own top 26. These are merged into the bank's
    spectral lists by structure, taking the best score, and the top 25 are kept for both worlds.
    - It fails if the extra folder was embedded by another checkpoint, numbers its structures from another offset, or
      if the linked reference store does not cover the new ids.
  - **Candidates:** `extend_sources` appends the new structures' keys, SMILES, priors, fingerprints and formulas to
    `StructureSources`, and their keys to its labelled map. Spectral ids past 273,615 then resolve, and de novo
    candidates with those keys get the bank flag and measured block. This holds wherever the candidate comes from,
    including pool rows and de novo draws outside the spectral list.
  - **Unchanged:** Pool. New structures outside the pool reach the lists only through the spectral list or de novo.
  - **Measured block:** `batches.py` reads `reference_rows[labelled id]`, which is why `--references` must be the extra
    folder.
- **Off path:** without `--bank-extra` every stage runs the old code. `bank_extra` is None, so the spectral loop
  writes the same frame and no sources are extended.

Commands, after the CPU build (the GPU step is the user's):
```
nice -n 19 uv run --locked python -m scripts.pipeline.export_bank_extra \
  --joint outputs/kaggle/joint-novo-roles/dataset --extra data/prepared/bank-extra-v1 \
  --output outputs/kaggle/bank-extra-roles/dataset
```
Register the folder in the same change; check-data fails on an unregistered `outputs/kaggle` directory:
```
| `outputs/kaggle/bank-extra-roles` | `dataset/` of `scripts/pipeline/export_bank_extra.py` for `joint-novo-roles` and `data/prepared/bank-extra-v1` (extra-row embeddings and owners, hard links of the new structures and the extended `reference/`), read by `predict_ranker.py --bank-extra` ([bank refresh](bank-refresh.md)) | current |
```
Then upload it as a dataset (for example `casmi-bank-extra-roles`). In the ranker notebook add
`--bank-extra <mount> --references <mount>`, and ship code that contains `crossencoder/extra.py`.

## Kaggle-side cost

- **GPU embed (local, the user's step; done for v1, 2026-11-24):** 107,796 rows. The bank's 2,539,608-row pass (`export_joint.py`, same
  batching) took 96 s in `joint-novo-v4/export.log`, so this is about 4 s of encoding plus about 1 min to load the
  joint and its memory.
- **Dataset, about 520 MB [est.]:**
  - `embeddings.npy`: 107,796 × 512 float16, 110 MB;
  - `owners.npy`: 0.4 MB;
  - new structures: 21 MB;
  - `reference/`: 391 MB. It replaces the 347 MB `bank-references` store, so a ranker dataset could drop its own copy.
- **Kernel time, about 1 min more [est.]:**
  - The extra `SpectralIndex` covers 4% of the bank's rows, with the same per-molecule loop as the bank's spectral
    lists.
  - `extend_sources` and the store link take seconds.
  - Lists keep 25 spectral entries, so the candidate and GLACIER/ICEBERG work grows only by the new structures that
    displace repeats. The base spectral stage's own timing on the T4 is the reference.
- **RAM:** about 0.5 GB more (the extra embeddings on the GPU, the store read by mmap).

## Risks and rules

- **Unmeasurable before the board.** Lists changed at inference without a refit lost .014 and .031 (submissions 25 and
  26). Here only the spectral list changes, never the kNN prior, but the ranker never saw outside spectra or Multiplex
  positional mislabels as bank rows. One board slot reads it against the same kernel without the flag (sub 52: +.001, see the status above).
- **No fold-0 set may read the extras.** They hold the hold-out's Multiplex structures, and their spectral lists ignore
  `banned.npz`.
- **MassBank and GNPS licences** are per record or per library. GNPS imported libraries are *unverified* (BMDMS-NP,
  MSnLib, PNNL and others).
- **Extra prior columns** (`crossencoder/priors.py`, always on) are keyed by structure key over the set's
  registry. New structures get them from the same per-key tables, so missing keys follow those tables' own fill.
