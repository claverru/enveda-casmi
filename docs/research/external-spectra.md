# External spectra

**Status, 2026-11-11.** TIMS-Bench's library parquet read on 2026-11-11. Sources surveyed and checked against our training data on 2026-11-06. The GNPS ion-mobility
spectra already in `train.parquet` were re-flagged as timsTOF ([timsTOF flag fix](../validation/runs/bit-pretraining.md));
GeMS-A became the stage-1 encoder pretraining corpus ([run log](../validation/runs/encoder-pretraining.md)); the
Multiplex Synthesis Library is in the kernel bank as part of `bank-extra-v2` ([closed ideas](../backlog/closed-ideas.md#retrieval-and-ranking)).
Nothing else here has been added to training.

Survey from byte-range peeks (a few kB) at GNPS MGF headers and the ReDU metadata dump; counts marked "est." come
from spectra per kB in sampled ranges times the file size. The overlap check downloaded only MGF header lines.

## Rules

- "You may also use any freely and publicly available external data" (data page). Organiser rulings
  ([competition facts](../metadata/competition.md)): non-commercial open data allowed; NIST and SIRIUS/CSI:FingerID
  data and derivatives banned; GNPS propagated ("suspect") annotations were excluded from `train.parquet` as
  inferred labels.
- Directly contributed GNPS spectra default to CC0; imported third-party libraries may differ
  ([GNPS docs](https://ccms-ucsd.github.io/GNPSDocumentation/browselibraries)). Per-library licences are unverified.
- We already hold `gnps` (220,849 spectra, 45,750 structures), `pluskal_ms2` (MSnLib MS2, 527,581 / 46,821), riken,
  massbank, mona, spectraverse, msdial, drug_plus, masaryk, enveda-180 and enveda-np-examples. Exact duplicate
  spectra were credited to one source, so library-level overlap is not visible from names.

## Overlap with our training data

Key: the competition metric key (`enveda_casmi.chemistry.metric_key`: no stereo, RDKit canonical tautomer, InChIKey
first block) of every train `normalized_smiles` (274,195 keys) and every external SMILES. A structure is ours when
its key matches a train metric key or `inchikey14`. "Passing" means our structure-cache filter (`describe` in
`src/enveda_casmi/data/structures.py`: ≤80 heavy atoms, C/N/O/F/P/S/Cl/Br/I, no isotopes, radicals or charges except
isocyanide, one fragment, kekulizable). From `train.parquet` only `normalized_smiles`, `inchikey14`, `ingest_lib` and
`instrument_type` were read. Work files: `data/external/overlap-check/` (git-ignored; `work/library_keys.parquet` has
one row per external spectrum with its key and filter status).

| Library | Spectra | Unique keys | Already ours | New | New passing (spectra) | Polarity | Instrument |
|---|---|---|---|---|---|---|---|
| MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED (4 partitions) | 270,901 | 82,996 | 2,789 | 80,207 | **77,177 (211,818)** | positive only | LC-ESI-Orbitrap |
| GNPS-ION-MOBILITY-LIBRARY | 24,081 | 7,293 | 7,293 | 0 | 0 | positive only | LC-ESI-ToF (timsTOF, CCS) |
| GNPS-ION-MOBILITY-LIBRARY-FILTERED | 119 | 72 | 72 | 0 | 0 | positive | LC-ESI-ToF |
| GNPS-REFRAME-DRUG-CCS-LIBRARY | 7,219 | 5,356 | 5,356 | 0 | 0 | positive only | LC-ESI-ToF (timsTOF, CCS) |
| TUEBINGEN-NATURAL-PRODUCT-COLLECTION | 980 | 322 | 315 | 7 | 6 (15) | 544 pos / 436 neg | ESI-Orbitrap |
| NEO-MSMS | 477 | 270 | 266 | 4 | 4 (4) | negative | ESI-Orbitrap |
| MIADB | 422 | 370 | 368 | 2 | 1 (1) | positive | LC-ESI-qTof |
| LEAFBOT | 802 | 287 | 283 | 4 | 0 | 456 pos / 346 neg | Orbitrap (10 QTOF) |
| WINE-DB-QTOF / -ORBITRAP | 1,383 / 383 | 177 / 181 | 177 / 180 | 0 / 1 | 0 | both | qTof / Orbitrap |
| ELIXDB-LICHEN-DATABASE | 534 | 518 | 518 | 0 | 0 | 437 neg / 97 pos | LC-ESI-Orbitrap |
| PHENOLICSDB, PYRROLIZIDINE-ALKALOID-SPECTRAL-LIBRARY, XANTHONES-DB, UM-NPDC | 320 / 165 / 109 / 69 | 67 / 79 / 19 / 21 | all but 1 | 1 / 0 / 0 / 0 | 0 | mixed | qTof / Orbitrap |
| TIMS-Bench libraries (below) | 7,589 | 5,470 | 5,470 | 0 | 0 | positive | timsTOF |

Over-80-heavy-atom SMILES skipped: 53 in Multiplex (74 spectra), 25 across the small libraries; 14 SMILES did not
parse. GNPS files: `https://external.gnps2.org/gnpslibrary/<LIBRARY>.mgf` (Multiplex as
`MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{1..4}.mgf`, 547 MB; the ALL partitions are 932 MB).

### Multiplex Synthesis Library

- Dorrestein lab, "Charting the Undiscovered Metabolome with Synthetic Multiplexing" (bioRxiv 2025.11.18.689170);
  raw data MSV000098637/628/639/640. IDs CCMSLIB00015343661 to CCMSLIB00016304299, `LIBRARYQUALITY=1` throughout.
- Adducts, all test adducts: [M+H]+ 177,165, [M+NH4]+ 50,009, [M+Na]+ 20,762, [M+H-H2O]+ 20,026,
  [M+H-2H2O]+ 2,765, [M+K]+ 174.
- Not in our `gnps`: only 2,789 of 82,996 keys are ours (2,621 via `gnps`, mostly reagents and simple products also in
  riken, msdial and massbank). Our parquet has no spectrum-ID column, so this is inferred from keys: the 53,061
  Multiplex spectra on shared keys face only 9,271 Orbitrap `gnps` spectra on those keys.
- Label quality: the SMILES is the expected esterification or amidation product chosen among positional isomers.
  Names carry "known isomers: n": 0 for 66,885 spectra (25%), 1 for 36,492, 2 for 35,658, 3 for 13,588, 4 for 5,720,
  5 or more for 112,558 (42%). Composition and scaffold are right; the attachment position is often wrong.
- Chemistry is narrow: combinatorial conjugates (bile acids, fatty acids, amino acids, phenolic acids, catechins)
  joined by ester or amide bonds. The 77,177 new passing structures equal 28% of our train keys, all Orbitrap
  positive mode.

### MassBank 2026.03 and Multiplex against our labelled structures (2026-11-14)

`scripts/adhoc/probe_external_banks.py`, output `outputs/experiments/database-members/banks/`, by metric key against
the labelled structures:

- **MassBank 2026.03**: 137,882 spectra of 18,190 structures. Of these, 15,924 spectra (8,042 structures, 1,370 absent
  from the pool) have no labelled structure, but only 2,880 are on test adducts: most are EI-B (8,770, GC-MS, mostly
  `Fac_Eng_Univ_Tokyo`). Negligible as bank references.
- **Multiplex FILTERED**: 270,901 spectra of 83,049 structures; 217,854 spectra of 80,262 structures are new (72,140
  absent from the pool), 203,175 on test adducts, all positive Orbitrap. Validation cannot measure the effect of
  adding it to the bank, because every validation truth is labelled. Adding it also needs an encoder pass over the
  spectra (GPU), and with noisy positional labels it risks strong wrong matches that send molecules to the matched
  regime.

### GNPS ion-mobility libraries are timsTOF spectra already in `gnps`

- All 7,293 and 5,356 keys are ours. Train `gnps` has 26,534 spectra with `instrument_type == "ToF"`, and 24,619 of
  them sit on the ion-mobility keys; GNPS writes these libraries as `LC-ESI-ToF`. REFRAME-CCS (7,219 spectra) is the
  same set as TIMS-Bench's `reframe_ms2s_with_ccs.parquet`, so these are timsTOF spectra.
- Our timsTOF flag required "tims" in `instrument_type`, so they were flagged as other instruments. Fixed on
  2026-11-06 ([timsTOF flag fix](../validation/runs/bit-pretraining.md)).

### TIMS-Bench (Zenodo 20816379)

- Enveda and UCSD (Rajkumar et al. 2026, preprint 10.64898/2026.05.23.724673); a single 9.1 GB zip, CC BY 4.0 data,
  Apache-2.0 code ([zenodo.org/records/20816379](https://zenodo.org/records/20816379),
  [github.com/enveda/tims-bench](https://github.com/enveda/tims-bench)). The listing was read through HTTP range
  requests on the zip's central directory, and the small library files (10.6 MB) were extracted the same way.
- Contents: MetaboScape, MS-DIAL and MZmine feature tables (raw, harmonised, annotated, DreaMS embeddings) for 10
  public timsTOF datasets and 3 ground-truth sets; `plant_spikein_lib.pq` (290 spectra, 39 structures),
  `nist_srm_spikein_lib.pq` (80 metabolites, no spectra), `reframe_spikein_lib.pq`, `reframe_ms2s_with_ccs.parquet`
  (7,219 spectra, 5,356 structures), `reframe_smiles_list.csv` (12,451 compounds) and
  `all_sorted_library_spectra.parquet` ([below](#tims-bench-library-parquet)).
- Every spike-in and ReFRAME structure is already ours (plant 39/39, NIST SRM 75/75, ReFRAME 5,356/5,356). The
  ReFRAME compound list has 3,625 keys not in train and the MSV000098263 confident annotations 1,729, neither with
  clean library spectra.
- Test-set risk: the hidden test is about 400 natural-product-like molecules on Enveda's Bruker timsTOF, and
  TIMS-Bench is Enveda timsTOF data from the same period. The plant spike-ins (gingerol, piperine, colchicine,
  withaferin A, ursolic acid and others) are class-1 plant natural products, and 4 of the 39 are in
  `enveda-np-examples`. Using them is allowed, but treat them as potential near-duplicates of test spectra: validation
  on similar molecules would be optimistic.

#### TIMS-Bench library parquet

Read 2026-11-11. The zip member is deflated (1.76 GB compressed, local header at byte 7,357,345,859), so only its byte
range was downloaded and inflated (CRC checked) to `data/external/tims-bench/all_sorted_library_spectra.parquet`
(git-ignored). Beside it: `light.parquet` (all columns but peaks), `tims_subset.parquet` (the three timsTOF libraries
with peaks, 9,884 rows) and `work/` (scripts; `tims_annotated.parquet` has one row per timsTOF spectrum with its group
and duplicate flags).

- 3,906,253 spectra, 109,576 InChIKeys; 2,893,050 positive, 1,005,059 negative, 8,144 null. Columns: `inchikey_2d`
  (a full 27-character InChIKey despite the name, never null), `ingest_lib`, `instrument_type`, `ionization_mode`,
  `normalized_adduct`, `normalized_mzs`, `normalized_intensities`, `precursor_mz`, `precursor_charge`,
  `precursor_error_ppm`, `num_peaks`, `ion_formula`, `experimental`, `NUMBER_FILTERED_PEAKS`, `esn` (all null),
  `__index_level_0__`. No SMILES, spectrum ID, collision energy, CCS or retention time.
- It is the competition's reference library snapshot (same `ingest_lib` dates) without `enveda-180`, `spectraverse`
  and `msdial`, plus NIST23 and the three TIMS-Bench spike-in sets. Its `gnps` has no `ToF` (ion-mobility) rows. Adducts
  use another notation (`[M-HO]+` for `[M+H-H2O]+`, `[M+H4N]+`); top: `[M+H]+` 1.61M, `[M-H]-` 616k, `[M+Na]+` 349k.
- It holds no spectra from the 10 public timsTOF datasets; those exist only as the zip's feature tables.

| `ingest_lib` | Spectra | InChIKeys | Positive | Instruments |
|---|---|---|---|---|
| `nist23_2025-05-07_2025-06-25` | 1,875,764 | 47,368 | 1,436,792 | HCD, IT-FT, Q-TOF |
| `gnps_2025-05-06_2025-06-26` | 847,190 | 51,993 | 623,031 | Orbitrap 676,983, qTof 61,196, others |
| `pluskal_ms2_2025-06-27` | 563,289 | 46,922 | 337,211 | Orbitrap |
| `riken_…`, `mona_…`, `massbank_…` | 368,806 / 140,306 / 97,319 | 16,207 / 13,660 / 7,912 | 327,284 / 97,332 / 65,523 | mixed |
| `reframe_spikein_lib` | 7,219 | 5,356 | null metadata | timsTOF (REFRAME-CCS) |
| `drug_plus_…`, `masaryk_…`, `casmi22_…` | 2,546 / 655 / 494 | 2,540 / 417 / 491 | 2,546 / 655 / 301 | mixed |
| `plasma_spikein_internal_lib` | 2,375 | 126 | 2,375 | Bruker timsTOF |
| `plant_natural_products_spikein_extracted` | 290 | 39 | null metadata | timsTOF |

**timsTOF spectra.** Only the three spike-in libraries (9,884 spectra). `plasma_spikein_internal_lib` exists only in
this file: Enveda timsTOF, positive, 126 InChIKeys (80 first blocks), endogenous plasma metabolites (amino acids,
organic acids, acylcarnitines, bile acids, catecholamines), median neutral mass 183 Da. Adducts: `[M+H]+` 529, `[M+Na]+`
233, `[2M+H]+` 230, `[M+H-H2O]+` 225, `[M+NH4]+` 160, `[M+H-2H2O]+` 154, `[2M+Na]+` 138, `[M+K]+` 68, others. Median 17
peaks (1 to 154), intensities scaled to max 1. Its `[M+H]+` precursors sit 0.65 mDa above theory, like
`enveda-np-examples` (0.69): the electron-mass correction is not applied. Plant and REFRAME rows have no polarity,
adduct or instrument; plant adducts were inferred from the precursor and the train SMILES mass (15 ppm).

**Against our training data.** Keyed by InChIKey first block against train `inchikey14`; timsTOF in train is the
prepared `timstof` flag (spectra-v2-9f0d26c510ae). Counts in brackets are test adducts with at least 5 peaks (plant:
inferred test adducts).

| Group | Plasma spectra | Plasma structures | Plant spectra | Plant structures | REFRAME spectra / structures |
|---|---|---|---|---|---|
| In train with timsTOF spectra | 867 (450) | 13 | 127 (44) | 11 | 7,219 / 5,356 |
| In train only through non-timsTOF spectra | **1,492 (787)** | **65 (60)** | **163 (72)** | **28 (21)** | 0 |
| Not in train, NIST23 references only | 16 (10) | 2 | 0 | 0 | 0 |
| In neither train nor the file's libraries | 0 | 0 | 0 | 0 | 0 |

- Inside the test mass range (157 to 1,159 Da) the class-1 plasma set keeps 679 spectra of 40 structures. Those
  structures have a median of about 200 non-timsTOF train spectra each. 6 plasma and 4 plant structures are also in
  `enveda-np-examples`.
- Class 2/3-like timsTOF queries: none usable (2 plasma structures, below the test mass range, referenced only by NIST23).
- Non-NIST library structures not in train: 758; NIST23 structures not in train: 34,506 (banned).
- Duplicates, with `clean_peaks` (100 peaks, precursor + 2 Da) and the `hash_peaks` hash against `peak_hashes.npy`:
  exact matches plasma 1, plant 0, REFRAME 8; m/z-only hash plasma 2, plant 0, REFRAME 72 (mostly few-peak collisions
  with `riken`). A loose key (precursor and top-5 m/z rounded to 0.01 Da) matches plasma 81, plant 7 and REFRAME
  6,853: REFRAME is the GNPS REFRAME-CCS library already in train `gnps` (`ToF`), reprocessed. The plasma and plant
  spectra are not in train.

**Use as a test-like evaluation set.** Built on 2026-11-11 as the [timsTOF evaluation set](evaluation/timstof-eval-set/INDEX.md).

- Class 1 at test conditions: the 787 plasma spectra (60 structures) and 72 plant spectra (21 structures) whose
  structures are in train only through non-timsTOF spectra. Query them against the train reference library and score
  the metric key's rank (top-1, MRR) and the full pipeline score. Apply the positive-mode electron-mass correction to
  the plasma spectra, as for `enveda-180`; plant precursors sit 0.44 mDa above theory, so their status is unclear.
  Report the timsTOF-in-train groups (450 + 44 spectra) separately: they are easier than the test.
- Held-out molecules: remove the 93 class-1 structures' spectra from training and keep them only as references, to
  measure class-1 retrieval for molecules the model never trained on; also remove them from the references for
  class 2/3-like timsTOF queries against PubChem or COCONUT candidates. This costs 93 of 275,810 train structures.
- REFRAME adds 2,882 timsTOF spectra (2,090 drug structures) with non-timsTOF train spectra, but only if the 7,562 train
  timsTOF spectra on those structures (mostly `gnps` `ToF`) are withheld from training and references.
- 60 structures is small: top-1 at 50% has a standard error of about 6 points per structure. Use it to choose
  directions, not to separate close runs.

**Risks.**

- NIST23 is 48% of the file despite the CC BY 4.0 record; NIST is banned by organiser ruling. Filter
  `ingest_lib` before any other use and never use those rows.
- Domain gap: the plasma molecules are small metabolites (median 183 Da against the test's 348), not natural products;
  only the plant spike-ins resemble the test.
- Near-duplicates of hidden test: plasma and plant spectra are Enveda timsTOF from the same period, and the plant
  natural products could be hidden-test class-1 molecules. Keep these spectra out of training while they serve as
  the evaluation set, or the score is optimistic; a final model may still train on them.
- Licence: plasma, plant and REFRAME spectra are public under CC BY 4.0 (attribution), so they count as freely
  available external data.

## Other labelled sources

| Source | Size | Notes | Verdict |
|---|---|---|---|
| MassBank 2026.03 ([releases](https://github.com/MassBank/MassBank-data/releases)) | adds 3,126 CyanoMetDB spectra (cyanobacterial peptides), 1,139 Shim-MassBank, 287 MSSJ | Per-record CC BY or CC BY-NC (allowed); our `massbank` snapshot date is unknown | CyanoMetDB would be novel microbial natural products; overlap not checked |
| DMIM-DRUG-METABOLITE-LIBRARY (GNPS) | 68.8 MB, est. 7k spectra | Positive, QTOF, partly putative labels | Low |
| MSnLib MS3+ trees ([zenodo 11163380](https://zenodo.org/records/11163380), v8, 17.6 GB) | over 2M spectra, 30k+ molecules | Fragment-ion spectra labelled with the parent molecule | Not usable as MS2 labels |

Checked and not useful: MassSpecGym (about 99% in ours); NPLIB1/CANOPUS (GNPS subset and SIRIUS-group data,
probably banned); MIST and MSNovelist training sets and the NIST-trained ICEBERG and GLACIER weights (NIST20, banned, including
simulations from NIST-trained models; the MassSpecGym-trained ICEBERG and GLACIER weights are MIT and allowed, checked
at the source in [forward models](encoder/forward-models/assessment.md#1-licences-and-weights)); MSnLib MS2 (already `pluskal_ms2`); GNPS-CONJUGATED-METABOLOME (no SMILES, see below);
GNPS-DRUG-ANALOG, GNPS-IIMN-PROPOGATED and ALL_GNPS with propagated annotations (inferred labels); FragHub (a
harmonisation tool, CeCILL-2.1, no new spectra); HMDB experimental MS/MS (from MoNA and MassBank, rest predicted);
CASMI (already a GNPS library); BMDMS-NP (almost certainly in ours via gnps or riken, unverified); NIST26, mzCloud
and vendor libraries (commercial); LSM-MS2 (not released); MassIVE-KB (peptides). `ALL_GNPS_NO_PROPOGATED.mgf` is
2.23 GB (est. 1.0M spectra, export 2026-03-29) against our 220,849 `gnps` spectra; most of the gap is MSnLib,
MassBank, MoNA and RIKEN duplicates and the Multiplex library.

## Additional external spectra notes

Two public Kaggle datasets by other teams, read as data only. Their value is as local validation that may track the
board, which none of our own sets has done; that is untested.

- **`<removed>`** (CC0; its author's team reads .550 on the board): a mock hidden set in the
  competition's `test.parquet` format, 100 molecules and 218 timsTOF spectra, with `truth.parquet` and
  `class_manifest.json` (18 class 1, 44 class 2, 38 class 3; 87 reference keys to hide from the library and, per class-3
  molecule, the keys to drop from candidate pools).
  - Class 2 and 3 are mostly `enveda-np-examples` molecules with their references masked; 88 of the 100 truths are in
    `train.parquet`, so all-data models have seen them and the masks act on the library and pools only. In our
    five-unit kernels one unit a molecule is clean (its fold's joint).
  - The 12 truths outside `train.parquet` come from two timsTOF sources not surveyed above: MassIVE `MSV000101494`
    (MetaSci; 9 class 2, 2 class 3) and Zenodo `20772997` (an Enveda labdane set; 1 class 2). Neither record has been
    opened.
  - **Test of whether it tracks the board:** score kernels that already have board scores on it, with its masks, and
    compare the order: ours from S103 (.157) through S104 (.427), S99 (.444) and S94 (.466) to S98 (.470), and
    CentralyDS's public base (.465), chain A (.522), chain B (.521) and fusion (.534). One molecule at rank 1 is .01
    here, so only gaps of about .02 or more can show. Not run.
- **`<removed>`** (titled "private" but public): another team's out-of-fold
  top-25 lists for 7,951 training questions (1,536 / 4,007 / 2,408 by class; 3,238 from `enveda-180`, 245 from
  `enveda-np-examples`), fold-honest, each candidate with a base position, a light forward-model score and a second
  model score, fused by reciprocal rank with constant 10, no gates; class-3 rows are BRICS products of library
  analogs. Their local read is .602.
  - The question ids are the team's own: they match neither row, structure nor sorted-key order of `train.parquet`,
    and there is no truth column.
  - Partial recovery: in 3,480 questions exactly one listed key has as many spectra in the question's library as the
    question has queries (59% of class 1, 48% of class 2, 27% of class 3). That ties those questions to a training
    structure, biased to questions whose truth is listed.
  - Use: their class design (which training molecules a strong team treats as class 2 and 3, and in what mix) and a
    third team's lists to compare ours against on the recovered questions. It gives no board link of its own.

## Unlabelled corpora

| Source | Size | Polarity and instruments | Licence | Use for us |
|---|---|---|---|---|
| **GeMS** (DreaMS, Nat. Biotechnol. 2025; [HF dataset](https://huggingface.co/datasets/roman-bushuiev/GeMS)) | GeMS-A 42M spectra (24.4 GB), A10 (14.6 GB), B 100M (38.9 GB), C 201M; ready slices `GeMS_A1_DreaMS_rand50k` (0.2 GB), `rand500k` (2.2 GB), `rand5M` (22 GB) | Positive only; GeMS-A 97% Orbitrap, GeMS-C 52% Orbitrap and 41% QTOF; timsTOF share unreported; from 4,467 MassIVE datasets (Nov 2022) | MIT | Ready today, HDF5; `rand500k` and `rand5M` are the first slices. Centroided, filtered, charge 1. The encoder-pretraining plan is in [Encoder pretraining objectives](encoder/pretraining-objectives.md) |
| GNPS-CONJUGATED-METABOLOME (NEGATIVE 36 MB, POSITIVE 3 partitions about 190 MB) | est. 100k spectra | Both polarities, Orbitrap, public studies | CC0 default | Conjugate spectra with delta-mass hints; small but includes negative mode |
| MassIVE, Metabolomics Workbench and MetaboLights raw runs, selected with the ReDU dump (`https://redu.gnps2.org/dump`, 1.6 GB TSV, est. 1.9M files) | In a 7 MB sample: Bruker about 4% of files, timsTOF about 0.5% (est. 9k files, about a fifth negative), Q Exactive dominant, negative 20-25% | Choose timsTOF and negative | Per dataset, mostly CC0 on MassIVE (unverified) | The only route to a timsTOF and negative-mode corpus. Raw `.d` files need TIMSCONVERT or timsrust; DreaMS has a [GeMS-construction tutorial](https://dreams-docs.readthedocs.io/en/latest/tutorials/constructing_gems.html). TIMS-Bench lists 10 vetted timsTOF datasets: MSV000084402, MSV000090327, MSV000091642, MSV000095813, MSV000096189, MSV000096291, MSV000097015, MSV000097967, MTBLS12332, ST002402 |
| DreaMS Atlas | 201M-spectrum network | positive | MIT | Embeddings and a kNN graph, not spectra |

## Conclusions

- Multiplex FILTERED is the only source with real novelty: 77k new structures passing our filters, 212k spectra,
  all test adducts, positive Orbitrap only. Its value depends on whether noisy positional labels help more than
  they hurt: test it as pretraining or down-weighted extra training data, or only the 25% with zero known isomers
  (about 67k spectra), and keep it out of validation.
- Skip ION-MOBILITY, REFRAME-CCS, TIMS-Bench and the small natural-product libraries as structure sources: together
  they add 11 new passing structures.
- TIMS-Bench's plasma and plant spike-ins are the only test-like class-1 evaluation set found: 859 timsTOF spectra of
  93 structures that train has only as non-timsTOF spectra ([TIMS-Bench library parquet](#tims-bench-library-parquet)).
- No public labelled negative-mode timsTOF set beyond enveda-180 and enveda-np-examples was found. An unlabelled
  timsTOF or negative corpus has to be built from MassIVE through the ReDU dump.
