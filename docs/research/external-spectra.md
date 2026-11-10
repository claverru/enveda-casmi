# External spectra

**Status, 2026-11-08.** Sources surveyed and checked against our training data on 2026-11-06. The GNPS ion-mobility
spectra already in `train.parquet` were re-flagged as timsTOF ([timsTOF flag fix](../ongoing/autoresearch/bit-pretraining.md));
the Multiplex Synthesis Library and GeMS are untried ideas in the [backlog](../backlog/untried-ideas.md#representation).
Nothing here has been added to training.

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

### GNPS ion-mobility libraries are timsTOF spectra already in `gnps`

- All 7,293 and 5,356 keys are ours. Train `gnps` has 26,534 spectra with `instrument_type == "ToF"`, and 24,619 of
  them sit on the ion-mobility keys; GNPS writes these libraries as `LC-ESI-ToF`. REFRAME-CCS (7,219 spectra) is the
  same set as TIMS-Bench's `reframe_ms2s_with_ccs.parquet`, so these are timsTOF spectra.
- Our timsTOF flag required "tims" in `instrument_type`, so they were flagged as other instruments. Fixed on
  2026-11-06 ([timsTOF flag fix](../ongoing/autoresearch/bit-pretraining.md)).

### TIMS-Bench (Zenodo 20816379)

- Enveda and UCSD (Rajkumar et al. 2026, preprint 10.64898/2026.05.23.724673); a single 9.1 GB zip, CC BY 4.0 data,
  Apache-2.0 code ([zenodo.org/records/20816379](https://zenodo.org/records/20816379),
  [github.com/enveda/tims-bench](https://github.com/enveda/tims-bench)). The listing was read through HTTP range
  requests on the zip's central directory, and the small library files (10.6 MB) were extracted the same way.
- Contents: MetaboScape, MS-DIAL and MZmine feature tables (raw, harmonised, annotated, DreaMS embeddings) for 10
  public timsTOF datasets and 3 ground-truth sets; `plant_spikein_lib.pq` (290 spectra, 39 structures),
  `nist_srm_spikein_lib.pq` (80 metabolites, no spectra), `reframe_spikein_lib.pq`, `reframe_ms2s_with_ccs.parquet`
  (7,219 spectra, 5,356 structures), `reframe_smiles_list.csv` (12,451 compounds) and
  `all_sorted_library_spectra.parquet` (2.2 GB, not read). The notebook output shows the last file uses the
  competition's own harmonised schema (`ingest_lib` such as `gnps_2025-05-06_2025-06-26`, `normalized_adduct`), most
  likely a sibling of `train.parquet`.
- Every spike-in and ReFRAME structure is already ours (plant 39/39, NIST SRM 75/75, ReFRAME 5,356/5,356). The
  ReFRAME compound list has 3,625 keys not in train and the MSV000098263 confident annotations 1,729, neither with
  clean library spectra.
- Test-set risk: the hidden test is about 400 natural-product-like molecules on Enveda's Bruker timsTOF, and
  TIMS-Bench is Enveda timsTOF data from the same period. The plant spike-ins (gingerol, piperine, colchicine,
  withaferin A, ursolic acid and others) are class-1 plant natural products, and 4 of the 39 are in
  `enveda-np-examples`. Using them is allowed, but treat them as potential near-duplicates of test spectra: validation
  on similar molecules would be optimistic.

## Other labelled sources

| Source | Size | Notes | Verdict |
|---|---|---|---|
| MassBank 2026.03 ([releases](https://github.com/MassBank/MassBank-data/releases)) | adds 3,126 CyanoMetDB spectra (cyanobacterial peptides), 1,139 Shim-MassBank, 287 MSSJ | Per-record CC BY or CC BY-NC (allowed); our `massbank` snapshot date is unknown | CyanoMetDB would be novel microbial natural products; overlap not checked |
| DMIM-DRUG-METABOLITE-LIBRARY (GNPS) | 68.8 MB, est. 7k spectra | Positive, QTOF, partly putative labels | Low |
| MSnLib MS3+ trees ([zenodo 11163380](https://zenodo.org/records/11163380), v8, 17.6 GB) | over 2M spectra, 30k+ molecules | Fragment-ion spectra labelled with the parent molecule | Not usable as MS2 labels |

Checked and not useful: MassSpecGym (about 99% in ours); NPLIB1/CANOPUS (GNPS subset and SIRIUS-group data,
probably banned); MIST, MSNovelist, ICEBERG and GLACIER training sets (NIST20, banned, including simulations from
NIST-trained models); MSnLib MS2 (already `pluskal_ms2`); GNPS-CONJUGATED-METABOLOME (no SMILES, see below);
GNPS-DRUG-ANALOG, GNPS-IIMN-PROPOGATED and ALL_GNPS with propagated annotations (inferred labels); FragHub (a
harmonisation tool, CeCILL-2.1, no new spectra); HMDB experimental MS/MS (from MoNA and MassBank, rest predicted);
CASMI (already a GNPS library); BMDMS-NP (almost certainly in ours via gnps or riken, unverified); NIST26, mzCloud
and vendor libraries (commercial); LSM-MS2 (not released); MassIVE-KB (peptides). `ALL_GNPS_NO_PROPOGATED.mgf` is
2.23 GB (est. 1.0M spectra, export 2026-03-29) against our 220,849 `gnps` spectra; most of the gap is MSnLib,
MassBank, MoNA and RIKEN duplicates and the Multiplex library.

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
- No public labelled negative-mode timsTOF set beyond enveda-180 and enveda-np-examples was found. An unlabelled
  timsTOF or negative corpus has to be built from MassIVE through the ReDU dump.
