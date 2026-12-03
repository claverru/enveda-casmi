# Data audit, 2026-11-12

Which data each stage drops or never sees, on disk and not yet downloaded, ranked by expected value for the hidden
test (about 400 novel natural products, timsTOF, ten adducts, 157-1,159 Da). Written after the first board score
(.293, [board-like metric](../evaluation/board-like-metric.md)). One molecule is worth .0025 MRR.

- Counts: `scripts/adhoc/probe_data_audit.py` (CPU, 4 threads, no peak lists), run `probe-data-audit`:
  `outputs/training/probe-data-audit/summary.md` and `dropped_training.parquet`. Caches `spectra-v2-9f0d26c510ae`,
  `structures-v1-8b38dd6ea23b`, pool `pretraining-v1.1-da70167cce11`, `configs/baseline.yaml`.
- "Expected value" columns are estimates from these counts, not measurements. Nothing here was trained or scored.
- External sizes were read from HTTP headers and record pages on 2026-11-12; nothing was downloaded.

## Ranked findings

| # | Item | Stage | Data lost | Test relevance | Fix | Cost | Expected value |
|---|---|---|---|---|---|---|---|
| 1 | Net-neutral molecules with charge-separated groups fail `describe` | 1, 3, 4, 5, 6 | 4,139 training SMILES in range (1.51%), 40,732 spectra (32,418 test adducts, 8,483 timsTOF); 2.2% of COCONUT and 3.9% of PubChem in range | High: 5 of 250 `enveda-np-examples` (2.0%), `gnps` 2.7%, `riken` 4.9%. Phosphocholines, carnitines, sulfoxides, nitro, N-oxides ionise as ordinary test adducts. Today no list can return them | Rewrite `[S+][O-]` as `S=O` before `describe`; give retrieval its own structure rows (key, SMILES, fingerprint, formula, mass, priors) that accept net-neutral charges, graphs only where `graph_of` passes | Rebuild structures and pool, bank refresh, refit pre-ranker and scorer; no retraining | +.005 to +.012 (8-16 molecules now certain zeros) |
| 2 | Natural-product priors on disk and computable are unused | 6 | COCONUT CSV columns `organisms`, `collections`, `annotation_level`, `np_likeness`, `dois` for 738,793 rows; a structure-computed NP-likeness for all 85.8M pool rows and de novo candidates | High: the board gap is class 2 with undocumented truths (.399 against .649); our priors are one COCONUT bit plus PubChem documentation counts | Add collection count, organism flag and annotation level per COCONUT key, and RDKit `NP_Score` for every candidate, as pre-ranker and scorer features | Rebuild prior arrays (CPU), refit; inference only | +.005 to +.02, uncertain |
| 3 | Deployed bundle leaves out the validation fold's `enveda-np-examples` | 4, 5, 7 | 59 structures (24% of the library's 245), 11,865 reference spectra, 287 of them `enveda-np-examples` timsTOF; the model also never trained on 2,048 structures (61,655 spectra) | High per molecule: the only same-pipeline natural products. Each test molecule among them loses every reference | Final bundle: bank over all rows; final model fitted with no hold-out | Code change in `refresh_bundle_memory.py` plus a GPU refresh; one fine-tune for the refit | +.001 per affected molecule; cheap |
| 4 | No forward model for same-formula candidates | 6 | ICEBERG weights trained on MassSpecGym (allowed) not downloaded | Medium: public ladder +.02 to +.03 from ICEBERG and GLACIER | Predicted spectra as one scorer feature; 8.5 h of the 9 h budget is free | New inference stage, weights and code to vet | +.01 to +.02 |
| 5 | Public spectra newer than the mid-2025 snapshot | 5, not downloaded | Multiplex 211,818 spectra of 77,177 new structures; MassBank 2026.03 adds 4,552 spectra; GNPS export 1.0M against our 220,849 | Medium: molecules the organisers count as class 2 or 3 may have a public spectrum now; public overlay +.003 to +.009 | Add as bank references and labelled structures only, not training | Download 0.5-2.2 GB, embed, bank refresh; inference only | +.003 to +.009 |
| 6 | Encoder pretraining sees no negative mode and no timsTOF | 2 | GeMS-A only (41.94M positive, 97% Orbitrap). Unused: all 2,539,608 `train.parquet` spectra (639,968 negative, 1.18M timsTOF), GeMS-B and C | Medium: 33% of `enveda-np-examples` spectra are negative; the GeMS-A pass was the largest encoder gain | Add every `train.parquet` spectrum to the replaced-peak corpus; then GeMS-C (41% QTOF) | One 1 h pretraining plus the fine-tune chain | +.003 to +.01 |
| 7 | Bank keeps only training-quality rows | 5 | 681,752 of 2,539,608 rows absent (26.8%); 6,284 labelled structures (2.3%) have no reference: 4,392 seen only through other adducts, 1,361 only above 20 ppm, 1,004 only under 5 peaks | Low to medium: `riken` (plants) loses 103,447 sparse and 36,148 high-error spectra | Bank rule separate from the training rule: every row of a labelled structure, precursor taken from the label | Bank refresh; inference only | +.002 to +.005 |
| 8 | Training-row filters | 4 | 177,404 under 5 peaks (`riken` 98,020), 346,949 other adducts (329,345 `enveda-180` dimers, all timsTOF), 62,268 above 20 ppm | Low: test spectra are rich (4 of 1,184 `enveda-np-examples` under 5 peaks) and never dimers | Dimer adduct ids with mass (m/z − shift) / 2; relabel adducts from the mass difference | Retraining | 0 to +.005 |
| 9 | PubChem files not downloaded | 6 | `SID-Map.gz` 3.6 GB (depositor per substance), `CID-Patent.gz` 6.6 GB, `CID-Title.gz` 1.9 GB | Low to medium: depositor classes give natural-product membership beyond COCONUT | Per-key depositor-class and patent counts | Download and CPU join; inference only | +0 to +.005 |
| 10 | Raw reference peaks are not used at inference | 7 | 2.54M spectra (dataset `casmi-train-spectra` is uploaded and unused) | Low to medium: class 1 against other instruments is the weak spot (plant .753, plasma .680) | Entropy and shifted-entropy match as scorer features | Inference stage | untested as a feature |

Not losses, checked:
- **±10 ppm window.** 0 of 178,656 `enveda-180` and 0 of 245 `enveda-np-examples` structures fall outside it (median
  corrected neutral mass per structure; 95th percentile 2.0 and 2.8 ppm). ±5 ppm would halve the candidates.
- **Pre-ranker depth 100**: recall .956, depth 250 adds nothing ([pre-ranking](../evaluation/timstof-eval-set/set-and-results.md#database-pre-ranking)),
  measured on documented truths only.
- **Peak cap 100**: 847,013 spectra (33%; `enveda-180` 57%) are truncated, but the top 100 hold 98.3% of intensity
  ([backlog](../../backlog/closed-ideas.md#dropped-2026-12-03-upstream-model-training)).
- **`MAX_SPECTRA` 16** equals the test maximum. **80 heavy atoms**: .015% of training and .24% of COCONUT in range.
- **LOTUS and NPAtlas as candidates**: already inside COCONUT (`Wikidata Natural Products` 196,592 rows, `NPAtlas`
  34,748).

## Stage 1: data preparation

**Structure filter (`describe`, `graph_of`).** The 2026-11-12 membership note calls the loss "permanent charges". Split
by net charge it is mostly neutral molecules written with separated charges:

| In-range structures, % | net charge | nitro | N-oxide | other zwitterion | other element or isotope | over 80 atoms | several fragments |
|---|---|---|---|---|---|---|---|
| training SMILES (274,794) | .215 | .404 | .069 | 1.034 | .039 | .015 | 0 |
| COCONUT (705,607) | 1.366 | .944 | .289 | .982 | .281 | .237 | .521 |
| PubChem, every 200th (600,299) | 1.725 | 3.224 | .124 | .582 | 2.420 | .145 | 7.930 |

| Dropped training SMILES in range | SMILES | spectra | test-adduct spectra | timsTOF spectra |
|---|---|---|---|---|
| quaternary-nitrogen zwitterions (1,477 phosphocholines, 288 betaine carboxylates) | 1,756 | 12,995 | 7,389 | 6 |
| nitro | 1,109 | 12,984 | 12,426 | 2,274 |
| sulfoxide written `[S+][O-]` | 943 | 9,335 | 7,263 | 6,050 |
| net charge (true ions, `[M]+`) | 590 | 11,001 | 4,901 | 0 |
| N-oxide | 190 | 3,836 | 3,772 | 109 |
| other zwitterions (azides, mesoionic, diazo) | 141 | 1,582 | 1,568 | 44 |
| other element or isotope | 107 | 1,033 | 1,009 | 10 |
| over 80 atoms | 40 | 317 | 303 | 0 |

- Net-charged ions matter little: the test has no `[M]+` adduct. The 4,139 net-neutral ones do.
- The sulfoxides are a notation problem. The competition's `normalized_smiles` writes `[S+][O-]`; PubChem writes
  `S=O`, which passes the filter, and the InChIKey is the same. So their pool rows exist but their 9,335 spectra are
  neither trained on nor banked.
- Nitro, N-oxide and azide fit the graph as five-valent nitrogen, which would let the decoder generate them; that
  changes the decoder vocabulary and needs decoder pretraining. Quaternary zwitterions cannot be graphs without
  charges; retrieval rows are enough for them.
- `enveda-np-examples`: 5 SMILES dropped (2 nitro, 2 zwitterion, 1 N-oxide), 10 spectra.

**Adduct mapping.** 362,731 raw rows have an adduct outside `ADDUCTS`; 346,949 remain after the structure filter.

| Adduct | spectra | `enveda-180` | SMILES | SMILES with no bank spectrum |
|---|---|---|---|---|
| `[2M+Na]+` | 190,033 | 188,158 | 55,469 | 2,793 |
| `[2M+H]+` | 92,041 | 89,487 | 25,725 | 1,206 |
| `[2M-H]-` | 56,172 | 52,933 | 16,010 | 327 |
| `[M]+` | 8,818 | 0 | 1,402 | 805 |
| `[M+C2H4O2-H]-` | 7,436 | 376 | 2,185 | 1,739 |
| `[M+2H]2+` | 1,717 | 0 | 1,001 | 623 |

Dimers are 28.5% of `enveda-180` and would add 39% to the timsTOF training spectra. `neutral_mass` has no formula
for them (it is null for every other adduct).

**Precursor error above 20 ppm: 62,268 spectra** (`riken` 36,148, `gnps` 12,676, `massbank` 8,508, `mona` 4,811).
- `riken`: 16,321 are within .02 Da and 15,387 within 50 ppm: loose precursor readings on correct labels.
- Mislabelled adducts show as mass differences: −1.01 Da (3,388), +21.98 Da (1,106, sodium for proton), +35.98 Da
  (1,635, chloride for deprotonation).
- `gnps` timsTOF (ion-mobility library): 1,307 of 8,599 structures have a median error above 10 ppm, 949 above 30.
- `fold_rows` computes this error from the measured precursor and the structure mass, so the fix for references is
  to take the precursor from the label.

**Minimum 5 peaks: 177,404 training spectra** (`riken` 98,020, `pluskal_ms2` 41,528, `massbank` 16,834); raw
`num_peaks` < 5 on 207,577 rows. **Repeated peaks of a structure:** 9,734. **Mass corrections** drop nothing.
**Tautomer and key merging:** 277,566 SMILES map to 271,731 labelled SMILES and 268,643 structures; merging loses no
spectra.

## Stage 2: encoder pretraining

- Uses 41,944,706 of 41,951,922 GeMS-A spectra (5-peak rule), one pass. Positive only, 97% Orbitrap, no adduct, energy
  or instrument inputs.
- Not used and on disk: every `train.parquet` spectrum. The task needs no label, so all 2,539,608 rows qualify,
  including the 722,194 that fine-tuning drops; 639,968 are negative and about 1.18M timsTOF.
- Not downloaded: GeMS-B (100M, 38.9 GB) and GeMS-C (201M; 52% Orbitrap, 41% QTOF), MIT, same Hugging Face dataset.
- Negative-mode and timsTOF unlabelled corpora need building from MassIVE through ReDU
  ([unlabelled corpora](../external-spectra.md#unlabelled-corpora)). Whether TIMS-Bench's feature tables for 10
  timsTOF datasets carry MS2 peaks is unverified.
- The ~1,500 test spectra are allowed for unsupervised use and unused.

## Stage 3: decoder pretraining

- 125,598,292 inputs (COCONUT 738,793 and all 124,859,499 PubChem CIDs) → 102,462,166 accepted → 86,016,337 keys →
  85,762,833 pool rows after removing 253,504 labelled keys ([pool provenance](../encoder/database-membership.md#pool-provenance)).
- The 23.1M rejected inputs are mostly salts and mixtures whose parent is already a row. The real loss is the charge
  filter: in range, 3.9% of PubChem and 2.2% of COCONUT are net-neutral molecules the decoder never sees and cannot
  emit. For class 3 this caps de novo on those chemotypes.
- The public notebooks' 105.9M PubChem channel against our 85.8M is mostly keying: we merge tautomers
  (102.5M accepted → 86.0M keys). The gap that matters is the 8.05% of in-range PubChem lost to the filters.
- No mass filter, no sampling: `pubchem_molecules` equals the file's line count.

## Stage 4: fine-tuning

`fold_rows` in its order, default config (2,048 held out):

| Step | spectra dropped | timsTOF | SMILES left with no spectrum |
|---|---|---|---|
| structure fails the graph filter | 64,184 | 8,493 | 5,835 |
| adduct outside the ten | 346,949 | 329,560 | 4,558 |
| precursor error above 20 ppm | 62,268 | 3,179 | 1,701 |
| held-out structures | 61,655 | 1,203 | 2,059 |
| fewer than 5 peaks | 177,404 | 4,779 | 984 |
| repeated peaks of a structure | 9,734 | 4 | 46 |
| **kept** | **1,817,414 (71.6%)** | 834,286 | 263,235 |

- Kept by library: `enveda-180` 813,892 of 1,153,785; `pluskal_ms2` 462,863; `gnps` 173,760; `riken` 170,653 of
  347,171 (49%); `mona` 71,030; `massbank` 59,146 of 101,727 (58%); `spectraverse` 38,353; `msdial` 24,301;
  `drug_plus` 2,061; `enveda-np-examples` 882 of 1,184; `masaryk` 473.
- The plant library `riken` loses half its spectra: 98,020 sparse, 36,148 high error, 21,200 held out, 13,582 to the
  structure filter.
- Polarity: 27% of kept non-timsTOF and 25% of kept timsTOF test-adduct spectra are negative. Nothing is excluded
  by polarity or instrument.
- Hold-out: 2,048 (structure, library) pairs, every fold-0 `enveda-np-examples` structure first. Only 21
  `enveda-180` structures are held out.

## Stage 5: kNN bank and labelled structures

Deployed bank (`refresh_bundle_memory.py`, `held_out` 1): **1,857,856 rows (73.2%)**.

- Still held out: 59 structures, 11,865 spectra (`riken` 5,289, `gnps` 1,967, `massbank` 1,381, `mona` 1,221,
  `pluskal_ms2` 912, `enveda-np-examples` 287). `fold_rows` always holds out every fold-0 `enveda-np-examples`
  structure, across all libraries.
- 262,359 of 268,643 labelled structures have a bank spectrum; 6,284 do not (6,160 in the test mass range). With
  the 5,835 filtered SMILES, about 12,100 of 277,566 SMILES (4.4%) have no class-1 reference.
- Labelled structures without a reference are still in the fingerprint list; filtered ones are in no list.
- The labelled set is `train.parquet` only. No external library adds structures or references.

## Stage 6: retrieval

- **Pool**: PubChem ∪ COCONUT keys minus labelled keys, through the structure filter (item 1).
- **Window**: no loss at timsTOF accuracy. Validation cannot see window losses: `fold_rows` drops validation
  rows above 10 ppm.
- **Priors**: COCONUT bit, lowest CID, substance count, PubMed count. Fitted on validation truths, which are
  library compounds: mean log PubMed 2.23 against .23 for pool candidates. COCONUT's own columns and any
  structure-computed prior are unused.
- **Candidate sources**: labelled, pool, de novo. Missing against the public line: forward-model scores and
  post-snapshot spectra. ChEBI, LIPID MAPS, PubChemLite and LOTUS add almost no structures beyond PubChem and COCONUT;
  their value would be as membership priors.
- **Scorer and pre-ranker data**: 2,008 fold-0 pairs.

## Stage 7: inference inputs

- Bundle: `model.pt` with the bank, config, scorer, pre-ranker, labelled `structures.parquet` (268,643) and four
  prior arrays. Pool dataset 7.9 GB.
- Not carried: raw reference peaks (item 10), any external library, FRIGID.
- The first submission took 17 min of the 9 h, so sample count, pool depth and extra stages have room.

## Sources not downloaded

| Source | Size | Overlap | Licence | Rules | Use |
|---|---|---|---|---|---|
| Multiplex Synthesis Library (GNPS) | 270,901 spectra, 547 MB | 80,207 new structures | CC0 default, per-library unverified | Allowed (newer public library) | Bank references; noisy positional labels |
| MassBank 2026.03 | +3,126 CyanoMetDB, +1,139 Shim, +287 MSSJ spectra | unchecked | per record CC BY or **CC BY-NC** | Allowed | Bank references |
| `ALL_GNPS_NO_PROPOGATED` | 2.23 GB, about 1.0M spectra | mostly ours plus Multiplex | CC0 default | Allowed; propagated annotations excluded | Delta against our `gnps` |
| Enveda-180 on Zenodo (20436851) | 1,158,293 spectra, 184,330 compounds, 8.9 GB | +4,508 spectra over `train.parquet`; CCS on 96% | CC BY 4.0 | Allowed by ruling | Little: test has no CCS column |
| GeMS-B, GeMS-C | 100M (38.9 GB), 201M | superset of GeMS-A | MIT | Allowed | Encoder pretraining |
| MassIVE timsTOF and negative runs via ReDU | about 9k timsTOF files | none | per dataset, mostly CC0, unverified | Allowed if public | Unlabelled corpus; heavy to build |
| PubChem `SID-Map`, `CID-Patent`, `CID-Title`, `CID-Synonym-filtered` | 3.6, 6.6, 1.9, 1.1 GB | n/a | public domain (NLM) | Allowed (PubChem counts ruled in). **Do not use the NIST depositor as a feature** | Priors |
| PubChemLite | 468,619 compounds | subset of PubChem | CC BY 4.0 | Allowed | Membership prior |
| LOTUS frozen v11 (Zenodo 19360665) | 90 MB with metadata | in COCONUT (196,592) | CC BY 4.0 on the record | Allowed | Organism metadata only |
| NPAtlas v2024_09 | 36,545 compounds | in COCONUT (34,748) | **CC BY-NC 4.0** | Allowed as non-commercial open data | Nothing new |
| ChEBI, LIPID MAPS | about 200k, 48k | in PubChem | CC BY 4.0 | Allowed | Membership prior |
| HMDB, FooDB | about 220k, 70k | in PubChem and COCONUT | **CC BY-NC 4.0** | Allowed as non-commercial open data | Membership prior |
| 67M natural-product-like SMILES (Tay et al. 2023) | 67,064,204 generated SMILES | unknown | CC BY 4.0 | Allowed (generated from COCONUT) | Class-3 candidate pool; recall of real molecules unknown, speculative |
| ICEBERG, MassSpecGym weights (`ms-pred`) | model | n/a | code MIT; weight licence unstated | Allowed only for the MassSpecGym weights with their training code | Forward model |
| GLACIER | model | n/a | code licence unverified | Check licence and training data | Forward model |
| DreaMS | model | n/a | MIT | Allowed by ruling | Embedding feature |

## Rules and licence check

From [competition facts](../../metadata/competition.md) and its organiser rulings (forum read 2026-11-02; the forum
was not re-read today).

- **Banned, with derivatives:** NIST and SIRIUS/CSI:FingerID. This covers ICEBERG's NIST'20 weights, MassFormer,
  3DMolMS, MIST and MSNovelist training sets, NPLIB1/CANOPUS, and the NIST23 rows that make up 48% of TIMS-Bench's
  library parquet. A PubChem depositor feature naming NIST would be a derivative.
- **Weights need original training code and permitted data.** CFM-ID fails (trained on METLIN). ICEBERG passes only
  with the MassSpecGym weights.
- **Commercial or closed, not usable:** Dictionary of Natural Products, Reaxys, SciFinder, METLIN, mzCloud, Wiley.
  KNApSAcK and Super Natural have no open bulk licence of their own; their rows inside COCONUT (CC0) are fine.
- **Non-commercial data is allowed** by ruling (MassBank CC BY-NC records, NPAtlas, HMDB, FooDB).
- **Public notebook datasets** are mostly CC BY-NC-SA 4.0 or carry the competition's terms. Winners deliver an MIT
  solution with training code, so rebuild from primary sources instead of depending on them.
- **Code:** OSI licence without commercial limits. RDKit `NP_Score` is BSD; GLACIER's licence is unverified.
- **Keep private:** anything derived from `train.parquet` (CC BY-NC, no redistribution), including Kaggle datasets.
- **To ask in the forum before relying on them:** whether GLACIER's released weights saw NIST, and whether Multiplex
  counts as a public reference library for the class definition.
