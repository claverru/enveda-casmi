# Depositor priors

Arm 4 of the [fold-0 ranker queue](../../validation/runs/one-model-ranker/fold0-arms.md#gpu-queue), 2026-11-22, CPU only. The question: do PubChem depositor
classes separate truths from same-formula decoys beyond the priors the one-model ranker already has? Those priors
are SID count, PMIDs, lowest CID, and the COCONUT, ChEBI and PubChemLite flags.

**Verdict: mostly redundant; low priority for a fit.**
- With the SID-count bin held fixed, the natural-product and metabolome classes separate COCONUT-molecule truths as
  well as the shipped ChEBI and PubChemLite flags do (.64-.66 against .57-.63). Once those flags are also held
  fixed, they fall to .50.
- What survives is small, signed, and transfers doubtfully:
  - `spectral`: +.02 on all lists and +.20 on COCONUT molecules. Likely a validation leak.
  - `vendors` presence: +.03 to +.04. A catalogue-chemistry artifact.
  - `patents`: −.03 to −.04.
  - `medchem`: +.08 on COCONUT molecules, −.02 on novel undocumented.
- If a fit is ever run, the candidate columns are `patents`, `medchem` and `vendors`, never `spectral`.

## Data

- Downloads (2026-11-22, md5 verified, in `data/external/pubchem/source.txt`):
  - `https://ftp.ncbi.nlm.nih.gov/pubchem/Substance/Extras/SID-Map.gz`: 3,614,754,277 bytes, server date
    2026-11-22 07:39. It has 352,070,367 live SIDs, each with its source name, registry id and standardized CID.
  - `Source-Names` (73 kB) from the same folder, unused: SID-Map carries display names.
  - The PUG REST source table `https://pubchem.ncbi.nlm.nih.gov/rest/pug/sourcetable/substance/CSV` (233 kB), saved
    in `data/external/pubchem-sources/`. It lists PubChem's own category for each of 940 depositors, and all 939
    SID-Map sources match it by name.
- CID to SID comes from the local `CID-SID.gz` (2026-11-10, both link types, as `substances` used). CID to key comes
  from the local `CID-InChI-Key.gz` (2026-11-02, first 14 characters).
  - SIDs deposited after 2026-11-10 are missing, and so are CIDs created after 2026-11-02.
  - The PubChem InChIKey route agrees with the repo's keys: 98.5% of the fold-0 structures that have a CID find
    their key, against 0.2% of those without one.
  - The log depositor count correlates .96 with `substances`.
- Built table: `data/prepared/depositors-v1/depositors.parquet` (953 MB, by `scripts.tools.build_depositor_priors`
  in 3.5 min after about 5 min of unpacking).
  - Peak available RAM during the build was 7 GB.
  - 105,870,131 InChIKey first blocks, with distinct depositors per class as `UInt16` and all depositors as
    `depositors`.
  - `sources.parquet` maps each source to its class.
  - 70% of the fold-0 candidate structures have a row.

## Classes

Named sources come first. The other sources are classed by PubChem's category: journal publishers go to literature,
NIH Initiatives to medchem, and chemical and siRNA vendors to vendors. Everything left is counted only in
`depositors`. **Both NIST sources (MS Data Center, Chemistry WebBook) are dropped entirely**: the data audit bans NIST
derivatives.

`depositors-v2` (2026-11-22) counts both NIST sources in `spectral` (965,335 keys against 708,729): the host allows
a PubChem depositor flag including NIST (D/760328). The reads below are on v1; the ranker arm uses v2
([ranker queue arms 4 and 4b](../../validation/runs/one-model-ranker/fold0-multiplex-priors.md#arms-4-and-4b-depositor-and-adduct-pattern-priors)).

| Class | Sources | Keys | Note |
|---|---|---|---|
| `natural_products` | Jena cheminformatics (COCONUT's depositor), NPAtlas, TM-MC, DTU microbial, RIKEN NPDepo, CENAPT | 422,698 | 95.6% of its fold-0 structures are already COCONUT. No LOTUS or GNPS depositor exists |
| `wikidata` | Wikidata (LOTUS is published through Wikidata [est.]) | 865,183 | 45% COCONUT |
| `metabolomes` | HMDB, ChEBI, KEGG, BioCyc, LIPID MAPS, Metabolomics Workbench, GMD, WCMC, BMRB, WikiPathways | 343,155 | overlaps the ChEBI member flag |
| `spectral` | MoNA, MassBank Europe | 708,729 | 9.0% of labelled fold-0 structures against 0.9% of unlabelled ones |
| `exposome` | PubChemLite (ECI Luxembourg), NORMAN, ZeroPM, EPA DSSTox, SRS, ToxCast, Tox21, ChemIDplus, GSRS, CTD, tox databases | 3,027,445 | overlaps the PubChemLite flag |
| `medchem` | ChEMBL, BindingDB, DrugBank, DrugCentral, IUPHAR, TTD, Probes & Drugs, GLIDA, PDSP, Chemical Probes, NIH Initiatives | 4,127,772 | |
| `patents` | SureChEMBL, PATENTSCOPE, Google Patents, IBM, SCRIPDB, MolGenie | 46,242,630 | |
| `literature` | journal publishers, Nikkaji | 7,421,595 | |
| `vendors` | 552 vendor depositors | 54,359,536 | |

## Fold-0 read

`scripts.adhoc.read_depositor_priors` runs on `fold0/holdout`, inner fold 0, using the `roles` pack's
`candidates-class2.parquet` (class 3's truths are prior-masked).
- 10,565 lists have a truth and same-formula decoys, where a decoy shares the truth's formula hash in
  `structures.parquet`. There are 1,188,182 decoys.
- AUC is P(truth > decoy) within each list on log1p counts (ties count half), averaged over lists.
- Three pair sets:
  - "raw": every pair;
  - "SID": pairs in the truth's `substances` bin (rounded log1p SIDs);
  - "held": the SID bin plus the truth's COCONUT, ChEBI and PubChemLite flags.

Share with each class (> 0 depositors), truths against same-formula decoys:

| Class | All: truths | All: decoys | Novel undocumented (6,094): truths | Novel undocumented: decoys | COCONUT molecules (984): truths | COCONUT molecules: decoys |
|---|---|---|---|---|---|---|
| natural_products | .093 | .033 | .010 | .021 | .823 | .187 |
| wikidata | .104 | .034 | .012 | .021 | .754 | .191 |
| metabolomes | .092 | .018 | .004 | .006 | .712 | .103 |
| spectral | .125 | .020 | .036 | .006 | .724 | .074 |
| exposome | .107 | .043 | .019 | .038 | .652 | .110 |
| medchem | .177 | .150 | .068 | .156 | .716 | .124 |
| patents | .197 | .214 | .072 | .180 | .875 | .480 |
| literature | .114 | .056 | .018 | .037 | .736 | .256 |
| vendors | .887 | .718 | .949 | .776 | .796 | .305 |

Within-list count AUC, truth against same-formula decoys (.5 is chance). ChEBI and PubChemLite are the shipped flags,
shown for calibration; held fixes them at .500 by construction.

| Slice (lists raw / SID / held) | Pairs | NP | Wikidata | Metab. | Spectral | Exposome | Medchem | Patents | Literature | Vendors | Depositors | ChEBI | PubChemLite | `substances` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| All (10,565 / 9,924 / 9,577) | raw | .532 | .534 | .539 | .554 | .534 | .520 | .502 | .532 | .560 | .533 | .535 | .540 | .535 |
| | SID | .508 | .501 | .508 | .533 | .504 | .505 | .470 | .499 | .519 | .477 | .509 | .507 | .475 |
| | held | .502 | .498 | .500 | .524 | .496 | .500 | .468 | .495 | .516 | .472 | .500 | .500 | .470 |
| Novel undocumented (6,094 / 6,054 / 6,015) | raw | .495 | .496 | .499 | .515 | .490 | .456 | .444 | .490 | .518 | .471 | .500 | .501 | .469 |
| | SID | .498 | .498 | .500 | .515 | .493 | .481 | .456 | .491 | .520 | .455 | .501 | .503 | .452 |
| | held | .501 | .498 | .499 | .513 | .493 | .482 | .456 | .492 | .520 | .455 | .500 | .500 | .452 |
| COCONUT molecules (984 / 615 / 392) | raw | .854 | .796 | .832 | .838 | .802 | .824 | .824 | .803 | .843 | .908 | .802 | .789 | .943 |
| | SID | .664 | .533 | .637 | .748 | .592 | .625 | .499 | .534 | .543 | .628 | .630 | .565 | .618 |
| | held | .497 | .474 | .506 | .701 | .520 | .576 | .494 | .494 | .509 | .561 | .500 | .500 | .565 |
| Not Enamine (3,395 / 2,777 / 2,433) | SID | .539 | .506 | .531 | .579 | .528 | .535 | .476 | .515 | .561 | .556 | .532 | .525 | .558 |
| | held | .509 | .493 | .501 | .551 | .502 | .514 | .469 | .501 | .558 | .542 | .500 | .500 | .547 |
| GNPS, MassBank, MoNA truths (958 held) | held | .514 | .502 | .505 | .554 | .525 | .548 | .504 | .523 | .501 | .524 | .500 | .500 | .523 |
| Enveda-180 (6,988 held) | held | .500 | .499 | .500 | .514 | .495 | .494 | .467 | .493 | .503 | .447 | .500 | .500 | .445 |

Presence AUC (> 0 against 0), held pairs: vendors .534 (all), .537 (novel undocumented), .540 (Enveda-180), .517
(not Enamine), .519 (COCONUT molecules). Spectral is .521, .513, .514, .542 and .666 on the same slices, and patents
.470, .458, .469, .470 and .482. The other classes are within .015 of the count AUCs.

- **Raw separation is the SID count again.** On COCONUT molecules every class reaches .80-.85 raw, while
  `substances` alone gives .943.
- **With only the SID bin held, the depositor classes match the shipped flags, and the flags then absorb them.**
  On COCONUT molecules, the natural-product, metabolome and medchem classes (.664, .637, .625) are as strong as
  ChEBI (.630) and stronger than PubChemLite (.565), which gave +1.1 board-like in
  [version 5](forward-models/glacier-rerank.md#version-5-database-memberships-2026-11-14). Holding the three flags fixed takes the
  first two to .497 and .506; medchem keeps .576. On all lists every flag-like class sits within .01 of the shipped
  flags at SID level (.50-.51).
- **`spectral` keeps a held signal (.524 all, .701 COCONUT molecules, .554 library truths), most likely a leak.**
  - Every fold-0 truth is a measured library molecule, and labelled structures carry the class ten times as often
    as unlabelled ones (9.0% against 0.9%).
  - Enveda-180 truths, which are Enveda's own timsTOF measurements, carry it at 3.5% and keep only .514.
  - Board class-2 truths are Enveda measurements outside the training libraries. Whether they have a MoNA or
    MassBank deposit is unknown, and less often is likely [est.]. The `bank` prior already flags measured
    candidates where that is legitimate.
- **Vendor presence (+.03 to +.04 held)** reflects catalogue chemistry. 94.9% of novel undocumented truths are
  vendor-deposited against 77.6% of their decoys, and most of those truths are likely Enveda-180 compounds [est.]. On a
  natural-product test set the vendor class is likely to turn the other way [est.]. LIPID MAPS did that in version 5,
  with a negative weight.
- **Patents run negative (−.03 to −.04 held on all, novel undocumented and Enveda-180)**: decoys are more often
  patented. The total depositor count (.455-.472) and `substances` (.445-.470) point the same way, so part of this is
  the same "heavily registered decoy" direction.
- The 61 `enveda-np-examples` lists are well documented, so every class is near .9-1.0 raw. Only 8 lists survive
  holding the priors fixed, too few to read.

## Integration, if it is ever tried

No ranker code was changed. The smallest wiring for, say, `patents`, `medchem` and `vendors` as log1p prior columns:

1. In `crossencoder/store.py`, add the names to `PRIORS` before `"bank"`. `batches.py` appends `bank` last, and
   `candidates.py` takes `DATABASE_NAMES = PRIORS[4:7]` by position, so the new names go after `annotations`. Extend
   `ABSENT_PRIORS` with `0.0` and `PRIOR_SCALE` with `10.0`. `Cache.documentation`'s index list `[0, 2, 3, 4, 5, 6]`
   stays valid, and so does the class-3 truth mask (`prior_masked`). `model.py`'s `prior_in` width follows
   `len(PRIORS)`, so old checkpoints will not load.
2. In `crossencoder/candidates.py`, add a `load_depositors(path)` beside `load_members`: scan
   `depositors-v1/depositors.parquet`, semi-join the registry's keys, and apply `log1p`. Join it in `Registry.table`
   next to `members`, filling nulls with 0.
3. `Registry.save` is called with `load_members(self.members)` in the `Candidates` stage of
   `scripts/adhoc/build_crossencoder_caches.py`, and `predict_ranker.py` passes `members=` to that stage. Each needs a
   matching `depositors` path.
4. The existing stores (`fold0/holdout`, `fold0/multiplex`) only need the columns joined into their
   `structures.parquet` by `key`. `Cache` reads `PRIORS[:-1]` from that file, so no candidate rebuild is needed.
5. The Kaggle ranker dataset needs the table. The full parquet is 953 MB. Two smaller forms would ship instead:
   - the chosen columns restricted to the pool's keys (`pretraining-v1.1-da70167cce11/keys.parquet`), as uint8 arrays
     in pool order;
   - a key-joined parquet with only those columns and only its non-zero rows.
