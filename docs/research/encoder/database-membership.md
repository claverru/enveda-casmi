# Database membership of labelled and pool structures

Analysis of 2026-11-11, CPU only. Which labelled structures are in PubChem or COCONUT (real class-2-like against
class-3-like molecules), and where each pool row comes from (COCONUT, lowest PubChem CID).

Sources:
- Labelled structures `data/prepared/structures-v1-8b38dd6ea23b` (268,643; fold = `split_hash % 5`), libraries from
  `spectra-v2-9f0d26c510ae` through `labels.parquet`.
- PubChem `CID-InChI-Key.gz` and `CID-SMILES.gz` (downloaded 2026-11-02, 124,859,499 CIDs); COCONUT
  `coconut_csv-11-2026.zip` (738,793 SMILES).
- Pool `data/prepared/pretraining-v1.1-da70167cce11` (85,762,833 rows) and its described store
  `data/prepared/described-v1-8b38dd6ea23b`.
- Validation rows `outputs/training/probe-unified-list-s3-smiles/rows.parquet` (2,008 fold-0 (structure, library)
  pairs, 1,846 structures).

Scripts and outputs in `outputs/analysis/database-membership/` (git-ignored): `membership.py`, `pool_provenance.py`,
`spot_check.py`, `membership.md` (full tables and the list of fold-0 absent molecules); for the
[documentation prior](#documentation-prior) `cid_targets.py`, `documentation.py`, `documentation_report.py` and
`documentation_report.md`.

## Short answer

1. **Two routes, and the route matters.** The metric key is the InChIKey block of the stereo-free *canonical
   tautomer*; PubChem's and COCONUT's InChIKeys are of the deposited tautomer.
   - Raw route: metric key against the first 14 characters of the PubChem/COCONUT InChIKey.
   - Canonical route: metric key against the store's metric keys of the PubChem and COCONUT SMILES (the same keys
     the pool uses). It misses SMILES the store rejects (salts, charges, isotopes, > 80 heavy atoms).
   - 2,925 labelled structures (1.1%) are in PubChem only by the canonical route; 10 only by the raw route.
   - **Absent from both databases by every route: 15,131 (5.6%).** The raw route alone says 18,018; the ~2,900
     extra are tautomer artefacts (riken 737 → 3, mona 416 → 2, msdial 343 → 0, massbank 139 → 0).
   - The older list `structures-v1-81bf221094c1/novel_structures.parquet` (competition `inchikey14` against the raw
     InChIKeys, 15,473) agrees: 15,130 of its structures are in the 15,131. Same structure ids (identical
     `labels.parquet`).
2. **Real class-3-like molecules are mostly GNPS analogue series.** Of the fold-0 validation pairs, 232 (11.6%) are
   absent by every route, all GNPS, and 181 of them are *not* novel (nearest training Tanimoto ≥ .7). They are
   N-alkyl amino acids, bile-acid amidates and esters, N-acyl amides, PEG-like oligomers: new members of synthetic
   series with siblings in training. Absence from the databases and novelty against training are nearly
   independent, in the wrong direction (novel share .22 among absent against .49 among present).
3. **`enveda-180` is not outside PubChem.** 96.9% of its 181,874 structures are in PubChem (raw route), 46 in
   COCONUT. 4,817 (2.6%) are absent by every route.
4. **`enveda-180` fold-0 is trained on.** `fold_rows` holds out 2,048 (structure, library) pairs drawn only from the
   five validation libraries (all `enveda-np-examples` pairs plus a seeded sample); the reconstruction matches all
   2,008 pairs of `rows.parquet`. Of 36,212 `enveda-180` fold-0 structures only 21 are held out (they also have
   spectra in a validation library); 3 of them are absent from both databases. The 1,114 absent `enveda-180`
   fold-0 structures sit in training.
5. **Pool provenance is not stored but is reconstructed exactly** (below): 416,338 pool rows are in COCONUT
   (406,772 also in PubChem, 9,566 COCONUT only); 85,753,267 have a PubChem CID.

## Membership counts

Raw route unless stated; "neither (any route)" is absent by both the raw and the canonical routes.

| Set | structures | PubChem | COCONUT | both | neither | neither (any route) |
|---|---|---|---|---|---|---|
| all labelled | 268,643 | 250,520 (93.3%) | 22,673 (8.4%) | 22,568 (8.4%) | 18,018 (6.7%) | 15,131 (5.6%) |
| fold-0 validation pairs | 2,008 | 1,710 (85.2%) | 1,029 (51.2%) | 1,027 (51.1%) | 296 (14.7%) | 232 (11.6%) |
| `enveda-180` | 181,874 | 176,225 (96.9%) | 46 (0.0%) | 46 | 5,649 (3.1%) | 4,817 (2.6%) |
| `enveda-180` fold 0 | 36,212 | 35,098 (96.9%) | 7 | 7 | 1,114 (3.1%) | 927 (2.6%) |

By library (a structure counts in every library it has spectra in):

| library | structures | PubChem | COCONUT | neither | neither (any route) |
|---|---|---|---|---|---|
| enveda-180 | 181,874 | 96.9% | 0.0% | 5,649 | 4,817 |
| pluskal_ms2 | 46,029 | 96.1% | 15.8% | 1,785 | 914 |
| gnps | 43,741 | 77.0% | 34.0% | 9,982 | 9,095 |
| riken | 14,548 | 94.7% | 74.6% | 737 | 3 |
| mona | 10,867 | 96.0% | 76.6% | 416 | 2 |
| spectraverse | 8,362 | 78.8% | 22.3% | 1,749 | 794 |
| msdial | 8,175 | 95.5% | 78.2% | 343 | 0 |
| massbank | 8,043 | 98.1% | 62.6% | 139 | 0 |
| drug_plus | 2,404 | 97.8% | 71.0% | 49 | 10 |
| masaryk | 401 | 99.5% | 83.5% | 2 | 0 |
| enveda-np-examples | 245 | 98.8% | 94.7% | 3 | 0 |

Fold-0 validation pairs by library, raw neither → any-route neither: gnps 258 → 232 (of 1,154), riken 16 → 0,
mona 14 → 0, massbank 6 → 0, `enveda-np-examples` 2 → 0. By novelty: novel 91 → 51 (of 924), not novel
205 → 181 (of 1,084).

## Molecules in neither database

- 18,018 raw (15,131 any route), spread evenly over folds (3,562-3,646 per fold, raw).
- Libraries (raw): gnps 9,982, `enveda-180` 5,649 (5,480 have spectra only there), pluskal_ms2 1,785,
  spectraverse 1,749, riken 737, mona 416, msdial 343, massbank 139, drug_plus 49, `enveda-np-examples` 3,
  masaryk 2.
- Size: absent molecules have a wider mass range than present ones; the median is close. The `enveda-180` absent
  set is narrow and drug-sized; the rest has a heavy tail.

| set (raw route) | n | mass p10 / median / p90 | heavy atoms p10 / median / p90 |
|---|---|---|---|
| neither | 18,018 | 260 / 344 / 554 | 18 / 24 / 39 |
| neither, any route | 15,131 | 257 / 341 / 548 | 18 / 24 / 39 |
| in PubChem or COCONUT | 250,625 | 273 / 332 / 415 | 19 / 23 / 29 |
| neither, `enveda-180` | 5,649 | 285 / 332 / 379 | 20 / 24 / 27 |
| neither, other libraries | 12,538 | 248 / 366 / 604 | 17 / 26 / 43 |

- Fold-0 validation, any route: 232 absent (median mass 336, 24 atoms) against 1,776 present (355, 25 atoms;
  median lowest CID 5.3M). Among present labelled structures the lowest CID spans 4.8M (p10) to 166M (p99); many
  are recent depositions.
- Consequence for class 2 against class 3: in our labelled data, database absence is a property of a few
  combinatorial GNPS and `enveda-180` series, not of unusual chemistry. Molecule-level features (novelty against
  training, library, mass) will learn "is this a GNPS analogue series" rather than test-time class 3, unless the
  test's class-3 molecules come from similar series. n = 232 in fold 0, 51 of them novel: enough for a sanity
  check of a class model, not to fit one.

## Pool provenance

The build keeps no source per row, but the row order is deterministic, so provenance rebuilds exactly:
- `pretraining_batches` feeds COCONUT `canonical_smiles` first (index 0-738,792), then **every** line of
  `CID-SMILES.gz` (`pubchem_molecules` 124,859,499 equals the file's line count, so the "sample" keeps all, in
  file order, which is ascending CID).
- `write_from_store` maps each input SMILES to its store row by `hash(0), hash(1)` of the SMILES string;
  `key_leaders` keeps, per metric key, the input with the lowest index; labelled keys are dropped; the rows are
  sorted by `(mass, k1, k2)` of the leader (mass buckets are quantile ranges, so the global order is the same).
- Hence the leader is a COCONUT SMILES whenever COCONUT has the key, otherwise the lowest CID.

Reconstruction (`pool_provenance.py`, 80 s, 28 GB peak RSS with 4 threads): read the store's `normalized_smiles`,
`metric_key`, `mass`, atom and hydrogen counts; join the COCONUT and PubChem inputs on the SMILES hashes;
group by key (lowest index, COCONUT flag, lowest CID, CID count); drop labelled keys; sort.
- 125,598,292 inputs, 102,462,166 accepted, 86,016,337 keys, 253,504 of them labelled.
- 85,762,833 rows, equal to the pool; heavy-atom and hydrogen counts match on every row; 2,000 random rows decoded
  from the graph codes give the same canonical metric key (2,000/2,000).
- Output `outputs/analysis/database-membership/pool_provenance.parquet` (1.3 GB): `structure` (pool row id),
  `in_coconut`, `min_cid` (lowest CID whose SMILES has the row's canonical key; null for the 9,566 COCONUT-only
  rows), `cids` (CIDs sharing the key), `coconut_id` (the COCONUT leader's identifier), `metric_key`.
- The CID is per canonical-tautomer key, so it is the right prior for pool candidates. An int32 CID per row is
  343 MB; a COCONUT bit 11 MB.

## Structures the graph filters drop (2026-11-12)

The structure cache (`describe` in `src/enveda_casmi/data/structures.py`: one fragment, at most 80 heavy atoms,
C/N/O/F/P/S/Cl/Br/I, no isotopes or radicals, no charges except isocyanide) is built for the graph decoder, but the
same cache defines the labelled structures, the pool and the training rows (`fold_rows` joins spectra to it). So a
structure that fails it cannot be retrieved by any list, and its spectra are not trained on and not in the kNN bank:
64,184 training spectra and 5,835 training structures (2.1%).

Run `probe-structure-filters-lost` (`scripts/adhoc/probe_structure_filters.py`, CPU, every 100th PubChem line, all
COCONUT and training structures). Lost means: dropped, inside the test's 157-1,159 Da, and the charge parent
(largest fragment, uncharged) has no key in the pool or the labelled structures. Shares of each set's in-range
structures:

| Set | in range | permanent charge ↓ | other element ↓ | salt, parent missing ↓ | over 80 atoms ↓ | **lost** ↓ |
|---|---|---|---|---|---|---|
| PubChem sample | 1,200,581 | 4.79% | 2.14% | .88% | .14% | **8.05%** |
| COCONUT | 705,607 | 3.14% | .12% | .11% | .24% | **3.72%** |
| training structures | 274,794 | 1.37% | .03% | 0 | .01% | **1.42%** |
| training, `enveda-np-examples` | 246 | 1.63% | 0 | 0 | 0 | **1.63%** |
| training, `gnps` | 44,920 | 3.03% | .10% | 0 | .07% | **3.21%** |

Permanent charges (quaternary ammonium and similar, which the RDKit Uncharger cannot neutralise) dominate. Split by net
charge, most of them are net-neutral molecules written with separated charges (nitro, `[S+][O-]` sulfoxides,
N-oxides, phosphocholine and betaine zwitterions), which ionise as ordinary test adducts: 1.51% of training
structures in range against .21% true ions ([data audit](../review/2026-11-12-data-audit.md#stage-1-data-preparation)). In
COCONUT that is about 26k natural products in range; in PubChem about 9.6M structures. Most salts and neutralisable
charged forms are not lost, because their parent is already a pool row. Retrieval needs only a key, fingerprint,
formula, mass and priors, so only the decoder needs the filter.

## Outputs

- `labelled_membership.parquet`: `structure`, `metric_key`, `in_pubchem`, `in_coconut`, `min_cid` (raw route),
  `in_pubchem_canonical`, `in_coconut_canonical`, `min_cid_canonical`, `coconut_id`, `pubchem_cids`, `fold`,
  `mass`, `heavy_atoms`.
- `pubchem_inchikey_blocks.parquet`: CID and InChIKey first block for all PubChem (124,859,496 rows).
- `pool_provenance.parquet`, `pool_provenance.json` (counts and checks).
- To rerun `pool_provenance.py`, first `zcat CID-SMILES.gz > cid_smiles.tsv` in the folder (8.3 GB, deleted after
  this run).
- `pool_documentation.parquet`, `labelled_documentation.parquet`: `structure`, `substances`, `articles`,
  `substances_lowest_cid`, `articles_lowest_cid` (see [Documentation prior](#documentation-prior)).
- Not run: the competition `inchikey14` route from `data/raw/train.parquet` (reading it was OOM-killed); the older
  `novel_structures.parquet` already covers it.

## Documentation prior

Built 2026-11-11, CPU only. Per structure, the number of distinct PubChem substances (SIDs) and PubMed articles
(PMIDs) linked to any CID of its canonical metric key: the public notebooks' `ln(1+substances) + ln(1+PubMed)`
([public notebooks](../public-notebooks.md)).

**Arrays** (uint32, first written on 2026-11-11 by a tool since replaced by `scripts/tools/build_retrieval.py`, next to
`coconut.npy` and `cids.npy`): `substances.npy` and `articles.npy`, today in the retrieval cache
`data/prepared/retrieval-v1-62af54aa18f0/pool` (pool row order, 85,762,833) and `.../labelled` (labelled structure
order); see the [data registry](../../data/registry.md). The writes are atomic (temporary file, then
rename), so a running job that memory-maps the priors keeps its old copy; `coconut.npy` and `cids.npy` came out
byte-identical.

### Sources and method

- `CID-SID.gz` (server date 2026-11-10, 391,204,446 lines: 334.6M type 1 standardized form, 56.6M type 2 component)
  and `CID-PMID.gz` (server date **2025-08-29**, the newest on the FTP; 51,878,601 lines: 7.0M depositor, 39.8M MeSH,
  16k publisher, 5.1M BioAssay), downloaded 2026-11-11 into `data/external/pubchem/`, md5 verified.
- CID → key: `cid_targets.py` repeats the `pool_provenance.py` join (CID-SMILES of 2026-11-02 → store rows by SMILES
  hash → canonical metric key → pool row or labelled structure). 101,776,718 CIDs map (101,196,824 to the pool,
  579,894 to labelled structures); per-key CID counts and lowest CIDs match `pool_provenance.parquet` and
  `min_cid_canonical` on every key. Labelled structures use the canonical route only, as `cids.npy` does (253,435
  have a CID). Peak RSS 30 GB for 90 s (the polars hash joins), above the 20 GB target; rerun it only on an idle
  machine.
- Counts: `documentation.py` streams both files, keeps lines whose CID maps, and counts **distinct** SIDs or PMIDs
  per key, all link types included, over all CIDs of the key (exact, by partitioned sort; 10 GB peak, 100 s). A
  salt's type-2 component links credit the parent; a PMID linked to several stereoisomers or through several types
  counts once. It also counts the lowest CID alone, for comparison.
- Aggregating over the key's CIDs matters for SIDs, little for PMIDs: the aggregate exceeds the lowest CID's count
  for 10.0% of pool rows (321M against 279M SIDs in total) and 31.2% of labelled structures, but for PMIDs only on
  0.3% and 4.3%.

### Coverage and distributions

Script `documentation_report.py`, output `documentation_report.md`. Fold-0 truths are the 2,008 (structure, library)
pairs of `probe-unified-list-s3-smiles/rows.parquet`; pool sample 1M rows (seed 20261111).

| set | n | ≥1 SID | SID p50 / p90 / p99 | ≥1 PMID | PMID p50 / p90 / p99 | median pop |
|---|---|---|---|---|---|---|
| pool | 85,762,833 | 99.99% | 2 / 7 / 28 | 2.48% | 0 / 0 / 1 | 1.10 |
| labelled | 268,643 | 94.34% | 4 / 40 / 459 | 12.92% | 0 / 2 / 360 | 1.61 |
| labelled in PubChem | 253,435 | 100% | 4 / 45 / 479 | 13.69% | 0 / 2 / 403 | 1.61 |
| fold-0 truths | 2,008 | 88.45% | 47 / 507 / 2,283 | 58.17% | 2 / 640 / 20,966 | 4.88 |
| fold-0 truths in PubChem | 1,776 | 100% | 67 / 551 / 2,802 | 65.77% | 4 / 713 / 22,557 | 5.54 |

- A PubChem CID nearly always has a substance, so "≥1 SID" is PubChem membership; the 11.55% of truths without one
  are the 232 absent from every database. PMIDs are rare in the pool (2.1M rows) and are where the prior separates
  documented compounds.
- Share of rows by count:

| set | count | 0 | 1 | 2-9 | 10-99 | 100-999 | ≥1000 |
|---|---|---|---|---|---|---|---|
| pool | SID | 0.01 | 45.46 | 47.90 | 6.54 | 0.09 | 0.00 |
| pool | PMID | 97.52 | 1.52 | 0.93 | 0.02 | 0.00 | 0.00 |
| labelled | SID | 5.66 | 16.73 | 55.13 | 16.78 | 5.39 | 0.30 |
| labelled | PMID | 87.08 | 2.68 | 5.66 | 2.76 | 1.24 | 0.58 |
| fold-0 truths | SID | 11.55 | 4.88 | 11.21 | 34.96 | 33.62 | 3.78 |
| fold-0 truths | PMID | 41.83 | 5.58 | 19.37 | 13.79 | 11.60 | 7.82 |

### Validation truths against pool rows

AUC of each score, truths against the pool sample's rows with a CID (not mass-matched):

| truths | ln(1+SID)+ln(1+PMID) ↑ | ln(1+SID) ↑ | ln(1+PMID) ↑ | −ln(lowest CID) ↑ |
|---|---|---|---|---|
| all 2,008 (absent scored 0 / lowest) | .819 | .817 | .784 | .732 |
| 1,776 in PubChem | .926 | .924 | .823 | .828 |

- The bias is strong: 67.1% of in-PubChem truths score above the pool's p99 (3.85) and 48.5% above its p99.9
  (5.68); for labelled structures in PubChem the shares are 13.2% and 7.3%. The fold-0 truths are far more
  documented than the labelled set as a whole (median pop 5.54 against 1.61), because the validation libraries
  are reference-standard libraries.
- By library (median SIDs / PMIDs / pop): `enveda-np-examples` 427 / 937 / 12.9, massbank 212 / 29 / 8.8, riken
  86 / 5 / 6.2, mona 78 / 5 / 5.9, gnps 19 / 0 / 3.3 (20% of gnps pairs have no SID).
- Against the lowest CID: among truths in PubChem the documentation prior separates better (.926 against .828);
  the two are moderately correlated in the pool (Spearman −.47 between pop and CID). Whether it adds to the CID prior
  inside the candidate scorer, among mass- and formula-matched candidates, is untested.
- Caveat: the hidden test's database candidates (class 2) may be less documented than these library truths; the
  public notebooks' leaderboard gain says the bias carries over at least in part.
