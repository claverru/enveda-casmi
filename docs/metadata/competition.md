# Competition facts

Read from the competition pages and the metric notebook through the Kaggle API on
2026-11-01; the [competition page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
stays the authority. Re-read it when the rules, data or metric could have changed.

## Timeline and limits

- Started 2026-09-14. Entry and team merger deadline 2026-12-07; final submissions
  2026-12-14. Deadlines are 23:59 UTC.
- Five submissions a day; two final submissions selected. Teams of up to five.
- Prizes total $50,000 (first $16,000). Winners license their solution as MIT and deliver
  training code, inference code and an environment description.

## Code and data rules

- Submissions are notebooks: internet disabled, at most 9 hours on CPU or GPU, writing
  `submission.csv`.
- Freely and publicly available external data and pre-trained models are allowed.
- Open-source code must carry an OSI-approved licence that does not limit commercial use.
- Competition data is CC BY-NC 4.0, for non-commercial use, and must not be redistributed
  to non-participants.
- Sharing code privately outside a team is forbidden; public sharing goes through the
  competition's Kaggle forums or notebooks.

## Task and test set

For each molecule, submit up to 25 candidate structures as SMILES, best first. Predictions
are per molecule, so a molecule's spectra are aggregated into one list.

The hidden test set has about 1,500 spectra of about 400 molecules, 1 to 16 spectra per
molecule (median 3), all on a Bruker timsTOF, with monoisotopic masses from 157 to 1,159 Da
(median 348). The molecules resemble natural products from plants, mammals or microbes.

The visible `test.parquet` is drawn from the training data and is replaced at the re-run,
so it only checks the schema and the run. It has 1,213 spectra of 400 molecules.

| Class | Definition | Reachable by |
|---|---|---|
| 1 | Public reference spectra exist | Spectral similarity |
| 2 | No public spectra, but in PubChem or COCONUT | Database retrieval |
| 3 | Not in PubChem or COCONUT | De novo prediction |

The class distribution and each molecule's class stay hidden. Test spectra had minimal
cleaning: inconsistent precursor masses dropped, base peak below 1,000 raw counts dropped,
peaks above precursor + 2 Da removed.

Test adducts: `[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`,
`[M-H]-`, `[M-H2O-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`. Training has 121 distinct adducts.

## Files and columns

| File | Size | Rows |
|---|---|---|
| `train.parquet` | 3.0 GB | 2,539,608 spectra, 275,810 InChIKey14, 277,566 SMILES |
| `test.parquet` | 4.8 MB | 1,213 spectra |
| `sample_submission.csv` | 44 kB | 400 molecules |

Shared columns: `spectrum_id` and `molecule_id` (test only), `ms2_mzs`,
`ms2_normalized_intensities` (base peak 1.0), `base_peak_intensity`, `adduct`,
`ionization_mode`, `instrument_type`, `precursor_mz`, `collision_energy_ev` (a list; several
values mean merged acquisitions), `collision_energy_orig`, `collision_energy_orig_units`.

Train-only columns: `normalized_smiles` (the label), `inchikey`, `inchikey14`,
`molecular_formula`, `ingest_lib`, `adduct_orig`, `precursor_error_ppm`, `num_peaks`.
`instrument_type` is free text in train, and `base_peak_intensity` is null for libraries
that shipped normalised intensities. Use `collision_energy_ev`, the column aligned with test.

## Source libraries

| `ingest_lib` | Spectra | Structures | Notes |
|---|---|---|---|
| `enveda-180` | 1,153,785 | 182,941 | Same timsTOF as test; synthetic drug-like chemistry |
| `pluskal_ms2` | 527,581 | 46,821 | MSnLib, Orbitrap, one protocol |
| `riken` | 347,171 | 15,892 | Plant specialised metabolites |
| `gnps` | 220,849 | 45,750 | Natural products, heterogeneous |
| `massbank` | 101,727 | 9,180 | Curated, many instruments |
| `mona` | 92,416 | 11,681 | Community hosted |
| `spectraverse` | 50,933 | 9,631 | Harmonised aggregation |
| `msdial` | 40,765 | 9,127 | Distributed with MS-DIAL |
| `drug_plus` | 2,545 | 2,539 | Drugs, no collision energy |
| `enveda-np-examples` | 1,151 | 250 | Closest to test: same instruments and pipeline |
| `masaryk` | 652 | 416 | Chemical standards |

## Metric

MRR@25: the mean over molecules of 1 / position of the first correct guess, 0 when none is.

A guess is correct when its key equals the answer's. The
[metric notebook](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) computes the
key by parsing the SMILES, removing stereochemistry, running RDKit's `TautomerEnumerator`
canonicalization, and taking the first 14 characters of the InChIKey. RDKit is pinned at
2026.03.3 because the tautomer output changes between releases.

The train `inchikey14` column is not this key: tautomers can share a metric key and differ
in `inchikey14`, so the repository computes its own in
[`chemistry.py`](../../src/enveda_casmi/chemistry.py). It reproduces the notebook's worked
examples, including the stereo-constrained enone case.

## Submission format

```
molecule_id,smiles
m_0014ef,CC1=CC(=O)C=CC1=O;OC(=O)c1ccccc1O;CN1C=NC2=C1C(=O)N(C)C(=O)N2C
```

Every `molecule_id` appears exactly once. A submission is rejected for missing columns, an
empty file, nulls, a repeated `molecule_id`, a molecule with no guesses or more than 25.

## Hidden test set

Gathered 2026-11-02 from competition pages and forum threads, with organiser statements checked by a
research agent; forum coverage was partial.

- The visible `test.parquet` is not the hidden set or a sample of it. Its 400 molecules are training
  examples from `enveda-180` synthetic chemistry, replaced at re-run, so do not tune to its statistics.
- Hidden: about 400 molecules, 1,500 spectra by the data page or 2,500 by a press statement, timsTOF
  only, ten adducts, neutral mass 157-1,159, median 348, 1-16 spectra per molecule, median 3.
- Molecules come from Enveda's unpublished isolation and profiling platforms, and many are undescribed.
- Public and private splits are about 31% and 69%, with all classes in both. Class shares are withheld.
  Community estimates are 16/45/39 and 28/20/52, both low confidence.
- A positive-mode electron-mass correction was applied to hidden data: subtract 0.000548 Da from
  `enveda-180` positive-mode m/z to match. `mass_corrections` applies this, and extends it by inference to
  `enveda-np-examples` and to public negative-mode fragments.
- `enveda-np-examples` is closest by origin, but it has 1,184 rows, not 1,151, and all 250 structures also
  appear in other libraries, so `val/mrr25_np` leans toward Class 1.

## Organiser rulings on external resources

Read from forum threads on 2026-11-02; check the thread before relying on one. Non-commercial open data is
allowed, but NIST and SIRIUS/CSI:FingerID are not, including derivatives. Weights must have original
training code and permitted data, or a submission can be removed. Allowed examples: official FRIGID
checkpoints, DiffMS, DualLGD, MIST MIT checkpoints, DreaMS, PubChem-pretrained graph models, PubChem
counts, Zenodo Enveda-180, and newer public libraries. `train.parquet` counts as open source. Unsupervised
processing across test spectra is allowed. A failed assert can silently score an earlier `submission.csv`,
so never hard-code the molecule count.
