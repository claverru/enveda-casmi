# E180 replay set

A board-like local set next to the [timsTOF set](set-and-results.md).

## E180 replay set

Lever 4, check 2 of the [gap review](../../review/2026-11-15-gap-to-top.md#4-validation-repair): a larger board-like
set with timsTOF queries, truths absent from training and truths sitting in the structure pool as ordinary rows.
Built 2026-11-15 by `scripts/tools/build_e180_replay.py --config configs/baseline.yaml --output
data/prepared/e180-replay` (CPU, 4 processes, about 4 min).

**Source and licence.** Kaggle dataset `aryanawasthiteykik/casmi26-e180-not-in-train` (CC BY 4.0, "as the original
release"; built by its `83_e180_probe_lib.py` from both Zenodo releases of Enveda-180). The two Zenodo records,
[20436851](https://doi.org/10.5281/zenodo.20436851) (v1.0.0, 2026-05-29) and 21346580 (2026-07-13), are CC BY 4.0
on the record; their `enveda-180.jsonl.gz` were downloaded too (md5 match the record and the Kaggle `report.json`),
because the Kaggle file drops collision energies and raw intensities, which every test spectrum has. The set is
built from the Zenodo files; the Kaggle parquet serves as the cross-check. Compounds are Enamine screening
compounds (`enamine_catalog_id`), synthetic and drug-like, not natural products.

**Reconciling 14,471 with the audit's +4,508.** The [data audit](../../review/2026-11-12-data-audit.md#sources-not-downloaded)
compared spectrum counts: the May release has 1,158,293 spectra against 1,153,785 `enveda-180` rows in train. That
is not a count of absent structures. By structure: the May release holds 1,765 spectra of 528 structures outside
train; the July release holds 14,341 of 3,717 such structures (526 shared with May); 14,489 distinct spectra over
3,719 structures once the shared ones are merged. The Kaggle file's 14,471 is the same set after its own ≥ 3 peak
filter and duplicate rule. The July release adds compounds and annotates in-source fragments
(`[M-H2O+H]+` 2,821, `[M-NH3+H]+` 1,115, …), which is why most of the new spectra are not `[M+H]+`.

**Leakage checks** (metric key = `chemistry.metric_key`):

| Check | Result |
|---|---|
| InChIKey first block in `train.parquet` `inchikey14` | 0 of 3,719 |
| metric key in the labelled structures (`structures-v2-8b38dd6ea23b`) or in train `inchikey14` | 0 (23 keys differ from the InChIKey block through the tautomer; none is in train) |
| MassSpecGym 1.5 train / val / test, by metric key of its SMILES and by its InChIKey block | 0 / 0 / 0 |

So no model, bank, scorer or GLACIER and MIST fine-tune has seen these structures' spectra. Their structures are
pool rows, so the decoder pretraining has seen them as structures, as for any hidden-test class-2 truth.

**Build rules** (shared with this page's set): duplicates across releases merged on (InChIKey block, energies, peak
count, retention time), July kept; test adducts only (`[M-H4O2+H]+` read as `[M-2H2O+H]+`, `[M+FA-H]-` as
`[M+CH2O2-H]-`), all within 15 ppm of the SMILES mass (none dropped); at least 5 peaks; at most 16 spectra per
molecule (the largest has 13); m/z and precursor rounded to 4 decimals as train is, positive mode minus the electron
mass; intensities over the base peak, `base_peak_intensity` the raw base peak, `collision_energy_orig` as
published and `collision_energy_ev` the sorted absolute energies, as train converts the same records. 1,765 of the
3,719 structures have no test-adduct spectrum and drop out.

**Classes, the board's way.** Class 1: metric key in the labelled set. Class 2: metric key in the pool, either a
graph row of `pretraining-v1.1-da70167cce11` (`keys.parquet`) or a graphless row of `retrieval-v1-62af54aa18f0/rows`.
Class 3: neither. Nothing is added to the pool: membership is looked up, and the priors (`coconut`, lowest CID,
substances, articles) are read from the truth's own pool row, as inference sees them. `novel` is a nearest labelled
Tanimoto below .7 (4,096-bit Morgan, as validation); `documented` is at least one PubMed article.

| Class | molecules | spectra | COCONUT | documented | novel | novel undocumented | median mass |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 0 | — | — | — | — | — |
| 2 | 1,894 | 6,987 | 0 | 49 | 1,234 | 1,212 | 327 |
| 3 | 60 | 219 | 0 | 0 | 47 | 47 | 331 |

1,892 class-2 truths are graph rows and 2 graphless rows. The COCONUT share is 0: the COCONUT metric cannot be read
here.

| Polarity | adduct | spectra | molecules | class 2 | class 3 |
|---|---|---|---|---|---|
| positive | `[M-H2O+H]+` | 2,813 | 839 | 817 | 22 |
| positive | `[M+H]+` | 1,410 | 417 | 403 | 14 |
| positive | `[M+NH4]+` | 987 | 291 | 284 | 7 |
| positive | `[M-2H2O+H]+` | 921 | 290 | 278 | 12 |
| negative | `[M-H2O-H]-` | 558 | 225 | 216 | 9 |
| negative | `[M-H]-` | 220 | 81 | 80 | 1 |
| positive | `[M+Na]+` | 160 | 49 | 47 | 2 |
| negative | `[M+CH2O2-H]-` | 93 | 38 | 38 | 0 |
| positive | `[M+K]+` | 29 | 11 | 11 | 0 |
| negative | `[M+Cl]-` | 15 | 7 | 7 | 0 |

Molecules by polarity: 1,605 positive only, 89 negative only, 260 both.

**Limits.**
- Mostly a class-2 test (97%) on undocumented synthetic PubChem compounds, with no COCONUT truths; class 3 has 60
  molecules. It checks instrument, pool path and priors on undocumented truths, not natural-product ranking.
- The adduct mix is unlike the visible test's (79% `[M+H]+`, 16% `[M-H]-`): 839 molecules carry `[M-H2O+H]+`.
- The GLACIER rerank only touches molecules with a `[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-` or `[M+Cl]-` spectrum (473:
  459 class 2, 14 class 3); versions 3 and 5 are identical elsewhere. Read rerank versions on that subgroup.

### Running the versions

`outputs/experiments/e180-replay/run.sh <versions>` runs each listed version on the GPU (it refuses to start while
another process holds it), each under `guard.sh` with only its 6 GB available-memory floor, logs to
`<version>/predict.log` and the times to `timing.log`, then scores every finished submission. Versions, as
submitted on Kaggle (bundle `gate-512-b3-gated-full`, pool `pretraining-v1.1-da70167cce11`, retrieval
`retrieval-v1-62af54aa18f0`; code = bundle code with the GLACIER overlay copied over it, as the notebook does):

| Version | GLACIER folder | extra | estimate, RTX 3090 [est.] |
|---|---|---|---|
| `v3` | `outputs/kaggle/glacier-rerank-v3/dataset` | — | 30-35 min |
| `v5` | `outputs/kaggle/glacier-rerank-v5/dataset` | same-formula union up to 2,000 on the 473 GLACIER-adduct molecules | 45-60 min |
| `v4-joint` | `outputs/kaggle/glacier-rerank-v6/dataset`, `--scorer` its `scorer.json` | `scripts.pipeline.joint_novo` from `outputs/kaggle/joint-novo-v1/dataset` (64 samples) first | 1.3-1.7 h |

All three: `nohup bash outputs/experiments/e180-replay/run.sh v3 v5 v4-joint > outputs/experiments/e180-replay/run.log
2>&1 &`, about 2.7-3.5 h. Basis of the estimates: the gated bundle ran the 400 visible molecules (1,213 spectra) in
4.7 min locally (`eval-gate-512-b3-gated`), scaled by 4.9× molecules and 5.9× spectra; GLACIER at 566
structure-condition pairs a second ([cap 2,000 run](../../encoder/forward-models/glacier-rerank.md#full-run)), about 1,000-2,000 pairs
per union molecule; joint sampling at about 1 s a molecule for 64 samples (`modular-pipeline/joint-novo/sample.log`).
`v3` first calibrates the rest.

Scoring alone (CPU, 4 processes, about 1 min):
`python -m scripts.tools.score_e180_replay --replay data/prepared/e180-replay --submissions <csv>,<csv>,…
--output outputs/experiments/e180-replay/scores`: MRR@25 by class and subgroup (novel, documented, GLACIER
adducts, polarity, adduct), the board-like metric under .22/.325/.455 and .17/.45/.38 (novel rows, class 2
undocumented; weights renormalised over classes 2 and 3, since class 1 is empty), the COCONUT metric (n/a here) and
the paired bootstrap sd of each version's gap to the first. Results: pending.
