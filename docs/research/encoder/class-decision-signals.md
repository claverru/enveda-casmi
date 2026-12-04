# Class 2 against class 3: confidence signals (research, 2026-11-11)

Research note for the [retrieval-capacity study](retrieval-capacity.md): which signals tell "the truth
is in the candidate database" (class 2) from "it is not" (class 3), and which no-training probes on saved data would
measure them. No scripts were run. Local numbers come from
[same-molecule and conditions](same-molecule-and-conditions.md) and the `summary.md` of the runs named below.

Tags: **[verified]** source read today; **[local]** repo docs, probe summaries or code; **[inference]** my reading,
not measured; **[memory]** recalled, not re-read.

## Recommendation

1. **Stop looking for more list-level class features; the class AUC is diluted by construction.** Simulated class 3
   is class 2 with one item removed. When the truth is not first (68% of class-2 rows), the top candidate and its
   score are the same in both classes [local, code]. A perfect detector of "fingerprint top-1 is correct" would
   therefore reach a class-2 against class-3 AUC of only about .66 (.322 + .678 × .5) [inference].
2. **Our signals are already near COSMIC's level on the comparable task.** Under that model, a class AUC of .569
   (cosine), .574 (cosine minus de novo) and .598 (the learned candidate scorer) imply a "top hit correct against
   wrong" AUC of about .71, .73 and .80 [inference: A ≈ (AUC − .339) / .322]. COSMIC reaches .82 on CASMI 2016,
   against .40-.55 for raw retrieval scores [verified]. Margin and calibration features will add little.
3. **What remains is one problem, not two.** A class-2 molecule whose truth sits at rank 2-25 has the same list as
   its class-3 twin, except for the truth itself. Only candidate-level truth-likeness can separate them, and that is
   re-ranking. Replace the class classifier and reciprocal-rank fusion (`ordering.json`) with **one per-candidate
   posterior plus a "none of these" option** (probe P2). Its null probability is the class signal; its candidate
   probabilities are the ranking. That fits the replace-over-add preference [inference].
4. **Database priors are the one untested family with large literature effects.** In CASMI 2016, reference counts
   alone gave 143/208 top-1, against 82 for six fragmenters combined [verified]. Our validation truths all have
   public spectra and are therefore famous, so the prior will look better on validation than on the test (P3).
5. **Run P1 first.** It tells how much of the .07-.08 oracle gap a perfect top-hit confidence could take at all.

| Rank | Probe (saved data, CPU, no model) | Decides |
|---|---|---|
| P1 | Decision-value decomposition: oracles that know only "fingerprint top-1 correct", or "truth in top k", against the true-class oracle | whether to build a top-hit confidence (COSMIC route) or to invest in re-ranking |
| P2 | One candidate posterior with a null option over the saved candidate features | whether it replaces the class classifier and fusion in `predict.py` |
| P3 | Database priors: COCONUT membership and lowest PubChem CID for list candidates (reference counts if downloaded) | whether to ship a per-pool prior array in the Kaggle pool dataset |
| P4 | Transfer of the simulation: class signal by the truth's nearest remaining pool neighbour; the 56 real database-absent validation molecules | whether the class prior and weights fitted on simulated class 3 hold for real absences |
| P5 | Tail-normalised margin (E-value-like) from the 26 saved scores and the window size | whether to swap raw margins for calibrated ones in the feature set |
| P6 | Generator agreement: Tanimoto and formula agreement between database top and de novo samples | whether de novo-derived features stay in the ordering |

## 1. Why the lists barely separate class 2 from class 3

**Local evidence.**

| Signal, class 2 against class 3 | AUC ↑ | Source |
|---|---|---|
| best fingerprint cosine | .569 | `probe-class-separability-s3` |
| best fingerprint cosine minus best de novo cosine | .574 | same |
| top fingerprint candidate also generated de novo | .562 | same |
| `on_bit_log_p`, the best value | .573 | `probe-candidate-features-s3` |
| learned candidate scorer, best score / margin | .598 / .562 | same |
| decoder likelihood, best minus best de novo | .541 | `probe-candidate-likelihood-s3` |
| explained intensity of in-silico fragments, best | .518 | `probe-fragment-explanation-s3` |
| formula density, mass error, heavy atoms, on-bits | .500-.502 | `probe-candidate-features-s3` |

**Intuition [inference].**
- Molecule-level features (query quality, novelty against training, kNN prior strength, candidate count) are
  identical for a molecule's two simulated rows, so they score .500 by construction. On the real test they may
  carry signal; the simulation cannot show it (P4).
- When the truth is removed, its PubChem neighbours stay. Validation molecules' nearest pool structure has median
  Tanimoto .844 (novel .812) [local, `pool-coverage`], so class 3's best remaining candidate is usually a close
  analogue that fits the predicted bits almost as well. Real undescribed natural products probably also have close
  COCONUT relatives, so this part of the simulation is likely realistic.
- Only scores that rank the truth well (cosine, Bernoulli, `on_bit_log_p`) carry class signal: it is a by-product
  of re-ranking ability.

## 2. Annotation confidence in the literature

**COSMIC (Hoffmann et al., Nat. Biotechnol. 2022; preprint 2021)** [verified, PMC8926923]:
- The question is whether the top hit of CSI:FingerID in a biomolecule database (391,855 structures) is correct.
  Queries whose truth is absent are kept: 22.7% in cross-validation, 17.3% on independent data. The hit is then
  wrong by definition, so the confidence covers both errors at once.
- **E-value without decoys:** small-molecule decoys are hard to make, so the PubChem candidates of the same formula
  serve as the null. A normal kernel density on log-scores (Silverman bandwidth; log-normal when few samples) gives
  the P value of the hit's score, scaled by the target database size to an E-value ("expected number of random hits
  with this score or higher").
- **Linear SVM with fixed signs:** the features are the score, the E-value, score differences to other candidates
  (hit minus runner-up among them), the number of candidates, the explained peak intensity and the fingerprint
  cardinality. Directions are fixed beforehand, so a higher score can never lower confidence. Single-candidate
  queries get a separate SVM, and Platt scaling maps the output to [0, 1].
- **What carried it:** the score differences and the candidate count had high weights; fingerprint quality and
  fragmentation-tree score were near zero.
- **Results:** CASMI 2016 AUC .82 against .40-.55 for the raw scores of MetFrag, MAGMa+, CFM-ID and CSI:FingerID;
  57 correct hits below 10% FDR out of 123 queries. Classifiers for PubChem-scale search did clearly worse than for
  the biomolecule database, and thresholds did not transfer across datasets (10% FDR at .64 independently, .53 on
  CASMI).
- **Ban risk:** COSMIC ships inside SIRIUS, which the competition bans "including derivatives"
  ([competition](../../metadata/competition.md)). Reimplementing the generic parts (a KDE tail on our own candidate
  scores, a sign-constrained logistic model on our own margins) uses nothing from SIRIUS. Copying its feature table
  verbatim, or using fragmentation trees or CSI fingerprints, would be the risky part. A forum check settles it if
  needed [inference].

**Decoys.** Passatutto decoy spectra (rerooted fragmentation trees, Scheubert et al. 2017, also SIRIUS group) serve
library search [memory]. For structure databases COSMIC's answer is "the larger database is the decoy"; our analogue
is COCONUT plus labelled structures as targets, PubChem-only structures as nulls [inference].

**Neighbourhood consistency (MS2Query, de Jonge et al. 2023)** [verified, search summary]: a random forest on
Spec2Vec, precursor m/z and its difference, and MS2Deepscore and Tanimoto averaged over the 10 structurally closest
library molecules (the most useful feature) decides exact match against analogue. Transferable: in class 3 the
high-scoring cluster has lost its centre, so "is the top candidate the cluster's centroid" is a feature [inference].

**Margins and calibration [inference].** Raw scores are poor confidences in every method COSMIC tested; margins and
candidate counts carry its gain, and calibration is dataset-specific. Ours already include the margin.

## 3. Training-free candidate scores for exact isomers

**Local, re-ranking the database list with the truth present:**

| Score | candidates | hit@1 ↑ | Source |
|---|---|---|---|
| predicted-fingerprint cosine | top 5 | .557 | `probe-candidate-likelihood-s3` |
| decoder likelihood / per pair | top 5 | .412 / .402 | same |
| explained √-intensity, 1-2 bond cuts, ±2 H, 10 ppm | top 5 | .454 | `probe-fragment-explanation-s3` (truth mean .525, others .417) |
| cosine | top 25 | .431 | `probe-candidate-features-s3` |
| linear softmax over 10 features, 5-fold | top 25 | **.531** (MRR in list .661 against .588) | same |

- A combination already re-ranks well (+.10 hit@1 inside the list; the canonical record is
  [candidate re-ranking](candidate-reranking.md)). Fragment explanation separates truth from the others on average
  (.525 against .417) but ranks worse alone: a feature for the combination, not a replacement [local; inference].
- Subformula annotation cannot split same-formula isomers; most top candidates share a formula (formula filter hit@1
  .327 against .315 for the mass window) [local].

**Literature [verified, CASMI 2016 summary, PMC5368104].** Category 2 (in-silico only), 208 challenges, top-1:
CSI:FingerID 70, CSI:IOKR 62, MS-FINDER 46, CFM-ID 39, MetFrag 24, MAGMa+ 24. An equal-weight combination of six
methods: 82. Category 3 (metadata allowed): MS-FINDER with metadata 146 (about 70%); CFM-ID went from 39 to 120 with
metadata; the combination from 82 to 164 with retention time and reference counts. Single metadata types: reference
counts 143, lowest ChemSpider ID 113, spectral library 70, retention time 1. The authors warn these priors fail for
new substances (few references, high IDs).

**What this means here [inference].**
- The CASMI 2016 challenges were reference standards in ChemSpider: the ideal case for a popularity prior. Our class
  2 is "in PubChem or COCONUT without public spectra", which is less famous. The prior should still help against
  random PubChem isomers (vendor and virtual compounds), but much less than ×2.
- On validation the prior will be inflated: every validation truth has public spectra. Read P3 on
  `enveda-np-examples` and natural-product rows, and treat the all-row number as an upper bound.
- COCONUT membership is the cleanest prior for a natural-product test, and its data is on disk. Pool ids are sorted
  by mass after deduplication, so they carry neither source nor CID; both must be rebuilt by key [local, code].

## 4. How CASMI entries combined retrieval and de novo

- **CASMI 2016** supplied candidate lists, so none had to decide whether the truth was absent. Winners combined
  scores and metadata, with no de novo step [verified].
- **CASMI 2022** (500 compounds, raw LC-MS/MS, no candidate lists). The results page could not be fetched today
  (HTTP 530). A search summary of it gives the Dührkop group 26% correct 2D structures (57/222 submitted) [verified,
  search summary only]. No summary paper was found. A third-party comparison reports MS2Mol (de novo, no formula)
  at 9% top-25 on CASMI 2022 [verified, search summary].
- **MSNovelist (Stravs et al., Nat. Methods 2022)** [verified, PMC9262714]: no merged list in benchmarks. On a
  bryophyte dataset, database and de novo candidates were both ranked by the modified Platt score and the top taken.
  In 75% of 224 spectra the de novo structure scored higher than the database one. GNPS top-1: 25% de novo against
  39% for database search. This agrees with our "fingerprint cosine" merge: one score lets generated candidates push
  out correct database ones, so a common score is not a class decision [local, .148 class 3 against .316 class 1].
- **MS2Mol** (Enveda): its confidence scorer's top 10% reach 63% close-match [verified, abstract via search].
  Kaggle participants keep a protected database list above generated candidates (.464 against .456, unverified,
  [backlog](../../backlog/untried-ideas.md#inference-only-tools)).

No CASMI entry published a "do not trust retrieval" rule; COSMIC's FDR cut-off is the nearest thing.

## 5. Learned exact-match scorers

| Method | Gain at exact rank 1 | Score usable as confidence? | Tag |
|---|---|---|---|
| JESTR (joint spectrum-graph embedding, candidate isomers as regulariser) | +5.72% rank@1 from candidate regularisation (arXiv v3; the earlier note's +11.4% is from another version); MassSpecGym formula 11.85 against MIST 9.57 | not reported | verified (search summary) |
| ICEBERG (fragment-graph simulation, spectrum similarity to the query) | top-1 29% against 20% on a natural-product retrieval set | not reported | verified (preprint abstract via search) |
| MIST-CF | ranks formula and adduct, not isomers | formula confidence only | memory |
| FLARE, MVP | 22.66 / 13.96 rank@1 on MassSpecGym formula candidates ([earlier note](same-molecule-retrieval-research.md#what-raised-exact-structure-rank1-in-the-literature)) | not reported | verified there |

[inference] They gain tens of percent relative at rank 1, but none reports calibration or a database-absent test,
so their raw scores should behave like those COSMIC tested (AUC .40-.55). Each needs a trained tower, and ours (E1)
failed ([pool memory retrieval](pool-memory-retrieval.md)); the linear scorer already gives +.10 hit@1 without one.

## 6. Probes on saved data

All CPU and Polars, minutes unless noted; cap to 4 threads at nice 19 while training runs. Inputs:
`outputs/training/probe-unified-list-s3-smiles/rows.parquet` (per molecule × simulated class: keys, scores, de novo
SMILES), `probe-candidate-features-s3/candidates.parquet` (top 25, 10 features), `probe-candidate-likelihood-s3/candidates.parquet`
(top 6 database, top 5 de novo), `probe-fragment-explanation-s3/candidates.parquet` (top 6, explained share),
`probe-database-rank-s3/ranks.parquet` (truth rank, `candidates|mass` window size), `pool-coverage/rows.parquet`
(nearest pool Tanimoto per molecule).

**P1. Decision-value decomposition.** On `rows.parquet`, MRR@25 under both mixes for: the current learned ordering;
the true-class oracle (.393/.408); "fingerprint list first exactly when its top-1 is correct", the learned ordering
otherwise; the same with "truth in the fingerprint top 5" and "top 25"; the per-molecule best list. Also each
existing feature's AUC on the COSMIC task (top-1 correct against wrong, class-2 and class-3 rows pooled), which
checks the .71-.80 estimate.

*Decides:* if the top-1 oracle takes most of the .07-.08, build a top-hit confidence (P3, P5). If most of the gap
needs "truth in top k", only re-ranking (P2) can reach it.

**P2. One candidate posterior with a null option.**
- *Data:* join the 25 database candidates' features (candidate features; explained share and likelihood where
  present, missing-indicators otherwise) with the 11 list features.
- *Model:* a conditional logit over {database candidates, the de novo block (count share, cosine), null}. The null's
  utility is linear in the molecule features plus a free intercept. Class-3 rows teach the null. Fix the feature
  signs as COSMIC does; cross-fit 5-fold by structure.
- *Report:* hit@1 inside the list, AUC of P(null) for class 2 against class 3, and MRR@25 under both mixes for the
  list ordered by posterior (the de novo block placed where its posterior falls), against .324/.328 today.

*Decides:* whether `fit_list_ordering.py` and `ordering.json` switch to this one model. At inference it needs the
candidate features for the top 25, which `predict.py` would have to compute.

**P3. Database priors.**
- *COCONUT:* per list candidate, COCONUT membership from the described store's metric keys of the COCONUT SMILES,
  as `probe_pool_coverage.py` rebuilds them.
- *PubChem CID:* the lowest PubChem CID per connectivity block from `data/external/pubchem/CID-InChI-Key.gz` (one
  streaming scan). Pool candidates need SMILES decoded from the graph codes for the top 26, then RDKit keys. Note
  that the metric key is tautomer-canonical while the InChIKey block is not: report the unmatched share.
- *Optional:* reference counts from PubChem's public CID-PMID and CID-Patent files.
- *Report:* truth against other-candidate rates; the re-ranking hit@1 of cosine plus one cross-fitted prior weight;
  the class AUC of the prior of the top candidate. Split all three by library (`enveda-np-examples`, other
  natural-product libraries, the rest).

*Decides:* whether a COCONUT bit (11 MB) or an int32 CID per pool row (343 MB) goes into the Kaggle pool dataset,
and whether the prior enters P2.

**P4. Does the simulation transfer?**
- (a) Bin molecules by nearest pool Tanimoto (`pool-coverage`) and report the class AUC and P2's P(null) per band.
  The truth's nearest pool neighbour stands in for "nearest remaining candidate".
- (b) Take the 56 validation molecules in `novel_structures.parquet` (absent from PubChem and COCONUT, all GNPS
  analogue series, [novel truth rate](novel-truth-rate.md)), whose class-3 row is a real absence. Compare their
  predicted class-3 probability with simulated class-3 rows. n = 56: a sanity check, not a measurement.

*Decides:* if separability rises steeply as the nearest neighbour falls, the simulation is conservative for
undescribed natural products. If real absences look more class-2-like than simulated ones, the expected class
prior in `ordering.json` should move towards class 3.

**P5. Tail-normalised margin.**
- *Method:* per row, fit an exponential tail to fingerprint scores at ranks 2-26 and compute E = N × survival(s₁),
  with N from `candidates|mass`. Also compute (s₁ − s₂)/(s₂ − s₁₀) and the top score's z-score against ranks 2-26.
- *Report:* AUC on both tasks (P1's and class 2 against 3) against the raw margin and the top score.

*Decides:* a cheap feature swap in the ordering. COSMIC's E-value proper (a null from PubChem-only isomers against a
COCONUT plus labelled target) needs a pool rescan and is a follow-up.

**P6. Generator agreement.**
- *Method:* the maximum Tanimoto between the database top 3 and all de novo samples (`novo_smiles`); whether the
  database top's formula equals the de novo modal formula. RDKit on about 2,000 × 35 SMILES.

*Decides:* whether to keep or drop the de novo features in the ordering. Expected small, given .562 for exact
membership.

**Needs a run, not saved data:** a mass-shifted or PubChem-only null window for a query-specific E-value; the
agreement of per-spectrum top hits across a molecule's 1-16 spectra; decoder likelihood restricted to one formula.

## Uncertainties

- The dilution argument assumes that wrong top hits score alike in class 2 and class 3. P1 measures the COSMIC-task
  AUC directly.
- The `probe-candidate-features-s3` summary gives 1,392 molecules with the truth in the list but 1,496 for the
  learned scorer; one may count molecule × library pairs.
- CASMI 2022 numbers are second-hand; JESTR's gain differs between paper versions.
- Real class-3 molecules may differ at the molecule level (novelty, size); no saved data measures that except P4(b),
  whose 56 molecules are synthetic series, not natural products.

## Sources

- Local: [same-molecule and conditions](same-molecule-and-conditions.md#class-separability),
  [retrieval next steps](retrieval-next-steps.md), [timsTOF eval set](../evaluation/timstof-eval-set/INDEX.md),
  [novel truth rate](novel-truth-rate.md); `outputs/training/{probe-class-separability-s3,probe-candidate-features-s3,probe-candidate-likelihood-s3,probe-fragment-explanation-s3,probe-unified-list-s3-smiles,pool-coverage}/summary.md`;
  `scripts/adhoc/probe_unified_list.py`, `probe_candidate_features.py`, `src/enveda_casmi/data/{sources,structures}.py`.
- Web, read 2026-11-11: [COSMIC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923),
  [CASMI 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104), [MSNovelist](https://pmc.ncbi.nlm.nih.gov/articles/PMC9262714);
  search summaries only: [MS2Query](https://link.springer.com/10.1038/s41467-023-37446-4),
  [JESTR](https://arxiv.org/abs/2411.14464v3), [ICEBERG](https://arxiv.org/html/2304.13136v2),
  [MS2Mol](https://chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc),
  [CASMI 2022 results](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results) (fetch failed, HTTP 530).
