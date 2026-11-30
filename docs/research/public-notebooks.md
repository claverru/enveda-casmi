# Public notebooks and where our pipeline falls short

Read 2026-11-11 from the Kaggle Code tab (CLI `kernels list`, by votes and by score) and 21 pulled notebooks in
`outputs/analysis/public-notebooks/` (git-ignored, source and metadata only, no outputs). Read only; nothing run or
submitted. The forum pages need JavaScript and returned an empty body, so forum facts below are second-hand, quoted
inside notebooks.

## Answer

- **Best public notebook: .487-.488 public MRR@25**; the board's top team is at .540 (CLI leaderboard, 2026-11-11),
  gold was .481 on 2026-10-29. Every notebook above .46 runs one shared retrieval pipeline (the "frozen 0.465"
  pipeline, assembled by Dmitrii Gluzdov from canqiang's E006 and Ahmed Berat Özer's engines) with overlays; none
  uses de novo generation. The top ten teams have no public notebooks.
- **What carries their score** is class 2 ranking, not class 1: library cosine alone (with a COCONUT fallback)
  scored .163; analogue propagation, fragment explanation and a gradient-boosted ranker took it to .266; a
  predicted-fingerprint model to .30-.34; PubChem candidates with a documentation prior, forward models and engine
  fusion to .44-.465; a neural scorer, leader-safe fusion and an external-library overlay to .487.
- **Our pipeline has never been scored on the board** (no submissions; the Kaggle notebook needs a pool dataset that
  does not exist). Our .23-.34 estimates are simulations under assumed class mixes.
- **Our top three gaps:** (1) the fingerprint list is ranked by bare bit cosine, with no learned candidate ranker and
  no documentation prior; (2) class-weighted reciprocal-rank fusion lets other lists displace a confident leader,
  where the public line locks rank 1 and only reorders 2-25; (3) no analogue channel for relatives of library
  molecules. Class 1 lookup, mass windows and electron-mass handling are not the gap.

## Board facts quoted in notebooks

- Public board is about 31% of the test, estimated at 125-130 molecules, so one molecule moved from rank 2 to rank 1
  is worth about .004; the same code varies by about .002 between reruns because time guards skip stages.
- 2026-10-29: 4,295 teams; 231 at exactly .477, 175 at .472 (copies of public notebooks).
- Moving rank 1 with a weaker signal is where scores are lost: neural weight on rank 1 of .50 gave .448 and 1.00 gave
  .359 against .472 with rank 1 locked.
- Retraining the public fingerprint net to 26.5% better offline Tanimoto lost on all seven board swaps; offline
  panels mispredict the board often.
- Runtime: commit runs 21-30 min on a T4 (12 molecules); a full hidden run takes hours (E007 2 h 38 min for 400
  molecules); optional stages stop at 7.5 h. Ours: 101 s on the 3090 for 158 molecules.

## Notebooks

Score is the public LB the notebook states for its own code. All are GPU T4, internet off.

| Notebook | Votes | LB | Approach | Data beyond train |
|---|---|---|---|---|
| heliosli/casmi26-0-488 | 36 | .488 | busyaprime merge below plus private datasets | private (blank dataset slots) |
| alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer (= guhongbin v589) | 215 | .487 | frozen 0.465 pipeline; two neural scorers (z-blend); leader-safe RRF (rank 1 weight .25, ranks 2-25 .75); fragment check; timsTOF mass prior on ranks 2-25 (centre -1.5 ppm, free 3, full 8); external-library rank-1 overlay (cosine ≥ .80, ≥ 4 peaks, 10 ppm + 2 mDa, only if own library match < .9) | MassBank harmonized, Takumu Hata extlib, all v4g assets |
| prvsiyan/analog-propagation-casmi-2026-baseline | 180 | (.487, same code) | copy of the above; earlier versions built the analogue-propagation engine (.476 with own scorers) | as above |
| zz3t3rn41/casmi26-peaks-to-structures-v2 | 121 | .477-.481 | Gold Apex V22 line, LOTUS backfill | + LOTUS candidates |
| bgunshui/casmi26-480-neural-ensemble | 44 | .480 | 0.479 recipe + z-blend of a self-trained spectrum-structure scorer; replacing instead of blending scored .460 | v4g assets |
| busyaprime (text in heliosli/casmi26-0-488) | 92 | .477 | fragment check's leader moves on the .50 order, ranks 2-25 from the .75 order | v4g assets |
| sanpier/pubchem-neural025-lb-0-466 | 81 | .466 | frozen 0.465 + neural scorer on the final 25 by RRF weight .25 | spectrum model v1 |
| dmitriigluzdov/casmi-26-from-spectra-to-structures | 177 | .455 | documents the pipeline (below) with a version ladder | v4g assets, popularity prior, fold-safe FPNet |
| canqiang/casmi26-e006-window-40-ice-fallback-true | 126 | .440 | E006: base of the lineage, engine sources embedded readable | v2 pool, PubChem tier, ICEBERG, GLACIER, COCONUT, ChEBI/LIPID MAPS, DreaMS fill |
| beraterolelk/0-336-sota-enveda-casmi26-analog-ranker | 83 | .336 | analogue propagation + COCONUT + MetFrag-lite + GBDT | prvsiyan datasets |
| haideptry/enveda-casmi-2026-fast-spectral-cosine-baseline | 287 | .163 → .336 | version ladder: library cosine .163; + gating .193; + consensus .205; + analogue propagation, MetFrag-lite, GBDT .266; + neural fingerprint .30-.336 | COCONUT, ChEBI/LIPID MAPS |
| inversion/casmi-denovo-tutorial-notebook | 481 | not shown | organiser tutorial: transformer spectrum encoder, BPE SMILES decoder, 1 epoch on 200k spectra | none |
| dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures, evgendvorkin/enveda-casmi-2026 | 204, 213 | .465, — | EDA and the same pipeline | v4g assets |

### The shared pipeline (frozen 0.465, read from E006 and Gluzdov's notes)

- **Library:** every train.parquet row (2.54M), neutral mass from the row's molecular formula, the query's from
  precursor and adduct (29-adduct table, electron mass included), median over the molecule's spectra; ±10 ppm,
  widened to 30 ppm when empty. Spectral entropy similarity (0.01 Da, entropy weighting), plus the same with each
  reference shifted by the precursor difference, so other adducts of the molecule still match. Test molecules are
  looked up in train.parquet directly; this is their class 1.
- **Candidates:** 710,701 train + COCONUT structures; 105.9M PubChem structures (separate channel, shortlist up to
  5,000 by fingerprint, then 25); ChEBI/LIPID MAPS; PubChemLite; structures generated by editing spectral analogues;
  DreaMS mass-matched structures to fill empty slots.
- **Scores:** FPNet (6,930 bits) fingerprint agreement; analogue propagation (references within ±200 Da that match
  under a mass shift lend their fingerprints, weighted by similarity³); MetFrag-lite (share of intensity explained by
  one- and two-bond fragments, adduct carriers, ±2 H); LightGBM rankers (4 boosters; second engine two rankers ×
  seeds) over 31 features; documentation prior `pop = ln(1+substances) + ln(1+PubMed)`, plus NP-membership and
  spectral-depositor bonuses in the PubChem channel; GLACIER/ICEBERG predicted spectra reorder same-formula groups.
- **Merging:** PubChem proposals enter only when the best library match is < .9, interleaved at fixed slots and
  promoted to rank 1 on a fingerprint margin; main and second engine fused by RRF after metric-key dedup; the second
  engine's leader forced to rank 2; overlays later leave rank 1 alone unless a gated rule fires.
- **Version ladder (Gluzdov, LB):** two rankers + PubChemLite .341; main engine with PubChem search and ICEBERG
  .366; GLACIER .373; deeper PubChem shortlist + documentation prior .386; second-engine fusion .401; fragment
  score .410; E006 metric-key fusion + ICEBERG fallback .440; rank-2 insert .443; promotion threshold .446; deeper
  trees, ChEBI .450-.451; enriched prior + fold-safe FPNet .455.

### Licences

Kaggle notebooks are Apache-2.0 (Gluzdov states it); the readable engine code (`pv.py`, `casmi_engine.py`,
`frag_rescore.py` Apache-2.0) is therefore reusable. Most datasets are CC BY-NC-SA 4.0 (v4g model collection,
prvsiyan's features, FP models, COCONUT candidates) or carry the competition's non-commercial terms (fold-safe FPNet);
PubChemLite fingerprints are CC0, ChEBI/LIPID MAPS CC BY 4.0, LOTUS CC BY 4.0, NPAtlas CC BY-NC. The PubChem
counts behind the documentation prior are public NLM downloads we can rebuild ourselves.

## Our pipeline against theirs

Checked in `scripts/pipeline/predict.py`, `src/enveda_casmi/inference/retrieval.py`,
`src/enveda_casmi/modeling/memory.py`, `src/enveda_casmi/training/lightning.py` (`fold_rows`),
`scripts/pipeline/refresh_memory.py`, `src/enveda_casmi/data/spectra.py`.

| Aspect | Public line | Ours | Gap |
|---|---|---|---|
| Class 1 lookup | all 2.54M rows, entropy + shifted entropy | kNN bank of the fold-0 training set, encoder cosine, same adduct only in practice | small (below) |
| Bank coverage | every row | 1.89M rows (74%); missing 2,048 held-out structures, 5,964 with no test-adduct spectrum, 2,415 whose test-adduct rows fail the 20 ppm or 5-peak filters: about 10.4k of 275.8k structures (3.8%) | small |
| Cross-adduct match | shifted entropy | encoder ≤ 5% across adducts; 95% of `enveda-np-examples` spectra have a same-adduct reference | small |
| Mass window | ±10 ppm, 30 ppm fallback, soft prior | ±10 ppm hard, no fallback | negligible (mass prior on/off: .481 both) |
| Electron mass | in the adduct table | `ADDUCT_SHIFTS` use the proton mass; test is corrected | none |
| Candidate databases | train, COCONUT, PubChem 105.9M, ChEBI, LIPID MAPS, PubChemLite | labelled 268,643 + PubChem/COCONUT 85.8M | small |
| Class-2 ranking | learned rankers over fingerprint, library, analogue and fragment features, plus documentation prior | predicted-bit cosine only; the [re-ranker and priors](encoder/candidate-reranking.md) (hit@1 .431 → .630 offline) are not in `predict.py` | **large** |
| Relatives of library molecules | analogue propagation (±200 Da shifted matches) and analogue edits | none; de novo stands in (.076 on held-out natural products) | medium |
| Same-formula isomers | GLACIER/ICEBERG, MetFrag-lite | none at inference | medium (+.02 on their ladder) |
| Rank 1 policy | locked to the library leader when match ≥ .9; other lists only enter 2-25 or through margin gates | probability-weighted RRF over three lists; own probe: dilutes class 1 .884 → .752 and class 2 .493 → .366 | **large** |
| Filling 25 slots | backfill from overflow and DreaMS mass matches | union of three top-25 lists; "C" if all empty | negligible |

## Gaps ranked, with local checks

1. **Class-2 ranking.** Their ladder gains about .25 from ranking machinery on top of the library lookup; our offline
   re-ranker plus COCONUT/CID priors lifts fingerprint hit@1 from .431 to .630 but never reached the inference.
   *Check:* put the candidate-reranking scorer and the COCONUT and CID priors (and a rebuilt `ln(1+SID) + ln(1+PMID)`
   from PubChem's CID-SID and CID-PMID files) into the fingerprint list, then score the
   [timsTOF set](evaluation/timstof-eval-set/INDEX.md), reading the 59 held-out `enveda-np-examples` molecules (class 2
   for this checkpoint; .327 today) separately.
2. **Rank-1 policy.** *Check (CPU, seconds, saved `probe-unified-list-s3` rows):* replace the fusion by a gate: if the
   best spectral cosine ≥ τ, the spectral leader takes rank 1 and the other lists fill 2-25; otherwise the re-ranked
   fingerprint leader, with de novo interleaved below; report class 1/2/3 and both mixes against .324-.340.
3. **Analogue channel.** *Check:* on fold-0 validation molecules without references, run shifted entropy against
   library rows within ±200 Da and measure how often the top analogues' structures are within Tanimoto .7 of the
   truth; if high, feed analogue fingerprints as a re-ranker feature (the backlog's
   [rule-based analogues](../backlog/untried-ideas.md) scored .451 against .472 as a candidate generator, so try it
   as evidence first).
4. **Same-formula ordering.** *Check:* MetFrag-lite (readable Apache-2.0 `pv.py`) as a re-ranker feature, read on
   same-formula ties of the fingerprint list.
5. **Bank coverage and cross-adduct.** *Check:* refresh the memory on every row (all adducts, no ppm or peak
   filter, held-out fold included) for the deployed bundle, and add a shifted-entropy list where the encoder's best
   cosine is low; score the TIMS-Bench spike-ins. Expected small (about 4% of class 1).
6. **External libraries.** A gated rank-1 overlay from MassBank and other public spectra gave +.003 to +.009 on the
   board; our TIMS-Bench and MassSpecGym sources could serve the same role once checked for overlap with the
   evaluation set.

Before tuning any of these on simulations, one board score of the current bundle would calibrate the .23-.34
estimate against the public .465 base; that needs the pool dataset and is the user's call.

## heliosli .494 ("new public dataset", read 2026-11-16)

Source: `outputs/analysis/public-notebooks-2026-11-16/heliosli_casmi26-0-494-new-public-dataset/` (Kaggle CLI pull).
It is the .489 notebook with its private datasets now public (`heliosli/casmi26-rr-v3`, `-denovo-v3`, `-frigid-e1`,
`-joint-ranker`, `-pxv2-deploy`, `-rt-np`) and one new stage, M5. Licences are not checked; ideas only.

- **M5, rank-1 challenge judge** (cell 27). For each list, in order of a list-confidence gate `p1` (an L2 logistic over
  the list's own views; its lowest 30% of lists have a right rank 1 22% of the time against about 56% for the rest),
  rank 1 is compared with each candidate at ranks 2..K:
  - ICEBERG fullT predicts every candidate at every test spectrum;
  - structure records (MAGMa depth 4 plus 1-2 bond cuts) become evidence units;
  - five M3 fold models give z(c), the preference for c over rank 1.
  - J2 (11-13) replaces z with a multi-evidence utility difference: M3 z, base rank, PubChem popularity and sources,
    NP flags, COCONUT collections, NP-likeness, functional groups × measured adducts.
  - Mode `swap`: the challenger becomes rank 1 and the old rank 1 rank 2 when z exceeds the stratum's tau (3.38 for
    low-confidence and confident lists, 5.0 on natural-product lists).
  - It was validated on drug-like timsTOF lists only, so lists whose rank 1 is in its NP table are gated.
- **Before M5, kept from .489:** the cvjoint rank-1 re-judge (LightGBM over fold-safe FPNet, channel score, an RT
  model and NP membership on all PubChem isomers of the rank-1 formula; margin ≥ 2.66 swaps, ≥ .58 inserts at rank 2;
  in-domain top 1 .461 against .324) and the FRIGID rank-2 insert.
- **Board probing:** a `m5d1` mode writes methane at the rank 1 of the lists the swap would change (or the whole
  submission). The taus carry notes such as "11-10 S1: 0.495", so they were fitted on the public board, and part of
  .489 → .494 may be public-split fit.
- **For us:** the same lever as our class-2 loss (rank 1 against same-formula isomers inside the top 25,
  [class-2 board gap](review/2026-11-16-class2-board-gap.md)), done as a gated pairwise judge with forward-model
  evidence per candidate rather than one listwise logit.

## State on 2026-11-22

From the [public pass of 2026-11-22](review/2026-11-22-public-pass.md); figures are the authors' board reports.
`D/<id>` is the competition forum thread `…/discussion/<id>`.

- **Best public notebook .501** (goodpjw2008, the same code on a second account). The lineage since .494 is
  guhongbin v589 (.487) → taeyangg4 (.495: rebuilt external library, learned fragment re-ranker on ranks 3-25,
  generated-analogue tail, test-set neighbour network λ .35 with train anchors) → goodpjw2008 (.498: adduct-pattern
  prior on ranks 2-25, one structure per test molecule) → omerfarukmerey (.500: fragment re-ranker after the tail)
  → `enveda-180` non-natural-product structures moved last (.501). No step exceeds +.004.
- **External reference spectra are the largest separable piece:** overlay off costs .007 on two bases, and keeping
  only matches at cosine ≥ .95 costs the same. Their library is 198,581 spectra, 194,652 from GNPS
  MULTIPLEX-SYNTHESIS-LIBRARY-ALL.
- **Host rulings:** Multiplex ALL as an inference-time reference library is fine (D/757307, 2026-11-21); a PubChem
  depositor flag that includes the NIST depositor is allowed (D/760328); non-commercial data is prize-eligible
  (D/744470).
- **Board:** 5,801 teams; rank 1 .552, gold line .511, top 5% .500, top 10% .496. The top 60 teams publish no
  notebooks.
