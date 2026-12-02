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

## Ranker training data (2026-12-02)

Read-only inspection of downloaded public notebooks (in the scratchpad `public-nb` mirror) and the training scripts,
configs and manifests shipped in their upstream Kaggle datasets. Nothing was executed and no code or weights were copied.
Tags: **[read]** directly in code, configs, manifests or dataset cards; **[inferred]** where the trainer script is
unpublished and behaviour is deduced from shipped inference/helper code.

Across the public leaderboard up to .517 (`alexchilton` .514, `goodpjw2008` .513, `ishankarnick` .512,
`josepedrosolano` v66ag .517), every candidate ranker falls into two distinct regimes: **small, simulated,
NP-skewed multi-channel GBDTs** (hundreds to a few thousand molecules) and **full-corpus, molecule-balanced neural
scorers** (~255k–274k molecules, pure class 2, small hard-negative lists).

| Ranker family (used in) | Training rows / molecules / lists | Exclusion / leakage control | Regimes simulated | Negatives per query | Filtering | Labels & objective |
|---|---|---|---|---|---|---|
| **Engine 2a: `prvsiyan`** (`rank_train.npz`; E006 → .517) | `train.parquet` only: **819** mols (250 `enveda-np-examples` + 569 held-out NP-like), **1,638** lists, **142,762** rows **[read]** | C1: drop query `ingest_lib`; C2: drop `inchikey14`; FPNet held out `VAL` by InChIKey-14; pool provenance cols excluded **[read]** | C1 (`M=0`), C2 (`M=1`); no C3 **[read]** | Full `±10 ppm` train ∪ COCONUT pool (~87/list) **[read]** | NP-only (`NP_LIBS` ∩ COCONUT, no `enveda-180`); `≥3` peaks, `\|ppm\|≤20`; A prefers timsTOF (`≤8` spec), B `≤5` spec of 1 lib **[read]** | Binary `Y∈{0,1}`; pointwise `HistGradientBoostingClassifier` (`W1∈{.30,.60}`×4 seeds); `lambdarank` / `rank:ndcg` in variants **[read]** |
| **Engine 2b: `megayak`** (`sim_rank_rows_*.npz`; E006 → .517) | `train.parquet` only: **2,250** mols across 7 libs (no `enveda-180`), **4,500** lists, **399,790** rows **[read]** | C1: drop query lib; C2: drop true structure; E006 uses `nofp` (no FP features) to avoid FPNet leak; `fppair` retrains FPNet holding out all 3,150 sim structures **[read]** | C1 (`S=0`), C2 (`S=1`); no C3 **[read]** | Full `±10 ppm` train ∪ COCONUT pool (~89/list) **[read]** | 7 NP/ref libs (250–400 mols each, no `enveda-180`) **[read]**; same `pv.py` cleaning **[inferred]** | Binary `Y∈{0,1}`; pointwise `HistGradientBoostingClassifier` (`W_A∈{.35,.55}`×2 seeds); `lambdarank` in `guhongbin`/`zhangyiji` **[read]** |
| **Engine 1: `ahmedberatozer`** (`ranker_v4b.pkl`; v4g → .517) | `train.parquet` only; exact counts unpublished (`simulate_v1ctx.py` not shipped) **[read]**; drawn from 5 held-out folds **[inferred]** | Upstream FPNet holds out 5 structure folds `('np','nplib','syn','plusk','twin')`; `Engine.run` masks `exclude`/`exclude_sid`/`exclude_lib`; `ctxlib.py` bans pool provenance & row-order ties; `cv_report` groups by `sid` **[read]** | C1, C2, and **C3** (`drop_pid≥0`, `generate=True`, ≤150 analog derivatives) **[read]** | Full `±10 ppm` (fallback `30 ppm`) 710,701-struct pool + generated derivatives **[read]** | All 2.54M rows cleaned (`≤prec+2 Da`, 0.1% floor, top 512 peaks), `≤16` query spectra **[read]** | Binary `label_gain=[0,1]`; LightGBM **`lambdarank`** (trunc 30, 4 seeds, 500 rounds, 160 features) **[read]** |
| **Neural scorers: `sanpier` / `bgunshui` / `popwenman` / `ishankarnick`** (.466 → .517) | All `train.parquet` (0 external): **2,430,327** spectra, **273,833** mols; 96 mols/step × 1 random spec/mol (`500` steps/ep) **[read]** | Random 10% holdout by canonical InChIKey-14 for early stop; train-only neg pools & `pos_weight`; shipped `final_model.pt` refits on **100%** of 273,833 mols; no library features **[read]** | Pure **C2** (truth always present; no library lookup or C3) **[read]** | **95** in-batch + **16** hard negs from pool **128** (**48** from **512** in `bgunshui` v8), train-only: same-formula first, then closest mass **[read]** | All libs (incl. `enveda-180`), all instruments/adducts/CEs; drops `<3` peaks (99k) & exact post-prep dups (10k) **[read]** | InfoNCE listwise softmax (`τ=0.1`) + `0.5×` weighted BCE on 2,048-bit Morgan FP **[read]** |
| **FR 3–25: `taeyangg4` FRNet** (`casmi26-fr3to25-clean`; .495 → .517) | All `train.parquet` (0 external): **254,971** train + **10,812** val queries = **265,783** mols (1 query/mol, `4.48M` train rows) **[read]** | 4% holdout by hash of metric InChIKey-14 (`val_masked_leak=0`); no library features **[read]** | Pure **C2** isomer/near-mass discrimination (inference ranks 3–25 only) **[read]** | Up to **20** negs (min 2): ≤8 Tanimoto-hard same-formula + ≤8 random same-formula + ≤4 `±0.02 Da` diff-formula from train ∪ public NP/metabolite DBs **[read]** | **11 usable adducts** only; pos/neg mode; `k∈1..8` spectra from 1 random lib matching test count dist; `≥3` merged fragment peaks (`<prec−0.5 Da`) **[read]** | Binary `label∈{0,1}`; listwise softmax cross-entropy (`model.listwise_loss`), 12 ep (`best_ep=9`) **[read]** |
| **`heliosli` `rr-v3` & `cvjoint`** (`public-inference-pipeline-v4-final`) | `rr-v3`: `train.parquet` + optional synthetic ICEBERG queries on COCONUT-only truths **[read]**; `cvjoint` counts unpublished **[read]** | `rr-v3`: `decoy_pop="spectra"` option avoids has-spectra prior; `cvjoint`: trained on structures unseen by both RT and fold-safe FPNet model 0 **[read]** | `rr-v3`: pure C2; `cvjoint`: C2/C3 rank-1 challenger (skipped if `lib_max≥0.9`) **[read]** | `rr-v3`: **10** Tanimoto-hard + **5** random in `±10/50 ppm` pool; `cvjoint`: all same-formula PubChem + NP-table isomers **[read]** | `rr-v3`: **test adducts only** (drops ~13% dimers/multimers) **[read]** | `cvjoint`: LightGBM **`lambdarank`** (19 features, demo weights public); `rr-v3` trainer unpublished **[read]** |
| **From-scratch CPU: `muhakabartay`** (.289 LB) | `train.parquet` `enveda-np-examples`: **500** queries (250 C1 + 250 C2) across 5 folds **[read]** | 5-fold hash on metric InChIKey-14 (`folds.py`); OOF FP models; C1 hides query lib, C2 (`disjoint`) hides whole fold **[read]** | C1 + C2; no C3 **[read]** | Up to **200** merged candidates (`±7 ppm` train/COCONUT/PubChemLite) **[read]** | `TEST_ADDUCTS` (10), `base_peak≥1000`, `\|ppm\|≤MAX_ABS_PPM` **[read]** | Binary label; LightGBM **`lambdarank`** (`metric='map'`, 4 seeds, 300 rounds) **[read]** |

### Per-notebook evidence

- **Engine 2 — `prvsiyan` and `megayak` (`canqiang/casmi26-e006-window-40-ice-fallback-true` cell 11, `dmitriigluzdov/casmi-26-from-spectra-to-structures` cell 99, `haideptry/enveda-casmi-2026-fast-spectral-cosine-baseline` cell 8, `beraterolelk/0-336-sota-enveda-casmi26-analog-ranker` cell 22, `haideptry/casmi26-v17-artifact-builder` cell 2, `megayak/casmi26-two-rankers-one-engine` cells 0/7/9, `megayak/casmi26-one-engine-nine-scores` cells 7/9):**
  - **[read]** In `prvsiyan/casmi26-generation-code` (`build_dataset.py`, `eval_c2.py`, `val_hard.py`, `gen_feats.py`, `gen_feats_hard.py`, `make_ranker3.py`, `rankfeat.py`), `prvsiyan/casmi26-ranker-features/rank_train.npz` combines Dataset A (250 `enveda-np-examples`, timsTOF preferred, ≤8 spectra) and Dataset B (569 of 600 sampled from 2,500 held-out COCONUT ∩ `NP_LIBS` structures, ≤5 spectra from one `ingest_lib`, explicitly excluding `enveda-180` and `pluskal_ms2`). Both `c1` and `c2` feature sets are stacked under group id `G` with mode flag `M∈{0,1}`, giving 1,638 lists and 142,762 rows across 31 features (`rankfeat.py` omits `src` and `np_likeness` because every class-2 truth is a training-library structure).
  - **[read]** In `casmi_engine.py:fit_pv_rankers` and `fit_rankers` (embedded in E006 cell 11 and Gluzdov cell 99), the shipped frozen 0.465 Engine 2 fits 8 pointwise `HistGradientBoostingClassifier` models (`W1=(0.30,0.60)` × 4 seeds) on `rank_train.npz` and 4 models (`W_A=(0.35,0.55)` × 2 seeds) on `megayak/casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz` (2,250 molecules from `enveda-np-examples` 250, `gnps` 400, `riken` 300, `mona` 300, `msdial` 300, `massbank` 300, `pluskal_ms2` 400; 399,790 rows × 51 features without FPNet because prvsiyan's public FPNet had seen the six non-panel libraries, scoring .76–.82 vs .49 on held-out `enveda-np-examples`), then rank-blends them 0.88 / 0.12.
  - **[read]** Downstream ranker-objective and data variants on the same files: `qiaoxinang/casmi-2026-analog-ranker` cell 22 fits `XGBRanker(objective='rank:ndcg')` on `G` without splitting `M` (819 groups, 2 positives/group); `guhongbin/casmi26-v491-v15-lambdarank` cell 12 and `zhangyiji/casmi26-lambdarank-ranker-1792548009` cell 12 (`_lgb_lambdarank`, `fit_pv_rankers`, `fit_rankers`) split `G*2+M` and train unweighted LightGBM `lambdarank`; `zhangyiji/casmi26-weighted-lambdarank-1792567024` cell 12 adds per-row `M`/`S` class-prior weights; `guhongbin/casmi26-v489-v21-honestrows` cell 12 (`eng_runner.py`) replaces `nofp` with `megayak`'s leak-free `sim_rank_rows_fppair.npz` (FPNets retrained holding out all 3,150 simulation structures) and concatenates `fppair` + `rank_train.npz` (542,552 rows) for `pv`.
- **Engine 1 — `ahmedberatozer` (`ahmedberatozer/casmi26-v2-baseline` cell 2, `v3-inference` cell 3, `v4g-inference` cell 3; `ahmedberatozer/casmi26-v4b-models` `MANIFEST.json`, `code/casmi/ranker.py`, `engine.py`, `traindata.py`, `build.py`, `code/fe_v4/v1engine.py`, `ctxlib.py`):**
  - **[read]** `ranker_v4b.pkl` is a 4-booster `RankerBag` (LightGBM `lambdarank`, `label_gain=[0,1]`, `lambdarank_truncation_level=30`, 63 leaves, `min_data_in_leaf=40`, `lr=0.03`, 500 rounds, 160 features = 94 base `engine.py:FEATURES` + 66 `fe_v4` features). `traindata.py:Data.__init__` defines five structure holdout folds `('np','nplib','syn','plusk','twin')`; `engine.py:Engine.run` supports masking library/structure (`exclude`, `exclude_lib`, `exclude_sid`) and dropping the true structure from the pool (`drop_pid>=0`) while generating ≤150 analog derivatives for class-3 simulation; `ctxlib.py` enforces order-invariant tie-averaged ranks (`_avg_rank`) and bans pool provenance (`src`/`train_sid`/`pid`-range); `ranker.py:cv_report` runs 5-fold structure-grouped CV by `sid` reporting MRR per `(regime, fold)`.
  - **[inferred]** Because the simulation driver (`simulate_v1ctx.py`, named in `v1engine.py`) is not published, the exact molecule count, fold mixture and regime weights `w` passed to `RankerBag.fit` are unknown; from `traindata.py`, `engine.py` and the 160 features (including `is_gen`, `lib_*`, `derivation__*`), `ranker_v4b.pkl` was fitted on multi-regime (C1/C2/C3) simulated queries drawn from those held-out folds where FPNet A/B/D were out-of-fold.
- **Neural spectrum–structure scorers (`sanpier/pubchem-neural025-lb-0-466`, `bgunshui/casmi26-480-neural-ensemble` cell 12, `popwenman/casmi26-scorer-train-v80.py`, `alexchilton/casmi26-scorer-train-v80.py`, `ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence` cell 52, `goodpjw2008/enveda-casmi-parent-spectra-ice-gl-lb-0-513` cells 16/54, `alexchilton/casmi26-0-514-what-moved-the-board-78-arms` cells 12/29; assets `sanpier/casmi-spectrum-model-v1`, `bgunshui/casmi26-scorer-v2-model` / `v5` / `v8`, `ishankarnick/casmi-scorer-x1full`, `prvsiyan/casmi26-self-trained-scorer-seeds`):**
  - **[read]** `bgunshui/casmi26-scorer-train-public` was removed from Kaggle (`popwenman/casmi26-scorer-train-v80.py` line 2; `prvsiyan` seeds `README.md` line 71); `popwenman` and `alexchilton` `casmi26-scorer-train-v80.py` are byte-identical reproductions wrapping `sanpier/casmi-spectrum-model-v1`'s `prepare.py` and `train.py` with `epochs` raised 16 → 80 and a `normalized_smiles` alias. `prepare.py:prepare` reads all 2,539,608 `train.parquet` rows (`external_paths=[]`), accepting 2,430,327 spectra / 273,833 stereo-stripped tautomer-canonical InChIKey-14 molecules after dropping `<3` peaks (99,039) and post-preprocessing exact duplicates (10,242). `train.py:train_stage` samples 96 distinct molecules/step × 1 random spectrum each (`500` steps/ep; `400` in `bgunshui` v8), pairs each with 95 in-batch positives + `hard_negatives` (16 from `negative_pool=128`; 48 from 512 in `bgunshui` v8) drawn strictly from train molecules (same-formula isomers first, then nearest neutral mass, duplicates masked to `−∞`), and optimizes `InfoNCE (τ=0.1) + 0.5 × weighted BCE` on 2,048-bit Morgan fingerprints. After 10%-holdout epoch selection, `final_model.pt` refits on all 273,833 molecules (`sanpier` v1: 16 ep; `bgunshui` v2: 52 ep; `prvsiyan` seeds: 57/62 ep; `bgunshui` v5: 187 ep, width 320; `bgunshui` v8: 120 ep, width 384; `ishankarnick` x1full: 210 ep direct full refit).
  - **[read]** Sibling neural scorers: `dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures` cell 67 (`casmi26-spec2mol-r`) follows the same Saner recipe on `train.parquet` (trainer unpublished); `prvsiyan/casmi26-cr1-contrastive-weights/README.md` trains a dual-encoder on 91,313 tautomer-canonical `train.parquet` identities excluding Saner's validation split and the 250 NP panel.
- **FR 3–25 learned fragment re-ranker (`taeyangg4/casmi26-lb-0-495-network-fr-p5-tail` cell 35, `goodpjw2008` .513 cell 32, `ishankarnick` .512 cell 30, `alexchilton` .514 cell 23; `taeyangg4/casmi26-fr3to25-clean`: `fr_train_clean_v1.py`, `model.py`, `fragfeat.py`, `SOURCE.md`, `train_provenance.json`):**
  - **[read]** `cmd_queries` filters `train.parquet` to 11 `USABLE_ADDUCTS` (`fragfeat.py:CARRIERS`), pos/neg mode, `num_peaks≥1`, and creates 1 query per unique metric InChIKey-14 (254,971 train + 10,812 val = 265,783 molecules; 4% hashed holdout, `val_masked_leak=0`). Each query picks one `ingest_lib` uniformly at random, draws `k∈{1..8}` spectra matching the visible test's spectrum-count distribution (`K_P`), merges peaks (`≥3` fragment peaks `<prec−0.5 Da`), and constructs up to 20 negatives (`_payloads`, `_work`: ≤8 highest Morgan-Tanimoto same-formula + ≤8 random same-formula + ≤4 `±0.02 Da` different-formula) from train ∪ COCONUT/LOTUS/PubChemLite/ChEBI/LIPID MAPS/NPAtlas/etc. ∪ Engine-1 pool chemistry (`cmd_pool`). Trained with listwise softmax cross-entropy (`model.py:listwise_loss`, 12 epochs, best epoch 9).
- **Heliosli rankers (`heliosli/public-inference-pipeline-v4-final` cells 24–27; `heliosli/casmi26-rr-v3/rr_data.py`, `rr_v3.py`; `heliosli/casmi26-joint-ranker/README.md`, `joint_scn.json`; `heliosli/casmi26-j2-judge/judge_params.json`):**
  - **[read]** Public artifacts replace private weights with demo/synthetic weights, but `rr_data.py:RRData` exposes `rr-v3`'s exact data pipeline: `train.parquet` filtered to `TEST_ADDUCTS` only (dropping ~13% dimers/multimers), optional synthetic ICEBERG queries on COCONUT-only truths (`synth_q`), `10` Tanimoto-hard + `5` random negatives from `±10/50 ppm` pool, and `decoy_pop="spectra"` to prevent learning a has-spectra prior. `rr_v3.py` explicitly notes a −0.34 SD bias against training-set structures that hurt class 1 unless training slots were frozen. `cvjoint` (`joint-ranker/README.md`, cell 26) is a 19-feature LightGBM `lambdarank` over same-formula PubChem + NP-table isomers trained on structures unseen by both RT and fold-safe FPNet model 0 (counts and trainer unpublished); `M3`/`M5`/`J2` (cell 27, `judge_params.json`) training data are unpublished.
- **Other standalone rankers and structure-only priors:**
  - **[read]** `muhakabartay/casmi26-why-your-cv-lies-cpu-only-pipeline` (cells 1–5; `casmi-public-code`: `learned_ranker.py`, `folds.py`, `evaluate.py`, `cli.py:cmd_evaluate`, `cmd_train_ranker`): 500 `enveda-np-examples` queries (250 C1 + 250 C2 disjoint across 5 InChIKey-14 folds, 10 `TEST_ADDUCTS`, `base_peak≥1000`, OOF FP models, ≤200 candidates in `±7 ppm`), LightGBM `lambdarank` (`metric='map'`, 4 seeds). Documents that catalog priors raised CV `.806→.904` while losing LB `.289→.219` (99.6% of train truths in COCONUT vs 55.5% of decoys), ordinal `_rank` ties leaked `+.15` offline, and adding 100 unranked PubChem candidates at inference lost `−.060` LB.
  - **[read]** `borrun/casmi26-pubchem-context-ranker-lb-0-466` (cell 0, LB .466): 73-feature shallow LightGBM `lambdarank` residual (`num_leaves=7`, `max_depth=3`, `min_data_in_leaf=100`, `lambda_l2=10`, 120 rounds) on the PubChem channel; trainer/counts unpublished.
  - **[read]** `josepedrosolano/casmi26-v66ag` cell 30 (reproduced in `dennis6886/casmi26-parent-spectrum-reranking`, LB .517): LightGBM `analog_ranker3.txt` ("trained on held-out library molecules") ranking biotransformation derivatives of spectral neighbors (class-3 channel); trainer/counts private.
  - **[read]** Structure-only priors (not spectrum–candidate rankers, used on ranks 2–25 or VT in .500–.517 notebooks): `ishankarnick/casmi26-vt-training-code` (`README.md`, `lprior.py`) fits LightGBM + 3-seed MLP `vt_lp_e1` on 237,320 pool derivatives vs 4M random non-pool derivatives with no spectra; `goodpjw2008` .513 / `ishankarnick` .512 / `alexchilton` .514 fit inline LightGBM classifiers `ap_train` (cell 34, adduct occurrence on `enveda-180`), `npx_train` (cell 38, NP table vs `enveda-180` non-NP), and `npf_train` (cell 40, NP pathway on NP table, holding out `enveda-np-examples`).

### What this implies for our ranker's training rows

Our ~210k-molecule out-of-fold packs across all three classes already avoid the two failure modes of public GBDT rankers (data starvation on 819–2,250 molecules and leaked upstream FPNet features) while explicitly training on class 3 where almost every public ranker outside Ahmed's Engine 1 skips it. However, training uniformly on all rows of `train.parquet` lets `enveda-180` synthetics and high-spectrum-count molecules dominate, whereas every full-corpus public neural ranker samples strictly one query per molecule (with FRNet also matching test-like `k∈1..8` spectra from one library) and every public GBDT ranker restricts to natural-product/reference libraries—making molecule-balanced sampling and downweighting `enveda-180` rows clear levers to test. Both FRNet and `heliosli` `rr-v3` also filter training queries to the 10–11 test adducts (dropping the ~13% dimers/multimers absent from test), so keeping non-test adducts in our ranker packs spends capacity on out-of-domain fragmentation. Most critically, `prvsiyan`, `muhakabartay` (−.07 LB from catalog priors on train truths) and `heliosli` `rr-v3` (−0.34 SD score shift against training-set structures hurting class 1) all show that sourcing every class-2 truth from `train.parquet` while drawing decoys from unlabelled COCONUT/PubChem teaches provenance shortcuts unless mitigated by prior dropout, population-matched decoys, or synthetic queries on non-train truths. Finally, the public shift toward dense Tanimoto-hard same-formula negatives (`bgunshui` v8: 48 hard negatives from 512; FRNet: 8 Tanimoto-nearest + 8 random same-formula; `rr-v3`: 10 Tanimoto-hard) confirms that same-formula isomer hardness inside each training list matters more than sheer row count.

