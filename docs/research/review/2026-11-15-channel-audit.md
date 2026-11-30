# Channel audit of the public line, 2026-11-15

Every class-2 ranking channel of the public .465-.489 notebooks set against ours, to decide what to rebuild
natively and in what order. Public notebooks are a source of ideas only: nothing of their code, weights or engine
ships. Read only: the pulled notebooks (`outputs/analysis/public-notebooks/`, `outputs/analysis/public-notebooks-2026-11-15/`),
our code at `10a24e2` plus working changes, our docs; Kaggle CLI dataset metadata for licences. Nothing trained,
run or submitted. Tags: **[board]** public LB as a notebook reports it (one molecule ≈ .004, reruns vary ±.002),
**[local]** our docs, **[est.]** my estimate.

Sources decoded for this audit: the frozen .465 pipeline is the base64 notebook `FROZEN_B64` in cell 8 of
`heliosli_casmi26-0-489` (decode with `ast.literal_eval` on the cell, then `base64`); its cell 32 holds Engine 2
(`pv.py`, `pv_fp.py`, `casmi_engine.py`), cell 34 the PubChem channel (`probe_core2.py`, v17 prior patch,
`pc_runner.py`), cells 41-53 the forward models, merge, fusion, fragment gap, rank-2 insert. The main engine's
`casmi/engine.py` is not in any notebook; its v3 version is in `outputs/analysis/fpnet/v3-models/engine.py`.

## Ranked plan

The gap is class 2: ours .386 against .489 public [board], class 1 ≈ .156 for both, so classes 2+3 give us about
.23 and them about .33. With class shares .17 / .45 / .38 and class 3 near zero for them, their hidden class-2 MRR
is about .72 and ours about .44 [est.]. No single channel below explains .28 of class-2 MRR. The audit points to
one cause above all channels: **their rankers are fitted and tuned on the hidden population** (simulated class-2
rows of the train + COCONUT pool, thresholds picked on the 250 timsTOF natural products of `enveda-np-examples`,
249 in COCONUT), while our scorer is fitted on validation rows whose class-2 truths are 78% non-COCONUT
([COCONUT split](2026-11-12-gap-to-top.md#class-2-by-coconut-membership)). Step 4 (refit to the right population)
is our best transfer so far (+.020 board, 70%).

| # | Build | Replaces or adds | Expected board ↑ [est.] | Cost |
|---|---|---|---|---|
| 1 | COCONUT-population class-2 rows: mine candidate tables for held-out COCONUT-member structures (own structure out of bank and pool search), weight the scorer and union-logit fits to an 80% COCONUT class 2 | the fit population of `CandidateScorer` and the version 5 union logit | +.01 to +.04 | 1-2 days CPU, no GPU |
| 2 | Gradient-boosted ranker on those rows, with the public analogue and interaction features and the tuned fragment score | the open-regime linear + MLP 64 scorer | +.01 to +.03 | 1-2 days CPU |
| 3 | FLARE scorer entered leader-safe (ranks 2-25 strongly, rank 1 weakly) | the public neural scorer's role | +.005 to +.02 | queued job ([FLARE](../../validation/runs/flare-scorer.md)) plus 1 day |
| 4 | External reference spectra overlay from primary sources, gated rank-1 insert | adds class-1 lookup for structures outside train | +.004 to +.009 | 1-2 days CPU, one submission |
| 5 | Test-set molecular network rerank | adds | about +.001 | half a day |

Do not rebuild: learned same-formula isomer rerankers without our fine-tune (board −.008 to −.058), heavier rank-1
weights for any weak channel (.472 → .448 / .359), documentation and NP bonuses beyond ours (version 5 +.001 board),
the timsTOF mass prior (flat), hard COCONUT tiering (−.014), slot fillers (DreaMS, LOTUS backfill, outsider fill).
Details and the validation each build needs are in [build order](#build-order).

## Public channels against ours

| Channel | What it does (inputs, formula, parameters) | Board effect | Ours (file / function) | How ours differs | Tested by us | Verdict, cost |
|---|---|---|---|---|---|---|
| Main pool (train + COCONUT) | 710,701 structures (training structures ∪ COCONUT), ±10 ppm of the median neutral mass (30 ppm if empty), median 56 candidates; ranked by Engine 1 (below) | base of every step | `PoolIndex.lists` (`inference/retrieval.py`): 268,643 labelled + 85.8M PubChem/COCONUT graph pool + 4.3M graphless rows, whole ±10 ppm window scanned, linear pre-ranker (cosine, Bernoulli, ppm, COCONUT, log CID, substances, articles) keeps the top 100 | one pool, COCONUT a feature, not a tier | yes: COCONUT + labelled tier .306 against .320 ([diagnostic 6](2026-11-12-gap-to-top.md#diagnostic-submissions)); our features among the ~30 COCONUT/labelled candidates still give COCONUT truths .574 ([table](2026-11-12-gap-to-top.md#class-2-by-coconut-membership)) | already have; the pool is not the gap, the fit population is (build 1) |
| PubChem channel | 105.9M PubChem tier (+36,303 delta, +11,177 growth rows) outside the main pool; pass 1: partial f·z on the ECFP4 bits of the 6,930-bit set, keep 5,000 (`PC_N1`), plus the 200 most documented in window (`POP_UNION`); pass 2: full f·z with FPNet A+B and fold-safe FPNet (`z_AB + .5 z_fold0`); S = z(f·z) + .15·pop; top 25 keys not in the main pool | .366 with ICEBERG; 1,000 → 5,000 shortlist and prior .373 → .386; prior alone +.004 | same `PoolIndex.lists` (exhaustive scan, no shortlist), fingerprint = encoder bits with kNN prior | exhaustive search, learned pre-ranker instead of z + .15 pop | deeper shortlists: 250 recovers truths at ranks that score nothing ([closed](../../backlog/closed-ideas.md)) | already have |
| PubChem merge and promotion | only when best library match `lib_max` < .9; rel = top PubChem f·z − best pool f·z; slots 2,4,6,8,10 if rel > 600, else 4,8,12,16,20; promote to rank 1 if (S > 6 and pop ≥ 5) or rel > 150 | promotion ≥ +.024 (b416 notes); threshold rel 150 .443 → .446 | none: one conditional logit over all lists | ours learns placement; theirs is a soft COCONUT-first tier | tier only as a hard rule (above) | skip as a rule; build 1 lets the fit learn it |
| ChEBI / LIPID MAPS / PubChemLite | Engine 2 candidates: COCONUT ∪ standardised ChEBI + LIPID MAPS (CC BY 4.0) ∪ PubChemLite CC0 (385,760) ∪ training structures | ChEBI with deeper trees .450-.451; PubChemLite .448 (no gain) | `DatabaseMembers` (`forward_rerank.py`): ChEBI, PubChemLite flags and annotation count in the version 5 union logit; 62,844 member keys missing from our pool not added | flags, not candidates | yes: version 5 +.011 board-like, +.001 board ([v5](../encoder/forward-models/glacier-rerank.md#version-5-database-memberships-2026-11-14)) | already have; adding the missing keys is unmeasurable on validation, skip |
| Analogue-edited structures | Engine 1 `generate`: top 6 analogues with similarity ≥ .3, `derive.derive` up to 2 edit steps to the target mass (tol max(4 mDa, 10 ppm)), ≤ 60 per parent, ≤ 150 total, flagged `is_gen` with parent similarity / Tanimoto features | part of v3.6 (.358); generated parents reported to lower .464 → .456; rule-based analogue generator .451 against .472 | joint de novo list (`scripts/pipeline/joint_novo.py`) | generative model, not edit rules | rule-based edits not built ([untried](../../backlog/untried-ideas.md)) | skip; our de novo covers class 3 |
| DreaMS fill | mass-matched DreaMS structures (±10 ppm) appended only to empty slots | not separable | union of lists | — | — | skip (slot fill) |
| Documentation prior | pop = ln(1+substances) + ln(1+PubMed); PubChem channel adds +.5 spectral-library depositor (MassBank, MoNA, NIST MSDC), +1.0 COCONUT/LOTUS/NPAtlas, +.5 ln(1+LOTUS refs), +.5 ln(1+synonyms); main list re-ranked by z(ranker) + .15 pop (pool rows only, generated keep slots) | main-list re-rank +.010; prior in channel +.004; NP + LOTUS terms .451 → .448 (no gain) | `substances`, `articles`, `log_cid`, `coconut` in `FEATURES` (`inference/ranking.py`) and the pre-ranker ([documentation prior](../encoder/database-membership.md#documentation-prior)) | learned weights; no depositor flags | yes: NP priors no gain, version 5 memberships +.001 board | already have; depositor flags skip (NIST flag banned, priors do not transfer) |
| Final-layer prior (MIDX) | ranks 2-25 rescored by 1/(3+b) + .75/(3+n) + .12·pop/20 + .12·spectral-library flag·[lib_max ≥ .78] + .12·NP flag; old leader pinned at 2 after a leader move; InChIKey-14 dedup | .477 → .479 with dedup and fill | as above | — | — | skip |
| FPNet agreement | fingerprint models' f·z = candidate bits · logits (6,930 bits: ECFP4 4,096 ‖ ECFP6 4,096 ‖ RDKit 2,048 ‖ MACCS, reduced); six forms: z(raw), rank, raw − max, z(raw/√bits), rank, is-max; three FP families (full1 in Engine 1, prvsiyan's in Engine 2, A+B+fold0 in PubChem) | +.04 to +.07 (.266 → .30-.34); retrained FPNet 26.5% better offline lost on all 7 board swaps | encoder bits (`cosine`, `bernoulli`, `on_bit_log_p`, `tanimoto_top_bits`, `unexplained_mass` and gaps); MIST cosines in the union | one main predictor; MIST second | MIST as a feature: flat ([v4](../encoder/forward-models/glacier-rerank.md#version-4-same-formula-pool-and-mist-2026-11-14)) | already have |
| Analogue propagation | references: one spectrum per structure (timsTOF first, then most peaks), all / positive / negative sets, within ±200 Da; entropy similarity with every reference peak shifted by the neutral-mass difference (max of shifted and direct), 0.01 Da; top 80 analogues (Engine 2 runs 200); `ap` = max_a sim³·Tanimoto, `a1` (p = 1), best, top-analogue and sim³-weighted mean Tanimoto, top sim, rank and minus-max forms, p = 6 and polarity-matched copies | with MetFrag-lite and GBDT .205 → .266; their simulation: analogue alone .521 class-2 MRR | 10 analogue features in the levers copy (`outputs/experiments/levers/code/enveda_casmi/inference/analogues.py`, `ranking.py`), open regime only | same signal; ours off in the matched regime | yes: everywhere breaks spike-ins and visible test; open regime adopted, .329 board ([two-regime scorer](../encoder/analogue-channel.md#two-regime-scorer-with-analogue-features-2026-11-12)) | already have; feed it to build 2 |
| MetFrag-lite | Engine 2: 1- and 2-bond cuts of the heavy-atom graph (≤ 34 bonds), H shift −2..+2, adduct carriers (Na, K, NH4, formate, Cl), √intensity explained share, 0.01 Da; max, mean, polarity forms. Fragment check (`frag_rescore.py`): w1 1, w2 .6, linear intensity, 0.005 Da, H −2..+3, up to 100 bonds | in .205 → .266; fragment score .401 → .410; FRAG_GAP fallback (λ .5, no forward-model scores) in .440; tuned config +.065 on a 241-isomer panel [second-hand] | `explained` (`inference/fragments.py`: ≤ 2 cuts, H −2..+2, √intensity, 10 ppm / 5 mDa, proton and adduct carriers); graph-free fragment scorer (`match_features`) | baseline config only | fragment-match feature +.037 on board class-2 rows, never on top of GLACIER ([untried](../../backlog/untried-ideas.md)) | rebuild the tuned config as features in build 2, hours |
| LightGBM / HGB rankers | Engine 2: prvsiyan's 31 features (below) on shipped simulation rows, HistGBM depth 6, 500 iterations, lr .03, min leaf 80, L2 1, class-1 weight .30 / .60 × 4 seeds = 8 models; plus 4 models (weight .35 / .55 × 2 seeds) on 31 + mass, libx, anapol, fragx blocks; rank blend .88 / .12; top 40. Engine 1: 4 LightGBM boosters on about 98 engine features + fe_v4 families (derivation priors, fragmentation 2.0, analogue-structure relations, DreamsFP); top 60 | deeper trees and ChEBI .446 → .451; depth 7 → 6 .448 → .455 | `CandidateScorer` linear (matched), linear + GELU MLP 64 (open) over 45 features, conditional logit, board rows ×10 | linear / MLP, fitted on about 2,000 validation molecules | MLP: +.054 board-like, +.009 board; training-molecule rows: linear level, MLP fails ([stage 4](../encoder/stage4-ranker.md#measured-2026-11-11-training-molecules-as-ranker-data)); GBDT never tried | rebuild (build 2), 1-2 days |
| Two-engine fusion | metric-identity RRF: 1/(3 + r_main) + .6/(3 + r_engine2), one vote per identity, window 40 → same-formula forward-model reorder → top 25 → tail fill | second engine .386 → .401; metric-key fusion + ICEBERG fallback .410 → .440 | one scorer over the union of spectral, fingerprint and de novo lists, metric keys | learned fusion, lists not independent engines | fusion against a gate: one posterior beats class classifier + RRF (+.007, +.013) ([candidate reranking](../encoder/candidate-reranking.md#decision-value-and-one-candidate-posterior)) | already have |
| Leader rules | lists with `lib_max` ≥ .9 untouched by every overlay; neural RRF w_top .25 on rank 1, w_mid .75 on ranks 2-25 (offset 3); Engine 2 leader inserted at rank 2; fragment-check and FRIGID moves gated | rank-2 insert .440 → .443; w_mid .50 → .75 .468 → .472; rank-1 weight .50 / 1.00: .448 / .359 | version 3 rule: best spectral cosine ≥ .90 keeps scorer order (`ForwardReranker.reranks`) | no fixed rank-2 slot; open-regime rank 1 movable | lock inside the scorer rejected (timsTOF −.06); version 3 adopted .368 ([closed](../../backlog/closed-ideas.md)) | already have; use the w_top / w_mid form for new channels (build 3) |
| GLACIER / ICEBERG | released MassSpecGym weights; same-formula groups of the top 60 (main) and fused top 40 reordered by z(score) + 1.0 z(ICEBERG) + 1.0 z(GLACIER); GLACIER [M+H]+ only; ICEBERG off on the base list, used where GLACIER has no scores; [M+NH4]+ / [M−H2O+H]+ spectra as [M+H]+ proxies (N1) | ICEBERG .366, GLACIER .373, [M+H]+ only +.006, base ICEBERG off +.009, proxies .455 → .456; GL_LAM 1.5: −.020 | `ForwardReranker` (`inference/forward_rerank.py`): fine-tuned GLACIER, four adducts, five match statistics in a conditional logit on the top 25 plus the same-formula pool union | ours fine-tuned, whole top 25 plus pool union | yes: fine-tuned +.035 board, released −.006 ([rerank](../encoder/forward-models/glacier-rerank.md#rerank-of-the-submission-shortlist)) | already have, stronger |
| Neural spectrum-structure scorer | dual encoder (spectrum transformer, molecule fingerprint tower): cos/T + w·(P·F)/bits averaged over spectra, on the final 25 and 20 outsiders; RRF w_top .25 / w_mid .75; dual model z-blend .5 / .5 | .465 → .466 → .468 → .472; z-blend .479 → .480; second scorer v80 about +.003; replace instead of blend .460; long-trained model −.019 | FLARE scorer, queued ([FLARE](../../validation/runs/flare-scorer.md)); learned comparator closed | ours reads peak subformulas against atoms | learned spectrum comparator +.005 ([closed](../../backlog/closed-ideas.md)) | rebuild as FLARE (build 3) |
| Fragment check (Spectral Parallax) | leader move only when `lib_max` < .87 and ≥ 3 spectra: a same-formula candidate at ranks 2-6 with tuned score ≥ .27, margin ≥ .095 (baseline config ≥ .028), wins ≥ 70% of 2-spectrum chunks by .025, neural margin ≥ .23 sd, neural cos and fp not worse, support from an engine top 5 or forward-model vote; ≤ 2 adjacent swaps in ranks 2-11; one outsider at rank 25; applied on the .50 order, ranks 2-25 from the .75 order | .472 → .477 | GLACIER logit + `explained` feature | GLACIER carries same-formula evidence | — | skip (GLACIER covers it) |
| Learned isomer rerankers | RR8 LightGBM on fragment features, training structures frozen, z(−log pos) + α z(score); RR3 graph net + transformer with FREEZE of training-set candidates (they score .34 sd low); NX reranker | RR8 .481 → .460/.461; NX −.058 / −.008; RR3 + FRIGID inside heliosli .477 → .489 (private datasets, no split) | fine-tuned GLACIER | ours trained on our spectra and fused in a logit | isomer-contrastive GLACIER: no go ([closed](../../backlog/closed-ideas.md)) | skip; FREEZE idea noted for build 2 (labelled candidates in the open regime) |
| timsTOF mass prior | ppm = (exact − neutral)/neutral; centre −1.5, free 3, full 8 ppm, −.15 on ranks 2-25; leader > 5 ppm with rank 2-3 within 3 ppm swaps (lib < .9) | MASS against BASE .481 both | `mass_error_ppm` (centred on 0), ±10 ppm hard window | — | mass prior on/off .481 both (theirs) | skip |
| External reference overlay | references within 10 ppm + 2 mDa of a query precursor, same polarity, √intensity greedy cosine at 0.015 Da, ≥ 4 matched peaks; best cosine ≥ .80 inserts or moves its structure to rank 1, only when `lib_max` < .90. Libraries in the widest sweep: takumuhata extlib (324,884 incl. MassBank harmonized, CC0), nakhun extlib2 (490,840 GNPS2, MassBank 2026.11, MSnLib, NIH NP, TargetMol, MCE; licence "other"), akitomaruo reference_library_v2 (414,968, CC0), GNPS community CC0, MassBank open 2026.11 (CC0 + CC BY records), MassBank permissive, e180-not-in-train (14,471, CC BY 4.0), sergiomalv open MS/MS (421k, CC BY-SA 4.0); 2.56M in all; Gluzdov's 751 MassBank/MoNA/GNPS spectra of 469 train structures added to Engine 1's library | τ .85 → .80: .478 → .484; first two libraries +.003 to +.009; the 2.56M sweep unscored ("0.490+" title) | none | — | not built ([untried](../../backlog/untried-ideas.md)); survey and overlap in [external spectra](../external-spectra.md) | rebuild from primary sources (build 4), 1-2 days |
| Test-set molecular network | test [M+H]+ / [M−H]− spectra merged per molecule, top 120 peaks at 0.01 Da, √intensity; modified cosine (direct + precursor shift, ±.0101 Da) ≥ .6 with ≥ 6 peaks links molecules; candidate gains Σ_neighbours w⁴ · Σ_top-5 p·Tanimoto (Morgan r2 2,048, p ∝ 1/rank); order by z(−log rank) + .25 z(gain) | .487 → .488; λ .50: .484; τ .5: .488; offline −.003 | none | — | — | build 5, half a day |
| FRIGID at rank 2 | FRIGID-base on the leader's formula from a mean positive fingerprint on the second T4; first candidate inserted at rank 2 if fingerprint similarity ≥ .7 and ≤ 30 heavy atoms | within .001-.002 | joint de novo list (64-256 samples) in the scorer; FRIGID drafts in `generation.py` | ours many candidates scored with the rest | joint list +.017 board (submission 12) | already have, stronger |
| Shifted library match, class 1 | every train row; entropy plus entropy with the reference shifted by the precursor difference (other adducts of the molecule) | not separable | encoder kNN bank, same adduct in practice | — | about 4% of class 1 ([public notebooks](../public-notebooks.md)) | skip |
| Cross-check joint ranker (heliosli cvjoint, old .488) | all PubChem-tier isomers of the leader's formula + NP table, LightGBM on fold-safe FPNet, channel score, an RT model and NP membership; margin ≥ 2.66 → rank 1, ≥ .58 → rank 2; `lib_max` ≥ .9 never moved | not separable | same-formula pool union (bet 4, cap 2,000) with GLACIER and MIST | ours in the logit, no explicit margin | bet 4: +.010 board-like, flat on COCONUT rows ([board-like metric](../evaluation/board-like-metric.md)) | already have |

**The 31 features of `pv.rank_features`** (per candidate within one molecule's pool): library max entropy
similarity `lv`, its rank, molecule max, `lv − max`, `lv > 0`; analogue `ap` (sim³), rank, max, `ap − max`; `a1`
(sim¹), best Tanimoto, top-analogue Tanimoto, sim³-weighted mean Tanimoto, top analogue similarity; ln(candidate
count); fingerprint z(f·z), rank, f·z − max, z(f·z/√bits), its rank, is-max; fragment share, rank, minus-max, z;
`lv·(1 − fp rank)`, `ap·(1 − fp rank)`, agreement of the library leader with the fingerprint rank, the same for the
analogue leader, library agreement × `lv` max, correlation of `lv` with fingerprint rank. Engine 2's own blocks add
ppm, |ppm|, |ppm + 1.5|; mean library similarity, shifted library similarity and log spectrum count with rank and
minus-max forms; polarity-matched analogue features (sim³, sim⁶, top sim); adduct-carrier fragment share with
mean and polarity forms.

## What we have that they do not

| Ours | Evidence | How it enters the combined pipeline without moving a confident leader |
|---|---|---|
| GLACIER fine-tuned on our spectra, four adducts, five statistics | +.035 board; their released-weight GLACIER caps at λ 1 and [M+H]+ | as now: open regime only (cosine < .90); the leader moves only through the fitted logit |
| Same-formula pool union (cap 2,000 by prior) | +.010 board-like, all non-COCONUT | open regime; members below the version 3 leader unless the logit says otherwise; refit on build 1 rows |
| Joint de novo list (formula → MIST → decoder) | submission 12 +.017 board; class 3 .095 → .155 local | scorer features `in_novo`, `novo_share`; 1,024 samples traded class 2 for class 3, so keep 64-256 and gate de novo below retrieval ([scaled lists](../../validation/submissions/submission-bet4-mist.md)) |
| Encoder kNN bank and predicted bits with kNN prior | the lists themselves | unchanged |
| Fine-tuned MIST (merged multi-spectrum queued) | flat as a union feature | second fingerprint list over the pool (their engine diversity), fused by the scorer; ranks 2-25 until it gains on build 1 rows |
| ChEBI / PubChemLite membership, documentation counts | +.001 board | as now; do not add more priors |
| FLARE scorer (queued) | graph-free fragment version +.037 on board class-2 rows | build 3: w_top .25 / w_mid .75 RRF form or a logit feature with rank 1 frozen in the matched regime |
| Validation: board-like, COCONUT metric, E180 replay | COCONUT metric RMS .011 against the board | build 1 enlarges the COCONUT rows |

## Build order

The validation caveat applies to every item: our class-2 decision rows are 78% non-COCONUT against about 80%
COCONUT hidden; the COCONUT metric (.17 / .45 / .38, class 2 = novel undocumented COCONUT truths) tracks the board
best but has 30 rows (paired sd .020), and the E180 replay has no COCONUT truths, so it checks instrument and pool
path only ([board-like metric](../evaluation/board-like-metric.md), [E180 replay](../evaluation/timstof-eval-set/e180-replay.md#e180-replay-set)).

1. **COCONUT-population class-2 rows and a refit.** Mine candidate tables (the 4a chain,
   [stage 4](../encoder/stage4-ranker.md#measured-2026-11-11-training-molecules-as-ranker-data)) for 5-20k
   structures in COCONUT, each with its own structure excluded from bank and pool search, timsTOF spectra
   preferred; refit the gated scorer and the version 5 union logit with class 2 reweighted to 80% COCONUT.
   Validation: held-out COCONUT rows by structure fold (hundreds, not 30), the COCONUT metric, and the E180 replay
   and visible test as no-loss guards. Go at +.02 class-2 MRR on held-out COCONUT rows with the visible test at
   1.000. Expected +.01 to +.04 board [est.]: the same kind of step as step 4 (+.020, 70% transfer).
2. **Gradient-boosted open-regime ranker.** LightGBM lambdarank or binary, depth 6, 500 trees, lr .03, min leaf 80,
   a few seeds, on build 1 rows plus validation rows, over our 45 features, the public interaction features
   (library × fingerprint rank, analogue × fingerprint rank, agreement terms), polarity-matched analogue features
   and the tuned fragment config (w2 .6, linear intensity, 5 mDa, H −2..+3); one variant freezing labelled
   candidates' slots (RR3's FREEZE) to test the training-structure bias. Validation as build 1; reject if the
   spike-ins or the visible test drop (the MLP's failure mode). Expected +.01 to +.03 [est.].
3. **FLARE leader-safe.** After its go read, enter as RRF on the final list (rank 1 weight .25, ranks 2-25 .75,
   offset 3) or as a logit feature in the open regime; compare both on build 1 rows. Expected +.005 to +.02 [est.];
   the public neural step was +.007.
4. **External reference overlay.** Build from primary releases (MassBank 2026.x CC0 / CC BY records, GNPS
   community CC0 libraries, MSnLib, our Zenodo Enveda-180 copy), drop NIST-derived and propagated records, keep
   structures absent from train (metric key), dedupe against `train.parquet`. Rule as public: cosine ≥ .80, ≥ 4
   peaks, 10 ppm + 2 mDa, same polarity, only when our best spectral cosine < .90, insert at rank 1. Validation
   cannot read it (every validation truth is in train); visible test must stay at 1.000; one submission decides.
   Expected +.004 to +.009 [board, public]. Register the data in [registry](../../data/registry.md).
5. **Test-set network** last, as one submission at λ .25: about +.001.

Combined expected gain over .386: +.03 to +.09 [est.], overlapping; builds 1 and 2 carry most of it and both are
CPU-only, so they fit beside the GPU queue.
