# GLACIER rerank of the submission shortlist (2026-11-14 → 15)

The GLACIER rerank of the submission shortlist from the [assessment](assessment.md) on: version 2 with the fine-tuned GLACIER on four adducts, same-formula pool candidates, version 4 with MIST, version 5 with database memberships and on the joint model's de novo list.

## Rerank of the submission shortlist

2026-11-14. `scripts/adhoc/probe_forward_rerank.py` (levers code copy on `PYTHONPATH`, CPU), output
`outputs/experiments/forward-models/rerank-512-b3/`. Lists and features: `probe-analogue-tables-512-b3` (submission 7's
tables, candidates from `probe-spectral-dedup-512-b3`), gated-scorer scores 5-fold by structure (board-like .372, as
in [ranking levers](../analogue-channel.md#two-regime-scorer-with-analogue-features-2026-11-12)). Only molecules outside MassSpecGym's training fold: 990 of the
2,016 validation molecules, 2,026 rows, 746 board rows; the 747 molecules with an [M+H]+ spectrum (1,524 rows) are
reranked, the others keep their order. GLACIER (the port) at 20 and 40 eV, Orbitrap, on each row's top 100
(72,424 structures, 1 h 42 min on 4 CPU threads). Fused score on the top `depth`: weights times the scorer score and
five match statistics against the measured [M+H]+ spectra (entropy similarity, cosine, share of predicted intensity
matched, share of measured intensity explained, share of the 16 strongest predicted peaks absent; nearest grid
energy, averaged over spectra), one set per scorer regime (best spectral cosine ≥ .90 or not). Entropy alone: score
plus a grid-searched weight; five statistics: conditional logit, board rows ×10. Both chosen 5-fold by structure.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|
| Gated scorer (submission 7) | .348 | .736 | .447 | .089 | .462 |
| + entropy, depth 25 | .363 | .706 | .507 | .094 | .475 |
| + entropy, depth 50 or 100 | .363 | .706 | .506 | .094 | .475 |
| **+ five statistics, depth 25** | **.370** | .720 | **.518** | .095 | .470 |
| + five statistics, depth 50 | .369 | .711 | .521 | .095 | .474 |
| + five statistics, depth 100 | .366 | .700 | .521 | .094 | .473 |

- **Gain +.022 board-like**, all of it from class 2 (+.070); class 1 loses .015 (the spectral-library truth moved
  down by a wrong GLACIER preference), class 3 +.006.
- **Depth 25 is enough**: deeper shortlists add candidates the scorer rightly ranks low.
- **Five statistics beat entropy alone** by .007, consistent with the comparator test
  ([forward-model bets](../forward-model-bets.md)).
- **Shipped:** five statistics, depth 25, weights refitted on every row (`rerank.json`): matched regime score .44,
  entropy 10.3, cosine 2.3, predicted matched −.74, measured explained −5.1, strong absent −1.6; open regime score
  .74, entropy 16.5, cosine −2.9, predicted matched 3.2, measured explained .60, strong absent −1.3.

### Version 2: fine-tuned GLACIER, four adducts

2026-11-14. Same tables, molecules (outside MassSpecGym's training fold, so the released weights do not leak; the
fine-tune held out every fold-0 validation structure) and fusion recipe, at depth 25, with the fine-tuned GLACIER
(`glacier-finetune-all-adducts-tail/checkpoints/final.ckpt`, all ten adducts, both polarities) conditioned on each
measured spectrum's adduct and instrument class (timsTOF as QTOF). Statistics are averaged over the listed adducts'
spectra; [M+Na]+ is left out (fine-tuned isomer rank .455 against .669 for the fingerprint). Output
`outputs/experiments/forward-models/rerank-512-b3-finetuned/`; GLACIER on 31,012 structure-adduct pairs at 20 and
40 eV, 47 min on 4 CPU threads.

| Outside MassSpecGym training, 5-fold, depth 25 | rows reranked | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|---|
| Gated scorer (submission 7) | 0 | .348 | .736 | .447 | .089 | .462 |
| Version 1: released weights, [M+H]+ | 1,524 | .370 | .720 | .518 | .095 | .470 |
| Fine-tuned, [M+H]+ | 1,524 | .387 | .777 | .530 | .097 | .482 |
| Fine-tuned, [M+H]+ and [M-H]- | 1,902 | .386 | .756 | .537 | .099 | .492 |
| **Fine-tuned, [M+H]+, [M-H]-, [M+CH2O2-H]-, [M+Cl]-** | 1,946 | **.388** | .757 | **.543** | .099 | **.493** |

- **The fine-tune adds 1.7 points board-like over version 1 on [M+H]+ alone** and removes version 1's class-1 loss
  (.777 against .736 before the rerank).
- **Negative adducts widen coverage** (1,524 → 1,946 rows) and lift class 2 and the all-row weighted MRR (+1.1),
  at a 2-point class-1 cost; board-like is level (.386-.388).
- **Shipped as version 2:** all four adducts, weights refitted on every row (`rerank.json` of
  `outputs/kaggle/glacier-rerank-v2/dataset`, dataset `claverru/casmi-glacier-v2`).
- **End-to-end check:** `scripts.pipeline.predict` with the bundle code plus the version 2 overlay, on CPU, on four
  visible-test molecules with [M+H]+, [M-H]- and formate spectra: completed, valid submission.

**Guarding the spectral leader** (`scripts/adhoc/probe_forward_rerank_guards.py`, `guards.json` in the same folder),
after submission 8 scored .323 against submission 7's .329 and changed the top-1 on 22 of 400 visible-test molecules
(visible test 1.000 → .969). Same rows, folds and fitted weights as the shipped row above.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ | matched molecules with top-1 changed |
|---|---|---|---|---|---|---|
| No rerank | .348 | .735 | .447 | .089 | .462 | 0 of 221 |
| (a) Version 2 as shipped | **.388** | **.757** | **.543** | .099 | **.493** | 89 of 221 |
| (b) Matched regime kept in scorer order | .380 | .742 | .534 | .096 | .481 | 0 of 221 |
| (c) Top-1 pinned in the matched regime | .380 | .731 | .537 | .099 | .481 | 0 of 221 |

- **Validation cannot judge the matched regime as the test sees it.** 221 of the 990 molecules (22%) have a
  spectral match at cosine .90 or above (444 rows), and there the scorer's top-1 is right on only 14% of rows
  (class 1 68% of 34, class 2 19% of 205, class 3 1% of 205): held-out molecules match relatives, so reranking
  them pays (+.008 board-like for (a) over (b)). On the visible test, all 238 molecules with recovered solutions
  (training molecules, `probe-eval-tables-512-b3-levers-visible-test`) are in the matched regime with a mean best
  cosine of .97, and the leader is right on all of them; the other 162 have no recovered solution, so their regime
  is not measured here.
- **Verdict:** the validation gain of (a) comes from leaders that are wrong; the visible test's .969 shows that
  correct leaders get displaced too. (b) and (c) keep 3.2 of the 4.0 points of the gain (.380 against .348)
  and cannot move a correct high-cosine leader; (b) is the safer form for the public board. Shipped as version 3
  (`claverru/casmi-glacier-v3`): matched-regime molecules keep the scorer's order, the open regime uses the
  open-regime weights of the shipped row.

### Submission

- **Kaggle dataset** `claverru/casmi-glacier` from `outputs/kaggle/glacier-rerank/dataset`
  (`scripts/tools/build_glacier_dataset.py`): weights, `rerank.json`, code overlay. Mounted with the unchanged
  `claverru/casmi-gate-512-gated` bundle; `inference.ipynb` copies the overlay over the bundle code when a `glacier`
  manifest is mounted and passes `--glacier`.
- **Runtime estimate:** 366 of the 400 visible-test molecules have an [M+H]+ spectrum, so about 9k structures at two
  energies (18k spectra): featurization 15-30 s on 4 spawned workers, GPU 1-2 min on a T4 [est. from the authors'
  1.3 ms a spectrum on an A5000]; 2-3 min on top of submission 7's 26 min. Not measured; the notebook is the first
  CUDA run.
- **Public board** ([submissions 8-10](../../evaluation/timstof-eval-set/INDEX.md)): version 1 .323 (submission 8, −.006
  against submission 7's .329; visible test .969, top-1 changed on 22 of 400 molecules), version 2 .364
  (submission 9, visible test .992), version 3 .368 (submission 10; every visible-test molecule is in the matched
  regime, so GLACIER ran on none of them and the board is the only test of the rerank itself). The first kernel of
  submission 8 failed on a missing `ForwardReranker.regime`; the version folders keep their own code overlays.
- **The version 3 rule is fixed behaviour in `src`:** `ForwardReranker.reranks` skips molecules whose best spectral
  cosine reaches the gate (.90). Since [version 4](#version-4-same-formula-pool-and-mist-2026-11-14), `src` and
  `rerank.json` also carry the same-formula union and its weights; the version 3 folder keeps its own overlay.

## Same-formula pool candidates (2026-11-14)

Can GLACIER pull truths that the shortlist misses into the top 25 if it scores every pool structure of the
candidate formula? `scripts/adhoc/probe_formula_wide_rerank.py` (levers code copy on `PYTHONPATH`), output
`outputs/experiments/forward-models/formula-wide-512-b3/`. Same 990 molecules and 2,026 rows as version 2; the
version-2 order is rebuilt 5-fold from the cached stages of `rerank-512-b3-finetuned` (board-like .388, as
reported). **Formula:** the version-2 top-1 candidate's (the test has no formula). **Members:** labelled structures,
the 85.8M graph pool and the 4.3M graphless pool rows with that formula.

### Headroom

| Rows | n | truth formula = top-1 formula | truth outside the top 25 with that formula (all class 2) |
|---|---|---|---|
| All | 2,026 | 94.4% | 80 |
| Board | 746 | 91.9% | 58 |

| Oracle (every such truth first) | board-like ↑ | board class 2 ↑ | weighted ↑ |
|---|---|---|---|
| Version 2 | .388 | .543 | .493 |
| Top-1 formula | .463 | .775 | .519 |
| Any top-25 formula | .472 | .803 | .522 |

- **Members per row** (top-1 formula, 1,909 rows): median 474, p90 8,583, p99 22,538, max 43,752.
- **The missed truths sit in large formulas:** median 2,624 members, p90 10,038. 28 of the 80 are in the scorer's
  table (version-2 rank 26-90, median 36); 52 are not (beyond the pre-ranker's depth 100).
- **No class-1 headroom:** every missed class-1 truth has another formula or is already listed.

### Design

- **Union per row:** the version-2 top 25 plus the formula's members (metric key de-duplicated; the truth dropped in
  class 3). Rows of molecules without a listed adduct keep the version-2 order.
- **Cap per formula:** the members with the highest database prior (the pre-ranker's coconut, CID, substance and
  article terms of `probe-preranker-512-b3`). Without the encoder's bit probabilities on CPU, cosine and Bernoulli
  terms are not available off the table.
- **Features:** scorer score (row minimum for unscored members), unscored flag, database prior, five GLACIER
  statistics (fine-tuned weights, adducts, energies and averaging as version 2; the top 25 reuse version 2's cached
  statistics). One conditional logit per scorer regime over the union, board rows ×10, 5-fold by structure.

| Cap | members kept of the board missed truths (prior order) | rows truncated | structure-condition pairs | spectra | GPU at 750 spectra/s |
|---|---|---|---|---|---|
| 1,000 | 53% | 738 | 610k | 1.22M | 27 min |
| **2,000** | **62%** | **567** | **981k** | **1.96M** | **44 min** |
| 5,000 | 83% | 315 | 1.69M | 3.37M | 75 min |
| none | 100% | 0 | 2.74M | 5.48M | 2.0 h |

939 molecules with a listed adduct, 1.29 adduct-instrument conditions a molecule, 20 and 40 eV.

### CPU check

30 molecules, cap 100, 4 threads, `CUDA_VISIBLE_DEVICES=""`
(`outputs/experiments/forward-models/formula-wide-512-b3-check/`): 68 rows extended, 7,458 spectra in 2 min 13 s
(GLACIER on CPU, 4 workers), union median 100 members, the one missed truth in this subset reached the union, report
written. The fitted numbers are not a result on 30 molecules.

### Full run

`formula-wide-512-b3/report-2000.json`, cap 2,000, GPU on the optimised port (566 structure-condition pairs a
second). 939 molecules, 1,913 rows extended, 567 truncated; union median 475 members (p90 2,013); 58 of the 80
missed truths reach the union.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted ↑ |
|---|---|---|---|---|---|
| Version 2, all 2,026 rows | .388 | .757 | .543 | .099 | .493 |
| **Union with the same-formula pool, all rows** | **.403** | .779 | **.578** | .095 | .498 |
| Version 2, extended rows (1,913) | .386 | .712 | .559 | .104 | .497 |
| Union, extended rows | .402 | .739 | .596 | .100 | .502 |

- **+1.5 board-like, from class 2 (+3.5) and class 1 (+2.2); class 3 −.4.** Measured against version 2 (matched
  regime reranked), not version 3, and not integrated into the inference.
- Fitted weights put the database prior at .12 (matched) and .21 (open) and the unscored flag at −3.3 and +1.9.
- **Kaggle cost at cap 2,000 [est.]:** about 1,045 pairs a molecule, so 400 test molecules give 420k pairs, 840k
  spectra: 55 min on a T4 at an assumed 250 spectra/s, plus about 15 min of featurization on 4 CPUs and about 1 min
  for the pool formula keys; about 1.2 h on top of the current notebook. T4 throughput is not measured.

## Version 4: same-formula pool and MIST (2026-11-14)

`scripts/adhoc/probe_bet4_mist_rerank.py` (levers code copy plus `src/enveda_casmi/mist` on `PYTHONPATH`, CPU,
about 5 minutes on the caches of the [same-formula run](#same-formula-pool-candidates-2026-11-14)), output
`outputs/experiments/forward-models/bet4-mist-512-b3/`. Same 990 molecules, 2,026 rows, folds and board weighting.
**Matched regime** (best spectral cosine ≥ .90): scorer order, the version 3 rule. **Open regime**: one
conditional logit over the version 3 top 25, or over their union with the version 3 leader's same-formula pool
members (cap 2,000 by database prior, statistics of `formula-wide-512-b3`), 1,487 rows (union median 514
candidates, p90 2,013). **MIST** (`mist/finetune-all-adducts/checkpoints/final.ckpt`): each candidate annotated
with its own formula (2,115 molecule-formula pairs, 7,292 spectra annotations), probabilities averaged over the
molecule's [M+H]+, [M-H]-, [M-H2O-H]-, [M+CH2O2-H]- and [M+Cl]- spectra (at most 16, never [M+Na]+); two features,
the cosine of MIST's probabilities and of their mean with the encoder's (`ft-512-b3` fold 0, the submission
encoder, memory as saved) to the candidate's Morgan 4,096 r2.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|
| Version 2 | .388 | .757 | .543 | .099 | .493 |
| Version 3 | .380 | .742 | .534 | .096 | .481 |
| Version 3 + MIST (both cosines) | .380 | .742 | .532 | .096 | .481 |
| Version 3 + MIST cosine alone | .381 | .742 | .534 | .096 | .481 |
| Version 3 + bet 4 | .390 | .742 | .568 | .093 | .484 |
| **Version 3 + bet 4 + MIST** | **.391** | .742 | .567 | .095 | **.485** |

- **Bet 4 carries the gain: +1.0 board-like over version 3**, all from class 2 (+3.4), class 3 −.3; class 1 is
  unchanged by construction (matched regime). Against version 2 it is +.2 to +.3, because version 3 gave up .8
  in the matched regime.
- **MIST adds nothing on top of the scorer and GLACIER**: −.1 to +.1 with or without the union. It is not broken:
  within the top 25 its cosine alone gives the truth a reciprocal rank of .612 (blend .611, GLACIER entropy .628),
  but the scorer score gives .809 and the fit finds no complementary part (MIST weight +10.0, blend −8.1, a
  contrast against the encoder's view).
- **Gate (≥ .390) passed by version 3 + bet 4 + MIST** (.3908; bet 4 alone .3899). Packaged as version 4 below.
- **Shipped weights** (all rows, open regime): score .52, unscored 1.80, prior .20, entropy 14.1, cosine 3.13,
  predicted matched 1.26, measured explained .28, strong absent −4.46, MIST cosine 10.05, blend cosine −8.08.
  The version 3 shortlist weights stay to pick the leader whose formula is extended.

### Inference

- `ForwardReranker.reordered` (`src/enveda_casmi/inference/forward_rerank.py`): open-regime molecules with a
  listed adduct get version 3 statistics on the scorer's top 25 and the version 3 fused order; the leader's formula
  (no formal charge, H C N O F P S Cl Br I) is extended with `FormulaPool.members`
  (`inference/formula_pool.py`: labelled formulas from the bundle's memory buffer, `pool_keys.npy` for the 85.8M
  graph pool, the retrieval rows' formulas; database prior with the bundle preranker's four prior terms; top 2,000
  per formula). The union gets GLACIER statistics, `MistFeatures` (`inference/mist_features.py`) and the union
  weights, in shards of 100k structure-condition pairs. A leader without a valid formula keeps the version 3 order.
- **Dataset folder** `outputs/kaggle/glacier-rerank-v4/dataset` (`build_glacier_dataset.py`, manifest rule 4,
  987 MB): `glacier.pt`, `mist.pt` (MIST settings and weights only), `pool_keys.npy` (int64, checked against the
  pool's row count), `rerank.json`, code overlay (GLACIER and MIST ports, the three rerank modules, `predict.py`).

- **End-to-end check** (`outputs/kaggle/glacier-rerank-v4/check/`): `scripts.pipeline.predict` from the bundle
  code of `gate-512-b3-gated-full` plus the version 4 overlay, on CPU, on four visible-test molecules ([M+H]+,
  [M-H]-, formate). All four are matched-regime molecules, as is every visible-test molecule with a recovered
  solution, so the run used a copy of the folder with the gate at 1.01 to send them through the open path:
  4 leaders extended, 11,886 structure-condition pairs, completed with a valid submission (25 distinct SMILES each).
  MRR@25 .75 against version 3's 1.00 on these four: forcing the open path on correct high-cosine leaders is what
  the version 3 rule prevents, so this is a code-path check, not a metric. The members of two formulas (2,000 and
  235) match the probe's `members-2000.parquet` exactly, keys, order and priors.
- **Runtime [est.]**, per open-regime molecule with a listed adduct (validation means: about 900 union candidates,
  1,150 structure-condition pairs): GLACIER on the T4 about 8 s at an assumed 140 pairs a second (566 measured on
  the 3090 with the optimised port, a T4 about a quarter of that, not measured); pool decoding 4.5 ms a member on
  one core (measured), about 2 s on Kaggle's two decode workers; GLACIER featurization 3.4 ms a structure (measured),
  about 1 s on four workers, overlapping the GPU; canonicalization, Morgan bits, MIST and statistics under .5 s.
  About 11 s a molecule: 30 min if only the 162 visible-test molecules without a recovered solution are open,
  75 min if all 400 are; the version 3 notebook took 25 min. Within the 9-hour limit either way.

## Version 5: database memberships (2026-11-14)

`scripts/adhoc/probe_database_priors.py` (same overlay and caches as version 4, CPU, about 5 minutes), output
`outputs/experiments/database-members/priors-512-b3/`. ChEBI, LIPID MAPS and PubChemLite structures mapped to metric
keys by `scripts/tools/build_database_members.py` (`data/prepared/database-members-v1`, 574,565 keys). Features of
the open-regime union logit: one membership flag per database and the log PubChemLite annotation-type count. Same
990 molecules, rows, folds and board weighting as version 4.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|
| Version 4 | .391 | .742 | .567 | .095 | .485 |
| + ChEBI, LIPID MAPS, PubChemLite flags | .399 | .742 | .591 | .097 | .480 |
| + PubChemLite flag and annotations | .402 | .761 | .588 | .097 | .484 |
| + all three flags and annotations | .404 | .761 | .593 | .097 | .483 |
| **+ ChEBI and PubChemLite flags and annotations** | **.402** | .761 | .587 | .097 | **.487** |

- **Membership is a strong prior on these molecules**: in the open union, 33.5% of truths are PubChemLite members
  against 1.5% of candidates, and 26.7% ChEBI against 0.5%. The union's own database prior drops to about zero
  weight once memberships are in.
- **Shipped: ChEBI + PubChemLite** (+1.1 board-like over version 4). The four-feature variant is within .002
  (noise) and gives LIPID MAPS a weight of −3.3, which would push lipids down on a natural-product test set.
  Weights, all rows: chebi 1.43, pubchemlite .20, annotations 1.42; the rest as `rerank.json`.
- Truth membership on all 2,026 rows: ChEBI 618, LIPID MAPS 108, PubChemLite 724, any 842. Member keys absent from
  the pool, retrieval rows and labelled structures: ChEBI 12,605, LIPID MAPS 5,669, PubChemLite 44,570. They were
  not added as candidates, because validation cannot measure that: every validation truth is labelled.
- Inference: `ForwardReranker` loads `members.parquet` (ChEBI or PubChemLite members, 5 MB) from the GLACIER folder
  and appends the three columns to the union inputs. Built by `build_glacier_dataset.py --members` (rule 5) into
  `outputs/kaggle/glacier-rerank-v5/dataset`. A one-molecule CPU check with the gate forced to 1.01 produced a valid
  submission.

## Version 5 on the joint model's de novo list (2026-11-15)

`scripts/adhoc/probe_joint_v5_rerank.py`, run in the Kaggle CPU kernel `claverru/casmi-joint-v5-refit-cpu` (staging
`outputs/kaggle/joint-v5-refit`, report `result/joint-v5/report.json`). It takes the open-regime union of
`modular-pipeline/joint-novo/v4-64` (version 4 refitted on the joint model's 64-sample lists, gated scorer
included) and adds the version 5 memberships. It also tests one new union feature, `generated listed`: the table's
`novo_share × in_fingerprint`, nonzero when a generated structure is also in the fingerprint list's top 25. Same 990
molecules, folds and board weighting.

| Joint list, 64 samples, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|
| Version 4 (= `v4-64` "v3 + bet 4 + MIST") | .415 | .754 | .550 | .155 | .514 |
| + generated listed | .415 | .754 | .548 | .155 | .513 |
| **Version 5 (+ ChEBI, PubChemLite, annotations)** | **.426** | .754 | .566 | .166 | **.520** |
| Version 5 + generated listed | .427 | .754 | .570 | .166 | .520 |

- **Version 5 adds 1.0 board-like on top of the joint list** (.415 → .426), as it did on the submission's list
  (.391 → .402). The two gains stack.
- **`Generated listed` adds nothing**: −.001 on version 4 and +.001 on version 5. Its weight is −.65 on version 4
  and +.19 on version 5. The feature is very selective: nonzero for 22.8% of truths against 0.08% of candidates.
  But the scorer's score, which the union already uses, carries that signal. Closed.
- Weights, all rows, version 5: chebi 1.31, pubchemlite .42, annotations 1.26.
