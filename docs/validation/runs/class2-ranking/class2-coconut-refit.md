# Class-2 COCONUT refit (2026-11-15)

Item 1 of the [channel audit](../../../research/review/2026-11-15-channel-audit.md#ranked-plan). Our class-2 rankers are fitted
on validation rows whose truths are 78% non-COCONUT; the hidden class 2 is about 80% COCONUT
([gap to the top](../../../research/review/2026-11-15-gap-to-top.md#verdict),
[COCONUT split](../../../research/review/2026-11-12-gap-to-top.md#class-2-by-coconut-membership)). We mine COCONUT-truth
class-2 candidate tables the way inference builds them, then refit the gated scorer and the version 5 union logit
with class 2 weighted 80% COCONUT. No dataset is built and nothing is submitted.

| Step | State |
|---|---|
| Molecules and test-format spectra (`select`) | done |
| Encoder outputs, spectral and fingerprint lists, analogues, tables (CPU) | mined done (4,154 molecules, 444,523 candidates, truth listed in 98.1%); E180 and visible running |
| Gated scorer refit (CPU, `refit_coconut_class2.py --stage scorer`) | done, [scorer level](#scorer-level-result) |
| GLACIER on heads and same-formula unions, MIST, memberships (GPU queue job `93c7a3`, 02:28-03:50) | done: 162k head pairs in 4.5 min, 1.0M member names decoded (13 min), 1.89M union pairs in 46 min |
| Union logit refit and comparison (CPU, `--stage fit`, under 1 min, 4.1 GB) | done, [result](#result-with-glacier-and-the-union) |
| Weights for a GLACIER folder | `outputs/experiments/class2-coconut/weights/submission-15/` |

## Design

- **Molecules.** The 19,487 fold-0 training structures of `probe-isomer-negatives-20k` are the only training
  molecules both the GLACIER fine-tune (`glacier-finetune-all-adducts-tail`) and the MIST fine-tune
  (`finetune-all-adducts`) held out, so GLACIER and MIST read them out of sample. 4,157 of their 20,000
  (structure, library) molecules have a COCONUT truth and a test-adduct spectrum: 3,763 structures, 46,671 spectra
  (`outputs/experiments/class2-coconut/queries/`). 12% of the structures (452, 512 molecules) are held out and never
  fitted, drawn at seed 0. Novel = nearest other labelled structure below Tanimoto .7; documented = a PubMed
  article. Fitting molecules: 3,645 (1,469 novel, 280 novel undocumented); held out: 512 (188 novel, 27 novel
  undocumented). Only 136 have timsTOF spectra; the libraries are GNPS, RIKEN, MoNA, Pluskal, MS-DIAL, MassBank.
- **The encoder saw them.** `ft-512-b3` trained on these molecules (its validation held out 2,048 others), so its
  bits over-trust them, as in the [4a audit](../../../research/encoder/stage4-4a-audit.md). GLACIER and MIST do not.
- **Class 2 at inference.** `scripts/adhoc/mine_coconut_class2.py` runs the code of
  `inference/pipeline.py` from the GLACIER v8 overlay on the gated bundle `gate-512-b3-gated-full` (its `model.pt`
  memory, full bank). Inputs are the molecules' raw `train.parquet` rows written as a `test.parquet`. The truth's
  own structure is excluded in three places: the encoder's kNN prior (`spectrum_structures` = the truth, which
  `EmbeddingMemory.search` masks), the spectral list (top 26, truth dropped) and the analogue store. It stays in the
  fingerprint list and the same-formula pool. There is no de novo list (the joint sampler needs the GPU), so the
  mined rows' de novo features are zero. CPU in bf16, results within rounding of the fp16 path. Code copy:
  `outputs/experiments/class2-coconut/code` (bundle code plus the v8 overlay).
- **Guards built the same way, no exclusion:** the E180 replay (`data/prepared/e180-replay`, 1,954 molecules)
  and the visible test (`visible-test-corrected`, 238 molecules with solutions). Neither has a de novo list here,
  so read them as paired old-against-new comparisons, not against the board or earlier E180 numbers.
- **Weights.** Old: the shipped recipe (class prior .22/.325/.455, board rows ×10, validation rows only). New: the
  same with mined fitting rows added; within class 2 the COCONUT rows carry 80% of the class weight and the rest
  20%, with each class's total kept. The union logit gets the same split, with each class's total kept at its
  validation value. Validation folds are those of the v4-64 refit; mined structures get their own five folds.
- **Union sampling.** For mined fitting rows the same-formula members (cap 2,000 by prior) are sampled: the truth
  plus 150 others, each sampled negative carrying an offset of log(others / sampled) in the logit (a sampled-softmax
  estimate of the full union). Held-out, validation, E180 and visible rows get the full union.

## Commands

Everything runs from the repository root with `PYTHONPATH=outputs/experiments/class2-coconut/code:.`,
`CUDA_VISIBLE_DEVICES=`, 4 threads, `nice -n 19`.

- `scripts.adhoc.mine_coconut_class2 --stage select --output outputs/experiments/class2-coconut/queries`, about
  25 s.
- `outputs/experiments/class2-coconut/chain-tables.sh` then `chain-tables-3.sh`: for the mined molecules
  (`--queries .../queries`), the E180 replay and the visible test (`--no-exclude`), stages `encode` (6 min for 4,157
  molecules, 1.5 GB private plus the 3 GB `model.pt` mmap), `lists` (pool search, 5-9 min, 5 GB), `analogues` (in
  two processes with `--part/--parts`, 47 min for the mined molecules, 31 min for E180; the inference fork pool spun
  without progress here), `tables` (pool decoding and fragments, 2 workers, 42 min mined); each stage waits for 14
  GB available.
- `scripts.adhoc.refit_coconut_class2 --stage scorer`: arms `old` (the v4-64 cross-validated scores and the
  shipped scorer of `glacier-rerank-v8`), `pooled` (mined rows added, old weighting) and `new` (80% COCONUT);
  writes `scores.parquet`, `scorer-{pooled,new}.json`, `scorer-report.json`.
- `--stage union-features` (named `glacier` until 2026-11-17) (GPU queue job `glacier-job.sh`, queued as `93c7a3`; inputs must exist before queueing): heads, GLACIER statistics (seeded from the v4-64 caches,
  resumable from `glacier-computed.parquet`), leaders with the shipped version 3 weights, same-formula members
  (cache `v4-64/wide/members-2000.parquet` or `FormulaPool` ranking), MIST and memberships; writes
  `union-{old,new}.parquet`.
- `--stage fit` (`fit-after-gpu.sh`): union logit 5-fold and all-row fits, `report.json`, `rows.parquet`,
  `weights/<variant>/`. The `new, old matched` table and `weights/submission-15/` were built from `rows.parquet`,
  `scorer-new.json` and the GLACIER v8 files by a short script (matched rows take `old`'s rank, open rows `new`'s).

## Scorer-level result

Gated scorer order only (no GLACIER, no union), MRR@25. Validation: the 990 molecules outside MassSpecGym train
(2,026 rows), 5-fold by structure as v4-64; mined held out: 512 molecules never fitted, scored by the all-row fit.
Arms: `old` = the shipped recipe (v4-64 cross-validated scores; the GLACIER v8 scorer elsewhere); `pooled` =
validation + mined fitting rows, old weighting; `new` = validation + mined, class 2 80% COCONUT; `reweighted` =
validation rows only, class 2 80% COCONUT; `*_open` = the old matched-regime scorer with that arm's open-regime
scorer.

| MRR@25 | old | pooled | new | reweighted | new_open | reweighted_open |
|---|---|---|---|---|---|---|
| validation board-like (.22/.325/.455) ↑ | **.384** | .360 | .350 | .358 | .352 | .358 |
| validation COCONUT metric (.17/.45/.38) ↑ | .354 | .342 | .358 | **.371** | .359 | **.371** |
| class 1, novel (26) ↑ | .754 | .725 | .719 | **.757** | .729 | .754 |
| class 3, novel (470) ↑ | .147 | .158 | .159 | .156 | .159 | .156 |
| class 2, COCONUT (322) ↑ | .695 | .710 | .721 | **.724** | .714 | .718 |
| class 2, novel COCONUT (137) ↑ | .604 | .621 | .621 | **.637** | .616 | .630 |
| class 2, novel undocumented COCONUT (30) ↑ | .378 | .354 | .390 | **.407** | .389 | .407 |
| class 2, not COCONUT (1,042) ↑ | **.655** | .602 | .578 | .577 | .580 | .579 |
| mined held out, class 2 (512) ↑ | .727 | **.760** | .758 | .751 | .744 | .738 |
| mined held out, novel (188) ↑ | .676 | **.706** | .698 | .699 | .694 | .693 |
| mined held out, novel undocumented (27) ↑ | .532 | .607 | **.616** | .605 | .616 | .586 |

Bootstrap sd (by structure) of the mined held-out gap to `old`: .005-.006.

Guards, same scorer order (lists without de novo candidates, so not comparable with the board or other E180
numbers): visible test 1.000 for every arm (238 molecules). E180 replay class 2 (1,894 synthetic, undocumented,
non-COCONUT truths): old .168, pooled .164, new .160, reweighted .160 (class 3: 0 everywhere; the truth is in the
lists for 513 of 1,954 molecules).

- **Reweighting class 2 to 80% COCONUT moves the scorer as intended.** On validation alone it gains +2.9 on COCONUT
  truths, +3.3 on novel COCONUT truths and +2.4 on the 512 held-out mined COCONUT molecules it never saw, with class 1
  unchanged. It costs 7.8 on non-COCONUT truths, which is why the old board-like metric (78% non-COCONUT class 2)
  drops 2.6 and the COCONUT metric rises 1.7.
- **The mined rows add nothing on honest rows.** With them (`new`) the held-out mined rows gain another .7, but
  validation COCONUT truths do not (.721 against .724), and novel class 1 loses 3.5, also with the old matched-regime
  scorer kept (`new_open` .729). Training molecules carry the encoder's over-trust: the truth is the top
  candidate by bit cosine for 32.6% of mined rows against 26.2% of validation COCONUT class-2 rows (top 5: 63.7%
  against 52.9%; open regime 67.6% against 68.5%, so the regimes match). A scorer fitted on them learns to trust the
  bits more, which pays on rows with the same bias and not on held-out molecules.
- The union stage (GLACIER, same-formula pool, MIST, memberships) runs the `old`, `reweighted` and `new` scorers.

## Result with GLACIER and the union

Final order of the inference: matched regime in scorer order; open regime with a listed adduct reranked by the
version 3 leader (shipped weights) and the version 5 union logit over the top 25 plus the leader's same-formula
members. Same rows and folds as above; union logit 5-fold by structure. `old` reproduces the v4-64 version 5 refit
exactly (board-like .4258 against .4257, COCONUT metric .4079 against .4079, same weights). Variants: `new` = new
gated scorer and union logit, both fitted on validation + mined rows with class 2 80% COCONUT; `new | old matched`
= the same with the shipped matched-regime scorer, so the matched regime is unchanged; `reweighted, mined union` =
scorer reweighted on validation rows only, union with mined rows.

| MRR@25 | old | new | **new, old matched** | reweighted, mined union | old scorer, reweighted union |
|---|---|---|---|---|---|
| validation board-like (.22/.325/.455) ↑ | **.426** | .410 | .413 | .408 | .415 |
| validation COCONUT metric (.17/.45/.38) ↑ | .408 | .414 | **.415** | .406 | .394 |
| class 1, novel (26) ↑ | .754 | .744 | .754 | .757 | .754 |
| class 3, novel (470) ↑ | .166 | .174 | .174 | .171 | .157 |
| class 2, COCONUT (322) ↑ | .723 | **.748** | .740 | .746 | .724 |
| class 2, novel COCONUT (137) ↑ | .666 | .670 | .665 | .671 | .669 |
| class 2, novel undocumented COCONUT (30) ↑ | .481 | **.492** | .491 | .472 | .457 |
| class 2, not COCONUT (1,042) ↑ | **.704** | .672 | .675 | .671 | .691 |
| mined held out, class 2 (512) ↑ | .742 | **.782** | .768 | .781 | .744 |
| mined held out, novel (188) ↑ | .729 | .751 | .747 | .753 | .732 |
| mined held out, open with GLACIER adducts (319) ↑ | .860 | .896 | .896 | .900 | .863 |
| E180 replay, class 2 (1,894) ↑ | **.191** | .189 | .189 | .189 | .189 |
| visible test (238) ↑ | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Bootstrap sd of the gap to `old` for `new, old matched`: board-like .004, COCONUT metric .006, mined held out .005,
E180 .002. `new` changes 7 of 46 validation class-1 rows and 108 matched-regime rows; `new, old matched` changes 1
class-1 row (open regime) and no matched-regime row.

- **The audit's bar is met by `new, old matched`:** +2.6 on the 512 held-out COCONUT molecules (bar +2.0), visible
  test 1.000. On the honest validation rows the gain is smaller: COCONUT truths +1.7, novel undocumented COCONUT
  truths +1.0, COCONUT metric +.7 (sd .6). Non-COCONUT truths lose 2.9, and the old board-like metric, 78%
  non-COCONUT in class 2, loses 1.3. E180 (synthetic non-COCONUT truths) is flat (−.2, sd .2).
- **Expected board effect [est.]:** at 80% COCONUT class 2, +.8 × 1.7 to 2.6 − .2 × 2.9 = +.8 to +1.5 on class 2,
  ×.45 = +.004 to +.007, plus class 3 +.8 × .38 = +.003: about +.005 to +.010. At a 50/50 class 2 the class-2 part
  is −.003 to +.000. One board molecule is .004, so a single submission reads it only if it lands at the top of
  that range.
- **Reweighting alone does most of it in the scorer, the mined rows matter in the union.** The scorer reweighted on
  validation only reaches the same validation COCONUT gain; adding mined rows to the union fit is what lifts the
  COCONUT metric from .399 to .414 (their GLACIER and MIST statistics are honest).
- **Weights, all rows** (version 5 union, `new`): score .607, unscored .065, prior .053, entropy 10.20, cosine 2.19,
  predicted matched 1.71, measured explained .77, strong absent −2.35, MIST cosine −.67, blend cosine 2.96, ChEBI
  1.28, PubChemLite .36, annotations .42. Against `old`: the unscored flag drops from 1.98 to .07 and the MIST
  weight moves to the blend.

### Files for a GLACIER folder

`outputs/experiments/class2-coconut/weights/submission-15/`: `scorer.json` (matched regime of the GLACIER v8
`scorer.json`, open regime of `scorer-new.json`; checked to reproduce both parts' scores exactly), `rerank.json`
(GLACIER v8 `rerank.json` with the `new` union weights), `manifest.json` (hashes). They replace those two files of
`glacier-rerank-v8`; code and rule 5 stay, no rule change. Fitted on the 64-sample joint lists of submission 12;
an ICEBERG term (rule 6) would need its weight refitted on these rows.

### Limits

- The mined molecules are training molecules for `ft-512-b3`: bit over-trust inflates their absolute MRR and
  their gain; read the validation COCONUT rows as the honest check.
- No de novo list on mined, E180 and visible rows; the validation rows keep the joint 64-sample list.
- The version 3 leader weights are the shipped ones for every scorer; not refitted on the new scores.
