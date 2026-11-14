# Failure analysis, 2026-11-12

Where the `ft-512-a2` pipeline loses board-like MRR@25 on its own clean fold-0 hold-out, by class, by molecule
property and by mechanism, with the fixes measured on CPU where the tables allow it.

Data: `probe-candidate-tables-512` (545,944 candidates, 4,257 molecule × class rows), its rows
(`probe-spectral-dedup-512`), `fit-scorer-512`, `ft-512-a2` epoch 4 and the `eval-gate-512` timsTOF submission.
Probe: [`scripts/adhoc/probe_failure_analysis.py`](../../../scripts/adhoc/probe_failure_analysis.py), which refits the
scorer 5-fold by structure exactly as `fit_candidate_scorer.py` (it reproduces board-like .3162 and the class means to
the digit) and keeps every out-of-fold score. Outputs: `outputs/training/probe-failure-analysis-512*/`
(`outcomes.parquet` per row, `scores.parquet` per candidate). Board-like rows: 102 class 1, 334 class 2, 911
class 3. Code revision `2227ec1` plus the new probe.

## Ranked causes

Points are board-like MRR lost (class weight × lost reciprocal rank ÷ class rows) under realistic de novo priors
(cause 3), current scorer, total loss .708. Paired gains are bootstrapped over structures (95% interval).

| # | Cause | Class | Board rows affected | Board-like lost ↓ | Evidence | Fix | Cost | Value |
|---|---|---|---|---|---|---|---|---|
| 1 | De novo does not generate the truth, collapsing with size | 3 | 778 of 911 | **.389** | Recall 71% at ≤ 10 heavy atoms, 21% at 16-20, 6% at 21-25, 1% at 26-30, 0 above (333 rows, 37%); formula head right for 93% | Decoder work on 20-30 heavy atoms; no ranking fix exists | Training | +.0012 per point of class-3 recall |
| 2 | Same-formula isomers outrank a listed truth | 2, 1, 3 | 154 / 35 / 108 | **.209** (.115 / .051 / .043) | 87% (class 1, 2) and 99% (class 3) of the candidates above the truth have its formula; the scorer copies the pre-ranker order | Row-relative features (measured); forward model for isomers ([data audit #4](2026-11-12-data-audit.md#ranked-findings)) | `ranking.py` feature change + refit, CPU | **+.008** [.003, .013] measured |
| 3 | Simulation leak: de novo truths carry their labelled database priors | 3 (metric) | 470 truth candidates | board-like overstated by **.024**; .005 real | 75% of de novo-only truths have a CID, against .014% of other de novo-only candidates | Unknown priors for answers listed only by de novo in `probe_candidate_tables.py`; refit | Probe edit, table rebuild or post-process | **+.005** [.000, .010], and a calibrated metric |
| 4 | Scorer fitted to the documented, non-novel majority | 1, 2 | 436 | part of 2 and 5 | Board rows ×10 in the fit: class 1 .681 → .747, class 2 .380 → .396, class 3 .051 → .044 | `fit_candidate_scorer.py` weights board-like rows ×10, class totals kept | CPU seconds; check timsTOF and visible test by real inference | **+.016** [.007, .027]; with #2 **+.022** [.012, .034] |
| 5 | Undocumented class-2 truths fall out of the pre-ranker's top 100 | 2 | 53 + 38 below 25 | .052 + .037 | Recall@100 .838 against .97-.99 for documented truths; 70% of misses have ≤ 3 PubChem substances | None cheap: depth 250 recovers 38% of misses but board-like −.003; NP priors ([data audit #2](2026-11-12-data-audit.md#ranked-findings)) | Pre-ranker refit, GPU probe | +0 to +.005 |
| 6 | De novo truth ranked under database isomers | 3 | 120 listed, not first | .049 | Truth de novo #1 in 40 rows: reciprocal .65 against 1.0 by count alone | Class-3 cue (de novo candidate absent from the pool) | Pool key lookup at inference | ≤ +.010 (ceiling) |
| 7 | Charged and glycoside truths | 3 | 32 + 54 (inside #1) | .016 + .027 | Charged: 0 recall at median 23 atoms (others 16%); glycosides 2%, median 30 atoms (size-driven) | Charges in the decoder; retrieval side is [data audit #1](2026-11-12-data-audit.md#ranked-findings) | Training | < +.002 |

Ruled out: the ±10 ppm window (truth inside for 1.000), the de novo formula head, adduct mix, pre-ranker depth,
the `articles` feature (dropping it: −.002) and the timsTOF domain for class 2 (all class-2 timsTOF rows .68-.90
against .64).

## Decomposition

| Class (board rows) | First | Top 25, not first | Listed, below 25 | In no list | Class MRR ↑ |
|---|---|---|---|---|---|
| 1 (102) | 59 | 35 rows, .051 | 8 rows, .017 | 0 | .691 |
| 2 (334) | 89 | 154 rows, .115 | 38 rows, .037 | 53 rows, .052 (fingerprint list) | .375 |
| 3 (911), as simulated | 53 | 80 rows, .024 | 0 | 778 rows, .389 (de novo) | .093 |
| 3 (911), realistic priors | 13 | 108 rows, .043 | 12 rows, .006 | 778 rows, .389 (de novo) | .039 |

Board-like: .316 as simulated, **.292 realistic**, against .293 and .295 on the public board. Class 1 always has the
truth in its spectral list (de-duplicated simulation); class 2 has it in the fingerprint list for 84%, class 3 in the
de novo list for 14.6%.

## 1. De novo recall by size

Class 3, board rows, scorer with realistic priors refitted (`-leak-fixed`):

| Heavy atoms | Rows | De novo recall ↑ | MRR ↑ | Board-like lost |
|---|---|---|---|---|
| ≤ 10 | 62 | .710 | .245 | .023 |
| 11-15 | 106 | .311 | .088 | .048 |
| 16-20 | 171 | .211 | .088 | .078 |
| 21-25 | 239 | .063 | .021 | .117 |
| 26-30 | 174 | .011 | .011 | .086 |
| > 30 | 159 | 0 | 0 | .079 |

- Ring count tracks it (0 rings .55, 3 rings .06, ≥ 5 rings 0); nearest training similarity too (≤ .5: 1/64 found).
- Formula is not the bottleneck: top-1 formula right for 206 of 222 class-3 board molecules with epoch metrics, and
  their recall is no higher (.136) than the rest.
- timsTOF molecules are lower within each size bin (21-25 atoms: .045 against .070; 163 rows), consistent but small.
- Implication for the hidden test (natural products, median 348 Da, about 25 heavy atoms): half its class 3 sits
  where recall is under 2%; expect class 3 near .02-.04 on the board.

## 2. Isomer ordering

- In class 2 the final rank follows the pre-ranker: truths at pre-ranker #1 come first 96% of the time, at #2-3 2%,
  at #4-10 2%. `fingerprint_reciprocal` is the largest gap between the winner and the truth (+1.10 standardised score,
  winner ahead in 92% of rows), then `articles` (+.52) and `substances` (+.26); the winner is documented in 56% of
  failed class-2 rows. Fragmentation (`explained`) favours the truth (−.28).
- Without `fingerprint_reciprocal` class 2 drops .375 → .282: the rank carries information the linear scorer cannot
  rebuild from raw cosine and Bernoulli values, which vary across molecules. Adding each row's gap to its best value
  for `cosine`, `bernoulli`, `on_bit_log_p`, `explained`, `formula_density`, `tanimoto_top_bits` and
  `spectral_neighbour_tanimoto` gives +.008 [.003, .013] (class 1 .701, class 2 .392, class 3 .050).
- The timsTOF set through real inference (`eval-gate-512`, .926) shows the same at test conditions: 18 of its 20
  failures are at rank 2-4 behind a same-formula isomer (bile acids, isoflavone and anthraquinone regio-isomers,
  iridoid glycosides); the other two are small acids under 135 Da in no list. By group: `enveda-np-examples` .903,
  plant .929 and 1.000, plasma .945 and .885.

## 3. The de novo prior leak

`probe_candidate_tables.py` builds generated candidates with `StructureSources.generated`, which looks the key up in
the labelled structures. Simulated truths are always labelled, so a generated class-3 truth gets its real CID,
substances, COCONUT flag and articles; at inference a class-3 truth is in no database and gets the unknown values
(`MISSING_CID`, zeros). Generated non-truths almost never match a labelled structure, so the priors mark the truth.

| Scorer, board-like ↑ | Class 1 | Class 2 | Class 3 | Board-like |
|---|---|---|---|---|
| current, priors as simulated | .691 | .375 | .093 | .316 |
| current, realistic priors at evaluation (`-leak-eval`) | .691 | .375 | .039 | .292 |
| refitted with realistic priors (`-leak-fixed`) | .681 | .380 | .051 | .297 |
| refitted, no prior features | .677 | .395 | .057 | .303 |

The leak also explains part of the gap between earlier board-like predictions (.316-.335) and the board (.293,
.295). Fix it in the table probe (answers listed only by de novo get the unknown priors) before any further scorer
decision; `--novo-truth-priors hidden` applies it to existing tables.

## 4. Fit weighting

The fit weights every simulated row equally within its class, so 83% of the class-2 weight sits on documented or
non-novel truths. Weighting the board-like rows ×10 (each class's total kept, `--board-weight 10`):

| Realistic priors | Class 1 | Class 2 | Class 3 | Board-like | vs refit |
|---|---|---|---|---|---|
| refit | .681 | .380 | .051 | .297 | — |
| board rows ×10 | .747 | .396 | .044 | .313 | +.016 [.007, .027] |
| board rows only | .772 | .400 | .039 | .318 | +.021 |
| ×10 + row-relative features | .752 | .417 | .039 | **.319** | **+.022** [.012, .034] |
| novel rows ×10 (documented class 2 kept) | .721 | .384 | .035 | .299 | +.003 |

- The gain needs the undocumented class-2 rows: weighting all novel rows does nothing.
- Class 1 is 102 rows; its +.07 is about seven reciprocal ranks and moves by ±.03 between neighbouring fits.
- Class 3 loses .007-.012: the fit trades de novo candidates for database ones. Check the timsTOF set and the visible
  test through real inference before adopting; the timsTOF set leans on the priors (−.024 without them).

## 5. Class-2 recall

| Board class-2 truths | Rows | In fingerprint top 100 ↑ | MRR ↑ |
|---|---|---|---|
| ≤ 3 PubChem substances | 124 | .694 | .280 |
| > 3 substances | 210 | .924 | .431 |
| all board | 334 | .838 | .375 |
| documented or not novel | 1,687 | .97-.99 | .69-.73 |

- Misses have median 1 substance and 6% COCONUT, against 11 and 25% for listed board truths.
- Within the listed 100 the priors still help board truths (pre-ranker prior part 1.71 against 1.25 for other
  listed candidates; ranking those 100 by bits and mass alone moves the truth from 12.2 to 17.8 on average), so
  dropping them is not the fix.
- Depth: on the `s3` tables (`probe-candidate-tables-s3-prerank` against `-prerank250`), board recall .810 → .883 at
  depth 250, but board-like .301 → .299: the recovered truths rank too low to score.

## 6. Class 1

- The truth is the spectral leader in 80 of 102 rows; those come first 70% of the time (reciprocal .79). In the other
  22, rank 2-12, reciprocal .30.
- The winner is the fingerprint list's #1, an isomer in 87% of cases, ahead on `fingerprint_reciprocal` and
  `articles`. The leader's cosine does not separate the classes: class-3 rows have a non-truth leader above .95 in 79
  of 807 rows with a list, so a hard cosine rule would cost class 3.
- Weighting board rows (section 4) recovers most of it (.681 → .747); MassBank (.552) and RIKEN (.635) are lowest.

## Reproduce

```bash
POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 nice -n 19 uv run --locked python -m scripts.adhoc.probe_failure_analysis \
  --tables outputs/training/probe-candidate-tables-512/tables.parquet \
  --rows outputs/training/probe-spectral-dedup-512/rows.parquet \
  --structures data/prepared/structures-v2-8b38dd6ea23b --spectra data/prepared/spectra-v3-9f0d26c510ae \
  --priors data/prepared/retrieval-v1-62af54aa18f0/labelled \
  --validation outputs/training/ft-512-a2/fold-0/validation/epoch-4.parquet \
  --output outputs/training/probe-failure-analysis-512-leak-fixed-rel-bw10 \
  --novo-truth-priors hidden --board-weight 10 \
  --relative '["cosine","bernoulli","on_bit_log_p","explained","formula_density","tanimoto_top_bits","spectral_neighbour_tanimoto"]'
```

About 20 s per fit on 4 threads. Folds and seed are those of `fit_candidate_scorer.py` (5 folds by structure, seed
0). The timsTOF per-molecule ranks are in `outputs/training/probe-failure-analysis-512/timstof_ranks.parquet`.
