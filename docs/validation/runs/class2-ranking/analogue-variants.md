# Analogue-search variants in the class-2 GBDT (2026-11-16)

Tests whether the public line's analogue settings add to the `gbdt_all` LightGBM open-regime scorer of the
[gradient-boosted class-2 ranker](gbdt-class2-ranker.md), whose top inputs by gain are analogue terms (shifted
library z, strong analogue z and rank, best analogue). Public settings from the
[channel audit](../../../research/review/2026-11-15-channel-audit.md) row "Analogue propagation". Nothing submitted.

## Setup

- **Our search.** GPU analogue search (`outputs/kaggle/speedup-e2e/overlay/enveda_casmi/inference/analogues.py`,
  numerically equivalent to the bundle's CPU copy): ±200 Da, direct or precursor-shifted entropy, 0.01 Da, power 3,
  top 80 structures. The reference store is already **one spectrum per structure and polarity** (timsTOF first, then
  most peaks; 368,871 spectra for 273,602 structures in `gate-512-b3-gated-full/analogues`), and each query spectrum
  is matched only against references of its own polarity. So the task's "every spectrum" baseline does not exist:
  variant (b) differs from ours by dropping polarity, the public line's "all" set.
- **Variants** (parameters `depth`, `per_structure` in
  `outputs/experiments/analogue-variants/code/enveda_casmi/inference/analogues.py`):
  - `depth-200`: top 200 analogue structures instead of 80.
  - `single-reference`: one reference per structure across polarities (timsTOF first, then most peaks), and every
    query spectrum matched against every reference regardless of polarity.
  - `single-reference-depth-200`: both.
- **Rebuild.** Driver `outputs/experiments/analogue-variants/code/variants.py`. Stage `search` reruns the analogue
  search for validation (bank + validation store, own group masked, `probe-analogue-tables-512-b3` config), mined
  (truth structure out of the store), E180 and visible rows. Stage `features` recomputes the ten table analogue
  columns (`analogue_*`, `analogue_*_foreign`) and the two analogue extras (`analogue_sharp`, `library_shifted`) with
  the extras stage's candidate bits (fragment cache of `gbdt-class2`, labelled structures from the store) and swaps
  them into `gbdt-class2`'s plain and pool tables; nothing else changes. Stages `scorer`, `union` and `final` run the
  probe's own code (arms `s15`, `gbdt_all`; GLACIER statistics, members and MIST from `gbdt-class2`, no fill).
- **Reproduction check** (20 molecules a source, current settings): analogue ids identical on 79 of 80 molecules,
  similarities to 1e-15; recomputed columns equal the tables' to 6e-8 on validation, mined and E180; one visible
  molecule differs by up to .0014 (its stored search predates the current store).
- **Judged** paired against `gbdt-class2`'s `gbdt_all` final order (version 5 union over the top 25 plus the leader
  formula's members, pool-row-fitted union), molecule-bootstrap SE as the probe.
- **Control.** The probe rerun on `gbdt-class2`'s own tables through the same driver (`control/`) reproduces the
  shipped `gbdt_all` final order exactly on every row (gap +0.0 ± 0.0), so the variant gaps are the analogue swap alone.

## Result: final order (2026-11-16 12:49)

Paired against the current `gbdt_all` final order, points ± molecule-bootstrap SE; `pool` is the decision world.
Report: `outputs/experiments/analogue-variants/compare-report.json`.

| Row | gbdt_all | depth-200 | single-reference | single-reference-depth-200 |
|---|---|---|---|---|
| pool: validation class 2, 80% COCONUT ↑ | 0.665 | +0.5 ± 0.6 | +0.2 ± 0.5 | +0.6 ± 0.5 |
| pool: validation class 2, novel ↑ | 0.577 | +0.4 ± 0.5 | -0.0 ± 0.5 | +0.2 ± 0.5 |
| pool: validation class 2, novel undocumented COCONUT ↑ | 0.413 | +1.8 ± 3.1 | +1.1 ± 1.0 | +1.4 ± 3.1 |
| pool: mined held out ↑ | 0.700 | +0.0 ± 0.4 | +0.4 ± 0.3 | +0.3 ± 0.5 |
| pool: mined held out, novel ↑ | 0.690 | +0.3 ± 0.6 | +0.2 ± 0.4 | -0.1 ± 0.8 |
| plain: validation class 2, 80% COCONUT ↑ | 0.714 | -1.4 ± 0.6 | -1.1 ± 0.5 | -1.5 ± 0.6 |
| plain: mined held out, novel ↑ | 0.726 | -0.3 ± 0.7 | -1.0 ± 0.8 | -1.0 ± 0.7 |
| validation class 1, novel ↑ | 0.754 | +0.0 | +0.0 | +0.0 |
| validation class 3, novel ↑ | 0.166 | +0.4 ± 0.2 | -0.0 ± 0.2 | +0.2 ± 0.2 |
| E180 class 2 ↑ | 0.188 | -0.0 ± 0.1 | -0.0 ± 0.1 | -0.0 ± 0.1 |
| visible test ↑ | 1.000 | +0.0 | +0.0 | +0.0 |

- **No go on all three.** Pool-row gains are +0.0 to +0.6 points, within one SE; plain-world truths lose 1-1.5
  points; guards unchanged. None is worth several points on hidden-like class 2.
- **Why depth does nothing.** The top 80 are unchanged (Jaccard 1.00); analogues 81-200 sit at similarity about .45
  (sim³ about .12), so the sim³-weighted terms barely move and only the unweighted best Tanimoto can change.
- **Why one reference per structure does nothing.** It replaces about 40% of the top 80 (Jaccard .53-.62) and lowers
  the top similarity by .015-.03, but the GBDT reads the same ranking from it: the polarity-matched store already
  carries the signal.
- **Verdict.** The analogue search settings are not where the public gap lies; keep ±200 Da, top 80, one reference
  per structure and polarity, polarity-matched. Not tried: the public line's extra polarity copies as added features
  (all-set terms next to the polarity-matched ones).

## Files

`outputs/experiments/analogue-variants/`: `code/` (bundle code copy with the parameterized GPU `analogues.py` and
`variants.py`), per-variant `analogues-<source>.parquet`, `analogue-columns.parquet`, `table-*.parquet`, scores,
unions and `final-rows-*.parquet` (about 1.2-1.4 GB a variant, deletable), chain scripts and logs. Search on the 3090:
about 9 minutes a variant (validation 2.3, mined 4.4, E180 2.1 minutes); CPU stages about 4 minutes a variant.
