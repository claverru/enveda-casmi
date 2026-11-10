# Overnight review: rankless night, 2026-11-06/07

**Status, 2026-11-08.** Idea 1 (`dedup-massT`) was withdrawn when the decision metric moved to novel p̂; idea 4 ran as
`peaks-trust` and was rejected; ideas 2 and 3 and the instrumentation of section 6 were not built, apart from the
truth rate p̂. The infinite formula loss at step 9,019 (pattern 10) is unresolved ([rankless
night](../../ongoing/autoresearch/rankless-night.md)).

Analysis of 2026-11-07 from the [rankless night](../../ongoing/autoresearch/rankless-night.md) log, each run's
`fold-0/metrics/metrics.csv` and `fold-0/validation/epoch-N.parquet` (503 fold-0 molecules, 286 relatives with
nearest training Tanimoto ≥ .7, 217 novel; small < 20 atoms, medium 20-29, large ≥ 30), each run's `code/` diffed
against its parent's, and the [found bottleneck](found-bottleneck.md), [retrieval training](retrieval-training.md),
[head simplification](head-simplification.md) and [token-head contrast](token-head-contrast.md) notes. All values
are final epoch (epoch 4) unless an epoch is named. "n" is a molecule count. Scratch scripts: `val.py`, `mol.py`,
`mol2.py`, `train.py` in the session scratchpad.

## Short answer

- **Five changes won, and every win came from how retrieval is trained or aggregated, or from how weak tokens are
  weighted.** The chain is knngrad, distill, gate and dedup: 66 → 77 found (13.1% → 15.3%), precision .450 → .483.
- **Every extra gradient path into the strengths or the prior lost:** live strengths, the molecule-wide softmax
  with live scores, the warm memory and the learned query. Two of these broke at the same place, just after the
  epoch-2 memory refresh.
- **Any change that made retrieval heavier or sharper cost formula top-1:** retrieval weight .1 gave .883 and
  sharper targets .897, against .911.
- **Token statistics do not separate the runs.** Across the gate family, precision spans .478-.485, recall
  .681-.692 and false-token strength .259-.282 (focal2 aside), while found spans 67-77.
  - Focal2 roughly doubled false-token strength (.54) and found stayed level.
  - The probe's oracle needs true and false tokens to be separated within each molecule. A mean strength cannot
    show that.
- **Final found carries a large epoch-specific part.** Across 10 runs, the correlation between epoch-3 and epoch-4
  found is r = −.56, and 18-38 molecules flip between those two epochs within a run. Changes gain and lose mostly
  the same pool of borderline molecules.
- **dedup-conf is behind its parent at epoch 2:** 59 against 71 found, formula .893 against .913. dedup-soft has
  not started.
- **Next ideas,** each a clean change on gate-dedup:
  1. Mass-aware retrieval targets (merges gate-mass and gate-sharp, no parameters).
  2. One neighbour distribution per molecule (permol again, now that the prior's scores are detached).
  3. A wider deduplicated candidate pool (a sort-based dedup replaces the 256 × 256 mask).
  4. Per-bit trust in the prior.

## 1. Results

### Incumbent chain (final epoch)

| Metric | clean-fade2k3-e5 (old rank-loss champion) | hardrivals (incumbent 1) | knngrad (incumbent 2) | knngrad-distill (incumbent 3) | distill-gate (incumbent 4) | gate-dedup (current incumbent) |
|---|---|---|---|---|---|---|
| Found ↑ | 13.1% (66) | 13.3% (67) | 13.1% (66) | 13.7% (69) | 14.7% (74) | **15.3% (77)** |
| Bit precision ↑ | .450 | .421 | .466 | .479 | .481 | **.483** |
| Formula top-1 ↑ | .905 | **.922** | .915 | .907 | .911 | .913 |
| Valid ↑ | 95.0% | 94.2% | 95.3% | **95.4%** | 95.2% | 94.3% |
| Found on relatives (n of 286) ↑ | 44 | 48 | 46 | 53 | 50 | **58** |
| Found on novel (n of 217) ↑ | 22 | 19 | 20 | 16 | **24** | 19 |
| Bit recall ↑ | .641 | .602 | .665 | .684 | .685 | **.690** |
| Strength of true tokens ↑ | .644 | .622 | .658 | **.672** | **.672** | .637 |
| Strength of false tokens ↓ | .284 | .314 | .285 | .276 | .272 | **.259** |

### Branches off distill-gate (final epoch)

| Metric | distill-gate (parent) | gate-dedup (win) | gate-sharp (level) | gate-mass (level) | gate-focal2 (level) | gate-w01 (loss) | gate-only (loss) | gate-query (loss) | gate-count (loss) |
|---|---|---|---|---|---|---|---|---|---|
| Found ↑ | 14.7% (74) | **15.3% (77)** | 15.1% (76) | 14.9% (75) | 14.9% (75) | 13.9% (70) | 13.7% (69) | 13.5% (68) | 13.3% (67) |
| Bit precision ↑ | .481 | .483 | .480 | **.485** | .463 | .478 | .481 | .480 | .479 |
| Formula top-1 ↑ | .911 | .913 | .897 | **.915** | .907 | .883 | .901 | .907 | **.915** |
| Valid ↑ | **95.2%** | 94.3% | 94.5% | 93.8% | 95.1% | 94.6% | 94.5% | 94.3% | 94.7% |
| Relatives (n) ↑ | 50 | **58** | 49 | 52 | 53 | 47 | 50 | 47 | 46 |
| Novel (n) ↑ | 24 | 19 | **27** | 23 | 22 | 23 | 19 | 21 | 21 |
| Recall ↑ | .685 | .690 | .684 | **.692** | .658 | .681 | .685 | .684 | .685 |
| Strength false ↓ | .272 | **.259** | .274 | .276 | .542 | .275 | .271 | .282 | .273 |
| Molecules gained / lost against parent | | 21 / 18 | 19 / 17 | 18 / 17 | 18 / 17 | 12 / 16 | 15 / 20 | 14 / 20 | 11 / 18 |

### Branches off knngrad, and the runs in progress

| Metric | knngrad (parent) | knngrad-nohead (loss) | knngrad-live (loss) | knngrad-permol (loss, stopped at epoch 3) | knngrad-onepool (loss, stopped at epoch 1) | knngrad-warm (loss, stopped at epoch 1) |
|---|---|---|---|---|---|---|
| Found ↑ | 13.1% | 13.1% | 11.1% | 9.7% (knngrad at epoch 3: 11.5%) | 6.0% (knngrad at epoch 1: 7.2%) | 4.2% (7.2%) |
| Bit precision ↑ | .466 | .458 | .444 | .442 (.464) | .396 (.431) | .378 (.431) |
| Formula top-1 ↑ | .915 | .907 | .879 | .885 (.928) | .859 (.887) | .829 (.887) |
| Valid ↑ | 95.3% | 95.0% | 94.2% | 94.7% (94.9%) | 94.1% (93.6%) | 94.7% (93.6%) |

| Metric, epochs 0 / 1 / 2 | gate-dedup (parent) | dedup-conf (running) |
|---|---|---|
| Found ↑ | 2.2 / 9.5 / **14.1%** | **3.6** / 9.3 / 11.7% |
| Bit precision ↑ | **.405** / .459 / .476 | .399 / **.460** / **.478** |
| Formula top-1 ↑ | **.837** / .871 / **.913** | .831 / **.891** / .893 |
| Valid ↑ | 84.2 / 93.8 / 93.1% | **91.5** / **94.0** / **93.4%** |

At epoch 2, dedup-conf gains 10 molecules and loses 22 against dedup; relatives are 42 against 50 and novel 17
against 21. The calibrator's validation BCE on the chosen tokens is .62 / .65 / .45. The BCE of plain p on the same
tokens is not logged; its Jensen lower bound from the strength means is about .38, so there is no evidence yet that
the calibrator separates tokens better than p. dedup-soft has no output folder yet.

### Found by epoch (the epoch-3 peak and epoch-4 fall-back)

| Run | Epoch 0 | 1 | 2 | 3 | 4 | Epoch 3 → 4 gained / lost (n) |
|---|---|---|---|---|---|---|
| knngrad-distill | 3.6 | 9.7 | 12.5 | 13.5 | 13.7 | 19 / 18 |
| distill-gate | 3.0 | 10.9 | 13.1 | 13.1 | 14.7 | 21 / 13 |
| gate-dedup | 2.2 | 9.5 | 14.1 | 12.3 | 15.3 | 22 / 7 |
| gate-sharp | 2.2 | 10.7 | 11.7 | 11.9 | 15.1 | 27 / 11 |
| gate-focal2 | 4.2 | 9.5 | 11.1 | 12.9 | 14.9 | 24 / 14 |
| gate-mass | 2.2 | 10.3 | 11.7 | 15.3 | 14.9 | 15 / 17 |
| gate-w01 | 1.6 | 10.7 | 12.9 | 13.3 | 13.9 | 15 / 12 |
| gate-only | 3.4 | 10.3 | 11.7 | 13.9 | 13.7 | 18 / 19 |
| gate-query | 1.4 | 9.3 | 11.9 | 15.5 | 13.5 | 11 / 21 |
| gate-count | 3.0 | 9.5 | 11.9 | 14.3 | 13.3 | 12 / 17 |

From epoch 3 to epoch 4, precision changes by at most .003 in any run, yet found moves by −10 to +16 molecules.
Across these 10 runs, epoch-3 and epoch-4 found correlate at r = −.56 (epoch 2 to 3: r = −.35). A high epoch 3
predicts a lower epoch 4.

## 2. Verdicts and mechanisms

| Run (parent) | Verdict | Δ found (n) | Mechanism, from the evidence |
|---|---|---|---|
| norank (champion) | Loss | −28 | The rank loss was the only signal that structured the retrieval space (the precursor token through the mixer). Without it the kNN adds little. Precision is .398 and the encoder losses jump near the learning-rate peak |
| noknn (champion) | Loss | −33 | The neighbour prior and the formula votes are the encoder's main bit source: precision .378, formula .873 |
| contrast (norank) | Loss, broken | | The summed-logit contrast was about 40 times too large and drove the logits to extremes |
| contrast2 (norank) | Win over norank, loss on precision against the champion | +23 / −5 | Bounded cosine contrast on the token head. It restores found, and formula reaches .923. It damages the token head (BCE .0308 against .0273) |
| hardrivals (contrast2) | Win, incumbent 1 | +6 | Harder rivals put the contrast's weight on the bits that separate near-twins. Medium found 8.0% is the best of the band at precision .421, so it raised the discriminative bits, not the count of true bits |
| hardnear (hardrivals) | Loss | −10 | Near-formula rivals dilute the isomer rivals at the same precision (.422) |
| knngrad (hardrivals) | Win, incumbent 2 (a simplification) | −1 | One BCE through live neighbour scores trains the retrieval space. It replaces the rank, isomer, folds and contrast losses. Precision +.045, recall .602 → .665, false strength .314 → .285 |
| knngrad-nohead (knngrad) | Loss | 0 | Prior-only logits: precision −.008, formula −.008. The linear head carries bit information the neighbours lack |
| knngrad-onepool (knngrad) | Loss | −6 at epoch 1 | The formula head on the mean precursor token loses the mixer summary's formula information (formula .859 against .887 at epoch 1), and the bits suffer with it |
| knngrad-permol (knngrad) | Loss | −9 at epoch 3 | Level through epoch 2 (found 10.5% both, precision .455 against .453). Steps 7,000-7,400, just after the epoch-2 memory refresh: training fingerprint loss .029 → .039 against knngrad's .027, because one softmax per molecule concentrated the live-score gradient on a few spectra |
| knngrad-warm (knngrad) | Loss | −15 at epoch 1 | A memory filled by the untrained encoder gives the live query stale keys to chase. Training fingerprint loss rises from step 2,500 (.0376 → .0405 at 4,000-5,000) |
| knngrad-live (knngrad) | Loss | −10 | The decoder's gradient into the chosen tokens' logits outweighs the BCE. Same spike as permol at steps 7,000-7,400 (.031 → .039). False strength did not fall (.289); recall fell .665 → .636 |
| knngrad-distill (knngrad) | Win, incumbent 3 | +3 | The prior's scores are detached again, and a listwise Tanimoto target over the 256 fetched rows trains the query. This reaches rows the prior gives no weight to. Relatives 46 → 53, rare recall .477 → .507, false strength .285 → .276; novel 20 → 16 |
| distill-gate (distill) | Win, incumbent 4 | +5 | Multiplicative down-weighting of low-p tokens. The centre went to −.03, so the gate is a fixed monotone scale (.68 at p = .05, .96 at p = .28), not a silencer. The training graph loss is lower from the first steps, during the fade, when blended false tokens have low strength. Novel 16 → 24, relatives 53 → 50. Gains are small molecules (median 14.5 atoms; losses 19) |
| gate-w01 (distill-gate) | Loss | −4 | A retrieval weight four times larger pulls the shared precursor token toward Tanimoto structure: formula top-1 is 2.8 points behind from epoch 0 (.827 against .855) and ends at .883. Relatives 50 → 47 |
| gate-mass (distill-gate) | Level | +1 | An exact, never-stale mass bias on each neighbour gives the night's best precision (.485), recall (.692) and formula top-1 (.915), but valid is 93.8%. It also trains on a different batch order (see section 3, point 10) |
| gate-focal2 (distill-gate) | Level | +1 | Focal weights move gradient to hard bits: rare recall .530 against .510, recall .658 against .685, precision −.018. Strengths are inflated (false .54, true .79, Σp/on-bits 6.5), so the gate saturates. Found is unchanged: the decoder adapts to any monotone calibration |
| gate-count (distill-gate) | Loss | −7 | Padding the lowest tokens down to round(Σp) also removes true bits in the tail. Relatives 50 → 46; peak at epoch 3 (14.3%), then 13.3% |
| gate-query (distill-gate) | Loss | −6 | A learned query projection takes the retrieval loss off the precursor token. That shaping was part of what helped the bit head and the decoder. Highest false strength of the family (.282); peak at epoch 3 (15.5%), then 13.5% (11 gained, 21 lost) |
| gate-only (distill-gate) | Loss | −5 | Without the additive strength, the graded information about p is lost. Novel 24 → 19 |
| gate-sharp (distill-gate) | Level | +2 | Sharper targets (/.02) concentrate the query on the top Tanimoto neighbour. Novel 27 is the best of the night; relatives 49. Formula falls to .897 and valid to 94.5%. Behind through epoch 3 (11.9%), then gains 27 and loses 11 molecules in the last epoch |
| gate-dedup (distill-gate) | Win, current incumbent | +3 | The 32 slots and the retrieval targets become distinct structures. Before, one structure with several spectra filled several slots and multiplied its target weight. Recall .690, validation BCE .0247 (the night's lowest). Relatives 50 → 58 (17 of 21 gains are relatives). The prior is flatter: true strength .672 → .637, false .272 → .259, so novel 24 → 19, the gate's novel gain partly given back. The weighted retrieval CE falls from .124 to .099, consistent with about four times fewer valid candidates |
| dedup-conf (gate-dedup) | Behind at epoch 2 | −12 at epoch 2 | A 3-parameter calibrator on (logit, prior logit, difference) can only reweigh head against prior. It adds no per-token information, and the decoder had already adapted to p. Formula .893 against .913 at epoch 2 |
| dedup-soft (gate-dedup) | Not started | | |

The doc's dropped or skipped rows (hardrivals-w01, hard-isomer, hard-detach, hardlean, knngrad-focal, knngrad-gate,
distill-focal, distill-w01, distill-mass, gate-conf, gate-soft) have no results. gate-focal was broken: the focal
weights normalised to sum 1 made the term about 50 times the BCE.

## 3. Cross-cutting patterns

1. **Retrieval is the lever, and its gains land on relatives.**
   - Removing it costs the most: noknn −33 molecules, norank −28.
   - Each retrieval-training step added precision and relatives:
     - knngrad: +.045 precision.
     - distill: relatives 46 → 53.
     - dedup: relatives 50 → 58.
   - Novel molecules moved only with token weighting (gate: 16 → 24) or sharper targets (sharp: 27).
2. **Down-weighting weak tokens helps; removing them or their graded strength does not.** The gate won (+5).
   Padding the tail (count, −7) and dropping the additive strength (only, −5) lost. The low-p tail still holds true
   bits.
3. **Extra gradient into the strengths or the prior hurts.**
   - live (−10) and permol (−9 at epoch 3) both spike right after the epoch-2 memory refresh (steps 7,000-7,400).
     knngrad, with the same live prior but no extra path, does not spike there.
   - warm (stale keys) and query (a decoupled projection) lost too.
   - The stable wins all detach. Distill detached the prior's scores; dedup and the gate add no gradient path.
4. **Merges or decouplings of shared features hurt.**
   - onepool: the formula head lost the mixer summary.
   - query: the precursor token lost the retrieval shaping.
   - The precursor token serves retrieval, bits and the decoder at once. The retrieval loss at .025 helps all three;
     at .1 it pulls the formula off.
5. **Heavier or sharper retrieval costs formula top-1.** w01 is at .883 (behind from epoch 0) and sharp at .897,
   against .911. The Tanimoto targets ignore formula, and the formula votes use the same scores.
6. **Epoch-3 peak, epoch-4 fall-back.**
   - Peaked and fell back: gate-query 78 → 68, gate-count 72 → 67, gate-mass 77 → 75.
   - Rose late: sharp 60 → 76, dedup 62 → 77, focal2 65 → 75.
   - Epoch 3 and epoch 4 correlate at r = −.56 across runs. Precision is flat by then (cosine learning-rate tail), so
     the change is in which borderline molecules the decoder converts, not in the tokens.
7. **Churn between runs.**
   - Over 10 final runs, the union of found molecules is 122 of 503 (24.3%), against at most 77 for one run.
   - 27 molecules are found by all 10 runs and 45 by at least 9. These are mostly relatives, median 15 atoms,
     nearest .80.
   - 39 are found by only 1-3 runs.
   - Each change's gains and losses come mostly from this borderline pool. For dedup's 21 gains, the median is 3 of
     the 8 other runs; only 3 gains are new to every run.
8. **False-token strength stays near .26-.28 whatever the change, and the mean is the wrong readout.**
   - No change except focal moved it by more than .013 (dedup, down); focal2 roughly doubled it (.54) and found was
     level.
   - Within one run it predicts found strongly, together with recall. For dedup's small molecules:
     - By false-strength tertile (.11 / .16 / .23), found is 67 / 31 / 8%.
     - By recall tertile (.46 / .70 / .92), found is 2 / 29 / 75%.
     - For medium molecules, found is non-zero only in the top recall tertile (.90 recall, 30% found).
     - Found molecules have false strength .13-.16; unfound ones .25-.31.
   - The probe's oracle (strength 0 on false tokens: 22.9%) needs true and false tokens separated within each
     molecule, which calls for information the encoder lacks, not a recalibration. The gate's centre drifting to
     −.03, the lead dedup-conf lost by epoch 2 and focal2's level found all agree.
9. **Precision barely separates the gate family:** .478-.485 for found 67-77. Recall moves somewhat with found:
   dedup and mass are highest at .690 and .692.
10. **Batch order.**
    - All 20 parameter-free variants show an infinite formula loss at the same logged step, 9019. This is a batch
      where `chosen_nll` returns inf; the champion has it too, and training survives.
    - gate-mass (inf at steps 2859 and 3209) and gate-query (none) add modules and train on a shifted batch order.
      Their per-molecule churn against distill-gate therefore includes a data-order change.
    - Clamping the shifted term in `chosen_nll` would remove the inf.

## 4. Next ideas (on gate-dedup, encoder-side, rankless)

Ranked by expected benefit × simplicity. Shared bar:
- Final found ≥ 78 molecules (15.5%), precision ≥ .483, formula top-1 ≥ .91, valid ≥ 94%.
- Show epochs 3 and 4 and the per-molecule gains and losses next to the final value.

### 1. Mass-aware retrieval targets (merges gate-mass and gate-sharp; no parameters)

- **Mechanism.**
  - Targets become softmax(T_j / .05 − |ΔM_j| / 50 Da), where ΔM_j is the neutral-mass difference between the
    truth and row j's structure.
  - Among structures equally similar to the truth, the target prefers the one whose mass, and so formula, is
    closest. It sharpens the targets only where that agrees with the formula, which gate-sharp did globally.
  - It teaches the query space the mass awareness that gate-mass bolted on with an MLP.
- **Evidence.**
  - Sharper or heavier retrieval cost formula top-1 (.897 and .883 against .911).
  - gate-mass's exact mass gave the best precision (.485), recall (.692) and formula top-1 (.915) of the family.
  - Sharp gave the most novel found (27).
  - Mass has paid each time it was made explicit before (massprior-e5, massdefect-e5).
- **Code** (`memory.py`, about 5 lines):
  - In `load_structures`, add a buffer `masses = formulas.double() @ EXACT_MASSES`, as in gate-mass's `masses()`.
  - In `retrieval_loss`, add `delta = (self.masses[structures, None] - self.masses[owners.clamp(min=0)]).abs()` and
    `targets = (similarity / TARGET_TEMPERATURE - delta / MASS_SCALE).masked_fill(~valid, MASKED_LOGIT).softmax(1)`,
    with `MASS_SCALE = 50.0`. A 162 Da hexose difference then costs 3.2 nats, which is .16 Tanimoto.
- **Success.**
  - The shared bar, with formula top-1 ≥ .913 (not falling as in sharp or w01).
  - Novel ≥ 21 with relatives ≥ 56.
- **Risk.** The precursor token may already encode the mass well enough that the term changes little; the result
  would then be level.

### 2. One neighbour distribution per molecule (permol again, on detached scores)

- **Mechanism.**
  - Replace the per-spectrum softmax and the mean over spectra with one exp(40 s) mass per molecule, pooled over
    all its spectra's deduplicated neighbours.
  - `formula_votes` already pools this way, so the prior and the votes then share one rule.
  - A spectrum with a close relative outweighs spectra with nothing close, instead of counting 1/n.
- **Evidence.**
  - Permol was level through epoch 2 (10.5% both, precision .455 against .453).
  - It failed through the spike after the epoch-2 refresh, which needs live scores in the prior. knngrad-live shows
    the same spike from the other extra gradient path, while distill's prior is detached.
  - Dedup's +8 relatives show that neighbour aggregation is what moves relatives.
- **Code** (`memory.py` `prior`, about 6 lines, permol's diff plus a max shift):
  - `logits = (SHARPNESS * scores).masked_fill(found < 0, -inf)`
  - `peak = logits.new_full((molecules,), -inf).scatter_reduce(0, owners, logits.amax(1), "amax")`
  - `weights = (logits - peak[owners, None]).exp()`
  - Index-add `weights` and `(weights[..., None] * bits).sum(1)` per molecule and divide, with the marginal where
    the total is 0.
- **Success.**
  - The shared bar, with relatives ≥ 60 and small found not below 50.
  - No fingerprint-loss spike after the refreshes.
- **Risk.** One spurious match on a spectrum with few peaks can dominate. Small molecules have the fewest peaks.

### 3. Wider deduplicated candidate pool (replaces the 256 × 256 mask)

- **Mechanism.**
  - Dedup left far fewer valid rows in the listwise loss: the weighted retrieval CE fell .124 → .099, a raw
    5.0 → 4.0 nats, which suggests about four times fewer candidates.
  - That shrinks distill's reach to good neighbours the prior does not yet weight.
  - Fetching 1,024 rows restores a deep pool of distinct structures. The 32 prior neighbours stay the top distinct
    structures.
- **Code** (`memory.py` `search`, about 6 lines; `FETCHED = 1024`):
  - `ordered, order = owners.sort(dim=1, stable=True)`
  - `first = torch.ones_like(ordered, dtype=torch.bool)`, then `first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]`
  - `repeated = torch.empty_like(first).scatter_(1, order, ~first)`
  - The stable sort keeps the highest-scored row of each structure, since topk returns rows in descending order.
    This is O(F log F) instead of a 1024² mask per row.
- **Success.**
  - The shared bar, with rare recall ≥ .515 and the raw retrieval CE back near 5 nats.
  - Steady speed ≥ 7.5 it/s.
- **Risk.** Rows past about 256 have low Tanimoto, so the τ = .05 targets give them little weight, and the result
  may be level. It is cheap to check.

### 4. Per-bit trust in the prior (replaces the fixed coefficient 1)

- **Mechanism.**
  - `logits = head(f) + trust * logit(prior)`, with `trust = nn.Parameter(torch.ones(bits))`, which adds 4,096
    scalars.
  - The head can shift each bit but cannot scale how far each bit follows the neighbours. False tokens are mostly
    neighbour bits.
  - A per-bit scale lets the BCE soften the bits whose neighbour votes mislead (connectivity bits) and sharpen the
    reliable ones. This is per-bit separation, which a global calibrator cannot give.
- **Evidence.**
  - Dedup flattened the prior (true strength −.035) and lost 5 novel molecules.
  - nohead shows that the head and the prior carry different information.
  - dedup-conf's global 3-parameter calibrator is behind, consistent with global recalibration not helping.
- **Code** (`bits.py` `logits`, 2 lines): apply the trust to the `prior` argument in the head and isomer sums. Keep
  the trust out of weight decay, so the decay does not pull it toward 0, the prior-free head that noknn showed loses.
- **Success.**
  - The shared bar, with novel ≥ 22.
  - Mean false strength ≤ .25 at true strength ≥ .64.
  - Learned trust below 1 on most rare bits.
- **Risk.** Gains may be small, and 4,096 parameters on 5 epochs may barely move from 1. Check the trust histogram
  in the checkpoint after the run.

### Considered and not proposed

- **A listwise bit loss in place of the BCE.** Within one run, found tracks recall strongly, but softmax losses
  lose the absolute logit scale that the strengths and the prior need.
- **Formula-conditioned bit masking.** No local evidence on how many false tokens contradict the formula.
- **Further strength calibration** (count, conf, live). Covered by pattern 8.

## 5. Which level results should merge

- **gate-mass + gate-sharp → idea 1.** Both reshape which neighbours the query concentrates on. Sharp does it
  globally and costs formula top-1; mass does it by mass with an MLP and costs validity. A mass term in the target
  does both jobs with no module. Do not stack sharp and mass.
- **dedup-soft and gate-sharp are one knob (target temperature)** set on different incumbents. Dedup already
  changed the effective concentration, since a structure's target mass no longer scales with its number of spectra.
  - Expected for dedup-soft: formula top-1 up slightly, novel found down.
  - If idea 1 runs, it replaces further temperature sweeps.
- **gate-focal2: do not stack it.** Its lesson is that the decoder adapts to any monotone strength calibration, so
  ideas that only recalibrate strengths (count, conf, only, live) should not be expected to pay.
- **Cleanup, not a found idea.** The gate's parameters went to a fixed shape (slope about 10, centre about 0). They
  could be frozen as constants, removing two learned parameters, if the next accepted change touches `bits.py`.

## 6. Instrumentation worth adding (no behaviour change)

- **`val/token_auc`:** the per-molecule AUC of strength between the true and false tokens among the 64, averaged.
  It measures the separation that the probe's oracle needs, which mean strengths miss (focal2).
- **Per-molecule `truth_count`** (how many of the 16 samples hit the truth). It tells the borderline molecules
  (pattern 7) from robust ones and gives a more sensitive found readout.
