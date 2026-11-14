# Retrieval: how to continue (research, 2026-11-11)

Advice for the [retrieval-capacity study](../../ongoing/retrieval-capacity.md), read from
[today's measurements](same-molecule-and-conditions.md) and the [literature note](same-molecule-retrieval-research.md).
No scripts were run and nothing is decided here; it proposes measurements, not a design for the contrastive or
pooling ideas, and no thresholds.

Tags: **[local]** repo docs and probe summaries; **[code]** read in the source; **[verified]** web source read today;
**[memory]** literature recalled; **[inference]** my reading, not measured.

## Recommendation

**Reading.** Under both community class mixes, lists from retrieval placed in front are worth about .21-.37 MRR@25
against about .05-.15 for de novo alone, and the two mixes give almost the same total. De novo's part of that total
is .01-.04. This holds after discounting every known threat [local arithmetic, inference on the discounts]. What the
numbers do **not** yet say is what one submitted list of 25 scores when the class is unknown, and how class 1 holds
for timsTOF queries against public references. Those two are the measurements to make before touching the encoder.

**Ordered path.**

| # | Step | Cost | Decides |
|---|---|---|---|
| 0 | Re-slice the two `ranks.parquet` files and `spectra.parquet` (A1 below) | minutes, Polars, no GPU | how much of .884 survives independent library pairs; the lists on natural-product rows; overlap of the lists |
| 1 | **Decisive: one unthresholded list under three simulated classes** (A2 + A3): truth among the references, truth in the database only, truth nowhere (removed from bank and database) | one probe rerun that keeps top-25 keys and scores, plus kept de novo guesses for 503 molecules; encoder forward and the pool scan as today | whether one common score can order spectral, database and generated candidates, so that no routing or threshold is needed; what de novo keeps in class 3 once database candidates share the list |
| 2 | Class 1 at test conditions: training-free spectral similarity for all 251 `enveda-np-examples` structures against their public spectra (A4), and the instrument-input counterfactual (A6) | CPU, small windows; encoder forward on existing queries | whether cross-instrument matching needs any encoder change at all, which is the precondition for the contrastive idea |
| 3 | Two leaderboard submissions as measurements: de novo only, spectral list only (A5) | two of the five daily submissions; the spectral list needs only the bank already in the bundle | the only direct read of the hidden test: spectral-only scores p₁ × (real class-1 MRR) with nothing else mixed in |
| 4 | Only then choose where to invest: the encoder's bits (pays in class 2 and de novo together), cross-instrument training, or ranking the shortlist | training, after the weekend run | |

The weekend 512 pretraining does not conflict: a better decoder and better bits feed class 3 and class 2. Steps 0-3
need no training.

## 1. What the numbers mean for the score

Score = p₁·S₁ + p₂·S₂ + p₃·S₃, with the class-conditional MRR of whatever list is submitted first for that class.

| Conditional MRR@25 ↑ | as measured | discounted | basis of the discount |
|---|---|---|---|
| S₁, spectral, references exist | .884 | .55 | per-spectrum cross-instrument hit@1 in the mass window is .56; molecule-level pooling should sit above it [inference] |
| S₂, fingerprint, in the database | .440 | .249 | the novel row; class 2 has no spectra but may have relatives (.603) |
| S₃, de novo, nowhere | .077 | .03 | natural-product MRR .003-.035, `enveda-np-examples` p̂ .0039 novel ([novel truth rate](novel-truth-rate.md)) |
| de novo for every class | .147 | .05 | same; "with references" molecules already score .100 |

| Class mix (1/2/3) | de novo only ↑ | retrieval first, as measured ↑ | retrieval first, discounted ↑ | de novo's part of the total |
|---|---|---|---|---|
| .16 / .45 / .39 | .05-.15 | .369 | .212 | .012-.030 |
| .28 / .20 / .52 | .05-.15 | .376 | .220 | .016-.040 |

- **Robust to the mix [local arithmetic].** The two mixes differ by under .01 in total, because class 1 and class 2
  trade off against each other. The reading does not depend on knowing the mix.
- **De novo is nearly redundant where a database holds the truth [local, strong].** Without references the
  per-molecule oracle over all lists is .473 against .457 for the fingerprint list alone (+.016); with references
  .897 against .884 (+.013). De novo's place is class 3 only.
- **Class 3 bounds what de novo work can pay [inference].** Doubling novel de novo MRR adds p₃ × .077, about .03-.04
  as measured and less on test-like chemistry. Lifting S₂ from the novel to the relatives level adds p₂ × .35, about
  .07-.16.
- **Assumes each molecule gets its own class's list first.** That is the gap step 1 measures. A wrong candidate in
  slot 1 turns 1/r into 1/(r + 1): placing the spectral top-1 before the fingerprint list would take class 2 from
  .457 to about .21-.25, and the reverse order would take class 1 from .884 to about .5 [inference from hit@1 .339
  and .812]. A naive interleave costs more than everything de novo contributes.
- **External hint, weak.** The backlog records participants reporting leaderboard scores of .45-.47 for retrieval-led
  lists (unverified). That is above the .37 these conditionals give, so either their ranking is better or the
  retrievable share is higher than the estimates; either way it agrees in direction.

## 2. Validity threats

| Threat | Bias | Evidence | What resolves it |
|---|---|---|---|
| Every validation molecule is in the database | none for S₂ as a conditional; hides the cost in class 3, where all 25 database candidates are wrong and push de novo down | the fingerprint list cannot signal an absent truth [code] | step 1: remove the truth from bank and database and score the merged list |
| Database coverage | S₂ too high for truths outside the cache | the pool is the pretraining cache: 85.8M of 124.9M PubChem entries, at most 80 heavy atoms [local] | Polars count of labelled natural-product structures that pass the cache filters |
| Cross-library re-deposits | S₁ too high | only exact repeated peak lists within a structure are dropped [code]; `spectraverse` is a harmonised aggregation, and MoNA mirrors MassBank records [memory] | step 0: S₁ by library pair and a histogram of the best reference cosine (re-deposits sit near 1.0); report S₁ on pairs with independent acquisition only |
| timsTOF against non-timsTOF references | S₁ too high | per spectrum .32 (.56 in the window); 81% of `enveda-np-examples` same-adduct matches have no timsTOF public spectrum | steps 2 and 3 |
| 27 timsTOF molecules | noise, and not the right condition | standard error about .06, so .889 ± .12; their references are any other library, not restricted to non-timsTOF [code]; the 1,632 cross-instrument queries probably come from about the same few structures, most in the reverse direction [inference, check `retrieval.parquet`] | step 2 raises n to 251 for a training-free score; step 3 uses the real test |
| De novo validated on mostly non-timsTOF, non-natural-product molecules | de novo too high on test-like molecules by perhaps 3-5× | natural products: p̂ .0039 novel and .0247 relatives against .0486 for other relatives | step 0 (the lists on `enveda-np-examples` rows, about 60, noisy); step 3's de novo-only submission |
| Fingerprint list on natural products (added) | S₂ direction unknown | rare recall is lower on natural products (.59 against .68); candidate density per mass window may differ | step 0: fingerprint MRR by library (`enveda-np-examples`, `riken`, `gnps`) |
| Validation is harsher than the test in two ways (added) | S₁ too low | the encoder never saw validation structures, while it trains on class-1 reference spectra; references are pseudo-molecules of at most 16 sampled spectra, and `enveda-180` and MSnLib spectra of held-out structures are on neither side ([protocol](../../validation/validation-protocol.md)) | the class-1 proxy split from the backlog (hold out the timsTOF spectra, keep the public ones in training); needs a fine-tune, so only if step 2 leaves the question open |

Net [inference]: S₂ is the most trustworthy number (2,008 molecules, a literature-comparable setting, CSI:FingerID
34.4% top-1). S₁ is the least: its sample at test conditions is 27 molecules with biases in both directions.

## 3. Options

### A. Measure further (no training)

| | Measurement | Cost | Shows |
|---|---|---|---|
| A1 | Re-slices on disk: S₁ by library pair and reference instrument; all three lists on `enveda-np-examples` rows and by library; where de novo hits and the fingerprint list misses; fingerprint rank against candidate count | minutes | threats 2, 5 and the two added ones |
| A2 | Merged list with the truth left in and left out: fingerprint cosine applied to database, reference and generated candidates alike, against a fixed interleave | probe rerun keeping top-25 keys and scores; a 503 × 16 re-validation that keeps the guesses (today's rows keep only the reciprocal rank [code]) | the competition score per class for one list; whether generated candidates outscore database ones (the decoder is conditioned on the same bits, so they may) |
| A3 | Fingerprint list for the 308 referenced molecules with the references inside the bank | same rerun | whether class 1 folds into the fingerprint list through the kNN prior. Today's .343 was computed with the references outside the bank [code]; at test they are inside, since the own-structure mask is a training device |
| A4 | Entropy or cosine similarity inside the ±10 ppm window, `enveda-np-examples` (251 structures) against public spectra, per reference instrument kind | CPU; about 100 rows per query, so raw peaks stay small | a leak-free class-1 number at test conditions and n = 251; a floor the encoder must beat to justify training it for this |
| A5 | Submissions: de novo only; spectral list only | two submissions | p₁ × S₁ on the hidden test, standard error about .03 on the 124 public molecules; de novo's real level |
| A6 | The same cross-instrument queries with the `timstof` input set to the reference's value | encoder forward | whether the instrument input, not the peaks, separates the embeddings (.98 instrument accuracy says the embedding encodes it) |

Entropy similarity beat 42 other scores on 434,287 query spectra against NIST20 [verified, abstract; Li et al., Nat.
Methods 2021]; its code is open (check the licence before bundling). No per-instrument breakdown was found.

### B. Combining the lists

- **One common score [inference; preferred to test first].** Labelled structures are already candidates of the
  fingerprint list, and generated structures have fingerprints. Ranking the union by the fingerprint cosine replaces
  both the count ranking of de novo and any class routing with one rule. A2 and A3 measure it.
- **Fixed interleave.** No thresholds, but costs about .2 on whichever class comes second (section 1).
- **Protected merge.** The backlog's participant report (generated candidates below a protected database list, .464
  against .456) agrees with the oracle: de novo adds little above a database list.
- **Learned merge or class detection.** Thresholds in another form; deferred as the user asked. The AUC of .82
  between the best reference and the best foreign row is the margin it would have to work with.

### C. Class 1: cross-instrument and cross-adduct

- **Cross-adduct is not worth work [local, strong].** 95.3% of `enveda-np-examples` spectra and 98.8% of its molecules
  have a same-adduct public reference. Adduct invariance can recover at most a few percent of class 1, under .01 of
  score.
- **Cross-instrument is the whole gap [local].** .93 within an instrument kind, .32 across (.56 in the window), and
  81% of matches need it. Three levels, cheapest first:
  1. No learning: mass window plus a classical score (A4). The window already leaves a median of 85-109 rows.
  2. No training: neutralise the instrument input (A6).
  3. Training with cross-instrument same-molecule pairs. This is where the user's contrastive idea would point.
     Structures with both timsTOF and other spectra exist in training (`enveda-180` and `enveda-np-examples` against
     the public libraries; the count is not measured).
- **Bank coverage.** Newer public libraries are allowed and widen class 1 with no model change
  ([external spectra](../external-spectra.md)).

### D. Class 2: ranking

- **Better bits [local].** Fingerprint rank is a readout of bit quality, so the encoder work already under way pays
  here too. Formula knowledge adds little (hit@1 .327 against .315), so formula ranking is not the lever. The
  fingerprint MRR is also a sampling-free encoder metric: scoring the 512 encoder on it would show whether p̂ gains
  carry over.
- **De novo samples as the query [inference].** Rank database candidates by similarity to the generated structures.
  GLMR does this with a language model and reports over 40% relative top-1 gain [verified, abstract]. It reuses the
  decoder instead of adding a tower, and gives de novo a role in class 2 even when no sample is exact.
- **The decoder as scorer [inference, no precedent found].** Score the top candidates by the decoder's denoising loss
  given the spectrum. One model would then generate for class 3 and rank for classes 1-2. Noisy estimates are the
  risk; a forward-only probe on the top 25 would tell.
- **Score calibration.** CSI:FingerID's reliability weighting gave +5 points [verified], but Bernoulli likelihood lost
  to cosine here [local]. Low priority.
- **Candidate priors.** COCONUT membership or PubChem counts (allowed). In CASMI 2016, metadata took the best top-1
  from about 30% to 70% [verified, search summary of Schymanski et al. 2017]. Hand-built, and fold 0 cannot judge it
  outside natural-product rows. Park.
- **A joint spectrum-structure tower** (JESTR, MVP, FLARE). A new component, and the E1 structure tower failed
  ([pool memory retrieval](pool-memory-retrieval.md)). Park.

### E. Interaction with de novo and the open ideas

| Open idea | What today's numbers say | Still unknown |
|---|---|---|
| Same-molecule contrastive pull | Same adduct and same instrument kind is already .93 with no positives, so the headroom is cross-instrument only. The information-loss concern is supported: every objective on the shared feature has cost bits ([research note](same-molecule-retrieval-research.md)), and the bits now carry class 2 as well as de novo | whether class 1 needs the encoder at all (A4, A6). If not, the concern disappears because nothing is trained |
| Condition invariance or prediction | Adduct invariance has no payoff. Instrument is the one condition that matters, and it is an input [code] | A6 |
| Pooling a molecule's spectra | Both lists already pool late: best cosine over the molecule's spectra, and per-molecule bits. No measurement shows a learned pooled representation is needed; pooled queries hurt the prior before | molecule-level against per-spectrum for timsTOF queries on non-timsTOF references (A4 gives it) |
| Which stage | Stage 3; settled [local] | |
| De novo | Keeps class 3; at most +.016 elsewhere | its level on test-like molecules (A5) |

## Main uncertainties

- The class mix, and how close class 3 sits to known chemistry. Only submissions measure it.
- S₁ at test conditions: between about .5 and .9.
- Whether one score orders the three kinds of candidate. If generated structures always outscore database ones, a
  routing signal becomes necessary and the threshold question returns.
- The .45-.47 leaderboard figures are second-hand.

## For the user to decide

1. Whether steps 0-2 fit before the weekend run takes the GPU, or run on CPU or Kaggle during it.
2. Whether to spend two submissions on measurement (step 3).
3. After step 2: whether class 1 is served by a training-free score, which would take the contrastive and
   invariance ideas off the encoder, or needs cross-instrument training.
4. After step 1: how much of the remaining five weeks (final submissions 2026-12-14) goes to de novo against the
   database list, given that class 3 bounds de novo's payoff.

## Sources

- Local: [same-molecule and conditions](same-molecule-and-conditions.md),
  `outputs/training/probe-retrieval-mrr-s3-r2/summary.md`, `outputs/training/probe-database-rank-s3/summary.md`,
  `outputs/training/probe-retrieval-controls-s3/summary.md`, `scripts/adhoc/probe_retrieval_mrr.py`,
  [validation protocol](../../validation/validation-protocol.md), [novel truth rate](novel-truth-rate.md),
  [untried ideas](../../backlog/untried-ideas.md), [competition facts](../../metadata/competition.md).
- Web, read 2026-11-11: [spectral entropy, Li et al. 2021](https://www.nature.com/articles/s41592-021-01331-z);
  [GLMR](https://arxiv.org/abs/2511.06259);
  [CASMI 2016, Schymanski et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104);
  [cross-instrument contrastive, arXiv 2602.00547](https://arxiv.org/abs/2602.00547) (abstract only: maps spectra into
  a chemical language model's space, 42.2% top-1 in 256-way retrieval; it does not say how instruments are handled).
