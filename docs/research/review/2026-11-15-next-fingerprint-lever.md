# Next fingerprint lever, 2026-11-15

Research: local docs, two CPU probes on files on disk (2 threads, nice 19), literature. Nothing trained, nothing
submitted. Code revision `10a24e2` plus working changes. Probes and outputs: `outputs/experiments/next-fingerprint-lever/`
(`sample_cover.py`, `sample_cover.parquet`, `multiplex_cover.py OUT`; run from the repository root). Builds on
[fingerprint gaps](2026-11-15-fingerprint-gaps.md), [peak substructure supervision](../encoder/peak-substructure-supervision.md)
(screen queued, [ongoing](../../validation/runs/peak-target-screen.md)) and [edit-aware neighbours](../encoder/edit-aware-neighbours.md).

Tags: **[probe]** measured here, **[local]** repository docs, **[lit.]** literature, **[est.]** estimate.

## Verdict

- **The decoder already proposes the missing groups; nothing picks them out.** In the ~800 truth-removed decoder
  samples of the 219 novel `ranked-1024` molecules, 95% of the radius-1 true bits that the GLACIER-weighted posterior
  leaves out of its top 64 appear in at least one sample, and 92% of the neighbour-absent (share 0) ones do. Proposals
  are not the limit. **[probe]**
- **A perfect whole-molecule verifier over those samples is worth +.10 novel radius-1 recall; GLACIER gets a fifth of
  it.** Weighting samples by their true Tanimoto to the truth (an oracle, τ = .05) lifts novel radius-1 recall
  .694 → .794 (share 0 .253 → .415, ≤ .3 .476 → .629), against .694 for the GLACIER softmax and .675 for counts on
  the same rows. The best sample sits at median Tanimoto .54 to the truth, so every sample holds right and wrong
  groups, and one score per sample cannot say which. **[probe]**
- **Lever 1 failed its CPU test (2026-11-15).** The lever: credit the radius 0-1 environments inside each sample's
  fragments and neutral losses that explain measured peaks, instead of crediting whole samples. Real-spectrum credit
  is no better than credit from another molecule's spectrum. Credit terms add at most +.009 novel radius-1 recall
  over the GLACIER posterior (+.002 with the truth removed; bar +.02) and +.018 in the share 0-.3 band (bar +.05),
  and novel isomer RR does not rise
  ([result](#cpu-test-2026-11-15-no-go)). The round-2 GPU job stays in hold. The +.10 oracle gap stands. Two-cut
  fragment matches over ~150 diverse samples credit common groups whatever the spectrum, so a verifier that closes
  the gap has to read more than exact-mass fragment coincidence.
- **Lever 2: neighbour-differential (shifted-peak) reading clears its kill test, but its ceiling is too small to build
  (CPU probe 2026-11-15).** Upper bound with oracle neighbours: aligned peaks localise .253 of the share-0
  radius-1 misses, against .025 with another molecule's spectrum and the same neighbours. The shifted path alone,
  which depends on the mass delta, gives .165 against .025. With realistic neighbours the figure is .203 against .051.
  In bits this is at most +.018 novel radius-1 recall in the share 0-.3 bands and +.04 over all misses, even with the
  truth's fragments doing the localising. Every bit it names is also covered by the query's own peak-fragment
  evidence, which the peak-target screen is already testing. The MIST variant was not built
  ([result](#ceiling-probe-2026-11-15-passes-the-kill-too-small-to-build)).
- **Lever 3: more labelled structures, small.** Multiplex, the only freely available labelled source with new
  structures, moves the neighbour-share bands of novel validation molecules by almost nothing: band-model novel
  radius-1 recall .763 → .768 (+.005); only 6 of 77 novel molecules get a Multiplex structure nearer than their nearest
  training structure. **[probe]** Data stays the last lever for fingerprints.
- **Closed here:** a structure-novel training curriculum or neighbour-held-out batches. The novel regime is already
  in training: 64% of training structures have no other training structure at Tanimoto ≥ .7
  ([edit-aware neighbours](../encoder/edit-aware-neighbours.md#setup)). What differs at test is that the molecule is
  not its own label; only labels below the molecule level (per-peak targets, running) change that. Prior dropout,
  the encoder version of a neighbour-held-out memory, raised the head's own reading .447 → .536 and left final recall
  unchanged ([screen convergence](../encoder/screen-convergence.md)). MIST has no memory and copies just as much.

| # | Lever | First read | Expected novel radius-1 recall | GPU |
|---|---|---|---|---|
| 1 | Environment-level credit over decoder samples | CPU posterior table (as `posterior.py`): share 0-.3 bands, novel radius-1, novel isomer RR, blind control | Expected +.02 to +.05 (bound +.10); **measured ≤ +.006, real = blind: no go** | 0 (round-2 job built, held) |
| 2 | Neighbour-differential reader | CPU ceiling: share-0 misses named by shifted-peak site + edit composition | Expected +.01 to +.03; **ceiling ≤ +.018 in the share 0-.3 bands (+.04 all misses): not built** | 0 |
| 3 | Multiplex in the MIST fine-tune, position-robust radius 0-1 labels | MIST isomer readout, `recall.py` / `nn.py` | 0 to +.01 | about 1.5 h |

Found estimates use the [fingerprint-gap](2026-11-15-fingerprint-gaps.md#3-levers-ranked) scale (about +.014 novel
found@16 per point of radius-1 recall, optimistic): lever 1 +.03 to +.07 novel found@16 **[est.]**.

## 1. Evidence

### Decoder samples cover the missed groups [probe]

`sample_cover.py`: `outputs/kaggle/joint-list-refits/dataset/inputs/lists/ranked-1024.parquet`, the 219 novel
molecules, truth rows removed (median 797 candidates), cross-fitted rerank `score` as in
[`verify.py`](2026-11-15-fingerprint-gaps.md#decoder-samples-as-a-fingerprint). Share: fraction of the ten nearest
training structures (true Tanimoto, 242k) carrying the bit. Top-64 recall of the posterior ↑:

| Radius, neighbour share | Bits | In ≥ 1 sample | Counts | GLACIER softmax | Oracle Tanimoto weights | In samples, out of GLACIER top 64: median rank |
|---|---|---|---|---|---|---|
| 1, 0 | 241 | .921 | .212 | .253 | **.415** | 391 |
| 1, ≤ .3 | 722 | .976 | .465 | .476 | **.629** | 271 |
| 1, .3-.7 | 1,053 | .991 | .675 | .700 | .817 | 209 |
| 1, > .7 | 1,561 | .992 | .846 | .858 | .914 | 209 |
| 0, 0 | 30 | .933 | .467 | .500 | .533 | 935 |
| 0, ≤ .3 | 131 | .992 | .847 | .847 | .924 | 142 |

- Novel radius-1 overall: counts .675, GLACIER .694, oracle .794. GLACIER closes 19% of the count-to-oracle gap.
- Presence alone is weak evidence: common environments turn up in some of 800 samples whether true or not. What
  matters is that a verifier that knows which samples are close can recover them, and the oracle shows it can.
- The oracle is whole-molecule. An environment-level verifier can in principle exceed it, since it can take the right
  groups from wrong samples.

### Why whole-sample scores waste the evidence [local]

- Best sample Tanimoto .54 (median): each sample's GLACIER score mixes its right and wrong parts.
- Per-peak evidence exists: 52% of novel radius-1 misses lie inside an explained fragment or loss of ≤ 12 heavy
  atoms of the truth, against 33% for an unrelated molecule's spectrum
  ([peak substructure](../encoder/peak-substructure-supervision.md#evidence-for-the-bits-that-matter-probe)).
- The GLACIER posterior already moved radius 2 +.07 over counts, radius 1 +.02
  ([fingerprint gaps](2026-11-15-fingerprint-gaps.md#decoder-samples-as-a-fingerprint)): forward-model reading works,
  but it is credited to whole molecules.
- GLACIER is the strongest spectrum reader we have: fine-tuned isomer RR .713 (novel .707) against MIST .625 and the
  encoder .588 ([MIST](../encoder/mist.md)). The fingerprint predictors never get that reading back per group.

### Multiplex barely changes the neighbourhood [probe]

`multiplex_cover.py`: 75,973 new Multiplex structures on test adducts (`database-members/banks/spectra.parquet`,
`labelled` false) added to the 242k training structures; the 77 novel validation-300 [M+H]+ molecules of the
review; recall predicted from the measured share-band rates of the 66k mean (radius 1, environments in ≥ 100
training structures). Peak RSS 3.1 GB, 9 s.

- Nearest Tanimoto, novel: training median .589, Multiplex .329. Multiplex is nearer for 6 of 77; 23 of 77 get at
  least one Multiplex structure into their ten nearest (1.3 a molecule on average).
- Novel radius-1 mean neighbour share .635 → .649; band-model recall .763 → .768.
- Validation-300 is our libraries, not Enveda's natural products; Multiplex conjugates bile, fatty, amino and phenolic
  acids and catechins, so a test-side effect could be larger. The band model also ignores any decorrelation effect
  (the same building block in many contexts), which only a fine-tune can measure.

### Literature [lit.]

- **ModiFinder** (Shahneh et al., JASMS 2024, [bioRxiv 2024.02.17.580849](https://www.biorxiv.org/content/10.1101/2024.02.17.580849.full)):
  aligns a known compound's spectrum with an analogue's; peaks shifted by the precursor delta mark substructures
  holding the modification site. On 12,909 single-modification [M+H]+ pairs, 62% have an explained shifted peak; the
  refined method beats random by +.18 on its 0-1 average-distance score (.625, oracle .652). Code is
  academic/non-commercial: ideas only.
- **Objective mismatch** (De Waele et al., [arXiv 2602.16507](https://arxiv.org/abs/2602.16507)): on MassSpecGym and
  Enveda-180, fingerprint accuracy and retrieval sit on a Pareto front across losses. Consistent with
  the closed loss-tuning lines; no generalisation result.
- **Test-time tuning** (Mismetti et al., [arXiv 2510.23746](https://arxiv.org/abs/2510.23746)): end-to-end
  spectrum-to-SMILES, adapted at test time; MassSpecGym top-1 3.16%. No mechanism against neighbourhood copying that
  we lack.
- **FRIGID** (ICML 2026, [arXiv 2604.16648](https://arxiv.org/abs/2604.16648)): fingerprint-conditioned drafts,
  ICEBERG remasks spectrum-inconsistent fragments, log-linear in compute. Lever 1 is its fragment-level credit
  turned into a fingerprint update instead of a structure edit.
- No 2024-2026 paper found that targets neighbourhood memorisation in fingerprint prediction directly; scaffold or
  MCES splits are used to measure it, not to fight it.

## 2. Levers

### 1. Environment-level credit over decoder samples

- **Mechanism.** For each sample s of molecule m (the round-1 list, truth never involved):
  1. Enumerate its parts with `enveda_casmi.inference.fragments.cut_parts` and their radius 0-1 environment masks, as
     `build_peak_targets.py` does for the truth.
  2. Match the measured top-20 peaks of each of m's spectra with the strict rule (±1 H, proton carrier, 10 ppm or
     .005 Da, lowest-cost parts); intact matches carry nothing.
  3. Per environment e of s: ion credit if e lies in every chosen part of some matched peak, loss credit if in the
     complement; weight by √intensity.
  4. Per bit b: credit share C(b) = Σ_s w_s · credit_s(b) / Σ_s w_s · has_s(b), with w_s the count or GLACIER weight;
     a blind credit C₀(b) from the spectra of the next molecule by mass, the chance floor.
  5. A small per-bit logistic combiner (input probability, count share, GLACIER share, C, C − C₀, radius, training
     frequency), cross-fitted 5-fold by molecule, gives P'. Feed P' as round-2 bit tokens, the machinery of the
     review's [lever 3](2026-11-15-fingerprint-gaps.md#3-propose-verify-recondition).
- **Why it can beat the per-bit predictors.** The predictors return the neighbourhood's groups; the decoder samples
  hold the missing ones (92% of share-0 radius-1 misses); fragment credit checks each group against peaks where it
  sits in the candidate, which is the "where" evidence the formula delta lacked. GLACIER fragment outputs (its
  fragment DAG is atom subsets) are the upgrade to the cut enumerator if coverage limits.
- **First experiment (CPU, no GPU).** The 219 novel and all 480 molecules of `ranked-1024`, spectra from the
  memory-mapped peaks of the oracle-ladder rows. Cost: about 800 samples × .67 ms enumeration + matching, about
  3 min a 100 molecules on one core [est. from the peak-substructure timings]. Read as `posterior.py`'s table, plus
  the share bands of `sample_cover.py`.
  - **Go:** novel radius-1 top-64 recall ≥ +.02 over the GLACIER posterior (.694) and ≥ +.05 in the pooled share
    0-.3 band (.420), novel isomer RR not lower, relatives' radius-1 recall within .01.
  - **Then GPU:** round 2 on 2,016 × 16 with the current joint checkpoint (sampling about 15 min, GLACIER first-round
    scoring about 15 min, credit on CPU), bar novel found@16 +.02 over one round of 32 samples. About .7 h of GPU.
- **Kill.** The real-spectrum gain is under twice the blind-spectrum gain (credit is mass coincidence), or the
  combiner's AUC for true against false radius-1 bits ranked 65-512 does not beat the GLACIER share by ≥ .02. The
  identity-objective finding that only 6% of peaks are truth-specific among near isomers is the main risk; here the
  samples are far (Tanimoto .54), so their fragments differ more.
- **Inference cost.** About 320k structures for 400 test molecules × 800 samples, 4 min of CPU a core for the
  enumeration; fits the Kaggle budget beside the existing GLACIER rerank.

#### CPU test (2026-11-15): no go

- **Run.** `scripts/adhoc/probe_sample_credit.py --config configs/baseline.yaml --lists
  outputs/experiments/mist/fingerprint-gap-probes/posterior/rerank/ranked-256.parquet --output <dir> [--drop-truth]
  [--side-atoms 6]`:
  - the 143 molecules (140 structures) of the review's posterior probe, 256 samples each, 20,841 unique candidates;
  - every validation spectrum of the molecule under the four listed adducts;
  - 17-19 s on 4 workers, 2.7 GB RSS.
- **Read.** `outputs/experiments/next-fingerprint-lever/credit_read.py` (`credit_read_side6.py` for 6 atoms), 60 s,
  1.7 GB: the input blend and the λ = .25 GLACIER mix as `posterior.py`, plus μ × credit terms. Neighbour share
  as `nn.py`; isomer RR as `probe_mist_isomers.py`. Outputs in `credit-140/` (`summary.parquet`,
  `summary-side6.parquet`).
- **Results.** Truth kept in the samples; truth removed in brackets where it matters. Bits: 1,367 novel radius-1,
  377 in the share 0-.3 band, 108 at share 0.

| Condition, 12-atom side unless stated | Novel r1 ↑ | Share 0-.3 band ↑ | Share 0 ↑ | Novel r2 ↑ | Novel isomer RR ↑ | Relatives' isomer RR ↑ |
|---|---|---|---|---|---|---|
| Input | .753 | .491 | .287 | .411 | .581 | .832 |
| GLACIER mix λ .25 (the bar's base) | .770 (.766) | .531 (.525) | .315 | .490 (.454) | .598 (.595) | .825 (.797) |
| + .25 credit | .776 (.767) | .544 (.533) | .333 | .483 | .600 (.587) | .820 |
| + .25 blind credit | .774 (.764) | .533 (.525) | .333 | .484 | .599 (.577) | .824 |
| + .5 credit | .779 (.768) | .549 (.533) | .352 | .477 | .599 (.580) | .819 |
| + .5 blind credit | .776 (.767) | .538 (.528) | .352 | .481 | .591 (.566) | .821 |
| + .1 (credit − blind) | .770 (.767) | .531 (.523) | .315 | .489 | .597 (.588) | .821 |
| + .1 (credit − blind), 6-atom side | .771 (.766) | .531 (.525) | .324 | .489 | .596 (.588) | .821 |
| + .1 credit / radius 0-1 presence | .785 (.778) | .562 (.549) | .352 | .457 | .598 (.589) | .827 |
| + .1 radius 0-1 presence indicator, no spectrum | .791 (.786) | .565 (.560) | .324 | .434 | .596 (.580) | .832 |
| + .25 radius 0-1 presence indicator, no spectrum | .805 (.798) | .594 (.584) | .361 | .351 | .597 (.578) | .845 |

- **Against the bars.**
  - Novel radius-1 recall over the GLACIER mix: at most +.009 from credit (+.002 with the truth removed); bar +.02.
    The credit/presence ratio reaches +.015 (+.012), but the indicator without any spectrum beats it.
  - Share 0-.3 band: at most +.018 from credit (+.031 for the ratio); bar +.05.
  - Real-spectrum gain over blind: about 1×; bar 2×. Credit minus blind credit is level or negative at every μ, at
    both side limits.
  - Novel isomer RR: level to −.02.
  - **No go.**
- **The one large row has no spectrum in it.** Promoting bits that appear as a radius 0-1 environment in any sample
  lifts novel radius-1 recall by up to +.035 and the band by +.06. Radius-2 recall falls by as much (.490 → .351) and
  isomer RR stays level. The credit/presence ratio gains only through that indicator. It is a radius re-weighting of
  the token cut and not this lever. The radius oracle says a radius-1 point is worth about ten radius-2 points of
  found, so it could still be read once on the decoder. It is not proposed here.
- **Why it fails.** For the truth's own fragments, the peak evidence for misses is .52 real against .33 blind. Across
  ~150 unique samples of the same formula, each common environment sits inside some sample's matching part almost
  always, for the measured spectrum and an unrelated one alike. Exact-mass coincidence of two-cut fragments does not
  separate candidates; this agrees with the finding that 6% of peaks are truth-specific among near isomers
  ([identity objective](../encoder/encoder-identity-objective.md)). A verifier that closes the +.10 oracle gap would
  have to use intensities and absences, as GLACIER does, but credited per environment: for example, GLACIER's
  per-fragment predicted intensities against measured peaks. That needs GLACIER's fragment outputs and is not built.
- **Round-2 GPU job.** `outputs/training/queue-research.hold/93c2-round2-credit.sh` is built, CPU-checked and **held**
  ([round-2 credit](../../validation/runs/round-two-credit.md)). Its rule file `outputs/experiments/next-fingerprint-lever/credit/rule.json`
  was not written, so the job stops before the GPU if it is moved.

### 2. Neighbour-differential reader

- **Mechanism.** For a query and each of its retrieved training neighbours with spectra: align peaks unshifted and
  shifted by the precursor delta (ModiFinder's rule, reimplemented); peaks shifted mark the neighbour's fragments that
  hold the edit site; the site's atom types plus the edit's composition name candidate radius-1 environments. A model
  reads (query spectrum, neighbour spectrum, neighbour structure, delta) jointly and outputs bit deltas against the
  neighbour.
- **Evidence.** Composition alone names .04-.07 of share-0 radius-1 bits even with oracle neighbours
  ([edit-aware neighbours](../encoder/edit-aware-neighbours.md#results)); ModiFinder localises single edits only
  modestly (+.18 over random) and needs a shifted peak (62% of pairs). Our novel molecules are multi-edit.
- **First experiment (CPU).** On the 77 novel probe molecules with the oracle neighbour that has training spectra:
  fraction of share-0 radius-1 misses named by (shifted-peak site atom environment + delta composition), then with
  the realistic neighbour. **Go** ≥ .20 of share-0 misses named with realistic neighbours, then a MIST variant with a
  neighbour-pair input (about 1.5 h GPU) judged on the MIST isomer readout. **Kill** < .10 named with oracle neighbours.

#### Ceiling probe (2026-11-15): passes the kill, too small to build

- **Run.** `outputs/experiments/next-fingerprint-lever/shift_probe.py OUT SIDE`, 14 s, 3.5 GB RSS, 4 threads, nice 19.
  Output: `shift_probe_side12.parquet`.
  - Queries: the 140 validation-300 [M+H]+ molecules of the review, up to 4 spectra each, the 20 strongest peaks.
  - Neighbours: the ten nearest training structures that have [M+H]+ spectra (220,088 of 242,422), up to 4 spectra
    each. Oracle neighbours are ranked by true Tanimoto. Realistic neighbours are ranked by cosine to the predicted
    fingerprint (66k-MIST plus encoder mean).
  - Share is measured as in the review: over the ten nearest of all training structures.
- **Rule, a generous upper bound.** A query radius-1 environment b is named by neighbour n (precursor delta
  Δ = M(query) − M(n), with |Δ| ≥ .02 Da) when one of two things holds:
  - **Shifted:** a query peak q, explained by the truth's lowest-cost two-cut parts (the strict rule), has a peak of
    n at q − Δ and none at q, and b lies inside every chosen part (≤ 12 heavy atoms).
  - **Unshifted:** n has a peak at q and none at q − Δ, and b lies inside every lost part (≤ 12 heavy atoms).

  The truth's fragments stand in for a reader that would have to infer the site from n's structure, so this is a
  ceiling.
- **Controls.**
  - *Blind spectrum:* the query spectra replaced by those of a random other probe molecule, with the same neighbours
    and the same Δ. This is the chance rate of the whole rule.
  - *Blind delta:* the query's own spectra with Δ taken from a random other query and its neighbours. This tests
    whether the shifted path depends on Δ.
  - *Fragment:* b inside any explaining part of the query's own peaks, with no neighbour condition. This is the
    peak-target evidence.
- **Results**, share of bits named ↑ (real / blind spectrum / blind delta):

| Bits | n | Fragment (own peaks) | Any of ten | Shifted, any of ten | Unshifted, any of ten | Nearest only |
|---|---|---|---|---|---|---|
| Novel radius-1 misses, share 0, oracle | 79 | .456 / .190 / .456 | **.253 / .025 / .190** | .165 / .025 / .025 | .165 / .000 / .165 | .190 / .000 / .127 |
| Same, realistic neighbours | 79 | .456 / .190 / .456 | **.203 / .051 / .177** | .089 / .051 / .013 | .165 / .000 / .165 | .127 / .013 / .127 |
| Novel radius-1 misses, share ≤ .3, oracle | 120 | .458 / .175 / .458 | .217 / .025 / .142 | .142 / .000 / .008 | .133 / .025 / .133 | .117 / .000 / .108 |
| Same, realistic neighbours | 120 | .458 / .175 / .458 | .158 / .058 / .117 | .108 / .033 / .017 | .100 / .025 / .100 | .075 / .017 / .100 |
| Novel radius-1 hits, realistic neighbours | 1,014 | .704 / .253 / .704 | .405 / .070 / .369 | .273 / .033 / .138 | .287 / .044 / .297 | .221 / .016 / .190 |

- **Against the kill (< .10 named with oracle neighbours, strict blind):** real .253 against .025 with the blind
  spectrum. The delta-specific shifted path gives .165 against .025 for both blinds. **Not killed.** The unshifted
  path is spectrum-specific (blind spectrum .000-.025) but not delta-specific: it says "this fragment is shared, so the
  edit is in the loss", which holds for any nonzero Δ.
- **Ceiling in recall.** Excess over the blind spectrum with realistic neighbours: about 12 of the 79 share-0 misses
  and 12 of the 120 share-≤ .3 misses. That is +.018 novel radius-1 recall in the 0-.3 bands, out of 1,367 novel
  radius-1 bits. With the share > .3 misses added (.279 against .058 of 154), the total is about +.04. These bounds
  assume the truth's fragments; a reader working from the neighbour's structure gets a fraction of them.
- **It reads no new evidence.** Every named bit is also named by the query's own peak-fragment evidence (.456 against
  .190), and the neighbour condition only filters that set. The peak-target screen decides whether the encoder can
  learn that evidence. The differential reader could only make the same evidence easier to read through a template.
- **Not built.** A MIST neighbour-pair variant needs about a day of code and a GPU retrieval pass over 244k training
  structures. In training its neighbours would be relatives for the 36% of structures that have one, which is the
  copying regime again. Its ceiling (+.018 in the bands) sits below what one MIST readout can decide and below the
  +.03 bar. Revisit only if the peak-target screen passes and its gain stops at the label-noise limit: the template
  then becomes a way to clean labels.

### 3. Multiplex in the MIST fine-tune

- **Mechanism.** 212k Multiplex spectra of 77k new structures as extra MIST training rows, with labels restricted to
  radius 0-1 bits that hold under every alternative attachment site (enumerate the ester or amide bond onto the other
  OH or NH₂ sites of the same building block with RDKit reaction SMARTS; mask bits that differ). Building blocks
  recur in many conjugates, so a group's evidence appears outside its usual neighbourhood.
- **Evidence.** Band model +.005 (above). Untargeted simulated sets did nothing
  ([fingerprint gaps](2026-11-15-fingerprint-gaps.md#rarity-collisions-and-the-simulated-set)).
- **First experiment.** `finetune_mist.py` 66k recipe plus the Multiplex rows (Orbitrap positive only, kept out of
  validation), about 1.5 h; MIST isomer readout and `recall.py` / `nn.py` against the 66k checkpoint. **Go** novel
  radius-1 ≥ +.01 in the share 0-.3 bands and relatives within .01. **Kill** below that: stop data scaling for
  fingerprints.
