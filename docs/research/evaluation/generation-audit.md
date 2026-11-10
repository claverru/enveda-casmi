# Generation audit: spectrum to submitted top-25

**Status, 2026-11-08.** Audit of `unfold-e5` code. Its open items are in the backlog under [Sampling and
inference](../../backlog/untried-ideas.md#sampling-and-inference) and
[Tooling](../../backlog/untried-ideas.md#tooling); the closed ones in [Closed backlog
ideas](../../ongoing/autoresearch/closed-backlog-ideas.md). Partly superseded: the rank towers and score ranking were
removed on 2026-11-07 and candidates are ranked by sample count ([rankless
night](../../ongoing/autoresearch/rankless-night.md#result)), so I1's fusion weights, which include the rank score,
need re-deriving.

Audit of 2026-11-04 on `unfold-e5` (`outputs/training/unfold-e5/fold-0/checkpoints/last.ckpt`), code as of
that checkpoint (scratchpad copy `src-unfold-e5`). All measurements ran on CPU, 4 threads, `nice 19`, on
fold-0 validation molecules. Scripts and logs are in the session scratchpad
`/tmp/scratchpad/audit_*.py`
and `audit_*.log`.

Since the checkpoint, `src` has changed: hydrogen diffusion, `joint_hydrogens` and `fit_bonds` in
`inference/constraints.py`. Line references give the checkpoint code first and the current code where it differs.

Sample sizes. Main run (`audit_sample.py`): validation batches 0-1, which are the 256 molecules under 30 heavy
atoms (144 small, under 20; 112 medium, 20-29). Small molecules got 64 samples each and medium 32, drawn as in
`generate` (formula draws from softmax(score), 50 steps, solver). Large molecules (247 of 503) were not run: at
16 samples their found rate is about 0. Subsets of k samples were drawn at random from each molecule's pool,
10-20 times per k. Sampler variants (`audit_sampler.py`): the 128 molecules of batch 0, true formula, 16 samples.
The probes were stopped once and restarted at a lower thread count; the numbers below come from the reruns.

## 1. Bugs and correctness

Checked and correct:

- **Sampler.** `BondDiffusion.previous` (`modeling/diffusion.py:55-69`) is the exact DiGress posterior
  Σ p̂(x0) q(x_{t-1} | x_t, x0) for the marginal-mixture kernel. Training and sampling use the same time input
  (step/50) and the same symmetric noise. The prior uses the learned marginals (.918 / .063 / .019 / .0001),
  which `on_fit_start` copies into the saved buffer. The last step samples x0 and discards it; the solver uses
  the step-1 clean estimate.
- **Solver ceiling** (`audit_ceiling.py`, 503 molecules). With one-hot true bonds and hydrogens, `solve_bonds`
  rebuilds 503 of 503. The true graph fed to the denoiser at t=1 also decodes 503 of 503. A single denoising
  step from noised truth recovers 98.6% at t=1, 90.3% at t=3 and 75.4% at t=5. With true hydrogens these rise to
  99.4%, 95.8% and 85.1%. Once bonds are nearly right, hydrogen-head errors cost 5-10 points, but in the real
  sampler the head runs at t=1, where it is 98.4% exact.
- **Filters and keys.** `implausible` rejects 0 of 30,000 random training structures and 0 of 503 validation
  truths. The metric key round-trips 503 of 503 true graphs. Deduplication uses the metric key itself, so two
  distinct answers are never merged.
- **Tree score.** The spanning tree ranks pairs by log p(single) − log p(none) (`constraints.py:76`, now in
  `fit_bonds`), not by p(bonded). This is a flaw in principle, since a confident double bond scores low, but it
  is harmless in practice. Ranking by p(bonded) (`bonded` variant, same trajectories) finds the same molecules
  (20.3%, MRR .1218 against .1220), and formula mismatches drop from 3.5% to 3.0% of samples.
- **Decoding without the solver.** Decoding the sampled x0 or the argmax instead leaves 64-69% of samples
  usable, against 92%, and finds nothing the solver misses: the union of all four decodes finds 20.3%, the same
  as the solver alone. The solver is the right final decode.

Problems found:

| # | Problem | Where | Evidence | Severity |
|---|---|---|---|---|
| B1 | **Formula-mismatched samples.** 4.1% of valid samples lack the formula they were built from (val shows 91.8% matched against 96% valid). | `constraints.py:87-106` greedy upgrades; now `fit_bonds` loop `constraints.py:132-151`, whose slack fallback (`:156-177`) is the old solver | `audit_mismatch.py`, 96 molecules × 16 samples, 1,536 samples: 62 of 62 mismatches are **one atom left exactly 2 bonds under target** (C 49, N 13), all other rows exact, so RDKit adds 2 H. Hydrogens sum to H in every case. No S or P ends at a disallowed total. No kekulisation or sanitisation change. An augmenting-path repair between two short atoms fixes 0, since only one atom is short. | Low for MRR (see I6) |
| B2 | **Invalid samples.** 1.4% of samples are invalid, all of them disconnected. | Prim tree `constraints.py:77-86` (now `:122-130`) stops when no joined atom has room left | 21 of 21 invalid samples have more than one fragment | Low |
| B3 | **Ranking ignores evidence it already has.** `rank_by_score` sorts on (formula match, rank score) and ignores the sample count and how well each candidate's bits agree with the predicted bits. MRR stops rising with more samples. | `generation.py:459-462` (now `:470`) | Small molecules, rank_by_score: MRR .182 / .204 / .203 at 16 / 32 / 64 samples while found rises 24.8 / 30.0 / 34.7%. With the fusion in I1: .186 / .223 / .246. | High |
| B4 | **Validation does not match Kaggle.** Validation draws 16 samples and Kaggle 64, so choices made on `val/mrr25` do not transfer. | `configs/baseline.yaml:79-80`; `lightning.py:391` | At 16 samples, count ranking is worse than score (.0989 against .1096, ≤30 atoms). At 64 it is better (.1239 against .1220), and it is the main term of the best fusion. | Medium |
| B5 | **Kaggle run not reproducible.** Only NumPy is seeded; torch sampling is not. | `scripts/pipeline/predict.py:55` | Code reading | Low |
| B6 | **bf16 autocast on Kaggle GPUs** (T4 is sm75, P100 is sm60): no bf16 tensor cores, so throughput could be far below the 3090's. | `predict.py:79` | Not measured; there is no Kaggle timing run yet | Unknown, possibly high for the time budget |

## 2. Measurements behind the ranking

**Scaling with samples** (rank_by_score unless noted, molecules under 30 heavy atoms):

| Samples | Small found ↑ | Small MRR ↑ | Small MRR, fusion ↑ | Medium found ↑ | Distinct candidates, small | Slots filled |
|---|---|---|---|---|---|---|
| 16 | 24.8% | .182 | .186 | 1.3% | 13.9 | 56% |
| 32 | 30.0% | .204 | .223 | 1.8% | 26.6 | 92% |
| 64 | 34.7% | .203 | .246 | (32 only) | 47.5 | 96% |

- Found rises about 5 points per doubling of samples on small molecules. Medium molecules barely move.
- When a molecule is found, its truth is a minority mode: the median truth hit rate is 6% of samples, and the
  truth is the most-sampled candidate in 25 of 52 found molecules.
- Below 32 samples, slots go unfilled (14 distinct candidates at 16 samples). At 64 samples they are full.
- Candidates from a formula other than the true one fill 6% of the top 25.

**Ranking, 64 samples, found molecules (n=52): position of the truth.**

| Order | Top-1 ↑ | Top-5 ↑ | MRR, all ≤30 atoms ↑ |
|---|---|---|---|
| rank score (current) | .44 | .75 | .1220 |
| count, then score | .46 | .83 | .1239 |
| fingerprint log-likelihood | .50 | .89 | .1346 |
| denoiser log-likelihood of the decoded graph | .25 | .67 | .0875 |
| fusion: score + 2·ln(count) + 0.02·fp_ll | | | .1462 |

- `fp_ll` is Σ_b log p(bit_b = candidate bit) under the model's 4,096 sigmoid bit probabilities.
- The fusion weights were chosen by 2-fold cross-validation over molecules. Both folds chose (2, 0, 2) for count,
  formula log-probability and fp_ll, so the formula term adds nothing. Held-out MRR was .148 against .138 and
  .144 against .106.
- Denoiser likelihood as a reranker (`audit_refine.py`) used the candidate pool (top 24 plus the truth),
  t = 5, 10, 15, 20 with two common-noise draws, and the right and a wrong spectrum.
  - MRR within the pool: −CE .381; with hydrogens .425; the right-minus-wrong spectrum ratio .228; rank score .603;
    fusion .733.
  - Adding even 0.05·(−CE) to the fusion lowers it to .705.
  - So the decoder's likelihood barely depends on the spectrum. This agrees with the small right-against-wrong
    gap in the cliff test.

**Sampler variants**, 128 small molecules, true formula, 16 samples, identical starts:

| Variant | From t=20: found ↑ / hit rate ↑ | From noise: found ↑ / hit rate ↑ | Cost |
|---|---|---|---|
| 50 steps (current) | 47.7% / 12.2% | 23.4% / 3.66% | 1× |
| 25 steps (exact two-step posterior, Q_{t∣s} = transition(ᾱ_t/ᾱ_s)) | 45.3% / 11.9% | 23.4% / 3.52% | 0.5× |
| Corrector: renoise one step and denoise again for t ≤ 25 | 38.3% / 7.4% | not run | about 2× |

Halving the steps costs almost nothing, so the sampler is not limited by its step count. MCMC-style correction
hurts.

**Near misses for refinement.** For small molecules that were not found but have candidates (n=94), the best
candidate's Tanimoto to the truth has median .335 and 90th percentile .57, and none reach .7. For medium
molecules (n=110), 2.7% reach .7. The cliff test shows that restarts from t=10 recover the truth only when the
start is a few bond edits away. Today's candidates are not that close.

## 3. Ranked improvements

Order is expected MRR gain per cost. The label shows where the evidence comes from: measured, source or estimate.

### I1. Rank fusion: score + 2·ln(count) + 0.02·fp_ll

- **Change.** In `generate`, add `fp_ll` per candidate from `tokens.logits`, which are already in memory. Make
  the fusion the default in `rank_by_score` and remove `rank_by_count`, per the no-alternatives rule.
- **Evidence (measured).** At 64 samples, molecules under 30 atoms: MRR .1220 to .1462 (+20%); small .203 to
  .246; cross-validated on both folds. At 16 samples it is neutral (.1096 to .1100). So it pays on Kaggle's
  64-sample setting, not in today's validation.
- **Source.** FRIGID ranks formula-matched candidates by Tanimoto to the predicted fingerprint (local copy,
  `data/external/frigid/code/src/dlm/utils/benchmark_utils.py`, Apache-2.0). DiffMS ranks by frequency
  (`data/external/diffms/code/src/metrics/diffms_metrics.py:43-47`, MIT). MSNovelist also reranks by
  fingerprint agreement (Stravs et al., Nature Methods 2022). The fusion combines both signals.
- **Cost.** About 20 lines; no GPU; negligible Kaggle time.
- **Risk.** Weights come from 52 found molecules. Re-check on another fold or seed before freezing them.
- **Estimate.** Over all 503 molecules at 64 samples, MRR about .062 to .074.

### I2. 25 steps instead of 50, with the saved compute spent on samples

- **Change.** Give `BondDiffusion.previous` an explicit earlier step s, using single = transition(ᾱ_t/ᾱ_s). The
  marginal-mixture kernels compose exactly, so this is the correct skip posterior. Run t = 50, 48, ..., 2. Do not
  use fractional times: `encode_time` uses frequencies up to 1,000, so times off the training grid are out of
  distribution.
- **Evidence (measured).** Found is identical from noise (23.4% both); hit rate 3.66% against 3.52%; from t=20,
  47.7% against 45.3%. Doubling samples is worth about 5 found points on small molecules, so equal compute gains
  about 4-5 points there.
- **Cost.** About 10 lines and a config field for the step stride; no retraining.
- **Risk.** Small: about a 4% relative loss in hit rate per sample. Test 17 and 10 steps the same way; the curve
  may be flat further down.

### I3. More samples on Kaggle, weighted toward small molecules

- **Change.** Raise `generation.samples`. Allocate by heavy-atom count: cost per sample grows with N², and finds
  are almost all under 20 atoms. For example, 256 samples under 20 atoms, 128 for 20-29, 32 at 30 and above.
  Optionally split molecules across both T4s.
- **Evidence.**
  - Measured: about +5 found points per doubling on small molecules; medium 1.3% to 1.8% from 16 to 32 samples.
  - Estimate: from validation throughput (503 × 16 samples in 3:12 on the 3090, about 42 samples a second), 400 ×
    64 samples take about 10 minutes on a 3090, and perhaps 30-50 minutes on a T4. With I2, 256 samples cost
    about twice today's 64. That fits within 9 hours with a wide margin.
- **Cost.** A config change plus an allocation rule; a Kaggle dry run on the visible test set to time it.
- **Risk.** Without I1, MRR is flat beyond 32 samples, so do I1 first. RDKit tautomer canonicalisation runs on
  4 Kaggle CPUs; measure it in the dry run.
- **Note.** The hidden test's median mass of 348 Da (about 25 heavy atoms) means most test molecules sit in the
  medium band. There, sampling barely helps and decoder quality is the limit.

### I4. Validate at the Kaggle setting

- **Change.** Score validation at 64 samples with the submitted ranking, or at least in the final epoch; log
  found@16 as well for comparison with history.
- **Evidence.** B4 (measured): ranking choices flip sign between 16 and 64 samples.
- **Cost.** About 4× validation sampling time, roughly 13 minutes an epoch at today's rate, or once per run.

### I5. Kaggle hygiene

- **Change.** Seed torch in `predict.py` (B5). Time bf16 against fp16 autocast on the Kaggle GPU (B6) with the
  visible test set.
- **Evidence.** Code reading.
- **Cost.** Minutes of code; one Kaggle dry run, which `just export` and a full submission both still need anyway.

### I6. Repair the one short atom (B1)

- **Change.** If after `fit_bonds` an atom u is left r = 2 short:
  - give u r more hydrogens, up to its ceiling;
  - take one hydrogen from each of two donors, or two from one, chosen among the six atoms whose hydrogen head
    loses least by giving one up;
  - rerun the bond fit with those hydrogens fixed, and keep the best formula-matched, plausible result by bond
    plus hydrogen log-likelihood.
- **Evidence (measured).** Fixes 60 of 62 mismatches; none of the 62 was the truth.
- **Value.** Formula-mismatched candidates are already ranked last, so the gain is only about 4% more usable
  samples: an estimated +0.3 found points on small molecules.
- **Cost.** About 40 lines; do it only when touching the solver anyway.
- **Alternatives.** An augmenting path between short atoms does not apply, since only one atom is short. An
  alternating cycle through u, or upgrading the most-short atom first, are untested. The same kind of fix (seed
  the tree from another root) applies to the 1.4% disconnected samples (B2).

### Demoted or closed by measurement

- **Corrector or chromatic-style re-noising** (backlog "Chromatic pair updates" is the same family): measured
  worse, 38.3% against 47.7% from t=20.
- **Repeated refinement and particle restarts from the best candidates** (backlog "Repeated refinement"): no near
  misses to refine. No non-found small molecule has a candidate at Tanimoto .7 or above; medium 2.7%. Refinement
  from t=15-20 is close to a fresh sample at a quarter of the steps, and I2 already buys that more cheaply. FRIGID
  reports only 13.31 to 14.16 top-1 on NPLIB1 for 10 rounds at 6× the time (6.58 to 41.3 s per spectrum; local
  README).
- **Sampler retune with more or finer steps** (backlog): 25 steps match 50, so more steps should not help; finer
  steps would need training on continuous time.
- **Denoiser likelihood or spectrum likelihood-ratio reranking** (a diffusion-classifier idea, Li et al. 2023,
  [arXiv:2303.16203](https://arxiv.org/abs/2303.16203)): measured worse than the rank score.
- **Decoy guidance** (backlog) relies on the same right-versus-wrong spectrum contrast, whose likelihood ratio
  ranks the truth first 5.8% of the time in the pool test. Expect little; not measured as guidance.
- **Formula probability in the ranking**: a weight of 0 was chosen on both folds.
- **Bonded tree score, decoding the sampled x0 or argmax**: no extra finds.
- **Forward-model reranking (ICEBERG).** FRIGID's MassSpecGym ICEBERG checkpoints fall under the "official
  FRIGID checkpoints" ruling (ms-pred, MIT). They cover positive mode, [M+H]+ and [M+Na]+, and saw no timsTOF
  data. The gain FRIGID reports for it is modest (above). Not worth the cost before I1-I3.

## 4. Where the headroom is

- Ranking is already decent when the truth is found: 44% top-1. Even a perfect ranker, applied to today's finds
  at 16 samples, would add only about .02 MRR. The lever is found.
- At inference, found grows with samples on small molecules, and I2 makes samples about twice as cheap.
- For the medium band that dominates the hidden test, inference changes cannot help: 1-2% found at 32 samples,
  with best candidates around Tanimoto .29. What can help there is the decoder's global accuracy and the strength
  of its conditioning, which means training work (pretraining scale, the spectrum-margin and peak-token ideas in
  the backlog), not the sampler. The cliff shows the gap: 78% found from t=10 against 7.6% from noise.

Sources: [DiGress, arXiv:2209.14734](https://arxiv.org/abs/2209.14734);
[DiffMS, arXiv:2502.09571](https://arxiv.org/abs/2502.09571), code MIT (local LICENSE);
[FRIGID, arXiv:2604.16648](https://arxiv.org/abs/2604.16648), code Apache-2.0 (local README);
[DeFoG, PMLR v267](https://proceedings.mlr.press/v267/qin25d.html), licence not checked, ideas only;
predictor-corrector for discrete diffusion, Campbell et al. 2022,
[arXiv:2205.14987](https://arxiv.org/abs/2205.14987).
