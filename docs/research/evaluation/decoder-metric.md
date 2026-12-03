# Decoder metric

**Status, 2026-11-08.** Partly adopted. The truth rate p̂ is logged as `val/truth_rate` with per-molecule validation
rows, and from 2026-11-07 novel p̂ is the fine-tuning decision metric ([rankless
night](../../validation/runs/rankless-night.md)). Not built: the fixed-noise ELBO, seeded sampling and the
2,048-molecule validation (`validation.molecules` is still 512); they are in the
[backlog](../../backlog/closed-ideas.md#dropped-2026-12-03-upstream-model-training).

Study of 2026-11-06 from the generation, loss and benchmark code, the `metrics.csv` files of the 21 five-epoch
fine-tunes since `pretrained5mrewire-e5`, the 485-row benchmark parquets in `outputs/benchmark/rows/` and the
benchmark logs.

## Short answer

- **Use the truth sample count as the decoder's outcome.** Score a molecule by how many of its n samples have the
  truth's metric key (`Candidate.count`, already collected). Report found@16 from those counts as the headline, and the
  mean truth rate p̂ = count / n as the more sensitive companion. Sample with the true formula and fixed random numbers,
  on 2,048 or more held-out molecules. Compare models per molecule with a paired bootstrap.
- **Screen with a sampling-free likelihood.** Compute the diffusion ELBO of the true graph (bonds plus hydrogens, all 50
  steps, one fixed noise draw per step, no rewiring, inference conditioning). It costs about 1/16 of a 16-sample
  evaluation, so it can run every epoch and on every pretraining variant. Adopt it as a decision metric only for model
  and training changes, and only after it passes the checkpoint validation below. It cannot see sampler changes.
- **Make validity and formula kept guardrails, not objectives.** Allow a loss of at most 1 point. Keep best Tanimoto as
  a diagnostic only. Drop greedy decoding.
- **Main local finding: the problem is reliability, not MRR against found.** At 16 samples, MRR is about 0.7 × found
  (r = .92). Between epoch 3 and epoch 4 of the same run, found ranks the 21 fine-tunes almost at random (r = .30;
  MRR .22). Validity (r = .85) and even today's noisy `val/graph` (r = .64) are reliable. The spread between runs at
  epoch 4 (SD .89 points of found) is about the size of the per-evaluation noise (at most .83 points). The fine-tuning
  night's effects are therefore about half a point of found, below what 503 molecules × 16 samples can resolve.

## 1. Recommended protocol

The molecule sets below (fold-0 structures, `fold_rows`) are superseded by [data splits](../../data/data-splits.md).

| Item | Decoder pretraining (fingerprint → molecule) | Fine-tuning (spectrum → molecule) |
|---|---|---|
| Molecules | 4,096 fold-0 structures, fixed list. All labelled structures are excluded from pretraining (`labelled_keys` in `src/enveda_casmi/data/sources.py`), so any of them is unseen | 2,048 held out from fine-tuning: all natural products, up to about 1,000 class-3 proxies, the rest random. Needs `validation.molecules` 2048 and a stratified `fold_rows`; this removes about 1.5k more structures from training (under 1%) and needs one re-baseline of the champion |
| Decision slice | Class-3 proxies (`novel_structures.parquet`: 3,025 in fold 0, absent from PubChem and COCONUT), with all molecules alongside. Class 1/2 test molecules will come from retrieval, so generation earns its keep on class 3 | Same. Today's `found_novel` (nearest training Tanimoto < .7) is a retrievability proxy, not class 3 |
| Conditioning | True formula. Clean top-64 true bits, which is the champion's pretraining input. A degraded condition too, either the reference encoder's bits on the fine-tune hold-out (strength 1 while compared decoders never trained the slope) or a seeded simulated-encoder corruption | True formula, the model's own predicted bits and peak tokens. Formula top-1 and listed are logged separately; they are deterministic |
| Per run | ELBO on all molecules, under 1 minute | Every epoch: ELBO on 2,048 (about 1 minute) plus sampled found on a fixed 512 subset (today's 95 s) for monitoring |
| Decision | Truth counts at 16 samples, fixed random numbers, one sampling seed (≈13 min at 4,096) for finalists, or for every run until the ELBO is validated | Final checkpoint: truth counts at 16 samples on 2,048 (≈6.5 min). Add 64 samples (≈26 min) when the question is the Kaggle operating point |
| Random numbers | `torch.random.fork_rng` plus a fixed seed around sampling; formula draws are already seeded by `[seed, batch]` | Same; the diffusion currently draws from the unseeded global stream (`torch.rand_like` in `BondDiffusion.sample`) |
| Rule | Adopt when the paired difference on the decision slice exceeds 2.5 bootstrap SE and validity loses at most 1 point. Below about 1.5 points of found, add a second training seed: once evaluation noise is cut, training-seed noise becomes the floor (`pretrain-short-base` against `-s1`: 1.7 points of true found, .014 Tanimoto) | Same |

**Truth counts beat binary found.** Samples are i.i.d. given the molecule, because formula draws and diffusion chains are
independent. So with c truth samples out of n, found@k = 1 − C(n−c, k)/C(n, k) is unbiased for every k ≤ n, and one
count gives the whole curve for k = 1 to 16. Extrapolating found@64 from 16 samples with 1 − (1 − p̂)^64 is biased down:
the function is concave, and molecules with c = 0 count 0 even when p is about 1/40. Measuring found@64 takes 64
samples. Found@16 puts its weight on molecules with p near 1/16, while p̂ draws its power from easy molecules with
p near 1. Report both. Once per champion, also score 64 samples to check that rankings agree with the Kaggle setting ([Untried ideas](../../backlog/untried-ideas.md), "Validate at the Kaggle setting").

## 2. Candidates

Noise figures are local estimates. "Paired SE" means the SE of a difference between two models on the same molecules.

| Metric | What it measures | Noise (local evidence → projected) | Cost | Failure modes | Verdict |
|---|---|---|---|---|---|
| (a) found@16, sampled formula (today) | End-to-end truth in pool: formula head, encoder and decoder together | 503 molecules: per-evaluation noise ≤ .83 points (epoch 3→4 SD 1.17/√2); retest r = .30 across runs; benchmark paired SE 1.0-1.2 points at 485 with predicted bits, 1.6 at 51-60% with true bits | 95 s for 503 × 16 | Binary at a 12% base rate; wasted draws on wrong formulas; saturates for small molecules under true bits (94-97%); 30-40% of hits are coin flips (benchmark: of about 29 hits per decoder, 12 and 10 are not shared between two near-identical conditions) | Keep as the headline, but with the true formula, fixed random numbers and 2,048-4,096 molecules: projected paired SE about .5-.6 points |
| (b) Truth rate p̂ and found@k from counts | Probability mass the sampler puts on the truth; also feeds count ranking | Not measured: counts are not saved. Expected to beat found where improvements are multiplicative in p; easy molecules dominate it | Free | Weights small, easy (retrievable) molecules; p̂ = 0 hides how close a molecule came | Primary companion; log it now |
| (c) Best-candidate Tanimoto | Closeness of the nearest candidate | Benchmark paired SE .006-.008 at 485 (t-statistics 1.5× found's in the rows compared) | Free | Rises with candidate diversity, so a more scattered sampler wins; near misses score nothing in the competition; true-bit Tanimoto gains failed to transfer to fine-tuning 2 of 4 times | Diagnostic. If a continuous sample metric is wanted, use the count-weighted mean Tanimoto, which diversity cannot inflate |
| (d) Validity, formula kept | Chemical and formula consistency of samples | Retest r = .85; between-run SD .94 points against noise ≈ .36: real differences; transferred 1:1 from benchmark to fine-tune for 5 of 5 decoders | Free | A valid decoder can still never find the truth | Guardrail, at most 1 point of loss |
| (e) ELBO, fixed noise | log p of the true labelled graph (bound), before the solver | Deterministic for a fixed checkpoint up to GPU nondeterminism; every molecule contributes. Even today's version (random t, rewiring, mean per pair) has retest r = .64. Paired SE: measure; expected several times the t-statistic of found | 50 forwards per molecule, about 1/16 of 16 samples; 6 fixed steps cost about 1/130 | Likelihood and sample quality can diverge: it scores molecules found will never reach (p from 1e-8 to 1e-6), ignores the solver, plausibility filter, formula draws, guidance and exposure bias, and penalises a sharper but better sampler. Comparable only between decoders with the same noise process (schedule, steps, marginals); absorbing or 100-step variants need care | Screening and per-epoch metric; becomes the decision metric for training changes only if validated. Report the per-step profile (t = 5-25 is where the cliff test located recovery) |
| (f) Greedy decoding | One deterministic trajectory | One binary answer per molecule, roughly found@1, so the lowest power of all | 1/16 of 16 samples | Off-distribution: the marginal prior's argmax is an empty graph, which q(x_T) never produces, and step-wise argmax is neither the mode of p(G) nor a sample from it | Drop; (g) gives determinism without leaving the training distribution |
| (g) Fixed random numbers | Variance reduction for any sampled metric; reproducible re-runs | The benchmark already reseeds per condition; its paired SE is the figure in (a). Coupling decays once two decoders' chains diverge, so the gain is modest for different models and large for retests | About 4 lines | None for estimation. Batch composition must match between models (it does: fixed list, size-sorted) | Adopt |
| (h) More molecules, fewer samples | Reduces the molecule and sampling terms together | SE ∝ 1/√molecules: 4× molecules halves it; spending samples instead shrinks only the sampling term | Linear in molecules × samples | Fine-tune held-out molecules leave training, so this changes the training set; class-3 proxies may be harder, which lowers found's base rate | Adopt 2,048 for fine-tuning and 4,096 for pretraining. Use the class-3 slice as the decision slice rather than as a weighting; weighting just shrinks the effective sample |
| MRR@25 | Ranker × generator | At 16 samples MRR ≈ .76·found − .007 (r = .92, residual SD .004, MRR/found .69 ± .04); retest r = .22, worse than found | Free | Will be dominated by the ranker once database candidates arrive | Keep for the ranking stage only |
| Cliff test (found from truth noised to t) | Local recoverability | 128 molecules was noise at t = 20 (autoresearch log) | Sampling cost | Same blind spots as (e), with sampling noise added | Superseded by the ELBO's per-step profile |

Other local facts that shape the protocol:
- In fine-tuning, found is end-to-end. Across runs it correlates .75 with encoder bit precision at epoch 4 (.56 on the
  epoch 3-4 averages). The teacher variants lost both. A fine-tune decoder metric with the model's own encoder cannot
  separate the decoder from the encoder, and should not try to: the bit precision is deterministic and logged
  alongside.
- Under true bits, found saturates for small molecules (about 95%). The pretraining-stage signal lives in medium and
  large molecules, where fine-tune found is only about 1-7%. This explains part of the benchmark's failed transfer. The
  other part is condition mismatch (true against predicted bits), which no metric choice fixes.
- Epoch averaging is only needed while evaluation is noisy. With a precise final evaluation, score `last.ckpt` only.

## 3. Validation with existing checkpoints

The 21 fine-tunes cannot validate a metric against found. Found's retest reliability across them is about .3, so even
a perfect metric would correlate with it at about .55 at most; the weak correlation of `val/graph` with found (−.22)
is therefore not evidence against (e). Use test-retest reliability and decoders with known large gaps instead. All of
this is GPU work for a free night.

1. **Pretraining stage.** Pick about 12 short decoders whose benchmark true found spans 0.4-15.5%: commit40, swapfp,
   absorbing, uniform, base, base-s1, rewire, lr8, rewire-lr8, rewire-lr8-rrwp, lr16-rrwp, steps100b. Add the six 5M
   decoders (5m, norewire, rewire, rewiresched, clean, simencoder). Only decoders loadable with current `src` or a
   saved `code` copy qualify; several short variants have no `code` folder. For each, run the ELBO on 4,096 and truth
   counts with two sampling seeds on 2,048.
   - Pass if Spearman between the ELBO and two-seed found (and p̂) is at least .8 across decoders.
   - Pass if base against s1 sits inside the band set by the retest noise.
   - Controls: `pretrain-short-jointh-cfg`, `-cfg-g0` and `-cfg-g2` have byte-identical `decoder.pt` (same md5) but
     true found of 8.2%, 0.8% and 10.9%. nosolver is another sampling-only change. The ELBO must give identical values
     for the cfg trio, and the sampled metric must separate them. This documents the ELBO's blind spot.
   - Caveat: the short decoders have no `code` copy (only the 5M ones and three fine-tunes do), so check loadability
     with current `src` before planning.
2. **Fine-tuning stage.** Take the final checkpoints compatible with current code: clean-fade2k3, clean-fade3k3,
   fade1k3, fade2k3, fade3k3, simencoder-fade2k3, simencoder-noteacher, pretrained5mrewire-noteacher, -rewiresched,
   sampledbits, fade2k3sampled, recall/precision fades. These have the same architecture; validation never used the
   teacher. Run the ELBO plus four sampling seeds on the 503 held-out molecules (about 7 minutes each). Outputs: the
   per-evaluation SE of each metric; its retest ICC across checkpoints; and whether the ELBO orders the checkpoints like
   the four-seed found. Expect a small true spread (about .3-.5 points), so this is mainly a noise study. Add older
   checkpoints with larger gaps (pretrained-e5 6.9%, pretrained5mnorewire-e5 8.6%) if their code copies load.
3. **Transfer**, weak with 7 pairs. Do the pretraining ELBO under true bits, and under degraded bits, order coconut <
   5m and norewire < rewire ≈ rewiresched ≈ clean ≈ simencoder, as their fine-tunes did?
4. **Training-seed floor.** Once the protocol is fixed, run a second seed of the champion fine-tune and of one short
   pretraining. The ELBO's difference between the seeds is the floor that no evaluation can beat.

Budget: about 1.5 h for step 1's ELBO and sampling on the selected decoders, about 1.5 h for step 2, and one
fine-tune for step 4.

## 4. Minimal code changes (not made)

| File | Change | Size |
|---|---|---|
| `modeling/diffusion.py` | Split `previous` and `previous_hydrogens` into posterior probabilities plus sampling, so the ELBO reuses the same maths (q(x_{t−1} \| x_t, x_0) is the posterior with a one-hot `clean`) | about 15 lines |
| `training/losses.py` | `denoising_elbo(model, batch, tokens, generator)`: for t = 1..50, noise bonds and hydrogens with a seeded generator, no `rewired`, call the denoiser, and sum per molecule the KL between the true and predicted posteriors over upper-triangle pairs plus atoms (t = 1 as a cross-entropy). Return [molecules, steps] so per-step profiles come free. `noise`/`noise_hydrogens` need a `generator` argument (`rand_like` does not take one) | about 40 lines |
| `training/lightning.py` | Validation: replace the random-t, rewired `graph_losses` call with the ELBO (replace, not add); wrap generation in `torch.random.fork_rng` with a fixed seed; add `truth_count` to the rows (the matching candidate's `count`); log `val/truth_rate`, `val/found_at_{1,4}` (unbiased estimator), `val/elbo`, and the class-3 slice. Stratified `fold_rows` (natural products, class-3 proxies from `novel_structures.parquet`, rest random) | about 35 lines |
| `inference/generation.py` | `sample_true_formula(model, tokens, formulas, samples)`: repeat the true formula and call `sample_graphs`, as the benchmark already does, for the true-formula decoder metric | about 15 lines |
| `scripts/adhoc/benchmark_decoder.py` | Becomes the decoder evaluator: molecule list from a file (4,096 fold-0 structures, class-3 flag), ELBO, truth counts, count-weighted Tanimoto, valid and kept per molecule into the rows parquet, plus a paired bootstrap between two row files. Drop the ring and per-size print lines from decisions (keep them in the parquet). Update `scripts/adhoc/INDEX.md` | about 60 lines net |
| `configs/baseline.yaml` | `validation.molecules: 2048`, a fixed `validation.decoder_subset: 512` for per-epoch sampling | 2 lines |

Do not make `found_by_frigid` and `found_by_repair` (FRIGID is off) part of this change. The MRR logs stay for the
ranking stage.
