# ELECTRA-style bit tokens in decoder pretraining

**Status, 2026-11-09.** Research only; nothing built or run on GPU. Local evidence is from the earlier bit-input runs
and three CPU probes on saved encoder logits (section 2). Tags: **[local]** measured here or in a cited run,
**[est.]** judgement, **[memory]** literature recalled without rechecking.

## Short answer

Corrupting the bit tokens without a detection loss has already been tried, as `pretrain-5m-simencoder`, and it
ended level after fine-tuning. Repeating it at d512 is not worth a run. The new part of the idea is an explicit
detector that reads the whole token set and the formula, gates each token, and keeps training on the real
encoder's tokens in fine-tuning. That version has a small, measurable basis. Read it as a test of a premise, not
an expected win:

- **Ceiling.** If the fine-tuned decoder knew which tokens were false, found would rise from 13.4% to 22.9%
  (bit-token probe: false tokens at strength 0) [local].
- **Information beyond the encoder's own score.** Pairwise bit co-occurrence adds nothing. A formula-conditioned
  joint model does add some: a same-formula posterior over a 5% PubChem pool raises the within-top-64 AUC of true
  against false tokens on novel small molecules from .826 to .855. Of that, +.018 comes from the formula alone
  and +.010 from joint structure. On novel S it moves about 4 of 25 high-ranked false tokens below the true
  tokens' 10th percentile [local].
- **Expected effect.** About a sixth of the way to the ceiling: +1-2 points of found and roughly +10-15% relative
  novel p̂ [est.]. That is below the resolution of one 503-molecule fine-tune (novel p̂ standard error about
  .004).
- **First step.** Test the premise without training, at inference: re-weight the strengths with the pool
  posterior and see whether p̂ moves (P0 below). Build the pretrained detector only if it does.

At Kaggle inference, the cheapest use is the same recalibration. It is free with a trained detector, or needs a
PubChem lookup without one. Rank fusion (already measured, not yet adopted) is a prerequisite for any reranking
use ([section 6](#6-use-at-kaggle-inference)).

### Ranked procedures

| Rank | Procedure | Fakes and strengths | Detection loss | Trains | Cost on one 3090 | Expected effect |
|---|---|---|---|---|---|---|
| P0 | **Premise gate, no training**: recalibrate the fine-tuned model's 64 strengths with a cross-fitted logistic score of the logit, the formula-only logit and the same-formula pool posterior; sample on fold 0 | none | none | nothing | about 15-20 min GPU after the queue, plus a Kaggle or local CPU pool lookup | Measures directly whether +.03 AUC of token separation moves p̂. Go or no-go for P1 |
| P1 | **Context detector (ELECTRA proper)**: a 2-layer token mixer over the 64 bit tokens plus a formula token; a per-token detection logit replaces the fixed `gate`; continued pretraining from `decoder-pass-1.pt` on simulated-encoder tokens matched to the measured strengths; the detection loss continues in fine-tuning on the real encoder tokens | Donors: bank neighbours drawn past the nearest ranks, so the prior's Tanimoto to the truth matches the encoder's (.23 novel, .45 relatives); strengths matched to the table in section 2.3; 25% of molecules kept clean | BCE on all 64 bit tokens, λ = .1 | Denoiser plus mixer | Mixer under 2M parameters, negligible; neighbour search about 5-10% at d512 (15-20% at d256). Test: 2 × 40k-step continuations (about 45 min each) + 2 fine-tunes (about 46 min each) ≈ 3 h | +1-2 found, about +10-15% novel p̂ if P0 passes [est.] |
| P2 | **Replaced tokens without a head**: P1's corruption only, no mixer and no detection loss | as P1 | none | Denoiser | as P1, one more arm (about 1.5 h) | Level; simencoder's fine-tunes ended level [local]. Run only as P1's ablation |
| P3 | **Learned generator**: a small masked-fingerprint model (formula + other tokens → bit) proposes the fakes | Generator samples | as P1 | Generator, denoiser, mixer | Generator pretraining about 1 h, plus P1 | Below P1: the encoder's learned generators made fakes that were too easy and did not transfer, while donor fakes are free and realistic [local]. Worth building only as an inference proposer (section 6.4) |

## 1. What the local history settles

| Question | Evidence | Consequence |
|---|---|---|
| Does realistic corruption in pretraining survive fine-tuning? | `pretrain-5m-simencoder` (kNN-prior plus calibrated-evidence tokens): benchmark true found 60.0% against 51.1% and predicted found 7.8% against 3.9%. Fine-tuned without a teacher it reached .0848 / 12.4% on the epochs 3-4 average, against .0862 / 12.5% for clean-fade2k3 ([Bit pretraining](../../validation/runs/bit-pretraining.md)) | Corruption without a head is done. The fine-tune relearns robustness to the real tokens within 5 epochs |
| Was simencoder's corruption realistic? | Its tokens had true / false strengths of .82-.93 / .35-.44 and precision .64 in training. The encoder gives about .68 / .24 and .48 (section 2.3). Its neighbours were chosen by Tanimoto to the true fingerprint (nearest .48), while the encoder's prior-weighted neighbours sit at Tanimoto .23 to the truth on novel S ([Novel signal](../encoder/novel-signal.md)) | Its fakes were too close to the truth, and its strengths too high and too well separated. A rerun must calibrate both |
| Do false tokens matter at all? | Bit-token probe on knngrad: predicted 13.4%, false tokens padded 22.5%, false at strength 0 22.9%, true only 48.5% ([found bottleneck](../encoder/found-bottleneck.md), [rankless night](../../validation/runs/rankless-night.md)) | Yes. False tokens cost about 9 points, and the decoder already ignores them at strength 0, so a better gate is enough; no new attention mechanism is needed |
| Can the decoder's own loss lower false strengths? | `knngrad-live` (graph gradient into the strengths) was rejected; the fixed-form `gate`, sigmoid(10(p − .3)), was adopted in the gate-dedup lineage | The graph loss is too weak a signal for a per-token decision. A dense per-token label is the missing part, which is what a detection loss adds |
| Does the false-token count matter? | Novel S always has about 47 false tokens, uncorrelated with p̂ (r −.02), while false strength costs ×.83 per .1 ([Novel bit misses](../encoder/novel-bit-misses.md)) | Target strength, not count |
| Does the formula fix the bits? | `formbias` (bit bias from the predicted formula) was level on ranking over 4,096 bits ([Encoder screen](../../validation/runs/encoder-screen.md)) | The formula helps inside the top 64 (section 2.2), not in choosing the 64 |
| Classifier-free dropout and guidance | `pretrain-short-jointh-cfg`: 10% of molecules with a null token is free; guidance s = 2 helps with true bits (Tanimoto +.032) and not with predicted ones (found 1.4%) ([Decoder night](../../validation/runs/decoder-night.md)) | Guidance amplifies whatever the tokens say, false tokens included. It needs trustworthy tokens first |
| ELECTRA on the encoder | Donor-peak replaced detection on GeMS-A gave the largest encoder gain (novel true mass +.022 ± .002). Learned generators (64 and 128 wide) did not transfer: detection .988-.989 against .972, fakes too easy ([Encoder pretraining](../../validation/runs/encoder-pretraining.md)) | Use donors, not a learned generator. Watch the detection accuracy as a shortcut alarm |
| Missing true bits | Each missed common bit costs ×.61 on novel S; 87% of missed common bits have no support in any source ([Novel bit misses](../encoder/novel-bit-misses.md#4-decoder-side-levers-for-scoping), [Novel signal](../encoder/novel-signal.md)) | The corruption should also drop some true common bits, as the encoder does (recall about .65) |

## 2. New measurements (CPU, 2026-11-09)

Inputs: saved final logits, priors and truths of `encoder-screen-base` (2,008 fold-0 molecules) and `full-d512-e5`
(503), from `outputs/analysis/novel-signal/{base,full}`. Scripts: `outputs/analysis/electra-bits/` (4 threads, nice
19). AUC is computed within each molecule over its top 64 tokens, true against false, then averaged. Feature
combinations are 2-fold logistic regressions cross-fitted over molecules. Novel means nearest training Tanimoto
< .7; S means under 20 heavy atoms.

### 2.1 Pairwise co-occurrence: nothing

PMI and conditional co-occurrence among the 64 tokens, from 200,000 random structures of the 5M cache, weighted by
strength (`consistency.py`) [local]:

| Score | Novel S AUC ↑ | Novel M | Relatives |
|---|---|---|---|
| Encoder logit | .824 | .818 | .871 |
| Logit + weighted mean PMI | .824 (+.0005 ± .0004) | .818 | .872 |
| PMI alone | .545 | .518 | .593 |

The encoder's false tokens are mostly neighbour bits, so they co-occur with each other as naturally as true bits
do. A token-pair model cannot tell them apart.

### 2.2 Formula-conditioned joint posterior: a real but small signal

For each molecule, every pool structure with exactly its formula (5M cache; 96% coverage, median 61 candidates) is
weighted by exp(fp_ll / T) under the encoder's 4,096 probabilities. The posterior marginal of each token is a
feature (`formula_pool.py`), alongside the formula-only MLP logit from [Novel signal](../encoder/novel-signal.md)
(true formula) [local]:

| Score | Novel S AUC ↑ | Novel M ↑ | Novel ↑ | Relatives ↑ |
|---|---|---|---|---|
| Logit | .826 | .819 | .818 | .871 |
| + formula logit | .844 | .829 | .833 | .869 |
| + formula + pool posterior | **.855** | **.836** | **.844** | **.887** |
| Pool beyond formula (paired) | +.010 ± .002 | +.007 ± .002 | +.011 ± .001 | +.019 ± .002 |

The best same-formula pool structure has median Tanimoto .405 to the truth on novel S, and .545 on relatives.

| Novel S false tokens above the true tokens' 10th percentile ↓ | Count of 47.2 |
|---|---|
| Logit | 25.2 |
| + formula | 22.9 |
| + formula + pool | 21.2 |

What this means for a detector:
- It can only use what the decoder sees beyond the encoder's score: the formula, and what a structure model knows
  about which bit sets co-exist under that formula.
- A 5% pool with about 60 isomers per formula already recovers +.03 AUC. A detector trained on 85.8M structures
  could do better, but it faces the same limit: the false tokens describe a real, coherent neighbour.
- The gain is smallest on novel M and largest on relatives. Relatives behave like a retrieval case.

### 2.3 Strengths the fakes must match

Top-64 strengths p = sigmoid(logit) of `full-d512-e5`'s encoder (`strengths.py`) [local]:

| Slice | True tokens / 64 | True p mean (10/50/90%) | False p mean (10/50/90%) | False share at ranks 1-16 / 17-32 / 33-64 |
|---|---|---|---|---|
| Novel S | 17.1 | .53 (.11 / .51 / .99) | .17 (.04 / .11 / .37) | .38 / .75 / .90 |
| Novel | 22.6 | .58 (.16 / .59 / .99) | .23 (.06 / .18 / .48) | .28 / .63 / .84 |
| Relatives | 37.1 | .72 (.27 / .83 / .99) | .25 (.05 / .19 / .54) | .09 / .31 / .64 |
| All | 30.9 | .68 (.22 / .76 / .99) | .24 (.06 / .18 / .51) | .17 / .45 / .73 |

The `encoder-screen-base` encoder gives the same table within .03. True strengths are bimodal: a quarter of novel
S true tokens sit below .22, which the fixed gate (centre .3) already suppresses together with the false ones. A
strength-only detector has AUC about .82-.87 here. That is the baseline the detector must beat, and the shortcut
alarm: detection accuracy near the strength-only level means the context is unused.

## 3. Why a detector could work where simencoder did not

- Simencoder taught the decoder to tolerate noise. The fine-tune teaches that too, from the real noise, so the
  pretraining head start was erased. A detector teaches a separate capability: deciding per token, from context,
  how much to trust it. The probe shows this capability is worth up to 9 points of found. `knngrad-live` shows the
  graph loss cannot learn it on its own.
- Today the token values never see each other. In `graph.py` the nodes cross-attend to the tokens, and nothing
  updates the tokens. The gate reads only the token's own p. So the decoder has no place where formula and set
  context can re-weight a token before it is attended. A token mixer adds that place.
- Pretraining matters because the fine-tune has about 30k labelled structures, while the joint knowledge in 2.2
  comes from tens of millions. ELECTRA's point is the same: a dense per-token loss over every position learns
  more per example than a sparse objective [memory].
- The detector's information is bounded, though: section 2.2 gives about +.03 AUC. Expect a small effect.

## 4. Procedures

### P0. Premise gate without training (do first)

**Result, 2026-11-09: level on both checkpoints, so P1 is not built.** `pool-recal` − `pred` p̂ +.0007 ± .0021
(`ft-clean`) and −.0011 ± .0019 (`ft-nopair`), a share of .01 and −.01 of the way to `strength-oracle` (p̂ ×3.2 and
×3.0). Token AUC rose .014-.021 but both strengths rose with it. Rows and summaries: `outputs/training/p0-ft-*/`;
analysis in [False strength](../encoder/false-strength.md).

- **Change.** In a copy of `scripts/adhoc/probe_bit_tokens.py`, add a condition `pool-recal`. Same top-64 indices,
  strength q = the cross-fitted logistic score from 2.2 (logit + formula logit + pool posterior at T = 1, 4, 16).
  Use the true formula, as the probe does. Run it on the `ft-nopair` and `ft-clean` checkpoints, with conditions `pred`,
  `pool-recal` and `strength-oracle`. Record per-molecule truth counts so p̂ is available, not only found.
- **Data.** The pool posterior needs the encoder's 4,096 logits for the 503 molecules, which the probe already
  computes, plus the same-formula pool lookup (`formula_pool.py`, under a second on CPU with sparse on-bits; no
  formula reaches the 20,000-candidate cap).
- **Weights.** Cross-fit the logistic over the 503 molecules themselves (2 folds by structure, each half scored by
  weights fitted on the other half), on the probed checkpoint's own logits. The `base` arrays come from the
  `encoder-screen-base` encoder, not from either fine-tune, and they contain all 503 probe molecules, so weights
  fitted there would be in-sample and on another logit scale. Molecules without a same-formula pool candidate
  (about 4%) keep their predicted strengths.
- **Script.** [`probe_pool_recalibration.py`](../../../scripts/adhoc/probe_pool_recalibration.py), launched by the
  experiment queue; rows and `summary.md` land in `outputs/training/<run>/`. p̂ is `val/truth_rate`'s estimator,
  but sampled from the true formula, so its level differs from the logged validation value.
- **Read.** p̂ and novel p̂ of `pool-recal` against `pred`, paired by molecule.
  - Moving a fifth or more of the way to `strength-oracle` passes.
  - Level means token separation of this size does not convert, and P1 is not worth building.
- **Caveat.** The decoder was fine-tuned on the encoder's p, not on q. A level result could partly reflect that
  mismatch. q is a calibrated probability on the same scale, so the mismatch should be small.

### P1. Context detector, pretrained and kept in fine-tuning

**Corruption** (in `training/pretraining.py`, replacing `bit_tokens` for corrupted molecules):
- Start from simencoder's `simulated_probabilities` (`outputs/training/pretrain-5m-simencoder/code`).
- Change the neighbour draw: take 32 neighbours at random from bank ranks 1-512 rather than the top 32, so the
  prior's weighted Tanimoto to the truth is about .23 (novel) to .45 (relatives). Draw the difficulty per
  molecule.
- Lower the evidence range (for example [.25, 8]) until a 256-molecule CPU calibration matches the table in 2.3:
  - precision about .48 overall and .26 on small molecules;
  - true mean strength .68 and false .24;
  - recall about .65, which also drops some common true bits.
- Keep 25% of molecules clean (top 64 of the true fingerprint, strength 1, padded), as in the champion, to keep
  true-fingerprint fidelity.
- Optionally keep 10% null-token molecules for later guidance.

**Detector** (in `modeling/graph.py`, as `GraphDenoiser.bits`, so the `denoiser.` prefix covers it in
`DECODER_PREFIXES` and in the fine-tune's `decoder_weights` load):
- A formula token `Linear(10, 256)` of the element counts.
- 2 transformer layers over [formula token, 64 bit tokens] at `model.dim` 256.
- A residual output to the token values, zero-initialised.
- Detection logit = `Linear(256, 1)(h)` (zero-initialised) + slope·(p − centre), with slope and centre initialised
  to 10 and .3. This moves the existing `gate_slope` and `gate_centre` out of `BitPredictor`, so the detector
  replaces the gate rather than stacking on it.
- Token values = (embedding + strength(p) + residual) · sigmoid(detection logit).
- Run it once per molecule and formula, outside the 50 diffusion steps:
  - at the start of `graph_losses`;
  - in `sample_graphs` and `refine_drafts`, after `tokens.select(owned)`, with the sampled formulas.
- Spectrum tokens in the fine-tune pass through unchanged. The bit tokens are the last `TOP_BITS` positions.

**Loss.** BCE of the detection logit against "token is a true bit", over the bit tokens of corrupted molecules,
weight λ = .1. Log the detection AUC and the strength-only AUC every `LOG_STEPS` (two scalars). In fine-tuning, the
same BCE runs on the real encoder tokens: the labels are `fingerprints.gather(chosen.indices)`. The teacher-faded
tokens are mostly true at the start, which is harmless.

**Compatibility with the resume and extend schedule.**
- New parameters break a Lightning `--resume` from `last.ckpt`: the AdamW state no longer matches.
- Instead, warm-start. Load `decoder-pass-1.pt` with `strict=False` into a new `DecoderPretraining` run (a small
  path: `paths.decoder_weights` in pretraining). Start the rate at the schedule's pass-2 value, 2e-4, decaying as
  `pass_decay`.
- The zero-initialised mixer and the gate initialised to the current one make step 0 behave exactly like
  `decoder-pass-1.pt`.
- If P1 is adopted, pass 2 of `pretrain-full-d512` runs as this warm-started run rather than a resume.

**Cost** [est.]:
- Mixer: about 1.6M parameters on 65 tokens per molecule. Negligible next to the 512-wide pair updates.
- Neighbour search over a 131k bank: [B, 4096] × [4096, 131k] per step. It cost 15-20% at d256; at d512's 18
  steps a second, about 5-10% (16-17 steps a second). Bank 1 GB of GPU memory, against 6.7 GiB peak.
- A full extra pass: about 13 h instead of 12 h.

### P2. Corruption without the head

P1's corruption alone, with the current gate. This is simencoder recalibrated. Its only role is P1's ablation, to
separate "calibrated corruption" from "detection". Prior expectation: level.

### P3. Learned generator as the fake source

- **Change.** A masked-fingerprint model, the ELECTRA generator, at half the mixer's width. It predicts masked
  bits of a molecule from its formula and its other on-bits. Its samples replace donor fakes.
- **Not recommended for training.** The encoder's learned generators produced fakes easier than donors.
  Fingerprint donors are real molecules and already plausible, and they cost one bank search.
- **Use.** The same model can propose missing common bits at inference (6.4).

## 5. Cheap test

1. **P0** on `ft-nopair`: 15-20 minutes of GPU after the overnight queue. Stop here if `pool-recal` is level with
   `pred` on p̂.
2. **Two warm-started continuations** from `decoder-pass-1.pt` on the full cache, 40k steps each (about 45 min),
   with the sampler reseeded so both arms see the same fresh structures:
   - control: clean bits, today's code;
   - treatment: P1.
   A 5M from-scratch d512 run would confound scale with the change and needs its own clean twin (2 × 2 h), so
   continuation is cheaper and cleaner.
   - Sanity check: the decoder benchmark's true found must not drop more than 5 points.
   - Shortcut alarm: detection AUC must clearly beat strength-only AUC on held-out corrupted batches.
   - The benchmark's predicted rows do not predict fine-tuning ([Pretraining bit inputs](../bit-inputs/pretraining-bits.md#3-evaluation-protocol)).
3. **Fine-tune both** with the `ft-nopair` recipe (about 46 min each). Judge the treatment against the control
   continuation on final-epoch p̂ and novel p̂, paired by molecule; report against `ft-nopair` too. Also read the
   novel S strength gap (true minus false gated strength) and rare recall of the gated tokens. The detector must
   not silence true rare bits.
4. **Resolution.** The expected gain (novel p̂ +.002-.003) is under one standard error at 503 molecules. If the
   treatment is within ±2 standard errors, re-validate both checkpoints on 2,048 molecules, as the encoder-screen
   decision rule does.
5. Add P2 as a third arm only if P1 wins, to attribute the gain.

Total: about 3 h of GPU for steps 2-3, plus about 1.5 h for P2.

## 6. Use at Kaggle inference

Budget: about 400 hidden molecules, 9 hours, 25 guesses, MRR@25 ([Competition](../../metadata/competition.md)).
Current path (`scripts/pipeline/predict.py`, `inference/generation.py`):
- encoder, then formula draws, then 64 diffusion samples per molecule (`generation.samples`);
- optional FRIGID drafts with t=5 repair (off);
- `rank_by_count` (formula match, then count).

Throughput was measured at about 42 samples a second on the 3090 for the 256-wide decoder. At d512 [est.]:
- about 25 samples a second on the 3090, and about 5-8 on a T4;
- 400 × 64 samples take about 1 h on a T4, which leaves roughly 5× headroom.

| Rank | Use | What changes at inference | Expected effect | Kaggle cost | Offline test on fold 0 |
|---|---|---|---|---|---|
| 1 | **Detector gate before sampling** | P1's detector runs once per (molecule, sampled formula) and gates the 64 tokens. No ELECTRA model needed for a version of it: the P0 pool recalibration does the same with a PubChem same-formula lookup | Same as P1 / P0: +1-2 found, about +10-15% novel p̂ [est.]. Formula-dependent, so each sampled formula gets its own gating (wrong formulas get different gates, which is harmless) | Negligible with the detector. Without it, the pool lookup is CPU numpy (seconds per molecule) plus shipping the 5M on-bit cache (about 0.5 GB) in a Kaggle dataset | P0 above; then `validate_checkpoint.py` at 64 samples with the gate on and off |
| 2 | **Rerank with detector-calibrated probabilities** | Replace p by the detector's q in fp_ll, inside the rank fusion score + 2·ln(count) + 0.02·fp_ll ([Generation audit](../evaluation/generation-audit.md#i1-rank-fusion-score--2lncount--002fp_ll)) | The fusion itself was +20% MRR at 64 samples under 30 atoms (measured, not adopted). With q, fp_ll orders the tokens better (AUC +.03), so expect a small extra gain on top, mostly on relatives. A detector cannot score a candidate against the spectrum: it scores token sets against a formula, and every candidate agrees with its own fingerprint | Negligible: fp_ll per candidate from vectors already in memory | Adopt fusion first (I1) at 64 samples. Then compare fp_ll under p and under q on the same candidate pools: no resampling, CPU only once the candidates and their bits are saved |
| 3 | **Generator-proposed bit sets (query diversity)** | Per sample: keep the detector-trusted core, drop low-trust tokens, add 1-3 bits drawn from P3's generator given the formula and core (mostly substituent and position bits, the encoder's typical misses) | Targets borderline novel S molecules: 13 of 27 hit novel molecules were hit in 1 of 16 samples, and each missed common bit costs ×.61 [local]. But per-sample sets (`sampledinfer-e5`) were behind at 16 samples. Expect level to slightly positive at 64+ samples with fusion [est.] | Negligible compute; needs P3's generator (about 1 h of training) | Validate 64 samples, deterministic against per-sample sets with the same diffusion seeds, ranked by fusion; read novel S p̂ and the truth's sample count |
| 4 | **Iterative re-conditioning** | Round 1 samples 32. Per token, measure support: the fp_ll-weighted share of formula-matched candidates containing it. Fold the support into the strengths, then sample 32 more and pool the candidates | The decoder's own samples act as the pool in 2.2, but they are drawn from the same tokens, so the evidence is partly circular and tends to sharpen the strongest tokens. The generation audit found corrector-style re-noising hurt (found 38.3% against 47.7%). Expect level [est.] | 2× the cost of 32 samples, so the same total as 64 | Same 64-sample budget: one round of 64 against 2 × 32 with re-conditioning, paired seeds |

Not recommended:
- **Guidance with the detector**: unconditional = suspected-false tokens only. Guidance did not help predicted bits
  even at s = 2, and it doubles the cost.
- **Using the discriminator as a spectrum likelihood**: it never sees the spectrum.

The same-formula pool posterior is close to the backlog's database retrieval ("Known structures"). Its candidates
could also be added directly as guesses. That is a separate decision, outside this note.

## 7. Risks

- **The fine-tune erases it.** This is the simencoder result. Mitigation: the detection loss continues in
  fine-tuning on real labels. If the gain exists, it should show as a larger true-minus-false gated strength gap at
  the final epoch, which is measurable even when p̂ is noisy.
- **Small information ceiling.** The measured signal is +.03 AUC, half of it from the formula. A decoder that
  already conditions on the formula may get part of that implicitly. P0 checks whether any of it converts.
- **Penalising novelty.** A chemistry prior learned on PubChem discounts unusual bit combinations, and novel
  natural products are exactly those. The pool signal was weakest on novel M (+.007). Guardrails: novel rare
  recall of the gated tokens and novel p̂.
- **Easy fakes.** If the strengths of fakes and true bits separate more than the encoder's, the detector learns
  the strength and ignores context. This was the encoder's learned-generator failure. Match the 2.3 table and
  log the strength-only AUC beside the detector's.
- **Wrong formula at inference.** About 10% of sampled formulas are wrong. A formula-conditioned gate then
  suppresses true bits, but those samples cannot be the truth anyway.
- **Schedule cost.** Warm-starting loses the AdamW moments of pass 1. Measure the treatment against a
  warm-started clean control, not against a resume.
- **Clean fidelity.** Simencoder raised true found rather than lowering it. The 25% clean molecules guard this
  anyway.

## 8. Literature

- **ELECTRA** (Clark et al. 2020, arXiv 2003.10555) [memory]:
  - A discriminator detects replaced tokens at every position, which is more sample-efficient than masked-LM
    loss on 15%.
  - The generator should be weaker than the discriminator (about 1/4-1/2 of its width). Too strong a generator
    hurts, and uniform random replacement is clearly worse.
  - The discriminator loss weight was 50.
  - Here: fakes must be hard but realistic, which donors give for free (also the local encoder result). A
    weight of 50 rescaled the masked-LM against BCE; our graph loss and BCE are of similar size, hence λ = .1.
- **Condition augmentation in cascaded diffusion** (Ho et al. 2021, 2106.15282): noise on the upstream
  condition, best when matched to the upstream error. Already used as the rationale for simencoder
  ([Pretraining bit inputs](../bit-inputs/pretraining-bits.md)).
- **Stable Video Diffusion** (2311.15127) [memory]: Gaussian noise on the conditioning frame, with its level as an
  input. That is the same "tell the model how reliable the condition is" idea our strength input implements.
- **Classifier-free guidance** (Ho and Salimans 2022, 2207.12598) and **CADS** (Sadat et al. 2024, 2310.17347)
  [memory]: condition dropout trains an unconditional mode; CADS anneals noise into the condition at sampling for
  diversity. CADS is the image analogue of query diversity (6.3). Locally, guidance did not help predicted bits.
- **Label-noise robust conditional generators** [memory]:
  - RCGAN (Thekumparampil et al. 2018) and rGAN (Kaneko et al. 2019) model the label corruption with a known
    transition matrix inside the conditional GAN.
  - Label-noise robust diffusion (Na et al., ICLR 2024) reweights the conditional score by the estimated
    transition.
  - Common thread: estimate how the condition was corrupted and correct for it, rather than only training under
    noise. That is what a detector or calibrated gate does per token.
- **MS-specific corruption-aware decoders** (CoRe-Gen, MARLIN, MSNovelist): summarised in
  [Pretraining bit inputs](../bit-inputs/pretraining-bits.md#1-literature-and-principle). All train under
  corruption. None adds a detection loss, and none reports the gain after a fine-tune on predicted bits from the
  same encoder.
- **Reranking by fingerprint agreement** (MSNovelist, FRIGID): the basis of rank fusion. See
  [Generation audit](../evaluation/generation-audit.md).
