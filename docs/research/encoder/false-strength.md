# False strength: what sets it, and what lowering it can buy

**Status, 2026-11-10.** Experiment 1 ran: silencing a fifth of false tokens recovers .16 of the full gain, so
experiment 2 was built; the learned detection gate was level on the clean re-validation and not adopted. Results:
[dose-response](../../validation/runs/staged-fine-tunes.md#strength-dose-response-sd-ft-clean-warm), [gate decision](../../validation/runs/gate-night-2026-11-09.md#gate-decision).
The analysis below is of 2026-11-09: analysis plus one GPU probe script that had not been run
([`probe_strength_dose.py`](../../../scripts/adhoc/probe_strength_dose.py), experiment 1). No source, config or queue
changes. The CPU work ran at nice 19 on 4 threads.

Sources:
- Re-validation rows of `rv-ft-{nopair,clean,clean-warm}`: 2,008 fold-0 molecules, 32 samples
  (`outputs/training/rv-*/fold-0/validation/epoch-0.parquet`).
- Per-epoch rows of `encoder-screen-{base,pre-clean}` and `ft-{nopair,clean,clean-warm}`.
- P0 rows and summaries: `outputs/training/p0-ft-{clean,nopair}/` (503 molecules, 16 samples, true formula).
- `encoder-screen-base`'s saved 4,096 logits, kNN prior, spectrum term, truths and per-spectrum neighbours for the
  same 2,008 molecules: `outputs/analysis/novel-signal/{base,base_nb}/`
  (provenance in [Novel signal](novel-signal.md)).
- The same-formula pool of the P0 script (`data/prepared/pretraining-v1.1-4a732d200b2c`), and the training formulas and
  fingerprints (`data/prepared/structures-v1-8b38dd6ea23b`).

Scratch scripts are `fs1`-`fs9` in the session scratchpad. Tags: [local] measured here; [est.] estimate; [memory]
literature recalled, not re-fetched.

Definitions:
- **False strength** (`strength_false`) is the mean p = σ(logit) over the false tokens among the 64 bit tokens.
- **False mass** is the sum of those p, that is false tokens × false strength.
- **Token AUC** is true against false within one molecule's 64 tokens, then averaged over molecules.
- Novel means nearest training Tanimoto < .7. S < 20 heavy atoms, M 20-29, L ≥ 30.
- Differences are paired by molecule (library, structure), ± standard error.

## Short answer

1. **False strength is a ranking limit, not miscalibration.**
   - Within the 64 tokens the encoder is calibrated: each p bin's true rate is within .05 of its p. Relatives' mid
     bins are slightly under-confident (p .39 → .49 true).
   - A cross-fitted temperature on the 64 tokens *raises* false strength (+.019), so post-hoc calibration points the
     wrong way.
   - Token AUC is .846 overall, .823 on novel S and .889 on relatives S. Within the 64, the kNN prior alone ranks as
     well as the final logit (.848); the spectrum term alone gives .60.
   - 62% of the false mass sits on neighbour bits with prior .1-.5. These are chemically plausible: bits whose
     environment needs an element absent from the true formula carry only .02-.04 of it.
2. **The encoder-only stage's +.008 is a composition effect.**
   - Stage 2 puts 0.76 more true bits into the 64. They displace the weakest false tokens, so the mean over the
     remaining false tokens rises.
   - The false mass is unchanged: −.04 ± .04 of 7.8. True mass in the 64 rises by +1.40 ± .07.
   - The rise sits on M and L molecules (novel L +.018), where p̂ is near 0. Novel S is +.002 ± .002 and relatives S
     −.004 ± .002.
   - Within molecules, Δp̂ follows Δ true strength and Δ recall (r +.23 each), not Δ false strength (r −.08).
3. **The cross-molecule claims overstate the lever.**
   - On the 316 novel S molecules, false strength correlates with p̂ at −.28 to −.33. It correlates with atoms at
     +.67.
   - Controlled for atoms and recall, the partial correlation is −.04 to −.07. Relatives S keep −.17 to −.29.
   - The molecule fixed-effect fit over 12 fine-tunes gave ×.92 ± .06 per +.1 on novel S
     ([GeMS pretraining gain](gems-pretraining-gain.md#14-multiplier-framing-local)). The ×.83 / ×.39 come from one
     run's cross-molecule fit on 81 / 65 molecules.
4. **P0 gives a large ceiling, and a realistic AUC gain buys none of it.** `strength-oracle` (true tokens at 1,
   false at 0) multiplies p̂ by 3.0-3.2 and novel p̂ by 4.8-7.0. `pool-recal` raised token AUC by +.014 / +.021 and
   moved p̂ by +.0007 ± .0021 / −.0011 ± .0019 (shares .01 and −.01). Both P0 gates read level.
5. **No measured information source separates the false tokens much better than p does.** Each was tried as a
   cross-fitted re-scorer on the base encoder:
   - encoder-side features through an MLP (spectrum and prior terms, rarity, neighbour similarity, spectra count):
     AUC +.014, novel S +.011;
   - agreement of the per-spectrum priors: +.008, novel S −.003;
   - the formula: the P0 logistic weight is about 0;
   - the same-formula pool: +.014 to +.03.

   As a confident silencer, the pool zeroes false and true tokens at about the same ratio as a threshold on p, which
   the gate already applies: on novel S, 4.2:1 for the pool alone and 5.9:1 for the pool with p < .3, against 4.1:1
   for p < .1.
6. **Recommendation.**
   - **Experiment 1:** measure the exchange rate between partial separation and p̂ before building anything. This is
     a no-training dose-response probe on `ft-clean-warm`, about 1 h of GPU.
   - **Experiment 2:** a fine-tune-time detection gate. Build it only if experiment 1 shows that silencing a fifth
     of the false tokens converts about proportionally.
   - Reject loss reweighting, label smoothing, temperature, rank inputs and shortening stage 2 on existing evidence
     (section 4).

## Recommended experiments

| Rank | Experiment | Question | Cost | Expected effect |
|---|---|---|---|---|
| 1 | **Strength dose response, no training.** `scripts/adhoc/probe_strength_dose.py` on `ft-clean-warm` | How much p̂ does partial false-token separation buy? Does confident silencing beat a diffuse shift at equal AUC? Does post-hoc sharpening help? | About 1 h GPU: 6 conditions, 1,348 molecules under 30 heavy atoms (.92 of the 2,008's p̂), 32 samples | `false-zero-all` sets the false-side ceiling, likely most of P0's ×3. `false-zero-fifth` (AUC +.031, the most any measured source reaches) [est.]: share .05-.15 of that, given P0's flat +.02 AUC. `temperature`: level or negative |
| 2 | **Fine-tune-time detection gate, only if 1 passes.** It replaces `gate_slope`/`gate_centre` with a per-token detection logit, trained in fine-tuning with BCE on token truth | Can a learned detector, which sees the formula, the other tokens and the spectrum tokens, reach the AUC or silencing level that experiment 1 says converts? | Code about 60 lines; one `ft-clean-warm`-recipe fine-tune (about 50 min) plus 2,008 × 32 re-validation (about 40 min) | Bounded by information at AUC +.015-.03 [local]. p̂ gain ≈ experiment 1's `false-zero-fifth` gain × (achieved AUC gain / .031) [est.] |

### Experiment 1: dose-response probe

Queue line (runner format):

```
sd-ft-clean-warm||--checkpoint outputs/training/ft-clean-warm/fold-0/checkpoints/last.ckpt --validation.molecules 2048 --generation.validation-samples 32|scripts.adhoc.probe_strength_dose
```

- **Setup.** The probe uses P0's machinery: the checkpoint's own encoder and kNN memory, the true formula and the same
  top-64 indices. The diffusion seed is the same for every condition. Only the 64 strengths change:

| Condition | Strengths | Token AUC ↑ | True strength ↑ | False strength ↓ |
|---|---|---|---|---|
| `pred` | p | .843 | .610 | .224 |
| `false-zero-all` | false tokens 0, true p | 1.000 | .610 | 0 |
| `false-zero-half` | a random half of the false tokens 0 (nested with the fifth) | .921 | .610 | .112 |
| `false-zero-fifth` | a random fifth of the false tokens 0 | .874 | .610 | .180 |
| `false-shift` | every false logit lowered by one shift, matched to the fifth's AUC (0.21 nats on the base arrays) | .874 | .610 | .196 |
| `temperature` | σ(logit / T), with T matched to `false-shift`'s false strength (T .82); AUC unchanged | .843 | .612 | .196 |

  The values are from the CPU check on `encoder-screen-base`'s arrays, restricted to under 30 atoms. The probe
  recomputes the shift and T on the checkpoint's own strengths.
- **Strength 0 is not removal.** `ft-clean-warm`'s learned gate is σ(9.86 (p + .073)): .67 at p = 0, .92 at
  p = .17. The fine-tunes opened the initial gate σ(10 (p − .3)) to a centre of −.04 to −.07. The decoder reads the
  strength mostly through the additive `strength` embedding. P0's oracle used the same convention.
- **Decision rules, set before the run.** Each read is paired by molecule, on p̂ and on novel p̂.
  - **Share** = Δp̂(`false-zero-fifth`) / Δp̂(`false-zero-all`). A proportional response would give .2.
    - Share < .1: partial separation does not convert. Close the false-strength line: P1, pool, formula and
      calibration re-scorers. Only near-complete separation pays, and no measured source provides it.
    - Share ≥ .2: a detector that puts a fifth of the false tokens at 0 without touching true ones is worth
      Δp̂(fifth). Go to experiment 2.
    - Between .1 and .2: experiment 2 only if Δp̂(fifth) > 2 standard errors.
  - **`false-zero-fifth` − `false-shift`** > 2 standard errors: the value is in confident silencing, not AUC. Judge
    detectors by the fraction of false tokens they put near 0 at a true-token loss ≤ .03, not by mean AUC.
  - **`temperature` − `pred`** ≤ +1 standard error: post-hoc monotone recalibration is closed for good.
  - **`false-zero-all` against P0's `strength-oracle`** (on another checkpoint) shows how much of the ×3 comes from
    the false side.
- **Checks done on CPU.**
  - The strength builders on the base arrays: true tokens are unchanged, the fifth's zeros sit inside the half's,
    and the AUC and false-strength matching converges.
  - The summary on synthetic rows.
  - `--help`, `ruff`, and the `ft-clean-warm` checkpoint's `fingerprint`, `graph`, `model` and `diffusion` sections
    against `configs/baseline.yaml`: they match.

### Experiment 2: detection gate in fine-tuning (conditional)

- **Change.** This is P1's detector from [ELECTRA bit pretraining](../decoder/electra-bit-pretraining.md#p1-context-detector-pretrained-and-kept-in-fine-tuning)
  without the decoder-pretraining continuation, which P0 ruled out.
  - Inputs: a formula token (`Linear(10, dim)`) and 2 transformer layers over [formula, 64 bit tokens], with one
    cross-attention to the spectrum tokens.
  - Detection logit = zero-initialised head + slope · (p − centre), so step 0 equals today's gate.
  - Token values = (embedding + strength(p)) · σ(detection logit).
  - Loss: BCE of the logit against `fingerprints.gather(chosen.indices)`, λ = .1, from the first fine-tune step.
  - It runs once per (molecule, formula) in `graph_losses`, `sample_graphs` and `refine_drafts`.
  - It moves `gate_slope`/`gate_centre` out of `BitPredictor`, so it replaces the gate rather than stacking on it.
- **Why only after 1.**
  - The detector's extra inputs are the ones measured here: the formula (≈ 0), the token set (pool +.01, PMI 0,
    [ELECTRA bit pretraining](../decoder/electra-bit-pretraining.md#2-new-measurements-cpu-2026-11-09)), and the
    spectrum (the MLP's +.014 and the bag-of-peaks probe's +.003, [Novel signal](novel-signal.md)).
  - So it can reach about +.015-.03 AUC. P0 shows +.02 AUC in a diffuse form buying nothing.
- **Read.**
  - Logged detection AUC against the strength-only AUC on validation; the shortcut alarm is detection ≈ strength.
  - The fraction of false tokens with gate < .2 at a true-token loss ≤ .03.
  - p̂ and novel p̂ at 2,008 × 32 against `rv-ft-clean-warm`, paired.
  - Guardrails: bit recall, true mass, rare recall and formula top-1 are untouched by construction, because the
    selection and the logits are unchanged. Check them anyway.

## 1. What sets false strength

**Mechanism** (`modeling/bits.py`, `modeling/encoder.py`, `training/lightning.py`):
- logit = spectrum term + logit(clamp(prior, .01, .99)).
  - The spectrum term is the mean over spectra of a per-bit log-mean-exp over peaks.
  - The prior is the exp(40 · cos)-weighted vote of 32 neighbours, averaged over spectra.
- Plain BCE over all 4,096 bits trains the logit. The tokens are the top 64 by p, with p detached, so the decoder's
  loss never reaches the logits.
- The decoder sees (embedding + Linear(p)) · σ(slope (p − centre)), with slope and centre learned.

**Calibration within the 64** (`encoder-screen-base`, 2,008 molecules) [local]:

| p bin | Share, all | True rate, all | True rate, novel S | True rate, relatives |
|---|---|---|---|---|
| < .05 | .050 | .038 (p .030) | .046 | .030 |
| .10-.20 | .187 | .160 (p .150) | .141 | .185 |
| .30-.50 | .153 | .421 (p .391) | .345 | .485 |
| .50-.70 | .103 | .643 (p .597) | .549 | .707 |
| .90-1 | .190 | .970 (p .972) | .925 | .976 |

- Σp over the 4,096 bits / on-bits is .99-1.02 at the final epoch of every fine-tune and screen.
- Novel S is mildly over-confident at high p. Relatives are under-confident in the middle. That is slice-dependent
  miscalibration, not a global one, and it is ranking-neutral within a molecule.

**Ranking within the 64** [local]:

| Score | All AUC ↑ | Novel S ↑ | Novel M ↑ | Relatives S ↑ |
|---|---|---|---|---|
| Final logit | .846 | .823 | .818 | .889 |
| Prior alone | .848 | .812 | .816 | .896 |
| Spectrum term alone | .599 | .639 | .619 | .610 |
| Cross-fitted weights on spectrum and prior | +.004 ± .001 | −.003 ± .001 | +.002 ± .001 | +.005 ± .002 |
| MLP on all encoder-side features | +.014 ± .001 | +.011 ± .003 | +.009 ± .003 | +.024 ± .004 |

The spectrum term's low AUC is partly selection: a token with a low prior needs a high spectrum term to enter. The
additive weighting is close to the cross-fitted optimum.

**Where the false mass comes from** [local]:

| Slice | False tokens | False strength ↓ | Mass share, prior ≥ .5 | Mass share, prior .1-.5 | Mass share, prior < .1 | Element-impossible mass share |
|---|---|---|---|---|---|---|
| All | 33.4 | .247 | .34 | .62 | .05 | .022 |
| Novel S | 47.3 | .170 | .28 | .61 | .10 | .042 |
| Novel L | 35.3 | .339 | .33 | .65 | .01 | |
| Relatives S | 38.6 | .165 | .28 | .60 | .11 | |

Token-weighted means; the per-molecule means in the other tables run about .03 higher. "Element-impossible" means
bits that occur only with an element (≥ 99.5% of training occurrences) the true formula lacks. Only N and O bits
qualify.

## 2. Why the encoder-only stage raises it

`ft-clean-warm` − `ft-clean`, 2,008 molecules [local]:

| Slice (n) | False strength ↓ | False tokens ↓ | False mass ↓ | True mass in the 64 ↑ | True strength ↑ | Σp / on-bits | p̂ ↑ |
|---|---|---|---|---|---|---|---|
| All (2,008) | +.0079 ± .0017 | −.76 ± .08 | −.04 ± .04 | +1.40 ± .07 | +.027 ± .002 | −.010 ± .002 | +.0109 ± .0015 |
| Novel S (316) | +.0022 ± .0016 | −.32 ± .12 | +.02 ± .08 | +.65 ± .09 | +.023 ± .005 | −.017 ± .007 | +.0152 ± .0047 |
| Novel M (428) | +.0110 ± .0022 | −.86 ± .17 | +.16 ± .10 | +1.05 ± .12 | +.018 ± .004 | −.017 ± .005 | +.0029 ± .0012 |
| Novel L (180) | +.0178 ± .0054 | −1.84 ± .44 | −.34 ± .23 | +2.29 ± .32 | +.031 ± .006 | −.015 ± .007 | +.0007 ± .0005 |
| Relatives S (191) | −.0035 ± .0023 | −.36 ± .10 | −.17 ± .09 | +1.40 ± .14 | +.043 ± .005 | −.005 ± .008 | +.0414 ± .0099 |
| Relatives M+L (893) | +.0089 ± .0035 | −.73 ± .12 | −.06 ± .07 | +1.66 ± .12 | +.028 ± .002 | −.003 ± .003 | +.0088 ± .0018 |

- **No over-confidence.** Σp / on-bits fell, so stage 2 did not inflate the probabilities. The 5 extra BCE epochs
  made the encoder *more* conservative overall.
- **No relatives memorisation.** The rise is at least as large on novel molecules (+.009) as on relatives (+.007),
  and it is absent on relatives S.
- **The over-epoch view agrees.**
  - In every run (encoder screens, `ft-*`), false strength stays at .26-.28 from epoch 1 to 4, while false mass
    falls (for example 8.49 → 7.99 in `encoder-screen-pre-clean`).
  - `ft-clean-warm` starts at the screen's level and stays there.
- **Within-molecule correlates of Δp̂** (molecules with p̂ > 0 in either run): Δ false strength −.08 (novel S −.02),
  Δ true strength +.23, Δ recall +.23, Δ rare recall +.22.

## 3. How much false strength matters

**Cross-molecule association** (each row a fine-tune, 2,008 molecules; partial correlations with p̂) [local]:

| Run | Novel S: r(false strength, p̂) | Given atoms | Given atoms and recall | Relatives S: r | Given atoms and recall |
|---|---|---|---|---|---|
| ft-nopair | −.33 | −.15 | −.04 | −.38 | −.17 |
| ft-clean | −.32 | −.16 | −.05 | −.45 | −.29 |
| ft-clean-warm | −.28 | −.14 | −.07 | −.47 | −.29 |

On novel S, false strength mostly marks size and recall. On relatives S a residual remains: this is the retrieval
case, where the near-twin's differing bits compete with the truth.

**P0, the causal test** (503 molecules, 16 samples, true formula) [local]:

| Checkpoint | Condition | p̂ ↑ | Novel p̂ ↑ | Novel S p̂ ↑ | Token AUC ↑ | True strength ↑ | False strength ↓ |
|---|---|---|---|---|---|---|---|
| ft-clean | pred | .0498 | .0170 | .0378 | .852 | .648 | .266 |
| ft-clean | pool-recal | .0506 (+.0007 ± .0021) | .0184 (+.0014 ± .0019) | .0424 (+.0046 ± .0046) | .866 | .696 | .290 |
| ft-clean | strength-oracle | .1597 (+.1098 ± .0094) | .1195 (+.1025 ± .0142) | .2701 | 1 | 1 | 0 |
| ft-nopair | pred | .0475 | .0213 | .0448 | .843 | .635 | .265 |
| ft-nopair | pool-recal | .0463 (−.0011 ± .0019) | .0213 (+.0000 ± .0019) | .0432 (−.0015 ± .0047) | .863 | .685 | .281 |
| ft-nopair | strength-oracle | .1428 (+.0953 ± .0084) | .1034 (+.0821 ± .0121) | .2245 | 1 | 1 | 0 |

- **Where the ceiling sits.** .60-.63 of the oracle gain is on relatives. Small molecules take .69-.71: novel S
  .30-.34 and relatives S .37-.39.
- **Which molecules gain.** Within novel S, the oracle gain correlates −.37 / −.51 with the predicted false
  strength. Molecules already close to converting gain most.
- **Pool-recal is a mixed test.** Its logistic also re-scaled the strengths up (false +.016 to +.024, true +.047 to
  +.050), the same direction as the temperature fit in section 1.
- **Linear expectation against the result.** A response linear in AUC would give +.010 to +.013 from +.014 to +.021
  AUC; the result is −.001 to +.001. Either partial separation does not convert, or the upward re-scaling cancelled
  it. Experiment 1 separates the two, with true strengths held fixed.

## 4. Candidate fixes

| Candidate | Evidence | Verdict |
|---|---|---|
| Post-hoc temperature or monotone recalibration | AUC-neutral. Calibrated within the 64, and the cross-fitted temperature *raises* false strength. The decoder adapts to any monotone calibration in training (focal2: false .54, found level; gate centre drifted .3 → −.05; dedup-conf behind, [Rankless night review](rankless-night-review.md#2-verdicts-and-mechanisms)) | Closed, pending experiment 1's `temperature` arm, which tests sharpening at inference |
| Learned per-token calibration in fine-tuning | Encoder-side features add at most +.014 AUC (MLP), novel S +.011. dedup-conf (3 parameters) was behind | Not worth a run alone; subsumed by experiment 2 |
| Positive weight, focal or label smoothing in the fingerprint BCE | pos-weight: false .239 → .529, novel p̂ .0190 → .0124 ([Rare-bit recall](rare-recall.md)). Focal2: inflated, level. Label smoothing is a monotone squash that lifts the near-0 false tokens [est.] | Rejected |
| Listwise or pairwise ranking loss on the top 64 | The limit is information: the spectrum adds +.003 beyond the logits (bag of peaks), and the prior's errors are coherent neighbour bits. BCE already puts its gradient on these high-p negatives | Rejected without a new input |
| Shorten or regularise stage 2 | Its false-strength rise is composition, its false mass is flat, and it adds p̂ +.0109 ± .0015 (novel +.0067 ± .0017) | Rejected |
| Rank instead of strength | AUC-neutral by construction. It drops the calibrated across-molecule level. `gate-only` (no additive strength) lost 5 molecules | Rejected |
| Formula constraint (zero element-impossible bits) | .02-.04 of the false mass; P0's formula weight is about 0 | Rejected (also a hand-set constraint) |
| Per-spectrum prior agreement as a re-scorer feature | AUC +.008 ± .001 on multi-spectrum molecules, novel S −.003 ± .002 | Rejected |
| Same-formula pool re-scoring or silencing (P0) | +.014 to +.021 AUC, p̂ level twice. As a silencer it trades false for true tokens at p's own ratio | Closed by P0 |
| Detector gate (P1) | Ceiling ×3 p̂, but the measured information gives at most +.03 AUC | Experiment 2, only if experiment 1 passes |

## 5. What this leaves

- If experiment 1 reads share < .1, the ×3 ceiling is reachable only by near-complete separation. That needs
  information that is not in the spectrum, the prior or the formula.
- The evidence then points back to recall and retrieval:
  - Δp̂ follows recall and true strength within molecules;
  - the fetched-but-under-weighted relative is the largest measured bit headroom ([Novel signal](novel-signal.md#2-retrieval-the-close-relative-is-fetched-but-under-weighted)).
- **Watch false mass, not false strength.** The mean over false tokens rises whenever recall improves. Report false
  mass (or token AUC) beside it in future comparisons.

## Literature [memory]

- **Temperature scaling** (Guo et al. 2017) fixes calibration and leaves the ranking unchanged. Here the ranking is
  the limit and the calibration is already close.
- **Focal loss** (Lin et al. 2017) and its calibration effects (Mukhoti et al. 2020), and **asymmetric loss for
  multi-label** (Ridnik et al. 2021): these reweight hard negatives. Locally, focal and positive weights inflated
  the strengths without better ranking.
- **Label smoothing** (Müller et al. 2019) erases the information in the logits' tails, which the decoder uses
  through the additive strength.
- **ELECTRA** (Clark et al. 2020): a dense per-token detection label is what experiment 2 adds. It cannot exceed
  the information its inputs carry.
- **Label-noise-aware conditional generation** (RCGAN, rGAN; [ELECTRA bit pretraining](../decoder/electra-bit-pretraining.md#8-literature)):
  estimate the corruption, then correct for it. That pays only when the corruption is identifiable, which is what
  experiment 1 measures.
