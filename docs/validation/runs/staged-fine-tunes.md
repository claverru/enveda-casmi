# Staged fine-tunes: does each encoder stage reach p̂? (2026-11-09)

Full fine-tunes (stage 3) from `decoder-pass-1.pt` with the `ft-nopair` 5-epoch recipe, testing GeMS-A pretraining
([stage 1](encoder-pretraining.md)) and the encoder-only stage ([stage 2](encoder-screen.md)), then the probes of
false-token strength that followed on these checkpoints. Analyses: [GeMS pretraining
gain](../../research/encoder/gems-pretraining-gain.md), [false strength](../../research/encoder/false-strength.md).

**Outcome.** Both stages are adopted on overall p̂: GeMS-A ELECTRA → 5-epoch encoder-only stage with its kNN memory →
full fine-tune. Strength recalibration from the same-formula pool (P0) is level, so the decoder ELECTRA detector (P1)
was not built. Silencing false tokens has a large ceiling (the dose-response probe), but a learned detection gate in
fine-tuning did not hold up on the clean re-validation ([gate night](gate-night-2026-11-09.md#gate-decision)).

## Runs

| Run | Encoder | Stages |
|---|---|---|
| ft-nopair | random init | 3 |
| ft-nopair-warm | `encoder-screen-nopair` final checkpoint with its kNN memory | 2 → 3 |
| ft-clean | `outputs/training/pre-clean/encoder.pt` (kNN memory empty at start) | 1 → 3 |
| ft-clean-warm | `encoder-screen-pre-clean` final checkpoint with its kNN memory; decoder keys, including `encoder.predictor.*`, from `decoder-pass-1.pt` (`outputs/experiments/encoder-screen/clean-warm-start.pt`, built like `nopair-warm-start.pt`) | 1 → 2 → 3 |

Decision rule, set before the runs: drop stage 2 if ft-clean is within −1 standard error of ft-clean-warm on p̂
overall and novel (paired by molecule, final epoch); keep it if ft-clean-warm leads by 2 standard errors on either.

## Results at 503 molecules

ft-clean (1 → 3), final epoch, paired by molecule:

| Against | p̂ ↑ | p̂ relatives ↑ | p̂ novel ↑ | found novel ↑ | bit precision ↑ | true mass ↑ | false strength ↓ | formula top-1 ↑ |
|---|---|---|---|---|---|---|---|---|
| ft-nopair | +.0053 ± .0035 | +.0089 ± .0052 | +.0005 ± .0044 | −.009 ± .015 | +.017 ± .003 | +.024 ± .004 | −.000 ± .003 | +.028 ± .010 |
| ft-nopair-warm | −.0037 ± .0029 | −.0103 ± .0044 | +.0051 ± .0032 | +.000 ± .019 | +.004 ± .003 | −.006 ± .004 | −.012 ± .004 | +.017 ± .010 |

ft-clean: p̂ .0511, relatives .0715, novel .0242, found .189, formula top-1 .934. ft-clean-warm: p̂ .0559, relatives
.0806, novel .0233, found .211, true mass .513; against ft-clean p̂ +.0044 ± .0035, novel −.0008 ± .0035, found
+.019 ± .014, true mass +.024 ± .003, false strength +.007 ± .004. Neither rule fired, so the checkpoints were
re-validated at 2,048 molecules × 32 samples.

## Re-validation at 2,048 × 32

`scripts/adhoc/validate_checkpoint.py` on the final checkpoints (`rv-ft-clean`, `rv-ft-nopair`, `rv-ft-clean-warm`),
about 38 min each, most of it single-threaded RDKit parsing of large molecules.

**The 2,008-row tables were contaminated** (found by [the code review](../../research/review/2026-11-09-code-and-direction.md)):
these fine-tunes held out only their 512 validation molecules, so 1,436 of the 2,008 re-validated rows had been
trained on. The inflated reads were ft-clean − ft-nopair p̂ +.0072 ± .0013 and ft-clean-warm − ft-clean +.0109 ±
.0015. On the 572 unseen rows: stage 1 p̂ +.0091 ± .0026 (novel +.0069 ± .0033), stage 2 p̂ +.0094 ± .0030 (novel
+.0026 ± .0025, not established); levels .0389 / .0480 / .0574 for ft-nopair / ft-clean / ft-clean-warm. **Both
stages stay adopted on overall p̂.** Since the fix, fine-tunes hold out `validation.held_out` 2,048 molecules and
validate the nested first 512 (the same 503 rows), and `validate_checkpoint.py` refuses checkpoints that held out fewer
([validation protocol](../validation-protocol.md)).

At 503 molecules both stage gains looked like noise; decisions near 1-2 standard errors there need this
re-validation ([metric transfer](../../research/evaluation/metric-transfer.md#6-when-the-503-molecule-read-is-enough)).

## P0: strength recalibration from the pool (`p0-ft-clean`, `p0-ft-nopair`)

`scripts/adhoc/probe_pool_recalibration.py`, 503 molecules, true formula, 16 samples. `pool-recal` sets strengths
from a logistic of the token logit, a formula-only MLP logit and the same-formula pool posterior, cross-fit in 2
structure folds; pass if it covers a fifth of the way from `pred` to `strength-oracle`.

| Condition (`ft-clean`) | found ↑ | p̂ ↑ | novel p̂ ↑ | token AUC ↑ | true strength ↑ | false strength ↓ |
|---|---|---|---|---|---|---|
| pred | .179 | .0498 | .0170 | .852 | .648 | .266 |
| pool-recal | .179 | .0506 | .0184 | .866 | .696 | .290 |
| strength-oracle | .374 | .1597 | .1195 | 1.000 | 1.000 | .000 |

Level: share .01 of the way to the oracle (bar .2); being calibrated, the logistic lifted both strengths. `ft-nopair`:
`pred` .0475 (novel .0213), `pool-recal` .0463 (.0213), oracle .1428 (.1034). P1, the decoder ELECTRA detector, was
not built: pool-posterior separation of this size (+.014-.020 token AUC) does not convert. The oracle ceiling (p̂ ×3.2,
novel ×7) says strengths matter.

## Strength dose-response (`sd-ft-clean-warm`)

Experiment 1 of [false strength](../../research/encoder/false-strength.md#experiment-1-dose-response-probe)
(`scripts/adhoc/probe_strength_dose.py`), 1,348 molecules under 30 heavy atoms, 32 samples, true tokens fixed:

| Condition | p̂ ↑ | novel p̂ ↑ | false strength ↓ | Δp̂ − pred (share of `false-zero-all`) | novel Δp̂ |
|---|---|---|---|---|---|
| pred | .0855 | .0347 | .225 | | |
| false-zero-all | .1504 | .0861 | .000 | +.0648 ± .0033 (1.00) | +.0515 ± .0040 |
| false-zero-half | .1154 | .0557 | .112 | +.0299 ± .0020 (.46) | +.0211 ± .0022 |
| false-zero-fifth | .0962 | .0425 | .180 | +.0106 ± .0012 (.16) | +.0079 ± .0013 |
| false-shift (AUC matched to the fifth) | .0913 | .0377 | .196 | +.0057 ± .0008 (.09) | +.0031 ± .0007 |
| temperature .807 | .0886 | .0354 | .196 | +.0031 ± .0010 (.05) | +.0008 ± .0009 |

The share .16 (between .1 and .2, at 9 standard errors) justified experiment 2, a learned detection gate.
`false-zero-fifth` − `false-shift` +.0049 ± .0012: the value is in confident silencing, not mean AUC, so a detector is
judged by the share of false tokens it puts near 0 at a true-token loss ≤ .03. Post-hoc temperature helps relatives
(+.0059 ± .0019), not novel molecules.

## Detection gate (`ft-clean-gate`)

`BitPredictor` (`modeling/bits.py`) gated each of the 64 bit tokens with a detection logit: a 2-layer
`TransformerDecoder` over the token values (embedding + strength) cross-attending to the spectrum tokens, a
zero-initialised head, plus the old `gate_slope · (p − gate_centre)`, so step 0 equals the fixed gate; loss
`trainer.detection_weight` .1 × BCE against the token's truth, in fine-tuning only. About 2.1M parameters; no formula
token (its weight was about 0 in every fit). Run from `clean-warm-start.pt`, against `ft-clean-warm`, final epoch, 503
paired: p̂ .0667 against .0559 (+.0108 ± .0045), novel .0271 against .0233 (+.0037 ± .0059), found .191 against .211
(−.020 ± .014), novel found .106 against .143; bits level, formula top-1 .948 against .930; gates true .71 / false .30.
Most of the +.0108 was a low reference: the same fixed-gate recipe on the clean split (`ft-fixed-h`) gave .0634. The
clean re-validation rejected the gate ([gate night](gate-night-2026-11-09.md#gate-decision)).
