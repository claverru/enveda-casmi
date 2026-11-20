# Which metrics transfer across training stages

**Status, 2026-11-09.** Analysis only; nothing adopted. Recommends the decision criteria for the encoder-only screen
([Encoder-only screen](../../validation/runs/encoder-screen.md)) and the stage 1 pretraining screens
([Encoder pretraining](../../validation/runs/encoder-pretraining.md)), and when a fine-tune needs the 2,008-molecule
re-validation. Why GeMS-A pretraining helps novel molecules is in
[GeMS pretraining gain](../encoder/gems-pretraining-gain.md); false strength against size is in
[False strength](../encoder/false-strength.md).

Sources, all fold 0, final epoch (epoch 4) unless stated:
- Encoder-only screens, `outputs/training/encoder-screen-<name>/fold-0/validation/epoch-N.parquet`: 2,008 molecules, 924
  novel, 22 finished screens plus `pre-gauge` (stopped after epoch 1).
- Re-validations of three final fine-tune checkpoints at 2,008 molecules and 32 samples,
  `outputs/training/rv-{ft-nopair,ft-clean,ft-clean-warm}/fold-0/validation/epoch-0.parquet`. They share the screens'
  molecules and `nearest` exactly.
- Full fine-tunes on 503 molecules (217 novel) at 16 samples: `full-d512-e5`, `ft-nopair`, `ft-nopair-warm`,
  `ft-clean`, `ft-clean-warm`, the stopped `ft-nomix` (epoch 1), and the rankless-night family (8 runs with
  `truth_rate`, 6 rescored in `outputs/benchmark/rescore/`).
- Pretraining logs `outputs/training/<pre-run>/metrics/metrics.csv`, last 2% of logged steps.

Joins are on (`structure`, `library`). Novel means nearest training Tanimoto < .7. Differences are paired by
molecule, ± standard error. "Size-controlled" means stratified by heavy atoms in 7 bins (< 10, 10-14, 15-19, 20-24,
25-29, 30-39, ≥ 40); the S/M/L bands (< 20, 20-29, ≥ 30) used in the first 503-molecule pass left a size confound in
precision and false strength (section 2). Scratch scripts: `rv_runlevel.py`, `permol2.py`, `multi.py`, `deltas.py`
and `early.py` in the session scratchpad `metric-transfer-2/`; the 503-molecule scripts are in `metric-transfer/`.

## Short answer

1. **Screen bit gains reach the fine-tune almost whole, and then p̂, at a stable rate.** `pre-clean` against random
   init: screen novel true mass +.0234, fine-tune +.0206; p̂ +.0072 ± .0013, novel p̂ +.0039 ± .0015. Across the two
   independent fine-tune comparisons at 2,008 molecules, p̂ moved by .30-.37 per unit of the fine-tune's own true-mass
   gain (novel .19-.27, relatives .38-.43). The earlier verdict that bit gains do not reach novel p̂ was a power
   artefact of 503 molecules.
2. **Per molecule, screen bit recall is the best predictor of fine-tune found and truth rate**, in both slices:

   | Screen metric, final epoch | Novel AUC for found | Relatives AUC | Novel ρ with truth rate | Relatives ρ | Adds to recall? |
   |---|---|---|---|---|---|
   | Bit recall ↑ | **.86** | **.85** | **.37** | **.47** | (base) |
   | Rare recall ↑ | .84 | .84 | .35 | .46 | No |
   | True mass ↑ | .84 | .83 | .34 | .44 | A little (z +1.8 to +2.8 novel, +3.3 to +4.0 relatives) |
   | Bit precision ↑ | .76 | .66 | .24 | .18 | No (z −1.8 to +0.4) |
   | Strength gap (true − false) ↑ | .71 | .78 | .19 | .39 | |
   | Strength of true tokens ↑ | | | | | Relatives only (z +3.2 to +3.9) |
   | Strength of false tokens ↓ | .62 | .68 | .09 | .27 | No (z −2.1 to +0.5) |
   | Formula top-1 ↑ | .54 | .52 | .08 | .09 | No |

   Size-controlled, mean over three screen → re-validation pairs (924 novel with 129-176 found, 1,084 relatives with
   322-365 found); bootstrap SE .014-.037.
3. **Early readings.** Screen epoch-1 deltas rank final deltas at .87-.93. A fine-tune's epoch-1 recall predicts its
   re-validated found per molecule as well as its final found does. Fine-tune p̂ deltas at 503 molecules have the
   right sign overall at every epoch, but novel p̂ deltas at 503 do not.
4. **Stage 1 → 2: no pretraining training metric predicts the screen gain.** `pre-gauge` reached the same detection
   accuracy as `pre-clean` (.970) and gained nothing. The screen's own epoch-1 delta is the earliest valid read.
5. **Re-validation rule:** read p̂ at 503 in standard errors (z). Accept at z ≥ 3. Reject at z ≤ −2 when the
   fine-tune's bits did not gain. Otherwise re-validate. Never read a level novel p̂ at 503 as "no effect": the three
   re-validated comparisons had novel z −0.2 to +0.1 at 503 and +2.7 to +4.6 at 2,008 (section 6).
6. **Screen criteria:** novel true mass is the decision metric, read with its implied p̂. Novel recall is the
   co-reading and the early-stop metric. Formula top-1 and false strength are loose guards. Precision is dropped
   (section 7).

## 1. Screen deltas against fine-tune deltas, run pairs

Final epoch, paired by molecule. Screen deltas are over 2,008 molecules, or over the 503 shared molecules where noted.

| Change | Molecules × samples | Screen novel recall ↑ | Fine-tune novel recall ↑ | p̂ ↑ | Novel p̂ ↑ | Relatives p̂ ↑ | Found ↑ | Novel found ↑ |
|---|---|---|---|---|---|---|---|---|
| `pre-clean` against `nopair` (ft-clean against ft-nopair) | 2,008 × 32 | **+.0275 ± .0026** | **+.0226 ± .0025** | **+.0072 ± .0013** | **+.0039 ± .0015** | **+.0101 ± .0021** | **+.022 ± .007** | **+.023 ± .009** |
| same | 503 × 16 | | **+.0224 ± .0054** | +.0056 ± .0037 | +.0006 ± .0046 | +.0094 ± .0055 | +.006 ± .014 | −.009 ± .016 |
| Stage 2, ft-clean-warm against ft-clean | 2,008 × 32 | (5 extra encoder epochs) | **+.0178 ± .0025** | **+.0109 ± .0015** | **+.0067 ± .0017** | **+.0146 ± .0023** | **+.023 ± .007** | **+.028 ± .009** |
| same | 503 × 16 | | **+.0125 ± .0045** | +.0048 ± .0037 | −.0009 ± .0037 | +.0092 ± .0058 | +.022 ± .014 | +.023 ± .019 |
| Stage 2, ft-nopair-warm against ft-nopair | 503 × 16 | (5 extra encoder epochs) | **+.0182 ± .0060** | **+.0092 ± .0043** | −.0049 ± .0047 | **+.0199 ± .0066** | +.008 ± .014 | −.009 ± .023 |
| `nopair` against `base` (ft-nopair against full-d512-e5) | 503 × 16 | +.0011 ± .0022 | +.0029 ± .0047 | +.0006 ± .0030 | +.0063 ± .0043 | −.0037 ± .0042 | **+.028 ± .012** | **+.032 ± .015** |
| `nomix` against `nopair`, epoch 1 (ft-nomix against ft-nopair) | 503 × 16 | −.0005 ± .0023 | **−.0717 ± .0071** | **−.0241 ± .0038** | **−.0098 ± .0031** | **−.0350 ± .0063** | **−.107 ± .015** | **−.060 ± .019** |

Only `pre-clean` has both a screen delta beyond noise and a 2,008-molecule fine-tune. The two stage-2 comparisons
test what extra encoder epochs buy, not a screen read. The evidence across runs is therefore one screen pair, two
stage pairs and two 503-only pairs. What it supports:
- **Screen bits survive the fine-tune.** `pre-clean` novel true mass is +.0234 ± .0020 in the screen and
  +.0206 ± .0017 in the re-validated fine-tune (.88). Overall it is +.0260 against +.0239 (.92), and novel recall is
  at .82. Per molecule, screen and fine-tune bits correlate .91-.97 (true mass .95, precision .94-.97).
- **Fine-tune bits convert to p̂ at a stable rate.** Both independent comparisons (`ft-clean − ft-nopair`,
  `ft-clean-warm − ft-clean`) give similar ratios of p̂ gain to the fine-tune's own true-mass gain:

  | Slice | Δp̂ / Δ true mass, clean − nopair | warm − clean | Implied Δp̂ from true mass (cross-sectional slope), clean − nopair | warm − clean | Observed Δp̂ |
  |---|---|---|---|---|---|
  | All | .30 | .37 | +.0063 | +.0090 | +.0072, +.0109 |
  | Novel | .19 | .27 | +.0027 | +.0037 | +.0039, +.0067 |
  | Relatives | .38 | .43 | +.0078 | +.0117 | +.0101, +.0146 |

  The implied gain is the size-controlled per-molecule slope of truth rate on true mass in the reference run, times
  the paired true-mass gain. It falls within 1 standard error of the observed gain for `pre-clean` and 1.3-1.8 below it
  for the warm start, so it is a slight underestimate, not the upper bound the 503 pass assumed. From the screen delta
  directly, `pre-clean` implies +.0069 overall and +.0031 novel, against +.0072 and +.0039 observed. Recall implies
  less for the warm start (+.0041 against +.0109), so true mass is the better-calibrated run-level converter.
- **Rule of thumb:** Δp̂ ≈ .3 × screen Δ true mass overall, and novel Δp̂ ≈ .15-.2 × screen Δ novel true mass. A
  pretraining gain of +.023 is worth about +.007 p̂ and +.004 novel p̂.
- **The screen cannot see decoder coupling.** `nomix` was level in the screen at every epoch and lost .024 p̂ in the
  fine-tune. `nopair` was level on screen and fine-tune bits, yet novel found rose +.032 ± .015. That result was never
  re-validated, so it is unconfirmed.

## 2. Per molecule: which screen metric predicts fine-tune found and truth rate

Pairs: `encoder-screen-nopair` → `rv-ft-nopair`, `encoder-screen-pre-clean` → `rv-ft-clean` and
→ `rv-ft-clean-warm` (that screen's checkpoint is the warm start's encoder, so the third pair is not independent of
the second). Size-controlled AUC of the screen's final-epoch metric for re-validated `found`:

| Screen metric | Novel: nopair | clean | clean-warm | Raw (no size control) | Relatives: nopair | clean | clean-warm | Raw |
|---|---|---|---|---|---|---|---|---|
| Bit recall ↑ | .89 | .87 | .83 | .85 | .86 | .84 | .84 | .81 |
| Rare recall ↑ | .87 | .84 | .82 | .80 | .85 | .83 | .83 | .77 |
| True mass ↑ | .86 | .85 | .81 | .72 | .85 | .82 | .82 | .66 |
| Bit precision ↑ | .78 | .75 | .74 | .39 | .67 | .64 | .67 | .37 |
| Nearest similarity ↑ | .78 | .75 | .74 | .69 | .68 | .67 | .66 | .51 |
| Strength gap ↑ | .70 | .75 | .68 | .70 | .80 | .78 | .75 | .75 |
| Strength of false tokens ↓ | .64 | .63 | .59 | .86 | .70 | .70 | .64 | .78 |
| Fewer atoms (within bin) | .59 | .61 | .58 | .88 | .56 | .59 | .56 | .83 |
| Formula top-1 ↑ | .53 | .54 | .54 | .56 | .53 | .52 | .52 | .54 |

Bootstrap SE: recall, rare recall and true mass .015-.023; precision, gap and false strength .02-.037; formula top-1
.006-.016. The fine-tune's own recall predicts its found at .89-.91 novel, only a little above the screen's.

- **Recall leads; nothing adds much to it.** In a logistic model of found on size bins plus standardised screen
  metrics, recall is z +6 to +9 in every pair and slice. Added to recall, false strength gives z −2.1 to +0.5 and
  precision −1.8 to +0.4. Rare recall adds nothing. True mass and true-token strength add a little on relatives
  (z +3.2 to +4.0) and less on novel molecules (+1.7 to +2.8). The rank sum recall − false strength *lowers* the
  size-controlled AUC (.892 → .858 novel at equal weight). The 503-molecule pass found .89 for it with three size
  bands; that came from size left over inside the bands.
- **False strength is mostly size.** Without size control it ranks second (AUC .86 novel), because it correlates .69
  with atoms. Within exact atom counts its correlation with novel truth rate falls from −.31 to −.01/−.07 (novel S
  −.12/−.19). Relatives S keep −.36/−.42. This matches [False strength](../encoder/false-strength.md). Per-molecule
  prediction does not say whether lowering false strength helps: the dose-response probe in
  [Encoder pretraining](../../validation/runs/encoder-pretraining.md) shows silencing false tokens raises p̂ causally.
- **Precision is size-masked, not empty.** Raw, it is anti-predictive (AUC .39), since precision × 64 / recall is the
  on-bit count and grows with size (correlation with atoms .53 novel, .66 relatives). With size held fixed it
  predicts (AUC .76 novel), but recall carries all of it.
- **Per-molecule screen deltas barely say where the fine-tune gain lands.** For `pre-clean − nopair`, the
  per-molecule screen Δ true mass against Δ truth rate gives Spearman +.055 ± .035 novel and +.115 ± .028 relatives;
  Δ recall gives +.035 and +.033. By tercile of screen Δ true mass, novel Δp̂ goes +.0024, +.0005, +.0087 (±.002-.003).
  The aggregate gain transfers; its per-molecule placement mostly does not. The fine-tune's own per-molecule
  Δ true mass does slightly better (+.11 to +.23).

## 3. Early epochs

### Within the fine-tune

Paired deltas at 503 molecules by epoch, against the re-validated final delta:

| Comparison | Metric | Epoch 1 | 2 | 3 | 4 | 2,008 × 32 |
|---|---|---|---|---|---|---|
| ft-clean − ft-nopair | p̂ ↑ | +.0019 | +.0032 | +.0066 | +.0056 | +.0072 ± .0013 |
| | Novel p̂ ↑ | −.0026 | +.0012 | +.0009 | +.0006 | +.0039 ± .0015 |
| | True mass ↑ | +.039 | +.029 | +.028 | +.024 | +.024 ± .001 |
| ft-clean-warm − ft-clean | p̂ ↑ | +.0195 | +.0091 | +.0082 | +.0048 | +.0109 ± .0015 |
| | Novel p̂ ↑ | +.0098 | +.0032 | +.0052 | −.0009 | +.0067 ± .0017 |
| | True mass ↑ | +.037 | +.025 | +.022 | +.024 | +.030 ± .001 |

At 503, the standard errors are about .0037 for p̂ and .0037-.0046 for novel p̂.
- **Bits and overall p̂ keep their sign from epoch 1.** The bit lead of a better encoder is largest at epoch 1 and
  settles at about .6 of it by epoch 4.
- **Novel p̂ at 503 is noise at every epoch**, consistent with its run-level split-half reliability of .43 over 18
  fine-tunes (relatives .79; bit metrics .93-.97).
- Across 12 fine-tunes, within family, epoch-1 overall and relatives p̂ rank epoch-4 p̂ at .78-.80. Epoch-1 novel p̂
  does not (−.39).
- **Per molecule, epoch-1 recall is as good as final found.** Size-controlled AUC for re-validated found on the 503
  shared molecules, novel slice:

  | Run | Epoch-1 recall ↑ | Epoch-4 recall ↑ | Epoch-4 found ↑ | Screen recall ↑ |
  |---|---|---|---|---|
  | ft-nopair | .95 | .95 | .84 | .95 |
  | ft-clean | .86 | .86 | .71 | .90 |
  | ft-clean-warm | .79 | .85 | .76 | .86 |

  Found at 16 samples agrees with found at 32 samples on .88-.95 of molecules. Of the 503 shared molecules, 179-273
  have slightly different bits in the re-validation rows (correlation .89-.95), so the re-validation is an
  independent re-measurement rather than just more samples.

### Within the screen

Spearman, across 22 screens, of the epoch-k novel delta against the epoch-4 novel delta (from the 503-pass analysis;
screen rows were already 2,008 molecules):

| Screens | Metric | k = 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| All 22 | Bit recall ↑ | .87 | .93 | .97 | .99 |
| All 22 | True mass ↑ | .83 | .88 | .97 | .98 |
| All 22 | False strength ↓ | .66 | .41 | .76 | .90 |
| All 22 | Formula top-1 ↑ | .68 | .16 | .80 | .92 |
| 13 pretrained encoders | True mass ↑ | .87 | .87 | .98 | .99 |
| 9 architecture changes | Bit recall ↑ | .15 | **.92** | .97 | .92 |
| 9 architecture changes | True mass ↑ | .20 | .12 | .75 | .70 |

- **Epoch 0 overstates fast starters.** Rope went from novel true mass +.030 ± .003 at epoch 0 to −.007; masked
  prediction from +.047 to +.006.
- **For pretrained encoders, epoch-1 novel true mass predicts the final gain as about .62 × epoch-1 + .001**
  (Pearson .94, 13 runs). Every pretraining with epoch-1 gain below +.005 ended at or below +.006. `pre-gauge`'s
  epoch-1 novel true mass, −.0010 ± .0017, therefore predicts about 0, and stopping it was right.
- **Formula top-1 is noise until late** (SE about .009, sign changes between epochs).

## 4. Stage 1 → 2: pretraining metrics against screen gain

Novel true-mass gain of each screen over `encoder-screen-nopair`; training metrics from the last 2% of logged steps.

| Pretraining | Objective | Final accuracy ↑ | Screen novel true mass, epoch 1 ↑ | Epoch 4 ↑ |
|---|---|---|---|---|
| pre-graded | donor ELECTRA, same-mass fakes | .964 | +.030 | **+.024** |
| pre-clean | donor ELECTRA, clean draw | .970 | +.037 | **+.023** |
| electra-gems-a | donor ELECTRA | .972 | +.034 | **+.022** |
| pre-heldout | precursor token scores removed peaks | .990 (top-1) | +.016 | +.015 |
| pre-mixed | donor or swapped-intensity fakes, 3-way | .941 | +.025 | +.014 |
| pre-intensity | masked intensity ranking | (loss 2.49) | +.020 | +.014 |
| pre-samerun | donor ELECTRA, same-run donors | .944 | +.016 | +.011 |
| pre-dino2 | self-distillation | (agreement .89) | +.016 | +.010 |
| pre-masked | masked m/z | .171 (nominal mass) | +.019 | +.006 |
| pre-latent | data2vec | (loss .33) | +.001 | +.006 |
| electra-test-500k | donor ELECTRA, 976 steps | .886 | +.002 | +.003 |
| pre-generator-wide | learned-generator ELECTRA | .992 | +.003 | +.001 |
| pre-generator | learned-generator ELECTRA | .991 | −.006 | −.004 |
| pre-gauge | clean draw plus fake-share head | .970 (gauge error .027) | −.001 | (stopped) |

- **Detection accuracy does not predict the gain.** `pre-gauge` sat at `pre-clean`'s accuracy (.970) with its
  auxiliary head learnt (gauge error .46 → .03) and transferred nothing. Accuracy only flags broken runs:
  undertrained (.886) or fakes too easy (.99).
- **No training metric compares across objectives**; losses and accuracies measure different tasks.
- **Stage 1 → 3:** `pre-clean` → `ft-clean` is the one link. Its screen gain reached the fine-tune's bits (.88-.92)
  and p̂ at the rate of section 1.

## 5. What does not transfer, and earlier claims revisited

| Claim or metric | Verdict at 2,008 molecules | Evidence |
|---|---|---|
| "Screen bit gains have not reached novel p̂" (503 pass) | **Withdrawn** | `ft-clean` novel p̂ +.0039 ± .0015, warm start +.0067 ± .0017; both near the implied gain |
| "No cheap metric predicts novel p̂ at run level" (503 pass) | **Withdrawn for bit gains**; true for 503-molecule rankings | Bit gains convert at .19-.27 novel p̂ per unit true mass. At 217 novel molecules, run rankings by novel p̂ have reliability .43 |
| Novel and relatives p̂ anti-correlated across runs (−.41) | Not supported | All three re-validated changes raised both |
| Bit precision carries no signal ([Novel truth rate](../encoder/novel-truth-rate.md#within-novel-small-molecules-81-by-tertile-of-each-statistic)) | **Size-masked and redundant**, not empty | Novel S raw r +.05 to +.12, within exact atom count +.31 to +.36; adds nothing to recall (z −0.8 to −1.8); run-level deltas move with recall |
| Recall − false strength composite beats recall (503 pass) | **Withdrawn** | Lowers AUC with 7 size bins (.892 → .858); the gain was leftover size |
| False-token strength ↓ as a per-molecule predictor | Mostly size | AUC .86 raw → .62 size-controlled on novel; adds nothing to recall |
| False-token strength ↓ at run level | Calibration side effect | The warm start raised it (+.009 ± .002) and still gained p̂ +.0109 |
| Formula top-1 ↑ | Noise as a decision metric | AUC .52-.54; run-level reliability .39-.43; sign changes between epochs |
| Pretraining accuracy ↑ | Not a predictor | `pre-gauge` .970 gave nothing; .99 gave nothing; .944 gave half |
| Screen → decoder-coupled changes | Blind | `nomix` level in the screen, −.024 p̂ in the fine-tune |
| Per-molecule screen deltas | Weak | Spearman with per-molecule Δ truth rate +.03 to +.12 |
| Novel p̂ at 503, any epoch | Not readable | z −0.2 to +0.1 at 503 for changes at +2.7 to +4.6 standard errors at 2,008 |

## 6. When the 503-molecule read is enough

Final-epoch paired deltas: the 503-molecule fine-tune validation (16 samples) against the re-validation (2,008 × 32).
z is the delta over its own standard error.

| Comparison | Slice | 503: Δp̂ ↑ (z) | 2,008: Δp̂ ↑ (z) | 503 error in 503 SEs | SE ratio |
|---|---|---|---|---|---|
| ft-clean − ft-nopair | all | +.0056 ± .0037 (1.5) | +.0072 ± .0013 (5.4) | −0.4 | 2.8 |
| | novel | +.0006 ± .0046 (0.1) | +.0039 ± .0015 (2.7) | −0.7 | 3.2 |
| ft-clean-warm − ft-clean | all | +.0048 ± .0037 (1.3) | +.0109 ± .0015 (7.4) | −1.7 | 2.5 |
| | novel | −.0009 ± .0037 (−0.2) | +.0067 ± .0017 (3.9) | −2.0 | 2.2 |
| ft-clean-warm − ft-nopair | all | +.0104 ± .0045 (2.3) | +.0182 ± .0018 (9.9) | −1.7 | 2.4 |
| | novel | −.0003 ± .0060 (−0.05) | +.0106 ± .0023 (4.6) | −1.8 | 2.6 |

Bits at 503 are already decisive: fine-tune true mass gained +.024 to +.048 (z 8-14) in every comparison, within
0.1-2.2 standard errors of the 2,008 value. Found behaves like p̂ (503 SE .014, 2,008 SE .007).

- **Resolution.** At 80% power and two-sided .05, the smallest detectable p̂ change is about .010 at 503 and .004 at
  2,008. For novel p̂ it is .013 and .005. Every stage-level gain so far (+.007 to +.011 overall, +.004 to +.007 novel)
  sits between the two.
- **The 503 read errs low by up to 2 standard errors here.** The comparisons share runs, so this is not evidence of
  bias, but it shows how badly a level 503 read can mislead. The stage test's pre-set drop rule (within −1 standard
  error on overall and novel p̂) met its novel half at 503, and would have dropped a stage worth +.0067 novel p̂.

**Rule** (z₅₀₃ = Δp̂ / SE at 503; implied Δp̂ ≈ .3 × the fine-tune's Δ true mass at 503):
1. **Accept at 503** if z₅₀₃ ≥ 3 on overall p̂, with bits not worse.
2. **Reject at 503** if z₅₀₃ ≤ −2 and the fine-tune's true mass is not up by 2 standard errors (as for `nomix`, z −6).
3. **Otherwise re-validate** if the change is a candidate for adoption, in particular when:
   - the implied Δp̂ is below about .010, which the 503 read cannot resolve: a true-mass gain of +.005 to +.035;
   - the change acts on the decoder or on strengths (gate, fusion, mixing), where bits do not convert at the measured
     rate;
   - the decision depends on novel p̂: never accept or reject on novel p̂ at 503 unless |z₅₀₃| ≥ 3.
4. **Skip re-validation** when the change is neither adopted nor needed as a reference, for example a clear bit loss
   with no p̂ case.

Cost: about 38-40 min per checkpoint. Keep the incumbent's re-validation rows (`rv-ft-clean-warm` now) as the
reference, so each candidate costs one pass. The same 2,008 molecules let the comparison pair against the
encoder-only screen rows too.

## 7. Recommended screen criteria

Read the final epoch, paired by molecule against the screen's reference, on the 924 novel molecules, with relatives
alongside:
1. **Decision: novel true mass ↑** (paired SE about .002). Convert it to an implied gain, novel Δp̂ ≈ .15-.2 × Δ and
   overall Δp̂ ≈ .3 × the all-molecule Δ, and state it beside the verdict. A pass is +2 standard errors (about +.004,
   implying about +.001 p̂). Changes in the observed range, +.01 to +.03, imply +.003 to +.009 p̂.
2. **Co-reading: novel bit recall ↑** (SE about .0025). It is the best per-molecule predictor of found. It must not
   be 2 standard errors below the reference when true mass passes, or the gain is calibration only (as for `tied`
   and `sizenorm`).
3. **Loose guards:**
   - novel formula top-1 ↑, failing only at 2 standard errors down (SE about .009);
   - novel false strength ↓, failing beyond about +.02. The dose-response probe values false strength at about .2
     p̂ per unit, so smaller rises are outweighed by bit gains, as in the warm start.
4. **Drop bit precision** as a criterion: per molecule it adds nothing to recall, and at run level it moves with
   recall.
5. **Early stopping, from epoch 1 only:**
   - architecture changes: stop if novel recall is more than 3 standard errors below the reference;
   - pretrained encoders: stop if novel true mass is below +.005 over random init (final gain ≈ .62 × epoch 1).
   Never accept at epoch 0.
6. **What a pass means.** It predicts the fine-tune's bits (.82-.92 of the screen gain) and p̂ at the rate above, on
   novel molecules too. Gains of this size need the 2,008-molecule re-validation to confirm in p̂ (section 6).
7. **Always fine-tune changes that touch what the decoder reads** (mixing layer, peak tokens, conditioning, strength
   gating), whatever the screen says.

For pretraining screens, read against `encoder-screen-pre-clean`, or against random init for implied p̂. Read
detection accuracy only as a health check.
