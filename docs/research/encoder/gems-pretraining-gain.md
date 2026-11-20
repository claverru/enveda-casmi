# What GeMS-A ELECTRA pretraining changes, and why it has not reached novel p̂

**Status, 2026-11-10.** E1 ran: on the clean unseen rows stage 1 lifts p̂ +.0091 ± .0026 (novel +.0069 ± .0033) and
stage 2 is kept ([staged fine-tunes](../../validation/runs/staged-fine-tunes.md#re-validation-at-2048--32)); E2's P0 probe was level, so the decoder ELECTRA
detector was not built ([P0](../../validation/runs/staged-fine-tunes.md#p0-strength-recalibration-from-the-pool-p0-ft-clean-p0-ft-nopair)). The analysis below
is of 2026-11-09: analysis only. No source, config or queue changes, no GPU. It covers the final epoch (4) of
`ft-clean`, `ft-nopair` and `ft-nopair-warm`, the encoder-only screens and their `metrics.csv` files, and spectrum
features for the 2,008 screen molecules. `ft-clean-warm` had not finished when this was written. Setup and the
stage test are in [Encoder pretraining on GeMS](../../validation/runs/encoder-pretraining.md).

Tags: [local] measured here; [est.] estimate; [memory] literature recalled, not re-fetched.

Definitions:
- Novel: nearest training Tanimoto < .7 (217 of 503 molecules).
- Differences are paired by molecule (library, structure), final epoch, ± standard error.
- Common and rare misses are derived as in [Novel bit misses](novel-bit-misses.md) (rare: training frequency < 5%).
- **Hit zone:** molecules found by at least one of nine other fine-tunes (the eight `clean-fade2k3-*` final runs and
  `full-d512-e5`). This defines convertibility independently of the two runs being compared.

## Short answer

1. **The encoder gain is real, but it lands on molecules that cannot convert.**
   - On novel molecules, bit precision rises +.0145 ± .0034 and true mass +.0164 ± .0039. Formula top-1 rises
     +.018 ± .017, and +.024 ± .010 over all molecules. Novel p̂ moves only +.0006 ± .0046, and novel found
     −.009 ± .016.
   - 38 of the 217 novel molecules (the hit zone) hold .95 of `ft-nopair`'s novel truth. On these, the pretrained
     encoder changes almost nothing: true mass +.001 ± .011, common misses +.00 ± .14, false strength
     +.002 ± .005.
   - The gain sits on the 179 dead-zone molecules. They average 2.4 common and 17 rare misses, and their truth
     stays near 0 whatever happens to one or two bits.
2. **The gain is almost all rare bits plus formula. Common bits, false strength and complete-common sets do not
   move.** Novel rare misses fall by .81 ± .18. Common misses fall by .12 ± .09, the complete-common share is
   −.009 ± .024 and false strength is +.0006 ± .0036. In the hit zone, false-token strength and the last few rare
   bits are what limit conversion ([Found bottleneck](found-bottleneck.md)), and pretraining touches neither.
3. **It does convert where molecules are closer to the threshold and the gain is large: relatives.**
   - Relatives' dead zone: found +.045 ± .015 (3 standard errors) and p̂ +.0037 ± .0015. Rare misses there fall by
     1.56.
   - All relatives: p̂ +.0094 ± .0055.
4. **Most likely mechanism: composition and mass-defect sense, plus a better kNN query as a by-product.**
   - The validation formula loss falls by .30 of its value, against .06 for the fingerprint loss and .026 for
     retrieval.
   - Gains are larger on molecules with S, P or halogens and on molecules with a high mass defect. Gains grow with
     nearest Tanimoto.
   - Not noise robustness: gains are smaller on spectra with many weak peaks. A separate fragment-relation effect is
     not visible either.
5. **Resolution is the first problem.**
   - The novel p̂ paired standard error is .0046, and binomial noise from 16 samples alone accounts for .0031 of it.
   - Per-molecule churn is the same as between unrelated fine-tunes: the standard deviation of the precision
     difference is .050, and .30 of novel molecules lose precision.
   - From the hit zone's bit changes, the multiplier model predicts novel p̂ +.003 [est.], which is under one
     standard error.

Experiments, ranked by expected gain on novel p̂ ([details](#4-experiments)):

| Rank | Experiment | Expected effect | Cost |
|---|---|---|---|
| 1 | Re-validate `ft-clean` and `ft-nopair` on 2,048 molecules at 32 samples each, scored alone and as a 32 + 32 sample split | Settles whether novel p̂ is +.003 or 0 (standard error about .002). The split should add about +.02 novel found at a fixed 64 samples, with p̂ unchanged | About 1 h GPU [est.], no training |
| 2 | Decoder-side false-token detector (ELECTRA on bit tokens, P0 then P1) on the `clean` encoder | Targets the hit zone's lever that encoder pretraining never moved: +1-2 points of found, novel p̂ +.002-.004 [est.] | P0 about 20 min GPU; P1 about 3 h |
| 3 | Drop the encoder-only stage, decided by `ft-clean-warm` | Novel p̂ +.004-.006 against a warm pipeline, relatives −.010 (from `ft-clean` against `ft-nopair-warm`) | Already running |

More GeMS passes, a higher fake rate, ELECTRA as a fine-tune auxiliary loss, layer-wise learning rates and freezing
all add bits of the same kind on the same far molecules. They are not expected to move novel p̂
([section 5](#5-amplifiers-not-recommended)).

## 1. Where the gain lands (fine-tunes, final epoch)

### 1.1 Overall and by slice, `ft-clean` against `ft-nopair` [local]

| Slice (n) | p̂ ↑ | Found ↑ | Bit precision ↑ | True mass ↑ | Formula top-1 ↑ |
|---|---|---|---|---|---|
| All (503) | .0511 (+.0056 ± .0037) | .189 (+.006 ± .014) | .498 (+.018 ± .003) | .489 (+.024 ± .003) | .934 (+.024 ± .010) |
| Relatives (286) | .0715 (+.0094 ± .0055) | .241 (+.018 ± .021) | .594 (+.020 ± .004) | .594 (+.029 ± .005) | .951 (+.028 ± .011) |
| Novel (217) | .0242 (+.0006 ± .0046) | .120 (−.009 ± .016) | .371 (+.015 ± .003) | .350 (+.016 ± .004) | .912 (+.018 ± .017) |
| Novel S, < 20 atoms (81) | .0594 (+.0069 ± .0118) | .296 (+.000 ± .039) | .277 (+.015 ± .005) | .328 (+.009 ± .006) | .889 (+.025 ± .025) |
| Novel M, 20-29 (103) | .0042 (−.0042 ± .0031) | .019 (−.019 ± .014) | .417 (+.011 ± .005) | .366 (+.021 ± .005) | .952 (+.010 ± .026) |
| Novel L, ≥ 30 (33) | 0 (0) | 0 (0) | .458 (+.024 ± .012) | .354 (+.021 ± .014) | .849 (+.030 ± .053) |
| Nearest < .4 (17) | 0 (0) | 0 (0) | .277 (+.008 ± .010) | .245 (+.011 ± .006) | .941 (+.118 ± .081) |
| Nearest .4-.55 (65) | .0144 (+.0077 ± .0071) | .062 (+.015 ± .015) | .332 (+.009 ± .007) | .300 (+.015 ± .006) | .877 (+.015 ± .035) |
| Nearest .55-.7 (135) | .0319 (−.0028 ± .0066) | .163 (−.022 ± .025) | .401 (+.018 ± .004) | .388 (+.018 ± .006) | .926 (+.007 ± .020) |
| Nearest .7-.9 (216) | .0509 (+.0055 ± .0059) | .218 (+.019 ± .025) | .572 (+.022 ± .005) | .543 (+.031 ± .005) | .944 (+.028 ± .013) |
| Nearest ≥ .9 (70) | .1348 (+.0214 ± .0134) | .314 (+.014 ± .032) | .662 (+.014 ± .009) | .753 (+.026 ± .008) | .971 (+.029 ± .020) |

Novel molecules by spectrum and formula: no slice differs from the novel mean by 2 standard errors.
- Peaks ≤ 20, 20-40 and > 40: precision +.006, +.016 and +.018.
- 1, 2-4 and ≥ 5 spectra: +.013, +.009 and +.020.
- timsTOF (31): precision +.021 ± .007, p̂ +.004 ± .004.
- [M+H]+ (146): precision +.018, against +.008 for other adducts (71).
- Formula-wrong under `ft-nopair` (23 molecules): the pretrained encoder fixes .39 of them (+.39 ± .10), but their
  p̂ stays 0. They miss 3.1 common and 18 rare bits.

### 1.2 Which bits moved (novel, `ft-clean` against `ft-nopair`) [local]

| Metric | Novel (217) | Novel S (81) | Relatives (286) |
|---|---|---|---|
| Common misses ↓ | 2.14 (−.12 ± .09) | 1.26 (−.16 ± .11) | 1.11 (−.09 ± .07) |
| Rare misses ↓ | 15.1 (−.81 ± .18) | 9.5 (−.80 ± .25) | 9.3 (−1.17 ± .23) |
| No missed common bit ↑ | .254 (−.009 ± .024) | .395 (+.000 ± .043) | .594 (+.035 ± .021) |
| False strength ↓ | .242 (+.0006 ± .0036) | .173 (−.0002 ± .0028) | .278 (−.0002 ± .0043) |
| Rare recall ↑ | .341 (+.034 ± .008) | .366 (+.046 ± .016) | .690 (+.037 ± .007) |

The gain is a shift of rare true bits into the top 64 at unchanged false strength. On novel molecules, only the rare
term is significant.

### 1.3 The conversion zone [local]

| Slice (n) | p̂ ↑ | Found ↑ | Precision ↑ | True mass ↑ | Common misses ↓ | Rare misses ↓ | False strength ↓ |
|---|---|---|---|---|---|---|---|
| Novel hit zone (38) | .118 (−.010 ± .024) | .579 (−.105 ± .073) | .318 (+.009 ± .007) | .424 (+.001 ± .011) | .68 (+.00 ± .14) | 5.8 (−.58 ± .35) | .158 (+.002 ± .005) |
| Novel dead zone (179) | .0042 (+.0028 ± .0026) | .022 (+.011 ± .011) | .382 (+.016 ± .004) | .334 (+.020 ± .004) | 2.45 (−.15 ± .10) | 17.1 (−.85 ± .21) | .259 (+.000 ± .004) |
| Relatives hit zone (85) | .229 (+.023 ± .018) | .682 (−.047 ± .060) | .485 (+.004 ± .003) | .655 (+.015 ± .009) | .31 (+.02 ± .05) | 2.6 (−.27 ± .15) | .170 (−.007 ± .004) |
| Relatives dead zone (201) | .0050 (+.0037 ± .0015) | .055 (+.045 ± .015) | .640 (+.027 ± .006) | .568 (+.035 ± .005) | 1.45 (−.14 ± .10) | 12.1 (−1.56 ± .32) | .323 (+.003 ± .006) |

- The hit zone holds .95 of `ft-nopair`'s novel truth and .86 of `ft-clean`'s. Its molecules are small: median 13
  atoms and precursor m/z 186, against 24 atoms and 346 in the dead zone.
- In the hit zone, common misses moved for 11 of 38 molecules, 5 down and 6 up. Rare misses moved for 23: 13 down
  and 10 up.
- Found churn on novel molecules: 5 gained, 7 lost, 21 found by both.
  - Four of the five gains took 3-12 fewer rare misses. For example, mona 6031 went from 4 common and 16 rare
    misses to 0 and 4, and p̂ from 0 to .44. The fifth gain had false strength fall from .19 to .14.
  - Five of the seven losses had 1-3 more rare misses.
- Within novel molecules, bits do convert. Split by the precision change into tertiles:
  - the top third (+.080 precision, −1.25 common misses) gained p̂ +.017 ± .011 and found +.059 ± .033;
  - the bottom third (−.019 precision, +.46 common misses) lost p̂ −.009 ± .007.

  The mean gain is small against per-molecule churn: the standard deviation of the precision difference is .050,
  and .30 of novel molecules lose precision. Two unrelated recipe variants (`dedup-peaks`, `full-d512-e5`) churn
  .044 against `ft-nopair` at a mean change of 0.

### 1.4 Multiplier framing [local]

A conditional Poisson model with a molecule fixed effect, fitted over 12 final-epoch fine-tunes, explains each
molecule's truth count by its own misses and false strength across runs (script `g2.py`):

| Covariate (within molecule) | Novel (217) | Novel S (81) | Relatives (286) |
|---|---|---|---|
| Missed common bit | ×.79 (±.10 log) | ×.69 (±.12) | ×.79 (±.09) |
| Missed rare bit | ×.80 (±.04) | ×.80 (±.05) | ×.80 (±.03) |
| +.1 false strength | ×.86 (±.06) | ×.92 (±.06) | ×.91 (±.02) |

- Applied to the mean changes, the novel bits predict ×1.20 (rare) and ×1.03 (common).
- Weighted by where the truth sits, they predict ×.94-1.0, because the hit zone's rare misses did not fall on the
  molecules that carry the truth.
- Realised novel truth count: 84 against 82 (×1.02).
- On the hit zone alone, −.58 rare misses give about ×1.14, that is novel p̂ +.003 [est.]. That is under one
  standard error at 217 novel molecules.

### 1.5 Over epochs [local]

| Epoch | Novel precision, clean − nopair ↑ | Novel p̂, clean / nopair ↑ | Novel found, clean − nopair ↑ |
|---|---|---|---|
| 0 | +.047 ± .004 | .0014 / .0026 | −.018 ± .011 |
| 1 | +.033 ± .005 | .0089 / .0115 | −.014 ± .021 |
| 2 | +.023 ± .004 | .0179 / .0167 | −.005 ± .020 |
| 3 | +.019 ± .004 | .0193 / .0184 | +.032 ± .020 |
| 4 | +.015 ± .003 | .0242 / .0236 | −.009 ± .016 |

- The bit lead is largest when the decoder is least ready, and it shrinks as `ft-nopair` catches up.
- In the encoder-only screen the lead settles at about +.017 from epoch 3. In the fine-tune it is still falling at
  epoch 4.
- So the head start is spent while the decoder learns to use the tokens. What remains is the steady +.015 shown
  above.
- The epoch-3 found lead (+.032) reversed at epoch 4. That swing is churn.

### 1.6 Against `ft-nopair-warm` (stage 2 without pretraining) [local]

| Slice | p̂ ↑, clean − warm | Precision ↑ | True mass ↑ | Formula top-1 ↑ |
|---|---|---|---|---|
| All | −.0036 ± .0030 | +.006 ± .003 | −.006 ± .003 | +.016 ± .010 |
| Relatives | −.0105 ± .0047 | +.008 ± .004 | −.007 ± .005 | +.025 ± .012 |
| Novel | +.0055 ± .0034 | +.003 ± .003 | −.004 ± .004 | +.005 ± .018 |
| Novel hit zone (38) | +.025 ± .015 | −.001 ± .006 | −.019 ± .008 | −.026 ± .026 |

- The encoder-only stage costs novel molecules: `ft-nopair-warm`'s novel p̂ falls from .0170 at epoch 0 to .0138 at
  epoch 3 while relatives climb from .064 to .079.
- Its validation retrieval loss is the worst of the three runs (.0985, against .0974 for `ft-nopair` and about .094
  for `ft-clean`). It fits the kNN memory to relatives.

## 2. Mechanism

### 2.1 Fit, not regularisation [local, `metrics.csv`]

Final epoch of the encoder-only screens, `nopair` → `pre-clean`:

| Loss | Training (last 200 logged steps) ↓ | Validation ↓ | Relative validation drop ↑ |
|---|---|---|---|
| Fingerprint | .0237 → .0222 | .0254 → .0239 | .06 |
| Formula | .0018 → .0012 | .0024 → .0017 | .30 |
| Retrieval | .0978 → .0951 | .0971 → .0946 | .026 |

Training and validation losses fall by the same amount, so the train–validation gap is unchanged. Pretraining gives
better features, not less overfitting. The formula loss moves five times more than the fingerprint loss, relative
to its size.

### 2.2 Which molecules gain, across objectives [local]

Each pretrained screen's per-molecule gain over `encoder-screen-nopair` (2,008 molecules) was regressed on 14
standardised features (`g4.py`):
- molecule: heavy atoms, nearest Tanimoto, N + O count, any S/P/halogen, molecular mass defect, aromatic rings,
  fraction sp3;
- spectrum: peaks, spectra per molecule, share of peaks under .02 of the base peak, share of peaks with a common
  neutral-loss partner (15 losses, ±3 mDa), share with an isotope partner, timsTOF, [M+H]+.

Coefficients are per standard deviation; * marks more than 2 standard errors.

| True-mass gain on | Mean gain ↑ | S/P/halogen | Mass defect | Nearest | Weak-peak share | Neutral-loss density | Peaks |
|---|---|---|---|---|---|---|---|
| All, `pre-clean` | +.026 | +.0065* | +.0052* | +.0042* | −.0034 | +.0010 | +.0001 |
| All, `electra-gemsa` | +.024 | +.0064* | +.0040* | +.0026 | −.0028 | +.0032 | +.0002 |
| All, `pre-intensity` | +.018 | +.0065* | +.0044* | +.0035* | −.0005 | +.0043* | +.0027 |
| All, `pre-dino2` | +.013 | +.0042* | +.0020 | +.0033* | −.0015 | +.0014 | +.0044* |
| Novel, `pre-clean` | +.023 | +.0035 | +.0057 | +.0107* | −.0054* | +.0011 | +.0005 |

- **Composition: the most consistent signal.** Every transferring objective gains more on molecules with S, P or
  halogens and with a higher mass defect. On novel molecules, `pre-clean`'s formula top-1 gain is +.057 ± .019 with
  S/P/halogen (350 molecules), against +.028 ± .010 without. `encoder-screen-nopair`'s novel formula top-1 is .74
  for those molecules, against .93 for the rest. The gain is largest where composition is hardest.
- **Query: better retrieval, used where a neighbour exists.**
  - The novel gain grows with nearest Tanimoto: the true-mass tertiles are +.018, +.027 and +.025.
  - `pre-clean` has the lowest validation retrieval loss of any run (.0946, against .0971 random).
  - Objectives that train only the query token improve retrieval less: F `heldout` .0962, H `dino` .0978. So the
    better query comes from the shared peak features, not from training the query token.
- **Noise robustness: not supported.** The gain is smaller, not larger, on spectra with many weak peaks: novel
  true-mass tertiles of +.029, +.022 and +.020 from fewest to most weak peaks.
- **Fragment relations: not separately visible.** The neutral-loss density tertiles are flat (+.021, +.024 and
  +.025), and the coefficient is about 0 once peaks are controlled. The probe is coarse, and ELECTRA's detector uses
  relational cues by construction ([donor selection](electra-donor-selection.md#2-which-cues-separate-fakes-and-which-are-chemistry)),
  so "relational cues in the service of composition" cannot be told apart from composition here.
- **Molecule size.** Bit precision gains grow with heavy atoms (+.006 per standard deviation over all molecules),
  and novel S true mass gains least (+.009 ± .006 in the fine-tune).
  - This is not a data gap: .57 of GeMS-A precursors are under m/z 250 (median 224), and the hit zone's precursor
    interquartile range, m/z 135-268, covers .52 of GeMS-A.
  - Small molecules are limited elsewhere: the prior, false tokens and the decoder.

### 2.3 Why the gain is mostly rare bits

Composition and mass-defect sense fits that pattern [est.]:
- It raises the probability of heteroatom-specific bits (S, P, halogen and N/O environments), most of which are
  rare. It also raises the probability of the formula.
- It says little about which carbon-skeleton environment (the common bits) a small molecule has, or which of the
  plausible rare bits are false.
- So false strength does not move, and the complete-common share does not move.

The decoder needs those two to convert a near-threshold molecule.

## 3. Literature (brief) [memory]

- ELECTRA (Clark et al., ICLR 2020): replaced-token detection is most sample-efficient at small compute, and its
  margin over masked prediction narrows with more fine-tuning data and compute. Here too the head start (+.047 at
  epoch 0) narrows to a steady margin.
- DreaMS (Bushuiev et al., Nature Biotechnology 2025) pretrained on GeMS with masked peaks. Its fine-tuned tasks
  include composition-type ones such as fluorine detection. That is consistent with the composition-heavy transfer
  measured here.
- Representation gains that do not move exact-match recovery when a downstream generator is the bottleneck are the
  common pattern in retrieval and generation pipelines. The bottleneck has to be addressed where the conversion
  happens.

## 4. Experiments

### E1. Re-validate both checkpoints on 2,048 molecules, with a sample split (no training)

- **Run.** `scripts/adhoc/validate_checkpoint.py` on `ft-clean` and `ft-nopair` `last.ckpt` with
  `--validation.molecules 2048` and 32 samples (`generation.validation_samples`), same seeds.
- **Read.**
  - Paired p̂, overall and novel, at 16 samples (the first 16) and at 32.
  - The hit-zone bit changes on about 160 hit-zone molecules.
  - A 16 + 16 split (16 samples from each checkpoint) against 32 from one.
- **Why.**
  - Novel truth sits in 38 of 217 molecules, and 16-sample binomial noise alone accounts for an SE of .0031 of the
    .0046.
  - At 2,048 molecules and 32 samples, the novel standard error should be about .002 [est.]. That resolves the
    +.003 the bit changes predict.
  - `ft-clean` and `ft-nopair` are the least correlated pair on novel per-molecule p̂ (.67). Two recipe variants
    give .81, and `ft-clean` against `ft-nopair-warm` .81.
  - In-sample at 64 samples, novel found is .119 for `ft-clean` alone and .149 for a 32 + 32 split. Three-way with
    `ft-nopair-warm` it is .174. These figures are optimistic, because molecules unhit at 16 samples count as 0.
- **Expected.** Novel p̂ +.002 to +.004 for `ft-clean`. The split adds about +.02 novel found and leaves p̂ unchanged,
  since p̂ is an average.
- **Cost.** About 4× a 503-molecule validation per checkpoint, roughly 1 h of GPU for both [est.].
- **Decision.** Adopt GeMS pretraining (stage 1) if novel p̂ is within −1 standard error and overall p̂ is up. The
  bits and formula already justify it.

### E2. ELECTRA on the decoder's bit tokens, on top of the `clean` encoder

- **What.** [ELECTRA bit pretraining](../decoder/electra-bit-pretraining.md):
  - **P0.** Recalibrate the 64 strengths with a same-formula pool posterior. No training.
  - **P1.** A context detector over the 64 bit tokens and the formula, trained with bank-neighbour donor fakes. It
    replaces the fixed gate.

  Run P0 on the `ft-clean` checkpoint as well as `ft-nopair`.
- **Why this one.**
  - The hit zone is limited by false strength and the last rare bits. Encoder pretraining moved neither (false
    strength +.002 ± .005).
  - The bit-token probe puts the ceiling at found from .134 to .229 with false tokens at strength 0.
  - The encoder result also gives a design rule for P1's donors: honest labels matter.
    - Donor bits that are true bits of the target are wrong labels, the analogue of the .13 collision fakes. Drop
      them or label them true.
    - Learned generators made fakes too easy.
  - P1 replaces the gate rather than adding a stage.
- **Expected.** +1-2 points of found, novel p̂ +.002-.004 [est.]. It is complementary to the encoder gain, because
  the two act on different molecules.
- **Cost.** P0 about 20 min GPU. P1 about 3 h (two decoder continuations and two fine-tunes).
- **Pass bar.** P0 moves a fifth of the way to the strength oracle on the 2,048-molecule set from E1.

### E3. Drop the encoder-only stage (decided by `ft-clean-warm`, already running)

- **Evidence.**
  - Against `ft-nopair-warm`, `ft-clean` has novel p̂ +.0055 ± .0034, and +.025 ± .015 in the hit zone. Relatives
    are −.0105 ± .0047.
  - The encoder-only stage overfits retrieval to relatives (section 1.6).
- **Prediction.** `ft-clean-warm` gains relatives over `ft-clean` and loses novel p̂, by about half a standard error
  to one standard error each.
- **Rule.** The pre-set rule in the stage test applies. If the result is ambiguous, prefer the removal (1 → 3),
  since novel molecules are the decision slice.

## 5. Amplifiers not recommended

| Idea | Evidence against, for novel p̂ |
|---|---|
| More GeMS-A passes | 976 steps gave +.003 novel true mass; a full pass (82k steps) gave +.022. Even another +.01 would add rare bits to dead-zone molecules that miss 17 rare and 2.4 common bits. It is also an epoch-count run |
| Higher fake rate, harder fakes | `graded` (exact-mass fakes) was level with `clean`, and G (`samerun`) was harder yet taught less. Detection is at .96-.97 and the formula signal is already taken |
| Pretraining the context and adduct path | GeMS-A has no adduct, energy or instrument labels, so there is nothing to learn. The timsTOF and adduct slices show no distinct gain |
| ELECTRA as an auxiliary loss in fine-tuning, layer-wise learning rates, freezing early layers | The pretrained margin erodes only partly: the screen holds +.017 from epoch 3; the fine-tune falls from +.019 to +.015 between epochs 3 and 4. Protecting it might keep about +.005 of bits, which would land on the same far molecules. Freezing also removes the graph-loss gradient that trains the encoder in the champion recipe ([Encoder-only screen](../../validation/runs/encoder-screen.md#why-a-screen)) |
| Precursor-balanced GeMS sampling for small molecules | GeMS-A is already .57 under m/z 250. The small-molecule gap is not a data gap |
| Combining ELECTRA with intensity fakes | `mixed` closed: level on bits, diluted the m/z signal |

What could change this verdict: E1 showing a positive novel p̂ at 2,048 molecules. Then pretraining scale becomes
worth a test, framed as an idea such as a larger encoder, not as more passes.

## Reproduction

Scripts are in the session scratchpad
`/tmp/scratchpad/gems-gain/`.
They were run with nice 19 and 4 threads, on CPU.

| Script | What it computes |
|---|---|
| `g1.py <epoch>` | Paired slices and miss decomposition for `ft-clean`, `ft-nopair` and `ft-nopair-warm`; output in `g1-e4.txt` |
| `g2.py <epoch>` | The conditional Poisson fit and the attribution; output in `g2-e4.txt` |
| `g3.py` | Training and validation losses per epoch, from `metrics.csv` |
| `g4.py` | Screen-gain regressions on spectrum and molecule features. It reads only the validation molecules' rows of `mzs.npy` and `intensities.npy`, about 10k rows |
| `g5.py` | The hit and dead zones and churn; output in `g5.txt` |
| `g6.py` | Sample-split expected found and between-run correlations |
| `g7.py` | The per-epoch trajectory |
| `g8.py` | The GeMS-A precursor distribution, from 1 in 200 rows |

Inputs:
- `outputs/training/{ft-nopair,ft-nopair-warm,ft-clean}/fold-0/validation/epoch-4.parquet`
- `outputs/training/encoder-screen-*/fold-0/validation/epoch-4.parquet`
- `data/prepared/spectra-v2-9f0d26c510ae`
- `data/prepared/structures-v1-8b38dd6ea23b/labels.parquet`

The paired formula top-1 differences here (+.024 overall, +.018 novel) come from the join on library and structure.
