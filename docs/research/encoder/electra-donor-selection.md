# Donor selection for vanilla ELECTRA

**Status, 2026-11-09.** Research only; nothing built or queued. Question: which fake peaks should vanilla donor
ELECTRA (`replaced`, `electra-gems-a`) use so it transfers more to novel molecules? The current task and its results
are in [Encoder pretraining on GeMS](../../validation/runs/encoder-pretraining.md). The earlier cue test is in
[Pretraining alternatives](pretraining-alternatives/survey.md#11-the-isotope-shortcut-does-not-explain-965-detection).

Tags: [local] measured here; [source] read today; [memory] not re-fetched; [est.] estimate.

## Answer

- **Recommended: `clean`, vanilla with an honest donor draw.** Same donors, rate and detector, but three rules
  replace the with-replacement draw:
  - each donor peak is used at most once per spectrum;
  - a fake within 10 mDa of **any** of the anchor's peaks is dropped (vanilla checks only the peak it replaces);
  - donors whose precursor is within 10 mDa of the anchor's are skipped.

  Today 0.32 of vanilla's fakes are a shortcut or a wrong label:
  - 0.22 are exact copies of another fake, because one donor peak was drawn twice;
  - 0.13 sit on a real peak of the anchor, and every detector catches only .03-.06 of these.

  At an equal small budget, a detector trained on `clean` fakes beats one trained on vanilla fakes on every fake type,
  including vanilla's own legitimate fakes (recall .387 against .337)
  ([evidence](#1-what-vanillas-fakes-are-made-of), [probe](#3-mini-detector-probe)).
- **Runner-up: `graded`, `clean` with half the fakes at exact mass.** For half the chosen peaks, the fake is a donor
  peak with the same nominal mass as the peak it replaces, so only the mass defect is wrong (median .073 Da). The
  rest are `clean` fakes. This is the fake a perfect-nominal generator would make, the generator A and A2 failed to
  learn. In the probe it matches the exact-mass specialist on exact-mass fakes and beats `clean` on coarse fakes, but
  at a lower specificity ([evidence](#7-runner-up-graded)).
- **Rejected:**
  - loss-consistent fakes (initial idea 2);
  - similarity-hard donors (idea 3);
  - strength weighting or rate changes as a first step (idea 4);
  - exact-mass fakes alone ([reasons](#4-the-initial-ideas)).

## 1. What vanilla's fakes are made of

Probe: random GeMS-A rows (seed 0), shuffled into batches of 512 as in training. Vanilla's corruption is
reimplemented in numpy: a donor ±8 ranks away in precursor order, a .15 draw, below the precursor, more than 10 mDa
from the original [local].

| Measure (vanilla) | Value |
|---|---|
| Realised fake rate | .142 |
| Fakes that copy another fake (same donor peak drawn twice; bit-identical m/z) | .217 |
| Fakes within 10 mDa of a remaining real peak of the anchor | .127 |
| Either | .317 |
| Donors with a precursor within 10 mDa of the anchor's (the same compound from another run) | .073 |
| Donors with a precursor within 1 Da | .229 |
| Donor precursor gap, quantiles .25 / .5 / .75 / .9 | 1.0 / 3.0 / 6.6 / 16.9 Da |
| Clean spectra: real peaks with another real peak within 10 / 5 / 2 mDa | .061 / .028 / .004 |
| Donor peaks (median) / fakes per spectrum (median) | 48 / 7 |

- **Twins are a free shortcut.** Seven draws with replacement from 48 donor peaks often repeat. A real spectrum
  almost never holds two equal m/z values (.004 of real peaks have a neighbour within 2 mDa), so both copies are fake
  on sight. The finest Fourier wavelength in `MZ_WAVELENGTHS` is 5 mDa, so the backbone can see the equality
  [est.]. These 0.22 of fakes teach no chemistry.
- **Collisions are wrong labels.** A fake within 10 mDa of a real peak repeats a mass that the spectrum really
  contains. No mass relation can say which copy is fake; only intensity hints. ELECTRA labels a sampled token equal
  to the original as real (Clark et al. 2020) [memory]. Vanilla applies that rule only to the replaced peak.
- **Same-compound donors make false negatives.** 0.073 of donors share the precursor within 10 mDa. 0.43 of their
  fakes collide; the rest are likely real fragments of that compound that fell outside the anchor's top 100.
- **These likely dominate the residual error.**
  - At the final .972 accuracy the errors are .028 of peaks.
  - Collisions alone are .018 of peaks (.127 × .142), and the probe detectors miss .94-.97 of them [est.].

## 2. Which cues separate fakes, and which are chemistry

Same probe, 10 batches of 512 per scheme. "Real" means the uncorrupted peaks of the corrupted spectra. The MLP is a
2-layer, 64-wide net on 11 hand features of one peak: the cues below, strength, m/z ÷ precursor and the precursor. It
trains on half the peaks and scores the other half, so it measures how far simple per-peak rules go [local].

| Cue: fake / real | vanilla | G `samerun` | loss-shifted (idea 2) | same nominal, 16 donors |
|---|---|---|---|---|
| Another peak within 10 mDa (twins, collisions) | .322 / .070 | .348 / .095 | .284 / .063 | .176 / .072 |
| ±1.00336 Da isotope partner | .076 / .167 | .105 / .166 | .069 / .166 | .066 / .172 |
| Common neutral-loss difference to another peak (±3 mDa) | .425 / .677 | .388 / .490 | .380 / .677 | .410 / .679 |
| Loss defect more than .05 Da off the per-nominal-loss median | .660 / .450 | .618 / .542 | .500 / .450 | .631 / .451 |
| Fragment defect more than .02 Da off the per-nominal median | .695 / .653 | .743 / .721 | .858 / .654 | .698 / .654 |
| Loss of .3-12.5 Da (not H₂) | .057 / .028 | .058 / .036 | .033 / .028 | .029 / .028 |
| Donor shares the precursor (10 ppm) | .066 | **.322** | .074 | .070 |
| Hand-feature MLP: AUC / accuracy (base) | .812 / .874 (.858) | .747 / .869 (.860) | .830 / .879 (.859) | .782 / .881 (.879) |
| Median distance from the fake to the original | 46.9 Da | 43.0 Da | 48.1 Da | .075 Da |

- **Per-peak rules explain little.** The MLP reaches .874 against a .858 base rate; the backbone reaches .972. The
  rest is relational: exact differences to other peaks, and loss consistency with the precursor. Fingerprints and
  formulas need those same cues, since neutral losses mark substructures and loss defects mark composition.
- **Isotope cues stay weak**, as in [section 1.1 of the alternatives](pretraining-alternatives/survey.md#11-the-isotope-shortcut-does-not-explain-965-detection).
  Isotope-mimicking fakes would remove a minor cue.
- **Why G was harder yet taught less.** Contiguous same-run windows put the same compound next in precursor order:
  0.322 of G's donors share the precursor, against 0.066 for vanilla. So most of G's extra hardness is false
  negatives (fakes that really are fragments of the anchor's compound), not finer chemistry. This is the lesson of
  hard-negative mining: hardness helps only once false negatives are corrected (Robinson et al., ICLR 2021) [source].
- **The useful hardness is exact mass.** Same-nominal fakes keep every nominal relation of the replaced peak, yet
  their loss defects stay off (.631 against .451). They can still be detected, but only at the defect level.

## 3. Mini-detector probe

**Setup** [local]:
- Model: a 2-layer, 64-wide copy of `LightPeakEncoder`'s inputs (the repository's `encode_mz` on m/z and loss,
  strength and √strength, a precursor token and context) with a linear detector.
- Training: batch 256 with a ±4 donor window (the same precursor-gap density as ±8 in 512), AdamW 1e-3, 1,500 steps
  on 49,000 GeMS-A spectra.
- Scoring: 10,240 held-out spectra under every scheme, with fixed corruption seeds. About 6 min per scheme on CPU.
- Realised fake rates: vanilla .142; `clean` (.185 draw) .140; `nominal` (same-nominal only, 4 donors, .3 draw)
  .120; `graded` (.185 draw) .147.

Fake recall by kind (specificity on real peaks in the last column):

| Trained on ↓, scored on → | Vanilla: twins | Vanilla: collisions | Vanilla: other | `clean` | `nominal` | Specificity |
|---|---|---|---|---|---|---|
| vanilla | .353 | .061 | .337 | .342 | .260 | .987 |
| `clean` | .385 | .027 | .387 | .398 | .304 | .982 |
| `nominal` | .242 | .034 | .289 | .280 | **.402** | .983 |
| `graded` | .396 | .044 | **.432** | **.433** | .401 | .974 |

Recall plus specificity (Youden's J + 1), which corrects for the different operating points:

| Trained on ↓, scored on → | Vanilla: other | `clean` | `nominal` |
|---|---|---|---|
| vanilla | 1.324 | 1.329 | 1.246 |
| `clean` | 1.368 | 1.380 | 1.286 |
| `nominal` | 1.271 | 1.263 | **1.385** |
| `graded` | **1.405** | **1.407** | 1.374 |

- **Collisions are undetectable.** Every detector catches .03-.06 of them, against .29-.43 of other fakes. They are
  label noise, not hard examples.
- **`clean` beats vanilla at equal steps on every column**, vanilla's own legitimate fakes included (+.044 J).
  Removing the twins and collisions speeds up learning the chemistry, and nothing is lost.
- **Exact-mass fakes alone specialise.** `nominal` is best on its own fakes and worse than vanilla on coarse ones
  (1.263 against 1.329 on `clean` fakes). Exact-mass fakes alone do not teach the coarse skill that vanilla transfers.
- **The mixture gets both.** `graded` is best on coarse fakes and within .011 of the specialist on exact-mass fakes.
  It runs at a lower specificity (.974), so part of its recall gain is the threshold, and J is a one-threshold
  summary.
- The tiny model is far from the backbone's .972. It ranks schemes at an equal small budget; it does not predict
  final accuracy or transfer.

## 4. The initial ideas

| Idea | Verdict | Evidence |
|---|---|---|
| 1. Same-nominal-mass donors that differ only in mass defect | **Kept as half of `graded`** (runner-up), not alone | Defect gap median .073 Da (quartiles .036 / .162), well above the 10 mDa tolerance. Learnable: a vanilla-trained detector catches .26 of them. Alone it loses the coarse skill (J 1.263 against vanilla's 1.329 on `clean` fakes), and it could never fake peaks at nominal masses no donor has |
| 2. Neutral-loss-consistent fakes (the donor's loss applied to the anchor's precursor) | Rejected | It moves the inconsistency from the loss to the fragment: loss-defect cue .500 / .450, fragment-defect cue .858 / .654. Per-peak rules separate it better than vanilla (AUC .830 against .812), so it is easier |
| 3. Similarity-hard donors by binned-cosine neighbours | Rejected | It selects the same compound, as G did (0.322 same-precursor donors), and buys hardness with false negatives |
| 4. Strength-weighted loss or rate changes | Not first | It reweights the same flawed fakes; the 0.32 share of twins and collisions does not depend on strength. Try it only once the fakes are honest |
| Isotope-mimicking fakes | Not proposed | The isotope cue is weak (.076 / .167), and a rule on it falls below the base rate |
| Intensity-matched fakes | Covered by `mixed` | Running now |

## 5. Literature

| Work | Lesson | Use here |
|---|---|---|
| ELECTRA (Clark et al., ICLR 2020) [memory] | A generator 1/4-1/2 the discriminator's size works best; a too-strong one makes the task too hard. A sampled token equal to the original counts as real, which helped | `clean` extends "equal to the original is real" to "equal to any peak of the spectrum is no fake" |
| Learning to Sample Replacements for ELECTRA (Hao et al. 2021, [arXiv 2106.13715](https://arxiv.org/abs/2106.13715)) [source: abstract] | Replacements drift toward correct tokens; a focal loss and hardness-aware sampling counter this and lower the discriminator's variance | Twins and collisions are the donor version of correct-token replacements |
| AMOS (Meng et al., ICLR 2022, [arXiv 2204.03243](https://arxiv.org/abs/2204.03243)) [source: abstract] | A mixture of generators at several difficulties beats one generator (about +1 GLUE) | Vary the difficulty instead of maximising it. `graded` is a fixed two-level mixture; the probe shows the mixture beats either level alone |
| COCO-LM (Meng et al., NeurIPS 2021, [arXiv 2102.08473](https://arxiv.org/abs/2102.08473)) [source: abstract] | Detect-and-correct plus a sequence contrast matched ELECTRA's MNLI at half the compute | A head that predicts the true defect could follow `graded`; not proposed (stacking) |
| Contrastive learning with hard negatives (Robinson et al., ICLR 2021, [arXiv 2010.04592](https://arxiv.org/abs/2010.04592)) [source: abstract] | Hard negatives help only with debiasing against false negatives; too much hardness hurts | G's lesson, and why `clean` comes first |
| DreaMS (Bushuiev et al., Nat. Biotechnol. 2025) [memory] | Masked-peak m/z prediction on GeMS, masked peaks drawn in proportion to intensity, plus retention order | Masked prediction already lost to detection here (B). Intensity-proportional selection is a form of idea 4 |

## 6. Recommended experiment: `clean`

### Procedure

Per batch of 512 spectra, as vanilla, with `donors` unchanged (one donor within ±8 ranks in precursor order):

1. `chosen`: each valid peak with probability `replace_fraction` = **.185** (vanilla .15). The filters drop about a
   quarter of the draws, so the realised rate stays near vanilla's .142 (probe: .140).
2. The donor's valid peaks are shuffled. The chosen anchor peaks, in random order, take one shuffled donor peak each,
   so no spectrum gets the same donor peak twice. Chosen peaks beyond the donor's peak count get none.
3. A drawn peak becomes a fake only if:
   - it exists and lies below the anchor's precursor (as now);
   - it is more than `DONOR_TOLERANCE` (10 mDa) from **every** peak of the anchor, the replaced one included;
   - the donor's precursor is more than 10 mDa from the anchor's.
4. Detector, loss, intensities, precursor token and schedule are as vanilla (`detection`).

### Code

`src/enveda_casmi/training/encoder_pretraining.py`. Add `"clean"` (and `"graded"` for the runner-up) to
`EncoderPretrainingConfig.objective` and to the binary-detector tuple in `__init__`.

```python
    def clean_masses(
        self, mzs: torch.Tensor, precursors: torch.Tensor, chosen: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mzs > 0
        donors = self.donors(precursors)
        pool = mzs[donors]
        shuffled = pool.gather(
            1, torch.rand_like(pool).masked_fill(pool == 0, 2.0).argsort(dim=1)
        )
        slots = (
            torch.rand_like(mzs).masked_fill(~chosen, 2.0).argsort(dim=1).argsort(dim=1)
        )
        drawn = shuffled.gather(1, slots)
        collide = (
            ((drawn.unsqueeze(2) - mzs.unsqueeze(1)).abs() < DONOR_TOLERANCE)
            & valid.unsqueeze(1)
        ).any(dim=2)
        distinct = (precursors[donors] - precursors).abs() > DONOR_TOLERANCE
        usable = (
            chosen
            & (drawn > 0)
            & (drawn < precursors[:, None])
            & ~collide
            & distinct[:, None]
        )
        return drawn, usable

    def clean_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        chosen = self.sampled(mzs, self.config.encoder_pretraining.replace_fraction)
        drawn, replaced = self.clean_masses(mzs, batch["precursors"], chosen)
        loss, accuracy = self.detection(
            batch, torch.where(replaced, drawn, mzs), replaced
        )
        return {
            "loss": loss,
            "accuracy": accuracy,
            "replaced": masked_mean(replaced.float(), (mzs > 0).float()),
        }
```

- **Why the slots are distinct:** `slots` is a permutation of positions, chosen peaks first, and `shuffled` puts the
  donor's peaks first in random order, so different positions read different donor peaks. Padding reads 0 and is
  dropped by `drawn > 0`.
- **Cost:** two argsorts over 100 and one 512 × 100 × 100 comparison (the size of `isotope_partners`) in the same
  compiled graph. Expect vanilla's 57 min per pass [est.].
- **If it wins,** it replaces vanilla's draw: `replaced_losses` takes `clean_losses`' body, and `samerun`, `gauge` and
  `mixed` draw through `clean_masses`. No flag keeps the old draw.

### Queue lines (for the user)

```
pre-clean||--paths.gems data/prepared/gems-a --encoder-pretraining.objective clean --encoder-pretraining.replace-fraction 0.185|scripts.pipeline.pretrain_encoder
encoder-screen-pre-clean||--trainer.encoder-only --validation.molecules 2048 --paths.encoder-weights outputs/training/pre-clean/encoder.pt
```

### Expected detection and alarms

- **Expected accuracy: .975-.985 at the end of the pass, against vanilla's .972** [est.]. It is higher because
  collisions (about .017 of peaks, nearly all missed by vanilla) are gone. Twins (.031 of peaks, nearly free) are
  replaced by fakes that need chemistry. The base rate is about .86. Higher accuracy here is not "easier" in A's
  sense: the learnable fakes come from the same donors, and only the unlearnable labels are gone.
- **Alarms:**
  - `replaced` outside .13-.15 means the draw or filters are wrong. Fix `replace_fraction` and restart.
  - Accuracy above .99 at any point, or more than .015 above vanilla's curve at the same step within 10k steps
    (vanilla: .944 early, .962 at 20k), means a new leak. The first suspect is the per-spectrum fake count.
  - Accuracy below .95 at 20k steps means the task got harder by an unexpected route (G ran at .93).
  - Throughput below 22 steps/s (vanilla 24) means part of the loss fell out of the compiled graph.

### Success criterion

Final epoch of `encoder-screen-pre-clean`, paired by molecule against `encoder-screen-electra-gemsa`, on the 924
novel molecules.

- **Adopt** (`clean` replaces vanilla's draw): both hold.
  - Novel true mass is above vanilla by at least 2 standard errors (about +.004).
  - Novel precision is not below vanilla by more than 1 standard error (≥ −.002).
- **Clear win:** novel precision also above vanilla by at least 2 standard errors (about +.004).
- **Level** (both within 2 standard errors): the dirty fakes were harmless. Adopt `clean` anyway as the base for
  `graded`: it costs nothing and its labels are right by construction.
- **Loss** (novel true mass −2 standard errors): the twins or collisions did useful work, which the probe argues
  against. Check `replaced` and accuracy for a bug before reading anything else.
- **Confound:** `electra-gems-a` coded missing energy and signal level as 0; new runs use −1. A margin under 2
  standard errors cannot separate the two changes.

**Expected effect** [est.]: +.002 to +.006 novel true mass. G lost .011 against vanilla with 0.26 more
same-compound donors. `clean` removes those donors, the collisions (another 0.13 of fakes) and the twins (0.22).

## 7. Runner-up: `graded`

### Procedure

`clean`'s draw, with half the chosen peaks faked at exact mass:

1. Draw `chosen` (`replace_fraction` .185) and the `clean` fake for every chosen peak, as above.
2. Candidates: the peaks of `NOMINAL_DONORS` = **4** donors (`donors` called 4 times, ±8 ranks). Drop candidates
   whose donor shares the anchor's precursor within 10 mDa, any at or above the anchor's precursor, and any within
   10 mDa of an anchor peak.
3. A chosen peak with at least one candidate of its own nominal mass (`round` equal) takes, with probability
   `NOMINAL_SHARE` = **.5**, a random such candidate in place of its `clean` fake. 0.56 of peaks have a candidate
   with 4 donors (.81 with 16), so about a third of the fakes are exact-mass fakes.
4. A fake with the same m/z as an earlier fake in the spectrum is dropped. Realised rate in the probe: .147.
5. Binary detector, as vanilla.

### Code

```python
NOMINAL_DONORS = 4
NOMINAL_SHARE = 0.5


    def graded_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        precursors = batch["precursors"]
        valid = mzs > 0
        size, width = mzs.shape
        chosen = self.sampled(mzs, self.config.encoder_pretraining.replace_fraction)
        drawn, usable = self.clean_masses(mzs, precursors, chosen)
        donors = torch.stack(
            [self.donors(precursors) for _ in range(NOMINAL_DONORS)], dim=1
        )
        distinct = (precursors[donors] - precursors[:, None]).abs() > DONOR_TOLERANCE
        pool = (mzs[donors] * distinct.unsqueeze(2)).flatten(1)
        clash = (
            ((pool.unsqueeze(2) - mzs.unsqueeze(1)).abs() < DONOR_TOLERANCE)
            & valid.unsqueeze(1)
        ).any(dim=2)
        pool = pool.masked_fill(clash | (pool >= precursors[:, None]), 0.0)
        match = (pool.unsqueeze(1).round() == mzs.unsqueeze(2).round()) & (
            pool.unsqueeze(1) > 0
        )
        picks = (
            torch.rand(size, width, pool.shape[1], device=mzs.device)
            .masked_fill(~match, -1.0)
            .argmax(dim=2)
        )
        exact = chosen & match.any(dim=2) & (torch.rand_like(mzs) < NOMINAL_SHARE)
        drawn = torch.where(exact, pool.gather(1, picks), drawn)
        replaced = exact | usable
        earlier = torch.ones(width, width, dtype=torch.bool, device=mzs.device).tril(-1)
        repeated = (
            (drawn.unsqueeze(2) == drawn.unsqueeze(1)) & replaced.unsqueeze(1) & earlier
        ).any(dim=2)
        replaced = replaced & ~repeated
        loss, accuracy = self.detection(
            batch, torch.where(replaced, drawn, mzs), replaced
        )
        return {
            "loss": loss,
            "accuracy": accuracy,
            "replaced": masked_mean(replaced.float(), valid.float()),
            "exact": masked_mean(exact.float(), replaced.float()),
        }
```

- **Cost:** a 512 × 100 × 400 match and random tensor (20M elements, about 80 MB in float32) plus a 512 × 400 × 100
  clash test. Expect about 60 min per pass [est.].
- **Queue lines:** as `clean`, with `pre-graded`, `--encoder-pretraining.objective graded` and the same
  `--encoder-pretraining.replace-fraction 0.185`.

### Why it could beat `clean`

- An exact-mass fake keeps the nominal fragment and loss pattern of the replaced peak. Only its composition is wrong,
  by a defect .036-.162 Da off (quartiles): about O against CH₄ (36 mDa), NH₂ against O (24 mDa), S against O₂
  (18 mDa). Catching it needs subformula consistency between the fragment, the precursor and the other fragments.
  Formula top-1 and true mass reward exactly that, and they are where vanilla gained most (formula +.028).
- In the ELECTRA frame, it is the fake of a generator that always gets the nominal mass right. A and A2 reached only
  .13-.16 nominal accuracy, which is why their fakes were easy.
- Half the fakes stay coarse, so the coarse skill is kept. The probe shows the mixture beats each kind alone on
  coarse fakes and nearly matches the specialist on exact-mass fakes (section 3).

### Risks and alarms

- **Expected accuracy: .95-.97** [est.]. It should be the lowest of the donor runs but well above the .853 base
  rate.
  - Alarm: below .93 at 20k steps means the defect is not being read.
  - `exact` (the share of fakes at exact mass) should sit near .33; below .25 means the candidate filters are too
    tight.
- **Lower specificity.** The probe ran at .974 against `clean`'s .982. Watch that accuracy is not bought with false
  alarms on real peaks: log real-peak specificity if accuracy drops more than .02 below `clean`'s at the same step.
- **Candidate prior.** Peaks at nominal masses no donor shares get only coarse fakes. Their overall fake rate stays
  close (about .14 against .16), so this is a weak cue, unlike exact-mass fakes alone.

### Success criterion

Against `encoder-screen-pre-clean` (or `encoder-screen-electra-gemsa` if `clean` was not run), with the same paired
reading:
- **Adopt:** novel true mass or novel formula top-1 up by at least 2 standard errors, with novel precision within 1
  standard error.
- **Level:** exact-mass fakes add nothing over honest donor fakes. Close the line.
- **Loss with healthy accuracy:** the coarse share is too small. Do not tune the share; close the line.

## Reproduction

The probe scripts are not in the repository; they lived in the session scratchpad:
- `probe.py`: cue rates and the hand-feature MLP (arguments: `data/prepared/gems-a 10 <schemes>`).
- `dups.py` and `repeats.py`: twins, collisions and donor gaps.
- `mini.py`: the mini detector (arguments: `data/prepared/gems-a src <schemes> 1500 0.185`).

All ran on CPU with 4 threads under `nice -n 19` during the `pre-mixed` pass, and read at most 61,440 memory-mapped
GeMS-A rows.
