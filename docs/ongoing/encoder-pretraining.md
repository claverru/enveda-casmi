# Encoder pretraining on GeMS (stage 1)

The user's staged plan (2026-11-08): (1) self-supervised encoder pretraining on external spectra, (2) encoder-only
supervised training, (3) the joint fine-tune with the pretrained decoder. Stage 2 → 3 transfer is shown by
`ft-nopair-warm` ([Encoder-only screen](encoder-screen.md#full-fine-tunes)). Task choice and its shortcut controls:
[Encoder pretraining objectives](../research/encoder/pretraining-objectives.md).

## Data

- GeMS-A (DreaMS, MIT; `huggingface.co/datasets/roman-bushuiev/GeMS`, `data/GeMS_A/GeMS_A.hdf5`, 24.4 GB) downloaded
  to `data/external/gems/GeMS_A.hdf5`: 41,951,922 positive-mode spectra, top 128 peaks, precursor m/z, charge 1.
- Converted by `scripts/pipeline/prepare_gems.py` to `data/prepared/gems-a/` (about 34 GB): the labelled cache's rule
  (peaks up to the precursor + 2 Da, the 100 strongest, float32), 41,944,706 spectra with at least 5 peaks. Test
  slices `gems-rand50k` and `gems-rand500k` from the ready A1 slices.
- No adduct, collision energy or instrument flag: `OTHER_ADDUCT` and zeros, so the context learns an "unknown".
- `h5py==3.14.0` added, the Kaggle v173 GPU image's version.

## Task: replaced-peak detection (ELECTRA style)

`EncoderPretrainingModule` (`src/enveda_casmi/training/encoder_pretraining.py`) trains `SpectrumBackbone` (the peak
transformer, context MLP and adduct embedding, shared by name with `SpectrumEncoder`) plus a per-token linear
detector. It is the only objective in the code since 2026-11-10, with the clean donor draw of
[Queued after `mixed`](#queued-after-mixed-2026-11-09) (`replace_fraction` .185); the closed objectives below
(`generator`, `masked`, `latent`, `intensity`, `heldout`, `rescan`, `samerun`, `dino`, `sinkhorn`, `mixed`, `gauge`,
`graded`), the `encoder_pretraining.objective`, `mask_fraction`, `generator_dim` and `generator_layers` fields and the
same-run window sampler were removed then; their code is in the last revision before that refactor. The first
version, described next, drew donor peaks with replacement. Per batch of 512 spectra, 15% of real peaks (`encoder_pretraining.replace_fraction`) get the m/z of a
random peak from a donor spectrum within 8 positions in precursor order (`donor_window`), only below the spectrum's
own precursor and at least 10 mDa from the original; intensities and peak count stay, the precursor token is never
replaced. Loss: binary cross-entropy over real peak tokens. Cosine schedule with 5% warmup, 4e-4.
`scripts/pipeline/pretrain_encoder.py` writes `encoder.pt` (keys `encoder.peaks.*`, `encoder.context.*`,
`encoder.adduct.*`) and `encoder-pass-N.pt`; the fine-tune loads it through `paths.encoder_weights`.

## Results

| Run | Data | Steps | Loss ↓ (start → end) | Accuracy ↑ | Note |
|---|---|---|---|---|---|
| electra-test-500k | gems-rand500k, 1 pass | 976 | .428 → .304 | .858 → .886 | 17.4 steps/s; base rate .857 (always "real"), uninformed loss .41; no shortcut (well below the 95% alarm) |

Stage 2 from these encoders (encoder-only screen, final epoch, paired against `encoder-screen-nopair` from random
init; difference ± standard error):

| Encoder | Novel precision ↑ | Novel recall ↑ | Novel true mass ↑ | Novel rare recall ↑ | All precision ↑ | All true mass ↑ | Novel small precision ↑ | Formula top-1 ↑ |
|---|---|---|---|---|---|---|---|---|
| electra-test-500k | .354 (+.003 ± .002) | .564 (+.005 ± .002) | .343 (+.003 ± .002) | .300 (+.006 ± .003) | .480 (+.003 ± .001) | .479 (+.004 ± .001) | +.000 ± .002 | .897 (+.004 ± .005) |
| **electra-gems-a** (one GeMS-A pass, 81,923 steps, 57 min; loss .155 → .079, accuracy .944 → .972) | **.369** (+.017 ± .002) | **.585** (+.026 ± .003) | **.362** (+.022 ± .002) | **.333** (+.039 ± .004) | **.493** (+.016 ± .001) | **.499** (+.024 ± .002) | **+.011 ± .002** | **.922** (+.028 ± .006) |

Even 976 steps on 500k spectra give a small, consistent gain (about 2 standard errors on novel recall and all
precision, 3 on all true mass); it led at epoch 0 (novel precision .306 against .298), was level at epoch 1 and
led again from epoch 2. Novel small molecules did not move.

The full GeMS-A pass is the largest encoder gain so far: 9 standard errors on novel precision and 11 on novel true
mass, novel formula top-1 +.034, and the first change to move novel small molecules (precision +.011, true mass
+.020). It led from epoch 0 (novel precision .343 against .298) and the gap grew every epoch. The detection accuracy
above 95% was not a shortcut: the cues are chemistry (loss mass defect, missing neutral-loss relations; isotope
partners explain little), per [Pretraining alternatives](../research/encoder/pretraining-alternatives.md).
GeMS context used 0 for missing energy and signal level, where the labelled data uses −1; to fix in the loader.

## Overnight queue, 2026-11-08/09

One GeMS-A pass (`scripts.pipeline.pretrain_encoder`, `encoder_pretraining.objective`) then one encoder-only screen
(`encoder-screen-pre-<objective>`, `paths.encoder_weights`), in this order by the runner
`outputs/experiments/encoder-screen/runner.sh` (jobs in `jobs.txt`, log `outputs/training/logs/encoder-screen-queue.log`).
Read each against `encoder-screen-nopair` (random init) and `encoder-screen-electra-gemsa` (donor ELECTRA). GeMS
context now codes missing energy and signal level as −1, as the labelled data does (the donor-ELECTRA run used 0).
Objectives, all in `src/enveda_casmi/training/encoder_pretraining.py`:

| Objective | Run | Task | Loss on the precursor token (kNN query) |
|---|---|---|---|
| A `generator` | pre-generator | ELECTRA with a learned generator: a 64-wide, 2-layer masked-m/z transformer (nominal mass over 2,048 classes plus a mass-defect regression) samples fakes for 15% of peaks; detection weight 50 | no |
| B `masked` | pre-masked | Hide 30% of peaks' m/z and loss features (a learned blank vector), predict nominal mass plus defect | no |
| C `latent` | pre-latent | data2vec: an EMA copy (decay .999) of the full spectrum gives targets normalised per spectrum across valid tokens; the encoder sees 30% hidden peaks and regresses targets on hidden peaks and the precursor token (per-token LayerNorm targets collapsed in a smoke test) | yes |
| E `intensity` | pre-intensity | Hide 50% of peaks' intensities (isotope partners together, base peak never), keep m/z; per-spectrum cross-entropy of the hidden peaks' intensity shares | no |
| F `heldout` | pre-heldout | Remove 50% of peaks (isotope partners together); the precursor token alone scores the removed masses against removed peaks of 3 donors in precursor order (below the anchor's precursor, more than 10 mDa from its peaks), multi-positive InfoNCE weighted by √strength | yes, only |
| D `rescan` | not run (dropped 2026-11-08 23:20 for A2: overlaps F and H on the query, most shortcut risk) | Contiguous 512-row windows (one run, about 200 s); positives are spectra within 10 ppm and 30 s (`rt.npy`), about 40-77% paired per window; precursor replaced by a constant 1,000 and peaks at or above it dropped, so matching uses fragments; each view drops 30% of peaks (without it a random encoder matched 87.5%); InfoNCE at temperature .05 | yes, only |
| A2 `generator`, wide | pre-generator-wide | A with the generator 128 wide and 3 layers (half the encoder's width, as ELECTRA recommends): A's 64-wide, 2-layer generator stalled at about .13 nominal-mass accuracy and its fakes were easier than donor peaks (detection .989 against .972) | no |
| G `samerun` | pre-samerun | Donor ELECTRA on contiguous same-run windows: donors are co-eluting spectra from the same sample | no |
| H `dino` | pre-dino | DINO-style self-distillation ([design](../research/encoder/pretraining-alternatives.md)): disjoint isotope-closed halves of each spectrum as views (strongest 32 peaks globally, 16 in a random m/z window locally), constant precursor 1,000, strength power jitter; EMA teacher (.996 → 1) and projector to 4,096 prototypes, temperatures .1 and .04, centre momentum .9 (updated outside the compiled loss), KoLeo .1; logs entropy, prototypes used and agreement as collapse alarms | yes, only |

Efficiency, 2026-11-08 23:25 (after A started, so A2 and B use it): the 2,048-way mass head of `generator` and `masked`
runs only on hidden positions (a gather) instead of every peak; the loss is unchanged (equal to 1e-5 on a check) and
both compile.

Early A curve (steps 12.5-15k): detection .985, generator nominal-mass accuracy .10, so the generator's fakes are
still easy; the screen decides.

## Overnight results

Final epoch of each encoder-only screen, paired by molecule (difference ± standard error).

| Objective | vs random init (`encoder-screen-nopair`): novel precision / novel true mass / all precision / formula top-1 | vs vanilla ELECTRA (`encoder-screen-electra-gemsa`): novel precision / novel true mass | Verdict |
|---|---|---|---|
| A `generator` (64 wide, 2 layers) | +.001 ± .002 / −.004 ± .002 / −.001 ± .001 / +.007 ± .006 | −.016 ± .002 / −.026 ± .002 | no transfer: the weak generator (about .13 nominal-mass accuracy) made fakes easier than donor peaks (detection .989), so the detector learned little |
| A2 `generator`, 128 wide and 3 layers | +.004 ± .002 / +.001 ± .002 / +.001 ± .001 / +.008 ± .006 | −.013 ± .002 / −.021 ± .002 | no transfer: a wider generator raised nominal-mass accuracy only from .13 to about .16, its fakes stayed easy (detection .988); the learned-generator line is closed at this scale |
| G `samerun` (donors from the same run) | +.009 ± .002 / +.011 ± .002 / +.009 ± .001 / +.012 ± .006 | −.008 ± .002 / −.011 ± .002 | transfers, but less than vanilla ELECTRA: same-run donors made the task harder (detection .93 against .96 at 15k steps) yet taught less; co-eluting compounds may differ in ways unrelated to fingerprint bits |
| H `dino`, first attempt (pre-dino) | crashed at step 0 | | rerun as pre-dino2 after B: the teacher centre was updated in place before backward, which the compiled graph had saved; the update now runs after the optimizer step in `on_train_batch_end` |
| B `masked` (DreaMS-style masked m/z) | +.006 ± .002 / +.006 ± .002 / +.007 ± .001 / +.007 ± .006 | −.011 ± .002 / −.016 ± .002 | transfers (strongest at epoch 0: novel precision .334), but below vanilla ELECTRA and slightly below G at the final epoch |
| H `dino` (pre-dino2) | +.009 ± .002 / +.010 ± .002 / +.009 ± .001 / +.002 ± .006 | −.008 ± .002 / −.012 ± .002 | transfers like G (second place on bits) while training only the precursor token; settled into about 54 coarse prototypes (entropy .11, agreement .88); formula top-1 not improved (dipped to .836 at epoch 2, recovered to .895) |
| C `latent` (data2vec, per-spectrum target normalisation) | +.005 ± .002 / +.006 ± .002 / +.005 ± .001 / +.013 ± .006 (novel formula +.024 ± .009) | −.013 ± .002 / −.016 ± .002 | small bit gain, the smallest of the transferring objectives; the best novel formula top-1 gain after vanilla ELECTRA |
| E `intensity` (masked intensity ranking) | +.010 ± .002 / +.014 ± .002 / +.010 ± .001 / +.016 ± .006 | −.008 ± .002 / −.008 ± .002 | the best of the challengers: highest true-mass gain after vanilla ELECTRA, formula top-1 led every other objective early; trains the intensity channel, which no other objective touches (a candidate to combine with vanilla ELECTRA) |
| F `heldout` (precursor token scores removed peaks; pass 77 min) | +.009 ± .002 / +.014 ± .002 / +.010 ± .002 / +.022 ± .008 (novel) | −.007 ± .002 / −.008 ± .002 | ties E on every metric (novel true mass +.001 ± .002 against E) despite training only the precursor token; the shortcut alarm (top-1 .98) did not cost transfer, but it adds nothing beyond E and stays below vanilla ELECTRA |
| `mixed` (donor m/z or swapped intensity, 3-way head, old donor draw; pass 62 min) | +.012 ± .002 / +.015 ± .002 / +.012 ± .002 / +.035 ± .008 (novel) | −.004 ± .002 / −.007 ± .002 (novel formula −.001 ± .007) | fails the win bar (true mass ≥ +.005 over vanilla): bits land at E's level (novel true mass +.002 ± .002 over E) while formula matches vanilla; the intensity fakes dilute the m/z signal instead of adding to it; line closed |
| `clean` (vanilla ELECTRA, clean donor draw; pass 58 min) | +.018 ± .002 / +.024 ± .002 / — / +.038 ± .009 (novel) | +.002 ± .002 / +.002 ± .002 (novel formula +.002 ± .007, novel false strength +.003 ± .002) | level with vanilla; adopted by the pre-set rule (labels correct by construction, same cost); training accuracy ran .002-.004 below vanilla at equal fake rate, so the remaining fakes are slightly harder; base for `graded` and the stage test |
| `graded` (`clean` plus same-nominal-mass fakes, .28 of fakes exact; pass 59 min) | +.017 ± .002 / +.024 ± .002 / — / +.044 ± .009 (novel) | against `clean`: −.002 ± .001 / +.001 ± .002 (novel formula +.006 ± .007, false strength +.002 ± .002) | level with `clean` on every metric; by the pre-set rule (adopt only on +2 standard errors in true mass or formula) the line is closed: exact-mass fakes add nothing measurable to honest donor fakes; training accuracy .960 at 40k against `clean`'s .967 |

## Next experiment after the overnight queue

**Chosen: `mixed`, ELECTRA with two kinds of fake and a 3-way detector.** Proposed 2026-11-09, not built. Per peak,
either a donor m/z (vanilla ELECTRA, unchanged) or an intensity swapped with another peak of the same spectrum, never
both. One linear head per peak token classifies real, foreign mass or wrong intensity. It replaces the vanilla
`replaced` objective and covers E's intensity channel with no mask vector and no second loss.

### Hypothesis and evidence

Vanilla ELECTRA learns m/z plausibility, that is, which masses belong together; E learns which masses are strong.

**The bar is vanilla ELECTRA itself.** At the final epoch vanilla beats E on every metric in every slice, paired
against `nopair`:

| Metric | Vanilla gain | E gain |
|---|---|---|
| Novel precision | +.017 | +.010 |
| Novel true mass | +.022 | +.014 |
| Novel formula top-1 | +.034 | +.017 |
| Novel small precision | +.011 | +.007 |
| Novel small true mass | +.020 | +.010 |
| All true mass | +.024 | +.018 |

E's only distinctive edge came early: overall formula top-1 .859 against .833 at epoch 0. The hypothesis is therefore
not that `mixed` inherits an E advantage. It is that intensity consistency is information vanilla's fakes never ask
for, partly separate from what vanilla learns (per-molecule gain overlap .54). One detector that must catch both
fakes should add that information on top of vanilla's, without diluting vanilla's mass signal.

- **Two different channels.** Vanilla corrupts only m/z; E only intensity, and is the only objective that touches the
  intensity input. E's early lead shows the intensity channel carries a formula-relevant signal: at epoch 0, E's
  novel formula top-1 gain was +.078 against vanilla's +.051, though its precision gain was +.034 against +.043.
- **Detection beats masked prediction here.** On m/z, donor detection (vanilla, +.017) beat masked prediction (B,
  +.006). E is masked prediction on intensity with a learned `hush` vector the fine-tune never sees. The detection form
  puts a loss on every peak and needs no mask token.
- **Both objectives saturate early, so their passes have room to share.** Vanilla detection accuracy was .962 at 20k
  steps and .972 at 81,919 (loss .108 → .081). E's loss was 2.49 at 10k steps and 2.48-2.53 afterwards, against a
  target entropy of 2.41 and uniform 3.16 on 20,000 GeMS-A spectra, so it took about 90% of the reducible loss by 10k
  steps. Most of each pass adds little.
- **Overlap is partial, but not distinctive to E.** Against vanilla, E's per-molecule gain overlap is .54 and G's
  .58. On the 924 novel molecules alone, the true-mass gain correlations with vanilla are low for every challenger: E
  .17, G .19, H .20, B .13, C .15. So the case for intensity fakes rests on the channel being untouched by vanilla,
  not on a measured complementarity peculiar to E.
- **Hand-built in-spectrum fakes beat learned ones at this scale.** A and A2's learned generators made fakes too easy.
  Swapped intensities come from the spectrum's own distribution, the intensity analogue of donor m/z, so the fakes are
  plausible with no generator.

### Why it beats the alternatives

| Alternative | Why not next |
|---|---|
| Vanilla tuned on one axis (harder donors, higher replace fraction, plausible-mass donors) | G already made donors harder (detection .956 against .972) and taught less (−.008 precision); A made them easier and taught nothing. So the donor difficulty is near a sweet spot, and no donor setting trains the intensity channel |
| ELECTRA plus E's masked-intensity ranking in one pass | Adds a second head, a mask vector and a loss weight, and E's masked form already lost to vanilla on every final metric |
| A learned intensity generator (E's ranker as the ELECTRA generator) | The learned-generator line is closed at this scale (A, A2) |
| Binary detector | Same cost as 3-way, but it would merge the two kinds of fake into one score. The 3-way head makes the encoder say which channel is inconsistent, and per-kind recall comes for free as a control |
| Query-token objectives (F, H) | A separate front. F is still running |

### Design

- **Data, optimiser and schedule:** as `electra-gems-a`: GeMS-A, batch 512, one pass (81,923 steps), AdamW 4e-4,
  cosine with 5% warmup, and the loader's −1 codes for energy and signal level.
- **Draw.** Each valid peak gets one uniform draw `u`.
- **Mass fakes:** `u < replace_fraction` (.15). These are vanilla's donor m/z fakes, unchanged: a random peak from a
  donor within 8 positions in precursor order, below the spectrum's precursor and more than 10 mDa from the original.
  About 14% of peaks.
- **Intensity fakes.** Candidates are peaks with `.15 ≤ u < .45` (`SWAP_FRACTION` .3) that pass three filters:
  - not the base peak (index 0);
  - no ±1.00336 Da partner (±5 mDa) in either direction, so isotope ratios never break;
  - no mass fake on the peak (the draw ranges are disjoint).
- **Pairing.** Candidates are paired at random within the spectrum (a random order, rank r with rank r xor 1), and
  each pair swaps raw intensities.
- **Swap tolerance.** A pair counts as a fake only if its √strengths differ by more than `SWAP_TOLERANCE` .1;
  otherwise neither member changes. This is the intensity analogue of the 10 mDa donor tolerance. √ is the
  variance-stabilising transform for counting noise, so the tolerance is about the same number of noise standard
  deviations at every level: a ratio of 4 at strength .01, 1.5 at .25.
- **Swap rates** [local, 20,000 GeMS-A spectra, numpy]:
  - Without the tolerance, half of random pairs are within a factor 2, mostly weak peaks.
  - With it, about 7.5% of peaks are intensity fakes, and 67% of the fakes involve a peak of strength ≥ .1 (48% with
    tolerance .05).
  - In all, about 21% of peaks are corrupted, against 14% for vanilla.
- **Controls against m/z cues.**
  - A swap leaves every m/z, so the mass set and all mass-defect and neutral-loss relations, untouched. The detector
    can catch an intensity fake only from how intensity fits mass.
  - The intensity multiset is preserved and the base peak never moves, so `strengths` keep their maximum of 1 and no
    normalisation leak exists.
  - Excluding partnered peaks (19% of peaks with the base peak) leaves one weak cue: 100% of swap fakes lack an
    isotope partner, against 67% of real non-base peaks of strength ≥ .2, and only 10% of swap fakes land at ≥ .2.
  - `LightPeakEncoder` has no positional encoding, so the intensity-sorted row order cannot leak.
- **Detector and loss.** `Linear(256, 3)` on the final peak tokens. Targets: 0 real, 1 foreign mass, 2 wrong
  intensity. Cross-entropy, averaged over valid peaks; the precursor token gets no loss, as in vanilla.
- **Logs every `LOG_STEPS`:** `loss`, `accuracy`, `mass_recall`, `swap_recall` and `swapped` (the realised rate).
- **Alarms:**
  - `swap_recall` above .9 within 2,000 steps means a leak.
  - `swap_recall` below .1 after 20k steps means the intensity channel is untrained and the run is vanilla with a
    noisier context.
  - `mass_recall` should reach roughly vanilla's level. Vanilla's .962 accuracy at 20k steps is the reference, though
    accuracy and recall differ.
- **Cost [est.]:** vanilla's backbone pass, plus E's 512 × 100 × 100 partner match and two argsorts over 100. About 60
  minutes per pass.

### Implementation

`src/enveda_casmi/training/encoder_pretraining.py`. `isotope_partners` factors out the partner matrix that
`isotope_closed` builds, and `donor_masses` factors out the donor m/z draw that `replaced_losses` makes. `samerun`
keeps calling `replaced_losses`.

```python
SWAP_FRACTION = 0.3
SWAP_TOLERANCE = 0.1


def isotope_partners(mzs: torch.Tensor) -> torch.Tensor:
    valid = mzs > 0
    gaps = (mzs.unsqueeze(1) - mzs.unsqueeze(2)).abs()
    return ((gaps - ISOTOPE_SPACING).abs() < ISOTOPE_TOLERANCE) & (
        valid.unsqueeze(1) & valid.unsqueeze(2)
    )


def isotope_closed(mzs: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    return chosen | (isotope_partners(mzs) & chosen.unsqueeze(1)).any(dim=2)


# EncoderPretrainingModule.__init__, beside the binary detector
        if self.objective == "mixed":
            self.detector = nn.Linear(dim, 3)


# EncoderPretrainingModule methods
    def donor_masses(
        self, mzs: torch.Tensor, precursors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pool = mzs[self.donors(precursors)]
        counts = (pool > 0).sum(dim=1).clamp(min=1)
        picks = (torch.rand_like(mzs) * counts[:, None]).long()
        drawn = pool.gather(1, picks)
        usable = (drawn < precursors[:, None]) & (
            (drawn - mzs).abs() > DONOR_TOLERANCE
        )
        return drawn, usable

    def replaced_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        drawn, usable = self.donor_masses(mzs, batch["precursors"])
        replaced = (
            self.sampled(mzs, self.config.encoder_pretraining.replace_fraction) & usable
        )
        loss, accuracy = self.detection(
            batch, torch.where(replaced, drawn, mzs), replaced
        )
        return {"loss": loss, "accuracy": accuracy}

    def mixed_losses(self, batch: dict) -> dict:
        mzs = batch["mzs"]
        intensities = batch["intensities"]
        valid = mzs > 0
        width = mzs.shape[1]
        fraction = self.config.encoder_pretraining.replace_fraction
        draws = torch.rand_like(mzs)
        drawn, usable = self.donor_masses(mzs, batch["precursors"])
        replaced = valid & (draws < fraction) & usable
        open_peaks = valid & ~isotope_partners(mzs).any(dim=2)
        open_peaks[:, 0] = False
        chosen = open_peaks & (draws >= fraction) & (draws < fraction + SWAP_FRACTION)
        order = torch.rand_like(mzs).masked_fill(~chosen, 2.0).argsort(dim=1)
        mate_ranks = order.argsort(dim=1) ^ 1
        paired = chosen & (mate_ranks < chosen.sum(dim=1, keepdim=True))
        mates = order.gather(1, mate_ranks.clamp(max=width - 1))
        roots = (
            intensities / intensities.amax(dim=1, keepdim=True).clamp(min=1e-9)
        ).sqrt()
        swapped = paired & ((roots - roots.gather(1, mates)).abs() > SWAP_TOLERANCE)
        changed = dict(batch)
        changed["mzs"] = torch.where(replaced, drawn, mzs)
        changed["intensities"] = torch.where(
            swapped, intensities.gather(1, mates), intensities
        )
        tokens, _, _, _ = self.backbone.backbone_tokens(changed)
        logits = self.detector(tokens[:, 1:]).float()
        targets = replaced.long() + 2 * swapped.long()
        weights = valid.float()
        losses = F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="none"
        ).view_as(weights)
        hits = (logits.argmax(dim=-1) == targets).float()
        return {
            "loss": masked_mean(losses, weights),
            "accuracy": masked_mean(hits, weights),
            "mass_recall": masked_mean(hits, replaced.float()),
            "swap_recall": masked_mean(hits, swapped.float()),
            "swapped": masked_mean(swapped.float(), weights),
        }
```

`src/enveda_casmi/config.py`: add `"mixed"` to `EncoderPretrainingConfig.objective`.

Why the pairing is correct:
- `order` puts the chosen peaks first in a random order, and `argsort` of that permutation gives each peak its rank.
- The xor pairs rank 2k with 2k + 1, so the pairing is symmetric and each pair swaps both ways.
- With an odd count, the last chosen peak's mate rank equals the count, so the peak stays unswapped.
- The tolerance test is symmetric, so both members of a pair change or neither does.
- Unchosen peaks and padding sort last and are never `paired`.

Apply the edit only after `encoder-screen-pre-heldout` has started, since the queued jobs import `src/` at launch.

### Queue lines

```
pre-mixed||--paths.gems data/prepared/gems-a --encoder-pretraining.objective mixed|scripts.pipeline.pretrain_encoder
encoder-screen-pre-mixed||--trainer.encoder-only --validation.molecules 2048 --paths.encoder-weights outputs/training/pre-mixed/encod### What counts as a win

The bar is vanilla ELECTRA, which beat E everywhere at the final epoch. Read the final epoch, paired by molecule
against `encoder-screen-electra-gemsa`, on the 924 novel molecules.

- **Both benefits (adopt `mixed` in place of `replaced`):** all three of these hold.
  - Novel true mass is above vanilla by at least 2 standard errors (about +.005).
  - Novel formula top-1 is not below vanilla.
  - Novel precision is within 1 standard error of vanilla (≥ −.002).

  That is vanilla's mass plausibility kept, plus intensity information it lacked.
- **Clear win:** novel precision also above vanilla by at least 2 standard errors (about +.004).
- **Supporting signs that the intensity channel contributed:**
  - an epoch-0 formula top-1 at or above E's .859, against vanilla's .833 overall;
  - per-molecule gains that overlap E's more than vanilla's do.
- **Level** (all deltas within 2 standard errors): the intensity fakes add nothing vanilla lacks. Keep `replaced`, and
  close the intensity line unless `swap_recall` shows the fakes were never learnt.
- **Loss:** novel precision below vanilla by more than 2 standard errors, so the intensity fakes dilute the mass
  signal. If `swap_recall` was healthy, close the line. If `swap_recall` tripped an alarm, fix the leak or the
  tolerance first.

## Queued after `mixed` (2026-11-09)

**Clean donor draw, 10:55.** The donor draw of `replaced`, `gauge` and `mixed` is now the clean draw from
[ELECTRA donor selection](../research/encoder/electra-donor-selection.md#6-recommended-experiment-clean): each chosen
peak gets a different donor peak (vanilla drew with replacement, so .22 of fakes were twins), a fake is dropped within
10 mDa of any anchor peak (.13 of vanilla's fakes collided with a real peak), and donors sharing the anchor's
precursor within 10 mDa are skipped. `replace_fraction` is .185 so the realised fake rate stays near vanilla's .142
(CPU check on 512 spectra: .146, no twins, no collisions). `pre-mixed` was launched before the change and uses the
old draw; `samerun` is closed. The vanilla-draw run `electra-gems-a` remains the reference.

| Order | Run | Objective | Change | Watch |
|---|---|---|---|---|
| 1 | pre-clean | `replaced` | vanilla ELECTRA with the clean draw | `replaced` within .13-.15; accuracy .975-.985 expected (vanilla .972), above .99 is a leak, below .95 at 20k is a bug; at least 22 steps/s |
| 2 | pre-graded | `graded` | clean draw, and a chosen peak with a same-nominal-mass candidate among 4 window donors takes it with probability .5, so only the defect is wrong; repeated fake masses dropped | accuracy .95-.97 expected, below .93 at 20k means defects are not read; `exact` near .33 (CPU check .28), below .25 means filters too tight; read against pre-clean |
| 3 | pre-gauge | `gauge` | clean draw plus a precursor-token head predicting the spectrum's fake share, with per-spectrum rates uniform in [0, .37] | `gauge_error` must fall (.46 → .15 in three CPU steps) |
| 4 | pre-sinkhorn | `sinkhorn` | H with Sinkhorn-Knopp equipartition (3 iterations) replacing mean centring, 1,024 prototypes instead of 4,096 (with 4,096 the targets were uniform at batch 512) | H used only about 54 prototypes; targets start near uniform (entropy 6.92 of 6.93) and must sharpen; stop if still near maximum at 10k steps |

Win criteria: `clean` against `encoder-screen-electra-gemsa`, novel true mass at least 2 standard errors higher with
novel precision within 1 standard error (missing-context coding differs, 0 against −1, so a smaller margin is not
attributable); `graded` against `encoder-screen-pre-clean`, novel true mass or formula top-1 up 2 standard errors.

## Stage test: is the encoder-only stage needed? (2026-11-09)

Two full fine-tunes from `decoder-pass-1.pt` with the same 5-epoch recipe as `ft-nopair`, both from the `clean`
pretraining, queued after `encoder-screen-pre-graded`:

| Run | Encoder | Stages |
|---|---|---|
| ft-clean | `outputs/training/pre-clean/encoder.pt` (kNN memory empty at start) | 1 → 3 |
| ft-clean-warm | `encoder-screen-pre-clean` final checkpoint with its kNN memory; decoder keys, including `encoder.predictor.*`, from `decoder-pass-1.pt` (`outputs/experiments/encoder-screen/clean-warm-start.pt`, built like `nopair-warm-start.pt`) | 1 → 2 → 3 |

Decision rule, set before the runs: drop the encoder-only stage if ft-clean is within −1 standard error of
ft-clean-warm on p̂ overall and novel (paired by molecule, final epoch); keep it if ft-clean-warm leads by 2 standard
errors on either. ft-clean against `ft-nopair` is the first p̂ measurement of GeMS-A pretraining. Prior evidence:
`ft-nopair-warm` (stage 2 alone) gained p̂ +.009 ± .004, all from relatives, novel −.005 ± .005, confounded with
10 against 5 encoder epochs.

### Stage test results

ft-clean (1 → 3), final epoch, 503 molecules, paired by molecule:

| Against | p̂ ↑ | p̂ relatives ↑ | p̂ novel ↑ | found novel ↑ | bit precision ↑ | true mass ↑ | false strength ↓ | formula top-1 ↑ |
|---|---|---|---|---|---|---|---|---|
| ft-nopair | +.0053 ± .0035 | +.0089 ± .0052 | +.0005 ± .0044 | −.009 ± .015 | +.017 ± .003 | +.024 ± .004 | −.000 ± .003 | +.028 ± .010 |
| ft-nopair-warm | −.0037 ± .0029 | −.0103 ± .0044 | +.0051 ± .0032 | +.000 ± .019 | +.004 ± .003 | −.006 ± .004 | −.012 ± .004 | +.017 ± .010 |

ft-clean: p̂ .0511, relatives .0715, novel .0242, found .189, formula top-1 .934 (the highest of any fine-tune). GeMS-A
pretraining lifts bits and formula clearly, novel included, but novel p̂ and found did not move (epoch 3 showed novel
found .129; it fell to .120).

ft-clean-warm (1 → 2 → 3), final epoch: p̂ .0559, relatives .0806, novel .0233, found .211 (the highest of any
fine-tune), true mass .513. Paired against ft-clean: p̂ +.0044 ± .0035, novel p̂ −.0008 ± .0035, found +.019 ± .014,
true mass +.024 ± .003, false strength +.007 ± .004, formula top-1 −.007 ± .010. Against ft-nopair-warm: p̂
+.0007 ± .0034, novel p̂ +.0043 ± .0039, true mass +.018 ± .004.

Decision: neither rule fires (ft-clean is 1.3 standard errors below on overall p̂, level on novel), so all three
checkpoints are re-validated at 2,048 molecules and 32 samples (`rv-ft-clean`, `rv-ft-nopair`, `rv-ft-clean-warm`).
The encoder-only stage clearly adds bits (true mass +.024, 7 standard errors) on top of GeMS-A pretraining; whether
that converts to p̂ is what the re-validation resolves.

### Follow-ups from [GeMS pretraining gain](../research/encoder/gems-pretraining-gain.md) (queued 2026-11-09)

- **E1, re-validation (queued after ft-clean-warm):** `rv-ft-clean` and `rv-ft-nopair` run
  `scripts/adhoc/validate_checkpoint.py` on each `last.ckpt` at 2,048 molecules and 32 samples. Read paired p̂ and
  novel p̂ (expected standard error about .002 against .0044 at 503 molecules), and the 16 + 16 split estimated from
  per-molecule truth rates. Adopt stage 1 if novel p̂ is within −1 standard error and overall p̂ is up.
- **E2, decoder-ELECTRA P0 (queued after the re-validations):** `p0-ft-clean` and `p0-ft-nopair` run
  `scripts/adhoc/probe_pool_recalibration.py`: conditions `pred`, `pool-recal` (strengths from a logistic of token
  logit, formula-only MLP logit and same-formula pool posterior, cross-fit in 2 structure folds on the 503 molecules
  with the probed checkpoint's own logits) and `strength-oracle`, sampling from the true formula; pass if `pool-recal`
  covers a fifth of the way from `pred` to `strength-oracle` on p̂ and novel p̂. About 15 min each.

### Re-validation at 2,008 molecules and 32 samples (`scripts/adhoc/validate_checkpoint.py`, final checkpoints)

> **Invalid as reported (found 2026-11-09 by [the code review](../research/review/2026-11-09-code-and-direction.md)).**
> A fine-tune holds out only its `validation.molecules` (512); re-validating with 2,048 draws molecules the fine-tune
> trained on (`fold_rows` in `training/lightning.py`): 1,436 of 2,008 rows were seen. On the 572 unseen rows: stage 1
> p̂ +.0091 ± .0026 (novel +.0069 ± .0033), stage 2 p̂ +.0094 ± .0030 (novel +.0026 ± .0025, not established).
> Clean levels .0389 / .0480 / .0574. Both stages stay adopted on overall p̂; the tables below are inflated.

**Review fixes landed (2026-11-09, before the overnight fine-tunes):** findings 1, 3, 4 and 5. Fine-tunes now hold
out `validation.held_out` 2,048 molecules and validate the nested first 512 (same 503 rows as before), so
re-validations at 2,048 are clean; `validate_checkpoint.py` refuses checkpoints that held out fewer. `generate` reads
sampled graphs in a spawn pool of min(16, CPUs) workers with a per-call SMILES cache (identical results; 480 graphs
of 45+ atoms: 8.3 s serial against 1.2 s pooled). `--resume` no longer reloads `encoder_weights`. Validation rows
and logs gain `gate_auc`, `strength_auc`, `true_closed` and `false_closed`. Checkpoints trained before the change
are still contaminated at 2,048.

| `ft-clean` − `ft-nopair` (paired) | p̂ ↑ | found ↑ | bit precision ↑ | true mass ↑ | false strength ↓ | formula top-1 ↑ |
|---|---|---|---|---|---|---|
| all (2,008) | +.0072 ± .0013 | +.022 ± .007 | +.015 ± .001 | +.024 ± .001 | −.001 ± .002 | +.025 ± .005 |
| relatives (1,084) | +.0101 ± .0021 | +.021 ± .009 | +.016 ± .002 | +.027 ± .002 | −.006 ± .003 | +.021 ± .006 |
| novel (924) | +.0039 ± .0015 | +.023 ± .009 | +.014 ± .002 | +.021 ± .002 | +.005 ± .002 | +.030 ± .009 |

Levels: `ft-clean` p̂ .0521 (novel .0225), `ft-nopair` .0449 (novel .0186). **Stage 1 (GeMS-A ELECTRA pretraining)
is adopted**: p̂ +.0072 (5.5 standard errors) and novel p̂ +.0039 (2.6 standard errors), the size the
[gain analysis](../research/encoder/gems-pretraining-gain.md) predicted (+.003); at 503 molecules it was hidden by
noise. Validation took about 38 min per checkpoint, most of it single-threaded RDKit parsing of large molecules.

| `ft-clean-warm` − (paired, 2,008 × 32) | p̂ ↑ | p̂ novel ↑ | found ↑ | found novel ↑ | true mass ↑ | false strength ↓ | formula top-1 ↑ |
|---|---|---|---|---|---|---|---|
| `ft-clean` (adds stage 2) | +.0109 ± .0015 | +.0067 ± .0017 | +.023 ± .007 | +.028 ± .009 | +.030 ± .001 | +.008 ± .002 | +.012 ± .005 |
| `ft-nopair` (adds stages 1 and 2) | +.0182 ± .0018 | +.0106 ± .0023 | +.045 ± .007 | +.051 ± .010 | +.054 ± .002 | +.007 ± .002 | +.037 ± .006 |

`ft-clean-warm`: p̂ .0630 (relatives .0918, novel .0292), found .269 (novel .191), formula top-1 .939. **Stage 2 is
kept** (p̂ +7 standard errors, novel +3.9): the full pipeline, GeMS-A ELECTRA pass → 5-epoch encoder-only stage
with its kNN memory → full fine-tune, lifts p̂ from .0449 to .0630 and novel p̂ from .0186 to .0292 against the
random-init fine-tune. At 503 molecules both stage gains looked like noise; decisions near 1-2 standard errors there
need this re-validation.

### P0 on `ft-clean` (503 molecules, true formula, 16 samples)

| Condition | found ↑ | p̂ ↑ | novel p̂ ↑ | token AUC ↑ | true strength ↑ | false strength ↓ |
|---|---|---|---|---|---|---|
| pred | .179 | .0498 | .0170 | .852 | .648 | .266 |
| pool-recal | .179 | .0506 | .0184 | .866 | .696 | .290 |
| strength-oracle | .374 | .1597 | .1195 | 1.000 | 1.000 | .000 |

Level: `pool-recal` − `pred` p̂ +.0007 ± .0021 and novel +.0014 ± .0019, a share of .01 of the way to the oracle
(bar .2). The logistic raised token AUC by .014 but, being calibrated, lifted both strengths (false +.024), so
separation gained nothing net. The oracle ceiling is large: p̂ ×3.2 and novel p̂ ×7 with perfect strengths, so the
strengths matter; this recalibration is too weak to move them.

`p0-ft-nopair`: `pred` p̂ .0475 (novel .0213), `pool-recal` .0463 (.0213), oracle .1428 (.1034); share −.01 and .00,
level. By the pre-set rule P1 (the decoder ELECTRA detector) is not built: pool-posterior separation of this size
(+.014-.020 token AUC) does not convert. Lowering false strength is handed to
[False strength](../research/encoder/false-strength.md) (in progress).

**Queued next after `pre-gauge` (about 19:06-20:06):** `sd-ft-clean-warm`, the strength dose-response probe from
[False strength](../research/encoder/false-strength.md) (`scripts/adhoc/probe_strength_dose.py`): false tokens
silenced in full, half and a fifth with true tokens fixed, plus matched `false-shift` and `temperature`, on the 1,348
molecules under 30 heavy atoms at 32 samples. Close the false-strength line if the fifth recovers under .1 of the
full gain; build the fine-tuning detection gate if it recovers .2 or more.

### Strength dose-response result (`sd-ft-clean-warm`, 1,348 molecules under 30 heavy atoms, 32 samples)

| Condition | p̂ ↑ | novel p̂ ↑ | false strength ↓ | Δp̂ − pred (share of `false-zero-all`) | novel Δp̂ |
|---|---|---|---|---|---|
| pred | .0855 | .0347 | .225 | | |
| false-zero-all | .1504 | .0861 | .000 | +.0648 ± .0033 (1.00) | +.0515 ± .0040 |
| false-zero-half | .1154 | .0557 | .112 | +.0299 ± .0020 (.46) | +.0211 ± .0022 |
| false-zero-fifth | .0962 | .0425 | .180 | +.0106 ± .0012 (.16) | +.0079 ± .0013 |
| false-shift (AUC matched to the fifth) | .0913 | .0377 | .196 | +.0057 ± .0008 (.09) | +.0031 ± .0007 |
| temperature .807 | .0886 | .0354 | .196 | +.0031 ± .0010 (.05) | +.0008 ± .0009 |

Verdicts by the pre-set rules: the share .16 lies between .1 and .2 with Δp̂(fifth) at 9 standard errors, so
**experiment 2 (a learned detection gate in fine-tuning) is justified**; `false-zero-fifth` − `false-shift`
+.0049 ± .0012 means the value is in confident silencing, not mean AUC, so a detector is judged by the share of false
tokens it puts near 0 at a true-token loss ≤ .03; post-hoc temperature helps relatives (+.0059 ± .0019) but not novel
(+.0008 ± .0009). Silencing every false token recovers .0648 of p̂, about .6 of P0's strength-oracle gain.

**`gauge` stopped at screen epoch 1 (20:04):** novel precision .338 and true mass .316 against random init's .335 and
.317 and `clean`'s .357 and .354; epoch 0 was the same (.302 against .298). The encoder weights were loaded and
trained, so the precursor-token share head seems to cost the transfer; line closed.

### Detection gate in fine-tuning (experiment 2 of [False strength](../research/encoder/false-strength.md), running 20:04)

`BitPredictor` (`src/enveda_casmi/modeling/bits.py`) now gates each of the 64 bit tokens with a detection logit:
a 2-layer `TransformerDecoder` over the 64 token values (embedding + strength) cross-attending to the spectrum
tokens, a zero-initialised linear head, plus the old `gate_slope · (p − gate_centre)`, so step 0 equals the previous
gate exactly (checked on CPU). It replaces the fixed gate. Loss: `trainer.detection_weight` .1 × BCE of the logit
against the token's truth, in fine-tuning only (not in encoder-only screens, where the bit tokens are unused).
Validation rows gain `gate_true` and `gate_false`. About 2.1M parameters. Deviation from the doc: no formula token,
since the formula's weight was about 0 in every fit, so the gate runs once per molecule in the encoder rather than
per (molecule, formula) in the samplers. During the 2-epoch teacher fade the strengths carry the label, so the
detector learns mostly in epochs 2-4.

Run: `ft-clean-gate` from `clean-warm-start.pt` (same start as `ft-clean-warm`), judged against `ft-clean-warm` on
the 503-molecule validation; a 2,008 × 32 re-validation only if the decision is ambiguous there. Read: `gate_false` against `gate_true` (the share of false tokens with gate < .2 at a
true-token loss ≤ .03), p̂ and novel p̂ paired; bit metrics should be unchanged.

**`ft-clean-gate` final epoch (503 molecules) against `ft-clean-warm`, paired:** p̂ .0667 against .0559
(+.0108 ± .0045), novel p̂ .0271 against .0233 (+.0037 ± .0059), found .191 against .211 (−.020 ± .014), novel found
.106 against .143 (−.037 ± .021); bits level (precision .503, true mass .515), formula top-1 .948 against .930.
Gates settled at true .71 / false .30 (novel .63 / .28). The gate concentrates samples on molecules already within
reach (more truth per hit, fewer molecules hit): it cuts novel true tokens by over a third. Overall p̂ is +2.4 standard
errors, under the accept-at-503 bar of 3 in [Metric transfer](../research/evaluation/metric-transfer.md), and the
change acts on what the decoder reads, so it is a re-validation candidate.

**`sinkhorn` screen (final epoch, novel, paired):** against random init precision +.008 ± .002, true mass
+.009 ± .002, formula +.021 ± .009; against `clean` true mass −.015 ± .002, precision −.010 ± .002. Equipartition
worked (about 930 of 1,024 prototypes used, entropy 1.5) but transfer stayed at the original DINO run's level; the
DINO line is closed.

## Overnight 2026-11-09/10 summary (for the morning)

**Incumbent stays `ft-fixed-h`** (GeMS-A clean pretraining → encoder-only stage → full fine-tune, old fixed gate,
clean held-out split): p̂ .0580, novel .0254, found .253 on 2,008 unseen molecules × 32 samples; .0634 / .0295 /
.211 at 503. No variant beat it. Details per run in the sections below.

| Run | Change | Δp̂ ↑ (503, paired) | Δ novel p̂ ↑ | Δ novel true mass ↑ | Verdict |
|---|---|---|---|---|---|
| ft-gate-h | learned detection gate | +.0034 ± .0036 (2,008: +.0004 ± .0013) | +.0037 ± .0034 (2,008: +.0005 ± .0014) | −.000 | level, not adopted |
| ft-free-h | gate network, no supervision | +.0024 ± .0027 | +.0029 ± .0035 | .000 | level; the decoder opens every gate |
| ft-frozen-h | encoder backbone and bit head frozen | −.0061 ± .0032 | .0000 ± .0031 | −.015 | rejected: bits fall |
| ft-veto-h | per-layer decoder token veto | −.0014 ± .0031 | +.0011 ± .0040 | +.002 | level |
| ft-prov-h | neighbour provenance codes on tokens | −.0012 ± .0032 | −.0034 ± .0034 | .000 | level |
| ft-live-h | BCE trains retrieval through the prior | −.0011 ± .0029 | −.0014 ± .0037 | +.001 | level |
| encoder-screen-msa | MSA-style neighbour editor (screen) | | | +.016 (sharpening; precision −1.5 SE) | fails screen rule |
| ft-xscore-h | learned cross-modal neighbour score | −.0060 ± .0033 | −.0040 ± .0037 | +.002 | level to worse |
| ft-nopeak-h | decoder reads bit tokens only | −.0020 ± .0032 | .0000 ± .0034 | −.008 | rejected: bits fall |
| ft-rescore-h | learned neighbour features in the prior | −.0015 ± .0029 (2,008: −.0014 ± .0013) | +.0003 ± .0034 (2,008: −.0017 ± .0014) | +.006 (2,008: +.008, sharpening) | not adopted |
| ft-replay-h | decoder-pretraining replay batches | stopped at epoch 3 (−.002 at epoch 2) | | | stopped |
| ft-declr-h | decoder at .25× learning rate | −.0116 ± .0031 | −.0066 ± .0039 | .000 | rejected: decoder under-trained |
| ft-decup-h | decoder at 2× learning rate | +.0024 ± .0030 | +.0069 ± .0040 | +.001 | not pursued: a learning-rate change that stands in for longer training |
| ft-nosum-h | removal of the mean-token summary | −.0020 ± .0032 | −.0032 ± .0049 | +.001 | level; adoption as a removal needs a 2,008 re-validation (not run) |

**What the night established**
- Decoder-side and gating changes do not move p̂: the decoder wants every token at full strength.
- p̂ follows the encoder's bits (Δp̂ ≈ .3 × Δ true mass): freezing the encoder or cutting the decoder's
  spectrum-token path both cost bits and p̂ exactly as predicted.
- From the shared warm start every variant converges to the same bits and p̂ by epoch 4; early leads fade.
- **The strongest lead for novel molecules is external neighbours:** 84% of novel validation molecules have a
  ≥ .7 Tanimoto structure in the 85.8M decoder-pretraining pool, against 0% in training (ceiling, true-fingerprint
  query). Building that neighbour memory is the morning's decision.

## Overnight 2026-11-09/10: bit-token gate on the clean split (fine-tuning front)

All fine-tunes from `outputs/experiments/encoder-screen/clean-warm-start.pt`, with `validation.held_out` 2048 (review
fix 1), so re-validations at 2,008 × 32 score unseen molecules only. Code copies under
`outputs/experiments/encoder-screen/<variant>/`, CPU-checked: `fixed` (the gate is `slope · (p − centre)` only, the
detector unused; equals the old fixed gate), `frozen` (peak encoder, context, adduct and the bit head's norm and
head frozen in `configure_optimizers`), `bias` (the gate becomes a float key-padding mask `logsigmoid(detection)` on
unscaled token values; `summary` weights by its exp).

| Order | Job | Code | Read |
|---|---|---|---|
| 1 | ft-gate-h | src | learned gate with detection BCE |
| 2 | ft-fixed-h | fixed, `detection_weight` 0 | the night's reference |
| 3, 4 | rv-ft-fixed-h, rv-ft-gate-h | fixed, src | gate decision |
| 5 | ft-free-h | src, `detection_weight` 0 | against ft-gate-h at 503: does the BCE matter? |
| 6 | ft-frozen-h | frozen | against ft-fixed-h: reject at ≤ −2 SE, accept within −1 SE, else re-validate |
| 7 | ft-bias-h | bias | against ft-gate-h: accept at ≥ 3 SE, reject at ≤ −2 SE |

Gate decision (set before the runs; MRR@25 guard removed 2026-11-09 23:15, since MRR was dropped with the ranker
to focus on de novo generation): adopt if, on the clean re-validation paired by molecule, p̂ is up ≥ 2 standard
errors and novel p̂ ≥ −1; found is reported but does not decide. `ft-teach-h` (teacher fade on the gate) waits for the gate's direction. Iteration continues on this
line after the queue until the user stops it.


### Neighbour editor (`msa`, MSA-style edit of the kNN prior; built and CPU-checked, not queued)

Motivation: 62% of false-token mass comes from bits neighbours have and the target lacks
([False strength](../research/encoder/false-strength.md), [review direction 2](../research/review/2026-11-09-code-and-direction.md)).
Code copy `outputs/experiments/encoder-screen/msa/` (src of 2026-11-09 22:15 plus the editor). `EmbeddingMemory.neighbours`
aggregates each molecule's retrieved structures over its spectra by retrieval weight and keeps the top 8 as rows;
the columns are the 256 bits with the most weighted neighbour support. Cells = bit embedding + has-bit + rank +
neighbour weight + prior logit; 2 axial blocks (width 64, 4 heads, activation-checkpointed), mean over rows,
cross-attention to the spectrum tokens, and a zero-initialised delta added to those bits' logits after
`BitPredictor.logits`, so step 0 equals the current model. Edit loss (`trainer.edit_weight` .1, screens and
fine-tunes): per-cell BCE against the target's bit, read from cells plus the spectrum-conditioned column state.

Review fixes before queueing: the cell head read the cells before the spectrum cross-attention, so the edit loss
could not use or train the spectrum (now cells + cross-attended column); a molecule with no supported bit got a
delta on an arbitrary forced-unmasked column (now masked); width 128 without checkpointing needed about 3.3 GiB of
activations and 0.84 TFLOP per step at 128 molecules, now about 1 GiB peak and 0.26 TFLOP (CPU estimate
20-30 ms/step on the 3090). CPU checks passed: `neighbours` equals a brute-force reference (several spectra,
missing neighbours, duplicates); delta exactly 0 at init on the editor and on the full encoder with the real
`clean-warm-start.pt` memory; edit loss finite with gradients reaching the editor, the spectrum tokens and the peak
encoder; no NaN for molecules without neighbours or candidate bits; eval without fingerprints (predict path) works;
`torch.compile(dynamic=True)` matches eager over two batch sizes; `clean-warm-start.pt` loads with only editor and
detector keys missing, `pre-clean/encoder.pt` with the same groups as for src plus the editor.

Plan: (a) `encoder-screen-msa` from `pre-clean/encoder.pt`, paired with `encoder-screen-pre-clean` on the same
2,008 molecules. Pass if novel true mass is up ≥ 2 standard errors with novel precision ≥ −1, or novel false
strength is down ≥ 2 standard errors with novel true mass ≥ −1. (b) Only on a pass, `ft-msa-h` from
`msa-warm-start.pt` (screen state with `decoder-pass-1.pt` keys overriding), against `ft-gate-h` at 503: accept at
p̂ ≥ 3 standard errors, reject at ≤ −2, else re-validate both at 2,008 × 32 and apply the gate decision rule above.

**`ft-gate-h` final epoch (503 molecules):** p̂ .0667, novel p̂ .0333, found .199 (novel .138), MRR@25 .137, bit
precision .502, true mass .513; gate true .712 / false .297, gate AUC .859 against strength AUC .856, false tokens
closed .431, true closed .082. Same p̂ as `ft-clean-gate` with novel p̂ and MRR higher and found less reduced; 40 min
with the RDKit pool (validation 1:50 against 5:18).

**`ft-fixed-h` final epoch and the 503-molecule pairing with `ft-gate-h`:** `ft-fixed-h` p̂ .0634 (novel .0295), found
.211 (novel .138), gates true .98 / false .90 (the trainable slope and centre open the old gate, as in every earlier
fine-tune). `ft-gate-h` − `ft-fixed-h`, paired: p̂ +.0034 ± .0036, novel p̂ +.0037 ± .0034, found −.012 ± .011, novel
found .000 ± .015, bits level. The earlier `ft-clean-gate` − `ft-clean-warm` gap (+.0108) was mostly the reference:
the same fixed-gate recipe gives .0634 here against `ft-clean-warm`'s .0559. The clean re-validation decides.

### Next variants (queued 00:10, from [overnight candidates](../research/review/2026-11-10-overnight-candidates.md))

Built on the `fixed` base with `--trainer.detection-weight 0`, CPU-checked (equal to the base at init where they add
parameters; loads, gradients and compile checked); patch scripts in the session scratchpad also apply to `src` in case
the gate wins. Each against `ft-fixed-h` at 503, paired: additions accepted at z ≥ 3 on p̂ with bits not worse,
rejected at z ≤ −2, otherwise re-validated (adopt at p̂ ≥ +2 SE and novel ≥ −1 SE); removals rejected at z ≤ −2,
otherwise re-validated and adopted if p̂ and novel p̂ are within −1 SE.

| Run | Change |
|---|---|
| ft-veto-h | each denoiser layer: the 64 bit tokens query the graph's nodes; a zero-initialised log-sigmoid bias per token down-weights it in that layer's cross-attention (a new information source: whether the noisy graph contains the bit's environment) |
| ft-prov-h | each bit token gets a zero-initialised provenance code: which of the top 8 training neighbours have the bit |
| ft-nopeak-h | the decoder cross-attends to the bit tokens only (removal) |
| ft-nosum-h | the mean-token summary removed from the denoiser's globals (removal; warm start without `denoiser.condition.*`) |

### Gate decision (clean re-validation, 2,008 unseen molecules × 32 samples, paired)

| `rv-ft-gate-h` − `rv-ft-fixed-h` | p̂ ↑ | found ↑ | bit precision ↑ | true mass ↑ | formula top-1 ↑ |
|---|---|---|---|---|---|
| all (2,008) | +.0004 ± .0013 | −.013 ± .006 | .000 ± .001 | −.001 ± .001 | −.005 ± .004 |
| relatives (1,084) | +.0002 ± .0021 | −.025 ± .009 | −.002 ± .001 | −.002 ± .001 | −.005 ± .004 |
| novel (924) | +.0005 ± .0014 | .000 ± .009 | +.002 ± .001 | +.001 ± .001 | −.005 ± .006 |

Levels: `ft-fixed-h` p̂ .0580 (relatives .0859, novel .0254), found .253; `ft-gate-h` .0584 / .0861 / .0259, found
.240. **The learned detection gate is not adopted:** p̂ is level and found falls on relatives. The +.011 at 503
molecules came from a low reference. The fixed (old) gate stays as the incumbent, `ft-fixed-h` the reference for
the night; follow-up variants run on the `fixed` code with `detection_weight` 0. `ft-teach-h` is dropped (it needed a
winning gate); `ft-nogate-h` (gate removed entirely) is added, since the fixed gate opens to about .9 anyway.

**Queue after the gate decision (00:55):** `ft-bias-h` dropped (the same detector signal as an additive bias; the
detector's AUC barely beats the strength, so a level result is expected). `ft-frozen-h` rebuilt on the `fixed` base
(`frozenf`, same freezing) for a clean pairing with `ft-fixed-h`. `ft-nogate-h` added (code `nogate`: no gate,
slope, centre or detector; token values unscaled; warm start `nogate-warm-start.pt` without the gate keys; CPU check:
no missing or unexpected keys, values equal the unscaled base). Order: ft-free-h (running), ft-frozen-h, ft-veto-h,
ft-prov-h, encoder-screen-msa, pool-coverage, ft-nopeak-h, ft-nosum-h, ft-nogate-h. If the MSA screen passes, its
fine-tune is rebuilt on the `fixed` base before queuing.

**`ft-free-h` (gate network, no detection loss) − `ft-fixed-h`, 503 paired:** p̂ +.0024 ± .0027, novel +.0029 ±
.0035, found −.004 ± .012, bits level. Without supervision the decoder loss opens the gate (true .98, false .89), as
it opens the fixed gate's slope and centre: the decoder prefers every token at full strength. Level; not adopted
(it adds 2.1M parameters for nothing). Read with the gate decision: a gate is not where the gain is.

**`ft-frozen-h` (peak encoder, context, adduct and bit head frozen) − `ft-fixed-h`, 503 paired:** p̂ −.0061 ±
.0032 (z −1.9), relatives −.0107 ± .0051, novel .0000 ± .0031, found −.016 ± .012; true mass −.019 ± .002 and
precision −.005 ± .002; about 10% faster per epoch. Rejected without re-validation: the pre-set rule asked for one
at z −1.9, but the bits fall by 7 standard errors and the metric-transfer slope (Δp̂ ≈ .3 × Δ true mass ≈ −.006)
predicts exactly the observed loss, so a re-validation would only confirm it. Fine-tuning the encoder matters.

**`ft-veto-h` (decoder-side per-layer token veto) − `ft-fixed-h`, 503 paired:** p̂ −.0014 ± .0031, novel +.0011 ±
.0040, found +.006 ± .012, bits level. Led at epochs 0 and 3, level at the end. Not adopted; no re-validation (the
point estimate is about 0, so +2 standard errors at 2,008 is out of reach). Pattern so far tonight: every
decoder-side or gate change ends level (gate, free gate, veto), while the one change that moved the bits (freezing,
−.019 true mass) moved p̂ as the metric-transfer slope predicts. The lever is the encoder's bits.

### Round 2: encoder bit quality (queued 03:05, from [overnight candidates](../research/review/2026-11-10-overnight-candidates.md#round-2-encoder-bit-quality))

All on the `fixed` base, equal to it at init, CPU-checked; against `ft-fixed-h` at 503 paired, with novel true mass
as the leading indicator (≥ +.006). Order after `ft-prov-h`: ft-live-h, encoder-screen-msa, pool-coverage,
ft-xscore-h, ft-nopeak-h, ft-rescore-h, ft-nosum-h, ft-nogate-h, ft-mixread-h (queue ends about 08:30).

| Run | Change |
|---|---|
| ft-live-h | the kNN prior's weights take their gradient from the live query, so the fingerprint BCE trains the retrieval space through the prior alongside the Tanimoto distillation (no new parameters). Stop if `train/fingerprint` stays above .025 for 500 steps or epoch-1 `val/retrieval` exceeds .1013 while bits fall |
| ft-xscore-h | learned cross-modal neighbour score exp(40·cos + ⟨A·q, e_j⟩), A zero-initialised |
| ft-rescore-h | neighbour score 40·cos + θ · z-scored neighbour features (centrality, recurrence, formula likelihood, heteroatom and heavy-atom differences), θ zero-initialised |
| ft-mixread-h | a second zero-initialised readout over the mixed spectrum tokens added to the bit logits |

**`ft-prov-h` (neighbour provenance codes on the bit tokens) − `ft-fixed-h`, 503 paired:** p̂ −.0012 ± .0032, novel
−.0034 ± .0034, found .000 ± .012, bits level; led on novel found at epoch 2, gone by the end. Not adopted; no
re-validation (point estimate below 0). Another decoder-side change that ends level.

**`ft-live-h` (BCE trains retrieval through the prior) − `ft-fixed-h`, 503 paired:** p̂ −.0011 ± .0029, novel
−.0014 ± .0037, novel true mass +.0010 ± .0019 (bar +.006), precision −.0025 ± .0013. Stable (no loss spike, val
retrieval .0964-.0970). Bits led through epoch 2 and converged by the end. Not adopted.

**`encoder-screen-msa` (neighbour editor) − `encoder-screen-pre-clean`, final epoch, 2,008 paired:** novel true mass
+.0157 ± .0020, but novel precision −.0023 ± .0015 and recall −.0025 ± .0023, with novel true strength +.026 and
false strength +.017 (all molecules: true mass +.033, recall +.004, precision +.0035, false strength +.023). Fails
the pre-set pass rule (novel precision must not fall more than 1 standard error; it fell 1.5). The editor sharpens
confidence on true and false bits alike rather than ranking better on novel molecules; its true-mass lead swung
between epochs (+.018, +.010, +.001, +.016, +.016). The screen ran about twice as slow as `clean`'s. Not
fine-tuned; the MSA line is parked.

### Pool coverage probe (`pool-coverage`, 04:28; `outputs/training/pool-coverage/summary.md`)

Exact Tanimoto of the 2,008 held-out rows against the 85,762,833-structure decoder-pretraining pool (PubChem plus
416,338 COCONUT structures), searched with the true fingerprints, so this is the ceiling a structure-keyed memory
could reach, not what a query from predicted bits would retrieve. The GPU search took 0.7 min.

| Nearest neighbour reach | training, novel | pool, novel | COCONUT, novel | training, all | pool, all |
|---|---|---|---|---|---|
| ≥ .7 ↑ | .000 | .840 (776 of 924) | .235 | .540 | .886 |
| ≥ .85 ↑ | .000 | .350 | .062 | .230 | .476 |
| ≥ .95 ↑ | .000 | .071 | .015 | .127 | .175 |
| median ↑ | .573 | .812 | .524 | .722 | .844 |

**Go** by the pre-set gate (≥ .40 of novel molecules reach ≥ .7). 96.4% of novel rows have a closer pool neighbour
than their nearest training molecule. No leak: of 234 rows with an identical pool fingerprint, 0 share the metric
key; 18 are isomers or tautomers, 200 different formulas (radius-2 Morgan cannot separate chain lengths). Decision on
building the structure-keyed neighbour memory is the user's, this morning.

**`ft-xscore-h` (learned cross-modal neighbour score) − `ft-fixed-h`, 503 paired:** p̂ −.0060 ± .0033 (z −1.8),
novel −.0040 ± .0037, found −.010 ± .011; novel true mass +.0017 ± .0020 (bar +.006), false strength +.004. Bits led
at epochs 1-2 (true mass +.008) and converged. Not adopted; the point estimate is negative, so no re-validation.

### Round 3: plateau (queued 05:25, from [overnight candidates](../research/review/2026-11-10-overnight-candidates.md#round-3-plateau))

Diagnosis: the warm start fixes the bits (every unfrozen run ends at true mass .512-.514), the decoder's added paths
barely move, and the shared schedule re-heats the decoder to 4e-4 in epoch 0 (pretraining ended at 2e-4): p̂ dips from
epoch 0 to 1 in all 8 runs, and the validation graph loss climbs .116 → .131 while the training loss stays flat.
Two variants on `fixed`, equal to it at init, CPU-checked:

| Run | Change |
|---|---|
| ft-replay-h | each step also trains the decoder on a quarter-size batch from its 85.8M pretraining cache (true top-64 bits, strength 1), loss weight ¼; about +13% time. Stop if `train/graph` sits more than .005 above `ft-fixed-h` for 500 steps after epoch 1 |
| ft-declr-h | decoder parameters at .25× the learning rate (peak 1e-4); justified by the epoch-1 dip and the growing validation graph-loss gap |

Read: against `ft-fixed-h` at 503 paired, bits within ±.003 true mass; accept at z ≥ 3, reject at z ≤ −2, otherwise
re-validate when p̂ or novel p̂ ≥ 0. `ft-mixread-h` dropped (its proposer expected level). Order after `ft-nopeak-h`:
ft-rescore-h, ft-replay-h, ft-declr-h, ft-nosum-h, ft-nogate-h (ends about 09:10).

**`ft-nopeak-h` (decoder cross-attends to the bit tokens only) − `ft-fixed-h`, 503 paired:** p̂ −.0020 ± .0032,
novel .0000 ± .0034, found −.016 ± .011; true mass −.010 ± .002 (novel −.008 ± .003). Rejected without
re-validation: the bits fall by 5 standard errors, so the decoder's attention to the spectrum tokens trains the shared
encoder usefully (the graph loss reaches the bits through those tokens), and the transfer slope predicts about −.003
p̂. Keep the spectrum tokens in the decoder.

**`ft-rescore-h` (learned neighbour features in the prior's score) − `ft-fixed-h`, 503 paired:** p̂ −.0015 ± .0029,
novel +.0003 ± .0034, found −.018 ± .010 (novel −.023 ± .014); true mass +.0106 ± .0016 (novel +.0064 ± .0019, over
the +.006 bar), precision level, false strength +.005 (novel +.008 ± .002). The only variant tonight whose bit lead
held to the end, though partly as sharpening. The transfer slope predicts about +.003 p̂, 1.5 standard errors above
what 503 molecules show, so by the pre-set rule (bits clearly up) it is re-validated: `rv-ft-rescore-h` (2,008 × 32,
paired with `rv-ft-fixed-h`), queued after `ft-replay-h`. Adopt at p̂ ≥ +2 SE with novel ≥ −1 SE.

**`ft-replay-h` stop signal (06:42):** the fine-tune `train/graph` (replay is logged separately) ran .0066 above
`ft-fixed-h` over steps 4,700-5,200 (.121 against .112), which the pre-set rule counts as a stop. Not stopped yet:
the rule targets a failing run, and validation says otherwise (epoch 1 p̂ .0521 against .0436, found .181 against
.159). The higher training graph loss fits replay acting as a regulariser on the labelled fit. Decision deferred to
the epoch-2 validation: stop if its p̂ falls below `ft-fixed-h`'s (.0543).

**`ft-replay-h` stopped at 06:47 (start of epoch 3):** epoch 2 p̂ .0526 against `ft-fixed-h`'s .0543, novel .0175
against .0201 (found .189 against .177), with the training graph loss still rising above the reference. By the rule
set at the stop signal the run stops; its epoch 0-2 lead (+.012, +.009, then −.002) followed the night's pattern
of fading. Replay at ¼ weight does not lift p̂; the labelled-fit penalty it causes is visible in training.

**`rv-ft-rescore-h` crashed at 06:58** (batch 11 of 16, the large-molecule part) with `CUDA driver error: unknown
error` and then hung, GPU memory at 24.1 of 24.6 GB. Stopped by hand at 07:10 (exit 134); the GPU recovered and
`ft-declr-h` started normally. Requeued as `rv-ft-rescore-h2` after `ft-declr-h` with `--generation.sample-batch 256`
(512 before) to lower the sampling peak; the setting only changes how samples are batched, not their number.

**`ft-declr-h` (decoder at .25× learning rate) − `ft-fixed-h`, 503 paired:** p̂ −.0116 ± .0031 (z −3.7), novel −.0066 ±
.0039, found −.030 ± .011; bits level. Rejected. It started far behind (epoch 0 p̂ .0103 against .0467) and held a
−.009 gap from epoch 1 on: the decoder is under-trained in the fine-tune, not over-fitted, so the epoch-1 dip is
adaptation, not damage. By the pre-set read rule the direction reverses: **`ft-decup-h`** (code `decup`, the same
two-group optimizer with the decoder at 2× the rate, peak 8e-4; gradient clipping unchanged) queued after
`rv-ft-rescore-h2`, in place of `ft-nogate-h` (a removal of a gate that already opens to about .9; low information).

**`rv-ft-rescore-h2` − `rv-ft-fixed-h` (2,008 unseen × 32, paired; sample batch 256 against 512, which only changes
sampling batches):** p̂ −.0014 ± .0013, novel −.0017 ± .0014, found −.012 ± .007; true mass +.0098 ± .0008 (novel
+.0076 ± .0010), precision +.0012 ± .0008, novel false strength +.0058 ± .0011, formula top-1 +.006 ± .003. **Not
adopted.** A 12-standard-error rise in true mass bought no p̂: it came with higher false strength and flat precision,
i.e. sharpening. Refines the metric-transfer rule: Δp̂ ≈ .3 × Δ true mass holds when true mass moves with recall or
precision (freezing, nopeak), not when it moves by sharpening; read true mass beside false strength and precision.

**`ft-decup-h` (decoder at 2× learning rate, peak 8e-4) − `ft-fixed-h`, 503 paired:** p̂ +.0024 ± .0030, novel p̂
+.0069 ± .0040 (z 1.7), novel found +.023 ± .018, relatives −.0011 ± .0042; bits level (precision −.0025 ± .0013).
Stable throughout (no loss spike). Neither accepted nor rejected at 503, and p̂ and novel p̂ are ≥ 0, so by the rule it
is re-validated: `rv-ft-decup-h` (2,008 × 32, sample batch 256, paired with `rv-ft-fixed-h`) queued after
`ft-nosum-h`, done about 09:55. Adopt at p̂ ≥ +2 SE with novel ≥ −1 SE. With `ft-declr-h` (−.0116) this brackets the
decoder rate: lower clearly hurts, higher is level to slightly better.

**Decoder learning rate, closed (user, 2026-11-10 09:15):** `rv-ft-decup-h` was dropped before it ran. Raising the
decoder rate to make up for the 5-epoch budget is a hack: 5 epochs is chosen for iteration speed, not as the optimum,
and the encoder would also benefit from longer training. Recorded as an observation only: under the fixed 5-epoch
budget the decoder is under-trained (.25× rate −.0116 ± .0031; 2× rate +.0024 ± .0030, novel +.0069 ± .0040).

**Encoder pretraining schedule changed (2026-11-10 09:20):** GeMS-A encoder pretraining now uses the decoder
pretraining's schedule (`warmed_pass_decay`): linear warmup over `encoder_pretraining.warmup_steps` 4,096 steps (the old
5% of one pass) to 4e-4, then a smooth exponential decay by `encoder_pretraining.pass_decay` .5 per pass, so one pass
ends at 2e-4 instead of 0 (cosine before) and further passes continue the same curve. `warmup_fraction` is removed from
`encoder_pretraining`. Checked: 4e-6 at step 0, 3.9e-4 at 4,096, 2.8e-4 at half a pass, 2.0e-4 at the end of the pass.
Earlier encoder pretrainings (`pre-*`, `electra-gems-a`) used the cosine schedule. The code copies under
`outputs/experiments/encoder-screen/` still expect `warmup_fraction` and no longer validate against
`configs/baseline.yaml`; they are finished experiments.

## Pass count and annealing (2026-11-10)

`pre-clean-2p`: two GeMS-A passes of `replaced` (clean draw) with the smooth per-pass decay (4e-4 after 4,096 warmup
steps, ×.5 per pass: 2e-4 at the end of pass 1, 1e-4 at the end of pass 2), about 43 min a pass on the faster code.
Training detection accuracy at the end of a pass: `pre-clean` (one pass, cosine to 0) .9705, pass 1 .9695, pass 2
.9719.

Screens against `encoder-screen-pre-clean` (final epoch, novel, paired): **pass 1 transfers clearly less** (true mass
−.0115 ± .0016, precision −.0042 ± .0015, rare recall −.0118 ± .0037, formula −.028 ± .008), keeping about half of the
pretraining gain over random init (true mass +.012 against `pre-clean`'s +.024). Ending a pass at 2e-4 instead of
annealing to zero costs transfer. Pass 2 (ending at 1e-4) is **level with `pre-clean`** at the final epoch (true mass −.0013 ±
.0016, precision +.0002 ± .0014, rare recall −.0022 ± .0035, formula +.0129 ± .0076) and clearly above pass 1 (true
mass +.0102 ± .0016, formula +.041 ± .008): a second pass at a not fully annealed rate only matches one annealed pass.

**Cooldown exploration.** Choosing the pass count by full reruns does not scale (also for decoder pretraining), so
the plan is warmup-stable-decay with branch cooldowns: one long run, a full checkpoint per pass, and a short linear
anneal to zero branched from each candidate pass, then screened. Code (2026-11-10): `save_pass` now also keeps
`checkpoints/pass-N.ckpt` (encoder and decoder pretraining); `pretrain_encoder.py --cooldown-from <ckpt>
--cooldown-steps N --cooldown-rate r` starts from a Lightning checkpoint's weights with a fresh AdamW (256-step
warmup to r, then linear to 0 over N steps). First test queued: `pre-clean-2p-cool` (from the end of pass 2, 1e-4 → 0
over 8,192 steps, about 10% of a pass) and its screen; read against the pass-2 screen and `pre-clean`. Pass 1 cannot
be cooled cleanly: only its encoder weights were kept, not the detector or optimizer.

**`pre-clean-2p-cool` (pass 2 + 8,192-step cooldown 1e-4 → 0), screen final epoch, novel, paired:** against
`pre-clean` precision −.0018 ± .0014, true mass −.0018 ± .0016, rare recall −.0066 ± .0036, formula +.0074 ± .0066;
against pass 2 uncooled all within 1.5 standard errors (precision −.0020 ± .0013). Training detection accuracy rose
to .9728, but transfer did not: annealing from an already low 1e-4 adds nothing, and two passes still only match one
cosine pass.

**Warmup-stable-decay test (queued 12:20, after the `pre-clean-2p-cool` screen).** The 2-pass run decayed during both
passes (2e-4 → 1e-4 in pass 2), so its cooldown started from a low rate. `pre-wsd`: warmup over 4,096 steps, then a
constant 4e-4 for two passes (`pass_decay` 1.0), keeping `pass-1.ckpt` and `pass-2.ckpt`; then `pre-wsd-cool1` and
`pre-wsd-cool2` anneal each from 4e-4 to 0 over 8,192 steps (about 10% of a pass), each screened. Read: cool1 against
`pre-clean` (one pass, cosine) tells whether a branch cooldown matches a full cosine schedule; cool2 against cool1
tells what a second pass is worth once both are annealed. About 2 h 10 min in all.

**Encoder depth (queued 12:40, after the WSD test).** `model.peak_layers` is now a setting (3 in
`configs/baseline.yaml`; the constant `PEAK_LAYERS` is gone). Depth rather than width, because the decoder and the
kNN memory read 256-wide condition tokens: depth keeps every interface and warm start, width would need a new decoder
pretraining. 6 layers: backbone 4.88M parameters against 2.51M. `pre-deep6`: one GeMS-A pass with warmup then a
constant 4e-4 (`pass_decay` 1.0), then `pre-deep6-cool` (8,192-step cooldown 4e-4 → 0 from `pass-1.ckpt`), then
`encoder-screen-pre-deep6-cool`, all with `--model.peak-layers 6`. Its control is `pre-wsd-cool1` (the same recipe at
3 layers).

**WSD result, pass 1 (`pre-wsd-cool1`, constant 4e-4 for one pass, then 8,192 steps 4e-4 → 0):** training detection
accuracy .9717 (cosine `pre-clean` .9705; `pre-wsd` uncooled .9691 at pass 1, .9709 at pass 2). Screen, final epoch,
novel, paired against `pre-clean`: precision +.0006 ± .0015, true mass +.0003 ± .0016, rare recall +.0013 ± .0036,
false strength −.0013 ± .0014, formula +.0120 ± .0074 — **level: a short branch cooldown matches a full cosine pass**,
so warmup-stable-decay with branch cooldowns is a valid way to compare pass counts.


**WSD result, pass 2 (`pre-wsd-cool2`, constant 4e-4 for two passes, then the same cooldown):** training detection
accuracy .9732. Screen, final epoch, novel, paired against `pre-wsd-cool1`: precision −.0015 ± .0015, true mass
+.0010 ± .0017, rare recall −.0053 ± .0036, false strength −.0003 ± .0015, formula −.0009 ± .0068; against
`pre-clean`: true mass +.0013 ± .0017, rare recall −.0040 ± .0039. It led after epoch 0 (novel true mass .327 against
.311) and the lead was gone by epoch 4. **Level: a second GeMS-A pass adds nothing that survives the fine-tune at
3 layers**, even annealed from 4e-4. One pass stays the recipe; the higher detection accuracy does not transfer.

**Depth result (`pre-deep6-cool`, 6 layers, same recipe as `pre-wsd-cool1`):** GeMS-A detection accuracy .9753 after
the cooldown (3 layers .9717), loss .0694 (.0790); about 17.9 steps/s against 33, so a pass takes 76 min. Screen, final
epoch, novel, paired against `pre-wsd-cool1`: precision +.0004 ± .0017, true mass +.0042 ± .0017, rare recall
+.0024 ± .0039, false strength +.0039 ± .0015 (worse), formula −.0074 ± .0069; against `pre-clean`: true mass
+.0045 ± .0018, false strength +.0026 ± .0016. **Sharpening, not better ranking:** true mass rises with false strength
while precision and recall stay level, the pattern that does not transfer to p̂
([metric transfer](../research/evaluation/metric-transfer.md)). Depth does not justify the 512-wide encoder and
decoder re-pretraining on this evidence; a stage-3 fine-tune would be the direct p̂ test.

**Depth fine-tune (queued 16:40, after `pool-prior`).** `ft-deep6-h`: stage 3 at 6 layers from
`outputs/experiments/encoder-screen/deep6-warm-start.pt` (the `encoder-screen-pre-deep6-cool` final checkpoint with
its kNN memory, decoder keys from `decoder-pass-1.pt`, gate keys left out so the gate starts as the fixed gate, as
`clean-warm-start.pt` did). Source code, `detection_weight` .1. Control `ft-gate-h` (same code path at 3 layers),
paired at 503 on p̂ and novel p̂.

**Queue paused 16:45-19:20 for the [optimisation pass](training-speed.md#optimisation-pass-2026-11-10).** `pool-prior`
(stopped mid-run, partial output removed) and `ft-deep6-h` restart on the optimised code, which is numerically
equivalent to the code `ft-gate-h` ran on; the probe now cuts sample batches with the shared pair cap.

**Encoder width (queued 18:55, after `ft-deep6-h`).** 3 layers at
`model.dim` 512 (8 heads of 64), same recipe as `pre-wsd-cool1`: `pre-wide512` (one GeMS-A pass, warmup then a
constant 4e-4), `pre-wide512-cool` (8,192-step cooldown 4e-4 → 0 from `pass-1.ckpt`), `encoder-screen-pre-wide512-cool`
(5-epoch encoder-only screen), all with `--model.dim 512`. Control: `encoder-screen-pre-wsd-cool1`, paired on novel
precision, true mass, rare recall and false strength. Only stage 2 is possible at 512: the decoder reads 256-wide
condition tokens, so a stage-3 fine-tune would need a decoder pretraining at `token_dim` 512. Held until the
post-optimisation review is back.

**Pool-prior probe result (`outputs/training/pool-prior/summary.md`, `ft-fixed-h`, 503 × 16, no training).** The kNN
prior is rebuilt from the top 32 of the 85.8M decoder-pretraining structures by exact Tanimoto to a query made of the
top round(Σp) predicted bits (query Tanimoto to truth .512), weights matched to the training prior's effective count.
Paired against base: **pool alone** precision −.019 ± .003, recall −.032 ± .004, p̂ +.0039 ± .0045 (novel +.0072 ±
.0059), found −.030: level on p̂, worse ranking. **Both priors averaged** p̂ +.0087 ± .0031 (relatives .0886 → .1002,
novel +.0049 ± .0040), precision and recall level, true mass +.045. **Oracle pool** (neighbours by the true
fingerprint) p̂ .0603 → .2606, novel .0232 → .2985, found .213 → .589. Pool neighbours are closer to the truth on
average (weighted Tanimoto .474 against .405, novel .315 against .249) but the best one is not (.582 against .654).
Read: a pool memory is worth building, and its value is set by retrieval quality: predicted-bit Tanimoto recovers a
small part of a very large ceiling, so the pool needs a learned query (embedding search, as the training memory does)
rather than a fingerprint lookup.

**Width result so far.** GeMS-A detection accuracy after the cooldown: 3 × 256 .9717, 6 × 256 .9753, 3 × 512 .9738
(loss .0790 / .0694 / .0737); a 512 pass takes 57 min on the packed encoder. The screen at the usual fine-tune peak of
4e-4 diverged at the end of warmup: losses tracked the 256 screen until about step 2,000 (fingerprint .0333 against
.0346 at 1,500), then rose as the rate passed 3.5e-4 (fingerprint .029 → .051, formula .002 → .010), and epoch 0
gave novel precision .192 against .340 and rare recall .036 against .263. Stopped in epoch 1. Rerun as
`encoder-screen-pre-wide512-cool-lr2` at a peak of 2e-4 (half the rate for twice the width, a stability choice, not
budget compensation); the comparison with `pre-wsd-cool1` therefore carries a learning-rate confound.

**Width collapse diagnosed (20:20-21:30).** Not a code bug and not the learning rate:

- Every 512 screen collapses suddenly at a stochastic step between about 1,500 and 2,130 (4 of 5 runs, with the fused
  or the plain kNN search, at a 4e-4 or 2e-4 peak, and on the code from before the optimisation pass), then settles at
  the same degraded level (fingerprint .045-.054, formula .010-.013). The new code at 256 matches the old 256 screen
  to the fourth decimal through step 2,400. Diagnostic runs were cut at step 2,400 (`spike-real-*` under
  `outputs/training/`).
- Attention statistics on 4 validation batches (max logit, normalised entropy, share of rows with a max probability
  above .99; script in the session scratchpad, `attention_stats.py`): the first peak-encoder layer of the
  **pretrained** 512 encoder already has logits up to 5.8M and 28% one-hot rows (q and k weight norms 213 and 195);
  the 256 encoder has 2,016 and 7.6% (52 and 40); the 6-layer one 504k and 24%. GeMS ELECTRA pretraining teaches
  layer 0 a near-delta attention, plausibly an exact same-mass matcher on the finest m/z frequencies, and width makes it
  extreme. In the collapsed fine-tunes layer 0 stays like that while layers 1-2 go uniform (entropy .96-.99 against
  .88-.90 healthy).
- The 6-layer screen trained 5 epochs healthy from the same kind of layer 0 (393k, 29% one-hot after the screen), so a
  sharp layer 0 makes the collapse possible, not certain. `ft-deep6-h` was released with a loss-collapse watch.
- Candidate remedies (all change the model, so each is an experiment): QK normalisation or logit soft-capping in the
  peak-encoder attention during GeMS pretraining, then re-pretrain 512 (57 min) and screen; or weight decay or a lower
  rate on the layer-0 q and k projections.

**Width with QK normalisation (queued 21:10, after `ft-deep6-h`).** Code copy `outputs/experiments/encoder-screen/qknorm`:
a per-head LayerNorm on the queries and keys of every peak-encoder layer (`LightPeakEncoder.query_norms`,
`key_norms`; q and k cast back to the value dtype so the varlen path still applies), which bounds the layer-0 logits
that pretraining otherwise drives into the millions. Jobs: `pre-wide512-qk` (one GeMS-A pass, constant 4e-4),
`pre-wide512-qk-cool` (8,192-step cooldown), `encoder-screen-pre-wide512-qk-cool` (screen at the usual 4e-4 peak).
Read: the screen must pass step 2,300 without the collapse, then pair against `encoder-screen-pre-wsd-cool1` (3 × 256,
no QK norm). If 512 with QK norm wins, a 256 run with QK norm separates the two changes.

**Depth fine-tune result (`ft-deep6-h`, final epoch, 503 molecules × 16, on the optimised code).** p̂ .0644 (novel
.0301), found .199. Paired against `ft-gate-h` (3 layers, same recipe, older code): p̂ −.0024 ± .0040, novel p̂
−.0032 ± .0050, found +.0000 ± .0129; bits better, precision +.0057 ± .0024, true mass +.0174 ± .0028, false strength
+.0079 ± .0047. Against `ft-fixed-h`: p̂ +.0010 ± .0040, true mass +.0172 ± .0027. Epoch 0 started far behind
(p̂ .0056 against .0542) and caught up by epoch 2. **Level on p̂ at 503**: depth sharpens and slightly improves the
bits, which does not reach p̂ within this noise (the metric-transfer slope would predict about +.005). The comparison
spans the code change; the decoder-path checks `eqv-gate` and `eqv-gate-rv` run after the width screen.

**Width at 512, overnight 2026-11-10/11 ([overnight log](autoresearch/width-512-night.md#morning-summary-written-0825)).** With
QK-normalised peak attention, two GeMS passes and a 2e-4 fine-tune peak, the 512 encoder beats 256 at matched 5M
decoders: p̂ +.0051 ± .0015 at 2,008 × 32 (relatives +.0075 ± .0023, novel +.0024 ± .0018). Without QK norm every 512
fine-tune collapses; with one GeMS pass the 512 encoder is behind; at 4e-4 the stage-3 fine-tune collapses. The 5M
decoder costs p̂ −.0214 ± .0042 against the full-cache one at 256.
