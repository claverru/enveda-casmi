# Encoder pretraining on GeMS-A (stage 1)

Stage 1 of the staged recipe (2026-11-08): (1) self-supervised encoder pretraining on GeMS-A, (2) the encoder-only
stage ([encoder-only screen](encoder-screen.md)), (3) the joint fine-tune with the pretrained decoder. Whether each
stage pays in the fine-tune: [staged fine-tunes](staged-fine-tunes.md). Task choice: [encoder pretraining
objectives](../../research/encoder/pretraining-objectives.md), [alternatives](../../research/encoder/pretraining-alternatives/INDEX.md),
[donor selection](../../research/encoder/electra-donor-selection.md); what the gain does and does not reach:
[GeMS pretraining gain](../../research/encoder/gems-pretraining-gain.md).

**Outcome.** Replaced-peak detection (ELECTRA with donor peaks) with the clean donor draw is the only objective kept;
every challenger transferred less. One annealed pass is the recipe at 3 × 256: a second pass, a branch cooldown and 6
layers add nothing that survives the screen or the fine-tune. The 512-wide encoder needs QK-normalised attention and
two passes ([encoder width 512](../../research/encoder/width-512.md)).

## Data

- GeMS-A (DreaMS, MIT; `huggingface.co/datasets/roman-bushuiev/GeMS`, `data/GeMS_A/GeMS_A.hdf5`, 24.4 GB) downloaded
  to `data/external/gems/GeMS_A.hdf5`: 41,951,922 positive-mode spectra, top 128 peaks, precursor m/z, charge 1.
- Converted by `scripts/pipeline/prepare_gems.py` to `data/prepared/gems-a/` (about 34 GB): the labelled cache's rule
  (peaks up to the precursor + 2 Da, the 100 strongest, float32), 41,944,706 spectra with at least 5 peaks. Test
  slices `gems-rand50k` and `gems-rand500k`.
- No adduct, collision energy or instrument flag: `OTHER_ADDUCT`, and −1 for missing energy and signal level as in the
  labelled data, so the context learns an "unknown". The first run (`electra-gems-a`) used 0 there.
- `h5py==3.14.0`, the Kaggle v173 GPU image's version.

## Task: replaced-peak detection

`EncoderPretrainingModule` (`src/enveda_casmi/training/encoder_pretraining.py`) trains `SpectrumBackbone` (the peak
transformer, context MLP and adduct embedding, shared by name with `SpectrumEncoder`) plus a per-token linear
detector. Per batch of 512 spectra, a share `encoder_pretraining.replace_fraction` (.185) of real peaks get the m/z of
a peak from a donor spectrum within 8 positions in precursor order (`donor_window`), only below the spectrum's own
precursor; intensities and peak count stay, the precursor token is never replaced. Loss: binary cross-entropy over
real peak tokens.

- **Clean donor draw** (from [donor selection](../../research/encoder/electra-donor-selection.md#6-recommended-experiment-clean)):
  each chosen peak gets a different donor peak (the first version drew with replacement, so .22 of fakes were twins),
  a fake within 10 mDa of any anchor peak is dropped (.13 of the first version's fakes collided with a real peak),
  and donors sharing the anchor's precursor within 10 mDa are skipped. `replace_fraction` .185 keeps the realised fake
  rate near the first version's .142 (CPU check on 512 spectra: .146, no twins, no collisions).
- **Schedule** (since 2026-11-10, shared with decoder pretraining, `warmed_pass_decay`): linear warmup over
  `encoder_pretraining.warmup_steps` 4,096 steps to 4e-4, then exponential decay by `encoder_pretraining.pass_decay`
  .5 per pass. Runs before that (`pre-*` of 2026-11-08/09, `electra-gems-a`) used a cosine to 0 with 5% warmup.
  `pass_decay` 1.0 gives warmup-stable-decay; `pretrain_encoder.py --cooldown-from <ckpt> --cooldown-steps N
  --cooldown-rate r` branches a cooldown from a Lightning checkpoint with a fresh AdamW (256-step warmup to r, then
  linear to 0). `save_pass` keeps `encoder-pass-N.pt` and `checkpoints/pass-N.ckpt`. The code copies under `outputs/experiments/encoder-screen/` predate
  the change: they expect `warmup_fraction` and no longer validate against `configs/baseline.yaml`.
- `scripts/pipeline/pretrain_encoder.py` writes `encoder.pt` (keys `encoder.peaks.*`, `encoder.context.*`,
  `encoder.adduct.*`); the fine-tune loads it through `paths.encoder_weights`.
- The closed objectives below were removed from the code on 2026-11-10 with the `objective`, `mask_fraction`,
  `generator_dim` and `generator_layers` fields and the same-run window sampler; their code is in the last revision
  before that refactor.

## First results

| Run | Data | Steps | Loss ↓ (start → end) | Accuracy ↑ | Note |
|---|---|---|---|---|---|
| electra-test-500k | gems-rand500k, 1 pass | 976 | .428 → .304 | .858 → .886 | 17.4 steps/s; base rate .857 (always "real"), uninformed loss .41; no shortcut |
| electra-gems-a | GeMS-A, 1 pass | 81,923 | .155 → .079 | .944 → .972 | 57 min |

Encoder-only screen from these encoders, final epoch, paired against `encoder-screen-nopair` (random init):

| Encoder | Novel precision ↑ | Novel recall ↑ | Novel true mass ↑ | Novel rare recall ↑ | All precision ↑ | All true mass ↑ | Novel small precision ↑ | Formula top-1 ↑ |
|---|---|---|---|---|---|---|---|---|
| electra-test-500k | .354 (+.003 ± .002) | .564 (+.005 ± .002) | .343 (+.003 ± .002) | .300 (+.006 ± .003) | .480 (+.003 ± .001) | .479 (+.004 ± .001) | +.000 ± .002 | .897 (+.004 ± .005) |
| **electra-gems-a** | **.369** (+.017 ± .002) | **.585** (+.026 ± .003) | **.362** (+.022 ± .002) | **.333** (+.039 ± .004) | **.493** (+.016 ± .001) | **.499** (+.024 ± .002) | **+.011 ± .002** | **.922** (+.028 ± .006) |

The full pass was the largest encoder gain then: 9 standard errors on novel precision, 11 on novel true mass, novel
formula top-1 +.034, and the first change to move novel small molecules (precision +.011, true mass +.020). It led
from epoch 0 and the gap grew every epoch. Detection above 95% is not a shortcut: the cues are chemistry (loss mass
defect, missing neutral-loss relations; isotope partners explain little), per
[pretraining alternatives](../../research/encoder/pretraining-alternatives/survey.md#11-the-isotope-shortcut-does-not-explain-965-detection).

## Objective screen

One GeMS-A pass per objective (`pre-<objective>`, cosine schedule) then one encoder-only screen
(`encoder-screen-pre-<objective>`), final epoch, paired by molecule against `encoder-screen-nopair` (random init) and
`encoder-screen-electra-gemsa` (vanilla donor ELECTRA). Designs: [pretraining
alternatives](../../research/encoder/pretraining-alternatives/INDEX.md) (A, E, F, H) and
[pretraining objectives](../../research/encoder/pretraining-objectives.md) (B, C, D).

| Objective | Task | vs random init: novel precision / novel true mass / all precision / formula top-1 | vs vanilla: novel precision / novel true mass | Verdict |
|---|---|---|---|---|
| A `generator` (64 wide, 2 layers) | ELECTRA with a learned masked-m/z generator (nominal mass over 2,048 classes plus a defect regression) faking 15% of peaks; detection weight 50 | +.001 ± .002 / −.004 ± .002 / −.001 ± .001 / +.007 ± .006 | −.016 ± .002 / −.026 ± .002 | no transfer: the generator reached about .13 nominal-mass accuracy, its fakes were easier than donor peaks (detection .989 against .972) |
| A2 `generator`, 128 wide, 3 layers | A at half the encoder's width | +.004 ± .002 / +.001 ± .002 / +.001 ± .001 / +.008 ± .006 | −.013 ± .002 / −.021 ± .002 | no transfer (accuracy .13 → .16, detection .988); the learned-generator line is closed at this scale |
| G `samerun` | donor ELECTRA with donors from co-eluting spectra of the same run | +.009 ± .002 / +.011 ± .002 / +.009 ± .001 / +.012 ± .006 | −.008 ± .002 / −.011 ± .002 | transfers, less than vanilla: harder (detection .93 against .96 at 15k steps) but teaches less |
| B `masked` | hide 30% of peaks' m/z and loss features, predict nominal mass plus defect | +.006 ± .002 / +.006 ± .002 / +.007 ± .001 / +.007 ± .006 | −.011 ± .002 / −.016 ± .002 | transfers, below vanilla (strongest at epoch 0) |
| C `latent` | data2vec: EMA teacher (.999) targets normalised per spectrum; 30% hidden peaks, regress hidden peaks and the precursor token | +.005 ± .002 / +.006 ± .002 / +.005 ± .001 / +.013 ± .006 | −.013 ± .002 / −.016 ± .002 | smallest bit gain; novel formula +.024 ± .009 |
| E `intensity` | hide 50% of intensities (isotope partners together, base peak never); per-spectrum CE of hidden intensity shares | +.010 ± .002 / +.014 ± .002 / +.010 ± .001 / +.016 ± .006 | −.008 ± .002 / −.008 ± .002 | best challenger; the only objective that trains the intensity channel |
| F `heldout` | remove 50% of peaks; the precursor token alone scores removed masses against 3 donors' removed peaks (multi-positive InfoNCE) | +.009 ± .002 / +.014 ± .002 / +.010 ± .002 / +.022 ± .008 (novel) | −.007 ± .002 / −.008 ± .002 | ties E while training only the precursor token; adds nothing beyond E |
| H `dino` (`pre-dino2`) | DINO self-distillation on disjoint isotope-closed halves, constant precursor 1,000, 4,096 prototypes ([design](../../research/encoder/pretraining-alternatives/objective-h-dino.md#objective-h-dino-style-self-distillation)) | +.009 ± .002 / +.010 ± .002 / +.009 ± .001 / +.002 ± .006 | −.008 ± .002 / −.012 ± .002 | transfers like G; settled into about 54 prototypes (entropy .11). The first attempt crashed because the centre was updated in place before backward; it now updates in `on_train_batch_end` |
| `sinkhorn` | H with Sinkhorn-Knopp equipartition (3 iterations) and 1,024 prototypes | novel precision +.008 ± .002, true mass +.009 ± .002, formula +.021 ± .009 | against `clean`: true mass −.015 ± .002, precision −.010 ± .002 | equipartition worked (about 930 prototypes, entropy 1.5), transfer did not; DINO line closed |
| `mixed` | donor m/z or swapped intensity (never both), 3-way detector; old donor draw | +.012 ± .002 / +.015 ± .002 / +.012 ± .002 / +.035 ± .008 (novel) | −.004 ± .002 / −.007 ± .002 | fails the bar (novel true mass ≥ +.005 over vanilla): intensity fakes dilute the m/z signal; line closed |
| `clean` (`pre-clean`) | vanilla with the clean donor draw | +.018 ± .002 / +.024 ± .002 / — / +.038 ± .009 (novel) | +.002 ± .002 / +.002 ± .002 | level with vanilla; **adopted** by the pre-set rule (labels correct by construction, same cost) |
| `graded` | `clean` plus same-nominal-mass fakes (.28 of fakes exact) | +.017 ± .002 / +.024 ± .002 / — / +.044 ± .009 (novel) | against `clean`: −.002 ± .001 / +.001 ± .002 | level with `clean`; closed (adopt needed +2 standard errors) |
| `gauge` | `clean` plus a precursor-token head predicting the spectrum's fake share (rates uniform in [0, .37]) | stopped at screen epoch 1: novel precision .338, true mass .316 against random init's .335 and .317 | | the share head costs the transfer; closed |
| D `rescan` | InfoNCE between rescans within 10 ppm and 30 s | not run | | dropped: overlaps F and H on the query, most shortcut risk |

`mixed` design, for the record: intensity fakes swapped pairs of non-base peaks without an isotope partner when their
√strengths differed by more than .1, about 7.5% of peaks (21% corrupted in all against 14% for vanilla), with
`swap_recall` and `mass_recall` logged and alarms for leaks. Swapping keeps every m/z and the intensity multiset, so
only how intensity fits mass is learnable.

## Pass count and annealing (2026-11-10)

All `replaced` with the clean draw, 3 × 256 unless stated; screens final epoch, novel, paired.

| Run | Schedule | Detection accuracy | Screen result | Read |
|---|---|---|---|---|
| `pre-clean` | one pass, cosine to 0 | .9705 | reference | |
| `pre-clean-2p`, pass 1 | 4e-4 → 2e-4 (smooth decay) | .9695 | against `pre-clean`: true mass −.0115 ± .0016, precision −.0042 ± .0015, rare recall −.0118 ± .0037, formula −.028 ± .008 | ending at 2e-4 instead of annealing keeps about half the gain |
| `pre-clean-2p`, pass 2 | → 1e-4 | .9719 | against `pre-clean`: true mass −.0013 ± .0016, precision +.0002 ± .0014, formula +.0129 ± .0076; above pass 1 (true mass +.0102 ± .0016) | two partly annealed passes match one annealed pass |
| `pre-clean-2p-cool` | pass 2 + 8,192 steps 1e-4 → 0 | .9728 | against `pre-clean`: precision −.0018 ± .0014, true mass −.0018 ± .0016, rare recall −.0066 ± .0036 | annealing from 1e-4 adds nothing |
| `pre-wsd-cool1` | constant 4e-4 one pass, then 8,192 steps 4e-4 → 0 | .9717 | against `pre-clean`: precision +.0006 ± .0015, true mass +.0003 ± .0016, rare recall +.0013 ± .0036, formula +.0120 ± .0074 | **level: a branch cooldown matches a full cosine pass**, so warmup-stable-decay with branch cooldowns is a valid way to compare pass counts |
| `pre-wsd-cool2` | constant 4e-4 two passes, then the same cooldown | .9732 | against `pre-wsd-cool1`: precision −.0015 ± .0015, true mass +.0010 ± .0017, rare recall −.0053 ± .0036; led after epoch 0, gone by epoch 4 | **a second pass adds nothing at 3 × 256**; one pass stays the recipe |
| `pre-deep6-cool` | as `pre-wsd-cool1` at `model.peak_layers` 6 (backbone 4.88M against 2.51M parameters; 17.9 steps/s, 76 min a pass) | .9753 (loss .0694 against .0790) | against `pre-wsd-cool1`: precision +.0004 ± .0017, true mass +.0042 ± .0017, false strength +.0039 ± .0015 (worse), formula −.0074 ± .0069 | sharpening, not better ranking |

Depth was chosen over width at the time because the decoder and the kNN memory read 256-wide tokens.
`ft-deep6-h` (stage 3 at 6 layers from `outputs/experiments/encoder-screen/deep6-warm-start.pt`, gate keys left out),
final epoch, 503 × 16: p̂ .0644 (novel .0301), found .199; against `ft-gate-h` p̂ −.0024 ± .0040, novel −.0032 ±
.0050, found +.0000 ± .0129, true mass +.0174 ± .0028, false strength +.0079 ± .0047; against `ft-fixed-h` p̂
+.0010 ± .0040. Level on p̂: depth sharpens the bits, which does not reach p̂ within this noise.

## Width 512

3 × 512 (8 heads of 64) on the same recipe (`pre-wide512`, `pre-wide512-cool`): detection accuracy .9738 (loss
.0737), 57 min a pass on the packed encoder. Every 512 screen collapsed at a random step between about 1,500 and
2,130, at a 4e-4 or 2e-4 peak, with the fused or the plain kNN search and on the code from before the optimisation
pass (diagnostic runs `spike-real-*`), then settled at a degraded level (fingerprint .045-.054, formula
.010-.013). Not a code bug: the new code at 256 matched the old 256 screen to the fourth decimal through step 2,400.
Attention statistics on 4 validation batches: layer 0 of the pretrained 512 encoder had logits up to 5.8M and 28%
one-hot rows (q and k weight norms 213 and 195), against 2,016 and 7.6% at 256 (52 and 40) and 504k and 24% at 6
layers; in collapsed fine-tunes layers 1-2 go uniform (entropy .96-.99 against .88-.90). The 6-layer screen trained
healthily from a similar layer 0, so a sharp layer 0 makes the collapse possible, not certain.

The fix (per-head LayerNorm on queries and keys, `LightPeakEncoder.query_norms` and `key_norms`), two GeMS passes
and a 2e-4 stage-3 peak made 512 beat 256 at matched 5M decoders: [encoder width 512](../../research/encoder/width-512.md)
and [QK normalisation at width 512](../../research/encoder/qk-norm-width.md).
