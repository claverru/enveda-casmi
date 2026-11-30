# Decoder bit noise in the joint fine-tune (built 2026-11-16)

**Status, 2026-11-16 09:30: the cross-fitted MIST raised found@16 and lowered p̂, a trade-off settled at the shipping condition (64 samples, submitted ranking), not rejected; the bit-noise job is queued after the merged-64 evaluation.**

**Update (2026-11-24 audit):** the job (`93f`) started 2026-11-16 09:28 and crashed in its profile a minute later
(`torch.compile` pattern error on `noised_bits`; [overnight 2026-11-15](overnight-2026-11-15.md)); fixing and running it
is an open idea in [untried ideas](../../backlog/untried-ideas.md).

The false-bit lever for the decoder. Padding out the false top-64 tokens lifts found@16 from .287 to .442 ([oracle
ladder](modular-pipeline/overnight-frozen-encoder.md#0-oracle-ladder-and-sample-curve-on-joint-finetune-2329-2357-missing-bits-dominate)), yet
during the joint fine-tune the decoder conditions on near-clean bits. The first attempt gave the decoder held-out MIST
bits through two fold MISTs. This one corrupts the training bits directly, with one MIST and in training only.

Baseline: `joint-finetune-e2e-merged-mist` (merged-20 MIST `finetune-merged-spectra-66k`; 2,016 × 16 found@16 .2917,
novel .2222, p̂ .1300, novel p̂ .0873).

Probes (CPU, 4 threads, nice 19, under 3.3 GB RSS; scripts and outputs in `outputs/experiments/false-bits/`, run from
the repository root): `blend_2016.py`, `inclusion_2016.py`, `sources_140.py` and `mist_train_vs_val.py`, with a `.txt`
output beside each.

## Evidence

The oracle ladder ([modular pipeline (0)](modular-pipeline/overnight-frozen-encoder.md#0-oracle-ladder-and-sample-curve-on-joint-finetune-2329-2357-missing-bits-dominate)):
padding out the false top-64 tokens lifts found@16 from .287 to .442.

**How the decoder is conditioned.** It reads the top 64 bits of mean(encoder, mixed MIST) as tokens, each
`embedding[bit] + strength(p)`, where p is the probability: soft values and a fixed count, never thresholded
(`training/pretraining.bit_tokens`). Pretraining used only the true bits, all at 1, padded when there were fewer than
64. In the joint run the decoder sees the live blend of the training molecules.

**What the false bits look like** (`blend_2016.py`: the merged-20 joint blend on the 2,016 validation molecules,
`novo-2016/fingerprints.npz`):

| Top 64 a molecule | True | False | True mass | False mass | Σp over 4,096 | found@16 |
|---|---|---|---|---|---|---|
| Novel (954) | 26.1 | 37.9 | 16.9 | 8.76 | 34.2 | .222 |
| Relatives (1,062) | 39.4 | 24.6 | 30.4 | 5.54 | 44.0 | .354 |

- On validation the blend is calibrated within the 64. In each p bin the true rate is within about .05 of p; for
  novel molecules, p .3-.5 gives .39 and p .9-1 gives .945. Most false tokens have low p: 13 of the novel 38 sit
  below .1. The false mass sits at p .1-.7.
- About two thirds of the false tokens are of the radius 0-1 type (bit share at radius 0-1 ≥ .5): novel .66, true
  tokens .78.
- **They are not copied from the truth's structural neighbours.** 62% of novel false tokens are carried by none of
  the truth's ten nearest training structures (true-fingerprint Tanimoto); 4% are carried by half of them or more.
  For true tokens that figure is 81%. The false bits come from the wrong neighbourhoods that the spectrum predictors
  retrieve, not from near-isomers.
- **Neither predictor separates them better than the mean** (`sources_140.py`: validation-300 [M+H]+, 140
  molecules, screen encoder and merged-20 MIST, true formula). 59% of novel false tokens have encoder > MIST, against
  14% of true tokens, but a cross-fitted logistic on both logits gives a within-64 token AUC of .876, the same as the
  mean (.877). Adding |difference| and the product gives .881. Top-64 recall by mean, geometric mean, logit mean, max
  and min: .708 / .702 / .709 / .703 / .680. Changing how the blend picks bits is not the lever.
- **The decoder already samples each token at about its p** (`inclusion_2016.py`: the 16 samples' Morgan bits,
  weighted by count). For novel tokens, inclusion against p is .366 against .405 (p .3-.5), .635 against .581
  (.5-.7) and .910 against .974 (.9-1). It also discriminates a little by itself: at p .3-.5 it includes true tokens
  at .478 and false ones at .296, and at p .9-1 at .917 against .787. So the decoder is not over-trusting tokens on
  average. What it lacks is skill at rejecting confident false tokens, and the information it uses for that comes
  from structural consistency with the formula and the other tokens.

**The decoder never trains on confident false tokens** (`mist_train_vs_val.py`: merged-20 MIST alone, [M+H]+, true
formula; 400 random training structures pooled over up to 16 spectra, against the same checkpoint's validation-300
bits):

| MIST top 64 a molecule | False | False mass | False at p ≥ .5 | Recall | True rate at p .7-.9 / ≥ .9 |
|---|---|---|---|---|---|
| Training molecules | 24.0 | **2.10** | **1.1** | .862 | .857 / .996 |
| Validation novel (77) | 33.9 | **9.52** | **7.6** | .695 | .529 / .869 |
| Validation relatives (63) | 26.5 | 3.92 | 2.8 | .833 | .762 / .966 |

On the molecules the decoder trains on, MIST's false mass is 4.5 times lower than on novel validation molecules,
and it has 7 times fewer confident false tokens. The joint run's own MIST has trained 10,515 more steps on these
molecules, so its training reading is likely cleaner still. Earlier evidence agrees: per-spectrum cosine is .77-.87
on training spectra against .615 on novel ones
([probe 2](../../research/encoder/mist-in-training.md#probe-2-mist-on-its-own-training-spectra)). The simulated-encoder
pretraining doubled predicted-bit found on the decoder benchmark (7.8% against 3.9%), and fine-tuning on
training-set predictions then erased the difference ([bit pretraining](bit-pretraining.md)).
That fits a decoder that re-learns whatever noise its fine-tune shows it. The encoder half of the blend is not
measured here: its bit head trains on these molecules too, but its kNN prior already excludes the molecule's own
structure.

## Cross-fitted MIST (2026-11-16): found up, p̂ down

<a id="cross-fitted-mist-2026-11-16-no-go"></a>

Two fold MISTs (merged-20 recipe, 20,000 steps, `finetune_mist.py --fold 0/1`). The decoder read each molecule's
MIST bits from the fold MIST that never trained on it, under `no_grad`; the fingerprint loss trained the other, and
evaluation averaged the two. Job `outputs/training/queue-overnight.done/93d-joint-e2e-cross-fit-mist.sh`, code
`outputs/experiments/cross-fit-mist/code` (control copy plus `CrossFittedMist`), run `joint-finetune-e2e-cross-fit-mist`.

On 2,016 × 16 against merged-20, paired by molecule:

| | All | Novel | Relatives |
|---|---|---|---|
| found@16 ↑ | .2961 (+.0045 ± .0079) | .2306 (+.0084 ± .0109) | +.0009 |
| p̂ ↑ | .0992 (−.031 ± .003) | .0700 (−.017) | |

Held-out-quality bits made the decoder trust its tokens less. Its samples spread out, found barely moved and p̂ fell
by a quarter. Under the [acceptance rule](../validation-protocol.md#accepting-a-change) this is a trade-off to settle at 64 samples, not a no go. The cross-fit code was removed from `src` and the scripts; the copy above
keeps it.

## Bit noise: design

`train_joint_pipeline.py --bit-noise S`, using `noised_bits` in `modular/joint.py`. In training only, the decoder's
input probabilities (the blend of the encoder's bits and MIST's) are corrupted before `joint.tokens`. Encoder and MIST
losses, evaluation and inference are untouched. Two parts:

1. **Drop true bits.** Each of the truth's on-bits (`batch["fingerprints"]`) is zeroed with probability 0.2 · S.
   Novel misses sit at median rank 173, far below the cut-off, so zeroing them is the realistic form.
2. **Inject a partner molecule's bits.** Each bit takes max(p, p_partner) with probability 0.25 · S, where the
   partner is a random molecule of the same batch (`randperm`; the partner's probabilities are detached). The
   batches are size-bucketed, so partners have a similar size.

Why inject from another molecule, and not random bits or logit noise:

- Novel false tokens are coherent bits of wrong neighbourhoods: 62% are carried by none of the truth's ten nearest
  training structures, and two thirds are of the radius 0-1 type. A partner's predicted fingerprint is a coherent
  environment set at the predictor's own confidence.
- Uniform random bits are implausible. Pretraining with them never matched real errors
  ([bit conditioning](../../research/bit-inputs/bit-conditioning.md#what-the-code-does)).
- Gaussian logit noise only reshuffles the molecule's own near-clean probabilities. It cannot create confident false
  bits from bits near p = 0, and the novel gap is mostly confident false bits (7.6 against 1.1).
- The max keeps the molecule's own true bits intact, so injection adds false bits without diluting the true ones.
  Linear mixing would need a partner p above 1 to make a false bit confident.

### Calibration

`outputs/experiments/bit-noise/calibrate.py` (`calibrate.txt`): the merged-20 MIST on 400 training structures
([M+H]+, up to 16 spectra pooled), sorted by size, with the same operator. The table reads the top 64:

| Strength S | Recall ↑ | False mass | Confident false (p ≥ .5) |
|---|---|---|---|
| 0 (training, clean) | .862 | 2.10 | 1.09 |
| .25 | .819 | 3.87 | 2.86 |
| **.5 (job)** | **.780** | **5.64** | **4.61** |
| .75 | .740 | 7.47 | 6.49 |
| 1 | .699 | 9.17 | 8.20 |
| Validation novel, MIST alone | .695 | 9.52 | 7.6 |
| Validation novel, the blend the decoder reads (2,016) | .63 | 8.76 | about 4.5 |

- S = 1 reaches novel level on MIST alone: drop alone sets recall, injection sets the false mass and confident false.
- **The job uses S = .5, below novel level**, because of the cross-fit result: held-out-quality bits at full
  strength lowered p̂. S = .5 halves the gap to novel level, between the relatives' MIST (3.9 / 2.8) and novel. Its
  4.6 confident false tokens match the novel blend's, which is what the decoder actually reads.
- **Assumption:** the corruption acts on the blend, but it is calibrated on MIST alone. The encoder half on training
  molecules cannot be measured on CPU (5 GB memory buffer); its bit head trains on these molecules, so it is assumed
  as clean as MIST.
- **CPU check:** with a random batch, S = 0 leaves the bits unchanged; S = .5 and 1 drop and raise bits at the set
  rates; the gradient reaches the kept probabilities. Both `src` and the run's code copy were checked.

## Job

`outputs/training/queue-research.hold/93f-joint-e2e-bit-noise.sh` (move it to `queue-overnight.d/` to queue it).

- **Run:** `joint-variant-2.sh joint-finetune-e2e-bit-noise "--spectra-per-molecule 16 --no-epoch-validation
  --bit-noise 0.5"` with `CODE_PATH=outputs/experiments/bit-noise/code` (the attention-head control copy plus
  `noised_bits`), `MIST_CHECKPOINT=finetune-merged-spectra-66k`, `JOINT_ANNOTATIONS=joint-annotations-20` and
  `GPU_FLOOR=60`. Everything else is the merged-20 recipe.
- **Guards:** its own 810-step profile with a floor at 70%, plus stall, RAM and time guards. A CUDA sampler writes to
  `outputs/experiments/bit-noise/memory.log` and stops the job above 23,000 MiB.
- **Evaluation:** 480 × 16, then 2,016 × 16. The read is paired by molecule against merged-20: found@16 and p̂, all /
  novel / relatives / outside MassSpecGym. Results go to `outputs/training/queue-overnight-joint.log`.
- **ETA about 1 h 5 min:** profile 6 min, 10,515 steps at about 4.3 steps/s (42 min plus compile), evaluations about
  12 min.

## Reading the result

By the [acceptance rule](../validation-protocol.md#accepting-a-change), paired by molecule on 2,016 × 16
against merged-20 (all .2917, novel .2222; p̂ .1300, novel .0873):

- found@16 and p̂ both up: keep it.
- found@16 up, p̂ down (as the cross-fit): settle at 64 samples and the submitted ranking, beside the cross-fit
  checkpoint.
- found@16 down: drop it.
- Expected: novel found@16 +.00 to +.03, an estimate. The decoder's existing discrimination (inclusion .48 against
  .30 for true and false tokens at the same p) is what more confident false tokens in training should sharpen.
