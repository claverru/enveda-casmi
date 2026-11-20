# Next encoder ideas for the encoder-only screen

**Status, 2026-11-08.** Screened: `signed` diverged, `pool` level and not adopted, `tied` rejected; `molnorm` and
`rope-qk` were not run (see [screen round 2](screen-round-2.md)). Results in [Encoder-only screen](../../validation/runs/encoder-screen.md).

Read-only research, 2026-11-08. Sources:
- Code: `modeling/{encoder,peaks,bits,memory,tokens,model}.py`, `training/{lightning,losses,pretraining}.py`, and the
  screen variants in `outputs/experiments/encoder-screen/`.
- Screen rows of `encoder-screen-base` and `encoder-screen-rope`: `fold-0/validation/epoch-4.parquet` and
  `metrics.csv`. Read with Polars, no model loaded.
- The encoder research notes in this folder, plus the [rankless night](../../validation/runs/rankless-night.md),
  the [encoder night](../../validation/runs/encoder-night.md) and the [backlog](../../backlog/untried-ideas.md).

Tags: **[local]** this repository's runs, **[memory]** literature I did not re-read today, **[est.]** my judgement.

## Ranked proposals

Each run is one change against `base` and screens like the others. **Common recall** is the share of true bits with
training frequency ≥ 5% that land in the 64 tokens.

| # | Run | Change (replaces what) | Why novel bits | Expected (novel, screen) [est.] | Risk |
|---|---|---|---|---|---|
| 1 | `pool` | Log-mean-exp over a molecule's spectra in place of the arithmetic mean of spectrum logits (`bits.py`, about 6 lines, no parameters) | A fragment seen at one collision energy counts at nearly full weight, not 1/n. Novel molecules depend on fragment evidence; relatives get the bit from neighbours anyway | Precision +.003 to +.008; common recall +.005 to +.015 | More single-spectrum false bits. kNN untouched |
| 2 | `tied` | The bit readout is the pretrained bit-token embedding: `head` is deleted and the logits are ⟨LN(peak), e_b⟩/√d + b_b (`bits.py`, about 5 lines; the screen loads `decoder-pass-1.pt`) | The readout inherits bit co-occurrence learned from 85M structures. Novel molecules need coherent bit sets, which relatives get from neighbours | −.005 to +.010: the widest spread | In the full fine-tune, BCE moves the decoder's input embedding |
| 3 | `signed` | Signed pair differences m_key − m_query in place of \|Δ\| in the pair bias (`peaks.py`, delete `.abs()`) | Separates a peak's parents (what it lost) from its children (what it contains): the directed edges of a fragmentation tree. Internal losses such as NH₃, CH₃OH and HCN are scaffold-independent | Level to +.005 | Almost none; same cost |
| 4 | `molnorm` | Per-molecule normalised fingerprint BCE: each molecule weighted by 1/(on-bits), weights scaled to mean 1 (`lightning.py` `losses`, about 4 lines) | Large molecules take about 2× the bit gradient of small ones, yet novel p̂ is 89% small molecules and novel L is decoder-bound | Novel S common recall +.01; novel L down; overall about level | A partial bias shift, like the rare weighting |
| 5 | `rope-qk` (conditional) | The `rope` variant without the value rotation: q and k rotated, v and the output not (2 lines in the variant copy) | Keeps content-dependent difference attention. Removes the mm-level phases that rope wrote into token content, including the kNN query token | Recovers rope's relatives loss; novel level to +.005 | Still slower than base |

Order: 1 and 3 are the cheapest pure replacements. 2 is the one clean idea with the largest novel-specific mechanism,
but also the widest spread. Run 4 when a slot is free. Run 5 only if `nopair` comes out level with `base` on
relatives precision (within .01), which would mean rope's loss came from the rotations and not from losing the pair
bias.

## What to read in the screen

Base, final epoch, 2,008 molecules ([local], computed from the rows):

| Slice | n | Bit precision ↑ | Common recall ↑ | Common bits missed ↓ | No common bit missed ↑ | Rare recall ↑ |
|---|---|---|---|---|---|---|
| Novel S (< 20 atoms) | 316 | .262 | .906 | 1.31 | .443 | .342 |
| Novel M | 428 | .376 | .864 | 2.82 | .129 | .281 |
| Novel L | 180 | .448 | .814 | 5.04 | .100 | .231 |
| Relatives S | 191 | .397 | .969 | .47 | .749 | .728 |

- **Common recall comes from the rows:**
  - hits = 64 × `bit_precision`, on-bits = hits / `bit_recall`, rare hits = `rare_recall` × `rare_bits`;
  - common recall = (hits − rare hits) / (on-bits − `rare_bits`).
- **Noise.** On 217 novel molecules the run-to-run spread was ±.008 novel precision
  ([Head simplification](head-simplification.md)). With 924 novel molecules it should be about ±.004 [est.].
- **Pass.** At least one of:
  - novel precision ≥ .356 (base .351);
  - novel common recall ≥ .879 (base .869);
  - novel S with no missed common bit ≥ .47 (base .443), with novel precision ≥ .349.
- **Guardrails:**
  - relatives precision ≥ .577 (base .587);
  - novel formula top-1 ≥ .842 (base .852);
  - validation retrieval loss ≤ .099 (base .097). It tracks the health of the kNN query: rope rose to .102 while
    its relatives precision fell .025.
- **Do not count rare recall alone as a pass.** Rare-recall gains have not converted
  ([Novel bit misses](novel-bit-misses.md)).

## 1. `pool`: log-mean-exp across spectra

**Hypothesis.**
- Today the molecule's bit logit is the arithmetic mean of its spectra's pooled logits, plus logit(prior). That is a
  product of experts: a bit needs support in every spectrum.
- A molecule's spectra are taken at different energies and carry complementary fragments. A bit shown by one
  fragment in one of four spectra keeps a quarter of its evidence.
- Log-mean-exp makes the pool a mixture: any spectrum can support a bit, at a cost of log(4) = 1.4 nats for
  one-in-four support.

**Replaces** the `index_add` mean over spectra. The per-spectrum logsumexp − log n pooling stays.

**Code** (`BitPredictor.logits`, after `spectrum_scores`):

```python
index = owners.unsqueeze(1).expand_as(spectrum_scores)
peak = spectrum_scores.new_full(prior.shape, -torch.inf).scatter_reduce(
    0, index, spectrum_scores.detach(), "amax", include_self=True
)
shifted = (spectrum_scores - peak[owners]).exp()
pooled = peak + (shifted.new_zeros(prior.shape).index_add(0, owners, shifted) / sizes).log()
return pooled + prior
```

**Why novel bits specifically.**
- Relatives get most bits from the prior: rare recall .686 against .292 on novel molecules in the base screen.
  Novel molecules must get them from fragments, so how fragment evidence is pooled matters most for them.
- More spectra raise novel S p̂ ×1.19 per doubling, against ×.93 for relatives
  ([Novel bit misses](novel-bit-misses.md)). Under today's mean, extra spectra mostly dilute.
- The most-missed common bits on novel molecules (methoxy, NH₂, [nH], aromatic C-N; the `unfold-e5` probe in the
  [encoder night](../../validation/runs/encoder-night.md)) leave losses that often appear only at higher
  energy.

**Evidence.**
- Every late fusion tried failed, but they fused the wrong thing: `fusion-e5` added a summary vector and
  `knngrad-permol` pooled the prior.
- The only test of spectrum aggregation was inference-only, on the old single-token head (max probability .4130
  against mean .4145; [Light encoder ideas](light-encoder-ideas.md)). It did not retrain the head under the new pool.
- Literature [memory]: log-sum-exp and attention pooling are the standard multiple-instance pools (Pinheiro and
  Collobert 2015; Ilse et al. 2018). MIST pools fragment evidence the same way.

**Relation to `fusion`.**
- `fusion` pools over the molecule's fused tokens, but it also changes attention, the kNN query and the memory
  refresh.
- Run `pool` whatever `fusion` shows. If both win, keep `pool`: it carries the gain without touching the kNN.

**Risk.** A spurious fragment in one spectrum now carries more weight, so novel false strength (base .25) may rise.
Watch it alongside precision.

## 2. `tied`: the pretrained bit embedding as the readout

**Hypothesis.**
- The bit head is 4,096 independent rows learned from 268k labelled structures. Bits under 5% frequency have few
  positives, and nothing ties a row to related bits.
- The decoder's bit-token embedding (`encoder.predictor.embedding`) was pretrained on 85.8M structures
  (`pretrain-full-d512`) to describe molecules from bit sets, so related bits should sit close together.
- Using it as the readout lets evidence for one environment raise the bits it co-occurs with. That is a learned
  co-occurrence prior: what the kNN neighbours give relatives, and what novel molecules lack.

**Replaces** `BitPredictor.head` (a 256 × 4,096 matrix) with the existing embedding, plus a per-bit bias.

**Code** (`bits.py`):
- Delete `self.head`.
- Add `self.bias = nn.Parameter(torch.zeros(bits))` and a constant `self.scale = dim ** -0.5`.
- In `logits`: `normed = self.norm(peaks.to(self.embedding.weight.dtype))`, then
  `peak_scores = (normed @ self.embedding.weight.T * self.scale + self.bias).float()`.
- The screen run adds `--paths.decoder-weights outputs/training/pretrain-full-d512/decoder-pass-1.pt`. Without it
  the embedding is random and the change only re-initialises the head. Loading it has no other effect in
  encoder-only mode, since the denoiser and the strength term are unused there.

**Why novel bits specifically.**
- Relatives' bit sets come out coherent from the neighbour average. Novel ones come from the per-bit head, which
  cannot know that bits co-occur.
- The 64 tokens of a novel S molecule hold 47 false bits. Coherence should both lift co-implied missing common bits
  and lower isolated false ones.

**Evidence.**
- The prior-free fold heads, which share signal across bits through OR-folds, gave the largest novel-only gain of
  the encoder night: novel precision .328 to .338 (`unfold-e5`). That gain was later judged to be within run noise
  ([Head simplification](head-simplification.md)), so it counts as a direction only.
- More prior-free heads hurt (`fold4096-e5`, `foldweight-e5`). Tying adds no head.
- Literature [memory]: tying output to input embeddings helps rare words most in language models (Press and Wolf
  2017; Inan et al. 2017). Label-embedding methods do the same for tail labels in extreme multi-label
  classification.

**Screen caveat.** In encoder-only mode the embedding gets no decoder gradient, so `tied` equals a head initialised
from the pretrained embedding. The difference between tying and initialising only shows in the full fine-tune.
There, BCE gradients also move the decoder's input embedding. Merges of shared features have cost about 6 molecules
before (onepool, gate-query; [Rankless night review](rankless-night-review.md)). If the full fine-tune loses
validity or p̂ while the screen passes, initialise without tying.

**Optional pre-check** (Kaggle CPU, minutes):
- Spearman correlation, over the 1,000 most frequent bits, between the cosine of the `decoder-pass-1.pt` embedding
  rows and their co-occurrence PMI on training fingerprints.
- Near 0 means the embedding carries no chemistry; skip the run.

## 3. `signed`: directed pair differences

**Hypothesis.**
- The pair bias sees |m_i − m_j|. A peak cannot tell a partner 17.027 Da heavier (its NH₃-loss parent) from one
  17.027 Da lighter (its NH₃-loss product).
- Fragmentation is directed: SIRIUS-style trees are parent-to-child edges labelled by the lost formula [memory].
- The signed difference costs nothing. It is a superset: cos(ωΔ) is even and sin(ωΔ) is odd, so the MLP can still
  form \|Δ\| functions.

**Replaces** the symmetric difference.
- Code (`LightPeakEncoder.forward`): `differences = mzs.unsqueeze(1) - mzs.unsqueeze(2)`.
- That gives m_key − m_query at index [i, j], matching the attention layout.

**Why novel bits specifically.**
- Internal losses identify functional groups regardless of the scaffold: the methoxy, NH₂ and [nH] bits that novel
  molecules miss most. Absolute fragment masses, by contrast, can be memorised per training scaffold.

**Evidence.**
- [Spectrum representation](spectrum-representation.md) put the sign first among rope's two promised gains.
- Rope, which also adds content dependence and rotated values, led base at epoch 0 (novel precision .319 against
  .301) and fell behind from epoch 1. Its final values were .342 against .351 novel and .562 against .587 relatives
  ([local], screen `metrics.csv`).
- `signed` tests the sign alone, at no speed cost.
- Read it with `nopair`: if `nopair` is level, the pair channel is weak today, and `signed` asks whether direction
  is what it lacked.

**Risk.** Probably level.

## 4. `molnorm`: per-molecule normalised bit loss

**Hypothesis.**
- Under the mean BCE, a molecule's bit gradient scales with on-bits × (1 − `true_mass`): about 60 × .67 for novel
  L against 28 × .66 for novel S, so about 2×.
- The encoder spends most of its bit gradient on molecules the decoder cannot convert:
  - novel L p̂ is 0 in every run;
  - true bits alone give 12% found on novel L ([Novel truth rate](novel-truth-rate.md)).

**Replaces** the uniform normalisation.

**Code** (`MoleculeModule.losses`):

```python
targets = batch["fingerprints"]
per_molecule = F.binary_cross_entropy_with_logits(
    model.predict_fingerprint(tokens).float(), targets, reduction="none"
).mean(dim=1)
weights = 1 / targets.sum(dim=1).clamp(min=1)
fingerprint = (per_molecule * weights / weights.mean()).mean()
```

**Why novel bits specifically.**
- Novel p̂ is 89% small molecules.
- A missed common bit costs ×.61 on novel S, against ×.94 on relatives ([Novel bit misses](novel-bit-misses.md)).
- In the screen, novel S misses 1.31 common bits and 44% miss none.

**Evidence and risk.**
- The rare weighting showed that a reweighting mostly shifts per-bit biases ([Rare-bit recall](rare-recall.md)).
- Here the shift goes toward the bit frequencies of small molecules, the direction p̂ needs. Part of the gain may
  still be ranking rather than features.
- Read novel S separately: the novel aggregate can be level while S gains and L loses.

## 5. `rope-qk`: rotary attention without rotated values (conditional)

**Hypothesis.**
- Rope rotates values by each token's m/z at wavelengths down to 10 mDa, so token content carries phases of every
  partner difference.
- At 500 Da and 5 ppm (2.5 mDa), the 10 mDa phase is off by a quarter turn. The content becomes noisy across
  spectra of the same molecule, and the precursor token, which is the kNN query, inherits that noise.
- Rotating only q and k (standard RoPE) keeps the difference in the scores and keeps the content stable.

**Replaces** the pair bias, as `rope` does, but rotates fewer tensors.

**Code** (`RotaryLayer.forward` in a copy of the `rope` variant): pass `values` unrotated and drop the inverse
rotation of `attended`.

**Evidence** ([local], screen):
- Rope's losses sit where the query matters: relatives precision −.025 against −.009 for novel molecules, and
  retrieval loss .102 against .097.
- `nopair` separates the two causes: losing the pair bias, or the rotations.

**Run only if** `nopair`'s relatives precision is within .01 of base.

## Considered and not proposed

| Idea | Why not |
|---|---|
| Wider deduplicated pool, mass-aware targets, target temperature | Retrieval reshaping lands on relatives; massT was withdrawn on that ground, soft and sharp were rejected ([Rankless night review](rankless-night-review.md)) |
| Per-bit trust, gate or confidence on the prior, prior dropout, a marginal-smoothed prior floor | The prior-recalibration family: `peaks-trust`, `gate-e5` and `confidence-e5` were rejected or level, and the inference-time prior scale was within ±.001 ([Light encoder ideas](light-encoder-ideas.md)) |
| Relatives hidden from the training prior | `peaks-hide` was rejected. Training already has about the validation mix of molecules without relatives |
| Rare weighting, rare-cal, lift or common-first selection | Rejected on novel p̂; selection is not an encoder representation change |
| Bit readout on the mixer output (E2 of [Novel bit misses](novel-bit-misses.md)) | Bracketed by `fusion` (early cross-spectrum attention) and `pool` (late pooling); run it only if `fusion` wins and `pool` does not |
| Formula as a bit-head input | Adds an input; `formula-bits-e5` was worse |
| Removing the mixer | Does not touch the bits; `fusion` removes it anyway |
| Denser grid, subformula tokens, augmentation, deeper encoder | Tried: level or worse ([Encoder night](../../validation/runs/encoder-night.md)) |
| GeMS encoder pretraining, structure-keyed memory | A pretraining stage (backlog) and an external pool (deferred retrieval work); neither is a single-change screen |
