# Encoder screen, round 2: next three runs after rope, ppm and fusion

**Status, 2026-11-08.** Screened: `tied` and `sizenorm` rejected; `rope-qk` (conditional on rope) not run, since rope
was rejected. Results in [Encoder-only screen](../../validation/runs/encoder-screen.md).

Read-only research, 2026-11-08. Sources:
- Fold-0 final-epoch rows `outputs/training/encoder-screen-<run>/fold-0/validation/epoch-{0,4}.parquet` for base,
  rope, ppm and fusion, plus `metrics.csv`. The rows are 2,008 molecules, 924 of them novel, paired by structure and
  library.
- Epochs 0 and 1 of `nopair`, which was running at the time of writing.
- Available spectra per molecule and median peak count from the metadata columns of
  `data/prepared/spectra-v2-9f0d26c510ae/spectra.parquet`. No peak arrays were read.
- Code in `src/enveda_casmi/{modeling/{encoder,peaks,bits,memory},training/lightning,data/dataset}.py` and the rope
  variant.
- The earlier ranking in [Next encoder ideas](next-encoder-ideas.md). This note builds on it.

Scratch scripts are `sr2.py` to `sr6.py` in the session scratchpad.

Tags: **[local]** this repository's runs; **[memory]** papers I did not re-read today; **[est.]** my judgement.

Slices: S < 20 atoms, M 20-29, L ≥ 30. Common = training frequency ≥ 5%. Common recall comes from the rows as in
[Next encoder ideas](next-encoder-ideas.md#what-to-read-in-the-screen). Complete = no missed common bit.

## Chosen experiments, ranked

| # | Run | Replaces or removes | Code | Why novel bits | Expected (novel S, screen) [est.] | Risk |
|---|---|---|---|---|---|---|
| 1 | `tied` | `BitPredictor.head` (4,096 × 256 matrix plus bias) is deleted. The readout uses the decoder's pretrained bit embedding | `bits.py` lines 13, 27 and 31, about 5 lines. The run loads `decoder-pass-1.pt` | The readout inherits bit geometry learned from 85.8M structures, so evidence for one environment raises the bits that co-occur with it. This is the coherence relatives get from neighbours | Common recall +.000 to +.015; precision −.005 to +.010 | The widest spread. In the full fine-tune, BCE also moves the decoder's input embedding |
| 2 | `sizenorm` | Two hidden size weightings, the on-bit count and the batch size, become one uniform per-molecule budget | `lightning.py` `losses`, lines 179-181, about 5 lines | Today an L molecule takes about 2-7× the bit gradient of an S molecule. Novel p̂ is about 89% S | S complete +.01 to +.04, S common recall +.005 to +.015; novel L down; aggregate novel about level | A partial shift of per-bit biases, like the rare weighting. The validation fingerprint loss changes scale |
| 3 | `rope-qk` (conditional) | The pair-bias MLP and its dense mask are replaced by rotary q and k. Values are not rotated | The rope variant copy, `RotaryLayer.forward` lines 82 and 87 | Content-chosen exact mass differences in the attention scores, without the mDa phases that rope wrote into token content and the kNN query | Recovers rope's relatives loss; novel S level to +.005 | 24% slower, like rope |

Run 1 and 2 in that order. Run 3 only if `nopair` ends with relatives precision within .01 of base. That was the
earlier doc's rule. The new evidence for it is in [What the four screens taught](#what-the-four-screens-taught).

**Read every screen on novel S.** p̂ lives there, and the aggregate novel numbers are dominated by M and L.

Paired standard errors on the 316 novel S molecules [local, from the three finished screens]:

| Metric | Paired SE |
|---|---|
| Precision | ±.0015-.003 |
| Common recall | ±.0035-.005 |
| True mass | ±.002-.006 |
| Complete share | ±.017-.024 |

Pass bars, any one of them, in addition to those of [Next encoder ideas](next-encoder-ideas.md#what-to-read-in-the-screen):
- novel S common recall ≥ .916 (base .906);
- novel S complete ≥ .49 (base .443);
- novel S precision ≥ .268 (base .2615), with novel S common recall not below .903.

## What the four screens taught

Novel S paired against base (Δ ± SE) [local]:

| Run | Novel S precision ↑ | Novel S common recall ↑ | Novel S complete ↑ | Novel L common bits missed ↓ | Relatives precision ↑ | Val retrieval ↓ (ep 0 / 4) | Train fingerprint ↓ (ep 0 / 4) |
|---|---|---|---|---|---|---|---|
| base | .2615 | .906 | .443 | 5.04 | .587 | .1021 / .0973 | .0416 / .0241 |
| rope | +.0040 ± .0031 | +.0064 ± .0050 | −.009 ± .024 | +.33 ± .24 | −.025 | .1047 / .1015 | .0393 / .0262 |
| ppm | +.0005 ± .0015 | −.0003 ± .0034 | .000 ± .017 | +.12 ± .14 | −.002 | .1028 / .0973 | .0416 / .0241 |
| fusion | +.0014 ± .0022 | +.0013 ± .0044 | +.009 ± .022 | +.44 ± .17 | −.010 | .0989 / **.0856** | .0420 / .0252 |

1. **No input- or attention-side change moved novel S.**
   - All three runs are within about 1.3 SE on every novel S metric.
   - Their losses sit in relatives and novel L, where p̂ is already high (relatives) or zero (novel L).
   - Together with the earlier level runs (dense grid, subformula tokens, augmentation, a deeper encoder, DreaMS), the
     trunk's input side is not what limits novel S. The remaining levers are the readout and the loss: run 1 and
     run 2.
2. **Base is bound by capacity or optimisation, not by overfitting.**
   - The training fingerprint loss is .0241 against .0252 on validation at epoch 4. It is flat from epoch 3, and
     novel precision only moves from .3506 to .3509.
   - The gradient budget therefore decides what gets learned, which is the premise of run 2.
3. **Rope learns faster, then underfits.**
   - It was ahead at epoch 0 on every slice (+.02 precision; training loss .0393 against .0416).
   - It ended with a higher training loss (.0262 against .0241) and a worse retrieval loss from epoch 0 on.
   - The value rotation is the likely cost, not the loss of the pair bias. At epoch 1, `nopair` is level on novel
     molecules (.3352 against .3343) and −.006 on relatives, against −.020 for rope. Final `nopair` numbers decide
     run 3.
4. **Fusion improved retrieval but lost bits, so its readout cost more than its query gained.**
   - The fused query cut the validation retrieval loss by 12% (.0973 to .0856), the largest retrieval change seen.
   - Bits still fell, most on molecules with many spectra: novel common bits missed +.29 for 4-8 available spectra,
     against −.02 for single-spectrum molecules.
   - Fusion's readout is one log-mean-exp over all of a molecule's tokens, which is a mixture across spectra.
   - **Prediction for `pool`** (log-mean-exp across spectra): common recall falls on multi-spectrum molecules.
     Today's mean of logits is a product of experts, and that suits common bits, which show in most spectra.
5. **ppm is level.** High-frequency phase noise does not limit fold 0. Its timsTOF value remains untested by fold 0.
6. **Common bits are already scarce in the slice that matters.**
   - Novel S has 13.2 common bits. 140 of the 316 molecules miss none, 72 miss one, and 104 miss two or more.
   - Formula-correct novel S molecules are complete in .467 of cases, against .207 for the 29 with a wrong formula.
   - Single-spectrum novel molecules have the lowest common recall: .849, against .888 with 9+ available spectra.
     The model sees a geometric(.25) subset of the available spectra, which validation seeds by group.

## 1. `tied`: the pretrained bit embedding as the readout

**Hypothesis.**
- The decoder's bit embedding `encoder.predictor.embedding` was pretrained on 85.8M structures (`pretrain-full-d512`)
  to turn bit sets into graphs. Bits that describe related environments should sit close together in it.
- Scoring peaks against these rows ties each bit's readout to the bits it co-occurs with. A fragment that supports
  "aromatic C bonded to O" then lifts methoxy and aryl-ether bits together.
- Novel molecules lack exactly this joint lift, because relatives get it from their neighbours' fingerprints.

**Replaces** the free 4,096 × 256 readout matrix, and its interference between unrelated bits, with one shared
embedding. In the full fine-tune the same matrix serves as both the encoder's readout and the decoder's input, so one
component does two jobs.

**Code** (`modeling/bits.py`):

| Line | Today | Change |
|---|---|---|
| 13 | `self.head = nn.Linear(dim, bits)` | Replace with `self.bias = nn.Parameter(torch.zeros(bits))`, plus a constant `self.scale = dim ** -0.5` |
| 27 | `self.norm(peaks.to(self.head.weight.dtype))` | `self.norm(peaks.to(self.embedding.weight.dtype))` |
| 31 | `self.head(normed).float()` | `F.linear(normed, self.embedding.weight * self.scale, self.bias).float()` |

- **Screen command:** add `--paths.decoder-weights outputs/training/pretrain-full-d512/decoder-pass-1.pt`. It loads
  only the `denoiser.`, `encoder.predictor.embedding.` and `encoder.predictor.strength.` prefixes
  (`training/pretraining.py`). In encoder-only mode the denoiser and the strength term go unused, so the only effect
  is the embedding.
- **Temperature:** the existing LayerNorm gain sets it.
- **Before launch:** print the RMS of the loaded rows. If it is far from 1, fold 1/RMS into the constant scale so the
  initial logits have unit spread.

**Why novel bits.**
- The bit head is the only path for novel bits beyond the prior: noknn cost .033 novel precision, and the head on top
  of the prior added only .004-.008 ([Head simplification](head-simplification.md)).
- Point 1 above leaves the readout as the untested side.
- Novel S misses are confident, not borderline. A missed common bit ranks below about 47 false tokens, so moving it
  needs shared evidence, not a margin.

**Expected and risk.** The widest spread of the three [est.].
- In the screen, `tied` is the same as initialising the head from the pretrained embedding.
- Tying and initialising only differ in the full fine-tune, where the BCE also moves the decoder's input embedding.
  Shared-feature merges have cost about 6 molecules before (onepool and gate-query,
  [Rankless night review](rankless-night-review.md)).
- If the screen passes but the full fine-tune loses validity or p̂, keep the initialisation and untie.
- The Kaggle CPU pre-check in [Next encoder ideas](next-encoder-ideas.md#2-tied-the-pretrained-bit-embedding-as-the-readout)
  still applies: Spearman correlation between embedding cosine and bit PMI. Skip the run if it is near 0.

**Evidence.**
- Local:
  - The prior-free OR-fold heads, the only earlier mechanism that shared signal across bits, gave the largest
    novel-only gain of the encoder night (novel .328 to .338). It was within run noise, so it shows a direction
    only.
  - Adding more free prior-free heads hurt (fold4096, foldweight). Tying adds no head.
- Literature [memory]:
  - Output and input embedding tying helps rare tokens most in language models (Press and Wolf 2017; Inan et al.
    2017).
  - ML-GCN (Chen et al., CVPR 2019) builds multi-label classifier weights from label embeddings propagated over the
    co-occurrence graph.
  - Label-feature classifiers (DECAF and SiameseXML, 2021) lift tail labels in extreme multi-label classification.
  - Among MS/MS fingerprint models, MIST, IDSL_MINT and DiffMS's encoder all read out with a free linear layer.
    IDSL_MINT adds only label smoothing ([PMC10797927](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10797927/)), so
    tying a pretrained label embedding is untested in this field.

## 2. `sizenorm`: one bit-gradient budget per molecule

**Hypothesis.** Two hidden weightings set how much bit gradient each molecule gets. Both favour large molecules.

| Weighting | Mechanism | Size of the effect [local] |
|---|---|---|
| On-bits | The mean BCE gradient of a molecule scales with its on-bits times (1 − true mass) | Novel L 60.8 on-bits, novel S 27.6; true mass .33 for both, so about 2.2× |
| Batch size | `SizeBatchSampler` caps a batch at 150,000 / atoms², and every step's loss is a batch mean | Molecules of 40-59 atoms come in batches of about 62, those of 60+ atoms in batches of about 35: ×2.0 and ×3.7 per molecule against molecules under 35 atoms (batch 128) |

- Small molecules are 12.7% of training structures (median 23 atoms), yet they carry about 89% of novel p̂.
- Point 2 above (base is capacity-bound) means this allocation decides what the trunk learns.

**Correction to `molnorm`** ([Next encoder ideas](next-encoder-ideas.md#4-molnorm-per-molecule-normalised-bit-loss)):
- Its weights were normalised by the batch mean of 1/on-bits.
- Batches are sorted by atom count within pools of 50 batches (`SizeBatchSampler.batches`), so a batch spans only one
  or two atom counts. The within-batch weights are therefore close to equal.
- As written, `molnorm` is nearly a no-op, and it leaves the batch-size effect in place.
- `sizenorm` replaces it with fixed normalisers.

**Code** (`training/lightning.py`, `MoleculeModule.losses`, lines 179-181):

```python
targets = batch["fingerprints"]
per_molecule = F.binary_cross_entropy_with_logits(
    model.predict_fingerprint(tokens).float(), targets, reduction="none"
).mean(dim=1)
weights = model.encoder.memory.marginal().sum() / targets.sum(dim=1).clamp(min=1)
fingerprint = (per_molecule * weights).sum() / self.config.trainer.batch_size
```

- `marginal().sum()` is the mean on-bit count of the training structures, so no new constant is needed. A typical M
  molecule in a full batch keeps weight about 1.
- Each molecule contributes the same total bit gradient whatever its size and its batch.
- The formula and retrieval losses are unchanged.
- Compare bit metrics only: `val/fingerprint` changes scale.

**Why novel bits.**
- A missed common bit costs ×.61 on novel S, against ×.94 on relatives ([Novel bit misses](novel-bit-misses.md)).
- Novel L p̂ is 0 in every run and is decoder-bound: true bits alone give 12% found.
- Moving budget from L to S therefore moves it toward the only slice that converts.
- Unlike the rare weighting, it keeps the positive-to-negative balance within each molecule, so strengths should not
  inflate.

**Expected and risk.** [est.]
- Novel S complete +.01 to +.04 and common recall +.005 to +.015.
- Novel L and relatives L down, with the aggregate novel precision about level.
- A partial shift of the per-bit biases toward small-molecule frequencies, as the rare weighting showed for its own
  shift ([Rare-bit recall](rare-recall.md)).
- Watch `mass_ratio` on L: it should fall below 1 without false strength rising on S.

**Evidence.**
- Local: the sampler and batch arithmetic above. Rows: novel S common recall .906 and complete .443, against relatives
  S .969 and .749.
- Literature [memory]:
  - The same issue is known as length normalisation in sequence models. Token-mean and sequence-sum losses tilt
    training toward long or short sequences, and per-sequence normalisation is the standard fix in speech and
    translation.
  - Instance reweighting toward the deployment distribution is the importance-weighting form of the same argument.

## 3. `rope-qk`: rotary scores without rotated values (conditional)

**Hypothesis.**
- Rope's content-chosen exact differences gave the fastest start of any variant.
- Rotating values at wavelengths down to 10 mDa put phases into the token content. At 500 Da and 5 ppm the 10 mDa
  phase is off by a quarter turn, so the content became noisy across spectra and in the kNN query.
- Standard RoPE, which rotates q and k only, keeps the difference in the scores and the content clean.

**Replaces** the pair bias, as rope does, but rotates two tensors instead of four.

**Code**: a copy of `outputs/experiments/encoder-screen/rope/enveda_casmi/modeling/peaks.py`, `RotaryLayer.forward`.
- Line 82: pass `values` instead of `rotate(values, cos, sin)`.
- Line 87: drop `rotate(attended, cos, -sin)` and keep `attended.transpose(1, 2).reshape(rows, length, dim)`.

**Why novel bits.**
- Rope was the only screen positive on novel S: precision +.0040 ± .0031, common recall +.0064 ± .0050. Both are
  about 1.3 SE, so this is weak.
- Its losses sat where the query and the content matter: relatives −.025 and retrieval +.004.

**Evidence.**
- Local: rope's underfitting signature in point 3 above, and `nopair` at epoch 1.
- Literature [memory]: RoFormer (Su et al. 2021) rotates q and k only. Value rotation (VO-RoPE) is a non-standard
  extension without published gains on sets.

**Go rule.** Run only if final `nopair` relatives precision is within .01 of base (.587). If `nopair` loses more
than that, the pair bias carries information that rope-qk would also drop.

## Considered, not chosen

| Idea | Why not |
|---|---|
| `molnorm` as written | Nearly a no-op under size-sorted batches; replaced by `sizenorm` |
| Learned per-bit pooling temperature in the log-mean-exp | Equivalent to a per-bit output scale on the readout against the prior, that is the per-bit trust family (`peaks-trust` rejected) |
| kNN query from the mixer or the fused tokens | Fusion's 12% retrieval gain is tempting, but it is retrieval-side, whose gains land on relatives. First log `val/prior_precision` (top 64 of the prior alone; [Head simplification](head-simplification.md)) to learn whether fusion's query gave a better prior |
| Bit readout on the mixer output (E2 of [Novel bit misses](novel-bit-misses.md)) | It uses the same molecule-level log-mean-exp that cost fusion its bits |
| Attention-MIL pooling over spectra (Ilse et al. 2018) | The learned form of `pool`; wait for `pool`. Fusion predicts that mixture pooling costs common bits |
| Softmax over bits (Mahajan et al. 2018 multi-label softmax) | A listwise ranking of bits within the molecule, ruled out by the no-rank-loss rule |
| Asymmetric loss, focal loss, logit adjustment | The rare-weighting family. Focal2 inflated probabilities (Σp/on-bits 6.5); peaks-rare and rare-cal lost novel p̂ |
| Peak-level fragment supervision (MIST's MAGMa targets) | The strongest literature mechanism for fragment evidence, but it adds a loss and an annotation pipeline |
| Head for common bits only, rare bits from the prior | The mirror of `peaks-common` (common-first tokens), which lost novel p̂ (.0141 against .0190) |
| Per-layer pair bias or more peak-encoder heads | Read `nopair` and `signed` first. `nopair` is level on novel molecules at epoch 1, so the pair channel's current form adds little |
| Dropping the neutral-loss features | They name the missed groups directly (CH₃OH, NH₃, HCN), and rope's follow-up removal assumed rotary attention |
| Wider encoder (dim 384 or 512) | With dim ≠ 256 the memory query becomes a frozen random projection (`memory.py`), so it is not one change |
| EMA weights or a momentum encoder for memory keys | Adds a model copy and is retrieval-side |
| Prior smoothing, clamp or sharpness changes | The closed prior-recalibration family ([Next encoder ideas](next-encoder-ideas.md#considered-and-not-proposed)) |

## Sources

- Screen rows and metrics: `outputs/training/encoder-screen-{base,rope,ppm,fusion,nopair}/fold-0/`.
- Sampler: `src/enveda_casmi/data/dataset.py` (`SizeBatchSampler`, `MAX_BATCH_PAIRS = 150_000`, `BATCHES_PER_POOL =
  50`, `SET_SIZE_SUCCESS = .25`).
- IDSL_MINT, spectrum-to-fingerprint transformer: [PMC10797927](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10797927/).
- Test-time tuned spectrum-to-structure model (2025): [arXiv 2510.23746](https://arxiv.org/html/2510.23746v2).
- [memory]: Press and Wolf 2017; Inan et al. 2017; Chen et al. 2019 (ML-GCN); Dahiya et al. 2021 (DECAF, SiameseXML);
  Su et al. 2021 (RoFormer); Ilse et al. 2018; Mahajan et al. 2018; Goldman et al. 2023 (MIST).
