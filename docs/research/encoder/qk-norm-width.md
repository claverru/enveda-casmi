# QK normalisation at width 512: why the fine-tune screen fell behind

**Status, 2026-11-10.** Diagnosis from checkpoints on disk (CPU, 4 threads, no training). Nothing here is built or
queued. It follows the entries "Width collapse diagnosed" and "Width with QK normalisation" in
[encoder pretraining](../../validation/runs/encoder-pretraining.md) and the gate log in
[overnight 2026-11-10](../../validation/runs/width-512-night.md).

Tags: **[local]** measured for this note; **[est.]** estimate or judgement; **[hyp.]** hypothesis an experiment tests.
Scripts: `outputs/analysis/qk-norm-width/` (`cpu_stats.py` attention statistics, inference interventions and
head-only formula ranking; `probe.py` linear probe; `smooth.py` residual-stream statistics; `gains.py` weights).
Runs compared: `encoder-screen-pre-wide512-qk-cool` (512, QK norm; "QK") and `encoder-screen-pre-wsd-cool1`
(3 × 256; "256"), final checkpoints, fold-0 validation (2,008 molecules; first 1,024 for the interventions).

## Answer

1. **The deficit is real and sits in the encoder, not in the bank.** Formula top-1 from the head alone (no neighbour
   votes): 256 .920, QK .848, paired −.072 ± .007 (novel −.067 ± .011). It grows with the number of isobaric
   candidates: −.20 above 700 Da, about 0 at ≤ 10 candidates.
2. **It is not lost sharpness.** The 256 checkpoint keeps its formula top-1 when its layer-0 logits are capped at 5,
   when layer-0 attention is made uniform, and when q and k are stripped of their magnitudes in every layer. The QK
   gains moved in fine-tuning only by weight decay, so nothing pushed for sharper attention. A higher temperature, a
   cap at 50 or `qkcos` (bound 20) therefore address a constraint that does not bind.
3. **What differs is the solution the QK run reached**: a weak per-token path, heavy reliance on layer-2 and
   mixing-layer attention, and an unnormalised mixing layer that turned into a sharp pointer (max logit 129). The
   pretrained QK encoder is as good a formula representation as the others (linear probe tie), so the damage happens
   in fine-tuning. Whether QK normalisation or width 512 causes it cannot be separated on disk; the only evidence
   for QK is that two unnormalised 512 screens matched the 256 formula loss until they collapsed.
4. **Recommended fix: bound the logits by clipping q and k norms instead of normalising them** (identity in the
   normal range, no parameters, `varlen_attn` kept). Smallest decisive run: a 30-minute screen from the existing
   unnormalised `pre-wide512-cool` encoder with the clip, no re-pretraining ([job lines](#smallest-decisive-experiment)).

## Verified facts [local]

### Where formula top-1 is lost

`formula_top1` in the validation rows is not head-only: `encoder_rows` passes the bank's `formula_votes` to
`ranked_formulas`. Re-ranking with `votes=None` on CPU:

| Formula top-1 ↑ | 256 | QK 512 | paired |
|---|---|---|---|
| with votes, all 2,008 (validation rows) | .930 | .877 | −.053 ± .006 |
| head only, all 2,008 | .920 | .848 | −.072 ± .007 |
| head only, novel (924) | .894 | .827 | −.067 ± .011 |

The votes recover part of the gap; the 512-wide bank is not the cause. Validation formula loss (head only) ends at
.0034 against .0016 and is flat over epochs 2-4 (.0034, .0037, .0034), so the QK run is stuck, not slow.

| Head-only top-1 ↑ by neutral mass | n | 256 | QK | Δ | median candidates |
|---|---|---|---|---|---|
| ≤ 200 | 176 | .977 | .960 | −.017 | 4 |
| 200-300 | 475 | .968 | .918 | −.051 | 23 |
| 300-400 | 616 | .940 | .878 | −.062 | 111 |
| 400-500 | 370 | .897 | .830 | −.068 | 415 |
| 500-700 | 216 | .806 | .694 | −.111 | 1,184 |
| > 700 | 155 | .839 | .639 | −.200 | 15,220 |

- By candidate count: ≤ 10 candidates −.01 to +.01; 10-100 −.03 to −.04; > 100 −.119 (n = 1,015).
- By adduct id: 0 −.056 (n = 1,481), 6 −.137 (284), 4 −.179 (78); these carry more candidates. Number of spectra,
  peak count, library and nearest similarity show no pattern (−.05 to −.10 everywhere).
- 176 molecules are lost by QK only, 31 by 256 only. The wrong top formulas are isobaric swaps: H−4 C+1 N+4 O−4
  (1.3 mDa, 22 cases), H+1 C−3 O+1 F+1 (14), H−5 C+2 N+2 O−1 P−1 (13). The QK head is also less certain: predicted
  standard deviation for H .90 against .28 (in units of 10 atoms).

### Attention statistics (2 validation batches, fp32)

| Layer | run | max logit | row logit std | gap p99 | entropy | rows > .99 |
|---|---|---|---|---|---|---|
| peaks 0 | 256 | 909 | 19.1 | 374 | .61 | .135 |
| peaks 0 | QK | 36 | 1.06 | 5.6 | .88 | .000 |
| peaks 1 | 256 | 11.5 | 1.27 | 7.0 | .78 | .001 |
| peaks 1 | QK | 13.6 | 1.54 | 7.3 | .73 | .001 |
| peaks 2 | 256 | 13.9 | 1.49 | 7.7 | .71 | .000 |
| peaks 2 | QK | 10.6 | 1.54 | 8.1 | .68 | .002 |
| mixing | 256 | 17.4 | 0.89 | 10.2 | .84 | .000 |
| mixing | QK | 129 | 2.89 | 45.9 | .68 | .049 |

Gap = top logit minus the row mean. Only layer 0 differs inside the peak encoder: at 256 three of its eight heads
are near one-hot (entropy .08, .14, .32); with QK norm it is diffuse. Layers 1-2 have the same logit spread in both
runs. The mixing layer, which has no QK norm, became sharp in the QK run (precursor-row entropy .20 against .57).

### Learned QK LayerNorm parameters

| Layer | query gain | key gain | query bias rms | key bias rms |
|---|---|---|---|---|
| 0 | .84 | .72 | .29 | 3.00 |
| 1 | 1.13 | 1.15 | .25 | .55 |
| 2 | .98 | 1.01 | .26 | .52 |

- The gains did not grow, so the logit ceiling `sqrt(64) × gain_q × gain_k` stayed near 5 (layer 0), 10 and 8.
- From pretraining to the end of the screen every gain fell by 2-4% (.877 → .843, 1.154 → 1.125, 1.004 → .981).
  Weight decay alone predicts 2.7%. There was no gradient pressure towards sharper attention.
- The `LayerNorm(head_dim)` is shared by the eight heads of a layer, so it is not a per-head temperature.
- The key bias is softmax-invariant (`q·b` is constant over keys). In layer 0 it is four times the content norm and
  adds a common offset of up to about ±30 to the logits. Rounding q, k and logits to bf16 in layer 0 did not change
  the head (.918), so this is waste, not the cause.

### Inference interventions (head-only top-1 on the first 1,024 molecules)

| Intervention | 256 | QK |
|---|---|---|
| none | .959 | .918 |
| layer-0 logits tanh-capped at 5, 10, 20, 50, 100, 300 | .962, .962, .962, .961, .959, .959 | |
| layer-0 attention uniform | .961 | .920 |
| layer-1 attention uniform | .945 | .913 |
| layer-2 attention uniform | .945 | .866 |
| all three peak layers uniform | .928 | .804 |
| mixing attention uniform | .933 | .897 |
| q and k rescaled to the head's mean norm, layers 0, 1, 2, all three | .962, .962, .961, .960 | |
| q and k norms clipped to a logit bound of 20, all peak layers | .961 | |
| mixing logits capped at 10 | | .918 |

- The 256 formula head does not use layer-0 attention at all, and nothing it uses needs logits above 5 or the q/k
  magnitudes. Its function is expressible under QK normalisation.
- At 256 the formula head is mostly a per-token computation (−.031 with no peak attention). The QK run depends on
  attention far more (−.114) and still ends where the 256 run ends without any peak attention (.918 against .928).

### Pretrained encoders

Linear probe (ridge on the mean-pooled peak tokens of the pretrained encoder, 5-fold over the 2,008 validation
molecules, best λ, candidates ranked as in `ranked_formulas` without votes; standard error about .010):

| Probe top-1 ↑ | constant | `pre-wsd-cool1` (256) | `pre-wide512-cool` | `pre-wide512-qk-cool` |
|---|---|---|---|---|
| mean-pooled tokens | .567 | .690 | .692 | .685 |
| precursor token | | .672 | .675 | .661 |

Residual stream after each peak layer (2 batches):

| | token norm after layer 0, 1, 2 | attention update / token, layers 0, 1, 2 | feed-forward update / token |
|---|---|---|---|
| `pre-wsd-cool1` (256) | 50, 56, 60 | .27, .41, .52 | 2.64, .58, .59 |
| `pre-wide512-cool` | 78, 89, 171 | 1.33, .54, .67 | .67, .46, 1.55 |
| `pre-wide512-qk-cool` | 230, 222, 237 | .56, .21, .31 | 7.20, .11, .29 |
| 256 screen, final | 33, 45, 57 | .35, .45, .68 | 1.43, .86, .61 |
| QK screen, final | 89, 115, 147 | .28, .52, .83 | 2.21, .48, .38 |

The QK-pretrained encoder is dominated by the layer-0 feed-forward write; layers 1-2 change the stream by 11-31%,
two to four times less than in the other encoders. No rank collapse (effective rank 60-120 at 512, 30-90 at 256).

The unnormalised `pre-wide512-cool` in fp32: layer-0 q and k norms have medians 2,384 and 1,641 per head, 99.8% of
rows are one-hot, and the targets are other peaks (self 4%, precursor 12%). The earlier GPU figure was 28% under
bf16; the difference was not investigated. Clipping these q and k to a logit bound of 20 makes layer 0 exactly
uniform, because both are dominated by a common direction. Layer 1 of that encoder reaches a logit of 272.

### Training curves (300-step means of the training formula loss)

| Steps | 256 | 512 | 512 at 2e-4 | QK 512 |
|---|---|---|---|---|
| 600-900 | .0065 | .0067 | .0064 | .0070 |
| 900-1,200 | .0057 | .0046 | .0043 | .0073 |
| 1,200-1,500 | .0040 | .0043 | .0051 | .0081 |
| 1,800-2,100 | .0036 | .0039 | .0072 (collapsing) | .0082 |
| 2,400-2,700 | .0036 | collapsed | collapsed | .0082 |
| 6,000-6,300 | .0015 | | | .0030 |
| 10,500-10,800 | .0012 | | | .0028 |

All unnormalised runs, at either width or learning rate, drop from .007 to about .004 between steps 900 and 1,500.
The QK run does not; it plateaus at .008 through the peak of the warm-up (step 2,274) and improves only afterwards.

## Estimates [est.]

- **QK normalisation as a constraint is cleared**; QK normalisation as a training condition is the main suspect,
  on the strength of the two unnormalised 512 curves above. That is thin: those runs lasted under 2,100 steps, and
  the QK run also changed the bank width. Width 512 as the cause is not excluded.
- The stability evidence for QK norm is one run. Four of five unnormalised 512 screens collapsed, so one survivor
  has a 20% chance under no effect.
- Bits (novel precision −.0057, true mass −.0076, rare recall −.0136) were not analysed: the bit prior needs the
  bank on the GPU. The same encoder feeds them, so the same cause is the default reading.

## Hypotheses [hyp.]

- **H1, pretrained geometry.** QK pretraining leaves a stream three times larger with layers 1-2 near identity.
  Fine-tuning steps of the usual size then move those layers too slowly for the per-token formula features to form
  in the window where the other runs form them (steps 900-1,500), and the fresh, unnormalised mixing layer takes
  over with pointer attention. Fits the plateau, the attention reliance and the mixing-layer statistics.
- **H2, normalised q/k in layers 1-2 slow the learning of new attention patterns** even though the end state is
  expressible. Not testable from checkpoints.
- **H3, width.** 512 at a 4e-4 peak fine-tunes the formula head worse regardless of QK norm, and the unnormalised
  runs collapsed before showing it.

## Fixes, ranked

| # | Fix | Expected effect | Cost | Risk | Re-pretraining |
|---|---|---|---|---|---|
| 1 | **Norm clip**: scale q and k down only when their norm exceeds `sqrt(B × sqrt(head_dim))`, B = 50, in every peak layer; replaces the QK LayerNorms | Bounds logits at ±50; layers 1-2 and the residual geometry stay those of the unnormalised recipe that tracked 256 | 8 lines in `attention.py`, no parameters, fused path kept | Stability unproven at this bound | No for the first test, yes (95 min) to adopt |
| 2 | QK norm on layer 0 only (`nn.Identity` for layers ≥ 1, key norm without bias) | Layer 0 is the only layer that blows up and its attention is irrelevant to formula; layers 1-2 unconstrained | 3 lines in the `qknorm` copy | The H1 geometry may come from layer 0 alone | Yes |
| 3 | Existing QK encoder at a 2e-4 peak | Tests whether the plateau is the learning rate | No code, 30 min | Diagnostic only; the unnormalised 512 was not rate-sensitive | No |
| 4 | QK norm at 256 (block 9, already planned) | Separates QK from width | Planned | None | Yes (256 pass) |
| 5 | tanh soft cap through `torch.nn.attention.flex_attention` (`score_mod`) | Same as 1 in effect | Needs compilation and a block mask per packed batch; speed against `varlen_attn` not measured (no GPU allowed here) | New kernel in the hot path | Yes |
| 6 | Learnable per-head temperature initialised high, or `qkcos` (bound 20) | Low: the gains never moved and a cap at 5 costs the 256 head nothing | Small | Spends 95 min on a non-binding constraint | Yes |
| 7 | Lower GeMS rate or weight decay on q/k only; excluding the precursor | Low: shrinks the symptom without a bound; no evidence the precursor row matters (uniform layer 0 is free) | Small | Collapse can return | Yes |

Fix 1 is preferred over fix 2 because it is one rule for all layers, leaves in-range attention untouched, can be
tested without re-pretraining, and also guards layer 1 (logit 272 in the unnormalised 512 encoder).

## Smallest decisive experiment

Code copy `outputs/experiments/encoder-screen/qkclip`, taken from the current `src/enveda_casmi` (512-wide bank).
The only change, in `modeling/attention.py` (`import math`, a constant, a helper, and two calls in
`packed_attention`):

```python
LOGIT_BOUND = 50.0


def clipped(values: torch.Tensor) -> torch.Tensor:
    limit = (LOGIT_BOUND * math.sqrt(values.shape[-1])) ** 0.5
    norms = values.float().norm(dim=-1, keepdim=True)
    return values * (limit / norms).clamp(max=1.0).to(values.dtype)
```

```python
    queries, keys, values = projected.view(total, 3, attention.num_heads, -1).unbind(1)
    parts = (clipped(queries), clipped(keys), values)
```

No parameters are added, so the unnormalised encoders load unchanged. At 512 the limit is a norm of 20: in
`pre-wide512-cool` it clips all of layer 0 (which starts uniform), a few percent of layer 1 (99th-percentile norms
44 for q, 32 for k) and almost nothing in layer 2 (largest norm 20.1). At 256 the limit is 16.8 and layers 1-2 are untouched (largest norm 12).

Stage 1, 30 min, no pretraining:

```
encoder-screen-pre-wide512-cool-clip|outputs/experiments/encoder-screen/qkclip|--model.dim 512 --trainer.encoder-only --validation.molecules 2048 --paths.encoder-weights outputs/training/pre-wide512-cool/encoder.pt
```

Read against `encoder-screen-pre-wsd-cool1`:

- **Pass:** no collapse past step 2,300, training formula loss at or below .005 in steps 1,200-1,800 (256: .0040,
  .0050; QK: .0081, .0084), and final novel formula top-1 within two standard errors of .903. Then the bound gives
  the stability, the QK LayerNorm or its pretraining caused the deficit, and stage 2 is worth its 95 minutes.
- **Stable, formula still near .84:** width 512 or the uniform start of layer 0 costs the formula head; read block 9
  before spending more on 512.
- **Collapse:** bounded layer-0 logits do not prevent it, so the layer-0 explanation of the collapse is wrong.

Stage 2, only on a pass (57 + 6 + 30 min):

```
pre-wide512-clip|outputs/experiments/encoder-screen/qkclip|--model.dim 512 --encoder-pretraining.epochs 1 --encoder-pretraining.pass-decay 1.0|scripts.pipeline.pretrain_encoder
pre-wide512-clip-cool|outputs/experiments/encoder-screen/qkclip|--model.dim 512 --cooldown-from outputs/training/pre-wide512-clip/checkpoints/pass-1.ckpt --cooldown-steps 8192 --cooldown-rate 0.0004|scripts.pipeline.pretrain_encoder
encoder-screen-pre-wide512-clip-cool|outputs/experiments/encoder-screen/qkclip|--model.dim 512 --trainer.encoder-only --validation.molecules 2048 --paths.encoder-weights outputs/training/pre-wide512-clip-cool/encoder.pt
```

## Side findings

- If the QK LayerNorm is kept anywhere, build the key norm with `bias=False`.
- The mixing layer has no bound in any variant and reached a logit of 129 in the QK run; include it in the
  attention statistics of the 512 fine-tune.
