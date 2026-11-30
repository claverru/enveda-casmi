> Part of [Overnight candidates, 2026-11-10](INDEX.md).

## Order

**If the gate wins** (copies from `src`, reference `ft-gate-h`), about 04:30 → 09:30:
1. `ft-veto-h`
2. `ft-teach-h`
3. `ft-prov-h`
4. `ft-nopeak-h`
5. `ft-nosum-h`, if time remains; it ends near 08:40 at 50 min a job.

**If the gate is level** (copies from `fixed` with `--trainer.detection-weight 0`, reference `ft-fixed-h`):
1. `ft-veto-h`
2. `ft-prov-h`
3. `ft-nopeak-h`
4. `ft-nosum-h`
5. `ft-nogate-h`

Notes on both branches:
- Veto goes first in both, because it is the only candidate that brings a new source of information to the false
  tokens.
- If `encoder-screen-msa` passes and `ft-msa-h` is queued, `ft-prov-h` moves behind it. Read the two together: msa
  edits the prior in the encoder, while prov hands the choice of neighbour to the decoder.
- If `ft-bias-h` is accepted, copy every variant from `bias` instead, and drop `ft-nogate-h`.
- `ft-veto-h` composes with the float mask.

Re-validations (`rv-<run>|E/<name>|--checkpoint T/<run>/fold-0/checkpoints/last.ckpt --validation.molecules 2048
--generation.validation-samples 32|scripts.adhoc.validate_checkpoint`) are added in the morning, only for runs
that land between −2 and +3 SE at 503.

## Round 2: encoder bit quality

**Status, 2026-11-10 03:05.** Four variants built on the `fixed` base and CPU-checked. Nothing is queued or launched.
Context: tonight's runs left the decoder side and the gate level, while freezing the encoder cost .019 true mass
and the p̂ the [transfer slope](../../evaluation/metric-transfer.md) predicts. So this round looks only for changes that
raise the fine-tune's bit quality.

The CPU work ran at nice 19 on 4 threads with no GPU. Patch, build and check scripts are in the session scratchpad
`variants2/`: `apply_<name>.py`, `build.py`, `check2.py`, `run.sh`, `compare.py`, `offline_prior.py` and `r2_interf.py`.
Logs are `log-<name>.txt`.

### Short answer

Every run is a fresh fine-tune from `clean-warm-start.pt` with `--trainer.detection-weight 0`, read against
`ft-fixed-h` at 503 molecules, paired. Queue in this order.

| Rank | Run | Change | Evidence | Expected [est.] |
|---|---|---|---|---|
| 1 | `ft-live-h` | The kNN prior's neighbour weights take their gradient from the live query: `scores + (live − live.detach())`. The fingerprint BCE then trains the retrieval space through the prior, next to the Tanimoto distillation. No parameters | `knngrad` (live prior) gained +.016 precision over the rank-loss champion, then `knngrad-distill` replaced the live path with the Tanimoto target. The two were never combined. On the same 8-feature scorer, the bit loss through the prior beat the Tanimoto target ([Screen round 3](../../encoder/screen-round-3.md#why-not-a-learned-re-scorer-of-the-32-the-fpkey-question)): +.0038 against −.0005 novel precision, +.0062 against −.0015 relatives | Novel true mass +.005 to +.015; p̂ +.002 to +.005 |
| 2 | `ft-xscore-h` | A learned cross-modal neighbour score inside the prior: weight ∝ exp(40 · cos + ⟨A q, e_j⟩). q is the detached kNN query, e_j the mean of the detached bit-token embeddings over neighbour j's on-bits, A a 256 × 256 map initialised to zero | [Novel signal](../../encoder/novel-signal.md) signal 1: oracle neighbour weights give +.055 novel S precision. `fpkey` replaced the cosine with cold-start keys and lost; here the cosine stays, the term starts at 0, and e_j uses the pretrained embeddings | Level to +.006 novel true mass |
| 3 | `ft-rescore-h` | The r3b scorer inside the prior: 40 · cos + θ · z-scored features (weighted and unweighted centrality, recurrence across the molecule's spectra, formula Gaussian log-likelihood under the formula head, heteroatom L1, heavy-atom difference), θ initialised to zero | Offline, cross-fitted on 2,008 molecules: novel precision +.0038 ± .0011, rare recall +.019 ± .002, common recall −.0055 ± .0017; relatives precision +.0062 ± .0011 | +.002 to +.004 true mass; p̂ about +.001. Likely below the 503 read |
| 4 | `ft-mixread-h` | A zero-initialised second readout: log-mean-exp of a new LayerNorm and linear head over the detached decoder spectrum tokens (mixer output), added to the bit logits | The candidate "spectrum tokens or mixer in the readout". Detaching keeps BCE out of the mixer, which `ft-nomix` showed the decoder needs. Weak priors against: `formbias` (formula into the readout) was level, and `fusion` lost bits | Level |

Queue lines (`W` = `outputs/experiments/encoder-screen/clean-warm-start.pt`):

```
ft-live-h|outputs/experiments/encoder-screen/live|--paths.decoder-weights outputs/experiments/encoder-screen/clean-warm-start.pt --trainer.detection-weight 0|
ft-xscore-h|outputs/experiments/encoder-screen/xscore|--paths.decoder-weights outputs/experiments/encoder-screen/clean-warm-start.pt --trainer.detection-weight 0|
ft-rescore-h|outputs/experiments/encoder-screen/rescore|--paths.decoder-weights outputs/experiments/encoder-screen/clean-warm-start.pt --trainer.detection-weight 0|
ft-mixread-h|outputs/experiments/encoder-screen/mixread|--paths.decoder-weights outputs/experiments/encoder-screen/clean-warm-start.pt --trainer.detection-weight 0|
```

None of the variants deletes a module, so none needs a new warm start.

### Read and decision rule

The rule is the same for all four. Read the final epoch against `ft-fixed-h` at 503 molecules, paired.
- **Bits lead.** Novel true mass must rise by at least .006 (2 standard errors). Also report recall, rare recall and
  strength AUC.
- **p̂ decides.** Accept at z ≥ 3. Reject at z ≤ −2. Otherwise re-validate at 2,008 × 32 only when the bits clearly
  rose, and pair it with `rv-ft-fixed-h`.

Variant-specific guards:
- `ft-live-h`: watch `train/fingerprint` after each epoch's memory refresh. `knngrad-permol` and `knngrad-live`
  spiked from .029-.031 to .039 there. At init, the BCE's gradient into the peak encoder is about 5 times the head
  path's alone (CPU check: 59.5 against 12.3). Stop the run if `train/fingerprint` stays above .025 for 500 steps
  (`ft-fixed-h` runs at .020-.023), or if epoch-1 `val/retrieval` is more than .005 above `ft-fixed-h`'s .0963 while
  the bits fall.
- `ft-rescore-h`: a rare-for-common swap (rare recall up, common recall down, true mass level) is the pattern that
  did not convert in [Rare recall](../../encoder/rare-recall.md). Read it as level unless true mass rises.
- `ft-xscore-h` and `ft-rescore-h` both re-weight the same 32 neighbours. If both win, a combined run comes next.

### CPU checks

All four variants were checked against `fixed` with the same random batch: 3 molecules × 2 spectra, real
`clean-warm-start.pt` memory. Timing uses an fp32 train step of 16 molecules × 3 spectra; the base encoder takes
0.740 / 0.598 s (two measurements), the denoiser 3.4-3.7 s.

| Variant | Warm-start load (strict=False) | Equal to `fixed` at init (eval) | Gradients | `torch.compile(dynamic=True)` encoder | Encoder CPU time |
|---|---|---|---|---|---|
| `live` | No unexpected keys; missing only the unused detector, as in `fixed` | Exactly equal: values, logits, tokens, formula, graph logits | All finite in bf16. BCE alone reaches the kNN queries (|grad| .71; `fixed`: none) | Matches eager (2.9e-6, 2 batch sizes); train backward finite | 0.750 / 0.613 s (+1-2%) |
| `xscore` | Missing `encoder.predictor.affinity` plus the detector | Exactly equal | `affinity` gets BCE gradient (.146), finite | Matches eager (2.9e-6); backward finite. The first build crashed in the CPU-compiled backward of the 4,096 × 256 embedding matmul. That matmul now runs in a `torch.compiler.disable`d no-grad helper; the gradient path is unchanged | 0.736 / 0.619 s (0-3%) |
| `rescore` | Missing `encoder.predictor.scorer` plus the detector | Exactly equal | `scorer` gets BCE gradient (.027), finite. Features are no-grad and NaN-guarded | Matches eager (2.9e-6); backward finite | 0.749 / 0.623 s (+1-4%) |
| `mixread` | Missing `encoder.predictor.mixed_{norm,head}` plus the detector | Exactly equal: the zero head gives log n − log n = 0 | Head weight and bias get gradient; the norm starts at 0 (zero head), as expected | Matches eager (2.9e-6); backward finite | 0.814 / 0.664 s (+10-11% of the encoder, about 2% of a step) |

**Estimated GPU cost:** each run takes about 40 minutes, like `ft-fixed-h`.
- `live`, `xscore` and `rescore` add under 3% per step.
- `mixread` adds about 3%, and about 0.8 GB of activations at 128 molecules. Peak use has been 7-8 GiB.
- None comes near the 15% flag.

### Candidates closed on local evidence

| Candidate | Verdict | Evidence |
|---|---|---|
| Peak-level readout replacing the pooled linear head | Already in the code | `BitPredictor.logits` takes a log-mean-exp over each spectrum's peak tokens, then the mean over spectra (adopted with `dedup-peaks`). The pooled-precursor head that [Novel truth rate](../../encoder/novel-truth-rate.md) idea 1 describes is gone |
| Stop the graph loss's gradient into the backbone, or reweight BCE against it | Rejected | At equal epochs from the same start, the joint fine-tune's bits equal the encoder-only screen's (`r2_interf.py`, 2,008 molecules). `rv-ft-clean` − `encoder-screen-pre-clean`: true mass +.0002 ± .0011 (novel +.0002 ± .0014), recall +.0057 ± .0014. `rv-ft-nopair` − `encoder-screen-nopair`: true mass +.0023 ± .0011. The decoder's gradient neither costs nor buys bits |
| Higher encoder learning rate | Rejected | `encoderlr-e5` (encoder at 2×) lost .010 precision ([Encoder night](../../../validation/runs/encoder-night.md)). Bits plateau within each run under the cosine decay: the screen's novel true mass is .361 / .363 / .363 at epochs 2-4, and `ft-fixed-h`'s .367 / .371 / .370. They rise again only with a new schedule, which is epochs, not an idea |
| One neighbour softmax per molecule, or spectra weighted by retrieval confidence | Rejected offline | `offline_prior.py` on the `base_nb` arrays (2,008 molecules), with the head term held fixed. The molecule-wide softmax gives novel recall −.0050 ± .0011, precision −.0042 ± .0010 and true mass +.0007 ± .0008 (all molecules: true mass +.0039 ± .0008). Weights exp(40 · top-1 cos) give novel recall −.0030 ± .0012 and true mass +.0040 ± .0010. This is sharpening, not ranking. `knngrad-permol` was also unstable with live scores |
| Per-bit trust in the prior | Closed | `peaks-trust` was rejected (novel p̂ .0164 against .0190, formula top-1 −.016) |
| Formula-conditioned bit prediction | Closed as a readout input | `formbias` (bias from the predicted formula) was level in the screen, and `formula-bits-e5` was worse. The formula now enters only as a neighbour feature in `rescore`, where r3b gave it the largest weight |
| Multi-spectrum pooling (log-mean-exp over spectra, early fusion, mean query, structure centroids) | Closed | `pool` level, `fusion` −.006, `molquery` and `centroid` −.015 to −.019 offline ([Screen round 3](../../encoder/screen-round-3.md)) |
| Rare-bit handling (weighted BCE, focal, lift, rare-cal, common-first) | Closed | Each lost novel p̂ or swapped common for rare hits ([Rare recall](../../encoder/rare-recall.md)). Peaks carry no rare-bit evidence: a bag-of-peaks probe adds +.003 ([Novel signal](../../encoder/novel-signal.md)) |
| Wider fetch (more than 256 rows or 32 neighbours) | Not needed | On `base_nb`, 31.5 of 32 neighbours are valid on average (5th percentile 31.45). The effective neighbour count is 13 |
