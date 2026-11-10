# Overnight candidates, 2026-11-10 (fine-tuning front)

**Status, 2026-11-09 23:40.** These are proposals only: nothing was built, queued or launched. CPU checks ran at nice
19 on 4 threads and used only arrays already on disk. Scratch scripts `prov.py`, `count.py`, `agree.py` and
`reweight.py` are in the session scratchpad.

Context: [Encoder pretraining, overnight 2026-11-09/10](../../ongoing/encoder-pretraining.md#overnight-2026-11-0910-bit-token-gate-on-the-clean-split-fine-tuning-front),
[False strength](../encoder/false-strength.md) and [Code and direction review](2026-11-09-code-and-direction.md).

The proposals start once the current queue (`ft-free-h`, `ft-frozen-h`, `ft-bias-h`, `encoder-screen-msa` and,
if its screen passes, `ft-msa-h`) has drained, at about 04:00-04:45. That leaves room for 5-6 fine-tunes before
09:30.

## Short answer

| Rank | Run | Change | Kind | Information it adds |
|---|---|---|---|---|
| 1 | `ft-veto-h` | Each denoiser layer lets the 64 bit tokens attend to the current graph's nodes. A zero-initialised log-sigmoid bias per token then down-weights that token in the layer's cross-attention | Decoder use of tokens | Whether the noisy graph contains the bit's environment. No detector on the encoder side has this |
| 2 | `ft-prov-h` | Each bit token gets a zero-initialised code saying which of the molecule's top 8 training neighbours have the bit | Neighbour use | Which tokens come from the same neighbour, which per-token re-scorers cannot use |
| 3 | `ft-nopeak-h` | The decoder cross-attends to the bit tokens only. The spectrum tokens still feed the formula head and the detector | Removal | None. It tests a conditioning path the pretrained decoder never had |
| 4 | `ft-nosum-h` | Delete `condition(tokens.summary())` from the denoiser's globals | Removal | None. It removes the one path where every false token enters with no query and no gate |
| 5 | `ft-teach-h` | The teacher fade acts on the gate, not the strengths (already specified in [the review](2026-11-09-code-and-direction.md#tonight-fine-tuning-front-the-bit-token-interface)) | Replacement | Only if the gate wins |
| 6 | `ft-nogate-h` | Remove the gate entirely: no detector, no slope or centre, tokens = embedding + strength | Removal | Only if the gate is level |

### Measured tonight and closed (no run proposed)

**Token count 64.** On `encoder-screen-base`'s 2,008 molecules:
- The 64 hold 30.6 true bits out of 45.2. Rank 64 sits at a median p of .107.
- Ranks 65-128 hold 4.7 true bits per molecule, but only 0.91 true against 1.32 false at p ≥ .2, the operating
  point of the learned gate.
- A wider K buys almost nothing. A narrower K is a cruder version of the gate.

**A per-molecule count cut.** This keeps the top round(Σp) tokens, using Σp ≈ on-bits (correlation .90).
- It drops .524 of false tokens and .087 of true ones.
- A single global threshold on p (.198) drops .523 of false and .079 of true.
- So the calibrated count adds no information. It is the gate again, and `ft-bias-h` already tests padding.

**Re-weighting the kNN prior by spectrum agreement.** Each neighbour's weight is multiplied by
exp(β · its mean spectrum term over its on-bits), using top-16 neighbours per molecule, cross-checked on two halves.
- On novel molecules, true mass rises from .351 to .359 at β 4-8, but precision falls from .355 to .337-.349.
- It double-counts the spectrum term. Not worth a slot.

**Per-sample Bernoulli token subsets** (keep each token with its gate).
- At tonight's gate (true .71, false .30), each sample loses 29% of its true tokens.
- The bit-token probe shows recall is worth the most once false tokens are gone: 22.5% found at recall .68 against
  48.5% with all true bits.
- The expected net is negative.

**Straight-through strengths** (graph loss into the bit logits). This duplicates `ft-free-h`: the detector already
takes graph-loss gradients. The only extra path is the spectrum term, whose AUC is .60.

## Common setup

Each variant is a fresh copy of the code that the re-validation adopts, under
`outputs/experiments/encoder-screen/<name>/enveda_casmi`, plus one change.

| Re-validation outcome | Copy from | Reference at 503 | Reference at 2,008 | Extra args |
|---|---|---|---|---|
| Gate wins (p̂ ≥ +2 SE, novel ≥ −1 SE) | `src/enveda_casmi` | `ft-gate-h` | `rv-ft-gate-h` | none |
| Gate level | `outputs/experiments/encoder-screen/fixed/enveda_casmi` | `ft-fixed-h` | `rv-ft-fixed-h` | `--trainer.detection-weight 0` |
| `ft-bias-h` accepted (≥ 3 SE against `ft-gate-h`) | `outputs/experiments/encoder-screen/bias/enveda_casmi` | `ft-bias-h` | its re-validation | none |

**Warm start.**
- `W = outputs/experiments/encoder-screen/clean-warm-start.pt`, on the clean split
  (`validation.held_out` 2048).
- `on_fit_start` raises on unexpected keys. A variant that deletes modules therefore needs its own warm start,
  written once on CPU: `torch.load(W)`, drop the deleted keys, `torch.save` beside `W`.

**Read.** Final epoch, 503 molecules, paired by molecule against the reference. p̂ and novel p̂ decide; found is
reported only. Each rule follows [Metric transfer §6](../evaluation/metric-transfer.md#6-when-the-503-molecule-read-is-enough).
- Additions: accept at z ≥ 3 on p̂ with bits not worse; reject at z ≤ −2; otherwise re-validate the variant at
  2,008 × 32. Pair that re-validation with the reference's existing `rv-*` rows, so it costs one pass. Then apply the
  gate rule: adopt at p̂ ≥ +2 SE with novel ≥ −1 SE.
- Removals: reject at z ≤ −2. Otherwise re-validate, and adopt when p̂ and novel p̂ are both within −1 SE at 2,008.
  The 503 read has erred low by up to 2 SE, and a "within −1 SE at 503" drop rule would have dropped stage 2.

**Checks on CPU before queueing** (about 20-30 min each):
- one forward and backward of `MoleculeModel` on a small real batch under bf16 autocast;
- equality with the reference at step 0 where the design promises it;
- `load_state_dict(strict=False)` on the warm start, listing only the intended missing keys;
- `torch.compile(dynamic=True)` on `denoiser.forward` over two batch sizes;
- one `generate` call on 2 molecules.

**Queue lines.**
- `E = outputs/experiments/encoder-screen`, written as relative paths, as in the existing lines.
- `W` is the warm start's absolute path.
- Append `--trainer.detection-weight 0` in the gate-level branch.

## 1. `ft-veto-h`: graph-conditioned token veto in every denoiser layer

**Hypothesis.** False tokens are the binding limit:
- silencing all of them gives p̂ +.065, and true bits alone give 48.5% found against 13.4%;
- every encoder-side source separates them no better than p does, and the learned gate is a sharper threshold
  (AUC .859 against .856).

The one input no detector has is the structure being denoised. At the focus steps (t 5-26 of 50, 80% of training
draws) the noisy graph already holds most of the true bonds, and the atoms are fixed by the formula. A false bit
names an environment that no part of the graph has. Spotting that needs the token to query the nodes.

Today only nodes query tokens. Each node's softmax can down-weight a token that is inconsistent with its own
neighbourhood, but no node can see that a token is absent from the whole molecule. A token-as-query check is the
missing mechanism. It is learned from the graph loss alone, and it runs inside every sampling step with no sampler
change.

**Evidence.**
- [False strength §5](../encoder/false-strength.md#5-what-this-leaves): no measured encoder-side source separates the
  false tokens.
- Dose response: half silenced recovers .46 of the gain, a fifth .16. The return is convex, so a detector that
  becomes sure late in the trajectory still pays.
- The bit-token probe: padding the false tokens lifts found from 13.4% to 22.5%.

**Code spec** (`modeling/graph.py`).
- `GraphLayer.__init__`:
  - add `self.veto_norm = nn.LayerNorm(dim)`;
  - add `self.veto = nn.MultiheadAttention(token_dim, heads, batch_first=True, kdim=dim, vdim=dim)`;
  - add `self.veto_head = nn.Linear(token_dim, 1)` with weight and bias zero-initialised.
- Module constant: `VETO_OFFSET = math.log(2.0)`. Import `TOP_BITS` from `modeling/bits.py`.
- `GraphLayer.forward`, before `self.cross`:

  ```python
  bits = tokens.values[:, -TOP_BITS:]
  nodes_normed = self.veto_norm(nodes)
  seen, _ = self.veto(bits, nodes_normed, nodes_normed, key_padding_mask=~mask, need_weights=False)
  veto = F.logsigmoid(self.veto_head(seen).squeeze(-1).float()) + VETO_OFFSET
  base = (tokens.padding.float() if tokens.padding.is_floating_point()
          else torch.zeros(tokens.padding.shape, device=nodes.device).masked_fill(tokens.padding, -torch.inf))
  bias = torch.cat([base[:, :-TOP_BITS], base[:, -TOP_BITS:] + veto], dim=1).to(queried.dtype)
  ```

  Then call `self.cross(..., key_padding_mask=bias, ...)`.
- The last `TOP_BITS` positions are the bit tokens in fine-tuning (`encoder.py` concatenates spectrum, then bits) and
  in decoder pretraining (bits only).
- The veto is exactly 0 at initialisation, so step 0 equals the reference; the float mask equals the boolean one.
  A padded bit stays at −inf. The bias is capped at +.69, so a token can at most double its weight.
- `summary()` is unchanged, which keeps this a single change.
- In the `bias` branch, `tokens.padding` is already float, and the veto adds to it.

**Cost.** Per layer, 64 token queries attend over ≤ 80 nodes, small beside the 80 × 80 pair attention. About
0.7M parameters across 5 layers. Expect +1-3 min per fine-tune and no meaningful memory change.

**Expected** [est.]: p̂ +.003 to +.008, mostly on molecules found by both runs; novel at most half of that.

**Risk.** The decoder trains on noised true graphs. On a wrong sampling trajectory it may veto true tokens that are
missing from the wrong graph. That would show as found down with p̂ up, a sharper version of the gate's
concentration.

**Read.** The addition rule against the branch's reference. Report found and novel found next to p̂. If p̂ is up but
found drops by more than 2 SE, the veto is concentrating samples, not separating tokens.

**Queue line.**
```
ft-veto-h|E/veto|--paths.decoder-weights W|
```

## 2. `ft-prov-h`: neighbour provenance codes on the bit tokens

**Hypothesis.** 62% of false mass is on bits that some, but not all, neighbours carry. Within one molecule the
neighbours are mutually exclusive hypotheses. A per-token re-scorer sees only the vote, so it cannot exploit that
exclusivity. The decoder can, if it knows which tokens travel together.

**Local evidence** (this session; `encoder-screen-base`, 2,008 molecules; top 8 neighbours per molecule aggregated
by retrieval weight over spectra; 1,113 molecules with no fetched neighbour ≥ .7 Tanimoto):

| Token subset (novel) | False tokens kept | True tokens kept |
|---|---|---|
| Bits of the best of the 8 neighbours (oracle by true Tanimoto) | .198 | .816 |
| p threshold matched to the same false share | .199 | .676 |
| Bits of the top-weighted neighbour | .351 | .679 |
| p threshold matched | .351 | .776 |
| Weight-sampled neighbour (expected) | .305 | .626 |
| p threshold matched | .310 | .762 |

- **What the best neighbour is worth.** The right neighbour's bits keep 14 points more true tokens than p at an equal
  false share (all molecules: .878 against .725).
- **Why retrieval cannot pick it.** It ranks the best neighbour first in only 26% of novel molecules. Its rank
  correlation with true Tanimoto is .17.
- **Spectrum agreement is little better.** Each neighbour's mean spectrum term over its on-bits reaches .24
  correlation, but picks the best first only 20% of the time.
- **So the joint information is real but unidentified from encoder-side scores.** The provenance code hands that
  identification to the decoder and the detector, which also see the spectrum tokens and, with rank 1, the graph.
- **Relation to other work.** This is the cheapest test of the approved neighbour-graphs direction. It has the same
  identification problem, with no graph encoder and no copy path. It is the decoder-side counterpart of `msa`, which
  edits the prior in the encoder.

**Code spec.**
- `modeling/memory.py`: copy `EmbeddingMemory.neighbours` from
  `outputs/experiments/encoder-screen/msa/enveda_casmi/modeling/memory.py` (lines 159-192) and add
  `@torch.compiler.disable`.
- `modeling/encoder.py`:
  - `neighbour_prior` also returns `ids, kept = self.memory.neighbours(found, scores, owners, molecules,
    PROVENANCE_NEIGHBOURS)`, with `PROVENANCE_NEIGHBOURS = 8`.
  - `forward` passes `neighbour_bits = self.memory.unpack(ids.clamp(min=0)) * (ids >= 0).unsqueeze(-1)`
    (B × 8 × 4096, float) and `kept` to `self.predictor.tokens`.
- `modeling/bits.py`:
  - `__init__` adds `self.provenance = nn.Linear(2 * PROVENANCE_NEIGHBOURS, dim)`, zero-initialised.
  - In `tokens`, after `chosen` and before the detector:

    ```python
    has = neighbour_bits.gather(2, chosen.indices.unsqueeze(1).expand(-1, neighbour_bits.shape[1], -1)).transpose(1, 2)
    share = kept / kept.sum(1, keepdim=True).clamp(min=1e-12)
    values = values + self.provenance(torch.cat([has, has * share.unsqueeze(1)], -1).to(dtype))
    ```

  - Neighbours are sorted by weight, so column j means "the rank-j neighbour". Tokens that share neighbours get
    similar codes.
- The own structure is already excluded in `search`. Training and validation take the same path, and generation
  reads `values` through `select` unchanged.
- The code is exactly 0 at initialisation.

**Cost.** One 16 MB unpack per batch of 128 molecules and 4k parameters; the fine-tune time is unchanged.

**Expected** [est.]: level to +.005 p̂. Relatives should gain more than novel molecules, because their best
neighbour is a better hypothesis.

**Read.**
- The addition rule. Also check that `strength_auc` is unchanged and that `gate_auc` rises; the detector sees the
  codes.
- A gate AUC up ≥ .01 with p̂ level means the identification works but does not convert. Then the neighbour-graph
  build is not justified.

**Queue line.**
```
ft-prov-h|E/prov|--paths.decoder-weights W|
```

## 3. `ft-nopeak-h`: the decoder reads bit tokens only

**Hypothesis.** The pretrained decoder (`decoder-pass-1.pt`) conditioned on bit tokens only (`bit_tokens` in
`training/pretraining.py`). The up-to-128 spectrum tokens are a path it learned only during fine-tuning.

FRIGID works from fingerprints alone, and whether our decoder uses the peaks is unmeasured (backlog, peak-token
ablation). If p̂ is level, this is a removal that also cuts the cross-attention keys from about 192 to 64. If p̂
falls, the peaks carry structure beyond the bits, and the "isomer spectrum margin" idea gains a measured basis.

**Code spec** (`modeling/encoder.py`, `SpectrumEncoder.forward`). Build `ConditionedTokens(bits, bit_padding,
spectrum, logits, votes, retrieval, detection, chosen)`: bits and their padding only, without concatenating
`spectrum.values` or `spectrum.padding`.
- The formula head (`tokens.spectrum.summary()`), the detector's cross-attention and the kNN query are unchanged.
- `summary()` then pools the bit tokens only, as in pretraining.
- `ConditionedTokens.select` already selects `spectrum` separately.
- No keys change, so `W` loads as is.

**Cost.** Slightly faster: the cross-attention runs on 64 keys instead of about 192, in 5 layers and at every
sampling step.

**Expected** [est.]: p̂ −.005 to +.002.

**Read.** The removal rule. Report `formula_top1`, which should be unchanged, and found by size: peaks plausibly help
large molecules most.

**Queue line.**
```
ft-nopeak-h|E/nopeak|--paths.decoder-weights W|
```

## 4. `ft-nosum-h`: no mean-token summary in the denoiser's globals

**Hypothesis.** `globals_ += condition(tokens.summary())` adds the plain mean of all spectrum and bit tokens.
Cross-attention is query-dependent and can learn to ignore a false token. The mean cannot, and the globals modulate
every node and edge update.
- In pretraining the mean ran over true bits only, so it was a clean fingerprint embedding.
- In fine-tuning about half its bit share is false. The gate shrinks that share only partly (false .30).
- Without the summary, the globals still get token information through `global_nodes(summarise(nodes))` after each
  layer's cross-attention.

This removal tests whether the unconditional path costs p̂. If the gate's or `bias`'s gain sits mostly in the
summary, this run shows it.

**Code spec.**
- `modeling/graph.py`, `GraphDenoiser`: delete `self.condition` in `__init__` and the
  `globals_ = globals_ + self.condition(tokens.summary())` line in `forward`.
- Warm start: `nosum-warm-start.pt`, which is `W` without the keys `denoiser.condition.weight` and
  `denoiser.condition.bias`.
- `SpectrumTokens.summary` stays, since the formula head uses it.

**Cost.** Unchanged.

**Expected** [est.]: graph loss up at epoch 0, then recovering. The decoder relied on this path in pretraining.
p̂ −.004 to +.004.

**Read.**
- The removal rule.
- Watch the epoch-0 validation graph loss against the reference (about .139). If it is still more than .005 above at
  epoch 2, stop the run: the decoder cannot re-route.

**Queue line.**
```
ft-nosum-h|E/nosum|--paths.decoder-weights outputs/experiments/encoder-screen/nosum-warm-start.pt|
```

## 5. `ft-teach-h` (gate wins only)

This variant is already specified in [the review](2026-11-09-code-and-direction.md#tonight-fine-tuning-front-the-bit-token-interface)
and deferred until the gate's direction is clear. If the gate is adopted, it is the natural replacement for the
strength teacher:
- the teacher's label leaks into the detector's input for 2 of 5 epochs (review finding 12);
- the dose response rewards exactly the regime it trains, with predicted tokens and false ones closed.

Read it by the addition rule against `ft-gate-h`.

```
ft-teach-h|E/teach|--paths.decoder-weights W|
```

## 6. `ft-nogate-h` (gate level only)

**Hypothesis.** If the learned gate is level with the fixed one, neither earns its place:
- the old gate's slope and centre open fully (false tokens at .90, true at .98);
- the detector adds no information beyond the strength.

Removing both leaves tokens = embedding + Linear(p), which is the strength-only path the decoder reads anyway.

**Code spec** (copy of `fixed`).
- `modeling/bits.py`: delete `gate_slope`, `gate_centre`, `detector` and `detection`. In `tokens`, drop the gating,
  and return `detection=None` with the values unscaled.
- `training/lightning.py`: delete the `detection` loss term and the gate rows (`gate_true`, `gate_false`, `gate_auc`,
  `false_closed`, `true_closed`) in `validation_step` and `on_validation_epoch_end`. `strength_auc` stays, reading
  `tokens.chosen`.
- Warm start: `nogate-warm-start.pt`, which is `W` without the `encoder.predictor.gate_*` keys (the detector keys are
  absent from `W`).

**Cost.** About 2.1M fewer parameters; slightly faster.

**Expected**: level.

**Read.** The removal rule against `ft-fixed-h`. If it is level, adopt the removal, since it also simplifies
`bias`-style follow-ups.

```
ft-nogate-h|E/nogate|--paths.decoder-weights outputs/experiments/encoder-screen/nogate-warm-start.pt|
```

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
and the p̂ the [transfer slope](../evaluation/metric-transfer.md) predicts. So this round looks only for changes that
raise the fine-tune's bit quality.

The CPU work ran at nice 19 on 4 threads with no GPU. Patch, build and check scripts are in the session scratchpad
`variants2/`: `apply_<name>.py`, `build.py`, `check2.py`, `run.sh`, `compare.py`, `offline_prior.py` and `r2_interf.py`.
Logs are `log-<name>.txt`.

### Short answer

Every run is a fresh fine-tune from `clean-warm-start.pt` with `--trainer.detection-weight 0`, read against
`ft-fixed-h` at 503 molecules, paired. Queue in this order.

| Rank | Run | Change | Evidence | Expected [est.] |
|---|---|---|---|---|
| 1 | `ft-live-h` | The kNN prior's neighbour weights take their gradient from the live query: `scores + (live − live.detach())`. The fingerprint BCE then trains the retrieval space through the prior, next to the Tanimoto distillation. No parameters | `knngrad` (live prior) gained +.016 precision over the rank-loss champion, then `knngrad-distill` replaced the live path with the Tanimoto target. The two were never combined. On the same 8-feature scorer, the bit loss through the prior beat the Tanimoto target ([Screen round 3](../encoder/screen-round-3.md#why-not-a-learned-re-scorer-of-the-32-the-fpkey-question)): +.0038 against −.0005 novel precision, +.0062 against −.0015 relatives | Novel true mass +.005 to +.015; p̂ +.002 to +.005 |
| 2 | `ft-xscore-h` | A learned cross-modal neighbour score inside the prior: weight ∝ exp(40 · cos + ⟨A q, e_j⟩). q is the detached kNN query, e_j the mean of the detached bit-token embeddings over neighbour j's on-bits, A a 256 × 256 map initialised to zero | [Novel signal](../encoder/novel-signal.md) signal 1: oracle neighbour weights give +.055 novel S precision. `fpkey` replaced the cosine with cold-start keys and lost; here the cosine stays, the term starts at 0, and e_j uses the pretrained embeddings | Level to +.006 novel true mass |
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
  did not convert in [Rare recall](../encoder/rare-recall.md). Read it as level unless true mass rises.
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
| Peak-level readout replacing the pooled linear head | Already in the code | `BitPredictor.logits` takes a log-mean-exp over each spectrum's peak tokens, then the mean over spectra (adopted with `dedup-peaks`). The pooled-precursor head that [Novel truth rate](../encoder/novel-truth-rate.md) idea 1 describes is gone |
| Stop the graph loss's gradient into the backbone, or reweight BCE against it | Rejected | At equal epochs from the same start, the joint fine-tune's bits equal the encoder-only screen's (`r2_interf.py`, 2,008 molecules). `rv-ft-clean` − `encoder-screen-pre-clean`: true mass +.0002 ± .0011 (novel +.0002 ± .0014), recall +.0057 ± .0014. `rv-ft-nopair` − `encoder-screen-nopair`: true mass +.0023 ± .0011. The decoder's gradient neither costs nor buys bits |
| Higher encoder learning rate | Rejected | `encoderlr-e5` (encoder at 2×) lost .010 precision ([Encoder night](../../ongoing/autoresearch/encoder-night.md)). Bits plateau within each run under the cosine decay: the screen's novel true mass is .361 / .363 / .363 at epochs 2-4, and `ft-fixed-h`'s .367 / .371 / .370. They rise again only with a new schedule, which is epochs, not an idea |
| One neighbour softmax per molecule, or spectra weighted by retrieval confidence | Rejected offline | `offline_prior.py` on the `base_nb` arrays (2,008 molecules), with the head term held fixed. The molecule-wide softmax gives novel recall −.0050 ± .0011, precision −.0042 ± .0010 and true mass +.0007 ± .0008 (all molecules: true mass +.0039 ± .0008). Weights exp(40 · top-1 cos) give novel recall −.0030 ± .0012 and true mass +.0040 ± .0010. This is sharpening, not ranking. `knngrad-permol` was also unstable with live scores |
| Per-bit trust in the prior | Closed | `peaks-trust` was rejected (novel p̂ .0164 against .0190, formula top-1 −.016) |
| Formula-conditioned bit prediction | Closed as a readout input | `formbias` (bias from the predicted formula) was level in the screen, and `formula-bits-e5` was worse. The formula now enters only as a neighbour feature in `rescore`, where r3b gave it the largest weight |
| Multi-spectrum pooling (log-mean-exp over spectra, early fusion, mean query, structure centroids) | Closed | `pool` level, `fusion` −.006, `molquery` and `centroid` −.015 to −.019 offline ([Screen round 3](../encoder/screen-round-3.md)) |
| Rare-bit handling (weighted BCE, focal, lift, rare-cal, common-first) | Closed | Each lost novel p̂ or swapped common for rare hits ([Rare recall](../encoder/rare-recall.md)). Peaks carry no rare-bit evidence: a bag-of-peaks probe adds +.003 ([Novel signal](../encoder/novel-signal.md)) |
| Wider fetch (more than 256 rows or 32 neighbours) | Not needed | On `base_nb`, 31.5 of 32 neighbours are valid on average (5th percentile 31.45). The effective neighbour count is 13 |

## Round 3: plateau

**Status, 2026-11-10 05:30.** Two variants built on the `fixed` base and CPU-checked; nothing queued or launched. CPU
work ran at nice 19 on 4 threads with no GPU. Scripts are in the session scratchpad `variants3/`: `apply_declr.py`,
`apply_replay.py`, `build.py`, `check2.py`, `check3.py`, `timing3.py`, `compare.py`, logs `log-*.txt`. The curve
readers are `r3_curves.py`, `r3_rows.py`, `r3_paired.py` and `r3_norms.py` in the scratchpad.

### Why every fine-tune ends at the same level

The bits are set by the warm start, the decoder side has nothing left to read, and the shared schedule removes any
early lead. The 503 read is not hiding a large effect. With pool retrieval left to the user, the remaining lever is
what the decoder learns during the fine-tune. Every run re-heats it on 268k structures above its pretraining rate.

| Candidate | Verdict | Evidence (final epoch unless stated; 503 molecules paired against `ft-fixed-h`) |
|---|---|---|
| Warm start dominates the bits | **Yes** | Final true mass .5116-.5141 in all 7 unfrozen runs (fixed .5126); Δ true mass −.0010 to +.0015. The fine-tune's own bit gain comes at epochs 0-1 (+.010 of +.015) and is the same in every run. Encoder-side additions led and were absorbed: `xscore` +.0080 at epoch 1, +.0013 at the end (p̂ −.0060 ± .0033); `live` +.0040 at epoch 2, +.0015 at the end. Only `frozen` moved the bits (−.019), and p̂ followed the transfer slope. The graph loss does not reach the bits (tokens use detached scores), so the BCE optimum from this warm start fixes them |
| Decoder is the bottleneck | **As a reader of tokens, no** | Zero-initialised decoder-side additions barely moved: veto head weight norms .09-.16 per layer, biases ≤ .03; the free detector's weight norm .07. The fixed gate's centre fell from .30 to .08, which opens it. The graph loss gives these paths no consistent gradient, so the decoder already uses what the tokens carry |
| 503 read too coarse | **No** | Final p̂ ranges .0620-.0667 across the 6 unfrozen variants, inside one paired SE (.003). Per-molecule truth-rate correlation with `ft-fixed-h` is .89 at epoch 0 and .92 at epoch 4: the runs converge on the same molecules. The gate's 2,008-molecule re-validation confirmed level (+.0004 ± .0013) |
| Schedule pins the outcome | **Yes, for the decoder** | Warmup .2 is exactly epoch 0 (2,276 of 11,380 steps), so the rate peaks at 4e-4 as the teacher reaches 0. p̂ falls from epoch 0 to 1 in 8 of 8 runs (−.002 to −.012) while found rises. Validation graph loss bottoms at epoch 1 (.116) and climbs to .131-.133 by epoch 4 in `fixed`, `free`, `gate` and `frozen`, while training graph loss stays at .110-.112: the gap grows from .004 to .021, with the encoder frozen too. Decoder pretraining ended at 2e-4 (`pretrain-full-d512` pass 1), and each fine-tune shows 268k structures about 5 times at up to 1.8× that rate. Early p̂ leads (veto +.011 and gate +.0075 at epoch 0) shrink to ≤ ±.003 as the cosine reaches 0 |

Closed by the same data:
- **Train-validation token mismatch.** Training BCE falls from .0227 to .0209 while validation stays at .0234-.0229,
  so later decoder batches see slightly cleaner tokens. But `frozen`, whose tokens do not drift, lost exactly what its
  bits predict (−.006). The mismatch costs nothing measurable.
- **Within-run gains on relatives only.** Across runs, the epoch 0 → 4 gain is +25% on novel and +22% on relatives.
  Both slices rise together.

### Variants

Both are fresh 5-epoch fine-tunes from `clean-warm-start.pt` with `--trainer.detection-weight 0`, read against
`ft-fixed-h`. Neither changes the model, so the warm start loads with the same missing keys as `fixed` (the unused
detector) and no unexpected ones. No new warm start is needed.

| Run | Change | Mechanism tested |
|---|---|---|
| `ft-declr-h` | `configure_optimizers` puts the decoder (`DECODER_PREFIXES`: `denoiser.*`, `encoder.predictor.embedding`, `encoder.predictor.strength`; 44.8M parameters) in a second AdamW group at 0.25× the rate. The decoder peaks at 1e-4, where a second pretraining pass would have ended; the encoder, formula head and rest keep 4e-4 | The re-heat: is the epoch-1 dip and the growing generalisation gap costing p̂? |
| `ft-replay-h` | Each training step adds a decoder-pretraining batch from the 85.8M-structure cache (`config.pretraining_dir`, the data `decoder-pass-1.pt` was trained on), with the pretraining tokens (`bit_tokens`: true top 64, strength 1). The batch holds a quarter of the fine-tune's molecules: up to 32, and a quarter of `MAX_BATCH_PAIRS`. Its graph losses are weighted ¼, so each replay molecule counts like a fine-tune molecule. `ReplayBatches` (an infinite `IterableDataset` in `data/dataset.py`) draws 1,024 random structures, drops one-atom molecules, and takes those no wider than the first. It runs in 2 persistent workers with pinned memory | Forgetting: does fine-tuning at full rate narrow the decoder's chemistry? 84% of novel validation molecules have a ≥ .7 neighbour in the pool the decoder was pretrained on. Replay keeps that prior while the full rate keeps the adaptation to predicted bits. It is not retrieval: replay structures are random and never conditioned on the query |

The two read together: `declr` changes the rate, `replay` the data. If `declr` loses and `replay` gains, the decoder
needs the rate but forgets chemistry. If both lose, the decoder's fine-tune adaptation is what is still short, and
the next step is the opposite direction.

### CPU checks

Baseline for equality: `variants2/out-base.pt` (the `fixed` code, same seed and batch).

| Check | `declr` | `replay` |
|---|---|---|
| Warm-start load (strict=False) | Unexpected none; missing only `encoder.predictor.detection` and `.detector`, as `fixed` | Same |
| Equal to `fixed` at init (eval) | Exactly equal: values, padding, spectrum tokens, bit logits, gate, chosen, formula, graph and hydrogen logits | Exactly equal (same list) |
| Variant mechanism | Two groups cover every parameter once (372 decoder tensors, 107 others); decoder-group names all match `DECODER_PREFIXES`. Over the full 11,380-step schedule, decoder/encoder rate ratio .2500 at steps 0, 1,138, 2,276 (peak 4e-4 / 1e-4), 5,690, 9,104 and 11,379 | `on_fit_start` (real warm start, structures, pool) takes 3-6 s, main RSS +2.2 GiB. Workers have 0.01 GiB private dirty memory each (the rest is shared copy-on-write). Over 300 batches: mean 29.3 molecules (2-32), width median 24 (7-72), ≤ 37,500 pairs. Mean molecules by width: 30.6 (≤ 20 atoms), 32.0 (20-30), 29.3 (30-40), 15.7 (40-60), 7.6 (60-80). `next()` takes 3.5 ms median and 11.5 ms max after warm-up |
| Gradients | bf16 train loss finite, all gradients finite (as `fixed`) | Same, plus: the replay loss (.0254 at init) is finite and its gradients reach only decoder parameters. A full `training_step` on a synthetic batch (pool graphs plus spectra) adds the replay term; total 1.15, all gradients finite |
| `torch.compile(dynamic=True)` | Encoder matches eager (3.8e-6, 2 batch sizes); backward finite | Encoder as for `declr`. Denoiser compiled across fine-tune tokens (192) and replay tokens (64, plain `SpectrumTokens`) and back: max difference from eager 1.1e-5 / 1.3e-5 / 1.1e-5; compiled replay backward finite |
| Cost | Unchanged: about 40 min, like `ft-fixed-h` | At width 30, an 8-molecule replay step takes .158 of a 32-molecule fine-tune decoder step (fp32 CPU, fwd+bwd). The decoder is about 80% of a step, so expect about +13%, roughly 45 min. GPU memory adds about 16% of decoder activations (peak was 7-8 GiB of 24) |

### Queue lines

```
ft-declr-h|outputs/experiments/encoder-screen/declr|--paths.decoder-weights outputs/experiments/encoder-screen/clean-warm-start.pt --trainer.detection-weight 0|
ft-replay-h|outputs/experiments/encoder-screen/replay|--paths.decoder-weights outputs/experiments/encoder-screen/clean-warm-start.pt --trainer.detection-weight 0|
```

Run `ft-replay-h` first if only one fits before 09:30: it targets novel molecules directly and keeps the decoder's
rate.

### Expected effect and read rule

Read at 503 molecules, paired against `ft-fixed-h`, final epoch. For both, the bits must stay level (true mass within
±.003), since neither touches the encoder's rate or loss. Accept at z ≥ 3 on p̂. Reject at z ≤ −2. Otherwise
re-validate at 2,008 × 32 against `rv-ft-fixed-h` when p̂ or novel p̂ is ≥ 0, and adopt at p̂ ≥ +2 SE with novel ≥ −1 SE.

- **`ft-declr-h`** [est.]: p̂ −.004 to +.006, novel p̂ more likely up than relatives.
  - Mechanism read: there should be no epoch-1 dip, and validation graph loss should stay near .12, not climb to .13.
  - If p̂ falls by ≥ 2 SE with the gap closed, the decoder's fine-tune adaptation is under-trained, not over-heated.
    The rate direction then reverses.
- **`ft-replay-h`** [est.]: p̂ level to +.005, with most of it on novel molecules.
  - Mechanism read: the validation graph-loss gap should be smaller than `ft-fixed-h`'s .021. `train/replay` should
    stay near its starting level (about .025 weighted).
  - Stop rule: stop if `train/graph` sits more than .005 above `ft-fixed-h` at matching steps for 500 steps after
    epoch 1. That would mean the replay is fighting the fine-tune.
  - If p̂ is level but novel p̂ is up ≥ 1 SE, re-validate. Novel p̂ at 503 is not readable on its own
    ([Metric transfer §6](../evaluation/metric-transfer.md#6-when-the-503-molecule-read-is-enough)).
