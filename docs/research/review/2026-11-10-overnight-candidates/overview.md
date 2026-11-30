# Overnight candidates, 2026-11-10 (fine-tuning front)

**Status, 2026-11-09 23:40.** These are proposals only: nothing was built, queued or launched. CPU checks ran at nice
19 on 4 threads and used only arrays already on disk. Scratch scripts `prov.py`, `count.py`, `agree.py` and
`reweight.py` are in the session scratchpad.

Context: [Encoder pretraining, overnight 2026-11-09/10](../../../validation/runs/gate-night-2026-11-09.md),
[False strength](../../encoder/false-strength.md) and [Code and direction review](../2026-11-09-code-and-direction.md).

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
| 5 | `ft-teach-h` | The teacher fade acts on the gate, not the strengths (already specified in [the review](../2026-11-09-code-and-direction.md#tonight-fine-tuning-front-the-bit-token-interface)) | Replacement | Only if the gate wins |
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
reported only. Each rule follows [Metric transfer §6](../../evaluation/metric-transfer.md#6-when-the-503-molecule-read-is-enough).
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
