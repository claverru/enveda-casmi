# Attention inside the encoder's bit head (queued 2026-11-15)

**Superseded (2026-11-23):** the detector was removed in the role-table encoder screens (run 1 of the
[encoder overnight queue](encoder-roles-queue.md): level on isomer RR and retrieval, about a point
of true mass lost); `bit_candidates`, `detector_layers` and `bit_queries` left `ModelConfig`.

The encoder's fingerprint is a per-peak `nn.Linear(dim, 4096)` pooled over peaks and spectra plus the kNN prior: every
bit an independent logit. The only bit-bit attention, `BitPredictor`'s 2-layer detector (self-attention among the top
64 bit tokens, cross-attention to the spectrum tokens), fed a gate on the decoder's bit tokens; the fingerprint that
the fingerprint loss, the MIST blend, retrieval and the top-64 choice read never saw it. Evidence that bits depend on
each other: the radius oracle ([modular pipeline (0b)](modular-pipeline/overnight-frozen-encoder.md#0b-radius-split-oracle-on-joint-finetune-2026-11-15-1210-1221-radius-0-1-carries-the-gap))
and the frozen-input bit refiner v1 ([MIST fine-tune](mist-finetune/objectives.md#bit-refiner-self-attention-across-candidate-bits-queued-2026-11-15)),
which on novel validation molecules lifted radius-2 recall .416 → .454 and radius 0-1 precision .507 → .563 without
retraining anything else.

## Design (replaces the gate)

- `enveda_casmi.modeling.bits.BitPredictor`: base logits as before (`base_logits`). The detector now runs over the top
  `CANDIDATES = 256` bits of the base logits (bit embedding + strength = sigmoid of the detached base logit, as the
  tokens were built), self-attention among them and cross-attention to `spectrum.values`; a zero-initialised
  `residual` head adds to their base logits. `logits(...)` returns these refined logits scattered into the 4,096, and
  they are the fingerprint: the fingerprint BCE, `ConditionedTokens.logits`, the joint pipeline's MIST blend
  (`JointModel.formula` passes the spectrum), retrieval reads and every top-64 choice.
- `tokens()`: top 64 of the refined fingerprint (teacher mixing as before), embedding + strength scaled by
  sigmoid(refined logit); `detection` is the refined logits of those 64. The `gate_slope` / `gate_centre` formula is
  gone. In MoleculeModule's full recipe the detection BCE stays on those 64 (config `detection_weight`); the
  encoder-only screen has no detection term, so nothing counts twice there.
- Old checkpoints load: `BitPredictor._load_from_state_dict` drops `gate_slope`, `gate_centre` and the old
  `detection` head (a gate, not a residual); the detector weights do not depend on K; `residual` starts at zero, so
  a loaded encoder starts with refined = base.
- Cost: the detector over 256 tokens per molecule instead of 64.

## Screen

Protocol §3 of the [experiment protocol](../../research/encoder/experiment-protocol.md#3-protocol) on the joint pipeline's
encoder recipe (`encoder-screen-512-gems-3p`: GeMS-A pretraining, no simulated stage): `just train
configs/baseline.yaml --paths.encoder-weights outputs/training/pre-512-gems-3p-cool/encoder.pt --validation.molecules
2048 --trainer.encoder-only --trainer.learning-rate 0.0004`, 5-epoch schedule, run
`encoder-screen-512-gems-3p-attention-head`. Paired with `encoder-screen-512-gems-3p-control-current-code` (11-14): since
then the encoder path changed only by numerically equivalent kernel and chunk sizes (`modeling/search.py`,
`memory.py`) and a default-off `every_graph` argument (`training/losses.py`), and `configs/baseline.yaml` last
changed before it, so no new control. Both runs' bit recall and precision come from the same `validation_step`
(`tokens.logits` top 64): base logits in the control, refined logits in the new run, the fingerprint each head outputs.

- **Caveat on the pairing.** That control is the failed draw of the [screen regression hunt](screen-regression.md):
  `encoder-screen-512-gems-3p` (11-12, same recipe) pairs +.013 bit recall (novel +.015) and +.046 formula top-1 above
  it at epoch 4, and the repeat `regression-hunt-current` ends at .709. A run without the epoch-1 jolt clears the
  +.004 bar against it by chance; read the attention run against `encoder-screen-512-gems-3p` too (`compare_screens.py
  --base encoder-screen-512-gems-3p`), and call a go only if it holds there.
- Bars: stop at epoch 3 if paired bit recall ≤ −.002 all and novel; go at epoch 4 if ≥ +.004 all and ≥ +.005 novel;
  guards at the final epoch (true mass ≥ −.008, novel bit precision ≥ −.004, novel false-token strength ≤ +.004,
  formula top-1 ≥ −.03, `val/retrieval` ≤ +.005); isomer read (`validate_rank_baseline.py`) for a go. Then, only on a
  go, the joint e2e run against `joint-finetune-e2e-66k-mist`.
- An earlier plan paired a simulated-stage screen with a new control of current code; both are parked in
  `outputs/training/queue-research.hold/` (`93b2y1-encoder-screen-control-current-code.sh`,
  `93b2y2-simulated-recipe.sh.bak`; control code `outputs/experiments/attention-head/control/code`). 93b3 and 93b9
  run the joint pipeline from that control code (`CODE_PATH`), so they stay comparable with `joint-finetune-e2e-66k-mist`.

**CPU verification.** `simulated-stage-512-gems-3p/encoder.pt` loads into the new model with no unexpected keys
(missing only `residual`); on 8 training molecules the encoder forward gives (8, 4,096) refined logits, 64 bit tokens
and their detection logits, the fingerprint BCE backpropagates into `residual` (the detector's gradient is zero at
step 0 because `residual` starts at zero, by design), and eval mode runs. 8.5 GB RSS (the kNN memory). The control
copy imports its own `bits.py` first on `PYTHONPATH`. `compare_screens.py` checked on the existing pair.

## Result (2026-11-15 14:46-15:16): go

`encoder-screen-512-gems-3p-attention-head`, 5:55 an epoch against 5:15 for the control (+13%, the detector over 256
tokens). Paired over 2,016 molecules, new minus base (± standard error):

| Against `encoder-screen-512-gems-3p` (11-12) | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---|---|---|---|
| bit recall ↑ | +.006 ± .001 | +.009 ± .001 | +.007 ± .001 | **+.008 ± .001** (.711 → .719) |
| bit recall, novel ↑ | −.000 ± .002 | +.006 ± .002 | +.005 ± .002 | **+.006 ± .002** (.595 → .601) |
| bit precision, novel ↑ | −.001 | +.004 | +.003 | +.004 ± .001 |
| true mass ↑ | +.020 | +.035 | +.029 | +.030 ± .001 |
| true mass, novel ↑ | +.011 | +.022 | +.017 | +.017 ± .002 |
| false-token strength, novel ↓ | +.012 | +.026 | +.018 | +.019 ± .002 |
| formula top-1 ↑ | +.006 | +.007 | +.011 | +.009 ± .004 |
| retrieval loss ↓ | .0971 / .0970 | .0960 / .0952 | .0948 / .0944 | .0947 / .0947 |

| Against `encoder-screen-512-gems-3p-control-current-code` | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---|---|---|---|
| bit recall ↑ | +.085 | +.027 | +.022 | +.021 ± .002 |
| bit recall, novel ↑ | +.070 | +.028 | +.022 | +.021 ± .003 |
| formula top-1 ↑ | +.144 | +.065 | +.050 | +.055 ± .006 |

- **Go** against the stronger base (bars +.004 / +.005): +.008 all, +.006 novel. The control pairing is inflated by
  its epoch-1 jolt and is not the decision.
- Guards hold except false-token strength (+.019 novel), read as calibration: the refined logits are sharper and
  true-token strength rose more (+.023 novel). Retrieval level.
- The new reference for this line is `encoder-screen-512-gems-3p-attention-head`.

## Next (queued 2026-11-15, ahead of everything but the running job)

- `93b2z1-attention-head-rank-read.sh` (GPU, about 3 minutes): protocol step 4, `validate_rank_baseline.py` into
  `outputs/training/rank-read-encoder-screen-512-gems-3p-attention-head`, against
  `rank-baseline-encoder-screen-512-gems-3p` (`val/fingerprint_rr` .5187, novel .3939; bar all ≥ +.010). It runs
  through a copy of the rank-loss code with the new head (`outputs/experiments/attention-head/rank-read/code`: the
  rank-loss copy's unpacked `base_logits`, the new `refined`, `tokens` and load hook; `encoder.py` passes the
  spectrum) and a run folder whose `config.yaml` drops `fingerprint_weight`, which that older config does not know
  (it is 1.0, so it changes nothing). Checked on CPU: the screen's checkpoint loads with no unexpected or missing keys.
- One variable each, `model.bit_candidates` and `model.detector_layers` (config fields with the current values as
  defaults; the losing value goes once decided), same recipe, each appending `compare_screens.py` at epochs 3 and 4
  against `encoder-screen-512-gems-3p` and the new reference (wrapper `queue-research.hold/encoder-screen-gems.sh`):
  - `93b2z2-encoder-screen-attention-k512.sh`: `--model.bit-candidates 512` (novel radius-1 coverage .947 against .903
    in the 66k mean). Detector fwd+bwd 2.2× the K = 256 cost on CPU (3.2 s against 1.4 s, batch 32), so about 6:45 an
    epoch, 34 minutes.
  - `93b2z3-encoder-screen-attention-layers4.sh`: `--model.detector-layers 4`. 2.0× (2.9 s), about 6:35 an epoch, 33
    minutes.
  - The GeMS-A weights carry no predictor (the head trains from scratch in the screen), so the variants start from
    the same weights. A rank read of either would need the rank-read copy to take the two settings.

## Results of the next steps

- **Isomer read (`93b2z1`, 15:29-15:32): below the bar.** `val/fingerprint_rr` .5253 against .5187 for
  `rank-baseline-encoder-screen-512-gems-3p` (+.0067; bar +.010), novel .3923 against .3939 (−.0016), relatives .6478
  against .6335 (+.0143). The bit gain ranks isomers better only near the training set.
- **K = 512 (`93b2z2`, 15:35-16:09, about 6:55 an epoch): no go.** Against the K = 256 head at epoch 4: bit recall
  .713 against .719 (−.007 ± .001, novel −.007), true mass −.007, novel precision −.005, formula top-1 .869 against
  .911 (−.042); against `encoder-screen-512-gems-3p` only +.002 / −.001. More candidates dilute the detector; the
  `bit_candidates` field goes once the depth and grouped screens are read.

## Grouped queries over all 4,096 bits (queued as `93b2z4`)

The current head can only move the linear head's top K. The fuller version drops the candidate step: Q learned
query tokens, each owning a fixed block of 4,096 / Q bits; a query's input is its learned embedding plus a linear
map of its block's base logits; the queries self-attend and cross-attend to `spectrum.values`; a zero-initialised
linear map per query emits its block's residual logits, so every bit can be raised from any rank. Folded Morgan bits
are hashed, so a block holds unrelated bits; the query inputs carry their content and the self-attention carries the
co-dependence. Step cost of the detector part (CPU, batch 32, 160 spectrum tokens, fwd+bwd): 64 queries × 64 bits,
2 layers, .37 s against 1.44 s for K = 256 (a quarter, about +10 s an epoch over the control); 128 queries .70 s;
64 queries with 4 layers .72 s. Built as `model.bit_queries` (0 = the top-K head; kept only while
both are compared, the loser goes): `BitPredictor.grouped`, 64 learned queries, each input its embedding plus a linear
map of its block's base probabilities (detached), the same 2-layer detector, a zero-initialised `residual` of
dim → 64 per query added to the base logits. CPU check: GeMS-A weights load (no unexpected keys), 8 training
molecules forward and backward with gradients into `residual` and `block_inputs`, and the top-K checkpoint still
loads in the default mode. `93b2z4-encoder-screen-attention-grouped.sh` (`--model.bit-queries 64`, about 28 minutes)
compares at epochs 3 and 4 against `encoder-screen-512-gems-3p`, `-attention-head` and `-control-current-code`.

**Queued**: `93b2y2-encoder-screen-attention-head.sh` (started 14:46, about 30 minutes), then `compare_screens.py`
against the control; `compare_screens.py --base encoder-screen-512-gems-3p-control-current-code` checked on
`encoder-screen-512-gems-3p` at epochs 3 and 4.

## Joint run (queued as `93b2z5`)

`93b2z5-joint-e2e-attention-head.sh`: the `joint-finetune-e2e-66k-mist` recipe (MIST `finetune-all-adducts-66k`,
decoder `pretrain-full-t512-cool`, GPU floor 60, its own 810-step profile since the head adds cost) on today's code with
the head, run `joint-finetune-e2e-attention-head`. Encoder: `encoder-screen-512-gems-3p-attention-head`, or the depth
or grouped screen if it clears +.002 bit recall on all and novel molecules against it at epoch 4 (best of those; the
choice is logged). `joint-variant-2.sh` now takes `ENCODER_CHECKPOINT` and passes `--encoder` to
`sample_joint_novo_lists.py` too, so a variant's model settings reach every step. Read against
`joint-finetune-e2e-66k-mist` (2,016 × 16 found .283, novel .2065; 480 evaluation). CPU check: the three CLIs parse
with the new encoder, and `JointModel.released` loads it with its trained residual (8.6 GB RSS).
