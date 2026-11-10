# Why joint hydrogens may be worse than the precedent

**Status, 2026-11-08.** Reason 1 was refuted by `precedent-noaux-e0`: the hydrogen and valence losses do not train the
encoder ([Decoder pretraining at 5M](../../ongoing/autoresearch/decoder-pretraining.md#rewired-5m-pretraining)).
Reason 4 agrees with the rewiring ablations; reasons 2, 3 and 5-7 were not checked. Joint hydrogens stayed in the
recipe.

Review of 2026-11-05 from code diffs (`src-pretrained5m-e5` = `src-pretrain-5m-code`, `src-jointh-e5`,
`src/enveda_casmi`, the `norewire` variant) and the metric CSVs.

Final fold-0 numbers at epoch 4 (MRR / found / valid / kept / formula top-1):
pretrained5m-e5 .0739 / 9.5% / 96.8% / 93.9% / .909; jointh-e5 .0692 / 9.1% / 96.5% / 94.0% / .893;
pretrained5mrewire-e5 .0770 / 10.3% / 93.4% / 90.3% / .907; pretrained5mnorewire-e5 (now finished) .0590 / 8.5% /
96.4% / 93.5% / .899.

## Ranked reasons (likelihood × impact)

### 1. Joint hydrogens weaken the encoder through the shared fine-tune loss (joint-specific, high likelihood)

The most consistent signal is on the encoder side, not the decoder side. It appears in all three joint runs,
old code (jointh-e5) and new code alike, and in none of the non-joint runs:

| run | val rank_isomer ↓ e3 / e4 | val bit precision ↑ e4 | train fingerprint BCE ↓ e0 / e2 / e4 |
|---|---|---|---|
| unfold-e5 | 1.265 / 1.175 | .4531 | .0427 / .0301 / .0276 |
| pretrained5m-e5 | 1.259 / 1.170 | .4491 | .0427 / .0299 / .0274 |
| scratch-e5 | 1.259 / 1.182 | .4512 | .0419 / .0305 / .0276 |
| jointh-e5 | 1.302 / 1.269 | .4461 | .0439 / .0314 / .0284 |
| pretrained5mrewire-e5 | 1.275 / 1.227 | .4430 | .0439 / .0315 / .0284 |
| pretrained5mnorewire-e5 | 1.291 / 1.261 | .4471 | .0438 / .0314 / .0283 |

Isomer ranking decides MRR once the answer is found. MRR divided by found on small molecules at e4 is .75 for the
precedent and .64 for norewire. Formula top-1 is also 1-1.6 points lower in jointh and norewire (.893 and .899
against .909).

Mechanism: the only path from joint hydrogens to the encoder is the gradient from `graph_losses` through `tokens`
(`training/losses.py:84-92`; in the denoiser, cross-attention and `condition(tokens.summary())`,
`modeling/graph.py:389-390`). In the precedent, hydrogen CE and the valence MSE had to infer per-atom H and degree
from the spectrum. That made them substructure-level auxiliary tasks for the encoder. With noisy hydrogens as
input (`losses.py:81-87`, `graph.py:351`), both become largely copy tasks:
- val hydrogen CE falls from .053 to .029-.034.
- The raw valence MSE falls from about .26 to .006-.008 (`losses.py:103-107`).
- Graph CE is .015 lower at matched noise: pretraining .089 against .104.

Under global norm clipping at 1.0 (`training/runs.py:15,50`, `lightning.py:314-317`), the remaining decoder gradient
then competes with the encoder losses differently. scratch-e5, whose decoder gradients are much larger but carry no
hydrogen input, shows no encoder loss. So the issue is what the gradient says, not its size. The match between
jointh-e5 and norewire is near-exact (e0-e4 fingerprint BCE agree to ±.0001) despite different decoders and code.
That rules out the refactor and the decoder initialisation.

Cheapest check: run one fine-tune epoch (or `limit_train_batches` about 20%) of the precedent code with
`hydrogen_weight 0` and `valence_weight 0`. If e0 train fingerprint BCE moves from .0427 toward .0439 and bit
precision from .390 toward .383, the lost auxiliary signal is the cause. The converse test also works: joint code
with `tokens.detach()` passed to `graph_losses`. A no-training alternative is the gradient norm and cosine on
encoder parameters from {hydrogens + valence} for one batch, precedent against jointh checkpoint (Kaggle CPU).

### 2. Hydrogens become a second committed trajectory that can override the bonds (joint-specific, medium-high likelihood)

- `denoise_bonds` samples bonds and hydrogens independently from their per-variable posteriors
  (`inference/generation.py:177-184`, `modeling/diffusion.py:58-72,104-124`).
- At the last steps the hydrogen head mostly copies its input. With ᾱ₁ ≈ .998, training shows the true hydrogens
  as input almost always. Heteroatom marginals are also very concentrated (O .817/.183, N .687/.281/.032,
  `chemistry.py:34-44`), so the noisy H of O and N stays close to the truth even at mid t.
- The solver then scores `head[h] + log P(row = v − h)` (`inference/constraints.py:77-92`) and fits bonds exactly to
  `state − h` (`constraints.py:164-167`). A confident hydrogen trajectory can therefore force bond edits.
- In the precedent, the step-1 hydrogen head was conditioned on the bonds alone, so hydrogens followed the bonds.

This explains why the true-fingerprint benchmark improves (found 42.3% against 38.6%, kept 97.8% against 97.1%)
while the predicted-fingerprint benchmark does not (found 6.0% against 5.8%, valid 94.7% against 95.5%): a wrong
fingerprint gives a wrong hydrogen trajectory, which the solver enforces. It also repeats the
`capacity-e5` failure (the hydrogen belief fed back, over-trusted, validity −2-3 points).

Cheapest check: run the benchmark on the same 485 structures with predicted fingerprints (no training) for
pretrain-5m and pretrain-5m-norewire. Log:
- the share of atoms where the argmax step-1 head disagrees with the H implied by argmax(`clean`) bonds;
- the number of solver bond edits against argmax(`clean`);
- found when `joint_hydrogens` uses rows only (heads dropped), or the precedent rule of H from the bonds.

### 3. The sum loss no longer regularises bond row sums (joint-specific, medium)

`valence = (E[bonds] + E[H] − (true bonds + true H))²` (`losses.py:103-107`) is satisfied by the hydrogen head
absorbing bond uncertainty, or by copying the input. Its trained value is 30× below the precedent's (×.1 weight:
.0008 against .026). `hydrogen_total` at weight .001 is about 0 (`losses.py:108-110`, `configs/baseline.yaml:57`).
The decoder effectively trains on the two CE terms only. The precedent's degree-calibration pressure on the bond
logits is gone. That pressure matters most when the hydrogen input is unreliable, which is the predicted-fingerprint
case.

Cheapest check: an eval-only forward at t = 10 and 20 on fold-0 structures, with the hydrogen input replaced by
prior samples (`prior_hydrogens`). Compare the per-atom MSE of E[bond row sum] against the true row sum for
pretrain-5m and pretrain-5m-norewire.

### 4. Rewiring, not joint hydrogens, causes the validity drop (not joint-specific, high likelihood for valid)

`rewired` (`losses.py:33-67`, applied at `:80` in pretraining and fine-tuning) costs about 3-5 points of validity:
- benchmark: 93.5% against 96.7% with the true fingerprint, 89.7% against 94.7% with the predicted one;
- fine-tune: 93.4% against 96.4%;
- bridged rings with the predicted fingerprint: 53.1% against 48.8%.

The drop is probably in `implausible` (`inference/plausibility.py`, strained or bridged rings) rather than in
sanitising.

Cheapest check: in the benchmark, split the invalid samples into `molecule_from_graph` None, disconnected, and
`implausible`.

### 5. Higher pretraining learning rate gives a sharper, less robust decoder (not joint-specific, medium-low)

Both joint 5M decoders were pretrained at 8e-4 and pretrain-5m at 4e-4. lr8 was only validated on short runs with
the true fingerprint. It may raise confidence on wrong fingerprints, which would amplify reason 2.

Cheapest check: benchmark `pretrain-short-jointh` against `pretrain-short-jointh-lr8` with predicted fingerprints
(existing decoders, no training) and compare valid and found.

### 6. Solver structure (joint-specific, low)

- The exact path has no slack (`extra = 0`).
- Any short atom sends the whole molecule to the old independent-head solver (`constraints.py:168-177`).
- `short` ignores connectivity (`:152`), so an exact fit that leaves a fragment counts as solved and comes out
  invalid. The precedent shares this, but exact targets make stalls of the spanning tree slightly likelier.

Benchmark validity with the true fingerprint is level, so the impact is small.

Cheapest check: count the fallback rate and the disconnected outputs in the benchmark run of reason 2.

### 7. Ranking key interacts with a higher kept rate (joint-specific, low)

`rank_by_score` sorts on `formula_match` first (`generation.py:425-428`). Higher kept lets more wrong but
formula-consistent candidates compete with the answer. At e4, kept is level (93.5% against 93.9%), so this is
unlikely to matter now.

Cheapest check: recompute the validation MRR with score-only ranking from a saved candidate dump.

### Checked and ruled out (refactor and speed changes)

- **Fine-tune encoder curves:** jointh-e5 (old eager code) and norewire (compiled `losses`,
  `specialize_float`, fused AdamW) have identical encoder curves.
- **Marginals:** the hydrogen marginals are constant and non-persistent (`diffusion.py:26-28`), identical in both
  versions. The bond marginals are copied from the fine-tune set at fit start (`lightning.py:163`), as in the
  precedent.
- **Hydrogen inputs:** sampling starts from the masked per-element prior (`generation.py:223`) and training noises
  masked `implicit_hydrogens` (`data/dataset.py:334`), so the two match. The refine path is unused
  (`frigid_samples 0`).
- **Feature changes:** `REACH_SQUARINGS = 7` (`graph.py:33`) gives the same closure for 80 atoms or fewer. The MHA
  fastpath switch is inert under autocast. The `>=` DROP change is negligible. `sample_batch` 512 only changes
  RNG and batching.
- **Pretraining compile:** CUDA-graph pretraining produced healthy curves and a good benchmark, so frozen RNG is
  excluded.

## Confounds

- **Noise:** one seed and about 512 validation molecules. The found standard error is about 1.3 points and the MRR
  standard error about .01; the precedent itself moved .0837 → .0739 between e3 and e4. The norewire deficit
  (−.015 MRR, −1.0 found) is roughly 1-1.5 SE, and jointh-e5 (−.005) and rewire (+.003) are within noise. Only
  reason 1's encoder metrics are consistent across all three joint runs.
- **jointh-e5:** the decoder never saw noisy hydrogens in pretraining and had 5 epochs to learn three zero-init
  inputs.
- **pretrained5mrewire-e5:** confounds rewiring (pretraining and fine-tuning), lr 8e-4 and the refactor. Its
  higher found comes from rewiring's true-fingerprint fidelity, and its lower validity also comes from rewiring.
- **pretrained5mnorewire-e5:** lr 8e-4 and the refactor (shown inert above) are the confounds left against the
  precedent. Joint hydrogens are otherwise the only difference.
- **Benchmarks:** they condition on bit tokens, not on the fine-tuned spectrum encoder, so they cannot show
  reason 1. The predicted fingerprints came from different encoders (pretrained5m-e5 for pretrain-5m,
  pretrained5mrewire-e5 for norewire), and pretrain-5m was scored on the frozen pre-refactor code.
- **Joint-specific reasons:** 1, 2, 3, 6 and 7. **Not joint-specific:** 4 and 5, plus the refactor items.
