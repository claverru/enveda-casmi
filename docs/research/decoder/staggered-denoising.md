# Staggered denoising of variable groups (APEX)

**Status, 2026-11-10.** Review of one paper for the graph decoder. Verdict: mostly not applicable; one idea
transfers as a low-prior experiment (a lagged clock between hydrogens and bonds). The free diagnostic that gates it
[failed both criteria](#4-result-hydrogen-ceiling-diagnostic), so the stagger experiments (2 and 3) are stopped.

Paper: Dinkevich, Chiprut, HaCohen, Lischinski, "APEX: Asynchronous Prefix Denoising for Extreme Compression",
arXiv 2610.12843 (v1, 9 October 2026, cs.CV). Read from the abstract page and the HTML full text. All experiments
are class-conditional ImageNet-512 with a SiT latent flow model; the paper does not discuss discrete data, graphs or
molecules.

## 1. Method and claims

- **Ordered latent.** A DC-AE autoencoder whose channels are split into groups b_0 … b_{L-1}. In training, a
  random prefix is kept and later groups are zeroed. The loss is computed at a lower target resolution for short
  prefixes, so early groups carry layout and later groups carry detail.
- **Staggered clocks.** One shared denoiser and a global clock τ ∈ [0, 1 + (L−1)g]. Group ℓ has local time
  t_ℓ = clip(1 + ℓg − τ, 0, 1), so earlier groups are never noisier than later ones. A group is unstarted (zeroed),
  denoising, or done (clean context). The network sees the global τ; each group is noised with its own t_ℓ.
- **Training.** Per-group velocity MSE, averaged per group so wide groups do not dominate. τ is sampled with 0.9 of
  the mass while the first group is still denoising. The input rows for later groups are zero-initialised, so the
  model starts as a first-group-only generator.
- **Sampling.** Euler steps with one network call per step, so the cost per step matches a flat model. The
  trajectory is (1 + (L−1)g) times longer at the same step size.
- **Claims.** Under 64× and 128× spatial compression, APEX beats DC-AE, DC-AE 1.5 and frequency-ordered latents at
  every channel count (f64c512 gFID 4.90 against 26.10 for DC-AE). It matches SiT-XL/2 (gFID 2.62) at about 15%
  of the training FLOPs, because the latent has 64 tokens instead of 256–1024.

### Evidence relevant to us (SiT-B/1 ablations, gFID with CFG 1.5, lower is better)

| Setting | gFID |
|---|---|
| Synchronous, hierarchical latent (g = 0) | 21.08 |
| Stagger g = .10 / .25 / .50 / .75 | 13.73 / 8.52 / 9.35 / 16.66 |
| Synchronous DC-AE (no hierarchy) | 13.27 |
| **Naive staggering on DC-AE 1.5 (no ordered latent, no clock sampler)** | **52.89** |
| Hierarchical latent, synchronous diffusion | 20.37 |
| Clock density p_L0 = 2/3 (uniform) / .9 / 1.0 | 10.87 / 8.52 / 8.12 |

Staggering helps only on a representation built so that the first group predicts the rest. On a latent that is
not ordered, it is four times worse than synchronous denoising. The order of the variables is the active ingredient,
not the stagger itself. The paper has no ablation on the number of groups. It also reports two values (8.12 and 8.52)
for its "full" setting.

## 2. What could transfer

Our decoder has no latent: atoms are fixed by the formula, and the diffused variables are the N² bond classes
(`BOND_ORDERS` none, single, double, triple) and the N per-atom hydrogen counts. Both are noised and denoised at the
**same** step: `graph_losses` (`training/losses.py`) draws one `steps` per molecule for both, and `denoise_bonds`
(`inference/generation.py`) calls `previous` and `previous_hydrogens` at the same step. The only natural "groups"
are therefore hydrogens and bonds.

### 2a. Lagged clock between hydrogens and bonds (transfers, low prior)

- **Change.**
  - `graph_losses`: draw a global step u in 1 … 50 + g with the current focus mixture. Set the hydrogen step to
    clip(u − g, 0, 50) and the bond step to min(u, 50), so hydrogens lead. Zero the hydrogen loss once its step is 0.
  - `GraphDenoiser.forward` (`modeling/graph.py`): add a second `encode_time` input for the hydrogen step, through
    a zero-initialised projection into `globals_`. A pretrained decoder then loads, and equals the old one whenever
    the two steps are equal.
  - `denoise_bonds`: loop over u from 50 + g down to 1, and advance each variable with its own step index.
    `BondDiffusion.previous` and `previous_hydrogens` work unchanged, because each variable still moves one step at
    a time while it is active.
- **Why it might raise p̂.** Per-atom hydrogen counts are a small summary of the graph (N values against N²), so
  they play the role of APEX's first group. They are also strongly predictive of bonds:
  - capacity-e5: true hydrogens cut the bond loss at t=10 from .0198 to .0113
    ([corrected validation](../../ongoing/autoresearch/corrected-validation.md));
  - the generation audit: one-step recovery from t=5 rises from 75.4% to 85.1% with true hydrogens
    ([Generation audit](../evaluation/generation-audit.md)).

  Generating hydrogens first would let the bonds condition on a nearly settled degree budget, which is APEX's
  coarse-to-fine argument applied to our variables.
- **Evidence.** Images only. +12.6 gFID points from staggering an ordered latent. In molecular diffusion, MiDi
  and MolDiff report gains from giving each variable its own schedule
  ([Cross-modal leakage](cross-modal-leakage.md#1-per-modality-noise-schedules-decide-one-modality-first)).
- **Cost.** About 40 changed lines. No extra training cost per step. Sampling takes 50 + g calls instead of 50:
  g = 12 (APEX's .25) costs 24% more sampling, or g can be absorbed by coarser steps.
- **Risks.**
  - The order may be the wrong one. [Joint-hydrogen regression](joint-hydrogen-regression.md), reason 2 (not
    checked), argues that a committed hydrogen trajectory already forces bond edits through the solver, and that
    under a predicted fingerprint a wrong hydrogen trajectory is enforced. Hydrogens-first commits them even
    earlier. The opposite order, with hydrogens lagging, is the precedent's "hydrogens follow bonds", and that
    precedent was level to slightly better (MRR .0739 against .0692).
  - APEX's own naive-stagger row shows how badly a wrong order can hurt.
  - At the focused low-noise bond steps (5–26), a 12-step lead leaves hydrogens clean for steps 5–12. This is
    capacity-e5's over-trust setting, but here the clean hydrogens are the model's own samples at inference, not a
    head estimate.
  - p̂ follows the encoder's bits (Δp̂ ≈ .3 × Δ true mass), and every decoder-side change of the last night was level
    ([encoder pretraining overnight summary](../../ongoing/encoder-pretraining.md#overnight-2026-1109-10-summary-for-the-morning)).
    Even a win on the decoder benchmark may not reach p̂.
- **Already tried?** Not as such. [Joint hydrogens](joint-hydrogens.md#alternatives-rejected) deferred
  "different schedules for bonds and hydrogens" and named hydrogens-first as a follow-up if the joint run won.
  Joint hydrogens stayed in the recipe. The only variable-wise schedule run was `scratchbf-e5` (bonds before
  3D positions), which lost; it concerned 3D, not hydrogens
  ([Decoder pretraining at 5M](../../ongoing/autoresearch/decoder-pretraining.md)).

### 2b. Not applicable

| APEX idea | Why it does not transfer |
|---|---|
| Hierarchical autoencoder with prefix dropout and resolution-aware loss | We have no latent to compress, and the pair grid has fixed size N². The compute claim (15% of FLOPs) comes from fewer tokens and has no counterpart here, so it does not help the under-trained decoder |
| Bond connectivity before bond orders (two-group split of the pair variable) | Needs a new representation, close to the absorbing-state rewrite that lost (found 4.9% against 9.9%, [decoder night](../../ongoing/autoresearch/decoder-night.md)). Given connectivity and hydrogens, the solver already fixes orders (503 of 503 rebuilt, [Generation audit](../evaluation/generation-audit.md)) |
| Ring or scaffold bonds before chain bonds | Ring membership is unknown at sampling, so the groups cannot be formed. APEX's naive-stagger row warns against unordered groups. `pretrain-short-jointh-commit30/40` shows topology is not committed early and is repaired over the low-noise steps |
| Clock density concentrated on the first group (p_L0) | This is our focus mixture. Uniform steps were worse (`pretrain-short-jointh-uniform`), and DeFoG time distortion is already the open alternative ([Topology learning](topology-learning.md)) |
| Per-group mean loss | Bond and hydrogen losses already have separate weights (`trainer.hydrogen_weight`) |
| Zero-initialised rows for new inputs | Already standard here (joint hydrogens, veto, provenance) |
| Classifier-free guidance 1.5 | Tested: s=2 gave nothing with the predicted fingerprint (`pretrain-short-jointh-cfg`) |

## 3. Ranked experiments

1. **Hydrogen-ceiling diagnostic (no training).**
   - On the incumbent fine-tune `ft-fixed-h`, with the predicted fingerprint, 503 validation molecules × 32
     samples, run two arms:
     - (a) clamp the hydrogen input to the true counts at every step and in the solver, and read p̂ and novel p̂
       against the normal sampler;
     - (b) log the share of molecules whose hydrogen head is exact on all atoms at bond step 50 (pure-noise bonds)
       and at step 1.
   - (a) bounds what any hydrogens-first order could buy; (b) shows whether the head can produce good hydrogens
     before the bonds exist.
   - Stop if (a) adds less than about .01 to p̂, or if (b) at step 50 is far below its value at step 1.
   - Sampling only; needs the GPU when training is idle (the user launches).
2. **Hydrogens-lead stagger, g = 12 steps, on the decoder-night protocol.**
   - One short pretraining (one pass over the 1.2M cache, 16 minutes), scored with
     `scripts/adhoc/benchmark_decoder.py --predicted` against the incumbent and its seed band (found ±1.7,
     Tanimoto ±.014).
   - Run only if experiment 1 passes. If it wins with the predicted fingerprint, run one 5-epoch fine-tune and
     score p̂ on 503 against `ft-fixed-h`.
3. **Hydrogens-lag stagger (bonds lead by g = 12), same protocol.**
   - Run only if experiment 2 wins with the true fingerprint but not with the predicted one, the pattern that
     reason 2 of the joint-hydrogen regression predicts.
   - It tests whether letting hydrogens follow the bonds recovers the predicted-fingerprint regime without
     dropping joint hydrogens.

Expected size: small. Decoder-side changes have not moved p̂, and the paper's evidence comes from images. Treat
experiment 1 as the decision point.

## 4. Result: hydrogen-ceiling diagnostic

**Verdict: stop.** Clamping the true hydrogens lowers p̂, and the hydrogen head is almost never exact while the
bonds are noise. Both stop criteria of experiment 1 are met.

- **Setup.** `ft-fixed-h` (`fold-0/checkpoints/last.ckpt`) loaded with the current `src`. The detector keys are
  missing and its head is zero-initialised, so the gate equals the old fixed gate (max difference 0). Fold-0
  validation, 503 molecules (218 novel), predicted fingerprint from the model's own encoder, true formula, 32 graph
  samples per molecule, sample batch 256, seed 20261101. Both conditions share the encoded tokens and the random
  stream: the clamped condition still draws the prior and every hydrogen update, then overwrites them. Script
  [probe_hydrogen_ceiling.py](../../../scripts/adhoc/probe_hydrogen_ceiling.py); rows and `summary.md` in
  `outputs/training/probe-hydrogen-ceiling/`. About 15 minutes of GPU.
- **(a) clamped.** Clamping replaces three things in `denoise_bonds`: the initial hydrogen state, the hydrogen
  input after every `previous_hydrogens` update (all 50 steps), and the hydrogen logits passed to `solve_bonds`
  (one-hot on the truth, so `joint_hydrogens` and the fallback `choose_hydrogens` both pick the true counts). True
  per-atom counts are the training targets (`graph_hydrogens`), assigned to the formula's atoms by element; atoms of
  one element are exchangeable in the denoiser.

| Condition | found ↑ | p̂ ↑ | novel p̂ ↑ | relatives p̂ ↑ | valid ↑ | formula kept ↑ |
|---|---|---|---|---|---|---|
| base | .2465 | .0634 | .0249 | .0929 | .967 | .945 |
| true hydrogens clamped | .2127 | .0393 | .0278 | .0481 | .901 | .805 |
| difference (paired, ± SE) | −.034 ± .015 | **−.024 ± .005** | +.003 ± .005 | | | |

- **(b) hydrogen head exact on every atom** (per-element multiset of argmax counts equals the truth), share of the
  base trajectory's samples: .002 at bond step 50, .027 at 30, .087 at 20, .174 at 10, .232 at step 1. With the
  formula's hydrogen total enforced (`choose_hydrogens` on the head): .013 at step 50, .254 at step 1. The head
  produces exact hydrogens only once the bonds have formed; at step 50 it is at 1% of its final rate.
- **Reading (a).** The loss is concentrated where base works: relatives halve, molecules of 10–29 heavy atoms drop
  most, and formula kept falls from .945 to .805, so the solver often cannot fit the denoised bonds to the clamped
  counts. The joint-hydrogen decoder has never seen clean hydrogens beside noisy bonds (training noises both at one
  step), so (a) measures this decoder, not a hydrogens-first one trained with the lead. A noised-truth oracle
  (true counts forward-noised to each step's level, which is in distribution) was not run. It would not change the
  verdict, which (b) carries on its own.

