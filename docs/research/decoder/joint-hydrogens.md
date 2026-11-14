# Joint bond and hydrogen denoising ("Kakuro" rule): design

**Status, 2026-11-08.** Built as `jointh-e5`, level with `pretrained5m-e5` when added in fine-tuning only ([Decoder
pretraining at 5M](../../ongoing/autoresearch/decoder-pretraining.md)), then made part of the pretraining recipe from
`pretrain-short-jointh` and `pretrain-5m-rewire` on; it is the current design. Superseded detail: on 2026-11-07 exact
hydrogen counts raised the per-atom classes from 4 (0-3) to 7 (0-6) ([Closed backlog
ideas](../../ongoing/autoresearch/closed-backlog-ideas.md)).

Design of 2026-11-04. Scripts and logs were in the session scratchpad (`hdesign_valence_stats.py`,
`hdesign_solver_sp.py`, `hdesign_solver_sp_v2.py` and their `.log` files), CPU only. The solver probes are small
(one decoder, true formula, 4 samples per molecule): read them as direction and size, not as found-rate evidence.

Labels: **[measured]** run here; **[source]** read from a paper (link); **[estimate]** judgement.

## Summary

1. Hydrogens become a second discrete diffusion variable: per atom, 4 classes (0-3), marginal transitions with
   a **per-element** prior, the **same timestep and cosine schedule** as the bonds, and an exact factorised
   posterior in `previous`. The forward noise is **not** conditioned on the formula's H total; the total enters
   as a global input and is enforced by the final solver.
2. Coupling through three zero-initialised inputs: the noisy hydrogens' embedding, a per-atom remaining capacity
   (nearest allowed valence minus noisy bond orders minus noisy hydrogens) and a global hydrogen deficit (formula
   H minus the noisy hydrogens' sum). The existing node/pair message passing carries the rest; no new head.
3. Losses: bond CE and hydrogen CE stay (the hydrogen head becomes the clean-hydrogen predictor of the joint
   process). The valence MSE is replaced by the per-atom sum loss on the two softmaxes,
   `(E[row bond orders] + E[hydrogens] − true valence)²`, and the budget Huber by a Huber on the hydrogen
   total, `Σ E[hydrogens]` against the formula's H.
4. S and P: the training target is each atom's **true** total valence (true bond orders plus true hydrogens),
   which is exact for every element, so no closest-valence rule, soft minimum or state head is needed. At
   inference the solver chooses each atom's hydrogens and valence state **jointly from both softmaxes** and
   restricts S and P to their allowed totals.
5. Solver: hydrogens from the head's last-step logits (not the last sampled hydrogens), fused with the row-sum
   distribution of the bond probabilities; row targets are `state − H` with no slack, and the current slack solve
   is kept only as a fallback for samples where an atom is left short. Measured on the pretrained decoder: no S or
   P at an odd total (current: about 1% of samples in S/P molecules), sulfoxide endings halved (current: 8-11% of S
   atoms, labelled data 0.02%), formula match level or up 1.6 points.
6. Cost about 160 changed lines, under 1% training time, pretrained decoders load as is (new parts zero-initialised).
   The solver part (5) needs no training and can be adopted on its own first.

## Code before the change, 2026-11-04 ("current" below)

- `BondDiffusion` (`modeling/diffusion.py`): 4 bond classes, transition `Q_t = α_t I + (1 − α_t) 1 mᵀ` with the
  dataset's bond marginal `m`, cosine `ᾱ`, 50 steps; `previous` samples the factorised posterior
  `p(b_{t−1} | b_t) = Σ_{b₀} q(b_{t−1} | b_t, b₀) p̂(b₀)`.
- `GraphDenoiser` (`modeling/graph.py`): node input `valence_gap = standard valence − used bond orders` of the
  noisy bonds; a global `budget = Σ gap − H_formula`; returns bond logits and per-atom hydrogen logits
  (`self.hydrogens`, read from the final node features). Hydrogens are an output only.
- `graph_losses` (`training/lightning.py`): ring-weighted bond CE; hydrogen CE ×.1 on `implicit_hydrogens`;
  `valence` = mean over atoms of `(Σ_j E[o_ij] − Σ_j o⁰_ij)²` ×.1; `budget` = Huber of the molecule totals ×.001.
- `solve_bonds` (`inference/constraints.py`): `choose_hydrogens` takes the head's last-step log-softmax, caps it
  at `standard − 1`, and greedily moves counts until they sum to the formula; then a spanning tree of the best
  single bonds and greedy upgrades to row targets `standard − H`, with slack up to `MAX_VALENCES` (P 5, S 6)
  on any spare atom. Parity is not enforced, so an S can end at 3 or 5 and a P at 4, where RDKit adds an implicit
  hydrogen and the formula no longer matches.
- `capacity-e5` (reverted): fed `valence − H − bonds` with **true** H in training (30% shifted, 25% hidden) and
  the head's previous-step estimate at inference. The decoder used it heavily (bond loss .0198 to .0113 at t=10
  with true H) but the inference input was its own belief at an unrelated noise level, so it over-trusted it:
  found level, validity 2-3 points lower.

## Measurements

### Valence states on our structures [measured]

`hdesign_valence_stats.py`: per-atom bond-order sums from the prepared graphs, hydrogens by the
`implicit_hydrogens` rule, total = bond orders + hydrogens.

| | Labelled cache (`structures-v1-8b38dd6ea23b`, 268,643) | Pretraining cache (`pretraining-v1.1-4a732d200b2c`, 4,381,818) |
|---|---|---|
| Molecules with S | 69,131 (25.7%) | 1,238,299 (28.3%) |
| Molecules with a hypervalent S or P | 34,414 S, 3,753 P (12.8%, 1.4%) | 469,755 S, 43,199 P |
| S atoms by total valence 2 / 4 / 6 | 54.69% / 0.02% / 45.29% (77,096 atoms) | 66.72% / 1.97% / 31.32% (1.49M) |
| S atoms carrying H | 449 (0.58%; 438 thiols, 7 at valence 4, 4 at 6) | 23,871 (1.6%) |
| Molecules with P | 3,760 (1.4%) | 55,319 (1.3%) |
| P atoms by total valence 3 / 5 | 0.20% / 99.80% (3,953 atoms) | 23.37% / 76.63% (69,986) |
| P atoms carrying H | 7 (0.18%) | 8,117 (11.6%; 4,337 with 2 H) |
| Molecules whose `implicit_hydrogens` sum differs from the formula H | 0 | 12 |
| Atoms above their element's largest allowed valence (hypervalent halogens etc.) | 0 | 1,146 |
| Molecules with nonzero standard-valence budget | 38,141 (14.2%) | 512,438 (11.7%) |

- **Hypervalent S is common, not an edge case**: one labelled molecule in eight has a sulfonyl, sulfonamide,
  sulfate or sulfone S at valence 6, and nearly every P is a phosphate or phosphonate at valence 5.
- **Valence 4 S (sulfoxides) is almost absent from the labelled set** (16 atoms) because the libraries write
  sulfoxides charge-separated and `graph_of` drops charged atoms. In the raw training SMILES (277,566 unique,
  `normalized_smiles` column only), 965 contain `[S+]`, 1,054 a nitro `[N+](=O)[O-]`, 3,472 any `[N+]`; in a
  sample of 20,000 S-containing SMILES, 391 have `[S+][O-]` and 4 a neutral `S=O` sulfoxide. Side finding,
  outside this design: rewriting `[S+][O-]` as `S=O` before `graph_of` would keep about 1,000 sulfoxide
  structures as valence-4 S, and the metric's 14-character InChIKey block (connectivity and hydrogens, not
  charge) should treat both forms as the same molecule; this needs checking before any change.
- **The state follows the degree**: S at degree 1-2 is valence 2 (42,160 = 1,224 + 40,936), degree 3 is
  valence 4 (17 against 16), degree 4 and 6 are valence 6 (34,919 against 34,920); P at degree 4 is valence 5.
  The bond probabilities already say which state an S or P is in; a separate state head would learn the degree.

### Solver endings on S and P with a real decoder [measured]

`hdesign_solver_sp.py`, CPU: the `pretrain-coconut` decoder (`decoder.pt`) conditioned on bit tokens built from
each molecule's true 4096-bit fingerprint, with pretraining's 25% bit dropout and 25% false bits
(`pretraining.py:bit_tokens`). Labelled structures of 8-24 heavy atoms, which pretraining never saw (labelled keys
were removed from the pretraining cache). True formula, 50 steps from noise, 4 samples per molecule. All solver
variants run on the same final bond probabilities and hydrogen logits:

- **current**: `solve_bonds` as in the repository.
- **nearest state**: hydrogens from `choose_hydrogens`; S/P state = allowed valence nearest to expected row sum
  + hydrogens; targets `state − H`, no slack.
- **joint (no slack)**: the section-4 joint state-and-hydrogen choice from both softmaxes; targets `state − H`,
  no slack.
- **joint hydrogens, old slack**: the joint choice's hydrogens with the current targets and slack.

Seed 0, 128 molecules per group (a third, unselected group was cut short to protect the training run):

| Variant | S group: valid ↑ | formula match ↑ | S at odd total ↓ | S at valence 2 / 4 / 6 | P group: valid ↑ | formula match ↑ | S, P at odd total ↓ | found ↑ |
|---|---|---|---|---|---|---|---|---|
| current | 508/512 | 500 (97.7%) | 0/568 | 282 / 64 / 222 | 483/512 | 468 (91.4%) | 5/96, 1/548 | 16 |
| nearest state | 508 | 483 | 24 (all at 5) | 251 / 69 / 224 | 483 | 468 | 6, 0 | 16 |
| joint, no slack | 508 | 475 (92.8%) | 0 | 345 / 12 / 211 | 483 | 469 | 0, 0 | 17 |
| joint hydrogens, old slack | 508 | 500 | 2 | 284 / 62 / 220 | 486 | 473 | 2, 0 | 17 |

(S group: 128 molecules containing S; P group: 128 containing P, which also hold 96 S atoms. The S group found
1 molecule under every variant.)

- **Odd totals are rare with the current solver**: 0 of 568 S atoms in S molecules, 5 of 96 S and 1 of 548 P in
  P molecules, about 0.5% of S/P atoms and 1% of samples in S/P molecules. Each costs the formula match (RDKit adds
  a hydrogen), not validity.
- **The current slack makes sulfoxides instead**: 64 of 568 S atoms (11%) end at valence 4, against 0.02% in the
  labelled set. The joint choice from both softmaxes puts 12 there (2%): the bond probabilities do not support
  valence 4, the greedy slack upgrades create it to satisfy a neighbouring O or C. Formula still matches, so
  these are silent structure errors.
- **Dropping the slack entirely costs formula match** on S molecules (97.7% to 92.8%): when the chosen state is
  wrong, the capped spanning tree leaves atoms short. The nearest-state rule is worse than both: it lands 24 S
  at 5.
- **The joint hydrogen choice alone changes little** on this decoder (match 500 against 500, 473 against 468),
  so the head and the bonds already agree on most hydrogens. P carries hydrogens in 3.6% of samples against
  0.18% in the labelled data: the head learned P-H from pretraining (11.6% of pretraining P).

Second run, `hdesign_solver_sp_v2.py`, seed 1, 48 molecules × 4 samples per group, 4 threads (smaller because
the first run slowed training). Adds **joint with fallback**: the joint, no-slack solve, replaced by the current
solve for any sample where an atom stays short of its target.

| Variant | S group (192 samples, 228 S): formula match ↑ | S at odd total ↓ | S at valence 4 ↓ | Unselected group (192, 76 S): formula match ↑ | found ↑ |
|---|---|---|---|---|---|
| current | 181 | 4 | 18 | 180 | 3 |
| nearest state | 175 | 12 | 17 | 172 | 3 |
| joint, no slack | 178 | 0 | 7 | 177 | 3 |
| **joint with fallback** | **184** | **0** | 8 | **181** | 3 |
| joint hydrogens, old slack | 182 | 2 | 17 | 180 | 3 |

Valid was 191/192 for every variant in both groups (S group: 1 find, same for all). The exact solve reaches every
target in 179 of 192 S-group samples and 178 of 192 unselected ones (93%); the fallback handles the rest.

- **Joint with fallback is best on every count**: no odd totals, sulfoxide endings halved, formula match up
  3 samples (1.6 points) on S molecules and level elsewhere. It is the recommended solver.
- Finds are too few in these runs (true formula, 4 samples, small groups) to measure found; the gain to expect is
  in formula match and correct S states, which the found metric only sees through ranking (`formula_match`
  sorts first).

## Recommended design

### 1. Forward process for hydrogens

Per atom `i` of element `e`, `h_i ∈ {0, 1, 2, 3}` (as now; `implicit_hydrogens` clips at 3 and only one pretraining
atom is clipped). DiGress-style marginal transitions with a per-element prior `m_e` (a 9×4 table):

```
Q_t^e      = α_t I + (1 − α_t) 1 m_eᵀ
q(h_t | h₀) = ᾱ_t onehot(h₀) + (1 − ᾱ_t) m_e
q(h_{t−1} | h_t, h₀) ∝ (Q_t^e)[:, h_t] ⊙ (ᾱ_{t−1} onehot(h₀) + (1 − ᾱ_{t−1}) m_e)
p(h_{t−1} | h_t) = Σ_{h₀} q(h_{t−1} | h_t, h₀) · softmax(hydrogen logits)_{h₀}
h_T ~ m_e
```

- **Same `t` and the same `α_t`, `ᾱ_t` as the bonds**, one `t` per molecule. This is what DiGress and DeFoG do for
  nodes and edges; it keeps `graph_losses`' step draw (`FOCUS_STEPS`, `focus_fraction`) unchanged.
- **Per-element marginal, not one global marginal or uniform.** The labelled marginals [measured] are C
  .281/.338/.288/.093, N .687/.281/.033/0, O .817/.183/0/0, S .994/.006, P .998/.002, F, Cl, Br, I 1/0.
  Halogens are then never noised and O never gets 2 hydrogens: the noise never leaves chemically possible counts,
  which is the argument DiGress makes for marginal transitions and DiffMS's prior ablation supports. Compute the
  table like the bond marginals (from the same graph store, at setup for fine-tuning and pretraining), store it in
  a buffer next to `marginals`, and copy it on fit start the same way.
- **No conditioning on the formula's total H in the forward process.** A sum-preserving process (H moved between
  atoms) has no closed-form factorised posterior, and projecting each noisy sample onto the total would make the
  noisy states in training differ from the ones the sampler sees unless the same projection is applied in both,
  which then makes `previous` approximate. The total is given to the network as a global input (section 2) and
  enforced exactly once, by the solver at the end.
- **Sampling in `previous`**: generalise `transition` to take a marginal tensor (`[..., K]`, broadcast per atom)
  and share one posterior function between bonds and hydrogens; bonds keep the symmetric upper-triangle draw,
  hydrogens draw one categorical per atom, masked to padding zero. At step 1 the posterior equals the head's
  softmax, so the last sampled hydrogens are just one draw from the head.

### 2. Coupling

All three are new modules, zero-initialised (weights and biases), added to existing sums, so a pretrained
decoder's output is unchanged at the start of fine-tuning:

```
nodes   += hydrogen_input(h_t)                              nn.Embedding(4, dim), zero
nodes   += capacity(r_i / 4)                                nn.Linear(1, dim), zero
r_i      = min{v ∈ A_e : v ≥ u_i + h_i} − u_i − h_i         (A_e allowed valences; if none, max A_e − u_i − h_i)
u_i      = Σ_j o(b_t,ij)                                    (noisy bond orders, as in valence_gap)
globals += deficit(slog(H_formula − Σ_i h_t,i) / 5)         nn.Linear(1, dim), zero; slog(x) = sign(x) log(1 + |x|)
```

- **The noisy-hydrogen embedding is required**: without it the hydrogens are not a diffusion variable.
- **The capacity is the Kakuro residual of the current state**, the number the rule says must be filled. The
  network could combine `valence_gap` and the embedding itself, but `capacity-e5` showed this input is strongly
  used, and taking the nearest allowed valence makes it meaningful for S and P (a sulfonyl S at 6 bonds reads 0,
  not −4) and exposes the parity (an S at 3 reads 1). The difference from `capacity-e5`: the hydrogens are now
  noised to the same level as the bonds at every `t` in both training and sampling, so the input carries the
  information it carries at inference, and over-trust is trained out by the noise rather than by ad-hoc shifts.
- **The deficit is the column clue** (`Σ_i h_i = H`), the only formula information not already in the inputs
  (the existing `budget` uses only bonds).
- **Keep `valence_gap` and `budget`**: the pretrained weights rely on them; removing them belongs to a later
  re-pretraining, not to this comparison.
- **No new cross-module path**: hydrogens enter the node stream, and every `GraphLayer` writes node projections
  into the edges (`endpoint_sum`, `endpoint_product`) and reads edges back through attention, so after the first
  layer each pair logit sees both endpoints' hydrogens and capacities, and the hydrogen head sees all bonds.

### 3. Losses

With `p_ij = softmax(bond logits)`, `q_i = softmax(hydrogen logits)`, orders `o = (0, 1, 2, 3)`, masks as in
`graph_losses` (`symmetric` pairs, atom `mask`):

```
μ_i      = Σ_{j≠i} Σ_o o p_ij(o) + Σ_k k q_i(k)
V_i      = Σ_j o⁰_ij + h⁰_i                          (true total valence; exact for every element)
valence  = Σ_i m_i (μ_i − V_i)² / Σ_i m_i            weight .1 (trainer.valence_weight, redefined)
hydrogen_total = Huber_δ=1(Σ_i m_i Σ_k k q_i(k), H_formula), mean over molecules
                                                     weight .001 (replaces trainer.budget_weight)
graph    = ring-weighted bond CE                     unchanged
hydrogens = mean atom CE(q_i, h⁰_i)                  weight .1, unchanged
```

- **Squared per atom, Huber per molecule**: per-atom residuals are bounded (a few bond orders), molecule totals
  grow with size, as now.
- **Bond CE and hydrogen CE must stay.** The sum loss only constrains `δb_i + δh_i` (bond-row error plus hydrogen
  error); it cannot tell 2 H and 2 bond orders from 1 H and 3. Compared with the current pair
  (`δb²` + hydrogen CE) it adds the cross-term `2 δb δh`: it penalises errors in the same direction and accepts
  compensating ones, which is what the rule is about. In training it is therefore a consistency regulariser, not
  new information: the true row sums are known, so the old valence loss was already at least as informative.
- **Remove the old valence and budget losses.** The per-atom sum loss replaces the valence MSE (same scale, same
  weight), and the per-atom rule plus the hydrogen total imply the bond-order total (`Σ_i V_i − H`), so the budget
  Huber is redundant. Keeping both would double-weight the same residual.
- **Expectations, not samples**: as `project-e5` showed, fixing expected totals does not fix sampled ones. That
  is the solver's job (section 5); the loss only keeps the two heads' means consistent.
- **Weights unchanged for the first run** (.1, .1, .001): DiGress and MiDi weight edges over nodes by about 5:1
  (MiDi: bonds 2, atom types .4) [source], our bond CE 1 against hydrogen CE .1 is in that range, and changing
  weights in the same run would confound the comparison.

### 4. S and P valence states

**Recommendation: true valence in the loss; joint state-and-hydrogen choice from both softmaxes in the solver,
restricted to the allowed totals; no state head.**

- Training: `V_i` above is the true total for every atom, S and P included (and the 1,146 pretraining atoms above
  their element's maximum, which a closest-allowed rule would misstate). Closest-allowed, a soft minimum over the
  allowed set or an inequality all replace a known target with a weaker one.
- Inference: for each atom, the bond probabilities give the distribution of its row sum, `P_i(R = r)`, the
  convolution of the independent pair categoricals (`R` capped at 8, at most 80 short steps, batched). The solver
  scores every (state `v ∈ A_e`, hydrogens `k`) pair as
  `s_i(v, k) = log q_i(k) + log P_i(R = v − k)`, keeps for each `k` the best state, picks the hydrogens with the
  existing greedy sum-to-formula search on `max_v s_i(v, k)`, then sets the row target to `v* − k`.
  For C, N, O and halogens this is the head fused with what the bonds say; for S and P it chooses the state the
  bonds support. Odd totals (S 3 or 5, P 4) cannot be targets. When the exact solve leaves an atom short (7% of
  samples measured), use the current slack solve for that sample.
- Measured against the alternatives (tables above): closest-to-expected state lands S at 5 (12-24 atoms per
  run); no slack alone loses up to 5 points of formula match; the joint choice with fallback has no odd totals,
  half the spurious sulfoxides and the best formula match.
- A per-atom state head (3-way for S, 2-way for P) is rejected: the state is the degree in 99.9% of labelled S and
  P atoms [measured], which the bond softmax already carries, and the solver needs the state on the sampled graph,
  not on the network's belief.

### 5. Solver and sampler

- **Hydrogens from the head's last-step logits, fused with the bond row distribution** (section 4), not the last
  sampled hydrogens: at step 1 the sample is a single draw from the same softmax, so it only adds noise.
- **Row targets `state − H`, no slack, with the slack solve as fallback**: run the exact solve (`extra = 0`,
  spanning-tree room `used < target`); for rows where some atom ends with `used < target`, take the current slack
  solve (`MAX_VALENCES`) instead. Both are batched; the second runs on the same tensors, about 10-20 ms per 128
  samples on GPU each.
- `denoise_bonds` carries `(bonds, hydrogens)`: prior `h_T ~ m_e`, each step passes `h_t` to the denoiser and
  samples `h_{t−1}` with `previous`; returns `solve_bonds(clean, hydrogen_logits, …)` as now.
- `refine_drafts` (FRIGID repair from `refine_start`) and the cliff test from t=10/20 must noise the draft's or
  the truth's hydrogens (`implicit_hydrogens` on the draft bonds) with the same `t`, not start them from the prior.

## Cost and compatibility

- **Training time** [estimate]: the new work is O(atoms) against the O(atoms²) pair stack; under 1% per step.
  Sampling adds one per-atom categorical per step and the row-sum convolution once per sample batch.
- **Pretrained decoders**: the three new modules are separate and zero-initialised, so a decoder without them loads
  with `strict=False` and the pretrained `hydrogens` head becomes the clean-hydrogen predictor. Widening
  `globals.0` for the deficit would fail the load, which is why the deficit is its own module. The hydrogen marginal
  buffer is recomputed per dataset like the bond marginals and is not in `decoder.pt`.
- **Risk seen in design**: over-trust of the hydrogen input at small `t` (the `capacity-e5` failure); the matched
  noise level is the fix. The exact solve leaves an atom short in 7% of samples; the fallback covers it.

## Alternatives rejected

| Alternative | Why not |
|---|---|
| Uniform hydrogen prior (DeFoG default) | Produces impossible counts (F-H, O with 3 H); marginal priors are closer to the data (DiGress; DiffMS ablation) |
| One global hydrogen marginal | Same problem per element; halogens, S and P would be noised for nothing |
| Absorbing (masked) hydrogen state | Changes the posterior and the prior for one variable only; no evidence it helps here |
| Different schedules for bonds and hydrogens (MiDi's ν exponents, MolDiff's bond-first schedule) | A second change in the same run; both papers order variables where one predicts the other (MiDi: positions, then bonds, then atom types and charges). Here hydrogens are a function of bonds and valence; a hydrogens-first schedule (hydrogens acting like extended atom types) is a reasonable follow-up only if the joint run wins |
| Sum-preserving hydrogen noise, or projecting each noisy sample onto the formula total | No closed-form factorised posterior, or a projection that must be mirrored in training; the total is enforced once at the end |
| Hydrogens derived from noisy bonds (`h_t = V − u_t`) | No new information: it is `valence_gap` |
| Kakuro loss on samples' expected squared violation (`(μ−V)² + Σ_j Var o_ij + Var h_i`) | Penalises uncertainty, which CE already calibrates; it would push high-`t` predictions to overconfidence |
| Closest allowed valence, soft minimum over the allowed set, or inequality rows for S/P in the loss | Weaker than the true valence, which is known in training |
| Closest-to-expected S/P state in the solver | Measured: 12-24 S atoms per run end at 5, formula match down 6-17 samples |
| Exact state targets without fallback | Measured: formula match down up to 5 points on S molecules when the state is wrong |
| Keeping the current slack as the main solve | Measured: odd S/P totals in about 1% of S/P samples and spurious sulfoxides in 8-11% of S atoms |
| Per-atom S/P state head | State is the degree in 99.9% of labelled S/P atoms; the bond softmax already carries it, and the solver must choose it on the sampled graph |
| Differentiable valence projection after the softmax | `project-e5`: fixed expected totals, not sampled ones, 17% slower |
| Dropping `valence_gap` / widening the globals MLP | Breaks or wastes pretrained weights; revisit at re-pretraining |

## Literature

- DiGress, Vignac et al. 2023, [arXiv:2209.14734](https://arxiv.org/abs/2209.14734): nodes and edges noised
  independently with the same cosine `ᾱ_t`, marginal transitions `Q = α I + β 1 mᵀ` per variable, factorised
  posterior, loss node CE + λ edge CE; molecular extra features include each atom's current valency computed from
  the noisy graph; QM9 with implicit hydrogens.
- MiDi, Vignac et al. 2023, [arXiv:2302.09048](https://arxiv.org/abs/2302.09048): atom types, formal charges and
  bonds as categorical variables with DiGress marginal transitions, positions Gaussian; adaptive schedule
  `ᾱ_t = cos(π/2 · ((t/T + s)^ν)/(1 + s))²` with ν positions 2.5, bonds 1.5, atom types 1, charges 1 on QM9, so
  positions and bonds settle before types and charges; loss weights positions 3, atom types .4, charges 1, bonds 2.
- DiffMS, Bohde et al. 2025, [arXiv:2502.09571](https://arxiv.org/abs/2502.09571): heavy atoms fixed by the formula,
  only edges diffused with a marginal prior (best in its prior ablation), hydrogens implicit and not modelled, so
  generated molecules may miss the formula's H; plain edge CE, no valence term.
- DeFoG, Qin et al. 2024, [arXiv:2410.04263](https://arxiv.org/abs/2410.04263): discrete flow matching, one `t`
  per graph, node and edge noise and Euler updates factorised, node CE + λ edge CE; sampling-time distortions,
  target guidance and stochasticity decoupled from training.
- MolDiff, Peng et al. 2023, [arXiv:2305.07508](https://arxiv.org/abs/2305.07508): atom-bond inconsistency; bonds
  diffuse to the prior before atoms so that the reverse process places atoms first.
