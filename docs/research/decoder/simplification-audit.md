# Graph decoder simplification audit

**Status, 2026-11-08.** Tested with short pretrainings on the [decoder
night](../../validation/runs/decoder-night.md). Passed as removals: R2 (`-nocycles`), the pair walk counts
(`-nowalks`) and P1, RRWP replacing I1-I5 (`-rrwp`, also level on rewire-lr8). None was ported: `src` keeps the
original structural features, `valence_gap`, `endpoint_product`, `ring_weight` 4 and the valence and hydrogen-total
losses ([backlog](../../backlog/closed-ideas.md#dropped-2026-12-03-upstream-model-training)). A rollout variant of A1 was level and A2
(absorbing diffusion) worse; R1 and R3-R9 were not run. Superseded: the ring diagnosis in section 1 (the decoder night
traced the ring excess to the formula-conditioned prior) and the advice against joint hydrogens, which joined the
recipe from `pretrain-short-jointh` on.

Audit of 2026-11-04 from code reading, the benchmark logs (`outputs/benchmark/*.log`), scratchpad ring
diagnostics (`rings_*_analysis.log`, `rings_oracle.log`, `rings_probe128_analysis.log`) and the `src-jointh-e5`
snapshot. Literature claims marked *(recalled)* come from memory; check them before citing.

## How strong the evidence is

- Early decisions (cycles-e5, pairs-e5, focus-e5) rest on cliff tests over **128 molecules**. At 50% found the
  standard error is about 4.4 points, and at 2% it is about 1.2 points.
- `val/found` on 503 molecules has a standard deviation near 0.7 points at 2.5%.
- Decoder benchmark (485 molecules, 16 samples, true fingerprint): the standard error is about 1.3 points. The
  measured seed band is wider. `pretrain-short-base` found 8.0% and its seed-1 rerun found 9.7%, so found moves
  1.7 points between training seeds. Seed to seed, the less noisy columns moved: Tanimoto .369/.383, valid
  88.5/88.8, kept 93.4/94.5, 7+-ring 68.9/68.3, bridged 61.4/60.6. **Ring and bridge shares moved under 1 point,
  which makes them the sharpest readout for ring-related changes.**
- Most decoder components were added inside bundles. Only one was ever tested alone, and that test was null
  (cycles-e5).

## 1. Inventory

### Inputs on the noisy graph (`modeling/graph.py`)

| # | Component | What it does | Added / why | Evidence | Overlaps with |
|---|---|---|---|---|---|
| I1 | Per-atom 3/4/5-cycle counts (`cycle_features` → `counts[:, :3]`) | Closed-walk diagonals of A³, A⁴, A⁵ with DiGress-style corrections, /10, clamped at 1 | cycles-e5, to help the cliff | **Tested alone, null**: t=10 27%→27%, t=20 0.8%→0.8%, Tanimoto .18→.18 (128 molecules). Kept only "as it costs nothing" | Pair-walk diagonals A³ᵢᵢ, A⁴ᵢᵢ, A⁵ᵢᵢ (I3 includes i=i pairs); degree is in I7 |
| I2 | Six-walk per atom + global cycle totals (`walks`, `totals`) | log1p(A⁶ᵢᵢ); graph sums of I1/k and I2/50 into the globals | cycles-e5, same bundle as I1 | Same null result | Every layer's `summarise(nodes)` already pools mean and max of node features into the globals |
| I3 | Pair walk counts A², A³, A⁴, A⁵ (`pairs[..., :4]`) | log1p(walk counts)/3 on every pair, diagonal included | pairs-e5: "a bond is a pair decision" | Alone against focus-e5: t=10 48%→56% (n=128, about 1.8 SE), t=20 2.3%→1.6%, Tanimoto .21→.21, val/found 1.4%→1.2%. Weak. A removal test is running now | The smallest k with Aᵏᵢⱼ>0 is the graph distance for d≤5, so walks and I5 overlap there; A²/A³ on bonded pairs carry what I4 flags |
| I4 | Strain flags (4 pair channels) | 3-ring or 4-ring bond × {double, triple}, from `small_rings` | "Ring inputs" in features-e5 / light-e5 | Bundled with neighbour inputs, ring loss weight, Tier A and a new encoder; features-e5 was stopped inconclusive. Never isolated | I3 plus the bond embedding plus the edge MLP (an AND of "A²ᵢⱼ>0" and "order=2" is learnable); R1; the `implausible` filter |
| I5 | Graph-distance one-hots 1–8 plus a "beyond" bin | BFS by repeated A products | pretrain-coconut, "DualLGD-style", with I12 | Bundled with 1.2M-structure pretraining (pretrained-e5: graph found 3.8%→6.2%). Never isolated | I3 for d≤5; the d=1 bin equals "bond>0" from the bond embedding; the "beyond" bin mixes d>8 with disconnected, which I6 separates |
| I6 | Fragment features | Per-atom component size/heavy-atom count; global log(fragments−1) | "Connectivity input" in live-b128 / budget-light-e5 | Bundled (budget-light-e5 also changed encoder caching, batch size, budget and formula vote). budget-b128-e5: forcing the fragment input at sampling **did not change validity** (16 vs 18 of 96) | The solver's spanning tree guarantees connectivity; I5's "beyond" bin |
| I7 | Neighbour features (element × bond-order counts) | Per atom: (bonds==o) @ one-hot(elements), /4 | features-e5 / light-e5 | Bundled, never isolated | Gives counts, which softmax attention cannot sum. **I8 is an exact linear function of I7** |
| I8 | Valence gap | (V[atom] − Σ orders)/4 | Before the log | Never isolated | `used = Σ_o o·Σ_e I7[o,e]` and V[atom] comes from the atom embedding, so `Linear(I7)` already represents it exactly: fully redundant |
| I9 | Budget global | sign·log1p(Σ free − H)/5, i.e. 2·(missing bond orders) | "Hydrogen budget" in live-b128 / budget-light-e5 | Bundled. Biased for S/P: 14% of true graphs have nonzero budget, mostly −4 | Unsaturation (I10) up to the noisy bond count; Σ of I8 over atoms |
| I10 | Formula globals: H, heavy count, unsaturation | Scalars into the globals MLP | Early | Not in question | I9 |

### Layer and heads

| # | Component | What it does | Added / why | Evidence | Overlaps with |
|---|---|---|---|---|---|
| I11 | DiGress-style layer: edge FiLM on attention, per-head q⊙k scores → `edge_out`, global FiLM, edge MLP | Core | Before the log | — | The q⊙k → edge path is already a bilinear endpoint term (see I12) |
| I12 | Endpoint bond updates (`endpoint_sum` uᵢ+uⱼ, `endpoint_product` vᵢ⊙vⱼ) | Node→edge terms in every layer | pretrain-coconut, from DualLGD | Bundled with pretraining and I5. Never isolated | The product term duplicates q⊙k (per dimension, edge-modulated) feeding `edge_out`. The sum term is new |
| I13 | Residual `one_hot(bonds)` on logits and symmetrisation | Current state as a logit prior | Early | — | — |
| I14 | Hydrogen head (CE, weight .1) | Per-atom H 0–3 from the final node features; used only by the solver | hydrogen-e5 | Bundled with the solver (S3). Against dropout-e5: valid 69%→88%, formula match 30.9%→82.2%, found 4.2%→4.0%, MRR .0324→.0321. **Inference-only constraint solver without a head on the same dropout-e5 weights (`diagnose_constraint.py`): valid 69.5%→93.9%, formula match 30.2%→86.9%, found 2.6%→2.8%.** So the head is not shown to beat the per-atom-limit-plus-total solver | V−H equals the true bond row sum for standard-valence atoms, which is the same target as L2 |

### Losses (`training/lightning.py:graph_losses`, also used by pretraining)

| # | Component | What it does | Added / why | Evidence | Overlaps with |
|---|---|---|---|---|---|
| L1 | Bond CE over all pairs | Core | — | — | — |
| L2 | Ring-pair weight 4× | CE weight on pairs that are **noisy-graph** bonds inside 3/4-rings, which is mostly fake triangles from the noise | features-e5 / light-e5 ("4x small-ring loss") | Bundled, never isolated | I4 and Tier A target the same small strained rings. The real ring error is **7+ and bridged**, which it does not touch |
| L3 | Valence loss (MSE on expected row sums, weight .1) | Soft per-atom degree matching | Before the log; no record | Never isolated. project-e5 (projection to valence) showed that fixing *expected* totals does not fix sampled ones | L4 (its sum), I14 (same per-atom quantity), S3 (enforces it exactly) |
| L4 | Budget loss (Huber on total expected bond orders, weight .001) | Soft total matching | "Hydrogen budget", live-b128 | At .1 its gradient was 36× the graph gradient and validity fell to 8%; at .001 it rode in a bundle. At .001 its gradient is still roughly ⅓ of the graph gradient by the logged ratio. Never isolated | Sum of L3 residuals; S3 enforces the total exactly; the joint design calls it redundant |
| L5 | Hydrogen CE | See I14 | | | |
| L6 | Focused steps (80% of molecules at t=5–25) | Training time distribution | focus-e5 | t=10 44%→48% at n=128 (noise level); kept since | Not a redundancy; out of scope |

### Diffusion, sampling and solver

| # | Component | What it does | Evidence / notes |
|---|---|---|---|
| S1 | Marginal discrete bond diffusion, 50 cosine steps, data bond marginals | Fake bonds drawn from the marginal: 3.3 fake distance-2 pairs per sample at t=50 | Fake bonds create the spurious small rings that I1–I4 and L2 help the model recognise |
| S2 | Independent per-pair reverse sampling | `previous` samples each pair separately | Each ring closure is decided pairwise. See the ring findings below |
| S3 | Solver (`solve_bonds`): integer hydrogens summing to the formula, max spanning tree on log p(single)−log p(none), greedy order upgrades until each atom reaches V−H, with P/S slack | hydrogen-e5 | Valid 88–97%, kept 93–97%. The generation audit found that decoding the sampled or argmax graph instead changes nothing or hurts |
| S4 | Tier A `implausible` | 12 SMARTS, strained small rings, small-ring triples and allenes, bare P(V) | Rejects 0 of 30,000 training and 0 of 503 validation structures, so it is safe. It is the decoding backstop |

### Ring diagnostics that matter for the grouping (scratchpad logs, earlier checkpoint)

- From **noised truth** the x0-prediction's 7+ rings fall to 0.06 per sample by t=1 (truth 0.05). In
  **generation** they stay at 0.71–0.81 per sample from step 10 down, and 0.87 end up in the final state; most of
  them are closed in the last 10 steps. So the 7+-ring excess is a generation-trajectory, prediction-coherence
  failure. It is not missing information about the noisy graph that a better input feature could supply.
- The solver adds about 0.18 7+ rings and 0.32 bridgeheads per sample over the argmax graph (0.973 against 0.789;
  1.846 against 1.528), because its order upgrades close leftover valence on any pair.
- Banning 7+ rings at decoding ("baseline guarded") removed them all, left found unchanged at 10.3%, and cut
  valid from 97% to 90%. Ring errors are symptoms of a wrong scaffold. **Ring-targeted inputs and loss weights
  are therefore unlikely to move found, which makes removing them low-risk.**

## 2. Accretion groups and a candidate C for each

### G1. Structural encoding of the noisy graph: I1, I2, I3, I4, I5, I6 (seven functions, five ad hoc scales)

All six are functions of powers of the noisy adjacency, computed three times over: `small_rings`, `cycle_features`
and `distance_features` each rebuild A², A³ and so on, and `small_rings` runs again in the loss.

- Cycle counts duplicate the self-pair walk diagonals.
- Walks duplicate distances for d≤5.
- Strain flags are an AND of walk counts and bond order.
- Fragments duplicate the "beyond" bin plus the solver's spanning tree.
- None of them sees a 7+-cycle at node level: the node features stop at the A⁶ diagonal and the pair walks at A⁵.

**C: one relative random-walk tensor (RRWP).** With M = D⁻¹A on the noisy graph, use Pᵢⱼ = [I, M, M², …, M^{K−1}]ᵢⱼ,
K≈16, in float32.

- The pair channels replace I3, I4 and I5.
- The diagonal Pᵢᵢ (RWSE) replaces I1 and I2, through a node projection.
- M^{K−1}ᵢⱼ>0 covers reachability within K, which replaces most of I6.
- No log or clamp constants: the entries are probabilities in [0, 1].
- It sees cycles and closure distances up to K−1, which covers 7–15-membered rings.
- Cost: 15 batched 80×80 products, against about 20 now.

Precedent:

- GRIT (Ma et al., ICML 2023) introduces RRWP and shows that an MLP on RRWP can express shortest-path distance
  encodings (Graphormer's SPD bias).
- RWSE (Dwivedi et al., ICLR 2022) shows that landing-probability diagonals encode cycle structure.
- DeFoG (Qin et al., ICML 2025) uses RRWP as its extra features in place of DiGress's cycle-count and spectral
  features, at lower cost *(recalled)*.
- The current I1/I2 design is DiGress's "extra features": k=3–5 cycles per node, k=6 at graph level, and the
  connected-component count, which matches I6 *(recalled)*.

### G2. Count consistency: I8, I9, L3, L4, I14/L5, S3

Six mechanisms push toward correct valence and hydrogen totals.

- S3 alone enforces them exactly at the end.
- L4 is the sum of L3's residuals.
- L3 and the hydrogen CE supervise the same per-atom quantity, V − row sum, through two heads.
- I8 is linear in I7.
- `project-e5` and `diagnose_constraint` both showed that exact counts do not find more molecules; "the failure
  is the scaffold".
- The joint-hydrogen variant (jointh) is another accretion on this group. It adds 3 inputs, a hydrogen noise
  process, a sum loss and a total loss, and a solver with slack fallback. Its result: found within the seed band,
  kept +1.3 points over the second seed.

**C: cross-entropy only, with the solver as the single count mechanism.** Train with bond CE plus, at most, the
hydrogen CE. Drop L3, L4 and I8. Keep I9, since it is the only input that tells the model the leftover bond-order
budget.

A stronger version also drops the hydrogen head. The solver then uses per-atom maximum valence and the formula's
bond-order total (the `diagnose_constraint.py` design, which matched the head's validity and formula match on
dropout-e5).

Precedent: DiGress, MiDi and DeFoG train on cross-entropy alone, with edge weighting only. DiffMS (DiGress-based,
heavy atoms fixed by the formula) likewise uses no valence loss *(recalled)*. Validity there comes from decoding,
which matches the user's "learn over constrain, keep decoding constraints as backstop": here the backstop is
exact.

### G3. Small strained rings: I4, L2, S4 (plus the small-ring half of I1)

These are three layers aimed at 3/4-rings and strain. L2 mostly teaches "delete fake noisy triangles", which the
CE already rewards. The measured problem is 7+ rings and bridges (46–69% of samples against 4.5% true), and
guarding against those at decoding did not change found.

**C: keep only S4** as the decoding backstop. Let structural encoding (G1, or RRWP) carry ring membership. Use plain
CE.

### G4. Node→edge coupling: I11's q⊙k→edge path and the I12 product term

Both are bilinear endpoint interactions written into the edges. **C: keep q⊙k plus the endpoint sum, and drop
`endpoint_product`.** Small, but it removes a duplicate.

### G5. Global summaries: I2's totals, I6's global count, I10/I9

These are pre-computed graph sums. Each layer already pools node and edge features (mean and max) into the
globals. **C: drop the precomputed structural totals** and keep only the formula scalars (H, heavy, unsaturation)
and the budget. This folds into G1 if RRWP lands.

### G6. The real ring failure

Prediction-level incoherence under independent per-pair sampling (S2), plus valence-sink closures by the solver,
is a different problem from what G1–G3 address. Candidate C mechanisms:

- (a) Self-conditioning on the previous x0 estimate: soft bond probabilities, or RRWP of the soft adjacency, fed
  back in as pair channels. Tested once, on pre-pretraining code (selfcond-e5, level).
- (b) Absorbing (masked) bond diffusion instead of marginal noise. In training the noisy graph is then a true
  subgraph, so I4, L2 and much of I6 lose their purpose. Precedent: D3PM absorbing (Austin et al. 2021), MDLM
  (Sahoo et al. 2024); FRIGID itself is a masked diffusion over SAFE. The risk is no self-correction, which
  ReMDM-style remasking addresses.

Both are additions or replacements of the process, so they rank after the removals.

## 3. Ranked single-change experiments for the overnight loop

### Protocol

- Each run: incumbent code with one change, a 16-minute short pretraining (one pass over `pretraining-v1.1-4d3304373b54`,
  seed 0), then `benchmark_decoder.py`. About 21 minutes a run, roughly 2.8 runs an hour.
- Reference: the mean of `pretrain-short-base` and `-s1` (true fingerprint): found 8.85% (band 8.0–9.7), Tanimoto
  .376, valid 88.7%, kept 94.0%, 7+-ring 68.6%, bridged 61.0%.
- **Removal passes** if true-fingerprint found ≥ 7.5%, Tanimoto ≥ .36, valid ≥ 87.5%, kept ≥ 93% and the ring
  shares are no more than 2 points worse.
- **Replacement or addition counts as a gain** only above found 10.5%, Tanimoto .395, or ring shares more than 2
  points better. Confirm any gain with seed 1.
- Two passing removals that overlap each other (marked "mutual" below) also need one joint run, because each can
  look redundant only while the other is still present.
- The benchmark does not log 3/4-ring shares; adding that column (via `$scripts-maintainer`) would make R3 and R4
  readable.

### Experiments

| Rank | Change (exact components) | Expected effect | Risk |
|---|---|---|---|
| R1 | **Drop valence-gap input I8** (`valence_gap`, `gap`; `free` stays for the budget) | Identical within noise: exactly linear in I7 plus the atom embedding | Very low |
| R2 | **Drop per-atom cycle counts and the six-walk, I1+I2**: `self.cycles`, the `counts`/`walks`/`totals` outputs and the 4 global inputs. A⁶ is no longer computed | Level. The only isolated test was null, and the self-pair walk diagonals remain. Slightly faster | Low. Mutual with the running pair-walk removal: if both pass, run the joint removal (or go straight to P1) |
| R3 | **Drop strain flags I4** (4 pair channels; `small_rings` stays for L2) | Level. Learnable from A²/A³ plus bond order; S4 backstops | Low. Mutual with the pair-walk removal: without walks or flags, bonded pairs carry no triangle signal |
| R4 | **Drop ring-pair weight L2** (`ring_weight`, the `small_rings` import in the loss) | Level found; uniform CE may lower loss on other pairs. Watch 3/4-ring counts and valid | Low to medium: more small rings, which S4 partly rejects |
| R5 | **Drop budget loss L4** (`budget_weight`) | Level; maybe slightly higher valid, since L4 pulls about ⅓ of the graph gradient | Low |
| R6 | **Drop valence loss L3** (`valence_weight`) | Level found; kept may slip about 1 point (jointh's kept gain hints that count consistency affects kept). If R5 and R6 both pass, run them jointly as "CE only" | Low to medium |
| R7 | **Drop fragment features I6** (`self.fragments`, the global count) | Level: the solver guarantees connectivity, and forcing the input at sampling was already inert. Saves 7 matrix squarings | Low |
| R8 | **Drop `endpoint_product`** (keep `endpoint_sum`) | Level: duplicates the q⊙k→edge path | Low |
| R9 | **Drop the hydrogen head and its CE (I14/L5)**; solver per `diagnose_constraint.py`: per-atom max valence, the formula's bond-order total, P/S slack, RDKit implicit H | Level found (2.6%→2.8% as an inference-only change); valid and kept within about 2 points | Medium: the head's CE may act as an auxiliary signal on the trunk, and the S/P slack logic returns |
| P1 | **Replace I1–I5 (and I6 if R7 passed) with RRWP, K=16**: one pair projection of K channels, one node projection of the K−1 diagonal entries | Level found, cleaner code; possibly lower 7+-ring and bridged shares, since 7–15-cycles become visible. Run it after R2, R3, R7 and the running walk test: if they pass, P1 is the replacement that keeps the information; if one fails, P1 tests whether RRWP carries it | Medium: degree-normalised probabilities lose raw counts (I7 still gives degree); new pretraining needed |
| P2 | **CE-only consolidation**: R1+R5+R6 together, if each passed | Confirms that G2 collapses into the solver | Low after the singles |
| A1 | **Self-conditioning**: previous step's soft bond probabilities as 1 extra pair channel (zero-initialised; 50% of training steps get a no-grad first pass) | Targets the generation-trajectory 7+-ring excess; read it from the ring shares | Medium: about 1.5× step cost, so pretraining sees fewer structures in 16 minutes. Compare at equal steps, not equal time, or note the confound. Level on old code (selfcond-e5) |
| A2 | **Absorbing-state bond diffusion** replacing marginal noise (S1), with a mask class on pairs | Would make I4, L2 and the rest of I6 purposeless; FRIGID's success argues for it | High: largest code change, loses self-correction, and the posterior and sampler change. Better as a planned design than an overnight item |

### Not recommended

- **Adopting jointh.** It adds more than it removes, for found within the seed band and +1.3 kept. If kept
  matters, R9's alternative or the "formula-kept repair" backlog idea (60 of 62 mismatches fixed by a hydrogen
  transfer) gets the kept points without a second diffusion process.
- **Dropping I7 neighbour counts.** They carry counts that attention cannot compute, and after R1 they also carry
  valence.
- **Dropping the formula globals (I10).** They cannot be derived from the other globals.

## Likely end state if the removals pass

- **Inputs:** atom embedding plus neighbour counts; bond embedding plus RRWP; globals of time, H, heavy count,
  unsaturation and budget.
- **Losses:** bond CE, plus hydrogen CE only if R9 fails.
- **Decoding:** solver, then Tier A.

That is about 70 fewer lines in `graph.py`, three config fields gone (`ring_weight`, `valence_weight`,
`budget_weight`) and five scale constants gone.
