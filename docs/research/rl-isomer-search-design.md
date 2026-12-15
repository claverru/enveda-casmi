# CleavageRL: Spectrum-Grounded Reinforcement Learning & Search for Constitutional Isomer Elucidation

**Status:** Design specification (2026-12-12, read-only design; revised through two adversarial red-team passes). Nothing trained or run yet.
**Scope:** End-to-end research and engineering design for a reinforcement learning and seeded search system that edits an initial constitutional isomer $G_0$ (database rival, de novo draft, BRICS/derivative candidate, or controlled-distance isomer) into the true molecule $G^*$ under a fixed molecular formula $F$, conditioned on a constant set of MS/MS spectra $S$. Built directly on `PointwiseCleavageScorer` (branch `idea/cleavage-contrastive`, worktree `../enveda-CASMI-cleavage-contrastive`, `src/enveda_casmi/ranking/contrastive.py`) alongside listwise `CleavageRanker v2` and strictly out-of-fold 5-fold predicted fingerprints.

Tags follow repository conventions: **[code]** verified in repository source, **[local]** measured in local artifacts or docs, **[lit]** established in published literature, **[est.]** engineering estimate, **[check]** assumption to confirm empirically before scaling.

---

## 1. Motivation, Problem Framing, and Scope Boundaries

### 1.1 Why Iterative Graph Editing + Search
Our current elucidation stack hits two complementary ceilings on novel natural products ([Class-3 candidates](../ongoing/class3-candidates.md)) **[local]**:
- **One-shot de novo noise and topology cliffs:** `GraphDenoiser` (44.8M) and `MS-GPT` (150M) drop sharply when predicted Morgan fingerprint cosine falls below ~0.70 (`out86_tz`: 0/19 baseline vs. 16/19 with oracle FP) and suffer topological collapse on large natural products ($\ge 35$ heavy atoms).
- **Near-miss availability:** Existing channels routinely land *near* $G^*$ without hitting exact `metric_key`: locally, 62% of novel COCONUT molecules lie 1 chemical edit from a known structure, and 69% have a top-8 retrieved neighbor within 6 edits **[local]**. One-shot decoders cannot inspect *which specific MS/MS peaks* a draft fails to explain or *which labile bonds* should have fragmented but did not.

**Core formulation:** Treat structure elucidation as a **goal-conditioned discrete graph-editing MDP** over the constitutional isomer space $\mathcal{I}(F)$ of a fixed molecular formula $F$:
- **Constant episode context $S$:** Up to `MAX_SPECTRA = 8` query MS/MS spectra (peaks, adducts, collision energies, precursor survival), encoded **once** per episode into `SpectrumCache`, optionally paired with strictly out-of-fold 5-fold predicted Morgan fingerprint probabilities $\hat{p}(S)$.
- **Mutable state $G_t$:** A valid, connected Kekulized heavy-atom graph $(a, B_t, h_t) \in \mathcal{I}(F)$ conserving the exact molecular formula.
- **Actions:** Exact-formula, chemically valid, analytically invertible graph edits partitioned into **4 mutually disjoint, 1-to-1 bijective branches** (`STOP`, `1-Bond Transfer`, `2-Bond Switch`, `Hypervalent`).
- **Neural engine:** Shares the perception backbone of `PointwiseCleavageScorer` (GeMS-A spectrum backbone, pair-aware `GraphEncoder`, and fragment-to-peak transformer), adding **Spectrum-to-Graph Evidence Injection** so matched peaks, unmatched labile fragments, and unexplained peaks project directly onto atoms and bonds.
- **Test-time inference:** Seeded batched beam/tree search starting from existing retrieval, derivative, BRICS, and de novo candidates across the top 1–2 predicted formulas, using **multi-signal verification** (5-fold predicted-FP log-odds + listwise `CleavageRanker v2` + `PointwiseCleavageScorer` + downstream `GLACIER`/`SpecFlux`) rather than trusting a single weak pointwise scorer.

### 1.2 Explicit Scope Boundaries
- **Neutral heavy-atom graphs (`C, N, O, F, P, S, Cl, Br, I`, $6 \le N \le 80$):** Inherited from [`graph_of`](../../src/enveda_casmi/chemistry.py) **[code]**. Permanently charged structures (nitro `-[N+](=O)[O-]`, N-oxides, azides, betaines, quaternary ammoniums) are outside this representation—measured at **2.0%** (`9/450`) of `bench-main` and **3.3%** (`5/153`) of `bench-ead-confirm` **[local]**—and remain routed to SMILES/SAFE/derivative channels.
- **RDKit default-valence representability:** Structures whose RDKit `molecule_from_graph` smallest-fit valence sum differs from total $n_H$ (rare bracket P/S/I hydrides such as `O=[PH2]c1ccccc1`, ~0.002% of pool **[local, closed-ideas.md](../backlog/closed-ideas.md)**) are excluded from RL training/eval targets so graph state and RDKit decode agree 100%.
- **Formula prediction stays upstream:** Formula top-1 is already 90–93% (top-4 95.5%) **[local]**. Keeping $F$ fixed per episode enforces exact stoichiometric invariants; top-2/top-3 formulas are handled by parallel episodes.

---

## 2. Literature Synthesis & Lessons Adopted

### 2.1 Constitutional Isomer Markov Chains & Graph Realization Theory
- **Faulon (1996)** (*Stochastic Generator of Chemical Structure, 2. Using Simulated Annealing To Search the Space of Constitutional Isomers*, *J. Chem. Inf. Comput. Sci.* 36, 731–740) introduced bond-order displacement / 2-switch moves on molecular adjacency matrices to explore constitutional isomer space via simulated annealing **[lit]**.
- **Taylor (1981)** proved that *connected* simple graphs with a fixed degree sequence form a connected state space under connectivity-preserving 2-switches; **Chungphaisan (1974)**, **Billington (1985)**, and bounded-multiplicity multigraph switch-chain analyses extend realization theory to $b_{ij} \le 3$ **[lit]**.
- **Chemistry completeness nuance:** Moves conserving $\sum b_{ij}$ alone (`1-Bond Transfer` + `2-Bond Switch`) cannot traverse **hypervalent valence changes** (`S(II) ↔ S(IV) ↔ S(VI)`, `P(III) ↔ P(V)`, `I(I) ↔ I(III) ↔ I(V)`), which share the exact same molecular formula despite differing $\sum b_{ij}$ (e.g., `C6F5-S-O-C6F5` vs. `C6F5-S(=O)-C6F5` at $n_H = 0$, or `P(OMe)3` vs. `O=P(OMe)2Me`). Adding **Oxidative Insertion / Reductive Extrusion** alongside **Hypervalent Boundary Steps** closes every hypervalent disconnection, including $n_H = 0$ molecules.

### 2.2 De Novo MS/MS Structure Elucidation
- **MassSpecGym** (Bushuiev et al., NeurIPS 2024) established MCES-split benchmarks and highlighted shortcut learning in MS/MS models **[lit]**.
- **MSNovelist** (Stravs et al., 2022), **MADGEN** (2025, scaffold retrieval + spectrum-attended growth), **DiffMS** (Bohde et al., 2025, formula-restricted DiGress graph diffusion), and **MARLIN** (2026, formula-free mass-shell block diffusion) established graph-native constrained generation as superior to unconstrained SMILES decoding, while showing one-shot generation still struggles on out-of-distribution isomers **[lit]**.
- **OMG** (2025, REINVENT4 + RL for MS/MS) and **SI-DQN** (Gao et al., 2026) motivate RL over spectroscopic evidence, but lack exact formula invariants and fragment-to-atom cleavage attribution **[lit]**.

### 2.3 Molecular Graph-Editing RL & Reward Overoptimization (Goodhart's Law)
- **MolDQN** (Zhou et al., 2019), **GCPN** (You et al., 2018), **MARS** (Xie et al., ICLR 2021), **MIMOSA** (Fu et al., AAAI 2021), **GEGL** (Ahn et al., NeurIPS 2020), **REINVENT 4** (Loeffler et al., 2024), and **Augmented Memory** (Guo & Schwaller, *JACS Au* 2024) **[lit]**:
  - **PMO Benchmark** (Gao et al., NeurIPS 2022): Naive RL from scratch loses to simple genetic/MCMC baselines under realistic query budgets; replay/inception buffers (*GEGL*, *Augmented Memory*) and diversity filters (*REINVENT 4*) are load-bearing **[lit]**.
  - **Renz et al. (2019/2020)** (*On Failure Modes in Molecule Generation and Optimization*) and **Gao et al. (2023)** (*Scaling Laws for Reward Model Overoptimization*, ICML 2023): Optimizing an RL policy directly against a learned proxy scorer reliably triggers Goodhart's Law—agents find strained OOD graphs that maximize the proxy while collapsing on an independent control oracle **[lit]**.
- **Adopted safeguards:**
  1. Train RL strictly on **ground-truth verifiable rewards against $G^*$**, never on $s_\theta(S, G)$.
  2. Run a **Day-1 Zero-RL Search Baseline** (Milestone 1: Faulon-style SA / beam search over our exact move set guided purely by 5-fold FP Bernoulli + `CleavageRanker v2`) before training RL, so learned policies must prove real lift over unguided search.
  3. Keep independent verifiers (`CleavageRanker v2`, `GLACIER`, `SpecFlux`) as test-time control oracles, and refresh $s_\theta$ offline with capped plausible hard negatives.

### 2.4 Backward Generation, Single-Agent Planning, and RLVR
- **DeepCubeA / Autodidactic Iteration** (McAleer et al., 2019; Agostinelli et al., *Nature Machine Intelligence* 2019): Backward scrambles $d = 1 \dots K$ defeat sparse-reward cold starts, but scramble-only training suffers severe **distribution shift** against forward search states **[lit]**.
- **AlphaTensor** (Fawzi et al., *Nature* 2022): Solved single-agent combinatorial cold starts by **mixing reverse-generated supervised demonstrations with online acting trajectories** in one loop **[lit]**.
- **Expert Iteration (ExIt)** (Anthony et al., NeurIPS 2017) and **Self-Imitation Learning (SIL)** (Oh et al., ICML 2018): Distilling newly discovered exact-hit trajectories into the policy accelerates multi-step competence on deterministic state spaces **[lit]**.
- **Gumbel AlphaZero / MuZero** (Danihelka et al., ICLR 2022): Standard PUCT fails to guarantee policy improvement under small simulation budgets ($N_{\text{sim}} \in [2, 32]$) on large action spaces, whereas **Gumbel-Max sampling without replacement + Sequential Halving** guarantees monotonic improvement **[lit]**.
- **PBRS & Time-Limit Theory:** **Ng, Harada & Russell (ICML 1999)** proved $F = \gamma \Phi(s') - \Phi(s)$ preserves optimal policies; **Grześ (AAMAS 2017)** proved true absorbing terminals require $\Phi(s_{\text{term}}) = 0$; **Pardo et al. (ICML 2018)** (*Time Limits in Reinforcement Learning*) proved artificial horizon truncations must **not** be treated as absorbing terminals (keep $\gamma\Phi(s_T)$ and bootstrap $V(s_T)$) **[lit]**.
- **RLVR Policy Optimization (2024–2025):** **GRPO** (Shao et al., 2024), **RLOO** (Ahmadian et al., 2024), **Dr. GRPO** (Liu et al., 2025), and **DAPO** (Yu et al., 2025) exposed vanilla GRPO biases and motivate three fixes adopted here: constant-horizon loss normalization (no length drift), **Clip-Higher** asymmetric clipping ($\epsilon_{\text{low}} = 0.20, \epsilon_{\text{high}} = 0.28$), and **Dynamic Filtering** of zero-variance groups **[lit]**.
- **Why not Non-Acyclic GFlowNets (Brunswic et al., 2024; Morozov et al., ICML 2025)?** Reversible isomer edits form cyclic state graphs where GFlowNet trajectory balance requires auxiliary backward policies and cycle-handling losses to sample proportionally to $R(G)$. Our metric is **MRR@25** (finding exact $G^*$ in top 25), where programmatic visited-set pruning + diversity-capped beam search + RLVR is simpler, faster, and directly aligned with the metric.

---

## 3. Formal MDP Specification

### 3.1 State Representation & Invariants
For a molecule with formula $F$ and $N \in [6, 80]$ heavy atoms:
- **Constant episode context:**
  - `SpectrumCache` from up to `MAX_SPECTRA = 8` spectra (`query`, `ctx`, `peak_tokens`, `peak_valid`, `peak_score`, `z_s`).
  - Optional (modality-dropped during training) strictly out-of-fold 5-fold predicted Morgan fingerprint $\hat{p}(S) \in [0, 1]^{4096}$ with validity flag `fp_valid ∈ {0, 1}`.
- **Mutable state $G_t = (a, B_t, h_t)$:**
  - $a \in \{0, \dots, 8\}^N$: fixed heavy-atom element indices (`ELEMENTS`).
  - $B_t \in \{0, 1, 2, 3\}^{N \times N}$: symmetric zero-diagonal Kekulized bond-order matrix, with $b_{\text{sum}}(i) = \sum_j B_t[i, j]$.
  - $h_t \in \{0, \dots, 6\}^N$: deterministic smallest-fit implicit hydrogens:
    $$v(i) = \min\big\{v \in \text{ALLOWED\_VALENCES}[a_i] : v \ge b_{\text{sum}}(i)\big\}, \qquad h_t[i] = v(i) - b_{\text{sum}}(i)$$
- **Hard invariants maintained on every reachable state $G_t$:**
  1. Single connected component.
  2. $\forall i,\; b_{\text{sum}}(i) \le \max(\text{ALLOWED\_VALENCES}[a_i])$ and $B_t[i, j] \in \{0, 1, 2, 3\}$.
  3. Exact stoichiometry: $\sum_i h_t[i] = n_H$, matching [`molecule_from_graph`](../../src/enveda_casmi/chemistry.py) identically.

### 3.2 Exact-Formula Action Space (4 Mutually Disjoint, 1-to-1 Bijective Branches)

Every legal transition belongs to **exactly one** of four disjoint branches (distinguished uniquely by modified unordered-pair count `0, 1, 2, 3, 4` and signed delta $B' - B$), with **zero duplicate representations**, $O(1)$ mutation on $(B_t, h_t)$, and an exact analytical inverse:

#### Branch 0: `STOP`
- Terminates the episode (`terminated = True`) and submits $G_t$.

#### Branch 1: `1-Bond Transfer` — `transfer((u, v) → (x, y))`
- **Mutation:** $B'[u, v] = B[u, v] - 1$, $B'[x, y] = B[x, y] + 1$ ($\Delta \sum B = 0$, 2 modified pairs).
- **Exact preconditions (evaluated on net post-move $\Delta b_{\text{sum}}$, so pivots $u \in \{x, y\}$ have $\Delta b_{\text{sum}}(u) = 0$):**
  1. $B[u, v] \ge 1$, $B[x, y] \le 2$, $\{u, v\} \neq \{x, y\}$.
  2. For every atom $i$ with net $\Delta b_{\text{sum}}(i) \neq 0$, its smallest-fit valence $v(i)$ **does not change**: $v(b'_{\text{sum}}(i)) = v(b_{\text{sum}}(i))$ and $b'_{\text{sum}}(i) \le v(b_{\text{sum}}(i))$. Equivalently, atoms gaining $+1$ bond order satisfy $h_t[i] \ge 1$ and atoms losing $-1$ bond order do not drop below a hypervalent threshold. Guarantees $\sum h' = \sum h = n_H$ identically while allowing pivots on boundary `P/S/I` atoms.
  3. **Connectivity ($O(1)$ via `cleavage.py` bridges):** If $B[u, v] == 1$ and `(u, v)` is a bridge of the simple graph splitting $G_t$ into components $(U, W)$, then `(x, y)` must straddle $(U, W)$. Otherwise any pair preserves connectivity.
- **Exact inverse:** `transfer((x, y) → (u, v))`.
- **1-step chemical coverage:** Substituent / whole-subtree migration (`-OH`, `-CH3`, `-OCH3`, `-Ac`, prenyl, glycoside via pivot `dec(root, b), inc(root, d)`), bridge rewiring between halves, double-bond migration, ring open/close, ring expansion/contraction, alcohol ↔ ether, keto ↔ enol.

#### Branch 2: `2-Bond Switch` (2-opt) — `switch(R → A)`
- **Mutation:** Pick an unordered pair of disjoint existing bonds $\mathcal{R} = \{\{u, v\}, \{x, y\}\}$ (4 distinct atoms) and an added pair-set $\mathcal{A} \in \big\{\{\{u, x\}, \{v, y\}\},\; \{\{u, y\}, \{v, x\}\}\big\}$. Decrement both pairs in $\mathcal{R}$ by 1; increment both pairs in $\mathcal{A}$ by 1 ($\Delta \sum B = 0$, 4 modified pairs).
- **Exact preconditions:**
  1. Four distinct atoms; $B[r] \ge 1$ for $r \in \mathcal{R}$; $B[a] \le 2$ for $a \in \mathcal{A}$.
  2. Zero change to $b_{\text{sum}}(i)$ and $h_t[i]$ on every atom (works on 0-H quaternary and aromatic cores).
  3. **$O(1)$ connectivity check (zero BFS/union-find!):** Reuse `cleavage.py`'s already-computed `(bridge, xor_label, sides)` arrays:
     - Neither $r_1, r_2$ has $B = 1 \implies$ connected ($O(1)$).
     - Exactly one $r$ has $B = 1 \implies$ connected iff `~bridge[r]` or ($a_1$ or $a_2$ straddles `sides[r]`) ($O(1)$).
     - Both $r_1, r_2$ have $B = 1$:
       - Neither is a bridge and `xor_label[r_1] != xor_label[r_2]` $\implies$ $\{r_1, r_2\}$ is not a 2-edge cut, so $G - r_1 - r_2$ is already connected (~90% of pairs, $O(1)$).
       - Neither is a bridge and `xor_label[r_1] == xor_label[r_2]` $\implies$ connected iff $a_1$ or $a_2$ straddles `sides[r_1] ^ sides[r_2]` ($O(1)$).
       - One or two bridges $\implies$ $G - r_1 - r_2$ has 2 or 3 components indexed directly by `(sides[r_1][v], sides[r_2][v])`; connected iff $a_1, a_2$ span those 2–3 component IDs ($O(1)$).
- **Exact inverse:** `switch(A → R)`.
- **1-step chemical coverage:** Substituent swap on 0-H atoms, ester/amide linkage reversal (`R1-C(=O)-O-R2 ↔ R1-O-C(=O)-R2`), polycyclic ring re-fusion.

#### Branch 3: `Hypervalent` (Masked out completely when $G_t$ has no `P`, `S`, or `I`)
Four mutually disjoint sub-moves changing $\sum B$ by $\pm 1$ while conserving exact $\sum h_t = n_H$ under RDKit's smallest-fit valence rule (verified in RDKit `2026.03.3` across 4,450 fuzzed `ox_insert`/`red_extrude` transitions with 0 `SanitizeMol` failures and 0 H mismatches **[local]**):
1. **`val_inc(p, y)`** ($\Delta \sum B = +1$, 1 modified pair): $p \in \{\text{P, S, I}\}$ at an up-boundary ($v(b_{\text{sum}}(p) + 1) = v(b_{\text{sum}}(p)) + 2$, i.e., `P: 3`, `S: 2, 4`, `I: 1, 3`), $y \neq p$ with $h_t[y] \ge 1$, $y$ not at an up-boundary, $B[p, y] \le 2$. Mutation: $B[p, y] += 1 \implies h[p]: 0 \to 1,\; h[y]: -1$.
2. **`val_dec(u, v)`** ($\Delta \sum B = -1$, 1 modified pair, exact inverse of `val_inc`): existing bond `(u, v)` where **strictly one** endpoint (`is_down(u) ^ is_down(v)`) sits at a down-boundary (`P: 4`, `S: 3, 5`, `I: 2, 4`), and `(u, v)` is not a disconnecting single-bond bridge. Mutation: $B[u, v] -= 1 \implies h[\text{boundary}]: 1 \to 0,\; h[\text{other}]: +1$. *(Strict XOR prevents $\Delta n_H = -2$ double-crossing on `P(V)–S(IV)` bonds.)*
3. **`ox_insert(p, (x, y))`** ($\Delta \sum B = +1$, 3 modified pairs, **Oxidative Insertion** — solves $n_H = 0$ `C6F5-S-O-C6F5 → C6F5-S(=O)-C6F5` and `P(OMe)3 → O=P(OMe)2Me` in 1 step):
   - Preconditions: $p \in \{\text{P, S, I}\}$ satisfying the universal step theorem **$v(b_{\text{sum}}(p) + 2) - v(b_{\text{sum}}(p)) == 2$** (explicitly `P: {2, 3}`, `S: {1, 2, 3, 4}`, `I: {1, 2, 3}`; excludes `P` at `b_sum = 1` where `1 → 3` stays in $v = 3$!), distinct atoms $x < y$ with $x \neq p, y \neq p$, $B[x, y] \ge 1$, $B[p, x] \le 2$, $B[p, y] \le 2$.
   - Mutation: $B[x, y] -= 1,\; B[p, x] += 1,\; B[p, y] += 1$. Every atom keeps its exact $h_t[i]$ unchanged, and connectivity is **guaranteed** (`x-p-y` replaces `x-y`).
4. **`red_extrude(p, (x, y))`** ($\Delta \sum B = -1$, 3 modified pairs, **Reductive Extrusion**, exact inverse of `ox_insert`):
   - Preconditions: $p \in \{\text{P, S, I}\}$ satisfying **$v(b_{\text{sum}}(p)) - v(b_{\text{sum}}(p) - 2) == 2$** (`P: {4, 5}`, `S: {3, 4, 5, 6}`, `I: {3, 4, 5}`), distinct $x < y$ with $x \neq p, y \neq p$, $B[p, x] \ge 1$, $B[p, y] \ge 1$, $B[x, y] \le 2$, and resulting graph connected ($O(1)$ via the same 2-bond `(bridge, xor_label, sides)` check on `{(p, x), (p, y)}` with added edge `(x, y)`!).
   - Mutation: $B[p, x] -= 1,\; B[p, y] -= 1,\; B[x, y] += 1$. Every atom keeps its exact $h_t[i]$ unchanged.

#### Hard vs. Soft Chemical Plausibility Mask (No Ergodicity Disconnection)
- **Hard trajectory mask (minimal, fast graph-only):** Only reject geometrically impossible structures: triple bond in a ring of size $\le 5$, double bond in an oxygen-bearing 3-ring, or fused 3-rings sharing a bond. Do **not** hard-mask `I-O` single bonds or `bare_pentavalent_phosphorus` inside trajectories, because doing so disconnects valid hypervalent pathways (e.g., reaching `O=I(=O)Ph`).
- **Soft plausibility and final filtering:** Apply the full [`plausibility.implausible`](../../src/enveda_casmi/inference/plausibility.py) rule set as a **soft step penalty** during rollouts/search and as a **hard filter on final extracted candidates**. Do **not** use PAINS/BRENK/SA filters, which reject real natural products **[local, untried-ideas.md](../backlog/untried-ideas.md)**.
- **3-edge-connected 0-fragment guard:** Guard [`cleavage.py`](../../src/enveda_casmi/ranking/cleavage.py) (`fragment_scalars`, `cut_endpoints`) and `assemble_pointwise` so `len(cleavage.masses) == 0` (e.g., cubane/prismane cages) safely returns zero tensors (`frag_valid = False, explained = False`) instead of crashing with `IndexError`, and apply a small step penalty to 0-fragment states.

### 3.3 Kekulé-Invariant Hashing, Cycle Prevention, and Zero-RDKit Hit Detection
Running WL-3 hashing or WL-2 Jaccard on raw Kekulized `B_t` assigns Jaccard **`0.000`** to the two resonance forms of *o*-xylene and **`0.111`** to naphthalene **[local, RDKit 2026.03.3]**, breaking PBRS, cycle pruning, and hit detection.

- **Kekulé-invariant representation:** Compute 64-bit **WL-3 hash (`wl3_ki`)** and **WL-2 multiset Jaccard (`Φ_ki`)** on `(a_i, h_i, B > 0, B == 3)` (element, exact implicit H count, simple heavy-atom adjacency, triple-bond flag). Because `h_i` and `B > 0` are strictly invariant across all Kekulé resonance phases while encoding exact per-atom bond-order sums $b_{\text{sum}}(i) = v(i) - h_i$, all Kekulé forms of *o*-xylene and naphthalene hash identically with **`Φ_ki = 1.0000`** in <15 μs on CPU.
- **Exact-hit detection (zero false negatives, zero false positives, ~0 RDKit overhead):**
  - Offline once per training molecule, precompute `truth_tautomer_hashes`: the set of `wl3_ki` hashes of up to 16 tautomers of $G^*$ (`TautomerEnumerator` with `SetMaxTautomers(16), SetMaxTransforms(16)`).
  - During rollouts, check `wl3_ki(G_{t+1}) in truth_tautomer_hashes` in **$O(1)$**. Because non-aromatic even annulenes (e.g., 1,2-dimethylcyclooctatetraene) can theoretically collide in `(a_i, h_i, B>0, B==3)`, **whenever the $O(1)$ filter triggers (<0.1% of steps), confirm with one cached `metric_key(G_{t+1}) == metric_key(G*)` call** before awarding $R_{\text{hit}}$.
- **Programmatic cycle prevention:**
  - **Inference (beam/tree search):** Global transposition table `visited: dict[int, CandidateRecord]` keyed by `wl3_ki`. Never expand a child already in `visited`.
  - **Training rollouts:** Mask immediate inverse of $a_{t-1}$ in $O(1)$ and track per-trajectory `visited: set[int]`. If a sampled action lands on an already-visited `wl3_ki`, apply a cycle penalty (`-0.2`) and terminate (or mask top-$k$ revisiting actions). **PPO buffer rule:** store the exact per-step masked-out action indices in the rollout buffer and re-apply them identically during PPO epochs so $\rho_t = \pi_\theta / \pi_{\text{old}} = 1.0$ holds strictly on epoch 0.

### 3.4 Reward Function (Grześ-Safe PBRS + Pardo Time-Limit Bootstrapping)
Distinguish **true absorbing termination** (`terminated = hit_{t+1} or (a_t == STOP)`) from **artificial horizon truncation** (`truncated = (t + 1 == T) and not terminated`) per **Grześ (2017)** and **Pardo et al. (2018)** **[lit]**:

Let $\Phi_t = \Phi_{\text{ki}}(G_t, G^*) \in [0, 1]$, $\gamma = 0.99$, $\alpha = 1.0$, $c_{\text{step}} = 0.02$, $R_{\text{hit}} = 5.0$, $c_{\text{false\_stop}} = 0.25$ ($> \sum_{k=0}^{T-1}\gamma^k c_{\text{step}} = 0.1912$ at $T = 10$), and $c_{\text{implaus}}(G_{t+1}) = 0.10 \cdot \mathbb{1}[\text{soft\_implausible}(G_{t+1})]$:

1. **Graph edit ($a_t \neq \text{STOP}$) reaching exact hit (`terminated = True`):**
   $$r_t = \alpha(0 - \Phi_t) - c_{\text{step}} + R_{\text{hit}}$$
   *Telescoped return:* $-\alpha\Phi_0 + \gamma^{\tau-1} R_{\text{hit}} - \sum_{k=0}^{\tau-1}\gamma^k c_{\text{step}}$ (strictly prefers shortest paths to $G^*$).
2. **Graph edit ($a_t \neq \text{STOP}$) not hitting (both continuing `t+1 < T` and `truncated` at `t+1 == T`):**
   $$r_t = \alpha(\gamma \Phi_{t+1} - \Phi_t) - c_{\text{step}} - c_{\text{implaus}}(G_{t+1})$$
   - On `truncated`, **keep $\gamma \Phi_T$** in $r_{T-1}$ and **bootstrap $V_\theta(S, G_T)$** in GAE (`next_nonterminal = 1 - terminated`, never zeroing `V(s_T)` on timeout!). Under PPO+GAE, the exact shaped value identity $V^*_{\text{shaped}}(s) = V^*_{\text{unshaped}}(s) - \alpha\Phi(s)$ holds seamlessly across $d = 0 \dots T$ (the $\gamma\Phi_T$ terms cancel identically in $\delta_{T-1}$).
   - *Telescoped return on timeout (and critic-free Dr. GRPO / RLOO):* $\alpha(\gamma^T \Phi_T - \Phi_0) - \sum \gamma^k c_{\text{step}}$; group-mean subtraction cancels $-\alpha\Phi_0$ cleanly and gives smooth positive credit for climbing $\Phi_t \to \Phi_T$.
3. **`STOP` action (`terminated = True`, no `-c_step`):**
   - On $G_t = G^*$ (encountered via **10–15% $d = 0$ episodes** in Phase B rollouts):
     $$r_t = \alpha(0 - \Phi_t) + R_{\text{hit}} = +4.00$$
     *(Strictly dominates editing away and returning: $+4.00 > +3.91$.)*
   - On $G_t \neq G^*$:
     $$r_t = \alpha(0 - \Phi_t) - c_{\text{false\_stop}}$$
     *(Because $c_{\text{false\_stop}} = 0.25 > 0.1912$, false `STOP` is strictly dominated by continuing to search at **every** non-truth state, even when $\Phi_0 = \Phi_T = 0$!)*
   - Paired with an explicit **calibrated BCE auxiliary head** `p_exact(S, G_t)` trained against $\mathbb{1}[\text{metric\_key}(G_t) == \text{metric\_key}(G^*)]$ across all visited states.

---

## 4. Neural Architecture: Extending `PointwiseCleavageScorer`

### 4.1 Reusing the Existing Engine & Cleavage Permutation Hygiene
We warm-start directly from `PointwiseCleavageScorer` (`127.0 MB` **[local, eval-v2-bical-6k.json](../../outputs/experiments/cleavage-contrastive/eval-v2-bical-6k.json)**):
- `encode_spectra(S) -> SpectrumCache` (run **once** per molecule).
- `encode_graphs(G_t) -> (molecule, atom_emb, edge_emb, z_m)` (`GraphEncoder`, depth 6, `D = 384`, `E = 64`, 8 RRWP steps).
- `score_from_encoded(...)` refactored to return `(hidden[B, 80, 256], h[B, 256], picked[B, 16], unmatched_valid[B, 16], frag_chance[B, F], token_valid[B, 80])`.

**Cleavage ordering & `FRAGMENTS` compatibility rule:**
In [`cleavage.py:127-254`](../../src/enveda_casmi/ranking/cleavage.py), BFS starts from atom `0` and [`dataset.py:960`](../../src/enveda_casmi/ranking/dataset.py) truncates at `FRAGMENTS = 128`—causing atom-index permutations on large NPs (`rutin = 319`, `paclitaxel = 637`) to change which fragments survive (measured top-128 mass Jaccard = `0.943` on a 32-atom ester **[local]**).
- **Canonical sort:** Sort fragments by a permutation-invariant key `(kind, round(mass, 3), sorted_cut_bond_orders, member_size, sorted_member_element_counts)` before truncation.
- **Checkpoint compatibility:** Raising `FRAGMENTS` from `128 → 256` appends low-hit `BRIDGE_PAIR` rows that shift denominators in `consistency()` for frozen checkpoints. Keep test-time `CleavageRanker v2` strictly at its trained `FRAGMENTS = 128`, and gate raising `FRAGMENTS = 128 → 256` for CleavageRL on a 13-second `fold0_val` parity check in Milestone 0 (only adopt `256` if frozen `PointwiseCleavageScorer` shows zero degradation or when the trunk is unfrozen).
- **Symmetric peak-match ties:** Keep `PointwiseCleavageScorer.fragments()` using the single canonically sorted tie-winner (preserving exact tensor shape `(B, 64, 2, 2)`), and apply fractional tie-averaging (`peak_score[p] / num_ties[p]`) exclusively inside the **Evidence Injection scatter** (§4.2) so symmetric subgraphs get symmetric policy attribution.

### 4.2 Spectrum-to-Graph Evidence Injection (Memory-Lean & Oriented)
Project `hidden` (`256 → 64`) **before** scattering onto edges (eliminates 3.36 GB of mostly-zero `(B, N, N, 256)` tensors at `B = 256, N = 80`):

1. **Pre-projected token tensors:**
   - `h_atom = W_h2a(hidden)` `(B, 80, 256)`, `h_edge = W_h2e(hidden)` `(B, 80, 64)`.
2. **Matched observed peaks (`p ∈ 0..63`, masked strictly by `peak_valid & explained`):**
   - `atom_matched (B, N, 256)`: weighted mean of `h_atom[:, :64]` onto `members` (fractional tie-averaged weights `peak_score / num_ties`, denominator `.clamp(min=1e-6)`).
   - `edge_matched (B, N, N, 64)`: scatter weighted mean of `h_edge[:, :64]` onto **oriented** cut bonds `ends[:, p, c]` (**strictly masked by `(ends[..., 0] >= 0) & explained[:, :, None]`** so `NO_CUT = -1` never writes into atom `N - 1`!). Keep [`cleavage.py:366`](../../src/enveda_casmi/ranking/cleavage.py)'s inside→outside orientation—`GraphEncoder`'s `edges` are already directed.
3. **Unmatched labile fragments (`u ∈ 0..15`, masked strictly by `unmatched_valid`):**
   - `atom_missed (B, N, 256)`: weighted mean of `h_atom[:, 64:]` onto `frag_members[picked]` weighted by `frag_chance[picked] * unmatched_valid` (prevents `.topk(16)` padding slots from leaking matched fragments when `< 16` unmatched exist).
   - `edge_missed (B, N, N, 64)`: oriented scatter of `h_edge[:, 64:]` onto `frag_ends[picked]` masked by `(frag_ends >= 0) & unmatched_valid[:, :, None]`.
4. **Scalar attribution channels:**
   - Per atom (4): `(matched_w_sum, missed_chance_sum, log1p(matched_cnt), max_missed_chance)`.
   - Per directed bond (4): `(cut_matched_w, cut_missed_chance, is_bridge, in_ring)`.
5. **Optional Modality-Dropped OOF Predicted-FP Attribution Adapter (ablatable cleanly):**
   - Given strictly out-of-fold 5-fold predicted Morgan-4096 probabilities $\hat{p}(S) \in [0, 1]^{4096}$ (`fp_valid = 1`; set `fp_valid = 0` on any `data-v2` library row lacking a strictly OOF 5-fold FP, and never mix in-fold FPs!):
     - Map `G_t`'s active Morgan radius-2 4096-bit indices to atoms via RDKit `GetMorganGenerator(2, 4096).GetFingerprint(mol, additionalOutput)` + `GetBitInfoMap()` (measured **0.075–0.196 ms/graph** in RDKit `2026.03.3` **[local]**, 10× faster than GPU forward; zero RDKit needed when adapter is disabled in cleavage-only mode).
     - Per atom (4 scalars, zeroed when `fp_valid = 0`): `(mean_log_p_active_bits, min_p_active_bits, frac_false_pos_bits(p < 0.2), frac_confirmed_bits(p > 0.7))`.
     - Global bit-deficit tokens: top 64 highest-$\hat{p}$ bits currently `0` in $G_t$, embedded via `4096 → 256` and concatenated to `hidden` (expanding cross-attention context from `80` tokens in cleavage-only mode to `80 + 64 = 144` tokens, with the 64 FP tokens masked by `~fp_valid`).
   - Apply **30% full FP modality dropout + Class-3 calibrated bit noise** during training ([Class-3 candidates](../ongoing/class3-candidates.md) Wall A **[local]**). Under `swapped` validation, swap $\hat{p}(S)$ alongside the spectra; under `blind` validation, force `fp_valid = 0` so the anti-shortcut gate stays valid.
6. **Dedicated Pre-LN `PolicyGraphLayer` Trunk (2 layers, ~7.6M params; total new module ~9M params):**
   - Fuse evidence:
     - `n_0 = atom_emb + W_am(atom_matched) + W_au(atom_missed) + W_as(atom_scalars) [+ W_fp(atom_fp_scalars)]`
     - `e_0 = edge_emb + W_em(edge_matched) + W_eu(edge_missed) + W_es(edge_scalars)`
     - `g_0 = molecule + W_g(h)`
   - Run 2 dedicated **Pre-LN** `PolicyGraphLayer(dim=384, token_dim=256, edge_dim=64, heads=8, ffn_mult=2)` layers (matching `GraphEncoderLayer`'s `ffn_mult = 2` rather than [`GraphLayer`](../../src/enveda_casmi/modeling/graph.py)'s 4× FFN, with explicit `key_padding_mask = ~context_valid` where `True = masked`, and zero-initialized residual projections). Each layer cross-attends `nodes` to all `80` (or `144` with FP adapter) context tokens so every atom reads **unexplained peaks** (and missing FP bits), then runs pair-aware self-attention (`fused_edge_attn` in eval/rollout).
   - Outputs: `n_pol (B, N, 384)`, `e_pol (B, N, N, 64)`, `g_pol (B, 384)`.

### 4.3 Strictly Equivariant, 1-to-1 Bijective Factorized Policy & Value Heads

First compute a **strictly symmetric** unordered pair embedding $\psi_{ij} = \psi_{ji} \in \mathbb{R}^{128}$ for every pair $i < j$ (broadcast-adding `W_g_pair(g_pol)` `(B, 1, H)` inside the first linear layer rather than concatenating `g_pol (384)` onto every pair):
$$\psi_{ij} = \text{MLP}_{\text{pair}}\Big(\big[\tfrac{1}{2}(e_{\text{pol}}[i, j] + e_{\text{pol}}[j, i]),\; n_{\text{pol}}[i] + n_{\text{pol}}[j],\; |n_{\text{pol}}[i] - n_{\text{pol}}[j]|\big],\; g_{\text{pol}}\Big)$$

Then compute the **exact 1-to-1 hierarchical policy**:
1. **Branch gate (4 logits, masked to legal non-empty branches):**
   $$p_{\text{type}} = \text{softmax}\big([\ell_{\text{STOP}},\; \ell_{\text{transfer}},\; \ell_{\text{switch}},\; \ell_{\text{hyper}}]\big)$$
   computed by `MLP_type([g_pol, h, s(S, G_t), cal_z(S, G_t)])`.
2. **Branch 1 (`1-Bond Transfer`):**
   - **Sub-step 1 (decrement bond `(u, v) ∈ E`, `|E| ≤ 90`):** $\ell_{\text{dec}}(u, v) = w_{\text{dec}}^\top \psi_{uv}$.
   - **Sub-step 2 (conditioned on `(u, v)`, increment pair `(x, y)`, `x < y`, `≤ 3,160`):**
     $$\ell_{\text{inc}}(x, y \mid u, v) = \text{MLP}_{\text{tr}}\Big(\big[\psi_{xy},\; \psi_{xy} \odot W_\gamma \psi_{uv},\; \text{sym\_rel}(u, v, x, y)\big]\Big)$$
     where `sym_rel(u, v, x, y)` is **strictly invariant** under $u \leftrightarrow v$ and $x \leftrightarrow y$:
     - `touches_e1 = |{x, y} ∩ {u, v}|` (`0` or `1` = pivot)
     - `straddles_bridge = (comp[x] != comp[y])` (when `(u, v)` is a bridge)
     - Symmetric shortest-path distances: `min(d(x,u), d(x,v), d(y,u), d(y,v))`, `max(...)`, `min(d(x,u)+d(y,v), d(x,v)+d(y,u))`, `max(...)`
     - `B[x, y]`, `h'[x] + h'[y]`, `|h'[x] - h'[y]|`, `same_ring(x, y)`.
3. **Branch 2 (`2-Bond Switch`, flat unordered $D_4$-invariant head — ZERO 2× overcounting):**
   - For every legal switch $(\mathcal{R} = \{r_1, r_2\} \to \mathcal{A} = \{a_1, a_2\})$ ($\le 2\binom{|E|}{2} \le 8{,}010$ at $N = 80$, ~500 at $N = 25$; broadcast-adding `W_g_sw(g_pol)` `(B, 1, H)` so input width is `512`, taking ~0.04–0.20 ms on GPU):
     $$\ell_{\text{sw}}(\mathcal{R}, \mathcal{A}) = \text{MLP}_{\text{sw}}\Big(\big[\psi_{r_1} + \psi_{r_2},\; |\psi_{r_1} - \psi_{r_2}|,\; \psi_{a_1} + \psi_{a_2},\; |\psi_{a_1} - \psi_{a_2}|\big],\; g_{\text{pol}}\Big)$$
   - Strictly invariant under all 8 symmetries of $(\mathcal{R}, \mathcal{A})$, exact single softmax, zero duplicate actions, exact `log π`, exact $O(1)$ undo mask.
4. **Branch 3 (`Hypervalent`, flat head over all legal `val_inc`, `val_dec`, `ox_insert`, `red_extrude`, typically 0–150 choices):**
   - `val_inc(p, y)` / `val_dec(u, v)`: `MLP_v([n_pol[p], n_pol[y], ψ_{py}, sign_bit], g_pol)`.
   - `ox_insert(p, (x, y))` / `red_extrude(p, (x, y))`: `MLP_ox([n_pol[p], ψ_{xy}, ψ_{px} + ψ_{py}, |ψ_{px} - ψ_{py}|, sign_bit], g_pol)`.
5. **Auxiliary Heads:**
   - **Proximity head** $\hat{\Phi}_\theta(S, G_t) = \sigma(\text{MLP}_{\text{prox}}([g_{\text{pol}}, h])) \in [0, 1]$ (Phase A).
   - **PPO Value head** $V_\theta(S, G_t) = \text{MLP}_{\text{val}}([g_{\text{pol}}, h, s(S, G_t).\text{detach}()])$ (fresh final layer for Phase B PPO return scale—avoids Phase A / Phase B target scale mismatch).
   - **Calibrated Exact-Match head** $p_{\text{exact}}(S, G_t) = \sigma(\text{MLP}_{\text{ex}}([g_{\text{pol}}, h, s(S, G_t), \text{cal\_z}(S, G_t)]))$ trained via BCE against $\mathbb{1}[\text{metric\_key}(G_t) == \text{metric\_key}(G^*)]$.
   - **Pointwise Verifier head** $s_\theta(S, G_t) = \text{score\_out}(h)$ stays completely intact.

---

## 5. Training Data, Curriculum & Anti-Shortcut Protocol

### 5.1 Dataset & Shared-Memory Hygiene
Build on the leak-free [`cleavage-contrastive/data-v2`](../../outputs/experiments/cleavage-contrastive/data-v2/manifest.json) split (**277,117** training items, **225,380** unique training keys, **2,048** fold-0 validation items, **14.08M** structures; 0 key overlap with fold 0, `bench-ood`, `bench-main`, `bench-ead-confirm` **[local]**).
- **Shared memory:** Because `data-v2`'s structure tables consume ~11.6 GB RSS per process if unshared **[local, profile.json](../../outputs/experiments/cleavage-contrastive/profile.json)**, store compact graph arrays `(atoms, bond_triples, offsets, spectra, truth_tautomer_hashes)` as read-only memory-mapped NumPy files (`mmap_mode="r"`) shared across all 16–24 `VecEnv` workers.

### 5.2 Five-Tier Initial-State Curriculum
| Tier | Construction of $G_0$ | Edit Distance to $G^*$ | Artifact Risk | Role |
|---|---|---|---|---|
| **Tier 0: Exact Truth** | $G_0 = G^*$ (random atom order & Kekulé phase) | $d = 0$ | Zero | 10–15% of Phase A & Phase B (`STOP` & `p_exact` calibration) |
| **Tier 1a: Direct 1-Bond Regioisomers** | Direct graph-level 1-step substituent/double-bond transfers restricted to chemically matched site types (mirroring [`derivatives.py`](../../src/enveda_casmi/crossencoder/derivatives.py): no gem-diols, hydroperoxides `O-OH`, unstable enols, anti-Bredt bridgeheads; preserves exact atom map!) | Exact $d = 1$ | **Zero** | Phase A BC + Phase B RL |
| **Tier 1b: Full RDKit Regioisomers** | Full inverse+forward `TRANSFORMS` (`regioisomers()`, incl. $d = 2, 3$ hydrate/epoxide/tautomer pairs) | $d \in \{1, 2, 3\}$ | **Zero** | Phase B RL + **primary zero-artifact eval gate** |
| **Tier 2: Empirical-Prior Plausibility Walks** | Backward walk $G^* \to G_1 \to \dots \to G_d$ ($d \in [1, 8]$) biased by `plausibility.py` + **85.8M-molecule WL-2 empirical motif prior** + 70% aromatic-preserving bias | $\le d$ (exact inverse path recorded) | Very low (monitored by blind gate) | Phase A BC + 20% Phase B replay |
| **Tier 3: Real Hard DB Isomers** | Top-Tanimoto same-formula rivals in `data-v2` (`FormulaIndex`, Tanimoto `0.40–0.85`) | Unknown ($d \approx 1\text{–}10$) | **Zero** | Phase B RL + ExIt + **eval gate** |
| **Tier 4: OOF De Novo / BRICS Drafts** | Out-of-fold same-formula misses from `MS-GPT`, `DiGress-128`, `BRICS`, 1-step derivs | Unknown ($d \approx 1\text{–}8$) | **Zero** (exact test distribution) | Phase B RL + ExIt + **eval gate** |

**85.8M-Molecule Empirical WL-2 Motif Prior (for Tier 2 walks):**
`PointwiseCleavageScorer` has `pc_blind_top1 = 0.051` on `bench-main` (chance `0.062` **[local, eval-v2-bical-6k.json](../../outputs/experiments/cleavage-contrastive/eval-v2-bical-6k.json)**), so its blind score carries zero chemical-realism signal. Instead, precompute a compact hash table (<50 MB RAM, built once from `pretraining-v1.1` + COCONUT **strictly excluding `excluded_keys.parquet`**) of Kekulé-invariant radius-2 atom neighborhoods appearing in $\ge 5$ real molecules. During Tier 2 backward walks, apply this table as a **strong soft Metropolis proposal bias** (85–90% in-table weight rather than 100% hard reject, so multi-step walks on rigid scaffolds do not stall on valid intermediates) at <20 μs on CPU.

### 5.3 Mandatory Swapped & Blind Anti-Shortcut Gate
Every validation pass evaluates fold-0 held-out molecules under **`real`**, **`swapped`** (both spectra and $\hat{p}(S)$ swapped to the next molecule), and **`blind`** (peaks removed and `fp_valid = 0`) across Tier 1a/1b, Tier 2 ($d = 1, 2, 4$), and Tier 3 (real COCONUT rivals).
- **Hard requirement:** `real` must beat both `swapped` and `blind` decisively **specifically on Tier 1b and Tier 3 (100% real molecules)**. Elevated `blind` accuracy on Tier 2 immediately flags residual walk-artifact leakage.

---

## 6. Training Paradigm: Mixed Supervised + RLVR + Offline Verifier Refresh

### 6.1 Phase A: Multi-Target Reverse-Edit & Proximity Warm-Start (No Rollouts)
- **Initialization:** Load `cleavage-contrastive.pt`. Keep the `PointwiseCleavageScorer` trunk frozen during Phase A warm-start (optionally unfreezing `GraphEncoder` + `peak_*` at `3e-5` after 1,000 steps once frozen pilot clears the `real >> blind` gate).
- **Legalized Multi-Target Symmetric BC Loss:**
  - Given a walk $G^* = G_0 \xrightarrow{e_1} \dots \xrightarrow{e_d} G_d$, form candidate target set $\mathcal{A}^*(G_d)$:
    1. Start with $e_d^{-1}$ plus any earlier $e_k^{-1}$ whose mutated atoms were untouched by $e_{k+1} \dots e_d$, **and filter every candidate through `legal_mask(G_d)`** (guards against later ring-openings turning an earlier added bond into a disconnecting bridge).
    2. Check if any single legal move reaches `truth_tautomer_hashes` directly (handles shortcut walks where $d_{\text{true}} = 1 < d$).
    3. **Bounded symmetry orbit expansion:** Group atoms by WL-3 color classes (never unbounded RDKit `GetSubstructMatches`, which hangs on symmetric dimers/carotenoids), expanding up to `max_targets = 16` equivalent moves verified by `wl3_ki(apply(a', G_d)) == wl3_ki(G_{d-1})`.
    4. For Tier 0 ($d = 0$), $\mathcal{A}^*(G^*) = \{\text{STOP}\}$.
  - Minimize exact marginalized cross-entropy (vectorizing Sub-step 2 over all unique $a^{(1)}$ present in $\mathcal{A}^*$):
    $$\mathcal{L}_{\text{BC}} = -\log \sum_{a \in \mathcal{A}^*(G_d)} \pi_\theta(a \mid S, G_d)$$
- **Consistent Auxiliary Losses:**
  - Proximity regression: Smooth-L1 of $\hat{\Phi}_\theta(S, G_d)$ toward $\Phi_{\text{ki}}(G_d, G^*) \in [0, 1]$ (uniform scale across all tiers).
  - Exact-match calibration: BCE of $p_{\text{exact}}(S, G_d)$ toward $\mathbb{1}[d = 0]$.
- **Curriculum:** Anneal $d_{\max}: 1 \to 2 \to 4 \to 8$ once `real - blind` top-1 accuracy exceeds gate; mix 15% Tier 0 + 35% Tier 1a + 50% Tier 2.

### 6.2 Phase B: On-Policy RL (PPO+GAE / Dr. GRPO) + Expert Iteration
Once Phase A clears the `real >> blind` gate on Tier 1b and Tier 2, launch Phase B on **Tier 0 (10%) + Tier 1b (15%) + Tier 2 (15%) + Tier 3 (40%) + Tier 4 (20%)**:

1. **Stream 1 — Batched On-Policy Rollouts & Width-Bucketed PPO Updates:**
   - Group rollout molecules by padded heavy-atom width bucket `(16, 24, ..., 80)` (`mask[:, 0] = True` on any dummy padding slots **[code, contrastive.py]**).
   - Sample $32$ molecules × $K = 8$ parallel trajectories ($T = 10$ steps) under `torch.no_grad()` with `GraphEncoder`'s fused Triton kernel (peak VRAM < 4 GB). Store exact per-step rollout masks in the buffer.
   - Precompute frozen reference logits $\pi_{\text{PhaseA}}$ **once** right after rollout collection under `torch.no_grad()` (never run the reference model during backward passes).
   - **Width-bucketed micro-batched PPO epochs (2–3 epochs):** Because [`GraphLayer.attend`](../../src/enveda_casmi/modeling/graph.py) disables `fused_edge_attn` under autograd **[code]**, accumulate micro-batches of $\le 64$ graphs ($N \le 48$) or $\le 32$ graphs ($N \ge 64$) to keep peak VRAM $\le 14$ GB on 24 GB RTX 3090.
   - **RLVR refinements (DAPO / Dr. GRPO / Pardo 2018):**
     - **Step-level GAE($\lambda = 0.95$)** with proper `truncated` bootstrapping (`next_nonterminal = 1 - terminated`).
     - **Dynamic Filtering (DAPO):** Drop $K = 8$ groups with near-zero return variance before the PPO update.
     - **Clip-Higher (DAPO):** $\epsilon_{\text{low}} = 0.20, \epsilon_{\text{high}} = 0.28$ so rare breakthrough edits are reinforced.
     - **Constant-horizon normalization (Dr. GRPO):** Divide policy loss by fixed $T_{\max}$ rather than episode length.
     - **Exact chain-rule Rao-Blackwellized KL** to $\pi_{\text{PhaseA}}$ at the sampled branch (`β_KL ≈ 0.02–0.05`).
   - *(Clean ablation: critic-free Dr. GRPO / RLOO using group-centered returns without std-division to test whether $V_\theta$ step-level GAE beats pure trajectory returns at $T = 10$.)*

2. **Stream 2 — Expert Iteration / Self-Imitation Replay Buffer (AlphaTensor / ExIt / Augmented Memory):**
   - Store every Tier 3/4 rollout (and periodic Gumbel-beam search) trajectory reaching `metric_key(G_t) == metric_key(G*)` in a deduplicated replay buffer, storing actions canonically as **graph bond deltas** (never `(e1, e2, flip)` index tuples, preserving atom-permutation safety).
   - Run **shortcut pruning** on stored trajectories (excise loops or direct 1-step shortcuts between visited states).
   - Mix 20% supervised CE from `(ExIt solved buffer + Phase A synthetic walks)` into every Phase B step.

3. **Stream 3 — Decoupled Offline Verifier Refresh (Safe Anti-Goodhart Hard-Negative Mining):**
   - **Do not** dump synthetic RL trajectories directly into `PointwiseCleavageModule.cal_loss`'s 75% hard-negative softmax during live PPO (risks calibrating solely against edit artifacts and degrading real DB ranking).
   - Instead, offline between RL generations:
     1. Harvest high-scoring failed RL search states $G_t \neq G^*$ that pass `plausibility.implausible == False`.
     2. Fine-tune `PointwiseCleavageScorer` (and optionally a listwise `CleavageRanker` copy) placing these plausible RL hard negatives in a **separate capped auxiliary BCE term (`weight <= 0.20`)** alongside intact real-molecule batches.
     3. **Strict release gate:** Accept refreshed verifier $s_\theta^{(k+1)}$ **only** if it matches or beats $s_\theta^{(k)}$ on `fold0_val`, `bench-main`, and `bench-ead-confirm` while raising AUROC against RL hard decoys.

---

## 7. Test-Time Search & Multi-Signal Verification

### 7.1 Empirical Evidence: Why Pointwise `s_\theta` Alone Is Insufficient
Measured in [`eval-v1-step10k.json`](../../outputs/experiments/cleavage-contrastive/eval-v1-step10k.json) and [`eval-v2-bical-6k.json`](../../outputs/experiments/cleavage-contrastive/eval-v2-bical-6k.json) **[local]**:

| Model / Signal | `fold0_val` top-1 | `bench_main` all (370) | `bench_main` TZL (119) | `bench_main` Class 3 (21) | `bench57` AUROC |
|---|---|---|---|---|---|
| `S98` (5-fold FP + priors + GLACIER) | — | **0.773** | **0.563** | **0.857** | — |
| `CleavageRanker v2` (listwise) | **0.607** | **0.330** | **0.235** | **0.381** | **0.849** (`rel_margin`) |
| `PointwiseCleavageScorer v1` (`10k`) | 0.489 | 0.230 | 0.168 | 0.048 (chance) | 0.640 |
| `PointwiseCleavageScorer v2` (`bical 6k`) | 0.472 | 0.214 | 0.151 | 0.048 (chance) | 0.612 |

In **92.4%** (`342/370`) of `bench-main` groups, a rival explains at least as much peak intensity as the truth ([CleavageRanker](../ongoing/cleavage-ranker.md)) **[local]**. When expanding ~650 synthetic edits, a pointwise scorer alone (`full25_cal_auroc_vs_hardest = 0.417`) would drown $G^*$ in cleavage false positives. Because each beam step already produces a **same-formula batch of candidates for the same spectrum $S$**, we score them jointly with **5-fold predicted-FP log-odds + listwise `CleavageRanker v2`**.

### 7.2 Seeded Diversity-Aware Batched Beam Search (2-Stage CRv2 Selection & Child Caching)
For each open (non-library-locked) query molecule and each top predicted formula $F \in \{F_1, F_2\}$:

1. **Multi-channel seeding ($M = 8\text{–}16$ seeds):** Pool top same-formula candidates from PubChem/COCONUT/`np67m`, 1-step derivatives, BRICS recombinations, and de novo draws (`MS-GPT`, `DiGress-128`), plus a valid random graph fallback if empty. Deduplicate by `wl3_ki`.
2. **Precompute once per molecule:** `SpectrumCache` (~2 ms GPU) + 5-fold predicted Morgan FP $\hat{p}(S)$.
3. **Evaluate seeds once** via CleavageRL and cache `(π, V, s, p_exact)` per node in `visited` (never re-evaluate surviving beam nodes at step $t + 1$, saving ~20% GPU compute).
4. **Search loop ($t = 0 \dots T - 1$, $T = 10\text{–}12$, beam width $B = 16$, branching $k = 4$):**
   - For each $G \in \mathcal{B}_t$, extract top-$k$ distinct legal non-`STOP` edits from cached $\pi_\theta(\cdot \mid S, G)$ (optionally with Gumbel-Top-$k$ noise for multi-run diversity; zero duplicate switches by construction).
   - Apply edits on CPU, compute `wl3_ki`, drop any child already in `visited`, pad to static width bucket (`mask[:, 0] = True` on dummy slots), and run **1 batched forward** of CleavageRL on all novel children (~40–64 graphs) → cache `(π, V, s, p_exact)` in `visited`.
   - **2-stage state-only beam selection (no raw `log π(path)` depth bias):**
     - *Stage 1 (pre-filter `~80 → 25`):* Rank `active_pool = B_t ∪ novel_children` by state-only fast score `w_fp * z(ℓ_FP) + w_s * z(s_θ) + w_v * z(V_θ) - λ_imp * implausible`, taking the top **25** (matching `CleavageRanker v2`'s exact trained `LIST_SIZE = 25`!).
     - *Stage 2 (listwise `CRv2` refinement `25 → 16`):* Score those 25 same-formula isomers jointly with frozen **`CleavageRanker v2`** (`FRAGMENTS = 128`, ~18 ms, every 1–2 steps) and fuse `w_cr * z(CRv2)` into the ranking.
   - Select next beam $\mathcal{B}_{t+1}$ ($B = 16$) greedily under a **REINVENT4-style diversity cap** (at most 3 beam slots sharing $\Phi_{\text{ki}} > 0.85$). Do **not** early-exit branches solely on `p_exact`; retain all high-`p_exact` nodes in `visited`.
5. **Fast 3-Tier Final Extraction (Avoids the 85–133 ms `TautomerEnumerator` Bottleneck):**
   Uncapped [`TautomerEnumerator`](../../src/enveda_casmi/chemistry.py) takes **84.9 ms** on paclitaxel and **132.8 ms** on rutin **[local]**.
   - **Tier A (~650 visited graphs):** Rank all `visited` nodes by multi-signal state score; keep top 128 passing `plausibility.implausible == False`.
   - **Tier B (fast raw InChIKey dedup, ~0.2 ms/mol → ~25 ms total):** Convert top 128 via `molecule_from_graph` and deduplicate by `Chem.MolToInchiKey(mol)[:14]`.
   - **Tier C (capped tautomer canonicalization + independent rerank, ~0.1–0.3 s total):** Run capped `TautomerEnumerator` (`SetMaxTautomers(16), SetMaxTransforms(16)`) on only the top **32** unique structures to collapse tautomers into exact `metric_key`, then pass the merged pool into downstream **`CleavageRanker v2` + `GLACIER` + `SpecFlux`** as independent control oracles.

---

## 8. Systems Architecture & Compute Budget

Anchored to local measurements on RTX 3090 (24 GB) + Ryzen 9 9950X3D (16 cores / 32 threads) ([profile.json](../../outputs/experiments/cleavage-contrastive/profile.json), [eval-v2-bical-6k.json](../../outputs/experiments/cleavage-contrastive/eval-v2-bical-6k.json)):

| Component | Cost (Measured / Est.) | Engineering Notes |
|---|---|---|
| `encode_spectra(S)` | ~2 ms / mol (GPU) **[est.]** | Once per molecule |
| Graph step + $O(1)$ legality/connectivity masks + `wl3_ki` + `Φ_ki` | ~0.04 ms / graph (Numba/C) **[est.]** | Zero RDKit; shared mmap arrays |
| Optional OOF-FP atom bit-info map (`GetMorganGenerator(2, 4096)`) | **0.075–0.196 ms / graph** (RDKit CPU) **[local]** | Only when FP adapter enabled (0 ms in cleavage-only mode) |
| `cleave(G)` + `match(G, peaks)` | 0.22 ms Python **[local]** → ~0.05 ms Numba/C **[est.]** | Compile `cleave` in Numba/C++ before Phase B |
| CleavageRL forward (`GraphEncoder` + `PolicyGraphLayer`) | ~1.2–1.5 ms / graph batched (3090) **[est.]** | Fused Triton edge attn in eval/rollout |
| Listwise `CleavageRanker v2` on top-25 pool | ~18 ms / call (3090) **[local]** | `FRAGMENTS = 128`; every 1–2 beam steps + final |
| Full test-time search ($B=16, k=4, T=12$, ~650 unique evals + CRv2 + capped `metric_key`) | **~1.2–1.7 s / mol (3090)**; **~4–5 s / mol (T4)** **[est.]** | ~5 min for 200 open mols on 3090 |
| Phase A training (20k steps, frozen trunk, `data-v2`) | **~2.5–4 h (3090)** **[est.]** | Pure batched PyTorch, no rollouts |
| Phase B training (PPO + ExIt, width-bucketed micro-batches $\le 32\text{–}64$) | **~10–18 h (3090)** **[est.]** | Peak VRAM $\le 14$ GB; `ref_logits` cached in `no_grad()` |

---

## 9. Experimental Roadmap & Go/No-Go Gates

All benchmarks evaluated strictly out-of-fold on fold-0 held-out molecules + `bench-main` + `bench-ead-confirm` + the 133 strictly bank-masked Class-3 natural products (`out86_tz`, `in86_tz_np`, `f0_np_ex_clean`, `f0_large_np` from [Class-3 candidates](../ongoing/class3-candidates.md)):

### Milestone 0 — Move-Set, Invariance & Coverage Verification (CPU + 13 s GPU Check)
- Verify **100% stoichiometry preservation** (`sum(h_t) == n_H`), **100% analytical invertibility**, and **RDKit `SanitizeMol` validity** across 100,000 random valid moves spanning all 4 branches (including `P/S/I` `val_inc`, `val_dec`, `ox_insert`, `red_extrude` and zero `IndexError` on 3-edge-connected cages).
- Verify Kekulé invariance (`wl3_ki` equality and `Φ_ki == 1.0`) across 10,000 aromatic Kekulé flips and zero missed exact hits across 10,000 tautomer pairs via `truth_tautomer_hashes`.
- Run 13-second `fold0_val` parity check on canonical fragment sorting (`FRAGMENTS = 128` vs. `256`) with frozen `PointwiseCleavageScorer`.
- Audit `cleavage.py` explained intensity share on `out86_tz` (19 fused polycyclic terpenoids **[check]**) to quantify cleavage coverage on 3-bond bridged cores vs. modular NPs.
- Benchmark compiled Numba/C `step + O(1) masks + cleave + match + wl3_ki` throughput (target $\ge 8{,}000$ envs/sec across 16 workers; verify mmap RSS sharing).

### Milestone 1 — Mandatory Day-1 Zero-RL Search Baseline (PMO Benchmark Gate)
- Before training any RL policy, run **Faulon-style Simulated Annealing & Random-Proposal Beam Search** using our exact move set guided strictly by **(5-fold predicted-FP Bernoulli + listwise `CleavageRanker v2`)** from Tier 1b, Tier 3, and Tier 4 seeds (and the 133 Class-3 NPs).
- Quantifies exactly how much near-miss recovery comes from the move set + existing verifiers alone vs. where unguided branching fails (`d >= 2`, large NPs, low-FP cosine `< 0.60`), giving CleavageRL a hard, honest baseline to beat.

### Milestone 2 — Phase A Supervised Reverse-Edit Pilot (Frozen Trunk, Cleavage-Only vs. +OOF-FP)
- Train Phase A on Tier 0 + Tier 1a + Tier 2 (`data-v2`).
- **Hard Go/No-Go gates:**
  1. On **Tier 1b (100% real RDKit regioisomers)**, `real` single-step / beam `hit@1` and `hit@25` must beat both `swapped` and `blind` by $\ge +20\text{ pp}$ (proving genuine MS/MS-driven edits, zero artifact shortcut).
  2. Beam search guided by Phase A $\pi_\theta$ must clearly beat the **Milestone 1 Zero-RL Baseline** at matched evaluation budgets (256 and 640 evals) on Tier 1b and Tier 2 ($d = 2, 4$).
  3. Ablate **Cleavage-Only** vs. **Cleavage + Modality-Dropped OOF-FP Attribution** separately on high-FP (`cos >= 0.65`) and low-FP (`cos < 0.55`, `out86_tz`) slices.

### Milestone 3 — Phase B On-Policy RL + Expert Iteration (Tier 3 & Tier 4 Real Seeds)
- Train Phase B mixing PPO+GAE (with `truncated` bootstrapping, DAPO Clip-Higher & Dynamic Filtering, Dr. GRPO constant-horizon scaling, stored rollout masks, and Rao-Blackwellized KL anchor) + ExIt solved replay buffer.
- Ablate **PPO+GAE** vs. **critic-free Dr. GRPO / RLOO** on Tier 3 (`FormulaIndex` rivals) and Tier 4 (actual `MS-GPT`/`DiGress` near-miss drafts).
- **Gate:** Beats Phase A and Milestone 1 on **Tier 3 and Tier 4 exact `hit@25` and `MRR@25`** when scored by independent `CleavageRanker v2` + `GLACIER`.

### Milestone 4 — Offline Verifier Refresh & Full Class-3 End-to-End Evaluation
- Perform one decoupled offline verifier refresh with capped plausible RL hard negatives (`weight <= 0.20`), gated strictly on zero regression on `fold0_val`, `bench-main`, and `bench-ead-confirm`.
- Evaluate full seeded beam search on the 133 strictly bank-masked Class-3 NPs merged into the existing multi-channel elucidation stack.

---

## 10. Adversarial Red-Team Audit Summary

Two adversarial red-team review passes audited the design against the codebase and RDKit `2026.03.3`; every critical and major finding was resolved into the specification above:

| Pass & Severity | Flaw Caught | Resolution Built In |
|---|---|---|
| **R1 · P0** | Raw Kekulé WL-3/WL-2 broke on resonance forms (*o*-xylene Jaccard `0.000`, naphthalene `0.111`) | Kekulé-invariant `(a_i, h_i, B>0, B==3)` for `wl3_ki`/`Φ_ki` + precomputed `truth_tautomer_hashes` $O(1)$ filter confirmed by cached `metric_key` (§3.3) |
| **R1 · P0** | Zeroing $\Phi(s_{\text{trunc}}) = 0$ canceled all timeout PBRS credit (`-0.94` cliff); `STOP` bonus fired on near-misses; auto-terminate hid $G^*$ from `STOP` | Separated `terminated` vs. `truncated` (Pardo 2018: keep $\gamma\Phi_T$, bootstrap $V(s_T)$); added `c_false_stop = 0.25` (R2 P2-A) + 10–15% $d=0$ episodes + calibrated `p_exact` BCE (§3.4) |
| **R1 · P0** | `PointwiseCleavageScorer` alone is too weak/uncalibrated for 650-child search (`class3 = 0.048`, `cal_auroc_vs_hardest = 0.417`, `blind = 0.051`) | Multi-signal search (5-fold FP + 2-stage listwise `CRv2` at `LIST_SIZE = 25` + `s_\theta`), optional modality-dropped OOF-FP atom attribution, and 85.8M WL-2 motif prior replacing blind-model Tier 2 filter (§4.2, §5.2, §7) |
| **R1 · P0** | `2-Bond Switch` 2× duplicate `(a1, a2)` factorizations; `val_dec` lacked XOR guard ($\Delta n_H = -2$ on `P-S`) | 4 disjoint 1-to-1 branches (`STOP`, `Transfer`, flat $D_4$-invariant `Switch`, `Hypervalent`) + strict XOR `val_dec` (§3.2, §4.3) |
| **R1 · P0** | 3-edge-connected cages crashed `cleavage.py` (`IndexError`); $n_H = 0$ hypervalent & hard-masked `I-O`/`P(V)` broke ergodicity; `P(b_sum=1)` `ox_insert` broke formula | Guarded 0-fragment `cleavage.py`; added `ox_insert`/`red_extrude` with universal $v(b+2) - v(b) = 2$ (4,450 fuzzed RDKit moves: 0 errors); soft plausibility inside trajectories; net-$\Delta b_{\text{sum}}$ pivots (§3.2) |
| **R1 · P1** | `NO_CUT = -1` scatter bug, missing `unmatched_valid` mask, 3.36 GB pre-projection edge tensors, `GraphLayer` 4× FFN / Post-LN / padding sign mismatch, `B = 256` OOM | Masked all scatters & zero-clamps; `256 → 64` pre-scatter; oriented cut bonds; dedicated Pre-LN `PolicyGraphLayer(ffn_mult=2)`; width-bucketed micro-batches ($\le 32\text{–}64$) (§4.2, §6.2) |
| **R1 · P1** | Non-equivariant `rel_feats` & `(e1, e2, flip)` replay indices; `regioisomers()` $d = 2, 3$ without atom maps; automorphism hangs & 8× Phase A value mismatch; non-Markovian PPO masks; `TautomerEnumerator` 133 ms CPU stall; coupled Stream 3 calibration risk | Symmetric `sym_rel` & canonical bond-delta replay; site-matched `Tier 1a` ($d=1$) vs. `Tier 1b`; bounded WL-3 orbits (`<=16`); separate $\hat{\Phi}$ and $V_\theta$ heads; stored PPO masks; 3-tier capped `TautomerEnumerator(16)` extraction; decoupled offline verifier refresh (`weight <= 0.20`); Milestone 1 zero-RL baseline (§4.3–§9) |
| **R2 · P1** | `Branch 2 Switch` BFS connectivity took 3–5 ms/graph at $N = 80$; `g_pol` pair concat wasted 43% FLOPs; OOF-FP RDKit latency & `swapped`/`blind` `fp_valid` hygiene; frozen `FRAGMENTS = 128` checkpoint shift & tie-averaging shape conflict | Exact $O(1)$ `(bridge, xor_label, sides)` switch connectivity; broadcast-add `W_g(g_pol)`; budgeted 0.075–0.196 ms RDKit bit-info + `fp_valid` hygiene (`80`/`144` tokens); frozen `CRv2` kept at `128`, parity-gated `256`, tie-averaging isolated to Evidence Injection scatter (§3.2, §4.1–§4.3, §8) |
