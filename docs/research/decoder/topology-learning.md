# Learning global topology in a conditional discrete graph diffusion decoder

**Status, 2026-11-08.** Candidate 1 ran as `pretrain-short-jointh-cfg`: guidance at s = 2 raised true-fingerprint
fidelity but left the rings unchanged. Candidate 4 ran as `-ringaux` (level), and uniform training steps, a check on
candidate 2's premise, were worse. The polydec distortion itself, stochasticity η (3) and the projector (5) were not
run ([decoder night](../../ongoing/autoresearch/decoder-night.md)).

Literature review, 2026-11-05. Question: at a fixed training budget, what makes a DiGress-style
conditional bond-diffusion decoder reproduce ring statistics (7+-membered rings, bridged systems)
instead of inventing macrocycles and cages. Our defect: 46-70% of samples carry a 7+-ring and
45-61% a bridged system against 4.5% and 4.9% in the truth, even with the true fingerprint
(`outputs/benchmark/*.log`, autoresearch rows `decoder-benchmark` to `pretrain-short-jointh-steps100b`, now in [Decoder night](../../ongoing/autoresearch/decoder-night.md)).

Everything below is from the cited papers; where a paper's own text or tables were unreachable the
claim is marked **unverified**.

## What the field measures

No paper in this literature measures our two quantities directly. The closest published ring
metrics are:

- MolDiff: JS divergence of the number-of-rings distribution (`JS #rings`) and of n-sized ring
  counts averaged over n = 3-9 (`JS #n-sized rings`), plus a count of intersecting (fused/bridged)
  rings. MolDiff 0.062 / 0.092 / 8.00 against EDM 0.106 / 0.107 / 3.67.
- UDLM/D-CFG: mean ring count of generated molecules against data (QM9 data mean 1.74).
- MOSES scaffold similarity (DiGress 14.8, ConGress 16.4, GraphINVENT 12.7, JT-VAE 10.0, SMILES
  VAE 5.9) — DiGress's own paper ties this to predicting new ring structures and notes DiGress
  trails SMILES and fragment methods on it.
- DMol reports no ring table; its claim that DiGress "cannot preserve the structures and
  frequencies of important drug network motifs, including carbon rings" is qualitative, supported
  only by shingle distance (MOSES 0.647 DiGress / 0.683 DMol).

So our 7+-ring and bridged-fraction numbers have no external baseline. Two consequences: the
excess is probably common in DiGress-family models and simply unmeasured, and we cannot calibrate
"how much is fixable" from the literature.

## Mechanism evidence on where global topology is decided

- Sclocchi, Favero & Wyart (PNAS 2025, arXiv 2402.16991): in a hierarchical data model the
  probability of recovering the *root* latent (the class) has a sharp phase transition at a noise
  threshold, while low-level latents change smoothly. Beyond the transition the sample keeps its
  low-level parts but changes class. Read onto our bonds: the ring system is a high-level latent and
  is committed in a narrow band of high-noise steps; local bond orders are not. Continuous image
  diffusion, so the transfer is an analogy, not evidence.
- DeFoG (arXiv 2410.04263), Sec. 5.3 and App. C.2, argues the opposite end matters for *constraint
  satisfaction*: "graphs often experience abrupt transitions due to the random sampling of
  categorical data", those transitions "can violate hard constraints, such as planarity", and the
  late (near-clean) steps "are thus critical for error detection and correction".
- DeFoG App. C.2, QM9: "validity appears primarily influenced by the sampling distortion method",
  while "for FCD, the training distortion plays a more significant role". Distribution-level
  fidelity (the family our ring statistics belong to) is a *training-time* time-allocation
  question; validity is a *sampling-time* one.

Both together say: keep low-noise emphasis for validity, but the distribution of training time
across t is the lever on distribution-level statistics. Note that DeFoG's chosen molecular train
distortion (polydec, below) concentrates on the *clean* end, so the literature does not support
moving our training mass toward high noise; it supports changing the *shape* of the allocation.

## Candidate mechanisms

### Time distortion (DeFoG) — replaces our 80/20 focused-timestep mixture

Mechanism: sample training times uniformly, then pass them through a monotone bijection
f: [0,1] -> [0,1] (t = 1 is clean data in DeFoG's convention). Functions: polyinc f = t²
(mass at the noisy end), cos f = (1 - cos πt)/2 (mass at both ends), revcos f = 2t - (1 - cos πt)/2
(mass in the middle), polydec f = 2t - t² (mass at the clean end, monotonically increasing density),
identity. The same functions reused at sampling time change step sizes: polydec gives
"progressively smaller time steps ... more refined graph edits ... as t' approaches 1".

Evidence: every molecular config in the released repo (`configs/experiment/{moses,guacamol,zinc}.yaml`)
uses `train.time_distortion: polydec` and `sample.time_distortion: polydec`; the paper states for
molecules that "the polydec distortion function accelerates convergence significantly and provides
noticeable performance improvements", and Fig. 4(b) shows convergence curves on MOSES/Tree where
sample distortion plus matched train distortion improves convergence. Headline: MOSES validity 92.8
against DiGress 85.7; GuacaMol validity 91.7 at 10% of the steps against DiGress 85.2 at 500 steps;
at 30% of the training epochs DeFoG already gets QM9 validity 99.0 (99.3 fully trained) and planar
validity 95.5 (99.5 fully trained). No per-distortion molecular ablation table is published
(Fig. 20 is qualitative), so the *size* of the distortion effect on molecules is **unverified**.

Applies directly. Our current scheme is a two-mode mixture (80% uniform over 5-26, 20% uniform over
1-50), which leaves steps 27-50 at about 10% of the mass with a discontinuous density. A monotone
distortion keeps more mass at low noise (which focus-e5 and EQGAT-diff both support) while giving
the mid and high range continuous coverage. Cost: a few lines, zero compute. It is a replacement,
not an addition.

### Time-dependent loss weighting (EQGAT-diff) — replaces or complements the mixture

Mechanism: weight the loss by a truncated SNR function w_s(t) instead of uniformly; this
up-weights low-noise (near-data) steps, with the authors' rationale that "denoising requires high
accuracy close to the data distribution for generating valid molecules" while errors near the noise
end are negligible. The weight multiplies the whole objective including the categorical atom-type
and bond cross-entropies, not only coordinates. The published formula
w_s(t) = min(0.05, max(1.5, SNR(t))) is internally inconsistent with the surrounding text (clip at
1.5 plus exponential decay), so the exact function is **unverified**.

Evidence (5 runs each): QM9 molecule stability 98.68 against 97.39 uniform, validity 98.96 against
97.99; GEOM-Drugs stability 91.60 against 87.59, validity 84.02 against 71.44, connected components
95.08 against 86.57; Crossdocked validity 89.62 against 85.51 with bond-angle W1 2.12 against 4.37.
Data efficiency: on 25% of GEOM-Drugs, w_s(t) gives 88.39 stability against 74.12 with uniform
weighting, and App. A.4.1 says the 25% w_s(t) model converges similarly to the 100% uniform model —
a 4x data-efficiency claim from a weighting change alone. No ring metrics reported.

Applies with a caveat: this is the same direction as our focus (emphasise low noise), so it is
partly redundant with what we already do, and it predicts the *validity* gain we already have
rather than a ring gain. Its value here is as the smooth form of the focus: weighting over all t
instead of starving steps 27-50. Cost: zero compute. Note the direction conflict with the
hierarchical-phase-transition reading above; nothing in the literature resolves it for ring
statistics.

### Classifier-free guidance on the conditioning signal

Mechanism: train the denoiser with the condition dropped with probability ρ, then at sampling
combine conditional and unconditional predictions. FreeGress (ECML PKDD 2024, arXiv 2312.17397)
gives both forms, in probability space
p(x⁰|G^t) + s·(p(x⁰|G^t, y) - p(x⁰|G^t)) and in log space, applied identically to nodes and edges.
D-CFG (UDLM, arXiv 2412.10193) is the per-token product form
p_θ(z_s|z_t, y)^γ · p_θ(z_s|z_t)^(1-γ)/Z.

Evidence:
- FreeGress tests ρ ∈ {0, 0.1, 0.2} and s ∈ {1,3,5} (QM9), {1,2,3} (ZINC). QM9 µ at ρ = 0.1: MAE
  1.06/0.74/0.67 at s = 1/3/5 with validity 88.3/83.7/77.7. ZINC LogP at ρ = 0.1: MAE 0.22/0.17/0.18
  at s = 1/2/3 with validity 84.7/84.9/82.2. So guidance buys up to a 37% MAE reduction on a
  conditioning target at a cost of roughly 2-10 validity points, and the trade-off is mild up to
  s ≈ 2-3.
- D-CFG with *ring count* as the condition is the only published demonstration that guidance moves
  ring statistics: QM9 data mean ring count 1.74; D-CFG raises generated mean ring count to 4.88
  (UDLM, 998.2 valid of 1000 sampled, 216.2 novel), 5.26 (MDLM, 90.0 valid) and 4.83 (AR, 441.4
  valid). The authors state MDLM and UDLM are "better suited" than AR for ring count, and that only
  UDLM improves as γ grows, because masked models cannot revise an unmasked token.
- DiffMS (arXiv 2502.09571) says its fingerprint-conditioned decoder "falls under classifier-free
  guidance" but reports no dropout rate and no guidance scale; i.e. the closest published system to
  ours never exploits the scale. (The report of a dropout rate is **unverified**; the paper's
  appendix does not give one in the reachable text.)

Applies directly and is the only candidate that also answers the pending diagnostic "do the
decoder's ring choices depend on the fingerprint at all": the unconditional branch is exactly the
measurement. Our top-64 Morgan bits encode ring environments, so if ring errors are the model
ignoring the condition, scaling the conditional-minus-unconditional difference should cut them; if
the gap is zero, the fingerprint carries no usable ring information at the decoder and the
remaining work is in the encoder. Cost: condition dropout is free at training; sampling needs a
second forward pass per step (about 2x generation time, or one batched pass with the condition
masked for half the batch).

### Auxiliary structural target instead of the 3D head

Mechanism: supervise the pair features with ring-level targets of the clean graph (per-pair
smallest-ring-size class or same-ring-system flag, per-atom bridgehead flag) instead of 3D
distances. Our `pretrain-short-af3d` run already shows that an auxiliary target computed from
geometry moves the rings (bridged 58.0% against 61.4%/60.6%, 7+-ring 66.6% against 68.9%/68.3%),
but at 2.8x the step time; the ring-level target is the same information without coordinates.

Evidence from the literature is indirect:
- MolDiff's bond predictor guidance (a target that pushes bonds toward chemically consistent
  values) improves JS #rings from 0.105 to 0.062 and JS #n-sized rings from 0.102 to 0.092, and
  raises success rate 0.956 -> 0.993; its early-bond noise schedule improves JS #rings 0.176 ->
  0.062 and JS #bonds-per-atom 0.219 -> 0.115. Both are 3D-specific (their mechanism is making
  bonds decided while atom distances are still near-canonical), so the numbers do not transfer,
  only the direction: explicit supervision of ring-level consistency is where their ring metric
  improves most.
- DiGress's own ablation on QM9 with hydrogens: marginal transitions alone 92.3 validity / 66.8
  molecule stability, marginal plus structural (cycle-count and spectral) features 95.4 / 79.8.
  The paper does not separate cycle counts from spectral features, and the motivation is explicit:
  "standard message-passing networks struggle to detect cycles". Our `-nocycles` and `-rrwp` runs
  show cycle *inputs* are not the bottleneck for us; this candidate is about cycle *targets*.

Cost: one extra head on existing pair features, no coordinates, no equivariant updates — close to
free, and it replaces the af3d head rather than adding to it.

### Noise prior: nothing left to take

- DiffMS ablation (NPLIB1 top-1): marginal 8.34%, empty-graph prior 6.60%, fully-connected 3.36%.
  Marginal, which we use, is the best of the three in the closest published setting.
- DeFoG App. C.1 defines uniform, masking, marginal and absorbing priors and states marginal
  performs at least as well as the others on most datasets, with absorbing best on SBM and
  converging faster across datasets; the per-dataset figure is **unverified** (Fig. 19 not in the
  reachable text). All its molecular configs use `transition: marginal`.
- DiGress QM9 with hydrogens: marginal 92.3 validity against uniform 89.8, but molecule stability
  66.8 ± 11.8 against 70.5 ± 2.1 — the marginal gain is validity, not stability.
- Our own `pretrain-short-jointh-absorbing` is worse (found 4.9% against 9.9%) with rings unchanged,
  which matches UDLM's argument that a masked/absorbing process cannot revise a committed token and
  is therefore less amenable to guidance (genomics D-CFG: MDLM F1 0.88/0.91/0.78 at γ = 1/2/3
  against UDLM 0.91/0.93/0.94; CIFAR10 at T = 128 MDLM FID 64.09 against UDLM 30.48).

Conclusion: prior choice is exhausted for us. The one unexplored point is that marginal bond noise
in a sparse molecular graph is close to an empty prior with a sprinkle of random long-range edges,
which is a plausible source of macrocycles; but absorbing (no spurious edges at all) did not reduce
them, which argues against that story.

### Sampling-time stochasticity, guidance and projectors

- DeFoG stochasticity: the sampling rate matrix becomes R^η = R* + η·R^DB with R^DB satisfying
  detailed balance, so edges can be re-noised and re-decided rather than only denoised. A moderate
  η helps both metrics; V.U.N. degrades past η = 100 at 1000 steps but already past η = 10 at 50
  steps. Released molecular configs use η = 200 (MOSES), 300 (GuacaMol, ZINC) with their default
  step counts. This is *not* what our 100-step and temperature-0.5 diagnostics tested: more steps
  refine the same trajectory, η changes the trajectory's ability to undo a committed bond.
- DeFoG target guidance: R^ω adds ω·δ(z_{t+dt}, z₁)/(Z^{>0}_t · p_{t|1}(z_t|z₁)), pushing toward
  the model's own predicted clean graph; moderate ω helps, excessive ω hurts (Lemma 10 bounds the
  Kolmogorov violation at O(ω); on planar with 50 steps the ratio only worsens from ω = 0.1 against
  ω = 0.02 at 1000 steps). Molecular configs: ω = 0.5 (MOSES), 0.1 (GuacaMol, ZINC).
- ConStruct (arXiv 2406.17341): edge-absorbing noise plus a projector that keeps every intermediate
  graph inside an edge-deletion-invariant property (planarity, acyclicity), improving data validity
  by up to 71.1 percentage points on digital pathology. Ring-constrained Molecular Graph Generation
  (Rigoni, İşlek & Navarin, ESANN 2026, ES2026-129) builds on ConStruct with a projector that
  rejects edge proposals violating bounds on total ring count and maximum ring length, with no
  retraining, reporting ring compliance with high validity on QM9 — **unverified**, the proceedings
  PDF text could not be extracted and no numbers were obtainable.
- Not pursued: DMol's motif supernodes (MOSES validity 87.8 against DiGress 84.8, V.U.N. 75.1
  against 31.8 on QM9, 38-48 average steps against 500, training 60 h against 136 h) would mean a
  different graph representation; GruM's endpoint-conditioned mixture claims diffusion "does not
  explicitly learn the graph structures to be generated", but our decoder already predicts the clean
  graph, so the parameterisation is in effect what GruM argues for; MolHIT (arXiv 2602.17602,
  hierarchical discrete diffusion, "near-perfect validity for the first time in graph diffusion" on
  MOSES) reports no ring numbers in its abstract and would be a rewrite — both **unverified**.

## Ranking by expected ring effect per unit of training cost

| # | Candidate | Replaces | Training cost | Why this rank |
|---|---|---|---|---|
| 1 | Condition dropout + classifier-free guidance scale on the fingerprint | the implicit always-conditional training; no new parameters | zero at training, ~2x at sampling | Only published mechanism shown to move ring counts (D-CFG 1.74 -> 4.88 at 998/1000 valid); the one candidate that also measures whether our ring errors are condition-ignoring; FreeGress shows a 1.5-3x fidelity gain on the conditioned quantity for 2-10 validity points |
| 2 | Smooth time distortion replacing the 80/20 focused mixture, matched at sampling | `FOCUS_STEPS`, `focus_fraction` | zero | DeFoG's only molecular default (polydec at train and sample) and the one lever its own analysis ties to FCD, the distribution-level metric family our ring statistics belong to; removes the 27-50 starvation without abandoning low-noise emphasis; MOSES validity 92.8 vs DiGress 85.7, GuacaMol 91.7 at 10% steps |
| 3 | Sampling stochasticity η (detailed-balance re-noising), optionally with target guidance ω | the plain posterior step in `BondDiffusion.previous` | zero (no training) | Untouched by our diagnostics: 100 steps and temperature change step size and sharpness, not the ability to undo a committed bond; DeFoG's molecular configs use large η; against it, DeFoG's own 50-step regime degrades past η ≈ 10, so the window is narrow |
| 4 | Ring-level auxiliary target (per-pair ring-size / same-ring-system, per-atom bridgehead) on the pair features | the af3d 3D head | near zero (one head) | af3d already moved bridged rings 3 points with a geometric proxy at 2.8x step cost; this supervises the quantity itself at no cost. Literature support is directional only (MolDiff JS #rings 0.105 -> 0.062 from bond guidance; DiGress cycle features 92.3 -> 95.4 validity) |
| 5 | Incremental ring-feasibility projector during sampling | the final constraint solver | zero (no training) | ConStruct's +71.1 points shows per-step projection is far stronger than post-hoc filtering, and the no-solver diagnostic shows 65.6% of ring errors are already in the sampled graph. Ranked last on principle (prefer learnt constraints) and on risk: a hard bound excludes the 4.5% of real molecules with a 7+-ring unless the bound is drawn from the fingerprint; ESANN numbers unverified |

## One 16-minute experiment per candidate

All on the `pretrain-short-jointh` incumbent, one pass over the 1.2M cache, fold-0
decoder-benchmark with the true fingerprint, reading 7+-ring and bridged fractions against the seed
band (found ±1.7, 7+-ring 68.3-69.5, bridged 59.2-61.4).

1. **CFG**: train with the fingerprint-token condition replaced by a learned null token 10% of the
   time (ρ = 0.1, FreeGress's value), everything else identical. Then benchmark three times from the
   same checkpoint at guidance scale s = 1 (the control, equals current behaviour), 2 and 3. Reads
   both the ring effect and, from s = 1 against the unconditional branch, whether ring choices use
   the fingerprint at all. 16 min training plus three 16-min benchmarks.
2. **Time distortion**: replace the mixture with uniform t passed through polydec (in our
   convention, where step 1 is nearly clean and 50 is pure noise, this is the distortion whose
   density increases toward step 1 — i.e. about 36% of samples in steps 1-12 and still 14% in steps
   38-50, against our current ~10% over 27-50). Train once, benchmark once. A second free arm:
   benchmark the same checkpoint with the step grid redistributed by polydec at fixed 50 steps,
   which separates train from sample distortion as DeFoG's analysis does.
3. **Stochasticity η**: no training. Add a detailed-balance term to the reverse step (with
   probability proportional to η·Δt, resample a pair from the marginal prior instead of the
   posterior) and benchmark the existing `pretrain-short-jointh` checkpoint at η ∈ {1, 5, 10},
   staying inside DeFoG's 50-step window. Three 16-min benchmarks, no GPU training.
4. **Ring target**: replace the af3d distance head with a head on the pair features predicting, for
   each pair, the size class of the smallest ring containing both atoms in the clean graph (none,
   3, 4, 5, 6, 7+) plus a per-atom bridgehead flag, cross-entropy weight 0.1, targets precomputed
   once on the cache. Train once, benchmark once; compare against `pretrain-short-base`/`-s1` and
   `pretrain-short-af3d` on the same 1.2M pass.
5. **Projector**: no training. In the sampler's final 10 steps, reject any pair flip that would
   create a ring larger than 6 or a third ring at an existing bridgehead, unless the fingerprint's
   top-64 bits contain a large-ring environment; benchmark the existing checkpoint once and check
   that found does not fall (the risk is that it removes correct macrocycles, which `found` and
   `kept` will show).

Candidates 3 and 5 cost no GPU training at all, so they are the cheapest reads of the night;
candidate 1 is the highest-information single training run.

## Sources

- DiGress, arXiv 2209.14734 (ablation Table 6; scaffold similarity; cycle-feature motivation)
- DeFoG, arXiv 2410.04263 and github.com/manuelmlmadeira/DeFoG (distortions, priors, η, ω, RRWP)
- EQGAT-diff, arXiv 2309.17296 (time-dependent loss weighting, PubChem pretraining, 25% data)
- MolDiff, arXiv 2305.07508 (bond-first schedule, bond guidance, JS #rings)
- DiffMS, arXiv 2502.09571 (fingerprint-conditioned DiGress decoder, prior ablation, pretraining scale)
- FreeGress, arXiv 2312.17397 (condition dropout ρ, guidance scale s, MAE/validity trade-off)
- UDLM / D-CFG, arXiv 2412.10193 (uniform vs masked under guidance, QM9 ring-count steering)
- ConStruct, arXiv 2406.17341 (per-step projector)
- Ring-constrained Molecular Graph Generation, ESANN 2026 ES2026-129 (ring projectors; unverified)
- DMol, arXiv 2504.06312 (motif supernodes, DiGress efficiency comparison)
- GruM, arXiv 2302.03596 (endpoint-conditioned mixture)
- MolHIT, arXiv 2602.17602 (hierarchical discrete diffusion; abstract only)
- Sclocchi, Favero & Wyart, PNAS 2025 / arXiv 2402.16991 (phase transition for high-level latents)
