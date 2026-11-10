# Cross-modal leakage and exposure bias in joint diffusion/flow models

**Status, 2026-11-08.** Background for the 3D decoder runs (`scratch3d-e5`, `pretrained3d-e5`, `scratchbf-e5`,
`pretrain-short-af3d`, `pretrain-short-output3d`), which failed or cost too much per step; 3D in the decoder is closed
([Decoder pretraining at 5M](../../ongoing/autoresearch/decoder-pretraining.md), [decoder
night](../../ongoing/autoresearch/decoder-night.md)).

Literature review, 2026-11-04. Scope: jointly denoising two coupled outputs where one modality can give away the other (3D geometry vs. bond graph; protein structure vs. sequence), plus the exposure-bias literature. All claims below were read from the paper HTML unless marked *unverified*.

---

## 1. Per-modality noise schedules (decide one modality first)

### MiDi — "MiDi: Mixed Graph and 3D Denoising Diffusion for Molecule Generation", Vignac, Osman, Toni, Frossard, 2023. https://arxiv.org/abs/2302.09048
- Explicitly states the asymmetry we care about: "the 2D connectivity structure can be predicted relatively well from the 3D conformation", but a conformation is not determined by the graph. On QM9 "the bonds can be determined easily" from the conformation; on GEOM-DRUGS bonds "cannot be determined solely from pairwise distances".
- **Mechanism:** *adaptive* (per-component) noise schedule, ᾱ_t = cos²(π/2 · ((t/T+s)^ν/(1+s))), with a different exponent ν per component so that some components are resolved earlier in sampling. QM9: ν_r (coords) = 2.5, ν_y (bonds) = 1.5, ν_x (atom types) = 1, ν_c (charges) = 1. GEOM-DRUGS: ν_r = 2. Stated rationale: coordinates and bond types should be roughly estimated first, atom types/charges refined later. The adaptive GEOM model was *fine-tuned* from a uniform-schedule checkpoint, not trained from scratch.
- **Evidence (no dedicated ablation table; numbers from main/appendix tables, mol-stable / validity / connected):**
  - QM9 explicit H: uniform 96.1 / 96.6 / 99.8 → adaptive 97.5 / 97.9 / 99.9; bond-length error 1.6e-2 → 0.3e-2 Å.
  - GEOM explicit H: uniform 89.9 / 74.5 / 90.5 → adaptive 91.6 / 77.8 / 90.0; valency error 2.9e-2 → 0.8e-2; angle error 1.43° → 1.07°.
  - GEOM implicit H: validity 93.2 → 96.7.
  - QM9 implicit H: uniform is *better* on geometry metrics (bond lengths 0.8e-2 vs 1.6e-2); authors note the adaptive schedule "is not effective on the simpler dataset".
- Loss weights: λ_r = 3 (coords, MSE), λ_y = 2 (bonds, CE), λ_c = 1, λ_x = 0.4; chosen to balance terms, then cross-validated.
- **Applicability:** the ν_r = 2.5 / ν_y = 1.5 pair is exactly the setting we inherited, and the paper's own rationale is that coordinates come first *because* bonds can be read off them. The evidence that this helps is from unconditional generation and is modest and dataset-dependent; nothing in MiDi measures the training-time shortcut.

### MolDiff — "MolDiff: Addressing the Atom-Bond Inconsistency Problem in 3D Molecule Diffusion Generation", Peng, Guan, Liu, Ma, 2023. https://arxiv.org/abs/2305.07508
- Closest paper in spirit to our failure. Frames the problem as *atom-bond inconsistency*: atoms generated without regard to bonds leave "no corresponding bond solution". Explicitly argues "the chemical bonds are not determined solely by the distances and types of atoms" (aromatic context changes bond length).
- **Mechanism:** opposite ordering to MiDi — bonds are destroyed *faster* than atoms, so bonds are decided *later* in sampling: "the information level ᾱ_t of bond types decay to zeros much faster than the atoms". Two-stage forward process: steps ~1–600 diffuse bonds to the none-bond prior while atoms are barely perturbed; steps ~600–1000 diffuse atoms. Rationale: once atom-pair distances deviate from bond lengths, learning bonds for those pairs is meaningless. Schedule params: atoms s1=0.9999, sT=0.0001, w=3; bonds stage 1 s1=0.9999, sT=0.001, w=3; stage 2 s1=0.001, sT=0.0001, w=2.
- A separate **bond predictor** takes noised atom types + noised positions + t and predicts clean bond types; its confidence C = Π c(F_ij) is used as **bond guidance** on the position mean: μ_θ + s ∇log C with s = 1e-4 ("improving the confidence of the bond predictor … equivalent to rendering more accurate bond lengths").
- **Evidence (Tables 3–4, full vs. ablations):** no-schedule variant: RMSD 1.005 vs 0.939, JS bond lengths 0.461 vs 0.365, JS bond angles 0.224 vs 0.155, JS #bonds/atom 0.219 vs 0.115, JS #rings 0.176 vs 0.062 (but JS basic bond types 0.039 vs 0.093, i.e. worse with the schedule); validity/connectivity/success essentially unchanged (1.000/0.993/0.993 vs 0.997/0.996/0.993). No-guidance variant: success 0.956 vs 0.993, RMSD 1.027 vs 0.939, JS dihedrals 0.202 vs 0.162.
- **Applicability:** directly relevant as a counter-example to MiDi's ordering — a geometry-first/bonds-late schedule plus geometry-moved-by-bond-confidence guidance. But MolDiff is unconditional, and in our setup the conditioning (spectrum) is supposed to determine the graph, so "bonds decided last" fights the conditioning.

### FlowMol — "Mixed Continuous and Categorical Flow Matching for 3D De Novo Molecule Generation", Dunn & Koes, 2024. https://arxiv.org/abs/2404.19739
- Uses MiDi's cosine form α_t = 1 − cos²((π/2) t^ν) with per-modality ν: QM9 ν = (1, 2, 2, 1.5) for positions, atom types, charges, bond orders; GEOM (1, 2, 2, 2). Loss weights (3, 0.4, 1, 2) taken from MiDi. **No schedule ablation**, and the paper does not state a rationale for the ordering or discuss positions determining bonds.

### SemlaFlow — "SemlaFlow: Efficient 3D Molecular Generation with Latent Attention and Equivariant Flow Matching", Irwin, Tibo, Janet, Olsson, 2024/2025. https://arxiv.org/abs/2406.07266
- **Single shared time** for all modalities; coords use t ~ Beta(2.0, 1.0), categorical interpolants use the same t against a uniform prior.
- **Input perturbation present but unmotivated:** interpolated coordinates are sampled as x_t ~ N(t·x₁ + (1−t)·x₀, σ²) with **σ = 0.2** — "a small amount of gaussian noise is added to the interpolated coordinates", with no stated reason and no ablation.
- Self-conditioning (after HarmonicFlow): half of each batch trained with self-conditioning, conditioning inputs detached; atoms/bonds conditioned on softmax-normalised probabilities.
- Loss weights QM9 (λ_x, λ_a, λ_b, λ_c) = (1.0, 0.2, 0.5, 1.0); GEOM same but λ_b = 1.0.
- No leakage or exposure-bias discussion. Argues only against inferring bonds post hoc (bond-inferring baselines have near-0 molecular stability on GEOM).

### EQGAT-diff — "Navigating the Design Space of Equivariant Diffusion-Based Generative Models for De Novo 3D Molecule Generation", Le, Cremer, Noé, Clevert, Schütt, ICLR 2024. https://arxiv.org/abs/2309.17296
- Adopts MiDi's adaptive schedule and ν values but **runs no schedule ablation of its own** (cites Vignac et al.).
- Does ablate things that matter to us:
  - **Timestep loss weighting** (truncated-SNR w_s(t) vs uniform). GEOM-Drugs: mol-stability 87.59 → 91.60, validity 71.44 → 84.02, connected components 86.57 → 95.08. QM9: 97.39 → 98.68, 97.99 → 98.96, 99.70 → 99.94. (Note: the printed formula w_s(t) = min(0.05, max(1.5, SNR(t))) is inconsistent with the text's description — treat the exact form as *unverified*.)
  - **x₀- vs ε-prediction** (all-continuous): GEOM mol-stability 90.46 vs 85.19, validity 80.96 vs 79.13. Attributes the ε-model's weakness to the molecular *graph* not being denoised accurately during sampling, so final edge features violate valency — i.e. a sampling-time graph failure, not a training-loss failure.
  - **Discrete > continuous for categoricals:** GEOM 91.60 vs 90.46 stability; QM9 98.68 vs 96.45.
  - Extra chemical input features (aromaticity, rings, hybridisation) push GEOM stability to 94.51 / validity 87.89.
- Loss weights λ_x = 3 (coords), λ_e = 2 (edges), λ_h = 0.4 (atom types). No self-conditioning. No discussion of bonds being inferable from coordinates.

### UniGEM — "UniGEM: A Unified Approach to Generation and Property Prediction for Molecules", ICLR 2025. https://arxiv.org/abs/2410.10516
- Relevant as the extreme case: **atom types are not diffused at all**; only coordinates are. Atom types are a *prediction* head (L1 loss) active only in the "growth phase" (t ≤ t_n), and at generation are predicted from the final coordinates at t = 0.
- Motivation for removing types from the diffusion: jointly diffused atom types in EDM "oscillate between two categories" late in sampling and inject coordinate error. Phase boundary t_n tuned empirically: t_n ∈ {1, 10, 100} with T = 1000, best at 10.
- **Evidence (QM9, atom/mol stability):** EDM 98.7 / 82.0; atom-type loss only 89.3 mol-stable; both losses (UniGEM) 99.0 / 89.8; **naive multi-task joint training 98.0 / 76.0 — worse than EDM**; oversampling the growth phase without the separate network branch 80.1.
- **Applicability:** shows that making the discrete modality a *readout* of the continuous one can beat joint denoising — but this is the direction opposite to ours (we want the spectrum, not the geometry, to determine the graph), and it works only because types really are a function of the final geometry in their data.

---

## 2. Independent / decoupled timesteps per modality

### UniDiffuser — "One Transformer Fits All Distributions in Multi-Modal Diffusion at Scale", Bao et al., 2023. https://arxiv.org/abs/2303.06555
- Each training example draws **two independent timesteps** t^x (image), t^y (text), each uniform on {1..T}; the network predicts noise for both.
- This single change makes one network represent all conditionals: t^y = T marginalises text (→ pure image model), t^y = 0 gives image|clean text, t^x = t^y = t gives joint sampling; classifier-free guidance is obtained by setting the other modality's timestep to T with fresh noise, so no null token is needed.
- **No ablation of tied vs independent timesteps.** They note only "slightly higher variance" in the gradient estimate and no slower convergence. Reference numbers: zero-shot COCO FID 9.71 (CFG 3) vs Versatile Diffusion 10.09, Stable Diffusion 8.59.
- They do **not** discuss cross-modal leakage/shortcut. The paper is the canonical citation for the mechanism, not for the diagnosis.

### MultiFlow — "Generative Flows on Discrete State-Spaces: Enabling Multimodal Flows with Applications to Protein Co-Design", Campbell, Yim, Barzilay, Rainforth, Jaakkola, 2024. https://arxiv.org/abs/2402.04997
- Separate noise levels t (structure) and t̃ (sequence): "learn over different relative levels of corruption between the sequence and structure". Setting one time to 1 fixes that modality, giving folding / inverse folding / inpainting from the same network. Co-design sampling runs both 0→1 together — **no structure-first ordering**.
- **No leakage or ignored-modality analysis.** The failure they report is low co-design designability, measured by self-consistency (ESMFold refold, scRMSD < 2 Å).
- **Evidence (Table 3):** co-design designability 0.42 without distillation → **0.86** with; diversity 72 → 143. PMPNN-8 designability 0.89 → 0.99. Their fix is *distillation / one round of ReST*: replace each training structure's sequence with the best of 8 ProteinMPNN designs (lowest scRMSD), plus 4,179 self-generated designable structures added to 18,684 PDB chains. Motivation: "the original PDB sequences achieved worse designability than PMPNN". Forward folding stays weak (RMSD 15.3 ± 4.5 vs ESMFold 2.7 ± 3.9).
- Also uses purity sampling for unmasking amino acids and stochasticity η = 20, temperature 0.1 for co-design.
- **Applicability:** decoupled times are the established mechanism; the *fix for poor joint quality* here was retraining on better (model-generated) targets, which is a form of training on own/third-party predictions.

### La-Proteina — "La-Proteina: Atomistic Protein Generation via Partially Latent Flow Matching", Geffner et al., 2025 (ICLR 2026). https://arxiv.org/abs/2507.09466
- Strongest quantitative case for per-modality times and schedules. Separate times t_x (α-carbons) and t_z (per-residue latents, which carry sequence + side chains), sampled **independently** in training with deliberately skewed marginals: p_tx = 0.02·U(0,1) + 0.98·Beta(1.9, 1); p_tz = 0.02·U(0,1) + 0.98·Beta(1, 1.5) — chosen so pairs with t_x > t_z (structure ahead of sequence) are sampled more often, matching the inference schedules.
- States "This flexibility is vital for achieving strong performance"; a single coupled time "leads to worse results"; and "schedules evolving x_Cα faster than z yield the best results".
- Sampling schedules (Appendix E, N = 400): α-carbons exponential f_x(t) = (1 − 10^(−2t))/(1 − 10^(−2)); latents quadratic f_z(t) = t².
- **Evidence:** all-atom co-designability (unconditional, 100–500 residues) 68.4% (La-Proteina, η = 0.1/0.1), 75.0% with triangular layers, vs P(all-atom) 36.7%. Schedule pairing ablation (Table 8): exponential-x / quadratic-z 68.4% vs exponential-x / uniform-z 50.6%; other pairings "did not yield competitive co-designability values" (no numbers). **No same-schedule/coupled run is reported.** VAE ablation (Table 7): encoding α-carbons into the latent too drops all-atom co-designability to 21.2 vs 82.4 — explicit α-carbon modelling is "a cornerstone". Noise scale: co-designability 68.4 → 60.6 → 53.8 as η_x goes 0.1 → 0.2 → 0.3.
- Does **not** discuss side-chain→sequence leakage in prior models.

### APM — "An All-Atom Generative Model for Designing Protein Complexes", Chen, Xue et al., 2025. https://arxiv.org/abs/2504.13075
- **The clearest explicit statement of our failure mode in the protein literature, and the clearest architectural answer.**
- Problem as stated: the sequence–structure "dependency is disrupted during the independent noising process of each modality". Fix 1: decoupled noise levels t_S, t_T ~ U(0,1) each, "so that the noising level for each modality does not completely align". Fix 2: with **probability 0.5** the example becomes a folding or inverse-folding task, i.e. one modality is clean — explicitly to strengthen the cross-modal dependency.
- **Leakage-driven architecture choice:** side-chain torsions are *excluded* from the co-generation (Seq&BB) module and predicted by a separate module, because a flow-matching side-chain model "would receive noised torsions that still encode amino acid type, causing sequence leakage". Evidence offered: "rapid convergence of amino acid type loss during training" — the same symptom as our 4x graph-loss drop. Appendix C analyses side-chain torsion distributions over 22,281 PDB chains and concludes "the sidechain torsion angles retain substantial information about the amino acid types even being noised", attributing it to near-identical torsion distributions for e.g. F/Y/W.
- **Training on own predictions:** the Refine module is trained in phase II to "predict the real protein based on the generated one", taking generated (Ŝ₁, T̂₁, χ̂) as input; it is initialised to make zero change to the Seq&BB output. Sampling blends 0.8 Seq&BB / 0.2 Refine once t_S ≥ 0.8.
- **Gaps:** no coupled-vs-decoupled ablation and no quantitative leakage measurement; the loss-convergence claim is qualitative. Appendix D.3 ablates all-atom information (Seq&BB only) for complexes: ΔG mean ≈ 0, median −33, attributed to interface clashes.

### SimpleDesign — "SimpleDesign: A Joint Model for Protein Sequence and Structure Codesign" (2026). https://arxiv.org/abs/2609.03377
- Independent time axes: sequence t ~ U(0,1) with per-position masking prob 1 − t; structure t′ ~ p_str = Beta mixture with a small uniform component, biased toward late (near-data) timesteps. λ_a = λ_x = 1.0. The (t, t′) plane spans folding (t≈1, t′≈0), inverse folding (t≈0, t′≈1) and co-design regions.
- Does **not** discuss leakage or exposure bias. Nearest observation (Sec. 4.4): lower sequence diversity is attributed to "progressive structure realization … in parallel to sequence unmasking" constraining sequence generation — a hypothesis, not measured. The sequence-first vs structure-first comparison is in Appendix A.7 and I could not read it (*unverified*).

---

## 3. Leakage recognised and designed around (protein all-atom models)

### Protpardelle — "An all-atom protein generative model", Chu, Kim, Cheng, El Nesr, Xu, Shuai, Huang, bioRxiv 2023 / PNAS 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC10245864/
- Names the mechanism: the model could "infer the sequence from the atom mask and memorize the structure given this sequence, or 'sequence leakage'", creating a distribution shift when the sequence is implausible.
- **Mitigations:** (a) *obscuring the atom mask* by noising all 37 atom-position slots, not just those used by the true residue; (b) a "superposition" over all 20 side chains in an atom73 layout, with the forward process acting only on real proteins so the model never sees the true mask in training; (c) a mini-MPNN sequence head that takes the denoised x₀ structure and optionally its own previous sequence prediction — "a strategy akin to self-conditioning".
- **Schedule / cadence:** single log-normal noise schedule (all-atom μ = −1, σ = 1.5; backbone-only μ = −1.2, σ = 1.2). "A simple scaling of the noise scale for the sidechains … did not appear to be beneficial"; custom per-modality schedules were not explored. Backbone atoms are denoised every step, side chains only when selected, so "the sidechain atoms will typically see larger Δσ integration steps than the backbone" — an *effective* per-modality schedule from update cadence rather than from the noise schedule.
- **Co-design scheduling:** mini-MPNN co-design is skipped for the first 60% of sampling steps; resampling rate annealed linearly 1 → 0; final sequence from full ProteinMPNN. The sequence head is trained with coordinate noise skewed heavily toward 0 because the model "does not train effectively if it is frequently shown very noisy structures". Mini-MPNN reaches ~38% sequence recovery.
- **Measurement:** leakage is a *hypothesis*, never quantified — "we cannot rule out" overfitting; a secondary-structure bias (preference for ~50% helix / 20% sheet) is floated as possibly caused by leakage. Reported failures: side chains with bond lengths "wrong by several angstroms"; bond metric ≈0.11 vs 0.01–0.02 for unrelaxed natural proteins; step-scale sensitivity (bond metric 0.28–0.33 at step scale 1.5 vs ~0.08–0.19 at 1.2); scRMSD success ~60% up to length 150, degrading by 1–2 Å beyond; the all-atom model "appears less robust at all lengths" than the backbone-only one. A second-stage rotamer repacking conditioned on backbone+sequence "entirely removed any faulty sidechains".
- **Applicability:** closest analogue to feeding geometry into the bond head. Their answer is to make the geometry input *uninformative about the discrete label* (noise all slots / superposition), not to drop it.

### Pallatom / P(all-atom) — "P(all-atom) Is Unlocking New Path For Protein Design", Qu et al., ICML 2025. https://www.biorxiv.org/content/10.1101/2024.08.16.608235
- Same diagnosis, different fix: an **atom14** representation where every residue has 14 slots, unused slots filled with *virtual atoms placed at Cα* (Gly: 10 virtual; Cys: 8), and all side-chain atoms given a uniformly masked element type, "effectively preventing sequence information leakage while maintaining structural integrity". Only backbone atoms keep element identities. Consequence: deliberate degeneracy between Asn/Asp, Glu/Gln, Cys/Ser, Thr/Val.
- Sequence is **decoded after generation** (SeqHead: linear layer on aggregated atom embeddings → 20-way logits, low-temperature softmax at the final step), not mid-trajectory; the paper notes side-chain coordinates alone do not expose element identity, "preventing direct extraction of protein sequence information from the atomic coordinates alone".
- **Self-conditioning / recycling:** pair features include "self-condition template distograms from previous predictions"; partially denoised coordinates are recycled into pair embeddings z_ij as relative distance matrices (differentiable), with triangle updates removing geometrically inconsistent features.
- **Ablations (text only, numbers in tables I could not read — *unverified numerically*):** removing recycling (woRC: recycled pair input replaced by a zero matrix, no backprop) causes "a substantial reduction in DES-aa" (sequence-side designability) while DES-bb is "almost unchanged"; a sequence-guided *hybrid14* variant (multiplying predicted sequence probabilities with reference conformers via self-conditioning) "failed to improve performance but actually resulted in reduced sequence quality". Sampling: 200 steps, γ₀ = 0.2, η = 2.25.
- **Note of direct relevance:** replacing the recycled geometry-derived pair input with **zeros** damaged the discrete (sequence) head specifically — the same intervention and the same direction of effect as our zero-initialised geometry fine-tune.

### Protpardelle-1c — "Conditional Protein Structure Generation with Protpardelle-1c", bioRxiv 2025. https://www.biorxiv.org/content/10.1101/2025.08.18.670959
- Not a leakage paper, but reports that their backbone-only guidance term did not depend on motif side-chain coordinates; letting ProteinMPNN redesign all positions including motif residues raised MotifBench 4.97 → 10.18, and side-chain conditioning raised it to 28.16 (vs RFdiffusion 21.27). Read as a probe of how much the side-chain channel carries, this is suggestive but not a leakage measurement (*my reading, not the paper's framing*).

### ProteinGenerator — "Multistate and functional protein design using RoseTTAFold sequence space diffusion", Lisanza, Gershon et al., bioRxiv 2023 / Nat Biotechnol 2025. https://www.biorxiv.org/content/10.1101/2023.05.08.539766
- Diffuses in *sequence* space and predicts structure at each step (so structure is a readout, not a co-diffused modality) — the mirror of UniGEM. Loss: CE on sequence + FAPE on structure. Known weakness: at longer lengths, success in refolding to the designed structure is below RFdiffusion+ProteinMPNN. I did **not** verify whether self-conditioning is used (*unverified*).

### Survey — "Towards deep learning sequence-structure co-generation for protein design", 2024. https://arxiv.org/abs/2410.01773
- Checked specifically for a leakage discussion: the review **never uses the term** and does not discuss sequence information leaking via side chains or atom masks. It describes P(all-atom)'s atom14 as the model "learn[ing] to implicitly assign an amino acid identity to each residue" — presented as a feature, not a hazard. Also notes that current co-generation models "ultimately sample [modalities] independently given the model outputs", and that Protpardelle uses the predicted backbone to guide sequence design then denoises side chains, while P(all-atom) decodes sequence after generation. PLAID, La-Proteina, APM, DPLM-2 are absent from it.

---

## 4. Exposure bias in diffusion: diagnosis and remedies

### Input perturbation — "Input Perturbation Reduces Exposure Bias in Diffusion Models", Ning, Sangineto, Porrello, Calderara, Cucchiara, ICML 2023. https://arxiv.org/abs/2301.11706
- Perturb the *training input only*: y_t = √ᾱ_t x₀ + √(1−ᾱ_t)(ε + γ ξ), ξ ~ N(0, I) independent, **γ = 0.1** constant across timesteps and datasets; the regression target stays ε (so the extra noise is never predicted).
- Measurement: noise a real image to x_t, run the reverse process from x_t, measure FID of the result vs data; error grows with the number of reverse steps. Deterministic variant measures per-pixel L1 between x₀ and x̂₀. They do *not* directly compare train vs sample-time errors.
- **Evidence (ADM, 1000 steps, FID baseline → IP):** CIFAR-10 2.99 → 2.76; ImageNet 32 3.60 → 2.87; LSUN tower 64 3.39 → 2.68; CelebA 64 1.60 → 1.31; FFHQ 128 **9.65 → 2.98**. CelebA 1.27 at 900 steps. Also 37.5% training-time savings.
- **Applicability:** the single cheapest analogue of our situation — inject extra noise into the modality the other head reads, keep the target clean. Note it perturbs the *same* modality it predicts; the cross-modal version (perturb geometry, keep bond target) is not studied here.

### Epsilon scaling — "Elucidating the Exposure Bias in Diffusion Models", Ning, Li, Zhang, Wang et al., 2023/2024. https://arxiv.org/abs/2308.15321
- **Best diagnostic toolkit for our problem.** Two measurements: (1) δ_t = (√β′_t − √β̄_t)², the gap between the *training* variance of x_t and the variance of the multi-step *sampling* distribution at the same t — shown to correlate strongly with FID and to accumulate toward the end of sampling; (2) comparison of the L2 norm of the network's ε output on ground-truth x_t (training) vs on sampled x̂_t (inference) — the norm is *larger* at sampling, read as the vector field being inaccurate off-trajectory.
- Fix: training-free, scale the predicted ε by λ(t) (uniform λ = b, or linear λ(t) = kt + b). Explicitly corrects magnitude, not direction, so it "cannot fully remove exposure bias".
- **Evidence:** CIFAR-10 uncond., 100 steps, ADM 3.37 → ADM-ES 2.17; FFHQ 128 100 steps 14.52 → 6.77; EDM CIFAR-10 35-step Euler 3.81 → 2.80; LDM CelebA-HQ 256, 20 steps 29.62 → 15.68; DDPM CelebA 64 relative FID improvements 47.7% / 63.1% / 60.7% at 20/50/100 steps. ADM-IP (input perturbation) 2.38 at 100 steps on CIFAR-10.

### Time-shift sampler — "Alleviating Exposure Bias in Diffusion Models through Sampling with Shifted Time Steps", Li, Qu, Yao, Sun, Moens, ICLR 2024. https://arxiv.org/abs/2305.15583
- Training-free: at each step, search a window around the scheduled timestep for the t whose training marginal best matches the current predicted state, and use that instead; applies only above a cutoff timestep. Works with DDPM/DDIM/S-PNDM/F-PNDM. Best result: CIFAR-10 F-PNDM FID 3.88 at 10 steps, a 44.49% improvement; gains concentrated at low step counts. (Numbers from the paper's own summary; I read the abstract/summary, not the tables — *partially unverified*.)

### Scheduled sampling for diffusion — "Markup-to-Image Diffusion Models with Scheduled Sampling", Deng, Kojima, Rush, ICLR 2023. https://arxiv.org/abs/2210.05147
- Training input is produced by *rolling out the model*: draw a noised latent at t+m from the forward process, run m reverse steps to obtain y_t, then train at y_t. **m = 1** in experiments (m = 0 recovers standard training). Rate of applying scheduled sampling increases linearly 0% → 50% over training. **Gradients are not propagated through the rollout** (∂P̃/∂θ ignored).
- **Evidence (DTW / RMSE, without → with):** Math 19.45 → 18.81 / 37.81 → 37.19; Table layouts 5.91 → 5.64 / 22.17 → 21.11; Sheet music 80.63 → 79.76 / 45.16 → 44.70; Molecules (SMILES images) 24.95 → 24.80 / 38.15 → 37.92. Best on all four, but the gains are small.

### Multi-step denoising scheduled sampling — Ren et al., AAAI 2024. https://ojs.aaai.org/index.php/AAAI/article/view/28267
- Reports outperforming both input perturbation and plain scheduled sampling, especially for DDIM and DPM-Solver-1 on CIFAR-10 / ImageNet / LSUN. I read only the abstract and summaries; method details and numbers *unverified*.

### GapDiff / DiffGap — "Bridging the Gap between Learning and Inference for Diffusion-Based Molecule Generation", Liu et al., ACML 2025. https://arxiv.org/abs/2411.05472
- Exposure bias applied to 3D molecule (structure-based drug design) diffusion, on both modalities. Training (Alg. 3): with probability p, replace the noisy state M_t by a **pseudo molecule** M̃_t built by mixing the noisy state with a model-estimated state — the estimate uses the state at t+1 to predict x̂₀ and re-noises it to x̂_t, chosen because it "more closely mirrors the inference process"; skipped at t = T. Mixing applied separately to coordinates (Gaussian) and atom types (Gumbel-argmax), same probability. Stop-gradient is not mentioned (*unverified*).
- Mixing probability annealed on an **arc schedule** p = √(max(r² − (e/100)², 0))/r with r = 2, starting at 1 and clipped at a floor of 0.5; rationale given is that a low mixing probability late in training would reinforce the bias and hinder learning the original distribution.
- **Evidence (Vina Dock avg, lower better):** main results on 100 targets TargetDiff −7.80 → −8.54 with their method; BindDM −8.41 → −8.43, high-affinity 64.8% → 68.9%. Ablations (10 targets): arc (r=2) −6.837 vs linear −6.765 vs "original" −5.047 at floor 0.5. Arc sweep: r = ∞ (no estimation) −7.28, r=8 −7.35, r=4 −7.35, r=3 −7.53, **r=2 −8.54**, r=1.5 −7.32. Note the paper's Table 3 (−6.837) and Table 4 (−8.54) for the same configuration are inconsistent and unreconciled; treat the ablation magnitudes with care. **No validity/stability metrics reported** — evaluation is docking-centric.
- Exposure bias itself is never quantified here; only downstream metrics.

### FlowMol3 — "FlowMol3: Flow Matching for 3D De Novo Small-Molecule Generation", Dunn & Koes, 2025 (Digital Discovery 2026). https://arxiv.org/abs/2508.12629
- **The single most transferable result for us.** Three additions to FlowMol2, no architecture or formulation change:
  1. **Train-time geometry distortion** on coordinates only: X_t = (1−t)X₀ + tX₁ + 1[t ≥ t_distort](M ⊙ ε), per-atom Bernoulli mask with p_distort = **0.2**, ε_i ~ N(0, σ_distort I₃) with σ_distort = **0.5**, applied only for t ≥ t_distort = **0.5** (late/low-noise half, because earlier samples are near the prior and extra noise "would do little to alter the distribution"). Motivation stated as distribution drift: models "produce suboptimal geometries during inference despite never observing suboptimal geometries at training time", and "the model should be able to propose corrections after distribution drift has occurred".
  2. **Self-conditioning:** ĝ₁(g_t, ĝ₁(g_s)); in training, 50% of steps use the plain prediction and 50% feed the prediction back with the first pass run **without gradients**; a residual module encodes the difference between g_t and the previous prediction and adds it to node and edge embeddings. At inference the previous step's prediction is always passed in.
  3. **Fake atoms** (a placeholder atom type allowing atom count changes).
- **Evidence (Table 2, 5 repeats, 95% CI) — % Valid / % PB-Valid / FG deviation / OOD rings / median ΔE_relax:**
  - all three: 99.9±0.1 / 91.9±0.7 / 0.27 / 0.10 / 3.83
  - no self-conditioning: 99.1±0.2 / 89.3±0.8 / 0.29 / 0.18 / 5.95
  - no fake atoms: 99.9±0.0 / **94.0±0.5** / 0.37 / 0.23 / 4.82
  - **no distortion: 98.6±0.2 / 90.6±0.3 / 0.33 / 0.20 / 6.40**
  - none of the three: 95.1±0.4 / 78.1±1.1 / 0.91 / 0.32 / 14.75
  So distortion is worth ~1.3 points of validity and the largest single improvement in relaxation energy; all three together are worth ~14 points of PoseBusters validity.
- **Diagnostic they invented:** "X̂₁ movement", ‖X̂₁ᵢ(g_{t+Δt}) − X̂₁ᵢ(g_t)‖ averaged over atoms and 100 trajectories, with a linear additive-effects model fitted across ablations. Self-conditioning "substantially reduces X̂₁ motion throughout trajectories"; fake atoms and distortion each produce a ~15–20% *increase* in late-trajectory (t > 0.5) X̂₁ motion, read as the model making late corrections — the bump is larger without self-conditioning. They do **not** show that invalid molecules have distorted geometry; drift remains a hypothesis supported by FlowMol2 trajectory observations (atoms could not move far enough late in sampling, so local topology shifted toward unstable functional groups).
- Shared time t ~ U(0,1) across modalities (Alg. 1); positions linear interpolant with endpoint weight w(t) = min(max(0.005, t/(1−t)), 1.5); categoricals use *masking* paths with unmasking rate Δt(1+ηt)/(1−t); 250 Euler steps. Numeric per-modality loss weights are in the SI (*unverified*).

### Diffusion Forcing — "Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion", Chen, Monsó, Du, Simchowitz, Tedrake, Sitzmann, NeurIPS 2024. https://arxiv.org/abs/2407.01392
- Each token gets "a random, independent noise level" (Alg. 1 samples k_t per timestep). Motivation is teacher forcing: models that see only ground-truth history diverge when rolled out, because "slight errors in frame-to-frame predictions accumulate". (The paper does not use the term "exposure bias".)
- **Stabilization:** at inference, condition on past tokens at a small noise level 0 < k ≪ K rather than clean, which lets it "stably roll out long sequences even beyond the training sequence length"; sampling schedules can keep recent tokens nearly clean while later tokens stay noisier. Appendix B.2 lists stabilization as a capability conferred by independent noise.
- **Evidence:** baselines (teacher forcing, full-sequence diffusion) "diverge quickly" in long rollouts while Diffusion Forcing does not; Sec. 4.1 reports "marked improvements". **There is no ablation that removes stabilization from their own model**, and no number isolating it in the text I read (*unverified*).
- **Applicability:** the principle — never let a model condition on a *clean* version of something it will only ever see noisy/imperfect at inference — is exactly our situation, but the mechanism there is across sequence positions, not across modalities, and the evidence is qualitative.

---

## 5. Conditional spectrum→molecule generation, and adding 3D

### DiffMS — "DiffMS: Diffusion Generation of Molecules Conditioned on Mass Spectra", Bohde, Manjrekar, Wang, Ji, Coley, ICML 2025. https://arxiv.org/abs/2502.09571
- Formula-restricted encoder–decoder: transformer spectrum encoder + **discrete graph diffusion decoder, 2D only** (bond matrix denoised from a random adjacency, heavy-atom composition fixed by the formula). Decoder pretrained on 2.8M fingerprint–structure pairs, then end-to-end fine-tuning. No 3D coordinates, so no cross-modal leakage question arises. Code: https://github.com/coleygroup/DiffMS.
- Relevance: the strongest published conditional spectrum→graph baseline is explicitly *without* geometry; nothing in it argues geometry should help.

### DiffSpectra — "DiffSpectra: Molecular Structure Elucidation from Spectra using Diffusion Models", 2025. https://arxiv.org/abs/2507.06853
- The only paper I found that does conditional spectrum→molecule with joint 2D+3D. Jointly diffuses node features H (atom types + charges), edge features A (bond existence/type) and coordinates X with a continuous VDM formulation (G_t = α_t G₀ + σ_t G_ε, "cosine or linear" schedules, 1000 steps). **Shared single t** in the loss; independence of per-modality timesteps is not discussed.
- Conditioning: SpecFormer over UV-Vis (601 pts), IR and Raman (3501 pts each), patch-embedded and concatenated, injected via AdaLN plus adaptive scaling in each DMT block. Atom types are diffused, not given. Formula conditioning not stated.
- **Uses the same geometry→bond coupling we do:** self-conditioning input G̃₀ plus log-SNR, and "bond adjacency matrices from chemical bonding patterns and distance cutoffs computed from X̃₀ used as auxiliary attention masks". Kabsch-aligned coordinate loss; mean-centred coordinates.
- **Evidence (QM9S, Table 2; Acc@1 / MCES / RMSD / MapAcc):** 2D only 7.95% / 2.6581; 2D only + pretrained SpecFormer 9.49% / 2.4132; **2D&3D 35.64% / 1.7795 / 1.653 / 98.08%**; 2D&3D + pretrained 40.76% / 1.3337 / 1.651 / 98.25%. Acc@10 99.49% for the full model. Validity is reported only for unconditional generation (98.2% mol-stability, 96.8% V&U), **not** for the 2D-only vs joint comparison.
- **No discussion of geometry leaking bonds and none of exposure bias.** The ~4x Acc@1 gain from adding 3D is the strongest published evidence that geometry helps conditional elucidation — but it is on QM9S (small, strained-free molecules where distances nearly determine bonds), with no validity breakdown, so it does not separate "3D as useful inductive bias" from "3D as training-time shortcut".

### IR-GeoDiff (2026). https://arxiv.org/abs/2603.06113 — IR→3D geometry latent diffusion only (no joint graph); recovers a distribution of geometries per spectrum. *Abstract-level only, unverified.*
### DiffNMR / NMIRacle (https://arxiv.org/abs/2512.19733) — NMR / multi-spectral → 2D graph discrete diffusion. *Abstract/secondary-source level, unverified.*

---

## 6. Cross-cutting observations

- **Nobody has published our exact diagnosis.** The failure "the discrete head learns to read its label off the near-clean continuous modality, training loss drops, generation collapses" is named explicitly only in the protein literature — Protpardelle ("sequence leakage" via the atom mask) and APM (noised side-chain torsions still encode amino-acid type, evidenced by "rapid convergence of amino acid type loss") — and in both cases it is argued qualitatively, never measured. In the molecule 2D+3D literature (MiDi, EQGAT-diff, JODO, SemlaFlow, FlowMol, FlowMol3, DiffSpectra) the leakage question is **never raised**; MiDi comes closest by noting bonds are predictable from conformations but treats that as a reason to resolve coordinates first.
- **Two opposite orderings are both published with supporting numbers:** MiDi/EQGAT-diff/FlowMol resolve coordinates *first* (ν_r > ν_bond, i.e. ν 2.5 vs 1.5 — coordinates clean earlier), while MolDiff destroys bonds *faster* so bonds are resolved *last*, and UniGEM removes the discrete modality from diffusion entirely and predicts it from final coordinates. The MolDiff and UniGEM gains are larger than MiDi's.
- **Measurement techniques that exist and could be reused:** FlowMol3's X̂₁-movement statistic per timestep; epsilon-scaling's train-vs-sample variance gap δ_t and output-norm comparison; input perturbation's "noise a real sample to x_t, roll out, measure quality" protocol; APM's observation of loss-convergence speed as a leakage symptom; Pallatom's zero-out-the-recycled-pair-input ablation (woRC) which hurt the sequence head specifically while leaving the backbone head almost unchanged.
- **The zero-initialised-geometry result has a precedent of the same sign:** Pallatom's woRC ablation (replace recycled geometry-derived pair features with a zero matrix, no gradient) substantially reduced sequence-side designability while backbone designability barely moved. Pallatom's hybrid14 variant (feeding predicted sequence probabilities back into geometry via self-conditioning) also "failed to improve performance but actually resulted in reduced sequence quality" — a cross-modal feedback path that hurt rather than helped.
- **Conditional-setting caveat.** Every per-modality-schedule and decoupled-time result above comes from unconditional generation (molecules) or from co-design where *both* modalities are free (proteins). The one case where a conditioning signal is supposed to determine the discrete output and 3D is added anyway is DiffSpectra, which reports a large Acc@1 gain from joint 2D+3D but on QM9S, with shared timesteps, no validity breakdown and no leakage analysis. MultiFlow and APM show that the decoupled-time machinery *naturally* expresses conditional tasks (set the conditioning modality's time to its clean endpoint), and APM additionally trains folding/inverse-folding tasks with probability 0.5 to keep the cross-modal dependency alive; La-Proteina shows the training-time (t_x, t_z) marginals should be skewed to match whatever inference schedule is actually used (Beta(1.9,1) vs Beta(1,1.5), oversampling t_x > t_z).
