# Substructure rules for the graph decoder: the "mammals" search

**Status, 2026-11-08.** The vocabulary and coverage measurements stand; the diagnosis and mechanisms do not. M1 ran as
`pretrain-short-jointh-rollout` (level) and `-rollout5` (worse), M2 as `-rrwp` (level, no ring gain) and M3 as
`-absorbing` (worse). The [decoder night](../../ongoing/autoresearch/decoder-night.md) concluded that the ring excess
is the decoder's formula-conditioned prior, not exposure bias: the formula-only decoder already makes 74% large rings,
and another molecule's fingerprint leaves the ring shares unchanged.

Measured 2026-11-04 on CPU (nice 19, 4 processes, about 4 minutes). Scratchpad scripts: `substructure_features.py`,
`substructure_pairs.py`, `substructure_analyse.py`, `substructure_analyse2.py`; logs `substructure_analyse.log`,
`substructure_analyse2.log`; features `substructure_features.pkl`.

## Data

- **Real reference (vocabulary and quantiles):** 258k labelled structures plus 200k random pretraining-cache
  structures (`pretraining-v1.1-4d3304373b54`). The 503 benchmark truths are excluded.
- **Real holdouts (coverage):** 10k labelled and 10k pretraining structures, kept out of the vocabulary, plus the
  503 truths.
- **Decoder samples:** `rings_probe128.parquet`, unguarded `baseline` probe (pretrained5m-e5 decoder, true
  fingerprint and formula). I took the first 32 draws per molecule and kept the valid ones: 15,616 samples.
  - **Ring-wrong** (51%): the sample has a 7+-membered ring or a bridgehead and the truth has neither.
  - **Other wrong** (47%): the sample is neither found nor ring-wrong.
  - Found samples are 1.6%.
- **3D labels:** `feasibility.parquet`. Of 410 closest candidates, 81 are impossible: ETKDG fails or MMFF strain is
  above 6.8 kcal/mol per heavy atom.
- **Ring definitions:** RDKit's symmetrised SSSR, the same definition the benchmark uses. A ring system is a set of
  rings that share at least one atom.

No new decoder samples were needed. A fresh sample set would only matter for re-measuring after a training change.

## 1. Candidate properties, ranked

Coverage is the share of real molecules that satisfy the property. Violation is the share of decoder samples that
break it. For vocabularies, "unseen" means absent from the 458k-molecule reference.

| Rank | Property (violation) | Coverage: labelled / pretraining / truth | Violated by ring-wrong | Violated by other wrong | Violated by impossible / possible candidates | Verdict |
|---|---|---|---|---|---|---|
| 1 | **Generic ring-system shape unseen** (each system as all-carbon, all-single-bond canonical SMILES; 8,823 shapes, 1,454 with count ≥5) | 99.91% / 97.52% / 99.2% | **67.1%** | 13.6% | **76.5%** / 22.2% | Tightest "mammal" on natural products. PubChem-like coverage grows with the vocabulary: 93.4% → 96.3% → 96.9% → 97.5% at 0 / 50k / 100k / 200k pretraining structures |
| 2 | **Ring environment unseen** (ring size plus the multiset of (neighbour ring size, shared atoms capped at 3); 5,493 types) | **99.99% / 99.30% / 99.8%** | 45.7% | 8.5% | 54.3% / 9.1% | Best coverage-to-power balance. Local at ring level, so a model can learn it |
| 3 | Typed ring system unseen (elements and bond orders kept) | 99.59% / 93.96% / 98.0% | 93.1% | 25.2% | 95.1% / 34.3% | Too tight: excludes 6% of PubChem-like molecules |
| 4 | **No ring of size 8 to 11** (the medium-ring gap) | 99.70% / 98.33% / – | – | – | – | 26.4% of all decoder samples have their largest ring in 8–11. Real molecules: 7-rings 4.1%, 8–11 0.3%, 12+ 0.4% |
| 5 | **No 8+ ring fused to another ring** (shares a bond) | 98.3% over all real sets | – | – | – | Decoder 35.4% (21×). Of the decoder's 7+ rings, 86.5% sit in fused systems; for real 7+ rings it is 46% |
| 6 | Atom ring signature unseen (sorted SSSR sizes through the atom; 1,044 types) | 100.00% / 99.92% / 100% | 20.9% | 4.2% | 28.4% / 3.0% | "Animals": no exclusions, little power |
| 7 | Anti-Bredt: non-aromatic double bond at a bridgehead whose smallest ring is ≤7 | 99.99% / 99.71% / 100% | 17.5% | 2.6% | 13.6% / 2.7% | Good precision, narrow scope |
| 8 | Bond ring signature unseen (681 types) | 100.00% / 99.94% / 100% | 17.5% | 3.6% | 22.2% / 2.7% | Subsumed by rank 2 |
| 9 | Bond in more than 3 SSSR rings | 99.97% / 99.84% / 100% | 9.1% | 2.2% | 9.9% / 0.9% | Weak |
| 10 | Ring-pair type unseen ((size a, size b, shared atoms); 403 types) | 100.00% / 99.99% / – | 7.3% | 1.8% | 4.9% / 0.6% | Too loose |
| 11 | Molecular graph not planar | 100.00% / 99.94% / 100% | 4.1% | 0.9% | 8.6% / 0.0% | Exact, never wrong on natural products, rarely fires |
| 12 | Ring-system treewidth >3 | 100.00% / 99.94% / 100% | 1.7% | 0.7% | 4.9% / 0.0% | As above |
| 13 | More than 8 bridgeheads; system cyclomatic density >0.35; more than 5 SSSR rings through one atom | ≥99.8% | 1.7–4.5% | ≤1.5% | 3.7–8.6% / ≤0.6% | Weak count ceilings, like the earlier angle budgets |
| – | Outerplanar ring systems; catacondensed (the fusion graph is a forest) | 97.8 / 92.4%; 99.1 / 96.0% | 77.9%; 52.2% | 13.9%; 9.9% | 96.3%; 65.4% | "Humans are Europeans": strong, but they exclude real bridged molecules |

### What the numbers say

- **The "mammals" are ring-level vocabularies, not scalar ceilings.** Scalar ceilings fail the same way the earlier
  angle-budget rules did: graph invariants at q99.9 catch at most 9% of ring-wrong samples. Shape vocabularies catch
  46–67% (ranks 1 and 2) at 99.9–99.99% natural-product coverage. They also flag 54–77% of the 3D-impossible
  candidates against 9–22% of the possible ones, so they track feasibility without any geometry.
- **The commonest unseen shapes are broken fusions and medium-ring bridges.** Examples are rings of 10 fused to 11,
  9–9–9 triple junctions, 6/8/10 junctions, 4-rings fused into a 10-ring, and bicyclo[3.3.2]/[4.2.2]/[4.3.1]
  systems. That matches the earlier ring-breaking diagnosis.
- **The remaining third of ring-wrong samples use only known shapes.** The median count of their rarest system is
  105. They are mostly isolated cyclooctane to cycloundecane and norbornane- or bicyclooctane-type systems. They are
  chemically valid, just improbable here (medium rings in 0.3% of natural products), so no validity rule can catch
  them without excluding real molecules. Only a learned prior can fix them.
- **Excess rings.** Decoder samples average 3.36 SSSR rings against 2.79 for the same molecules' truths. The
  largest-system cyclomatic number is 2.47 against 1.90. Unsaturation is split towards rings instead of π-bonds.
- **Rejection at decoding barely helps.** No found sample violates rank 1 or 2. Rejecting violators before taking
  16 draws moves found@16 from 10.3% to 10.3% (ring environments) or 10.7% (ring shapes). The wrong samples are
  wrong elsewhere too, so the gain has to come from training. This agrees with the `learn-over-constrain`
  preference.
- **Earlier trace data shows where the errors arise.** On noised truths (training-like states), the x0 predictions
  have the true 7+/bridgehead rates by step 1: 0.06/0.15 against truth 0.05/0.135 (`rings_noise_analysis.log`). On
  the generation trajectory they climb to 0.81/1.58 (`rings_trace16_analysis.log`). The failure is therefore
  **exposure bias**:
  - Spurious rings made by noise usually overload valence, so the model learns to delete them.
  - Rings the sampler commits to are valence-consistent, and training never shows the model that kind of
    spurious ring.
  - The pure-noise prior state holds about 17 rings and 7.4 bridgeheads per graph. Generation is mostly bond
    removal from a cage-rich random graph, which is why large rings appear late by ring-breaking.

## 2. Literature

A delegated web search gathered the entries below; I did not re-check the 2025–2026 entries. Entries marked
*(recalled)* are from memory.

| Work | Mechanism | Ring/substructure evidence | Learned or imposed |
|---|---|---|---|
| [JT-VAE](https://arxiv.org/abs/1802.04364), [HierVAE](https://arxiv.org/abs/2002.03230), [MoLeR](https://arxiv.org/abs/2103.03864), [PS-VAE](https://arxiv.org/abs/2106.15098), [MiCaM](https://arxiv.org/abs/2302.01129) | Ring or motif vocabularies. MoLeR keeps whole ring systems as motifs; MiCaM can also close rings outside the vocabulary | Valid by construction. PS-VAE: ring-system vocabularies saturate fast. MiCaM's free ring closure is what avoids our 97.5% PubChem-like ceiling | Learned (representation) |
| [HierDiff](https://arxiv.org/abs/2305.13266), [FragFM](https://arxiv.org/abs/2502.15805), [DMol](https://arxiv.org/abs/2504.06312) | Diffusion or flow over fragment nodes. DMol compresses frequent rings into supernodes inside DiGress | FragFM's natural-product benchmark (NPGen): validity 98.0 vs DiGress 85.4, NP-likeness KL 0.037 vs 0.196. DMol: DiGress "cannot preserve the structures and frequencies of carbon rings" | Learned |
| [MolDiff](https://arxiv.org/abs/2305.07508), [MiDi](https://arxiv.org/abs/2302.09048) | Per-component noise schedules (bonds decided early) | MolDiff targets "extra-large rings" explicitly: ring-count divergence .062 vs .106 (EDM); ablating the schedule worsened ring metrics. Its per-ring-size JS divergence (n=3..9) is a good metric to adopt | Learned schedule; MolDiff adds sampling guidance |
| [DiGress](https://arxiv.org/abs/2209.14734), [DeFoG](https://arxiv.org/abs/2410.04263), [Cometh](https://arxiv.org/abs/2406.06449) | Hand-made cycle and spectral features, replaced by RRWP in DeFoG and Cometh | Cometh: RRWP "generalises" DiGress's features, +12.6% VUN on GuacaMol. No ring-size tables | Learned inputs |
| [Chen et al. 2020](https://arxiv.org/abs/2002.04025), [CW Networks](https://arxiv.org/abs/2106.12575), [Zou et al. 2024](https://arxiv.org/abs/2308.11978) | Counting limits of message passing; ring-level cell message passing | Message passing cannot count cycles of 3+ nodes. Zou et al.: more expressive GNNs help generators only modestly | – |
| [DualLGD](https://arxiv.org/abs/2605.07048) | Bond-space line-graph stream for spectrum-to-structure generation | NPLIB1 top-1 34.4% vs DiffMS 8.3%; removing the line-graph stream drops it to 2.2% | Learned architecture |
| [GenBench3D](https://arxiv.org/abs/2407.04424), [PILOT](https://arxiv.org/abs/2405.14925), [PoseBusters-style validity](https://arxiv.org/abs/2505.00518) | 3D validity and strain checks; importance-sampling guidance | Only 0–11% of generated molecules are 3D-valid. Nobody trains a 2D generator on strain or embeddability. This repo's distogram-e5 and 3D runs were level or worse | Mostly imposed |
| Exposure bias: [DDPM-IP](https://arxiv.org/abs/2301.11706), [Ning et al. 2024](https://arxiv.org/abs/2308.15321), self-conditioning in [Analog Bits](https://arxiv.org/abs/2208.04202) *(recalled)* | Train on inputs perturbed like sampler states, or on the model's own previous estimate | DDPM-IP lowers FID by training on extra-perturbed inputs. Self-conditioning is standard in RFdiffusion-era models | Learned |
| Absorbing diffusion: [D3PM](https://arxiv.org/abs/2107.03006), [MDLM](https://arxiv.org/abs/2406.07524), [ReMDM](https://arxiv.org/abs/2503.00307) remasking *(recalled)* | The noisy state is a true subgraph; remasking restores self-correction | FRIGID, the masked SAFE diffusion in this repo's licences, is the closest in-domain precedent | Learned process |
| [ESANN 2026 ring constraints](https://www.esann.org/sites/default/files/proceedings/2026/ES2026-129.pdf) | Hard caps on ring count and cycle length | Backstop only | Imposed |

## 3. Recommended learned mechanisms

These complement [Decoder simplification audit](simplification-audit.md), which already proposes the removals R1–R9, P1 (RRWP)
and A1/A2. The analysis above changes their priority.

### M1 (the one clean idea): train on the sampler's own states, and drop the ring-pair weight

In a fraction of each batch, say 30% of focused-step molecules:

1. Noise the truth to step s = t + Δ, with Δ about 5–10.
2. Run the denoiser once without gradients.
3. Sample x_t from the posterior given its x0 estimate, which is exactly what generation does.
4. Train the usual bond CE on that x_t against the truth.

**Why it does the work of several additions:**

- The wrong rings the decoder makes are valence-consistent. They come from its own mid-trajectory x0 estimates,
  and they never appear in noised-truth training states.
- Rollout states contain exactly those errors with the right answer attached. The model therefore learns the
  boundary of the ring grammar where its own mistakes are: the "mammals" boundary, learned, with no vocabulary,
  head or hand rule.
- It subsumes the hand-made versions:
  - L2 ring-pair weight: it targets noise-made 3/4-ring triangles, which are not the failure. Remove it.
  - swap-e5: random swap corruption, which failed for reasons never separated.
  - Strain flags and guards as training aids.
- It is one forward pass per affected batch, about 1.3× step cost. No parameters are added.

**Readout:** the benchmark's 7+ and bridged shares, which move under 1 point between seeds. Add the generic
ring-shape and ring-environment unseen rates as zero-false-positive metrics (scratchpad vocabulary
`substructure_vocab.pkl`, built on labelled and 200k pretraining structures). Expected: the share of samples with
an unseen ring environment falls from 27.5% towards the 0.7% PubChem-like floor.

Self-conditioning (A1, level on old code) is the cheaper half of this idea. M1 is stronger because it changes the
input distribution, not just the input channels.

### M2: replace I1–I5 with RRWP of K about 16 (P1), on the grounds that the grammar is ring-level up to size 13

- The tight properties need ring membership and fusion up to 13-rings: the commonest unseen environments are
  8–13-ring junctions.
- The current inputs cannot express that. Cycle counts stop at 5, the closed-walk diagonal at 6, distances at 8.
- RRWP's return probabilities at k = 7..16 expose those rings, and its pair channels expose fusion.
- It replaces seven feature channels with one projection, and DeFoG and Cometh use it as their sole structural
  input. Without it, M1 can only teach the model rules it is able to see.

### M3: absorbing (masked) bond diffusion (A2), if M1 and M2 leave a ring excess

- The measured failure is bond removal from a cage-rich prior: 17 rings and 7.4 bridgeheads per noise state, and
  rings forming late by ring-breaking.
- Under absorbing noise every training state is a true subgraph and generation only adds bonds, so ring-breaking
  becomes impossible.
- It retires L2, I4 and most of I6. ReMDM-style remasking restores correction.
- It is the largest change, so it should come after M1 and M2.

### Not recommended now

- **Ring-system supernodes (DMol or FragFM style).** They make rank 1 structural, but a closed vocabulary excludes
  2.5% of PubChem-like molecules, about 0.1% of natural products, unless ring closure outside the vocabulary is
  kept. The SAFE fragment decoder already failed here.
- **Auxiliary ring-signature or vocabulary heads.** These add components, and mean-field targets did not fix
  sampled graphs before (project-e5).
- **3D or strain signals.** distogram-e5 was level and the 3D runs were worse.
- **Vocabulary rejection at decoding.** Keep it only as a backstop: found@16 rises from 10.3% to at most 10.7%.

### If fresh samples are needed

Re-measuring after M1 or M2 needs a GPU run of `scripts/adhoc/benchmark_decoder.py`, or of the scratchpad
`rings_probe.py` at 32 draws per molecule, followed by `substructure_analyse.py` on the new SMILES.
