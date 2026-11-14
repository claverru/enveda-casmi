# Same-molecule retrieval: what is known (research, 2026-11-11)

Research note for the [retrieval-capacity study](../../ongoing/retrieval-capacity.md). It answers the user's open
questions with local evidence first and literature second. It does not pick a design or set thresholds; de novo
stays the focus. No scripts were run; local numbers come from repo docs and `outputs/training/probe-same-molecule-s*/summary.md`.

Tags:
- **[local]**: from repo docs, probe summaries or code.
- **[verified]**: from a source read in this session.
- **[memory]**: literature recalled, not re-read this session.
- **[inference]**: my reading of the evidence, not measured.

## Answers

1. **Same-molecule pull (contrastive, multi-view).**
   - **Where the headroom is.** It is not same-adduct retrieval: that is already .90 hit@1 per spectrum at stage 3.
     It is cross-adduct retrieval (≤ .05), molecule-level hit@1 (.72), and the margin between a true match and the
     best foreign row (AUC .82). A class-1 decision at inference needs that margin [local].
   - **Fit with the current loss.** The Tanimoto-ranked `retrieval_loss` already treats a same-structure row as the
     strongest possible target (Tanimoto 1). It never sees one, because `search` masks the own structure out of the
     fetched set. That mask exists to keep the truth out of the training prior. Even unmasked, the loss would not
     reach other-adduct rows: they never land in the 256 fetched rows [local, code].
   - **Literature support for combining the two.** SpecEmbedding (2025) adds a same-compound SupCon term to a
     Tanimoto-MSE term. It reports the combination as best, and it beats DreaMS on library hit@1. Its residual
     errors are mostly adduct mismatches (55-68%) [verified].
   - **Risk for de novo.** Objectives on a shared feature have cost bits here every time they were tried (contrast2,
     hardrivals, onepool, fusion), and averaging away per-spectrum detail hurt the prior (molquery, centroid)
     [local]. Same-molecule SupCon on the precursor token (`speccontrast`) was written but never run [local].
2. **Cross-adduct invariance.**
   - **Chemistry.** Adducts of one molecule fragment differently. Sodium-assisted cleavage gives other fragments, and
     molecular networks leave [M+H]+ and [M+Na]+ unconnected. Polarity changes the fragments almost completely
     [verified].
   - **Inputs.** The encoder never sees neutral mass. Every token carries precursor-m/z Fourier features, its neutral
     loss relative to the precursor, and an additive adduct embedding. So its natural coordinate is precursor m/z,
     and moving to neutral mass means an adduct-conditioned phase shift that additive context cannot express
     [local, code; inference].
   - **Objective.** Nothing in training asks for invariance: the fetched set holds only nearby, same-adduct rows
     [local, code].
   - **Removing conditions as inputs** would not make the encoder ignorant of them, since they are readable from the
     spectrum (adduct .90, polarity .96). It would also cost the formula path, which needs the adduct for neutral
     mass [local; inference].
   - **Predicting conditions as an auxiliary target** makes the embedding encode them more, the opposite of
     invariance, unless the head is adversarial (DANN) [memory].
   - **Keeping conditions as inputs and training with cross-condition targets** is the one variant with evidence:
     MS2DeepScore 2.0 keeps precursor m/z and ion mode as inputs, trains on Tanimoto across modes, and predicts
     across polarity [verified].
3. **Pooling spectra against keeping per-spectrum detail.**
   - **The spectra are complementary.** More spectra raise novel p̂ (×1.19 per doubling) [local].
   - **For exact-structure retrieval, pooling helps.** MVP's consensus-spectrum query lifts MassSpecGym rank@1 from
     26.4% to 36.0% (by mass), and it beats rank aggregation over single spectra [verified].
   - **For the neighbour prior, pooling hurt.** A mean query and structure-centroid keys lowered novel small precision
     (−.015 to −.019). Early fusion lost bits (−.006); log-mean-exp pooling was level [local].
   - **How these fit together.** Pooling pays when queries and keys live in the same pooled space (consensus against
     molecules). A pooled query searched against single-spectrum keys sits off the key distribution [inference].
4. **Which stage, and the interaction with fine-tuning.**
   - **Stage.** Stage 3 is level with or better than stage 2 on every retrieval number, and both beat stage 1. Stage
     1's numbers are confounded: its adduct embeddings were never trained, and its cosines are compressed (best bank
     row .987) [local].
   - **A frozen retrieval encoder is not free.** Freezing the stage-2 encoder during stage 3 cost p̂ −.0061 ± .0032
     [local].
   - **Shared space.** The retrieval space *is* the kNN prior's space, and the prior carries the bits. So any
     retrieval objective on the precursor token reshapes what the bit readout and the decoder receive [local, code].
   - **Known mitigation.** A separate projection head: in SimCLR, the features before the head keep information the
     contrastive head discards. LooC keeps invariant and variant spaces side by side [memory; verified for LooC].
5. **Fingerprint → structure database, and why rank-1 is low.**
   - **The probe is harder than the literature setting.** It ranks the truth among all 268,643 structures with no
     mass or formula filter. Published rank@1 uses ≤ 256 same-mass or same-formula candidates (MassSpecGym), or
     formula-restricted PubChem (CSI:FingerID) [local, code; verified].
   - **The candidates include the prior's own neighbours.** The predicted bits lean on a kNN prior built from
     training neighbours, and those neighbours are in the candidate set. The best other structure outscores the truth
     on average (Tanimoto .69 against .51) [local].
   - **Scoring is uncalibrated.** Tanimoto on the top round(Σp) bits beats Bernoulli likelihood here. CSI:FingerID's
     reliability-weighted (modified Platt) score gave +5 points over its simpler score [local; verified].
   - **What raises exact-structure rank@1 in the literature.**
     - Formula-first candidate restriction (CSI:FingerID).
     - Contrastive or joint embeddings with isomer negatives (JESTR +11.4% from candidate regularisation; contrastive
       over BCE in De Waele, 13.6 against 10.1).
     - Multi-view and consensus queries (MVP).
     - Fine-grained peak-to-substructure alignment (FLARE, 43.2% by mass, preprint).

     The frozen-query structure tower (E1) found the truth's own key first for 3.2% [local].

## 1. Same-molecule pull

### Local evidence

Stage 3 (`ft-gate-h`), kNN query (precursor token), 15,107 leave-one-out queries over 1,247 fold-0 structures, against
1.82M training rows of other structures ([probe](same-molecule-and-conditions.md#same-molecule-probe)):

| Reference subset | hit@1 ↑ | hit@10 ↑ | AUC, best reference against best bank row ↑ | best reference cosine, mean | best bank row cosine, mean |
|---|---|---|---|---|---|
| any reference, per spectrum | .862 | .937 | .821 | | .855 |
| any reference, molecule-averaged | .717 | .823 | | | |
| same adduct | .896 | | | | |
| other adduct, same polarity (stage 2) | .029 | .084 | .088 | .747 | .883 |
| opposite polarity (stage 2) | .002 | .005 | .023 | .693 | .893 |
| same energy (stage 2) | .759 | .817 | .732 | .917 | .883 |
| different energy (stage 2) | .862 | .951 | .796 | .941 | .885 |

- **The per-spectrum average flatters.** Many-spectrum molecules dominate it; averaged per molecule, hit@1 is .72
  [local].
- **Same energy is worse than different energy** (.76 against .86). The likely reason is that same-energy pairs
  often come from other libraries or instruments; this is not split out [inference].
- **The other-adduct references sit below the foreign neighbourhood:** their mean cosine is .75, against .88 for the
  best foreign row. They are not near misses [local].
- **Why same-adduct retrieval works without positives.** The retrieval loss pulls high-Tanimoto structures together,
  so the same structure is the limit case. Same-adduct spectra also share the precursor m/z exactly, and the encoder
  sees it at fine mass resolution (wavelengths down to .005 Da) [local, code]. How much of the .90 comes from the
  precursor m/z alone is not measured. A control that ranks only bank rows within a few ppm of the query's precursor
  would answer it [inference].

**The code path.** In `EmbeddingMemory.search`, `excluded = (owners == own) | (owners < 0) | repeated`. The prior
and `fetched_owners` both use that mask, so `retrieval_loss` targets `softmax(Tanimoto / .05)` over other structures
only. A same-structure row would get weight e^((1 − .8) / .05) ≈ 55 times a Tanimoto-.8 neighbour. So same-molecule
positives would be the limit case of the existing target, not a new kind of signal [local, code; inference].

**What was tried.**
- `speccontrast` / `hard-spec` (SupCon between a molecule's spectra on the precursor token) was written as variant
  code, then set aside: positives do not shape the cross-structure neighbourhoods the prior uses
  ([head simplification](head-simplification.md)). No run is recorded [local].
- `light-v2`'s similarity loss moved nearest-neighbour Tanimoto only from .254 to .264 [local].

### Literature

| Work | What it did | What it measured | Relevance |
|---|---|---|---|
| SpecEmbedding (Xiong et al., Anal. Chem. 2025) [verified] | Transformer over the top 100 peaks with a precursor token. SupCon with same-compound replicate spectra as positives, plus an MSE term aligning cosine with Daylight Tanimoto. Trained on GNPS Orbitrap | Library hit@1 on held-out compounds: GNPS 81.7% against DreaMS 71.9% and MSBERT 77.8%. MassSpecGym 87.0% Orbitrap, 77.2% QTOF. The loss ablation ranks the combination best and MSE alone worst (numbers only in the supplement). Adduct mismatch causes 55% (Orbitrap) and 68% (QTOF) of misidentifications | The closest analogue to "positives + Tanimoto ranking". Adducts remain the failure mode, and there is no cross-adduct experiment |
| CLERMS (Anal. Chem. 2023) [local, earlier note] | Same-compound InfoNCE | Library retrieval | Same family; needs labels |
| MS2DeepScore 1 and 2 (Huber 2021; de Jonge 2024-25 preprint) [verified for 2.0] | Siamese network regressing Daylight Tanimoto (MSE), 500-d embedding | Accurate same-mode and cross-mode similarity (curves only, no RMSE in text). Rutin cross-mode: .7 against modified cosine .3 | Pure Tanimoto regression, without positives, can already bridge conditions if cross-condition pairs are among the training pairs |
| SupCon (Khosla et al., NeurIPS 2020) [memory] | Multiple positives per anchor | Image classification | The generic form |

**Interaction with de novo [inference, from local history].**
- A same-molecule term would act on the precursor token, which is both the kNN query and one of the peak tokens the
  mixer and decoder read.
- Every shared-feature objective tried so far cost bits: contrast2 and hardrivals on the token head; gate-query
  and onepool, about 6 molecules each; fusion, −.006 novel precision. The one objective on the retrieval space that paid (knngrad, then the Tanimoto
  retrieval loss) targeted cross-structure neighbours, which is what the prior consumes.
- Exact-identity positives push towards a space where only the molecule matters. Cross-structure neighbourhood
  quality is what novel molecules need, since they have no same-molecule row by definition.

## 2. Cross-adduct invariance

### Why adducts embed apart

| Cause | Evidence | Tag |
|---|---|---|
| Different fragmentation chemistry | [M+Na]+ follows sodium-assisted pathways and often keeps the metal, giving low similarity to [M+H]+. Library-matching tools usually match only [M+H]+ or [M−H]−. In ion-identity molecular networking (Schmid et al., Nat. Commun. 2021), the two ion species usually stay unconnected | verified (search-level; [Analytical Scientist 2025](https://theanalyticalscientist.com/issues/2025/articles/september/why-adduct-choice-matters-in-tandem-mass-spectrometry/), [SAIC study](https://orbilu.uni.lu/bitstream/10993/44750/1/202003_SAIC_manuscript_v19.pdf)) |
| Polarity changes the fragments | MS2DeepScore 2.0 authors: within a mode spectra of a molecule are similar; across modes, fragments often do not overlap | verified |
| Inputs key on precursor m/z | `LightPeakEncoder` encodes each peak's m/z and its loss `precursor − m/z`. The context adds `encode_mz(precursor)` and an adduct embedding to every token. Neutral mass is used only in formula ranking (`lightning.py`), never as an input. An adduct changes the precursor by a fixed Δ, which shifts every loss feature and every fine-frequency phase | local, code |
| Additive context cannot undo the shift | Moving the Fourier phases by an adduct-specific Δ is a rotation conditioned on the adduct, a multiplicative interaction. The first layers sum the context and the peak features | inference |
| No objective asks for it | Fetched rows are the 256 nearest by cosine: same-adduct rows. Cross-adduct rows of similar structures never enter the loss, and the own structure is masked | local, code |
| Formula votes reward it | Neighbours with the same precursor m/z share the formula, and votes carry formula top-1 | local; that this shapes the space is inference |
| Stage-1 confound | GeMS pretraining sees only `OTHER_ADDUCT`, so the real adduct embeddings are random at stage 1, and the probe fed them. Stage 1's 0.000 cross-adduct is therefore partly an artefact; stages 2-3 (.03-.05) are the clean measurement | local |

Which adduct pairs are closest is not broken down. The expectation is that [M+NH4]+ and [M−H2O+H]+ are near [M+H]+:
the first loses NH3 to give the protonated ion, and the second is an in-source fragment of it. [M+Na]+, [M+K]+ and
the negative-mode adducts should be far. A per-pair read of `retrieval.parquet` would show it [inference].

### Options with evidence

| Option | What is known | Tag |
|---|---|---|
| Remove conditions as inputs | The encoder reads them from the spectrum: polarity .96, adduct .90 (macro-F1 .58), energy R² .72. Removal would not produce ignorance, so invariance would still need a target. Formula ranking needs the adduct for neutral mass. MS2DeepScore 2.0 found the adduct input helpful but dropped it only because adduct annotations are unreliable; here, test adducts are given | local; verified (MS2DS); inference |
| Predict conditions as auxiliary targets | Encourages encoding the condition, the opposite of invariance. Invariance needs an adversarial head (gradient reversal, DANN, Ganin et al. 2016), which is known to be unstable and to leave residual information | memory; inference |
| Keep inputs, add cross-condition targets | MS2DeepScore 2.0 keeps precursor m/z and ion mode as inputs, regresses Tanimoto over pairs that include cross-mode pairs, and predicts cross-mode similarity well. Inputs let the network condition its correction instead of guessing the condition | verified; inference |
| Neutral mass as an input | Not tried. The ppm term in formula ranking and mass-defect frequencies paid whenever exact mass was made explicit | local (analogues); inference |
| Separate invariant and variant spaces | LooC (Xiao et al., ICLR 2021): enforced invariances hurt tasks that need the factor. Concatenating invariant and factor-specific spaces did best | verified (abstract) |

## 3. Pooling a molecule's spectra

### Local evidence

| Change | Job | Result |
|---|---|---|
| More spectra per molecule | bits, p̂ | novel S ×1.19 per doubling; all-spectra probe precision +.006, complete +.032, nearly all through the prior |
| `pool`: log-mean-exp of bit logits across spectra | bits | level (−.000 ± .001 novel precision) |
| `fusion`: one peak set per molecule, mixer removed | bits | −.006 ± .002 novel precision, rejected |
| `knngrad-permol`: one neighbour softmax per molecule | prior | level or unstable after refresh |
| `molquery`: mean query per molecule | prior | novel S precision −.015 ± .003 offline |
| `centroid`: structure-centroid keys | prior | −.017; both −.019 |
| `onepool`: formula head on the pooled precursor feature | formula | rejected; the mixer summary carries formula information the mean lacks |
| Same-molecule probe, pooled peak-token mean as the embedding | identity | hit@1 .793 against .862 for the precursor token |

Sources: [Screen round 3](screen-round-3.md), [encoder screen](../../ongoing/encoder-screen.md),
[novel bit misses](novel-bit-misses.md), [rankless night](../../ongoing/autoresearch/rankless-night.md).

- **The decoder reads per-spectrum detail today.** It gets up to 128 assembled peak tokens from all spectra after
  one mixing layer, plus 64 bit tokens. `ft-nomix` showed the decoder needs the mixer [local].
- **Complementary or redundant.** For de novo the evidence says complementary: more spectra help, and averaging
  loses. The within-list Spearman of cosine against Tanimoto is only .16, yet per-spectrum diversity beat the mean
  query, so different spectra retrieve different useful relatives [local; the reason is inference].

### Literature

| Work | Pooling | Measured | Tag |
|---|---|---|---|
| MVP (Chen and Hassoun, bioRxiv 2025) | Consensus spectrum: all peaks of a molecule's spectra merged, same-formula peaks kept at max intensity, across energies and adducts. Four views (graph, Morgan fingerprint, spectrum, consensus spectrum) trained with CMC-style pairwise contrast | MassSpecGym rank@1, single spectrum against consensus: 26.37 → 35.99% (by mass), 11.10 → 13.96% (by formula). Consensus beats average-rank and reciprocal-rank aggregation of per-spectrum results. The graph view beats the fingerprint view; removing the fingerprint view still costs (29.7 → 25.6% on [M+H]+) | verified |
| CSI:FingerID / SIRIUS | Merges a compound's spectra across energies before fragmentation trees | identification | memory |
| Deep Sets (Zaheer 2017), Set Transformer (Lee 2019), attention MIL (Ilse 2018) | Permutation-invariant sum, attention or pooling-by-attention | generic set tasks | memory |

**Reading [inference].** MVP pools on both sides of an exact-identity task: a consensus query against molecule
embeddings. Our negative results pooled the query only, against single-spectrum keys, for a neighbour-averaging
task. The two do not contradict each other: identity benefits from an evidence union, while the prior benefits from
several hypotheses. So "pooled for retrieval" and "per-spectrum for the decoder" are not in competition by
construction. Whether a pooled identity embedding would also suit the prior is untested.

## 4. Which stage, and objective interaction

| Metric | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|
| hit@1, any reference ↑ | .803 | .856 | .862 |
| hit@1, same adduct ↑ | .838 | .891 | .896 |
| hit@1, other adduct, same polarity ↑ | .000* | .029 | .046 |
| AUC, best reference against best bank row ↑ | .768 | .821 | .821 |
| best bank row cosine, mean | .987 | .884 | .855 |
| fingerprint hit@10 (Tanimoto) ↑ | | .389 | .420 |
| fingerprint median rank, all / novel ↓ | | 25.5 / 260 | 21 / 170 |

\* Untrained adduct embeddings at stage 1 (see above).

- **Stage 1's space is compressed** (best foreign row .987). With `SHARPNESS` 40, that would make the kNN weights
  nearly flat. Ranking still works [local; inference].
- **Stage 3 trains the encoder for the decoder too.** `ft-frozen-h` (stage-2 encoder frozen through stage 3): true
  mass −.019, p̂ −.0061 ± .0032 ([width-512 night](../../ongoing/autoresearch/width-512-night.md)). A frozen
  retrieval-only encoder beside the generator would give up that gain, unless it is a separate model [local].
- **Training the retrieval space was the bit lever,** through knngrad and then the Tanimoto retrieval loss (precision
  .398 → .466) ([retrieval training](retrieval-training.md)). Any change to that space's objective is a change to
  the bits [local].
- **Literature on objective interaction [memory].**
  - SimCLR (Chen et al. 2020): a projection head makes the contrastive invariance live in the head, and the
    pre-head features stay richer for other tasks.
  - DreaMS fine-tunes its pretrained encoder separately per task, spectral similarity included.
  - MADGEN (2025) uses a separate contrastive retriever, then a generator: predicted retrieval top-1 1.3% on
    MassSpecGym against 10.5% with oracle retrieval ([pool memory retrieval](pool-memory-retrieval.md#literature),
    verified there).

## 5. Fingerprint → structure retrieval

### Why rank-1 is low here

| Factor | Evidence | Tag |
|---|---|---|
| No mass or formula filter | `candidate_structures` returns all 268,643 structures. Literature numbers use ≤ 256 same-mass (10 ppm) or same-formula candidates. Formula top-1 is about .90-.94 here, but the filtered rank is not measured | local, code |
| The predicted fingerprint is a neighbour blend | Logits are the readout plus logit(prior), and the prior is the exp(40·cos) average of 32 retrieved training neighbours. The spectrum term alone retrieves almost nothing (novel best .167 against .379 with the prior). Mean Tanimoto to the truth .51, to the best other structure .69 | local |
| Those neighbours are candidates | The training neighbours sit in the 268k set, so the closest blend partner outranks the truth. At test, class 2's pool holds near-isomers instead | inference |
| Novel rare bits are missing | Novel rare recall about .30, and exact identity hinges on discriminative bits | local |
| Scoring | Likelihood scoring loses to hard-Tanimoto (hit@10 .30 against .42) because the logits are trained for token selection, not calibrated per bit | local; reason is inference |
| The structure-tower route | E1: the truth's own tower key reaches the top 32 for 12.7% and the top 1 for 3.2%; gate 1 failed | local |

### What raised exact-structure rank@1 in the literature

| Method | Candidates | rank@1 | Tag |
|---|---|---|---|
| CSI:FingerID (Dührkop et al., PNAS 2015): fragmentation trees and kernels predict 1,415 properties; modified-Platt score weights each bit by its reliability | PubChem, formula known (5,923 compounds) | 34.4% (68.5% in a 268.6k biodatabase); Platt +4.99 points over accuracy weighting | verified |
| MassSpecGym baselines (Bushuiev et al., NeurIPS 2024 D&B) | ≤ 256 by mass / by formula | MIST 14.64 / 9.57; fingerprint FFN 2.54 / 5.09; DeepSets + Fourier 5.24 / 6.56 | verified |
| JESTR (Kalia et al., Bioinformatics 2025): joint spectrum–graph embedding, candidate (isomer) regularisation | MassSpecGym | 15.13 / 11.85; regularisation +11.4% rank@1 | verified (abstract; numbers via FLARE) |
| ESP | MassSpecGym | 10.71 / 11.05 | verified (via FLARE) |
| De Waele et al. (arXiv 2602.16507, 2026): binned MLP, 4096-bit Morgan | MassSpecGym, by formula | contrastive Emb-Cos HR@1 13.62 against BCE 10.08 | local (rechecked in [light encoder ideas](light-encoder-ideas.md)) |
| MVP (2025) | MassSpecGym | 26.37 / 11.10; consensus 35.99 / 13.96 | verified |
| FLARE (Chen, Rushing, Hassoun, bioRxiv 2026): peak tokens against GCN atom nodes, FILIP-style max-over-pairs similarity, symmetric contrast | MassSpecGym | 43.15 / 22.66 | verified (preprint, not peer reviewed) |
| GLMR (arXiv 2511.06259, 2025): contrastive shortlist, then a generator refines and re-ranks by similarity | MassSpecGym, MassRET-20k | "over 40%" relative top-1 gain; no absolutes in the abstract | verified (abstract) |
| CMSSP (Anal. Chem. 2024): spectrum ↔ graph and fingerprint contrastive pretraining | own benchmarks | not read | verified (existence only) |
| DreaMS (Bushuiev et al., Nat. Biotechnol. 2025): masked-peak and retention-order pretraining on GeMS, 1,024-d embeddings | library matching | SpecEmbedding reports DreaMS 71.9% GNPS hit@1 | verified (indirect) |

**Patterns [inference from the table].**
- **Same-formula candidates are the hard core.** Every method drops from mass to formula candidates, MVP by more
  than half. Isomers are where the bits must discriminate.
- **Joint embeddings beat fingerprint cosine mainly on the mass setting.** On formula candidates the gaps are
  smaller (JESTR 11.85, MIST 9.57, MVP 13.96), except for the fine-grained FLARE.
- **The training target matters at a fixed architecture.** Contrastive beats BCE (De Waele) and
  reliability-weighted beats plain scoring (CSI). Neither changes the encoder much, only the objective or the score.
- **No result in the table measures de novo afterwards.** Retrieval gains and generation gains have not been shown
  to coincide; MADGEN's oracle gap is the one link.

## Open uncertainties

- **How much of same-adduct hit@1 is precursor m/z alone.** Not separated; a ppm-window control would split it.
- **Per adduct-pair and cross-instrument retrieval.** Test spectra are timsTOF; most public references are Orbitrap
  or QTOF. SpecEmbedding drops from 87.0 to 77.2% hit@1 between Orbitrap and QTOF on MassSpecGym. Our probe is not
  split by library or instrument.
- **How often a test molecule's adducts overlap its references'.** This decides how much cross-adduct invariance is
  worth for class 1. A proxy is structures present in more than one training library.
- **The fingerprint rank under a mass or formula filter.** Not measured. It is the number comparable with the
  literature.
- **Whether same-molecule positives move the bits at all,** for good or ill. `speccontrast` never ran, and
  SpecEmbedding has no generation task.
- **Literature caveats.** MVP, FLARE and GLMR are preprints, and the MS2DeepScore 2.0 accuracy is read from text,
  not tables. [memory] items were not re-read.

## Sources

- Local: [same-molecule and conditions](same-molecule-and-conditions.md), `outputs/training/probe-same-molecule-s{1,2,3}/summary.md`,
  [pool memory retrieval](pool-memory-retrieval.md), [novel bit misses](novel-bit-misses.md),
  [screen round 3](screen-round-3.md), [head simplification](head-simplification.md),
  [retrieval training](retrieval-training.md), `src/enveda_casmi/modeling/{memory,encoder,peaks}.py`,
  `scripts/adhoc/probe_same_molecule.py`.
- Web, read 2026-11-11: [SpecEmbedding, PMC12462763](https://pmc.ncbi.nlm.nih.gov/articles/PMC12462763/); [MS2DeepScore 2.0 preprint](https://www.biorxiv.org/content/10.1101/2024.03.25.586580v5.full); [MVP, PMC12642559](https://pmc.ncbi.nlm.nih.gov/articles/PMC12642559/); [FLARE, PMC12873900](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873900/); [MassSpecGym](https://arxiv.org/html/2410.23326); [CSI:FingerID, PMC4611636](https://pmc.ncbi.nlm.nih.gov/articles/PMC4611636); [JESTR](https://arxiv.org/abs/2411.14464); [GLMR](https://arxiv.org/abs/2511.06259); [LooC](https://arxiv.org/abs/2008.05659); [CMSSP code](https://github.com/CIB-MSLab/CMSSP); [cross-instrument contrastive, arXiv 2602.00547](https://arxiv.org/abs/2602.00547): 42.2% top-1 in 256-way scaffold-disjoint retrieval; mechanism not read..
