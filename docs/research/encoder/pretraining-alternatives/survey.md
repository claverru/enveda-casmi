# Encoder pretraining alternatives to donor-peak ELECTRA


**Status, 2026-11-08.** Research only. No option here has been built or run. The current stage-1 task and its results
are in [Encoder pretraining on GeMS](../../../validation/runs/encoder-pretraining.md). The first task survey (masked m/z,
data2vec, fake peaks, contrastive, retention order, precursor prediction, self-training) and its comparison protocol
are in [Encoder pretraining objectives](../pretraining-objectives.md). This document does not repeat them.

Sources:
- The code: `SpectrumBackbone` and `EmbeddingMemory` in `src/enveda_casmi/modeling/`, and `ReplacedPeakModule` with
  `scripts/pipeline/pretrain_encoder.py`.
- Light CPU probes on `data/prepared/gems-rand50k`, the GeMS HDF5 metadata columns, the labelled structure
  fingerprints and `decoder-pass-1.pt`, all run under `nice 19` with 4 threads. Section 1 has the results.
- The papers below.

Tags: [local] measured here; [source] read in a paper or page today; [memory] from memory and not re-fetched;
[est.] estimate; [unverified] not checked.

## Ranked options

Every option is read the same way: a stage-2 encoder-only screen (`--trainer.encoder-only --validation.molecules 2048
--paths.encoder-weights …`). Read it at the final epoch, paired by molecule against `encoder-screen-nopair` (random
init) and against `encoder-screen-electra500k` (+.003 novel precision, +.004 all true mass).

| # | Option | Targets | Procedure in one line | Cost (RTX 3090) | Expected effect [est.] | Main risk |
|---|---|---|---|---|---|---|
| 1 | **Noisy-student distillation on GeMS-A** | Query **and** readout | A frozen stage-2 teacher (`encoder-screen-nopair`, with its kNN memory) labels each clean GeMS spectrum with its kNN query and bit probabilities. The student backbone sees a noised copy and regresses both | About 90 lines. About 1.5 min on the 500k slice; about 2 h per GeMS-A pass (about 12 steps/s) | Novel precision +.004 to +.010 over random init. It must also beat the **teacher-init control** | Confirmation bias, and "more epochs" in disguise. The control below separates them |
| 2 | **ELECTRA with a learned generator** | Readout (peak tokens) | A small masked-m/z generator (nominal-mass classes plus a defect regression) samples the replacements. The backbone detects them, as now | About 100 lines. About 1.3 h per GeMS-A pass (about 17 steps/s) | Holds the ELECTRA gain at scale, where donor fakes saturate: +.002 to +.004 over donor ELECTRA on GeMS-A | The generator gets too strong or too weak. Tune it by the detection-accuracy band |
| 3 | **Cross-modal spectrum ↔ structure pretraining with PubChem isomer negatives** | Query | On training-fold spectra (then plus Multiplex), a soft-Tanimoto InfoNCE pulls the precursor token toward a jointly trained fingerprint MLP. Same-formula structures from the 4.4M leak-free cache are the negatives | About 170 lines. About 20 min for 5 passes | Novel precision +.003 to +.008, mostly on neighbours with the wrong heteroatom set | The same spectra as stage 2, so it may wash out. Isomer negatives are the only new information |
| 4 | **DreaMS-embedding distillation** | Query | Regress a 256 → 1024 projection of the precursor token onto the stored `DreaMS_embedding` of the 500k (later 5M) GeMS A1 slice | About 45 lines. About 1 min for 500k, about 10 min for 5M | Level to +.003. A cheap probe of whether any external embedding helps the query | DreaMS embeddings are SSL-only, and DreaMS as an encoder never beat ours |
| 5 | **Multiplex Synthesis Library as a supervised stage 1.5** | Query and readout | Ingest the 212k Multiplex spectra (77k new structures). Train encoder-only on them (bits, formula, retrieval), then run stage 2 from that encoder | About 120 lines of ingestion, no model code. About 10 min | +.000 to +.004 on novel bits; larger on conjugate-like molecules | Positional-isomer labels, narrow chemistry and Orbitrap only |

Order of work: 1 at 500k (with its control), then 2 at 500k. Run 4 at any idle moment, since it costs a minute. Scale
the winner to GeMS-A. Run 3 and 5 only if 1 and 2 fail to move novel precision. Option 3 is the one with the largest
upside on the stated bottleneck, but also the most code. Combine winners only after each has won alone
([replace over add](../../../../AGENTS.md#code-style)).

**One fix applies to every GeMS option.** `GemsSpectra.collate` (`src/enveda_casmi/data/gems.py`) feeds energy 0 and
signal level 0. The labelled cache codes missing values as −1 (`MISSING_VALUE` in
`src/enveda_casmi/data/spectra.py`): 13.3% of labelled spectra have energy −1 and none has energy 0, and 0.04% have
signal level 0 [local]. So the context MLP learns an "unknown" code during pretraining that it never sees in the
fine-tune. Two lines in the collate: `torch.full((size,), -1.0)` for `energies` and `signal_levels`. `energy_spans`
stays 0, the labelled value for single-energy spectra. `OTHER_ADDUCT` is correct: 14.3% of labelled spectra carry it.

## 1. Local evidence gathered for this survey

### 1.1 The isotope shortcut does not explain 96.5% detection

The replaced-peak corruption was simulated on 20,000 spectra of `gems-rand50k`, with donors within the
precursor-order window scaled to the slice [local]. 14.3% of peaks were replaced.

| Cue | Fake peaks | Real peaks |
|---|---|---|
| Has a ±1.00336 Da partner (±5 mDa) | .055 | .127 |
| Strength ≥ .2 and no partner | .953 | .758 |
| Loss-to-precursor mass defect more than .05 Da off the per-nominal median | .637 | .446 |
| Differs from another peak by a common neutral loss (H₂O, CO, NH₃, CO₂, C₂H₂O, HCOOH, CH₃, hexose …; ±3 mDa) | .445 | .699 |
| On a 0.001 or 0.0001 Da decimal grid | none of 2,000 spectra | |

- Isotope partners are rare in the top 100 peaks. 14% of clean peaks have one, rising to 37% at strength ≥ .5.
- The best rule of the form "strength ≥ s and no isotope partner means fake" is **below the base rate**: .82
  against .857. Losing a partner also orphans only .06 real peaks per fake.
- The cues that do separate fakes are chemistry, and they combine: an implausible loss mass defect, and no
  neutral-loss relation to the other peaks.
- **Verdict:** the 96.5% is mostly legitimate pair and loss consistency, not an isotope shortcut. Isotope-aware
  corruption would remove little. The real limit is saturation: at 96.5% the remaining signal is small. A learned
  generator (option 2) addresses that.

### 1.2 The current pretext task never touches the kNN query

`ReplacedPeakModule.losses` scores `tokens[:, 1:]`, so the last layer's precursor token gets no gradient [local, code].
That token is the kNN query: `EmbeddingMemory.encode(precursor)` is just its normalisation, since `dim` = `MEMORY_DIM`
= 256. It inherits only shared weights.

[Novel signal](../novel-signal.md#2-retrieval-the-close-relative-is-fetched-but-under-weighted) and
[Screen round 3](../screen-round-3.md#why-not-a-learned-re-scorer-of-the-32-the-fpkey-question) place the novel-bit
bottleneck in the query's ranking of the 32 fetched neighbours: a within-list Spearman of .16 with Tanimoto on
novel S, against an oracle worth +.055 precision. So an option that puts a loss on the precursor token targets the
bottleneck directly. Options 1, 3 and 4 do; ELECTRA, masked m/z and data2vec do not, unless a sequence-level target
is added.

### 1.3 A 256-d structure space can be Tanimoto-faithful; the decoder's bit embedding is not

The probe used 1,000 query structures against 20,000 others from `structures-v1-8b38dd6ea23b/fingerprints.npy`, taking
the top 256 by Tanimoto per query [local].

| Space | Within-top-32 Spearman with Tanimoto ↑ | Nearest-neighbour hit ↑ |
|---|---|---|
| Raw 4,096-bit cosine | .970 | .922 |
| Random Gaussian 4,096 → 256 projection | .612 | .570 |
| Mean of the pretrained decoder bit embedding (`encoder.predictor.embedding`, `decoder-pass-1.pt`) | .431 | .428 |
| Centred and standardised projection | .393 | .309 |
| *Today's spectrum query (novel S, from [Screen round 3](../screen-round-3.md))* | *.16* | |

- The decoder's bit embedding, learned on 85M structures for generation, preserves Tanimoto worse than a random
  projection. It is **not** a usable target space as it stands.
- A target space must be learned for similarity. Option 3 learns it jointly.
- Even a random projection ranks neighbours four times better than today's spectrum query, so a structure-anchored
  query has headroom.

### 1.4 GeMS-A has run identity and repeated features

- GeMS-A rows are stored grouped by run (`name`, for example `MSV000088021_KB_2020_181`) and in RT order within a
  run. RT is in seconds. 300k-row blocks hold about 240 runs, about 1,200 spectra per run, so about 35k runs in all
  [local, 2 blocks].
- The A1 500k slice has 29,396 runs, a median of 13 spectra per run, and 99.6% of its spectra in runs with at least 2.
- In a GeMS-A block, 67% of spectra have a same-run partner within 10 ppm precursor and 30 s RT (5.3 on average);
  79% have one at any RT.
- So the earlier survey's worry that retention order lacks pair supply does not hold for GeMS-A. Same-feature
  positives exist for BYOL or SimCLR. Both remain not recommended (section 4).
- `prepare_gems.py` keeps neither column. Adding them is one block pass over `name` and `RT`.

## 2. Literature

Earlier entries (DreaMS, SpecBridge, LSM-MS2, PRISM, CLERMS, MSBERT, De Waele et al.) are in
[Encoder pretraining objectives](../pretraining-objectives.md#1-literature). New or re-read here:

| Work | Pretraining | Relevance to us |
|---|---|---|
| **JESTR** (Kalia et al., Bioinformatics 2025; [arXiv 2411.14464](https://arxiv.org/abs/2411.14464)) [source] | Contrastive multiview coding between a spectrum encoder and a molecular GNN. Candidates sharing the target's formula are reused as negatives, +11.4% rank@1 | The template for option 3; the isomer negatives are the transferable part. Weakest on NIST and MoNA, which they attribute to a high spectra-per-molecule ratio |
| **CSU-MS2** (Anal. Chem. 2025, [10.1021/acs.analchem.5c01594](https://doi.org/10.1021/acs.analchem.5c01594)) [source: secondary descriptions only] | Spectrum ↔ structure contrastive with sinusoidal m/z embeddings. Described as scaled on large simulated corpora | Its simulation likely comes from NIST-trained forward models [unverified], so we cannot copy the data route |
| **SpecTUS** (Hájek et al. 2025, [arXiv 2502.05114](https://arxiv.org/abs/2502.05114)) [source] | EI-MS → SMILES, pretrained on 17.2M synthetic spectra (NEIMS plus RASSP over 8.6M ZINC compounds), fine-tuned on NIST20. Both simulators together beat either alone | The strongest evidence that synthetic-spectrum pretraining helps. But it is EI, and both simulators are NIST-trained, so they are banned derivatives for us |
| **LSM1-MS2** (Matterworks, ChemRxiv 2024, [10.26434/chemrxiv-2024-k06gb](https://doi.org/10.26434/chemrxiv-2024-k06gb)) [source: abstract] | Masked peak modelling with a custom tokenisation | Claims about 1% of the labels for descriptor prediction. Self-reported, no ablation, weights not open |
| MIST (Goldman et al., Nat. Mach. Intell. 2023) [memory] | No SSL. Subformula-annotated peaks, fingerprint prediction, augmentation with spectra from a NIST-trained forward model | Augmentation is the transferable idea; its forward model is banned. Its contrastive retrieval variant is the supervised analogue of option 3 |
| MassFormer (Young et al. 2024) [memory] | A graph-transformer forward model (structure → spectrum) trained on NIST and MoNA | A simulator, not an encoder. A NIST-trained checkpoint is banned. Retraining on our folds is possible but out of scope |
| MS2Mol (Enveda, Butler et al. 2023) [memory] | BART-style spectrum → SMILES with precise-m/z tokens, trained on large proprietary libraries | No open pretraining recipe or weights to reuse |
| CLERMS (Anal. Chem. 2023) [source in the earlier doc] | Same-compound InfoNCE | Needs labels; our retrieval loss is already a Tanimoto-soft version of it |
| DreaMS (Nat. Biotechnol. 2025) [source in the earlier doc] | Masked m/z plus retention order | Its frozen embeddings ship with the GeMS A1 slices (`DreaMS_embedding`, 1,024-d) [local]. Option 4 uses them |

General methods [memory]:

| Method | Lesson for us | Where it lands |
|---|---|---|
| ELECTRA with a learned generator | A unigram generator was clearly worse than an MLM generator 1/4-1/2 the discriminator's size; generator and discriminator are trained jointly, with a discriminator weight of 50 | Option 2 |
| Noisy student (Xie et al. 2020), self-training (Zoph et al. 2020) | The student needs input noise and at least the teacher's capacity. It beats the teacher by seeing more unlabelled data, and helped where ImageNet pretraining hurt | Option 1 |
| Knowledge distillation (feature regression) | Matching a teacher's embeddings transfers its metric. FitNets and DeiT-style hint losses are cheap | Options 1 and 4 |
| CLIP / CMC cross-modal contrastive | Aligns two encoders. Hard negatives matter more than batch size at small scale | Option 3 |
| MAE, data2vec | Strong under full fine-tune, but their targets sit on masked peak tokens, not on the query | Earlier doc's shortlist; not re-ranked here |
| BYOL, DINO | Need augmentations or positives that encode the right invariance | Not recommended (section 4) |
| Multi-task pretraining | Small and additive at best | Only combine winners |


## Reproduction of section 1

The probes are small numpy and torch scripts, not kept in the repository. Each runs in under 2 minutes with
`OMP_NUM_THREADS=4 nice -n 19`:
- **Isotope and cue test:** the first 20,000 rows of `data/prepared/gems-rand50k/{mzs,intensities,precursors}.npy`,
  with the corruption of `ReplacedPeakModule.corrupt` reimplemented in numpy (donor window 8 × 20,000 / 512 in
  precursor order, seed 0).
- **GeMS runs:** `h5py` reads of `name`, `RT` and `precursor_mz` only (rand500k whole; GeMS-A rows 0, 10M and 21M,
  300k each).
- **Structure spaces:** 21,000 random rows (seed 0) of `structures-v1-8b38dd6ea23b/fingerprints.npy`, and
  `encoder.predictor.embedding.weight` from `outputs/training/pretrain-full-d512/decoder-pass-1.pt`.
- **Missing-value codes:** the `energy`, `signal_level` and `adduct_id` columns of
  `data/prepared/spectra-v2-9f0d26c510ae/spectra.parquet`.

The probe scripts (`iso.py`, `cues.py`, `fpspace.py`) are kept in `outputs/analysis/pretraining-alternatives/`.
