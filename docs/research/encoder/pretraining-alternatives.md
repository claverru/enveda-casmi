# Encoder pretraining alternatives to donor-peak ELECTRA

**Status, 2026-11-08.** Research only. No option here has been built or run. The current stage-1 task and its results
are in [Encoder pretraining on GeMS](../../validation/runs/encoder-pretraining.md). The first task survey (masked m/z,
data2vec, fake peaks, contrastive, retention order, precursor prediction, self-training) and its comparison protocol
are in [Encoder pretraining objectives](pretraining-objectives.md). This document does not repeat them.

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
([replace over add](../../../AGENTS.md#code-style)).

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

[Novel signal](novel-signal.md#2-retrieval-the-close-relative-is-fetched-but-under-weighted) and
[Screen round 3](screen-round-3.md#why-not-a-learned-re-scorer-of-the-32-the-fpkey-question) place the novel-bit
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
| *Today's spectrum query (novel S, from [Screen round 3](screen-round-3.md))* | *.16* | |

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
[Encoder pretraining objectives](pretraining-objectives.md#1-literature). New or re-read here:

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

## 3. Options in detail

### Option 1: noisy-student distillation on GeMS-A

**What it learns.** On 42M unlabelled spectra, the student learns the teacher's structure-aware retrieval space
(the query) and the teacher's prior-informed fingerprint (the readout), under input noise. Option 1 is the only
option that puts the supervised task's own targets on GeMS chemistry: plant, microbial and human extracts from
MassIVE, which is closer to the hidden test than our libraries.

**Why it should transfer to novel bits.** The query target is exactly the space the kNN prior ranks in. Noise forces
the student to recover the teacher's query from partial peaks, which denoises the query, the failure
[Screen round 3](screen-round-3.md) identified. `ft-nopair-warm` already showed that a stage-2-trained encoder as the
init lifts novel bits by +.012 in the full fine-tune. Distillation tests whether GeMS adds to that.

**Procedure.**
- Teacher: `outputs/training/encoder-screen-nopair/fold-0/checkpoints/last.ckpt` (1.6 GB). Load
  `model.encoder.*` into a `SpectrumEncoder`, frozen and in eval mode, including its memory buffers. Load
  `memory.load_structures(config.structures_dir)`. Fold 0 never entered its memory or loss, so the screen stays
  leak-free.
- Data: `data/prepared/gems-rand500k` first (976 steps, same as `electra-test-500k`), then `gems-a` (one pass,
  81,923 steps). Batch 512.
- Context for both models: adduct `OTHER_ADDUCT`, energy and signal level −1 (the fix above), timsTOF 0.
- Teacher targets, from the clean spectrum, with each spectrum treated as its own molecule (`spectrum_molecule` =
  `arange`, `molecules` = batch):
  - the query `q_t = memory.encode(precursor)`;
  - the final probabilities `p_t = sigmoid(predictor.logits(…) + logit(prior))`, with `structures` set to −1 so
    that nothing is excluded.
- Student noise, on the input only:
  - drop 20% of the non-precursor peaks (set m/z and intensity to 0);
  - multiply intensities by exp(N(0, .2));
  - shift m/z by N(0, 3 ppm).
- Student: `SpectrumBackbone` plus a fresh pretext readout that copies `BitPredictor.logits`'s pooling without a
  prior: `LayerNorm`, `Linear(256, 4096)`, then the log-mean-exp over peaks.
- Loss: `(1 − cos(q_s, q_t)) + λ · BCE(student logits, p_t)`, with λ set so that the two gradient norms match in the
  first 200 steps (about 10 [est.], since the soft BCE is about .03).
- Confidence filter: drop spectra whose teacher top-1 neighbour cosine is below the 10th percentile of training
  queries (peptides, contaminants), measured on the first 50 batches. Keep the filter rate in the log.
- Optimiser: as now (AdamW 4e-4, cosine, 5% warmup).
- Cost [est.]: the student step about 42 ms, the teacher forward about 10 ms, and the teacher's search over 2.54M
  rows about 25-30 ms. That is about 12 steps/s, so about 1.5 min on 500k and about 1.9 h per GeMS-A pass. GPU
  memory is about 3 GB extra for the teacher and its memory.
- **Control:** an encoder-only screen initialised from the teacher's own backbone (`encoder.peaks.*`,
  `encoder.context.*`, `encoder.adduct.*` extracted from the checkpoint), with fresh heads and memory. Without it, a
  gain cannot be told from "10 encoder epochs instead of 5".

**Files.**
- `src/enveda_casmi/training/encoder_pretraining.py`: a `DistilledSpectrumModule` next to `ReplacedPeakModule` with
  teacher loading, noise, targets and loss, about 80 lines. As a screen, build it as a copy under
  `outputs/experiments/`, the way the encoder screens are built.
- `scripts/pipeline/pretrain_encoder.py`: a module choice, about 5 lines.
- `config.py` `EncoderPretrainingConfig`: `teacher: Path`, about 2 lines.
- `gems.py`: the −1 fix, 2 lines.
- Total about 90 lines.

**How to read.**
- Primary: novel precision and novel true mass against `encoder-screen-nopair`, the ELECTRA result and the
  teacher-init control.
- Adopt for scaling if it beats the control by at least 2 standard errors on novel precision or all true mass.
- Guardrail: `val/retrieval` not above nopair's.

**Risks and shortcut controls.**
- Confirmation bias: the teacher's novel precision is .35, and the student copies its errors. Read novel S against
  relatives. A student that copies only the teacher's relatives-strength shows up as relatives up and novel S flat.
- Out-of-distribution inputs: GeMS has no adduct or energy. The confidence filter and `OTHER_ADDUCT`, which the
  teacher saw on 14% of its spectra, limit the damage.
- No pretext shortcut exists, because the targets are the teacher's outputs. Watch for the student cosine reaching
  above .95 in the first 1k steps on 500k: that would mean the task is too easy without noise.

**Rules.** GeMS is MIT. The teacher was trained on competition and allowed data. The pseudo-labels are our own
model's outputs.

### Option 2: ELECTRA with a learned generator

**What it learns.** As today, which peaks belong to this spectrum, but against fakes that are plausible in context:
right nominal mass, isotope-consistent and loss-consistent. The donor-fake task reaches 96.5% within half a pass,
and section 1.1 shows that its residual cues are chemistry, so the signal per step shrinks. A generator keeps the
task hard as it scales.

**Why it should transfer.** It targets the per-peak readout and the trunk. The precursor token, and so the query,
only shares weights (section 1.2). Expect the gain where ELECTRA already gave it (all true mass, novel recall), not
a jump on novel S.

**Procedure.**
- Data: as now (500k, then GeMS-A). Batch 512.
- Masking: 15% of real peaks, never the precursor. For the generator, a masked token's m/z and loss Fourier inputs
  are replaced by one learned mask vector. The intensity is kept, as in DreaMS. Without the pair bias there is no
  other leak path.
- Generator:
  - a 2-layer, 128-wide `LightPeakEncoder`-style transformer on the masked spectrum, with its own `inputs` layer;
  - heads: a nominal-mass class (0 to 1,500 Da, 1-Da classes, masked above the precursor + 2) and a Gaussian
    mass-defect regression conditioned on the class (mean and log-variance per class through one `Linear(128,
    2 × 1501)`);
  - loss: cross-entropy plus the Gaussian NLL of the defect.
- Sampling, with no gradient: draw the class from the softmax at temperature 1, then the defect from the Gaussian.
  If the sample lands within 10 mDa of the original, label it real, as ELECTRA does.
- Discriminator: the `SpectrumBackbone` and `detector` as now. BCE over real peak tokens.
- Total loss: `gen + 50 · disc`, ELECTRA's weighting.
- Cost [est.]: the generator adds about 30% to the step, so about 17 steps/s. About 1 min on 500k and about 1.3 h
  per GeMS-A pass.

**Files.**
- `encoder_pretraining.py`: `corrupt()` rewritten around a `PeakGenerator` module, about 100 lines.
- `config.py`: `donor_window` replaced by `generator_dim` and `generator_layers`. The donor path is removed, not kept
  as an option.
- `gems.py`: the −1 fix.

**How to read.** A 500k screen against `encoder-screen-electra500k`. Then a GeMS-A screen against
`encoder-screen-electra-gemsa`, which is queued. If donor ELECTRA on GeMS-A is no better than at 500k, saturation is
confirmed and option 2 is the fix. If GeMS-A already gives a clear further gain, option 2 drops in priority.

**Risks and shortcut controls.**
- Generator strength: aim for a discriminator accuracy of 88-93% through the pass [est.]. A plateau near the base
  rate (.857) means the generator is too good, so shrink it. Above 96% means it is too weak.
- Generator collapse onto common nominal masses: log the entropy of the sampled classes.

**Rules.** No external models.

### Option 3: cross-modal spectrum ↔ structure pretraining with isomer negatives

**What it learns.** A precursor token aligned with a structure embedding that is trained, as section 1.3 requires,
to be Tanimoto-faithful. Same-formula PubChem structures act as hard negatives, so the query must encode the
substitution pattern and the heteroatom placement. In novel S, 37.8% of the prior weight goes to neighbours with a
different heteroatom set ([Novel signal](novel-signal.md#2-retrieval-the-close-relative-is-fetched-but-under-weighted)).

**Why it should transfer.** It targets the query directly with an absolute target. Stage 2's retrieval loss only
re-ranks 256 fetched training spectra and never sees non-training structures. As a by-product, the fingerprint MLP
is a ready key encoder for the deferred structure-keyed memory
([Retrieval training](retrieval-training.md#4-structure-keyed-cross-modal-memory)), which would avoid `fpkey`'s cold
start.

**Procedure.**
- Data: training-fold spectra of `configs/baseline.yaml`, fold 0 held out as in stage 2, through the existing
  `MoleculeDataset`. The batch is 512 spectra from 512 distinct structures. A second arm adds option 5's Multiplex
  spectra.
- Negatives: 8 same-formula structures per spectrum from `data/prepared/pretraining-v1.1-4a732d200b2c` (4,381,818
  structures, leak-free, `formulas.npy` int16 × 10, fingerprints as on-bit offsets). They come from a one-off
  formula → rows index (a sort by a formula hash, CPU, minutes).
- Fingerprint encoder: `g = normalize(Linear(512, 256)(GELU(Linear(4096, 512)(fp))))`.
- Loss: per spectrum, logits `40 · cos(q, g(fp_j))` over the batch's 512 structures plus its 8 isomers.
  - Soft targets `softmax(Tanimoto(truth, j) / .05)`, the retrieval loss's own form, so that near-duplicates are not
    penalised.
  - Plus the symmetric structure → spectrum term over the batch.
- Trained modules: `SpectrumBackbone` and `g`. Then stage 2 loads the backbone. Keep `g` for the retrieval stage.
- Steps: 5 passes over about 2M training spectra, about 20k steps. Cost [est.]: the encoder step plus a 4.6k × 4096
  MLP, about 18 steps/s, about 20 min.
- Pre-check, CPU only: on the pretrained encoder, the within-top-32 Spearman of query cosine against Tanimoto for
  validation queries, against nopair's .16 on novel S. Use the [Novel signal](novel-signal.md#reproduction) scripts
  on the new checkpoint. Skip the screen if it is not above .25.

**Files.**
- A new `SpectrumStructureModule` in `encoder_pretraining.py`, about 110 lines.
- An isomer index builder in `scripts/pipeline/`, about 50 lines; register it in the scripts index.
- A pretraining entry point reusing the fine-tune datamodule, about 10 lines.
- Total about 170 lines.

**How to read.**
- Encoder-only screen against nopair and the ELECTRA result.
- Primary: novel S precision and complete, with the [Screen round 2](screen-round-2.md#chosen-experiments-ranked)
  bars.
- `val/retrieval` should fall.

**Risks and shortcut controls.**
- Washing out: stage 2 trains on the same spectra, so the only new information is the isomer negatives (and
  Multiplex in arm 2). If the screen is level, the cross-modal space carries nothing the retrieval loss lacks.
- Formula leak: the query could separate isomers by precursor m/z alone. It cannot, since isomers share it, which is
  why they are the negatives. In-batch negatives of other masses are easy. Log the loss on the isomer negatives alone.
- Validation leak: the 4.4M cache excludes every labelled key. Never draw negatives from the labelled structure
  table.

**Rules.** PubChem is public domain. The spectra are competition data.

### Option 4: DreaMS-embedding distillation (cheap probe)

**What it learns.** The DreaMS embedding geometry (116M parameters, masked m/z plus retention order on GeMS) in our
precursor token. DreaMS reports that its embedding similarity tracks structural similarity better than spectral
cosine [memory].

**Why it should transfer.** If true, it is a better-than-random start for the query. It costs a minute, so it settles
whether an external embedding target helps the query at all, before option 3's code.

**Procedure.**
- Data: `GeMS_A1_DreaMS_rand500k.hdf5` has `DreaMS_embedding` (500,000 × 1,024 float32) [local]. Add a
  `dreams.npy` (float16, 1 GB) to `gems-rand500k` at conversion.
- Loss: `1 − cos(Linear(256, 1024)(precursor token), e_DreaMS)` on clean spectra.
- Settings: batch 512, 976 steps, then the same on the 5M slice (22 GB download, about 9.8k steps) if 500k shows
  anything.
- Cost: about 1 min and about 10 min [est.].

**Files.** `prepare_gems.py` (about 10 lines: an optional embedding column), `gems.py` (about 5), a module (about
30). Total about 45 lines.

**How to read.** Encoder-only screen against nopair. Adopt for scaling only if novel precision or all true mass is
ahead by at least 2 standard errors.

**Risks.** The DreaMS embedding was not supervised on structure, and DreaMS as a fine-tuned encoder never beat ours
([closed ideas](../../backlog/closed-ideas.md#encoder)). A level result is the expected outcome; it is a probe,
not a bet.

**Rules.** DreaMS and GeMS are MIT.

### Option 5: Multiplex Synthesis Library as a supervised stage 1.5

**What it learns.** Fingerprints, formulas and retrieval on 77k structures we have never seen: esters and amides of
bile acids, fatty acids, amino acids, phenolic acids and catechins
([External spectra](../external-spectra.md#multiplex-synthesis-library)).

**Why it should transfer.** It targets both the query and the readout on new chemistry. Conjugates resemble
natural-product glycosides and esters, but the test is about 400 natural products on timsTOF, and the overlap in
chemistry is unknown.

**Procedure.**
- Ingest `MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{1..4}.mgf` (547 MB, GNPS) into `train.parquet`'s schema
  as a separate library, `multiplex`.
- Run the encoder-only trainer on it alone for 5 epochs (about 10 min [est.]), arms with all spectra and with the
  zero-isomer 67k.
- Then run stage 2 from that encoder. Keep Multiplex out of validation.

**Files.** An MGF ingest in `scripts/pipeline/` (about 100 lines), library registration in `prepare.py` (about 20).
No model code.

**How to read.** Encoder-only screen against nopair, sliced by novel S and by ester/amide-containing validation
molecules.

**Risks.**
- Positional-isomer labels: 42% of spectra have 5 or more known isomers.
- Orbitrap positive only.
- Mixing it into stage 2 directly may be simpler and better; test that as a data change, not a pretraining.

**Rules.** GNPS contributions default to CC0; per-library licence unverified.

## 4. Not recommended

| Idea | Why not |
|---|---|
| Isotope-aware corruption (fakes with isotope partners, partners removed with originals) | The isotope cue alone scores below the base rate (section 1.1); the 96.5% comes from chemistry cues. A learned generator covers it anyway |
| Retention order on GeMS-A | Pair supply exists now (section 1.4), but DreaMS found it "not as impactful". It targets polarity, which composition and the formula head already carry |
| BYOL, DINO or SimCLR with same-feature positives | 67% of GeMS-A spectra have a rescan partner within 10 ppm and 30 s, but these are near-duplicates, so invariance would be trivial. Round 3's pre-check found per-spectrum diversity is signal: mean queries and centroid keys lowered novel S precision by .015 to .019. Within-spectrum disjoint views avoid the near-duplicate problem: [objective H](#objective-h-dino-style-self-distillation) |
| Simulated spectra (CFM-ID, MassFormer, ICEBERG, NEIMS, RASSP, CSU-MS2's corpus) | The open simulators are trained on NIST or METLIN-derived data [memory for CFM-ID's training sets], so they are banned derivatives. Training our own simulator on the folds is a project of its own, and SpecTUS's evidence is for EI-MS. Revisit only with a simulator trained on our data |
| The decoder's bit embedding as a target space | Within-32 Spearman .43, below a random projection (section 1.3) |
| Running DreaMS over all of GeMS-A for teacher embeddings | About 5-10 GPU hours [est.] for an SSL teacher, when option 4 tests the same idea free on the stored slices |
| Multi-task sums (ELECTRA + distillation + contrastive) | Stacking before any single winner; combine only proven winners |
| A deterministic formula oracle per peak (element sets from mass decomposition) | `formbias` was level, and the formula head already trains composition. Decompositions are ambiguous above about 300 Da |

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

## Overnight objectives E and F

**Status, 2026-11-08.** Proposed for the overnight list after A (generator ELECTRA), B (masked m/z), C (data2vec) and
D (same-run rescan contrastive). Not built. Each gets one GeMS-A pass (81,923 steps at batch 512) and one 5-epoch
encoder-only screen, read at the final epoch against `encoder-screen-nopair` and `encoder-screen-electra-gemsa`.

Why these two: A, B and C all hide or fake a peak's **m/z** and keep its intensity, and put their loss on peak tokens.
D puts an invariance loss on the precursor token. Nothing trains the **intensity** channel, and nothing asks the
precursor token, the kNN query, to **predict** content it has not seen. E covers the first gap, F the second. Neither
needs run metadata, a teacher or a CPU precomputation.

### Local evidence

**Intensity is far from predictable by position alone** [local]. Probe: 20,000 spectra of `gems-rand50k`; isotope
groups (±1.00336 Da, ±5 mDa) hidden together at 50%, about 29 hidden peaks per spectrum; half the spectra fit an
m/z-position table (51 bins of m/z / precursor, crossed with "within 1.5 Da of the precursor"), the other half score it.

| Predictor of the hidden peaks' intensities | Listwise cross-entropy ↓ (target ∝ intensity) | Within-spectrum Spearman ↑ |
|---|---|---|
| Uniform | 3.204 | |
| Position table (m/z / precursor, near-precursor flag) | 3.172 | .206 |
| Intensity of the nearest visible peak in m/z | 3.689 | .131 |
| Floor (target entropy) | 2.471 | 1 |

- The position prior recovers 4% of the reducible .73 nats. Local smoothness is worse than uniform. Whatever E learns
  beyond 3.17 has to come from relations between peaks.
- With a √intensity target the reducible gap is only .18 nats (uniform 3.204, floor 3.026). Use the linear target.
- 6.5% of peaks belong to an isotope group. In 22.6% of GeMS spectra the base peak is the precursor peak.

**Fragment-and-loss content ranks the fetched neighbours better than today's query on novel molecules** [local].
Probe: the 4,690 fold-0 validation spectra of `encoder-screen-base` with their 32 fetched structures and cosine scores
(`outputs/analysis/novel-signal/base_nb/`). For each fetched structure, the best hand-built cosine between the query
spectrum and up to 4 of its training spectra (0.01 Da bins, ±1 bin, √intensity). Within-32 Spearman with Tanimoto to
the truth, mean over spectra:

| Ranking of the 32 fetched | Novel S (844 spectra) ↑ | Novel (2,182) ↑ | Relatives S (465) ↑ | Relatives (2,502) ↑ |
|---|---|---|---|---|
| Learned query cosine (today's prior weights) | .169 | .151 | **.287** | **.280** |
| Fragment cosine | .121 | .139 | .185 | .210 |
| Fragment + loss (precursor − m/z) cosine | **.183** | **.180** | .254 | .275 |

- A query that only summarised which fragments **and losses** a spectrum has would rank novel neighbours better than
  the trained query (+.03 on novel). Losses carry most of it (+.04 over fragments alone).
- On relatives the learned query is better: it has learnt near-identity matching that raw content does not give.
- So the content target adds what the query lacks on novel molecules, the slice where the bottleneck is. F trains
  exactly that summary, from half the peaks, so it must also infer content it cannot see.

### E: masked intensity ranking from m/z

**Objective and intuition.** Hide the intensity of half the peaks, keep every m/z and loss visible, and predict how
the hidden peaks rank in intensity. Which fragments of a peak set are strong depends on ion stability and bond
lability: aromatic and conjugated cations, heteroatom-directed cleavages, rearrangements, losses from labile
groups. This is the intensity stage of a forward model (as in ICEBERG's fragment scorer [memory]), without the
structure: the encoder has to infer the chemistry that makes some fragments dominant. It is the dual of B: B predicts
masses from intensities, E predicts intensities from masses.

**Why it should transfer to novel bits.**
- Positional isomers share fragments and differ in intensities. The bits [Novel signal](novel-signal.md#4-which-bits-are-recoverable-and-which-are-hopeless)
  calls hopeless (substituent positions, N-methyl, ring positions) have no presence-only evidence: the bag-of-peaks
  probe, which sees presence only, adds +.003. Intensity patterns are the remaining spectral evidence for them.
- The rules are local chemistry, the same across scaffolds, so they apply to molecules with no training relative.
- A hidden isotope group carries its M+1/M ratio as a target. That ratio is the carbon count, so formula top-1 can
  move too.
- Dense and graded: unlike donor ELECTRA at 97% accuracy, the floor is .73 nats away from uniform, so the signal per
  step should not saturate within a pass [est.].

**Procedure.**
- Data and context: `gems-a`, batch 512, the loader's −1 codes for energy and signal level, `OTHER_ADDUCT`.
- Hiding: per spectrum, draw 50% of peaks; each peak with a partner 1.00336 Da lighter (±5 mDa) takes the partner's
  draw (two gather passes cover chains of three). The strongest peak (index 0, rows are intensity-sorted) is never
  hidden. Hidden tokens keep their m/z and loss Fourier inputs; their `signals` embedding is replaced by a learned
  vector `quiet`. The strength normalisation is unchanged, since the base peak is always visible.
- Head: `Linear(256, 1)` on the final peak tokens, a score per hidden peak.
- Loss: per spectrum, cross-entropy between `softmax(scores over its hidden peaks)` and the target
  `intensity / Σ hidden intensity`. Mean over spectra.
- Trained outputs: the hidden peak tokens only. **The precursor token gets no loss.**
- Logs every `LOG_STEPS`: `loss`, `uniform` (Σ target × log #hidden, the uninformed loss) and `top1` (the best-scored
  hidden peak is the strongest hidden peak).
- Optimiser and schedule: as now (AdamW 4e-4, cosine, 5% warmup).
- Cost [est.]: the backbone pass of donor ELECTRA, a 1-wide head and a 512 × 100 × 100 isotope match. About 24
  steps/s, about 57 min per GeMS-A pass.

**Shortcut risks and controls.**

| Risk | Control |
|---|---|
| Normalisation leak: strengths are divided by the spectrum maximum, so a hidden base peak would show as a visible maximum below 1 | The base peak is never hidden, so the visible maximum is always 1 |
| Isotope ratio: M+1 from a visible M is a fixed ratio per carbon count | Isotope groups hidden together |
| Storage order: rows are sorted by intensity | No positional encoding in `LightPeakEncoder`, so order cannot leak. Check that nothing derived from the row index enters the batch |
| m/z-position prior (precursor peak strong, low m/z weak) | Measured above: worth 4% of the reducible loss |
| Unknown collision energy: the overall fragmentation level is a spectrum latent | The visible half carries it. It is information, not a leak |
| Noise peaks | The linear-intensity target gives them almost no weight |
| Alarm | `loss` below 2.6 within the first 2,000 steps (the floor is 2.47 on the 50k slice) means a leak; `uniform − loss` near 0 after 10k steps means nothing is learnt |

**Code** (about 45 lines).
- `peaks.py`, `LightPeakEncoder.forward`: a `quiet` mask and vector that replace `signals`, beside the existing
  `hidden` and `blank` that replace `masses`. About 4 lines, plus 2 in `SpectrumBackbone.backbone_tokens` to pass
  them.
- `encoder_pretraining.py`: an `isotope_groups(mzs, fraction)` helper (about 12 lines), shared with F;
  `intensity_losses` (about 18 lines); `self.quiet` and `self.ranker` in `__init__` under the `intensity` objective.
- `config.py`: `"intensity"` in `EncoderPretrainingConfig.objective`; `mask_fraction` reused at .5.
- CPU precomputation: none.

**How to read.** Primary: novel rare recall and novel small precision, where positional bits sit, and novel formula
top-1. A level novel precision with a rare-recall gain is still a result.

### F: held-out peak prediction from the precursor token

**Objective and intuition.** Split each spectrum's peaks into a visible half and a held-out half. The encoder sees
only the precursor token and the visible half. From the final precursor token alone, the query, score candidate
masses: the spectrum's own held-out peaks against peaks from neighbouring spectra in precursor order. The query must
summarise the spectrum's fragmentation chemistry well enough to predict fragments and losses it was not shown, for
example the loss partner of a visible fragment or the other cleavages a functional group implies. This is PV-DBOW
(a document vector that predicts its own words against negative samples), which Spec2Vec applied to peaks and losses
[memory], with an encoder in place of a lookup table and an input that hides the target words. It also resembles the
CPC / wav2vec 2.0 contrastive targets, with distractors from other spectra instead of other time steps [memory].

**Why it should transfer to novel bits.**
- It is the only objective on the list that puts a **predictive** loss on the kNN query, which is where the novel-bit
  bottleneck sits (section 1.2).
- The local probe above shows that the content it encodes, fragments plus losses, ranks fetched neighbours better
  than today's query on novel molecules, .180 against .151, while the learnt query wins on relatives. Stage 2 keeps
  the relatives skill; F gives it a start that already orders novel neighbours by chemistry.
- Shared losses mean shared functional groups. Shared fragments mean shared substructures. Both carry over to
  scaffolds with no training relative.
- It complements D: D's positives are near-duplicate rescans, an invariance the earlier review found close to trivial.
  F asks for content that is not in the input.

**Procedure.**
- Data and context: as E. Batch 512.
- Split: the isotope groups of E, held out at 50%. Held-out peaks are removed from the input (m/z and intensity set
  to 0, so they become padding), which leaves no attention path to them. Strengths renormalise over the visible
  peaks.
- Candidates per anchor spectrum, built on the GPU:
  - positives: its held-out peaks;
  - negatives: the held-out peaks of 3 donors drawn as in `replaced_losses` (within 8 positions in precursor order),
    kept only if below the anchor's precursor and more than 10 mDa from every anchor peak, visible or held out;
  - about 30 positives and 90 negatives per anchor; width up to 400.
- Candidate encoder `c`: `normalize(Linear(256, 256)(GELU(Linear(PEAK_INPUTS, 256)(·))))` of
  `[encode_mz(m), encode_mz(P_anchor − m)]`. It sees mass only, not intensity. It is fresh and discarded.
- Score: `40 · cos(z, c)`, with `z` the final precursor token and no projection head. 40 is the memory's sharpness,
  so the trained geometry is the one `EmbeddingMemory.encode` uses.
- Loss: multi-positive InfoNCE per anchor, a cross-entropy between `log_softmax(scores over its candidates)` and the
  target `√strength` over positives (normalised; 0 on negatives).
- Trained outputs: **only the precursor token gets a loss**. Peak tokens are trained through it.
- Logs every `LOG_STEPS`: `loss`; `top1` (the best candidate is a positive); and `alone`, the same loss under
  `no_grad` with every peak removed (precursor and context only).
- Optimiser and schedule: as now.
- Cost [est.]: a backbone pass with half the tokens padded, plus the candidate MLP over about 512 × 400 masses (about
  5 ms forward and backward). About 20-22 steps/s, about 65 min per GeMS-A pass.

**Shortcut risks and controls.**

| Risk | Control |
|---|---|
| Precursor-only cues: candidates whose loss to the anchor's precursor has an implausible mass defect (section 1.1: 64% of donor fakes against 45% of real peaks are off the per-nominal median) | Donors are within ±8 in precursor order, and negatives are below the anchor's precursor. `alone` measures what the precursor and context explain; the peak-content signal is `alone − loss`. If that gap stays under about .1 nats, the query is learning a class prior, not content |
| Isotope partners or near-duplicates across the split | Isotope groups split together; negatives within 10 mDa of any anchor peak are dropped |
| Ubiquitous peaks (tropylium, phosphocholine 184.07, immonium ions) predicted from a class summary | Legitimate class chemistry; negatives come from neighbouring spectra, which share them as often |
| False negatives: a donor peak that the anchor has but outside its top 100 | Label noise only; matched peaks within the top 100 are already filtered |
| Peptides in GeMS: amino-acid ladders make held-out peaks easy | Accepted. If `top1` jumps on a subset, the per-run loss split is a later check |
| Collapse | None: negatives keep the scores apart |
| Alarm | `top1` above .9 within 2,000 steps, or `alone` within .05 nats of `loss` throughout |

**Code** (about 60 lines).
- `encoder_pretraining.py`: `heldout_losses` (split, donor candidates, filter and loss, about 40 lines) and the
  candidate MLP `self.candidates` under the `heldout` objective (about 5 lines). The donor ordering moves out of
  `replaced_losses` into a `donors(precursors, count)` helper used by both (about 8 lines, net about +3). It reuses
  E's `isotope_groups`.
- `config.py`: `"heldout"` in `objective`; `mask_fraction` reused at .5; `donor_window` reused.
- CPU precomputation: none.

**How to read.** Primary: novel precision and novel true mass, through the prior. Secondary: stage 2's
`val/retrieval` (should fall against nopair). Optional CPU check on the stage-2 checkpoint: the within-32 Spearman
above, against .151 on novel.

### Considered and not chosen

| Idea | Why not |
|---|---|
| Neutral-loss or pairwise-difference prediction between visible peaks | A deterministic function of visible inputs: it teaches arithmetic, not chemistry. `nopair` showed that an explicit difference channel adds nothing in stage 2 |
| Element presence or formula from exact masses | The per-peak formula oracle was rejected above. Ambiguous above about 300 Da, and the formula head already trains on 2.5M labelled spectra |
| BEST-RQ random-projection quantised targets | A target variant of B or C, not a new signal. Compare it only if B and C disagree |
| Predicting one rescan's peaks from another | Rescans are near-duplicates (D's own worry), so it reduces to copying |
| Peak-count prediction or precursor-region masking | The count mostly reflects the noise threshold. Precursor prediction was rejected (2.6 in the earlier survey) |

### Reproduction

Both probes run under `OMP_NUM_THREADS=4 nice -n 19` in under 10 minutes, numpy and polars only.
- **Intensity baselines:** the first 20,000 rows of `data/prepared/gems-rand50k/{mzs,intensities,precursors}.npy`,
  seed 0. Isotope groups as in E, 50% hidden per group. A position table fitted on the first half of the spectra,
  scored on the second.
- **Neighbour ranking:** `found.npy`, `scores.npy` and `spectra_rows.parquet` from
  `outputs/analysis/novel-signal/base_nb/`. Slices from `../base/frame.parquet`. Training spectra per structure from
  `spectra.parquet` joined to `structures-v1-8b38dd6ea23b/labels.parquet`; peaks from the memory-mapped
  `spectra-v2-9f0d26c510ae/{mzs,intensities}.npy`; Tanimoto from `fingerprints.npy`. Up to 4 spectra per fetched
  structure, seed 0; spectra with fewer than 8 valid neighbours or constant Tanimoto skipped.

## Objective H: DINO-style self-distillation

**Status, 2026-11-08.** Proposed for the overnight queue after A-G. Not built. One GeMS-A pass (81,923 steps at
batch 512) then one 5-epoch encoder-only screen (`encoder-screen-pre-dino`), read at the final epoch against
`encoder-screen-nopair` and `encoder-screen-electra-gemsa`.

**In one line.** Split each spectrum's isotope groups into two disjoint random halves, blind the precursor
everywhere, and train the precursor token (the kNN query) so that a student on one half, or on an m/z-window crop of
it, predicts an EMA teacher's soft assignment of the *other* half over 4,096 prototypes.

### Design rationale

- The novel-bit bottleneck is the kNN query's ranking of fetched neighbours (section 1.2). Of the queued objectives
  only C, D and F put a loss on that token. D is instance discrimination: every other spectrum in a same-run window
  is a negative, so co-eluting congeners, the analogues the kNN should rank high, are pushed apart. F predicts raw
  held-out masses against donor masses. H is **cluster-level** and has **no negatives**: related spectra may share
  prototypes, and the target is a learned, compressed code rather than raw masses.
- What makes it non-trivial is the view, not the loss. Two disjoint halves of one spectrum share no peak, so they can
  agree only through what the fragments imply about each other: which fragments and losses co-occur because they come
  from the same substructures. That is the chemistry a query needs to rank novel neighbours.
- It is the set analogue of DINO's crops: a crop of an image never repeats the other crop's pixels exactly
  (augmentations), but two overlapping peak subsets repeat exact masses, which is copying.

### Local evidence

Probes under `OMP_NUM_THREADS=4 nice -n 19`, numpy only, scripts not kept [local].

| Check | Data | Result |
|---|---|---|
| Exact precursor identifies a spectrum in a random 512 batch | 400k random GeMS-A precursors, 200 batches | 65.3% have no other spectrum within 10 ppm; 31.4% have a unique nominal mass |
| A peak within (precursor − 1.5 Da, precursor + 2 Da] | first 2,048 rows of `gems-rand50k` | 89.4% of spectra |
| GeMS-A precursor range | 400k random rows | median 224, 99th percentile 830.5, maximum 999.5; peak counts median 48, 18% at 100 |
| Partner top-1 in a batch of 512, √-strength binned cosine (0.01 Da, ±1 bin / 1 Da) | 2,048 rows of `gems-rand50k`, precursor-region peaks removed, isotope groups kept together | two 70% views (D style): **.803** / .502; disjoint halves, top 32 each: **.003** / .014; m/z-window crop of one half against the other half: .005 / .010; chance .002 |

- Overlapping views are matched 80% of the time by a hand-built cosine, so their invariance is copying. Disjoint
  halves are at chance: nothing in the input lets one half look up the other. Whatever agreement H reaches is learnt.
- The precursor is the shortcut DINO would find first: its Fourier features down to 5 mDa wavelengths are an
  almost unique, perfectly view-invariant hash, and centring rewards exactly that kind of uniform assignment. It also
  sits in the peak list for 89% of spectra.
- Rows are intensity-sorted in every checked spectrum, so a stable compaction keeps the strongest peaks of a view.

### Views

Built on the GPU from a normal shuffled batch of 512 (not windowed), each spectrum doubled to 1,024 view rows.

| View | Content | Peaks | Teacher | Student |
|---|---|---|---|---|
| Global A, B | Isotope groups (±1.00336 Da, ±5 mDa, chains of three) split 50/50 at random; the strongest 32 peaks of each half | about 21 on average | yes | yes |
| Local a, b | Peaks of half A (or B) inside a random m/z window of width 0.4 × precursor, starting uniformly in [0, 0.6 × precursor]; the strongest 16 | about 9; 2.5% empty | no | yes |

- Every view: precursor replaced by `RESCAN_PRECURSOR` (1,000; every GeMS-A precursor is below it, so all losses stay
  positive); peaks above precursor − 1.5 Da removed (precursor and its isotopes); strengths raised to a per-view power
  γ = exp(U(−.3, .3)) before the encoder renormalises.
- Loss pairs: student A ↔ teacher B, student B ↔ teacher A, student a ↔ teacher B, student b ↔ teacher A. A local
  crop is never scored against the half it came from.
- The window crop is the analogue of a local image crop: one mass region (diagnostic small ions, or the large
  fragments next to small neutral losses) must imply the whole compound's code.
- The peak budgets serve three purposes: they cap the peak-count cue (both halves of a 100-peak spectrum give 32
  peaks), they make views cheap (at most 33 and 17 tokens against about 101 for ELECTRA), and they give static widths
  under `torch.compile`.
- The γ jitter targets the one dense cue the halves still share, the spectrum's dynamic range (noise floor relative to
  the base peak), which tracks instrument and run rather than structure.

### Leak controls: why the precursor is blinded everywhere

| Option | Verdict |
|---|---|
| True precursor in all views | Rejected: a 10 ppm hash identifies 65% of a batch, and DINO's centring makes a uniform hash the ideal solution |
| Precursor jitter | Rejected: nominal mass alone is unique for 31% of a batch, so the jitter needed is several Da, which falsifies every loss feature |
| Precursor in the teacher only | Rejected: the teacher is an EMA of the student, so if the student never sees real precursors the teacher's weights never learn to use them, and its targets on sighted inputs are untrained |
| Mass-conditional centring (centre per precursor bin) | Rejected: removes bin-level mass, not the within-bin ppm hash |
| **Constant precursor (as D) plus removal of the precursor region** | **Chosen.** No input carries the precursor; the token 0 becomes a learnt summary token. The cost is that the loss channel only sees 1,000 − m/z during H, as in D; the fine-tune learns precursor use |

Disjointness already prevents the precursor peak from being shared, but removing the region makes the statement
unconditional: no view ever contains the precursor in any form.

### Loss

- Student and teacher: `SpectrumBackbone` and a `PrototypeHead` (256 → 1,024 → 1,024 → 128, GELU, L2-normalised,
  cosine against 4,096 L2-normalised prototypes, computed in fp32). The teacher is a frozen copy of both, updated by
  EMA after each step.
- Teacher: softmax((logits − centre) / .04) on the global views. The centre is an EMA (momentum .9) of the teacher's
  mean logits over non-empty views.
- Student: log-softmax(logits / .1); cross-entropy against the teacher target of the other half, averaged over
  spectra where both views are non-empty. Global and local terms weigh equally.
- KoLeo on the student's normalised global precursor tokens, separately per half: −mean log(nearest-neighbour
  distance + 1e-6), weight .1. It acts on the exact vector `EmbeddingMemory.encode` normalises, so it spreads the kNN
  query directly even if the head avoids collapse on its own.
- Not used: an iBOT patch loss on masked peak tokens, which would be C (data2vec) with prototype targets.

### Hyperparameters for one pass

| Parameter | Value | Why |
|---|---|---|
| Prototypes K | 4,096 | Enough for compound families at 82k steps; prototype use is measurable within a 1,024-row batch. DINO's 65,536 is for 1.3M images over many epochs |
| Student / teacher temperature | .1 / .04, constant | DINO's defaults; .04 is its stable setting, and a constant avoids recompiling |
| Centre momentum | .9 | DINO default; about 10 batches of memory |
| Teacher EMA | cosine from .996 to 1 over the run | DINO default; 82k steps is close to DINO's 100-epoch ViT-S schedule (125k steps) |
| Peak budgets / window | 32 global, 16 local / 0.4 × precursor | See Views |
| γ jitter | exp(U(−.3, .3)) | Dynamic range scrambled by about ×3 at a 1% floor |
| KoLeo weight | .1 | DINOv2 default |
| Optimiser | as the other objectives: AdamW 4e-4, cosine, 5% warmup, the shared clipping | Comparability |
| Cost [est.] | about 100 student tokens and 66 no-grad teacher tokens per spectrum, against about 101 ELECTRA tokens; about 1.2× ELECTRA, about 70 min per pass | |

### Collapse monitoring

Logged every `LOG_STEPS`. Log K = 8.32.

| Log | Meaning | Healthy | Alarm |
|---|---|---|---|
| `entropy` | Mean entropy of the teacher's per-spectrum target | falls from about 7 to 2-5 | above 7.5 after 5k steps: uniform collapse (the centre wins; the task may be too hard). Below .3: one-prototype collapse |
| `used` | exp(entropy of the batch-mean target): effective prototypes in use, at most about 1,024 | hundreds | below 50 |
| `agreement` | student global top prototype = teacher's top prototype of the other half | climbs slowly from 1/K | above .9 within 2k steps: a shortcut; below .01 with high `entropy`: uniform collapse |
| `koleo` | Spread of the kNN query | falls, then flat | rising steadily: the query collapses behind a healthy head |
| `global`, `local` | The two cross-entropies; `global − entropy` approximates the KL to the target | `local` ≥ `global` | `local` equal to `global` from the start means crops carry as much as halves (window too wide) |

### Expected transfer

- Through the prior: H shapes the normalised precursor token around "what the rest of this spectrum would look
  like", which is a structure-level summary, at the cluster level, with no pressure to separate close relatives.
  Primary readout: novel precision and novel true mass; secondary: stage 2's `val/retrieval` and, optionally, the
  within-32 Spearman CPU check (.151 on novel for today's query).
- Against D: D's positives are near-duplicate rescans with in-window negatives; H's positives are complementary
  halves with no negatives. If H beats D, cluster-level invariance helps the kNN more than instance identity.
- Against F: both predict the unseen half from the query. F's target is raw masses; H's is a code the teacher
  builds. If F wins, the explicit content target is what matters.
- Against donor ELECTRA (+.017 novel precision, no loss on the query): H trains the query; ELECTRA trains peak tokens.
  A level H with a lower `val/retrieval` would argue for combining the two later.

### Risks

| Risk | Reading |
|---|---|
| The disjoint task is too hard, so targets stay near uniform | `entropy` and `agreement` alarms. The hand-built cosine is at chance by design; learnt co-occurrence has to carry it |
| Coarse clusters only (lipids, peptides, glycosides) that the formula head already gives | Level novel precision with a good `agreement`. Larger K would not fix it |
| Instrument or run clustering through cues γ does not reach (mass accuracy, decimal precision) | Not measurable in a shuffled batch; a later CPU check is the prototype purity per run on a windowed slice |
| Set-size shift: views of at most 32 peaks, fine-tune spectra up to 100 | Shared in kind with D's dropout; the fine-tune adapts |
| Blind-precursor mismatch at fine-tune | Shared with D; the precursor token's input embedding is the only part never trained on real values |
| `torch.compile`: the in-place centre update and two view widths | Buffer mutation is supported (as in batch norm); two shapes compile once each |

### Code

`src/enveda_casmi/training/encoder_pretraining.py`. The dispatch calls `f"{objective}_losses"`, so the method is
`dino_losses`. Add `"dino"` to `EncoderPretrainingConfig.objective` in `config.py`. **Not** in `WINDOWED`: views come
from one spectrum, and shuffled batches keep the centre and KoLeo free of one run's chemistry.

```python
import math

DINO_PROTOTYPES = 4096
DINO_HIDDEN = 1024
DINO_BOTTLENECK = 128
DINO_STUDENT_TEMPERATURE = 0.1
DINO_TEACHER_TEMPERATURE = 0.04
DINO_CENTRE_MOMENTUM = 0.9
DINO_TEACHER_START = 0.996
DINO_GLOBAL_PEAKS = 32
DINO_LOCAL_PEAKS = 16
DINO_WINDOW = 0.4
DINO_GAMMA = 0.3
DINO_REGION = 1.5
KOLEO_WEIGHT = 0.1


def isotope_draws(mzs: torch.Tensor) -> torch.Tensor:
    valid = mzs > 0
    gaps = mzs.unsqueeze(2) - mzs.unsqueeze(1)
    lighter = ((gaps - ISOTOPE_SPACING).abs() < ISOTOPE_TOLERANCE) & (
        valid.unsqueeze(1) & valid.unsqueeze(2)
    )
    has = lighter.any(dim=2)
    source = lighter.float().argmax(dim=2)
    draws = torch.rand_like(mzs)
    for _ in range(2):
        draws = torch.where(has, draws.gather(1, source), draws)
    return draws


class PrototypeHead(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, DINO_HIDDEN),
            nn.GELU(),
            nn.Linear(DINO_HIDDEN, DINO_HIDDEN),
            nn.GELU(),
            nn.Linear(DINO_HIDDEN, DINO_BOTTLENECK),
        )
        self.prototypes = nn.Parameter(torch.randn(DINO_PROTOTYPES, DINO_BOTTLENECK))

    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        points = self.layers(queries)
        with torch.autocast(points.device.type, enabled=False):
            return F.normalize(points.float(), dim=-1) @ F.normalize(
                self.prototypes.float(), dim=-1
            ).T


# EncoderPretrainingModule.__init__
        if self.objective == "dino":
            self.projector = PrototypeHead(dim)
            self.teacher = copy.deepcopy(self.backbone).requires_grad_(False)
            self.teacher_projector = copy.deepcopy(self.projector).requires_grad_(False)
            self.register_buffer("centre", torch.zeros(DINO_PROTOTYPES))


# EncoderPretrainingModule methods
    def dino_view(
        self, batch: dict, keep: torch.Tensor, budget: int
    ) -> tuple[dict, torch.Tensor]:
        order = (~keep).float().argsort(dim=1, stable=True)[:, :budget]
        kept = keep.gather(1, order)
        intensities = batch["intensities"]
        strengths = intensities / intensities.amax(dim=1, keepdim=True).clamp(min=1e-9)
        gamma = torch.exp(DINO_GAMMA * (2 * torch.rand_like(strengths[:, :1]) - 1))
        view = dict(batch)
        view["precursors"] = torch.full_like(batch["precursors"], RESCAN_PRECURSOR)
        view["mzs"] = batch["mzs"].gather(1, order).masked_fill(~kept, 0.0)
        view["intensities"] = (strengths.gather(1, order) ** gamma).masked_fill(
            ~kept, 0.0
        )
        return view, kept.any(dim=1)

    def dino_losses(self, batch: dict) -> dict:
        size = len(batch["precursors"])
        doubled = {key: torch.cat([value, value]) for key, value in batch.items()}
        mzs = doubled["mzs"]
        precursors = doubled["precursors"].unsqueeze(1)
        draws = isotope_draws(batch["mzs"])
        halves = torch.cat([draws < 0.5, draws >= 0.5])
        allowed = halves & (mzs > 0) & (mzs < precursors - DINO_REGION)
        starts = torch.rand_like(precursors) * (1 - DINO_WINDOW) * precursors
        window = (mzs >= starts) & (mzs < starts + DINO_WINDOW * precursors)
        wholes, whole_rows = self.dino_view(doubled, allowed, DINO_GLOBAL_PEAKS)
        crops, crop_rows = self.dino_view(doubled, allowed & window, DINO_LOCAL_PEAKS)
        present = whole_rows.float()
        with torch.no_grad():
            _, _, _, anchors = self.teacher.backbone_tokens(wholes)
            logits = self.teacher_projector(anchors)
            targets = torch.softmax(
                (logits - self.centre) / DINO_TEACHER_TEMPERATURE, dim=-1
            )
            share = present.unsqueeze(1) / present.sum().clamp(min=1)
            self.centre.lerp_((logits * share).sum(0), 1 - DINO_CENTRE_MOMENTUM)
            entropy = masked_mean(
                -(targets * targets.clamp(min=1e-12).log()).sum(-1), present
            )
            usage = (targets * share).sum(0)
            used = torch.exp(-(usage * usage.clamp(min=1e-12).log()).sum())
            targets = targets.roll(size, dims=0)
            paired = whole_rows.roll(size, dims=0)
        _, _, _, queries = self.backbone.backbone_tokens(wholes)
        _, _, _, glimpses = self.backbone.backbone_tokens(crops)
        scores = self.projector(queries) / DINO_STUDENT_TEMPERATURE
        glances = self.projector(glimpses) / DINO_STUDENT_TEMPERATURE
        terms = [
            masked_mean(
                -(targets * torch.log_softmax(values, dim=-1)).sum(-1),
                (rows & paired).float(),
            )
            for values, rows in ((scores, whole_rows), (glances, crop_rows))
        ]
        with torch.autocast(queries.device.type, enabled=False):
            points = F.normalize(queries.float(), dim=-1).view(2, size, -1)
            halved = whole_rows.view(2, size)
            similar = points @ points.transpose(1, 2)
            itself = torch.eye(size, dtype=torch.bool, device=similar.device)
            similar = similar.masked_fill(itself | ~halved.unsqueeze(1), -1.0)
            distance = (2 - 2 * similar.amax(dim=2)).clamp(min=0).sqrt()
            koleo = masked_mean(-torch.log(distance + 1e-6), halved.float())
        agreement = masked_mean(
            (scores.argmax(-1) == targets.argmax(-1)).float(),
            (whole_rows & paired).float(),
        )
        return {
            "loss": (terms[0] + terms[1]) / 2 + KOLEO_WEIGHT * koleo,
            "global": terms[0],
            "local": terms[1],
            "entropy": entropy,
            "used": used,
            "agreement": agreement,
            "koleo": koleo,
        }

    @torch.no_grad()
    def on_train_batch_end(self, outputs, batch: dict, batch_index: int) -> None:
        if self.objective == "latent":
            torch._foreach_lerp_(
                list(self.teacher.parameters()),
                list(self.backbone.parameters()),
                1 - TEACHER_DECAY,
            )
        if self.objective == "dino":
            progress = self.global_step / self.trainer.estimated_stepping_batches
            rate = (1 - DINO_TEACHER_START) * (1 + math.cos(math.pi * progress)) / 2
            torch._foreach_lerp_(
                [*self.teacher.parameters(), *self.teacher_projector.parameters()],
                [*self.backbone.parameters(), *self.projector.parameters()],
                rate,
            )
```

Queue lines (`outputs/experiments/encoder-screen/jobs.txt`):

```text
pre-dino||--paths.gems data/prepared/gems-a --encoder-pretraining.objective dino|scripts.pipeline.pretrain_encoder
encoder-screen-pre-dino||--trainer.encoder-only --validation.molecules 2048 --paths.encoder-weights outputs/training/pre-dino/encoder.pt
```

### Considered and not chosen

| Idea | Why not |
|---|---|
| Overlapping random subsets, peak dropout, ppm jitter as the views | A hand-built cosine matches two 70% views 80% of the time: copying. ppm jitter is moot once views share no peak |
| Same-run rescans as views | Near-duplicates (D's 87.5% for a random encoder), and windowed batches bias the centre and KoLeo towards one run |
| iBOT masked-peak loss | C with prototype targets; H stays a query-only objective |
| Strongest peaks as the global view, weak peaks as the local view | The weak tail is mostly noise in GeMS; random halves balance strength in expectation |
| A neutral-loss mirror view (peaks at precursor − m/z) | An input the encoder never sees at fine-tune |
| Teacher temperature warm-up (.04 → .07), last-layer freezing | One more schedule for a single pass; normalised prototypes already stabilise the last layer |

### Reproduction

Two numpy scripts under `OMP_NUM_THREADS=4 nice -n 19`, under a minute each, not kept. Precursor statistics:
400,000 random rows (seed 0) of `data/prepared/gems-a/{precursors,counts}.npy`, 200 random batches of 512. View
matching: the first 2,048 rows of `data/prepared/gems-rand50k/{mzs,intensities,precursors}.npy`, seed 0, isotope draws
as in `isotope_draws`, √-strength vectors binned at 0.01 Da (query side spread ±1 bin) or 1 Da, top-1 within each
block of 512.
