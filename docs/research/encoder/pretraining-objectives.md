# Encoder pretraining objectives: what transfers, and how to choose cheaply

**Status, 2026-11-14.** Decided 2026-11-08: encoder pretraining on GeMS, chosen by transfer to fine-tuning. Built as
stage 1 (replaced-peak ELECTRA on GeMS-A; [run log](../../validation/runs/encoder-pretraining.md),
[closed ideas](../../backlog/closed-ideas.md#encoder)).

Research of 2026-11-06 from the encoder code, the fine-tune `metrics.csv` files, the
[benchmark review](../evaluation/benchmark-review.md), [External spectra](../external-spectra.md) and the papers
linked below. The GeMS files were not opened (`h5py` is not a dependency). Tags: [source] = read in the paper or
page, [memory] = from well-known papers and not re-fetched, [inference] = reasoning, [est.] = estimate.

## Short answer

- No published MS/MS work compares self-supervised objectives by fine-tuned fingerprint transfer. The evidence is thin:
  DreaMS (masked peaks plus retention order) is the only spectrum encoder with ablations, and they score embedding
  quality, not fine-tuned fingerprints.
- The general SSL literature gives three lessons that fit us. Masked prediction (MAE, data2vec) transfers best under
  full fine-tuning. Linear and frozen probes misrank methods. Pretraining gains shrink when labelled data is plentiful
  and the labelled set is larger than the unlabelled one.
- That last point matters here. We train on about 2.5M labelled spectra (`model.memory_rows` 2,539,608), five times
  the 500k GeMS slice. Expect small effects at 500k. A task should win at 500k first; the 5M slice decides whether
  pretraining is worth having at all.
- **Shortlist** (one masking pipeline, three targets):
  1. Masked peak m/z, DreaMS style.
  2. Masked latent prediction with an EMA teacher, data2vec style.
  3. Fake-peak detection with shortcut controls (the current plan).
- **Protocol:**
  - Pretrain each candidate on the 500k slice.
  - Read it with an **encoder-only 5-epoch fine-tune** (no decoder, no generation; fold 0 fully held out) against a
    random-init control with two seeds.
  - The readouts are validation fingerprint loss and bit precision.
  - Add a 10%-label run as a sensitivity readout.
  - Only the winner goes to the real 5-epoch pipeline fine-tune, with two seeds.
  - Total about 3 h of GPU for the screen [est.].

## 1. Literature

### MS/MS spectrum encoders

| Work | Objective | Needs | Transfer evidence (numbers) |
|---|---|---|---|
| **DreaMS** (Bushuiev et al., Nat. Biotechnol. 2025; [PMC13090125](https://pmc.ncbi.nlm.nih.gov/articles/PMC13090125/)) [source] | 30% of peaks masked, sampled by intensity; m/z only (intensity kept); **classification** over 20,000 bins of 0.05 Da (0-1,000), focal loss γ=5; plus retention order of two spectra from the same LC-MS run; loss .8·mass + .2·order; 20% of spectra shifted by U(0,50) Da | Unlabelled spectra; run identity and RT for order | Ablations reported in words only: classification instead of regression is "critical"; retention order and the masking strategy "contribute ... not as impactful"; 60 peaks > 30; **data quality > scale** (GeMS-A10 best; A1000, A and B worse). Fine-tuned fingerprints on the MIST PubChem benchmark: top-1 retrieval 32.7% against MIST 29.4% and an FFN 17.3%, but fingerprint **cosine .646 against MIST .695**. No pretrained-vs-scratch fingerprint ablation is in the text. 116M parameters, 48 h on 8 A100 |
| **SpecBridge** ([arXiv 2601.17204](https://arxiv.org/html/2601.17204v2), Table 3, Spectraverse) [source] | Downstream alignment to a frozen molecule encoder; encoder from DreaMS or random | Labels | Pretrained and partly fine-tuned R@1 36.6 against 31.3 frozen and **24.3 random init** (alignment loss). With a contrastive loss, random init 30.8 against pretrained 30.4. The pretraining gain depends on the downstream loss and is confounded with the training schedule |
| **LSM-MS2** ([arXiv 2510.26715](https://arxiv.org/html/2510.26715v1)) [source] | Unstated ("maximize separation in spectral space"); a separate LSM1-MS2 is described secondhand as masked-peak | Millions of spectra, proprietary | MassSpecGym spectral retrieval top-1 .739 against DreaMS .726 and cosine .725. Retrieval only; no fingerprints, no ablation |
| **PRISM** (Enveda, 1.2B spectra) [secondary source, unverified] | "Masked peak modelling", about 20% of peak masses masked | Unlabelled | No public transfer numbers |
| CLERMS (Anal. Chem. 2023), MSBERT (Anal. Chem. 2024), SpecEmbedding (2025) [source: abstracts only] | Contrastive (InfoNCE) on spectra, MSBERT with masking too | **Same-compound pairs or structure similarity, so labels** | Report better library search and clustering than Spec2Vec and MS2DeepScore. No fingerprint transfer |
| Spec2Vec / MS2DeepScore [memory] | Word2vec on peaks and losses (unsupervised); a Siamese network on Tanimoto (supervised) | Spec2Vec none; MS2DeepScore labels | Similarity scoring only. Spec2Vec is the only label-free one, and it is a co-occurrence model, not an encoder pretraining |
| MassSpecGym baselines [memory] | DreaMS embeddings and MIST (fingerprint Tanimoto .433, repository note) | — | No SSL ablation; the MIST and DeepSets gaps come from architecture and formula annotation |
| De Waele et al. ([arXiv 2602.16507](https://arxiv.org/html/2602.16507v1)) [source] | Losses for fingerprint prediction | Labels | Fingerprint accuracy and retrieval **trade off across losses**: IoU loss Tanimoto 19.4 / HR@1 5.6; BCE 16.8 / 10.1; contrastive 7.9 / 12.3. This holds when the loss changes; with the loss fixed, a better encoder should move both [inference] |
| Proteomics: InstaNovo-FM ([bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.09.03.747733v2)) [source: abstract] | Physics-aware masked reconstruction over 1.6B spectra | Unlabelled | No ablation in the abstract |

Takeaway [inference]: in MS, every objective with any evidence is masked peak prediction, and its value was shown on
embeddings and retrieval, at 50-500× our parameter count and 50× our 500k slice. Retention order is a weak add-on.
Contrastive spectrum methods mostly need same-compound labels.

### General sequence and set SSL [memory unless linked]

| Family | Transfer under full fine-tune | Under a frozen or linear probe | Needs | Note for us |
|---|---|---|---|---|
| Masked reconstruction (BERT MLM, MAE) | Strong: MAE ViT-L fine-tune 85.9 against MoCo v3 84.1 | Weak: MAE linear is below contrastive methods; tuning only the last block raises ViT-L from 73.5 to 81.0 | Masking; a tokenised or binned target | **Frozen probes misrank MAE-type objectives**: MAE's authors find linear-probe and fine-tune results "largely uncorrelated" |
| Masked latent prediction (data2vec, I-JEPA) | data2vec ViT-B fine-tune 84.2 against MAE 83.6; data2vec 2.0 matches MAE at about 16× less pretraining | Better than MAE (I-JEPA) | EMA teacher, masking, no augmentations, no tokeniser | Fits continuous m/z without binning; collapse and EMA tuning are the risks |
| Replaced-token detection (ELECTRA) | ELECTRA-Small GLUE 79.9 against BERT-Small 75.1 at equal size; the gain is largest for small models. Ablation: ELECTRA 85.0, all-token MLM 84.3, BERT 82.2, so most of the gain is a loss on every token | — | A generator 1/4-1/2 the discriminator's size. A **unigram (non-contextual) generator was clearly worse** | Our planned "peaks from other spectra" are a unigram-style generator: fakes are easy, so the signal is weaker |
| Contrastive and self-distillation (SimCLR, BYOL, DINO) | Good when the augmentations encode the right invariances | Best linear probes | **Augmentations** (or natural positive pairs) | Spectrum augmentations either barely change a spectrum (peak dropout, intensity noise) or break chemistry (m/z shift). A random GeMS A1 slice has no natural positives (see 2.4) |
| Multi-task SSL | Usually small and additive, sometimes negative | — | Several heads | The repository prefers one clean objective (replace over add) |
| Self-training / noisy student | Zoph et al. 2020: self-training +1.3 to +3.4 AP on COCO, including regimes where ImageNet pretraining **hurt** | — | A labelled teacher | Not SSL, but the family that keeps helping when labels are plentiful; see 2.7 |

## 2. Candidate tasks for our encoder and GeMS

Common setup for every task [inference]:
- Run GeMS spectra through `clean_peaks` (top 100, below precursor + 2 Da).
- Context: collision energy as available, timsTOF 0, adduct `OTHER_ADDUCT`.
- **Weights carried into the fine-tune:** `peaks.*` (inputs, signals, pair bias, 3 layers, norm) and `context`.
- **Kept fresh:** the `adduct` embedding (only `OTHER_ADDUCT` is seen, so negative adducts get no pretraining),
  `mixing` (multi-spectrum, GeMS is single spectra), `norm`, `BitPredictor`, the memory, the formula and rank heads,
  and the decoder.
- Pretext heads are discarded. The precursor token (index 0) is never masked or faked, since it is known at test time.

| # | Task | Expected transfer | Implementation cost | Main risks and shortcuts | Fit |
|---|---|---|---|---|---|
| 2.1 | **Masked peak m/z (DreaMS style)**: mask 30% of peaks by intensity, predict m/z as a 0.05 Da bin plus an in-bin residual (keeps the mass defect our Fourier features rely on) | Medium; the only objective with MS evidence | About 80 lines: masking, an m/z head on masked tokens, focal or CE loss | (a) **Leak through the pair bias and the loss channel**: `pair_bias` sees \|m/z_i − m/z_j\| and `encode_mz(losses)` sees precursor − m/z, so a masked peak must have its m/z, loss and difference rows replaced by a learned mask code. (b) Isotope partners (+1.0034) make a masked peak trivial, so mask isotope pairs together. (c) Bins discard sub-0.05 Da information unless the residual is kept | Whole `peaks` module |
| 2.2 | **Masked latent prediction (data2vec)**: EMA teacher sees the full spectrum; student sees masked peaks and regresses the teacher's averaged top-layer token states at masked positions | Medium to high in the general literature under fine-tune; untested in MS | 2.1's masking plus an EMA copy and a small predictor; about +40 lines over 2.1; about 1.5× the compute | Collapse (watch target variance); EMA schedule; the same leak rules as 2.1 | Whole `peaks` module |
| 2.3 | **Fake-peak detection (ELECTRA style, current plan)**: insert k fakes, classify every peak | Low to medium: weak with a unigram generator, though the small model is where ELECTRA shines | About 60 lines | Many trivial cues: fakes above the precursor; mass defect inconsistent with the precursor (donor chemistry, arbitrary shifts); intensity distribution; **no isotope partner**; peak count changes; decimal precision per instrument. Controls: donors within ±50 Da precursor, fakes below the precursor, intensity rank-matched, integer-Da shifts only (or none), sometimes with an isotope partner, equal peak count (replace instead of insert). **Shortcut test**: detection accuracy above 95% in the first epoch means it learned a cue, not chemistry | Whole `peaks` module |
| 2.4 | Contrastive between augmented views (peak dropout, intensity jitter, ppm jitter) | Low for bits; might help the kNN query | About 60 lines | Weak augmentations give a trivial task, strong ones break chemistry. **Same-precursor pairs** within a run are probably absent: the slices are GeMS-**A1**, and in DreaMS naming the suffix caps spectra per LSH cluster, so near-duplicates are clustered away [inference] | `peaks`, plus a projection head that is discarded |
| 2.5 | Retention order within a run | Low; DreaMS calls it "not as impactful" | About 50 lines plus run-pair sampling | **Pair supply**: 50k spectra from about 20k runs means few same-run pairs; 500k from a 42M-spectrum pool is also sparse [inference; count runs before deciding]. RT gradients differ by method, but order within a run is valid | `peaks`, plus a pooled order head |
| 2.6 | Precursor m/z prediction from fragments | Low | About 30 lines | Trivial cues: the unfragmented precursor peak and isotopes sit below precursor + 2 Da. The loss channel and the precursor token must be removed, which changes the architecture between pretraining and fine-tune | Partial |
| 2.7 | **Self-training (pseudo-labels)** (not SSL): run the fine-tuned encoder (with the kNN prior) on GeMS, then pretrain on or mix in soft fingerprint and formula targets | **Highest prior** [inference]: aligned with the target, and the family that still helps with plentiful labels | About 40 lines plus one inference pass (minutes) | Confirmation bias (teacher bit precision about .45); off-domain GeMS chemistry (peptides, lipids, contaminants). A noisy student needs noise (dropout is 0 here) | Whole encoder, including heads |

Not recommended: 2.4, 2.5 and 2.6. Their transfer is low or their pairs are not available in the A1 slices. Revisit 2.5
only if the run count shows dense runs.

## 3. Comparing tasks cheaply and reliably

### Why not the obvious readouts

- **Short pipeline fine-tunes overstate head starts.** Encoder changes lead early and converge later. At epoch 0, the
  encoder variants massdefect, dense and subformula had bit precision .397-.405, against .386-.388 for decoder-only
  variants. At epoch 4, massdefect is .4493 against .4492-.4505, and subformula "gave nothing". A pretrained encoder
  will look good after one epoch by construction, so read at convergence.
- **Frozen probes misrank masked objectives** (MAE). Use them for diagnosis only.
- **The full pipeline's encoder metrics are steady but use 512 molecules plus generation.** Validation fingerprint
  loss at epoch 4 is .0272-.0277, and bit precision .4473-.4505 across decoder-only variants (SD about .0013
  [est.]). Formula top-1 swings about ±.01 and MRR about ±.015, so neither can rank encoders.
- **Zero-shot embedding checks did not transfer for the decoder** (benchmark review). Use them only as sanity checks.

### Proposed protocol

1. **Pretraining.** Use the 500k slice. Convert the HDF5 once to the repository's peak format: run names, RT and
   peaks, never loading all peaks into Python at once. Use the same steps for every candidate, about 10 passes
   (5M spectrum views).
   - Log the pretext accuracy curve. A plateau near 100% within the first pass flags a shortcut.
   - Cost [est.]: about 1.7 GFLOP per spectrum forward plus backward for the 2.4M-parameter encoder with pair bias,
     so roughly 1-3 min per pass plus loading; **15-30 min per candidate** (data2vec about 1.5×).
2. **Readout: an encoder-only fine-tune.**
   - A new ad hoc script. It reuses `MoleculeModule.losses` without `graph_losses` (fingerprint, isomer, folds,
     formula and rank only) and skips generation.
   - The same 5-epoch schedule, learning rate, warmup and kNN memory as the real fine-tune.
   - **Hold out all of fold 0** from the validation libraries, which is legitimate here because no generation is
     needed. That is tens of thousands of pseudo-molecules instead of 512, which removes most molecule noise.
   - Primary readout: validation fingerprint BCE ↓ and bit precision@64 ↑ at epochs 3-4. Also log bit precision from
     the head alone (without the kNN prior logit), which is more sensitive to the encoder. Formula top-1 ↑ is
     secondary.
   - Cost [est.]: no decoder (whose 120 ms step dominates) and no generation, so about 1-2 min per epoch plus a 90 s
     memory refresh: **10-15 min per run**.
3. **Sensitivity arm.** The same probe on 10% of the training structures, about 3-5 min [est.]. Pretraining effects
   are larger with few labels, so this separates tasks quickly. Treat it as a tiebreaker only, because a ranking at
   low labels need not hold at full labels.
4. **Controls and noise.**
   - Random init with **two seeds** sets the noise band. Expected seed SD of bit precision is about .001-.002 on the
     whole-fold validation [est.].
   - Adopt a task only if it beats random init by at least .005 bit precision (or about 1% relative fingerprint
     BCE) at epochs 3-4. Confirm it with a second fine-tune seed.
   - The diagnostic frozen probe (`BitPredictor` only, 1 epoch, about 3 min) is optional.
5. **Gate.**
   - The winner gets the real 5-epoch pipeline fine-tune, two seeds against the incumbent: about 80 min.
   - If its MRR gap is within ±.015, the encoder metrics decide: adopt only if fingerprint BCE and bit precision
     improved, not just held level.
   - Then repeat pretraining on the 5M slice. The decoder lesson that only scale carried predicts that this is
     where any gain appears.
6. **Budget.**
   - 3 candidates × (pretraining 15-30 min + probe 12 min + 10% probe 4 min) + 2 control seeds × 16 min:
     **about 2.5-3 h of GPU** [est.].
   - The decoder-free probe can run on Kaggle or locally only when the GPU is idle (never alongside training).

### Recommended shortlist

1. **Masked peak m/z with leak-proof masking (2.1).** The only objective with MS evidence. It shares its masking code
   with 2.2.
2. **Masked latent prediction (2.2).** The best general prior under fine-tuning, and no binning. Comparing it with 2.1
   isolates the target, since the masking is shared.
3. **Fake-peak detection with the shortcut controls (2.3).** The current plan. Keep it as the third arm only with
   replace-not-insert fakes and the shortcut test; otherwise drop it.

If none beats random init at 500k, run **self-training (2.7)** before scaling SSL to 5M. It is the
option most aligned with the target, and SSL objectives have little room when the labelled set is five times the
unlabelled slice.

## Open checks (cheap, before building)

- Count runs and spectra per run in the 500k slice (`uv run --with h5py`, metadata columns only). This decides
  whether 2.5 is viable.
- Confirm the GeMS A1 definition (one spectrum per LSH cluster) in the GeMS construction tutorial.
- Whether GeMS rows carry collision energy; if not, the energy context is a constant during pretraining.
