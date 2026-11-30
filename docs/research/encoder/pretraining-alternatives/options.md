# Pretraining alternatives: the options in detail

The five options ranked in the [survey](survey.md#ranked-options), each in detail, and what is not recommended.

## 3. Options in detail

### Option 1: noisy-student distillation on GeMS-A

**What it learns.** On 42M unlabelled spectra, the student learns the teacher's structure-aware retrieval space
(the query) and the teacher's prior-informed fingerprint (the readout), under input noise. Option 1 is the only
option that puts the supervised task's own targets on GeMS chemistry: plant, microbial and human extracts from
MassIVE, which is closer to the hidden test than our libraries.

**Why it should transfer to novel bits.** The query target is exactly the space the kNN prior ranks in. Noise forces
the student to recover the teacher's query from partial peaks, which denoises the query, the failure
[Screen round 3](../screen-round-3.md) identified. `ft-nopair-warm` already showed that a stage-2-trained encoder as the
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
different heteroatom set ([Novel signal](../novel-signal.md#2-retrieval-the-close-relative-is-fetched-but-under-weighted)).

**Why it should transfer.** It targets the query directly with an absolute target. Stage 2's retrieval loss only
re-ranks 256 fetched training spectra and never sees non-training structures. As a by-product, the fingerprint MLP
is a ready key encoder for the deferred structure-keyed memory
([Retrieval training](../retrieval-training.md#4-structure-keyed-cross-modal-memory)), which would avoid `fpkey`'s cold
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
  validation queries, against nopair's .16 on novel S. Use the [Novel signal](../novel-signal.md#reproduction) scripts
  on the new checkpoint. Skip the screen if it is not above .25.

**Files.**
- A new `SpectrumStructureModule` in `encoder_pretraining.py`, about 110 lines.
- An isomer index builder in `scripts/pipeline/`, about 50 lines; register it in the scripts index.
- A pretraining entry point reusing the fine-tune datamodule, about 10 lines.
- Total about 170 lines.

**How to read.**
- Encoder-only screen against nopair and the ELECTRA result.
- Primary: novel S precision and complete, with the [Screen round 2](../screen-round-2.md#chosen-experiments-ranked)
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
([closed ideas](../../../backlog/closed-ideas.md#encoder)). A level result is the expected outcome; it is a probe,
not a bet.

**Rules.** DreaMS and GeMS are MIT.

### Option 5: Multiplex Synthesis Library as a supervised stage 1.5

**What it learns.** Fingerprints, formulas and retrieval on 77k structures we have never seen: esters and amides of
bile acids, fatty acids, amino acids, phenolic acids and catechins
([External spectra](../../external-spectra.md#multiplex-synthesis-library)).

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
| BYOL, DINO or SimCLR with same-feature positives | 67% of GeMS-A spectra have a rescan partner within 10 ppm and 30 s, but these are near-duplicates, so invariance would be trivial. Round 3's pre-check found per-spectrum diversity is signal: mean queries and centroid keys lowered novel S precision by .015 to .019. Within-spectrum disjoint views avoid the near-duplicate problem: [objective H](objective-h-dino.md#objective-h-dino-style-self-distillation) |
| Simulated spectra (CFM-ID, MassFormer, ICEBERG, NEIMS, RASSP, CSU-MS2's corpus) | The open simulators are trained on NIST or METLIN-derived data [memory for CFM-ID's training sets], so they are banned derivatives. Training our own simulator on the folds is a project of its own, and SpecTUS's evidence is for EI-MS. Revisit only with a simulator trained on our data |
| The decoder's bit embedding as a target space | Within-32 Spearman .43, below a random projection (section 1.3) |
| Running DreaMS over all of GeMS-A for teacher embeddings | About 5-10 GPU hours [est.] for an SSL teacher, when option 4 tests the same idea free on the stored slices |
| Multi-task sums (ELECTRA + distillation + contrastive) | Stacking before any single winner; combine only proven winners |
| A deterministic formula oracle per peak (element sets from mass decomposition) | `formbias` was level, and the formula head already trains composition. Decompositions are ambiguous above about 300 Da |
