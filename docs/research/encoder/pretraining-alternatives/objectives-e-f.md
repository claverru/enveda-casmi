# Overnight objectives E and F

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
- Positional isomers share fragments and differ in intensities. The bits [Novel signal](../novel-signal.md#4-which-bits-are-recoverable-and-which-are-hopeless)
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
