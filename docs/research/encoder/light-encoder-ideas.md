# Light spectrum encoder: research and ranked ideas

**Status, 2026-11-08.** Ideas 1 and 2 were adopted in `massprior-e5`, 4 in `massdefect-e5` and 8 in `unfold-e5`
([Encoder night](../../validation/runs/encoder-night.md)); the fold heads went with the rankless encoder on
2026-11-07. Idea 3 failed (`gate-e5`), 5 was level (`subformula-e5`) and 6 was overtaken by the trained retrieval of
the [rankless night](../../validation/runs/rankless-night.md). Ideas 7 (under formula scoring), 10 and the peak cap are in the
[backlog](../../backlog/untried-ideas.md); idea 9 is closed: GLACIER spectra in the kNN memory lowered novel bit
recall ([closed ideas](../../backlog/closed-ideas.md#retrieval-and-ranking)).

Date 2026-11-03. Scope: the light encoder (`modeling/peaks.py`, `encoder.py`, `bits.py`, `memory.py`) and its
fingerprint and formula outputs. Measurements were made on `pretrained-e5` (`last.ckpt`) and the 503 fold-0
validation molecules, unless stated otherwise. Literature numbers were read from the papers by a research agent,
and the de Waele loss table was rechecked; anything marked UNVERIFIED could not be read. The measurement scripts
were in that session's scratchpad.

Labels: **[measured]** run here; **[source]** a number from a paper, with a link; **[estimate]** my judgement.

## What the measurements show first

| Probe on `pretrained-e5`, 503 molecules | Top-64 bit precision ↑ | Fingerprint BCE ↓ |
|---|---|---|
| Head + kNN prior (current; reproduces the logged .415 and .0305) | .4145 | .0305 |
| kNN prior alone | .4133 | .0360 |
| Learned head alone (residual logits) | .2273 | (uncalibrated) |
| Relatives (nearest training Tanimoto ≥ .7, 289) / novel (214) | .491 / .312 | |
| Prior alone, novel molecules | .304 | |
| First spectrum only / mean over spectra (279 multi-spectrum molecules) | .382 / .411 | |

- **The fingerprint is almost entirely the kNN prior.** The encoder's own head adds 0.1 points overall and 0.8 on
  novel molecules. Novel molecules sit 18 points below relatives, and Class 3 test molecules will be novel.
- **Formula ranking ignores the precursor mass error.** All candidates within 10 ppm are scored only by the
  Gaussian head and the kNN votes (`ranked_formulas`).
- **Fixing the formula does not yet raise recovery.** On GPU, with 16 samples and two seeds, the fix from idea 1
  raised formula top-1 from 80.9% to 87.5%. Found stayed level: 7.6% and 7.4% before, 7.4% and 7.0% after. MRR
  stayed level too: .052 and .048 before, .054 and .048 after. Fingerprint quality is therefore the encoder lever
  that matters for the decoder, which matches the FRIGID oracle (57.7% found with true bits).

## Ranked ideas (expected gain per cost)

### 1. Add a precursor mass-error term to formula ranking

- **Change:** subtract `0.5 * (ppm / σ)²` from each candidate's score in `ranked_formulas`, with σ ≈ 2 ppm. This is
  inference only and about five lines.
- **Evidence [measured]:** formula top-1 and top-5, by σ:

  | σ | Top-1 ↑ | Top-5 ↑ | Novel top-1 ↑ | `enveda-np-examples` top-1 ↑ (59) | gnps top-1 ↑ |
  |---|---|---|---|---|---|
  | none | 81.1% | 93.2% | 75.1% | 79.7% | 83.7% |
  | 1.5 | 88.9% | 94.8% | 86.6% | 86.4% | 92.2% |
  | 2 | 87.3% | 94.8% | 84.8% | 86.4% | 89.9% |
  | 3 | 85.9% | 94.6% | 82.0% | 84.7% | 87.2% |

  - Without the kNN votes, top-1 goes from 75.9% to 87.7% at σ = 1.5. The votes add only 1.2 points once the mass
    term is in.
  - Negative mode goes from .77 to .82 at σ = 3, positive from .82 to .87.
  - GPU generation (above): formula top-1 +6.6 points, found and MRR level within seed noise.
- **Fit:** both ion modes and all adducts, since it works on neutral mass after `mass_corrections`.
  - Measured |ppm| of the true formula, median and p90: `enveda-np-examples` .79 and 2.1, gnps .93 and 2.6,
    riken .41 and 4.8.
  - massbank and mona sit at .19-.22, because their precursors look computed. That flatters σ = 1.5 there, so use
    σ = 2 for timsTOF.
  - The raw `precursor_error_ppm` column for `enveda-180` has median .98 and p90 2.8 ppm.
- **Cost:** minutes; no training, no inference time.
- **Licence:** own code.
- **Risk:** low. If hidden-test precursors carry a systematic offset, a tight σ costs recall, so keep the 10 ppm
  window and σ = 2-3.
- **Worth:** it gives later formula draws, FRIGID drafts and ranking the right formula for free.

### 2. Sharpen the kNN prior

- **Change:** `SHARPNESS` 20 → 40 in `data/neighbours.py`, which also drives the formula votes. Alternatively make
  it a learned temperature.
- **Evidence [measured]:** top-64 precision .4145 → .4204 and BCE .0305 → .0302 at k = 32.
  - 80 gives .4179; 160 overflows to NaN in `exp`.
  - k = 16 and 8 are worse: .4180 and .4136 at sharpness 40.
  - Scaling the prior by 1.25-2 adds at most .001, and scaling the head does nothing.
- **Fit:** no data change.
- **Cost:** one constant.
- **Risk:** low. A retrain may move the optimum.
- **Note:** a learned temperature needs a gradient path through the prior. That is cheap, since `found` and
  `scores` are already computed.

### 3. Train the head to stand alone: prior dropout plus a confidence gate

- **Change:** while training, replace the kNN prior with the marginal for about 30-50% of molecules, so the head
  learns a full predictor rather than a residual.
  - At inference, mix head and prior with a small learned gate.
  - The gate reads retrieval confidence: top neighbour score, score spread, and neighbour fingerprint agreement.
- **Evidence:**
  - [measured] The head alone ranks bits at .227, against .413 for the prior. On novel molecules the head adds
    only .304 → .312, where neighbours are least useful.
  - [measured] The bundle ablation in the autoresearch log (`light-v2-e5`) gave precision 55.7% with the prior and
    38.3% without, so the same pattern held before.
  - No paper tests this exact mix. [estimate] Retrieval-augmented heads usually lose the non-retrieval path
    unless it is trained alone some of the time.
- **Fit:** in `BitPredictor.logits` and `neighbour_prior`, about 20 lines. The memory still updates from every
  spectrum.
- **Cost:** a 5-epoch run, with no change to inference time.
- **Risk:** medium. Relatives may drop slightly. Judge it on novel-molecule precision and the t=20 cliff.
- **Expected gain [estimate]:** +2-5 points of precision on novel molecules, where Class 3 lives.

### 4. Exact mass-defect frequencies in `encode_mz`

- **Change:** replace the 32 log-spaced wavelengths (0.001-2000 Da, ratio 1.6) with two banks, as DreaMS does:
  - integer periods 1 to about 1000 Da;
  - fractional periods from about 5e-3 to 1 Da, including exactly 1, 1/2 and 1/3.

  Below 5 mDa the phase is mostly timsTOF noise: 3 ppm at 300 Da is 0.9 mDa. The neutral-loss and pair-difference
  encodings use the same grid.
- **Evidence:**
  - [measured] None of our wavelengths is 1 Da; the nearest are .70 and 1.12. Mass defect (sin/cos 2π·m for m in
    50-1200) is therefore not linearly decodable from our 64 features (MSE .50, chance level).
  - [measured] A 2-layer MLP recovers it to MSE .0005, about 3.5 mDa of phase. Adding one period-1 pair makes it
    exact and linear.
  - [source] DreaMS uses 6,000 fixed frequencies (1,000 integer-part, 5,000 fractional, 1e-4 to 1). Its ablation
    favours mass-tolerant fixed Fourier features over log-spaced sinusoids; the bar values are UNVERIFIED.
    [Nat Biotech 2025, PMC13090125](https://pmc.ncbi.nlm.nih.gov/articles/PMC13090125/),
    [code, MIT](https://github.com/pluskal-lab/DreaMS).
  - [source] On MassSpecGym, DeepSets with Fourier features reaches hit@1 5.24 against 1.47 without
    ([arXiv 2410.23326](https://arxiv.org/abs/2410.23326), Table 5).
- **Fit:** `peaks.py` only. The input width can stay at 128 or grow to about 512 at negligible cost.
- **Cost:** a 5-epoch run.
- **Risk:** low.
- **Expected gain [estimate]:** small to moderate, +0.5-2 points of precision. It matters most for heteroatom-rich
  fragments, where 1-3 mDa separates CH4 from O or NH2 from O.

### 5. Subformula-annotated peak tokens, as in MIST

- **Change:** for each peak, add the element-count vector of its best subformula under the formula and its
  complement (neutral loss), with the mass error and a match count, embedded like MIST-CF.
  - Training uses the true formula, swapped for a predicted top-5 candidate in about 20% of molecules.
  - Inference uses the top formula, now right 87-89% of the time (idea 1), or the top 2-3 formulas as separate
    passes.
  - It needs no SIRIUS: enumerate subformulas of the candidate and keep the nearest within 10 ppm, as MIST-CF and
    ms-pred `assign_subformulae.py` (MIT) do.
- **Evidence:**
  - [measured] On `enveda-180` timsTOF, the true formula's subformulas explain 92-93% of top-100 intensity in both
    modes. That covers 56-73% of peaks: 29-44% with exactly one match, 27-30% with two or more at 10 ppm or 2 mDa.
  - [measured] The same figures for validation (public libraries) are 67-85% of intensity and 48-53% single-match
    peaks.
  - [source] On MassSpecGym with formula candidates, MIST (formula-annotated peaks) reaches hit@1 9.57 against 5.09
    for the fingerprint FFN ([arXiv 2410.23326](https://arxiv.org/abs/2410.23326)). MIST's own paper ablates no
    annotation; the agent reports that pairwise-difference attention did not help on NPLIB1 (UNVERIFIED numbers).
    [MIST, code MIT](https://github.com/samgoldman97/mist).
  - [source] DiffMS's MIST encoder pretraining took NPLIB1 top-1 from 4.36% to 8.34%
    ([arXiv 2502.09571](https://arxiv.org/abs/2502.09571), Table 2).
  - [measured, repository] `formula-bits-e5`, the formula as one global input, gave no gain. Per-peak annotation is
    a different signal.
- **Fit:** annotation in `collate` with numpy: subformula masses by outer sums take milliseconds per formula. The
  tokens keep m/z, so it also works for the 7-44% of peaks that stay unexplained, such as adduct-carrying Na or K
  fragments.
- **Cost:** about 150-250 lines and a 5-epoch run. Inference adds about 1 s per 400 molecules on CPU.
- **Risk:** medium.
  - A wrong formula gives wrong annotations, so train with formula noise.
  - Ambiguous peaks need a rule, nearest or all-weighted.
- **Expected gain [estimate]:** the most plausible route to better novel-molecule bits, at a few points of
  precision.

### 6. A contrastive retrieval embedding as the kNN query

- **Change:** query the memory with a projection trained by InfoNCE against the fingerprints of same-formula
  rivals, which the rank loss already samples, instead of the detached precursor token, whose only shaping comes
  from the residual head.
- **Evidence:**
  - [source, rechecked] De Waele et al. on MassSpecGym, binned MLP, 4096-bit Morgan: contrastive Emb-Cos reaches
    HR@1 13.62 against 10.08 for BCE in the same-formula setting
    ([arXiv 2602.16507](https://arxiv.org/html/2602.16507), Table 1; [code, MIT](https://github.com/gdewael/ms-mole)).
  - [source] For JESTR, the agent reports a same-formula hard-negative regulariser at +11.4% relative on NPLIB1
    ([PMC12233093](https://pmc.ncbi.nlm.nih.gov/articles/PMC12233093/); licence not checked).
  - [measured, repository] The `light-v2-e5` similarity loss moved nearest-neighbour Tanimoto only from .254 to
    .264.
- **Fit:** in `memory.py` the query is already a module (`nn.Identity`). The rank head exists.
- **Cost:** about 30 lines and a 5-epoch run.
- **Risk:** medium; the earlier similarity loss was weak.
- **Expected gain [estimate]:** +1-3 points of precision through better neighbours, mostly for Class 1 and 2.

### 7. A learned formula reranker, MIST-CF style

- **Change:** score the top 30-64 candidates, after idea 1, with a small transformer over candidate-annotated
  peaks (subformula, loss, mass error, intensity), using a softmax over candidates. It can share idea 5's
  annotation code.
- **Evidence:**
  - [source] MIST-CF on NPLIB1 reaches top-1 .769, against .652 for an FFN and .623 for MS1 only. By peak count it
    goes .623, .673, .729, .754 and .774 for 0, 1, 5, 10 and 50 peaks
    ([arXiv 2307.08240](https://arxiv.org/abs/2307.08240); MIT).
  - [measured] After the mass term, the share of intensity explained by subformulas adds only +0.6 (σ = 1.5) to
    +1.2 (σ = 2) points of top-1. Too large a weight hurts.
  - [measured] Formula gains did not raise found at 16 samples.
- **Cost:** about 200 lines and a short separate training, which can be trained apart from the decoder.
- **Risk:** low.
- **Expected gain [estimate]:** +2-3 points of top-1 over idea 1, but its downstream value is unproven. Do it
  after the decoder can use the right formula more often.

### 8. Fingerprint unfolding as an auxiliary loss

- **Change:** add BCE on 256-, 512-, 1024- and 2048-bit OR-folds of the 4096-bit target from the same 256-d
  feature. The folds are cheap and help rare bits.
- **Evidence:** [source, qualitative] MIST reports unfolding as its largest single effect on cosine after the
  formula transformer; the numbers are UNVERIFIED.
- **Cost:** about 20 lines.
- **Risk:** low.
- **Expected gain [estimate]:** small.

### 9. Forward-simulated spectra (GLACIER) for training and the kNN memory

- **Change:** simulate spectra for COCONUT and PubChem structures and train on them as extra spectra, or add them
  to the kNN memory, which puts Class 2 structures among the neighbours.
- **Evidence:** [source] MIST with 4M GLACIER-simulated spectra, leakage-free MassSpecGym: fingerprint Tanimoto
  .262 → .433 and formula-candidate hit@1 9.57 → 40.31% ([arXiv 2606.19624](https://arxiv.org/abs/2606.19624);
  GLACIER in [ms-pred, MIT](https://github.com/coleygroup/ms-pred)). This is the largest reported gain.
- **Fit:**
  - Public GLACIER weights are trained on NIST20, which is banned, so it would have to be retrained on
    `train.parquet`.
  - Adduct and negative-mode support is unclear.
  - Our training set is about 10x MIST's structures, so the gain should be far smaller.
- **Cost:** high, days of work and GPU.
- **Risk:** high: ruling, domain gap, effort. Already in the backlog under Simulated spectra.

### 10. Encoder ensembling

- **Change:** average fingerprint logits from 2-3 checkpoints of separate seeds.
- **Evidence:** [source] MIST has a 5-model ensemble, with numbers UNVERIFIED; its README says ensembles help.
- **Cost:** training 2-3x. Inference is negligible for a 2.4M-parameter encoder, but each model needs its own
  memory table (about 1.3 GB).
- **Expected gain [estimate]:** +1-2 points of precision. Consider it only for the final submission.

## Ruled out or deprioritised by measurement

- **Focal, asymmetric and listwise fingerprint losses** [measured, CPU proxy]:
  - Setup: a linear 1024 → 4096 head on frozen DreaMS embeddings, 300k training spectra, 3 epochs, 4,141
    validation spectra.
  - Top-64 precision: BCE .347, BCE + .01 listwise .346, listwise softmax over bits .336, focal (γ = 2) .315,
    ASL (γ- = 4, clip .05) .307.
  - [source] De Waele: focal raises retrieval HR@1 (11.15 against 10.08) but lowers fingerprint Tanimoto, and IoU
    loss the reverse.
  - Our tokens use top-bit ranking, so keep BCE.
  - Caveat: frozen features and a short run.
- **Test-time augmentation** [measured]:
  - Setup: 8 views, each dropping 15% of peaks, adding 3 ppm m/z jitter and 20% log-normal intensity noise.
  - Top-64 precision went from .4145 to .4124, or .4128 when the original was averaged in.
- **Raising the 100-peak cap** [measured]:
  - Visible test spectra (timsTOF): median 230 peaks, and 75% have more than 100.
  - Their top 100 hold 98.3% of intensity and 82% of square-root intensity; 82% of peaks are below 1% of the base
    peak.
  - The same pattern holds in training: `enveda-180` has 57% of spectra over 100 peaks.
  - [source] MIST-CF plateaus at 20-50 peaks, DreaMS uses 60 for pretraining and 100 for fine-tuning, and
    MassSpecGym uses 60.
  - Low priority; if tried, use 150 with an intensity floor.
- **Prior and head scaling at inference** [measured]: within ±.001 except prior scale .5, which is worse.
- **Different spectrum aggregation** [measured]: mean of logits .4124 and max probability .4130 against the current
  .4145, so keep the current mean.
- **More layers, learning rate, dropout, a fingerprint hidden layer**: already ruled out in the autoresearch log.

## Notes for running

- Ideas 1 and 2 need no training.
- Ideas 3, 4, 5 and 6 each fit one 5-epoch run. Judge them on novel-molecule top-64 precision, which this probe
  splits by nearest training Tanimoto .7, and on the t=20 cliff, not on `val/found`, whose noise is about .7
  points.
- On CPU, PyTorch's attention fast path returns NaN with the float pair mask even under autocast. Disable it with
  `torch.backends.mha.set_fastpath_enabled(False)` for CPU probes.
- The checkpoint's memory table is saved after the last refresh, so CPU probes reproduce the logged validation
  numbers exactly (.4145, .0305, 81.1%).
