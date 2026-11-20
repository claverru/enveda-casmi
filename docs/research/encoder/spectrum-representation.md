# Spectrum representation for the encoder: options, cross-domain lessons, ranked proposals

**Status, 2026-11-08.** Screened with an encoder-only fine-tune: mass-RoPE and early fusion rejected (worse bits, slower), ppm-aware features level and not adopted. Setup and results in [Encoder-only screen](../../validation/runs/encoder-screen.md).

Read-only research, 2026-11-08. Nothing was run. Sources: `modeling/{encoder,peaks,bits,tokens,memory}.py`,
`data/{dataset,spectra}.py`, `configs/baseline.yaml`, the autoresearch log (encoder night, rankless night, early
findings), `docs/backlog/untried-ideas.md`, and earlier task reports (`encoder-research.md`, `encoder-exploration.md`,
`novel-truth-rate.md`, `novel-next.md`). Tags: **[local]** this repository's runs, **[source]** a linked page I read
today, **[memory]** from papers I know but did not re-read today, **[est.]** my judgement.

## Verdict

- **Do not turn spectra into images.** Images win in audio, EEG and gravitational-wave work for three reasons: the
  signal is dense and regularly sampled, the useful patterns are local on a time-frequency grid, and ImageNet backbones
  transfer to small labelled sets. None of these holds for MS/MS. Our spectra have a median of about 48 sparse peaks.
  The chemistry is in exact m/z and exact mass differences at mDa precision. There is no second physical axis, and
  we already have 2.5M labelled spectra.
  - The two mass-spectrometry contests where images won (NASA Mars EGA-MS and GC-MS) had a real second axis
    (temperature or time) and unit-mass m/z.
  - In proteomics de novo sequencing, which is the closest field, peak tokens with sinusoidal m/z replaced binned or
    windowed inputs [memory].
- **Our peak-token representation is already the right family.** It is a small DreaMS: Fourier m/z features,
  neutral loss to the precursor, a precursor token, and Graphormer-style pair-difference attention bias. The local
  record backs this up:
  - The exact mass-defect grid helped.
  - Doubling the grid, subformula annotation, augmentation, a deeper encoder and DreaMS itself gave nothing.
  - The per-peak bit readout was the last representation-side gain.
- **What is left is how the representation connects peaks:** peak to peak within a spectrum, spectrum to spectrum
  within a molecule, and resolution matched to the instrument. Ranked proposals:

| # | Change (replaces what) | Hypothesis | Expected effect on p̂ | Cost | Cheap test |
|---|---|---|---|---|---|
| 1 | **Mass-RoPE attention.** Rotary embedding of q, k and v by each token's m/z, with the 16 `PAIR_WAVELENGTHS` per head. It replaces the `pair_bias` MLP and the dense L×L×H float mask. | Content-conditioned exact-difference attention. Each peak's output carries the signed mass differences to its partners ("I sit 162.0528 below a partner"), which the scalar bias cannot carry. Fused attention kernels become possible. | Level to +5% novel p̂ [est.]. A faster step is likely [est.], since the dense bias goes. | About 60 lines: a custom encoder layer. Parameters drop. | 5-epoch fold-0 fine-tune against dedup-peaks: final-epoch p̂, novel p̂, rare recall, steps a second |
| 2 | **Early fusion of a molecule's spectra.** One peak set per molecule goes through the peak transformer, each spectrum's context on its own tokens. It replaces the separate `mixing` layer, the per-spectrum readout average, and late assembly. | Fragments seen at one energy and their sub-fragments at another can attend to each other. Rare-bit evidence spread across spectra is pooled before the readout, not after. | Largest upside, mostly on multi-spectrum molecules: +5-15% relative p̂ [est.]. Risk to the kNN memory (see below). | Medium: tokens per molecule up to about 3× at the median; memory refresh by molecule group. | Kaggle CPU probe of shared peaks across a molecule's spectra, then a 5-epoch fine-tune |
| 3 | **ppm-aware Fourier features (constant-Q analogue).** Each frequency's sin/cos is scaled by exp(−½(ω·σ(m))²), with σ(m) = r·m·10⁻⁶. It replaces the raw features without adding parameters, and is free on top of #1. | High-frequency phases are noise above a few hundred Da on timsTOF. Today the model can learn to trust them on Orbitrap-heavy training and meet noise on the all-timsTOF test. | Small overall. Its value is robustness on timsTOF, which fold 0 under-measures [est.]. | About 10 lines | Same fine-tune; read the `enveda-180` and `enveda-np-examples` slices |
| — | Binned vectors, CNNs on images, spectrum-as-text, subformula tokens | Each loses resolution, adds cost, or was already level here | Negative or level | — | Not proposed |

Order: #1 first, because it is a pure replacement that removes code, and #3 then costs nothing. #2 has the biggest
upside but touches the kNN memory, which is the strongest part of the encoder, so it goes second.

## 1. How a peak becomes a token today

**Per spectrum** (`clean_peaks`, `spectrum_tensors`, `LightPeakEncoder`):

| Step | Detail |
|---|---|
| Peak selection | Peaks with m/z ≤ precursor + 2 Da, sorted by intensity, top 100 (`max_peaks`), zero-padded. A per-library electron-mass shift is applied to peaks (`peak_shift`) and to the precursor (`precursor_shift`). |
| Token 0 | The precursor, at m/z = precursor, with strength 1.1 |
| m/z encoding | `encode_mz`: sin and cos at 48 fixed wavelengths: 24 log-spaced from 1 to 1000 Da, exactly 1/2 to 1/8 Da (7), and 5 to 100 mDa (17). That is 96 features, computed in float64. |
| Neutral loss | The same 96 features of precursor − m/z (0 for the precursor token). They are concatenated with the m/z features and passed through Linear(192 → 256) and GELU. |
| Intensity | strength s = I / max I and √s, passed through Linear(2 → 256) and GELU, then added |
| Spectrum context | An MLP on [precursor Fourier features (96), energy/100, energy span/100, log10 base-peak/10, timsTOF flag], plus an adduct embedding (121 adducts collapsed to the 10 test adducts plus OTHER). It is added to every token of the spectrum. |
| Pair channel | \|m_i − m_j\| goes to 16 wavelengths (1-200 Da, 1/2-1/4 Da, 10-200 mDa), then a 32 → 64 → 8 MLP that gives one additive attention bias per head. Padded keys are masked with −inf. |
| Mixing | Three pre-norm transformer layers (d = 256, 8 heads, FF 1024), then a LayerNorm |

**Per molecule** (`SpectrumEncoder`, `BitPredictor`, `EmbeddingMemory`):

- **Spectra are encoded independently.** No attention crosses spectra in the peak encoder.
- **Bits:** a linear head (256 → 4096) scores every token. Per spectrum the scores are pooled as
  logsumexp − log n, averaged over the molecule's spectra, then added to the logit of the kNN prior.
- **kNN prior:** each spectrum's precursor token is the query into a memory of 2.5M training spectra.
  - It fetches the top 256 rows, deduplicates them by structure, and keeps 32 neighbours.
  - The neighbours are weighted by softmax(40 · score) per spectrum, and the result is averaged over spectra.
  - The same neighbours give the formula votes.
- **Decoder tokens:**
  - All spectra's tokens are concatenated, keeping the top 128 by strength when there are more.
  - One extra transformer layer (`mixing`) and a LayerNorm follow.
  - The 64 top bit tokens are appended: an embedding plus a linear strength term, scaled by a learned gate.
- **Training:** each molecule draws a random subset of its spectra from one library group, of size
  geometric(.25), capped at 16.

## 2. Taxonomy of MS/MS representations

| Representation | Examples | What it captures | Cost | Fit to our high-resolution data | Local evidence |
|---|---|---|---|---|---|
| Binned vector (0.01-1 Da) into an MLP or 1D CNN | MS2DeepScore, Spec2Mol, MassSpecGym MLP baselines, CFM-style targets [memory] | Coarse m/z presence and intensity | Cheap at 1 Da. At 0.01 Da, 120k bins of which over 99.9% are empty. | Poor: 1 Da bins lose the mass defect, so CH4 and O, or NH2 and O, collide. A CNN over bins sees no useful locality except isotopes. | MassSpecGym: DeepSets on Fourier features hit@1 5.24 against 1.47 without them ([arXiv 2410.23326](https://arxiv.org/abs/2410.23326), read in `encoder-research.md`) |
| Peak set with sinusoidal or Fourier m/z (**current**) | DreaMS, MS2Prop / Voronov et al., Casanovo, InstaNovo | Exact m/z at every scale; permutation invariant | O(L²) attention, L ≤ 101 | Best fit: keeps ppm-level information | `massdefect-e5` +.031 bit precision; `dense-e5` level; deeper encoder worse |
| Formula-annotated peaks (subformula of the precursor formula, loss formula) | MIST, MIST-CF, DiffMS's encoder; SIRIUS trees (banned here) | Chemically typed peaks and losses | An annotation pass and a formula dependence; 20% slower here | Good in principle; needs the right formula (top-1 about 90%) | `subformula-e5` level on every metric. Annotation covers 82% of intensity, so the transformer already infers it from exact masses. |
| Neutral loss to the precursor | Spec2Vec "loss@" words, MS2DeepScore variants [memory] | Precursor-relative losses (H2O, CO2, hexose) | Free | Good | **Already in:** `encode_mz(losses)` |
| Pairwise peak differences | DreaMS (Graphormer-style Fourier differences in attention, [summary of the Nat. Biotech paper](https://hyper.ai/en/news/40201)), MIST pairwise formula differences | Internal losses between any two fragments | O(L²·H) bias tensor | Good | **Already in:** `pair_bias`. Never isolated in training. Switching it off at evaluation on `light-v2-e5` cost .5 points of precision. |
| 2D image (m/z × something) | Mars EGA/GC-MS (m/z × temperature or time); LC-MS m/z × retention-time maps | Local structure along a second physical axis | Image models | Not applicable: MS/MS has no second axis (see §3) | — |
| Multi-energy stack (CE × m/z) | Energy-resolved breakdown curves; CFM-ID at 3 energies [memory] | How peaks appear and vanish with energy | Low | Weak as an image: median 3 spectra, irregular energies. As a sparse token set it is proposal #2. | More spectra: ×1.19 p̂ per doubling on novel small molecules (`novel-next.md`) |
| Spectrum as text (m/z rounded to 2-4 decimals as tokens) | Alberts et al. multimodal (NMR and MS/MS as text) [memory]; LLM-based elucidation | Whatever a language model can parse | Long sequences; an LLM decoder | Poor: digit tokens make mass differences hard to compute. Our decoder is a graph diffusion model. | — |
| Predicted fingerprint as the representation | CSI:FingerID → MSNovelist, DiffMS, MS-BART ([arXiv 2510.20615](https://arxiv.org/abs/2510.20615)) | A structure-space bottleneck | Cheap downstream | Already used as bit tokens beside the peak tokens | Bit tokens are the main decoder signal (bit-token probe) |

## 3. Cross-domain lessons and where the analogy breaks

| Domain | Signal | What wins | Why | What carries over to MS/MS |
|---|---|---|---|---|
| Bird and sound tagging | Dense waveform, 32-44 kHz | Log-mel plus ImageNet CNNs (EfficientNet-B0, RegNetY) | Local time-frequency patterns; a log-frequency axis turns pitch shift into translation; ImageNet transfer with few labels | **Match the axis to the symmetry.** The MS symmetry is not a global shift: a substituent of mass Δ moves *a subset* of fragments by exactly Δ. That is a pairwise-difference structure, which attention over Fourier features already represents. A CNN on a binned axis would need kernels of 100-200 Da at mDa resolution. |
| Speech (wav2vec 2.0, LEAF, SincNet) [memory] | Dense waveform | With enough data, learned front-ends match or beat mel | A front-end matters less than data and pretraining at scale | Our Fourier projection is already a learned front-end over fixed frequencies. `dense-e5` (level) is our "the front-end is not the bottleneck". |
| Constant-Q transform (G2Net, music) | Chirps, harmonics | Resolution proportional to frequency (constant Q) | Matches the physics of the signal | **Instrument resolution is constant ppm**, so Δm ∝ m. Our fixed 5 mDa features are pure phase noise above about 400 Da on timsTOF. This is proposal #3. |
| Gravitational waves (G2Net 2021) | Dense 2 s strain, 3 detectors | Raw 1D CNNs on *whitened* signals beat CQT images. Separate per-detector branches beat early concatenation (0.8768 CV). | Physics-informed preprocessing (whitening) mattered more than the image view | Our analogue of whitening is exact mass correction (electron mass, ppm). Late fusion won there because detector streams are misaligned by 10-20 ms. Our spectra share one exactly aligned m/z axis, so early fusion (#2) does not inherit that problem. |
| EEG (HMS 2024) | 16-channel dense, 200 Hz | Both raw-1D and spectrogram models, blended. At 2nd place, raw EEG *reshaped into an image* for an ImageNet EfficientNet-B5 beat the spectrogram models. | The gain came from borrowing a pretrained 2D backbone, not from 2D structure | We have no pretrained MS image backbone. DreaMS, pretrained on peaks, never beat our light encoder. |
| Seismic, ECG [memory] | Dense 1D | Raw-1D U-Nets (PhaseNet) for picking; spectrograms for classification | Locality in time | No time axis in MS/MS |
| IR spectra → structure | Dense 1D, about 1,800 points | 1D patches as transformer tokens (ViT-style): top-1 44.4% to 63.8% ([Alberts et al. 2025](https://pubs.rsc.org/en/content/articlehtml/2025/dd/d5dd00131e)) | Dense signal, local bands | Patching suits dense spectra. A centroided MS/MS spectrum is already its own sparse set of "patches", the peaks. |
| NMR → structure [memory] | Sparse peak lists | Peaks serialised as text into a language model | Few peaks, low precision needs (ppm shifts at 0.01) | Text works when precision needs are low. MS needs 1e-6 relative precision. |
| Proteomics de novo [memory] | Sparse high-resolution MS/MS | Casanovo, InstaNovo: peak tokens with sinusoidal m/z replaced DeepNovo's binned and windowed inputs | The same data type as ours | Strongest analogy, and it supports the current family |
| LC-MS maps, Mars EGA/GC-MS | m/z × retention time or temperature | 2D CNNs on time × m/z images | A genuine second axis with local continuity | Only applies if we had chromatography or energy ramps |

**What a "2D view" of an MS/MS spectrum could be, and whether it adds information:**

| 2D view | What it is | Verdict |
|---|---|---|
| m/z × mass defect (Kendrick-style) | A deterministic function of m/z | Nothing new: the exact 1 Da wavelength already exposes the mass defect linearly (`encoder-research.md` probe) |
| Peak × peak difference matrix | The real 2D object of a stick spectrum | Already used through `pair_bias`. Proposal #1 makes it richer and cheaper. |
| Local "spectrogram" of the stick spectrum (m/z window × 1/Δ) | Mass differences binned by m/z region; by Wiener-Khinchin, the windowed Fourier power is the local autocorrelation | A coarser version of the pair matrix |
| Collision energy × m/z | Breakdown curves | Too sparse as an image (median 3 spectra). As tokens, it is #2. |
| Precursor × fragment (2D FT-ICR MS) | True 2D tandem MS | Not in the data |

Side note on Fourier features: Σ_peaks s·e^{iωm} is the Fourier transform of the stick spectrum, and the dot product
of two tokens' [sin, cos] features is Σ cos(ω(m_i − m_j)). So attention on Fourier features already "sees"
differences in its scores. What it lacks is a way to put the difference into the *values*. Proposal #1 is that missing
piece.

## 4. Competitions that turned 1D signals into images

| Competition | Winner's representation | Image or 1D? | Detail | Link |
|---|---|---|---|---|
| BirdCLEF 2024 (Kaggle) | Mel (n_fft 1024, hop 500, 128 mels, 40-15,000 Hz); EfficientNet-B0 and RegNetY-008 pretrained on ImageNet; a min-ensemble of six models | Image | Secondhand write-up, not the Kaggle post | [Zenn summary](https://zenn.dev/yuto_mo/articles/ad43c630729073) |
| Freesound Audio Tagging 2019 | Log-mel (128 mels, 44.1 kHz); CNN with attention and auxiliary classifiers; SpecAugment and mixup; relabelling; MLP stacker | Image | 1st place code | [lRomul/argus-freesound](https://github.com/lRomul/argus-freesound) |
| Rainforest Connection 2021 | Spectrogram CNN ensemble with weak and strong labels, masked loss, pseudo-labels. 2nd place added a positional channel. | Image | Secondhand slides; mel parameters not found | [Meetup slides](https://docs.google.com/presentation/d/1Pi36eq4NnFeQ19gTNYkyVEXMBs0PyW8LtM1RtuKenKQ/htmlpresent) |
| G2Net 2021 | 1st: Conv1D on whitened waveform, Inception-style multi-kernel blocks, a separate encoder per detector, synthetic pretraining (0.8836 public, single model). 3rd: best 1D model .8820 private against .8787 for the best CQT/CWT 2D model. | **1D won** | Whitening with an averaged PSD from noise samples was the key | [1st place write-up](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part), [3rd place repo](https://github.com/ZiyueWang25/Kaggle_G2Net) |
| HMS Harmful Brain Activity 2024 (KL, lower is better) | 2nd: raw EEG reshaped into a 160×1000 image for EfficientNet-B5, .283 private, against .305 for spectrograms. 3rd: 2D mel CNN .29 against 1D Squeezeformer .30. All top teams blended both. | Both; raw-as-image was strongest at 2nd place | 1st place (Team Sony) cites a Superlet transform; its full text could not be read (Kaggle pages render empty) | [2nd place summary](https://dev.to/moyuto/kaggle-hms-2nd-solution-explaind-34jj), [3rd place repo](https://github.com/darraghdog/kaggle-hms-3rd-place-solution), [1st place write-up](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/team-sony-1st-place-solution-team-sony) |
| NASA Mars Spectrometry 1, EGA-MS (DrivenData 2022) | 1st: 2D temperature × m/z image; CNN, RNN and transformer ensemble; heavy augmentation. 2nd: Conv1d over temperature, then a linear layer across m/z. 3rd: per-m/z aggregate features with LightGBM and CatBoost. | Image (1st) | Unit-mass m/z with a real temperature axis | [Winners blog](https://blog.drivendata.org/blog/mars-challenge-winners) |
| NASA Mars Spectrometry 2, GC-MS (DrivenData 2023) | 1st: 1D CNN-transformer plus a 2D CNN with event-detection heads. 2nd: 2D time × mass (256 masses × 192 time slots), HRNet-w64, time-resize augmentation. 3rd: tabular features plus a CNN. | Image and 1D | Again a genuine time axis | [Winners blog](https://blog.drivendata.org/blog/mars-2-gcms-challenge-winners) |
| MassSpecGym benchmark (not a contest) | Formula-annotated peak sets (MIST) hit@1 9.57 against 5.09 for a fingerprint FFN; Fourier DeepSets 5.24 against 1.47 binned | Peak sets won | Same task family as ours | [arXiv 2410.23326](https://arxiv.org/abs/2410.23326) |

The pattern: images win when the signal is dense on a regular grid and a pretrained 2D backbone can be borrowed.
Raw 1D wins when physics-aware preprocessing exists (whitening). Sparse, exact-valued line spectra (MS/MS,
proteomics) are won by peak-set models. Every high-resolution MS/MS method I know of is a peak-set model.

## 5. Proposals in detail

### #1 Mass-RoPE in the peak encoder (replaces `pair_bias`)

- **Change.** Replace `nn.TransformerEncoder` in `LightPeakEncoder` with a pre-norm layer that applies rotary
  embeddings at angle ω_k·m to q and k, with m = the token's m/z (precursor m/z for token 0).
  - d_head = 256/8 = 32 gives 16 rotary pairs, which is exactly the 16 `PAIR_WAVELENGTHS`, so every head gets the
    full difference grid.
  - The score then depends on the signed difference: q_iᵀR(m_j − m_i)k_j.
  - Rotate v_j by +m_j and the attention output by −m_i, so o_i = Σ_j a_ij R(m_j − m_i) v_j. This is RoPE applied to
    values (Su, "VO-RoPE", blog, [memory]). Each output carries relative mass offsets.
  - Delete `pair_bias`, `encode_differences`, `PAIR_HIDDEN` and the L×L×H float mask. Pass a boolean key-padding
    mask to `scaled_dot_product_attention`. The `set_fastpath_enabled(False)` workaround for the float mask then
    becomes unnecessary.
  - Keep the absolute `encode_mz(mzs)` input, since RoPE is purely relative and absolute fragment mass matters.
- **Why.**
  - Today the pair channel is a content-independent scalar per head: f(|Δ|). With RoPE, q and k choose which
    differences matter for which peaks, and the sign separates a loss from a gain.
  - The per-peak readout gained novel p̂ (dedup-peaks, .0176 to .0190). A peak that knows its loss partners is what
    a rare substructure bit needs.
  - The pair bias was never isolated in training. Switching it off at evaluation cost only .5 points of precision
    on `light-v2-e5`, so removing it risks little.
  - No MS paper using RoPE on m/z turned up in a short search, so this is untested territory.
- **Precision.** Compute angles in float64, as `encode_mz` does, and take cos and sin before casting. Phases reach
  about 7.5e5 rad at 1,200 Da with a 10 mDa wavelength.
- **Follow-up removal.** Once #1 works, try dropping the `encode_mz(losses)` input. The precursor token now sits at
  m = precursor, so every peak's attention to it already encodes its neutral loss.
- **Test.** A 5-epoch fold-0 fine-tune against clean-fade2k3-dedup-peaks-e5, judged on final-epoch p̂ (overall and
  novel), rare recall, bit precision and steps a second. Success: novel p̂ at least level, with speed at least level.

### #2 Early fusion: one peak set per molecule (replaces `mixing`, the spectrum averages and late `assemble`)

- **Change.** Assemble a molecule's spectra *before* `LightPeakEncoder`:
  - each spectrum's tokens, precursor token included, keep their own context (energy, adduct, signal);
  - cap at 256 tokens by strength.
  - The peak transformer attends across spectra.
  - The bit readout pools logsumexp over the molecule's tokens once.
  - The decoder takes the encoder's output tokens directly, so the `mixing` layer is deleted.
- **Why.**
  - More spectra help: ×1.19 p̂ per doubling on novel small molecules, and first-only against mean was .382 against
    .411.
  - Every *late* fusion tried failed. `fusion-e5` added a summary; `knngrad-permol` used one softmax per molecule.
  - Token-level fusion lets a fragment at 20 eV and its sub-fragment at 40 eV form a pair, and the pair channel
    (#1) sees the cross-spectrum difference.
- **kNN risk.** Memory keys are per-spectrum precursor tokens.
  - After fusion a query depends on its sibling spectra, so `refresh_memory` must encode by molecule group (the
    dataset's library groups) to match.
  - Training already draws random subsets, so keys and queries see similar context.
  - If the prior degrades, stop at once: `noknn` showed the prior is the core of the encoder.
- **Cost.** Attention grows from Σ_s L_s² to (Σ_s L_s)²: about 3× at the median of 3 spectra, more at 16. Check
  `MAX_BATCH_PAIRS` and VRAM before launching.
- **Cheap pre-check (Kaggle CPU).** The share of a molecule's peaks matched within 10 ppm in another of its spectra.
  - If it is above about 70%, most cross-spectrum tokens are duplicates. Merge them into one token with a
    per-spectrum intensity vector (the sparse CE × m/z stack) instead of concatenating.
  - If it is low, the spectra carry complementary fragments and fusion has more to gain.

### #3 ppm-aware Fourier features (replaces the raw sin/cos)

- **Change.** Multiply each frequency's pair by exp(−½(ω_k·σ(m))²), with σ(m) = r·m·10⁻⁶, in `encode_mz`.
  - Under #1, apply the same factor per token to the rotated q and k. The product then carries the correct variance
    of a difference, exp(−½ω²(σ_i² + σ_j²)).
  - r: one fixed value of about 3 ppm, near the timsTOF fragment p90. Do not make it per instrument: the point is to
    stop training on phases the test cannot supply.
- **Why.** This is the CQT and mel lesson: resolution should follow the instrument.
  - At m/z 500 and 3 ppm (σ = 1.5 mDa), the 5 mDa feature has ωσ ≈ 1.9 and keeps 17% of its amplitude in
    expectation. The rest is noise.
  - Training is mostly Orbitrap and public libraries; the test is 100% timsTOF.
- **Expected.** Small on fold 0, which is mostly non-timsTOF; possibly larger on the hidden set [est.]. Read the
  `enveda-180` and `enveda-np-examples` validation slices.
- **Cost.** About 10 lines, no parameters.

### Not proposed, and why

- **Binned or image inputs** (mel-like or CNNs): they lose the mass defect or explode the input size. There is no
  pretrained backbone to borrow, and every MS/MS comparison favours peak sets.
- **Subformula or formula-annotated tokens:** `subformula-e5` was level at 20% more cost.
- **A denser frequency grid:** `dense-e5` was level.
- **Peak augmentation:** `augment-e5` was worse.
- **A deeper peak encoder:** `deep-e5` was worse and slower.
- **Spectrum-as-text:** precision-hostile, and it does not suit a graph decoder.
- **A CE × m/z image:** median 3 spectra; #2 is its token form.
- **A higher peak cap:** already in the backlog at low priority; the top 100 peaks hold 98.3% of intensity.

## Could not verify

- The text of Kaggle write-ups: the pages render empty to the fetcher. G2Net 1st place and HMS figures come from
  search snippets, team repositories and secondhand summaries. HMS 1st-place details are unknown beyond "Superlet
  transform, three models".
- BirdCLEF 2024 settings come from a secondhand Zenn article.
- Rainforest 1st-place details come from meetup slides.
- DreaMS's pair-difference attention is from a secondary summary of the paper, not the paper itself.
- Not re-read today: Casanovo, DeepNovo, InstaNovo, LEAF, wav2vec 2.0, PhaseNet, VO-RoPE, the NMR-as-text work, and
  CFM-ID.
- The MADGEN spectrum encoder's input form was not found.
- Speed gains for #1 and p̂ effects for all three proposals are estimates. Nothing was measured.

## Sources

- MassSpecGym: [arXiv 2410.23326](https://arxiv.org/abs/2410.23326)
- Voronov et al., multi-scale sinusoidal embeddings (Enveda, MS2Prop line): [arXiv 2207.02980](https://arxiv.org/abs/2207.02980)
- DreaMS: [Nat. Biotech. 2025, PMC13090125](https://pmc.ncbi.nlm.nih.gov/articles/PMC13090125/); architecture
  summary at [hyper.ai](https://hyper.ai/en/news/40201)
- MS-BART: [arXiv 2510.20615](https://arxiv.org/abs/2510.20615)
- IR patch transformer: [Alberts, Zipoli, Laino, Digital Discovery 2025](https://pubs.rsc.org/en/content/articlehtml/2025/dd/d5dd00131e)
- MADGEN: [arXiv 2501.01950](https://arxiv.org/abs/2501.01950)
- Competitions: [BirdCLEF 2024 1st (Zenn)](https://zenn.dev/yuto_mo/articles/ad43c630729073),
  [Freesound 2019 1st](https://github.com/lRomul/argus-freesound),
  [Rainforest slides](https://docs.google.com/presentation/d/1Pi36eq4NnFeQ19gTNYkyVEXMBs0PyW8LtM1RtuKenKQ/htmlpresent),
  [G2Net 1st](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part),
  [G2Net 3rd](https://github.com/ZiyueWang25/Kaggle_G2Net),
  [HMS 1st](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/writeups/team-sony-1st-place-solution-team-sony),
  [HMS 2nd](https://dev.to/moyuto/kaggle-hms-2nd-solution-explaind-34jj),
  [HMS 3rd](https://github.com/darraghdog/kaggle-hms-3rd-place-solution),
  [Mars EGA-MS](https://blog.drivendata.org/blog/mars-challenge-winners),
  [Mars GC-MS](https://blog.drivendata.org/blog/mars-2-gcms-challenge-winners)
- Local: `docs/validation/runs/encoder-night.md`, `rankless-night.md`, `early-iterations.md` (bundle ablation,
  fragment mass check), `outputs/tasks/encoder-research.md`, `novel-truth-rate.md`, `novel-next.md`,
  `overnight-improvement.md`
