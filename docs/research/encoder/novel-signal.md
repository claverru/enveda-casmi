# What in the data separates novel fingerprints, and what the encoder can still exploit

**Status, 2026-11-08.** Analysis only; no run has tested these proposals.

Local measurement, CPU only, with no training. Sources:
- Per-bit logits, the kNN prior and the neighbours of `outputs/training/encoder-screen-base/fold-0/checkpoints/last.ckpt`.
  These are re-encoded on CPU over the 2,008 fold-0 validation molecules of `configs/baseline.yaml` with
  `--validation.molecules 2048`, using the checkpoint's own memory.
  - The reproduction matches the logged rows (`validation/epoch-4.parquet`): mean precision .4783 against .4783, at
    most 3 tokens apart per molecule (fp32 CPU against bf16 GPU).
- `full-d512-e5`'s checkpoint, re-encoded the same way over its 503 molecules, joined to its `truth_rate` and
  `found` rows.
- Morgan environments (radius 2, 4,096 bits) recomputed with RDKit for every true bit. They match the stored
  fingerprints on all 2,008 molecules.
- Peaks only from the memory-mapped `data/prepared/spectra-v2-9f0d26c510ae/{mzs,intensities}.npy`, indexed by row.

Definitions follow [Novel bit misses](novel-bit-misses.md):
- Novel: nearest training Tanimoto < .7 (924 molecules); relatives ≥ .7 (1,084).
- S < 20 heavy atoms (novel S n = 316, relatives S n = 191), M 20-29, L ≥ 30.
- Common: training frequency ≥ 5%.
- Complete: no common true bit missing from the top 64.

Differences are paired by molecule (Δ ± SE). Tags: **[local]** measured here; **[est.]** judgement.

## Short answer

On novel S, the base encoder's top 64 bits have precision .262, common recall .905, rare recall .342 and
complete .430. The four signals below are ranked by headroom.

| # | Signal | Measured effect on novel S [local] | Encoder change it suggests |
|---|---|---|---|
| 1 | **Weighting of the neighbours already fetched.** The kNN finds a close relative but weights it low | Re-weighting the 32 fetched neighbours per spectrum by their true Tanimoto (no new retrieval): precision +.055 ± .003, common recall +.037 ± .005, complete +.149 ± .026 (.43 → .58). Retrieved top-1 Tanimoto is the strongest predictor of novel S completeness. Found molecules have .39 against .22 | Replace the fixed `exp(40·cos)` neighbour weights with a learned cross-modal score of each fetched neighbour's *fingerprint* against the query, trained by the existing Tanimoto-distilled target over the fetched rows. The spectrum cosine then only fetches |
| 2 | **Elemental composition is missing from the bit readout** | A formula-only MLP matches the encoder's common recall (.913 against .905). Stacked on the final logits with the *predicted* top-1 formula: precision +.0064 ± .0012, rare recall +.033 ± .005, common −.003 ± .003. The S atom-type bit is hit in .67 of cases against .93 from the formula alone; Cl, F and Br bits .85-.93 against 1.0 | Replace `BitPredictor.head`'s static per-bit bias with a formula-conditioned bias: a linear map from the candidate formula's element counts to 4,096 logits (true formula in training, a fraction swapped for a same-mass candidate from `formula_choices`; top-1 of `ranked_formulas` at inference) |
| 3 | **Spectra per molecule.** Validation feeds a geometric subsample (2.7 spectra per novel S molecule); prediction feeds up to 16 (6.5) | All spectra: precision +.006 ± .002, common recall +.014 ± .004, complete +.032 ± .015. On the 167 molecules that gain spectra: +.011, +.023 and +.060. Nearly all of it comes through the prior (prior-only precision +.0055) | Validate with all spectra (≤ 16), as `scripts/pipeline/predict.py` does. Screens now understate novel bits and carry subsampling noise. The training draw is a separate, untested question |
| 4 | **Negative: peaks add no rare-bit evidence, and most missed common bits have no support in any source** | A bag-of-peaks linear probe (exact fragment and loss bins) stacked on the final logits gains only +.003 ± .001. The spectrum term alone has rare recall .011. 87% of the 416 missed common bits (1.3 per molecule) have no support from the prior, the spectrum term, the formula or the probe | Do not spend screens on peak-input or readout variants for novel rare bits. The missed common bits are substituent and position bits (N-methyl, ethyl, ring positions). They need decoder robustness to missing common bits ([Novel bit misses](novel-bit-misses.md#4-decoder-side-levers-for-scoping)), not encoder inputs |

What it means for the encoder:
- Rare bits on novel S come only from the kNN prior: prior-only rare recall .346 against .342 for the final logits.
- The spectrum readout adds common-bit completeness: complete +.041 ± .016 over the prior alone.
- So the levers are how the prior weights its neighbours (1) and what the readout knows about composition (2).
- Size, library, collision energy, adduct, polarity and instrument carry no independent signal once retrieval
  quality and size are controlled. Section 6 has the regression.

## 1. Where the bits come from: prior against spectrum

The final logit is `logit(prior) + spectrum term`. Each row ranks the top 64 by one part [local].

| Ranking | Novel S precision ↑ | Novel S common recall ↑ | Novel S rare recall ↑ | Novel S complete ↑ | Relatives precision ↑ | Relatives complete ↑ |
|---|---|---|---|---|---|---|
| Final | .262 | .905 | .342 | .430 | .587 | .574 |
| Prior only | .259 (−.003 ± .001) | .888 (−.018 ± .003) | .346 | .389 (−.041 ± .016) | **.597** (+.010 ± .001) | .554 |
| Spectrum term + marginal (no kNN) | .189 | .907 | .011 | .310 | .278 | .112 |
| Formula-only MLP (true formula) | .238 | **.913** | .249 | .415 | .436 | .271 |
| Bag-of-peaks probe | .211 | .907 | .108 | .354 | .401 | .290 |
| Formula + probe, no kNN, no encoder | .247 | .906 | .291 | .401 | .463 | .254 |

Within-molecule AUC of true against false bits on novel S: final .913, prior .900, spectrum term .883. On
relatives S they are .980, .975 and .944.

- **Both sources recover the same common bits.** The missed common bits have prior p .035 and spectrum term −.39, so
  both sources say no. Scaling the spectrum term by 0.5 to 3 moves novel S common recall by at most ±.007.
- **On relatives the readout costs precision.** The prior alone has precision .597 against .587 and rare recall .713
  against .686. The readout overrides good neighbours. This is a side finding, outside novel S.
- **A no-kNN, no-encoder baseline nearly ties the encoder on novel S common bits.** The formula plus a linear bag of
  peaks reaches .906. The encoder's advantage on novel S is the kNN prior's rare bits.

## 2. Retrieval: the close relative is fetched but under-weighted

Each spectrum fetches 32 neighbours. Tanimoto is measured to the truth [local].

| Slice | Nearest training | Best of the fetched (max) | Top-1 fetched | Prior-weighted | Fetched max within .05 of nearest | Median rank of the best fetched among 32 | Prior weight on neighbours with a different heteroatom set |
|---|---|---|---|---|---|---|---|
| Novel S | .570 | .476 | .271 | .230 | 51% | 7 | 37.8% |
| Novel M | .549 | .435 | .269 | .227 | 42% | | |
| Relatives S | .822 | .761 | .560 | .452 | 81% | 2 | 18.5% |

The neighbour weights were rebuilt from the saved neighbour ids and scores. The rebuild reproduces the prior to
2e-4. The spectrum term is kept fixed and only the weights change:

| Weighting of the 32 fetched | Novel S precision ↑ | Novel S common recall ↑ | Novel S complete ↑ | Relatives precision ↑ |
|---|---|---|---|---|
| Base, `exp(40·cos)` | .262 | .905 | .430 | .587 |
| Oracle: `exp(Tanimoto/.05)` | **.317** (+.055 ± .003) | **.942** (+.037 ± .005) | **.579** (+.149 ± .026) | .660 (+.073) |
| Heteroatom L1 to the predicted formula, −1 nat per atom | .266 (+.004 ± .002) | .891 (−.014) | .411 (−.019) | .585 |
| Heteroatom L1 to the *true* formula, −2 nats per atom | .271 (+.010 ± .003) | .897 (−.009) | .399 (−.032) | .592 |
| Formula-model likelihood of the neighbour's fingerprint, z-scored, μ .25 | .265 (+.003 ± .001) | .904 | .424 | .589 |
| Spectrum-term likelihood of the neighbour's fingerprint | ≤ base | ≤ base | ≤ base | ≤ base |
| Exact heavy-atom difference, −.5 per atom | .259 (−.002) | .899 | .418 | .585 |
| Molecule-level softmax over all spectra's neighbours | .261 (−.001) | .902 | .434 | .584 |
| Sharpness 20 | .260 (−.002) | .914 (+.008 ± .003) | .456 (+.025 ± .015) | .565 (−.022) |
| Sharpness 20 below the novel median top cosine, else 40 | .262 | .907 (+.002) | .430 | .581 (−.005) |

- **The headroom inside the fetched set is the largest of the study.** The oracle gives +.149 complete on novel S,
  against +.032 for all spectra and about −.01 for the formula stack.
  - A label-leaking bound over all training structures, the 32 nearest to the truth, reaches precision .389 and
    complete .883. The within-fetched oracle is the part reachable without fetching anything new.
- **No hand-built score captures it.**
  - Mass, heteroatom, likelihood and sharpness rules each reach at most +.004 precision, and all of them cost common
    recall.
  - The top cosine separates novel from relatives spectra with AUC .67 only, so a novelty-adaptive sharpness has
    nothing to read.
  - The current spectrum term does not discriminate neighbours, since it was trained as a residual on the prior.
- **So the scorer must be learned on spectrum–structure pairs.**
  - Change 1: replace the weights in `EmbeddingMemory.prior` (`exp(SHARPNESS · cos)`) with a learned score of each
    fetched neighbour.
  - The score compares the neighbour's fingerprint, embedded with the pretrained bit embedding
    (`BitPredictor.embedding` or the decoder's), against the query's pooled peak tokens.
  - The softmax over the 32 is trained toward `softmax(Tanimoto/.05)`, the target `retrieval_loss` already uses, so
    the prior and its target agree.
  - Fetching stays spectrum-cosine. This scores rows the memory already returns; it is not the deferred
    structure-keyed memory.
  - Go bar for an encoder-only screen [est.]: novel S complete ≥ .49 and novel S common recall ≥ .916
    ([Screen round 2](screen-round-2.md) bars). The oracle shows the bar is reachable in principle. How much of it a
    learned scorer recovers is unknown.

## 3. Composition: what the formula knows that the readout does not

- **Formula-only MLP.**
  - Inputs: 38 element-count features (counts, log counts, presence, DBE, H/C, O/C and N/C ratios).
  - Two hidden layers of 512, trained with BCE on 214,988 fold ≠ 0 training structures for 8 epochs, seed 0.
  - Final training BCE .0354. For comparison, the probe's held-out BCE is .0343.
- **Stack.** `final + γ · (formula logit − logit marginal)`.
- **Predicted formula.** Top-1 of `ranked_formulas` from the checkpoint's formula head and kNN votes. It is right for
  .908 of novel S and .969 of relatives S.

| Stack on novel S | Δ precision ↑ | Δ common recall ↑ | Δ rare recall ↑ | Δ complete ↑ | Relatives Δ precision / Δ complete |
|---|---|---|---|---|---|
| True formula, γ .25 | +.0095 ± .0012 | +.002 ± .003 | +.043 ± .005 | −.010 ± .014 | +.0045 / −.048 |
| True formula, γ .5 (cross-fitted γ: +.0111 ± .0016) | +.0132 ± .0018 | −.004 ± .004 | +.066 ± .006 | −.022 ± .018 | +.0011 / −.119 |
| Predicted formula, γ .25 | +.0064 ± .0012 | −.003 ± .003 | +.033 ± .005 | −.010 ± .015 | +.0010 / −.051 |
| Predicted formula, γ .5 | +.0067 ± .0018 | −.017 ± .005 | +.049 ± .006 | −.032 ± .018 | −.0046 / −.125 |
| Predicted formula, wrong top-1 only (29), γ .5 | −.026 | | | | |

The stacked gains land on heteroatom environments. True formula at γ .5, novel S rare bits gained against lost:
S/P/halogen 107/2, N 82/9, O 66/20, C-only 35/13.

Recall of true bits by heteroatom in the bit's environment (novel S):

| Environment holds | True bits (molecules) | Final ↑ | Prior only ↑ | Formula only ↑ | Final + .25 · predicted formula ↑ |
|---|---|---|---|---|---|
| Halogen | 324 (49) | .556 | | .614 | .605 |
| S | 616 (65) | .331 | | .407 | .375 |
| P | 88 (10) | .432 | | .716 | .466 |
| N | 2,978 (231) | .424 | | .322 | .449 |
| C only | 2,921 (316) | .782 | | .747 | .786 |
| Radius-0 S atom bit | 75 | .667 | .600 | .933 | |
| Radius-0 Cl / F / Br bits | 28 / 13 / 8 | .929 / .846 / .875 | | 1.0 / 1.0 / 1.0 | |

- **Reading.**
  - Bits that the composition all but fixes, such as "the molecule has an S or a Cl atom", are missed 7-33% of the
    time on novel S. Relatives S hit them in .95-1.0 of cases.
  - The kNN prior carries composition only through neighbours. 37.8% of the novel S prior weight sits on neighbours
    with the wrong heteroatom set, and the spectrum term is negative on S and halogen environments (−.53 to −.90).
- **Change 2.**
  - Replace the per-bit bias of `BitPredictor.head` with `Linear(formula features → 4,096)`.
  - In training, feed the true formula, swapped for another same-mass candidate from `batch["formula_choices"]` in
    about 10-20% of molecules, so the readout learns how far to trust it.
  - In eval, feed the top-1 of `ranked_formulas`.
  - The weight learns per bit what the post-hoc γ could not: the relatives' complete share fell .05 at γ .25.
- **Counter-evidence.**
  - `subformula-e5` carried the composition implicitly and was level on novel precision (.324 against .324,
    [encoder night](../../ongoing/autoresearch/encoder-night.md)).
  - `formula-bits-e5` predates the kNN prior ([early iterations](../../ongoing/autoresearch/early-iterations.md)).
  - The expected size is small: about +.006 novel S precision and about +.002-.004 over all novel molecules [est.].
    That sits within the novel-wide noise, so read it on novel S rare recall and on S/P/halogen bits.

## 4. Which bits are recoverable, and which are hopeless

True bits on novel S by training frequency and Morgan radius; relatives S in brackets [local]:

| Band | Bits per molecule | Recall ↑ | Misses per molecule |
|---|---|---|---|
| ≥ 50% | 6.0 | .991 (.997) | .05 |
| 20-50% | 2.2 | .956 (.978) | .10 |
| 5-20% | 5.0 | .767 (.940) | 1.17 |
| 1-5% | 6.4 | .522 (.840) | 3.05 |
| < 1% | 8.0 | .189 (.625) | 6.51 |
| Common, radius 0 / 1 / 2 | 6.9 / 5.5 / 0.8 | .966 / .856 / .628 | .23 / .79 / .29 |
| Rare, radius 1 / 2 | 5.6 / 8.4 | .451 / .251 (.816 / .681) | 3.07 / 6.31 |

Common bits on novel S by environment: C-only recall .840 (.48 misses per molecule), N .725 (.28), N+O .550 (.06),
O .886 (.21), S/P/halogen .811 (.07), radius-0 atoms .966 (.23).

Lowest-recall common bits (n ≥ 8, novel S against relatives S):
- `CN` (bit 1163): .18 against 1.0;
- `c(cc)c(O)c` (2766): .36 against 1.0;
- `N` atom type (2929): .39 against .82;
- `c(cc)c(C)c` (2358): .42 against .90;
- `CC` (2440): .44 against 1.0;
- `c(O)(c)c` (322): .50.

The 416 misses spread over 111 bits; the 20 most-missed hold 38%.

Evidence for true bits on novel S (shares, with relatives S in brackets). Support means prior p > .3, or spectrum
term > 1, or formula or probe lift > 1 nat:

| True bits | n | Prior p | Spectrum term | Formula lift | Probe lift | Any support |
|---|---|---|---|---|---|---|
| Common, hit | 3,759 | .64 | +.07 | +.79 | +.46 | .85 (.94) |
| Common, missed | 416 | .035 | −.39 | −.82 | −.34 | **.13** (.16) |
| Rare, hit | 1,531 | .39 | −.27 | +1.20 | +.92 | .81 (.94) |
| Rare, missed | 3,020 | .022 | −1.33 | −.27 | −.31 | .31 (.39); formula alone .24 |

- **Hopeless with today's inputs.**
  - Missed common bits: 87% have no support from any source.
  - Rare radius-2 bits under 1% frequency: 6.5 misses per molecule, recall .19, and no source lifts them.
  - Both are substituent-position and branching environments.
  - The probe's best features for them are chemically sensible but absent in the missed molecules:
    - the loss of 45.06 (C2H7N) for N-methyl bits, mean probe lift on misses −.12;
    - ring fragments near 103-121 for the aryl-carbon bits, −.30.
- **Recoverable.**
  - The quarter of missed rare bits that the formula supports (S, P, halogen and N environments): signal 2.
  - Whatever a better-weighted neighbour supplies: signal 1.

## 5. Peaks: what the bag-of-peaks probe says

- **Probe.**
  - Binary molecule features from up to 4 spectra each: fragment m/z in 0.02 Da bins split by polarity, and
    precursor − m/z losses (0.5-500 Da) in 0.02 Da bins.
  - Only peaks with intensity ≥ 1% of the base peak count. Bins present in ≥ 25 training molecules are kept: 15,824
    features.
  - A linear `EmbeddingBag` to 4,096 logits, trained on 78,518 training molecules with SparseAdam at 3e-4 for 12
    epochs. Held-out BCE fell from .0400 to .0343.
  - The probe was still improving slowly, so it is a lower bound on linear peak information.
- **Stacked on the final logits** (novel S, γ .25): precision +.0030 ± .0007, common −.003 ± .002, rare +.016 ± .003.
  At γ .5, +.0031 with common −.012.
  - With the formula added, `final + .5·formula + .5·probe` is +.012, no better than the formula alone (+.013).
- **What the probe gains is real chemistry, in small numbers.** Novel S, most-gained bits and their top features:
  - aromatic carboxylic acid (3095): loss 44.00 (CO2) and loss 18.02;
  - S-methyl (394): loss 48.00 (CH3SH);
  - S atom (97): negative-mode fragment 57.98 and loss 58.98;
  - N (2671): fragment 60.06;
  - `C(C)(C)c` (1804): fragment 120.04 and loss 42.04.

  These are 2-4 molecules each, 203 gained against 140 lost true bits in all.
- **Reading.**
  - The encoder already extracts what a linear exact-mass lookup can: the spectrum term alone and the probe alone
    both reach novel S common recall .907.
  - A finer mass grid, subformula tokens or a direct per-bin readout would not add much. This matches the level
    `ppm`, `subformula-e5` and dense-grid runs.

## 6. Metadata, size and library

OLS on novel S (n 316, HC1 errors). Coefficient (t); every row is controlled for the others and for library:

| Term | Common recall ↑ | Missed common ↓ | Precision ↑ |
|---|---|---|---|
| kNN top-1 Tanimoto, +.1 | **+.025 (6.6)** | **−.36 (−6.5)** | **+.031 (12.4)** |
| Nearest training Tanimoto, +.1 | +.019 (2.7) | −.11 (−1.1) | +.019 (5.4) |
| Atoms, +1 | −.005 (−2.9) | +.147 (5.8) | +.010 (10.2) |
| log2 spectra used, log2 peaks | +.005 (0.8), +.009 (1.9) | −.07 (−0.9), −.11 (−1.8) | +.001 (0.3), +.007 (2.6) |
| Collision energy /10 eV, energy known | −.010 (−1.6), +.001 (0.0) | +.10 (1.6), +.13 (0.3) | −.002 (−0.6), −.029 (−1.7) |
| Negative mode share, timsTOF | +.019 (1.1), −.027 (−0.6) | −.15 (−0.6), +.46 (0.6) | −.005 (−0.6), +.019 (0.8) |
| Any S, P or halogen; N count | −.024 (−1.9); −.003 (−0.6) | +.22 (1.2); +.07 (1.1) | +.008 (1.2); +.009 (3.5) |
| Library dummies (gnps, massbank, mona, riken against enveda) | |t| ≤ 1.2 | |t| ≤ 1.0 | |t| ≤ 1.2 |

Raw splits on novel S, complete share:
- retrieved top-1 Tanimoto < .3 (198 molecules) .33; .3-.6 (101) .63;
- atoms ≤ 9 .67, 10-14 .49, 15-19 .31;
- CHO only .57, N without S/P/halogen .43, S/P/halogen .34;
- riken .54, massbank .47, mona .42, gnps .37;
- several collision energies .50 against one .40, which vanishes once controlled.

Retrieval quality and size are the only strong axes. Library, instrument, adduct and energy are not worth an
encoder input.

## 7. What separates the novel S molecules found from those missed

`full-d512-e5`, 81 novel S molecules, 20 with p̂ > 0 (mean ± SE) [local]:

| Measure | Found (20) | Not found (61) |
|---|---|---|
| p̂ | .184 ± .028 | 0 |
| Missed common / missed rare bits | 0.50 ± .19 / 4.8 ± .5 | 1.39 ± .19 / 12.1 ± .5 |
| Complete (final) / complete (prior only) | .65 / .60 | .31 / .23 |
| Rare recall | .53 ± .05 | .25 ± .02 |
| Retrieved top-1 Tanimoto / prior-weighted Tanimoto | .39 ± .04 / .31 ± .03 | .22 ± .02 / .19 ± .01 |
| Nearest training Tanimoto | .60 ± .01 | .54 ± .01 |
| Atoms | 11.5 ± .8 | 15.2 ± .4 |
| Formula top-1 right | 20 of 20 | 50 of 61 |
| Spectra available / used / mean peaks | 12.1 / 3.3 / 26 | 5.9 / 2.3 / 51 |
| Precision | .29 ± .03 | .26 ± .01 |

- Found rate by nearest band: < .5, 2 of 24; .5-.6, 8 of 25; ≥ .6, 10 of 32.
- By missed common bits: 0, 13 of 32 (.41); 1, 5 of 25; ≥ 2, 2 of 24.
- **The found molecules are the ones whose prior is already right.** Prior-only completeness is .60 against .23,
  and the retrieved neighbour is close.
- Precision barely differs (.29 against .26), which is why precision is a poor proxy here.
- They are small, with fewer true rare bits (11.7 against 16.2).
- None has a wrong formula.
- The two encoder-side differences that can be changed are retrieval weighting (signal 1) and the rare
  heteroatom bits plus the formula (signal 2).

## Ruled out here

- **Adaptive kNN sharpness, a mass-difference weight, a molecule-level neighbour softmax, and heteroatom or
  likelihood re-scoring of neighbours by hand:** each ≤ +.004 precision with common-recall losses (section 2).
  The mass bias also ran as `gate-mass` (level).
- **Exact fragment and loss bins as extra evidence:** +.003 (section 5).
- **Spectrum-term scaling:** a weight of 0.5-3 on the readout moves novel S common recall by at most ±.007.
- **Library, instrument, adduct, polarity, collision energy and spectrum count as encoder inputs:** not significant
  once retrieval quality and size are controlled (section 6). Spectrum count matters at validation through the prior
  average (signal 3), not as a feature.

## Reproduction

Scripts and outputs are in `outputs/analysis/novel-signal/` (copied from the session scratchpad). The checkpoints
predate the removal of the pair bias, so run the inference scripts with
`PYTHONPATH=outputs/experiments/encoder-screen/base` (the encoder-screen-base code), or from that folder, under
`OMP_NUM_THREADS=4 nice -n 19`.

| Script | Does |
|---|---|
| `common.py` | Loading, slices, token metrics, paired SE |
| `ns1_infer.py <ckpt> <out> <molecules>` | CPU encode of the fold-0 validation: final logits, prior, spectrum term, truth, kNN summaries, spectra rows (about 3 min, 8 GB peak) |
| `ns11_infer_neighbours.py` | The same, also saving each spectrum's 32 neighbour ids and scores |
| `ns14_all_spectra.py`, `ns14b_compare.py` | The same with all spectra (≤ 16) per molecule, and the paired comparison (8.7 GB peak) |
| `ns1b_formula_pred.py` | Top-5 formulas from `ranked_formulas` |
| `ns2_sources.py` | Section 1: prior, spectrum and scaled rankings, AUC |
| `ns3_envs.py`, `ns3b_families.py`, `ns9_elements.py`, `ns13_support.py` | Sections 3-4: Morgan environments per true bit, recall by band, radius, family and element, evidence support |
| `ns4_formula.py`, `ns4b_stack.py`, `ns8_proxy.py` | Section 3: formula-only MLP and stacks (true and predicted formula) |
| `ns5_peakprobe.py`, `ns5b_probe_eval.py` | Section 5: bag-of-peaks probe and stacks (18 min, 6 GB) |
| `ns6_meta.py` | Section 6: metadata splits and OLS |
| `ns7_found.py` | Section 7, on `full-d512-e5` encoded by `ns1_infer.py … 512` |
| `ns10_oracle_prior.py`, `ns12_reweight.py`, `ns12c_consistency.py`, `ns12d_sharpness.py` | Section 2: Tanimoto gaps, oracle and hand-built neighbour weightings |

`ns8_proxy.py` also prints a Poisson p̂ proxy (×.61 per missed common bit, ×.77 per missed rare bit). It rewards
rare-for-common swaps that lost real p̂ in [Novel bit misses](novel-bit-misses.md), for example prior-only scoring
at ×1.07, so it is not used above.
