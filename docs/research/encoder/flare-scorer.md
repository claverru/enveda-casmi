# FLARE-form spectrum-structure scorer (design, 2026-11-15)

Lever 2 of the [gap review](../review/2026-11-15-gap-to-top.md#2-native-class-2-evidence): a candidate-conditioned
score trained on real spectra against same-formula isomers, entering the version-5 rerank fusion as one feature.
State, commands and the no-go result: [run log](../../validation/runs/flare-scorer.md).

## Source

FLARE (Chen, Rushing, Hassoun, [bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.01.27.702086)): peak
tokens are MIST-rule subformulae (element counts plus intensity, no m/z), a 2-layer transformer; atoms come from a
3-layer GCN; the score is FILIP's token-wise max alignment (each peak's best atom, each atom's best peak, averaged);
symmetric in-batch InfoNCE, τ .0228. MassSpecGym rank@1 43.15% on mass candidates, 22.66% on formula candidates
(JESTR 15.13 / 11.85, MIST 14.64 / 9.57), read from the preprint text and the code on 2026-11-15.

- **Licence:** the code lives only on Hugging Face (`HassounLab/FLARE`); its README says MIT but no `LICENSE` file
  exists. So nothing is copied: `src/enveda_casmi/flare/` is our own implementation of the mechanism, on our MIST
  annotation port (MIT) and our graph tables. The released checkpoint is not used.
- **What the 43% is not:** FLARE annotates peaks with the *true* formula, also on mass candidates, and trains with
  in-batch negatives only. Our lists are 90% same-formula isomers, so the comparable number is the 22.66%, and
  isomer negatives are the part FLARE lacks (JESTR gains +5.7 to +11.4 points from them).

## Different from the closed attempts

| Closed line | Why it stopped | Here |
|---|---|---|
| [Fragment scorer](../../validation/runs/fragment-scorer.md) (+.037 on 359 board class-2 rows, stopped by the user) | Graph-free: hand-made one- and two-bond cut descriptors, 20k molecules, pool negatives by Tanimoto and at random with none chosen for COCONUT membership, read on board rows that are 78% non-COCONUT, never on top of GLACIER | Atom embeddings instead of cut enumeration (no ring-system ceiling of two cuts), 281k molecules, COCONUT isomers among the negatives, read on COCONUT-truth rows on top of version 5 |
| [Closing-the-gap proposal](../review/2026-11-13-closing-the-gap.md) (`explained` wiring) | Never built beyond the graph-free test; needed a fragmenter in the loop | No fragmenter: the peak-atom wiring is learned from subformula tokens, so scoring a candidate is one small GNN pass |
| Learned spectrum comparator (bet 2, +.005) | Compared the measured spectrum with GLACIER's *simulated* one, on simulated families | Reads the measured peaks against the candidate graph directly; trained on real spectra only |
| Isomer-contrastive GLACIER, pool rows as simulated memory | Simulated spectra carry no isomer signal the real ones lack | No simulated spectrum anywhere |

## Architecture

`s(spectra, candidate) → scalar`, comparable across the same-formula candidates of one molecule. 3.4M parameters,
width 256.

| Part | Form |
|---|---|
| Peak tokens | Per spectrum the 32 strongest peaks that MIST's 20 ppm rule assigns a subformula of the candidate's formula (from the 50 strongest; 23 on average). Token = subformula and neutral-loss element counts (linear and log), square-root intensity, adduct and 10 eV energy-band embeddings. No m/z, no mass error |
| Spectrum encoder | 1-4 spectra of the molecule as one token set (≤ 128), 2 pre-norm transformer layers, 4 heads |
| Atom encoder | Atom table (element, degree, hydrogens, charge, aromatic, ring; no stereo) and bond table (order, ring), parsed from SMILES by one RDKit path for truths and decoys; 4 residual message-passing layers with bond embeddings |
| Alignment | Cosine of every peak with every atom. `explained` = intensity-weighted mean over peaks of the best atom; `covered` = mean over atoms of the best peak; score = (explained + covered) / 2 × learned scale (start 20). No graph-only and no spectrum-only term |

At inference the peaks are annotated once per candidate formula of the molecule, so nothing uses the true formula.
A molecule with more than four spectra is scored in groups of four and averaged.

## Training data

`scripts/adhoc/build_flare_cache.py`, 5.5 min of CPU; counts in [ongoing](../../validation/runs/flare-scorer.md#cache).

- **Spectra:** the MIST fine-tune's rows: fold-0 training spectra with a test adduct, every library, minus the
  21,377 held-out structures of the GLACIER fine-tune (fold-0 validation and `probe-isomer-negatives-20k`).
  A molecule is structure × library; each step draws 1-4 of its spectra.
- **Positive:** the labelled structure.
- **Negatives, 15 per molecule, all with the truth's formula:**
  - up to 7 COCONUT members: the 16 nearest by Tanimoto among up to 512 COCONUT pool rows of the formula, mined
    here with `mine_glacier_decoys.py`'s code. The Tanimoto-hard decoys alone are 2% COCONUT.
  - the rest from the 16 Tanimoto-hardest pool isomers (`glacier-decoys`).
  - Both exclude the truth's key, held-out keys and the validation readout's candidates.
- **Not in the first run: the version-3 shortlist's confusers.** Honest version-3 lists exist only for the 990
  validation molecules; the training-molecule lists on disk (`probe-training-lists-s3`) come from an older
  in-sample encoder, the over-trust path the [stage-4a audit](stage4-4a-audit.md) found. If the first test passes,
  the scorer is fine-tuned 5-fold on the validation lists' confusers.
- **Weights:** COCONUT truths count 3 (15% of molecules, the hidden population).

## Loss

Listwise softmax over the 16 candidates, target the truth. No in-batch negatives: other formulae are trivially
separable by the tokens.

## Use in the fusion

One feature, `flare`: the score standardised within the row's open-regime union (missing = 0), added to version 5's
conditional logit (`score`, `unscored`, `prior`, GLACIER statistics, MIST cosines, memberships). The matched regime
and rank 1 above the gate are untouched. `score_flare_candidates.py` writes the feature,
`probe_flare_rerank.py` refits 5-fold by structure.

## First test

On the 990 validation molecules outside MassSpecGym, version 5 with and without `flare`.

| Go only if all three hold | Rows |
|---|---|
| Class-2 MRR@25 on COCONUT-truth rows +.04 paired | all class-2 COCONUT truths (322 rows); the 137 novel and the 30 novel undocumented ones are reported beside it, the 30 cannot decide alone (paired sd .020) |
| [Board-tracking metric](../evaluation/board-like-metric.md#coconut-split-of-the-rerank-versions-2026-11-15) (.17/.45/.38, class 2 = novel undocumented COCONUT) not lower; board-like reported | 526 rows |
| Spectrum-blind control at chance: the same model trained on spectra rolled to the next molecule ranks the truth no better than a random order, and adds nothing to version 5 | same rows |

During training the held-out read (structures with id divisible by 64, 16 candidates) gives the same control every
epoch: with rolled spectra the truth-first rate must stay at 1/16.

## Cost

| Item | Cost |
|---|---|
| Cache | 5.5 min CPU, 4 processes, under 15 GB, 1.3 GB on disk |
| Training, 30 epochs of 276k molecules, and the 5-epoch control | 25-65 min of GPU by operation count; not profiled on the GPU yet ([ongoing](../../validation/runs/flare-scorer.md#profile)) |
| Scoring 680k validation candidates | minutes on the GPU |
| Refit | about 15 min CPU |
| Kaggle inference, if adopted | one GNN pass per candidate of the open-regime union (median 475, cap 2,000) and one annotation per candidate formula; seconds per molecule on a T4. Weights about 13 MB |

## Risks

| Risk | Sign | Guard |
|---|---|---|
| Library-membership shortcut (truths are library structures, decoys pool rows) | Blind control above chance | One SMILES path, no stereo; the control decides; if above chance, subtract it |
| Scores across formulae are not trained to be comparable | Gain only on rows with one formula | Row standardisation; `score` and `unscored` keep the formula evidence; other-formula negatives if needed |
| Regio-isomers with identical subformula sets | No gain on those rows | Shared ceiling with the forward models; intensities are the only signal |
| Two thirds of training molecules are synthetic | Held-out COCONUT rank below the rest | COCONUT weight 3 and COCONUT negatives; read COCONUT truths separately every epoch |
| Validation gain not reaching the board | — | No prior enters the score; decided on COCONUT-truth rows; fuse at ranks 2-25 first |
