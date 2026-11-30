# Training the encoder for identity (research, 2026-11-13)

How to train the spectrum encoder so that it comes closer to the perfect encoder: a spectrum maps to its molecule,
its spectra land together, its molecule is the nearest structure among all same-formula isomers whether measured or
not, the representation can rebuild the structure, and belief spreads where isomers cannot be told apart. Read-only
on code and run outputs; three CPU probes on saved caches; nothing trained. Code revision `2227ec1` plus working
changes. Context: [gap to the top](../review/2026-11-12-gap-to-top.md),
[failure analysis](../review/2026-11-12-failure-analysis.md), [rank-loss screen](../../validation/runs/rank-loss-screen.md),
[fragment scorer](../../validation/runs/fragment-scorer.md), [same-molecule retrieval research](same-molecule-retrieval-research.md).

Tags: **[probe]** measured in this session, **[local]** from repo docs or code, **[memory]** literature recalled and
not re-read, **[est.]** my estimate.

**Status, 2026-11-14.** Design 1 ran and is kept: the simulated-fragment stage gains +.009 novel bit recall and
+.02 isomer reciprocal rank in the screen (between the go and stop bars of section 3) and reaches the fine-tune
(found 19.7% against 17.3%). Design 3 (isomer likelihood, weight .1, learned temperature) broke calibration and was
stopped; design 2 ran as per-peak targets inside the simulated stage and lost. Results: [simulated-fragment
stage](../../validation/runs/simulated-fragments.md).

## Verdict

- **The objective is not what holds the encoder back; its reach is.** The Morgan target separates isomers almost
  perfectly, and nearly every on-bit of a truth already discriminates it from some mined isomer. What fails is the
  prediction on molecules far from the library: isomer reciprocal rank follows bit recall, and bit recall follows the
  nearest training similarity. The encoder reads structure through library neighbours, and nothing in any stage
  shows it a structure that has no spectrum.
- **Top design: simulated-fragment pretraining.** Replace the structure-free stage 1 signal with spectra simulated
  from the exact-mass fragment tables of unmeasured PubChem structures (our own one- and two-bond cut enumerator,
  sampling rates fitted on our labelled spectra), trained with the fine-tune's own fingerprint and formula losses.
  The encoder gets what the decoder already has: millions of structures.
- **Second: peak-level fragment targets** on the labelled spectra. **Third: an isomer-normalised fingerprint
  likelihood** on a separate readout, cheap and small.
- **First experiment:** one simulated stage on 1M structures from `pre-512-gems-3p-cool`, then the standard screen
  and the mined-isomer validation. About one day of code, about 1 h of GPU, 10 min of CPU.

## 1. Diagnosis

### The fingerprint target separates isomers; the prediction does not reach it [probe]

`outputs/training/rank-candidates-20k` (truth plus about 31 mined negatives per structure, 4,096-bit Morgan), joined
to the per-molecule rows of `rank-baseline-encoder-screen-512-gems-3p` (1,957 validation molecules with candidates):

| Quantity | training structures (19,208) | validation (1,803) |
|---|---|---|
| Truth on-bits, mean | 46.2 | 45.1 |
| Truth on-bits shared by every candidate, mean | 1.8 | 1.7 |
| Truth on-bits that differ from at least one candidate | 44.4 | 43.4 |
| Tanimoto of the nearest isomer, median | .60 | .66 |
| Tanimoto of the 16 nearest isomers, median | .35 | .375 |
| Differing bits to the nearest isomer, median | 21 | 16 |
| Molecules with any candidate of identical fingerprint | 1.6% | 1.7% |
| Reciprocal rank with the true fingerprint, ties against the truth ↑ | .990 | .991 |

- "Isomers collide in Morgan space" holds for single bits, not for the vector. A correct fingerprint ranks the truth
  first for 98%. The BCE is therefore not blind to isomers: 43 of 45 on-bits are discriminating.
- The baseline's .518 (novel .393) against an oracle of .99 is a prediction gap, not a target gap.

### Isomer rank follows bit recall, and bit recall follows the library [probe]

Same rows, `fingerprint_rr` of the baseline (cosine of predicted probabilities against candidate bits):

| Bit recall (top 64) | molecules | isomer reciprocal rank ↑ | truth first ↑ |
|---|---|---|---|
| ≤ .4 | 147 | .121 | .02 |
| .4-.6 | 470 | .293 | .13 |
| .6-.8 | 560 | .526 | .34 |
| .8-.9 | 348 | .643 | .46 |
| > .9 | 432 | .790 | .67 |

| Nearest training Tanimoto | molecules | isomer reciprocal rank ↑ | bit recall ↑ |
|---|---|---|---|
| ≤ .4 | 93 | .143 | .42 |
| .4-.5 | 191 | .322 | .51 |
| .5-.6 | 258 | .372 | .59 |
| .6-.8 | 761 | .541 | .72 |
| .8-1 | 464 | .628 | .81 |
| 1 (same fingerprint in training) | 190 | .741 | .95 |

- Spearman of the isomer reciprocal rank with bit recall: **.60**; with the nearest isomer's Tanimoto: **−.08**. How
  close the isomers are does not predict failure. How well the encoder reads the molecule at all does.
- The reading comes from the kNN prior. The spectrum term alone retrieves almost nothing (novel best .167 against
  .379 with the prior [local, [same-molecule retrieval research](same-molecule-retrieval-research.md)]). The prior
  is spectrum against spectrum over 270k labelled structures, so a molecule away from the library gets a blend of
  other molecules' bits.
- A margin problem exists too, but it is the smaller part: with recall above .9 the truth is first for .67.

### Exact fragment masses are evidence the encoder is never taught to read [probe, local]

`probe-fragment-tokens-training-20k`, 3,000 sampled molecules, up to 128 peaks each (4 spectra × 32 strongest):

| Peaks matched by a one- or two-bond cut (±2 H, 10 ppm) | share of peaks | share of √intensity |
|---|---|---|
| truth | .44 | .57 |
| its 16 nearest isomers, mean | .31 | .40 |
| truth, intact / one cut / two cuts | .03 / .18 / .23 | .08 / .25 / .24 |
| matched by the truth and by under a quarter of the nearest isomers | .06 | — |

- Our own enumerator explains over half of the signal of a real spectrum from the structure alone. That is enough
  overlap to simulate from, and enough labelled peaks (about 39 per molecule) to supervise per peak.
- Matching alone separates isomers weakly: only 6% of peaks are specific to the truth. This is why the fragment
  scorer saturated in its first epoch (held-out MRR .537 → .548 over ten epochs, board class 2 .356 against cosine
  .342). The channel is independent of the fingerprint (rank correlation .23 [local]) but shallow as a bare match.
- Honest ceiling: many isomers explain the same peaks with fragments of the same formula. For those the spectrum
  cannot decide, and the goal's last bullet (spread belief, let priors break ties) applies.

### What limits the encoder from the goal

| Goal | Limit today | Evidence |
|---|---|---|
| Its molecule is the nearest structure, measured or not | Structure knowledge is a neighbour blend over 270k measured structures; no stage shows a structure without a spectrum | recall and rank by nearest similarity above; stage 1 is structure-free |
| Spectrum → molecule from the peaks | The direct path is a linear read of peak tokens under a pooled, molecule-level loss; no peak is ever told which substructure it is | spectrum term alone .167; fragment evidence unused |
| Spectra land together | Holds within an adduct (.90), fails across adducts (≤ .05) | [local]; not addressed here |
| Carries enough to rebuild | Bit recall .59 on novel molecules; the decoder's tokens are the same bits | failure analysis |
| Spread belief over isomers | Bits are independent marginals; no candidate set enters training | third design |

### Why the from-scratch graph ranker did not learn

1. **It learned the formula rows and nothing else.** Uniform over 31 candidates is 3.43; uniform over the 26 that
   remain once the 5 other-formula rows are pushed down is ln 26 = 3.26. The curve stopped near 3.2.
2. **Its gradients cancel on isomers.** Same-formula candidates have the same atom multiset, and two graph layers
   with a pooled readout give them near-identical vectors at initialisation. A listwise gradient is the
   posterior-weighted difference between candidate representations, so it is near zero until the tower already
   separates them. There were no easy same-formula negatives to start from: 16 of 31 were the nearest isomers.
3. **The alignment it needed is arithmetic that attention does not discover.** Telling isomers apart means knowing
   which sub-graphs have masses that equal peaks, a subset sum over atoms. The fragment scorer learned in one epoch
   because that sum was computed outside the network. The ranker's atoms carried no mass and no fragment wiring.
4. **It never saw the encoder's best structural evidence.** It attended to `tokens.spectrum` (mixed peak tokens).
   The kNN prior, which carries the bits, lives only in the bit tokens and logits.
5. **Scale.** 2,000 steps × 16 lists is 1.6 passes over 20k molecules, at weight .02 under log(1 + CE); published
   spectrum-graph models train for hundreds of thousands of pairs with in-batch negatives [memory]. The run then
   died on a CUDA driver error (exit 139), so there is no late verdict either.

A repeat would need bit tokens as input, the pretrained `GraphDenoiser` as the tower, fragment wiring and in-batch
negatives. I would not repeat it: a ranker tower trains a ranker. The designs below put the signal on the encoder's
own output.

## 2. Designs, ranked

### Design 1: simulated-fragment pretraining

**Idea.** One change: the encoder's pretraining data become spectra simulated from structures. Every unmeasured
structure, and every unmeasured isomer, becomes a training molecule with exact labels.

| Item | Setting |
|---|---|
| Stage | Stage 1. First experiment: a stage after `pre-512-gems-3p-cool`, so the screen compares like with like. If it passes, run it without GeMS to see whether the ELECTRA stage can be dropped |
| Structures | `data/prepared/pretraining-v1.1-4a732d200b2c` (4.38M PubChem structures, every labelled key excluded, so validation stays clean). First experiment: 1M, drawn by formula group so that each batch holds at least two isomers of a formula, mass distribution matched to the test adduct windows |
| Structure side | No tower. The structure is its Morgan fingerprint and formula, as in the fine-tune. The simulator is `fragment_table` in `src/enveda_casmi/inference/fragments.py` (exact-mass one- and two-bond cuts with cut traits) |
| Simulator | Per structure, 1-4 spectra: a test adduct, a collision energy, then peaks drawn from the fragment table with the empirical rate of each (cuts, ring cut, hetero cut, heavy-atom share) class, hydrogen shift and carrier, all fitted once on the truths of `probe-fragment-tokens-training-20k`. Add unexplained peaks at the measured rate (56% of peaks) as random sub-formula masses of the molecule, mass error from the empirical ppm distribution, intensities from the empirical rank profile per cut class. Peak counts follow the real distribution |
| Objective | The fine-tune's own losses on the direct path: `F.binary_cross_entropy_with_logits` on `BitPredictor.logits` with the marginal as the prior (weight 1), and the formula loss (.01). No memory, no retrieval loss, no temperature. Positives and negatives are the bits themselves; isomers enter as other molecules of the batch with the same precursor mass |
| Hand-off | Stage 2 loads the backbone and the predictor's `norm` and `head` (the direct path is what this stage trains) |

**Classes.**
- *Class 1:* no direct effect. The memory space is re-formed in stage 2 as today. The precursor token is trained
  for bits from peaks, which is the feature the retrieval loss already shapes. Check same-molecule retrieval and the
  timsTOF set (see the first experiment).
- *Class 2:* the target. Truths away from the library are where bit recall, the pre-ranker and the cosine fail
  (board rows: recall .59 against .76 [local]). The simulated molecules are pool rows by construction.
- *Class 3:* the decoder's bit tokens are these bits and its spectrum tokens these peak tokens. Better novel recall
  is the measured driver of novel p̂. The decoder already trains on these structures; the encoder would now too.

**Shortcut risks.**
- *Simulator regularities:* clean cuts only, no rearrangements. Countered by the unexplained peaks and by fitting
  every rate to real matches; the fine-tune on real spectra follows.
- *Enumeration leak:* a full fragment list spells out the structure. Sample sparsely to real peak counts.
- *Intensity as a cut-count code:* draw intensities from the empirical profile with noise, never from the cut class
  alone.
- *Washing out:* the pattern of every earlier pretraining (more GeMS passes gave nothing after fine-tuning). The
  difference is that this stage teaches the fine-tune's own task on sixteen times the structures. The screen decides.
- *Licence:* no external simulator (the open ones are trained on NIST [local,
  [pretraining alternatives](pretraining-alternatives/INDEX.md)]); the enumerator is ours, PubChem is public domain.

**Cost.** Fragment tables at about 3,300 structures/s on 4 workers (the 20k token build: 630k candidates in
3 min 13 s [local]): 1M in 5 min, 4.38M in 22 min. Training is the screen's step without the memory: 2M simulated
spectra per pass is about one screen epoch (5-6 min); three passes about 20 min. Memory as the screen, under 24 GB.

### Design 2: peak-level fragment targets

**Idea.** Replace the implicit, pooled attribution of bits to peaks with explicit targets: each matched peak is told
which substructures its fragment contains.

| Item | Setting |
|---|---|
| Stage | Stages 2 and 3, on real labelled spectra; the same targets are exact and free on design 1's simulated spectra |
| Structure side | Fragment tables of the labelled structures. Per fragment, the truth's Morgan bits whose whole atom environment lies inside the fragment (RDKit `bitInfo`) |
| Objective | For every peak that a truth fragment matches (fewest cuts; ties take the union), BCE between that peak's 4,096 logits (`BitPredictor.head` before pooling, already computed) and the fragment's bit set. Mean over matched peaks, weight .5. The pooled molecule BCE stays as the output loss |
| Isomer score from the same head | For a candidate, the mean over peaks of the best log-likelihood among its fragments at that peak's mass, a learned constant for unmatched peaks. Mass does the wiring, the peak logits do the reading; no new parameters |

**Classes.**
- *Class 1:* none directly; it acts on peak tokens before pooling, not on the query's objective.
- *Class 2:* a second, candidate-conditioned score from the encoder itself, on the channel that is independent of
  the cosine (.23). It replaces the fragment scorer's 15 hand features with the encoder's reading.
- *Class 3:* the spectrum tokens the decoder attends to become localised ("this peak is this substructure"), and
  generated candidates can be scored by the same function.

**Shortcut risks.** Ambiguous matches (several fragments at one mass) make noisy positives. Peak logits could
learn the fragment's formula only; the bits inside the fragment are the test. 56% of peaks get no target.

**Cost.** Tables for 270k structures in under 2 min on 4 workers; a cache of a few GB (fragment mass plus a bit
mask over the molecule's on-bits). Matching at collate time is a `searchsorted` per spectrum. No extra GPU memory:
the per-peak logits exist today.

### Design 3: isomer-normalised fingerprint likelihood

**Idea.** Keep the Bernoulli likelihood of the fingerprint, but normalise it over the molecule's candidates
instead of over all fingerprints. The gradient on bit b becomes (posterior mean of b over candidates − truth), so
shared bits cancel exactly.

| Item | Setting |
|---|---|
| Stage | Stages 2 and 3 |
| Structure side | Candidate Morgan bits from `rank-candidates-20k` (already stored); extend the miner to all training structures |
| Objective | CE over the truth, its 31 mined candidates and the batch's other truths, of s(c)/τ with s(c) = Σ_b [c_b log p_b + (1 − c_b) log(1 − p_b)], τ learned from 4; weight .1 |
| Head | A separate linear readout on the same pooled peak features plus the detached prior logit, not the token head |

**Why third.** The probes say the objective is not the main limit, and it has history: a contrast on the token head
lowered bit precision by .02 with no gain in found, and the unnormalised Σ c·logit form drove logits to extremes
([token-head contrast](token-head-contrast.md)). The separate readout avoids the head damage, and the Bernoulli
normaliser bounds the logits. It targets the 432 high-recall molecules where the truth is first for only .67, and it
gives the calibrated posterior over isomers that the goal's last bullet asks for.

**Classes.** *Class 1:* none (prior detached). *Class 2:* a calibrated candidate posterior for the scorer.
*Class 3:* none by construction; any effect on the token head through shared features must be checked on bit
precision and true mass. **Cost:** 32 × 4,096 per molecule, negligible.

### Not proposed

- A single-vector structure tower: E1 found the truth's key first for 3.2%, and joint embeddings gain little on
  same-formula candidates (JESTR 11.85, MIST 9.57, MVP 13.96 [local]).
- A graph ranker attached to the encoder: section 1.
- Same-molecule or cross-adduct contrast: a class-1 margin lever, real but worth at most .005-.04 of the gap.

## 3. First experiment: simulated-fragment stage, then the standard screen

| Step | What | Where | ETA |
|---|---|---|---|
| 1 | Rate tables from the 20k truths; simulate 1M structures (seed 20261101) | CPU, 4 workers | 10 min |
| 2 | Realism read, no training: `encoder-screen-512-gems-3p` on simulated spectra of the 2,048 validation structures | GPU | 2 min |
| 3 | Simulated stage: three passes from `pre-512-gems-3p-cool/encoder.pt`, screen learning-rate schedule | GPU | 20 min |
| 4 | Encoder-only screen exactly as `encoder-screen-512-gems-3p` (4e-4, 2,048 validation molecules, 5 epochs) | GPU | 28 min |
| 5 | `validate_rank_baseline.py` on the final checkpoint against `rank-candidates-20k` | GPU | 2 min |

Code: a simulated-spectrum dataset, a pretraining module that reuses the fine-tune losses, the head hand-off; about
one day. GPU about 1 h in total, to be queued behind whatever holds the GPU.

**Realism read (step 2).** Diagnostic, not a gate on the idea: if bit recall on simulated spectra of validation
structures is at the marginal's level, the simulator is off the real distribution; fix the rates before step 3.

**Thresholds, fixed now.** Final epoch, paired by molecule against `encoder-screen-512-gems-3p`. The novel isomer
rank has a standard error near .012 unpaired (938 molecules, sd .36).

| Signal | Class | Baseline | Go (all must hold) | Stop |
|---|---|---|---|---|
| Isomer reciprocal rank, novel ↑ | 2 | .393 | ≥ .423 | < .408 |
| Bit recall, novel ↑ | 2, 3 | .595 | ≥ .615 | < .605 |
| Isomer reciprocal rank, all / relative ↑ | 2 | .518 / .633 | ≥ .518 / ≥ .623 | relative < .613 |
| True mass, all / novel ↑ | 3 | .503 / .371 | ≥ .495 / ≥ .371 | all < .487 |
| Bit precision, novel ↑ | 3 | .372 | ≥ .367 | < .362 |
| False-token strength, novel ↓ | 3 | .258 | ≤ .268 | > .278 |
| Formula top-1 ↑ | 1, 2, 3 | .902 | ≥ .892 | < .882 |
| Retrieval loss (`val/retrieval`) ↓ | 1 | .0947 | ≤ .099 | > .104 |

- **Go:** every row. Then a stage-3 fine-tune with the matched decoder, and the simulated stage without GeMS.
- **Stop:** the novel isomer rank and novel bit recall both in the stop column, or any no-regression row in it.
- **Between:** one revision of the simulator (unexplained peaks, intensities), then decide on the same table.

**What the screen cannot measure, and what would.**

| Signal | Class | Needs |
|---|---|---|
| Same-molecule spectra still retrieve each other (hit@1 .86 any reference, .90 same adduct, .72 per molecule at stage 3) | 1 | `probe_same_molecule.py` on the screen checkpoint, minutes of GPU; no drop beyond .01 |
| Class 1 at test conditions (timsTOF queries against public references, encoder .940) | 1 | `probe_class1_timstof.py`, and the timsTOF set through real inference after a fine-tune |
| Novel p̂, p̂ and fine-tune true mass | 3 | A stage-3 fine-tune and the decoder benchmark on the 503 molecules, paired; only after a go |
| Board class-2 rows and the merged list | 2 | The candidate-table chain on the fine-tuned checkpoint |
| Whether the spectrum tokens still condition the decoder | 3 | The same fine-tune; the screen sees bits, not generation |

## Probes

Session scratch scripts, not kept; each is a few lines of NumPy and Polars on 4 threads, under 1 GB:

- Candidate statistics: `outputs/training/rank-candidates-20k/candidates.npz` (packed fingerprints by `offsets`,
  truth first), popcounts of XOR, AND and OR against the truth.
- Join to `outputs/training/rank-baseline-encoder-screen-512-gems-3p/validation/epoch-0.parquet` on `structure`,
  rows with `rank_candidates > 1`, binned by `bit_recall` and `nearest`.
- Match coverage: `outputs/training/probe-fragment-tokens-training-20k` (`candidates.npy` feature 0 `matched`, 1-3
  intact and cuts; `mask.npy`; `peaks.npy` feature 0 as the weight; truth is each molecule's first row), 3,000
  molecules, seed 0.
