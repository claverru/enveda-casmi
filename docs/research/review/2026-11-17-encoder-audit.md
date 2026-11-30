# Encoder, MIST and retrieval audit (2026-11-17)

Read-only audit of the spectrum side: the encoder, MIST, their blend and the retrieval that consumes them. Nothing
was run; no parquet or npz was opened. Tags: **[code]** read in the source at the cited line, **[doc]** a doc line
opened for this audit, **[digest]** a doc number relayed by a sub-read and not re-opened, **[lit.]** a page fetched
today by a sub-read, **[second-hand]** a search summary or recalled claim, **[est.]** my estimate. Flaws are
**CONFIRMED** only when the code fact was read here; the size of the effect is stated separately.

## Verdict

- **The largest unmeasured risk is the adduct mix, not the architecture.** The held-out Enveda timsTOF release is
  40% `[M-H2O+H]+`, 14% `[M+NH4]+`, 13% `[M-2H2O+H]+` and 8% `[M-H2O-H]-` by spectra [doc]. Our `enveda-180`
  training rows have none of the three water-loss adducts [doc]; the kNN bank almost never returns another adduct's
  rows [digest]; MIST's fine-tune holds them only thinly and its isomer probes read `[M+H]+`, `[M+Na]+` and `[M-H]-`;
  GLACIER skips these molecules. Submission 16 scores class 2 at .152 on that release [doc], against about .43
  estimated on the board [digest]. Counter-evidence: the set is synthetic screening compounds and did not order
  submissions 16 and 18 as the board did, so it shows that we are weak there, not that the board is like it.
- **MIST's annotation is wrong for adducts whose fragments drop the carrier.** `assign` subtracts the whole adduct
  mass from every fragment [code]. A nitrogen-free molecule measured as `[M+NH4]+` cannot have its protonated
  fragments annotated at all. The same holds for `[M+Cl]-`, and partly for formate, sodium and potassium.
- **MIST does not query the 85.8M pool in the best submission.** The fingerprint list is cut by the gate encoder's
  bits alone [code], although MIST reads novel `[M+H]+` isomers 14 points better than the encoder [doc]. The one
  test (submission 18's arm D) swapped the encoder, the spectral list, the cut and every scorer feature at once
  under a frozen scorer: class 2 +.007 on the Enveda replay, −.024 on 59 natural products [doc]. The cut alone has
  no read.
- **The encoder's fingerprint is its neighbours' fingerprint by construction.** The prior enters as a logit clamped
  to ±4.6 and the refinement only touches the 256 bits the base logit (head plus prior) already ranks highest
  [code]. Prior dropout was closed on a .005 screen difference, but its prior-free reading stays below the prior on
  novel molecules (.489 against .602) [doc], so it is a re-read by distance band, not a top change.
- **Top five changes:** adduct-correct MIST annotation; in-source adduct views for every stage and the bank; a
  per-adduct blend weight; the MIST-led top-100 cut with scorer features left alone; a same-molecule identity term
  on a separate head. First experiments and costs are in [ranked improvements](#ranked-improvements).

## System as built

| Piece | Training | Inference |
|---|---|---|
| Encoder backbone | 512 wide, 3 peak layers, QK norm; the 100 strongest peaks (`data/spectra.py:112`), precursor token, m/z and loss Fourier features, additive context of precursor, energy, signal level, timsTOF flag and adduct (`modeling/encoder.py:28-46`). GeMS replaced-peak detection with adduct "other", flag 0, energy missing (`data/gems.py:41-45`); then labelled stages | fp16 autocast, first 16 spectra a molecule (`pipeline/joint_novo.py:93,99`) |
| kNN prior | Query = normalised precursor token; 256 rows fetched, own structure and repeated structures masked, 32 kept, weights `exp(40·cos)` (`modeling/memory.py:19-22,78-110,145-162`); memory rows overwritten as batches pass (`encoder.py:143`), rebuilt at validation start (`training/lightning.py:264`) | Bank of every labelled spectrum embedded with its own flag and adduct (`pipeline/export_joint.py:108-133`); mean over spectra of per-spectrum priors |
| Bit head | Linear head per peak, log-mean-exp within a spectrum, mean over spectra, plus `logit(prior)` clamped to [.01, .99]; a 2-layer detector adds residuals to the 256 highest base bits (`modeling/bits.py:109-127`, `encoder.py:15,155`). Unweighted BCE; retrieval loss = cross-entropy to `softmax(Tanimoto/.05)` over the fetched rows (`memory.py:123-143`) | Same |
| Formula | Gaussian count head on the mixed tokens, 512 random negatives for long lists (`data/dataset.py:422-423`) | Count head + 2 ppm term + 2·log vote share from the neighbours, top 4 (`inference/generation.py:239-255`, `modular/formulas.py:9`) |
| MIST | Released `mist_msg_aug` port, fine-tuned on our spectra under the true formula with intensity jitter and fragment drop; merged-64 reads one token set per structure × adduct | The 50 strongest of the 100 kept peaks, subformula within 20 ppm (`mist/annotation.py:13-15,79-90`); one input per molecule × adduct × formula, weighted by formula probability × share of spectra (`modular/fingerprints.py:42,70`) |
| Blend | `(1 − w)·encoder + w·MIST` in probabilities, w = .5 (`modular/joint.py:49-50`) | Same, w = .5 for every adduct (`joint_novo.py:57`); the decoder reads the top 64 bits |
| Retrieval | Pre-ranker and scorers fitted on `ft-512-b3` tables | Gate bundle `ft-512-b3`: spectral list from queries with the flag zeroed, fingerprint list from its own sigmoid logits through the pre-ranker (`inference/pipeline.py:94-96,113-121`) |

## Flaws

Ordered by expected size on the board.

| # | Flaw | Evidence | Status | Likely effect | Cheapest check |
|---|---|---|---|---|---|
| 1 | Test adducts with almost no training support. `[M-H2O+H]+` 21,682 spectra, `[M-2H2O+H]+` 3,439, `[M-H2O-H]-` 285, none of them from `enveda-180`; `[M+NH4]+` 4,702 from `enveda-180` | `forward-model-bets.md:70-81` [doc]; E180 replay mix `timstof-eval-set.md:454-465` [doc]; other-adduct same-molecule hit@1 .046 [digest]; the adduct is an additive input on every token (`encoder.py:46`) | Code and counts CONFIRMED; that the hidden test has this mix is PLAUSIBLE (the competition lists the three water-loss adducts, the visible test is drawn from train) | For these queries the bank has few same-adduct rows, the prior falls back on wrong neighbours, and the adduct embeddings of the encoder and MIST are barely trained. Submission 16 reads class 2 .152 on the E180 replay (`sub18-diagnosis.md:77-81`) [doc]; that set did not order submissions 16 and 18 as the board did | `score_e180_replay` already splits by adduct: read submissions 16 and 18 by adduct. CPU, 1 min |
| 2 | MIST annotates every fragment as carrying the precursor's adduct | `mist/annotation.py:83` subtracts `ION_MASSES[adduct]` from all peaks; subformula counts are non-negative (`:58-76`), so `[F+H]+` fragments of an `[M+NH4]+` precursor need F to hold NH3. Released `[M+NH4]+` isomer RR .329 against the encoder's .648 (4 molecules), `[M+Na]+` .473-.589 against .678 (`mist.md:126-127`, `mist-finetune.md:150`) [doc] | CONFIRMED in code; size PLAUSIBLE (small probes) | MIST inputs for NH4, Cl and part of Na, K and formate spectra hold the formula token plus chance matches; under merged-64 they are averaged in by spectrum share and dilute the good adducts | Fragment tokens per spectrum by adduct from the annotation cache manifest or a CPU count on 3,000 rows. Minutes |
| 3 | The pool is queried without MIST in the repository pipeline and submission 16 | `pipeline.py:113,121` passes the gate encoder's `tokens.logits.sigmoid()`; novel `[M+H]+` isomer RR encoder .477, MIST 66k .617 (`mist-finetune.md:163-166`) [doc]; `probe_mist_retrieval.py` is queued with no result (`retrieval-encoder-swap.md:36-40`) [doc]. Arm D of the submission-18 diagnosis (joint encoder + blend for all retrieval, frozen v10 scorer): E180 class 2 .159 against .152, 59 natural products .909 against .933 (`sub18-diagnosis.md:77-81,114-122`) [doc] | CONFIRMED; the swap's sign is mixed and confounded | Class-2 truths cut before the top 100 cannot be recovered by any scorer. Fingerprint rank in the pool: novel hit@25 .575 [digest] | Run the queued probe: truth recall at 100 within ±10 ppm for encoder bits, MIST and blends, with the frozen pre-ranker weights. GPU minutes |
| 4 | timsTOF flag handled three ways | Spectral query zeroed (`pipeline.py:95-96`); prior, votes and bits use the flag as given (`pipeline.py:94`, `joint_novo.py:112`); bank rows keep their own flag (`export_joint.py:126-127`). Flag-off was measured on `ft-512-b3` only [digest] | CONFIRMED; effect PLAUSIBLE | Class-1 truths whose references are timsTOF rows (`enveda-180`, 30% of the bank) are matched with a mismatched flag; the joint prior was never read either way | Prior bit recall and spectral hit@1 with flag 0, 1 and the maximum of both, on the timsTOF evaluation set's two reference groups. GPU minutes |
| 5 | The head cannot add what the neighbours lack | `PRIOR_RANGE` (.01, .99) gives −4.6 for a bit absent from all 32 neighbours (`encoder.py:15,155`); the detector's residual reaches only the 256 highest base bits (`bits.py:120`, `config.py:104`); missed novel bits sit at median blend rank 298 [digest]; prior alone .717 against .718 with the head [digest] | Code CONFIRMED; link to the reach gap PLAUSIBLE | Novel radius-2 recall .411 [digest]; the encoder half of the blend repeats the library | Share of missed novel true bits outside the base top 256, from one validation pass. GPU minutes |
| 6 | The memory query is trained for structural similarity and used for identity | Own structure masked before the loss (`memory.py:95,123-143`), so no same-molecule positive exists; training sets are one structure × one library (`dataset.py:367`), so no cross-instrument pair is ever seen; `SpectralIndex` ranks class 1 on this embedding (`inference/retrieval.py:98-141`) | CONFIRMED | timsTOF query against non-timsTOF references: hit@1 .324 [digest] | The stopped sibling run already showed hit@1 .864 → .885 at epoch 1 [doc]; see revisit 3 |
| 7 | No spectrum augmentation in any encoder stage; 100-peak cap | No noise, drop or jitter in `data/` or `training/` (only set subsampling, `dataset.py:411-413`); MIST's fine-tune has both; test spectra median 230 peaks [digest] | CONFIRMED | The encoder learns the libraries' cleaning; minimally cleaned timsTOF spectra are off-distribution | Same-molecule hit@1 of timsTOF queries with the weakest half of the peaks removed. GPU minutes |
| 8 | One blend weight for all adducts and novelty | `joint.py:49-50`, `joint_novo.py:57`; MIST alone beats the mean by 4.5 points on novel `[M+H]+`, the mean wins on `[M+Na]+` and `[M-H]-` by 6.5 and 6.4 (`mist-finetune.md:163-165`) [doc]; MIST inputs weighted by spectrum share (`fingerprints.py:42`) | CONFIRMED | Up to 4.5 points of isomer rank on the bulk adduct | CPU weight sweep per adduct on the merged-64 probe outputs. Minutes |
| 9 | Train and inference differ in small ways | Validation draws geometric set sizes (mean 4, `dataset.py:410-413`), inference takes 16; MIST trains under the true formula, reads the predicted top 4; formula votes exist only at evaluation (`encoder.py:142-146`); the fused bank search rounds scores to bf16 before `exp(40·score)` (`modeling/search.py`, `filtered_scores`), fp16 at inference | CONFIRMED | Small each; screens understate set effects | None needed alone |
| 10 | Fingerprints of different calibration are averaged and read as likelihoods | MIST trains on cosine + soft Tanimoto (`scripts/adhoc/finetune_mist.py:340-348`), the encoder on BCE; they are averaged in probabilities (`joint.py:49-50`) and the result is read as Bernoulli log-odds by the pre-ranker (`retrieval.py:299-302`) and as token strength by the decoder | CONFIRMED | The `bernoulli` feature and strengths mean different things per adduct and per MIST version; a model swap shifts them under frozen scorers, as arm D did | Reliability curve of MIST, encoder and blend by bit frequency on validation rows. CPU minutes |
| 11 | Set pooling ignores which spectrum is informative | Plain means for the prior and head (`memory.py:145-162`, `bits.py:100-103`), a maximum in the spectral list (`retrieval.py:136-138`), spectrum-share weights in MIST (`fingerprints.py:42`); the best single spectrum's prior beats the set mean by .03 [digest] | CONFIRMED | Low-energy spectra with only the precursor dilute the set | Already in [multi-spectrum signal](../encoder/multi-spectrum-signal.md); revisit 4-5 |
| 12 | In-sample fingerprints feed the decoder and scorers | MIST cosine .77-.87 on training spectra against .615 novel [digest]; the shipped bank has no hold-out, so every scorer feature fitted on training molecules is in-sample [digest]; `noised_bits` (`joint.py:53-60`) is the only counter and its run crashed [digest] | Doc-level, not re-verified | The decoder learns to trust the blend at relatives' quality | Cross-fitted merged-64 MIST is already listed as untried |
| 13 | Formula mass term is a zero-centred 2 ppm Gaussian | `generation.py:40,248-249`, `modular/formulas.py:66-68`; the neutral mass is the median over spectra of precursor minus the labelled adduct shift (`joint_novo.py:93`); the public notebooks use a timsTOF prior centred at −1.5 ppm (`2026-11-15-channel-audit.md:62`) [doc] | Code CONFIRMED; a timsTOF offset in our data is not measured | A 1.5 ppm offset costs the true formula .28 in log score against a centred rival | Mean signed ppm of `enveda-180` and replay precursors against the truth. CPU minutes |
| 14 | GeMS pretraining never sees conditioning | `gems.py:41-45`: adduct "other", flag 0, energy missing | CONFIRMED | Adduct, energy and instrument are learned only from labelled rows, where flaw 1 leaves three adducts empty | Covered by improvement 2 |

Brief items with no flaw found or not examined:

- **Bank composition:** `search` has no adduct or instrument filter (`memory.py:78-110`); other-adduct rows are
  absent from the fetched set because they embed apart, an outcome of the additive adduct input, not a rule.
- **Self-exclusion:** by structure index, one per metric key, so stereoisomers and tautomers do not leak into the
  training prior. No flaw.
- **fp16:** the bank is stored in fp16 and scored in float (`retrieval.py:136`, `pipeline.py:70`); only the training
  search rounds to bf16 (flaw 9). No inference flaw found.
- **Bits never learnable:** not examined; no doc counts the bits that are on in the pool but in no labelled
  structure. One CPU count over the two fingerprint stores would settle it.
- **Docs against code:** two mismatches. The swap page says newer encoders reach retrieval "only through de novo and
  scorer cosines", which is true of the repository `pipeline.py` but not of the submission-18 kernel, whose pipeline
  sets the blend as the pool query [doc]. The docs' "other-adduct rows never fetched" reads as a rule and is not one.

## Experiments to revisit

Not repeated here: items 1-12 of the [rejection audit](2026-11-16-rejection-audit.md). Candidates beyond it:

| # | Rejected | On what | Why it may be wrong | Cheapest re-read |
|---|---|---|---|---|
| 1 | Prior dropout .3 | Screen bit recall at epoch 4, −.005 all / −.002 novel (`validation/runs/simulated-fragments.md:98`) [doc] | Its prior-free reading is .536 against .447, novel .489 against .446, true mass +.034 [doc]; identical screens differ by .013 [digest]. Against it: on that same screen a lower prior weight lost on novel too (.602 → .597 → .580) [doc], so a gain can only sit in the lowest similarity band | Bit recall and isomer RR at nearest Tanimoto below .4 and .4-.5, prior path against prior-free path, from its checkpoint. 3 GPU min |
| 2 | Fixed .5 blend | Decoder found@16 for MIST alone; alternatives read on 140 molecules without an adduct split [digest] | The decoder read was applied to the fingerprint list as well; see flaw 8 | CPU sweep on existing probe outputs |
| 3 | Sibling (same-molecule) term | Bit recall −.039 at epoch 1 [doc] | Epochs 0-1 mislead by the protocol's own finding [digest]; embedding match rose (hit@1 .864 → .885, opposite polarity .006 → .053) [doc]. It failed because identity and the prior shared one query | Needs one completed screen with the term on a separate head (built, never run) |
| 4 | Mixed readout, peak targets, attention-head variants | Screen bit recall −.006 to −.026 [digest] | Screen recall missed in both directions (merged-20 failed its gate, then became the line). Mixed readout is the encoder's analogue of merged MIST input | Isomer RR and same-molecule hit@1 on the existing checkpoints. 3 GPU min each |
| 5 | Early fusion, `molquery`, `centroid` | Prior-dominated screen metrics [digest] | "All judged on prior-dominated metrics" is the doc's own note | Prior-free recall from saved rows, if the checkpoint survives |
| 6 | `ft-nopair-warm` adopted | Overall p̂ +.009, all from relatives; novel p̂ −.005 [digest] | Under the current rule this is a trade-off, and it sits in every later recipe | Paired novel rows of later runs with and without it |
| 7 | Merged-32 MIST "no go" | A step-17.5k checkpoint after three crashes [digest] | Broken, not informative; do not cite it for the cap curve | None; discard the point |
| 8 | Test-time views | `pretrained-e5`, top-64 precision −.002 [digest] | Old encoder, never read on MIST, which trains with jitter and drop | CPU isomer-RR probe with 4-8 views on merged-64 |
| 9 | COCONUT draw for the simulated stage | Bit recall against a best-of-five reference [digest] | Never read on natural-product truths | Isomer RR on the natural-product validation subset |

Solid and closed: radius-weighted MIST, MIST alone for the decoder, fragment cap, teacher fade, edit-aware neighbours,
GLACIER-simulated memory rows, learned-generator and DINO objectives, fixed or learned prior weight at inference,
rare-bit calibration, live DreaMS [digest].

## Ranked improvements

Costs are for one RTX 3090 and are estimates. MIST fine-tunes stay at 20,000 steps.

### 1. Adduct-correct MIST annotation (replaces the single-carrier rule)

- **Mechanism:** annotate each peak under every ion form the adduct allows: carrier kept and carrier lost
  (`[F+H]+` for NH4, Na and K; `[F-H]-` for Cl and formate). Keep the nearest match and give MIST the form as a third
  value of its existing token-kind embedding (`mist/model.py:124`).
- **Gap and evidence:** flaw 2. `[M+NH4]+` is 14% of the held-out Enveda spectra [doc] and typical of
  nitrogen-free glycosides and terpenoids, the natural-product bulk.
- **Risks:** no leakage path. More candidate forms raise chance matches at 20 ppm; MIST's table already bounds them
  by the precursor formula. The gain shows on the board only if the hidden mix has these adducts.
- **Experiment:** re-annotate (CPU, 2 min [doc for the cache build]), count tokens by adduct, one merged-64
  fine-tune, about 1 h [est.].
- **Read:** isomer RR by adduct on the validation-300 probe and the E180 replay split by adduct; `[M+H]+` must not
  move.

### 2. In-source adduct views (fixes the data bias, no new data)

- **Mechanism:** a `[M-H2O+H]+` spectrum is the MS2 of the water-loss ion. Build it from every `[M+H]+` row that
  shows the loss: relabel the precursor, drop peaks above it. Same for `[M-2H2O+H]+` and `[M-H2O-H]-`. Use the views
  as training rows for the encoder and MIST and as bank rows, so a water-loss query finds same-adduct neighbours.
- **Gap and evidence:** flaw 1 and 10. Three test adducts have 0 timsTOF rows; 839 of 1,954 held-out Enveda
  molecules carry `[M-H2O+H]+` [doc].
- **Risks:** a view is not a real in-source spectrum. The 21,682 real `[M-H2O+H]+` rows decide: hold their
  structures out and check that views retrieve them. Bank rows change the prior for every model, so the bank memory
  must be rebuilt through `export_joint.py`.
- **Experiment:** CPU cache of views; first read with no training: same-molecule hit@1 of real water-loss queries
  against a bank with and without the views (GPU minutes). Then the views enter the simulated-fragment stage and the
  screen, so the adduct embedding is learned before fine-tuning (one stage plus screen, the standard cost), and one
  20,000-step MIST fine-tune (about 1 h [est.]).
- **Read:** prior bit recall and isomer RR on water-loss queries; E180 replay class 2 on those adducts.

### 3. Per-adduct blend weight (replaces the fixed .5)

- **Mechanism:** one weight per adduct, read from the isomer probe: MIST-heavy on `[M+H]+`, encoder-heavy on sodium
  until improvement 1 lands. A table of ten numbers, not a learned gate.
- **Gap and evidence:** flaw 8: 4.5 points on novel `[M+H]+`, the bulk adduct [doc].
- **Risks:** the weights are a validation fit on 140 molecules; keep them to the adducts with a clear sign. The
  decoder was trained on the .5 blend, so the decoder read decides, not the isomer probe alone.
- **Experiment:** CPU sweep on the merged-64 probe outputs (minutes), then 64-sample de novo validation with the
  chosen weights, no training (about 20 GPU min [est.]).
- **Read:** novel p̂ and p̂ paired by molecule.

### 4. MIST-led top-100 cut, scorer features unchanged

- **Mechanism:** take the union of the gate encoder's top 100 and the blend's top 100 from the pool, and keep every
  scorer feature on `ft-512-b3` bits. Arm D changed the cut, the spectral list and the features together.
- **Gap and evidence:** flaw 3. Arm D gained .007 on E180 class 2 and lost .024 on 59 natural products, where the
  losses were dissimilar labelled structures pushed up by the new features [doc], not truths missing from the cut.
- **Risks:** a longer list for a frozen scorer; no refit, since refits have not transferred to the board.
- **Experiment:** the queued `probe_mist_retrieval.py` for recall at 100 (GPU minutes), then the exact-kernel replay
  on `np59` and E180 (about 1 h [est.]).
- **Read:** truth in the scored list by class; `np59` must not fall.

### 5. Same-molecule identity on a separate head, with cross-instrument and cross-adduct positives

- **Mechanism:** a projection of the precursor token trained with sibling positives, read only by the spectral
  list; the prior keeps its own query. Positives must pair libraries, which today's structure × library sets never
  do. Already built and listed as untried; the new part is the pairing.
- **Gap and evidence:** flaw 6; hit@1 .324 for timsTOF against non-timsTOF references, .046 across adducts [digest].
- **Risks:** class 1 only; no effect on the reach gap. Validation by structure is leak-free.
- **Experiment:** one standard 5-epoch screen (the usual screen length; hours not recorded in the docs read here),
  read at the final epoch.
- **Read:** same-molecule hit@1 by instrument pair and adduct pair; bit recall unchanged.

### Further, smaller or less certain

None of the five changes the GeMS objective: the measured gaps sit in conditioning, annotation and use, which GeMS
rows (no adduct, no flag) cannot teach. Improvement 2 and the augmentation below are the ones that move into the
pre-fine-tune stages.

- **Head trained without the prior:** prior dropout's checkpoint read by similarity band (revisit 1). Adopt only if
  the prior-free path wins below Tanimoto .4; the detector's reach (flaw 5) would then be widened to the head's own
  top bits.

- **Flag-robust spectral query:** score each bank row under both flag values and keep the maximum. Inference only;
  flaw 4's check decides.
- **Augmentation in encoder stages:** peak drop, intensity jitter and added low peaks, plus the 150-peak cap already
  listed as untried. Flaw 7.
- **Separate retrieval and calibration objectives for MIST:** a listwise cosine loss gave the best retrieval and
  the worst Tanimoto in a controlled study that includes Enveda-180 (arXiv 2602.16507) [lit.]. Locally the rank loss
  moved isomer RR by 0.7 points [doc] and the isomer-contrastive fine-tune is already on the rejection audit's list;
  rank it after 1-3.
- **Simulated augmentation:** the strongest audited MassSpecGym entry is MIST with 78M simulated pairs (arXiv
  2606.19624) [lit.]. Our base is that checkpoint, and simulated COCONUT in the fine-tune read 4.6 points lower on
  novel [doc]. Not a new lever; the open variant is simulating the missing adducts, which improvement 2 does from
  real spectra.
- **Dependent-bit scoring** of candidates (a tree over bits in place of independent Bernoulli terms, +2.85 points
  identification in CSI:FingerID) [second-hand].

## References

- Local: [identity objective](../encoder/encoder-identity-objective.md), [MIST](../encoder/mist.md),
  [MIST fine-tune](../../validation/runs/mist-finetune/INDEX.md), [multi-spectrum signal](../encoder/multi-spectrum-signal.md),
  [timsTOF evaluation set](../evaluation/timstof-eval-set/e180-replay.md#e180-replay-set),
  [forward-model bets](../encoder/forward-model-bets.md), [simulated-fragment runs](../../validation/runs/simulated-fragments.md),
  [retrieval encoder swap](../../validation/runs/retrieval-encoder-swap.md), [submission 18 audit](../../validation/submissions/submission-18-audit.md),
  [ranker ideas](2026-11-17-ranker-ideas.md), [rejection audit](2026-11-16-rejection-audit.md).
- "MassSpecGym in the Wild", arXiv 2606.19624 [lit.]: canonicalisation leak in 17 of 26 papers; SpecBridge-style
  alignment falls from 82.4 to 6.7 hit@1; formula-track hit@1 MIST 4M-aug 40.3, GLACIER 39.5, ICEBERG 36.2, FLARE
  22.7, MVP 14.0, JESTR 11.8. Our docs' SpecBridge and GLMR citations need this caveat.
- De Waele et al., arXiv 2602.16507 [lit.]: loss choice against retrieval and Tanimoto.
- MIST repository (MIT) [lit.]: unfolding loss, MAGMa auxiliary, forward augmentation, a separate contrastive
  retrieval model with isomer decoys.
- MVP [lit., no licence]: formula-annotated peaks 26.4 against 12.3 rank@1; a consensus spectrum beats rank fusion,
  36.0 against 26.4. JESTR [lit., no licence]: candidate regulariser +4.7 points on NPLIB1, 0 on MassSpecGym. FLARE
  [lit., no licence]. Ideas only.
- Not found: any published gain from test-time augmentation, ion mobility filtering or natural-product class heads.
