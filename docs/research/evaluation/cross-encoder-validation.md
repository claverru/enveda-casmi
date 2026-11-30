# Cross-encoder validation protocol

**Sets superseded (2026-11-20):** tiers A and B, `held_out.parquet` and the 990 molecules outside MassSpecGym training are replaced by the roles and read fold of [data splits](../../data/data-splits.md); the leakage reasoning still applies.

How to judge the [spectrum-graph cross-encoder](../review/2026-11-16-deep-ranker-design.md) locally. Written
2026-11-16 from the docs and tables on disk; nothing run. Tags: **[local]** our docs, **[board]** public leaderboard,
**[est.]** estimate, **[check]** a fact to confirm before relying on it. This document owns the protocol; the design
doc owns the model: GLACIER's frozen graph encoder plus per-bit candidate flags, k = 4 Tanimoto neighbours with ≤ 2
spectra each, priors outside the network in a ~38-parameter
[fusion with query context](../review/2026-11-16-deep-ranker-design.md#fusion-with-query-context) fitted on plain
validation rows, candidate lists only, tier A first (stage 1), then 100k tier B molecules with bit noise (stage 3).

## Protocol

| Question | Read | Rows | Kept when |
|---|---|---|---|
| 1. Does it learn | Network score alone (no fusion), truth first and MRR among the list, against the same network trained on rolled spectra and against its own score with rolled queries | pool held-out set ([to build](#the-set-to-build-pool-held-out)); validation class-2 rows of the 990 | Above the rolled-trained control on novel rows, and the graph and neighbour families each non-zero in the [ablation](#controls-and-ablations) |
| 2. Better than submission 16 | Board-like MRR@25 in the final order, plain rows, paired by molecule against the submission 16 order on the same rows | 990 validation molecules outside MassSpecGym training (2,026 rows): class 1 novel 26, class 3 novel 470, class 2 novel undocumented 250 ([COCONUT split](board-like-metric.md#coconut-split-of-the-rerank-versions-2026-11-15)) | Not below: the change deletes modules. Second opinions: mined held out (512) and the visible replay as class 2 (238) |
| 3. Class 1 intact | Visible test MRR and top-1 changes against submission 16; spike-ins; validation class-1 rows with re-deposits removed | visible 400 (238 solved); 99 spike-in molecules, 76 cross-instrument; all 990 class-1 rows | Visible ≥ .995 with top-1 changes in single digits; spike-ins and class-1 rows not below. If it fails the design stops |

Three rules that follow from the board record:

- **The network never trains on validation molecules.** It trains on the pool, scores every validation list out of
  sample once, and only the fusion is fitted 5-fold by structure on validation (the 990). That makes the network a
  model change (the kind that transferred) and leaves about 38 parameters as the only validation-fitted part.
- **Checkpoints and early reads come from the pool held-out set, decisions from validation.** Validation is read
  once per finished run, at the final epoch.
- **Every gain is attributed.** A gain over submission 16 counts as the network's only if it also shows against
  the prior-only fusion on the same candidates.
- **The context fusion has to earn its place.** It is kept only if its out-of-fold board-like improves on the
  constant fusion (14 parameters); else the constant one ships. A context value whose visible-test distribution
  lies outside validation's 5-95% range is dropped before the fit.

## Which local read predicted the board

Submissions 7-17 from [submissions.yaml](../../validation/submissions.yaml), [board-like metric](board-like-metric.md),
[submissions table](timstof-eval-set/kaggle-readiness.md#submissions) and the
[direction memo](../review/2026-11-16-direction-memo.md). Local gains in points of board-like unless stated.

| # | Change | Kind | Local read | Board | Read that called it |
|---|---|---|---|---|---|
| 7 | `ft-512-b3`, two-regime scorer, analogues | scorer refit on validation rows | +5.4 (.318 → .372) | +.009 | none; a sixth transferred |
| 8 | GLACIER, MassSpecGym weights | model evidence | +2.2 (.348 → .370) | −.006 | visible test .969, top-1 changed on 22 of 400 |
| 9 | Fine-tuned GLACIER | model | +4.0 (.348 → .388) | +.035 | board-like; visible .992 (9 of 400) |
| 10 | Keep strong matches | rule | −.8 | +.004 | inside noise both ways |
| 11 | Same-formula union, MIST cosines, memberships | features and priors, refit | +1.1 over v4, +2.2 over v3; +1.3 on the 30-row COCONUT metric | +.001 | none |
| 12 | Joint de novo list | model | +1.3 to +2.4, all through class 3 (.095 → .155) | +.017 | board-like |
| 13 | 256 samples, union refit | refit | +.9 | −.003 | none |
| 14 | ICEBERG term | model evidence | not in these sources | −.004 | — |
| 15 | Merged-20 joint, class-2 COCONUT refit | model and refit | −1.3 board-like, +.7 COCONUT metric, +2.6 mined held out | +.003 | none; inside noise |
| 16 | Merged-64 joint | model | found@16 +2.1 points on 2,016 × 16; board estimate +.003 to +.008 | +.020 | direction right, size under-read |
| 17 | Boosted scorer fitted on pool-row truths | refit | pool world +8.8; plain 80/20 −1.2, board-like −.3 | −.011 | the plain world |

- **Board-like on plain rows got the sign right for every model change (9, 12, 16) and for 17.** Its false
  positives are all refits whose gain came from priors, memberships or scorer capacity on validation rows (7, 11,
  13): those transferred at zero to a sixth. Model changes transferred at about full size.
- **The visible test is the only read that saw a class-1 loss** (8). Validation showed −1.5 points there and the
  board lost more.
- **The timsTOF set tracks nothing on the board** (+.066 over submissions 1-2 against +.002). The pool-row world
  is refuted (17). The 30-row COCONUT metric has a paired sd of 2-3 points and cannot decide.
- The public board is about 125 molecules: one molecule is .004-.008, so only 9, 12 and 16 are measured moves.

**Decide on** board-like in the final order on plain rows (weights .17/.45/.38), the 990 molecules, paired against
submission 16. It is the read with the best record, and the cross-encoder's gain is the transferring kind only if
it comes from the network: hence the attribution rule and the frozen network on validation. Report beside it, never
instead of it: class 2 at 80/20 COCONUT, the three class means, mined held out, and the COCONUT 30 rows.

## Sets

| Set | Rows, on disk | Serves | Limits |
|---|---|---|---|
| Validation, 990 outside MassSpecGym training | 2,026 rows; `outputs/experiments/gbdt-plain-final/final-rows-plain.parquet` (row identity and flags, reused), tables under `outputs/experiments/modular-pipeline/joint-novo` (not reused: every list is rebuilt on the merged-64 draw as a set directory, `build_crossencoder_sets.py validation`) | Questions 1 and 2; the only class-3 read (470 novel rows); fusion fit, 5-fold by structure | Few timsTOF rows (30 novel undocumented); class 1 novel is 26 rows; reused for every decision so far |
| Validation, the other 1,026 molecules | same tables | Nothing decided; class-1 rows may join the class-1 guard | MIST and GLACIER started from MassSpecGym weights that saw them |
| Mined COCONUT, 3,645 fitting | `outputs/experiments/class2-coconut/mined` | Part of tier A ([tiers](#leakage-traps)); its lists are rebuilt on the current bundle with the rest of tier A | COCONUT truths only; no de novo list; lists from `ft-512-b3`, which trained on them |
| Mined held out, 512 molecules (452 structures, 188 novel, 27 novel undocumented) | same, `held_out` | Question 1; second opinion for question 2 (shipped .768) | Encoder in sample; library priors; 136 timsTOF in all 4,157 |
| Visible test, exact copy | 400, 238 solved; `data/prepared/visible-test-corrected` | Question 3: exact-copy path, top-1 changes | Trivial class 1; never reaches the open regime |
| Visible replayed as class 2 | 238; `outputs/experiments/class2-coconut/visible-excluded`, `probe_visible_class2.py` | Second opinion for question 2 on real competition timsTOF spectra (head .716-.736, truth listed .929) | Training molecules for every tower; documented; head-level reads so far, no de novo list |
| Spike-ins | 99 molecules (76 with non-timsTOF references only); `data/prepared/timstof-eval` | Question 3 at test conditions, cross-instrument | Plasma ones are small metabolites; 23 have timsTOF references |
| `enveda-np-examples`, fold 0 | 59-60 | Nothing | 51 are MassSpecGym training molecules, all documented, in sample for the validation fits |
| E180 replay | 1,954; `data/prepared/e180-replay` | Smoke read only (paired, .19) | Synthetic, recall-limited (truth listed for 513), no COCONUT; the memo stopped it as a ranking guard |
| Pseudo-hidden 400 | `outputs/kaggle/hidden-repro/dataset` | Time and RAM of the Kaggle path (stage 5) | Not a quality set: spike-ins plus E180 |

### The set to build: pool held-out

Validation cannot also pick checkpoints, and mined held out has one class and one truth type. Build one held-out set
from the training pool before the first run:

- **Molecules:** about 2,000 structures drawn by seed from tier A (the 19,487 `probe-isomer-negatives-20k`
  structures, which GLACIER, MIST and the joint fine-tune held out), the 452 mined held-out structures included,
  COCONUT and non-COCONUT truths both. Drop any in MassSpecGym's training fold.
- **Worlds:** class 1 (own references kept, query spectra and re-deposits removed), class 2 (own structure out of
  the kNN prior, spectral list, neighbour store) and class 3 (also out of the fingerprint list), each with the
  merged-64 joint de novo list at 64 samples, same draw across worlds. The joint fine-tune and the MIST fine-tune
  excluded tier A (`held_out.parquet`, by structure, metric key and raw key), but the joint encoder started from the
  screen encoder, which held out only the 2,048 validation molecules [local,
  [modular pipeline](../../validation/runs/modular-pipeline/first-runs.md#leakage)]. So these de novo lists are honest for MIST and the
  fine-tune, not for the encoder's starting weights: never compare their level with validation's. Decoder
  pretraining did not see them: the joint decoder starts from `pretrain-full-t512-cool`, whose cache excludes every
  labelled structure ([pretraining caches](../../data/pretraining-caches.md)). About 12 min of GPU sampling at the visible-test rate
  (138 s per 400) [est.].
- **Split:** by metric key and InChIKey first block. Tag each held-out molecule novel when its nearest structure in
  the ranker's training set is below Tanimoto .7 and report novel rows first; do not prune training.
- **Use:** in-training metrics, checkpoint choice, the rolled controls. Never fitted, never a decision.
- **Its in-sample twin (stage 3):** 2,000 tier B molecules drawn by seed, kept out of the ranker's training, class-1
  and class-2 worlds, no de novo list. Used only for the in-sample side of the leak controls.

A separate class-3 set is not worth building: the hidden class-3 truths are in no database, validation's 470 novel
rows already read that, and the network's class-3 job (ordering de novo candidates against database ones) is covered
by the class-3 world above.

## Leakage traps

Training tiers: **A** = the 19,487 structures held out by GLACIER, MIST and the joint fine-tune (`held_out.parquet`
of `glacier-finetune-all-adducts-tail` minus fold-0 validation; the encoder's starting weights saw them, see
[above](#the-set-to-build-pool-held-out)); **B** = every other labelled structure, which all three trained on.
Stage 1 trains on tier A; stage 3 adds 100k tier B molecules.

| Trap | Why it bites here | Check | Exclude or fix |
|---|---|---|---|
| Query bit tokens in sample | Tier B bits are near-clean (MIST false mass 2.1 on training molecules against 9.5 on novel ones); with `ft-512-b3` the truth led by bit cosine in 32.6% of mined rows against 26.2% of validation. Bit flags turn that into a direct truth indicator, the stage-4a collapse | Share of true bits flagged and truth-first by bit cosine, tier A against tier B (clean and noised) against validation, on the merged-64 tokens | Calibrated [bit noise](../../validation/runs/bit-noise.md) on tier B queries, strength .5-1, recalibrated once (`calibrate_crossencoder_bit_noise.py`: top-64 recall, false mass and confident false tokens) so noised tier B matches tier A and validation, the flag and cosine leads read by `check_crossencoder_bit_flags.py`; tier A gets it too if it reads cleaner than validation; decide on validation |
| GLACIER graph encoder saw the truth | In training every truth is a structure GLACIER fitted (tier B) and most decoys are pool rows it never saw. On the board a class-2 truth is an unseen pool row, so a learned "seen" signature points the wrong way | Rolled queries at evaluation, the tier B control set against the pool held-out set: higher truth-first in sample is the leak. Graph-only arm on the same two sets. A linear probe on pooled atom embeddings (`probe_crossencoder_seen.py`), tier B truths against their same-formula pool decoys, then scored on tier A truths and decoys: tier A truths reading pool-like means memorisation | Atom tokens dropped on every tier B row (the graph pathway trains on tier A only); if the control is still higher in sample, train on tier A only. Cross-fitted GLACIER only if the tier A graph pathway plateaus; no unfreezing (stage 4) before this passes ([options](../review/2026-11-16-deep-ranker-design.md#glaciers-in-sample-embeddings)) |
| Own spectra as neighbours | The shipped store holds every labelled structure, validation included. A class-2 or class-3 row whose truth keeps a Tanimoto-1 neighbour is a class-1 row | Assert on every class-2 and class-3 row: truth's best neighbour Tanimoto < 1, matched by metric key and by InChIKey first block (tautomer forms differ: 23 keys in E180) | Per-row exclusion as `mine_coconut_class2.py` does |
| Class-1 references that are the query | Validation references are re-deposits (median cosine .981 against .966 test-like) | Peak-hash and loose-key match (precursor, top-5 peaks at .01) between query and neighbour spectra | Drop them as `probe_spectral_dedup.py`; keep an exact copy in 15% of training class-1 rows, 100% of the visible test |
| Bank memory in the query tokens | The joint encoder's kNN prior reads the bank; with the molecule's own spectra there, the bits are class-1 bits in a class-2 row | Bit ids and probabilities are cached per (molecule, world), not per molecule; own structure masked in worlds 2 and 3 (`EmbeddingMemory.search` mask). Peak tokens do not read the memory (`JointModel.formula`: the kNN prior enters only the bit logits), so they are cached per molecule | Rebuild any cache made without the mask |
| MassSpecGym fold | MIST and GLACIER started from MassSpecGym weights | Metric key and InChIKey block against MassSpecGym training | 990 validation molecules only; the same filter on the pool held-out set |
| No de novo list in mined rows | The network would never see a decoder sample in training; constant de novo columns collapsed stage 4a | Network score of de novo candidates against database candidates on validation class 3; class 3 novel against shipped (.173) | De novo lists for the pool held-out set (above); de novo share and rank only in the fusion |
| Near-duplicates across folds | Molecules are structure × library; a tautomer or the same structure from another library in another fold leaks the fusion fit and the held-out read | Folds and the held-out split by metric key and InChIKey first block; count held-out molecules with a training structure at Tanimoto ≥ .95 | Report novel rows first; board-like is novel-only already |
| Lists built by an in-sample encoder | Mined lists come from `ft-512-b3`, which trained on those molecules: truth listed 98.1% against .929 on the visible replay | Truth-listed rate and truth's fingerprint rank, pool held-out against validation | Read ranking on listed rows beside MRR; never compare levels across sets |
| Validation reuse | Every decision since submission 4 used these rows; the fusion is fitted on them | Fusion 5-fold by structure; its weights frozen before reading mined held out and the visible replay | Network selection on the pool held-out set only |

## Controls and ablations

All on the same lists and rows, network score alone unless stated.

| Arm | What it is | Result and meaning |
|---|---|---|
| Rolled-trained | Same network trained with each molecule's query spectra swapped for another molecule's (different structure, Tanimoto below .7), candidates, flags and neighbours recomputed | The structure-only prior of the lists. FLARE's ranked .33 of truths first against .064 chance. At the model's level: it has not learned to read spectra |
| Rolled at evaluation | Trained network, rolled queries | Near the rolled-trained arm: fine. Near the true-query score: spectra unused |
| Rolled at evaluation, in sample against held out (stage 3) | The same read on the 2,000 tier B control molecules and on the pool held-out set, class-2 world | Higher in sample: the network finds the truth from the candidate side (GLACIER-seen structures). Apply the atom-token fix, then tier A only |
| True minus rolled, in sample against held out | Same two sets | A wider margin in sample is memorised query spectra: it costs transfer, not sign. Peak-token dropout is the lever |
| Graph only | Neighbours and bit flags dropped | Zero over rolled: the frozen graph tower does not align, the design's main risk; fall back to the evidence reader |
| Bit flags only | Graph and neighbours dropped | This is the fingerprint list's signal. If the full model equals it, the network adds nothing over retrieval |
| Neighbours only | Graph and flags dropped | Should carry class 1 (truth first near 1.0 on class-1 world rows) and the analogue gain; if class 2 gains come only from here, they are library-neighbour gains |
| No neighbours | Graph and flags | Class-2 and class-3 level without analogues; class 1 should collapse here and nowhere else |
| Prior-only fusion | The fusion's prior and list groups, no network | The floor. Full fusion minus this is the network's contribution in the final order |
| Fusion with the rolled-trained network | Priors plus the control's score | Must equal the prior-only fusion; above it means structure-only leakage reaches the final order |
| Constant fusion | Context weights at zero (14 parameters) | The nested default. The context fusion is kept only above it out of fold; report each gain's 5th-95th percentile ratio (bounded at 9) and the rows of the shipped matched regime |

Family dropout gives the single-family arms from one training; confirm the winner's ablation with one
retrained arm only if a decision hangs on it.

## Noise and sample size

Paired by molecule, bootstrap by structure. Repo values, in points of MRR:

| Rows | Paired sd of a gap [local] | Source |
|---|---|---|
| Board-like class 2, 359 rows in the boosted-ranker tables over all validation molecules; 250 of them are among the 990 outside MassSpecGym training [inferred: the fragment-scorer and boosted-ranker tables cover all 2,016 molecules] | 1.1-1.3 | boosted ranker, plain fit |
| Board-like metric, whole (990 molecules) | .3 (few rows change) to .8 (a rerank) | listwise ranker; v5 − v3 |
| Class 2 COCONUT, 322 / novel 137 / novel undocumented 30 | .5 / 1.0 / 3.2-3.3 | listwise ranker |
| Class 3 novel, 470 | .1-.9 | listwise ranker; joint list |
| Mined held out, 512 / novel 188 | .4-.9 / .8 | refit, listwise |
| Class 1 novel, 26 | not reported; about 4-6 [est.] | — |
| Spike-ins, 76 cross-instrument | about 2-3 [est.] | — |

- Those sds are for refits that move a minority of rows. The cross-encoder reorders every list, so expect about
  1.5-2 on the board-like class-2 rows and about 1 on the whole metric [est.]; bootstrap it, do not assume it.
- Class 1 novel carries weight .17 on 26 rows: about .7-1 point of the metric's noise [est.]. Read class 1 on all
  990 class-1 rows and the guards, and report the three class means beside the weighted number.
- One point of board-like is about .01 on the board at full transfer; the board itself resolves about .01-.03.
- Rule: keep if board-like is not below submission 16's. No go bar beyond that; the interval is reported, in
  points.

## Cheap in-training metrics

Per epoch on the pool held-out set, from one forward pass plus one with rolled queries; nothing per step.

| Metric | Tracks |
|---|---|
| Truth first and MRR among all ≤ 150 candidates, class-2 world, novel rows, COCONUT and other truths apart | Question 1; the class-2 term of board-like |
| The same minus the rolled-query value | Spectrum reading, net of the structure prior |
| Truth first among same-formula candidates only | The 35 points lost inside the top 25: 92-99% of candidates above a COCONUT truth share its formula |
| Truth first, class-1 world, rows with and without an exact copy | Question 3; should reach about 1.0 early and stay |
| Truth's rank among de novo candidates, class-3 world | Class 3 |
| Listwise loss, training rows against held-out (stage 3: tier B against the tier B control set and the pool held-out set) | Over-fitting; in-sample bits |

Once per finished run: network-only MRR@25 on the validation board-like rows (about 750 lists, seconds from the
caches). The final-order read comes after.

## Final-order comparison

The two orders differ in candidates: the cross-encoder ranks the ≤ 150 union; submission 16 ranks it with the gated
scorer, then lets up to 2,000 same-formula members into the final 25 and reranks the open regime with GLACIER. The
truth enters only through that union on 4.6% of undocumented class-2 rows (10% of novel undocumented ones) [local].

- **Rows:** the 2,026 rows of `final-rows-plain.parquet`, joined on molecule and simulated class. A row where either
  order misses the truth scores 0; no row is dropped.
- **Shared inputs:** the same spectral, fingerprint and de novo lists (the saved merged-64, 64-sample draw), the same
  class-1 reference dedup, the same store exclusion per row.
- **Reference:** submission 16 is submission 15's recipe (`new | old matched`, GLACIER v10 weights) on the merged-64
  de novo list. The `s15` arm (.444 board-like) is not that reference: it is the class-2 refit's saved out-of-fold
  scores, fitted on the 64-sample joint list of submission 12, and reads the same in `gbdt-plain-final` and
  `gbdt-plain-novo` (class 3 novel .173 in both `final-report.json`) [local]. Rebuild the submission 16 rows on the
  merged-64 list before the comparison.

| Read | Shipped side | Cross-encoder side | Use |
|---|---|---|---|
| A. End to end | Final 25 as shipped, union members included | Top 25 of the fused score over ≤ 150 | **The decision** |
| B. Common candidates | Shipped order with member-only candidates removed and ranks closed | same | Ranking alone; where a loss in A is recall through the union |
| C. Module for module | `v4 + joint` order (no union; the union was +1.1 locally, +.001 on the board) | same | Whether A's gap is the union's local-only gain |
| D. Attribution | Prior-only fusion on the ≤ 150 | Full fusion | The network's share |
| E. Context | Constant fusion | Context fusion | Whether the query context stays |

Report A-E by class, and class 2 by the shipped regime (matched against open): the matched regime holds 21.8% of
undocumented class-2 rows at .453 and is where the no-gate design should gain, and matched class-1 rows are where it
can lose.

## To build first

1. The pool held-out set in three worlds with de novo lists.
2. Query caches (bits per molecule and world with the bank mask, peak tokens per molecule).
3. The submission 16 reference rows on the merged-64 list, with reads B and C (blocked on compute; the set it pairs
   with is `build_crossencoder_sets.py validation`, [implementation](../../validation/runs/cross-encoder-implementation.md#blocked)).
4. The neighbour-exclusion assertions (not written) and the tier A / validation bit-flag check
   (`check_crossencoder_bit_flags.py`, written, unrun).
5. Before stage 3: the 2,000 tier B control molecules (`build_crossencoder_sets.py control`), the seen-structure probe
   and the bit-noise recalibration on merged-64 tokens (`probe_crossencoder_seen.py`, `calibrate_crossencoder_bit_noise.py`, written, unrun).
