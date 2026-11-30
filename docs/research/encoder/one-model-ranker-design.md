# One-model ranker (design, 2026-11-18)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](../../data/data-splits.md); the runs here used the old sets.

One deep network that produces the final order. Read-only design: code and docs were read, nothing was run and no
parquet or npz was opened. Tags: **[code]** read in the code, **[local]** measured and on disk or in our docs,
**[est.]** estimate, **[check]** to confirm before relying on it. It builds on the
[postmortem](../review/2026-11-17-cross-encoder-postmortem.md), the [first design](../review/2026-11-16-deep-ranker-design.md),
[ranker ideas](../review/2026-11-17-ranker-ideas.md) and [decoder reuse](../review/2026-11-18-decoder-for-ranker.md).

## Design in short

- **One listwise network scores every candidate of the list; its order is the submission.** No pre-ranker, no gated
  scorer or regime gate, no GLACIER statistics or rerank, no same-formula union, no fusion, nothing fitted on
  validation.
- **Each candidate is a short token stream:** a readout, one scalar token (fingerprint base score, list memberships,
  de novo share, mass error, priors) and its **spectrum tokens with explicit m/z**: GLACIER's predicted peaks under
  the query's condition (milestone 1), plus its real library spectra (milestone 2). The stream cross-attends to the
  query (raw peaks with the same m/z embedding, encoder tokens, bit tokens); a reader across the list replaces every
  gap, z-score and gate.
- **Trained on tier A** in three worlds drawn at .17 / .45 / .38, with de novo candidates in every list, prior
  dropout and prior-matched decoys.
- **One experiment = train + score** on frozen caches: about 30 min of GPU [est.].
- **Bar:** `outputs/experiments/step5/sub21-shipped`: board-like .420, novel class 1 .684, novel undocumented class 2
  .538, novel class 3 .209 [local, `report.json`]. The board decides.

## What it replaces

| Deleted | Where [code] | Its evidence now enters as |
|---|---|---|
| ~~Pre-ranker~~ kept (2026-11-19): the pool cut is the fast base's pre-ranker at depth 100 again | `inference/retrieval.py:251-277`, `build_crossencoder_caches.py pool` | The prior-free Bernoulli cut at 250 left novel COCONUT truths unlisted (.786 against sub 21's .940); see [board diagnosis, step 3](../../validation/runs/one-model-ranker/board-runs.md#step-3-results) |
| Gated scorer, 35 features, `spectral_top` ≥ .90 | `inference/ranking.py:21-57`, `forward_rerank.py:447-450` | Scalar token; gaps and leaders are the list reader's job |
| GLACIER statistics, depth 25, hand adduct list | `forward_rerank.py:34-40`, `rerank.json` (`depth`, `adducts`) | Predicted-peak tokens for every candidate and every adduct GLACIER was fine-tuned on; the adduct is embedded |
| Same-formula union, cap 2,000, prior-ordered | `inference/formula_pool.py:93-111` | A deeper prior-free list |
| MIST and blend cosines, union logit | `forward_rerank.py:42`, `mist_features.py` | The fused fingerprint already holds MIST |
| Analogue scores (`strong`, `linear`, `best`, `weighted`, `top`) | `inference/analogues.py:19` | One scalar kept, `spectral_neighbour_tanimoto` (`ranking.py:284`). The analogue spectra are dropped in milestone 1: top-3 scorer inputs by gain, no isolated value on disk [local, postmortem §3]; first family to restore if parity is short |
| Fragment features (`explained`, `formula_density`) | `inference/fragments.py`, `ranking.py:280-284` | Dropped: predicted peaks are the same evidence from a learned fragmenter. `unexplained_mass` is in the base score |
| Fusion after the head (38 or 14 weights fitted on validation) | `crossencoder/fusion.py` | Priors are candidate inputs |
| GLACIER atom tokens, Tanimoto < 1 neighbour tokens | `crossencoder/atoms.py`, `neighbours.py` | Dropped: atoms .022 alone, neighbours query-blind (.132 against .137 rolled) [local, postmortem §1-2] |

Kept from `src/enveda_casmi/crossencoder/`: `Attention`, `Block`, `Reader` (`model.py:47`, `99`, `133`), the flagged
bit keys (`model.py:62`), token-budget batches (`batches.py:223-252`), the class-1 world (`worlds.py`), the candidate
registry (`candidates.py`), the rolled partners, `metrics.py`, and `fusion.board_like` as the metric only.

## 1. Architecture

| Part | Content |
|---|---|
| Candidate stream | readout + scalar token + spectrum tokens: about 35-70 tokens a candidate [est.] against 100-174 before |
| Query memory | ≤ 128 raw peak tokens, ≤ 128 encoder mixed tokens, 64 bit tokens, 1 condition token; shared by the list, only the bit flags differ per candidate |
| Candidate encoder | 4 pre-norm blocks, width 256, 4 heads: self-attention over the stream, cross-attention to the memory, FFN |
| List reader | 2 layers over the readouts of the whole list (≤ 320), then a linear logit |
| Output | logit = reader logit + a · Bernoulli base score (one learned scalar, so step 0 ranks like the fingerprint list); listwise softmax |

About 6M parameters [est.; the first head was 5.47M, `profile-real.json`]. No query-level switch exists anywhere: a
strong library match, a split de novo list or a crowded window reach the logit only through the reader.

## 2. Inputs

| Input | Form | Source | Keyed by |
|---|---|---|---|
| Base score | scalars: cosine, Bernoulli log-likelihood, precision-like and recall-like sums, bit count (`model.py:35`) | fused fingerprint, 4,096 probabilities | joint × world |
| Bit tokens | top 64 bits, the ranker's own trained embedding + strength, flag "candidate has it" | same | joint × world |
| Encoder tokens | mixed memory, 512-d, projected | joint encoder | joint |
| Raw peaks | ≤ 4 spectra × 32 peaks: Fourier m/z, root intensity, rank, spectrum id | test rows | molecule |
| Condition token | adduct set, instrument, energies, spectrum count, precursor mass | test rows | molecule |
| Predicted peaks | per distinct (adduct, instrument class) of the query, 16 strongest peaks at 20 and 40 eV: Fourier m/z (same embedding as raw peaks), root intensity, rank, adduct, energy, "matches a measured peak within .01 Da" and that peak's intensity | fine-tuned GLACIER, all ten adducts | structure × condition |
| Real spectra (milestone 2) | the candidate's library spectra of the query's polarity, 16 peaks each, with a source embedding and the condition distance (same adduct, same instrument kind, energy gap) | bank | structure × world |
| List scalars | in spectral list, its encoder cosine and rank; fingerprint rank; in de novo list, share and rank; mass error; candidate formula = top predicted formula; largest Tanimoto to the top 5 spectral candidates | list generation | joint × world |
| Priors | COCONUT, log CID, substances, articles, ChEBI, PubChemLite, annotations, labelled; one learned "unknown" vector when dropped | pool arrays | structure |

- **Masses on both sides.** Peak matching becomes a lookup between two tokens that carry the same number; the first
  head had to find atom subsets summing to a mass the peak token did not expose [local, postmortem §1]. The match
  bit is arithmetic, not a rule; the comparator showed such tokens equal the five statistics (.623 against .620)
  [local, [bets](forward-model-bets.md#outcome-2026-11-14)], which is what parity needs.
- **No hand adduct list.** `rerank.json` predicts for four adducts and skips sodium. Here every adduct is predicted
  and embedded; how much to trust each is learned.
- **Swappable joint inputs.** Only three families depend on the joint model: fused probabilities, encoder tokens,
  and the lists with their de novo draw. They live in a "joint pack" per joint model; everything keyed by structure
  survives a swap ([caches](#6-iteration-loop)). The bit embedding is the ranker's own, so a new joint needs no
  shared table. A swap is a pack rebuild plus one retraining.

### Lists without the pre-ranker and the union

**Superseded on 2026-11-19 for the pre-ranker:** the pool cut is the fast base's pre-ranker at depth 100 (pack `v4-preranker-100`; [board diagnosis, step 3](../../validation/runs/one-model-ranker/board-runs.md#step-3-results)). The union stays out. The text below is the original decision.

- The pool search stays; its cut becomes the Bernoulli score alone. Depth is the one open number: the smallest depth
  whose truth coverage on validation class 2 is not below today's depth 100 plus union (depth-100 coverage .967; the
  truth enters only through the union on 4.6% of undocumented class-2 rows, 10% of novel ones) [local, overnight
  step 5, validation protocol]. Stage 0 reads 100, 200 and 250 on CPU.
- Deeper lists cost GLACIER predictions linearly; with ≤ 25 spectral and ≤ 25 de novo candidates the list stays
  ≤ 300.
- If no depth ≤ 250 recovers the union's rows, accept the loss: the union read +1.1 points locally and +.001 on the
  board (submission 11).

## 3. Training data

- **Molecules:** tier A, 14,277 training and 2,028 held-out lists [local, postmortem §4], minus any structure of the
  E180 replay, the 332 timsTOF held-out and the natural-product replay (metric key and first block).
- **The caches on disk are not the base.** `tier-a` and `validation` were built with `joint-novo-v5` and the gate
  bundle's pre-ranker (`chain-gpu.sh:5`, `store.py:12`), so .624, .436 and .569 are levels on those lists only.
  Everything is rebuilt on v4 ([cost](#6-iteration-loop)), and every arm has a control trained on the same caches.
- **Worlds, drawn first.** Each training list draws its world at .17 / .45 / .38, then a molecule among those that
  can train in it (class 1: has a reference; all: truth listed). The share is over loss-bearing lists and is logged
  every epoch. `training_plan` drew class 1 at 1/3 only where the truth was listed, which gave about .15
  (`batches.py:255-272`).

  | World | Bank and pool | De novo draw |
  |---|---|---|
  | Class 1 | the truth's other spectra stay; query rows and re-deposits out; 15% exact copies (`worlds.py`) | sampled with the class-1 prior |
  | Class 2 | every spectrum and analogue entry of the truth out; truth in the pool with its real priors | sampled with the truth masked |
  | Class 3 | as class 2, truth out of the pool; it is listed only if sampled, and then has no priors | same masked draw |

- **De novo candidates in every list,** as at inference. Tier A needs two draws: masked for all molecules, unmasked
  for those with a reference (`sample_crossencoder_novo.py` masks only).
- **Out-of-fold upstream.** GLACIER, MIST and the joint fine-tune held tier A out; the encoder's starting weights
  did not [local, validation protocol; **check** v4's `held_out.parquet`].
- **Full K-fold upstream: not now.** It is at least 8 h of GPU a fold (encoder, MIST 1.8 h, joint 2.3 h, GLACIER)
  [est.] and void at every joint swap. A GLACIER-only 2-fold would not fix the piece that saw tier A. Decide on a
  measured gap instead: tier A held-out against validation on de novo found and share, and the unrun bit-flag check
  and noise calibration (`check_crossencoder_bit_flags.py`, `calibrate_crossencoder_bit_noise.py`). A gap is met
  first with calibrated bit noise. K-fold becomes worth it only when the joint model is final and the held-out read
  still rises from 50% to 100% of tier A.

### Priors inside, without the shortcut

- **Prior dropout:** per list, with rate r, every candidate's priors become the unknown vector. r ∈ {0, .15, .3, .5}
  is chosen on real external truths, never on validation: the E180 replay with its computed priors
  (`data/prepared/e180-replay/molecules.parquet`, undocumented truths), the 332 timsTOF held-out and the
  natural-product replay (documented truths). Rule: the largest r whose better / worse count against r = 0 is not negative
  by more than 2 molecules on the natural products (59) or 5 on the 332; E180 class 2 is reported beside it.
- **Prior-matched decoys:** in 30% of class-2 lists [est. start] the softmax runs over the truth and the decoys at
  least as documented as the truth, so priors cannot rank the truth and the gradient goes to evidence. Most decoys
  are pool rows, so stage 0 counts the class-2 lists that hold at least 4 such decoys. If they are few, the
  documented rows of the mass window with the best base score beyond the cut are added to those lists instead.
- **Truths keep their real priors.** No pool-row counterfactual (submission 17, −.011).

## 4. Objective and hard lists

- Listwise softmax over the list, mean over molecules. One loss.
- **Hard lists in training:** truth + the 31 nearest candidates by base score + every spectral and de novo candidate
  + a random fill to 64. Held-out and validation are scored on whole lists. Keep truncation only if the whole-list
  read is not below a whole-list-trained control [postmortem idea 2].
- 30% peak-token dropout, and 10% family dropout drawn per list (predicted peaks, flags, encoder tokens, priors),
  so a list with a family absent everywhere is in distribution and the single-family reads come from one training.
  Per-candidate dropout made those reads out of distribution [local, postmortem §1].
- Rolled queries at every validation (`worlds.roll_partners`).

## 5. Validation and decision protocol

| Step | Read | Rows | Use |
|---|---|---|---|
| Learning | network MRR@25, own and rolled queries | tier A held-out on v4 lists: class 2 truth-listed, novel, novel with a competitor ≥ .8; class 1; class 3 | final epoch; against the control on the same caches |
| Decision | board-like, paired by row, end to end; the three groups reported beside it | the rows of `sub21-shipped/work/rows.parquet` (validation, `eligible`) | board-like against .420; groups against .684 / .538 / .209 (class 1 novel is 24 rows) |
| External truths | network MRR@25, better / worse counts | natural products 59 and the 332 as class 2 by exclusion, E180 500 by pool class, each built as a set directory with the tier A stages (about 1 h in all [est.]) | prior-dropout rate; breakage |
| Kernel guards | exact kernel replay on the same sets and the visible test | — | only once the kernel exists (end of milestone 1) |
| Verdict | one board submission, one change | — | decides; needs the user's approval |

Like-for-like rules, from the [submission 18 audit](../../validation/submissions/submission-18-audit.md) and the
[calibration](../evaluation/local-board-calibration.md):

- **Same rows, counted.** The step-5 table has 24 / 206 / 349 novel rows of 1,620; the cross-encoder validation set
  has 26 / 250 / 470 of 2,026 [local]. Join on the bar's row ids and assert the counts before any comparison
  [check which filter makes the difference].
- **Same upstream, own lists.** Fused probabilities, spectral search and the 64-sample de novo draw are sub 21's
  (`v4blend`); no table from another encoder (audit findings 1-4). The fingerprint list is re-cut by the new rule,
  so the comparison is end to end: a row where either side misses the truth scores 0.
- **The incumbent is in sample.** v10 was fitted on fold-0 validation tables; the network never trains or fits on
  validation. Level with .420 out of sample is parity. Mined held out (.770) is in sample for the encoder.
- **Local reads only catch breakage.** Board-like has had the sign right for clean model changes and this is one;
  refits never transferred, and nothing here is a refit.
- Differences are reported in points with better / worse counts; final epoch only.

## 6. Iteration loop

| Cache | Key | Changes on a joint swap | Build [est. unless stated] |
|---|---|---|---|
| Predicted peaks | structure × adduct × instrument class | only new structures | about 3M pairs for tier A: 1.5 h at 566 pairs/s (optimised port) or 8 h at the 110/s of `spectra-finetuned.log` [both local]; validation and replays under 40 min |
| Real-spectrum peaks, priors, fingerprints | structure | no | minutes |
| Raw peaks, condition | molecule | no | minutes |
| Joint pack: probabilities, encoder tokens | joint × molecule × world | yes | 15 min GPU [local rate] |
| Lists, 3 worlds | joint × molecule | yes | 2.5 h CPU for tier A [local rate] |
| De novo draws | joint × molecule × prior | yes | masked 2.9 h, class-1 1.3 h GPU, from 10.6 min per 990 molecules [local, `chain.log`] |
| Hard-list indices | lists | yes | seconds |

- First build on v4: about one day, 6-12 h of it GPU. The 620,858 structures of
  `forward-models/comparator/spectra-finetuned` are reused where structure and condition match.
- A full joint swap costs about 7 h. The quick version (new probabilities and tokens on v4's lists and draw, 15 min)
  screens a joint; the full one precedes any decision read.
- **One experiment:** 4 epochs on hard lists, about 20-25 min, plus about 1 min a scored set [est.; the first head
  ran 6.5 min an epoch on whole lists of 100-174 tokens a candidate, local].
- **Kaggle:** 400 molecules × ≤ 200 candidates × 1.5 conditions is about 120k pairs, about 7 min on two T4 at the
  assumed 140 pairs/s each, against today's cap-2,000 union decoding [est.; pseudo-hidden run before any push].

**Stage 0, before any training.** (a) CPU reads: list depth; plain base-score MRR on the held-out lists (the
baseline the first head never had); tier A against validation gap. (b) GLACIER prediction rate on 20k pairs, to
settle 110 against 566. (c) `profile_crossencoder.py` on synthetic then real batches: token budget from the
heaviest batch, loader wait, `--compile`, GPU utilisation; every speed-up applied before the first run.

## 7. Milestones

**Milestone 1, parity while deleting the stack.** First experiment, on the v4 caches:

| Run | Inputs | Answers |
|---|---|---|
| Control | scalars, flags, encoder tokens; no spectrum tokens, no priors | the first head's level on v4 lists |
| Control + priors | control with priors at r = .3 | what priors and lists give without new evidence |
| Full | + predicted peaks + de novo scalars + priors at r = .3 | parity; predicted peaks worth their place (held-out novel with a close competitor, own minus rolled) |
| Prior rates | full at r = 0, .15, .5 | r, on the three external sets |
| Whole lists | full, untruncated | whether hard lists stay |

Passed when the full run's board-like is not below .420 on the bar's rows, no group or external set shows
breakage, and it is above control + priors; then the kernel path (network
in `predict.py`, steps 3-6 removed, pseudo-hidden 400) and a board diagnostic.

**Milestone 2, the ceiling.** Each is one family or one arm on the same loop, with its control:

1. **Real library spectra with learned reliability** ([idea 1](../review/2026-11-17-ranker-ideas.md#1-calibrated-evidence-from-each-candidates-best-available-spectrum)).
   A labelled decoy is judged by its measured spectrum, the class-1 truth by its own reference, both in the token
   format of the predictions; the condition distance lets the network learn how far to trust each. Read: truth-listed
   class 2, the share of lost lists whose top competitor is labelled, class 1 not lower.
2. **Decoder node states as structure tokens** (untested arm). Per structure, the denoiser's node states for the
   clean graph at the first noise step, conditioned on the candidate's own exact bits; cached per structure,
   query-independent. Two trainings, flags on and flags off, each against its control. Read: novel with a close
   competitor (.624 on the old lists) and novel class 2 (.436), own minus rolled.
   - Needs: `GraphDenoiser.forward` to return `nodes` (`modeling/graph.py:440-446`); a no-token flag for structures
     outside the grammar (`chemistry.py:141-146`; charges, > 80 atoms); steps start at 1 (`training/losses.py:86-96`).
   - Leak to measure first: decoder pretraining excluded every labelled structure
     ([pretraining caches](../../data/pretraining-caches.md)); whether it saw the pool rows is a **check**. If it
     did, training truths are unseen and pool decoys seen, the reverse of the board's class 2. Run the
     seen-structure probe
     (`probe_crossencoder_seen.py` on these states) before reading the arm.
   - Cost: about 1M structures at 1-2k/s, 10-15 min; 28 GB at 512-d fp16, or 13 GB for hard lists only [est.].
3. **More molecules for the evidence path** (tier B or K-fold) only under the rule of [§3](#3-training-data).

## 8. Risks and kill list

| Risk | Guard |
|---|---|
| Priors become "documented = truth" | dropout rate from external truths, prior-matched lists; read priors-only (all evidence families dropped) on E180 |
| Parity missed because predicted-peak tokens under-read GLACIER | the comparator matched the statistics on these tokens; if short, the gap is attributed by family before anything is added |
| Recall without the union | list depth read; reported as end-to-end against common-candidate reads |
| Class 1 without a gate | real class-1 share, exact copies, visible test and spike-ins; if it fails the design stops, no threshold is added |
| Tier A bits cleaner than test bits | stage-0 gap read, calibrated bit noise |
| In-sample GLACIER on labelled decoys | the mix met at test [local, bets leak note]; milestone 2 item 1 replaces those predictions by real spectra |
| Class 3 trains on found truths only | by decision (the list mix); class-3 share and held-out class 3 logged |
| Kaggle time for whole-list predictions | pseudo-hidden run; depth is the lever |

Kill list:

- A fusion, a refit or any weight fitted on validation after the network; LightGBM anywhere.
- Any threshold on a query statistic; a hand list of adducts or classes.
- Pool-row or faked priors for truths.
- GLACIER atom tokens or analogue-neighbour tokens again; more epochs or a larger head on unchanged inputs.
- Whole-list training once hard lists hold; reruns for variance.
- Checkpoint choice by a held-out metric (the ten validations spanned .417 to .436); levels compared across cache
  builds.
- Full K-fold upstream before the joint model is final.
- Stop the line if the full run stays at or below control + priors after stage 0's fixes: then the network adds
  nothing to deleting code, and the board will not move.
