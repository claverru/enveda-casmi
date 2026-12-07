# Native ranker line (S103–S109, closed 2026-12-06)

A ranker rebuilt around the physics of matching rather than S94's token stream; the design agreed on 2026-12-04 is in
[native ranker design](native-ranker-design.md).

**Outcome:** every native ranker lost to the token ranker on the board, although each read above S94 inner-0 on fold 0:

| Sub | Ranker | Fold-0 board-like ↑ | Public ↑ |
|---|---|---|---|
| S94 | token ranker, inner 0 (reference) | .622 | .466 |
| S98 | 25 inner-fold token rankers (board best) | — | .470 |
| S103 | native, fixed (`a6fd20b`) | .641 | .157 (derivative-row break, [below](#s103-board-collapse-157-against-s94s-466-diagnosis-of-2026-12-05)) |
| S104 | native-v2 Base (absent-prior masking) | .641 | .427 |
| S105 | native-v2 six blocks, six epochs | .643 | .421 |
| S107 | native v3 max (fixed) | — | .432 |
| S109 | native v4 GraphSpec | — | .435 |

The fold-0 gains came mostly from `enveda-180` and did not reach the hidden set; the line's closing entry is in
[closed ideas](../../../backlog/closed-ideas.md). Branches and worktrees were removed on 2026-12-06; the kernels are
recorded in [submissions](../../submissions.yaml).

## v1 and fixed runs

- **Worktree:** `../enveda-CASMI-native-ranker`, branch `idea/native-ranker` from main f9c45d8, with B2's
  merged-token loader cherry-picked (cda57ac). Merged to main only after a board score.
- **Code:** `crossencoder/native.py` (`NativeRanker`), `native_query_arrays` in `crossencoder/peaks.py`, native keys and
  input dropouts in `crossencoder/batches.py`, native loss, EMA and parameter groups in `crossencoder/training.py`,
  `--native` in `scripts/adhoc/train_crossencoder.py` (seeds `seed + read_fold` for both the trainer and the plan,
  family drop 0).
- **Caches:** `strat_*.npy` in the five fold sets (`build_crossencoder_caches.py native-queries`, about 20 s a set; 59
  peaks a molecule on average, 1 to 5 empty molecules a set).
- **First GPU check (2026-12-04, fold-0 set, 150 eager steps, RTX 3090):** step-0 `s_phys` equals 0.05 × the centred
  Bernoulli score (max |Δ| 4e-6) and `s_final == s_phys`; loss 3.25 → about 1.6 within 125 steps; 238 ms a step, 5.5 GiB
  peak, mean batch 18 lists of 135 candidates; about 1,070 batches per set and epoch.

- **Speed (2026-12-04, RTX 3090, 140 steady steps on fold 0):** eager 238 ms a step; compiling the whole loss
  recompiles across batch shapes (726 ms); compiling the parts (`NativeRanker.compile_parts`: axial blocks, spec and
  reader layers, fingerprint interaction, kernel core) gives 104 ms (27 graphs, 4.2 GiB peak, loader wait 0), about 37
  min for four epochs on five sets. Compiled and eager agree to rounding (scores within 8e-6, gradient cosine 1.000000).
  Eager GPU time was a quarter LayerNorm on the 64-wide pair tensor, then dtype casts and `amax` backward.

- **Reviews (2026-12-04):** an outside review and a code review; fixes up to worktree commit 7ed8cd7 (EMA kept out
  of the module tree with fp64 buffers, native resume from `raw_state_dict`, bit noise, sorted query buckets with caches
  rebuilt, `--exclude match` honoured, token-ranker flags rejected). Open: `score_ood_benchmarks.py` and
  `predict_ranker.py` do not read native batches yet.

- **Inner-fold-0 run `native-ranker-inner0` (2026-12-04 15:32–16:16, worktree 7ed8cd7, unit `native-ranker`, chain
  `outputs/training/logs/native-ranker.sh`):** S94's inner-0 recipe with `--native --merged-tokens --forward-drop 0.08`
  and no `--wide-match`; 21,962 steps at about 92 ms, compiled parts. Fold-0 read (`read_ranker_fold0.py` per pack,
  molecule-weighted over the five packs, reports in `one-model-ranker/reads/native-ranker/compare/`; local reads are not
  verdicts, the board decides):

  | Row | Rows | S94 inner-0 | B3 | Native | Δ vs S94 |
  |---|---|---|---|---|---|
  | Board-like MRR@25 ↑ | 35,208 | .622 | .627 | .647 | +2.5 |
  | Class 1 novel MRR@25 ↑ | 16,230 | .808 | .815 | .882 | +7.4 |
  | Class 2 novel undocumented MRR@25 ↑ | 31,196 | .758 | .768 | .782 | +2.4 |
  | Class 3 novel MRR@25 ↑ | 35,208 | .435 | .436 | .436 | +0.1 |
  | timsTOF board-like MRR@25 ↑ | 25,590 | .637 | .644 | .663 | +2.6 |

  Every pack gains +2.4 to +2.6 board-like. Board best: S98 .470.
- **Leak checks on this read (2026-12-04):** GLACIER peaks come from each set's out-of-fold `glacier-fold{k}-fixed`,
  and the read leaves out MassSpecGym-seen molecules. Within lists, truths and same-formula decoys carry identical stored
  masses (2.8M pairs on pack 0), so the candidate neutral loss cannot single out the truth. The gain is largest on
  molecules with 1–3 spectra (class 1 +7.6, class 2 +3.1), not on the many-spectra ones. With rolled queries, class-2
  novel MRR@25 falls below S94's (.056 against .074 on pack 0, .048 against .063 on pack 1).
- **Audit (2026-12-04):** no split or truth leak, but a timsTOF bank shortcut through the prior reader: in classes 2–3
  the rank-1 candidate is a bank structure .098 of the time on timsTOF against .064 elsewhere (S94 .067 / .074).
  `ce_embed` gave the spectrum encoder absolute collision-energy identity, which `--blind-instrument` is meant to hide,
  and the reader read the uncentred candidate states.
- **Fixed run `native-ranker-fixed-inner0` (2026-12-04 18:12–19:14, worktree a6fd20b, unit `native-ranker-fixed`, chain
  `outputs/training/logs/native-ranker-fixed.sh`):** `ce_embed` removed (`same_ce` kept in the attention bias), the prior
  reader takes the candidate states centred over the listed candidates (mean in fp32), and `score` writes a `physics`
  column (`s_phys`). Same recipe otherwise. Molecule-weighted fold-0 read over the five packs:

  | Row | S94 inner-0 | Native | Fixed | Δ fixed vs native |
  |---|---|---|---|---|
  | Board-like MRR@25 ↑ | .622 | .647 | .641 | −0.6 (every pack −0.4 to −0.6) |
  | Class 1 novel MRR@25 ↑ | .808 | .882 | .832 | −5.0 |
  | Class 2 novel undocumented MRR@25 ↑ | .758 | .782 | .796 | +1.4 |
  | Class 3 novel MRR@25 ↑ | .435 | .436 | .439 | +0.3 |
  | timsTOF board-like MRR@25 ↑ | .637 | .663 | .655 | −0.8 |

  Shortcut gate (`outputs/training/logs/native_gate.py`, `score` / `physics` columns):

  | Slice | S94 | Native | Fixed | Fixed physics |
  |---|---|---|---|---|
  | Rank-1 bank, classes 2–3, timsTOF ↓ | .067 | .098 | .072 | .076 |
  | Rank-1 bank, classes 2–3, not timsTOF ↓ | .074 | .064 | .069 | .083 |
  | e180 class 1 MRR ↑ | .782 | .875 | .809 | .792 |
  | e180 class 2 MRR ↑ | .771 | .792 | .806 | .740 |
  | e180 class 3 MRR ↑ | .484 | .480 | .485 | .484 |
  | dep_spec 0 (truth listed), not e180, class 2 undocumented MRR ↑ | .762 | .794 | .805 | .746 |
  | dep_spec 0 (truth listed), not e180, class 3 MRR ↑ | .801 | .828 | .823 | .796 |

  Native 7ed8cd7's checkpoints and the fixed run's epochs 1–3 were deleted 2026-12-04 (reads kept).
  The timsTOF bank gap closes (+0.3 points against +3.4), and most of native's class-1 jump was the shortcut. On class
  2, the physics score alone is below S94; the prior reader carries the class-2 gain.

## S103 board collapse (.157 against S94's .466), diagnosis of 2026-12-05

Cause not reproduced off the board yet. Read-only analysis of the kernel snapshot (`outputs/kaggle/ranker-native`), the
commit run (`outputs/kaggle/ranker-roles/result-native-five-rrf`) and the fold-0 reads.

**Leading lead: derivative rows.** The kernel always adds zero-shot derivative candidates (snapshot `REVISION`,
`derivatives` 15 s in the timings). The native ranker trained on pack `definitive` with `derivatives: False`, so the
fold-0 reads, the 40-molecule parity and the fp32 check never showed it one. A derivative-only row carries the same
provenance as a fingerprint-retrieved pool row (`in_spectral`, `spectral_score`, `in_novo`, `novo_share` all 0) because
native dropped the three reciprocal-rank scalars; it differs only in absent database priors, a combination no training
row has. On the 10-molecule visible slice (50 lists a kernel; derivative rows inferred as the structures outside the
pool and the labelled set that recur in all 15 lists of S94, S100 and S103, 12.8 a list):

| Row | S94 | S100 | S103 native |
|---|---|---|---|
| Lists led by a derivative row ↓ | .04 | .04 | .46 |
| Derivative rows in the top 5 ↓ | 0.58 | 0.86 | 2.60 |
| Derivative rows in the top 25 ↓ | 5.96 | 5.84 | 8.36 |
| Mean score of derivative rows, in list standard deviations | — | +0.75 | +1.47 |
| Rows above the truth (5 molecules × 5 units): derivative / de novo | 2 / 0 | 2 / 0 | 56 / 26 |
| Slice MRR, 5 known truths × 5 units ↑ | .960 | .960 | .517 |
| The same with derivative rows removed ↑ | 1.000 | 1.000 | .754 |

The ship log already had this before the submit: visible `mrr25` .0118 for S103 against .0210 for S100 on the same
slice.

**Second, smaller effect, cause open:** with derivative rows removed native still ranks 26 de novo rows above the
truths (slice MRR .754), which are trained molecules with their own spectra in the bank. Candidates: native does not honour a
near-exact library match, or the visible test's missing electron-mass correction (+0.55 mDa in positive mode, all slice
molecules are `[M+H]+`) disturbs its fine m/z inputs (Fourier periods down to 5 mDa, narrowest match kernel 2.8 mDa, no
m/z jitter in training). The hidden test is electron-corrected, so the second would not carry to the board.

**Cleared:** the kernel ran clean (exit 0, strict checkpoint load, finite EMA weights, options equal to S94's outside
the native flags). The network step locks rank 1 and is scale-free; the merge is rank fusion. `native.py`, `queries.py`,
`worlds.py` and `sets.py` equal worktree a6fd20b. The stages before scoring are shared with S100 (.460), which clears
them for a token ranker only.

**Not read:** the `store.py`, `candidates.py`, `priors.py` and `data/spectra.py` differences between the snapshot and
a6fd20b (the snapshot lacks training's `pool_key_priors`, so priors on rows outside the pool differ).

**Training-side reads** (inner-fold-0 holdout, five packs, no derivative rows) stay at or above S94 inner-0 on every
library with more than 200 lists; they could not see the break.

The S103 entry's "kernel path is broken on the hidden set" is unsupported: the port matches training on training row
types, and the kernel feeds a row type training never had.

**Root cause confirmed off the board (2026-12-05, research pass):** in fold-0 training all 536 rows with exactly absent
priors (`[0, 0.95, 0, …]` after scaling) and `in_novo == 0` are truths (uncatalogued non-COCONUT class-2 truths; every
pool decoy has `log_cid < 9.5` or `coconut = 1`). The prior reader learned that rule (MRR .995 on the 102 held-out pack-0
truths with the signature), and the kernel's zero-shot derivative rows carry exactly that signature. Counterfactual on
200 fold-0 molecules a world, 10 top-physics decoys given the signature: class 1 .710 → .118, class 2 undocumented .658 →
.131, class 3 .552 → .291 (S94 loses 0.2 points on class 2). The "second effect" is derivative rows present in only 2–4
of the 5 units, missed by the all-15-lists heuristic; the +0.55 mDa electron shift moves fixed class 1 by −0.25 points.

## Overnight queue 2026-12-05 (native-v2)

Fix in every job: in training batches, 10% of listed non-bank candidates (truth or not) get exactly absent database
priors (`batches.py` `NATIVE_ABSENT_SHARE`, provenance untouched): absent-prior non-novo rows go from 4 truths to about
2,390 rows a 256 molecules with truth share .008. Gate after every job: the slice table
(`outputs/training/logs/native_gate.py`, now with class-2 undocumented COCONUT truths and pack-0 class 2 with and without
the 102 shortcut truths) and the derivative counterfactual (`scripts/adhoc/native_counterfactual.py`, steal = share of
lists whose rank 1 becomes a perturbed row); the queue stops after job 1 if the class-2 undocumented steal exceeds 5%.
Queue: unit `native-v2`, `outputs/training/logs/native-v2/` (`queue.sh` runs the first ready job in `order`), steps in
`native-v2.steps`, reads in `one-model-ranker/reads/native-v2/`. One worktree a job, inner fold 0, five-pack reads:

| Job | Worktree (commit) | Change on job 1 |
|---|---|---|
| base | `enveda-CASMI-native-ranker` (b3e5596) | a6fd20b recipe + absent-prior masking |
| pretrain | `enveda-CASMI-native-v2-pretrain` (c00c66e) | stage 1 physics only (3 epochs, enveda-180 in at weight 0.35, spectral and de novo provenance zeroed, loss s_phys + 0.15 peak); stage 2 from its EMA, fresh prior reader, core at 0.25× lr, 4 epochs |
| pairgraph | `enveda-CASMI-native-v2-pairgraph` (601ff0f) | Tanimoto, same-formula and Tanimoto × spectral-score biases in the candidate-set attention, Tanimoto and same-formula in the reader, formulas in training batches, absent-bit FN vector `z_fn_ll` |
| k96-step | `enveda-CASMI-native-v2-k96-step` (f188c15) | 96 merged GLACIER tokens (`predicted-merged-tokens-96/`) and a fifth query band for energy lists spanning over 15 eV (`strat_*_step.npy`; 68% of fold-0 molecules have one) |
| scale6x6 | `enveda-CASMI-native-v2-scale6x6` (3e8ff14) | six axial blocks, six cosine epochs |
| combo | `enveda-CASMI-native-v2-combo` (0e64079) | pretrain + pairgraph + six blocks, stage 2 3 epochs |

### Results

Molecule-weighted fold-0 reads over the five packs (`outputs/training/logs/native-v2/agg.py`), gate tables in
`reads/native-v2/compare/<run>-gate.md`, counterfactuals in `<run>-steal.json` (clean → perturbed MRR@25, steal):

| Row | S94 | Fixed | Base | Pretrain | Pairgraph | K96-step | Scale 6×6 | Combo | 6×6 + pair edges |
|---|---|---|---|---|---|---|---|---|---|
| Board-like MRR@25 ↑ | .622 | .641 | .641 | .651 | .650 | .647 | .643 | .645 | .644 |
| Class 1 novel MRR@25 ↑ | .808 | .832 | .842 | .856 | .861 | .843 | .844 | .841 | .851 |
| Class 2 novel undocumented MRR@25 ↑ | .758 | .796 | .784 | .798 | .796 | .799 | .791 | .781 | .789 |
| Class 3 novel MRR@25 ↑ | .435 | .439 | .441 | .447 | .444 | .443 | .440 | .452 | .440 |
| timsTOF board-like MRR@25 ↑ | .637 | .655 | .655 | .669 | .667 | .662 | .657 | .662 | .658 |
| Pack 0 class 2 undocumented, 102 shortcut truths only ↑ | .693 | .995 | .770 | .725 | .764 | .771 | .775 | .767 | .784 |
| Pack 0 class 2 undocumented, shortcut truths out ↑ | .759 | .790 | .781 | .792 | .791 | .794 | .786 | .774 | .785 |
| Class 2 undocumented COCONUT truths (307) ↑ | .602 | .750 | .739 | .700 | .723 | .733 | .752 | .692 | .739 |
| Counterfactual class 1: clean → perturbed, steal | — | .710 → .118, 99.5% | .861 → .853, 5.6% | .850 → .850, 5.6% | .875 → .874, 5.1% | .859 → .837, 6.6% | .839 → .817, 6.6% | .847 → .855, 5.6% | .874 → .859, 4.5% |
| Counterfactual class 2 undocumented ↓ steal | 4.0% | 96.0% | .768 → .792, 4.7% | .789 → .799, 6.8% | .785 → .830, 4.2% | .789 → .781, 7.9% | .790 → .785, 5.8% | .775 → .796, 7.9% | .802 → .801, 5.2% |
| Counterfactual class 3 | — | .552 → .291, 78.5% | .751 → .746, 5.4% | .779 → .768, 6.3% | .778 → .769, 5.4% | .775 → .761, 7.2% | .755 → .746, 6.3% | .785 → .785, 4.5% | .754 → .743, 6.3% |

Base passes the gate: absent priors no longer lift a candidate (steal counts lists whose rank 1 was already a perturbed
top-physics decoy, so a few percent is the floor). The fixed-run counterfactual figures are the research pass's.
Pretrain (3 physics-only epochs on all non-inner-0 molecules with enveda-180 at 0.35, then 4 epochs with a fresh
reader, core at 0.25× lr) leads every five-pack row (+1.0 board-like over Base). Its class-2 steal is 6.8%, but the
perturbed MRR rises, so no hijack; the gate's halt rule applied after Base only. It loses 3.9 points on the 307
undocumented COCONUT truths (rank-1 bank share on them .182 vs Base .140).
Pairgraph (pair-edge attention bias in every block and the reader, `z_fn_ll`) ties Pretrain on board-like (.650),
leads class 1 (.861) and loses less on the COCONUT truths (.723, bank share .156); all its edge biases trained off zero.
K96-step (96 merged tokens, fifth stepped-energy band) gains only on class 2 (.799) and the COCONUT truths (.733); it
trails Pretrain and Pairgraph on board-like (.647) and its counterfactual is the weakest yet (class-2 perturbed MRR
falls .789 → .781, steal 7.9%), so absent rows lift a little again.
Scale 6×6 (six blocks, six cosine epochs) barely moves board-like (.643, +0.2 over Base) but is the best on the
COCONUT truths (.752, bank share .137); its counterfactual is mildly negative (class-2 .790 → .785, steal 5.8%).

Verdict (2026-12-05 morning review): Base is the clean submit candidate, a drop-in checkpoint swap on S103's kernel.
Pretrain's lift is almost all enveda-180 (its stage 1 trained on enveda-180 by design); flat on non-e180 dep_spec 0,
−3.9 on the COCONUT truths, so not submitted. Pairgraph's ungated reader edges propagate within dense enveda-180
series (−1.6 on COCONUT truths): hold. K96-step's fifth band learned almost the unknown band's mix, so its gain is
K = 96, at the highest steal and double PeakKernel cost: hold. Scale 6×6 (one line, no new caches) is the best v2
upgrade on natural-product and non-e180 slices. Combo (Pretrain + Pairgraph + 6×6, 3 + 3 epochs) did not
stack: board-like .645, class 2 undocumented .781 (below Base), COCONUT truths .692 (the lowest, bank share .179); its
only lead is class 3 (.452). Queue finished 11:12 CET; Base and Scale 6×6 went to Submission for packaging, submits
held.

Base (S104) and Scale 6×6 (S105) were submitted with two kernel snapshot fixes (`mass_error` `nan_to_num` in
`store.py`, `attach_inputs` on `checkpoints[1:]` in `predict_ranker.py`); board .427 and .421.
`native-v2-scale6x6-pairedge-inner0` (Scale 6×6 plus Pairgraph's candidate-set pair edges and `z_fn_ll`, no reader
edges, no pretraining) did not stack: board-like .644, COCONUT truths .739 with bank share .166 (6×6 alone .752 and
.137), class-2 counterfactual .802 → .801, steal 5.2%. Not submitted.

## v3 max and v4 GraphSpec (2026-12-05/06)

Built from the plan `native_ranker_v3_max.md` on the native-v2 Base backbone, inner fold 0, S94's recipe with
`--native` (v3 also `--wide-tokens --wide-match`), `--prior-drop 0.65 --forward-drop 0.08`, four cosine epochs at peak
3e-4, EMA 0.999, trained without derivative rows; the kernels add zero-shot derivatives at cosine .45 on staged parent
keys. Training needs jemalloc's purge (`_RJEM_MALLOC_CONF=background_thread:true,dirty_decay_ms:500,muzzy_decay_ms:0`):
without it Polars kept about 8 GB of freed memory per fold and the run swapped.

- **v3 max:** energy-stratified 128-peak queries, RDKit chemistry and `npx_v2` per structure, dual-polarity mass,
  1-bond cleavage matches, `wide_match_v2`, top-4 formula lists, ±H/±2H shift kernels, provenance 18, a bounded
  prior-reader delta. The first run was not submitted: a review found the forward drop overwrote GLACIER drops, an
  infinite physics margin, a derivative relabel in training and a delta penalty over all rows; the fixed run
  (`77365ce`) is S107.
- **v4 GraphSpec:** candidate bond graphs, 288-peak scans, native mass, 300-peak wide GLACIER pairs for every
  candidate, formula lists. The first training was killed by an out-of-memory at 23:34 (a CPU probe loaded the fold-0
  cache beside it); it resumed from epoch 1 into `native-v4-graphspec-inner0-resume` (about 1.5 it/s, 28,970 steps,
  GPU-bound). S109.
- **Gradient clipping:** the clip (1.0) fired on every step in both runs; the scalar `beta_bern` carried most of the
  norm (v4 7.8 of 9.2, v3 4.6 of 7.5), so the rest of the model trained at about a ninth of the nominal rate. Not
  fixed before the line closed.
- **Gates** (`scripts/adhoc/native_v3_gates.py` on the branch, pack 0, novel non-MassSpecGym inner-fold-0 molecules
  outside `enveda-180`, class-2 truth-listed MRR@25 with GLACIER or database priors dropped; counterfactual on 200
  molecules a class; recorded, not used as bars):

  | Row | v3 first | v3 fixed (S107) | v4 (S109) |
  |---|---|---|---|
  | full ↑ | .828 | .813 | .824 |
  | no GLACIER ↑ | .767 | .737 | .764 |
  | no database priors ↑ | .709 | .712 | .707 |
  | full − no priors ↓ | .119 | .101 | .118 |
  | COCONUT undocumented, full ↑ | .687 | .643 | .608 |
  | timsTOF, no priors ↑ | .738 | .749 | .764 |
  | counterfactual steal, class 2 undocumented ↓ | 7.3% | 8.4% | 10.7% |
  | counterfactual steal, class 3 ↓ | 7.2% | 4.5% | 2.9% |
