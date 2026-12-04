# Native ranker (deep-learning-native cross-encoder)

A ranker rebuilt around the physics of matching rather than S94's token stream; the full design, as agreed on
2026-12-04, is in [native-ranker-design.md](native-ranker-design.md). All v1 parts are kept (masked-peak `L_peak`, fp32
EMA, stripped checkpoints). Decision: the paired fold-0 read against S94 inner-0, then the board; must-pass checks are
train/kernel parity on 40 molecules and a T4 fp32 NaN smoke test. The design's §6.4 gates are diagnostics only.

## Status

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

## Next

1. Kernel port of the fixed model (Submission session, worktree a6fd20b, checkpoint
   `runs/native-ranker-fixed-inner0/checkpoints/epoch-4.ckpt`): parity on 40 molecules, T4 fp32 NaN check; submit only
   with the user's OK.
