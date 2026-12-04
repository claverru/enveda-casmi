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

## Next

1. A short end-to-end `--native` fit (Lightning path, EMA, checkpoint save and resume), then the launch with
   `--prior-drop 0.5 --forward-drop 0.08 --cosine` explicit.
2. Inner-fold-0 training on S94's recipe with `--native`, read with `read_ranker_fold0.py` against S94 inner-0.
3. Kernel port (`predict_ranker.py`: native queries at inference, T4 fp32 batches) and the parity check.
