# Joint v4 against joint v6: why submission 19 beat submission 23

Submission 19 (joint v4 retrieval, v14 refit) scored .431 on the public board. Submission 23 (joint v6, v15 refit)
scored .423. Submission 21 (v4, no refit) also shows .431 but ranks below 19 on the sorted board, so the refit added under .001 on v4. All reads below are on
CPU from stored outputs (2026-11-18 morning, GPU busy). Tables: `outputs/experiments/v4-v6/`.

## Verdict

**v6 is not measurably worse than v4 at any stage, and the board gap is inside its resolution.** Matched local reads
put v6 0 to 0.5 point below v4, which is consistent with a −.008 board read whose resolution is about .02. Two
things explain why we expected a gain and did not see one:

- **The changes behind v6 act on little of the test.** The carrier rule helps adducts that make up about 5% of the
  test's spectra (formate, ammonium, chloride). On `[M+H]+` (79%) it is level to slightly negative.
- **The local read we shipped on was inflated.** The v15 refit read .428 against .421 for v14, almost all of it from
  class 1 (novel class 1 +.044). Class 1 on validation is library matching of in-bank spectra, not timsTOF queries
  against public spectra. A refit that buys class 1 there has no reason to carry over, and refits have not moved the
  board before (19 above 21 by under .001).

A board read of v6 alone needs no new kernel: `outputs/kaggle/submission-gate-512-joint-v6-norefit` (v6 with v14,
built and replayed last night, never submitted) against sub 21 isolates the joint model. It is the only way to split
the −.008 between the model and the refit.

## What differs

| | v4 (`joint-finetune-e2e-merged-64-mist`) | v6 (`joint-finetune-e2e-merged-64-carrier`) |
|---|---|---|
| MIST warm start | `finetune-merged-64-20k` | `finetune-merged-64-carrier-20k` (carrier-aware annotation) |
| Joint annotations | `joint-annotations-64` | `joint-annotations-64-carrier` |
| Code line | `attention-head/control/code`: detector unused by the joint model | `src`: detector as a residual on the top 256 bits (see below) |
| Training | 10,515 steps, one run | 10,515 steps, crashed at 6,500 (a GPU job beside it) and resumed from step 4,769 |
| Config, encoder warm start, decoder, steps | same | same |
| Kernel retrieval | the joint encoder as is | the predictor converted to the gate layout: residual dropped, gate keys taken from the gate model (they only touch bit tokens, which retrieval does not read) |
| Ranker | v14 (refit on v4 tables) | v15 (refit on v6 tables) |

## Code differences

v4 trained with `CODE_PATH=outputs/experiments/attention-head/control/code` (`93c7e-joint-e2e-merged-64-mist.sh`);
v6 trained on `src` as of 2026-11-17, the code its export carries (`joint-novo-v6/dataset/code`). Diffing the two
over every file the joint model runs, two changes are live; the rest is inactive or equivalent.

1. **The detector became a residual on the fingerprint** (`modeling/bits.py`, `modeling/encoder.py`,
   `modular/joint.py`).
   - v4: `logits()` is head plus prior. The 2-layer detector only gates the encoder's own bit tokens in
     `predictor.tokens()`, which the joint model never calls: the decoder's tokens come from `bit_tokens()` on the
     blend (identical in both lines). So in v4's joint training the detector got no gradient.
   - v6: `logits()` = head plus prior, then `refined()`: the detector attends the spectrum tokens over the top 256
     base bits and adds a residual (initialised at zero). That changes the encoder half of the .5 blend the decoder
     reads, and it trains through the encoder-fingerprint BCE.
   - In the kernel the v6 retrieval drops the residual (BUILD conversion), so retrieval reads v6's base logits. The
     residual itself costs .4 point of novel R-precision (E4 read).
2. **The carrier rule in MIST's annotation** (`mist/annotation.py`): for `[M+NH4]+`, `[M+Na]+`, `[M+K]+`,
   formate and `[M+Cl]-`, each fragment is assigned under the kept and the lost carrier and the closer match wins.
   It acts in the MIST warm start, the joint annotation cache and the kernel's MIST step.

Inactive or equivalent:
- `mixed_memory` replaces `spectrum_memory` but returns the same tokens with `bit_readout: separate` (both configs).
- `loss_head`, peak targets (`data/dataset.py`, `training/losses.py`, `modeling/tokens.py`) are off
  (`peak_targets` unset).
- `bit_queries` is 0, and `noised_bits` is off (`bit_noise` 0).
- `torch.load` with or without `mmap`.
- **v4 in the kernel:** its export code (`joint-novo-v4/dataset/code`) is already the residual line, which loads v4
  by dropping the gate weights (`OBSOLETE`) and zero-filling the residual. Since v4's logits never used the gate,
  the kernel runs v4 exactly as trained.

Not versioned: `scripts/adhoc/train_joint_pipeline.py` itself changed between the two runs (the resume fix for v6's
restart), and v6 resumed from step 4,769.

## Reads

**Retrieval bits** on the 2,016 validation molecules (965 novel); the encoder bits as the kernel uses them (`bit-quality.csv`):

| R-precision ↑ (all / novel) | v4 | v6 |
|---|---|---|
| encoder | .628 / .497 | .625 / .494 |
| kNN prior | .644 / .509 | .643 / .504 |
| MIST | .696 / .605 | .696 / .604 |
| .5 blend (what retrieval uses) | .711 / .606 | .708 / .602 |

**By adduct** (`bit-quality-by-adduct.csv`; MIST, R-precision):

| adduct (validation n; test share) | v4 | v6 |
|---|---|---|
| `[M+H]+` (1,454; 79%) | .718 | .715 |
| `[M-H]-` (322; 16%) | .691 | .694 |
| `[M+CH2O2-H]-` (24; 2.6%) | .587 | .626 |
| `[M+Na]+` (105; 1.8%) | .599 | .577 |
| `[M+NH4]+` (50; 0.3%) | .557 | .646 |
| `[M+Cl]-` (11; 0.2%) | .469 | .535 |

**De novo**, 2,016 molecules × 64 samples (`samples/summary-64.json` of each table chain):

| ↑ | v4 | v6 |
|---|---|---|
| found, all / novel | .388 / .315 | .404 / .329 |
| truth share of samples, all / novel | .146 / .112 | .150 / .114 |
| reciprocal rank of the truth, all / novel | .280 / .215 | .276 / .213 |

**Candidate tables**, same probe (`probe_joint_novo_rerank.py` "version 2" line), and the shipped refit arms
(`work/report.json`, out of fold):

| ↑ | v4 | v6 |
|---|---|---|
| "version 2": board-like | .445 | .440 |
| "version 2": class 1 / 2 / 3 | .747 / .601 / .187 | .737 / .599 / .183 |
| shipped refit (v14 / v15): board-like | .421 | .428 |
| shipped refit: novel class 1 / undocumented class 2 / novel class 3 | .672 / .544 / .211 | .715 / .549 / .203 |
| np59 exact-kernel replay | .909 (sub 21's kernel) | .910 (the v6 smoke) |

## Not read

- v6's own joint evaluation (decoder reads on 480 molecules) and its 2,016 × 16 sampling: the resumed run skipped
  them. The 64-sample table chains above cover de novo.
- v6 on the 332 held-out exact replay: needs the GPU.
