# Modular joint pipeline: overnight queue, part 1 (2026-11-14/15)

**Predates the 2026-11-24 fixes.** Every joint run here was trained before the
[teacher-fade and joint-sampler fixes](../role-table-length-runs.md#cooldown-and-joint-sampler-fixes-2026-11-24)
(each joint epoch redrew the same weighted sample), so its local reads may be off; board scores are unaffected.

## Overnight queue (2026-11-14/15)

The ranked queue of [what to run next](../../../research/encoder/joint-pipeline-next.md#ranked-queue), decided on the
2,016 molecules × 16 samples (`sample_joint_novo_lists.py --samples '[16]'`, `novo-2016/summary-16.json`: novel =
nearest training structure < .7, over all 2,016 rows) beside the usual 480. Each training: `joint-variant.sh NAME
TRAIN_ARGS EVAL_ARGS` in `outputs/training/queue-research.hold/` (waits for the CPU refits, a free GPU and 17 GB
of RAM; 410-step profile in `profiles/NAME`; full run with the speed floor at 70% of the profile's median window and
GPU use ≥ 80%; RAM guard at 6 GB; 480-molecule evaluation; 2,016-molecule sampling). Queue
`outputs/training/queue-overnight-joint.sh`, log `queue-overnight-joint.log`.

Switches added (each off by default, the earlier behaviour):

- `--frozen-encoder`: the encoder pass (formula head, bit head, kNN prior) under `no_grad`; its kNN memory keeps
  refreshing with the frozen queries (dropout is 0, so train mode equals eval); no formula, retrieval or encoder
  bit losses; the optimizer holds only the decoder (denoiser, bit-token embedding and strength) and MIST. CPU check
  on 6 molecules: graph and MIST losses identical to the full model's, no gradient in any encoder weight outside
  the decoder prefixes.
- `--detach-mist`: the mixed MIST probabilities (and fragment states) enter the decoder detached; MIST keeps its own
  loss.
- `--frozen-mist`: MIST under `no_grad`, no MIST loss and no MIST optimizer group.
- `--fragment-tokens`: MIST's token states before its last layer (11 tokens a spectrum, width 1,024), up to 4
  spectra of the molecule's set (truth's annotation in training; the first `--spectra-per-molecule` of them are
  MIST's mixture spectra, sharing one MIST forward; top-1 formula's annotation at evaluation), through a
  zero-initialised `Linear(1024, 512)` after the 64 bit tokens (fixed width 64 + 44, empty spectra padded); the
  decoder's global summary stays the bit tokens' mean. At initialisation the extra tokens change the graph loss
  by under 1% (CPU, 6 molecules: .1821 against .1833 with them padded out, which equals no fragments exactly).
- `evaluate_joint_pipeline.py --oracle --sample-curve`: oracle rows and more samples for the model's row.

### Baseline: `joint-finetune` on 2,016 molecules × 16 samples

| | all (2,016) | novel (954) | relative (1,062) | outside MassSpecGym train (990) |
|---|---|---|---|---|
| found@16 ↑ | .297 | .213 | .372 | .266 |
| p̂ ↑ | .120 | .087 | .150 | .120 |
| MRR ↑ | .217 | .151 | .275 | .199 |

Resampled with the same seed; equal to the earlier `joint-novo/samples` read (.297). A difference of .015 is about 2
standard errors on all molecules.

### (0) Oracle ladder and sample curve on `joint-finetune` (23:29-23:57), missing bits dominate

`joint-finetune/evaluation-oracle/summary.md`, 480 molecules, same seed and formula lists for every row:

| found@16 ↑ (p̂, MRR) | all | novel (226) | relative (254) | outside MassSpecGym train (224) |
|---|---|---|---|---|
| joint model | .287 (.111, .203) | .248 | .323 | .250 |
| false top-64 tokens padded out | .442 (.228, .363) | .420 | .461 | .353 |
| every true bit at 1 plus its false top-64 tokens | .610 (.331, .530) | .695 | .535 | .576 |
| true fingerprint and formula (ceiling) | .679 (.423, .612) | .774 | .594 | .656 |
| joint model, 64 samples (found@64) | .367 (.112, .249) | .310 | .417 | .299 |
| joint model, 256 samples (found@256) | .452 (.113, .269) | .394 | .504 | .375 |

- **Missing true bits cost more than false tokens**: supplying the true bits (keeping every false token) recovers
  32.3 of the 39.2 points to the ceiling; removing the false tokens alone recovers 15.5. On novel molecules 44.7
  against 17.2. Decision tree: fragment tokens (3) before MIST only (4).
- **Samples**: 256 samples find .452 against .367 at 64 (+.085, novel +.084, outside MassSpecGym +.076), over the
  +.05 bar: raise the Kaggle sample count at packaging (sampling cost is linear: about 15.7 min for 480 molecules at
  256). The truth rate does not move (.111-.113), so the gain is coverage at low counts, not the first rank (MRR +.02).

### (0b) Radius-split oracle on `joint-finetune` (2026-11-15 12:10-12:21), radius 0-1 carries the gap

Lever 3 of the [fingerprint gaps review](../../../research/review/2026-11-15-fingerprint-gaps.md#measured-radius-split-oracle-was-lever-3).
`evaluate_joint_pipeline.py --oracle` now adds two rows: the model's top-64 tokens with only the true radius 0-1
bits set to 1, and with only the true radius-2 bits set to 1 (a bit's radius is its smallest environment radius in
the truth; all 21,320 true bits matched). Queue job `93a1-radius-split-oracle.sh`, output
`joint-finetune/evaluation-radius-oracle/summary.md`, 480 molecules × 16 samples, same seed; the earlier rows
reproduce exactly (.287, .610). Radius 0-1 bits are 61% of the true bits.

| found@16 ↑ (p̂, MRR) | all | novel (226) | relative (254) | outside MassSpecGym train (224) |
|---|---|---|---|---|
| joint model | .287 (.111, .203) | .248 | .323 | .250 |
| true radius-2 bits at 1 plus its top-64 tokens | .358 (.152, .283) | .332 | .382 | .299 |
| true radius 0-1 bits at 1 plus its top-64 tokens | **.542** (.258, .427) | **.597** | .492 | .504 |
| every true bit at 1 plus its top-64 tokens | .610 (.331, .530) | .695 | .535 | .576 |

- **Radius 0-1 carries 79% of the gap** (.255 of .323; novel 78%, .349 of .447). True radius-2 bits are worth .071
  (novel .084), although they are two thirds of the novel misses. The decoder completes radius 2 from correct
  radius 0-1 bits and the formula; it cannot repair wrong radius 0-1 bits from radius 2.
- Decision (bar ≥ .45): the fingerprint target to improve is radius 0-1 recall (novel .753 in the top 64). Its
  missed novel radius-1 bits sit at median rank 173 of the blend (26% within 96, 37% within 128); reserving token
  slots for radius 0-1 bits changes nothing, so the gain must come from the predictor.

### (1) Frozen encoder (00:03-00:44), passes: new base

`joint-finetune-frozen-encoder` (`--frozen-encoder`; otherwise `joint-finetune`'s recipe). Profile 410 steps: 7.11
steps/s (140.8 ms a step against 176 ms), GPU busy 88%, peak 9.95 GiB. The first launch was killed at step 500 by a
single slow 100-step window (4.86 steps/s, a recompile) under the 4.98 floor; the guard now kills only after 3
windows in a row under the floor, and the run was relaunched with the measured estimate (`-killed` folder and log
kept). Full run 139.1 ms a step, 10,515 steps, about 25 min plus 3 min of per-epoch validation.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .219 | .152 | .769 | .910 |
| 1 | .238 | .175 | .767 | .910 |
| 2 | .250 | .177 | .769 | .910 |
| 3 | .289 | .185 | .776 | .910 |
| 4 | .250 | .170 | .774 | .910 |

| | frozen encoder | `joint-finetune` |
|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .294 / .213 / .367 | .297 / .213 / .372 |
| found@16 ↑, 2,016 outside MassSpecGym train | .260 | .266 |
| p̂ ↑ / MRR ↑, 2,016 all | .113 / .209 | .120 / .217 |
| found@16 ↑, 480 all / novel / outside MassSpecGym | .277 / .208 / .201 | .287 / .248 / .250 |
| found@16 ↑, 480 with the true formula | .321 | .302 |
| formula top-1 ↑ (480) | .908 | .921 |

Verdict: passes (found .294 ≥ .285 on 2,016, formula top-1 .910 at every epoch). Level with the first run on the
2,016 molecules (−.003, novel level) at 79% of the step time, with no encoder jolt by construction: the frozen
encoder is the base for (2)-(5). The 480 read is lower (−.010, novel −.040), inside the noise the 2,016 read
resolves.

## Inference-time scaling

Lever 3 of [the gap-to-top review](../../../research/review/2026-11-15-gap-to-top.md#3-inference-time-scaling-for-de-novo):
more joint-model samples, then a GLACIER rerank of the unique candidates. `joint-finetune` checkpoint, 480 evenly
spaced distinct validation structures of the 2,016 (`sample_joint_novo_lists.py --molecules 480 --samples
'[64,1024]'`, independent draws), `probe_joint_scaled_rerank.py` (fine-tuned GLACIER
`outputs/kaggle/glacier-rerank-v2/dataset`, the five match statistics against the measured spectra of the listed
adducts, averaged over the molecule's spectra; listwise softmax over them plus log sample share and 1 / count rank,
fitted 5-fold by molecule). Output `joint-finetune/scaled-sampling/` (`rerank/report.json`). 95% of molecules have a
spectrum under a listed adduct; the rest keep the frequency order.

| | found ↑ | truth-first ↑, by frequency | truth-first ↑, reranked | MRR@25 ↑, by frequency | MRR@25 ↑, reranked |
|---|---|---|---|---|---|
| all, 64 samples | .394 | .225 | .273 | .273 | .315 |
| all, 1,024 samples | **.519** | .246 | **.292** | .308 | **.357** |
| novel (219), 64 | .338 | .164 | .201 | .211 | .251 |
| novel, 1,024 | **.452** | .169 | **.224** | .230 | **.300** |
| outside MassSpecGym train (244), 64 | .340 | .193 | .234 | .235 | .270 |
| outside MassSpecGym train, 1,024 | **.459** | .230 | **.266** | .281 | **.323** |

- **Go** against the bar (found +.08 over 64 samples, novel truth-first +.03): found +.125 (novel +.114), novel
  truth-first .224 against .164 for 64 samples by frequency (+.059). Of that, the rerank alone is worth +.036 at 64
  samples (.164 → .201) and the extra samples +.023 on top of it; MRR +.084 all, +.089 novel against 64 by frequency.
- The rerank weights put most of the weight on entropy similarity and the matched share of predicted intensity;
  sample share stays positive.
- **Cost (3090, measured):** sampling 118 samples/s (32 × 1,024 in 277 s; 480 × 1,024 in 3,755 s, 7.8 s a molecule);
  610 unique candidates a molecule at 1,024 (44 at 64); GLACIER 454,337 structure-condition pairs for 309,960 unique
  candidates in 951 s with featurization (478 pairs/s, 2.0 s a molecule). **T4 [est.]:** sampling at the measured
  4.0× ratio of `predict.py` (fp16) about 31 s a molecule, GLACIER at a quarter of the 3090 about 8 s: about 39 s a
  molecule, 4.3 h for 400 test molecules on one T4 (about 2.2 h on both).

### 256-sample validation lists for the submission refit (02:17-03:25)

`joint-novo/samples/novo-256.parquet` (same 2,016 rows and format as `novo-16` / `novo-64`, `joint-finetune`
checkpoint, `sample_joint_novo_lists.py --samples '[256]'`; `timings-256.json`, `summary-256.json`,
`scored-256.parquet`; the 16/64 timings stay in `timings.json`). Sampling 3,932 s (65.5 min, 1.95 s a molecule, 131
samples/s on the 3090) plus 2 min of loading and memory rebuild. found@256 .448 (novel .363, relative .525, outside
MassSpecGym train .402), p̂ .121, MRR .280, against found@16 .297 and found@64 .367 on the same rows.
