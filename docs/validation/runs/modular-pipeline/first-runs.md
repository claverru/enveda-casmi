# Modular joint pipeline: first runs and variants (2026-11-14)

The first joint fine-tunes of the [modular pipeline](design.md), the joint de novo list in the submission, and the variants of the evening.

**Predates the 2026-11-24 fixes.** Every joint run here was trained before the
[teacher-fade and joint-sampler fixes](../role-table-length-runs.md#cooldown-and-joint-sampler-fixes-2026-11-24)
(each joint epoch redrew the same weighted sample), so its local reads may be off; board scores are unaffected.

## First full joint fine-tune (2026-11-14 17:08-17:55)

`outputs/experiments/modular-pipeline/joint-finetune` (10,700 steps, 5 epochs, 5.4 steps/s; fingerprint = mean of
encoder and MIST probabilities; losses graph + 0.1 formula + 0.1 MIST fingerprint + 0.1 encoder bit BCE + 0.025
retrieval). Evaluation `joint-finetune/evaluation/summary.md`, 480 validation molecules, 16 samples, against the
submission's de novo list (64 samples, fine-tuned decoder) and the true-fingerprint, true-formula ceiling:

| | joint | joint, true formula | ceiling | submission (64 samples) |
|---|---|---|---|---|
| found@16 ↑, all | **.287** | .302 | .679 | .200 |
| found@16 ↑, novel | **.248** | .252 | .774 | .136 |
| found@16 ↑, outside MassSpecGym | **.250** | .268 | .656 | .219 |
| p̂ ↑, all / novel | **.111 / .089** | .122 / .096 | .423 / .510 | .054 / .029 |
| MRR ↑, all / novel | **.203 / .162** | .223 / .180 | .612 / .716 | .127 / .072 |
| formula top-1 ↑ | .921 | 1 | 1 | |

No per-epoch validation in this version (added in the speed-up work).

## Joint de novo list in the submission (2026-11-14)

Question: what is the joint model's de novo list worth inside version 4 (gated scorer, GLACIER rerank, same-formula
union, MIST; board-like .391 on the 990 molecules outside MassSpecGym training,
[forward models](../../../research/encoder/forward-models/glacier-rerank.md#version-4-same-formula-pool-and-mist-2026-11-14))?

### How the de novo list enters

- Tables `probe-analogue-tables-512-b3` come from `probe-spectral-dedup-512-b3/rows.parquet` (not
  `probe-unified-list-512-b3`, whose fingerprint lists are the short ones): per row `novo_keys`, `novo_counts`,
  `novo_smiles` (all candidates ranked by count, 32 samples of `ft-512-b3`), `samples`.
- `candidate_table` takes the top 25 and gives four de novo features: `in_novo`, `novo_share` (count / samples),
  `novo_reciprocal` (1 / rank) and the row's `novo_top_share`; generated candidates get the encoder features
  (cosine, Bernoulli, formula density from `ft-512-b3`), fragment explanation, analogue features and, when not
  labelled, the unknown priors. The diffusion decoder has no tractable likelihood, so the joint list enters the
  same way, by sample frequency.
- Variant: the joint model's lists replace those columns for every row (16 and 64 samples, drawn independently);
  everything else (spectral and fingerprint lists, encoder features, scorer recipe, GLACIER, union, MIST) is
  refitted 5-fold exactly as version 4.

### Leakage

All 1,860 validation truths (2,016 molecules) are outside the joint training set by structure id, metric key and
raw key (0 of 1,860), and all are in `glacier-finetune-all-adducts-tail/held_out.parquet`, which the joint cache and
the MIST fine-tune exclude; the screen encoder held out the same 2,048 molecules. Version 4 is measured only on the
990 molecules outside MassSpecGym training (MIST and GLACIER saw MassSpecGym), so class 3 there is novel to every
piece.

### Pipeline (CPU, validated)

- `scripts/adhoc/probe_joint_novo_tables.py` rebuilds the tables on CPU from saved encoder outputs: without
  `--novo` it matches `probe-analogue-tables-512-b3` exactly on every column that does not depend on the encoder
  (30-molecule check, 7,651 rows).
- `scripts/adhoc/probe_joint_novo_rerank.py` refits version 4 on any tables, reusing the reference caches and
  predicting only new GLACIER pairs (CPU about 11 pairs a second on 4 threads; it stops above `--limit`). On the
  submission's own tables: scorer scores identical, version 2 .388, **version 4 .3915** (class 1 .742, class 2 .568,
  class 3 .096) against the documented .3908.
- The encoder outputs need the kNN memory rebuilt on the bank (the checkpoint's saved memory gives different
  probabilities: cosine correlation .51 with the tables), so they come from the GPU job.

### Commands

Folder `outputs/experiments/modular-pipeline/joint-novo/` (code overlay `code/`, GLACIER copy `glacier/`,
`guard.sh` kills a job above its RSS cap or under 6 GB available).

- GPU, one job, `bash outputs/experiments/modular-pipeline/joint-novo/gpu.sh` (refuses to start if
  `nvidia-smi --query-compute-apps` is not empty): encoder outputs (about 3 min), then joint sampling of the 2,016
  molecules at 16 then 64 samples (load and memory rebuild about 3 min, 16 samples about 5 min, 64 about 16 min);
  **about 30 min [est.]**, 14 min without the 64-sample draw. It then starts `cpu.sh` detached (no GPU).
- CPU, `cpu.sh`: tables and version 4 refit per sample count, nice 19, 4 threads, 18 GB cap; about 20 min each plus
  new GLACIER pairs (up to 30,000, about 45 min, on CPU). Logs `cpu.log`, `tables-<n>.log`, `v4-<n>.log`; result
  `v4-<n>/bet4/report.json`.

### Results

Pending the GPU job.

## Variant A: fragment cap 3 on the decoder branch (2026-11-14 19:35-20:15), no go

`joint-finetune-fragment-cap`, sped-up script, otherwise the first run's recipe. Final evaluation (480 molecules, 16
samples) against `joint-finetune`: found@16 .279 vs .287, novel .221 vs .248, novel p̂ .082 vs .089, MRR .201 vs .203.
Per-epoch validation (256 molecules) found@16 .180 / .199 / .258 / .234 / .250. Capping MIST's input on the decoder
branch costs novel found; over-confidence is not the limit. Closed.

## Variant B: prior only, no encoder bit head (2026-11-14 20:15-20:56), no go

`joint-finetune-prior-only` (fingerprint = mean of MIST and the kNN prior; no bit head, no encoder bit BCE). Final
evaluation (480 molecules, 16 samples) against `joint-finetune`: found@16 .267 vs .287, novel .204 vs .248, outside
MassSpecGym .214 vs .250; p̂ .110 vs .111; MRR .203 both, novel .145 vs .162. Per-epoch found@16 .223 / .215 / .223 /
.254 / .250, bit recall .763-.777 (above the default run's .756 at the first epoch). The bit head stays: removing it
costs 4.4 points of novel found even though the blended bit recall is level or higher.

## Teacher fade (2026-11-14 21:18-21:59), no go

`joint-finetune-teacher-fade` (`--teacher-fade`: decoder bit strengths fade from the true fingerprint to the blend
over the first 2 epochs with the standard fine-tune's constants). Final evaluation against `joint-finetune`: found@16
.271 vs .287, novel .204 vs .248, outside MassSpecGym .201 vs .250; MRR .196 vs .203. Per-epoch found@16 .207 / .125 /
.191 / .246 / .254: epoch 2, as the teacher share runs out, collapses (formula top-1 .586, bit recall .605) and the
run never fully recovers. A first attempt crashed at its first epoch validation on an attribute bug (fixed).

## Control: no MIST (2026-11-14 21:59-22:38)

`joint-finetune-encoder-only` (`--mist-weight 0`, removed on 2026-11-29: the decoder sees the encoder's fingerprint only). Final evaluation
against `joint-finetune` (MIST weight .5): found@16 .165 vs .287, novel .102 vs .248, outside MassSpecGym .183 vs
.250; p̂ .053 vs .111; MRR .113 vs .203. Per-epoch found@16 .047 / .133 / .113 / .156 / .176. MIST carries the joint
gain (+12 points found, +15 novel); without it the joint fine-tune is below the submission's de novo list.

## MIST on all spectra

`--spectra-per-molecule S`: in training MIST saw one random spectrum per molecule, while at evaluation and sampling
`mist_fingerprints` averages MIST's probabilities over the molecule's whole set before the formula mixture.

- Per molecule up to S spectra of its sampled set (all when the set is smaller), drawn without replacement by a
  partial Fisher-Yates whose first draw is the old `np.random.choice`, so S = 1 draws the same spectrum.
- The drawn spectra are packed into MIST's one forward (no padding; the batch dimension was already dynamic); per
  formula their probabilities are averaged (share 1 / count, `index_add_` by molecule, no sync), then mixed by the
  formula weights, exactly as `mist_fingerprints` (probabilities, not logits).
- MIST's fingerprint loss stays per spectrum on the truth's annotation, averaged over all drawn spectra.
- S = 1 check (CPU fp32, 6 molecules of the 2k cache, set sizes 2-4 and 1): collate tensors identical to the old draw;
  every loss identical; gradients within 3e-9.
- Run on the overnight base as (5), below: level, not adopted.
