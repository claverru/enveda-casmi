# Modular joint pipeline

Started 2026-11-14. One model, fine-tuned jointly end to end on our labelled spectra: our encoder's formula head →
fingerprint = mean(encoder's bit probabilities, MIST mixed over the top formulas) → our structure-only pretrained
decoder. No retrieval, no scorer.

## Design

| Piece | Source | Role |
|---|---|---|
| Formula | `encoder-screen-512-gems-3p` (`fold-0/checkpoints/last.ckpt`): encoder, kNN memory, Gaussian count head | Probabilities over the top 4 mass-consistent formulas |
| Fingerprint | Mean of the encoder's bit probabilities (head plus kNN prior) and MIST's; a fixed mean beat both sources on held-out isomers ([MIST in training](../../research/encoder/mist-in-training.md#probe-1-blend-of-mist-and-the-encoder)). MIST: `outputs/experiments/mist/finetune-all-adducts/checkpoints/final.ckpt` (the [MIST fine-tune](mist-finetune.md); released `mist_msg_aug.ckpt` before it) | 4,096-bit Morgan r2 probabilities under each formula's annotation, mixed by the formula probabilities |
| Decoder | `pretrain-full-t512-cool/decoder.pt`, the latest structure-only pretrained decoder ([full-cache pretraining](full-cache-pretraining.md)); diffusion marginals from its pretraining cache | Graph given the formula's atoms and the mixed fingerprint |

MIST-CF was tried as the formula step and dropped: formula top-1 .79 against the encoder's .855 outside MassSpecGym
([MIST-CF](../../research/encoder/mist-cf.md)).

### How the decoder is conditioned

Decoder pretraining (`training/pretraining.py`, `bit_tokens`) conditions the denoiser only on 64 bit tokens: the top
64 bits of the true fingerprint, each `encoder.predictor.embedding[bit] + encoder.predictor.strength(value)`, zero
bits padded; the formula enters as the atom list and the `formulas` counts. In pretraining every value is 1, so the
strength slope never trained. The joint model feeds `bit_tokens` the mean of the encoder's and the mixed MIST
probabilities, in training and at evaluation: values are the probabilities, so the tokens are differentiable in them
and the decoder loss reaches the encoder's bit head, MIST and, through the mixture weights, the formula head. Same MIST bit layout as ours ([MIST](../../research/encoder/mist.md)); our labels use the canonical
tautomer, MIST's training labels do not.

### Hard selections

- The 64 bits: `topk` on the probabilities; gradient flows only into the 64 chosen values, not into which bits are
  chosen.
- Formula candidates: per structure the truth plus the screen encoder's 3 best other formulas (`ranked_formulas`
  with votes), fixed in the cache; the mixture is a softmax over these 4. The truth is always among them in
  training; at inference the 4 come from the encoder's ranking and may miss it.
- No votes in training: the encoder's kNN memory gives votes only in evaluation, so training weights use the
  Gaussian log density plus the 2 ppm mass-error term; evaluation uses `ranked_formulas` with votes.
- MIST sees one random spectrum of the molecule's sampled set per step (`--spectra-per-molecule`, default 1); at
  evaluation its probabilities are averaged over the whole set ([MIST on all spectra](#mist-on-all-spectra)).
- The decoder's loss uses the true graph, so its atoms and formula counts are the truth's (teacher forcing); the
  formula reaches the decoder only through the fingerprint mixture.

### Loss

Decoder graph loss (as in pretraining: graph, hydrogens, valence, hydrogen total at the config's weights) + 0.1 ×
the encoder's formula NLL over its mass-consistent choices + 0.1 × MIST's fingerprint loss (cosine + 0.1 soft
Tanimoto + 0.4 folded cosines) on the truth's annotation, with MIST's intensity augmentation + 0.025 × the encoder's
retrieval loss (its config weight, keeping the memory queries aligned for the votes) + 0.1 × the encoder's bit BCE
(the encoder's own fingerprint loss, as MIST keeps its own; the encoder's detection gate is not used). Fused AdamW: encoder and decoder at 4e-4, weight decay .01; MIST at 1e-4, 1e-6. Warm-up 20% then
cosine to zero, clip 1, bf16, denoiser and losses compiled (`dynamic=True`), MIST compiled.

### Data

Fold-0 training spectra in the MIST annotation cache (test adducts, both polarities; the GLACIER fine-tune's
`held_out.parquet` excluded by structure, metric key and raw key) whose structure has a graph. Molecule batches as
in our fine-tuning (`data_loader`: size-bucketed, library weights, sampled spectrum sets, `trainer.epochs` 5).

## Steps

| Step | State |
|---|---|
| Joint model, cache builder, training and evaluation scripts | done |
| Profile cache (2,000 structures), training profile, evaluation smoke runs | done (below) |
| Job `outputs/training/queue-research.hold/40-joint-finetune.sh`: cache build if missing (about 11 min), fine-tune, evaluation; speed guard at 70% of 5.7 steps/s and 80% GPU use over 30 s | done ([first full run](#first-full-joint-fine-tune-2026-11-14-1708-1755)) |
| [Speed-up](#speed-up-2026-11-14) and per-epoch validation | done |
| Variants on the sped-up script, `outputs/training/queue-joint-variants.sh` (exact-PID waits; log `queue-joint-variants.log`): `70-joint-fragment-cap.sh`, `80-joint-prior-only.sh`, then the `60-mist-memory-offset.sh` rerun | done |
| [Overnight queue](#overnight-queue-2026-11-1415) of [what to run next](../../research/encoder/joint-pipeline-next.md#ranked-queue) | (0)-(5) done by 08:37: frozen encoder and detach MIST level (new base), fragment tokens, MIST only and all spectra no go; MIST fine-tunes running ([queue](#queue-after-0747-the-fingerprint-itself)) |

### Variants

One change each against the first run; whichever wins becomes the only behaviour.

- **Fragment cap** (`--fragment-cap 3`, run `joint-finetune-fragment-cap`): on the decoder branch MIST sees only the
  precursor and the 3 most intense annotated fragments per spectrum, for every candidate formula (MIST over-confidence on
  its training spectra, [MIST in training](../../research/encoder/mist-in-training.md#probe-2-mist-on-its-own-training-spectra):
  2-4 fragments match held-out quality). MIST's fingerprint loss keeps the full input on the truth's annotation;
  evaluation uses the full input.
- **Prior only** (`--prior-only`, run `joint-finetune-prior-only`): fingerprint = mean(MIST, the encoder's kNN prior
  alone); no bit head and no encoder bit BCE. Evaluate with `--prior-only`.

### Per-epoch validation

At each epoch end, `train_joint_pipeline.py` reads an evenly spaced 256 of `evaluate_joint_pipeline.py`'s molecules
with the training kNN memory as it stands (no rebuild): formula list with votes, MIST mixture, the blended
fingerprint, 16 samples. It logs `val/found`, `val/reciprocal_rank`, `val/bit_recall` (true bits in the blended
fingerprint's top 64 over true bits) and `val/formula_top1` to `metrics/metrics.csv`; the torch RNG is forked, so the
training stream does not change. The first pass took 58 s including compilation; `speed.txt` skips the window that
holds it and `timing.json` subtracts it.

## Profile (2026-11-14, RTX 3090)

Cache `outputs/experiments/modular-pipeline/joint-annotations-2k` (`--limit 2000`: 12,610 spectra, 2,000 structures,
16 s; candidate slots filled 100/99.4/99.3/99.1%). First profile (`joint-profile-blend`, 400 steps): 182.6 ms a step at
111 molecules a batch, peak 12.3 GiB, 11.4 GB RSS, about 2 min of compilation. Losses at step 400: graph .114 (from
.132), MIST loss .28, encoder bit BCE .017, formula NLL about 1e-4: on training molecules the screen's formula head
puts .9999 on the truth, so the mixture is in practice the truth's MIST fingerprint and the formula head learns little
through it.

### Speed-up (2026-11-14)

Training script on the full cache, 700 steps, same seed, before and after (scratch runs; speed from the 100-step
windows of `speed.txt`, GPU busy from `nvidia-smi` every 0.5 s inside them):

| | Before | After |
|---|---|---|
| ms a step (median window) ↓ | 192.2 | 176.2 |
| steps/s ↑ | 5.20 | 5.68 |
| ms a step, steps 50-699 with recompiles ↓ | 194.7 | 180.1 |
| GPU busy ↑ | 93.1% | 93.4% |
| peak CUDA ↓ | 12.3 GiB | 12.1 GiB |

Where the time goes (one 128-molecule batch, 304 spectra, 24 atoms, compiled, forward + backward):

| Piece | Before (ms) | After (ms) |
|---|---|---|
| whole step without optimizer | 187.5 | 171.5 |
| encoder and kNN memory | 80.4 | 74.7 |
| of it, kNN search over 2.54M rows (no gradient) | 24.9 | 20.3 |
| MIST (444 sequences) | 53.0 | 42.8 |
| decoder | 53.6 | 54.1 |
| clip and fused AdamW | 7.9 | 8.0 |

After the changes, GEMMs are 81 ms of the 165 ms of GPU time a step, the search kernel 13 ms, the backward 92 ms;
the 7-8% idle is mostly launch gaps between small kernels of the dynamic-shape graphs. The loader is not a limit
(collate about 50 ms a batch per worker, 8 workers).

Changes, each checked against the previous code:

- **MIST last layer only for the output token** (`mist/model.py`): the model reads only token 0, so the last layer
  runs attention, the pair term, the projection, the feed-forward and the norms for token 0 only. **MIST pair
  features on the 66 unordered token pairs** instead of 121: the nested absolute differences are symmetric, so the
  pair block runs once per pair and is gathered; with dropout active (MIST's own fine-tune) every ordered pair keeps
  its own mask. CPU fp32, cached joint batches, released and fine-tuned weights, eval and train mode without
  dropout: outputs within 7e-7, loss within 2e-7, gradients within 7e-7 relative.
- **kNN search in one kernel call** (`memory.py`, `search.py`): all queries at once (chunk 1,024, was 256), a 1-D grid
  with the query blocks of a bank tile adjacent so the tile is read once from DRAM, tiles of 64 queries × 64 depth.
  Identical scores and rows to the old kernel at 286 and 374 queries (GPU, real bank).
- **Bit head on valid peaks only** (`bits.py`): the 4,096-way head runs on the packed peaks (about a third of the padded
  rows are padding) and is unpacked for the same log-sum-exp; `BitPredictor.logits` takes the peak count. Joint loss
  on CPU (fp32, 6 molecules, every change): every loss within 7e-9, gradients within 1e-5 relative overall.

MIST runs in eval mode in the joint fine-tune (it is loaded with `.eval()` and Lightning keeps module modes): no
MIST dropout there. Kept as is.

Not applied: a larger batch is faster per molecule (batch size 256, about 181 molecules a step: 1.44 against 1.64 ms
a molecule at 128, −12%, peak 16.4 GiB) but changes the recipe; fp16-accumulate search (about twice the kernel speed)
moves scores by about one bf16 step and changes neighbour picks; bf16 softmax storage in the decoder (1-3 ms);
removing the two per-step syncs (fused-search capacity check, `graph_losses` empty-graph selection), worth at most
the small idle share.

Projection: the first run took 182.8 ms a step over 10,700 steps; scaled by 176.2/192.2, **about 168 ms (6.0 steps/s),
30 min** for 10,700 steps, plus about 2 min of compilation and about 4 min of per-epoch validation; with the 6-min
evaluation **about 42 min** for the job when the cache exists.

Evaluation (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`): loading a joint checkpoint rebuilds the kNN memory
on the bank, about 95 s; sampling costs about 10 s per condition plus about .12 s a molecule (GPU 100% busy), so the
full 503 is **about 6 min** for the three sampled rows. Without `torch.cuda.empty_cache()` after the rebuild the
allocator ran near 24 GB and sampling took 8× longer; fixed.

## Results

Untrained pieces (`--released`: screen encoder, fine-tuned MIST, pretrained decoder fed probabilities as strengths,
which it never saw in pretraining), 40 molecules, smoke only (`outputs/experiments/modular-pipeline/eval-profile-untrained`):

| Metric | Untrained pieces | Same, true formula | True fingerprint and formula (ceiling) | Submission de novo (64 samples) |
|---|---|---|---|---|
| found@16 ↑ | .075 | .125 | .700 | .217 |
| p̂ ↑ | .031 | .027 | .517 | .028 |
| MRR ↑ | .055 | .087 | .678 | .126 |
| formula top-1 ↑ | .900 | 1 | 1 | |

The joint fine-tune is the point; these numbers only check the path.

## Commands

The hold job runs these, with a speed guard (log in `outputs/experiments/modular-pipeline/joint-finetune.log`):

```
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run python scripts/adhoc/build_joint_annotations.py --encoder outputs/training/encoder-screen-512-gems-3p/fold-0/checkpoints/last.ckpt --annotations outputs/experiments/mist/annotations --output outputs/experiments/modular-pipeline/joint-annotations
uv run python scripts/adhoc/train_joint_pipeline.py --encoder outputs/training/encoder-screen-512-gems-3p/fold-0/checkpoints/last.ckpt --decoder outputs/training/pretrain-full-t512-cool/decoder.pt --fingerprint outputs/experiments/mist/finetune-all-adducts/checkpoints/final.ckpt --annotations outputs/experiments/modular-pipeline/joint-annotations --output outputs/experiments/modular-pipeline/joint-finetune
uv run python scripts/adhoc/evaluate_joint_pipeline.py --checkpoint outputs/experiments/modular-pipeline/joint-finetune/checkpoints/final.ckpt --output outputs/experiments/modular-pipeline/joint-finetune/evaluation
```

`--released` instead of `--checkpoint` evaluates the untrained pieces. Variants add `--fragment-cap 3` (training only),
`--spectra-per-molecule 4` (training only) or `--prior-only` (training and evaluation).

## Code

- `src/enveda_casmi/modular/`: `joint.py` (`JointModel`: the `MoleculeModel` from the screen and decoder plus MIST),
  `formulas.py` (formula lists and the training candidate scores), `fingerprints.py` (MIST mixture at
  evaluation), `structures.py` (formula-constrained sampling from formula lists).
- `scripts/adhoc/build_joint_annotations.py`, `train_joint_pipeline.py`, `evaluate_joint_pipeline.py`.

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
[forward models](../../research/encoder/forward-models.md#version-4-same-formula-pool-and-mist-2026-11-14))?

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

`joint-finetune-encoder-only` (`--mist-weight 0`: the decoder sees the encoder's fingerprint only). Final evaluation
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

## Overnight queue (2026-11-14/15)

The ranked queue of [what to run next](../../research/encoder/joint-pipeline-next.md#ranked-queue), decided on the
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

Lever 3 of the [fingerprint gaps review](../../research/review/2026-11-15-fingerprint-gaps.md#measured-radius-split-oracle-was-lever-3).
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

Lever 3 of [the gap-to-top review](../../research/review/2026-11-15-gap-to-top.md#3-inference-time-scaling-for-de-novo):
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

### (2) Decoder loss stopped before MIST, on the frozen encoder (03:33-04:15), level: MIST trains apart

`joint-finetune-frozen-encoder-detach-mist` (`--frozen-encoder --detach-mist`). Profile 7.03 steps/s; its GPU check
read 75% and stopped the first launch, but the full run reads 86.4% at the same speed (142.6 ms a step): the
profile's 30 s window had overlapped the end-of-profile validation. The GPU check now waits for the second speed
window (an earlier fragment-token profile read 78% across a recompile window at 2.7 steps/s). Superseded or
guard-stopped logs keep the suffixes `-gpu-guard` and `-superseded`.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .227 | .153 | .768 | .910 |
| 1 | .254 | .187 | .770 | .910 |
| 2 | .238 | .184 | .769 | .910 |
| 3 | .270 | .203 | .773 | .910 |
| 4 | .266 | .200 | .772 | .910 |

| | detach MIST | frozen encoder (base) |
|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .291 / .219 / .356 | .294 / .213 / .367 |
| found@16 ↑, 2,016 outside MassSpecGym train | .252 | .260 |
| p̂ ↑ / MRR ↑, 2,016 all | .115 / .213 | .113 / .209 |
| found@16 ↑, 480 all / novel / outside MassSpecGym | .277 / .221 / .228 | .277 / .208 / .201 |

Verdict: level (−.003 all, +.006 novel on 2,016, inside ±.015). The decoder loss gains nothing from reaching MIST:
from here MIST is frozen (`--frozen-mist`, no MIST loss or optimizer group) and the fine-tune is a decoder
fine-tune on fixed fingerprints. (3) was restarted on that base while it was still profiling (`-superseded`).

### (3) Decoder reads MIST's fragment tokens, frozen encoder and MIST (04:20-05:02), no go

`joint-finetune-frozen-encoder-frozen-mist-fragment-tokens` (`--frozen-encoder --frozen-mist --fragment-tokens`).
Profile 810 steps (from here: the GPU check of a 410-step profile at 8 steps/s overlapped the end-of-profile
validation and read 64%; `-gpu-guard` log): 8.26 steps/s median window, GPU 94%, peak 8.85 GiB. Full run 120.4 ms a
step (two single slow windows tolerated).

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .219 | .154 | .775 | .910 |
| 1 | .238 | .180 | .775 | .910 |
| 2 | .254 | .190 | .775 | .910 |
| 3 | .254 | .178 | .776 | .910 |
| 4 | .250 | .195 | .776 | .910 |

| | fragment tokens | detach MIST (reference) | frozen encoder |
|---|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .282 / .217 / .340 | .291 / .219 / .356 | .294 / .213 / .367 |
| found@16 ↑, 2,016 outside MassSpecGym train | .234 | .252 | .260 |
| p̂ ↑ / MRR ↑, 2,016 all | .103 / .203 | .115 / .213 | .113 / .209 |
| found@16 ↑, 480 all / novel / outside MassSpecGym | .265 / .212 / .223 | .277 / .221 / .228 | .277 / .208 / .201 |

Verdict: no go (−.009 all, −.002 novel against the reference; the bar was +.03). Per the tree the interface is not
the limit and the line closes. Caveat: the run also freezes MIST (the reference trains MIST on its own loss), and no
frozen-MIST run without fragment tokens was made; the gap to the reference is inside the ±.015 noise either way.

### Control: frozen encoder and frozen MIST, no fragment tokens (05:04-05:45)

`joint-finetune-frozen-encoder-frozen-mist` (`--frozen-encoder --frozen-mist`): the decoder alone fine-tunes on
fixed fingerprints. Profile 8.64 steps/s, GPU 84%; full run 113.2 ms a step, GPU 88%, peak 8.73 GiB.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .234 | .169 | .775 | .910 |
| 1 | .246 | .189 | .776 | .910 |
| 2 | .246 | .180 | .776 | .910 |
| 3 | .273 | .188 | .776 | .910 |
| 4 | .258 | .189 | .776 | .910 |

2,016 × 16: found .284, novel .218, relative .344, outside MassSpecGym train .246; p̂ .106, MRR .203. 480: .287,
novel .217, outside MassSpecGym .237. Against the fragment-token run on the same base (.282 / .217): fragment tokens
are level (−.002), so (3)'s no-go stands on a clean comparison. Against detach MIST (.291 / .219), freezing MIST
costs −.007 all, −.001 novel: inside the noise, so MIST's own training during the joint fine-tune adds nothing
measurable either. Every variant from the frozen encoder on sits at .28-.29: the decoder fine-tune is not where the
remaining gap is; the fingerprint is (the oracle ladder).

### (5) MIST on all spectra, on the detach-MIST base (06:52-07:47), level: not adopted

`joint-finetune-frozen-encoder-detach-mist-all-spectra` (`--frozen-encoder --detach-mist --spectra-per-molecule 4`;
the planner picked the detach run as the best base: (3) failed and (4) had not produced a result yet). Profile 5.51
steps/s, GPU 85%; full run 183.9 ms a step (+41 ms against the base's 142.6 ms, the builder's estimate), GPU 91%, peak
11.10 GiB.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .215 | .160 | .769 | .910 |
| 1 | .219 | .162 | .768 | .910 |
| 2 | .246 | .204 | .770 | .910 |
| 3 | .266 | .194 | .768 | .910 |
| 4 | .266 | .189 | .769 | .910 |

| | all spectra | detach MIST (base) |
|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .295 / .219 / .364 | .291 / .219 / .356 |
| found@16 ↑, 2,016 outside MassSpecGym train | .261 | .252 |
| p̂ ↑ / MRR ↑, 2,016 all | .121 / .216 | .115 / .213 |
| found@16 ↑, 480 all / novel / outside MassSpecGym | .277 / .204 / .223 | .277 / .221 / .228 |

Verdict: level (+.004 all, novel level, p̂ +.006), under the +.015 bar at 29% more step time: S stays 1. The
train/evaluation mismatch in MIST's spectrum count is not what limits the joint model.

### Queue after 07:47: the fingerprint itself

The oracle ladder puts the gap in missing true bits; every decoder-side change since (frozen pieces, detach, fragment
tokens, all spectra) sits at .28-.29. Queued in `outputs/training/queue-overnight.d` (dispatcher
`queue-overnight-dispatch-2.sh` until 10:00 Nov 16), each MIST fine-tune profiled 2,000 steps first
(`queue-research.hold/mist-variant.sh`: speed floor 70%, GPU ≥ 80%, 10-min stall check), each followed by a decoder
fine-tune on the new frozen MIST (`--frozen-encoder --frozen-mist`, `MIST_CHECKPOINT`), read against the
frozen-MIST control (.284 / novel .218 on 2,016):

| Job | Change | Why |
|---|---|---|
| `85-mist-only.sh` | (4) `--mist-weight 1` on the frozen base, GPU floor 50% at its measured 10.68 steps/s | host-bound (no kNN, no bit head on the GPU: 54% busy at the fastest step of the night); the first launch was stopped by the GPU check |
| `90-mist-rank-loss.sh`, `91-joint-rank-loss-mist.sh` | MIST fine-tune from the released weights with `--rank-weight 0.1`: cross-entropy of a softmax over the 4,096 log probabilities, averaged over the true bits | the decoder reads the top 64 bits; the loss targets their recall directly instead of cosine |
| `92-mist-66k.sh`, `93-joint-66k-mist.sh` | the same fine-tune 3× longer (66,000 steps) | the 22,000-step fine-tune gave +.067 isomer RR and still saw fewer spectra than MIST's own recipe |
| `93b-mist-sim-coconut.sh`, `93c-joint-e2e-sim-coconut-mist.sh` | half of each batch from 1.66M fine-tuned-GLACIER spectra of 416k COCONUT structures MIST has never seen (`--simulated-share 0.5`), 66,000 steps, read against 92/93 ([design](mist-finetune.md#simulated-coconut-spectra-in-the-fine-tune-queued-2026-11-15)) | the missed bits are rare radius-2 environments; structure coverage is the lever of the right size ([review](../../research/review/2026-11-15-mist-bottleneck.md#1-simulated-coconut-spectra-in-the-mist-fine-tune)); bar novel found@16 +.03 on 2,016 |
| `94-mist-pooled.sh`, `95-joint-pooled-mist.sh` | `--pooled 4`: batches of structures with up to 4 spectra, loss on their mean prediction | the pipeline averages MIST over a molecule's spectra; pooled MIST is +.04 cosine on novel molecules, so train what is read |

### (4) MIST-only fingerprint, frozen encoder and MIST (08:03-08:37), no go: the mean stays

`joint-finetune-frozen-encoder-frozen-mist-mist-only` (`--frozen-encoder --frozen-mist --mist-weight 1`, evaluated
with `--mist-weight 1`; training skips the kNN search and bit head, `formula_only`). Two launches stopped at the GPU
check (54% in the profile, 46% in the full run at a 50% floor; `-gpu-guard`, `-gpu-guard-2`): with no kNN and no
bit head the step carries about 45 ms of GPU work under a fixed host cost of about 90 ms (the decoder's kernel
launches), hidden behind 100 ms of GPU work in the other configurations. Run at a 35% floor at the night's fastest
step: 94.9 ms, 74% GPU over the checked window, peak 8.73 GiB.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .223 | .172 | .747 | .910 |
| 1 | .215 | .173 | .747 | .910 |
| 2 | .250 | .179 | .747 | .910 |
| 3 | .242 | .191 | .747 | .910 |
| 4 | .258 | .199 | .747 | .910 |

| | MIST only | frozen-MIST control (mean) | detach MIST |
|---|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .264 / .208 / .315 | .284 / .218 / .344 | .291 / .219 / .356 |
| found@16 ↑, 2,016 outside MassSpecGym train | .228 | .246 | .252 |
| p̂ ↑ / MRR ↑, 2,016 all | .104 / .193 | .106 / .203 | .115 / .213 |
| found@16 ↑, 480 all / novel / relative / outside MassSpecGym | .269 / .217 / .315 / .219 | .287 / .217 / — / .237 | .277 / .221 / — / .228 |

Verdict: no go (all −.020, novel −.010 against the control, −.027 / −.011 against detach; the bar was novel ≥
base − .01 and all ≥ base − .02). Dropping the encoder's bits loses most on relatives (−.029), as finding 1 of the
research note expected, and novel molecules do not gain: the encoder stays in the fingerprint path and the mean
stays. (3) and (4) both fail, so by the tree the remaining loss is MIST's own accuracy: the MIST fine-tunes queued
after 07:47.

### MIST fine-tuned with a bit-ranking loss, decoder on it frozen (07:50-09:18), level

MIST: `outputs/experiments/mist/finetune-rank-loss` (`finetune_mist.py --rank-weight 0.1`, released weights, the
`finetune-all-adducts` recipe; 22,000 steps in 638 s, 99% GPU; ranking term 5.98 → 4.98, MIST loss part about .60 at
the end against .67 for `finetune-all-adducts`). Decoder: `joint-finetune-frozen-encoder-frozen-mist-rank-loss-mist`
(`--frozen-encoder --frozen-mist`, `MIST_CHECKPOINT`), 8.55 steps/s profile, 115.7 ms a step, GPU 80-85%.

| Epoch | val found@16 ↑ | val MRR ↑ | val bit recall ↑ | val formula top-1 ↑ |
|---|---|---|---|---|
| 0 | .223 | .170 | .779 | .910 |
| 1 | .266 | .183 | .779 | .910 |
| 2 | .246 | .174 | .779 | .910 |
| 3 | .266 | .188 | .779 | .910 |
| 4 | .230 | .179 | .779 | .910 |

| | rank-loss MIST | frozen-MIST control | `joint-finetune` |
|---|---|---|---|
| found@16 ↑, 2,016 all / novel / relative | .287 / .222 / .345 | .284 / .218 / .344 | .297 / .213 / .372 |
| found@16 ↑, 2,016 outside MassSpecGym train | .250 | .246 | .266 |
| p̂ ↑ / MRR ↑, 2,016 all | .107 / .207 | .106 / .203 | .120 / .217 |
| found@16 ↑, 480 all / novel / outside MassSpecGym | .269 / .212 / .201 | .287 / .217 / .237 | .287 / .248 / .250 |

Verdict: level with its control (+.003 all, +.004 novel; blend bit recall .779 against .776). The ranking term
barely moves the top-64 recall of the blend, so it does not reach the missing bits. The end-to-end run on this MIST
(`91b-e2e-rank-loss-mist.sh`, the coordinator's) started 09:18.
