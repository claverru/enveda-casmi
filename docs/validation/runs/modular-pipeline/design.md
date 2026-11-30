# Modular joint pipeline


Started 2026-11-14. One model, fine-tuned jointly end to end on our labelled spectra: our encoder's formula head →
fingerprint = mean(encoder's bit probabilities, MIST mixed over the top formulas) → our structure-only pretrained
decoder. No retrieval, no scorer.

**Predates the 2026-11-24 fixes.** Every joint run here was trained before the
[teacher-fade and joint-sampler fixes](../role-table-length-runs.md#cooldown-and-joint-sampler-fixes-2026-11-24)
(each joint epoch redrew the same weighted sample), so its local reads may be off; board scores are unaffected.

## Design

| Piece | Source | Role |
|---|---|---|
| Formula | `encoder-screen-512-gems-3p` (`fold-0/checkpoints/last.ckpt`): encoder, kNN memory, Gaussian count head | Probabilities over the top 4 mass-consistent formulas |
| Fingerprint | Mean of the encoder's bit probabilities (head plus kNN prior) and MIST's; a fixed mean beat both sources on held-out isomers ([MIST in training](../../../research/encoder/mist-in-training.md#probe-1-blend-of-mist-and-the-encoder)). MIST: `outputs/experiments/mist/finetune-all-adducts/checkpoints/final.ckpt` (the [MIST fine-tune](../mist-finetune/INDEX.md); released `mist_msg_aug.ckpt` before it) | 4,096-bit Morgan r2 probabilities under each formula's annotation, mixed by the formula probabilities |
| Decoder | `pretrain-full-t512-cool/decoder.pt`, the latest structure-only pretrained decoder ([full-cache pretraining](../full-cache-pretraining.md)); diffusion marginals from its pretraining cache | Graph given the formula's atoms and the mixed fingerprint |

MIST-CF was tried as the formula step and dropped: formula top-1 .79 against the encoder's .855 outside MassSpecGym
([MIST-CF](../../../research/encoder/mist-cf.md)).

### How the decoder is conditioned

Decoder pretraining (`training/pretraining.py`, `bit_tokens`) conditions the denoiser only on 64 bit tokens: the top
64 bits of the true fingerprint, each `encoder.predictor.embedding[bit] + encoder.predictor.strength(value)`, zero
bits padded; the formula enters as the atom list and the `formulas` counts. In pretraining every value is 1, so the
strength slope never trained. The joint model feeds `bit_tokens` the mean of the encoder's and the mixed MIST
probabilities, in training and at evaluation: values are the probabilities, so the tokens are differentiable in them
and the decoder loss reaches the encoder's bit head, MIST and, through the mixture weights, the formula head. Same MIST bit layout as ours ([MIST](../../../research/encoder/mist.md)); our labels use the canonical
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
  evaluation its probabilities are averaged over the whole set ([MIST on all spectra](first-runs.md#mist-on-all-spectra)).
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
| Job `outputs/training/queue-research.hold/40-joint-finetune.sh`: cache build if missing (about 11 min), fine-tune, evaluation; speed guard at 70% of 5.7 steps/s and 80% GPU use over 30 s | done ([first full run](first-runs.md#first-full-joint-fine-tune-2026-11-14-1708-1755)) |
| [Speed-up](#speed-up-2026-11-14) and per-epoch validation | done |
| Variants on the sped-up script, `outputs/training/queue-joint-variants.sh` (exact-PID waits; log `queue-joint-variants.log`): `70-joint-fragment-cap.sh`, `80-joint-prior-only.sh`, then the `60-mist-memory-offset.sh` rerun | done |
| [Overnight queue](overnight-frozen-encoder.md#overnight-queue-2026-11-1415) of [what to run next](../../../research/encoder/joint-pipeline-next.md#ranked-queue) | (0)-(5) done by 08:37: frozen encoder and detach MIST level (new base), fragment tokens, MIST only and all spectra no go; MIST fine-tunes running ([queue](overnight-mist-arms.md#queue-after-0747-the-fingerprint-itself)) |

### Variants

One change each against the first run; whichever wins becomes the only behaviour.

- **Fragment cap** (`--fragment-cap 3`, run `joint-finetune-fragment-cap`): on the decoder branch MIST sees only the
  precursor and the 3 most intense annotated fragments per spectrum, for every candidate formula (MIST over-confidence on
  its training spectra, [MIST in training](../../../research/encoder/mist-in-training.md#probe-2-mist-on-its-own-training-spectra):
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
MIST dropout there, and the triangle pair path. Kept as is. Fixed history: from the 2026-11-15 validation fix
([MIST fine-tune](../mist-finetune/merged-64-and-joint.md#joint-runs-killed-at-the-end-of-epoch-0-2026-11-15-2300-2349)) to 2026-11-20,
`EpochValidation.measure` ended with `joint.fingerprint.train()`, so every joint run with epoch validation trained
MIST in train mode (dropout, the full pair path) after its first epoch validation, at 1.1-1.25 s a step against
0.78 s. `measure` now restores each module's mode
([2026-11-20 audit](../../../engineering/training-speed-2026-11-20.md#measured-and-applied-main-2026-11-20)).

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
