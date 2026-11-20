# MIST fine-tune

Started 2026-11-14 after the [MIST kill test](../../research/encoder/mist.md) passed: released `mist_msg_aug.ckpt`
isomer RR .625 and fusion with the encoder .638 against the encoder's .588 on validation-300 [M+H]+ outside
MassSpecGym training. Goal: the GLACIER precedent (+7 points of isomer RR from fine-tuning) for a second
fingerprint predictor, on every test adduct.

## Steps

| Step | State |
|---|---|
| Port, annotation, kill test | done ([research](../../research/encoder/mist.md)) |
| Annotation cache | done: `outputs/experiments/mist/annotations` (1,605,333 spectra, 244,568 structures, 51 s on CPU) |
| CPU profile of the fine-tune | done (below) |
| GPU profile and speed-up | done (below): 30.8 ms a step, about 12 minutes for 22,000 steps |
| GPU fine-tune | waiting for the user's approval |
| Readout | done: 22k ([below](#readout-of-the-fine-tune-2026-11-14)); 66k, simulated COCONUT and rank loss ([below](#readout-of-the-later-fine-tunes-2026-11-15)) |

## Recipe

`scripts/adhoc/finetune_mist.py`, based on `finetune_glacier.py`:
- **Data:** fold-0 training rows with a test adduct, every library, both polarities, from the annotation cache
  (`scripts/adhoc/build_mist_annotations.py`); the same 21,377 held-out structures as GLACIER
  (`glacier-finetune-all-adducts/held_out.parquet`: fold-0 validation plus `probe-isomer-negatives-20k`), excluded
  by structure, metric key and raw InChIKey first block. At most 4 spectra per structure × adduct × 10 eV band a
  pass: 1,443,498 rows, 5,638 batches of 256. [M+H]+ 928k, [M-H]- 320k, [M+Na]+ 65k, formate 62k, enveda-180 772k.
- **Inputs:** the true formula's annotation (MIST's training convention). Instrument: none, the released model
  does not embed it. Adducts: the ten test adducts; the four negative ones start from [M+H]+'s embedding.
- **Loss:** MIST's: cosine + 0.1 soft Tanimoto on the 4,096 bits + 0.4 × the summed cosine of the folded
  256-2,048-bit intermediate predictions. MIST's augmentation on the GPU (half the spectra: log-normal intensity
  jitter σ .2 and renormalisation, 10% of fragments dropped).
- **Optimiser:** AdamW, peak 1e-4, 500 warm-up steps, cosine to zero, weight decay 1e-6, gradient clip 5, bf16
  autocast, batch 256, 22,000 steps (3.9 passes, 5.6M spectra; MIST's own real-only recipe saw 9.2M).
- **Workers:** 4 loader workers, each batch a memory-mapped gather (0.4 ms per batch of 256 on one worker).
  Nothing per step on the CPU.
- **Speed:** `torch.compile` on the model, the augmentation and the loss; fused AdamW with the clip done in the
  module's `configure_gradient_clipping` (Lightning refuses `gradient_clip_val` with a fused optimizer); the
  target bit shifts built on the device (the CPU constant's copy forced one host sync a step).

## Profile (CPU only)

50 steps, batch 64, fp32, 4 threads, 2 workers (`outputs/experiments/mist/finetune-profile-cpu/timing.json`):
1.09 s a step, 59 spectra/s. Loss on 4 batches of our rows .98 for the released weights, .94 after these 50
warm-up steps.

**Projected GPU time from FLOPs:** 1.107 TFLOP per training step at batch 256 (`FlopCounterMode`, forward
and backward), so 45-75 ms a step at 15-25 TFLOP/s.

## Profile (GPU)

RTX 3090, batch 256, bf16, 4 workers; 300-step runs, timed over steps 100-300 (synchronised), `torch.profiler`
over steps 40-60, `nvidia-smi` every 0.5 s over the timed window.

| | Before | After |
|---|---|---|
| ms per step ↓ | 45.3 | 30.8 |
| spectra/s ↑ | 5,656 | 8,309 |
| GPU busy, nvidia-smi ↑ | 95% | 99% |
| GPU kernel time per step ↓ | 41.7 ms | 29.8 ms |
| loader wait per step ↓ | 0.07 ms | 0.06 ms |
| host syncs per step ↓ | 1 | 0 |
| peak allocated / reserved ↓ | 2.21 / 2.35 GB | 1.95 / 2.30 GB |

Step by step: the device-side shifts plus fused AdamW gave 39.5 ms (AdamW 7.2 to 2.5 ms of kernels); compiling
the model gave 32.3 ms; compiling the augmentation and loss gave 30.8 ms. Matrix multiplies are now about two
thirds of the GPU time. No allocator retries and under 0.6 GB of inactive split blocks, so `expandable_segments`
is not needed. The loader is far from a bottleneck. Batch 512 would give 9,469 spectra/s (+14%), but that is a
recipe change, so batch 256 stays.

Equivalence, 4 batches of 256 with dropout off: the compiled bf16 loss matches eager bf16 within 2e-4 (losses
.93-1.02). Compiled gradients sit as close to fp32 (8-9% relative difference) as eager bf16 does, and differ from
eager bf16 by 6%, less than bf16's own rounding. The compiled augmentation draws other random numbers with the
same statistics (49.6% vs 50.5% of spectra changed, 9.9% vs 10.0% of fragments dropped, precursor untouched).
Fused AdamW does the same update as foreach AdamW, up to rounding.

**Projected full run:** 22,000 × 30.8 ms is 11.3 minutes, about 13 minutes with start-up and compilation.

## Commands

Fine-tune (GPU, about 13 minutes, needs approval):

```
nice -n 19 .venv/bin/python scripts/adhoc/finetune_mist.py --config configs/baseline.yaml \
  --released data/external/mist/mist_msg_aug.ckpt --annotations outputs/experiments/mist/annotations \
  --output outputs/experiments/mist/finetune-all-adducts > outputs/experiments/mist/finetune-all-adducts.log 2>&1
```

Readout (CPU, about 5 minutes; adds the fine-tuned model on all ten adducts beside the released ones; the
encoder outputs and released thresholds are cached in the output folder):

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python scripts/adhoc/probe_mist_isomers.py \
  --config configs/baseline.yaml \
  --encoder outputs/training/encoder-screen-512-gems-3p/fold-0/checkpoints/last.ckpt \
  --checkpoints '["data/external/mist/mist_msg_noaug.ckpt","data/external/mist/mist_msg_aug.ckpt"]' \
  --finetuned '["outputs/experiments/mist/finetune-all-adducts/checkpoints/final.ckpt"]' \
  --calibration data/external/mist/compact/data/compact/msg/val/part_00000 \
  --data outputs/experiments/forward-models/validation-300 \
  --massspecgym outputs/experiments/forward-models/massspecgym/labels.parquet \
  --shortlist outputs/experiments/forward-models/rerank-512-b3/shortlist.parquet \
  --glacier outputs/experiments/forward-models/finetune-reads/final/molecules.parquet \
  --output outputs/experiments/mist/kill-test
```

## Bars for the readout

On validation-300 outside MassSpecGym training, against the released `aug` read:
- [M+H]+ isomer RR above .625 (go at .65), and the fusion with the encoder above .638.
- [M-H]- (18 molecules) above the encoder's .416; [M+Na]+ (26) at or above the encoder's .678, else sodium stays
  on the encoder alone.

## Readout of the fine-tune (2026-11-14)

`finetune-all-adducts/checkpoints/final.ckpt` (22,000 steps, 13:35-13:47), `probe_mist_isomers.py` on CPU,
validation-300 outside MassSpecGym training; output `outputs/experiments/mist/kill-test/summary.json`
(threshold .158). Isomer RR ↑ and Tanimoto ↑, true formula unless stated:

| Adduct, molecules | Encoder RR | MIST released RR | MIST fine-tuned RR | fine-tuned, predicted formula | rank fusion | Tanimoto encoder / released / fine-tuned |
|---|---|---|---|---|---|---|
| [M+H]+, 140 | .598 | .625 | **.692** | .686 | .654 | .484 / .491 / **.568** |
| [M+H]+ novel, 77 | .477 | .560 | **.601** | .591 | .542 | .356 / .427 / **.472** |
| [M+Na]+, 26 | **.678** | .473 | .532 | .532 | .587 | .512 / .429 / .510 |
| [M-H]-, 18 | **.416** | — | .399 | — | .409 | .383 / — / **.461** |
| [M-H]- novel, 15 | .360 | — | **.374** | — | .386 | .356 / — / .416 |

- [M+H]+: go (bar .65, fusion bar .638). The fingerprint mean of MIST and the encoder reads .705 / .593 novel
  ([MIST in training](../../research/encoder/mist-in-training.md)), above the rank fusion here.
- [M+Na]+ stays on the encoder. [M-H]- is level on rank (18 molecules) and better on Tanimoto.

### Readout of the later fine-tunes (2026-11-15)

Same probe, molecules, candidates and cached encoder outputs, all `final.ckpt`; output
`outputs/experiments/mist/isomer-readout/` (`summary.json`, `molecules.parquet`; log `isomer-readout.log`, 4 min 51 s
on CPU, peak RSS 5.9 GB). The 22k and released rows reproduce the table above. Isomer RR ↑, true formula; "+ encoder"
is the cosine of the mean of the two fingerprints (the joint pipeline's blend), "fusion" the summed log ranks:

| [M+H]+ | n | Released aug | 22k | **66k** | Simulated COCONUT 66k | Rank loss | Encoder |
|---|---|---|---|---|---|---|---|
| All | 140 | .625 | .692 | .705 | .680 | **.712** | .598 |
| Novel | 77 | .560 | .601 | .617 | .571 | **.625** | .477 |
| Relatives | 63 | .705 | .802 | .812 | .814 | **.819** | .746 |
| All, + encoder | 140 | .697 | .705 | .692 | .676 | .695 | |
| Novel, + encoder | 77 | .618 | .593 | .572 | .550 | .581 | |
| All, fusion | 140 | .638 | .654 | .654 | .644 | .659 | |
| Novel, predicted formula | 77 | .555 | .591 | .618 | .559 | .614 | |
| Tanimoto, novel | 77 | .427 | .472 | .457 | .458 | **.482** | .356 |

| Other adducts | n | 22k | 66k | Simulated COCONUT 66k | Rank loss | Encoder | 66k + encoder |
|---|---|---|---|---|---|---|---|
| [M+Na]+ | 26 | .532 | .589 | .532 | .562 | **.678** | .654 |
| [M-H]- | 18 | .399 | .440 | .449 | .490 | .416 | **.504** |
| [M-H]- novel | 15 | .374 | .391 | .445 | .450 | .360 | **.466** |

Paired against the 66k control, [M+H]+ (± standard error): 22k −1.3 ± 2.0 points (novel −1.5 ± 3.5); simulated
COCONUT −2.4 ± 2.2 (novel **−4.6 ± 3.3**, relatives +0.2); rank loss +0.7 ± 1.8 (novel +0.8 ± 3.0).

- **Simulated COCONUT: no go on its own bar** (novel isomer RR ≥ +3 points over the control): it reads 4.6 points
  below on novel [M+H]+ molecules, the opposite sign. Relatives are level, so the simulated half does not dilute
  them; it does not teach the novel environments either. Its decoder read (`joint-finetune-e2e-sim-coconut-mist`)
  decides, but this probe gives no reason to expect a gain. [M-H]- novel +5.4 ± 6.0 on 15 molecules is noise.
- **66k vs 22k and rank loss vs 66k: level** (inside ±2 points all, ±3.5 novel). Longer training and the rank loss
  move the isomer RR by about one point.
- **The fingerprint mean with the encoder now costs novel [M+H]+ rank:** 66k alone .617, mean .572 (−4.5 ± 2.8);
  the 22k model was level with it (.601 / .593). Relatives still gain (+2.7). On [M+Na]+ and [M-H]- the mean helps
  (+6.5, +6.4). A per-adduct weight, or MIST alone on [M+H]+, is worth reading in the joint pipeline, whose decoder
  reads the blend.
- FPNet, the public notebooks' fingerprint model, on the same molecules: [MIST](../../research/encoder/mist.md#public-fpnet-on-the-same-isomers-2026-11-15).

## Simulated COCONUT spectra in the fine-tune (queued 2026-11-15)

Experiment 1 of the [MIST bottleneck review](../../research/review/2026-11-15-mist-bottleneck.md#1-simulated-coconut-spectra-in-the-mist-fine-tune):
the missed bits are rare radius-2 environments, and structure coverage through simulated spectra is the lever of
the right size. Control: `finetune-all-adducts-66k` and its end-to-end joint fine-tune (jobs 92/93). Bar: novel
found@16 +.03 and all +.015 on 2,016 × 16; MIST novel isomer RR ≥ +.03; stop if relatives' recall falls more than
.01, then try a 25% share once.

**Cache.** `build_mist_annotations.py --simulated` reads the 21 shards of
`outputs/experiments/forward-models/glacier-pool-coconut-finetuned` (fine-tuned four-adduct GLACIER, "Orbitrap",
[M+H]+ and [M-H]-, 20 and 40 eV) and annotates each spectrum under its structure's formula (shard `formulas.npy`)
with the real cache's rule. It drops every structure whose metric key is held out by any of the five validation
folds (`fold_rows(config, k)` held molecules) or listed in `glacier-finetune-all-adducts/held_out.parquet`: 27,615
keys, 29 structures (the simulator had already dropped fold-0 validation). Output
`outputs/experiments/mist/annotations-simulated-coconut`: 1,664,812 spectra of 416,203 structures, bands 2 and 4,
`fingerprints.npy` per simulated structure; 10.00 fragment tokens a spectrum (every slot full), none empty; 2.7
minutes on 8 threads. Checks: 0 held-out keys left; shard formulas match RDKit on 200 structures; shard
fingerprints match `packed_fingerprint` of their SMILES (300 of 300), the same convention as the structure table
(on 33 metric keys shared with labelled structures, 23 have identical bits and the rest are other tautomer or charge
forms of the key); all 33 formulas match.

**Fine-tune.** `finetune_mist.py --simulated <cache> --simulated-share 0.5`: each batch of 256 is 128 real rows
(the usual capped passes) and 128 simulated rows (passes without replacement), targets from each cache's
fingerprints. 66,000 steps from the released weights, otherwise the `finetune-all-adducts-66k` recipe: 5.85 passes
over the real capped rows (the control 11.7), 5.07 over the simulated spectra. The released model reads the
simulated spectra more easily than ours (8 batches of 256, eval: loss .862 against .984, cosine .673 against .625).

**Profile (CPU).** Loader, one process, 1,950 batches of 256 after warm-up: .107 ms a batch real-only, .115 ms
mixed, against a 30 ms GPU step. Step, batch 64, fp32, 4 threads, 2 workers, 60 steps, warm compile cache: 1.207 s
a step mixed against 1.225 s real-only. The model sees the same shapes, so the GPU step is the control's (33-37
steps/s, 99% busy); `mist-variant-3.sh` checks it in its 2,000-step profile (GPU ≥ 80%, speed floor 70% of the
profile, 10-minute stall check).

**Commands.** Cache (CPU, done):

```
OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8 PYTHONPATH=src nice -n 19 .venv/bin/python scripts/adhoc/build_mist_annotations.py \
  --config configs/baseline.yaml \
  --held-out outputs/experiments/forward-models/glacier-finetune-all-adducts/held_out.parquet \
  --simulated outputs/experiments/forward-models/glacier-pool-coconut-finetuned \
  --output outputs/experiments/mist/annotations-simulated-coconut
```

Queued in `outputs/training/queue-overnight.d`: `93b-mist-sim-coconut.sh` (`mist-variant-3.sh
finetune-sim-coconut-66k "--steps 66000 --simulated outputs/experiments/mist/annotations-simulated-coconut
--simulated-share 0.5"`, about 37 minutes) and `93c-joint-e2e-sim-coconut-mist.sh` (`GPU_FLOOR=60
MIST_CHECKPOINT=…/finetune-sim-coconut-66k/checkpoints/final.ckpt joint-variant-2.sh
joint-finetune-e2e-sim-coconut-mist "" "" 5.68`, about 47 minutes with the 480 evaluation and the 2,016 × 16
sampling). Reads after them: `probe_mist_isomers.py` (novel [M+H]+ isomer RR, Tanimoto) and
`bottleneck-probes/missed_bits.py` (novel radius-2 recall) beside the 66k control.

## Merged multi-spectrum input (queued 2026-11-15)

Experiment 3 of the [MIST bottleneck review](../../research/review/2026-11-15-mist-bottleneck.md#3-mist-with-more-fragment-tokens-merged-over-spectra),
lever 1 of the [fingerprint gaps review](../../research/review/2026-11-15-fingerprint-gaps.md#1-more-evidence-per-molecule):
MIST reads one token set per structure × adduct instead of one spectrum. Output pooling (`--pooled`, job 94) averages
predictions and never shows the model the other spectra's fragments; this does.

**Design.**
- `enveda_casmi.mist.annotation.merged`: the fragment tokens of a molecule's spectra, de-duplicated by subformula at
  the maximum (square-root, per-spectrum normalised) intensity, the 20 strongest kept (`MERGED_FRAGMENTS`), CLS from
  the formula. `annotate(..., fragments)` keeps more than ten peaks a spectrum.
- Cache `outputs/experiments/mist/annotations-20` (`build_mist_annotations.py --fragments 20`, 1.3 min on 4 threads,
  peak RSS 6 GB): the same 1,605,333 rows (identical `rows.parquet`; slots 0-10 equal the ten-fragment cache on 20,000
  sampled rows), 16.3 fragments a spectrum against 9.1.
- `finetune_mist.py --merged 16`: each pass caps spectra as before (4 per structure × adduct × band), splits each
  structure × adduct into inputs of up to 16 capped spectra (365,251 groups, 1,427 batches of 256 a pass, so 66,000
  steps are 46 passes over molecules, each pass a new draw of the per-band cap), merges them in the loader (5.7 ms
  per batch of 256 on one worker) and trains on the merged input with the 66k recipe otherwise. The model has no
  positions: the released weights take 21 tokens unchanged (pair block 231 pairs against 66).
- The input convention travels with the weights: `Mist` settings carry `merged` (true for a `--merged` fine-tune,
  false for the released weights and earlier checkpoints), so every reader picks it up without a flag.
  `probe_mist_isomers.py --finetuned` and `fingerprint-gap-probes/readout.py` read one merged input per molecule ×
  adduct (all its validation spectra, 1-6 a molecule).
- Joint pipeline: `modular/fingerprints.mist_fingerprints` (evaluation, `sample_joint_novo_lists.py`,
  `pipeline/joint_novo.py`, the training's epoch validation) merges per molecule × adduct × candidate formula and
  weights each input by formula probability × its share of the molecule's spectra; `train_joint_pipeline.py`'s
  `JointDataset` merges the drawn spectra per molecule × adduct for each of the 4 cached candidates (MIST loss per
  input); `--fragment-tokens` refuses a merged MIST. Cache `outputs/experiments/modular-pipeline/joint-annotations-20`
  (`build_joint_annotations.py --fragments 20 --shortlist …/joint-annotations`: the same rows and candidates,
  re-annotated on CPU in 1.6 minutes with 2 workers, peak RSS 2.4 GB, 1.6 GB on disk; slots 0-10 equal the old cache
  on 20,000 sampled rows, 16.0-16.3 fragments a spectrum per candidate).

**Token counts** (3,000 random training structure × adduct groups, from the 20-fragment cache):

| Library | Spectra a group | Most fragments in one spectrum ↑ | Merged, cap 20 ↑ | Distinct subformulas over the group | Groups over 20 |
|---|---|---|---|---|---|
| enveda-180 | 3.3 | 18.9 | 19.0 (88% full) | 32.1 | 86% |
| gnps | 5.9 | 17.3 | 17.6 | 27.0 | 52% |
| pluskal_ms2 | 5.7 | 17.4 | 17.4 | 25.6 | 71% |

The 20 cap binds again on enveda-180: the merged input mostly adds tokens over the ten-cap, and the top 20 by maximum
intensity mixes spectra rather than adding all of them. A 30-token cap is the next step if this passes.

**CPU verification** (400 structures, `--merged 16 --batch-size 64 --steps 6 --device cpu --precision 32`): batches
of 64 × 21 × 10 tokens, 18.2 merged fragments an input; checkpoint written; 3.3 GB RSS. The released weights read the
20-fragment per-spectrum input at the same cosine as ten (.608 against .603 on 18 batches). The probe with this
checkpoint on 12 molecules runs end to end, its 66k-control column equal to `isomer-readout`'s, and the checkpoint
carries `merged: true`; `readout.py` on the 140 molecules reproduces
the 66k rows of the neighbour-share table above (radius 1, ≥ 100 structures, share 0: .333 / .290).
Side read, not a result: that near-released checkpoint (six CPU steps) with merged input already reads novel radius-1
recall .407 at neighbour share 0 against the 66k's .306 (108 bits), and lower in the .3-.7 band (.628 against .700).
Joint path, CPU: `JointDataset.collate` on 12 molecules of a 300-structure 20-fragment cache gives 14 inputs × 4
candidates × 21 tokens, spectrum shares summing to 1 a molecule, tokens equal to a direct per-input merge; MIST
forward, formula mixing, fingerprint loss and backward run (5.2 GB RSS). `mist_fingerprints` on 20 validation
molecules (304 spectra, up to 6 adducts a molecule, two formulas each): identical to the earlier per-spectrum code
for the 66k checkpoint, and within 5e-7 of a hand-built merged reference for the merged one.

**Profile and ETA.** 2.16 TFLOP a training step at batch 256 against .96 for the control (`FlopCounterMode`), so
about 69 ms a step against 30.8. Measured on the GPU (93a2, started 12:20): profile 69.1 ms a step, run 16.4 steps/s
(61 ms) at 99.7% GPU use, so 66,000 steps in about 67 minutes, done about 13:30.

**Queued** in `outputs/training/queue-overnight.d`:
- `93a2-mist-merged-spectra.sh`: `ANNOTATIONS=…/annotations-20 mist-variant-3.sh finetune-merged-spectra-66k
  "--steps 66000 --merged 16"` (profile of 2,000 steps with the profile's own `--steps`, GPU ≥ 80%, speed floor 70%
  of the profile, stall and RAM guards). `mist-variant-3.sh` now takes the cache from `ANNOTATIONS`.
- `93a3-mist-merged-readout.sh`, CPU, about 6 minutes: `probe_mist_isomers.py` with the 66k control and the merged
  checkpoint into `outputs/experiments/mist/isomer-readout-merged` (encoder outputs and thresholds copied from
  `isomer-readout`; `paired.json` with paired differences), then `fingerprint-gap-probes/merged.py` into
  `fingerprint-gap-probes/merged-66k` (`readout.py`: recall by radius × neighbour share, radius 0-1 precision);
  `fingerprint-gap-probes/paired.py` writes the paired differences; both summaries in the queue log.

**Readout (93a3, 2026-11-15 13:30): no go on its bar; the joint run (93a4) skipped.** `finetune-merged-spectra-66k`
against the 66k control, validation-300 outside MassSpecGym training, true formula, paired ± standard error:

| | Control | Merged |
|---|---|---|
| [M+H]+ isomer RR, all 140 ↑ | .705 | .719 (+.014 ± .022) |
| [M+H]+ isomer RR, novel 77 ↑ | .617 | .596 (−.020 ± .031) |
| [M+H]+ isomer RR, relatives 63 ↑ | .812 | .868 (+.056 ± .031) |
| [M+H]+ novel isomer RR, mean with the encoder ↑ | .572 | .586 |
| Novel top-64 recall, mean with the encoder, radius 0 / 1 / 2 ↑ | .971 / .742 / .416 | .967 / .766 / .451 |
| Novel radius-1 recall at neighbour share 0, MIST alone ↑ (108 bits) | .306 | .324 |
| Novel false bits in the top 64, mean ↓ | 34.4 | 33.4 |

The merged input lifts recall (novel radius 1 +.024, radius 2 +.035, relatives' isomer RR +.056) but not the novel
isomer rank, the bar; the evidence it adds helps molecules near the training set most. [M+Na]+ (26) .589 → .602 and
[M-H]- (18) .440 → .540 are small groups.

**Bars.** Pooled novel [M+H]+ isomer RR +.03 over `finetune-all-adducts-66k` (.617), and novel radius-1 recall +.05
where the neighbourhood lacks the bit (share 0 and ≤ .3). Only then the end-to-end joint run (novel found@16 +.03 on
2,016 × 16 against `joint-finetune` .297 / .213).

- `93a4-joint-e2e-merged-mist.sh` reads `isomer-readout-merged/paired.json` ([M+H]+ novel, true formula) and
  `fingerprint-gap-probes/merged-66k/novel_radius_share.csv` (radius 1, share 0, MIST alone; the mean with the encoder
  is logged beside it). Below either bar it logs "bar not met; skipping" and exits 0. Otherwise:
  `GPU_FLOOR=60 MIST_CHECKPOINT=…/finetune-merged-spectra-66k/checkpoints/final.ckpt
  JOINT_ANNOTATIONS=…/joint-annotations-20 joint-variant-2.sh joint-finetune-e2e-merged-mist
  "--spectra-per-molecule 16" "" ""`. That runs its own 810-step profile, because the merged MIST step costs more. It
  uses all of the molecule's drawn spectra (MIST costs one input per adduct either way), where the control
  `joint-finetune-e2e-66k-mist` trained on one. `joint-variant-2.sh` now takes the cache from `JOINT_ANNOTATIONS`.
  About 1 h.

**Joint run, ungated (`93b5`, 18:41-19:45): the best novel row of the day.** `joint-finetune-e2e-merged-mist`
(`--spectra-per-molecule 16`, the merged MIST, control code without the encoder attention head) on 2,016 × 16: found
.2917 / novel .2222 against the 66k e2e control's .2827 / .2065 (+.009 / +.016). The isomer-RR gate had failed, but
recall rose (novel radius 1 +.024, radius 2 +.035) and the decoder followed recall, not the isomer rank: the CPU readout
does not predict the end metric here.

### More tokens: 32 distinct subformulas (queued 2026-11-15)

The 20-token cap still binds: with 32 fragments a spectrum, a structure × adduct has 44 distinct subformulas on
average (enveda-180 49.5; 400 random structures), and a 32 cap is full for 83% of enveda-180 groups (64: 21%).
Training cost per step at batch 256 (`FlopCounterMode`): 2.16 TFLOP at 21 tokens (measured 61 ms), 4.05 at 33, 5.58
at 41, 7.33 at 49, 11.5 at 65; scaled by the measured rate, 66,000 steps take about 2.1 h at 33 tokens, 2.9 h at 41
and 6 h at 65. 32 is the largest cap within about 2 GPU-h.

- `Mist` settings gain `merged_fragments` (default 20, so `finetune-merged-spectra-66k` reads as before):
  `finetune_mist.py --merged-fragments`, and every reader (`probe_mist_isomers.py`, `readout.py`,
  `modular/fingerprints.mist_fingerprints`, `train_joint_pipeline.py`) annotates each spectrum with that many fragments
  and merges to that many.
- Caches: `outputs/experiments/mist/annotations-32` (`--fragments 32`, same rows, 23.3 fragments a spectrum, 1.0 min,
  7.6 GB RSS) and `outputs/experiments/modular-pipeline/joint-annotations-32` (`--fragments 32 --shortlist
  …/joint-annotations`, 1.5 min, 2.4 GB). The control code copy (`attention-head/control/code`) got the new `mist`
  package and `modular/fingerprints.py`, so the joint run keeps the old encoder head with the new MIST settings.
- CPU checks: 4 fine-tune steps (`--merged 16 --merged-fragments 32`) write `merged_fragments: 32`; the joint collate
  gives 14 × 4 × 33 × 10 inputs equal to a direct merge, forward, loss and backward run; `mist_fingerprints` matches a
  hand-built 32-cap reference within 6e-7; the probe reads the 32- and 20-cap checkpoints side by side (13.4 and 11.8
  fragments an input on 12 molecules).

**Fine-tune (`93c3`, 20:35-22:30): 103 ms a step**, 66,000 steps in 1 h 53 min. **Readout (`93c5`, diagnostic):**
against the 66k control, validation-300 outside MassSpecGym training, true formula, paired:

| | 66k | Merged-20 | Merged-32 |
|---|---|---|---|
| [M+H]+ isomer RR, all 140 ↑ | .705 | .719 | **.740** (+.035 ± .020) |
| [M+H]+ isomer RR, novel 77 ↑ | .617 | .596 | **.643** (+.027 ± .028) |
| [M+H]+ isomer RR, relatives 63 ↑ | .812 | .868 | .858 (+.045 ± .028) |
| Novel radius-1 recall, MIST alone / mean with the encoder ↑ | .726 / .742 | .762 / .766 | **.768 / .770** |
| Novel radius-2 recall, MIST alone / mean ↑ | .382 / .416 | .430 / .451 | .437 / .446 |
| Novel radius-1 recall at neighbour share 0, MIST alone ↑ | .306 | .324 | .315 |
| Novel false bits in the top 64, MIST alone / mean ↓ | 35.3 / 34.4 | 33.9 / 33.4 | 33.7 / 33.3 |
| Novel radius 0-1 precision, MIST alone ↑ | .529 | .551 | .553 |

Mid-run checkpoints (coordinator's read, [M+H]+ isomer RR, true formula, all / novel / relatives): step 17,566
.747 / .666 / .846; 35,161 .739 / .650 / .848; 52,546 .735 / .638 / .854; final 66,000 .740 / .643 / .858. Novel
peaks first and falls with longer training while relatives creep up: 66,000 steps over-train for novel molecules, so
the 64-token run uses 20,000.

More tokens turn the novel isomer rank around (−.020 at 20, +.027 at 32) and keep the recall gain. The joint run
(`93c4`) reads the end metric.

**Queued** (after the peak-target screen `93c1`):
- `93c3-mist-merged-32.sh`: `ANNOTATIONS=…/annotations-32 mist-variant-3.sh finetune-merged-32-66k "--steps 66000
  --merged 16 --merged-fragments 32"`, 2,000-step guarded profile first; about 2.2 h.
- `93c4-joint-e2e-merged-32-mist.sh`, ungated: the `joint-finetune-e2e-merged-mist` recipe (`--spectra-per-molecule
  16`, control code via `CODE_PATH`, GPU floor 60, its own profile) with `JOINT_ANNOTATIONS=…/joint-annotations-32`,
  run `joint-finetune-e2e-merged-32-mist`; logs 2,016 × 16 found against the merged-20 run and the 66k control. About
  1.3 h.
- `93c5-mist-merged-32-readout.sh` (CPU, diagnostic only): probe, `readout.py` and `paired.py` into
  `isomer-readout-merged-32` and `fingerprint-gap-probes/merged-32-66k`.

## Radius 0-1 weighted objective (queued 2026-11-15)

Lever 2 of the [fingerprint gaps review](../../research/review/2026-11-15-fingerprint-gaps.md#2-radius-0-1-weighted-objective),
after the radius-split oracle ([modular pipeline (0b)](modular-pipeline.md#0b-radius-split-oracle-on-joint-finetune-2026-11-15-1210-1221-radius-0-1-carries-the-gap)):
true radius 0-1 bits give found@16 .542 against .287 and padding out the false bits .442, so radius 0-1 recall and
precision both matter. Same per-spectrum recipe as `finetune-all-adducts-66k`; only the loss changes.

**Design.**
- `scripts/adhoc/build_bit_radii.py` (reuses `evaluate_joint_pipeline.bit_radii`): for the 244,568 structures of the
  annotation cache, the on-bits whose smallest environment radius is 0 or 1, packed like `fingerprints.npy`
  (`outputs/experiments/mist/bit-radii/masks.npy`), and per bit the share of its on-occurrences at radius 0-1
  (`shares.npy`). 28 s, 1.3 GB RSS; radii match the stored fingerprints on every bit. Radius 0-1 is 62.3% of the
  on-bits (the review's "two thirds radius 2" is the other way round); 666 bits are at radius 0-1 in at least half
  their occurrences.
- `finetune_mist.py --radii … --radius-weight 2`: the final cosine and soft Tanimoto with per-bit weights inside the
  sums (cosine of √w·p against √w·t): 3 on the truth's radius 0-1 on-bits (missed positives), 1 on its radius-2
  on-bits, 1 + 2 × the bit's radius 0-1 share on off-bits (false bits of mostly radius 0-1 type cost up to 3; mean
  off-bit weight 1.35). The folded intermediate terms stay unweighted. The review's extra BCE on radius 0-1 on-bits is
  left out: one mechanism, and the weighted Tanimoto already penalises both kinds of error.
- `fingerprint-gap-probes/readout.py <out> <checkpoint>` replaces `merged.py`: it reads a merged or per-spectrum MIST
  by its settings and writes, against the 66k bits, recall by radius (novel, relatives), by radius × frequency ×
  neighbour share, and a precision table (top-64 false bits a molecule, false bits of mostly radius 0-1 type, radius
  0-1 hits, radius 0-1 precision = hits / (hits + those false bits)), for MIST alone and the mean with the encoder.
  On the 66k checkpoint it reproduces `66k/bits.npz` exactly. 66k novel: 35.3 false bits in the top 64, 19.8 of
  mostly radius 0-1 type, radius 0-1 precision .529 (mean with the encoder .507).

**CPU verification.** Weighted loss with all weights 1 equals the unweighted loss (2.07872 both). Six steps,
`--radius-weight 2`, 400 structures, batch 64: checkpoint written, 2.7 GB RSS; masks lie inside the on-bits, weights
3.0 / 1.0 / 1.35 mean on radius 0-1 on-bits / radius-2 on-bits / off-bits. The GPU step is the control's plus a few
elementwise ops: about 31 ms, 66,000 steps in about 35 minutes.

**Queued** in `outputs/training/queue-overnight.d`:
- `93a5-mist-radius-weighted.sh`: `mist-variant-3.sh finetune-radius-weighted-66k "--steps 66000 --radii
  outputs/experiments/mist/bit-radii --radius-weight 2"`, about 40 minutes with the profile.
- `93a6-mist-radius-weighted-readout.sh`, CPU, about 6 minutes: `probe_mist_isomers.py` (66k and weighted) into
  `outputs/experiments/mist/isomer-readout-radius-weighted` with `paired.json`, and `readout.py` into
  `fingerprint-gap-probes/radius-weighted-66k`; the radius, share and precision tables in the queue log.
- `93a7-joint-e2e-radius-weighted-mist.sh`: bar novel radius-1 recall of the mean with the encoder ≥ .77 (66k .742)
  and novel [M+H]+ isomer RR not lower (paired, true formula); relatives' radius-1 change logged beside it. Below
  the bar it logs "bar not met; skipping" and exits 0. Otherwise `GPU_FLOOR=60 MIST_CHECKPOINT=…/finetune-radius-weighted-66k/checkpoints/final.ckpt
  joint-variant-2.sh joint-finetune-e2e-radius-weighted-mist "" "" 5.68`, the control's exact recipe, about 50
  minutes; read against `joint-finetune-e2e-66k-mist` at novel found@16 +.02 on 2,016 × 16.

If the merged run passes, merged input plus this weighting is the follow-up; not built. The filler jobs
`93b-e2e-rank-loss-mist.sh`, `94-mist-pooled.sh` and `95-joint-pooled-mist.sh` moved to
`outputs/training/queue-research.hold/` (rank loss and output pooling are on the stop list).

## Same-formula isomer contrastive term (queued 2026-11-15)

Neither our MIST nor the public FPNet trains against same-formula isomers (FPNet's negatives are random pool
candidates, mostly of other formulas: [MIST](../../research/encoder/mist.md#public-fpnet-on-the-same-isomers-2026-11-15)),
and isomer RR is the readout. GLACIER's listwise isomer term ([bet 1b](../../research/encoder/forward-model-bets.md#bet-1b-isomer-contrastive-glacier-fine-tune-2026-11-14))
failed because its decoys were easy for the forward model; for MIST trained from the released weights they are not
(below).

**Design.**
- Decoys: `forward-models/glacier-decoys/decoys.parquet` (bet 1b's mining: per labelled structure outside the
  GLACIER fine-tune's held-out set, the 16 same-formula pool members with the highest Tanimoto to the truth; held-out
  keys, the validation-300 candidates and the 20k probe's negatives excluded by key). `scripts/adhoc/build_mist_decoys.py`
  turns them into packed fingerprints (`packed_fingerprint` of the stored SMILES, identical to the tautomer-canonical
  path on 1,000 of 1,000 and 35× faster) and per-structure slots, dropping decoys whose fingerprint equals the
  truth's, any held-out structure's or any validation-300 candidate's (29,685 excluded fingerprints; key exclusion
  alone left 2,495 decoys sharing a validation-300 candidate's fingerprint, now 0). Output
  `outputs/experiments/mist/isomer-decoys`: 3,798,755 decoys, 241,381 of 244,568 structures with decoys, 15.5 a
  structure; 2.1 minutes on 4 processes, 1.9 GB RSS, 1.9 GB on disk.
- `finetune_mist.py --decoys … --isomer-weight 0.5`: + 0.5 × the listwise softmax cross-entropy over the cosine of
  the final prediction to the truth's and its decoys' fingerprints (temperature .05, truth positive; samples without
  decoys left out). Per-spectrum `finetune-all-adducts-66k` recipe otherwise. Loader: 1.1 ms a batch of 256 on one
  worker with decoys against .26 without; the GPU adds an unpack and a cosine over 256 × 17 × 4,096, so about 33 ms
  a step and 37 minutes for 66,000 steps.
- Weight .5: on 18 training batches the released weights have isomer cross-entropy 2.09 (truth above its decoys
  37.5% of the time, reciprocal rank .525) against a base loss of 1.04, so the term starts at about half the loss.
  The 66k model reaches .42 on the same, in-sample, rows (truth on top 90%) from the base loss alone; the term asks
  for that margin out of sample.

**CPU verification.** Decoy fingerprints match `decoys.parquet`'s Tanimoto to the truth (6 structures checked); 0
used decoys share a validation-300 fingerprint. Six steps, batch 64, `--isomer-weight 0.5`: checkpoint written, 2.7
GB RSS. A first version loaded the decoys under the dataset's `fingerprints` key and so replaced the targets
(truth cosine .24 against .85); the calibration above caught it before queueing.

**Queued** after the radius-weighted jobs:
- `93b1-mist-isomer-contrastive.sh`: `mist-variant-3.sh finetune-isomer-contrastive-66k "--steps 66000 --decoys
  outputs/experiments/mist/isomer-decoys --isomer-weight 0.5"`, about 45 minutes with the profile.
- `93b2-mist-isomer-contrastive-readout.sh` (CPU, about 6 minutes): as 93a6, into
  `outputs/experiments/mist/isomer-readout-isomer-contrastive` and `fingerprint-gap-probes/isomer-contrastive-66k`.
- `93b3-joint-e2e-isomer-contrastive-mist.sh`: bar paired novel [M+H]+ isomer RR ≥ +.03 and novel radius-1 recall
  of the mean with the encoder not lower; radius 0-1 precision of the mean logged beside it. Otherwise "bar not met;
  skipping", exit 0; on a pass the control's joint recipe as `joint-finetune-e2e-isomer-contrastive-mist`.

## Bit refiner: self-attention across candidate bits (queued 2026-11-15)

**Idea and evidence.** Every fingerprint bit is an independent sigmoid today: MIST's `predicted` links bits only through
its linear unfolding cascade, the encoder's bit logits are independent, and only the encoder's detector lets the top-64
tokens attend to each other, which can gate a bit but never add one. Missed novel radius-1 bits sit at median rank 173
of the blend ([modular pipeline (0b)](modular-pipeline.md#0b-radius-split-oracle-on-joint-finetune-2026-11-15-1210-1221-radius-0-1-carries-the-gap)),
inside a 256-bit candidate set; on the training inputs below the top 256 of the mean hold 88% of the true bits. Given
true radius 0-1 bits the decoder fills in radius 2 itself (found@16 .287 → .542), so bits depend on each other strongly
(radius-1 environments imply their radius-0 atoms; the formula bounds the atoms). The refiner learns that dependence
on the candidates.

**Design (first version: frozen inputs).**
- `enveda_casmi.modular.refiner.BitRefiner`: the top 256 bits of the mean of the encoder's and MIST's fingerprints,
  each a token of its bit embedding plus a linear map of (encoder logit, MIST logit, mean logit, the bit's radius 0-1
  share from `bit-radii/shares.npy`), and one formula token; a 3-layer pre-norm transformer, width 256, 4 heads; the
  refined logit is the mean's logit plus a zero-initialised head, so it starts at the mean. Bits outside the 256 keep
  the mean. No cross-attention to MIST fragment states or encoder peak states: neither is cached, and MIST's token
  states would be about 3 GB for the training set; the oracle's dependence is among bits.
- Training molecules: the 19,487 `probe-isomer-negatives-20k` structures. They are fold-0 training molecules that
  MIST's fine-tunes held out, so MIST 66k reads them out of sample; the encoder's kNN memory skips the molecule's own
  structure (its bit head saw them). `scripts/adhoc/build_refiner_inputs.py` writes their encoder probabilities
  (pooled over spectrum sets, as the probe reads validation), MIST 66k probabilities (mean over the ten MIST adducts'
  spectra, true formula), formulas, fingerprints and radius 0-1 masks. On 160 of them: cosine to the truth encoder
  .630, MIST .671, mean .688; top-64 recall .752 / .794 / .801. That build needs 8.5 GB of RAM, so it runs inside the
  GPU job, not on CPU now.
- `scripts/adhoc/train_bit_refiner.py`: BCE on the 256 candidates (with the radius 0-1 weights of the radius-weighted
  MIST, W = 2, only if that run passed its bar, else plain), 5% of the structures held out for per-5-epoch validation
  (recall, radius 0-1 recall, false bits of refined and mean), AdamW 3e-4, 200 warm-up steps, cosine, 3,000 steps of
  128 (about 20 passes), bf16.
- Readout `fingerprint-gap-probes/refiner_readout.py`: on validation-300's 140 molecules, the refiner on the cached
  encoder and 66k inputs (true formula), against the 66k mean: top-64 recall by radius (novel, relatives), false bits,
  radius 0-1 precision, cosine, and isomer RR by cosine to the candidates, paired. The isomer RR here is per
  structure over all adducts' spectra (the mean's novel .570), not the probe's [M+H]+ row.
- Joint: `evaluate_joint_pipeline.py` and `sample_joint_novo_lists.py --refiner refiner.pt` hand the decoder the refined
  fingerprint (top-1 formula of each list) in place of the blend. The first test is evaluation-only on
  `joint-finetune-e2e-66k-mist` (no retraining; its MIST and encoder are fine-tuned, so the refiner reads slightly
  shifted inputs).

**CPU verification.** Inputs on 160 structures (7,928 MIST spectra, 1 min). Refiner, 40 steps on them: runs, writes
`refiner.pt`, 2.0 GB RSS, .93 s a step at batch 32 on CPU. Readout with that refiner: runs in 25 s, 1.2 GB; its 66k-mean
rows reproduce `readout.py` (radius 1 .742, 34.4 false bits). `refined_fingerprints` handles empty formula lists; the
joint CLI parses `--refiner`. All gates tested on these outputs.

**Queued** (between the radius-weighted and isomer-contrastive jobs):
- `93a8-bit-refiner.sh` (GPU, about 15 minutes): inputs into `outputs/experiments/mist/refiner-inputs` (about 10
  minutes), then training into `outputs/experiments/mist/bit-refiner` (a few minutes).
- `93a8b-bit-refiner-readout.sh` (CPU, about 1 minute) into `fingerprint-gap-probes/bit-refiner`.
- `93a8c-joint-e2e-bit-refiner.sh`: bar novel radius-1 recall of the refined top 64 ≥ .77 (mean .742), false bits a
  novel molecule ≤ 30 (34.4), novel isomer RR not lower (paired). Below it "bar not met; skipping", exit 0. On a pass
  (GPU, about 25 minutes) the 480 evaluation into `joint-finetune-e2e-66k-mist/evaluation-refiner` and 2,016 × 16 into
  `novo-2016-refiner`, read against the same checkpoint's `evaluation` and `novo-2016` (novel found@16 .2065 on
  2,016). A pass then justifies a joint fine-tune with the refiner in the loop.

### Refiner v1 result and v2 (built, not queued)

v1 (93a8/93a8b, 2026-11-15 14:10): gate missed on radius-1 recall (.743 against .742), but on novel molecules radius-2
recall .416 → .454, radius 0-1 precision .507 → .563, false radius 0-1-type bits 22.1 → 17.5, cosine .687 → .695,
isomer RR +.014; relatives the same. Its decoder evaluation runs ungated (`93b2z`). Validation curve: val BCE lowest at
step 1,439 (.1648, recall .8084 against the mean's .7886), .1667 at 3,000: mildly over-fit on 18.5k structures. Candidate
coverage of the 66k mean on novel validation molecules: radius 1 .903 / .947 / .958 of true bits in the top 256 / 512 /
768, radius 2 .614 / .705 / .757.

v2 was built and CPU-checked, then dropped for [attention inside the encoder's head](encoder-attention-head.md):
`finetune_mist.py --fold k` (2-fold cross-fit, structure index modulo 2), `build_refiner_inputs.py` (now the
cross-fit inputs: 120k cache structures, fold MISTs on the cached tokens, memory-mapped float16), `train_bit_refiner.py`
(K = 512, cross-attention to fold-MIST token states of up to 4 spectra computed on the fly), the refiner's
`fragments` / `candidates` settings (v1 `refiner.pt` still loads) and `--refiner` with fragments in the joint scripts.
Sized at about 1.3 GPU-h (two 33k-step fold MISTs 42 min, inputs about 20 min, training about 10 min).

### 64 distinct subformulas, 20,000 steps (queued 2026-11-15)

- **Cache** `outputs/experiments/mist/annotations-64` (`--fragments 64`; at most 50 assigned peaks a spectrum, the
  annotation's candidate limit): 29.8 fragments a spectrum, 1.6 min, 5.2 GB RSS. On 400 training structures the
  union over a structure × adduct's spectra has 58.5 distinct subformulas (enveda-180 67); a 64 cap is full for 52%
  (enveda-180 67%), 32 for 74%. On validation-300 (201 inputs, median 2 spectra): 36.5 distinct on average, 54% above
  32, 28% above 48, so the larger cap changes most validation inputs too. Joint cache
  `outputs/experiments/modular-pipeline/joint-annotations-64` (1.8 min, 2.3 GB RSS, 4.1 GB of tokens).
- **Pair speed-up (inference only, numerically equivalent).** `Mist.pair_features` in eval runs the pair MLP only on
  the nested pairs between real tokens (one triangle), filling the rest with the MLP's output for a zero difference,
  which is what the old code computed for them; pairs with a padding token only feed masked keys or unused rows. Max
  difference to the old code 1.2e-6 (32 and 64 caps) and 2.0e-6 (per spectrum). On 400 structures only 21% (cap 32) and
  12.6% (cap 64) of the T² pair evaluations are such pairs. Training keeps the full per-pair path (identical output
  with the same seed): skipping pairs there would share dropout draws between (i, j) and (j, i) and across the
  constant pairs, a behaviour change. Measured on CPU, batch 64: training forward + backward with the skipping path
  7.04 → 4.23 s at 33 tokens and 21.8 → 11.2 s at 65 (not adopted); eval forward at 65 tokens 4.19 → 3.76 s (the
  layers dominate there). The control code copy has the same `mist` code.
- **Queued** in `outputs/training/queue-overnight.d` after `93c4r`:
  - `93c6-mist-merged-64.sh`: `STEPS=20000` at the top; `ANNOTATIONS=…/annotations-64 mist-variant-3.sh
    finetune-merged-64-20k "--steps $STEPS --merged 16 --merged-fragments 64"` (warm-up 500 and cosine over the steps,
    as `finetune_mist.py` does), guarded 2,000-step profile. 11.5 TFLOP a step against 4.05 at 33 tokens (measured 103
    ms): about 290 ms, 1.6 h plus the profile.
  - `93c7-mist-merged-64-readout.sh` (CPU, diagnostic): probe with the 66k, merged-32 and merged-64 checkpoints into
    `isomer-readout-merged-64` (`paired-vs-66k.json`, `paired-vs-merged-32.json`), `readout.py` into
    `fingerprint-gap-probes/merged-64-20k`.
  - `93c8-joint-e2e-merged-64-mist.sh`, ungated: the merged joint recipe with `joint-annotations-64`, run
    `joint-finetune-e2e-merged-64-mist`; logs 2,016 × 16 found against the merged-32, merged-20 and 66k joint runs.
    Joint step model from the three measured runs (170, 230, 325 ms at 11, 21, 33 tokens): 122 ms + 50 ms per training
    TFLOP of MIST, so about 0.7 s at 65 tokens, 10,515 steps in 2.0 h, about 2.5 h with the evaluation. Risk: the cap-32
    joint run used 17 GB of CUDA memory and the pair activations grow about 4× at 65 tokens; if its profile runs out of
    memory, the skipping pair path in training (behaviour change above) is the fix to approve.

### Joint runs killed at the end of epoch 0 (2026-11-15 23:00-23:49)

The merged-32 joint run was killed three times by the wrapper's RAM guard (available < 6 GB) at step 2,103, the
epoch-0 validation; the last attempt's validation finished (65 s, found .176) seconds before the kill. Host-side work
in that validation is small: 256 molecules, 624 spectra, 4 formulas, subformula tables ≤ 200 MB. The likely cause is
GPU memory, not host memory: under WSL2 the Windows driver's system-memory fallback serves CUDA allocations beyond
the 24 GB card from host RAM instead of failing. The cap-32 run held 17 GB of CUDA in training, and the validation ran
MIST still in training mode (only the decoder was switched to eval) at batch 512, materialising the full 33²
pair-feature tensors through the pair MLP on top; at cap 20 those are 2.5× smaller and validation fit. (On CPU the
same MIST call takes 5-6 GB at batch 512.) The merged-64 MIST fine-tune sits at 22.3 of 24.6 GB.

**Fix, training unchanged** (`train_joint_pipeline.py` `EpochValidation.measure`): MIST in eval mode for the
validation (the cheap nested-pair path; restored to train afterwards), MIST batch 64 instead of 512, and
`torch.cuda.empty_cache()` before and after. Validation runs under `fork_rng` with its own seeded generator, so the
training draws and the trained model do not change; the logged `val/*` rows now read MIST without dropout, as the
final evaluation always did. Not exercised on CPU (the joint model needs more than the 6 GB allowed tonight).

- Requeued: `outputs/training/queue-overnight.d/93c7a-joint-e2e-merged-32-step17k-mist.sh` (copy of `93c4u`, estimate
  3.0, deletes the failed run folder first, and logs available RAM and CUDA memory every 30 s to
  `modular-pipeline/joint-finetune-e2e-merged-32-step17k-mist-memory.log` to confirm or refute the cause).
- Merged-64 joint, requeued as `93c7b-joint-e2e-merged-64-mist.sh` (after `93c7a`): `JointModel.candidate_fingerprints`
  runs MIST in chunks of `PAIR_BUDGET // tokens²` rows (600,000 pair rows, the cap-32 load; 142 rows at 65 tokens),
  each under `torch.utils.checkpoint` (non-reentrant, RNG state preserved), when the input has more than 33 tokens
  and gradients are on; up to 33 tokens nothing changes (in src and the control copy). CPU check (12 rows × 65 tokens,
  chunks of 4, 4.1 GB): with dropout off the chunked outputs equal the unchunked ones exactly and the gradients within
  5e-6. With dropout on they differ: each chunk draws its own masks, so the masks are a different draw of the same
  distribution (like another seed), not the unchunked path's masks; bit-identical masks would need the full tensors
  that chunking avoids. Gate at its start: novel [M+H]+ isomer RR not lower than merged-32's (`paired-vs-merged-32.json`)
  and novel radius-1 recall of MIST higher (`merged-64-20k` against `merged-32-66k` `novel_radius.csv`); else "bar not
  met; skipping", exit 0. A 30-second RAM/CUDA log (`modular-pipeline/joint-finetune-e2e-merged-64-mist-memory.log`)
  stops the job above 23,000 MiB of CUDA. About 3.2 h (step about 0.85 s with the recompute).
- (Superseded) `93c8-joint-e2e-merged-64-mist.sh` moved to `queue-research.hold/`: at cap 64 the joint's own training step would
  need about 4× the cap-32 pair activations (B ≈ 560 inputs × 65² × 1,024 in bf16, about 4.8 GB a tensor), far beyond
  the card, so it would spill into host RAM in training, not only in validation. It needs a lower-memory MIST training
  step first (the pair-skipping path in training is a behaviour change, see above) or chunked MIST forward.

### Second failure of the merged-32 joint (93c7a, 2026-11-16 01:52-02:05) and its fixes

- **Wrong validation from a compiler bug in the eval pair path.** Epoch-0 validation read found .098 / bit recall .636
  against .234 / .764 for the same checkpoint on the old code. The fast eval `pair_features` built the pair tensor by
  `index_put` into an `expand`ed constant; eager PyTorch copies it, but under `torch.compile` (the joint compiles MIST
  with `dynamic=True`) the result was garbage: compiled against old code, max difference .999 on CPU, eager 1e-6.
  Rewritten as `index_put` into fresh zeros plus `torch.where` with the constant: compiled and eager both within 1.5e-6
  of the old code at caps 32 and 64. Affected only compiled eval MIST, which is the joint's per-epoch validation; the
  final evaluation, sampling, probe and readouts run MIST eagerly and the fine-tunes compile it in training mode, so
  no reported number other than 93c7a's validation was touched.
- **CUDA spill at the epoch boundary.** The memory log showed 21.5 GB of CUDA through training, 13 GB after validation,
  then available host RAM 18 → 9 → 8.6 GB at epoch-1 start and `CUDA driver error: device not ready` while allocating
  the (rows, tokens², 1,024) bf16 pair tensor: the cap-32 training step itself runs at the card's edge and spills into
  host memory. `JointModel.candidate_fingerprints` now chunks and checkpoints MIST above 21 tokens (caps 32 and 64;
  merged-20 and per-spectrum runs unchanged), `PAIR_BUDGET` 300,000 pair rows (275 rows a chunk at 33 tokens, 71 at
  65), in `src` and the control copy. Dropout masks are a different draw of the same distribution (accepted). CPU
  check with the compiled MIST: two chunked training steps run and backpropagate. Workers were already persistent.
- Requeued as `93c7a2-joint-e2e-merged-32-step17k-mist.sh` (estimate 2.6 steps/s for the recompute; the 30-second
  memory log now also stops the job above 23,000 MiB of CUDA). `93c7b` (merged-64 joint) uses the same code; its gate
  passes on the 93c7 readout (novel [M+H]+ isomer RR .650 against merged-32's .643, novel radius-1 recall of MIST .792
  against .768; against the 66k control +.037 all, +.033 novel).
- **Third failure (93c7a2, 02:28): host RAM at validation.** CUDA held at 13.3 GB with chunking, but available RAM
  fell 16.8 → 6.7 GB within a minute of validation starting (another agent's prefetch had taken about 10 GB from
  02:22). The per-epoch validation is logging only, so the run skips it: new `train_joint_pipeline.py
  --no-epoch-validation` (`epoch_validation`, default on; when off the validation set is not even built). Likely
  source of the ~10 GB, not verified: the first eval-mode MIST call compiles new dynamic-shape graphs with 4 inductor
  compile workers, beside the annotation and decoder-sampling work. Requeued as
  `93c7a4-joint-e2e-merged-32-step17k-mist.sh`; `93c7b` gets the same flag.
