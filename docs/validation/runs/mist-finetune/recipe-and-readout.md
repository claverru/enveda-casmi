# MIST fine-tune


Started 2026-11-14 after the [MIST kill test](../../../research/encoder/mist.md) passed: released `mist_msg_aug.ckpt`
isomer RR .625 and fusion with the encoder .638 against the encoder's .588 on validation-300 [M+H]+ outside
MassSpecGym training. Goal: the GLACIER precedent (+7 points of isomer RR from fine-tuning) for a second
fingerprint predictor, on every test adduct.

## Steps

| Step | State |
|---|---|
| Port, annotation, kill test | done ([research](../../../research/encoder/mist.md)) |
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
  ([MIST in training](../../../research/encoder/mist-in-training.md)), above the rank fusion here.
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
- FPNet, the public notebooks' fingerprint model, on the same molecules: [MIST](../../../research/encoder/mist.md#public-fpnet-on-the-same-isomers-2026-11-15).
