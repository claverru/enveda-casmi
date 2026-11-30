# MIST fine-tune: simulated COCONUT spectra and merged input (2026-11-15)

Two input arms of the [MIST fine-tune](recipe-and-readout.md).

## Simulated COCONUT spectra in the fine-tune (queued 2026-11-15)

Experiment 1 of the [MIST bottleneck review](../../../research/review/2026-11-15-mist-bottleneck.md#1-simulated-coconut-spectra-in-the-mist-fine-tune):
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

Experiment 3 of the [MIST bottleneck review](../../../research/review/2026-11-15-mist-bottleneck.md#3-mist-with-more-fragment-tokens-merged-over-spectra),
lever 1 of the [fingerprint gaps review](../../../research/review/2026-11-15-fingerprint-gaps.md#1-more-evidence-per-molecule):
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
