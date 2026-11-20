# Encoder and MIST iteration from the audit (from 2026-11-17)

Works through the ranked improvements of the [encoder audit](../../research/review/2026-11-17-encoder-audit.md) in
the order the Research session set, cheapest decisive first.

## 0. E180 replay by adduct (17:05)

Exact kernels of submissions 16 and 18 on the 500-molecule E180 replay of the sub 18 diagnosis
(`outputs/experiments/encoder-audit/e180-adducts`, `score_e180_replay.py`), MRR@25:

| Molecules with... | n | sub 16 ↑ | sub 18 ↑ |
|---|---|---|---|
| `[M+H]+` | 101 | .547 | .653 |
| `[M-H]-` | 19 | .648 | .654 |
| `[M+Na]+` | 14 | .121 | .161 |
| `[M-H2O+H]+` | 214 | .049 | .055 |
| `[M+NH4]+` | 67 | .000 | .001 |
| `[M-2H2O+H]+` | 78 | .001 | .001 |
| `[M-H2O-H]-` | 62 | .000 | .000 |
| no GLACIER adduct | 383 | .023 | .025 |

It is not a mass bug: for every adduct the guesses sit at the truth's exact mass, and isomers outrank the truth.

**How much of the board it can reach.** The visible test is no guide; it is Enveda-180 training examples, not a sample
of the hidden set ([competition](../../metadata/competition.md#hidden-test-set)). The closest proxy is
`enveda-np-examples`, Enveda's own timsTOF natural products in train (1,184 spectra, 251 molecules). By spectra:
- `[M+H]+` 48%, `[M-H]-` 23%;
- formate 9%, `[M+NH4]+` 8%, `[M+Na]+` 7%, `[M+K]+` 1%, `[M+Cl]-` 1%;
- water loss 3%.

Only 7 of the 251 molecules have nothing but water-loss or ammonium spectra.

So in-source water-loss views (audit item 2) have little board reach unless the hidden mix differs from Enveda's own
natural-product data. The carrier adducts are about a quarter of natural-product spectra and enter MIST's averaged
input, which is where the adduct-correct annotation (item 1) acts. Item 1 is next.

## 1. Adduct-correct MIST annotation (17:10)

`src/enveda_casmi/mist/annotation.py` `assign` now also tries each peak with the carrier lost, protonated for
`[M+NH4]+`, `[M+Na]+` and `[M+K]+`, deprotonated for formate and `[M+Cl]-`, and keeps the closer subformula. The
callers and MIST's inputs are unchanged; no third token kind yet. Water-loss adducts need no change: their fragments
come out consistently shifted by H2O.

The annotation cache was rebuilt with the same command as `annotations-64` (`--fragments 64`, 55 s), as
`outputs/experiments/mist/annotations-64-carrier`:

| Adduct | spectra | mean fragment tokens, old → new | spectra with none, old → new |
|---|---|---|---|
| `[M+NH4]+` | 38,665 | 18.4 → 33.0 | 3.1% → 0.1% |
| `[M+K]+` | 11,379 | 10.4 → 28.0 | 6.2% → 0.4% |
| `[M+Cl]-` | 14,553 | 8.8 → 12.8 | 3.0% → 0.4% |
| `[M+CH2O2-H]-` | 62,817 | 14.7 → 17.9 | 0.3% → 0.0% |
| `[M+Na]+` | 83,799 | 13.2 → 15.6 | 4.7% → 3.2% |
| `[M+H]+`, `[M-H]-`, water loss | — | unchanged | unchanged |

**Running:** `finetune-merged-64-carrier-20k`, the merged-64 recipe (`--steps 20000 --merged 16 --merged-fragments
64`) on the new cache. The 2,000-step profile was skipped because the recipe ran at 3.1 steps/s; the wrapper keeps its
speed floor and RAM and GPU guards (`outputs/experiments/encoder-audit/mist-known-speed.sh`). ETA about 19:00. The read
is the isomer readout by adduct, paired against `finetune-merged-64-20k`; `[M+H]+` must not move.

### Result (19:00)

`finetune-merged-64-carrier-20k`: 20,000 steps in 1 h 44 min at 3.2 steps/s. Isomer readout on validation-300
(`outputs/experiments/mist/isomer-readout-merged-64-carrier`; `probe_mist_isomers.py` with weights .25 and .75
added). The old merged-64 MIST is read from `isomer-readout-merged-64`, under the annotation it was trained with:

| Adduct | n | old MIST | carrier MIST | difference ± SE |
|---|---|---|---|---|
| `[M+H]+` | 140 | .741 | .758 | +.016 ± .014 |
| `[M+H]+` novel | 77 | .650 | .660 | +.011 ± .021 |
| `[M-H]-` | 18 | .497 | .569 | +.073 ± .049 |
| `[M+NH4]+` | 4 | .350 | .812 | +.46 ± .22 |
| `[M+K]+` | 4 | .409 | .764 | +.36 ± .22 |
| `[M+Na]+` | 26 | .617 | .579 | −.038 ± .060 |

**Kept.** `[M+H]+` does not fall (it edges up), the carrier adducts with probe molecules jump, `[M-H]-` gains, and
sodium dips by about one molecule. Under the new annotation the old MIST reads sodium .560, so sodium's carrier-lost
matches are the weakest part of the change. The next joint fine-tune should start from this MIST (both fingerprint
weights left at 0.1).

## 3. Blend weight by adduct (19:00)

From the same readout. The encoder here is the screen encoder (`encoder-screen-512-gems-3p`), not the joint v4
encoder, whose bits co-adapt with MIST in the joint fine-tune.

| Carrier MIST, isomer RR ↑ | encoder only | w .25 | w .5 (shipped) | w .75 | MIST only |
|---|---|---|---|---|---|
| `[M+H]+` (140) | .598 | .690 | .736 | .743 | .758 |
| `[M+H]+` novel (77) | .477 | .593 | .635 | .647 | .660 |
| `[M+Na]+` (26) | .678 | .725 | .672 | .658 | .579 |
| `[M-H]-` (18) | .416 | .507 | .543 | .542 | .569 |

MIST-heavy wins on `[M+H]+` and `[M-H]-`, encoder-heavy on sodium, as the audit expected: about +2 points on `[M+H]+`
and +5 on sodium over .5. The joint decoder was trained on the .5 blend, so a 64-sample de novo validation with
per-adduct weights decides, on the joint model that carries the new MIST.

## Running: joint fine-tune from the carrier MIST (from 19:10)

Launched at the user's request:

```bash
JOINT_ANNOTATIONS=outputs/experiments/modular-pipeline/joint-annotations-64-carrier MIST_CHECKPOINT=outputs/experiments/mist/finetune-merged-64-carrier-20k/checkpoints/final.ckpt bash outputs/training/queue-research.hold/joint-variant-2.sh joint-finetune-e2e-merged-64-carrier "--spectra-per-molecule 16 --no-epoch-validation" ""
```

It is the v4 (`joint-finetune-e2e-merged-64-mist`) recipe with only the MIST and its annotations changed; both
fingerprint loss weights stay at 0.1. The joint cache `joint-annotations-64-carrier` was rebuilt under the new rule
(43 s). ETA about 2.5 h with the 2,016 × 16 evaluation. Read: found and p̂ paired against v4, then the per-adduct
blend weights on its de novo validation.

### Joint run killed and resumed (20:59), night submission queued

- **20:49:** an export dry run I started beside the training stalled it, and the wrapper's watchdog killed it at step
  6,500.
- **Resume failed at first:** `--resume` from a full checkpoint failed because the periodic checkpoints drop the kNN
  memory buffers and Lightning loads strictly. `train_joint_pipeline.py` now restores those buffers from the module in
  `on_load_checkpoint`.
- **Resumed** from step 4,769 at 21:03; it finishes about 22:20. The wrapper's 2,016 × 16 evaluation did not run, and
  runs after tonight's submission.
- **Queued:** `outputs/kaggle/v6-tonight/ship.sh`, which exports v6, uploads it, pushes the no-refit fallback run,
  builds the v6 refit tables and fit (all rows, `new` arm), checks parity, builds GLACIER v15 and pushes the refit
  run. The user approved submitting one of the two before the 00:00 UTC reset.
