# Decoder scaffold inpainting pilot

Worktree `enveda-CASMI-graph-inpaint`, branch `idea/graph-denoiser-inpaint`, started 2026-12-09. Adapts the fold-0
joint's 44.8M graph decoder to 128 condition bits, encoder-like bit noise and Murcko-scaffold inpainting, read on
the 133 bank-masked zero-leak natural products. Local reads only; nothing is uploaded or submitted.

Status (2026-12-09): trained and read; the [gate read](#gate-result-2026-12-09) **missed every bar of the brief's
local gate**: flat generation did not move, the mixed arm gained 6 molecules of 133, and neither path draws an
`out86_tz` truth. Whether to close or continue is the user's call.

## Benchmark

`scripts/adhoc/eval_decoder_inpaint.py`: the 133 molecules of the 2026-12-08 audit (`out86_tz` 19 CASMI-2022
terpenoids outside the 86M pool, `in86_tz_np` 40 zero-leak COCONUT molecules inside it, `f0_np_ex_clean` 39 fold-0
Enveda NP examples, `f0_large_np` 35 fold-0 novel COCONUT molecules of 35-68 heavy atoms). In every unit the 10,054
bank spectra of the 133 structures are masked, and the reference index (labelled structures plus 250,000 COCONUT rows,
`outputs/experiments/decoder-inpaint/reference`) drops both key forms. A hit is a draw with the truth's formula and
key. Decoder and formula lists are fold 0's in every arm; the definitive joints have no fragment projection, so the
condition is the bit tokens alone. Seed 42.

- **flat-fold0**: 64 flat draws on the fold-0 fingerprint (exp2b's A1).
- **flat-5fold**: 64 flat draws on the mean of the five units' blended fingerprints.
- **mixed-5fold**: 32 flat draws plus 32 inpainting draws on the mean fingerprint: the top-4 formula-compatible Murcko
  scaffolds of the 400 nearest reference analogues, 8 draws each, locked for steps 50 to 10 and released; unused
  scaffold slots draw flat on the top-1 formula.
- **mixed-fold0** (added after Phase 1): the same 32 + 32 on the fold-0 fingerprint, scaffolds retrieved with it. The
  only inpainting arm that is clean on all 133.

### The f0 cohorts are not clean under five-unit averaging

Units 1-4 trained on all 74 `f0_np_ex_clean` and `f0_large_np` molecules (0 of the 59 bench molecules). Bank masking
does not cover the weights: the mean fingerprint's cosine to the truth rises .800 → .898 and .648 → .801 on the f0
cohorts against .492 → .502 and .682 → .707 on the bench cohorts. Read five-unit arms on the 59 bench molecules only;
the f0 cohorts are valid for fold-0-only arms.

### Phase 1, frozen weights, `TOP_BITS` 64 (2026-12-09, commit 4f11e4d)

`outputs/experiments/decoder-inpaint/phase1-top64/`. Hits of n:

| Arm | `out86_tz` 19 ↑ | `in86_tz_np` 40 ↑ | Bench 59 ↑ | `f0_np_ex_clean` 39 ↑ | `f0_large_np` 35 ↑ | All 133 ↑ |
|---|---|---|---|---|---|---|
| exp2b A1 (reference) | 0 | 15 | 15 | 24 | 2 | 41 (30.8%) |
| exp4 RetSc10, 4 × 16 on the fold-0 fingerprint (reference) | 0 | 15 | 15 | 24 | 4 | 43 (32.3%) |
| flat-fold0 | 0 | 15 | 15 (25.4%) | 24 | 2 | 41 (30.8%) |
| flat-5fold | 0 | 16 | 16 (27.1%) | 36, leaked | 10, leaked | 62 (46.6%), leaked |
| mixed-5fold | 0 | 16 | 16 (27.1%) | 36, leaked | 11, leaked | 63 (47.4%), leaked |

flat-fold0 reproduces A1 molecule for molecule. On the 59 clean molecules the mean fingerprint is worth one hit
(+2/−1 paired) and the inpainting half none (+2/−2 against flat-5fold); the 21 extra f0 hits are the leak. No arm finds
an `out86_tz` molecule, and the true scaffold is never among their four retrieved scaffolds (18 of 40 on `in86_tz_np`).

| Metric, all 133 / bench 59 | flat-fold0 | flat-5fold | mixed-5fold |
|---|---|---|---|
| Scaffold hit ↑ | .368 / .339 | .481 / .339 | .496 / .356 |
| Median best Tanimoto ↑ | .467 / .407 | .674 / .472 | .761 / .421 |
| Draws with a 7+ ring ↓ | .44 / .37 | .43 / .39 | .41 / .37 |
| Draws with an 8-11 ring ↓ | .29 / .22 | .28 / .23 | .26 / .22 |
| Bridged draws ↓ | .46 / .36 | .44 / .38 | .41 / .35 |

The all-133 values of the five-unit arms carry the f0 leak. Ring rates by cohort barely move: `out86_tz` 7+ .51 / .56 / .52, `f0_large_np` .76 / .71 / .68.

### After CleavageRanker v2 (`eval_decoder_inpaint_rank.py`, `phase1-top64/rank.json`)

- **On top of S117, 59 bench molecules**: S98's list with seats 21-25 given to the arm's top unlisted draws, then
  S117's gated post-step (λ .25, τ 1.5, tail, centred, library lock .85). MRR@25 is .5821 for S117 and for every arm
  (S98 .5818): S98 already lists all 40 `in86_tz_np` truths (.859) and no arm draws an `out86_tz` truth. The f0
  cohorts have no S98 lists locally.
- **Each arm's own top 25 by draw count, all 133**, before → after the same-formula reorder (no gates):

| Arm | `in86_tz_np` ↑ | `f0_np_ex_clean` ↑ | `f0_large_np` ↑ | All ↑ |
|---|---|---|---|---|
| flat-fold0 | .227 → .257 | .450 → .440 | .043 → .057 | .212 → .221 |
| flat-5fold | .209 → .223 | .722 → .762, leaked | .188 → .193, leaked | .324 → .341, leaked |
| mixed-5fold | .230 → .240 | .784 → .797, leaked | .271 → .271, leaked | .371 → .377, leaked |

### Untrained decoder at 128 bits (control, `frozen-top128/`)

The fold-0 decoder as it is, through `--decoder`, with `TOP_BITS` 128: the floor the trained decoder starts from.

| Arm | `out86_tz` 19 ↑ | `in86_tz_np` 40 ↑ | Bench 59 ↑ | `f0_np_ex_clean` 39 ↑ | `f0_large_np` 35 ↑ | All 133 ↑ |
|---|---|---|---|---|---|---|
| flat-fold0, 64 bits (Phase 1) | 0 | 15 | 15 | 24 | 2 | 41 (30.8%) |
| flat-fold0 | 0 | 14 | 14 | 22 | 2 | 38 (28.6%) |
| mixed-fold0 | 0 | 16 | 16 | 25 | 1 | 42 (31.6%) |
| flat-5fold | 0 | 13 | 13 | 31, leaked | 6, leaked | 50, leaked |
| mixed-5fold | 0 | 15 | 15 | 30, leaked | 9, leaked | 54, leaked |

Tokens 65-128 cost the untrained decoder 3 flat hits on the fold-0 fingerprint and 12 on the mean one. The fold-0
fingerprint retrieves the true scaffold in its top four for 0 / 19 / 27 / 5 molecules by cohort (mean fingerprint:
0 / 18 / 32 / 13). Own-list MRR@25 on all 133, draw count → CleavageRanker: flat-fold0 .176 → .187, mixed-fold0
.200 → .207.

## Phase 2 changes

- **`TOP_BITS` 64 → 128** (`modeling/bits.py`): no parameter shape depends on it; the ranker's own constant in
  `crossencoder/store.py` is untouched.
- **Encoder-like bit noise** (`training/pretraining.py::encoder_like`): one severity per molecule ties the share of
  true bits missed (.15-.65) to false bits injected (.20-.80 × on-bits); kept true bits get weights .15 + .84u^.75,
  false bits .15 + .60u^2.2, and a low-weight tail (.02 + .13u², 40% of the missed bits plus random bits) fills
  towards 128 tokens; 15% of batches stay clean. Calibrated on fold 1's out-of-fold bank-masked fingerprints of
  3,000 novel COCONUT molecules:

| Quantile 10 / 25 / 50 / 75 / 90 | Measured | `encoder_like` |
|---|---|---|
| Cosine to the truth | .44 / .54 / .66 / .76 / .84 | .49 / .56 / .66 / .75 / .81 |
| True bits below .15 | .15 / .26 / .40 / .55 / .66 | .19 / .27 / .39 / .53 / .61 |
| False bits at .15 or more, per on-bit | .24 / .33 / .46 / .62 / .79 | .24 / .34 / .49 / .65 / .77 |

  The brief's upper limits (.45 for both) give cosine .62-.84 and miss the low half, so the measured 90th
  percentiles are used. With 128 bits, 55-106 of the tokens of a real prediction sit below .15 (6% of them true),
  hence the tail.
- **Scaffold inpainting and bond refinement** (`training/losses.py::inpainting`): on half of each batch the Murcko
  pair block is overwritten with the true bonds after noising and rewiring; on half of those, 10% of the scaffold's
  single and double bonds are flipped. Locked samples without flips draw their step in 10-50, as inference locks; the
  loss keeps every pair. The scaffold atoms come from the bond matrix in the collate (`data/dataset.py::scaffold_atoms`,
  leaf pruning plus double-bonded neighbours: 2,000 of 2,000 cache molecules equal RDKit's `GetScaffoldForMol`), so no
  mask is stored.
- **NP cache** (`scripts/adhoc/build_np_decoder_cache.py` → `data/prepared/pretraining-np-v1.1-4bb029008fa3`):
  compact pretraining format plus `sample_rows.npy` (COCONUT and LOTUS 4 rows each, vt0 2, PubChem 1). vt0: 1.5M of
  its 47.7M rows with 6-75 heavy atoms, 3× towards 35 or more, described into `described-np-v2-8b38dd6ea23b` (RDKit's
  tautomer canonicalisation is 22 ms a molecule above 500 Da, which sets the vt0 count; about 2 h at 8 workers beside other CPU jobs).
  PubChem: a hashed 8.4M sample of the frozen described store. Excluded and asserted absent (0 of 53,482 keys):
  fold-0 hold-out keys, every key column of bench-main and bench-ead-confirm, the 133 benchmark keys.

| Source | Structures | Sample rows | Share of rows |
|---|---|---|---|
| COCONUT and LOTUS (834,362 store rows, one structure a key) | 436,313 | 1,745,252 | 13.7% |
| vt0 | 1,466,848 | 2,933,696 | 23.0% |
| PubChem | 8,066,310 | 8,066,310 | 63.3% |
| All | 9,969,471 | 12,745,258 | |

  Heavy atoms at the 10 / 25 / 50 / 75 / 90% of sample rows: 17 / 20 / 28 / 38 / 55; 31.8% of rows have 35 or more
  The brief's 15M rows would need about 1.1M more vt0 molecules, over an hour of describing; the pass is already
  2 h 40 at this size.
- **Out-of-fold cooldown** (`PredictedStructureDataset`): the labelled structures of ranker hold-outs 1-4 with their
  stored bank-masked fingerprints (`packs/definitive/probabilities.npy`, world 1) in place of the synthetic noise;
  the same inpainting halves. A retrieved scaffold can be locked only where it maps onto the truth, so the lock is
  the true scaffold with the 10% flips standing in for retrieval errors.
- **Entry point** (`scripts/adhoc/pretrain_decoder_inpaint.py`): the decoder and diffusion tensors of
  `joint-definitive-fold0/dataset/joint.pt` loaded with an exact key and shape check (the joint's bond marginals,
  not the NP cache's); the pass at 2e-4 after 2,000 warmup steps, the cooldown linear 2e-4 → 0 over 20,000 steps.

## Smoke test and profile (2026-12-09)

`pretrain_decoder_inpaint.py --smoke-steps`, reports in `outputs/experiments/decoder-inpaint/smoke/`. 365 decoder and
diffusion tensors load from `joint-definitive-fold0/dataset/joint.pt` with an exact key and shape check at 128 bits.

| Check | Pass, NP cache | Cooldown, out-of-fold fingerprints |
|---|---|---|
| Non-finite losses, first 50 steps ↓ | 0 | 0 |
| Non-finite gradients, 50 steps × three `DECODER_PREFIXES` ↓ | 0 | 0 |
| Loss, first step → mean of the last 20 | .117 → .094 (2,000 steps) | .127 → .103 (300 steps) |
| Steps a second, last third ↑ | 14.7 (2,000 steps, idle machine) | 11.7 (300 steps, 16 other busy CPU workers) |
| Steps | 140,822 a pass | 20,000 (253,060 molecules, 2,214 a pass) |
| Wall clock | 2 h 40 | about 28 min |
| Peak VRAM, allocated / reserved (limit 10 GiB) ↓ | 8.2 / 8.4 GiB | 8.3 / 8.5 GiB |
| Peak RAM with 8 workers, anonymous + file-backed (limit 14 GiB) ↓ | 5.9 + 1.3 GiB | 6.1 GiB |

- The weights of all three prefixes move. 18 tensors never receive a gradient: the global-state update of the last
  denoiser layer (`denoiser.layers.4.global_*`), whose output no later layer reads. The denoiser's code is main's.
- The cooldown set on data: 253,060 molecules of hold-outs 1-4 after 99 excluded keys; 0 benchmark, bench or fold-0
  keys remain. Its stored fingerprints match their structures (cosine to the true bits 10 / 50 / 90%: .60 / .82 / .93).
- The pass runs at 2e-4, the joint's rate (the decoder's last training stage), not pretraining's 4e-4. The profile's
  2,000 steps are the warmup, so the first steps at the full rate are the launch's: watch the loss there.
- The 50-step smoke test was repeated under the launch's exact environment: same losses, 8.2 GiB.
- The launch sets the justfile's environment by hand, because `just` and `uv run` must not be used in a worktree
  that shares the main checkout's `.venv` (uv re-points the editable install at the worktree).
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: without it the allocator reserves 16.4 GiB for the same 7.8 GiB.
  `TMPDIR` on the disk: Lightning writes each 3.2 GB checkpoint through a temporary file, `/tmp` is a 24 GiB RAM disk
  and was 95% full on 2026-12-09 (a profile run died there with "No space left on device").
- The collate, scaffold atoms included, costs 1-5 ms a batch, so the loader is not the limit and no mask is stored.
- An untimed 60-step cooldown wrote a finite 362-tensor `decoder.pt` that the benchmark's `--decoder` check accepts.

## Launch and gate

One chain from the worktree: the pass, the cooldown, the gate read of the cooldown decoder with its ranker read, then
the same read of the pass decoder alone. About 3 h 40 on the RTX 3090.

```bash
cd ../enveda-CASMI-graph-inpaint && TMPDIR=$HOME/.cache/enveda-tmp TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src setsid nohup bash -c '
P=".venv/bin/python -m"; H=outputs/experiments/one-model-ranker; T=outputs/training; E=outputs/experiments/decoder-inpaint
$P scripts.adhoc.pretrain_decoder_inpaint --run-id decoder-inpaint-np-pass --cache data/prepared/pretraining-np-v1.1-4bb029008fa3 &&
$P scripts.adhoc.pretrain_decoder_inpaint --run-id decoder-inpaint-oof-cooldown --decoder $T/decoder-inpaint-np-pass/decoder.pt --predicted $H/fold1-definitive/holdout --predicted $H/fold2-definitive/holdout --predicted $H/fold3-definitive/holdout --predicted $H/fold4-definitive/holdout &&
$P scripts.adhoc.eval_decoder_inpaint --output $E/gate-oof-cooldown --decoder $T/decoder-inpaint-oof-cooldown/decoder.pt &&
$P scripts.adhoc.eval_decoder_inpaint_rank --draws $E/gate-oof-cooldown &&
$P scripts.adhoc.eval_decoder_inpaint --output $E/gate-np-pass --decoder $T/decoder-inpaint-np-pass/decoder.pt &&
$P scripts.adhoc.eval_decoder_inpaint_rank --draws $E/gate-np-pass
' > outputs/experiments/decoder-inpaint/logs/pilot.log 2>&1 < /dev/null &
```

A pass that dies resumes from its last 20,000-step checkpoint with `--resume` added to its line. Metrics are in
`outputs/training/<run-id>/metrics/metrics.csv`, the reads in `gate-*/results.json` and `gate-*/rank.json`.

**Gate** (hits of 133, `gate-oof-cooldown/results.json`): go at 10 points or more over flat 30.8% (41) and
retrieved-scaffold 32.3% (43), so 55 hits on `flat-fold0` and 57 on `mixed-fold0`, with `out86_tz` from 0 of 19 to
3-5 and `f0_large_np` from 4 of 35 to 9-12. Those two arms are clean on all 133; the five-unit arms count on the 59
bench molecules only (16 at 64 bits). `mixed-fold0` is 32 flat + 4 × 8 inpainting draws and has no 64-bit run, while
the 43 is exp4's 4 × 16 design, so its matched floor is the untrained 128-bit control: 42.

## Gate result (2026-12-09)

Chain launched 12:42, ended 15:57 Spain time on the RTX 3090, no error, no non-finite loss, no watcher alert.

| Run | Steps | Time | Loss first → last bin ↓ | Graph ↓ | Hydrogens ↓ | Valence ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| `decoder-inpaint-np-pass` | 140,822 | 2 h 37 | .0926 → .0881 (20,000-step bins) | .0689 → .0663 | .0226 → .0209 | .00101 → .00085 |
| `decoder-inpaint-oof-cooldown` | 20,000 | 20 min | .0904 → .0865 (5,000-step bins) | .0704 → .0679 | .0193 → .0180 | .00068 → .00052 |

Exact hits, 64 draws per molecule (`gate-oof-cooldown/`, `gate-np-pass/`, references from the tables above):

| Decoder | Arm | `out86_tz` (19) ↑ | `in86_tz_np` (40) ↑ | `f0_np_ex_clean` (39) ↑ | `f0_large_np` (35) ↑ | All 133 ↑ | Scaffold hits ↑ | Bench 59 ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Previous, 64 bits | flat-fold0 | 0 | 15 | 24 | 2 | 41 | 49 | 15 |
| Previous, 128 bits | flat-fold0 | 0 | 14 | 22 | 2 | 38 | 46 | 14 |
| Pass only | flat-fold0 | 0 | 14 | 21 | 0 | 35 | 44 | 14 |
| Pass + cooldown | flat-fold0 | 0 | 15 | 23 | 1 | **39** | 48 | 15 |
| Previous, 128 bits | mixed-fold0 | 0 | 16 | 25 | 1 | 42 | 48 | 16 |
| Pass only | mixed-fold0 | 0 | 14 | 26 | 2 | 42 | 58 | 14 |
| Pass + cooldown | mixed-fold0 | 0 | 16 | 29 | 3 | **48** | 59 | 16 |
| Previous, 64 bits | mixed-5fold (f0 leaked) | 0 | 16 | 36 | 11 | 63 | 66 | 16 |
| Previous, 128 bits | mixed-5fold (f0 leaked) | 0 | 15 | 30 | 9 | 54 | 65 | 15 |
| Pass only | mixed-5fold (f0 leaked) | 0 | 18 | 30 | 11 | 59 | 73 | 18 |
| Pass + cooldown | mixed-5fold (f0 leaked) | 0 | 18 | 35 | 14 | 67 | 78 | 18 |
| Gate bar | | 3-5 | | | 9-12 | 55 flat, 57 mixed | | |

- **Local gate missed.** `flat-fold0` 39 against 55, `mixed-fold0` 48 against 57, `out86_tz` 0 against 3-5,
  `f0_large_np` 3 against 9-12.
- **Flat generation did not move**: 39 against 38 untrained at 128 bits and 41 at 64 (paired against the untrained
  128-bit decoder: 6 molecules gained, 5 lost).
- **Mixed arm**: `mixed-fold0` 42 → 48 hits (13 gained, 7 lost), scaffold hits 48 → 59, share of draws with a
  7-membered ring .44 → .35 and bridged .45 → .36. One seed; differences of this size are single reads.
- **Split by whether the true scaffold is among the four retrieved (fold-0 fingerprint, 51 yes, 82 no)**:

  | Decoder | Arm | Retrieved (51) ↑ | Not retrieved (82) ↑ |
  | --- | --- | --- | --- |
  | Previous, 128 bits | flat-fold0 | 30 | 8 |
  | Previous, 128 bits | mixed-fold0 | 35 | 7 |
  | Pass + cooldown | flat-fold0 | 32 | 7 |
  | Pass + cooldown | mixed-fold0 | 39 | 9 |

  The retrieved molecules are also the easy ones for flat draws (30-32 of 51), so the split mostly measures
  difficulty. Inpainting's own share is 5 molecules on the untrained decoder and 7 on the trained one, all inside the
  retrieved 51; outside them nothing moves.
- **The two hard cohorts are out of reach of both paths**: `out86_tz` has 0 of 19 flat hits and 0 of 19 true
  scaffolds retrieved; `f0_large_np` has 1-2 flat hits and 5 of 35 retrieved.
- **Pass against cooldown**: the pass alone reads 35 flat and 42 mixed, the cooldown decoder 39 and 48 (paired: 8
  gained, 4 lost flat; 9 gained, 3 lost mixed). The pass alone against the untrained decoder on the mixed arm: 8
  gained, 8 lost.
- **Own-list MRR@25, all 133** (draw count → CleavageRanker): `flat-fold0` .197 → .206 (untrained .176 → .187),
  `mixed-fold0` .251 → .252 (untrained .200 → .207).
- **S117 tail, 59 bench molecules**: .5821 for every arm of both decoders, the S98 value. The read cannot move on
  this bench: S98 already lists all 40 `in86_tz_np` truths, and no arm draws any of the 19 `out86_tz` truths, the
  only molecules where seats 21-25 could add one.

Weights stay local: `outputs/training/decoder-inpaint-oof-cooldown/decoder.pt` and
`outputs/training/decoder-inpaint-np-pass/decoder.pt`. Nothing merges to main.
