# ICEBERG generator fine-tune on MAGMa labels (2026-11-19)

Fine-tune ICEBERG's fragment generator on our MAGMa trees for every test adduct. Then fine-tune the intensity network again on the new
generator's fragments. Status: trained and exported 2026-11-20 04:14 ([final model and reads](#final-model-and-reads-2026-11-20)); submitted as
submissions 32-34 ([submissions](#submissions-approved-2026-11-19)); [after the reads](#after-the-reads): the fallback was never submitted, and the new ICEBERG went into the stack's rule 6 and the one-model ranker's predicted peaks.

## Why

- The intensity-only fine-tune raised realism (`enveda-180` entropy similarity +.127) but [M+H]+ isomer rank only 2.3 points. Fine-tuned
  GLACIER stays 8.3 points ahead ([intensity fine-tune](../../research/encoder/forward-models/iceberg.md#iceberg-intensity-fine-tune-2026-11-19)).
  Hypothesis: the released fragment set limits it, because the intensity network can only reweight the fragments the generator gives it.
- The released weights know only [M+H]+ and [M+Na]+. Enveda's own timsTOF natural products are the closest board proxy. They are [M+H]+
  48%, [M-H]- 23%, formate 9%, [M+NH4]+ 8% and [M+Na]+ 7% ([encoder audit](encoder-audit-iteration.md)).

## What ICEBERG is, and why two stages

- **Generator** (`FragGNN`): builds a molecule's fragment graph by bond breaks. It is trained on MAGMa trees.
- **Intensity network** (`IntenGNN`): weights the generator's fragments. It is trained on the generator's predicted fragment graphs
  against the measured spectra.
- The generator outputs a discrete fragment set, so no gradient reaches it from the intensity loss, and ms-pred trains the two in
  sequence. A new generator changes the fragment sets, so the intensity network has to train again on them.

## Adducts need no architecture change

At ms-pred `e2fc3a95`, `ion2onehot_pos` has 14 slots, which cover all ten test adducts. Formate is `[M+CHO2]-` and double water loss is
`[M+H-2H2O]+`. The released `msg_all` checkpoint was built with these slots: the port's frozen adduct table is 14 × 22
(`src/enveda_casmi/iceberg/model.py`). Only [M+H]+ and [M+Na]+ were ever trained, and the fine-tune trains the rest. The port's `ADDUCTS`
and `ADDUCT_MASSES` grow to the ten test adducts, mapped the same way the MAGMa kernel mapped them.

## Data

The labels are `claverru/casmi-magma-labels` v1, local at `outputs/kaggle/magma-labels/dataset/shard-{0..4}/` (`labels.tsv`,
`magma_outputs/magma_tree.hdf5`). Spectra are named `casmi{row}` by their `train.parquet` row ([MAGMa labels](../../data/magma-labels.md)).

| Adduct (ms-pred name) | Labelled spectra | Molecules | No energy |
|---|---|---|---|
| [M+H]+ | 1,318,624 | 244,007 | 176,585 |
| [M-H]- | 465,684 | 98,496 | 61,089 |
| [M+Na]+ | 173,015 | 25,113 | 27,810 |
| [M+CHO2]- | 83,188 | 20,723 | 5,716 |
| [M+NH4]+ | 53,452 | 8,897 | 27,476 |
| [M+Cl]- | 27,511 | 7,148 | 1,736 |
| [M-H2O+H]+ | 21,675 | 5,590 | 9,857 |
| [M+K]+ | 18,955 | 4,336 | 7,395 |
| [M+H-2H2O]+ | 3,439 | 1,002 | 1,997 |
| [M-H2O-H]- | 285 | 149 | 183 |
| [M]+ (not a test adduct, left out) | 8,818 | 1,389 | 1,818 |

The rules are the intensity fine-tune's, extended to the ten test adducts:

- **Exclusions:** `finetune_glacier.training_rows`. It keeps the fold-0 training rows and removes the 21,377 held-out structures, fold-0
  validation and `probe-isomer-negatives-20k`, matched by structure, metric key and InChIKey first block. The ranker's tier A stays unseen.
- **Energy:** rows without an energy are dropped in both stages. Rule 6 passes 20 or 40 eV, never a missing energy, so inference never
  uses ms-pred's missing-energy input (`collision_embed_merged`, a zero vector), and the released weights never trained it. On held-out
  [M+H]+ trees the released generator's per-atom loss is .22 with an energy and 12.5 without, with 7-9% of atoms saturated wrong, which
  ms-pred's clamped loss gives no gradient (400 trees a fold, CPU read). Dropping them costs 208,581 of 1,604,694 training rows, about
  half of [M+NH4]+ and water loss. Energy is rounded to 1 eV.
- **Instrument:** QTOF (timsTOF included) or Orbitrap (IT-FT and Unknown), as rule 6 passes them.
- **One capped draw:** 4 spectra per structure × adduct × 10 eV band, seed 20261101.
- **Early-stopping fold:** the same 4,000 held-out `probe-isomer-negatives-20k` structures outside `enveda-180`, with one spectrum per
  structure × adduct they have.

- **Train/test mismatch, accepted (user, 2026-11-19):** the generator learns the training molecules' trees, so its fragments for them
  in stage 3 are cleaner than for unseen molecules. Cross-fitting costs days of GPU; the held-out reads show the net effect.

Built by `build_iceberg_gen_data.py` (`outputs/experiments/forward-models/iceberg-gen/data`): 1,292,594 training spectra over 214,413
structures, 5,876 validation spectra over 2,836 structures.

| Adduct | Training | Validation |
|---|---|---|
| [M+H]+ | 848,980 | 2,492 |
| [M-H]- | 295,849 | 1,570 |
| [M+CHO2]- | 56,972 | 457 |
| [M+Na]+ | 44,182 | 464 |
| [M+NH4]+ | 16,938 | 285 |
| [M+Cl]- | 13,087 | 271 |
| [M-H2O+H]+ | 8,640 | 114 |
| [M+K]+ | 7,009 | 209 |
| [M+H-2H2O]+ | 915 | 14 |
| [M-H2O-H]- | 22 | 0 |

## Schedule: constant rate, a read every epoch, then a cooldown

Both training stages use the same schedule. It replaces ms-pred's step decay and early stopping.

- **Exploration run:** ms-pred's 1,000-step warm-up to a constant 1e-4 (the from-scratch rate is 9.96e-4). It stops after one epoch
  without a better decision read (user, 2026-11-19: an epoch is 1.29M spectra, so one bad epoch is a clear signal). A full checkpoint is
  saved at every epoch boundary.
- **Epoch read:** the decision read is the validation itself (user, 2026-11-19: the measure that picks the checkpoint is the validation),
  logged with the validation loss as one row per epoch.
- **Cooldown:** a branch from the best epoch's checkpoint, with a linear decay to zero over a tenth of an epoch's steps. Its result is
  the stage's checkpoint. The cooldown length is the one setting we vary if the first branch is flat.

## Stages

0. **Coverage read** (`finetune_iceberg_gen.py`'s `Coverage`, run at every validation and by the `read` engine). The read set is
   `data/read.parquet`: up to 150 validation-fold spectra per adduct (1,178 over 846 held-out structures), each with its truth and the
   first 15 same-formula negatives (`nearest`, then `random`) of `probe-isomer-negatives-20k/negatives.parquet`; 18,448 generations,
   3.1 min on the 3090 plus 21 s of preparation. The read is fragment coverage:
   the share of the measured peak intensity (square-root normalised, top 50) explained within 20 ppm by a generated fragment, at 100
   nodes, at every m/z the intensity network can place (hydrogen shifts from −min(broken bonds, hydrogens) to +broken bonds, with the
   adduct or the bare charge). Take it for the truth and for its same-formula isomer decoys, and their gap per adduct (`val_gap`, the
   early-stopping metric), with the truth's reciprocal rank by coverage (`val_cover_rr`). The truth's coverage alone would rise
   almost by construction, because it is the generator's training target. The truth-minus-decoy gap is what can move isomer rank.
1. **Generator fine-tune.** `finetune_iceberg_gen.py train` from the released `gen/best.ckpt`, ms-pred's tree featurization and loss,
   batch 32, gradient clip 5 by value, on the schedule above, with the coverage read and the validation loss (overall and per adduct) at
   every epoch.
2. **Pick and cool down.** Best epoch by `val_gap` (epoch 0 compared by hand), a 100-step cooldown dry run on a `--limit` slice, then
   the cooldown branch (a tenth of an epoch); kept if `val_gap` rises, one longer cooldown if it is flat. The gate against the released
   generator is settled: epoch 0 already widens the [M+H]+ gap (.153 against .147), and a later pick can only be higher.
3. **Intensity data and fragment graphs.** The intensity set is rebuilt for the ten adducts with the generator set's rules (rows with an
   energy, the same capped draw), about 1.3M spectra and 1M conditions. The cooled generator then generates its graphs
   (`finetune_iceberg_inten.py generate`, the read's 2,048-atom batch cap), about 2 h at 6.8 ms a condition.
4. **Intensity fine-tune**, the same process as stage 1: from submission 29's fine-tuned intensity weights, constant rate, patience 1,
   cooldown from the best epoch. Before launch it gets stage 1's exact loader and step speed-ups, each checked against ms-pred's
   path, and its validation is the decision metric: the truth's isomer reciprocal rank by predicted-spectrum similarity on the
   held-out validation fold. `validation-300` stays the final read.
5. **Port and reads.** Export with `finetune_iceberg_inten.py export` and run the port check. Then read
   `read_glacier_finetune` isomer RR on [M+H]+, [M-H]- and [M+Na]+ (its read adducts) and on novel molecules. Compare against released
   ICEBERG, submission 29's ICEBERG and fine-tuned GLACIER, plus the z blend with GLACIER at w = .3. Molecule counts are printed per
   adduct. Adducts with too few molecules to rank are reported pooled, not decided on.

## Speed

Profiled on 584-640 real trees, then a 1,000-step Lightning run. Every change was checked against ms-pred's own path (PredSpecDB read,
CPU encodings, `FragGNN.forward`, `loss_fn`): per-atom probabilities within 4e-6 over 256 trees, loss equal to 1e-6.

| Step | ms-pred | Now |
|---|---|---|
| Loader, a sample | 22-31 ms (HDF5 file opened and four path lookups a read, DGL featurization, random-walk encodings) | 10 ms (files held open, one group lookup, ms-pred's decoding; encodings moved to the GPU) |
| Loader, batches/s (28 workers) | 16 (16 physical cores saturate) | 36 (29 with 16 workers) |
| GPU step, bf16 | 77 ms per-edge, 57 ms per-node | 58 ms, compute-bound (forward 23, backward 36) |
| Lightning, steps/s | 12 | 14.5, GPU 85-87% busy |

- **Training forward:** `FragGNN`'s maths with node, fragment and sample index vectors built in the collate, replacing
  `repeat_interleave`, DGL pooling and the padding helper (about 43 host syncs a step). Removing the syncs alone did not speed up the
  step, which was already GPU-bound.
- **Gated graph convolution:** edges sorted by bond type, one projection per edge with its type's weights, one host sync a call. It
  computes what DGL's per-edge loop computes; it ties the per-node form on speed.
- **Random-walk encodings:** on the GPU as batched dense powers of each graph's transition matrix, weighted by the bond-type index as
  ms-pred does, in fp32 (within 2e-7 of ms-pred's).
- **Loss:** ms-pred's BCE on sigmoid outputs, clamped log, in fp32 outside autocast. The logits form would differ on saturated atoms
  (clamped at 100 with no gradient in ms-pred), so it is not used.
- **Optimizer:** fused Adam, with the value clipping done in `configure_gradient_clipping`, since Lightning's fused-optimizer check is
  for fp16 loss scaling ([training speed](../../engineering/training-speed.md)).
- **Memory:** 8 GB on the GPU, about 11 GB of host RAM for 20 loader workers.

| Stage | Basis | Estimate |
|---|---|---|
| 0 headroom | CPU generation, released generator, about 5k molecules with their decoys | under 1 h |
| 1 generator | measured 14.5 steps/s, 40,394 steps an epoch: 46 min an epoch plus 15 s validation; 3-5 epochs plus cooldown | 3-4.5 h |
| 3 graphs | measured 6.8 ms a condition × about 1M | about 2 h |
| 4 intensity | measured 33 min an epoch on 0.9M; the new loader and encodings would speed it up | 3-4 h |

## Stage 1 run

`outputs/experiments/forward-models/iceberg-gen/run`, launched 2026-11-19 21:20 CET (PID in `train.pid`), defaults of
`finetune_iceberg_gen.py`: constant 1e-4 after ms-pred's 1,000-step warm-up, at most 12 epochs, 20 workers. Stopped at step 13,361
(21:36, after its 15-minute checkpoint) to add the coverage read, then resumed from that checkpoint with `val_gap` as the monitor and
patience 1. `run/watch.sh` reports each validation row.

Coverage read (`reads/`), 1,178 spectra, paired:

| Checkpoint | Gap ↑ | Cover RR ↑ | Truth cover ↑ | [M+H]+ gap ↑ | [M-H]- gap ↑ | [M+CHO2]- gap ↑ | [M+Na]+ gap ↑ | [M+NH4]+ gap ↑ |
|---|---|---|---|---|---|---|---|---|
| released | .0716 | .277 | .491 | .147 | .107 | .091 | .022 | .056 |
| step 13,361 (a third of epoch 0) | .0744 | .283 | .493 | .145 | .117 | .096 | .015 | .060 |
| epoch 0 (step 40,394) | .0775 | .286 | .500 | .153 | .116 | .095 | .031 | .066 |
| epoch 1 (step 80,788) | .0747 | .284 | | .152 | .112 | .092 | .017 | .061 |
| epoch 0 + cooldown (4,039 steps) | .0771 | .283 | | .156 | .109 | .099 | .031 | .062 |
| epoch 1 + cooldown (4,039 steps) | .0764 | .287 | | .154 | .115 | | | |

Chance cover RR with about 15.7 candidates is about .21.

Epoch 1 fell below epoch 0 on the gap while the validation loss kept falling (.190 released → .158 at epoch 1): the generator imitates
the MAGMa trees better but separates truths from isomers no better. By the one-epoch rule the run stopped there (killed by PID at
23:27, since early stopping had no epoch-0 row after the resume), and the cooldown branches from epoch 0. A 100-step dry run of the
cooldown on a 4,000-spectrum slice passed (Adam state restored, validation with the read, `final.ckpt`).

Neither cooldown raised the gap (validation loss .160 and .157 after them). The generator carried forward is **epoch 0**, the best
`val_gap`; the four fine-tuned candidates sit within .003 of each other, and the whole generator gain is +.006 on the gap. Graph
generation for the intensity stage started 23:52 with it (938,069 conditions in 47 shards, 7 ms a condition in the profile, peak
VRAM 20.8 GB with two processes), into `iceberg-gen/inten/dags`.

## Stage 3-4 run

- **Graphs:** 47 shards, 938,069 conditions, 23:52 → 01:28 (133 s a shard), 11 GB, plus `read.hdf5` (18,448 read conditions). The
  new reader matches PredSpecDB on 64 of 64 graphs; the forward's 26 outputs a fragment pair with the 2 × 13 m/z slots.
- **Smoke run** (40k slice, 1,000 steps): 14.3 steps/s with 20 workers, GPU 57% busy, loader-bound (16.8 batches/s with 20
  workers, 18.4 with 28; ms-pred builds one DGL graph per fragment, up to 100 a sample). Training loss .417 → .295.
- **Baseline isomer read** (submission 29's intensity weights on the new generator's graphs), 1,178 spectra, chance about .21:

| Weights | RR ↑ | [M+H]+ ↑ | [M-H]- ↑ | [M+CHO2]- ↑ | [M+Na]+ ↑ | [M+NH4]+ ↑ | [M+Cl]- ↑ | [M+K]+ ↑ | [M-H2O+H]+ ↑ | Val loss ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| submission 29's | .374 | .638 | .410 | .313 | .317 | .404 | .255 | .278 | .376 | .552 |
| epoch 0 | .434 | .620 | .537 | .459 | .304 | .406 | .457 | .281 | .400 | .426 |
| epoch 1 | .451 | .636 | .551 | .473 | .339 | .422 | .483 | .287 | .421 | .412 |

- **Run:** `iceberg-gen/inten`, launched 2026-11-20 01:42 with 28 workers, about 45 min an epoch; `watch.sh` reports each
  validation row.
- **Worker memory:** each persistent loader worker grew about 6 MB a minute (RSS 2.0 GB, 28 workers, about 4.5 GB an epoch).
  Training workers are now recreated every epoch (`persistent_workers` only for validation); the run was killed after epoch 0's
  validation and resumed at 02:30 from the step-40,395 checkpoint, which carries epoch 0's early-stopping state.
- **Validation workers too:** with only training workers recreated, the 7 persistent validation workers held about 4 GB
  (proportional set size of the 35 children: 17.7 GB, 16 GB private), which would have left about 4-6 GB at epoch 2's read.
  No loader keeps workers now; the run was killed at 03:22 and resumed from the post-validation checkpoint of epoch 1
  (step 82,126), losing about 9 minutes.
- **Epoch 0:** isomer RR .374 → .434. Negative mode gains most ([M-H]- +.127, formate +.146, [M+Cl]- +.202); [M+H]+ slips
  .018 and [M+Na]+ .013.

At the end of epoch 0 (22:15) the in-training read filled the 24 GB card. Training's cached memory plus generation at up to 128
molecules and 3,584 atoms a call (17.9 GB peak alone) overflowed it, and WSL spilled VRAM into host RAM (35 of 39 GB used, 3 GB
available). The run was killed by PID; the epoch-0 row above comes from the `read` engine. The read now frees the CUDA cache before and
after it runs and caps calls at 2,048 atoms. Training resumed from `epoch-0-step-40394.ckpt` at 22:31, and `watch.sh` alarms when
available RAM falls under 8 GB or VRAM passes 22.5 GB. Because it resumed past epoch 0's validation, early stopping first compares
epochs 1 and 2; epoch 0 is compared by hand.

At 22:37 host RAM grew 1.5 GB a minute (31 GB used, 5 GB available): open HDF5 handles grow about 40 MB per 1,000 tree reads in each
process (one-process test over 6,000 reads; reopening every 1,000 reads keeps it flat). Workers now reopen their files every 1,000
reads. The run was killed by PID and resumed from the epoch-0 checkpoint at 22:40; RAM then held at about 20 GB used.

Validation loss:

| Epoch | Val loss ↓ | [M+H]+ ↓ | [M-H]- ↓ | [M+CHO2]- ↓ | [M+Na]+ ↓ | [M+NH4]+ ↓ |
|---|---|---|---|---|---|---|
| released (smoke run, same fold) | .190 | .196 | .196 | .204 | .158 | .170 |

## Final model and reads (2026-11-20)

- **Picked:** generator epoch 0 with intensity epoch 1 (`val_rr` .451; epoch 2 .445 stopped the run; the cooldown from epoch 1
  read .448, so it is not used). Export: `iceberg-gen/inten/export/` (ms-pred folder) and `iceberg.pt` for the port.
- **Port check** (`compare_iceberg_port.py --adduct`, 30 read-set truths × 20 and 40 eV, half Orbitrap, half QTOF, ms-pred in
  `env-cuda` against the port in the project environment): every adduct has 43-52 of 60 spectra with identical fragment sets,
  mean entropy similarity .991-.995 (formate's lowest .83), m/z within 3e-5, which confirms the negative-adduct charge sign.
- **Isomer and realism reads** (`read_iceberg_finetune.py`, validation-300 outside MassSpecGym training; `enveda-180`):

| ICEBERG | [M+H]+ RR ↑ | novel ↑ | [M-H]- ↑ | [M+Na]+ ↑ | `enveda-180` [M+H]+ entropy ↑ | [M-H]- entropy ↑ |
|---|---|---|---|---|---|---|
| released | .607 | .535 | — | **.507** | .496 | — |
| submission 29's | .630 | .578 | — | .449 | .623 | — |
| **generator + intensity** | **.664** | **.643** | .503 | .466 | **.634** | .468 |

  Molecules: 140, 77, 18, 26. Fine-tuned GLACIER reads about .713 on [M+H]+.
- **Blend with fine-tuned GLACIER** (`combine_forward_models.py`, z form): [M+H]+ .712 → .728 at w .3, .719 at .5; novel
  .706 → .729 / .720; [M-H]- .571 → .546 / .542 (18 molecules); [M+Na]+ .455 → .518 / .516.
- **Five statistics with GLACIER's fitted weights** against entropy alone: [M+H]+ .670 vs .664, novel .642 vs .643, [M-H]- .502
  vs .503, [M+Na]+ .457 vs .466; the weights transfer at parity.
- **Hand-off:** sent to the Submission session at 04:45 with the weights, the port change and these reads; it builds and submits
  the three setups of the [researcher's report](../../research/review/2026-11-20-iceberg-submission-setups.md).

## Memorization read (2026-11-20)

Does the fine-tune score its own training structures better than unseen ones, the leak a ranker on its peaks would learn?
Probe `outputs/experiments/forward-models/iceberg-memorization/` (`probe.py`, GPU, about 15 min): one spectrum per structure
with an energy, outside MassSpecGym training; truth plus the 15 same-formula pool structures most like it (Morgan Tanimoto,
from `probe-isomer-negatives-20k`'s pool negatives, no labelled structure); entropy similarity at the spectrum's energy.
Groups: tier A (unseen), training structures on a spectrum the fine-tune used, and on one it did not. Read as
difference-in-differences: fine-tuned minus released ICEBERG (which saw none of these structures) on the same molecules
and decoys, [M+H]+ only (the released weights lack [M-H]-).

| Fine-tuned − released, [M+H]+ | n | truth similarity ↑ | best-decoy margin ↑ | isomer RR ↑ |
|---|---|---|---|---|
| `enveda-180` timsTOF, unseen | 600 | +.132 ± .004 | +.062 | +.116 ± .013 |
| `enveda-180` timsTOF, seen, trained spectrum | 600 | +.141 ± .004 | +.091 | +.051 ± .009 |
| MSnLib Orbitrap, unseen | 600 | +.079 ± .004 | +.028 | +.089 ± .014 |
| MSnLib Orbitrap, seen, trained spectrum | 600 | +.091 ± .003 | +.060 | +.042 ± .009 |
| MSnLib Orbitrap, seen, new spectrum | 600 | +.080 ± .004 | +.061 | +.086 ± .010 |

- **Memorization is small on the clean column.** On the truth's similarity the fine-tune gains about .01 more on
  structures it trained on, and nothing more on a new spectrum of one (MSnLib). Margin and isomer RR compare lists with
  different decoys, so they do not read as memorization ([review](../../research/review/2026-11-20-data-splits-review.md)).
- **The raw seen/unseen gaps are not memorization.** Both models rank seen truths far higher (released, `enveda-180`: RR
  .907 seen against .743 unseen), although the released model saw neither group: tier A's pool decoys were mined around its
  truths, so they are harder.
- The `enveda-180` "seen, new spectrum" group has only 47 structures (the capped draw used nearly every spectrum); not read.
- Short training (generator epoch 0, intensity epoch 1) may be why. GLACIER (1.6 passes) is not measured.

## Submissions (approved 2026-11-19)

Three board submissions with the new ICEBERG are approved:
- submission 29's recipe (confidence rule 6) with the weights swapped;
- two setups chosen by a high-effort researcher from what submissions 28-30 showed (ICEBERG helps when it may move rank 1).
  Report: `docs/research/review/2026-11-20-iceberg-submission-setups.md` (in progress).

Submitted by the Submission session on 2026-11-20 as submissions 32-34: setup 1 (ten adducts, submission 29's recipe)
04:57, setup 2 (share .5) 04:59, setup 3 (five statistics, no rank-1 lock) 05:14. Each read .998 on the visible test, where
ICEBERG reaches no molecule; commit runs took 16-18 min (predict 481-498 s, RAM peak 16.8-17.2 GiB). Before pushing, a local
CPU check gave submission 29's lists exactly on [M+H]+ alone and ran ten adducts, the no-GLACIER path and both forms on 7
stand-in molecules.

| Submission | Setup | Public ↑ | vs 29 (.442) |
|---|---|---|---|
| 32 | 1: submission 29's recipe on ten adducts | .438 | −.004 |
| 33 | 2: share .5, lock .5, ten adducts | **.449** | **+.007** (new best) |
| 34 | 3: five statistics, no rank-1 lock | .444 | +.002 |

Scoring took 99, 107 and 103 min. The local blend read put share .3 above .5 on [M+H]+ (+.016 against
+.007 over GLACIER alone); the board ranks .5 above .3, as the researcher's reach argument expected.

## After the reads

- **Fallback submission (user, 2026-11-20 07:20):** setup 2 with ICEBERG on [M+H]+ only (share .5, lock .5, new weights), to
  tell whether the nine new adducts cost or add (setup 1's −.004 confounds the new model with ten adducts; the [M-H]- blend
  read fell .571 → .542 at .5 on 18 molecules). Held as that day's fallback and never submitted, so the question stays open.
- **Who uses the new ICEBERG:** rule 6 in the stack (submissions 33-37, [ledger](../submissions.yaml)) and the one-model
  ranker's predicted-peak tokens ([ranker ICEBERG peaks](one-model-ranker/iceberg-peaks.md), kept on fold 0 as
  `fold0-iceberg-e4`, [fold-0 arms](one-model-ranker/fold0-arms.md)). Rule 6's z form scales by GLACIER's spread (`sd_G`),
  so each adduct needs a GLACIER score; the GLACIER fine-tune's isomer reads cover [M+H]+, [M-H]- and [M+Na]+ only.
