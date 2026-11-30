# ICEBERG: port, rule 6 and the intensity fine-tune (2026-11-15 → 19)

ICEBERG after the [assessment](assessment.md): the plain-torch port and rule 6 for the A/B submission, then the intensity network fine-tuned on our labelled spectra. The generator fine-tune that followed is in [ICEBERG generator fine-tune](../../../validation/runs/iceberg-generator-finetune.md).

## ICEBERG port and rule 6 (2026-11-15)

For an A/B submission: submission 12 plus ICEBERG, nothing else changed
([hand-off](../../../validation/submissions/submission-iceberg.md)). Competitors report that ICEBERG adds little locally and much on
the board; our validation does not track the board for spectrum-reading evidence
([gap to the top](../../review/2026-11-15-gap-to-top.md)), so nothing below is fitted on it.

### Port

`src/enveda_casmi/iceberg/` is ICEBERG 2.1's inference path (`JointModel.predict_mol`: the autoregressive fragment
generator, then the intensity model) in plain torch, written from ms-pred (MIT; notices in its `LICENSE`), without
DGL, torch-scatter, pygmtools or Lightning. `graphs.py` holds the few batched-graph operations ICEBERG uses (node
subgraphs, slicing and replication of member graphs, single-atom removal with connected components, random-walk
encoding, graph hash, first-occurrence rows); `model.py` the fragment and intensity networks, whose module names
follow ms-pred so the released state dicts load strictly. `released_weights` writes the slim `iceberg.pt` (28 MB,
the two `msg_all` checkpoints without the duplicated root-module weights). Call `Iceberg.load(path, device)`, then
`predict_spectra(model, smiles, energies, adducts, instruments, batch)`: rows × 100 peaks in the prepared-spectra
layout, [M+H]+ and [M+Na]+, Orbitrap or QTOF.

Check (`scripts/adhoc/compare_iceberg_port.py`, output `outputs/experiments/forward-models/iceberg-port-check/`):
60 [M+H]+ structures of `validation-300` (seed 0) at 20 and 40 eV, 30 Orbitrap and 30 QTOF, batches of 8, CPU;
ms-pred with DGL 2.5 in the isolated environment as reference.

| Port run | identical fragments in identical order | on those: m/z, intensity difference ↓ | entropy similarity of the packed spectra, mean / 1st pct / min ↑ |
|---|---|---|---|
| Isolated environment (torch 2.6, RDKit 2025.03) | 106 of 120 | 2.8e-5, 2.6e-6 | .995 / .959 / .934 |
| Project environment (torch 2.11, RDKit 2026.03) | 40 of 120 | 1.6e-5, 2.6e-6 | .952 / .719 / .660 |

- **Same environment: the port is ICEBERG up to float rounding.** In the 14 other spectra every fragment
  probability matches within 4e-7; the differences are fragments of equal probability (symmetric or
  hash-duplicate) that the top-100 cut and ICEBERG's hash deduplication break differently, as GLACIER's top-k ties
  did. One-molecule batches are bit-identical between the two torch versions.
- **The project-environment gap is RDKit's kekulization.** ICEBERG reads bond orders from `Chem.Kekulize`, and
  RDKit 2026.03 places the double bonds of 26 of the 60 structures differently from 2025.03; on the 68 spectra
  whose root graphs agree, the entropy similarity is at least .992. Kaggle runs RDKit 2026.03 (the metric's pin),
  so the submission sees the project-environment spectra; which kekulé form ICEBERG prefers is not known. The
  isomer test on the port's project-environment spectra was started and stopped on request (not needed for the
  A/B), so whether the kekulé difference moves ICEBERG's isomer rank is not measured.

### Speed

CPU, 4 threads, `nice 19`, 96 [M+H]+ validation rows: 0.18-0.20 s a spectrum at batches of 8-32 (ms-pred 0.23 s
on the same 120 rows). Two thirds of the time is matrix products (the 512-wide gated graph convolution); the
gated convolution projects the three bond types actually present in one product. The GPU was not available; the T4
estimate is 30-45 ms a spectrum: GLACIER's port takes 27 ms a spectrum on 4 CPU threads and 5.4-6.2 ms on a
Kaggle T4 (81-92 pairs a second at two energies, kernel `casmi-inference-gate-512-joint-scaled`), a ratio of 4.4-5.0;
the authors give 10.8 ms on an A5000, about three times a T4.

### Rule 6

`IcebergChannel` in `src/enveda_casmi/inference/forward_rerank.py` (and the v9 overlay of the version 4 file; removed 2026-11-24 with the rank-1 judge, recoverable from git history). With the judge on, it received the union scores without the judge's promotion, so it could not pin a promoted leader and its re-sort could undo the promotion:

- **Scope:** open-regime molecules (best spectral cosine below .90, as GLACIER) with at least one [M+H]+ spectrum
  (ICEBERG failed on [M+Na]+, [above](assessment.md#iceberg-msg_all)); the top 25 of the final order (the union order of
  version 4, or version 3's order when the leader has no valid formula). Matched-regime molecules and everything
  below rank 25 stay as they are.
- **Term:** ICEBERG's entropy similarity, as GLACIER's statistic (each [M+H]+ spectrum against the prediction at
  the nearest of 20 and 40 eV, or both merged without an energy; averaged over the spectra; 0 for a structure
  ICEBERG cannot featurize), at the row's instrument class (QTOF for timsTOF; Orbitrap for IT-FT and unknown),
  added to the score that ordered the list with weight `iceberg_share` × that score's GLACIER entropy weight:
  .5 × 13.55 = 6.77 on the union, .5 × 8.86 on the version 3 shortlist.
- **Confident leader:** rank 1 stays when its softmax probability under that score is at least .5
  (`iceberg_confident`): the scorer then rates it more likely than all its alternatives together, and ICEBERG
  only reorders ranks 2-25.
- **Why these values, unfitted:** ICEBERG ranks isomers as well as the released GLACIER on [M+H]+ (.657 against
  .661), but the shipped GLACIER is fine-tuned on our spectra and both read the same fragments, so half its weight
  gives ICEBERG a real but secondary vote (an entropy gap of .1 moves the logit by .68, about twice the odds).
  Fitting it locally is ruled out: validation does not track the board for this kind of evidence, and half the
  validation molecules are in MassSpecGym's training fold, which ICEBERG's released weights learned.
- **Settings** in `rerank.json`: `iceberg_share` .5, `iceberg_confident` .5, `iceberg_batch` 8 (structures a
  pass, small for T4 memory on 100-atom molecules). `ForwardReranker.load` runs a two-spectrum warm-up and stops
  if a spectrum comes back empty, so a commit run exercises the device path even when no visible molecule is open.
- `build_glacier_dataset.py --iceberg` writes rule 6 on top of version 5; the A/B folder
  `outputs/kaggle/glacier-rerank-v9/dataset` is v6 (submission 12, version 4) with the same channel (manifest rule
  6, `base` names v6).

### End-to-end check

`outputs/kaggle/glacier-rerank-v9/check/check_rule6.py` (report `rule6-report.json`, log `rule6.log`): the v9
overlay over the bundle code of `gate-512-b3-gated-full`, `ForwardReranker.load` on a copy of the v9 folder with
the gate at 1.01 (every molecule open), then `ForwardReranker.reordered` on two visible-test molecules (`m_006153`,
`m_00b5aa`; three and two [M+H]+ spectra) with their real spectra, real GLACIER, pool members, MIST and ICEBERG.
The scorer inputs are stand-ins: submission 12's final 25 for each molecule in its order, scores falling linearly,
zero table features and flat encoder probabilities, because the full `scripts.pipeline.predict` run needs more
than 6 GB of RAM (8 GB anonymous memory at load), above the limit while the GPU job ran. One process, 4 threads,
member cap 300 instead of 2,000, CPU; 102 s, ICEBERG 26 s, peak 4.5 GB.

- **Pass.** Load and warm-up ran; both molecules took the union path with GLACIER's union entropy weight 13.55
  (ICEBERG weight 6.77); leader probabilities .27 and .21, so rank 1 was free to move.
- **ICEBERG reordered the top 25:** 17 and 15 of 25 positions changed, the same 25 structures, 25 distinct, rank 1
  unchanged on both; lists of 320 and 325 candidates.
- A code-path check, not a metric: the stand-in scores are not the scorer's.

## ICEBERG intensity fine-tune (2026-11-19)

Does ICEBERG `msg_all` rank isomers better with its intensity network fine-tuned on our labelled spectra, as GLACIER
did ([bet 1](../forward-model-bets.md#bet-1-readouts))? The released fragment generator is kept; only the intensity
network trains, with ms-pred's own data classes and loss. Outputs under
`outputs/experiments/forward-models/iceberg-finetune/`.

### Environment

`outputs/experiments/forward-models/env` is CPU-only (`torch 2.6.0+cpu`). A sibling `env-cuda` has torch
2.6.0+cu124, DGL 2.5.0+cu124 (`https://dgl-data.s3.amazonaws.com/wheels/torch-2.6/cu124/`), torch-scatter and
torch-sparse for cu124, the rest of `env`'s freeze, and RDKit 2026.03.3, the Kaggle pin, so training sees the
kekulé forms the port gets on Kaggle ([port check](#port-check-of-the-fine-tuned-weights)). ms-pred's `MassSpec`
casts with `np.integer`, which NumPy 2.5 rejects, so the driver passes broken-bond and formula vectors as int64.

### Data and split

`build_iceberg_finetune_data.py` (project environment, 12 s) → `iceberg-finetune/data/`:

- **Same rules as GLACIER bet 1:** `finetune_glacier.training_rows` (fold-0 training rows with a test adduct; the
  21,377 held-out structures, fold-0 validation and `probe-isomer-negatives-20k`, excluded by structure, metric key
  and raw InChIKey first block).
- **ICEBERG's conditions:** [M+H]+ and [M+Na]+ (the checkpoint's adducts), 1,115,023 rows. The 135,757 rows without
  an energy are dropped: ICEBERG has no missing-energy input and `msg_all` imputed them with a second model. Energy
  rounded to 1 eV (ms-pred keys trees by `{ce:.0f}`); instrument QTOF (timsTOF included) or Orbitrap (IT-FT and
  Unknown), as rule 6 passes them at inference.
- **One fixed capped draw** (generator DAGs are per condition, so they are precomputed once): 4 spectra per
  structure × adduct × 10 eV band, seed 20261101. 901,942 training spectra over 199,490 structures: [M+H]+ 854,026,
  [M+Na]+ 47,916; QTOF 615,960, Orbitrap 285,982; `enveda-180` 569,576.
- **Early-stopping fold:** 4,000 spectra, one each of 4,000 held-out `probe-isomer-negatives-20k` structures outside
  `enveda-180` (3,956 [M+H]+, 44 [M+Na]+). The `validation-300` molecules and the `enveda-180` read structures are
  not in it, so model selection does not touch the evaluation.
- **Targets** as `01_assign_subformulae.py --use-all` writes them for `msg_all`, built from our 100-peak cache with
  ms-pred's own functions: peaks up to precursor + 1, max-normalised, square root, top 50 above .001; ms-pred bins
  them at 0.1 Da (15,000 bins) for the cosine loss.

### Generator stage

`finetune_iceberg_inten.py generate` (`env-cuda`, `PYTHONPATH=src`): the released generator with `predict_gen.py`'s
canonicalization and settings (threshold 0, 100 nodes), once per unique structure × energy × adduct × instrument
(636,990 conditions for 905,937 spectra; 5 rows failed canonicalization), each spectrum written as its own
`PredSpecDB` entry with its target, the layout `add_dag_intens.py` writes. 32 shards of 20,000 conditions,
written to a temporary name and renamed, so a restart skips finished shards; 7.1 GB.

| Generator profile (1,000 random structures) | ms a condition ↓ |
|---|---|
| batch 64, one process | 7.8 |
| batch 128 / 256, one process | 6.6 / 6.1 |
| three processes at batch 64 (aggregate) | 6.9 |
| gated graph convolution per node instead of per edge, batch 128 | 5.5, but 36% of fragment lists differ (tie flips); not used |

- **GPU-bound:** 68% of host time waits on the GPU (the per-edge 512-wide products of ms-pred's gated graph
  convolution); extra processes barely help.
- **Failure on the first launch:** two workers' cached GPU memory passed 24 GB, which WSL spills to shared memory:
  shard 0 took 714 s. With a per-process memory cap of .45 and batches capped at 128 structures and 3,584 heavy atoms,
  a shard takes 139 s (6.8 ms a condition, 2 processes). Total 84 min, slow shard included.

### Training

`finetune_iceberg_inten.py train`: `IntenGNN.load_from_checkpoint(inten_contr/best.ckpt)` with learning rate 1e-4
(the original 7.36e-4 from scratch, 5e-4 for the contrastive stage), ms-pred's warm-up (1,000 steps) and decay (×.825
every 5,000 steps), Adam, weight decay 1e-7, gradient clip 5, batch 32, supported conditions [M+H]+, [M+Na]+ ×
Orbitrap, QTOF; validation every 5,000 steps, early stopping after 4 validations without improvement, at most 4
epochs of 28,186 steps.

| Training profile | steps/s ↑ |
|---|---|
| First smoke run: fp32, 4 spawned loader workers (ms-pred's config uses 16) | 4.4 |
| bf16, per-node gated convolution, 26 forked workers, array-backed keys | 12.7-14.4 |

- **GPU step** (40 cached batches, dropout off): fp32 83 ms; bf16 51 ms (loss .40687 against .40680); per-node gated
  convolution 68 ms (loss identical, .40680); both 34 ms.
- **Loader-bound after that:** ms-pred builds one DGL graph per fragment, 27-40 ms of CPU a spectrum. Loader alone
  (CPU, batch 32): 4.6 batches/s with 4 workers, 10.7 with 12 spawned, 15.9 with 24 forked. The GPU sat near 37%
  busy for the whole run; caching the featurized trees was not built.
- **RAM:** the dictionary-backed loader used about 14 GB with 24 workers, the array-backed one (`CompactTrees`, items
  identical to `IntenDataset`'s on 4,000 spectra) about 12.5 GB with 26; both flattened within the 3-minute
  profiles, and the full run held about 24 GB available throughout. GPU memory 6 GB.
- **Checkpoints and resume:** full state every 15 minutes (`step-*.ckpt`, `last.ckpt`) and at every epoch boundary
  (`epoch-*-step-*.ckpt`, by step count: Lightning's train-epoch-end checkpoints resume into a finished epoch);
  `train` resumes from the newest. Tested with the launched code on the 4,381-spectrum profile set (`profile/`),
  killed mid-epoch at step 347: it resumed from step 275, validation loss continued (.2698 at step 299 before the
  kill, .2689 after), and each launch writes its own `metrics/launch-*` (the CSV logger overwrites otherwise). A
  resumed run shortens the later epochs by the batches done before the kill.

Commands (`F=outputs/experiments/forward-models`, `D=$F/iceberg-finetune`; training seed 1, data draw seed
20261101), as run; their `--held-out` set is superseded by [data splits](../../../data/data-splits.md):

```
.venv/bin/python scripts/adhoc/build_iceberg_finetune_data.py --config configs/baseline.yaml \
  --held-out outputs/training/probe-isomer-negatives-20k/molecules.parquet --output $D/data
PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $F/env-cuda/bin/python \
  scripts/adhoc/finetune_iceberg_inten.py --engine generate --data $D/data --output $D/run \
  --released $F/weights/iceberg-msg-all --gen-workers 2
PYTHONPATH=src $F/env-cuda/bin/python scripts/adhoc/finetune_iceberg_inten.py --engine train \
  --data $D/data --output $D/run --released $F/weights/iceberg-msg-all --workers 26
PYTHONPATH=src $F/env-cuda/bin/python scripts/adhoc/finetune_iceberg_inten.py --engine export \
  --data $D/data --output $D/run --released $F/weights/iceberg-msg-all --checkpoint $D/run/checkpoints/best.ckpt
.venv/bin/python -c "import torch; from pathlib import Path; from enveda_casmi.iceberg.model import released_weights; \
  torch.save(released_weights(Path('$D/run/export')), '$D/run/export/iceberg.pt')"
.venv/bin/python scripts/adhoc/read_iceberg_finetune.py --config configs/baseline.yaml \
  --weights $D/run/export/iceberg.pt --data $F/validation-300 --massspecgym $F/massspecgym/labels.parquet \
  --held-out outputs/training/probe-isomer-negatives-20k/molecules.parquet --output $D/reads/best
```

Launched 06:18 (ETA at launch: at most 4 epochs × 34-37 min, about 2.5 h, earlier on early stopping); ran all 4
epochs (112,744 steps) in 2 h 10 min at 13-15 steps/s, finished 08:28. Validation loss (1 − binned cosine on the
4,000 held-out spectra) fell every time but flattened: .4154 at step 0, .3711 at 5,000, .3489 at 30,000, .3444 at
55,000, .3425 at 85,000, **.3420 at 110,000**, the last validation and `best.ckpt`, the reported checkpoint
(`run/export/iceberg.pt`).

### Results

`read_iceberg_finetune.py`: `read_glacier_finetune.py`'s reads through the port in the project environment, GPU:
isomer reciprocal rank by entropy similarity on `validation-300` molecules outside MassSpecGym training (candidates
at 20 and 40 eV, Orbitrap) and the truth's similarity on 500 held-out `enveda-180` [M+H]+ spectra (own energy,
QTOF). GLACIER columns are bet 1's reads on the same molecules and spectra (`finetune-reads/step-0`, `final`).

| Read | n | Fingerprint | Released ICEBERG | **Fine-tuned ICEBERG** | Released GLACIER | Fine-tuned GLACIER |
|---|---|---|---|---|---|---|
| [M+H]+ isomer RR ↑ | 140 | .588 | .607 | .630 | .643 | **.713** |
| [M+H]+ isomer RR, novel ↑ | 77 | .458 | .535 | .578 | .596 | **.707** |
| [M+H]+ truth ranked first ↑ | 140 | | 61 | 64 | | **83** |
| [M+Na]+ isomer RR ↑ | 26 | **.669** | .507 | .449 | .375 [a] | .455 |
| [M+Na]+ isomer RR, novel ↑ | 13 | **.583** | .542 | .491 | .367 [a] | .349 |
| `enveda-180` [M+H]+ truth entropy ↑ | 500 | | .496 | .623 | .544 | **.705** |
| `enveda-180` [M+H]+ truth cosine ↑ | 500 | | .555 | .717 | .596 | **.807** |

[a] Released GLACIER is trained on [M+H]+ only.

Paired per molecule (`reads/best/molecules.parquet` joined to `reads/released` and to
`finetune-reads/final/molecules.parquet` on structure and adduct; mean ± standard error), fine-tuned ICEBERG minus:

| | released ICEBERG | fine-tuned GLACIER |
|---|---|---|
| [M+H]+, 140 | +.023 ± .022 | −.083 ± .026 |
| [M+H]+ novel, 77 | +.043 ± .029 | −.129 ± .038 |
| [M+Na]+, 26 | −.058 ± .065 | −.007 ± .064 |

- **Realism moved clearly, isomer rank barely:** the truth's `enveda-180` entropy similarity rose .127, but the
  [M+H]+ isomer rank only 2.3 points (3 more truths first of 140), and fine-tuned GLACIER stays 8.3 points ahead
  (12.9 on novel molecules). The generator is unchanged, so the intensity network can only reweight the released
  fragment set (a hypothesis for the smaller gain, not tested; GLACIER's fine-tune also froze its fragment
  decoder).
- **[M+Na]+ stays below the fingerprint** (.449 against .669, 26 molecules); epoch reads swung .525 → .452 between
  epochs 1 and 2, which is this read's noise.
- **Monitoring reads (not used for selection):** epoch 1 (step 28,186) [M+H]+ .628, novel .582, [M+Na]+ .525,
  `enveda-180` .610; epoch 2 (56,372) .632, .589, .452, .620.

### Port check of the fine-tuned weights

`export` writes an ms-pred folder (released `gen/`, fine-tuned `inten_contr/` without optimizer state);
`released_weights` turns it into `run/export/iceberg.pt` (28 MB), which `Iceberg.load` takes unchanged
(`training_metadata` [M+H]+, [M+Na]+ × Orbitrap, QTOF). `compare_iceberg_port.py` on the 60 `validation-300`
structures at 20 and 40 eV, ms-pred in `env-cuda` against the port in the project environment (both RDKit 2026.03):

| Weights | identical fragments in identical order | intensity difference on those, median / max ↓ | entropy similarity mean / 1st pct / min ↑ |
|---|---|---|---|
| Released | 105 of 120 | 1.2e-7 / 1.6e-5 | .995 / .963 / .934 |
| Fine-tuned (`best.ckpt`) | 105 of 120 | 1.2e-7 / 4.5e-4 | .994 / .951 / .933 |

The port reproduces the fine-tuned model as it does the released one; the largest intensity gap is one spectrum
(epoch 1 weights: 8.2e-4, also one spectrum). The 15 other spectra swap equal-probability fragments, as before.

### Blend with fine-tuned GLACIER

`combine_forward_models.py` scores both fine-tuned models on the same isomer lists as the reads above (GPU, beside
ranker training; GLACIER alone reproduces .712). Each candidate gets (1 - w) x GLACIER + w x ICEBERG entropy
similarity, raw or z-scored within its list. Differences are against GLACIER alone, paired by molecule. The weight
is picked on the same molecules, so the best w flatters the blend.
Output: `outputs/experiments/forward-models/glacier-iceberg-blend`.

| Read ↑ | n | GLACIER | raw w .2 / .4 | z w .2 / .4 | ICEBERG |
|---|---|---|---|---|---|
| [M+H]+ isomer RR | 140 | .712 | .725 / .727 (+.012 ± .009 / +.015 ± .016) | .732 / .733 (+.020 ± .011 / +.021 ± .016) | .630 |
| [M+H]+ novel | 77 | .706 | .724 / .709 | .738 / .718 (+.032 ± .018 / +.011 ± .024) | .578 |
| [M+Na]+ | 26 | .455 | .485 / .557 (+.030 / +.102 ± .051) | .498 / .532 | .449 |

- **[M+H]+:** the two models mostly agree (per-molecule RR correlation .65; truth first for both 56, only GLACIER 28,
  only ICEBERG 10). A small ICEBERG share adds about +.01 to +.02 isomer RR, within 1 to 2 SE; by w .6 it is gone.
- **[M+Na]+:** about +.10 at w .4 to .5 on 26 molecules (± .05), still below the fingerprint's .669.
- **Released ICEBERG instead** (`glacier-iceberg-released-blend`, same read): [M+H]+ peaks at w .1 with .717 (+.005 ± .006)
  and is negative from w .2 (z w .2 .705, w .4 .701); novel .707 at w .1, −.016 to −.033 at w .2 to .4. Truth first only
  for released ICEBERG in 10 lists, as for the fine-tuned model, but only for GLACIER in 31 (fine-tuned: 28), per-molecule
  RR correlation .60. [M+Na]+ +.04 to +.08 at w .2 to .5. So the fine-tune is what makes the blend positive on [M+H]+:
  from about +.005 to about +.02, at a wider weight range.
- **Verdict:** they combine only slightly. About +.015 isomer RR on [M+H]+, picked in-sample, for a second forward
  model in the kernel.

### Open points of the fine-tune

- The loader is the bottleneck (GPU about 37% busy); caching featurized trees was not built.
- Not packaged for Kaggle and rule 6 unchanged; whether to swap ICEBERG's weights in rule 6 is a board question.
