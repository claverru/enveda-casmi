# Forward models: GLACIER and ICEBERG (2026-11-13)


Are GLACIER and ICEBERG ([coleygroup/ms-pred](https://github.com/coleygroup/ms-pred)) usable here with their
MassSpecGym-trained weights, as a spectrum simulator for pool structures and as a scoring channel for same-formula
candidates? CPU only, isolated environment under `outputs/experiments/forward-models/`; nothing trained, GPU not
used. Project code revision `2227ec1` plus working changes; ms-pred commit `e2fc3a9` (2026-11-02).

## Verdict

- **Update 2026-11-14: in the submission.** GLACIER fine-tuned on our spectra
  ([bet 1](../forward-model-bets.md#outcome-2026-11-14)) covers [M+H]+, [M-H]-, [M+CH2O2-H]- and [M+Cl]- (not
  [M+Na]+), and reranks the shortlist outside the matched regime: [version 3](glacier-rerank.md#version-2-fine-tuned-glacier-four-adducts),
  public .368. The coverage limit below applies to the released weights. Candidate
  [version 4](glacier-rerank.md#version-4-same-formula-pool-and-mist-2026-11-14) adds the same-formula pool union (board-like .380 →
  .391 on validation; MIST adds nothing measurable), packaged, not submitted.
- **Update 2026-11-15: ICEBERG ported to plain torch** and added as a second forward term in the open regime, [M+H]+
  only, weight half GLACIER's, unfitted ([rule 6](iceberg.md#iceberg-port-and-rule-6-2026-11-15)); packaged as the A/B of
  submission 12.
- **Both are allowed and both run.** MIT code with its training code, open weights trained on MassSpecGym only (MIT,
  no NIST). The NIST weights are given only by email against a NIST licence; we did not request them.
- **GLACIER separates isomers far better than the encoder's fingerprint on novel molecules.** On 300 fold-0 validation
  molecules with about 30 mined same-formula candidates each, the truth's reciprocal rank is .649 against .519 for
  the fingerprint cosine, and .645 against .383 on novel molecules. On molecules GLACIER never trained on, novel: .610
  against .458 (+.152 ± .049). On relatives it adds nothing alone (.653 against .664).
- **It is complementary to the fingerprint.** Per-molecule correlation of the two reciprocal ranks is .36; the truth is
  first for 51% (GLACIER), 38% (fingerprint), 61% (either).
- **Use GLACIER, not ICEBERG, for [M+H]+.** Same isomer rank on the same molecules and energies (.661 against .657),
  more realistic spectra (entropy similarity .50 against .45), 8.7 times faster.
- **Update 2026-11-19: ICEBERG's intensity network fine-tuned on our spectra** (generator kept,
  [section](iceberg.md#iceberg-intensity-fine-tune-2026-11-19)): truth realism up (`enveda-180` entropy .496 → .623), [M+H]+
  isomer rank only .607 → .630, 8.3 points below fine-tuned GLACIER; [M+Na]+ still below the fingerprint. Not packaged.
- **Coverage is the limit: [M+H]+ only for GLACIER.** ICEBERG `msg_all` adds [M+Na]+, where it failed here (.362
  against .618 for the fingerprint, 25 molecules). Nothing covers negative mode or the other adducts. [M+H]+ is 56% of
  the validation spectra and 84% of the validation molecules with candidates have one.
- **1M pool structures at 5 energies** is about 14 h on 8 CPU processes, or an estimated 2 h on the 3090.

## 1. Licences and weights

Read from the sources on 2026-11-13.

| Item | Source | Finding |
|---|---|---|
| Code | [LICENSE](https://github.com/coleygroup/ms-pred/blob/main/LICENSE) at commit `e2fc3a9`; `pyproject.toml` `license = MIT` | MIT, © 2023 Samuel Goldman |
| Training code | `run_scripts/glacier/`, `run_scripts/iceberg/msg_all/`, `run_scripts/iceberg/msg_simulation/`, `configs/glacier/`, `configs/iceberg/msg_*` | In the repository, so the weights come with the code that trained them |
| GLACIER weights | [Dropbox folder](https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&st=ej5jyzdp&dl=0) linked from the README; `best.ckpt` 181.6 MB, SHA-256 `59c8d1d7…65dd2a`, epoch 23, 15.1M parameters | Checkpoint metadata: adducts [M+H]+; instruments Orbitrap, QTOF; config `configs/glacier/msg_simulation/joint_train_msg_simulation.yaml` (not in the repository at this commit; `configs/glacier/joint_train_msg.yaml` is the current one, same adduct and dataset) |
| ICEBERG 2.1 `msg_all` | [Dropbox folder](https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61&st=dcl9pbyp&dl=0); `gen/best.ckpt` 41.6 MB (`2752e31f…`), `inten_contr/best.ckpt` 40.6 MB (`b0d87dea…`) | Adducts [M+H]+, [M+Na]+; instruments Orbitrap, QTOF |
| ICEBERG 2.1 `msg_simulation` | [Dropbox folder](https://www.dropbox.com/scl/fo/mcj0ngdvuj2xkhr983frb/ABGLrS8ZCeyYUWhzRfxPtRg?rlkey=rccvo52cehh75ma1yy8jji46t&st=4e3b946v&dl=0); `gen` `957d9eae…`, `inten_contr` `0a9479b4…` | Adducts [M+H]+ |
| Weight licence | README | No separate terms; the README calls them "open-source MassSpecGym-trained weights". Public download, no sign-up |
| NIST weights | README | NIST'20/'23 weights only by email with proof of a NIST licence. Banned for us; not requested |
| Training data | [MassSpecGym 1.5](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) (revision `018a954`, 2026-10-26), licence MIT on the card | 231,104 spectra: [M+H]+ 195,237, [M+Na]+ 35,867; no negative mode. `msg_simulation` is the `simulation_challenge` rows with a known energy: 119,029 spectra, 16,974 molecules, all [M+H]+, Orbitrap 81,323 and QTOF 37,706 |
| Other inputs to training | `run_scripts/iceberg/msg_all/04_impute_missing_collision_energies.py`, MAGMa code in `src/ms_pred/magma` | `msg_all` fills missing energies with an ICEBERG model trained on the known-energy subset; fragment labels come from the MAGMa heuristic. No outside model or NIST data |
| Dependencies | installed metadata | torch 2.6.0 (BSD-3), DGL 2.5.0 (Apache-2.0), torch-scatter, torch-sparse, torch-geometric, LinSATNet (MIT), pygmtools (Mulan PSL v2, OSI), msbuddy (Apache-2.0), RDKit 2025.03 (BSD-3) |

## 2. Installation

Everything is in `outputs/experiments/forward-models/` (git-ignored): `ms-pred/` (clone), `env/` (venv, Python 3.12,
2.1 GB), `weights/` (660 MB with the archives), `massspecgym/` (the 1.5 table and `labels.parquet` without peaks),
`validation-300/` (the probe).

- `uv sync --extra cpu` in the clone fails: the DGL wheel index `data.dgl.ai` did not answer from this machine, and
  uv resolves all three accelerator extras.
- Working route: `uv venv --python 3.12 env`, then `uv pip install` of `torch==2.6.0+cpu`, `torchvision==0.21.0+cpu`
  (index `download.pytorch.org/whl/cpu`), `torch-scatter`, `torch-sparse` (`-f
  https://data.pyg.org/whl/torch-2.6.0+cpu.html`), the DGL wheel from the bucket behind the index
  (`https://dgl-data.s3.amazonaws.com/wheels/torch-2.6/dgl-2.5.0-cp312-cp312-manylinux1_x86_64.whl`), the rest of
  `pyproject.toml`'s dependencies, `polars`, `pydantic-settings`, and `uv pip install --no-deps -e ms-pred`.
- The ICEBERG checkpoints hold a `pathlib.PosixPath`, so torch 2.6 needs
  `torch.serialization.add_safe_globals([pathlib.PosixPath])` before loading.
- **Kaggle.** The image has torch 2.11; DGL has no wheel for it. GLACIER is now ported to plain torch ([port](#port-to-the-project-environment)); originally its network was plain torch and used DGL only in
  featurization; ICEBERG's networks are DGL graph layers, and ICEBERG is now ported too
  ([rule 6](iceberg.md#iceberg-port-and-rule-6-2026-11-15)); both run in the project environment.

## 3. Adducts, instruments and collision energy

| | GLACIER | ICEBERG `msg_all` | ICEBERG `msg_simulation` |
|---|---|---|---|
| Adducts (checkpoint metadata; others raise `UntrainedAdductError`) | [M+H]+ | [M+H]+, [M+Na]+ | [M+H]+ |
| Negative mode | no | no | no |
| Instruments | Orbitrap, QTOF | Orbitrap, QTOF | Orbitrap, QTOF |
| Collision energy | required number | required number | required number |

- **Energy is an input, in MassSpecGym's raw `collision_energy` values** (no unit normalisation; most rows 10-60).
  Our `energy` column (mean of `collision_energy_ev`) is on the same scale. A missing energy is not supported by these
  weights (every training row had one), so rows without it are scored against the predictions at all grid energies
  merged.
- **Ours:** 67% of the [M+H]+ validation spectra in the sample have an energy; none of the `gnps` ones do.
- **Limits of the featurizer:** at most 100 heavy atoms, one component, the repository's element list.
- **Instrument setting:** Orbitrap for every row here. QTOF at two energies ranks slightly worse overall (.622
  against .644) and better on the 9 timsTOF molecules (.620 against .537); too few to decide. Pass the row's
  instrument class when it is known.

## 4. Speed

Measured with `predict_forward_spectra.py`, one single-thread process per worker, `nice 19`, 0.8 GB per process,
candidates of mean 25 heavy atoms.

| | GLACIER | ICEBERG `msg_all` |
|---|---|---|
| Run | 46,015 spectra, 8 processes, 471 s | 7,660 spectra, 7 processes, 762 s |
| CPU time per spectrum ↓ | .080 s | .70 s |
| Featurization per structure (once for all energies) | .009 s | inside the model |
| Per structure at 5 energies, one core ↓ | .41 s | 3.5 s |
| GPU per spectrum, authors' A5000 [web, not measured here] ↓ | 1.3 ms | 10.8 ms |

- GLACIER's forward pass is the CPU cost (.062 s a spectrum at batch 16), not the featurization. On a GPU the
  featurization (.009 s a structure) is the part to parallelise, which the script's `--device cuda` path does with
  loader workers.
- Our CPU ratio between the two models (8.7) matches the authors' GPU ratio (8.3), so their GPU numbers are a fair
  guide for the 3090.

### Port on the 3090 (2026-11-14)

Profiled on the fine-tuned model, 2,000–2,500 validation candidates × 4–6 conditions, batch 64. Before the change the
port did 230–330 spectra/s and GPU use sat near 20%:
- **Fragment deduplication (`patterns`):** `torch.unique(dim=0)` over rows of 90 longs took 70% of GPU time at
  batch 64 and 85% at 256, which made larger batches slower per spectrum. `unique_rows` packs each row into 63-bit
  words and runs stable sorts on them, giving the same rows in the same order. The stage drops from 187 to 23 ms
  per batch of 64 (1,090 to 104 at 256), with fragments identical.
- **Pipeline:** featurization, padding and collation run in `DataLoader` workers (fork, prefetch 4) that overlap
  the GPU (`predicted_batches`). This replaces a freshly spawned process pool per chunk, with the GPU waiting while
  features were built. The output is bitwise identical at the same batch size; 8 workers keep a batch-64 GPU fed
  (under 1 s of waiting in 25 s).
- **Intensity model in bf16 autocast** (CUDA only; the breakpoints and fragments stay in fp32, as in the
  fine-tune): spectrum cosine against fp32 is 1.0000 on average and .9998 at the 1st percentile.
- **LinSAT:** `torch.where` replaces two data-dependent Python branches, removing GPU→CPU syncs without
  changing any values.
- **Result:** 850–900 spectra/s once warm. The first pass over new tensor shapes runs at about half speed, from
  per-shape GPU caching, so it amortizes on long runs. Bet 4's same-formula run went from 102 to 566
  structure-condition pairs a second (two energies each).
- **Untried:** larger batches don't help (batch 128 and 256 at 850 and 700/s).

Second round, the same day, after bet 3's last shard was killed for lack of RAM. The heaviest molecules' float32
`edge_input` batches (about 260 MB each), 48 of them in flight from 12 workers with prefetch 4, filled the 39 GB:
- **`edge_input` stays int8** until the encoder's linear layer, and the loader prefetches 2 batches from 8 workers.
  Peak added RAM on the 2,500 heaviest validation candidates is now 8.5 GB.
- **GPU→CPU syncs per batch, from about 15 to 2:**
  - breakpoint top-k with a fixed k of `TREE_DEPTH` and a scatter;
  - `padded` with a given length and index arithmetic instead of mask assignment;
  - `repeat_interleave` with `output_size`;
  - fragment deduplication with one selection, using 56-bit words built from packed bytes.

  Each stage gives the same values as before on small, middle and the largest molecules.
- **One loader per rerank run:** `forward_rerank.CHUNK` is now 65,536 structures, up from 4,096.
- **Result:** warm `predict` keeps the GPU 88% busy (35 ms per batch of 64 mid-sized molecules). End to end, the
  heaviest molecules run at 730 spectra/s, with 80% of the wall time in `predict`.

## 5. Realism and the isomer test

**Sample.** 300 fold-0 validation molecules (seed 0) of the 1,519 that have mined candidates, a baseline
`fingerprint_rr` and an [M+H]+ spectrum (1,803 have candidates). 2,169 [M+H]+ spectra (median 2 a molecule), 9,203
structures: the truth plus on average 29.7 candidates from `rank-negatives-validation-2048`, the same lists as the
baseline `rank-baseline-encoder-screen-512-gems-3p`. The baseline on this sample is .519 all, .383 novel (full set
.518, .393).

**Method.** GLACIER at energies 10, 20, 30, 40, 60, Orbitrap; peaks of equal m/z summed, top 100. Each real
spectrum is compared with a candidate's prediction at the grid energy nearest its own (all energies merged when it has
none), by entropy similarity with entropy weighting and by cosine, 0.01 Da. Similarities are averaged over the
molecule's spectra and the truth is ranked, ties against it.

**Leakage.** 160 of the 300 molecules are in MassSpecGym's training fold (106 in the simulation subset GLACIER trained
on), 22 in its validation or test fold, 118 absent. Membership by the raw InChIKey first blocks and our metric key.
Rows "not in MassSpecGym training" are the honest ones; a test molecule outside train.parquet is in that position.

### GLACIER against the fingerprint cosine

| Molecules | n | Fingerprint cosine ↑ | GLACIER entropy ↑ | GLACIER cosine ↑ |
|---|---|---|---|---|
| All | 300 | .519 | **.649** | .571 |
| Novel (nearest training Tanimoto < .7) | 155 | .383 | **.645** | .580 |
| Relative | 145 | **.664** | .653 | .562 |
| Not in MassSpecGym training | 140 | .588 | **.651** | .584 |
| Not in MassSpecGym training, novel | 77 | .458 | **.610** | .546 |
| Not in MassSpecGym training, relative | 63 | **.748** | .701 | .629 |
| In MassSpecGym training, novel (leaked to GLACIER) | 78 | .309 | .679 | .613 |

- Paired difference, GLACIER entropy minus fingerprint: all +.130 ± .025, novel +.262 ± .033, not in training +.063
  ± .033, not in training and novel +.152 ± .049.
- Truth ranked first: 51% against 38%; either 61%. Correlation of the two reciprocal ranks .36.
- **Entropy similarity beats cosine** by .06 to .08 everywhere. Removing the precursor region or merging all
  energies changes the rank by at most .03 either way (all: .640 and .647).
- **Two energies are nearly enough:** grid 20, 40 gives .644 all, .647 novel.

### Realism: the truth's predicted spectrum against the real one

| Molecules | n | Entropy similarity, truth ↑ | Cosine, truth ↑ | Entropy, other candidates | Cosine, other candidates |
|---|---|---|---|---|---|
| All | 300 | .494 | .573 | .216 | .219 |
| In the simulation training subset | 106 | .588 | .691 | .272 | .299 |
| Not in MassSpecGym training | 140 | .469 | .544 | .188 | .181 |
| Not in MassSpecGym training, novel | 77 | .454 | .537 | .183 | .173 |
| `enveda-np-examples` (timsTOF) | 9 | .543 | .600 | | |
| `riken` | 41 | .408 | .509 | | |

- On unseen molecules the cosine is .54, close to the authors' .58 on MassSpecGym [web]. The truth scores 2.5 times a
  same-formula candidate. Memorised molecules score .69.
- Without the precursor region: entropy .475, cosine .564 (all), so the match is in the fragments.

### ICEBERG `msg_all`

100 of the 300 molecules (seed 0), energies 20 and 40, Orbitrap; GLACIER re-read on the same molecules and energies.

| | n | Fingerprint cosine ↑ | ICEBERG entropy ↑ | GLACIER entropy ↑ | ICEBERG truth entropy / cosine ↑ | GLACIER truth entropy / cosine ↑ |
|---|---|---|---|---|---|---|
| [M+H]+, all | 100 | .551 | .657 | .661 | .453 / .539 | .502 / .558 |
| [M+H]+, novel | 53 | .386 | .643 | .649 | .444 / .541 | .498 / .548 |
| [M+H]+, not in MassSpecGym training | 47 | .672 | .677 | .710 | .457 / .519 | .506 / .570 |
| [M+Na]+, all | 25 | .618 | .362 | not supported | .277 / .449 | |

- [M+H]+: no difference in rank (GLACIER minus ICEBERG +.004 ± .034).
- [M+Na]+: the truth's entropy similarity is .28 against .20 for other candidates, and the rank is below the
  fingerprint's. 25 molecules, but the direction is clear: do not use it for sodium adducts.

## 6. Simulating 1M pool structures

- **Model:** GLACIER, [M+H]+ only. Pool structures of at most 100 heavy atoms.
- **Cost:** .009 s featurization a structure plus .080 CPU-s a spectrum.

| Plan | Spectra | 8 CPU processes | 3090 [est. from 1.3 ms a spectrum] |
|---|---|---|---|
| 1M structures × 2 energies | 2M | 5.9 h | 0.7 h |
| 1M structures × 5 energies | 5M | 14 h | 1.8 h |

- **CPU scaling** beyond 8 processes is not measured; 0.8 GB a process, so 24 processes need 19 GB.
- **Command:** `predict_forward_spectra.py --model glacier --checkpoint weights/glacier-msg/best.ckpt --input
  rows.parquet --output dir` with `smiles`, `adduct`, `energy` columns; shard the input to bound a restart's loss
  (one process holds all outputs until the end). Output 800 bytes a spectrum: 4 GB for 5M.
- **Energies:** draw them from the real [M+H]+ distribution (10, 20, 30, 40, 60 cover most rows).
- **Leakage rule** (unchanged from [simulated spectra refinements](../simulated-spectra-refinements.md#5-iceberg-and-glacier)):
  simulate pool structures only. A validation read of the scoring channel must use molecules outside MassSpecGym's
  training fold: half of our validation molecules are in it.
- **Gap:** only [M+H]+. A candidate scorer trained on these simulations sees no sodium, ammonium or negative-mode
  spectra; those stay with the fitted fragment simulator.

## Port to the project environment

2026-11-13 night, for the submission rerank and GPU spectrum generation. `src/enveda_casmi/glacier/` is GLACIER's
inference path in plain torch (MIT notices of ms-pred, Graphormer and LinSATNet in its `LICENSE`): no DGL,
torch-scatter, LinSATNet, pygmtools, einops or pandas. The random-walk positional encoding is a dense matrix power,
LinSAT is its single-constraint case with one iteration, and module names follow ms-pred so the checkpoint's state
dict loads strictly. `scripts/tools/build_glacier_dataset.py` writes the slim weights (`glacier.pt`, 60 MB).

- **Call:** `Glacier.load(path, device)`, then `predict_spectra(model, smiles, energies, instrument, batch,
  device, workers)` on `canonical_smiles` output: rows × 100 peaks in the prepared-spectra layout, [M+H]+ only.
- **Same environment (torch 2.6, RDKit 2025.03):** bit-identical to ms-pred at every stage (features,
  embeddings, breakpoints, fragments, final peaks; largest difference 0) on the three most divergent molecules below.
- **Project environment (torch 2.11, RDKit 2026.03) against the original run** on the 300-molecule sample
  (`compare_glacier_port.py`, 46,015 spectra): features identical, embeddings within 2e-6, but GLACIER's discrete
  breakpoint top-k flips near-ties, so 62.5% of spectra have the same peaks (m/z difference 0 on those); entropy
  similarity port against original .997 on average, 1st percentile .962, minimum .744.
- **Isomer test unchanged:** truth reciprocal rank .656 all, .653 novel with the port's spectra against .649 and
  .645 with the original's.
- **CPU speed:** 46,015 spectra in 21 min at 4 threads, batch 16.


## Scripts

| Script | Environment | Role |
|---|---|---|
| `scripts/adhoc/predict_forward_spectra.py` | isolated (`outputs/experiments/forward-models/env/bin/python`) | SMILES, adduct, energy → `mzs.npy`, `intensities.npy` (rows × 100), `rows.parquet` |
| `scripts/adhoc/probe_forward_model_export.py` | project | validation sample, its spectra and candidates |
| `scripts/adhoc/probe_forward_model_isomers.py` | isolated | similarities, reciprocal ranks, MassSpecGym folds |
| `scripts/adhoc/compare_glacier_port.py` | project | the port against `predict_forward_spectra.py` output |
| `scripts/adhoc/compare_iceberg_port.py` | isolated (reference) and either (port) | the ICEBERG port against ms-pred with DGL |
| `scripts/adhoc/probe_forward_rerank.py` | project, levers code copy | fused rerank of the submission shortlist |
| `scripts/adhoc/probe_formula_wide_rerank.py` | project, levers code copy | fused rerank of the shortlist plus the same-formula pool candidates |
| `scripts/adhoc/probe_bet4_mist_rerank.py` | project, levers code copy plus `enveda_casmi.mist` | version 3 refit with the same-formula pool and MIST cosines |
| `scripts/tools/build_glacier_dataset.py` | project | the GLACIER folder and Kaggle dataset for `predict.py --glacier` |
| `scripts/adhoc/build_iceberg_finetune_data.py` | project | the ICEBERG intensity fine-tune set in ms-pred's layout |
| `scripts/adhoc/finetune_iceberg_inten.py` | `env-cuda` with `PYTHONPATH=src` | generator DAGs, intensity fine-tune, export for the port |
| `scripts/adhoc/read_iceberg_finetune.py` | project | isomer and realism reads of an `iceberg.pt` |

Outputs: `outputs/experiments/forward-models/validation-300/` (`glacier-isomers`, `glacier-two-energy-isomers`,
`glacier-qtof-isomers`, `iceberg-isomers`, `iceberg-sodium-isomers`, each with `molecules.parquet`).

## Not done

- No T4 timing of the port.
- Instrument setting per row, and energies for rows without one, are not tuned.
