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

## Natural-product bottleneck and what could fix it (2026-12-02)

Diagnostic on the 5-pack inner-fold-0 undocumented novel class-2 slice (`clean-ranker-pack{0..4}.parquet`, `n=305` COCONUT, `1,595` `enveda-180`, `404` `other`), all fold-0 novel non-MSG condition pairs (`49,664`), external benchmarks (`bench-ext`, `bench-multims2`), and CPU counterfactuals on `glacier-fold0-fixed`, `glacier-released`, and `iceberg-gen/inten` (`scratch/diag_np_{glacier,confounders,part34,finish}.py`, `diag_training_and_magma.py`).

### 1. Real bottleneck vs measurement artifact, and ranker consumption

- **Partial metric artifact, 100% real NP cliff `[measured]`:** `outputs/training/logs/class2_glacier_check.py:15-45` computes linear cosine on one `raw_slot` spectrum against 32 unmerged predicted peaks (`16@20 + 16@40`, median `10/16` duplicates across energies), deflating absolute fit by `.07–.12` across all groups (`COCONUT wrong .304→.375 match_cos / .332 ent`; `right .436→.517 / .435`; `enveda-180 .627→.748 / .676`). On condition-merged `match_mz` (what the ranker sees), COCONUT still trails `enveda-180` by **−.292 entropy** (`.380` vs `.672`; `other .632`), top-25 same-formula MRR is **`.565`** (median truth−best-isomer margin `−.003`) vs **`.912`** (`+.130`), ranker-wrong preference is **`45.2%`** (`47.6%` match_cos), and **`56.2%`** of top-16 predicted peaks are absent from the query (`vs 18.8%` `enveda-180`).
- **Ranker consumption `[read/measured]`:** `clean-ranker` and `clean-ts-k40` run with `energy_bands=false, match_statistics=false, peak_frequency=false` (`runs/clean-ranker/options.json:51,100`), reading only per-peak `[hit, hit*match_height]` (`crossencoder/matching.py:97-111`) on `PREDICTED_EACH=16` peaks at `(20, 40)` eV (`store.py:38-39`), discarding ranks 17–100 and energy-band separation (`band_ent` lifts right COCONUT preference `.659→.698`).
- **Ruled out `[measured]`:** missing predictions (`0.0%`), mass calibration/tolerance (`0.005–0.050 Da` / `20 ppm` moves COCONUT cosine only `.429–.493`; median `pred−query` residual `0.000 mDa`, p90 `2.69 mDa`), precursor dominance (dropping `±1 Da` changes COCONUT pref `.574→.567`), and nearest-train Tanimoto alone (COCONUT median `nearest=.571` > `other .562`, yet at identical `nearest ∈ [.50,.65)` COCONUT trails `other` `.365` vs `.591` and `enveda-180 .642`).

### 2. Quantified causes of GLACIER's NP collapse

| Cause | Measured local evidence | Scope / impact |
|---|---|---|
| **Linear L2 cosine loss + top-16 cap** | `glacier/training.py:152-186` fits linear max-norm targets (`median=.0027`, `86.8% < .05`, base peak weighted 400:1 over 5% fragments `[inferred]`) with hard `.01 Da` bins missing `7.5–10.2%` of COCONUT peaks `[measured]`. Released `glacier-msg` (`misc_utils.py:2210`) & `ICE-FT` (`iceberg-generator-finetune.md:100`) trained on **sqrt** targets `[read]`. Top-16 truncation drops explained intensity `mEx100→mEx16`: `[M+H]+` COCONUT `.585→.409`, glycosides `.582→.343` (pref `76.7%→60.0%`), `MW≥600` `.579→.391` `[measured]`. At `k=100`, taking `sqrt` (`γ=.5`) lifts fold-0 wrong COCONUT pref **`61.5%→73.1%`** (`n=52`; `62.9%→80.0%` on 5-adduct `n=35`), vs only `47.2%→48.3%` at `k=16` (`n=176`), while hurting `enveda-180` (`57.7%→53.8%`) and easy rivals (`reframe 89.9%→83.1%`) because linear-trained minor peaks are noisy `[measured]`. | Largest fixable driver of NP isomer separation. |
| **Synthetic dominance & `QTOF` token poisoning** | Fold-0 trains on `143,887` `enveda-180` structures (`656k` rows = `48.5%` of pass, 100% timsTOF, `0%` glycosides, p90 `377 Da`) vs `19,398` COCONUT structures (`9.0%` structures, `21.5%` pass, `1.2%` timsTOF, p90 `721 Da`; `glacier-fold0-fixed/data.json:34-64`) `[measured]`. **`85.4%` of `QTOF` rows (`656k/768k`) are `enveda-180` vs `0%` of `Orbitrap` (`551k`) `[measured]`**. On controlled `[M+H]+`, MW 250–450, no-sugar, known-CE, `nearest .45–.71`, `QTOF` drops COCONUT `.491→.396` (`−.095`) and `other .655→.495` (`−.160`) while `enveda-180` sits at `.690` `[measured]`. Counterfactual on real Bruker timsTOF NPs (`reframe-timstof`, `n=89`): **swapping `QTOF→Orbitrap` raises entropy `.507→.548` (`+.041`)** (and pref `86.2%→93.1%` on `n=29`), while `enveda-180` drops `.687→.630` `[measured]`. | Directly hits 100% timsTOF board test. |
| **Breakpoint ceiling (`TREE_DEPTH=3`), non-`[M+H]+`, complex NPs** | Oracle breakpoint recall `bpRec` is `.931` on `enveda-180` (`.913` `bench-multims2`, `.833` `bench-ext`) vs **`.646`** on fold-0 COCONUT (`.606` non-precursor): 35% of NP intensity is outside GLACIER's predicted fragments `[measured]`. `6.9%` of COCONUT spectra lack a MAGMa tree (`vs 0.1%` `enveda-180`) and `40.5%` of unique MAGMa masks saturate `TREE_DEPTH=3` (`glacier/model.py:29`) `[measured]`. Collapse concentrates in `[M+Na]+` (`ent=.276`, `bpNoP=.306`), `[M+NH4]+` (`ent=.296`, `bpRec=.409`), `[M+K]+` (`.121`), `Unknown` instrument (`.185`), `≥6` fused-ring atoms (`.302`), and glycosides (shared sugar neutral loss gives high rival fit `.313` vs `.279`) `[measured]`. | Sets hard ceiling on non-`[M+H]+` & polycyclic NPs. |
| **Collision-energy mismatch** | `visible-test` has `30%` spectra `>50 eV` (60 eV), `bench-multims2` `33%`, `bench-ext` `39%`, yet the store predicts only `(20, 40)` eV (`store.py:38`) `[measured/read]`. On `bench-multims2` 60 eV spectra (`n=43`), own-CE jumps entropy **`.327→.447` (`+.120`)** (all raw specs `.445→.507`) `[measured]`. On missing-CE COCONUT (`60%` of holdout, `n=50`), `NaN` energy token (`.384 / 74.0%`) and `(20,40,60)` (`76.0%`) beat `(20,40)` (`.377 / 70.0%`) `[measured]`. | High impact on 60 eV timsTOF & missing-CE spectra. |

### 3. Public notebooks and literature

- **Why public `exp355` (`+.003` on `.511→.514`) worked `[read]`:** `adityaraj0612/casmi26-exp355-0511-icegl-only` cell 29 (guarded in `kozykappa/casmi26-0-514-exp355-ice-gl-guarded-h1n1` cell 29) scored the **final top-25** (including newly inserted VT virtual NPs & P5 tail unseen by the frozen base) with released ICEBERG 2.1 + GLACIER using **own CE (5 eV buckets, 20/40/60 when missing)**, **top-256 peaks**, **entropy-weighted entropy similarity**, and within-formula z-score fusion (`0.5*z(ICE)+0.5*z(GL)`). On `goodpjw2008/enveda-casmi-parent-spectra-ice-gl-lb-0-513` cell 1 (already holding `vtpid` parent spectra), the exact same block gave `+.000` unlocked / `+.001` locked — confirming it recovered own-CE + full-peak + ensemble scoring on new isomers, not a superior NP forward model.
- **Explicit NP cleavage rules `[read/measured]`:** `taeyangg4/casmi26-fr3to25-clean/fragfeat.py` adds deterministic 1-/2-bond cleavage features (`0.005 Da`, 11 adducts, `+.001–.002` LB); `samarthmishra208/casmi26-41b-nlc-rank1` cells 0, 37 score labile-bond neutral losses (`NLC`, resolving e.g. 21 mDa hexose vs caffeoyl). On our 5-pack inner-0 COCONUT (`n=503`), a minimal 11-motif NLC rule disagrees on `11.1%` of pairs and wins **`71.4%`** (only `5.1%` coverage on ranker-wrong pairs) `[measured]`.
- **Literature `[read]`:** GLACIER (Wang et al., arXiv:2606.29161, NeurIPS 2026; `ms-pred/configs/glacier/joint_contr_finetune_msg.yaml`) pairs **sqrt** joint training with **entropy-similarity Sinkhorn contrastive fine-tuning** (`contr_loss_fn=entropy`, `sk_tau=0.05`). ICEBERG 2.1 (Goldman et al., bioRxiv 2025) uses iterative bond-breaking DAGs on sqrt top-50 peaks; on our unseen ranker-wrong COCONUT (`n=35`), sqrt-trained `ICE-FT` beats `GL-FIX` on non-`[M+H]+` (**`66.7%` vs `52.4%`**) and lifts the 50/50 blend **`62.9%→71.4%`** (`bench-ext`: `91.7%` vs `83.3%`; `bench-multims2` blend `95.8%`) `[measured]`. FraGNNet (Young et al., 2024) shows depth `d=3→4` cuts out-of-support peaks on glycosides/complex NPs; MARASON (Wang et al., arXiv:2502.17874) transfers fragmentation from retrieved reference analogues via graph matching; SCARF (Goldman et al., arXiv:2303.06470) avoids graph cuts via subformula prefix trees (weaker on regioisomers); CFM-ID 4.0 (Wang et al., Anal. Chem. 2021) rules gave `.000/−.018` LB (`2026-11-19-public-forward-models.md:63`).

### 4. Top 3 concrete changes

1. **Sqrt-intensity + soft-bin/entropy loss + clean `QTOF`/`enveda-180` conditioning (+ hard-isomer entropy Sinkhorn stage) in GLACIER:**
   - *Cause & evidence:* Fixes linear-cosine minor-peak starvation (`.615→.731` / `.629→.800` at `k=100, γ=.5` on ranker-wrong COCONUT `[measured]`), hard-bin boundary misses (`7.5–10.2%`), and `enveda-180` `QTOF` poisoning (`+.041` entropy on `reframe-timstof` when scored as `Orbitrap` `[measured]`).
   - *Differs from prior failures:* Every prior GLACIER fine-tune (`glacier-roles`, `fragsched`, `glacier-fold0-fixed`, `--np-weight`, `WiSE-FT`) kept **linear cosine + hard bins + `enveda-180`-dominated `QTOF`** `[read]`; prior contrastive bet 1b (`closed-ideas.md:36`) used linear cosine on easy pool decoys (`81%` top-1 at step 200) with a frozen decoder, whereas stage 2 here uses **entropy Sinkhorn** (`joint_model.py:735-785`) on **hard** ranker/Bernoulli COCONUT isomers.
   - *First check & go/no-go:* (i) CPU (2 min): read `glacier-fold0-fixed` on `GlacierOODEvaluator` with `instrument="Orbitrap"` on `reframe` + `k=100, sqrt`; (ii) 1-pass fold-0 GPU arm (~1.5 h) with `sqrt(target_heights)`, smoothed `0.01 Da` binning (or differentiable entropy loss), and a separate `enveda-180` instrument embedding. **Go:** `ood/strict/ext_np ≥ +.015`, `reframe_timstof ≥ +.010`, and inner-0 COCONUT MRR `≥ +.025` over `.565` with `[M-H]-` and `e180` non-regressing.
2. **Pass-2 (`clean-ts-k40` top-K) high-budget own-CE forward view + explicit match summaries:**
   - *Cause & evidence:* Recovers the `32–41%` explained intensity lost to `PREDICTED_EACH=16` (`+16.7` pts glycosides, `+3.8` pts wrong COCONUT), `+.120` entropy on 60 eV spectra (`30%` of `visible-test`), missing-CE `NaN`/`(20,40,60)` gain (`+4–6` pts), and `band_ent`/summary scalars missing when `match_statistics=false, energy_bands=false` `[measured]`.
   - *Differs from prior failures:* Scoping own-CE + top-64/100 peaks + `(entropy, sqrt_entropy, band_ent, m_expl, p_match, s_abs)` strictly to **pass 2 (`K=25–40`)** avoids rebuilding depth-100 stores (unlike held `sub 36`, `untried-ideas.md:105`) and learns weights inside the ranker rather than heuristic inference reranks (`closed-ideas.md:9`).
   - *First check & go/no-go:* CPU (~15 min): score inner-0 undocumented COCONUT top-25 `clean-ts-k40` lists with `k=100` own-CE/`(20,40,60)`/`NaN` match stats and fit a 5-fold OOF residual. **Go:** inner-0 COCONUT class-2 MRR@25 `≥ +.015` (top-1 `≥ +2.0` pts) and `enveda-180 ≥ .000`.
3. **ICEBERG-distilled GLACIER (sqrt targets on unseen COCONUT/LOTUS across all adducts) + pass-2 deterministic `NLC`/1–2-bond cleavage features:**
   - *Cause & evidence:* Targets the `35%` (`55–69%` on `[M+Na]+`/`[M+NH4]+`) breakpoint ceiling and `19k` NP structure scarcity (`9%` of GLACIER training structures) by transferring `ICE-FT`'s iterative-DAG / sqrt-trained predictions (`+14.3` pts over `GL-FIX` on non-`[M+H]+` wrong COCONUT, `+8.5` pts 50/50 blend `[measured]`) without inference-time ICEBERG stores, paired with zero-GPU pass-2 `NLC` (`71.4%` precision when disagreeing) and 1–2-bond cleavage counts.
   - *Differs from prior failures:* Inference-only ICEBERG lost on the one-model ranker (`sub 49/54/55: −.011 to −.022`, `closed-ideas.md:9`) and `fold0-iceberg-e4` (`sub 46`) was trained on leaked truths with an expensive full-depth store; distillation keeps GLACIER's fast single-stage inference while expanding NP scaffold coverage 5–10× on unseen COCONUT/LOTUS structures.
   - *First check & go/no-go:* CPU (~3 min): run `ICE-FT` + `NLC` + 1-bond cuts on all `126` 5-pack ranker-wrong COCONUT pairs (unseen by `ICE-FT`). **Go:** `GL-FIX + ICE-FT + NLC` beats `GL-FIX(k=100, γ=.5)` alone by `≥ +4.0` pts preference before generating 100k–200k ICEBERG distillation targets.

### What this implies for our pipeline

Do **not** launch another generic linear-cosine GLACIER reweight/schedule tweak or inference-only ICEBERG rerank. Sequence the work as: **(1)** retrain GLACIER with `sqrt`/soft-bin (or entropy) loss and a separate `enveda-180` instrument token so `QTOF` stops corrupting timsTOF NPs (followed by hard-isomer entropy Sinkhorn if stage 1 clears its gate), **(2)** feed `clean-ts-k40` pass 2 (`K=25–40`) top-64/100 own-CE/`(20,40,60)`/`NaN` predictions plus explicit match & `NLC`/cleavage summaries rather than `16@20+16@40` hits alone, and **(3)** only after checking `ICE-FT` complementarity over the `k=100` sqrt-trained GLACIER, distill `ICE-FT` over unseen COCONUT/LOTUS structures (especially `[M+Na]+`/`[M+NH4]+`/`[M-H]-`) into GLACIER.

## Fold-0 sqrt retrain: why it did not help (2026-12-02)

Postmortem of `glacier-fold0-sqrt` (`glacier/training.py:155-203`, `scripts/adhoc/finetune_glacier.py:215-226`, results in [GLACIER fine-tune](../../../validation/runs/glacier-finetune.md#fold-0-sqrt-retrain-2026-12-02-no-go)), audited on CPU against `glacier-fold0-fixed`, `glacier-fold0-sqrt/checkpoints/step-42281.ckpt` (1.0 pass), and released `glacier-msg` (`outputs/experiments/forward-models/weights/glacier-port/glacier-released.pt`) across `metrics.csv`, `reads-sqrt-gate/*.json`, `part34.py` fold-0 slices (`fixed.txt`/`sqrt.txt`), all `95` strict `reframe-timstof` cases (`84` `[M+H]+`), `bench-multims2`, `massbank-2026-np`, `casmi2022`, and fold-0 `enveda-np-examples` (scripts `audit_curves_and_data.py`, `audit_curves_tokens.py`, `audit_paired_and_qtof.py`, `audit_reframe_physics.py`).

**Final recommendation:** **Stop retraining GLACIER** — keep the current `glacier-fold{0..4}-fixed` weights and capture the `+.014`–`+.022` `100@20,40,60` (linear + sqrt) gain via zero-extra-token match-summary scalars in the one-pass ranker, rather than retraining GLACIER or streaming 300 raw peak tokens.

### 1. Why sqrt training did not reproduce the post-hoc sqrt gain

- **Training curves and 1.5-pass length — converged cleanly, not undertrained `[measured]`:**
  Comparing `glacier-fold0-fixed/metrics/metrics.csv` and `cooldown/step-42281-0.5/metrics/metrics.csv` against `glacier-fold0-sqrt` at identical steps (`batch 32`, `lr 1e-4`, `frag_lr 1e-4`, `42,281` steps/pass, `21,140` cooldown steps):

  | Window (steps) | `fixed` `train/cosine` | `sqrt` `train/cosine` | Δ (`sqrt − fixed`) | `fixed` `train/frag` | `sqrt` `train/frag` |
  |---|---:|---:|---:|---:|---:|
  | Pass 1 `0..1k` | `0.5127` | `0.5003` | `−0.0124` | `3.5874` | `3.5820` |
  | Pass 1 `1k..5k` | `0.4207` | `0.4110` | `−0.0096` | `3.3620` | `3.3367` |
  | Pass 1 `10k..20k` | `0.3582` | `0.3502` | `−0.0080` | `3.1686` | `3.1425` |
  | Pass 1 `30k..40k` | `0.3321` | `0.3287` | `−0.0035` | `3.2697` | `3.2287` |
  | Pass 1 `40k..42.3k` | `0.3481` | `0.3426` | `−0.0055` | `3.3815` | `3.3468` |
  | Cooldown `0..2k` (`train/loss`) | `0.3481` | `0.3617` | `+0.0135` | — | — |
  | Cooldown `12k..18k` | `0.2895` | `0.3011` | `+0.0116` | — | — |
  | Cooldown `18k..21.1k` | `0.2795` | `0.2966` | `+0.0170` | — | — |

  Late-pass-1 slopes (`20k–42k`) are `−0.0144`/10k (`sqrt`) vs `−0.0105`/10k (`fixed`), and late-cooldown slopes (`12k–21k`) are nearly identical (`−0.0202` vs `−0.0160`/10k). The `+0.0170` higher final cooldown loss reflects a higher floor when fitting many minor peaks simultaneously in sqrt space rather than under-optimization `[inferred]`. On held-out fold-0 spectra (`n=104` COCONUT, `n=26` `enveda-180`), `glacier-fold0-sqrt` beats `glacier-fold0-fixed` on its own binned sqrt-cosine objective (COCONUT `.375` vs `.355` `fixed` and `.307` `fixed^0.5`; `enveda-180` `.740` vs `.675` / `.665`), with matched-peak power-law slope `log(h_sqrt) ~ 0.668 · log(h_fixed)` (`r = 0.708`, `n = 4,808`). More passes would hurt NPs, not help: comparing `glacier-fold0-sqrt` at pass 1.0 (`step-42281.ckpt`) against pass 1.5 (`final.ckpt`), cooldown already lowered fold-0 COCONUT preference (`72.1% → 69.2%`; wrong `71.2% → 65.4%`, flips `+1/−4`, `p = 0.375`; `[M+H]+ 81.4% → 74.4%`; `[M-H]- 62.5% → 50.0%`) while lifting OOD `e180` (`.589 → .619`, `glacier-fold0-sqrt/reads.jsonl` vs `cooldown/step-42281-0.5/reads.jsonl`), reproducing the known pass-1 NP plateau ([glacier-finetune.md](../../../validation/runs/glacier-finetune.md#natural-products-plateau-at-pass-1); `glacier-fold0-fixed/cooldown/step-84562-0.5/reads.jsonl` strict `.567 → .551`).
- **Released start vs fragment decoder `[read/measured]`:**
  - *Released start did not limit sqrt training:* `glacier-msg` itself trained on `sqrt` targets (`ms-pred/src/ms_pred/common/misc_utils.py:2210`, `data_scripts/forms/01_assign_subformulae.py:361`, `data_scripts/dag/add_dag_intens.py:111`), so `sqrt` started *closer* to its scale than `fixed` (`0–1k` cosine `−0.0124`; 20 eV single-spectrum entropy on `[M+H]+` COCONUT `released 2.95`, `fixed 2.79`, `sqrt 3.46`; on `e180` `released 3.32`, `fixed 2.01`, `sqrt 3.16`; module relative L2 drift from released nearly identical: `output_map .437` vs `.414`, `inten_decoder .272` vs `.250`, `root_module .302` vs `.289`, `output_map.bias` mean `−.106` vs `−.105` vs `−.107`).
  - *Fragment decoder is a structural ceiling:* `eval_fragments` runs under `no_grad` (`scripts/adhoc/finetune_glacier.py:717-723`, `glacier/training.py:114-117`), `fragment_decoder`/`frag_card_mapper`/`formula_mapper` train only from MAGMa Hungarian loss decayed to `0.206×` at pass 1 and frozen in cooldown (`finetune_glacier.py:601-602,639,763`), and `TREE_DEPTH = 3` (`glacier/model.py:29`) is unchanged. Thus sqrt intensity loss never sends direct gradients to breakpoints: `fragment_decoder` drift was `0.137` vs `0.138` and COCONUT oracle breakpoint recall stayed `0.646` vs `0.646` (`fixed.txt:9`, `sqrt.txt:9`).
- **Core mechanism — post-hoc `fixed^0.5` is NOT what sqrt training produces `[measured]`:**
  Training on `sqrt` targets (`sqr_100`) learns to drive absent peaks to `0` (`0^0.5 = 0`) while lifting true minor peaks (`COCONUT H = 3.80`, `e180 H = 3.48`, `cos_sqrt = .375 / .740`, linear `ent = .350 / .691`, OOD `e180 = .617` and `.625` squared). By contrast, applying post-hoc `gamma = 0.5` to `fixed` (`fix_g050`) inflates all `~135` noisy linear predictions indiscriminately (`0.002 → 0.045`), driving Shannon entropy to **`H = 4.58` on COCONUT** (`4.45` on `e180`, near the uniform ceiling `ln(135.6) = 4.91`), disabling entropy weighting (`forward_rerank.py:44-54`, `if entropy < 3:`, active on `0%` of `fix_g050` cases vs `24%` `fix_100` / `74%` `sqr_g200`), and crashing truth `ent` (`.349 → .244`, `e180 .687 → .508`) and `cos_sqrt` (`.355 → .307`). `fix_g050` gained on hard NPs by turning `entropy_similarity` into an almost **uniform peak-presence (m/z-overlap) scorer** at the cost of sharp `e180` (`.609 → .593`, `reads-sqrt-gate/fixed-100-3e{,-sqrt}.json:11`). When `sqr_100` is squared back (`sqr_g200`, `H = 2.25`), it matches `fix_g050`'s COCONUT preference (`74.0%` vs `74.0%` on `n=104`, `71.2%` vs `73.1%` on `n=52`) with higher entropy (`.380` vs `.349`) and beats `fix_100` on `e180` (`.734` vs `.687`); on symmetric `sqrt`-query scoring (`q^0.5`), `sqr_100` ties `fix_g050` identically (`74.0%` vs `74.0%`, `+8/−8`, `p = 1.000` on `n=104`).
- **Sample sizes (`n=52, 104, 26`) cannot separate these models `[measured]`:**
  Exact paired flips and 10,000-draw paired bootstrap 95% CIs on `part34.py` (`k=100`, 20+40 eV):

  | Comparison | Slice (`n`) | A → B | Δ (95% bootstrap CI) | Flips (`+B/−A`, ties) | McNemar `p` |
  |---|---:|---:|---:|---:|---:|
  | `FIX_native → FIX_g050` | COCONUT wrong (`52`) | `.615 → .731` | `+.115 [+.038, +.212]` | `+6/−0` (`46`) | `0.031` |
  | `FIX_native → FIX_g050` | COCONUT right (`52`) | `.808 → .750` | `−.058 [−.173, +.077]` | `+4/−7` (`41`) | `0.549` |
  | `FIX_native → FIX_g050` | COCONUT all (`104`) | `.712 → .740` | `+.029 [−.048, +.106]` | `+10/−7` (`87`) | `0.629` |
  | `FIX_native → FIX_g050` | COCONUT QTOF (`29`) | `.690 → .517` | `−.172 [−.310, −.034]` | `+0/−5` (`24`) | `0.062` |
  | `FIX_g050 → SQR_native` | COCONUT wrong (`52`) | `.731 → .654` | `−.077 [−.173, +.000]` | `+1/−5` (`46`) | `0.219` |
  | `FIX_g050 → SQR_native` | COCONUT all (`104`) | `.740 → .692` | `−.048 [−.125, +.029]` | `+6/−11` (`87`) | `0.332` |
  | `FIX_g050 → SQR_native` | `enveda-180` (`26`) | `.538 → .577` | `+.038 [−.192, +.269]` | `+5/−4` (`17`) | `1.000` |
  | `FIX_g050 → SQR_native` | COCONUT QTOF (`29`) | `.517 → .517` | `+.000 [−.172, +.172]` | `+3/−3` (`23`) | `1.000` |
  | `FIX_g050 → SQR_g200` | COCONUT all (`104`) | `.740 → .740` | `+.000 [−.067, +.067]` | `+7/−7` (`90`) | `1.000` |

  The original `+11.5`-pt post-hoc sqrt jump on `n=52` wrong COCONUT was offset by `−5.8` pts on `n=52` right COCONUT (`+3` net flips on `n=104`, `p = 0.629`) and already caused the exact `69.0% → 51.7%` QTOF drop (`+0/−5`). Every `FIX_g050 → SQR` contrast on `part34` is within noise (`p ≥ 0.219`, CI widths `15–46` pts). On the larger OOD gate (`reads-sqrt-gate`), `SQR` tied `FIX^0.5` on strict (`0.5880` vs `0.5882`, `sqrt-100-3e.json:42` vs `fixed-100-3e-sqrt.json:42`): it *beat* the bar on `strict reframe` (`n=84`: `.5600` vs `.5523`, squared `.5714`) and `strict e180` (`n=404`: `.6169` vs `.5935`, squared `.6250`), and held `strict negative` (`n=188`: `.5545` vs `.5560`), while losing on `strict ext_np` (`n=256`: `.6075` vs `.6314`, driven by high-CE Orbitrap `massbank-2026-np` [`ce_med = 60–66 eV`], where our `n=74` strict sample fell `.838 → .784`, flips `+4/−8`).

### 2. Why the `enveda-180` token did not remove the QTOF penalty

The token *did* separate (`glacier/training.py:191-203`): in `atom_encoder.weight`, `enveda-180` stayed near `released QTOF` (`cos = .963`, vs `fixed QTOF .971`) while `sqrt QTOF` moved away (`cos = .761` to `enveda-180`, `.895` to `released QTOF`, L2 drift `0.913` vs `0.255` in `fixed`), cutting `reframe_strict` `Orb − QTOF` at `20+40 eV` by 40% (`+.045 → +.027`; forcing the `enveda-180` token dropped `reframe` another `−.030` to `.452`). It did not eliminate the penalty because **`enveda-180` was never the main cause** `[measured]`:

| Benchmark (`20+40` / `20+40+60`, `k=100`, `Orb − QTOF` entropy) | `RELEASED` (`0% e180`) | `FIXED` (`85% e180` on QTOF) | `SQRT` (`0% e180` on QTOF) | `SQRT` `e180` tok − `QTOF` |
|---|---|---|---|---|
| `reframe_strict` (`n=95`, `[M+H]+ n=84`, Bruker timsTOF, no CE) | **`+.052`** `[+.036, +.070]` / **`+.061`** | **`+.045`** `[+.034, +.058]` / **`+.033`** | **`+.027`** `[+.017, +.037]` / **`+.039`** | `−.030` / `−.016` |
| `multims2_strict_50` (`n=60`, Waters qTof, 20/40/60 eV) | `+.024` / `+.017` | **`−.022`** / **`−.031`** (QTOF wins) | **`−.013`** / `−.002` (QTOF wins) | `−.012` / `+.001` |
| `fold0_enveda_np_ex` (`n=18`, Bruker timsTOF NPs, known CE) | `+.006` / `−.015` | **`−.015`** / **`−.023`** (QTOF wins) | `+.008` / `+.001` | `−.013` / `−.005` |
| `Fold-0 COCONUT QTOF` (`n=29`, `0%` timsTOF) | — | **`−.038`** (QTOF wins) | **`−.027`** (QTOF wins) | — |

1. **The `reframe` QTOF penalty is already `+.052`/`+.061` in released `glacier-msg` (`0% enveda-180`) `[measured]`:** MassSpecGym is 76% Orbitrap (`172,058` vs `53,823` QTOF, `massspecgym/labels.parquet`; `simulation_challenge` `81,323` vs `37,706`, `assessment.md:51`) at higher CE (`33.5` vs `30.0 eV`). On `reframe_strict` (`n=84` `[M+H]+`), `released Orbitrap` beats `released QTOF` at *every* CE `10–60 eV` (`pM` `+.075`–`+.123` higher) and even with precursor `±1 Da` removed (`+.054`; `FIXED +.044`, `SQRT +.030`).
2. **`reframe-timstof` spectra themselves look like clean, high-fragmentation Orbitrap HCD spectra `[measured]`:** All `624` `reframe-timstof` spectra lack CE (`ce_n = 0`), are **1%-thresholded** (`peaks_med = 17.0 = gt1%_med`), clean (`H_med = 1.97`, `top16 = 0.940`, matching `train Orbitrap H_med = 1.96` vs `train QTOF 2.17–2.56` and `enveda-np-examples 2.72`), and heavily fragmented (`prec_share = 0.034`, intensity-weighted `mz/prec = 0.457` on strict `[M+H]+`). At `20–30 eV`, `Orbitrap` predicts deeper fragmentation (`FIXED 20 eV: mz/P = 0.605, prec = 0.183` vs `QTOF 0.731, 0.312`), producing a `+.092` gap at `20 eV` and `+.069` at `30 eV`; at `40 eV` (matching `reframe`'s fragmentation depth `mz/P = 0.519 / 0.448`), the gap collapses to `+.010` (`FIXED`) and `+.009` (`SQRT`).
3. **Non-`enveda-180` `QTOF` training data is 4.9× smaller than `Orbitrap`, 90% non-timsTOF, low-CE, and 60 eV-starved `[measured]`:** After splitting `enveda-180` (`656,293` capped rows), `QTOF` drops to `112,183` capped rows vs `551,007` `Orbitrap` (`glacier-fold0-sqrt/data.json:58-60`). Uncapped (`174,450` rows): **`90.0%` (`156,906`) are non-timsTOF QTOF** (`riken` `59,896` med `20 eV`, `massbank` `28,938` med `30 eV`, `gnps` `23,284` no CE, `mona` `22,826` med `20 eV`, `spectraverse` `16,547` med `20 eV` / `763 Da`, `msdial` `5,415` med `20 eV`), **`9.5%` (`16,652`) are `gnps timstof=1` with `0%` known CE (`88% [M+H]+`, `0%` negative)**, and only **`0.5%` (`892` rows, `190` structures)** are `enveda-np-examples`. Worse, `37.5%` of non-e180 `QTOF` lacks CE and only `21,810` rows (`12.5%`) have `CE ≥ 50 eV` (vs `182,260` in `enveda-180` and `54,836` in `Orbitrap`), so moving `enveda-180` out **starved `QTOF` at `60 eV`** (`reframe` 60 eV `QTOF` dropped `.442 → .388`, widening `Orb − QTOF` at 60 eV from `+.023` to `+.057` and raising the `20+40+60` gap `+.033 → +.039`). Meanwhile `enveda-180` still supplies `48.5%` of shared backbone gradients (`data.json:40`), and every *other* QTOF/timsTOF NP set (`multims2`, `enveda-np-examples`, fold-0 COCONUT QTOF) already preferred `QTOF` over `Orbitrap` in `glacier-fold0-fixed`.

### 3. Diagnosis vs implementation vs test

- **Original diagnosis (`assessment.md:295-298`) — primary error `[measured]`:** (a) Conflated post-hoc `fixed^0.5` (uniform m/z-overlap flattening, `H = 4.58`) with sqrt-target training (`H = 3.80`), extrapolating from a noisy subgroup split (`+6/−0` on `n=52` wrong vs `+4/−7` on `n=52` right; `p = 0.629` on `n=104`); (b) blamed `reframe-timstof`'s QTOF gap on `enveda-180` by pairing an *observational* cross-library difference (`−.095`/`−.160`, RIKEN/MoNA QTOF vs Pluskal/GNPS Orbitrap) with `reframe`'s token swap without checking `glacier-released` (`+.052`/`+.061` with `0% enveda-180`) or noting that `QTOF` already beat `Orbitrap` on `multims2`, `enveda-np-examples`, and fold-0 COCONUT QTOF. What the diagnosis got **right**: `16@20,40` peak/CE truncation (`+.014` strict on the gate with zero retrain) and `TREE_DEPTH = 3` (`bpRec = .646`) are genuine bottlenecks.
- **Implementation (`glacier/training.py:155-203`, `finetune_glacier.py:215-226`) — clean for the two built pieces, intentionally partial `[read/measured]`:** No bugs in `cosine_loss` or `enveda_token` (sqrt cosine rose on holdout; token separated cleanly). Soft-bin/entropy loss (`assessment.md:308`) was not built (hard `0.01 Da` bins remained, `glacier/training.py:148-188`), `no_grad` fragments and `TREE_DEPTH = 3` stayed fixed, and `enveda-180` still supplied `48.5%` of backbone updates while leaving `QTOF` 60 eV starved.
- **Test (`part34.py`, `glacier_ood.py`, the gate reads in `glacier-finetune.md`) — underpowered on `part34`, valid on the gate `[measured]`:** `part34` slices (`n=52, 104, 26, 29`) have `15–46`-pt 95% CIs and compared `sqr_100` (`H = 3.80`) against near-uniform `fix_g050` (`H = 4.58`) on linear queries. The OOD gate (`reads-sqrt-gate`, `n=84/256/404` strict) was well-powered enough to give a clean no-go (`.5880` vs `.5882` strict, `.5984` vs `.6035` all).

### 4. Ranker consumption (`height.sqrt()`) and the wider-store token cost

- **Why GLACIER retrains no longer make sense for the ranker `[read/measured]`:** `Ranker.predicted_tokens` already feeds `self.height_in(height.float().sqrt().unsqueeze(-1))` (`src/enveda_casmi/crossencoder/model.py:534`), while `peak_matches` reads only `[hit, hit * query_height]` (`crossencoder/matching.py:97-111`), independent of predicted height beyond `height > 0` (`model.py:545`) and top-K selection. Since `sqrt` is monotone, post-hoc `sqrt` leaves the stored top-K peaks unchanged; `glacier-fold0-sqrt` neither beat `glacier-fold0-fixed` at `16@20,40` (`.5673` vs `.5661` strict, `reads-sqrt-gate/{sqrt,fixed}-16-2e.json:42`) nor raised `bpRec` (`.646` vs `.646`), and every recent GLACIER retrain on the board (subs `79/80/82`: `.409–.425` vs sub `69 .455`, [submissions.yaml](../../../validation/submissions.yaml)) stayed inside ranker-retrain noise. Only a structural change breaking `TREE_DEPTH = 3` (e.g., `ICE-FT` distillation) could move the ceiling, not another loss/token tweak.
- **Wider store (`100@20,40,60` on current `glacier-fold{0..4}-fixed`) — high signal, prohibitive as raw tokens, cheap as summary scalars `[measured]`:**
  On current `glacier-fold0-fixed` with zero retrain, `16@20,40 → 100@20,40,60` lifts OOD strict **`+.0136`** (`.5661 → .5797`, all `.5861 → .5991`, `coverage .633 → .805`, `reads-sqrt-gate/fixed-{16-2e,100-3e}.json`), and `+.0221` with `power = 0.5` (`.5882`). However, feeding `100 × 3 = 300` raw peak tokens into `Ranker` (`crossencoder/batches.py:38,49-72`, `crossencoder/store.py:37-40`, `crossencoder/model.py:192,385`, holdout mean `1.534` valid conditions/mol, clean memory `257` tokens) explodes both attention and I/O:

  | Ranker layout (`cond = 3`, `exclude = ("encoder",)`) | Width / cand | Tokens / mol (`×` current) | Mols / `200k` budget | `Block.own` self-attn (`×`) | Cross-attn (`×`) | 5-fold store disk |
  |---|---:|---:|---:|---:|---:|---:|
  | Current 1-pass (`16×2 = 32`, `C = 64`) | `98` | `6,529` (`1.00×`) | `30.6` | `1.0×` | `1.00×` | `8.88 GB` (`2.23 GB` f0) |
  | Current 2-stage pass 2 (`16×2 = 32`, `K = 40`) | `98` | `4,177` (`0.64×`) | `47.9` | `0.6×` | `0.62×` | `8.88 GB` |
  | Naive wider 1-pass (`100×3 = 300`, `C = 64`) | `902` | `57,985` (`8.88×`) | `3.4` | **`84.7×`** | `9.20×` | **`83.2 GB`** (`20.9 GB` f0) |
  | Naive wider pass 2 (`100×3 = 300`, `K = 40`) | `902` | `36,337` (`5.57×`) | `5.5` | **`52.9×`** | `5.75×` | `83.2 GB` |
  | Merged-3e pass 2 (`32×1 = 32`, `K = 40`) | `98` | `4,177` (`0.64×`) | `47.9` | `0.6×` | `0.62×` | `8.88 GB` |
  | **Current tokens (`16×2`) + `100@20,40,60` scalars (`C = 64`)** | **`98`** | **`6,529` (`1.00×`)** | **`30.6`** | **`1.0×`** | **`1.00×`** | **`8.88 GB + ~0.2 GB`** |

  Naive `100 × 3` tokens also break `rank_embedding` (`RAW_PEAKS_EACH = 32`, `model.py:385`), blow past the `19 GB` host page cache (`83.2 GB` across 5 packs, [upstream rebuild](../../../validation/runs/upstream-rebuild-reads.md#fixed-glacier-and-folds-1-4-2026-11-30-to-12-01)), and note two-stage `clean-ts-k40` just lost `−.044` on the board (`sub 91 .373` vs `sub 90 .417`, [submissions.yaml](../../../validation/submissions.yaml#L9)). Precomputing **exact `100@20,40,60` linear + `sqrt` match-summary scalars** (entropy, sqrt-entropy, sqrt-cosine, explained intensity, predicted-matched share, per-energy-band entropy) from full GLACIER output adds **`0` stream tokens**, **`1.00×` attention**, and `~40 MB`/pack — unlike the earlier `--match-statistics` ablation ([fold0-glacier-roles.md](../../../validation/runs/one-model-ranker/fold0-glacier-roles.md#ranker-on-the-role-table-glacier-2026-11-23-evening), `+.0 ± .1`), which only summarized the same `16@20,40` peaks already in the token stream (`matching.py:241,303`).

### What this implies for our pipeline

1. **Stop retraining GLACIER** (do not train folds 1–4 on `glacier-fold0-sqrt`, and do not launch another loss-scale or instrument-token GLACIER retrain). Keep `glacier-fold{0..4}-fixed`.
2. **Do not stream `100 × 3` raw peaks as ranker tokens** (`8.9×` tokens, `85×` self-attention, `83 GB` across 5 packs). Instead, compute **`100@20,40,60` (linear + `sqrt`) match-summary scalars** directly from current `glacier-fold{0..4}-fixed` predictions (zero extra tokens, `~40 MB`/pack) and feed them into the **one-pass** ranker alongside the existing `16@20,40` peak tokens (optionally testing merged-3e `32` peak tokens only after scalars clear a fold-0 gate).
3. **Treat `reframe-timstof` `Orbitrap`-vs-`QTOF` as an energy/instrument-calibration artifact**, not `enveda-180` poisoning; do not split `enveda-180` out of `QTOF` without replacing its `182k` `≥50 eV` rows.
4. **Do not make decisions on `n = 26–104` `part34` slices** (`±10–23` pt CIs); gate forward-model and feature changes on full `GlacierOODEvaluator` strict suites and full 5-pack inner-fold-0 ranker reads.
