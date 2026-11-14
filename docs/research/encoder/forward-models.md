# Forward models: GLACIER and ICEBERG (2026-11-13)

Are GLACIER and ICEBERG ([coleygroup/ms-pred](https://github.com/coleygroup/ms-pred)) usable here with their
MassSpecGym-trained weights, as a spectrum simulator for pool structures and as a scoring channel for same-formula
candidates? CPU only, isolated environment under `outputs/experiments/forward-models/`; nothing trained, GPU not
used. Project code revision `2227ec1` plus working changes; ms-pred commit `e2fc3a9` (2026-11-02).

## Verdict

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
  featurization; ICEBERG's networks are DGL graph layers. A scoring channel inside the submission notebook needs a
  second offline environment for ICEBERG; GLACIER runs in the project one.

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
- **Leakage rule** (unchanged from [simulated spectra refinements](simulated-spectra-refinements.md#5-iceberg-and-glacier)):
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

## Rerank of the submission shortlist

2026-11-14. `scripts/adhoc/probe_forward_rerank.py` (levers code copy on `PYTHONPATH`, CPU), output
`outputs/experiments/forward-models/rerank-512-b3/`. Lists and features: `probe-analogue-tables-512-b3` (submission 7's
tables, candidates from `probe-spectral-dedup-512-b3`), gated-scorer scores 5-fold by structure (board-like .372, as
in [ranking levers](../../ongoing/ranking-levers.md)). Only molecules outside MassSpecGym's training fold: 990 of the
2,016 validation molecules, 2,026 rows, 746 board rows; the 747 molecules with an [M+H]+ spectrum (1,524 rows) are
reranked, the others keep their order. GLACIER (the port) at 20 and 40 eV, Orbitrap, on each row's top 100
(72,424 structures, 1 h 42 min on 4 CPU threads). Fused score on the top `depth`: weights times the scorer score and
five match statistics against the measured [M+H]+ spectra (entropy similarity, cosine, share of predicted intensity
matched, share of measured intensity explained, share of the 16 strongest predicted peaks absent; nearest grid
energy, averaged over spectra), one set per scorer regime (best spectral cosine ≥ .90 or not). Entropy alone: score
plus a grid-searched weight; five statistics: conditional logit, board rows ×10. Both chosen 5-fold by structure.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|
| Gated scorer (submission 7) | .348 | .736 | .447 | .089 | .462 |
| + entropy, depth 25 | .363 | .706 | .507 | .094 | .475 |
| + entropy, depth 50 or 100 | .363 | .706 | .506 | .094 | .475 |
| **+ five statistics, depth 25** | **.370** | .720 | **.518** | .095 | .470 |
| + five statistics, depth 50 | .369 | .711 | .521 | .095 | .474 |
| + five statistics, depth 100 | .366 | .700 | .521 | .094 | .473 |

- **Gain +.022 board-like**, all of it from class 2 (+.070); class 1 loses .015 (the spectral-library truth moved
  down by a wrong GLACIER preference), class 3 +.006.
- **Depth 25 is enough**: deeper shortlists add candidates the scorer rightly ranks low.
- **Five statistics beat entropy alone** by .007, consistent with the comparator test
  ([forward-model bets](forward-model-bets.md)).
- **Shipped:** five statistics, depth 25, weights refitted on every row (`rerank.json`): matched regime score .44,
  entropy 10.3, cosine 2.3, predicted matched −.74, measured explained −5.1, strong absent −1.6; open regime score
  .74, entropy 16.5, cosine −2.9, predicted matched 3.2, measured explained .60, strong absent −1.3.

### Version 2: fine-tuned GLACIER, four adducts

2026-11-14. Same tables, molecules (outside MassSpecGym's training fold, so the released weights do not leak; the
fine-tune held out every fold-0 validation structure) and fusion recipe, at depth 25, with the fine-tuned GLACIER
(`glacier-finetune-all-adducts-tail/checkpoints/final.ckpt`, all ten adducts, both polarities) conditioned on each
measured spectrum's adduct and instrument class (timsTOF as QTOF). Statistics are averaged over the listed adducts'
spectra; [M+Na]+ is left out (fine-tuned isomer rank .455 against .669 for the fingerprint). Output
`outputs/experiments/forward-models/rerank-512-b3-finetuned/`; GLACIER on 31,012 structure-adduct pairs at 20 and
40 eV, 47 min on 4 CPU threads.

| Outside MassSpecGym training, 5-fold, depth 25 | rows reranked | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|---|
| Gated scorer (submission 7) | 0 | .348 | .736 | .447 | .089 | .462 |
| Version 1: released weights, [M+H]+ | 1,524 | .370 | .720 | .518 | .095 | .470 |
| Fine-tuned, [M+H]+ | 1,524 | .387 | .777 | .530 | .097 | .482 |
| Fine-tuned, [M+H]+ and [M-H]- | 1,902 | .386 | .756 | .537 | .099 | .492 |
| **Fine-tuned, [M+H]+, [M-H]-, [M+CH2O2-H]-, [M+Cl]-** | 1,946 | **.388** | .757 | **.543** | .099 | **.493** |

- **The fine-tune adds 1.7 points board-like over version 1 on [M+H]+ alone** and removes version 1's class-1 loss
  (.777 against .736 before the rerank).
- **Negative adducts widen coverage** (1,524 → 1,946 rows) and lift class 2 and the all-row weighted MRR (+1.1),
  at a 2-point class-1 cost; board-like is level (.386-.388).
- **Shipped as version 2:** all four adducts, weights refitted on every row (`rerank.json` of
  `outputs/kaggle/glacier-rerank-v2/dataset`, dataset `claverru/casmi-glacier-v2`).
- **End-to-end check:** `scripts.pipeline.predict` with the bundle code plus the version 2 overlay, on CPU, on four
  visible-test molecules with [M+H]+, [M-H]- and formate spectra: completed, valid submission.

**Guarding the spectral leader** (`scripts/adhoc/probe_forward_rerank_guards.py`, `guards.json` in the same folder),
after submission 8 scored .323 against submission 7's .329 and changed the top-1 on 22 of 400 visible-test molecules
(visible test 1.000 → .969). Same rows, folds and fitted weights as the shipped row above.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ | matched molecules with top-1 changed |
|---|---|---|---|---|---|---|
| No rerank | .348 | .735 | .447 | .089 | .462 | 0 of 221 |
| (a) Version 2 as shipped | **.388** | **.757** | **.543** | .099 | **.493** | 89 of 221 |
| (b) Matched regime kept in scorer order | .380 | .742 | .534 | .096 | .481 | 0 of 221 |
| (c) Top-1 pinned in the matched regime | .380 | .731 | .537 | .099 | .481 | 0 of 221 |

- **Validation cannot judge the matched regime as the test sees it.** 221 of the 990 molecules (22%) have a
  spectral match at cosine .90 or above (444 rows), and there the scorer's top-1 is right on only 14% of rows
  (class 1 68% of 34, class 2 19% of 205, class 3 1% of 205): held-out molecules match relatives, so reranking
  them pays (+.008 board-like for (a) over (b)). On the visible test, all 238 molecules with recovered solutions
  (training molecules, `probe-eval-tables-512-b3-levers-visible-test`) are in the matched regime with a mean best
  cosine of .97, and the leader is right on all of them; the other 162 have no recovered solution, so their regime
  is not measured here.
- **Verdict:** the validation gain of (a) comes from leaders that are wrong; the visible test's .969 shows that
  correct leaders get displaced too. (b) and (c) keep 3.2 of the 4.0 points of the gain (.380 against .348)
  and cannot move a correct high-cosine leader; (b) is the safer form for the public board. Shipped as version 3
  (`claverru/casmi-glacier-v3`): matched-regime molecules keep the scorer's order, the open regime uses the
  open-regime weights of the shipped row.

### Submission

- **Kaggle dataset** `claverru/casmi-glacier` from `outputs/kaggle/glacier-rerank/dataset`
  (`scripts/tools/build_glacier_dataset.py`): weights, `rerank.json`, code overlay. Mounted with the unchanged
  `claverru/casmi-gate-512-gated` bundle; `inference.ipynb` copies the overlay over the bundle code when a `glacier`
  manifest is mounted and passes `--glacier`.
- **Runtime estimate:** 366 of the 400 visible-test molecules have an [M+H]+ spectrum, so about 9k structures at two
  energies (18k spectra): featurization 15-30 s on 4 spawned workers, GPU 1-2 min on a T4 [est. from the authors'
  1.3 ms a spectrum on an A5000]; 2-3 min on top of submission 7's 26 min. Not measured; the notebook is the first
  CUDA run.
- **Public board:** pending (requested from the Kaggle Inference session 2026-11-14).

## Same-formula pool candidates (2026-11-14)

Can GLACIER pull truths that the shortlist misses into the top 25 if it scores every pool structure of the
candidate formula? `scripts/adhoc/probe_formula_wide_rerank.py` (levers code copy on `PYTHONPATH`), output
`outputs/experiments/forward-models/formula-wide-512-b3/`. Same 990 molecules and 2,026 rows as version 2; the
version-2 order is rebuilt 5-fold from the cached stages of `rerank-512-b3-finetuned` (board-like .388, as
reported). **Formula:** the version-2 top-1 candidate's (the test has no formula). **Members:** labelled structures,
the 85.8M graph pool and the 4.3M graphless pool rows with that formula.

### Headroom

| Rows | n | truth formula = top-1 formula | truth outside the top 25 with that formula (all class 2) |
|---|---|---|---|
| All | 2,026 | 94.4% | 80 |
| Board | 746 | 91.9% | 58 |

| Oracle (every such truth first) | board-like ↑ | board class 2 ↑ | weighted ↑ |
|---|---|---|---|
| Version 2 | .388 | .543 | .493 |
| Top-1 formula | .463 | .775 | .519 |
| Any top-25 formula | .472 | .803 | .522 |

- **Members per row** (top-1 formula, 1,909 rows): median 474, p90 8,583, p99 22,538, max 43,752.
- **The missed truths sit in large formulas:** median 2,624 members, p90 10,038. 28 of the 80 are in the scorer's
  table (version-2 rank 26-90, median 36); 52 are not (beyond the pre-ranker's depth 100).
- **No class-1 headroom:** every missed class-1 truth has another formula or is already listed.

### Design

- **Union per row:** the version-2 top 25 plus the formula's members (metric key de-duplicated; the truth dropped in
  class 3). Rows of molecules without a listed adduct keep the version-2 order.
- **Cap per formula:** the members with the highest database prior (the pre-ranker's coconut, CID, substance and
  article terms of `probe-preranker-512-b3`). Without the encoder's bit probabilities on CPU, cosine and Bernoulli
  terms are not available off the table.
- **Features:** scorer score (row minimum for unscored members), unscored flag, database prior, five GLACIER
  statistics (fine-tuned weights, adducts, energies and averaging as version 2; the top 25 reuse version 2's cached
  statistics). One conditional logit per scorer regime over the union, board rows ×10, 5-fold by structure.

| Cap | members kept of the board missed truths (prior order) | rows truncated | structure-condition pairs | spectra | GPU at 750 spectra/s |
|---|---|---|---|---|---|
| 1,000 | 53% | 738 | 610k | 1.22M | 27 min |
| **2,000** | **62%** | **567** | **981k** | **1.96M** | **44 min** |
| 5,000 | 83% | 315 | 1.69M | 3.37M | 75 min |
| none | 100% | 0 | 2.74M | 5.48M | 2.0 h |

939 molecules with a listed adduct, 1.29 adduct-instrument conditions a molecule, 20 and 40 eV.

### CPU check

30 molecules, cap 100, 4 threads, `CUDA_VISIBLE_DEVICES=""`
(`outputs/experiments/forward-models/formula-wide-512-b3-check/`): 68 rows extended, 7,458 spectra in 2 min 13 s
(GLACIER on CPU, 4 workers), union median 100 members, the one missed truth in this subset reached the union, report
written. The fitted numbers are not a result on 30 molecules.

### Full run

Not run yet. GPU, cap 2,000, ETA about 1.5 h: 44 min of GLACIER at 750 spectra/s, plus about 20 min of
featurization (a spawned pool per 4,096 structures, not overlapped with the GPU), decoding, statistics and twelve
conditional-logit fits.

```bash
cd "$(dirname "$0")/../.." && OMP_NUM_THREADS=4 POLARS_MAX_THREADS=8 \
PYTHONPATH=outputs/experiments/levers/code:. setsid nohup nice -n 10 .venv/bin/python -m \
scripts.adhoc.probe_formula_wide_rerank --config configs/baseline.yaml \
--rerank outputs/experiments/forward-models/rerank-512-b3-finetuned \
--tables outputs/training/probe-analogue-tables-512-b3 --glacier outputs/kaggle/glacier-rerank-v2/dataset \
--preranker outputs/training/probe-preranker-512-b3/preranker.json \
--output outputs/experiments/forward-models/formula-wide-512-b3 --cap 2000 --workers 12 --device cuda \
> outputs/experiments/forward-models/formula-wide-512-b3.log 2>&1 &
```

**Kaggle cost at cap 2,000 [est.]:** about 1,045 pairs a molecule, so 400 test molecules give 420k pairs, 840k
spectra: 55 min on a T4 at an assumed 250 spectra/s, plus about 15 min of featurization on 4 CPUs and about 1 min
for the pool formula keys; about 1.2 h on top of the current notebook. T4 throughput is not measured.

## Scripts

| Script | Environment | Role |
|---|---|---|
| `scripts/adhoc/predict_forward_spectra.py` | isolated (`outputs/experiments/forward-models/env/bin/python`) | SMILES, adduct, energy → `mzs.npy`, `intensities.npy` (rows × 100), `rows.parquet` |
| `scripts/adhoc/probe_forward_model_export.py` | project | validation sample, its spectra and candidates |
| `scripts/adhoc/probe_forward_model_isomers.py` | isolated | similarities, reciprocal ranks, MassSpecGym folds |
| `scripts/adhoc/compare_glacier_port.py` | project | the port against `predict_forward_spectra.py` output |
| `scripts/adhoc/probe_forward_rerank.py` | project, levers code copy | fused rerank of the submission shortlist |
| `scripts/adhoc/probe_formula_wide_rerank.py` | project, levers code copy | fused rerank of the shortlist plus the same-formula pool candidates |
| `scripts/tools/build_glacier_dataset.py` | project | the GLACIER folder and Kaggle dataset for `predict.py --glacier` |

Outputs: `outputs/experiments/forward-models/validation-300/` (`glacier-isomers`, `glacier-two-energy-isomers`,
`glacier-qtof-isomers`, `iceberg-isomers`, `iceberg-sodium-isomers`, each with `molecules.parquet`).

## Not done

- No GPU timing of the port.
- Only [M+H]+ and the MassSpecGym weights in the rerank; the class-1 loss (−.015) is not addressed (e.g. sparing a
  strong spectral leader).
- Instrument setting per row, and energies for rows without one, are not tuned.
