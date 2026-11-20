# Forward models: GLACIER and ICEBERG (2026-11-13)

Are GLACIER and ICEBERG ([coleygroup/ms-pred](https://github.com/coleygroup/ms-pred)) usable here with their
MassSpecGym-trained weights, as a spectrum simulator for pool structures and as a scoring channel for same-formula
candidates? CPU only, isolated environment under `outputs/experiments/forward-models/`; nothing trained, GPU not
used. Project code revision `2227ec1` plus working changes; ms-pred commit `e2fc3a9` (2026-11-02).

## Verdict

- **Update 2026-11-14: in the submission.** GLACIER fine-tuned on our spectra
  ([bet 1](forward-model-bets.md#outcome-2026-11-14)) covers [M+H]+, [M-H]-, [M+CH2O2-H]- and [M+Cl]- (not
  [M+Na]+), and reranks the shortlist outside the matched regime: [version 3](#version-2-fine-tuned-glacier-four-adducts),
  public .368. The coverage limit below applies to the released weights. Candidate
  [version 4](#version-4-same-formula-pool-and-mist-2026-11-14) adds the same-formula pool union (board-like .380 →
  .391 on validation; MIST adds nothing measurable), packaged, not submitted.
- **Update 2026-11-15: ICEBERG ported to plain torch** and added as a second forward term in the open regime, [M+H]+
  only, weight half GLACIER's, unfitted ([rule 6](#iceberg-port-and-rule-6-2026-11-15)); packaged as the A/B of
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
  [section](#iceberg-intensity-fine-tune-2026-11-19)): truth realism up (`enveda-180` entropy .496 → .623), [M+H]+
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
  ([rule 6](#iceberg-port-and-rule-6-2026-11-15)); both run in the project environment.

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
in [ranking levers](analogue-channel.md#two-regime-scorer-with-analogue-features-2026-11-12)). Only molecules outside MassSpecGym's training fold: 990 of the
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
- **Public board** ([submissions 8-10](../evaluation/timstof-eval-set.md)): version 1 .323 (submission 8, −.006
  against submission 7's .329; visible test .969, top-1 changed on 22 of 400 molecules), version 2 .364
  (submission 9, visible test .992), version 3 .368 (submission 10; every visible-test molecule is in the matched
  regime, so GLACIER ran on none of them and the board is the only test of the rerank itself). The first kernel of
  submission 8 failed on a missing `ForwardReranker.regime`; the version folders keep their own code overlays.
- **The version 3 rule is fixed behaviour in `src`:** `ForwardReranker.reranks` skips molecules whose best spectral
  cosine reaches the gate (.90). Since [version 4](#version-4-same-formula-pool-and-mist-2026-11-14), `src` and
  `rerank.json` also carry the same-formula union and its weights; the version 3 folder keeps its own overlay.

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

`formula-wide-512-b3/report-2000.json`, cap 2,000, GPU on the optimised port (566 structure-condition pairs a
second). 939 molecules, 1,913 rows extended, 567 truncated; union median 475 members (p90 2,013); 58 of the 80
missed truths reach the union.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted ↑ |
|---|---|---|---|---|---|
| Version 2, all 2,026 rows | .388 | .757 | .543 | .099 | .493 |
| **Union with the same-formula pool, all rows** | **.403** | .779 | **.578** | .095 | .498 |
| Version 2, extended rows (1,913) | .386 | .712 | .559 | .104 | .497 |
| Union, extended rows | .402 | .739 | .596 | .100 | .502 |

- **+1.5 board-like, from class 2 (+3.5) and class 1 (+2.2); class 3 −.4.** Measured against version 2 (matched
  regime reranked), not version 3, and not integrated into the inference.
- Fitted weights put the database prior at .12 (matched) and .21 (open) and the unscored flag at −3.3 and +1.9.
- **Kaggle cost at cap 2,000 [est.]:** about 1,045 pairs a molecule, so 400 test molecules give 420k pairs, 840k
  spectra: 55 min on a T4 at an assumed 250 spectra/s, plus about 15 min of featurization on 4 CPUs and about 1 min
  for the pool formula keys; about 1.2 h on top of the current notebook. T4 throughput is not measured.

## Version 4: same-formula pool and MIST (2026-11-14)

`scripts/adhoc/probe_bet4_mist_rerank.py` (levers code copy plus `src/enveda_casmi/mist` on `PYTHONPATH`, CPU,
about 5 minutes on the caches of the [same-formula run](#same-formula-pool-candidates-2026-11-14)), output
`outputs/experiments/forward-models/bet4-mist-512-b3/`. Same 990 molecules, 2,026 rows, folds and board weighting.
**Matched regime** (best spectral cosine ≥ .90): scorer order, the version 3 rule. **Open regime**: one
conditional logit over the version 3 top 25, or over their union with the version 3 leader's same-formula pool
members (cap 2,000 by database prior, statistics of `formula-wide-512-b3`), 1,487 rows (union median 514
candidates, p90 2,013). **MIST** (`mist/finetune-all-adducts/checkpoints/final.ckpt`): each candidate annotated
with its own formula (2,115 molecule-formula pairs, 7,292 spectra annotations), probabilities averaged over the
molecule's [M+H]+, [M-H]-, [M-H2O-H]-, [M+CH2O2-H]- and [M+Cl]- spectra (at most 16, never [M+Na]+); two features,
the cosine of MIST's probabilities and of their mean with the encoder's (`ft-512-b3` fold 0, the submission
encoder, memory as saved) to the candidate's Morgan 4,096 r2.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|
| Version 2 | .388 | .757 | .543 | .099 | .493 |
| Version 3 | .380 | .742 | .534 | .096 | .481 |
| Version 3 + MIST (both cosines) | .380 | .742 | .532 | .096 | .481 |
| Version 3 + MIST cosine alone | .381 | .742 | .534 | .096 | .481 |
| Version 3 + bet 4 | .390 | .742 | .568 | .093 | .484 |
| **Version 3 + bet 4 + MIST** | **.391** | .742 | .567 | .095 | **.485** |

- **Bet 4 carries the gain: +1.0 board-like over version 3**, all from class 2 (+3.4), class 3 −.3; class 1 is
  unchanged by construction (matched regime). Against version 2 it is +.2 to +.3, because version 3 gave up .8
  in the matched regime.
- **MIST adds nothing on top of the scorer and GLACIER**: −.1 to +.1 with or without the union. It is not broken:
  within the top 25 its cosine alone gives the truth a reciprocal rank of .612 (blend .611, GLACIER entropy .628),
  but the scorer score gives .809 and the fit finds no complementary part (MIST weight +10.0, blend −8.1, a
  contrast against the encoder's view).
- **Gate (≥ .390) passed by version 3 + bet 4 + MIST** (.3908; bet 4 alone .3899). Packaged as version 4 below.
- **Shipped weights** (all rows, open regime): score .52, unscored 1.80, prior .20, entropy 14.1, cosine 3.13,
  predicted matched 1.26, measured explained .28, strong absent −4.46, MIST cosine 10.05, blend cosine −8.08.
  The version 3 shortlist weights stay to pick the leader whose formula is extended.

### Inference

- `ForwardReranker.reordered` (`src/enveda_casmi/inference/forward_rerank.py`): open-regime molecules with a
  listed adduct get version 3 statistics on the scorer's top 25 and the version 3 fused order; the leader's formula
  (no formal charge, H C N O F P S Cl Br I) is extended with `FormulaPool.members`
  (`inference/formula_pool.py`: labelled formulas from the bundle's memory buffer, `pool_keys.npy` for the 85.8M
  graph pool, the retrieval rows' formulas; database prior with the bundle preranker's four prior terms; top 2,000
  per formula). The union gets GLACIER statistics, `MistFeatures` (`inference/mist_features.py`) and the union
  weights, in shards of 100k structure-condition pairs. A leader without a valid formula keeps the version 3 order.
- **Dataset folder** `outputs/kaggle/glacier-rerank-v4/dataset` (`build_glacier_dataset.py`, manifest rule 4,
  987 MB): `glacier.pt`, `mist.pt` (MIST settings and weights only), `pool_keys.npy` (int64, checked against the
  pool's row count), `rerank.json`, code overlay (GLACIER and MIST ports, the three rerank modules, `predict.py`).

- **End-to-end check** (`outputs/kaggle/glacier-rerank-v4/check/`): `scripts.pipeline.predict` from the bundle
  code of `gate-512-b3-gated-full` plus the version 4 overlay, on CPU, on four visible-test molecules ([M+H]+,
  [M-H]-, formate). All four are matched-regime molecules, as is every visible-test molecule with a recovered
  solution, so the run used a copy of the folder with the gate at 1.01 to send them through the open path:
  4 leaders extended, 11,886 structure-condition pairs, completed with a valid submission (25 distinct SMILES each).
  MRR@25 .75 against version 3's 1.00 on these four: forcing the open path on correct high-cosine leaders is what
  the version 3 rule prevents, so this is a code-path check, not a metric. The members of two formulas (2,000 and
  235) match the probe's `members-2000.parquet` exactly, keys, order and priors.
- **Runtime [est.]**, per open-regime molecule with a listed adduct (validation means: about 900 union candidates,
  1,150 structure-condition pairs): GLACIER on the T4 about 8 s at an assumed 140 pairs a second (566 measured on
  the 3090 with the optimised port, a T4 about a quarter of that, not measured); pool decoding 4.5 ms a member on
  one core (measured), about 2 s on Kaggle's two decode workers; GLACIER featurization 3.4 ms a structure (measured),
  about 1 s on four workers, overlapping the GPU; canonicalization, Morgan bits, MIST and statistics under .5 s.
  About 11 s a molecule: 30 min if only the 162 visible-test molecules without a recovered solution are open,
  75 min if all 400 are; the version 3 notebook took 25 min. Within the 9-hour limit either way.

## Version 5: database memberships (2026-11-14)

`scripts/adhoc/probe_database_priors.py` (same overlay and caches as version 4, CPU, about 5 minutes), output
`outputs/experiments/database-members/priors-512-b3/`. ChEBI, LIPID MAPS and PubChemLite structures mapped to metric
keys by `scripts/tools/build_database_members.py` (`data/prepared/database-members-v1`, 574,565 keys). Features of
the open-regime union logit: one membership flag per database and the log PubChemLite annotation-type count. Same
990 molecules, rows, folds and board weighting as version 4.

| Outside MassSpecGym training, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|
| Version 4 | .391 | .742 | .567 | .095 | .485 |
| + ChEBI, LIPID MAPS, PubChemLite flags | .399 | .742 | .591 | .097 | .480 |
| + PubChemLite flag and annotations | .402 | .761 | .588 | .097 | .484 |
| + all three flags and annotations | .404 | .761 | .593 | .097 | .483 |
| **+ ChEBI and PubChemLite flags and annotations** | **.402** | .761 | .587 | .097 | **.487** |

- **Membership is a strong prior on these molecules**: in the open union, 33.5% of truths are PubChemLite members
  against 1.5% of candidates, and 26.7% ChEBI against 0.5%. The union's own database prior drops to about zero
  weight once memberships are in.
- **Shipped: ChEBI + PubChemLite** (+1.1 board-like over version 4). The four-feature variant is within .002
  (noise) and gives LIPID MAPS a weight of −3.3, which would push lipids down on a natural-product test set.
  Weights, all rows: chebi 1.43, pubchemlite .20, annotations 1.42; the rest as `rerank.json`.
- Truth membership on all 2,026 rows: ChEBI 618, LIPID MAPS 108, PubChemLite 724, any 842. Member keys absent from
  the pool, retrieval rows and labelled structures: ChEBI 12,605, LIPID MAPS 5,669, PubChemLite 44,570. They were
  not added as candidates, because validation cannot measure that: every validation truth is labelled.
- Inference: `ForwardReranker` loads `members.parquet` (ChEBI or PubChemLite members, 5 MB) from the GLACIER folder
  and appends the three columns to the union inputs. Built by `build_glacier_dataset.py --members` (rule 5) into
  `outputs/kaggle/glacier-rerank-v5/dataset`. A one-molecule CPU check with the gate forced to 1.01 produced a valid
  submission.

## Version 5 on the joint model's de novo list (2026-11-15)

`scripts/adhoc/probe_joint_v5_rerank.py`, run in the Kaggle CPU kernel `claverru/casmi-joint-v5-refit-cpu` (staging
`outputs/kaggle/joint-v5-refit`, report `result/joint-v5/report.json`). It takes the open-regime union of
`modular-pipeline/joint-novo/v4-64` (version 4 refitted on the joint model's 64-sample lists, gated scorer
included) and adds the version 5 memberships. It also tests one new union feature, `generated listed`: the table's
`novo_share × in_fingerprint`, nonzero when a generated structure is also in the fingerprint list's top 25. Same 990
molecules, folds and board weighting.

| Joint list, 64 samples, 5-fold | board-like ↑ | board class 1 ↑ | board class 2 ↑ | board class 3 ↑ | weighted, all rows ↑ |
|---|---|---|---|---|---|
| Version 4 (= `v4-64` "v3 + bet 4 + MIST") | .415 | .754 | .550 | .155 | .514 |
| + generated listed | .415 | .754 | .548 | .155 | .513 |
| **Version 5 (+ ChEBI, PubChemLite, annotations)** | **.426** | .754 | .566 | .166 | **.520** |
| Version 5 + generated listed | .427 | .754 | .570 | .166 | .520 |

- **Version 5 adds 1.0 board-like on top of the joint list** (.415 → .426), as it did on the submission's list
  (.391 → .402). The two gains stack.
- **`Generated listed` adds nothing**: −.001 on version 4 and +.001 on version 5. Its weight is −.65 on version 4
  and +.19 on version 5. The feature is very selective: nonzero for 22.8% of truths against 0.08% of candidates.
  But the scorer's score, which the union already uses, carries that signal. Closed.
- Weights, all rows, version 5: chebi 1.31, pubchemlite .42, annotations 1.26.

## ICEBERG port and rule 6 (2026-11-15)

For an A/B submission: submission 12 plus ICEBERG, nothing else changed
([hand-off](../../validation/submissions/submission-iceberg.md)). Competitors report that ICEBERG adds little locally and much on
the board; our validation does not track the board for spectrum-reading evidence
([gap to the top](../review/2026-11-15-gap-to-top.md)), so nothing below is fitted on it.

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

`IcebergChannel` in `src/enveda_casmi/inference/forward_rerank.py` (and the v9 overlay of the version 4 file):

- **Scope:** open-regime molecules (best spectral cosine below .90, as GLACIER) with at least one [M+H]+ spectrum
  (ICEBERG failed on [M+Na]+, [above](#iceberg-msg_all)); the top 25 of the final order (the union order of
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
did ([bet 1](forward-model-bets.md#bet-1-readouts))? The released fragment generator is kept; only the intensity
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
20261101), as run; their `--held-out` set is superseded by [data splits](../../ongoing/data-splits.md):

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
