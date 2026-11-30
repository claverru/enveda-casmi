# MIST as a second fingerprint predictor (2026-11-14)

Can MIST (Goldman et al. 2023), which reads formula-annotated peaks, rank same-formula isomers better than our
encoder or add to it? CPU only, project environment; nothing trained on the GPU. Project revision `2227ec1` plus
working changes; MIST code `coleygroup/MIST` commit `48e339b` (2026-10-21).

## Verdict

- **Go.** The released MassSpecGym checkpoint trained with synthetic spectra (`mist_msg_aug.ckpt`) passes both
  bars on the 140 validation-300 [M+H]+ molecules outside MassSpecGym training: MIST alone .625 against the
  encoder's .588 (stored `fingerprint_rr`), and a no-fit fusion with the encoder .638, +.040 ± .026 over the
  encoder recomputed here (.598) and +.050 over the stored value. On the 77 novel molecules MIST adds +.082 ± .050
  alone and the fusion +.084 ± .038. GLACIER fine-tuned stays ahead (.713, novel .707).
- **The two predictors disagree usefully.** Spearman correlation of the truth's rank, MIST against the encoder,
  .43 (novel .40); the truth is first for 48% of molecules under either, 64% under one of them.
- **The real-only checkpoint (`mist_msg_noaug.ckpt`) is unusable:** isomer RR .117, near chance. It is not the
  port: on its own MassSpecGym validation fold it reaches fingerprint Tanimoto .18 (the aug checkpoint .44).
- **A wrong formula breaks MIST for that molecule, not on average.** The pipeline's top-1 formula (512-b3
  shortlist leader, simulated class 2) is wrong for 3 of 140 molecules (2.1%; novel 2 of 77); on those MIST's RR
  falls from .53 to .11, and overall from .625 to .616 (fusion .638 to .632). At the board's ~5% wrong formulas,
  expect about −.02 of MIST RR and about −.01 of fusion RR.
- **Sodium: no.** [M+Na]+ (26 molecules) .473 against the encoder's .678; the fusion (.564) is also below the
  encoder. The other positive adducts have 3-4 molecules each.

## Sources and licence

Read from the sources on 2026-11-14.

| Item | Source | Finding |
|---|---|---|
| Code | [coleygroup/MIST](https://github.com/coleygroup/MIST) `LICENSE.md`, `NOTICE.md`; based on [samgoldman97/mist](https://github.com/samgoldman97/mist) | MIT, © 2022 Samuel Goldman. Training code (`mist.train_scaled`, `configs/{noaug,aug}/msg.yaml`, `scripts/train_recipe.sh`) is in the repository |
| Weights | [Zenodo 10.5281/zenodo.23303289](https://zenodo.org/records/23303289) (2026-10-20, licence field MIT; linked from DiffMS's README as the MIST encoder checkpoints) | `mist_msg_aug.ckpt` (md5 `3e92179240e3043733627d720f4b7b86`) and `mist_msg_noaug.ckpt` (`80594e4dfd82d15fb32a3b186e686b6b`), EMA weights, 72.3M parameters |
| Training data | `configs/aug/msg.yaml`, Zenodo description | MassSpecGym (MIT) train fold, plus for `aug` 78.45M GLACIER-simulated spectra of the "refined 4M" MassSpecGym molecule collection, simulated with `glacier_msg.ckpt` (ms-pred GLACIER trained on MassSpecGym, MIT). No NIST, no SIRIUS |
| Peak annotation in training | `msg_all.tar.gz`: `subformulae/no_subform.hdf5` | ms-pred `01_assign_subformulae.py --use-all`, which stores raw peaks with empty formulas; MIST's own `assign_subformulae` (20 ppm) then labels them. No SIRIUS code or output |
| CANOPUS (NPLIB1) checkpoints | same record | Not downloaded: CANOPUS data comes from the SIRIUS team |

Verdict: allowed. The organisers name "MIST MIT checkpoints" as allowed, and these come with their training code
and permitted data. Downloads are in `data/external/mist/` ([registry](../../data/registry.md)).

**What it predicts.** 4,096-bit Morgan, radius 2, no chirality, RDKit `GetMorganGenerator(radius=2, fpSize=4096)`
on `MolFromSmiles` of the label SMILES, unfolded: the same generator and bit layout as ours. Our structures are
fingerprinted after canonical tautomerisation, which MIST's labels are not; the candidates here use ours.
Probabilities come from sigmoids trained with a cosine loss and are not calibrated: MIST thresholds them by
matching the total on-bit count on validation (.19 for `aug`).

**Inputs.** Each spectrum is at most 11 tokens: the precursor formula (CLS) and the ten strongest peaks with a
subformula, each as element counts plus intensity, and one adduct for the spectrum. No m/z, no collision energy;
the instrument input exists but is switched off (`embed_instrument: false`), so timsTOF needs no mapping. The
adduct one-hot has 7 positive ions, but MassSpecGym trains only [M+H]+ and [M+Na]+.

## Port

`src/enveda_casmi/mist/` (MIT notices in its `LICENSE`): plain torch, inference and training paths.

- `model.py`: `Mist.released(path, device)` converts the release (input columns of the 8 absent elements, the
  zeroed difference and instrument columns removed; adduct and token-type one-hots become embeddings);
  `Mist.load` reads `finetune_mist.py` checkpoints; `predict` batches. Adduct rows cover our ten test adducts;
  the four negative ones start from [M+H]+'s. Padding is any token with intensity 0.
- **Equivalence:** against the original `ScaledMIST` on 512 MassSpecGym validation rows, largest probability
  difference 1e-7 (`noaug`) and 3e-6 (`aug`). CPU speed 200-245 spectra/s at 4 threads. One-off check against the
  clone in `outputs/experiments/mist/coleygroup-mist`; the script was not kept.

## Annotation

`enveda_casmi.mist.annotation.annotate`, a reimplementation of MIST's `featurizers.assign_subformulae` and
preprocessing:
- Peaks above the precursor m/z + 1 dropped, intensities normalised to the maximum and square-rooted, the 50
  strongest above .001 kept.
- One sorted table per formula of all subformulas (heavy-atom combinations × hydrogen counts up to the RDBE
  limit, `lru_cache`), `searchsorted` for every peak of every spectrum with that formula and adduct at once;
  assigned when the error is under 20 ppm of max(m/z, 200). This equals MIST's rule, which rounds the hydrogen
  count for each heavy combination and takes the nearest.
- The ten strongest assigned peaks follow the CLS token. Adduct masses are built from element masses and the
  electron, so MIST's seven ions match exactly.
- **Equivalence:** on 2,997 MassSpecGym validation spectra rebuilt from the released raw peaks, 98.6% of spectra
  get exactly the cached tokens; the rest differ only in which of two equal-intensity peaks fills the tenth slot.
- **Throughput:** 31,600 spectra/s on one CPU process (1,605,333 training spectra in 51 s); 9,000-13,000/s on the
  small validation sample, where every formula is new.
- On our spectra the true formula assigns 7.5 fragment tokens per validation spectrum and 9.1 per training
  spectrum; 0.7% of training spectra have none.

## Kill test

`scripts/adhoc/probe_mist_isomers.py`, output `outputs/experiments/mist/kill-test/` (`summary.json`,
`molecules.parquet`). Molecules: validation-300 outside MassSpecGym training (membership as in
`read_glacier_finetune.py`). Each molecule's MIST probabilities are averaged over its spectra of one adduct, and
its ~30 mined same-formula candidates are ranked by cosine to their Morgan bits (MIST's retrieval scoring), ties
against the truth. The encoder column is recomputed on CPU from `encoder-screen-512-gems-3p` (memory as saved;
bit recall .715 against the saved validation's .716, formula top-1 .90 both) so the fusion has per-candidate
scores; fusion ranks by the sum of the two log ranks. GLACIER is the fine-tuned read
(`finetune-reads/final`).

### Isomer reciprocal rank ↑, [M+H]+

| Molecules | n | Encoder (stored) | Encoder (recomputed) | GLACIER fine-tuned | MIST aug, true formula | MIST aug, predicted formula | Fusion, true | Fusion, predicted | MIST noaug |
|---|---|---|---|---|---|---|---|---|---|
| All | 140 | .588 | .598 | **.713** | .625 | .616 | .638 | .632 | .117 |
| Novel (nearest < .7) | 77 | .458 | .477 | **.707** | .560 | .555 | .562 | .551 | .105 |

Paired differences (± standard error): MIST − encoder +.027 ± .036 (novel +.082 ± .050); fusion − encoder
+.040 ± .026 (novel +.084 ± .038); MIST − GLACIER −.088 ± .038 (novel −.148 ± .051).

### Fingerprint quality against the truth, [M+H]+

Encoder Tanimoto at probability .5; MIST at its calibrated threshold. Bit recall and precision as `val/bit_recall`
and `val/bit_precision` (top 64 bits).

| Molecules | Metric | Encoder | MIST aug, true formula | MIST aug, predicted formula | MIST noaug |
|---|---|---|---|---|---|
| All | Tanimoto ↑ | .484 | .491 | .489 | .177 |
| All | Cosine ↑ | .711 | .687 | .684 | .409 |
| All | Bit recall ↑ | .715 | .690 | .687 | .381 |
| All | Bit precision ↑ | .492 | .475 | .473 | .257 |
| Novel | Tanimoto ↑ | .356 | .427 | .425 | .173 |
| Novel | Cosine ↑ | .615 | .638 | .634 | .407 |
| Novel | Bit recall ↑ | .614 | .640 | .637 | .372 |
| Novel | Bit precision ↑ | .414 | .436 | .433 | .251 |

MIST's fingerprints are about as good as the encoder's overall and better on novel molecules (Tanimoto +.071 ±
.023), where the encoder's kNN prior is weakest.

### Other positive adducts (released `aug`, true formula)

| Adduct | n | Encoder (recomputed) | MIST aug | Fusion |
|---|---|---|---|---|
| [M+Na]+ | 26 | .678 | .473 | .564 |
| [M+NH4]+ (untrained ion) | 4 | .648 | .329 | .454 |
| [M+K]+ (untrained ion) | 4 | .648 | .549 | .643 |
| [M-H2O+H]+ (untrained ion) | 3 | .233 | .390 | .407 |

### Leakage

The 140 molecules are outside MassSpecGym's training fold, so MIST saw no real spectrum of them. The `aug`
checkpoint may have seen GLACIER-simulated spectra of some of them through the refined-4M collection (structures
only, not checked: the 12 GB synthetic archive was not downloaded); a hidden-test class-2 structure is in the same
position, since it is in PubChem.

## Fine-tune

Plan, profile, commands and readouts in [MIST fine-tune](../../validation/runs/mist-finetune/INDEX.md).

## Public FPNet on the same isomers (2026-11-15)

Is the public notebooks' fingerprint model better than ours on equal footing? Same probe, molecules, candidates and
spectra as the kill test (`probe_mist_isomers.py --fpnet`), output `outputs/experiments/mist/isomer-readout/`.
Offline diagnostic only: the weights and code sit in `outputs/analysis/fpnet/` and nothing of theirs enters our
pipeline.

**Verdict: worse on [M+H]+, the bulk of the test.** Leak-free FPNet ranks the truth among same-formula isomers at
.569 against our 66k MIST fine-tune's .705 (−13.6 ± 3.5 points; novel −10.0 ± 4.9, relatives −18.0 ± 4.9) and
level with our encoder (−3.0 ± 3.7). Adding it to MIST by rank fusion lowers MIST (.685, novel .614). The one
place it leads is [M-H]- (18 molecules): .530 against MIST's .440 and the encoder's .416 (+9.0 ± 7.4 over MIST),
and its rank fusion with the encoder is the best negative-mode read here (.551); too few molecules for a decision,
but the direction is consistent with MIST's weak negative mode. [M+Na]+ (26): .599, between MIST (.589) and the
encoder (.678).

### What FPNet is

| | FPNet (public, Ahmed Berat Özer's architecture; fold-safe checkpoints by Dmitrii Gluzdov) | Ours (MIST fine-tune; encoder) |
|---|---|---|
| Input | Up to 160 raw peaks (m/z and neutral-loss sinusoidal embeddings, √intensity), precursor m/z, adduct (60-way), collision energy, polarity, merged-spectra count; no formula | MIST: precursor formula and the ten strongest annotated subformulas, needs the formula; encoder: our peak transformer with kNN memory |
| Fingerprint | 10,226 bits selected from 20,519 raw: ECFP4 4,096, ECFP6 4,096, FCFP4 2,048, RDKit path-6 2,048, atom pairs 2,048, torsions 2,048, MACCS 167 (`fp_bits.npy`); no tautomer canonicalisation | Morgan r2 4,096 |
| Loss | Softmax over the truth and 63 pool candidates within 10 ppm, score `f · z` on logits, + BCE (stays at .69: the probabilities are not trained) + 0.1 element-count head | MIST: cosine + soft Tanimoto + folded cosines; encoder: BCE plus retrieval |
| Size, training | 8 layers, d 512, 50M parameters; 82,855 steps of 256 spectra, merge augmentation p .3, peak dropout and jitter; competition `train.parquet` only, all libraries | MIST: MassSpecGym + 78M simulated, then our labelled spectra |
| Scoring | `f · z` with `z` = mean of the single-spectrum logits averaged with the merged-spectrum logits (`engine.py`) | cosine of probabilities |

The public pipeline runs `fpnet_full1` (trained on every structure, including the panel) in its main engine and
FPNet A+B plus half the fold-safe fold-0 logits in its PubChem channel. Every public checkpoint but the fold-safe
five saw our validation molecules, so only those five give a leak-free read.

### Leakage

- Dataset `dmitriigluzdov/casmi26-fold-safe-fpnet` (five checkpoints, competition terms, non-commercial): model k is
  trained without identity fold k of `dmitriigluzdov/casmi26-identity-disjoint-validation-folds`
  (`structures.parquet`, `fold_identity`) and without every identity group of an `enveda-np-examples` structure.
- Each molecule is read by the model k for which every folds row matching its raw or metric key has fold k or is
  a panel group; all 140 [M+H]+ structures (and every other row, 201 of 201) were assigned.
- **Check that the port reads the spectra:** the same 140 molecules through a model that did train on them give
  .725 against .569, so the input path works and leakage would have inflated FPNet by 15.6 points.
- **Equal footing:** each molecule's nearest training structure (Tanimoto, our 4,096-bit fingerprints) is a median
  .667 for FPNet's training set and .675 for ours; 76 of the 77 novel molecules are novel to both (FPNet .510,
  66k MIST .612). Its training set is 80% of the labelled structures, ours about 99%; MIST also saw MassSpecGym
  and simulated spectra, which these molecules are outside of (real spectra).

### Isomer RR ↑ and bit quality

True formula for MIST; candidates as the kill test (about 29 same-formula isomers each). "Shared R-precision":
on the Morgan r2 bits FPNet predicts (its ECFP4 block, the same generator as ours), the share of the molecule's top
|true| bits that are true.

| [M+H]+ | n | FPNet leak-free | MIST 66k | MIST rank loss | Encoder | FPNet + MIST 66k fusion | FPNet + encoder fusion |
|---|---|---|---|---|---|---|---|
| All | 140 | .569 | .705 | **.712** | .598 | .685 | .595 |
| Novel | 77 | .516 | .617 | **.625** | .477 | .614 | .489 |
| Relatives | 63 | .633 | .812 | **.819** | .746 | .772 | .724 |
| Shared R-precision, all | 140 | .285 | .743 | .754 | .697 | | |

| Other adducts | n | FPNet | MIST 66k | Encoder | FPNet + encoder fusion |
|---|---|---|---|---|---|
| [M+Na]+ | 26 | .599 | .589 | **.678** | .664 |
| [M-H]- | 18 | .530 | .440 | .416 | **.551** |
| [M-H]- novel | 15 | .494 | .391 | .360 | **.521** |

FPNet's bit-level numbers (R-precision .285, Tanimoto at .5 .20, cosine .43) are not a quality read: its BCE never
trains, so a bit's logit is only meaningful as a weight between candidates that differ in that bit. Compare it on
rank only.

### Why it is behind on [M+H]+

- **Objective without isomers.** Its negatives are random pool structures within 10 ppm, mostly other formulas,
  where element counts in the m/z pattern separate them; on its own split it ranks 68% first in such windows
  (median 95 candidates). Same-formula isomers, the class-2 problem, are a small share of those negatives.
- **No formula input.** MIST conditions every token on a subformula of the true formula; FPNet must infer it.
- **No simulated data.** MIST's release saw 78M simulated spectra (real-only .117 here); FPNet saw the competition
  spectra only.
- **Where it helps:** raw m/z and neutral losses, collision energy and every adduct as an input, and a wider
  substructure vocabulary (atom pairs, torsions, paths). That is the plausible reason it beats MIST in negative
  mode, where few subformula tokens annotate.

Ideas worth keeping, not code: a negative-mode fingerprint read beside MIST (the encoder + FPNet fusion is the best
[M-H]- read on 18 molecules; a larger negative-mode set would decide it), and same-formula hard negatives, which
neither model's loss uses today.

### Command

About 5 minutes on CPU; new MIST checkpoints go in `--finetuned`. As run on `validation-300`; new reads use the read fold of
[data splits](../../data/data-splits.md):

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 nice -n 19 .venv/bin/python scripts/adhoc/probe_mist_isomers.py \
  --config configs/baseline.yaml \
  --encoder outputs/training/encoder-screen-512-gems-3p/fold-0/checkpoints/last.ckpt \
  --checkpoints '["data/external/mist/mist_msg_noaug.ckpt","data/external/mist/mist_msg_aug.ckpt"]' \
  --finetuned '["outputs/experiments/mist/finetune-all-adducts-66k/checkpoints/final.ckpt"]' \
  --calibration data/external/mist/compact/data/compact/msg/val/part_00000 \
  --data outputs/experiments/forward-models/validation-300 \
  --massspecgym outputs/experiments/forward-models/massspecgym/labels.parquet \
  --shortlist outputs/experiments/forward-models/rerank-512-b3/shortlist.parquet \
  --glacier outputs/experiments/forward-models/finetune-reads/final/molecules.parquet \
  --fpnet outputs/analysis/fpnet/fold-safe --fpnet-code outputs/analysis/fpnet/v3-models \
  --fpnet-folds outputs/analysis/fpnet/folds/structures.parquet \
  --output outputs/experiments/mist/isomer-readout
```

Copy `encoder.npz` and `thresholds.json` from an earlier output folder to skip the encoder pass and the released
thresholds; the `--fpnet*` flags are optional (the parquet read of the raw peaks peaks at about 5 GB of RSS).

## Scripts

- `scripts/adhoc/probe_mist_isomers.py`: kill test and the fine-tune readout (`--finetuned`).
- `scripts/adhoc/build_mist_annotations.py`: the annotation cache.
- `scripts/adhoc/finetune_mist.py`: the fine-tune.
