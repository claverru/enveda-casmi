# Validation protocol

- **Folds.** A structure's fold is the first four bytes of the SHA-256 of its metric key modulo
  `validation.fold_count`. All spectra of a structure share a fold across libraries, and the
  assignment does not depend on row order or on the Python, NumPy or Polars version.
- **Held-out spectra.** The fold's spectra from `validation.libraries` with a test adduct and a
  precursor error within `spectra.max_precursor_error_ppm`, computed from `neutral_mass` and the
  structure's mass because the raw `precursor_error_ppm` is a proton off on formate rows. Other
  libraries stay out of
  validation; `enveda-180` and MSnLib would dominate it with chemistry and instruments unlike
  the test set. Peak-count filtering applies to training only.
- **Pseudo-molecules.** One per structure and library, approximating a test molecule that was
  measured several times. Spectra are drawn at the training set size, median 3 and at most 16,
  fixed per pseudo-molecule, to match the test.
- **Held-out set.** Every `enveda-np-examples` pseudo-molecule in the fold, the closest match to the
  test set, then a seeded random sample of the others up to `validation.held_out` (2,048), in
  that order (`fold_rows` in `training/lightning.py`). Training anti-joins every held-out
  structure; the rest of the fold trains.
- **Validated sample.** The first `validation.molecules` of the held-out set (512 in fine-tunes,
  503 listed rows; 2,048 in encoder-only screens and re-validations, 2,008 rows), because
  generation is much slower than a forward pass. Smaller samples are nested in larger ones, so a
  re-validation at 2,048 scores exactly the held-out set and nothing the run trained on.
  `validation.molecules` above `validation.held_out` is refused, and
  `scripts/adhoc/validate_checkpoint.py` refuses a checkpoint that held out fewer molecules than
  requested (a checkpoint without `held_out` held out its `molecules`). Since 2026-11-09 the 503
  and 2,008 sets are unchanged and fine-tunes train on the screens' training set (260,550
  structures); before it, fine-tunes trained on the 1,536 molecules of the 2,048 outside their 512, so
  re-validations of those checkpoints at 2,048 are contaminated
  ([code review](../research/review/2026-11-09-code-and-direction.md#11-re-validation-scores-trained-molecules-high)).

## Scores

| Metric | Meaning |
|---|---|
| `val/truth_rate` | Decision metric: mean share of a molecule's samples that are the true structure (p̂); split by relatives and novel molecules from the per-molecule rows |
| `val/mrr25` | MRR@25 on the metric key, with candidates ranked by how many samples produced each structure (formula matches first); there is no ranker yet |
| `val/mrr25_np` | `val/mrr25` on `enveda-np-examples` only, about 60 molecules per fold, so noisy |
| `val/found` | Share of molecules whose true structure appears among the candidates |
| `val/bit_precision`, `val/bit_recall`, `val/rare_recall` | Share of the top 64 predicted bits that are true, of true bits among them, and of true rare bits (training frequency under 5%) among them |
| `val/strength_true`, `val/strength_false`, `val/mass_ratio` | Mean predicted probability of the true and false tokens among the top 64, and the sum of probabilities over the true on-bit count |
| `val/gate_true`, `val/gate_false`, `val/gate_auc`, `val/strength_auc`, `val/true_closed`, `val/false_closed` | The learned gate on the 64 bit tokens: mean gate of true and false tokens, per-molecule AUC of the gate and of the plain strength (true against false tokens; molecules with only one class dropped), and the share of true and false tokens with gate < .2 |
| `val/formula_top1`, `val/formula_top5` | True formula ranked first, or in the top five, among those fitting the mass |
| `val/formula_listed` | True formula among those fitting the mass |
| `val/valid_fraction` | Samples that RDKit can parse as one molecule |
| `val/formula_match_fraction` | Samples whose hydrogens also match the drawn formula |

Each validation epoch also writes per-molecule rows (structure, nearest training similarity, size, found, truth rate,
bit metrics, formula rank) to `fold-N/validation/epoch-E.parquet`.

Random guessing scores about 0, because generation has no candidate pool to fall back on.

## What this does and does not measure

Held-out structures were never trained on, so the score estimates generating unseen molecules,
the situation of Classes 2 and 3 without a database. Close analogues of a held-out structure may
stay in training, which flatters Class 3. Class 1 is understated, because the model never sees
validation structures while it may see Class 1 test structures. The class mix is unknown.

Calibrating this against the public leaderboard is still to do.

## Noise

- `val/found` on 503 molecules has a standard deviation near .7 points at 2.5%, so small gaps are noise
  ([corrected-validation notes](../ongoing/autoresearch/corrected-validation.md#notes)).
- Rerunning `dropout-e5`'s validation with other sampling seeds found 9 molecules against 21 at training validation
  with the same weights, so found varies far more between sampling seeds than between molecules alone.
- One seed on 512 molecules: about ±.015 MRR between identical runs and about ±.02 between consecutive validation
  epochs, so MRR differences under about .01 are reported as level
  ([fine-tuning night](../ongoing/autoresearch/finetuning-night.md)).

## History

### Validation changed on 2026-11-02

Metrics from later runs are not comparable with the
[early iterations](../ongoing/autoresearch/early-iterations.md). `fold_rows` now computes the
precursor error itself, keeping 53,986 more rows and all formate spectra. Validation spectra are
drawn at the training set size instead of the first 16, and training drops exact repeats of a
structure's top 100 peaks. `just novelty` lists the 15,473 of 268,643
structures absent from PubChem and COCONUT, a Class 3 proxy kept out of validation until retrieval
exists, because without retrieval every held-out structure is equally unseen.
