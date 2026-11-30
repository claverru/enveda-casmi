# Validation protocol

- **Folds.** A structure's fold is the first four bytes of the SHA-256 of its metric key modulo
  `validation.fold_count`. All spectra of a structure share a fold across libraries, and the
  assignment does not depend on row order or on the Python, NumPy or Polars version.
- **Roles (from 2026-11-20).** One role table, `data/prepared/roles-v1-b3578b55c159/roles.parquet` (built by
  `scripts.tools.build_roles`, read by `role_rows` and `role_table` in `training/lightning.py`), assigns every
  structure: hold-out is hash fold 0 whole plus the Multiplex replay molecules, training is the rest; the 4 hold-out
  structures sharing an InChIKey first block with training moved to training, so no structure, metric key or first
  block is in both. Rule, slices and per-training use: [data splits](../data/data-splits.md). The old seeded
  2,048-molecule draw (`fold_rows`, `validation.folds`, `validation.libraries`, `validation.held_out`) is gone.
- **Training rows.** Training-role spectra with a known adduct, a precursor error within
  `spectra.max_precursor_error_ppm` (computed from `neutral_mass` and the structure's mass, because the raw
  `precursor_error_ppm` is a proton off on formate rows) and at least `spectra.min_peaks` peaks, duplicates of the
  same structure's peaks removed.
- **Read fold.** Hold-out inner fold 0 ((split_hash // 5) % 5), labelled structures only, with the 332 timsTOF
  held-out and the 59 natural products placed in it: 11,187 structures, ordered `enveda-np-examples` first, then
  non-`enveda-180`, then the rest, by a hash. Every library reads; slices decide.
- **Validated sample.** The first `validation.molecules` structures of the read order, their test-adduct spectra
  within `generation.mass_tolerance_ppm`; smaller samples are nested in larger ones. Pseudo-molecules stay one per
  structure and library, spectra drawn at the training set size (median 3, at most 16). Reads before 2026-11-20
  used the old draw and are not comparable with reads on the read fold. Query rows keep their measured adduct and precursor, like the
  test; reads before 2026-11-24 used the training-row adduct correction, which could carry the truth's mass
  ([data rules](../data/data-rules.md#rules)).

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

Leaderboard calibration lives in [local-board-calibration.md](../research/evaluation/local-board-calibration.md) (stack, subs 1–22) and [ranker-board-calibration/ood-validation.md](../research/evaluation/ranker-board-calibration/ood-validation.md) (one-model ranker 2-stage external OOD framework).

## Accepting a change

From 2026-11-16 (user): a change that improves its decision metric is kept. There are no invented go bars, such as
"baseline + 1.5 SE", for a single run: a consistent positive point estimate on the decision metric across its
groups (all, novel, relatives) counts as an improvement. A change is rejected only when the decision metric falls,
or when another metric the decision depends on falls clearly. A trade-off between two such metrics (found@16 up,
p̂ down) is settled by measuring at the shipping condition (64 de novo samples, then the submitted ranking), not
by a bar.

## Noise

- `val/found` on 503 molecules has a standard deviation near .7 points at 2.5%, so small gaps are noise
  ([corrected-validation notes](runs/corrected-validation.md#notes)).
- Rerunning `dropout-e5`'s validation with other sampling seeds found 9 molecules against 21 at training validation
  with the same weights, so found varies far more between sampling seeds than between molecules alone.
- One seed on 512 molecules: about ±.015 MRR between identical runs and about ±.02 between consecutive validation
  epochs, so MRR differences under about .01 are reported as level
  ([fine-tuning night](runs/finetuning-night.md)).

## History

### Validation changed on 2026-11-02

Metrics from later runs are not comparable with the
[early iterations](runs/early-iterations.md). `fold_rows` (removed 2026-11-20; `role_rows` keeps the rule) computed the
precursor error itself, keeping 53,986 more rows and all formate spectra. Validation spectra are
drawn at the training set size instead of the first 16, and training drops exact repeats of a
structure's top 100 peaks. `just novelty` lists the 15,473 of 268,643
structures absent from PubChem and COCONUT, a Class 3 proxy kept out of validation until retrieval
exists, because without retrieval every held-out structure is equally unseen.
