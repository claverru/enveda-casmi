# Split design, 2026-11-20

> Superseded by the decided spec [data splits](../../ongoing/data-splits.md) (2026-11-20); kept as background.

How the labelled data is split today, what each use needs, and one design. Read-only: docs, code, logs and manifests;
nothing run, no parquet opened. Tags: **[code]** read in `src/` or `scripts/`, **[local]** in our docs or logs,
**[reported]** third party, **[inference]** my reasoning or arithmetic, **[est.]** estimate.

## Verdict

- **Keep validation exactly as it is.** The 2,048 fold-0 molecules, their order and the nested 503 / 2,008 reads are
  sound and every past number hangs on them.
- **The weak split is the ranker's set (tier A).** It was drawn half Enamine by construction, by a seeded draw over
  structure ids, and it reaches each script as a parquet flag. The encoder fine-tune ran before it existed and
  trained on it; because that script has no such flag, the training-length rerun as written repeats the leak.
- **One fixed stacking set beats K-fold here.** K-fold costs about 65 h of GPU for the models and more for the
  ranker's caches, and is void at every joint swap. No local read says the ranker lacks molecules; they say it lacks
  the board's kind.
- **Design: one key-based hold-out with three roles (validation, stacking, training), defined in one place.** The
  stacking set is tier A frozen to keys, plus the non-Enamine timsTOF molecules of one hash bucket (about 1,900
  [inference], to count). No scaffold re-keying.
- **Land it before the next training-length run.** Those runs retrain the encoder fine-tune, MIST, GLACIER and the
  joint model anyway, so the fix costs no extra training. Only ICEBERG is extra, and only if the ranker keeps its peaks.
- **Natural-product scarcity is not a split problem:** 245 `enveda-np-examples` structures exist.

## Uses and what is wrong today

Ranked by plausible board cost [inference]; none of the sizes is measured.

| # | Use | Today | What is wrong |
|---|---|---|---|
| 1 | Ranker training and its held-out read | Tier A: 20,000 molecules (19,487 structures), `molecules // 2` from `enveda-180` and the rest [code, `mine_isomer_negatives.py:228-233`]; 16,313 after the MassSpecGym block, which removes only non-Enamine molecules, so about 61% Enamine [local, inference] | Not the board's kind: at most 136 timsTOF natural products, 10 `enveda-np-examples` [local]. The leader decision is learned at Enamine's twin rate (.139 of timsTOF class-2 lists) against .288 on the 59 natural products [local, external truths] |
| 2 | Upstream out of sample "as at test" | GLACIER, ICEBERG, MIST and the joint fine-tune exclude `held_out.parquet` (21,377 structures); the encoder fine-tune goes through `fold_rows` only and trained on tier A [code] | Tier A lists are easier than validation: novel class-2 truth listed .940 against .817, de novo found .502 against .327 [local, follow-ups]; part leak, part Enamine |
| 3 | Inference decision reads (board-like, check 3) | Validation tables | 345 of 349 novel class-2 rows are not timsTOF; 30 undocumented COCONUT rows; 24-26 class-1 rows [local]. The split cannot fix validation; it can supply a larger timsTOF held-out read |
| 4 | Fine-tune decision reads and cooldown picks | 503 / 2,008 of fold 0 | Sound. The plan's "shipped recipe (held-out structures)" would retrain the encoder on tier A again [local, `training-length.md`] |
| 5 | Reproducibility | Tier A exists only as a saved parquet from `generator.choice` over rows sorted by structure id [code] | Same fault as the old validation hold-out: a structures rebuild cannot redraw it [local, data rules] |
| 6 | Shipped models | The joint checkpoint ships as trained (hard link) and only its bank is refilled with everything [code, `export_joint.py:63`, `108-110`]; the same assumed for MIST, GLACIER and ICEBERG [inference] | Beyond validation, the shipped weights miss tier A's 19,487 structures (7.1%), 10,000 of them timsTOF Enamine. The stack pays this for the ranker's sake |
| 7 | Clean eval sets | The 332 and the 59 are fold-0 held-out molecules; E180 and spike-ins are external | Sound. `build_timstof_heldout.py` reads the third return of `fold_rows`, so that return must not grow [code] |
| 8 | Analogue leakage | Hash by metric key, which is already the first InChIKey block of the canonical tautomer; exclusions also match the raw key [code] | Handled by reporting novel rows (nearest training Tanimoto < .7; 924 of 2,008 [local]). "All rows" flatter class 3 |
| 9 | Model selection | ICEBERG's early-stopping fold is 4,000 tier A structures [local] | The model is picked on ranker-training molecules. Small |
| 10 | Fold machinery | `fold_count: 5`, `folds: [0]`, a fold argument in about 45 call sites, nothing trains per fold [code] | Dead option, with one live use to rewrite first: `build_mist_annotations.validation_keys` loops over all five folds' held lists [code] |

Added to the brief's list: 5, 6, 9, 10 and the MassSpecGym block (in 1). Bank and analogue-store membership is set
per world at list build, not by the split.

## Design

### One hold-out, three roles

One function in `training/lightning.py` gives every labelled structure a role. Every training script reads it; the
`--held-out` parquet flags and the fold argument go. The design is [inference] on the [code] facts above.

| Role | Members | Who excludes it |
|---|---|---|
| Validation | Unchanged: `held_ranks` on fold 0, `enveda-np-examples` first, 2,048 | every model, the ranker, every fit |
| Stacking | Tier A's 19,487 structures as a frozen key list (metric key and raw key), plus the additions below | every upstream model and its early stopping; the ranker trains and reads on it |
| Training | Everything else | — |

- `fold_rows` keeps returning the validation list as its third value, so the 332 set, the evaluation bank and
  `validate_checkpoint.py` do not move. Its training rows and the training-time bank drop validation and stacking.
- The key list lives in `data/prepared/` with a registry entry, built once from the saved `molecules.parquet`.
  Matching stays by structure, metric key and raw InChIKey block, as `finetune_glacier.training_rows` does today.
- Early stopping and cooldown picks read validation rows, never stacking rows.

### Stacking set: members

- **Keep all of tier A.** ICEBERG, GLACIER and MIST already hold it out, its caches exist, and its 14,277 / 2,028
  ranker split stays, so held-out tier A reads stay paired.
- **Add by rule, not by share:** every molecule of hash bucket 1 that is outside `enveda-180` and has timsTOF spectra
  with a test adduct (GNPS `ToF` and `enveda-np-examples`), minus any key of an evaluation set (spike-ins). About
  1,850 GNPS and 47 natural products [inference: 244 of validation's 1,154 GNPS molecules are timsTOF; 245
  natural-product structures over five buckets], fewer after the MassSpecGym block. One in eight of them, by hash,
  joins the ranker's held-out part.
- **Composition that follows** [inference]: about 18,000 usable molecules; Enamine about 55% (61% today); non-Enamine
  timsTOF about 2,000 against about 500 today (3,038 GNPS molecules × 21%, before the block); `enveda-np-examples`
  about 57 against 10.
- **Why this kind.** It is the board's instrument without Enamine chemistry. Removing Enamine alone read worse on
  validation (`no-enamine-e4`) [local, follow-ups]; with no other timsTOF class-2 lists the model may learn "timsTOF
  means class 1" [inference, the follow-ups' hypothesis].
- **Why one bucket, and no larger set.** Upstream still trains on four fifths of the scarce non-Enamine timsTOF
  molecules. `full-multiplex-e4` added 6,973 unseen truths for +1.0 on validation class 2 [local], the 50% against
  100% read of tier A was never run, and cache cost is linear in molecules.

### Seen state by model

| Model | Class 1 truth at test | Class 2 / 3 truth at test | Stacking truth today | After |
|---|---|---|---|---|
| Encoder weights | saw its reference spectra | unseen | **saw the query spectra** | unseen |
| MIST, GLACIER, ICEBERG, joint fine-tune | saw | unseen | unseen | unseen |
| Decoder pretraining | — | class 2: saw the structure (pool row) | never saw it (labelled structures excluded) | same |

- Exclusions are [code]; the decoder row is [local, ranker data]. The split fixes row 1. Row 3 is the reverse of the
  board's class 2 and no split of labelled data can fix it; only pool-row truths can (E180, Multiplex).
- Class-1 lists from structures the models never saw differ from test class 1; checked on 2026-11-19 and set aside
  (the ranker loses seen and held-out groups alike) [local, ranker against the champion].

### Fixed set against K-fold

- **Models:** at least 8 h a fold without ICEBERG [est., one-model ranker §3] and about 5 h more with it [est. from
  its epoch times]: about 65 h for five folds, again at every joint swap and every training-length pick.
- **Caches, the real limit:** the masked de novo draw took 7,239 s for 16,305 molecules and the ICEBERG store 8 h
  for 22,236 [local]. For 273,615 molecules that is about 34 h and 100 h [inference]. The ranker could not use the
  out-of-fold molecules even if the models were free.
- **Evidence:** nothing local shows a gain from more molecules; composition and seen state are the located faults.

### Keying

No change. The metric key already merges tautomers and stereoisomers [code, `chemistry.py`]. Scaffold or cluster keys
would move every molecule and void every checkpoint, number and replay set [inference]. Report novel rows first.

## How each model holds it out, and the cost

Extra GPU is over the training-length plan. Script facts are [code]; hours are [est.] unless marked.

| Model | Where the hold-out enters today | Change | Extra GPU |
|---|---|---|---|
| GeMS-A and decoder pretraining | none: external spectra; PubChem and COCONUT structures without the labelled ones [local] | none | none |
| Encoder fine-tune | `fold_rows` in `MoleculeDataModule`: validation only | none in the script; `fold_rows` drops the stacking role | none, it retrains in the plan |
| MIST | `build_mist_annotations.py --held-out` (also `build_mist_decoys.py`, `build_mist_cf_annotations.py`) | flag replaced by the role; rows of the additions filtered from the annotation cache | none |
| GLACIER | `finetune_glacier.held_out_set`: `fold_rows` plus `--held-out` | reads the role | none |
| Joint fine-tune | `fold_rows` training rows joined to `build_joint_annotations.py` rows | follows `fold_rows` | none |
| ICEBERG | `build_iceberg_gen_data.py --held-out` through `finetune_glacier.training_rows`; early stopping on 4,000 tier A structures | reads the role; early stopping on validation rows | none while the set is tier A only. With the additions and ICEBERG peaks in the ranker: a retrain (about 5 h) and its store again (8 h [local]) |
| Ranker | `build_crossencoder_sets.py`, `build_crossencoder_lists.py --held-out` | read the stacking role | a joint pack (about 7 h) and a GLACIER store (1.5 h [local]) are due after the retrains anyway; the additions add about a tenth |

- **Code:** half a day, no GPU. **Shipped models** lose about 1,900 more structures (0.7%).
- **Reversal is not free.** The plan ships the picked cooldown branch with no retraining. If the ranker line stops
  before a model's run, that run sets the stacking role empty and the shipped model gets the 21,000 molecules. After
  the runs, handing them back means rerunning at the picked lengths, about 9 h (encoder 1.2, MIST 2, GLACIER 2,
  joint 4, from the plan's costs). So decide the stacking role with the ranker's time-box in view, before launch.

No longer comparable: encoder screens with earlier screens (their training set loses the stacking set; the
training-length encoder run is the new baseline); ranker levels across cache builds (already a rule). Validation
reads stay paired by molecule with every run since 2026-11-09.

## Migration order

1. **Count on CPU, then write the key list,** before the next training-length launch. Counts: bucket-1 non-Enamine
   timsTOF molecules by library, before and after the MassSpecGym block; how many of them ICEBERG's `data` rows hold
   (those absent need no ICEBERG retrain); tier A after the block by library and timsTOF flag (not on disk today).
2. **Role function and call sites**, flags removed. The plan's line becomes "the one hold-out", not "the shipped
   recipe's held-out structures".
3. **Training-length runs in the plan's order** (GLACIER and MIST, encoder fine-tune, decoder pass, joint), unchanged
   otherwise. A run already started on the old list stays valid for tier A members only.
4. **Ranker caches on the new chain**, tier A members first; held-out reads split by timsTOF and by Enamine.
5. **ICEBERG** only once the ranker's ICEBERG arms are read: retrain and rebuild the store if the peaks stay.

## Keep fixed

- The hash, the seed, `validation.libraries`, the `held_ranks` order, and the nested 503 / 2,008.
- The 990 molecules outside MassSpecGym, the 1,620-row step-5 table, tier A's membership and its 14,277 / 2,028 split.
- The 332, the 59, the E180 replay (1,954 and its 242), the spike-ins, the visible test.
- The novel flag, saved once per validation molecule. Fine-tune validation writes each molecule's nearest training
  similarity per run [local, validation protocol], so the novel split moves when the training set does.
- The MassSpecGym block, while MIST and GLACIER start from MassSpecGym weights.

## Not proposed

- A final refit on all data: a second chain with no clean read, and it changes the ranker's inputs after training.
- All `enveda-np-examples` in the stacking set: upstream would never see the test's own pipeline.
- A validation re-draw toward timsTOF: it breaks every pairing, and the 332 already gives that view.

## Literature, brief

- One held-out stacking set ("blending") is usual when base models are costly [reported, Wolpert 1992 and practice].
- MassSpecGym splits by MCES distance because structure-disjoint splits overstate accuracy [reported, Bushuiev 2024].
