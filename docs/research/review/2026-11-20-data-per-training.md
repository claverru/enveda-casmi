# Data per training, 2026-11-20

> Superseded by the decided spec [data splits](../../ongoing/data-splits.md) (2026-11-20); kept as background.

Which data each training uses, holds out and reads on, and whether it goes K-fold later, under the
[split refactor](2026-11-20-split-refactor.md) with Multiplex in. Read-only: docs and code; nothing run, no parquet
opened. Tags: **[code]**, **[local]** our docs and logs, **[inference]** my reasoning, **[est.]** estimate.
Preranking = every training that makes candidates or ranker inputs. Ranking = the one-model ranker.
"Training role" and "hold-out" are the refactor's roles (hold-out about 20,500 structures [est.] plus Multiplex's 8,033
replay molecules). "Read fold" = the hold-out's fold 0, non-Enamine, nested 512 / 2,048.

## Per training

| Training | Trains on | Holds out | Reads / picks its length on | K-fold later |
|---|---|---|---|---|
| **Preranking** | | | | |
| GeMS-A encoder pretraining | 41,951,922 unlabelled positive-mode spectra; nothing labelled [local] | nothing | pass count measured through the encoder fine-tune's read [local] | No: split-blind, train once |
| Decoder pretraining | PubChem and COCONUT structures absent from the labelled data; no spectra [code, `pretrain.py`] | nothing; labelled structures are already out | decoder benchmark (p̂, graph loss) on 1,024 fold-1 labelled structures with true fingerprints [code] | No: split-blind, 12.6 h a pass |
| Labelled encoder fine-tune (the screen) | Training role, every library and instrument; every known adduct, precursor error ≤ 20 ppm, ≥ 5 peaks, repeated peak lists dropped; the five validation libraries sampled 3× [code, `fold_rows`, config]. Multiplex: see notes | the whole hold-out, from its kNN memory too. Today only the 1,890 validation structures: the tier A leak | read fold: formula top-1, bit recall, true mass, retrieval; cooldown at every epoch from 3 | No: one chain with MIST and joint |
| MIST fine-tune | Training role, the ten test adducts, every library, both polarities, 4 spectra per structure × adduct × 10 eV band, spectra with 20 ppm subformulas [code]. Starts from MassSpecGym weights | hold-out, by structure, metric key and raw key | no validation while training [code]; cooldown branches on novel isomer RR, read fold | Not for the ranker. Its 2-fold for the decoder's bits is parked, see below |
| Joint fine-tune | MIST's rows whose structure has a decoder graph [code]; Multiplex only rows with no known isomer | hold-out | a 256-molecule read each epoch, logged, stops nothing [code]; cooldown from epoch 2 on novel p̂, p̂, true mass at 2,016 × 16, read fold | No: void at every swap |
| GLACIER fine-tune | MIST's rows without the subformula filter: test adducts, every library, timsTOF as QTOF, same cap; a missing energy is its own band [code]; 1.44M rows a pass [local] | hold-out, until its memorization is measured | [M+H]+ isomer RR all and novel, [M-H]- RR, `enveda-180` entropy, on the read fold | No: structure-keyed; ship once |
| ICEBERG generator + intensity | GLACIER's rows that have a MAGMa tree and an energy, instrument QTOF or Orbitrap, ten test adducts, same cap [local] | the shipped checkpoint held out today's 21,377; no hold-out needed from here | length is picked (generator epoch 0, intensity epoch 1, on 4,000 tier A structures [local]); nothing more to read | No: keep the shipped checkpoint |
| Pre-ranker (7 weights) | fold-0 candidate tables, 5-fold by structure [code, `probe_preranker.py`] | it is fitted on hold-out fold 0 | pool recall at depth | No: keep frozen, or one fit on folds 1-4 [inference] |
| **Ranking** | | | | |
| One-model ranker | hold-out lists in three worlds; Multiplex replay in the class-2 world as built (6,973 of 8,033 truths listed [local]) | the sealed set if it stays; E180 replay, spike-ins, visible test | arm: train folds 1-4, read fold 0. Decision: five-fold cross-fit. Fixed 4 epochs, no checkpoint pick | **Yes**, ranker only; ships one training on all folds |
| Champion stack fits (scorer v10, GLACIER statistic weights, union) | fold-0 validation tables, every row [local] | in sample on fold 0 | — | No: frozen incumbent; read on replays and the board |

## Verdict

- **K-fold only the ranker** (five trainings on fixed caches, 35 min). No preranking training goes K-fold for it.
- **K-fold never changes what ships:** one model per training, refitted on everything, so Kaggle runtime is the same.
  It would only buy more out-of-sample ranker lists, most of them Enamine and MSnLib truths.
- **Train once on everything and ship:** GeMS-A and decoder pretraining (already). ICEBERG needs no hold-out from
  here (measured leak small). GLACIER joins it if the same probe reads small. Encoder fine-tune, MIST and joint
  keep the hold-out and get the refactor's one refit in the last week.
- **Multiplex cannot enter ICEBERG**, and its label noise crosses the split unless isomer groups move together.
- **Missing from the list:** the pre-ranker, the champion stack's fits, the bank and kNN memory, the joint
  annotation cache.

## Notes

- **Multiplex labels cross the split [inference].** Labels are positional guesses (42% of spectra have 5 or more
  known isomers [local]). A spectrum labelled as a training-part structure may be a replay molecule's own compound.
  Then the replay truths are no longer unseen by encoder, MIST and joint, which is why they are in the hold-out.
  Rule: a Multiplex structure sharing a formula with a replay molecule leaves the training part. Count it first.
- **Encoder fine-tune and MIST on Multiplex.** Formula target: every row. Bit target: every row or only the
  25% of spectra with no known isomer (66,885); one paired screen settles it. Multiplex's training part is about
  72,000 structures, a fifth of all training structures, positive Orbitrap, narrow conjugate chemistry [inference].
- **ICEBERG and Multiplex.** The refactor gives the forward models Multiplex's no-isomer rows. ICEBERG cannot take
  them: the spectra carry no collision energy, ICEBERG drops such rows in both stages, and MAGMa labels exist only
  for `train.parquet` rows [local]. GLACIER could, only through its missing-energy band, which the ranker never
  asks for (it predicts at 20 and 40 eV) [local]. I would leave both cells empty [inference].
- **ICEBERG plan.** Fine-tuned minus released, trained against unseen structures: best-decoy margin +.091 against
  +.062 (`enveda-180`), +.060 against +.028 (MSnLib); truth similarity about +.01; isomer RR no more [local].
  [M+H]+ only, two libraries, short training. Keep the shipped checkpoint: no retrain (3 h) for the split change.
  The cost: the 3,000-4,000 COCONUT additions were in its training, and they are most of the hold-out's 5,000-6,000
  natural-product truths [est.]; their lists carry the +.03 margin. At the refit, retraining it on everything is
  optional and last in line.
- **GLACIER is not cleared.** 1.6 passes today, up to 4 in the training-length run. Run ICEBERG's memorization
  probe on its picked cooldown branch (about 15 min [est., ICEBERG's time]). Small: train on everything at the
  refit. Not small: it stays with the hold-out.
- **A model trained on everything has no read.** Its length comes from the run that held out.
- **Sealed role (undecided).** With two roles the 332 enter the ranker's lists, the preranking read fold (its 60
  `enveda-np-examples` come first in the read order) and the refit's training set.

## Why no preranking K-fold

- **One chain.** Encoder fine-tune → joint ← MIST must share folds: about 7 h a fold (1.2 + 2 + 4 h [est.,
  training-length plan]) and void at every joint swap. GLACIER (2 h) and ICEBERG (3 h) survive swaps.
- **Caches cost more than models.** De novo draw 7,239 s for 16,305 molecules, ICEBERG store 8 h for 22,236 [local]:
  about 34 h and 100 h for every labelled molecule [inference].
- **MassSpecGym caps the gain.** MIST, GLACIER and ICEBERG start from weights trained on MassSpecGym's training
  fold; no fold makes those molecules unseen. About 37% of labelled COCONUT structures lie outside it (190 of 512
  [local]), about 8,400 of 22,673 [est.]. The hold-out already takes 5,000-6,000. A full K-fold adds at most
  3,000-4,000 natural-product truths.
- **Local precedent, stack scorer (2026-11-12).** Candidate rows from a cross-fitted model (`ft-gate-x0`) did no
  better than in-sample rows (.415 and .845 weighted and timsTOF); the validation libraries' molecules alone gave
  .424 and .848. Kind of molecule mattered, seen state did not [local, stage-4a audit]. A linear scorer is less
  sensitive than the deep ranker's bit flags, so this is a hint, not proof [inference].
- **Deciding read, no upstream cost:** the ranker on half against all of folds 1-4, read on fold 0. Two trainings,
  12 min. If the read does not rise with more lists, K-fold is closed for good (the design's §3 rule).
- **A different cross-fit stays open: MIST for the decoder, not the ranker.** Two fold MISTs give the joint's
  decoder out-of-fold bits: found@64 +.019, p̂ −.030 at 2,016 × 64 [local, untried ideas]; about 5.5 h; parked
  2026-11-16. It doubles MIST's cost at every joint run. It is a de novo trade-off for the user, not a split matter.

## The Research session's forward-model reasoning, judged

- **Right on the mechanism.** The leak is a seen truth among unseen pool decoys in class-2 and class-3 lists.
  ICEBERG's measured size of it is small.
- **Right that K-folding encoder and joint alone adds little.** Its workaround needs no new mechanism: the ranker
  already drops whole families per list (10%) [code, `batches.py:385`]. But a list without predicted peaks trains
  only the fingerprint path, not the isomer evidence class 2 needs [inference].
- **Too broad for GLACIER:** unmeasured, see above.
- **Class 1 points the other way.** At test, class-1 truths and labelled decoys are seen by the forward models;
  hold-out ones are not. Training on everything is the closer match there. Checked 2026-11-19 and set aside [local].

## Library × training

Cells: all, filtered (reason) or none. "Capped" = test adducts, 4 spectra per structure × adduct × energy band.
The ranker column is the library's hold-out members.

| Library | Encoder fine-tune | MIST, joint | GLACIER | ICEBERG | Ranker |
|---|---|---|---|---|---|
| `enveda-180` (timsTOF, synthetic) | all | capped | capped | capped, energy and MAGMa tree | filtered: the 10,000 already held out, no more |
| `enveda-np-examples` (closest to test) | all, 3× | capped | capped | as above | filtered: hold-out rule; count first, all have public spectra |
| `gnps`, `riken` | all, 3× | capped | capped | as above, QTOF or Orbitrap only | filtered: today's members plus the COCONUT additions |
| `massbank`, `mona` | all, 3× | capped | capped | as above; other instruments dropped | same |
| `pluskal_ms2` (MSnLib, Orbitrap) | all | capped | capped | as above | filtered: tier A members |
| `spectraverse`, `msdial`, `masaryk` | all | capped | capped | as above, QTOF or Orbitrap only | filtered: tier A members, COCONUT additions |
| `drug_plus` | all | capped (own band) | capped (missing-energy band) | none: no collision energy | filtered: tier A members |
| Multiplex, training part | filtered: no formula shared with a replay molecule; bits to settle | MIST as encoder; joint no-isomer rows | none (my call) | none: no energy, no MAGMa trees | none |
| Multiplex, 8,033 replay molecules | none | none | none | none | all, class-2 world |

GeMS-A feeds only encoder pretraining; PubChem and COCONUT structures feed decoder pretraining and the pool.
All of MassSpecGym's training fold stays in the training role.

## Missing from the user's list

1. **Pre-ranker.** Back in the ranker's list cut at depth 100 (`preranker.json` of the fast base) [local]. Fitted on
   fold-0 molecules, which merge into the hold-out. Keep the file frozen (7 weights, in sample on fold 0), or fit
   it once on folds 1-4 with the new chain, about 10 min [inference].
2. **Champion stack fits.** Scorer v10, union and GLACIER statistic weights were fitted on fold-0 validation
   tables [local]. Do not refit; they are the bar.
3. **Bank, kNN memory, analogue store.** Not trained, but membership follows the role: training role while
   training [code, `bank_rows`], per world at list build, every labelled spectrum at shipping [code,
   `export_joint.py`]. Multiplex in the shipped bank is undecided: wrong positional labels can make false class-1
   leaders [local, external spectra]. No-isomer rows only, or none.
4. **Joint annotation cache.** Formula candidates come from the encoder screen; rebuild at each encoder swap.
5. **Prior-dropout rate.** Picked on the sealed sets today; the refactor moves it to out-of-fold hold-out rows.
6. **Decoder benchmark.** Reads fold-1 structures; it needs the role table once the fold argument goes.
7. **Nothing to train:** MIST-CF (closed 2026-11-14, released weights only), the simulated-fragment stage (not in
   the shipped chain), the FRIGID length prior (`frigid_samples: 0`). The novel flag moves with the training set.

## For the user to decide

- Multiplex: the shared-formula rule (after its count), and bit targets on every row or no-isomer rows.
- GLACIER: run the memorization probe on the picked branch.
- ICEBERG: keep the shipped checkpoint through the split change, accepting the leak on the COCONUT additions.
- Sealed role: two roles or three.
