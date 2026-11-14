# Retrieval capacity of the encoder

Started 2026-11-11. Goal (user): understand what the current encoder can do for retrieval at inference and what it
would need, not yet a change of direction and not yet thresholds. Everything in the pipeline passes through the
encoder.

## Setting

- At inference a molecule comes as 1-16 spectra (median 3) known to belong together, with their acquisition
  conditions (`adduct`, `ionization_mode`, `instrument_type` (always timsTOF), `precursor_mz`,
  `collision_energy_ev`, sometimes a list for merged acquisitions); no formula, no identity
  ([competition](../metadata/competition.md#task-and-test-set)).
- Classes: 1, public reference spectra exist (spotted by spectrum-embedding similarity); 2, in PubChem or COCONUT
  without spectra (spotted by predicted against true fingerprints); 3, neither (generate). The mix is hidden.
- Today's encoder is not trained to bring spectra of the same molecule together: `EmbeddingMemory.search` excludes
  the query's own structure in training, and `retrieval_loss` ranks other structures by Tanimoto.

## Measured so far

[Same-molecule recognition and conditions](../research/encoder/same-molecule-and-conditions.md):

- Same molecule, same adduct: found first in about 90% of queries against 2.54M training spectra, across collision
  energies as well; across adducts almost never (≤ 5%).
- Stages 1 → 3 of one lineage improve this slightly; the kNN query (precursor token) beats a pooled peak-token mean.
- Fingerprint: the true structure ranks first among 268,643 for about 4% of molecules (median rank 21; novel 170).
- Conditions are largely readable from the spectrum alone (polarity .96, instrument .98, common adducts .90,
  energy ±7 eV), so the cross-adduct failure is not ignorance of the adduct.
- Different acquisitions carry complementary fragments: more spectra raise novel p̂ (×1.19 per doubling,
  [novel bit misses](../research/encoder/novel-bit-misses.md)).

Research on the open questions (literature and local evidence, no runs):
[same-molecule retrieval research](../research/encoder/same-molecule-retrieval-research.md).
Recommendation on how to continue (score under class mixes, validity threats, ordered measurements):
[retrieval next steps](../research/encoder/retrieval-next-steps.md).

- Controls ([details](../research/encoder/same-molecule-and-conditions.md#controls-mass-instrument-and-candidate-filters)):
  - spectrum matches are recognition, not mass (.93 against .03 inside the ±10 ppm window);
  - across instruments (timsTOF against others, same adduct) hit@1 is .32;
  - in `enveda-np-examples` 95% of spectra have a public same-adduct reference, but only 19% of those include a
    timsTOF spectrum;
  - fingerprint against PubChem + COCONUT (85.8M) with a ±10 ppm mass filter: hit@1 .32, hit@25 .74 (novel .15,
    .57), given the structure is in the database.
- Retrieval MRR@25 against de novo (.147) ([details](../research/encoder/same-molecule-and-conditions.md#retrieval-mrr-against-de-novo)):
  fingerprint list .440 (novel .249) given the structure is in the database; spectral list .884 given another
  library's spectra of the molecule exist.
- Unified list and class 1 at test conditions ([unified list](../research/encoder/same-molecule-and-conditions.md#unified-list-under-simulated-classes),
  [class 1](../research/encoder/same-molecule-and-conditions.md#class-1-at-test-conditions-enveda-np-examples)):
  any no-threshold merge doubles de novo under both mixes (.27-.32 against .13-.14), but none serves all classes; the
  right list per class would give about .40. Class 1 at test conditions reaches .92-.94 MRR, training-free scores as
  good as the encoder, the encoder best with the timsTOF input off.
- Test-like evaluation data: TIMS-Bench spike-ins give 859 timsTOF spectra of 93 structures that train has only as
  non-timsTOF spectra ([external spectra](../research/external-spectra.md)).
- Class separability ([details](../research/encoder/same-molecule-and-conditions.md#class-separability)): class 1 is
  visible in the best spectral cosine (AUC .87), class 2 against class 3 barely (≤ .57); a learned ordering reaches
  .324-.328 under both mixes against .393-.408 for the true-class oracle.
- [timsTOF evaluation set](../research/evaluation/timstof-eval-set.md): 158 molecules in test format; de novo
  `opt-gate` scores .381 (class-1 spike-ins .58-.63 through the kNN memory, held-out natural products .076).
- Retrieval in the inference ([retrieval stage](../research/evaluation/timstof-eval-set.md#retrieval-stage-of-the-inference)):
  `predict.py` now merges spectral, fingerprint and de novo lists with a learned ordering; on the timsTOF set
  `gate-retrieval` scores .607 against .381 (held-out natural products .327 against .076). Not yet on Kaggle: the
  pool needs a dataset.

- [Class decision signals](../research/encoder/class-decision-signals.md): research on class 2 against class 3
  (COSMIC, priors, CASMI practice) and ranked no-training probes on the saved lists.
- [Decoder likelihood of database candidates](../research/encoder/same-molecule-and-conditions.md#decoder-likelihood-of-database-candidates):
  no class-2/3 signal (AUC .50-.54) and worse re-ranking than the fingerprint cosine (hit@1 .41 against .56).

- [Candidate re-ranking](../research/encoder/candidate-reranking.md): a linear scorer over fixed features lifts
  fingerprint-list hit@1 .431 → .531 (fragmentation adds a little); the merged list .323 → .340; still no class
  2/3 signal (AUC ≤ .60).

- Decision value, priors and one posterior ([details](../research/encoder/candidate-reranking.md#database-priors)):
  the remaining loss is the fusion diluting the right list in classes 1 and 2, not class 3; COCONUT and CID priors
  lift re-ranking hit@1 to .630 but are biased on validation; one candidate posterior edges the classifier plus
  fusion (+.01).

- [Public notebooks](../research/public-notebooks.md): the best public score (.487-.488, board top .540) is a
  retrieval-only pipeline: library entropy search over all of `train.parquet`, PubChem + COCONUT candidates, a
  fingerprint model, analogue propagation, peak explanation, a documentation prior and learned rankers. Its ladder
  puts our current estimate (~.28) in their .27-.34 band; the big step was PubChem candidates with the documentation
  prior.

## Open questions (the user's, not yet decided)

1. Push spectra of the same molecule together (main).
2. Push together spectra with the same conditions, which would mean removing conditions as inputs; depends on how
   predictable they are (now measured: largely).
3. Predict the conditions, as a variant of 2.
4. At which stage: the stage-1 encoder might serve better than the fine-tuned one (measured: it does not); if
   contrastive terms enter the fine-tunes, the molecule's spectra might be pooled into one representation, which
   raises whether the decoder should get the pooled form or keep per-spectrum detail.

## Autonomous afternoon and evening 2026-11-11 (finished)

Goal (user): understand the task and its limits, combine the pieces we have, improve them, find missing ones. No
network training of the model, no submissions.

Done so far (timsTOF evaluation set, 158 molecules, MRR@25; [details](../research/evaluation/timstof-eval-set.md#retrieval-stage-of-the-inference)):

| Inference | timsTOF set ↑ | validation, cross-validated weighted ↑ |
|---|---|---|
| de novo only (`opt-gate`) | .381 | |
| three lists + class-classifier fusion (`gate-retrieval`) | .607 | .323 |
| candidate scorer, linear (`gate-scorer`) | .768 | .391 |
| + PubChem substance / PubMed counts, leader features (`gate-scorer2`) | .795 | .408 |
| same tables, MLP scorer | | .484 |
| robust MLP scorer, de-duplicated class 1, learned database pre-ranker (`gate-scorer6`) | .826 (natural-product-like .918); visible test .188 | .508 |
| same with a linear scorer (`gate-scorer7`, current candidate) | **.860** (natural-product-like .893); visible test **.995** | .440 |

Current candidate: **`gate-scorer7`** (linear scorer; held-out timsTOF set .862 with the evaluation structures left
out of the fit; visible-test safety check passed). The `enveda-np-examples` group and the "natural-product-like"
figures above are in-sample for the scorers, see [caveats](../research/evaluation/timstof-eval-set.md#caveats-found-2026-11-11-evening).

Decided, with the evidence in the linked docs:

- **Linear scorer, not MLP or larger:** every non-linear ranker fails the visible-test check; capacity is not the
  limit ([rank-1 safety](../research/evaluation/timstof-eval-set.md#rank-1-safety-the-visible-test),
  [ranker capacity](../research/evaluation/timstof-eval-set.md#ranker-capacity-against-domain)).
- **Learned database pre-ranker at depth 100:** recall@100 .833 → .956; depth 250 adds nothing
  ([pre-ranking](../research/evaluation/timstof-eval-set.md#database-pre-ranking),
  [ablation](../research/evaluation/timstof-eval-set.md#feature-ablation-of-the-linear-scorer)).
- **Removed:** the analogue channel and threshold-step features (did not transfer;
  [analogue channel](../research/encoder/analogue-channel.md)).
- **Not worth it now:** a bank over every spectrum (+2% rows), a 30 ppm window, rankers trained on training molecules
  (over-trust) and cross-fitting for the linear scorer ([stage-4 ranker](../research/encoder/stage4-ranker.md)).
- **Kaggle:** the retrieval inference runs on one T4 in about 25 min (private datasets uploaded for the pool and
  priors; [Kaggle readiness](../research/evaluation/timstof-eval-set.md#kaggle-readiness)); a `gate-scorer7` bundle
  is not uploaded yet.

Open: the 512-encoder version of the pipeline (prepared and removed at the user's request), a stage-4 ranker robust
enough to use cross-fitted data, and a board measurement.

## Queue from 2026-11-11 evening (ran; results in the decisions above)

Queued after `probe-candidate-tables-s3-prerank250` in `outputs/experiments/encoder-screen/jobs.txt`, one front
(the candidate ranker and its data), assuming the linear scorer adopted after `probe-ranker-monotonic`. ETAs are
per job on the 3090.

Checked on CPU while choosing, no job needed:

- **The 10 ppm window costs nothing on Enveda's timsTOF; no 30 ppm rescue.** Per molecule (median over its
  spectra), 0 of 181,874 `enveda-180` and 0 of 245 `enveda-np-examples` molecules are beyond 10 ppm, and 97.6% of the
  latter are within 5 ppm. On the timsTOF set 2 of 158 are beyond 10 ppm, both spike-ins from another lab.
- **The visible test is not electron-corrected**, the hidden test is: its truths sit at +2.11 ppm (5-95%: +0.49 to
  +3.62; `[M+H]+` +0.7 mDa), against a validation truth median of 0.26 ppm. Scores on
  `data/prepared/visible-test` therefore carry a mass shift the hidden test will not have.
- **All 59 `enveda-np-examples` molecules of the timsTOF set are in the validation tables** the scorers are fitted
  on (plus 6 spike-in structures), so that group's scores (.88 linear, .96-.97 MLP) are in-sample for the scorer.
  `probe_ranker_ablation.py` leaves those structures out of the fits it scores on evaluation sets.

| # | Run | What | Decision it informs | ETA |
|---|---|---|---|---|
| 1 | `correct-visible-test` | `data/prepared/visible-test-corrected`: positive-mode precursors and peaks minus the electron mass (CPU) | A visible-test check at the hidden test's mass conditions | seconds |
| 2 | `probe-eval-tables-visible6c` | `gate-scorer6` candidate tables on the corrected visible test | Same | 3 min |
| 3 | `probe-ranker-ablation` | Linear and MLP 64 on the depth-100 tables: all features; without the de novo list, bit match, formula density, mass error, fragmentation, priors; mass error of the fitted rows jittered by 1 and 2 ppm. Validation 5-fold by class, timsTOF set by source (evaluation structures left out of the fit), visible test raw and corrected | Whether the MLP's failure on test-like data is the mass-error shift (validation truths at 0.26 ppm, test-like ones at 0.6-2.1) and so recoverable (+.06 weighted on validation over linear); what de novo adds per class under the scorer; which features can go (fragmentation costs 109 s on the T4) | 8 min |
| 4 | `probe-ranker-ablation-prerank250` | The same two rankers, all features, on the depth-250 tables | Fingerprint depth 100 against 250 (validation only; the evaluation tables are depth 100) | 2 min |
| 5 | `ft-gate-x0` | The `ft-gate-h` recipe with every fold-0 molecule of the validation libraries held out (`--validation.held-out 14839`, 9,779 structures, 8% of training rows) | Honest predictions for ranker data: the cross-fit the [stage-4 design](../research/encoder/stage4-ranker.md) fell back to after training-molecule rows failed from over-trust | 40 min |
| 6 | `probe-heldout-lists-x0` | Lists for 8,648 held-out molecules: 648 cross-instrument structures (timsTOF query, non-timsTOF references) as class 1-3, 8,000 random others as class 2-3 | Same | 5 min |
| 7 | `probe-candidate-tables-x0` | Their candidate tables (no de novo) | Same | 10 min |
| 8 | `probe-ranker-ablation-x0` | Linear and MLP 64, all features and without mass error, validation tables plus the cross-fitted rows | Whether honest cross-instrument class-1 rows and 4× the molecules move either ranker on the timsTOF set and the visible test: go or no-go for cross-fitting the other folds and for stage 4b | 5 min |

Not queued, with the reason:

- A pre-ranker formula-head feature: recall@100 is .956 and depth 250 gives .976; job 4 settles depth first.
- Retrieval probes of the 512 encoder: QK norm lives only in the code copy, which lacks the current inference
  modules.
- Folds 1-4 of the cross-fit: only if job 8 shows a gain; `probe_candidate_tables.py` builds its bank for fold 0.
