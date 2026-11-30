# Retrieval capacity of the encoder

**Status, 2026-11-11 (closed).** What the encoder can do for retrieval at inference, and how the retrieval inference
(`gate-scorer7`, the first submission at .293) was built from it. This page summarises the study and its decisions;
each result's canonical home is linked.

## Setting

- At inference a molecule comes as 1-16 spectra (median 3) known to belong together, with their acquisition
  conditions (`adduct`, `ionization_mode`, `instrument_type` (always timsTOF), `precursor_mz`,
  `collision_energy_ev`); no formula, no identity ([competition](../../metadata/competition.md#task-and-test-set)).
- Classes: 1, public reference spectra exist (spotted by spectrum-embedding similarity); 2, in PubChem or COCONUT
  without spectra (predicted against candidate fingerprints); 3, neither (generate). The mix is hidden.
- The encoder is not trained to bring spectra of the same molecule together: `EmbeddingMemory.search` excludes the
  query's own structure in training, and `retrieval_loss` ranks other structures by Tanimoto.

## What the encoder can do

From [same-molecule recognition and conditions](same-molecule-and-conditions.md) unless linked otherwise:

- **Class 1:** the same molecule with the same adduct is found first in about 90% of queries against 2.54M training
  spectra, across collision energies too; across adducts almost never (≤ 5%). It is recognition, not mass (.93
  against .03 inside the ±10 ppm window); across instruments (timsTOF against others, same adduct) hit@1 is .32. In
  `enveda-np-examples` 95% of spectra have a public same-adduct reference, only 19% of those a timsTOF one.
- **Stages:** stages 1 → 3 of one lineage improve recognition slightly; the stage-1 encoder does not serve better;
  the kNN query (precursor token) beats a pooled peak-token mean.
- **Conditions** are largely readable from the spectrum alone (polarity .96, instrument .98, common adducts .90,
  energy ±7 eV), so the cross-adduct failure is not ignorance of the adduct.
- **Class 2:** the true structure ranks first by fingerprint among 268,643 for about 4% of molecules (median rank 21;
  novel 170); against PubChem + COCONUT (85.8M) with a ±10 ppm filter, hit@1 .32 and hit@25 .74 (novel .15, .57).
- **MRR@25 per list:** fingerprint list .440 (novel .249) given the structure is in the database; spectral list .884
  given another library's spectra exist; de novo .147.
- **More spectra help:** novel p̂ ×1.19 per doubling of spectra ([novel bit misses](novel-bit-misses.md)).
- **Class separability:** class 1 is visible in the best spectral cosine (AUC .87), class 2 against class 3 barely
  (≤ .57; [class decision signals](class-decision-signals.md)). The decoder likelihood of database candidates gives
  no class-2/3 signal (AUC .50-.54) and re-ranks worse than the fingerprint cosine (hit@1 .41 against .56).

The user's open questions (same-molecule pull, condition invariance, predicting conditions, stage and pooling) are
answered from literature and local evidence in [same-molecule retrieval research](same-molecule-retrieval-research.md);
the recommendation on how to continue is [retrieval next steps](retrieval-next-steps.md).

## The retrieval inference

How `predict.py` builds and ranks the three lists, and every number below, is in the
[timsTOF evaluation set](../evaluation/timstof-eval-set/set-and-results.md#retrieval-stage-of-the-inference):

| Inference | timsTOF set ↑ | validation, cross-validated weighted ↑ |
|---|---|---|
| de novo only (`opt-gate`) | .381 | |
| three lists + class-classifier fusion (`gate-retrieval`) | .607 | .323 |
| linear candidate scorer (`gate-scorer`) | .768 | .391 |
| + PubChem substance and PubMed counts, leader features (`gate-scorer2`) | .795 | .408 |
| robust MLP scorer, de-duplicated class 1, learned database pre-ranker (`gate-scorer6`) | .826; visible test .188 | .508 |
| the same with a linear scorer (`gate-scorer7`) | **.860**; visible test **.995** | .440 |

Decisions:

- **Linear scorer, not an MLP:** every non-linear ranker fails the visible-test check
  ([rank-1 safety](../evaluation/timstof-eval-set/set-and-results.md#rank-1-safety-the-visible-test),
  [ranker capacity](../evaluation/timstof-eval-set/set-and-results.md#ranker-capacity-against-domain)).
- **Learned database pre-ranker at depth 100:** recall@100 .833 → .956; depth 250 (.976 recall) adds nothing to the
  score ([pre-ranking](../evaluation/timstof-eval-set/set-and-results.md#database-pre-ranking),
  [ablation](../evaluation/timstof-eval-set/set-and-results.md#feature-ablation-of-the-linear-scorer)).
- **Re-ranking features:** [candidate re-ranking](candidate-reranking.md) (fixed match features, fragmentation,
  database priors); the analogue channel and threshold-step features were removed because they did not transfer
  ([analogue channel](analogue-channel.md)).
- **Cross-fitted ranker data and rankers trained on training molecules:** no go for the linear scorer
  ([stage-4 ranker](stage4-ranker.md#measured-2026-11-11-cross-fitted-ranker-data)).
- **10 ppm window, no 30 ppm fallback:** per molecule (median over its spectra), 0 of 181,874 `enveda-180` and 0 of
  245 `enveda-np-examples` molecules are beyond 10 ppm, and 97.6% of the latter are within 5 ppm; on the timsTOF set
  2 of 158 are beyond, both spike-ins from another lab.
- **Not worth it:** a bank over every spectrum (+2% rows).
- **Evaluation caveats:** the visible test is not electron-corrected and the `enveda-np-examples` group is in-sample
  for the scorers ([caveats](../evaluation/timstof-eval-set/set-and-results.md#caveats-found-2026-11-11-evening)).

Later changes to the data behind retrieval (graphless retrieval rows, the bank rule, no hold-out in the submission
bundle) are in [data rules](../../data/data-rules.md).
