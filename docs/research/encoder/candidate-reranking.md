# Re-ranking database candidates without network training

Measured 2026-11-11 on `ft-gate-h`, fold-0 validation (2,008 molecules), from the fingerprint lists of
`probe-unified-list-s3-smiles` (top 25 candidates within ±10 ppm of the measured neutral mass, PubChem + COCONUT
pool plus labelled structures). Only fixed features and small linear models fitted on CPU; no network is trained.
Context: [retrieval capacity](retrieval-capacity.md).

## Answer

- A softmax linear scorer over ten fixed candidate features lifts the fingerprint list's hit@1 from .431 to .531
  (truth in the list, 1,496 molecules, 5-fold by molecule); MRR within the list .588 → .661.
- Most of the gain beyond the bits comes from penalising candidates that resemble the spectral list's structures
  (bank structures, never a class-2 truth) and from the mass error; size features add nothing.
- In-silico fragmentation (MetFrag-like, ≤ 2 bond cuts) is weak alone (hit@1 .454 against .557 for cosine in the
  top 6) but adds on top of the features (.645 → .680 in the top 6).
- Carried into the list ordering, the re-ranked fingerprint list raises class 2 from .438 to .493 MRR and the
  cross-validated weighted merge from .323 to .340.
- None of these separates class 2 from class 3 in the simulation (best AUC .60).

## Features probe

Script `scripts/adhoc/probe_candidate_features.py`, run `probe-candidate-features-s3` (`candidates.parquet`,
`summary.md`). Per candidate, against the molecule's predicted bit probabilities and formula head:

| Feature | re-ranking hit@1 ↑ | class 2 against class 3 AUC of the best value ↑ |
|---|---|---|
| predicted-fingerprint cosine (list order) | .431 | .569 |
| Bernoulli log-likelihood | .430 | .570 |
| mean log p over the candidate's on-bits | **.446** | **.573** |
| predicted mass outside the candidate's bits (lower first) | .393 | .541 |
| Tanimoto to the top round(Σp) bits | .396 | .564 |
| formula log density (formula head) | .414 | .500 |
| mass error against the measured mass (lower first) | .394 | .502 |
| best Tanimoto to the spectral list's top 5 | .070 | .500 |

| Learned scorer (softmax over a molecule's candidates, 5-fold by molecule) | hit@1 ↑ |
|---|---|
| cosine order | .431 |
| bit features only (cosine, Bernoulli, on-bit log p, outside mass, top-bit Tanimoto) | .455 |
| bit features + formula density + mass error | .460 |
| all except size (+ spectral-neighbour Tanimoto) | .529 |
| all ten | .531 |
| size only (on-bits, heavy atoms) | .064 |

- The spectral-neighbour Tanimoto carries a weight of −2.2: in class 2 the truth is not in the bank, so a candidate
  that is (or resembles) a bank structure retrieved by the spectra is wrong. This holds at test for class 2 and
  reverses for class 1, which the spectral list and the ordering already cover.
- Validation truths are library compounds while most competitors are pool structures; the size ablation (no gain,
  size alone .064) argues the scorer is not learning that difference.

## Fragmentation probe

Script `scripts/adhoc/probe_fragment_explanation.py` (CPU, 4 processes, about 1 min), run
`probe-fragment-explanation-s3`. Each of the top 6 candidates is fragmented by cutting every one or two bonds; a
peak is explained when a fragment mass (−2 to +2 hydrogens, protonated or with the spectrum's adduct) is within 10
ppm or 0.005 Da; the score is the explained share of square-root intensity, averaged over the molecule's spectra.

| Within the top 6, truth among them | hit@1 ↑ |
|---|---|
| fingerprint cosine | .533 |
| explained intensity alone | .454 (top 5: .454 against .557) |
| learned scorer, ten features | .645 |
| learned scorer, ten features + explained intensity | **.680** |

Mean explained share: truth .525, other candidates .417. Class 2 against class 3 AUC of the best share .518.

## Effect on the merged list

The cross-validated learned scores re-order each fingerprint list (and replace its scores) in the saved rows
(`outputs/analysis/reranked-lists/rows.parquet`); the list-ordering fit (`fit_list_ordering.py`, retired the same day for the candidate scorer) refits the ordering:

| Lists | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted (.22/.325/.455) ↑ |
|---|---|---|---|---|
| fingerprint list by cosine | .735 | .330 | .119 | .323 |
| fingerprint list re-ranked | .752 | .366 | .122 | **.340** |

The reranker's folds (by molecule) and the ordering's folds (by structure) are not aligned, so the second row may be
slightly optimistic.

## Database priors

Added 2026-11-11 from the pool provenance rebuilt in [database membership](database-membership.md)
(`outputs/analysis/database-membership/pool_provenance.parquet`: COCONUT membership and lowest PubChem CID per pool
row; labelled structures from `labelled_membership.parquet`, raw-InChIKey match). Added to the ten features, same
scorer and folds:

| Features | hit@1, all (1,496) ↑ | `enveda-np-examples` (44) ↑ | novel ↑ |
|---|---|---|---|
| ten features | .531 | .568 | .359 |
| + in COCONUT | .595 | .727 | .459 |
| + log10 lowest CID | .614 | .818 | .509 |
| + both | **.630** | .818 | .524 |

- Truths are in COCONUT .51 of the time against .14 for competitors, with a median CID of 10^7.1 against 10^7.9.
- Strong bias: every validation truth is a library compound with public spectra, the kind that is old and well
  known. Hidden-test class-2 molecules have no public spectra, so the CID prior will be weaker or reversed there;
  the COCONUT prior fits a natural-product test better. Labelled truths use the raw-InChIKey flags and pool
  candidates the canonical ones, so 17% of truths lack a CID here (filled as 10^9), which understates the CID effect.

## Decision value and one candidate posterior

Scripts `scripts/adhoc/probe_decision_value.py` and `scripts/adhoc/probe_candidate_posterior.py` (CPU, seconds to a
minute), runs `probe-decision-value-*` and `probe-candidate-posterior-*` on the cosine lists
(`probe-unified-list-s3-smiles`) and the re-ranked ones (`reranked`).

| Re-ranked lists, MRR@25 | class 1 ↑ | class 2 ↑ | class 3 ↑ | 16/45/39 ↑ | 28/20/52 ↑ |
|---|---|---|---|---|---|
| class classifier + reciprocal-rank fusion (today) | .752 | .366 | .122 | .333 | .347 |
| oracle: fingerprint top 1 correct known | .767 | .447 | .122 | .372 | .368 |
| oracle: true class known | .884 | .493 | .142 | .419 | .420 |
| one candidate posterior with a "none" option, mix-weighted | .614 / .842 | .459 / .358 | .091 / .101 | **.340** | **.360** |

- The remaining loss sits in class 1 (.13) and class 2 (.13), not class 3 (.02): the fusion dilutes the right
  list. A perfect top-1 confidence would recover about .02-.04.
- The class-2/3 AUC is capped near .66 by the simulation: in the 68% of class-2 rows whose truth is not first, the
  lists equal their class-3 twin's ([class decision signals](class-decision-signals.md)).
- One conditional logit over all candidates and a "none" option (15 linear features per candidate) replaces the
  class classifier and the fusion and is slightly better (+.007 and +.013).

## Candidate scorer in the inference

The probes led to one candidate scorer over all lists, now in `predict.py`; results and design in
[timsTOF evaluation set](../evaluation/timstof-eval-set/set-and-results.md#retrieval-stage-of-the-inference): cross-validated .391
weighted against .323 for the list ordering, timsTOF set .768 against .607.
