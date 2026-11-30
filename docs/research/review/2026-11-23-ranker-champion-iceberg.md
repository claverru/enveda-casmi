# Champion ICEBERG step on the one-model ranker (2026-11-23)

The submission below adds the champion's ICEBERG step to sub 41 (`fold0-full-e4`) in its exact form. Sub 48 (public
.429, −.013 against sub 41) ported that step wrongly in three places: which lists it touched, the scale of its term,
and the probability behind its rank-1 lock. This document compares the two from the code and specifies the faithful
port. No training and no ICEBERG store are needed.

## What the champion does

The champion is sub 38. Its code is
`outputs/kaggle/submission-glacier-iceberg-ft/overlay-labelled-out/enveda_casmi/inference/forward_rerank.py`, called by
`scripts/pipeline/predict.py:99`.

1. **Which lists.** Only lists whose best spectral-list score `spectral_top` is under .90
   (`ForwardReranker.reranks`, lines 503-506). Every other list keeps the scorer order (lines 610-617). On the visible
   test no list qualified, so visible stayed at .998.
2. **The ICEBERG statistic.** ICEBERG entropy similarity, averaged over the molecule's measured spectra (all ten
   adducts, each spectrum at its own energy, non-Orbitrap and non-QTOF read as Orbitrap). It is z-scored over the
   top-25 candidates ICEBERG scored. Unscored candidates get z = 0 (lines 400-433).
3. **The scale.** The term is (w / (1 − w)) × sd × z, with w = .5. Here sd is the spread of GLACIER's entropy term,
   meaning GLACIER's entropy statistic times its fitted weight, over the same ICEBERG-scored candidates (lines 428-440).
   ICEBERG therefore moves the score as much as GLACIER's entropy term does. The scorer score and the priors stay on
   top.
4. **The lock.** The rank-1 probability is the softmax of the list's ordering score over the whole list, the union
   when there is one. When it is at least .5, rank 1 stays and ranks 2-25 are still reordered (lines 441-444).
5. **Then** the labelled-out step, sub 38's own change (lines 239-265). It is not part of the ICEBERG step.

## Where sub 48 differed

Sub 48's code is `src/enveda_casmi/inference/ranker_iceberg.py`.

| Piece | Champion | Sub 48 | Effect |
|---|---|---|---|
| Lists | best spectral score under .90 | every list with a spectrum (line 97) | It reached confident class-1 lists the champion never touched: rank 1 changed on 19 of 238 visible molecules, visible .822 → .817 |
| Scale | spread of GLACIER's entropy term, over scored candidates | spread of the whole ranker logit over all 25 (line 172) | ICEBERG weighed as much as the whole ranker, priors included |
| Lock probability | softmax over the whole list | softmax over the top 25 only (lines 138, 173) | The probability came out higher, so more lists were locked |
| Statistic, z-scoring, unscored z = 0, adducts, energies, instruments, depth 25, share .5 | as in the champion | the same | none |

## The port

Apply the steps below to sub 41's checkpoint and lists.

1. **Lists.** Act only on lists whose best spectral-list score is under .90. Take the maximum of `scalars[..., 1]`
   over candidates with `scalars[..., 0] > 0`, as in `model.py:700`. These scores come from the same
   `SpectralIndex` that produced the champion's `spectral_top` (`crossencoder/lists.py:28`). They are on the role-table
   joint's bank rather than joint v4's, so a few lists may fall on the other side of .90.
2. **GLACIER's vote.** For those lists, run the ranker twice on the same batch:
   - s, the normal pass;
   - s_noG, the pass after `excluded(batch, ["predicted"])` (`crossencoder/training.py:83`).

   Then Δ = s − s_noG. The no-GLACIER pass stays in distribution, because training dropped the predicted family on 10%
   of lists (`FAMILY_DROP`, `batches.py:377`). The ranker's GLACIER covers all ten adducts, so the champion's
   no-GLACIER branch (lines 434-436) never arises here.
3. **Term.** final = s + (.5 / .5) × sd(Δ over the ICEBERG-scored top-25 candidates) × z_I, with z_I as in sub 48.
   This is the nearest unit to the champion's: the ranker cannot split GLACIER's vote into statistics, so Δ is its
   whole GLACIER vote, not the entropy term alone. Entropy carried the largest GLACIER weight in the champion (10.7 on
   the union against 1.8 or less for the others), so the two should be close.
4. **Lock.** Softmax of s over the whole list, not the top 25. `ranker_lists` keeps only 25 scores today, so it must
   also return the list's logsumexp. At .5 or more, rank 1 stays and ranks 2-25 are reordered.
5. **Leave out** the labelled-out step. It is sub 38's separate change (+.001 over sub 36), not part of ICEBERG.

## Checks before pushing

Run these on CPU with the minimum data, since the GPU is busy.

1. The normal pass reproduces sub 41's visible lists exactly.
2. Δ is finite and non-zero, and s_noG reorders some lists.
3. On the visible test, every list at .90 or more matches sub 41 exactly. Log how many lists fall under .90, and
   expect visible ≈ .822.
4. **Dose.** Few visible lists fall under .90, so force the scope rule off on about 20 visible lists, as a check
   only. Log per list sd(Δ) / sd(s) over the top 25, the median and quartiles. It must be well under 1. Sub 48's
   ratio was exactly 1, by construction.
5. The kernel log prints: lists in scope, locked, rank 1 changed, positions changed, unscored candidates, and the
   median dose ratio.

## Cost and expectation

- **Runtime:** about sub 48's 27 min. The second ranker pass covers only the lists in scope, and ICEBERG predicts
  fewer of them than sub 48's 456 s. On the champion's 400-molecule stand-in, ICEBERG scored 189 molecules and changed
  rank 1 on 5.
- **Expectation:** on the champion stack the step gave +.018 on the board (.432 → .450, subs 29 to 36). The ranker
  already reads GLACIER peaks, so ICEBERG's extra view may be worth less here. Only the board can tell. Nothing is
  fitted, so the fold-0 leak does not bias it.
