# timsTOF evaluation set

Test-like local sets for measuring the whole inference without Kaggle submissions: the timsTOF evaluation set (2026-11-11) and the E180 replay set.

| Read when | Document |
|---|---|
| Reading what the timsTOF set holds and how the inference scored on it: contents, results, the retrieval stage, scorer lessons, where the truth is lost, ranker capacity against domain and the natural-product subset, database pre-ranking, the 2026-11-11 caveats, rank-1 safety on the visible test, the linear scorer's feature ablation | [Set, results and scorer lessons](set-and-results.md) |
| Checking how the retrieval bundles (`gate-scorer2`, `gate-scorer4`) fit Kaggle's limits on the visible test and which submissions they became | [Kaggle readiness](kaggle-readiness.md) |
| Building or running the E180 replay set (timsTOF queries, truths absent from training, truths as ordinary pool rows): how it is built and how each pipeline version runs on it | [E180 replay set](e180-replay.md) |
