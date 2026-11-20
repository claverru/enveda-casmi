# Class-2 ranking runs (2026-11-15 to 16)

CPU fits on the class-2 COCONUT refit tables before the one-model ranker: the refit itself, the LightGBM scorer, analogue-search variants, the listwise ranker and the rank-1 judge. Nothing here is in the current kernel except what submission 17 shipped.

| Read when | Document |
|---|---|
| Checking whether the public line's analogue-search settings (top 200 analogues, one reference per structure across polarities, both) help the `gbdt_all` class-2 scorer: setup, control, paired pool-row table and no-go verdict | [Analogue-search variants](analogue-variants.md) |
| Reading the class-2 refit on mined COCONUT-truth candidate tables (training molecules held out by GLACIER and MIST, built by the inference code with the truth excluded from bank, spectral list and analogue store): gated scorer and version 5 union logit with class 2 weighted 80% COCONUT, held-out COCONUT rows, E180 replay and visible test as guards | [Class-2 COCONUT refit](class2-coconut-refit.md) |
| Checking whether a gated pairwise rank-1 challenge judge (heliosli's M5 idea) fixes class-2 same-formula ranking on pool-row truths: setup, paired tables on the submission-15 and pool-row-refitted orders, evidence ablation (GLACIER, MIST, fragment, FLARE), spectral-leader rule, keep verdict and the submission 17 bundle (GLACIER v11) with its checks | [Rank-1 challenge judge](rank1-challenge.md) ([submission 17 bundle](rank1-challenge.md#submission-17-bundle)) |
| Checking whether a listwise neural ranker (MLP with attention pooling over the list) beats the version 5 union logit on the class-2 COCONUT refit's union lists: setup, paired table, headroom, no-go verdict | [Listwise ranker](listwise-ranker.md) |
| Reading the LightGBM open-regime class-2 scorer (build 2 of the channel audit): our 45 features plus the public line's class-2 evidence, plain and pool-row worlds, the union-member GBDT, and why submission 17's pool-row fit lost on the board | [Gradient-boosted class-2 ranker](gbdt-class2-ranker.md) |
