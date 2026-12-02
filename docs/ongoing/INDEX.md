# Ongoing work

Work in progress only; finished plans move their findings to [validation](../validation/INDEX.md), [research](../research/INDEX.md),
[engineering](../engineering/INDEX.md) or [data](../data/INDEX.md) and are deleted.

| Read when | Document |
|---|---|
| Following the fold-0 upstream rebuild and its folds 1-4: the current state (fixed GLACIER retrain, folds 1-4 dispatch, Vast MIST rule, audit-fix batch), open decisions (fixed GLACIER pick and slot, 5-fold ranker ensemble, deferred patches), the GLACIER-in-69 check procedure, the per-fold recipe and the constraints on old MIST and joint weights | [Fold-0 upstream rebuild](upstream-rebuild.md) ([current state](upstream-rebuild.md#current-state), [open decisions](upstream-rebuild.md#open-decisions), [per-fold recipe](upstream-rebuild.md#per-fold-recipe-5-fold-symmetric)) |
| Following the fold-0 GLACIER retrain on square-rooted targets with a training-only enveda-180 instrument token: the run, its gate reads at 100 peaks and 60 eV, the go bar for folds 1-4 and the wider-store step | [GLACIER sqrt retrain](glacier-sqrt.md) |
| Checking which one-model ranker arms are still open (own timsTOF references on fold 0, rank then rerank the top 25, the kernel and board items) after the finished arms moved to the run logs | [One-model ranker queue](ranker-queue.md) |
| Building the one-model ranker's sets on the role table's hold-out: the hold-out and Multiplex sets, train and read by inner fold, MassSpecGym molecules in class 1 only, shared predicted-peak stores keyed by structure key, counts per fold, the CPU and GPU commands and their cost (kept here because the submission ledger links it) | [Ranker fold-0 sets](ranker-fold0.md) ([design](ranker-fold0.md#design), [counts](ranker-fold0.md#counts), [commands](ranker-fold0.md#commands)) |
| Adding outside reference spectra (all of Multiplex, MassBank 2026.03, the GNPS delta) as extra bank rows of the one-model ranker kernel: sources and licences, cleaning and loose-key dedupe, counts per source and test adduct, the `--bank-extra` option, the GPU embed command, Kaggle cost; shipped since sub 52 (kept here because the submission ledger links it) | [Bank refresh](bank-refresh.md) ([counts](bank-refresh.md#counts), [kernel](bank-refresh.md#how-the-kernel-consumes-it), [cost](bank-refresh.md#kaggle-side-cost)) |
