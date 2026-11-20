# Data

| Read when | Document |
|---|---|
| Checking what a data directory, cache, bundle or Kaggle dataset is, what built it, what reads it and whether it is current; how cache names carry rule versions; what `just data-check` checks; the retention rule | [Data registry](registry.md) ([cache names](registry.md#cache-names)) |
| Checking which data each stage uses since the 2026-11-12 data fixes (graph filter for the decoder only, graphless retrieval rows, bank rule, dimer adducts, adduct relabelling, the key-based validation hold-out, now superseded by [data splits](../ongoing/data-splits.md)) and what the fixes measured (A1-A4, natural-product priors, `ft-512-a2`, labelled-spectra pretraining) | [Data rules](data-rules.md) |
| Checking how the MAGMa fragment labels of every `train.parquet` row were built for the ICEBERG generator fine-tune: ms-pred steps and commit, adduct mapping, shards, speed-ups, equality with stock ms-pred, per-shard counts | [MAGMa labels](magma-labels.md) |
| Building or rebuilding decoder pretraining caches on Kaggle CPUs: 5M to full-PubChem batches, host and worker speed, tautomer cost, the additive described store, compact format, merge memory fixes | [Pretraining caches](pretraining-caches.md) |
| Freeing disk: the 2026-11-14 audit of what can be deleted (checkpoints of closed runs, superseded caches, bundles and staging), sizes after hard links, safe against needs-a-decision, registry mismatches | [Deletion candidates](deletion-candidates.md) |
