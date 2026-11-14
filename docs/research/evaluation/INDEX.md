# Evaluation research

| Read when | Document |
|---|---|
| Deciding how far `benchmark_decoder.py` predicts fine-tuning: transfer of validity, true and predicted found, statistical power | [Decoder benchmark review](benchmark-review.md) |
| Choosing a decoder metric: truth sample counts and p̂, fixed-noise ELBO, guardrails, validation size and its check on saved checkpoints | [Decoder metric](decoder-metric.md) |
| Choosing the validation metric for the inference: the board-like MRR@25 (novel molecules, undocumented class-2 truths), its definition, and why it matched the public leaderboard (.301 against .293) when the full weighted validation (.442) did not | [Board-like metric](board-like-metric.md) |
| Checking the generation pipeline end to end: sampler and solver correctness, formula mismatches, scaling with samples, rank fusion, 25 steps, Kaggle hygiene | [Generation audit](generation-audit.md) |
| Choosing encoder-screen decision metrics or reading early epochs: which screen, fine-tune and pretraining metrics predict p̂, novel p̂ and found (recall against precision, false strength, true mass), the true-mass → p̂ conversion, stage 1 → 2 → 3 transfer; deciding when a fine-tune needs the 2,008-molecule re-validation | [Metric transfer](metric-transfer.md) ([re-validation rule](metric-transfer.md#6-when-the-503-molecule-read-is-enough), [screen criteria](metric-transfer.md#7-recommended-screen-criteria)) |
| Measuring the whole inference at test conditions without submissions: the timsTOF evaluation set (TIMS-Bench spike-ins as class 1, fold-0 `enveda-np-examples`), how it is built, its limits and scores by bundle; how the retrieval stage of `predict.py` (spectral, fingerprint and de novo lists, learned ordering) works | [timsTOF evaluation set](timstof-eval-set.md) ([retrieval stage](timstof-eval-set.md#retrieval-stage-of-the-inference)) |
