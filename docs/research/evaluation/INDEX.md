# Evaluation research

| Read when | Document |
|---|---|
| Deciding how far `benchmark_decoder.py` predicts fine-tuning: transfer of validity, true and predicted found, statistical power | [Decoder benchmark review](benchmark-review.md) |
| Choosing a decoder metric: truth sample counts and p̂, fixed-noise ELBO, guardrails, validation size and its check on saved checkpoints | [Decoder metric](decoder-metric.md) |
| Checking the generation pipeline end to end: sampler and solver correctness, formula mismatches, scaling with samples, rank fusion, 25 steps, Kaggle hygiene | [Generation audit](generation-audit.md) |
| Choosing encoder-screen decision metrics or reading early epochs: which screen, fine-tune and pretraining metrics predict p̂, novel p̂ and found (recall against precision, false strength, true mass), the true-mass → p̂ conversion, stage 1 → 2 → 3 transfer; deciding when a fine-tune needs the 2,008-molecule re-validation | [Metric transfer](metric-transfer.md) ([re-validation rule](metric-transfer.md#6-when-the-503-molecule-read-is-enough), [screen criteria](metric-transfer.md#7-recommended-screen-criteria)) |
