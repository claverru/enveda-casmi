# Validation

| Read when | Document |
|---|---|
| Checking how the role table (hold-out, training, read fold), training rows, pseudo-molecules, the nested validation samples and the reported MRR@25 values are defined, what they do not measure, their run-to-run and seed noise, and the 2026-11-02 validation change | [Validation protocol](validation-protocol.md) |
| Before planning a series of experiments or trusting a local read: find the ceiling first, metric blind spots, read sizes, board-population splits, shortcut checks, training-draw dilution, the visible-test warning (one-model ranker, 2026-11-19) | [Iteration lessons](iteration-lessons.md) |
| Checking what each Kaggle submission adds, its public score and the submission it builds on, or adding a new submission's annotation for the dashboard (`just dashboard`) | [Submission ledger](submissions.yaml) |
| Reading the build notes, checks and diagnoses of single submissions: submission 18's audit and diagnosis, v4 against v6, the bet-4 and MIST candidate, the ICEBERG A/B and the three ICEBERG submissions of 2026-11-19 | [Submission records](submissions/INDEX.md) |
| Finding run results by front: early iterations, decoder, bit and fine-tuning nights, rankless night, 5M and full-cache pretraining, GeMS-A encoder pretraining, staged fine-tunes, gate night, encoder screens, width 512, simulated fragments, rank-loss screen, fragment scorer | [Run logs](runs/INDEX.md) |
| Reading the light graph diffusion run, its near-zero MRR@25, the unused spectrum conditioning and the lost final weights | [Experiments](experiments.md) |
| Checking which run checkpoints, pretrained decoders, caches and external downloads still exist after the 2026-11-07 disk cleanup, and the retention rule | [Run artifacts](run-artifacts.md) |
