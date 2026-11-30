# Encoder pretraining alternatives to donor-peak ELECTRA

Research of 2026-11-08 on stage-1 encoder pretraining tasks beyond donor-peak ELECTRA, written before any was built. The objectives screened later and their results are in [encoder pretraining runs](../../../validation/runs/encoder-pretraining.md); the first task survey is in [pretraining objectives](../pretraining-objectives.md).

| Read when | Document |
|---|---|
| Choosing a stage-1 pretraining beyond donor-peak ELECTRA by whether it reaches the kNN query: the ranked options, the local evidence (isotope shortcut, pretext task never touching the kNN query, Tanimoto-faithful 256-d space, GeMS-A run identity), the literature and how to reproduce section 1 | [Survey and local evidence](survey.md) |
| Reading one option in detail: noisy-student distillation on GeMS-A, ELECTRA with a learned generator, spectrum-structure contrastive pretraining with isomer negatives, DreaMS-embedding distillation, the Multiplex Synthesis Library as stage 1.5, and the options not recommended | [Options in detail](options.md) |
| Designing or reproducing objective E (masked intensity ranking from m/z) or F (held-out peak prediction from the precursor token): local evidence, losses, what was considered and not chosen | [Objectives E and F](objectives-e-f.md) |
| Designing or reproducing objective H, DINO-style self-distillation of the precursor token over 4,096 prototypes: rationale, local evidence, views, precursor blinding, loss, hyperparameters, collapse monitoring, risks and code | [Objective H: DINO](objective-h-dino.md) |
