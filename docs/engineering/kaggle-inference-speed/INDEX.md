# Kaggle inference speed

Measurements behind the submission notebook's speed on Kaggle's T4 × 2 (joint de novo step, then `predict.py`), from submission 12's baseline on. Every kernel speed-up and rejection with its status is in the [optimisation reference](../optimization-reference.md#2-catalogue).

| Read when | Document |
|---|---|
| Checking which kernel speed-ups were verified end to end and how predict runs alongside the joint step | [Verified speed-ups](verified.md) |
| Sizing the hidden run: predict after the joint step at hidden size, GLACIER on both GPUs, scored-run times, where the extra hour could go, GLACIER featurization, CPU costs in the rerank, union members and stored member names, submission 16's joint load, submission 15 v1's out-of-memory failure | [Hidden run](hidden-run.md) |
| Looking up a stage's measurement: submission 12's baseline, the predict profile on the T4, RAM loads of the pool, stored pool InChIKeys, GPU analogue search, joint load, the bank embeddings shipped by `export_joint.py`, the ranker priors read from `/kaggle/input` | [Stage measurements](measurements.md) |
