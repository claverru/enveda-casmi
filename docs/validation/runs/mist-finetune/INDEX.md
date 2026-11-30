# MIST fine-tune

MIST fine-tuned on our spectra for every test adduct as a second fingerprint predictor, from 2026-11-14. The role-table MIST (`finetune-merged-64-roles`) is in [role-table length runs](../role-table-length-runs.md).

| Read when | Document |
|---|---|
| Reading how MIST is fine-tuned and how it read: steps, recipe, CPU and GPU profiles, commands, bars, the 2026-11-14 readout and the later fine-tunes of 2026-11-15 | [Recipe, profiles and readout](recipe-and-readout.md) |
| Reading the MIST fine-tune with simulated COCONUT spectra, the merged multi-spectrum input and the 32-subformula token variant | [Simulated COCONUT and merged input](simulated-and-merged.md) |
| Reading the radius 0-1 weighted objective, the same-formula isomer contrastive term, the bit refiner (self-attention across candidate bits) and its v1 result and v2 | [Objectives and the bit refiner](objectives.md) |
| Reading the 64-subformula 20,000-step MIST (merged-64), the joint runs killed at the end of epoch 0 and the second failure of the merged-32 joint with its fixes | [Merged-64 and the joint failures](merged-64-and-joint.md) |
