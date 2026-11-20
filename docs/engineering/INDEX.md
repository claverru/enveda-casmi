# Engineering

| Read when | Document |
|---|---|
| Speeding up decoder pretraining, fine-tuning, encoder-only screens or GeMS-A pretraining: fixes and rejections (recompiles, fused AdamW with clipping, CUDA graphs, `specialize_float`, float64 `encode_mz`, attention path), the optimisation pass, the one-molecule-batch compiler pitfall, disk and tmpfs, profilers, what is left in fine-tuning | [Training speed](training-speed.md) |
| Recovering from WSL restarting every 2.4 minutes after an out-of-memory kill (`OOMPolicy`, `init.scope`) | [WSL crash loop](wsl-crash-loop.md) |
| Speeding up the Kaggle submission notebook: submission 12's stage times, the open levers (predict's pool reads, GPU overlap, compile cache) and the bank embeddings shipped by `export_joint.py` | [Kaggle inference speed](kaggle-inference-speed.md) ([shipped bank memory](kaggle-inference-speed.md#shipped-bank-memory)) |
| Before launching the encoder screen, MIST or joint length runs: what each already uses, the ranked equivalent and behaviour-changing levers left (validation host work, bank refresh, `save_last` copies, MIST's pair path, gradient checkpointing), corrected ETAs | [Training-speed audit, 2026-11-20](training-speed-2026-11-20.md) ([encoder validation](training-speed-2026-11-20.md#validation-task-3)) |
