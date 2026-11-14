# Autoresearch log

| Read when | Document |
|---|---|
| Reading the goal and unattended-loop rules, the `chained-rank-e20` baseline and the first 5-epoch runs (tokens, focus, oracle and predicted bits, kNN bits, budget, live DreaMS, isomer head, light encoder) on the pre-2026-11-02 validation | [Early iterations](early-iterations.md) |
| Looking up the first days' research notes and checks: queue from the research subagents, gradient-norm loss weights, live DreaMS VRAM slowdowns, the 2026-11-02 audit, relatives test, bundle ablation, electron and fragment mass offsets | [Early findings](early-findings.md) |
| Reading `clean-e5` to `capacity-e5` on the corrected validation (self-conditioning, dropout, valence projection, hydrogen head, FRIGID, `pretrain-coconut`) and the cliff, size, constrained-decode and per-molecule notes | [Corrected validation](corrected-validation.md) |
| Checking light-encoder changes from `massprior-e5` to `fold4096-e5`: mass-defect banks, subformula tokens, fingerprint unfolding, kNN sharpness, encoder learning rate, isomer weight | [Encoder night](encoder-night.md) |
| Reading full 5M decoder pretrainings and their fine-tunes: `pretrain-5m`, joint hydrogens, distogram, 3D diffusion, [rewiring and its ablations](decoder-pretraining.md#rewired-5m-pretraining), no-teacher fine-tuning | [Decoder pretraining at 5M](decoder-pretraining.md) |
| Reading the short-pretraining decoder benchmark night: ring excess, rewiring, learning rate 8e-4, RRWP, guidance, absorbing noise, rollout | [Decoder night](decoder-night.md) |
| Reading the teacher-fading and bit-input fine-tunes (`fade2k3-e5`, sampled, pooled and binary bits, bit-token counts) and the run-to-run spread | [Fine-tuning night](finetuning-night.md) |
| Comparing simulated-encoder against clean bits in pretraining, the gate benchmark, the timsTOF flag fix and the adopted champion `clean-fade2k3-e5` | [Bit pretraining](bit-pretraining.md) |
| Following the rankless and encoder-head simplification front: no rank loss, no kNN, bit contrast, hard rivals, differentiable kNN prior (`knngrad`), distilled retrieval, gate, dedup, per-peak readout, the bit-token probe, novel p̂, and the [night outcome](rankless-night.md#night-outcome) | [Rankless night](rankless-night.md) |
| Building or rebuilding pretraining caches on Kaggle CPUs: 5M, 15M, 50M, 55M, 75M and full PubChem batches, ETKDG coordinates, host and worker speed, the additive described store | [Pretraining caches](pretraining-caches.md) |
| Checking whether a backlog idea was already built or closed: SAFE and pointer decoders, DreaMS removal, final-step sharpening, formula draw split, generation audit | [Closed backlog ideas](closed-backlog-ideas.md) |
| Recovering from WSL restarting every 2.4 minutes after an out-of-memory kill (`OOMPolicy`, `init.scope`) | [WSL crash loop](wsl-crash-loop.md) |
| Reading the 2026-11-10/11 width night: the 512 collapse and its diagnosis, QK norm, logit clipping, two GeMS passes, the 2e-4 stage-3 peak, the 5M decoders at token widths 512 and 256 with matched controls, E1 pool tower, the decoder-path and artefact checks, the morning summary | [Width-512 night](width-512-night.md) |
