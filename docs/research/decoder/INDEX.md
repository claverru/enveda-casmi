# Decoder research

| Read when | Document |
|---|---|
| Removing or replacing decoder inputs and losses: cycle counts, walks, strain flags, distances, RRWP, valence and budget losses, hydrogen head, endpoint terms | [Decoder simplification audit](simplification-audit.md) |
| Checking which ring-level properties separate real molecules from decoder samples (ring-system shapes, ring environments, medium rings) and rejection at decoding | [Ring grammar](ring-grammar.md) |
| Reviewing literature on ring statistics in graph diffusion: guidance, time distortion, loss weighting, stochasticity, ring targets, projectors | [Topology learning](topology-learning.md) |
| Understanding the joint bond and hydrogen diffusion: per-element hydrogen noise, capacity and deficit inputs, sum loss, S and P valence states, the joint solver | [Joint hydrogens](joint-hydrogens.md) |
| Asking why joint-hydrogen fine-tunes ended slightly behind: encoder signal, hydrogen trajectories, rewiring's validity cost | [Joint-hydrogen regression](joint-hydrogen-regression.md) |
| Reviewing literature on one modality leaking the other in joint diffusion (3D against bonds, structure against sequence) and exposure bias | [Cross-modal leakage](cross-modal-leakage.md) |
| Asking whether bonds and hydrogens should be denoised on staggered clocks (APEX asynchronous prefix denoising, hydrogens-first or hydrogens-lag schedules) and the [hydrogen-ceiling diagnostic](staggered-denoising.md#4-result-hydrogen-ceiling-diagnostic) that stopped it | [Staggered denoising](staggered-denoising.md) |
| Sizing the decoder for the full PubChem cache: parameters, step cost, data per parameter and the measured steps a second | [Decoder size](decoder-size.md) |
| Asking whether ELECTRA-style replaced bit tokens and a fake-token detector in decoder pretraining help on noisy encoder bits: what simencoder already settled, the co-occurrence and same-formula pool probes, strengths fakes must match, the warm-start test, and [detector use at Kaggle inference](electra-bit-pretraining.md#6-use-at-kaggle-inference) (gate, rerank, query diversity, re-conditioning) | [ELECTRA bit pretraining](electra-bit-pretraining.md) |
