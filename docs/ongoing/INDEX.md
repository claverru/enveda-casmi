# Ongoing work

| Read when | Document |
|---|---|
| Finding experiment runs and decisions by front: early iterations, corrected validation, encoder, decoder and fine-tuning nights, 5M decoder pretraining, bit pretraining and the champion, the live [rankless night](autoresearch/rankless-night.md), pretraining caches, and [closed backlog ideas](autoresearch/closed-backlog-ideas.md) | [Autoresearch log](autoresearch/INDEX.md) |
| Following the full-cache decoder pretraining `pretrain-full-d512`: setup, smooth per-pass learning-rate decay, the Windows Update restart and the smooth-decay resume from 500k, checkpoints, training losses, the queued `full-d512-e5` fine-tune | [Full-cache pretraining](full-pretraining.md) |
| Screening spectrum representations (mass-RoPE, ppm-aware features, early fusion of a molecule's spectra) with an encoder-only fine-tune: the encoder-only mode, variants, queue and results | [Encoder-only screen](encoder-screen.md) |
| Pretraining the encoder on unlabelled GeMS spectra (stage 1 of the staged plan): GeMS-A conversion, the replaced-peak (ELECTRA) task and its shortcut controls, the encoder_weights handoff, transfer screens | [Encoder pretraining](encoder-pretraining.md) |
| Speeding up pretraining, GeMS-A encoder pretraining or fine-tuning: recompiles, fused AdamW with gradient clipping, CUDA graphs and `specialize_float`, float64 `encode_mz` and the attention path, the profilers, and what to check in fine-tuning | [Training speed](training-speed.md) |
