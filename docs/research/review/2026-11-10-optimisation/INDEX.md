# Optimisation review, 2026-11-10

Speed changes for every process: GeMS and decoder pretraining, encoder-only screens and full fine-tunes, the kNN
memory, validation and Kaggle prediction.

| Read when | Document |
|---|---|
| Carrying an existing speed fix from one process to another: validation-setup Tanimoto popcount, dead detector in encoder-only steps, packed-key formula votes, bucketed refresh, compiled and globally sorted prediction sampling, launch environment, view-split attention, GeMS CUDA graphs; what not to transfer (TF32, fine-tune CUDA graphs) | [Part 1: transfers](transfers.md) ([ranking](transfers.md#ranking), [coverage](transfers.md#where-each-known-optimisation-applies), [not worth it](transfers.md#not-worth-transferring)) |
| Choosing a speed change that exists nowhere in the code yet: blocked or fused kNN top-k, packed varlen peak encoder, cached cross-attention keys and values in the sampler, fp16 on Kaggle T4s, fewer denoising steps, `max-autotune` in GeMS; rejected checkpointing, optimiser, prefetch and overlap ideas | [Part 2: new cross-process optimisations](new-optimisations.md) ([ranking](new-optimisations.md#ranking), [where the time goes](new-optimisations.md#where-the-time-goes), [not worth it](new-optimisations.md#not-worth-it)) |
| Deciding which optimisation to implement next, across both parts | [Implementation order](implementation-order.md) |
| Checking prediction time on Kaggle's T4 against the 9-hour limit: per-stage split, compiled denoiser on sm75, fp16 against bf16, the idle second T4, the hidden-test extrapolation | [Kaggle T4 profile](kaggle-t4-profile.md) ([stage table](kaggle-t4-profile.md#full-run-stage-table-fp16-400-molecules-1213-spectra-25600-samples), [denoiser kernels](kaggle-t4-profile.md#where-the-denoiser-time-goes), [findings](kaggle-t4-profile.md#findings)) |
