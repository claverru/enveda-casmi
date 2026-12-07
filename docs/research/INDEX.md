# Research

Analyses, design notes and literature reviews behind the experiments, each with a dated status saying what was run
and adopted. Run results themselves are in the [run logs](../validation/runs/INDEX.md).

| Read when | Document |
|---|---|
| Looking into the spectrum encoder, retrieval and candidate ranking: kNN prior and retrieval training, GLACIER and MIST forward and fingerprint models, the candidate scorer and the one-model ranker design, bit heads, found against bit precision, false tokens, rare bits and novel molecules, encoder pretraining objectives | [Encoder](encoder/INDEX.md) |
| Looking into how the decoder takes fingerprint bits: token count, strength, binary or sampled sets, simulated-encoder bits in pretraining | [Bit inputs](bit-inputs/INDEX.md) |
| Looking into the graph decoder: input and loss simplification, ring excess and ring grammar, joint hydrogens, 3D leakage, decoder size for the full cache | [Decoder](decoder/INDEX.md) |
| Choosing how to judge a decoder, an encoder screen or the generation pipeline: benchmark reliability, truth rate and ELBO, metric transfer across training stages, sampler, solver and ranking audit | [Evaluation](evaluation/INDEX.md) |
| Looking for dated audits of the code and the experiment direction: bugs, invalidated comparisons, speed, proposed queues | [Reviews](review/INDEX.md) |
| Comparing with public Kaggle notebooks: what the top public retrieval lineage does (library entropy search, PubChem documentation prior, LightGBM rankers, leader-safe fusion), board facts, licences, and our ranked gaps with local checks | [Public notebooks](public-notebooks.md) |
| Working with teammate CentralyDS after the 2026-12-07 merger: what his .534 kernel does (public stack, own rule chain, two-chain rank fusion), his board record by step, where his generated rows can be seated, and what each side can give the other | [Teammate solution](teammate-centralyds.md) |
| Considering external spectra for training or pretraining: GNPS Multiplex overlap, ion-mobility libraries, TIMS-Bench (plasma and plant spike-ins as a timsTOF class-1 evaluation set), GeMS, ReDU | [External spectra](external-spectra.md) |
