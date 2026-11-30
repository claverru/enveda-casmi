# Reusing the decoder in the ranker (research, 2026-11-18)

Question: the de novo decoder knows a lot about structures; can any of it feed or replace parts of the
[cross-encoder ranker](2026-11-16-deep-ranker-design.md)? Read-only: code and docs, nothing run.
Tags: **[code]** read in the code, **[local]** measured and on disk, **[est.]** estimate, **[inference]** argued.

## Verdict

**None as a new ranker component.** The decoder sees the query only through the 64 bit tokens and the formula, and
the ranker's flags are built from that same blended fingerprint and bit embedding
(`src/enveda_casmi/crossencoder/queries.py:51`, `91-172`; `crossencoder/model.py:180-184`). Whatever it computes about a candidate is a function of
(candidate graph, predicted bits, formula): it can re-express the fingerprint match, not extend its reach, and reach
on novel molecules is the binding constraint (true fingerprint .99, predicted .52, novel .39).

- Its likelihood of a candidate was measured twice and ranks worse than the fingerprint (MRR ↑ .38 against .60;
  hit@1 ↑ .412 against .557), and it lowers a fusion that includes it.
- Its hidden states carry no masses and no peak evidence, the reason the GLACIER atoms went unused; swapping one
  mass-free graph tower for another repeats that failure.
- The decoder's one useful output for ranking is already in the stack: its **samples** (de novo share and rank,
  +.017 on the board with submission 12).
- **Only read worth making:** decoder samples as a kernel over database candidates
  ([idea 11](2026-11-17-ranker-ideas.md#11-decoder-samples-as-a-kernel-over-database-candidates)), about 15 min on a
  Kaggle CPU notebook from samples on disk [est.]. Expect level; it closes the question.

## What the decoder is

- A graph-diffusion denoiser, not an autoregressive model: atoms and formula are given, bonds and hydrogens are
  denoised (`src/enveda_casmi/modeling/graph.py:308-446`). There is no teacher forcing and no tractable likelihood
  ([modular pipeline](../../validation/runs/modular-pipeline/INDEX.md), line 226); "likelihood" below means the clean
  graph's log-probability at fixed noise steps.
- Conditioning [code]: `bit_tokens` takes the top 64 bits of the blended fingerprint, embedding plus strength
  (`src/enveda_casmi/training/pretraining.py:26-33`); each layer cross-attends to them and their mean enters the
  global state (`graph.py:356-364`, `276-292`). `JointModel.tokens` adds MIST fragment states only when the
  checkpoint has `joint.fragments` (`src/enveda_casmi/modular/joint.py:125-132`, `326-349`); that variant was a no go
  ([modular pipeline](../../validation/runs/modular-pipeline/INDEX.md), line 492), so the kept line is bits only [inference; the shipped checkpoint was not opened]. No peak, m/z or intensity
  reaches the denoiser.
- Size: width 512, edge 64, 5 layers (`configs/baseline.yaml:44-49`), 44.8M parameters
  ([decoder size](../decoder/decoder-size.md)).

## Options against the code and the evidence

| Option | Feasible | Cost for 400 queries × ≤ 152 candidates | Fixes unused graph tokens / fingerprint-only matching? | Verdict |
|---|---|---|---|---|
| Likelihood of the candidate under the query's tokens | Yes; `scripts/adhoc/probe_candidate_likelihood.py:79-119` does it | One clean-graph pass over 100 candidates is about one diffusion step of 100 samples, 20-40 s on the T4 for the test; ×10 noise draws 3-7 min; scale by 1.5 for 152 candidates [est., made before the 44.8M decoder, [stage 4](../encoder/stage4-ranker.md)] | No. It is the fingerprint match through a structure prior | Closed, measured |
| Right-minus-wrong-spectrum likelihood ratio (no null condition exists for an unconditioned one) | Yes | 2× the above | No | Closed: MRR ↑ .228 [local] |
| Query-conditioned hidden states as candidate tokens | Needs `GraphDenoiser.forward` to return `nodes`/`edges` (`graph.py:440-446`); small change | As the likelihood; training is the cost: about 3.4 h an epoch through the layers [est., stage 4] | No. Tokens are a function of the bits; no mass on the atoms | No |
| Unconditioned hidden states as structure tokens | Out of distribution: no null condition or condition dropout exists, and training draws steps from 1 (`src/enveda_casmi/training/losses.py:86-96`), so a clean graph without tokens was never an input | Cacheable per structure | No. Exact candidate bits already describe the structure; atoms without masses are what failed | No |
| Pretrained backbone as the graph encoder in place of GLACIER atoms | Yes as a warm start | As above, plus unfreezing | No. Postmortem reasons 1, 3 and 4 hold for any mass-free tower | No ([postmortem](2026-11-17-cross-encoder-postmortem.md#ideas-ranked), "small graph tower warm-started") |
| Per-atom or per-bond denoising surprise as a dense map of "wrong atoms" | Yes, logits are per pair and per atom (`graph.py:444-446`) | As the likelihood | Partly in form (dense), not in content: the surprise is against the predicted bits | No as is; it is the untrained version of the [dense verifier](2026-11-17-ranker-ideas.md#4-dense-structure-verifier-which-atoms-of-this-candidate-are-wrong-bold) |
| Samples as a kernel: log Σ exp(Tanimoto(candidate, sample) / τ) | Yes, CPU, samples on disk | Free at inference (samples are drawn anyway) | No new evidence; a smoother de novo share | One confirmatory read |

## What was already tried

| Result | Number | Source |
|---|---|---|
| Rerank of the candidate pool by denoiser likelihood, MRR ↑ | −CE .381, with hydrogens .425, rank score .603, fusion .733; adding 0.05·(−CE) to the fusion gives .705 | [generation audit](../evaluation/generation-audit.md), `unfold-e5` |
| Right-minus-wrong-spectrum likelihood ratio, MRR ↑ | .228; truth first 5.8% of the time | same |
| Likelihood of database top 5 against the bit cosine, hit@1 ↑ | .412 (per pair .402) against .557, 1,159 molecules | [candidate likelihood](../encoder/same-molecule-and-conditions.md#decoder-likelihood-of-database-candidates), `ft-gate-h` |
| Best database likelihood as a class 2 / class 3 signal, AUC ↑ | .501; minus best de novo .541; cosine .569 | same |
| Decoder samples as a fingerprint, novel top-64 recall ↑ | radius 1 .726 against the input's .753; radius 2 .444 against .411; **truth removed .707 and .401** | [fingerprint gaps](2026-11-15-fingerprint-gaps.md#decoder-samples-as-a-fingerprint) |
| From-scratch graph ranker in the encoder | Learned the formula rows only | [identity objective](../encoder/encoder-identity-objective.md#why-the-from-scratch-graph-ranker-did-not-learn) |
| De novo share and rank in the stack | Top-4 input by gain; de novo list +.017 on the board. The only decoder features in the scorers: `in_novo`, `novo_share`, `novo_reciprocal`, `novo_top_share` (`src/enveda_casmi/inference/ranking.py:272-292`, `inference/boosted.py:53-54`, `crossencoder/fusion.py:21-30`); no likelihood feature exists | [postmortem](2026-11-17-cross-encoder-postmortem.md) |
| The ranker's query side | Already the joint model's blended bits and its bit-embedding table | `queries.py`, `model.py`, above |

- The two likelihood probes ran on older checkpoints, not on `joint.pt`. The mechanism does not depend on the
  checkpoint: "the decoder's likelihood barely depends on the spectrum" (audit), because the spectrum reaches it as
  64 bits.
- The sample fingerprint beats its input at radius 2 only through samples that are the truth itself. With the truth
  removed it is below the input at both radii, and exact-truth samples are what de novo share already counts. The
  .427 radius-2 figure in the same note needs GLACIER's rerank score, so it is not the decoder's.
- Untried: the kernel as a candidate score (idea 11), and the one-formula or high-noise likelihood variants. The
  latter are not worth a run: 1,920 of 1,925 held-out lists already hold a same-formula competitor, so the mix of
  size and formula was not what sank the likelihood.

## Pitfalls, should anyone build one of these

- **Leakage, direction unverified.** A decoder score is in-sample for any molecule the joint fine-tune trained on
  (MIST false mass 2.1 on training molecules against 9.5 on novel ones, [bit noise](../../validation/runs/bit-noise.md)). The postmortem
  says the joint fine-tune and the decoder pretraining held the ranker's training molecules out
  ([idea 3](2026-11-17-cross-encoder-postmortem.md#3-de-novo-candidates-and-counts-inside-the-training-lists)); I could not
  confirm the pretraining cache's exclusions. If truths were held out while pool decoys were pretrained on, the
  bias runs against the truth in training and reverses on the board, where a class-2 truth is a pool row. Fit any
  such feature on held-out molecules only, as the de novo features are.
- **Grammar.** `graph_of` rejects more than 80 heavy atoms, several fragments, elements outside
  C/N/O/F/P/S/Cl/Br/I and charges (`src/enveda_casmi/chemistry.py:32`, `141-146`). Out of range by cause, COCONUT:
  net charge 1.4%, nitro .9%, other zwitterions 1.0%, over 80 atoms .24%
  ([data audit](2026-11-12-data-audit.md#stage-1-data-preparation)); those candidates need a
  "no score" flag. Coverage falls to 44% at 1,200 Da ([board gap](2026-11-16-class2-board-gap.md), line 277).
- **Length bias** is small here: lists are within 10 ppm and nearly all hold same-formula competitors with equal
  pair counts. Per-pair normalisation changed .412 to .402.
- **Inference cost** is not the obstacle (minutes on the T4, above). Training through the denoiser is, and a
  fixed-noise score needs several draws to be stable (retest r .64 for the random-step version,
  [decoder metric](../evaluation/decoder-metric.md)).

## First experiment and read

Idea 11 as written, nothing more:

- **Where:** one Kaggle CPU notebook, about 15 min [est.]. Inputs: the held-out candidate tables, the
  merged-64 de novo lists of `scripts/adhoc/sample_crossencoder_novo.py` (top 25 by count) and the head's
  per-candidate scores; check that counts and scores are saved per candidate before launching, the estimate
  assumes so.
- **Score:** per database candidate, log Σ_samples share · exp(Tanimoto / τ) on Morgan bits, two values of τ; then a
  one-weight sum with the head's score, fitted on half the molecules and read on the other half.
- **Read ↑:** truth-listed lists (1,925, head .569), novel with a close competitor (213, head .624) and held-out
  novel class 2 (.436); report the candidates' de novo share beside it, since the kernel must beat that, not zero.
- **Keep** only if novel rows rise over the de novo share; otherwise close decoder reuse in the ranker.

## Where the decoder does belong

- Its samples are candidates and counts. The open item there is de novo candidates inside the ranker's training
  lists: the postmortem ranks it third ([idea 3](2026-11-17-cross-encoder-postmortem.md#3-de-novo-candidates-and-counts-inside-the-training-lists)),
  the later ranker note puts it on the [kill list](2026-11-17-ranker-ideas.md#kill-list) as plumbing. The two notes
  disagree and this one does not settle it.
- A structure model that reads the spectrum directly (peaks with masses against the candidate's fragments) is a
  different model, not a reuse: the [dense verifier](2026-11-17-ranker-ideas.md#4-dense-structure-verifier-which-atoms-of-this-candidate-are-wrong-bold)
  could warm-start from the denoiser, but its evidence would come from the fragment wiring, not from the decoder.
