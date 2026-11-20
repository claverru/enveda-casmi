# Decoder size for the full pretraining cache

**Status, 2026-11-08.** Recommendation B was adopted: `pretrain-full-d512` (d512, edge 64, 5 layers) on the full cache
([Full-cache pretraining](../../validation/runs/full-cache-pretraining.md)).

Question: which `GraphDenoiser` size to pretrain on `data/prepared/pretraining-v1.1-da70167cce11` (85,762,833 structures,
compact, at most 80 heavy atoms), and how long one pass takes at each size. Sections 1-4 are estimates from code,
configs, metrics CSVs, run logs and a profiler log; the [measurement](#measured-2026-11-07) replaces their timings.

## 1. The current decoder

`configs/baseline.yaml`: dim 256, edge_dim 64, `graph_depth` 5, 8 heads, `EDGE_FEED` 128, 64 bit tokens of width 256.

| Part | Parameters |
|---|---|
| 5 `GraphLayer`s (about 33·d² + 7·d·e + 256·e each) | 11.46M |
| Input embeddings, globals, `condition`, output heads | 0.23M |
| **Denoiser** | **11.69M** |
| Bit embedding 4096×256 + strength (shared with the encoder, trained in pretraining) | 1.05M |
| **Pretrained decoder state** | **12.74M** |

`decoder.pt` of `pretrain-5m-clean` is 51.08 MB, so 12.77M fp32 values, which matches. Lightning's 21.4M counts the
whole `MoleculeModel`.

Forward cost at the full cache's mean batch: 113 molecules, about 88.5k atom pairs, width about 28 (from the
`SizeBatchSampler` rule, `min(128, 150000 // W²)`, applied to the cache's atom-count histogram).

| Term | MACs per unit per layer | Forward GMACs per step |
|---|---|---|
| Pairs (`edge_multiply`, `edge_add`, `edge_out`: 3·d·e; `edge_feed`: 2·e·128) | 65.5k per pair | 29.5 |
| Atoms (cross-attention Q and out, Q/K/V, `node_out`, 4× feed-forward, endpoints: about 14·d²) | 0.95M per atom | 15.6 |
| Molecules (K/V over 64 tokens at width 256: 64·2·256·d; globals: about 17·d²) | 9.5M per molecule | 5.4 |
| **Total** | | **50 GMACs forward, about 300 GFLOPs forward plus backward** |

At the measured 29.2 steps a second, that is about 8.8 TFLOP/s, about 25% of the 3090's dense bf16 tensor peak
(35.6 TFLOP/s with fp32 accumulation). The step is mostly memory traffic. In the profile `prof5_faster.log` (20 steps,
pre-CUDA-graph code, 36.6 ms of GPU time a step), `mm`, `addmm` and `bmm` take 29%, AdamW 2-3%, and the rest is
Triton pointwise and softmax kernels on the B×N×N×d pair tensors of `GraphLayer.attend`. Cost therefore grows with
d (pair tensors and pair matmuls), with e (pair matmuls), and with layers, while most parameters sit in the d² node
and global matrices. **Width d buys parameters most cheaply. Edge width e adds cost and almost no parameters** (64 to
96 adds 0.6M parameters and about 40% to the step).

## 2. Data against parameters

| Quantity | 5M cache, 3 passes (`pretrain-5m-clean`) | Full cache, 1 pass |
|---|---|---|
| Structures | 4.38M × 3 | 85.76M |
| Heavy atoms seen | 352M | 2.21B |
| Bonds seen (about 1.1 per atom) | about 0.39B | about 2.4B |
| Supervised pair entries (N² per molecule) | 11.2B | 67.0B |
| Atoms per parameter at 12.7M (Chinchilla optimum about 20) | 28 | 174 |
| Compute (6·forward MACs·steps) | about 3.8e16 FLOPs | about 2.3e17 FLOPs |
| Chinchilla-optimal parameters for that compute, √(C/120) | about 18M | about 44M |

Counting one atom as one token, the decoder spends 1.2 × 6N FLOPs per atom, so C ≈ 6·N·D holds within ±25% at every
size below. By that heuristic the 12.7M decoder was about compute-optimal for the 5M run (28 atoms per parameter).
One full pass gives 6× the compute and 6× the data, so the optimum moves to roughly 40-70M parameters. Within one
pass, data is no longer the limit at any size I consider: every candidate below sees 40-85 atoms per parameter.

What the local curves say:
- **No memorisation at 12.7M, even at 1.2M structures.** Train graph loss over the 3,000 steps either side of each
  pass boundary barely moves: `pretrain-5m-clean` .1081 → .1053 and .1018 → .1014; `pretrain-5m` .1103 → .1123 and
  .1051 → .1070; `pretrain-coconut` (1.2M) .1134 → .1098 and .1055 → .1078. Repeated molecules score like new ones,
  so train loss equals held-out loss, and the model is limited by capacity and compute, not by data.
- **Still falling at the end.** `pretrain-5m-clean` graph loss by pass end: .1085, .1023, .0969 (all losses .137,
  .129, .121). The last pass falls .1008 → .0969 while the cosine anneals; the anneal gives part of that fall, and
  the decoder had not stopped improving.
- **Small loss gaps carry large downstream gains.** `pretrain-coconut` → `pretrain-5m` (old code) moved final graph
  loss only .106 → .104, yet true-fingerprint found went 19.6% → 38.6% and the fine-tuned MRR .0579 → .0739. Most of
  the loss is irreducible (non-bonded pairs, noise level), so compare sizes on the decoder benchmark, not on the
  train loss.
- **Depth.** `depth-e5` (5 → 6 layers, from scratch on the 268k labelled structures) had better graph loss and
  validity and ran 20% slower. The cost model below predicts +18%, which confirms its decoder share. Its lower found
  (3.4% against 4.2%, one seed, no pretraining) says nothing about pretraining capacity.
- **The ring excess** (46% of samples with a 7+-ring against 4.5% in the truth) is a formula-conditioned prior of the
  decoder that only more data and passes have reduced ([Decoder night](../../validation/runs/decoder-night.md)). That is the kind of error more capacity
  plus more data should cut.

Literature, briefly, from memory and not rechecked:
- Chinchilla: about 20 tokens per parameter at the compute optimum, C ≈ 6ND.
- Kaplan: bigger models are more sample-efficient, and the loss is flat across width-to-depth ratios over a broad
  range (d/L of 51-102 here).
- Muennighoff: up to about 4 repeats of the data are worth nearly as much as fresh data.
- Masked or discrete diffusion LMs follow Chinchilla-like laws but need more compute for the same loss.
- Molecular generators at this data scale: GP-MoLFormer 47M and SAFE-GPT 87M on about 1.1B molecules; ChemGPT kept
  gaining with model size on 10M molecules.
- DiGress and DeFoG use this layer type at dx 256, de 64 with 12 layers on MOSES and GuacaMol (about 1.5M molecules).
- DiffMS gained from decoder pretraining data alone: 0.2M → 2.8M took top-1 from 3.6% to 8.3%.

Two discounts against going to the full optimum:
- Molecular graphs carry far less entropy per atom than text per token, and diffusion supervises one noise level
  per molecule per step. Both favour more data per parameter than 20.
- Every fine-tune and the Kaggle inference pay the wider decoder's cost too.

## 3. Candidates

All keep edge_dim 64 (so `EDGE_FEED` 128 stays 2·e) and condition tokens at 256. Cross-attention uses
`nn.MultiheadAttention(graph_dim, heads, kdim=256, vdim=256)`: the K/V projections that exist anyway map 256 → d,
with no new module. `self.condition` becomes `Linear(256, graph_dim)`. This needs a decoder width field (`graph_dim`)
next to `model.dim`, which the encoder, bit predictor, memory, formula and rank heads keep at 256.

Step-cost model: 10% fixed (losses, rewiring, structural features, optimiser), 29% matmul scaled by MACs, 61%
pointwise scaled by pair-tensor width L·(6d + 3e). It reproduces `depth-e5`'s +20%. Base pass: 19.03 × the 5M cache's
40,688 steps = about 774k steps; at the 5M run's 23.2 minutes per pass (29.2 steps a second), that is **7.0-7.4 h,
taken as 7.2 h**, plus about 5 minutes of compile and graph recording once. Memory scales from the measured 4.3 GiB
peak by pair-tensor width. The `MAX_BATCH_PAIRS` 150k batches fit at every size, so no estimate assumes smaller
batches. Fine-tune epochs scale `pretrained5mrewire-e5`'s 8.1 minutes (4:57 of training steps and 1:38 of
validation, both scaled, plus 1.5 minutes fixed).

| Size | Params ↑ | Step cost vs today ↓ | Hours per full pass ↓ | Minutes per 5M pass ↓ | Peak memory, GiB ↓ | Fine-tune epoch, min ↓ | Atoms per param per pass | Chinchilla N for that compute |
|---|---|---|---|---|---|---|---|---|
| Today: d256 e64 L5 | 12.7M | ×1.00 | 7.2 | 23 | 4.3 | 8.1 | 174 | 44M |
| **A: d384 e64 L5** | 26.2M | ×1.46 | 10.5 | 34 | about 6.2 | about 11 | 85 | 57M |
| **B: d512 e64 L5** | 44.8M | ×1.96 | 14.1 | 46 | about 8.1 | about 14.4 | 49 | 69M |
| **C: d512 e64 L6** | 53.4M | ×2.33 | 16.8 | 54 | about 9.7 | about 17 | 41 | 76M |
| Dominated: d256 e64 L8 | 19.7M | ×1.54 | 11.1 | 36 | about 6.9 | about 11.6 | 113 | 56M |
| Dominated: d384 e96 L8 | 41.9M | ×2.52 | 18.1 | 58 | about 10.3 | about 18 | 53 | 80M |

Depth-only (d256 L8) costs more than A for fewer parameters, and widening e (d384 e96 L8) costs more than C for fewer
parameters.

Risks:
- **A**: lowest. Still 1.3-2× below the compute-optimal size, so part of the full cache's value stays unused.
- **B**: one change (width only). The learning rate must drop. 8e-4 was tuned on short d256 runs, and 1.6e-3 was
  already worse there. Scaling as 1/width gives 4e-4. Fine-tunes run about 1.8× slower.
- **C**: B plus one layer. Closest to the optimum, but every later fine-tune runs about 2.1× slower. Fewer
  experiments fit before the 14 December deadline.
- **All**: the cost split comes from a pre-CUDA-graph profile. Narrow batches (57% of steps) may absorb part of the
  widening, so true factors could sit up to about 20% lower, or higher if bigger CUDA-graph pools change recording.
  The cosine schedule is fixed to the planned steps, so stopping early leaves the learning rate un-annealed. The
  compact cache's loader rate was never measured; it needs about 15-30 batches a second, against 240 measured on the
  old format. Kaggle inference (about 400 molecules × 64 samples) stays near an hour at ×2, well inside the 9 hours,
  though `generation.sample_batch` 512 may need lowering on a 16 GB Kaggle GPU.

## 4. Recommendation

**B: d512, edge 64, 5 layers (44.8M parameters), one pass over the full cache, learning rate 4e-4, warmup fraction
0.2. About 14 h, ±20%.** Reasons:
- One pass is the right count at every size here. Even at 45M the pass supplies 49 atoms per parameter, above the
  Chinchilla ratio, and every Chinchilla-optimal size exceeds the candidate it belongs to. A second pass is worth
  less than more parameters. With a budget near 17 h, choose C for one pass rather than B for 1.2 passes.
- Width alone makes it a single focused change. It gets 3.5× the parameters for about 2× the step, where depth or
  edge width get fewer parameters for more cost.
- C stays the option if slower fine-tunes are acceptable. A is the fallback if 14 h or 1.8× fine-tunes are too much.

Optional gate before the 14 h run: one pass of B over the 5M cache (about 46 minutes), benchmarked with
`scripts/adhoc/benchmark_decoder.py` against `pretrain-5m-clean` (d256, 3 passes, 70 minutes, already done). If one
pass of the wide decoder matches or beats three passes of the narrow one at two thirds of the compute, capacity is
the binding constraint. If it clearly loses, keep d256 and spend the time on passes.

## Numbers that need a GPU timing check (ask first)

1. **Steps a second and peak memory for B (and A or C if wanted)** on full-cache batches with the real loop:
   `scripts/adhoc/profile_pretraining_loop.py`, about 2,000 steps after compile, about 10-15 minutes per size. This
   confirms the ×1.46, ×1.96 and ×2.33 factors, the largest uncertainty here.
2. **Base rate on the full cache at d256**, in the same session: the 7.2 h base assumes the 5M rate holds for the
   full cache's slightly narrower batches (88.5k against 93.4k pairs a step).
3. **Loader throughput on the compact format**: batches a second with 12 workers, and the sampler's start-up time and
   RAM on 85.8M draws. CPU only, but it is a run.
4. **Fine-tune step and validation time with the chosen decoder** (`scripts/adhoc/profile_finetune.py`), to replace
   the scaled fine-tune epoch estimates.


## Measured, 2026-11-07

`scripts/adhoc/profile_pretraining_loop.py` on the full cache (`pubchem_molecules` 124,859,499), 3,000 steps, timed
over steps 2,000-3,000, all on the RTX 3090; widths set through `model.dim`, so condition tokens are full width too
(slightly heavier than the planned 256-wide tokens). The same profiler read 24.8 steps/s on the 5M cache where the live
run settled near 29, so live passes should be about 9% faster than the profiler's hours.

| Size | Decoder parameters | Steps/s ↑ | Profiler hours per pass ↓ | Expected live hours ↓ | Peak GPU memory ↓ | Peak RAM ↓ |
|---|---|---|---|---|---|---|
| d256 L5 (today) | 12.7M | 26.6 | 8.1 | about 7.4 | 4.3 GiB | 9.8 GB |
| d384 L5 | 27.3M | 11.7 | 18.4 | about 16.8 | 5.4 GiB | 10.3 GB |
| d512 L5 | 47.3M | 16.6 | 13.0 | about 11.9 | 6.7 GiB | 10.4 GB |
| d512 L6 | 56.2M | 14.2 | 15.2 | about 13.9 | 7.7 GiB | 10.7 GB |

775,8xx steps per pass at every size. d384 is anomalously slow (slower than d512, no recompile warnings); not
investigated, and d512 dominates it.
