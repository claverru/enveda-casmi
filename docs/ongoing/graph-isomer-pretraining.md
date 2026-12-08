# Graph encoder isomer pretraining

Self-supervised pretraining of a compact pair-aware `GraphEncoder` (`src/enveda_casmi/modeling/graph_encoder.py`) for
reuse in the top-25 MS/MS ranker. Worktree `../enveda-CASMI-graph-isomer`, branch `idea/graph-isomer-pretrain`. Script
`scripts/pipeline/pretrain_graph_encoder.py`; status: encoder trained; ranker test run
`runs/wt-graph-isomer-w384-inner0` stopped by the user at step about 10.5k of 21,786 (2026-12-08 10:50 Spain time;
about 3.1 steps/s against S94's 5.4, with 11 GB of swap in use; epoch-1 read board-like .604)
([Ranker test](#ranker-test)).

## Ranker test

Does the frozen encoder help the one-model ranker? One ranker on S94's inner-0 recipe
(`runs/wt-full-blind-inner0/options.json`: same packs, inner fold 0 held out, seed 20261116) plus
`--graph-embedding`: each candidate's 384-d molecule vector enters its scalar token through a zero-initialised MLP
(a learned vector for structures outside the encoder's domain), so step 0 equals S94. Candidate vectors come from
`scripts/adhoc/build_graph_embeddings.py` (16.91M unique candidate structures of the five fold packs, 16.70M encoded,
SMILES parsed directly: stored canonical SMILES gave the store's graphs on 1,000 of 1,000 pool molecules). This
worktree's code rescored S94's checkpoint on pack 0 bit-identically (3.9M rows), so S94's recorded pack reads are the
control. Read against S94 by class, on the same slices S113 reported; a gain concentrated in class 3 needs care, since
the encoder saw pool structures but no de novo decoys. Kaggle inference is not wired (`predict_ranker.py` and
`fast_score.py` would need the encoder run on test candidates).

## Result

`outputs/training/graph-isomer-infonce-w384-lr27/graph-encoder.pt` (width 384, 20.4M parameters, learning rate 2.7e-4,
git `c347371`, seed 0), 2026-12-08 00:11-03:24 Spain time on the RTX 3090. Constant phase early-stopped at step 76k
(best val/loss .687 at 60k); the 12k-step cooldown from 60k reached val/loss .656, top-1 .874 (COCONUT .894, PubChem
.854; easy .974, mid .807, hard .707), and the export took the cooldown checkpoint. Width 384 tracked width 256 within
about .006 at equal steps up to 24k, then kept improving past width 256's plateau (best .725 at 26k).

The width-384 run at 4e-4 (`graph-isomer-infonce-w384`) was stopped at step 11,260: it
was stable but trailed width 256 at every step (val/loss .938 against .801 at 8k, top-1 .794 against .835, hard .575
against .630, training loss .12-.14 higher), consistent with too large an Adam step for the wider layers; 2.7e-4 is
4e-4 x 256/384. The
width-256 run `graph-isomer-infonce` was stopped at step 30,430 (best val/loss .725 at 26k, top-1 .857, hard .676) to
make room for it; its checkpoints are kept.

## Task

A bond-cleaved subgraph of each molecule must find its parent among 16 isomers of the same formula (symmetric
InfoNCE, label smoothing 0.05, padded slots masked). The view is cut on the GPU:

- one random bond (`bond > 0`) whose removal leaves a component with 45-75% of the heavy atoms;
- otherwise a pair of the sampled bonds of the same kind (two ring bonds, or two bridges);
- otherwise a connected ball around a random atom (exact radius by binary lifting over reach powers, then a random
  part of the next shell).

Broken bond orders become hydrogens on the kept endpoints, so the fragment is a closed-shell neutral; every feature
(`graph_features`, 8-step RRWP, per-atom CH_k mass) is recomputed on it.

## Data and split

- **Store:** `data/prepared/pretraining-v1.1-da70167cce11`, read only; COCONUT flags from
  `retrieval-v1-62af54aa18f0/pool/coconut.npy`; no new cache.
- **Formula index (load time):** exact heavy-element counts packed 7 bits per element into one `uint64`, with the
  total H; molecules under 6 heavy atoms and the 280 rows matching `bench-ood-keys` (1,499 ik14) dropped.
- **Size:** 1,486,846 formulas with at least 2 isomers (84.6M molecules); 70,783 contain COCONUT, 309,206 PubChem-only
  formulas have at least 16.
- **Order inside a formula:** COCONUT first, then a bottom-4 MinHash of the Morgan bits. Neighbours in this order have
  mean Tanimoto .342 against .196 for random pairs (400 validation formulas).
- **Validation:** 1,024 COCONUT-bearing and 1,024 PubChem-only formulas (all with at least 16 isomers, picked by a
  hash of the formula), absent from training. Batches are frozen (seed 7): half a contiguous sorted slice, half
  uniform, with Tanimoto difficulty buckets by each query's nearest isomer (< .4, .4-.7, >= .7).
- **Training batches:** 8 formulas x 16 isomers from one heavy-atom width bucket (16, 24, ..., 80); 4 formulas for
  widths 72 and 80, which need about 26 GB at 8 (measured 16.3 GB at width 64). Half COCONUT-bearing, half PubChem-only,
  weighted by `min(size, 256) ** 0.5`.

## Model

Depth 6, width 256, pair width 64, 8 heads, FFN x2, 8 RRWP steps: 9.37M parameters (the brief estimated 6.5M).
Layers reuse `GraphLayer.attend` without the spectrum cross-attention or time conditioning; training uses the dense
path, validation the fused Triton kernel (max difference .02 on outputs of scale .8). The molecule vector reads the final global state and the
node and edge summaries (mean and max). Projection head 256 -> 256 ->
256 with a learned temperature (initial .07, scale capped at 100), dropped on export. `graph-encoder.pt` holds
`{"config", "state_dict"}`; `load_graph_encoder` reads it.

## Schedule

AdamW 4e-4, weight decay .01 on matrices, betas (.9, .95), bf16, clip 1.0, compiled encoder (static widths). Warmup
1,000 steps, constant until early stopping on `val/loss` alone (no step cap; min delta .001; the width-384 run
validates every 4,000 steps with patience 4), then a linear cooldown from `constant-best.ckpt` with its AdamW state over 15% of the best step (4k-20k,
rounded up to a validation multiple). The export takes the better of the two best checkpoints.

## Profile

RTX 3090, 2026-12-07 (scratch runs `smoke`, `speed`, `verify`):

- **Load:** formula index 16.3 s, 4.2 GB anonymous RAM peak (bench-key exclusion in a spawned Polars process
  overlapped with the NumPy counts and sketches; unique and sort on the GPU).
- **Cleaved views:** on 60 real batches every view is connected, within 45-75% and below the H cap; 82% single cut,
  16% bond pair, 2% ball. 0.86 ms GPU and 2.8-3.2 ms wall per batch (launch-bound, about 3% of a step).
- **Speed:** 113 ms per step after warm-up (8.8 steps/s, about 1,130 molecules/s with both views), median GPU use
  82%, nvidia-smi peak 18.4 GB; validation (265 batches, 32,768 molecules) about 8 s. 22 compiled shapes, all in the
  first minute, none in the cooldown (it reuses the phase-1 module); recompile limit raised to 64.
- **Learning (verify run, all parameters receive gradients):** val/loss 1.99 -> 1.66 over 400 constant steps (top-1
  .389 -> .529, hard .193 -> .282; random 1/16 = .0625), then 1.43 after a 200-step cooldown (top-1 .587, hard .301).
- **Width 384 (20.4M parameters), compiled, peak allocated:** 128 molecules at width 32 97 ms / 6.0 GB, 48 205 ms /
  13.7 GB, 56 258 ms / 18.7 GB, 64 296 ms / 21.8 GB (too tight with the run's overhead, so `--wide-from 64`); 64
  molecules at 64 158 ms / 11.1 GB, 72 199 ms / 14.2 GB, 80 244 ms / 17.7 GB. About 1.25-1.3x the width-256 step time.

## Launch

```bash
cd ../enveda-CASMI-graph-isomer && PYTHONPATH=src:. setsid nohup .venv/bin/python -m scripts.pipeline.pretrain_graph_encoder --run-id graph-isomer-infonce-w384-lr27 --learning-rate 0.00027 --encoder.dim 384 --val-interval 4000 --patience 4 --wide-from 64 > outputs/training/logs/graph-isomer-infonce-w384-lr27.log 2>&1 &
```
