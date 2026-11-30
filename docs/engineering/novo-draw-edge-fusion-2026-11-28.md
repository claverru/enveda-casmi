# De novo draws: edge projections fused into the Triton kernel (2026-11-28)

Change #3 of [De novo draw speed-ups](novo-draw-speedups-2026-11-28.md), prepared read-only for Wave 4 of the
[48 h queue](../validation/runs/post-phase-3-queue/INDEX.md). Patch, **measured 2026-11-29 and rejected (slower; reverted, see section 4)**:
[novo-draw-edge-fusion-2026-11-28.patch](novo-draw-edge-fusion-2026-11-28.patch) (`git apply --check` passes on the
working tree). Every number is **[est.]** until section 3 runs. Apply it only while no job imports the tree.

## 1. What is fused

Today `GraphLayer.attend` (`modeling/graph.py`) runs three 64 ↔ 512 GEMMs around `fused_edge_attn` and stores their
512-wide pair tensors: `edge_multiply(edges)`, `edge_add(edges)`, the kernel's `out_e`, read back by `edge_out`. The
new `projected_edge_attn` takes the 64-wide `edges` and the three weights and does it all in one kernel, one program
per (graph, atom `i`), looping over 128-channel blocks and, inside, over blocks of 32 neighbours `j`:

- `m`, `a` = `tl.dot(edges tile, weight tile)` + bias on tensor cores, zeroed off-pair as before;
- scores, global scale and shift, and the online softmax over `j`: the current kernel's formulas;
- `tl.dot(new-edge tile, edge_out tile)` added over channel blocks into the 64-wide fp32 output, which starts as the
  `edge_out` bias. No 512-wide pair tensor is written.

**Why equivalent.** Same weights, same half-precision GEMM operands (edges, weights and the new-edge tile are cast to
the autocast dtype where the GEMMs cast them), fp32 accumulation. Only rounding differs: `m`, `a` and the output sum
skip an fp16 rounding, and the softmax adds 32 neighbours at a time. Masking, steps, samples and noise are untouched.

**Switch.** `GraphDenoiser.fuse_edges()` sets `layer.fused_edges` (default `False`) on sm_80 or newer; only
`sample_crossencoder_novo.py` calls it. Training, `joint_novo.py` and the Kaggle T4 kernel run today's operations.

## 2. Expected effect [est.]

- **Tail shards 1.3–1.6×** (120–150 s → 75–115 s per 8,192 graphs); small shards (17–22 s) unchanged. Pair-tensor
  traffic in `attend` at the cap falls from about 11 GB to 2 GB a layer, but the kernel becomes compute-bound (three
  GEMM-equivalents in Triton, tiles untuned) and the 64-wide rest of the layer is unchanged.
- **GPU memory 10.8 → about 5.5–6 GB** in the tail: three 1.9 GB fp16 tensors a layer go; the result is 0.47 GB fp32.

## 3. Check on the GPU (GPU free, about 45 min)

`H=outputs/experiments/one-model-ranker/fold0-clean-e2e/holdout`, `J=outputs/kaggle/joint-clean-fold0-e2e/dataset`,
`P="nice -n 19 uv run --locked python -m scripts.adhoc"`. Throwaway packs only, **never `--pack clean-e2e`**.

**a. Shards.** Before `git apply`: packs `profile-fusion-base` and `profile-fusion-base2` (same-seed A/A, about 8 min
each). After it: `profile-fusion-new`, with `TORCH_LOGS=recompiles`. `T` = the `novo` tqdm total of the masked draw:
small shard 5 and tail shard `T-2`, each after its neighbour as warm-up.

```
$P.sample_crossencoder_novo --output $H --pack profile-fusion-base --joint $J --world masked --only '[4,5,T-3,T-2]'
```

**b. Kernel parity, after `git apply`** (about 2 min), against the unfused fp32 path (the training branch):

```python
import torch
from enveda_casmi.modeling.graph import GraphLayer
layer = GraphLayer(512, 512, 64, 8, 0.0).cuda().eval()
for batch, size in ((64, 17), (64, 60), (48, 77)):
    mask = torch.arange(size, device="cuda") < torch.randint(size // 2, size + 1, (batch, 1), device="cuda")
    nodes = torch.randn(batch, size, 512, device="cuda") * mask[..., None]
    edges = torch.randn(batch, size, size, 64, device="cuda") * (mask[:, None] & mask[:, :, None])[..., None]
    globals_ = torch.randn(batch, 512, device="cuda")
    with torch.inference_mode():
        exact = layer.attend(nodes, edges, globals_, mask)
        for layer.fused_edges in (False, True):
            with torch.autocast("cuda", dtype=torch.float16):
                half = layer.attend(nodes, edges, globals_, mask)
            assert all(part.isfinite().all() for part in half)
            print(size, layer.fused_edges, [(x.float() - y).abs().max().item() for x, y in zip(half, exact)])
```

**Read.**
- Parity: outputs finite; fused max abs gaps (nodes, edges, globals) no larger than about the `False` rows' (fp16).
- Graphs/s = `graphs / draw_s` from each printed line, shards 5 and `T-2`, base against new; `peak_gb` beside it.
- Same seed: `base` against `base2` first. Rounding flips discrete samples, so `new` will not equal `base` row for
  row: compare per molecule valid samples (sum of `novo_counts`), distinct candidates and same-top-1 share. The fused
  distance must sit inside that of a fourth run, the base with another seed ([tier 2](novo-draw-speedups-2026-11-28.md):
  a hard-linked copy of `$J` with its own `config.yaml` and `seed`); if A/A already differs, its spread is the bar.
- Keep the patch only if parity passes and the tail shard is faster. Then `rm -r $H/packs/profile-fusion-*`.

**Limits.** First compile is the first test: nested loops with `tl.dot` and the read-add-write of the output are new
here. Shared memory out of resource: `EDGE_BLOCK_CHANNELS` 64. Tail not faster: try `EDGE_BLOCK_PAIRS` 16 and 64.
`edge_dim` must be a power of two (64 in every joint config). Below sm_80 the switch stays off, so a T4 never runs
the new kernel. The earlier gate for #3 still holds: a code review before applying. [INDEX.md](INDEX.md) row pending.

## 4. Result (2026-11-29, RTX sm_86 local GPU, hold-out masked world, `joint-clean-fold0-e2e`)

code review (effort high): no defects. Parity (section 3b, strengthened: O(1) biases, nodes ×4, sizes 17/32/33/60/64/77,
one all-masked graph): finite everywhere; the fused gap to fp32 is at most 1.02× the unfused fp16 gap. Draw time per
8,192 graphs, `--only [4,5,414,415]`:

| Run | Shard 4 | Shard 5 | Shard 414 | Shard 415 | Tail peak GB |
|---|---|---|---|---|---|
| base | 18.7 | 13.9 | 208.3 | 278.1 | 10.8 / 11.3 |
| base2 (A/A) | 18.1 | 13.9 | 209.6 | 278.4 | 10.8 / 11.3 |
| fused, pairs 32 | 37.1 | 20.1 | 266.9 | 344.3 | 7.8 / 11.3 |
| fused, pairs 16 | | | 245.1 | 325.1 | 7.8 / 11.3 |
| fused, pairs 64 | shared memory out of resource (131,072 > 101,376 B) | | | | |

The fused kernel is 17–28% slower on the tail and saves no peak memory at the cap, so the patch stays unapplied.
Recompiles (25) come from the graph-size guards of `graph_features`, which the base path has as well.
