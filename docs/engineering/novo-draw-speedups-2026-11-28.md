# De novo draw speed-ups: prepared pass (2026-11-28)

Read-only preparation for [Step 2.3](../validation/runs/post-phase-3-queue/clean-joint-and-packs.md) on `scripts/adhoc/sample_crossencoder_novo.py`
(64 samples, 50 steps, `masked` and `class1`). Nothing was run: every gain is **[est.]** from code and old logs until
section 3 measures it. Patch, not applied: [novo-draw-speedups-2026-11-28.patch](novo-draw-speedups-2026-11-28.patch).

## 1. Where the time goes

**The 155 graphs/s baseline is stale.** It is the roles draw of 2026-11-21/22. The working tree's sampling path was
last edited on 2026-11-26 and no doc times it: a hand-written Triton edge-attention kernel (`modeling/graph.py:152-260`,
used at `:367-383`), a compiled posterior step (`modeling/diffusion.py:126-165`), fp16 reachability (`graph.py:110-125`)
and TF32 (`training/runs.py:35`; the Nov 22 log still warns it is off). Re-measure before quoting 6.2-10.5 h.

Old code, masked world, 417 size-ordered shards of 128 molecules (`outputs/training/logs/step4-novo-masked-holdout.log`):

| Shards | Seconds a shard | Wall | Share |
|---|---|---|---|
| 0-199 | 29 → 43 | 2 h 02 | 32% |
| 200-359 | 43 → 57 | 2 h 09 | 34% |
| 360-394 | 57 → 109 | 45 min | 12% |
| 395-416 (5% of molecules) | 109 → 352 | 1 h 21 | 21% |

- **GPU denoiser steps: nearly all of it, memory-bound on pair tensors.** Each `GraphLayer.attend` writes three
  batch × atoms² × 512 tensors: `edge_multiply`, `edge_add` (`graph.py:377-378`) and the kernel's `out_e` (`:237`). At
  the pair cap (512 × 60² = 1.84M pairs, `generation.py:347-357`) each is 1.9 GB in fp16: about 57 GB moved a step
  over 5 layers [est.]. Measured before: 97-100% busy at 333-344 W on the 3090; 122 → 319 ms a step from 18 to 30
  atoms on the T4 ([T4 profile](../research/review/2026-11-10-optimisation/kaggle-t4-profile.md)).
- **A per-step floor on small molecules.** The smallest shards took at most 36 ms a step (29 s for 800 steps) with pair
  tensors under a tenth of the cap, and time grew only 29 → 43 s over the first half of the molecules. Likely launch
  overhead: 5 Python-launched Triton calls (`graph.py:241`) and a few hundred kernels a step. Batch shape can move it.
- **Host-side graphs and RDKit: small, already asynchronous.** Graphs go to a spawn pool after each batch
  (`generation.py:168-176`); canonicalisation follows as reads return (`:178-196`). Only the shard's end blocks the
  GPU: `reader.drain()` (`structures.py:41`), ranking and the parquet write (script `:135-151`), then the next shard's
  `blended_bits` (`:108-120`; encoder 0.2 s, MIST annotation on the CPU). The T4 drain was 1.4 s of 594 s. Unknown in
  the tail, where tautomer canonicalisation (`chemistry.py:98-101`) of 60-80-atom molecules is slow.
- **Syncs and padding: not levers.** One host copy a batch (`generation.py:315-317`); `solve_bonds` was 2.8 s of 504 s
  on the T4. One size-sorted stream a shard (`structures.py:33-35`), and the shards are already size-ordered.
- **Rule broken today:** `WORKERS = min(16, os.cpu_count())` (`generation.py:35`): 16 torch-importing spawn workers.

## 2. Ranked speed-ups

**Reuse, checked first:** the pack's `probabilities.npy` has both worlds' blended bits, but in fp16 and without the
top-4 formula lists the draw samples from (`crossencoder/stages.py:226-247`); re-encoding is 1-2 s of a 30-350 s shard.

| # | Change | Class | Gain [est.] | RAM / VRAM |
|---|---|---|---|---|
| 1 | Wide batches under 60 atoms, pair budget unchanged | num. (noise reassigned) | 10-25% of the wall; 1.3-1.5× on small shards; 0 in the tail | VRAM about +3 GB on small batches; tail unchanged |
| 2 | Shard finish on a background thread; RDKit pool 16 → 8 (**patch**) | exact | 2-5% alone; needed with #1 | RSS falls by 8 workers; one shard of graphs held (MBs) |
| 3 | Edge projections folded into the Triton kernel | num. (rounding) | 1.3-2× on shards ≥ 200, two thirds of the wall | VRAM about −5 GB at the cap |
| 4 | Two processes on the GPU | exact per shard | only if small shards stay under 80% busy after #1 | 2× process RSS, pools and VRAM |
| 5 | bf16 autocast in place of fp16 | — | none expected: reject | — |

1. **Wide batches.** `sample_chunks` already cuts batches above 60 atoms by atoms² (`generation.py:348-354`); below 60
   it stops at `sample_batch` = 512, far under the pair budget. Change: `sample_chunks(sizes, batch, widest)` with
   `count = min(widest, len(sizes) - start)`, same `budget`; the draw passes 4,096, every other caller
   (`joint_novo.py`, `generate`, the evaluation scripts) passes `sample_batch`, so the kernel waits for a T4 check at
   hidden size. `--sample-batch` is not the tool: it scales the budget and the tail's VRAM too.
   - Equivalence: a graph's maths does not depend on its batch-mates (no batch statistics, masked padding), but the
     `rand_like` draws (`diffusion.py:148`) land on other graphs, so same-seed lists differ. The repo classed
     `sample_batch` 128 → 512 the same way ([catalogue](optimization-reference.md#2-catalogue)).
   - VRAM: pair tensors stay at today's 60-atom peak; cross-attention keys and values grow with the batch
     (`graph.py:525-533`): 10 × batch × 64 × 512 fp16 = 2.7 GB at 4,096 against 0.3 GB. Halve `widest` if tight.
   - Cost: 2-4 batches a shard span more sizes than 16 do, so padding grows; protocol step 2 measures the net.
2. **Background finish (patch).** `draw_structures` returns the `GraphReader`; `finish` (drain, `rank_by_count`,
   parquet) runs on a one-thread executor while the next shard encodes and samples; one shard in flight at most. Same
   graphs, record order and seeds: identical shards. With #1 a shard has 2-4 batches instead of 16, so without this
   RDKit would stop overlapping the GPU. The patch also caps the pool at 8 (Kaggle keeps 4) and adds `--only` (chosen
   shards, one timing line each, no merge).
3. **Kernel fusion (not for this step).** Give `fused_edge_attn` the 64-wide `edges` and the `edge_multiply`,
   `edge_add`, `edge_out` weights and project inside the kernel, so no 512-wide pair tensor is stored: about 57 → 10 GB
   a step. It is the only lever on the pair-bound two thirds. Gate: those GEMMs plus the Triton kernel above 60% of
   CUDA time in the kernel table. Needs a code review, a one-step parity check, and the same code on the T4.
4. **Two processes.** No shard split exists and skip-if-exists is no lock; disjoint `--only` lists are enough for a
   trial, 4 pool workers each. A second process helped only host-bound jobs (GLACIER +17-39%; ICEBERG 242 against 262).
5. **bf16.** No basis on the 3090: both dtypes use tensor cores and the Triton kernel computes in fp32 either way. It
   costs 3 mantissa bits, and the kernel draws in fp16 (`joint_novo.py:169`; bf16 is 4.1× slower on the T4), so bulk
   draws would stop matching inference precision. Also not levers: CUDA graphs (rejected), a higher pair cap.

## 3. Profiling protocol (GPU free, 15 GB RAM free; about 40 min)

`X=outputs/experiments/one-model-ranker`, `H=$X/fold0-clean-ret/holdout`, `J=outputs/kaggle/joint-clean-fold0/dataset`,
`P="nice -n 19 uv run --locked python -m scripts.adhoc"`. Scratch packs only: **never `--pack clean-ret`**, whose
`novo-*.parquet` are hard links to the roles draws that the merge would write through. Delete `$H/packs/profile-*` after.

- **Shards** (masked; expect 417, take the tqdm total; structure-index order, `crossencoder/sets.py:87`): 10 small, 200
  median, 405 tail (165 s on the old code). Confirm 405 holds 60-80 heavy atoms (`mass` about 800-1,100 in
  `molecules.parquet` after the `massspecgym_train` filter, rows 405 × 128 on); else move within 395-416. Each follows
  its neighbour as warm-up, `S='[9,10,199,200,404,405]'`, because each new size range compiles a graph (`graph.py:124`).
- **0. Baseline, before the patch** (no `--only`): in `$H/packs/profile-base/novo-shards/masked-all/`, `touch` every
  `chunk-NNNNN.parquet` except the six, run, ignore the merge error on the empty files; shard time = mtime differences.
  `TORCH_LOGS=recompiles $P.sample_crossencoder_novo --output $H --pack profile-base --joint $J --world masked`
- **1. Patched, twice (A/A):** `--pack profile-a1 --only "$S"`, then `profile-a2`; lines give encode, draw, finish, VRAM.
- **2. Wide batches without code:** `--pack profile-wide --only '[9,10,199,200]' --sample-batch 2048`. Up to 30 atoms
  this is change #1 at `widest` 2,048; above 30 it passes the pair cap, so watch `peak_gb` and never run it on the tail.
- **3. Tail kernel table,** only to decide #3: `torch.profiler` on one warm batch of shard 405, by self CUDA time.
- **During each run:** `timeout 1500 nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv -lms
  500 > $X/logs/profile-novo-<name>.smi`; RSS at shard 405 (`ps -o rss,args --ppid <pid>`, plus the main process).
- **Report:** graphs/s per shard (8,192 graphs each), busy % and watts, peak VRAM (above 22 GB is WSL spill: add
  `torch.cuda.empty_cache()` after `blended_bits`), `finish_s / draw_s` (the GPU-idle share), RSS, `recompile` lines
  (limit 32), and the new ETA from the three rates weighted by the table in section 1.

**Equivalence, two tiers.**
1. *Exact changes* (patch, pool size, a shard split): compare `profile-a1` with `profile-a2` first. If the six shards
   are identical frames, same-seed runs reproduce, and the patch must equal `profile-base` row for row (`molecule_id`,
   `novo_smiles`, `novo_counts`, `samples`). If A/A already differs, its spread is the bar.
2. *Noise-reassigning changes* (#1, any precision change): lists cannot match by seed. Take a seed-to-seed pair of the
   unchanged code (a hard-linked copy of `$J` with its own `config.yaml` and `seed`) and compare total `novo_counts`,
   distinct candidates a molecule, same-top-1 share, and found and p̂ of the truth (`chemistry.metric_key` against
   `molecules.metric_key`). The change passes when its distance to the baseline is inside the seed-to-seed distance.

## 4. Where the draws run

Step 2.4 draws on `joint-clean-fold0-e2e` once trained and exported, into the `clean-e2e` pack of
`fold0-clean-e2e/holdout` (both worlds), `external/e180-replay-clean-e2e` and the benches
([layout](../validation/runs/one-model-ranker/implementation.md#layout), [commands](../validation/runs/one-model-ranker/fold0-sets.md#commands)). The
profile uses `joint-clean-fold0`: same decoder architecture, so shard rates carry over; check the first e2e shard.

**Found on the way.** The current sampling path has no [catalogue](optimization-reference.md#2-catalogue) row and no T4
timing; its reach loop is size-dependent again (`graph.py:124`, at most 5 variants). [INDEX.md](INDEX.md) row pending.
