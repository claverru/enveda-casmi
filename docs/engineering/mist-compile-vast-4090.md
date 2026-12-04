# MIST torch.compile on the Vast RTX 4090 (2026-11-30)

**Rule:** on the Vast RTX 4090 (sm_89) never compile the whole MIST model; compile its components separately. A whole-model
compile gives wrong gradients at batch 256 there, while the local 3090 (sm_86) is fine. Run MIST on Vast only through
`/workspace/casmi/scripts/adhoc/finetune_mist_vast.py` and the joints with `TORCHDYNAMO_DISABLE=1`. Every job also has a
loss guard (`logs/mist-local12.sh`, the dispatcher's `guarded`).

## What happened

On the Vast RTX 4090 (sm_89, driver 615.71; local 3090 sm_86, driver 610.88; same torch 2.11+cu130, lockfile, code and
byte-identical data) every compiled MIST fold collapsed from the first steps (loss 1.13 at step 99 against .95 locally,
then a ~1.43 plateau, the loss of an uninformative output; folds 2 and 3 later NaN), and the joints built on them (fold 2
on Vast, fold 3 locally, fold 1's input) were discarded.

## Diagnosis

- Fresh Inductor/Triton caches and `TORCHINDUCTOR_FALLBACK_RANDOM=1` did not help; uncompiled it learns (.96 → .80).
- With only `self.model.compile()` disabled (losses and augmentation still compiled) it learns like the 3090 (.95 / .84 /
  .77 at steps 99 / 499 / 1,099). Inductor's compiled MIST model is numerically wrong on that GPU.
- Component check on one batch (`scratchpad mist_compile_check.py` / `mist_compile_parts.py`, eager against compiled, bf16
  autocast, training-mode pair path): the forward matches (loss .98743 both) but the whole-model compiled backward is
  wrong only at batch 256 (gradient relative differences 10⁴–7×10⁵ on the pair path: `pairs` block, `bias_v`, `bias_u`; at
  batches 64 and 128, .06–.13).
- Every component compiled on its own, and all of them compiled separately together, stays at bf16 noise (≤ .05) at batch
  256: a cross-component fusion in the full graph breaks at that size.

## Fix and operation

- Vast's `finetune_mist_vast.py` compiles `tokens`, `pairs`, `pair_features` and each attention layer separately (learns
  like the 3090: .98 / .88 / .79 at steps 99 / 499 / 1,199). It runs with model compile off (~67 min a fold).
- Speed: 2 MIST passes take ~7.5 min on the 4090 (3090: ~14), first estimated at about 50 min a fold; with model compile off it measured ~67 min a fold.
- MIST folds 1–2 were retrained locally, 3–4 on Vast; the dispatcher reran all four joints
  ([current state](../validation/runs/upstream-rebuild-reads.md#fixed-glacier-and-folds-1-4-2026-11-30-to-12-01)).
- Fold 1 annotations: 1,579,475 rows, 226,262 structures.
