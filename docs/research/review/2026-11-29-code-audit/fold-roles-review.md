# Review 1: per-fold role tables and float16 similarity

Scope: `git diff 77a1092..HEAD` on `fold-roles` (60d709a). Read-only review, CPU checks only
(4 threads, nice 19, GPU hidden).

## Verdict

**SAFE TO USE.** No defect that changes the data the ranker reads. Two non-blocking notes
(read_order tie hash, GPU memory beside training) and the list of what the GPU gate must show are
below.

## What was checked

| # | Question | Result |
|---|---|---|
| 1 | Fold 0 through the new path equals `roles.parquet` | Yes, every column, every row (whole table, CPU float32) |
| 2 | Fold k columns mean the same as fold 0 | Yes; `read_order` differs from `fold_roles(k)` but not from fold 0's definition |
| 3 | No hold-out molecule in its own `nearest` references | Confirmed by an independent brute force on fold 1 |
| 4 | float16 exact, memory flat at full size | Exact by construction; peak about 5.5 GiB whatever the totals |
| 5 | `holdout --fold 0` unchanged | Same function object, same table |
| 6 | New bugs or crash paths | None blocking |

### 1. Fold 0 reproduces `roles.parquet`

From the code: `fold_roles(config, 0)` returns the stored table; `fold_inputs` drops the five
recomputed columns (the last five of the stored table, so the column order is kept) and joins the
Multiplex fingerprints recomputed from the stored `smiles` (the first SMILES of each metric key, the
same row `build_roles` took the fingerprint from). `with_novelty` and `with_read_order` are the
builder's own functions, and the float64 part of `nearest_similarity` is unchanged.

Measured:

- Author's gate, new seed (`--seed 1 --sample 4000`, CPU): OK, 40 s, 4.4 GB RSS.
- Whole fold 0 on CPU float32 (`--sample 0`, `QUERY_CHUNK` patched to 2,048 to stay under 8 GB):
  OK with no `differs` line, all 54,646 hold-out rows and all 353,877 table rows, including the
  "whole fold-0 table" comparison; 565 s, 3.3 GB RSS. `nearest`, `novel`, `multiplex`, `read` and
  `read_order` equal the stored table exactly, so the recomputed Multiplex fingerprints are the
  stored build's. Only the CUDA float16 product is left for the GPU gate.
- Multiplex fingerprints: 80,262 rows, 80,262 distinct keys, none null, all 512 bytes; no metric key
  is shared between labelled and Multiplex rows, so the join cannot duplicate or mislabel rows.

### 2. Fold k semantics (k = 1..4, Polars only, all rows)

| Fold | Hold-out | Training (labelled + Multiplex) | Cut | Read | Moved to training | 332/59 in hold-out |
|---|---|---|---|---|---|---|
| 0 | 54,646 | 218,969 + 80,262 | 0 | 11,187 | 4 | 332 |
| 1 | 54,283 | 219,332 + 80,262 | 0 | 10,863 | 0 | 0 |
| 2 | 54,996 | 218,619 + 80,262 | 0 | 10,831 | 5 | 0 |
| 3 | 54,970 | 218,645 + 80,262 | 0 | 11,004 | 1 | 0 |
| 4 | 54,708 | 218,907 + 80,262 | 0 | 10,840 | 2 | 0 |

The real shape is about 55k queries × 299k references, not 63k × 277k.

- `role`: identical row for row to `fold_roles(config, k)`, the table the fold-k encoder, MIST,
  GLACIER and joint trained on. Hold-out and training share no InChIKey first block.
- `nearest`, `novel`: against `role == training` of fold k, the same rule as fold 0. Fold-0 hold-out
  rows (the 332 and 59 among them) are training for fold k and count as references, which is right:
  the fold-k upstream models trained on them.
- `inner_fold`: equals `(split_hash // 5) % 5` on every fold-k hold-out row. The 332/59 override
  only ever touched hash fold 0 (all 332 rows sit there), so no fold-k hold-out row carries it and
  `heldout_332` / `np_59` are false on the whole fold-k hold-out. Inner folds are balanced
  (10.8k to 11.1k each).
- `read`: hold-out, labelled, inner fold 0; identical row for row to `fold_roles(config, k)`.
- Stale values: every row that is training in fold k has null `nearest`, `novel` and `read_order`
  and `read` false, including all 54,646 fold-0 hold-out rows.
- Fold k has 6 to 11 `np_examples` molecules in the read fold (fold 0 has 60, through the 59).

**Tie hash of `read_order` (the author's caveat): does not matter for the ranker.**

- The file uses `build_roles`' tie (`split_hash("read|key")`), `fold_roles(k)` uses `split_hash`.
  Both are permutations inside the same three priority groups; membership of `read` is identical.
- The ranker never reads `read_order`: it picks training and read molecules by `inner_fold`
  (`store.py:553-558`); `read_order` is only carried in `ROLE_COLUMNS`.
- Disjointness from upstream training does not depend on order: the whole fold-k hold-out is out of
  every fold-k training set (`role_rows`, `multiplex_rows`, `finetune_mist.py`'s overlap raise).
- What the order does pick upstream is the validation head (`role_rows`: 512 molecules), which is
  also what `fit_mist_calibration.py` fits its two blend parameters on. Those molecules are in the
  ranker's read fold in every fold, fold 0 included; this change neither adds nor removes that.
- Comparability trap only: for k ≠ 0 the head of the file's `read_order` is not the upstream
  validation set (first 503 non-Enamine: 77 to 84 shared; first 2,008: about 1,140). Anyone who
  needs the upstream validation molecules of fold k must take them from `fold_roles(config, k)`.
  Optional clean-up: keep `fold_roles`' `read` and `read_order` in the fold-k file so the two
  sources agree.

### 3. Leakage

Fold 1, 400 sampled hold-out rows, references built independently from `fold_roles(config, 1)`
(219,332 labelled + 80,262 Multiplex) and scored with a packed popcount:

- `with_novelty` equals the brute force on 400 of 400 rows (float32-identical), `novel` on 400 of 400.
- None of the 400 queries is in the references; with the hold-out in the references all 400 would
  read 1.0, the file path reads below 1.0 on 381.
- 19 of 400 read exactly 1.0 (4.75%), the same rate as fold 0's stored table (4.77%): other
  structures with an identical fingerprint, not the molecule itself.
- Novel share 0.635 on the sample (fold 0: 0.651).
- The brute force covers fold 1 only. Folds 2 to 4 rest on the block-disjointness check of every
  fold (section 2) and on the code: queries are `role == hold-out`, references `role == training`.

### 4. float16 path

- Exactness does not depend on how cuBLAS accumulates: every partial sum of the 0/1 products is an
  integer no larger than the query's bit count, the guard caps that at 2,048, and every integer up
  to 2,048 is exact in float16. Counts and the union are summed in float64 as before.
- Most bits set by any fingerprint: 209 (labelled and Multiplex), far under the guard.
- Memory depends only on `QUERY_CHUNK × REFERENCE_CHUNK`: one 8,192 × 16,384 float64 block is
  1.0 GiB, and at most five are alive at once (new `shared`, the broadcast sum, new `union` or the
  clamp, plus the previous iteration's `union` and `ratio`, which stay bound). Estimated peak about
  5.5 GiB allocated on the device for any number of queries and references. This is counted from
  the code, not measured on the GPU; the only measurement is 4.4 GB RSS on CPU at 4,000 queries,
  consistent with five live blocks.
- `half_check` in the gate runs on CPU only; the CUDA float16 product is exercised only through the
  fold-0 `nearest` comparison, so the gate proves it only with `--device cuda --sample 0`.

### 5. `holdout --fold 0`

`fold_role_table(config, 0)` returns `role_table(config)`, and `lightning.role_table is
splits.role_table`. The stage is otherwise untouched; `--fold` defaults to 0 and both CLIs parse.

### 6. Other observations (none blocking)

- GPU memory: about 5.5 GiB peak (allow 6 to 7 GiB reserved) beside whatever is training. Check free
  memory before launching; in-place arithmetic would roughly halve it if needed.
- `multiplex --fold k` yields an empty set in every fold: roles-v2 has no Multiplex hold-out rows
  (same as fold 0 today).
- `fold_roles(config, k)` still returns null `nearest` and false `novel` for k ≠ 0 (`role_rows`
  already avoids `novel` there); only `fold_role_table` has fold-k values. Two sources for one
  fold, so new readers of novelty must use `fold_role_table`.
- `fold-k/` is not tied to its parent: a `build_roles` rerun into the same directory would leave
  stale fold tables. The manifest records the roles name but nothing checks it.
- The left joins in `with_novelty` and `with_read_order` have no `maintain_order`; row order held on
  Polars 1.35.2 (the gate compares by position) and consumers join by `structure`.
- `structure_table` runs 16 RDKit workers for the Multiplex fingerprints (short, but above the
  8-worker habit beside training).
- `check_data` reads only top-level prepared directories, so the `fold-roles` manifests do not
  affect `just data-check`. No other caller uses `similarity.unpacked`; `build_e180_replay.py` calls
  `nearest_similarity` on CPU and gets identical values.

## What the full GPU gate run must show

1. `.review/check_fold_roles.py --device cuda --sample 0` ends with `OK`, with no `differs` line for
   "read order, full table", "novelty, 54646 hold-out rows plus every other row" and
   "whole fold-0 table"; "most bits set by any fingerprint 209". This is the only test of the CUDA
   float16 product.
2. Before launch, 6 to 7 GiB free on the GPU beside training. The gate prints no memory figure:
   read the peak from `nvidia-smi` during the run (or `torch.cuda.max_memory_allocated()`); it
   should be near 5.5 GiB, with the training job undisturbed.
3. After `build_fold_roles`, per fold: `hold_out` 54,283 / 54,996 / 54,970 / 54,708; `training`
   299,594 / 298,881 / 298,907 / 299,169; `cut` 0; `read_fold` 10,863 / 10,831 / 11,004 / 10,840;
   novel share near 0.65.
4. In each written file: `nearest` non-null exactly on the hold-out rows, and a CPU float32 spot
   sample (a few hundred hold-out rows) equal to the written `nearest`.
