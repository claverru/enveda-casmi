# Ranker and submission on the new joint (plan, 2026-11-24)

Status: superseded plan, kept for its procedure, set-up commands and times. The joint it names was stopped ([joint with DCA](../joint-listfree-dca.md)); the live plan is the definitive-joint packs in the [upstream rebuild](../../../ongoing/upstream-rebuild.md). Quota figures and the control decision below are of 2026-11-24.

What runs after the joint of [joint on the list-free encoder with DCA](../joint-listfree-dca.md) is picked, to train a
one-model ranker on it and submit. Every step uses the code with today's fixes: the class-3 fingerprint ranks, the
measured-mass ranker queries and adduct prior, the MassSpecGym-free fold-0 read
([fixes](implementation.md#class-3-fingerprint-ranks-2026-11-24)), and the ranker fixes made after.
Commands follow [ranker fold-0 sets](../../../ongoing/ranker-fold0.md#commands); `P="nice -n 19 .venv/bin/python -m scripts.adhoc"`.

## Strategy (user, 2026-11-24)

The de novo draws cost about 10.5 GPU hours on every joint change, so: finish the encoder work first, then train one
final joint with everything, and do not retrain it afterwards. The pack, draws and ranker below run once, on that final
joint. The joint training now (`joint-roles-listfree-dca`) is a step toward it, not the final one.

## 0. Decisions before starting

- **New set root, old one kept.** The lists and adduct prior must be rebuilt (query-mass fix), and every pack on top of
  them too. Build into `one-model-ranker/fold0-v2/` so ranker A's `fold0/` inputs stay readable.
- **Control or not.** A ranker on the old joint rebuilt on the fixed code separates "new joint" from "bug fixes";
  without it a board change cannot be split between them. It doubles steps 3-5 (about 12 GPU hours). Default: no
  control; decide on the board against submission 50 (.432).
- **Priors.** Every ranker now reads the depositor and adduct-pattern priors; the `--extra-priors` option is gone.
  Submission 53 (`fold0-priors-e4`) gained +.007 on the board over the same ranker without them (.449 against .442).
  Every set needs its `priors` stage before any stage or fit that loads the cache, and the kernel needs `--priors`.
- **Recipe.** Ranker A's (`fold0-glacier-roles-bands-constant`): `--match-statistics --energy-bands`, depth 100, rate
  3e-4, constant rate after warm-up with `--min-epochs 8`, stop at two reads below the best board-like, cooldowns from
  the best epochs, pick the best checkpoint by `board_like_mrr25` (fixed reader).

## 1. Export the picked joint (GPU, about 15 min)

`J=outputs/kaggle/joint-listfree-dca/dataset`:
`.venv/bin/python -m scripts.pipeline.export_joint --checkpoint <pick.json checkpoint> --encoder <same checkpoint>
--output $J`. It writes the checkpoint, the config with `cross_residuals`, the bank's kNN memory and the code
(`joint_novo.py` reads the chain head through `FormulaState`). Registry row and `just data-check` in the same change.

## 2. Lists and sets on the fixed code (CPU, about 2 h)

```
$P.build_crossencoder_lists holdout  --output $F/holdout          # F=outputs/experiments/one-model-ranker/fold0-v2
$P.build_crossencoder_lists banned   --output $F/holdout --joint $J
$P.build_crossencoder_lists multiplex --output $F/multiplex
$P.build_crossencoder_caches set --output $F/holdout --joint $J
```
Refit the adduct-pattern prior on the fixed sets, keeping the hold-out out of the fit:
`$P.fit_adduct_prior fit --root $F/holdout --output outputs/experiments/one-model-ranker/priors-v2`, with
`depositors.parquet` copied from `one-model-ranker/priors/`. The `priors` set stage runs at the end of step 3, after
`candidates`, and before `references` in step 4, which loads the cache.

## 3. Pack from the new joint (GPU, about 11 h; the long pole)

`N=joint-listfree-dca`. Times from the roles pack (2026-11-21/22): `encode` 20 min, `pool` 20 min, masked de novo
6 h, class-1 de novo 4 h, `candidates` 1.3 h (CPU).
```
$P.build_crossencoder_caches encode --output $F/holdout --pack $N --joint $J
$P.build_crossencoder_caches pool   --output $F/holdout --pack $N
$P.sample_crossencoder_novo --output $F/holdout --pack $N --joint $J --world masked
$P.sample_crossencoder_novo --output $F/holdout --pack $N --joint $J --world class1
$P.build_crossencoder_caches candidates --output $F/holdout --pack $N
$P.build_crossencoder_caches priors --output $F/holdout --source outputs/experiments/one-model-ranker/priors-v2
```
**Must do before the next draw, whenever it happens (user, 2026-11-24): profile and speed up
`sample_crossencoder_novo.py`.** The roles pack's draws took 6 h 17 min (masked: 417 shards of 128 molecules, 64
samples each, 3.4M graphs) and 4 h 11 min (class 1: 266 shards, 2.2M graphs), about 155 graphs/s, and this bulk path
was never profiled. Profile on a shard of the existing roles pack (GPU idle, batch shapes and the atom budget,
CPU-side graph handling, host syncs), apply the numerically equivalent speed-ups, and only then launch. Every joint
change needs the draws again, so the gain repeats. The draws use the joint's decoder (now with DCA) on every hold-out
molecule; after the speed-ups, check the first shard's speed before letting them run.
**No performance traded for GPU hours in the draws (user, 2026-11-24):** both worlds (masked and class 1), every
hold-out molecule, 64 samples a molecule; no skipping the class-1 draw, no fewer samples, no molecule subsets, no
reuse of an older joint's draws. Only numerically equivalent speed-ups (profiling fixes, two processes on the GPU).

## 4. Predicted peaks (GPU, incremental)

The GLACIER store is keyed by structure and shared across packs: only the new pack's new de novo structures need
predictions from the role-table GLACIER (`glacier-roles` pick). `predicted --packs '["'$N'"]'` with the same
`--released` / `--checkpoint` as the roles pack, then `references` (CPU). ICEBERG is not in ranker A's recipe.

## 5. Train and read (GPU, about 1.5 h)

`train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --compile --match-statistics --energy-bands
--min-epochs 8 --output <run>` with the constant-rate recipe, cooldown branches, `score` on fold 0, and
`read_ranker_fold0` (fixed: MassSpecGym molecules out). Decide on the board-like read and the truly clean slice against
ranker A's numbers on the same fixed reader (re-read ranker A's fold-0 scores with the fixed reader first).

## 6. Kernel and submission (Kaggle, needs the user's approval)

- **Port check.** The kernel runs `predict_ranker.py` on the exported joint: `joint_novo.py` and
  `crossencoder/queries.py` read the chain head through `FormulaState`, and the exported config carries
  `cross_residuals`. `inference/pipeline.py` (old stack) stays Gaussian-only and is not on this path. Run the local
  visible replay of `predict_ranker.py` on the export before pushing.
- **Datasets.** The joint export, the ranker checkpoint dataset, GLACIER `casmi-glacier-roles` (unchanged).
- **Quota.** Kaggle GPU 8.4 of 12 h used this week (resets 2026-11-28); one commit run is about 20-60 min.
- **Submission** through the Submission session once the user approves.

## Timeline [est.]

Joint pick about 16:00-17:00 (or later if it extends past 12 epochs), export 0.5 h, lists 2 h, pack 11 h (overnight),
GLACIER increment 1-3 h, ranker 1.5 h: a ranker read the day after the joint, then the kernel.
