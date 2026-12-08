# CleavageRanker: peak-indexed cleavage-grounded top-25 isomer ranker

Ranks the same-formula isomers of a top-25 list from physics: each query peak is tied to the candidate fragment that
explains it, and a listwise model reads those peak–fragment pairs. Worktree `../enveda-CASMI-cleavage-ranker`, branch
`idea/cleavage-ranker` (off `idea/graph-isomer-pretrain`). Status: trained and read locally 2026-12-08 ([Results](#results-2026-12-08)); untested on the board. Local reads only
catch breakage (none found); the board decides. Kaggle inference is out of scope.

## Cleavage engine

`src/enveda_casmi/ranking/cleavage.py`, on the store's heavy-atom graph (`graph_of`, H from `graph_hydrogens`), so
fragment bitmasks and cut bonds index the GraphEncoder's atoms and pairs directly.

- **Fragments:** a BFS spanning tree; each non-tree bond gets a random 64-bit label and each tree bond the XOR of the
  labels of the non-tree bonds whose cycle crosses it. Label 0 marks a bridge (1-cut, both sides); equal non-zero
  labels mark 2-edge cuts inside a ring block (both sides); every pair of bridges gives its internal fragment.
  Fragments are deduplicated by atom bitmask, keeping the simplest cut (1-cut, then ring pair, then bridge pair).
  Exact float64 neutral masses from the atoms' own hydrogens. A molecule with no fragment (3-edge-connected, e.g.
  cubane) has no cleavage and is never a candidate. A ring pair's two cuts are stored by (bond order, ring flag),
  and each cut bond is oriented (atom inside the fragment, atom outside).
- **Query peaks:** per spectrum, peaks below precursor − 2.0, base-peak normalised, scored by sqrt(relative
  intensity); peaks of all spectra within tolerance merged (same polarity), the strongest 64 kept, each with its
  source spectrum and position (for the backbone token) and its adduct's fragment-ion shifts (H+ or −H+, plus Na+,
  K+ or Cl− for those adducts).
- **Matching:** tolerance max(20 ppm, 0.015 Da), δH ∈ {−2..+2}; the best fragment per peak by (cut kind, |δH|,
  |Δppm|).
- **Features per (candidate, peak), 14:** explained, cut kind one-hot (3), δH/2, Δppm/20, log1p multiplicity,
  fragment atom share, cut bond orders/3 (2), cut-bond ring flags (2), share of the list's candidates explaining the
  peak, and (this candidate's cut kind − the list's simplest)/2. Unexplained peaks carry Δppm at the clip (5). Pre-query graph scalars (9) feed the lability head.
- **Speed (CPU, 2,000 pool SMILES, median 17 heavy atoms):** 0.14 ms parse, 0.18 ms enumeration (median 80
  fragments, max 242), 0.04 ms matching per candidate.

## Data

`src/enveda_casmi/ranking/dataset.py`; cache `outputs/experiments/cleavage-ranker/data-v3` (`prepare`).

- **Training:** fold 1-4 `definitive` hold-outs, list world class 2, else 1, else 3 (the truth's row must exist, its
  structure-table SMILES have a fragment, and the list hold at least 5 rivals or top-ups).
  Molecules whose `metric_key` is in fold 0, `bench-ood-keys`, bench-main or bench-ead-confirm (`metric_key`,
  `metric_key_rdkit26`, `raw_ik14`) are dropped, and those keys never appear as decoys. Rivals: same formula as the
  truth, non-novo, deduplicated by key, ranked by `bernoulli`, top 107. Sampling weight `1 / rows of the key`
  (structure balance), × 0.2 for `enveda-180`, × 2 for COCONUT; an epoch draws as many lists as there are keys.
- **Decoys per list (24, resampled each time):** A 8 of the top-25 rivals; B 8 documented rivals (COCONUT or
  labelled), then FormulaIndex COCONUT top-ups (prepare adds up to 16 per formula when a list has fewer than 8),
  then ranks 26-107; C 4 derivative regioisomers (`--derivative-decoys`): an inverse then a forward `TRANSFORMS`
  edit of the truth and of the top-2 rivals, at most 2 per seed, used only when at least two seeds yield products,
  equal shares per seed (so the truth is never the only hub), and the rival seeds are forced into the list; D 4 rivals
  of ranks 40-107 or top-ups with Tanimoto < .4 to the truth. Products pass `canonical_tautomer`, the formula check
  and key deduplication through the same graph path as the truth. 15% of lists are cut to 6-24 candidates; order is
  random.
- **Spectra per list:** 30% one, else 2-8 at random; 30% collision-energy dropout per spectrum; ±10% intensity jitter.
- **Validation:** 2,048 fold-0 molecules (1,024 COCONUT, 1,024 not, no `enveda-180`, no bench keys, at least 24
  rivals, one per key), truth + top-24 rivals, the first 8 spectra, fixed order; the swapped set gives each list the
  next list's spectra (matching recomputed on them). Both sets are built once per run (8 workers, ~20 s) and reused at
  every validation, in batches sorted by width.
- **Batches:** the sampler groups lists by padded width (16, 24, … 80; a list's candidates share the truth's heavy-atom
  count): 4 lists per micro-batch below width 64, 2 from 64. 24 loader workers, unordered delivery.

## Model

`src/enveda_casmi/ranking/model.py`. GeMS-A `SpectrumBackbone` (dim 512, 3 peak layers) and the width-384
isomer-pretrained `GraphEncoder`, both trained. In training steps the encoder's forward is compiled with fixed
shapes (`torch.compile`, `dynamic=False`) over every candidate slot (lists × 25, width): 9 shapes. Empty slots carry
a one-atom dummy graph, because an all-masked graph gives NaN outputs and NaN weight gradients; their outputs are
dropped. Without gradients (validation, the frozen phase) the eager encoder runs its fused Triton attention kernel.

- Peak tokens: backbone token of each query peak → 256. Query vector: mean precursor token → 384.
- Fragment vector: mean of the fragment's atom states + the sum and absolute difference of its two oriented cut-bond
  pair states + graph scalars; the lability head
  (pre-query) gives a logit trained by BCE on up to 64 of the truth's fragments (positives: best matches, weighted by
  sqrt intensity; negatives: fragments matching no peak; each half weighs .5), weight .25.
- Peak–fragment token: peak token + (explained) fragment vector and lability logit/sigmoid, or a learned unexplained
  vector, + the 14 features; 2 Pre-LN layers (256, 8 heads, FFN 512) per candidate, then intensity-biased attention
  pooling and 7 summary scalars.
- Global: MLP of [molecule, query, product, cosine]. 2 listwise layers across candidates → logit. CE with label
  smoothing .02 over valid candidates.
- Optimiser: AdamW (.9, .95), weight decay .01 on matrices, heads 3e-4, backbone 1e-4 (warm-up 500), GraphEncoder frozen
  (run without gradients) for 250 steps then warm-up 500 to 3e-5; bf16, clip 1.0, 8 micro-batches a step.
  Validation every 2,000 steps (`val/loss`, `top1`, `coconut_top1`, `mrr25`, `swapped_top1`; the brief's 500 cost ~9%
  of wall time); early stop on `val/loss` (min delta .002, patience 2, the brief's 4,000 steps); cooldown from `constant-best.ckpt` over clamp(.15 × best step, 1,000, 4,000) steps with
  its AdamW state; export `cleavage-ranker.pt`.

## Evaluation

`scripts/adhoc/eval_cleavage_ranker.py` on S98's bench top-25 lists. Baselines are recomputed on the same groups
(S98's own order, ICEBERG hybrid, GS-EGNN, MetFrag-lite from `forward-rerank-v2`). The brief's figures (15.9% / 21.2%;
20.5% / 19.4%) have no recorded definition in the repository, so the report states its own population: molecules whose
truth is in S98's top 25 inside an in-domain same-formula group of at least 2. Go bar from the brief: top-1 ≥ 30% on
main true-zero-leak and ≥ 28% on Gate 4 true-zero-leak; swapped top-1 flagged above 8% (bench groups are small, so
chance is reported beside it). Two fusion families over the cleavage logits centred within each same-formula group, λ grid (.25, .5, 1, 2) fixed
before any read: −α ln(seat + 1) + λ c (α 1; λ 0 reproduces S98's order) and S98's mean unit log-probability
(`scored-{0..4}.parquet`, score − logsumexp, a unit's lowest value for a structure it did not score) + λ c. Ties rank
pessimistically everywhere.

## Results (2026-12-08)

Run `outputs/training/cleavage-ranker-data-v3` (commit `b7b9fe5`, data-v3, seed 0): constant phase to step 12,000
(best step 8,000, val/loss 1.468; 10,000 and 12,000 did not improve), cooldown 1,200 steps from it; the cooldown won
(`export.json`: 1.438 vs 1.468), so `cleavage-ranker.pt` (128 MB) is `cooldown-best.ckpt`.

| Fold-0 validation (2,048 lists of 25) | Constant best (step 8,000) | Exported (cooldown) |
|---|---|---|
| val/loss ↓ | 1.468 | 1.438 |
| top-1 ↑ (chance .04) | .519 | .536 |
| COCONUT top-1 ↑ | .396 | .423 |
| MRR@25 ↑ | .660 | .672 |
| swapped top-1 | .073 | .083 |
| lability ↓ | .407 | .398 |

**Bench, within the truth's same-formula group of S98's top 25** (`eval-data-v3.json`, groups in
`eval-data-v3-groups.parquet`; `scripts/adhoc/eval_cleavage_ranker.py`):

| Top-1 ↑ | Molecules | Chance | Cleavage | S98 order | ICEBERG hybrid | GS-EGNN | MetFrag-lite | Swapped | Blind |
|---|---|---|---|---|---|---|---|---|---|
| main, all | 370 | .062 | .246 | .773 | .265 | .243 | .108 | .065 | .038 |
| main, true-zero-leak | 119 | .045 | .126 | .563 | .235 | .185 | .050 | .076 | .042 |
| Gate 4, all | 143 | .060 | .189 | .720 | .119 | .133 | .028 | .063 | .063 |
| Gate 4, true-zero-leak | 31 | .050 | .129 | .645 | .129 | .194 | .000 | .065 | .065 |

- **Brief's local bars (not a verdict):** true-zero-leak top-1 .126 (brief's bar .30) on main and .129 (.28) on
  Gate 4, below ICEBERG and GS-EGNN on main.
- **Structure-only shortcut:** none on the benches. Swapped top-1 is chance + .003 on both; spectrum-blind top-1 is
  at or below chance (.038 vs .062 on main), and with the molecule embedding also removed every candidate ties. The
  fold-0 swapped excess (.083 vs .04) does not carry over.
- **Fusion with S98 (λ and μ picked on main, checked on Gate 4), MRR@25 change against the same S98 base:**
  S98 log-probability + .25 × centred cleavage logits: main −.002 all, −.004 true-zero-leak; Gate 4 ±.000 all, −.015
  true-zero-leak. Every λ > 0 lowers main; with S98's rank order as the base, λ .25 is −.008 on main. Adding cleavage
  on top of S98 + ICEBERG (μ .25): main +.002 all but −.006 true-zero-leak, Gate 4 −.004 all. (Ordering by
  S98's mean unit log-probability rather than its rank is itself +.005 main, +.018 Gate 4, with λ 0.)
- **Overlap with S98:** the cleavage ranker is right where S98 is wrong in only 2.2% of main groups (S98 alone 55%, both 22%);
  wins/losses against S98 per molecule are 20/255 on main and 12/101 on Gate 4, in every stratum. Its order tracks
  ICEBERG's (within-group Spearman .37) more than S98's (.16). The engine barely separates the truth: in 342 of 370
  main groups a rival explains at least as much peak intensity as the truth; where the truth explains the most
  (28 groups) cleavage top-1 is .75.
- **Validation-to-bench gap:** fold-0 top-1 .536 against .246 on bench-main. Bench groups are S98's own top 25 (92%
  have 10 or more members), the hardest same-formula isomers, on timsTOF and EAD spectra, while fold-0 lists are the
  definitive ranker's bernoulli rivals.
- **Inference cost (for the record):** 0.66 ms CPU per candidate for `cleavage_of`, 18 ms per list (eager, bf16, RTX
  3090); a T4 has no bf16 (fp16 untested), so roughly 60-70 ms per list: 2,000 molecules (~1.9 lists each) is ~4 min
  GPU plus ~35 s CPU.

## Profile

2026-12-08, commit `a8f8a99` + the compiled, width-bucketed path, RTX 3090 (idle before), Ryzen 9 9950X3D (16 cores,
32 threads); `profile --output outputs/experiments/cleavage-ranker/profile-v3/profile.json`.

| Read | Value |
|---|---|
| Truth's explained intensity share, real → swapped spectra (engine, 511 fold-0 lists) | .512 → .152 |
| List build in one process, 240 lists in sampler order | mean 56 ms, median 33 ms, p90 106 ms (half in `canonical_tautomer` of derivative decoys) |
| Loader, unordered, steady state (6 × 300 batches) | 16 workers ~60, 24 workers ~73 (59-92), 28 workers ~78 lists/s |
| GPU per micro-batch, compiled (forward + backward) | width 16 35 ms … 24 47 ms, 32 61 ms, 40 86 ms, 56 132 ms (4 lists); 64 93 ms, 80 128 ms (2 lists) |
| GPU per list, weighted by the sampler's width mix (46% at width 24, 28% at 32) | 15.7 ms (~64 lists/s) |
| Peak VRAM by width | 1.6 GB (16) to 9.2 GB (56 and 80) |
| 50-batch smoke | 0 NaN, every parameter has a gradient |
| Fold-0 validation after the smoke, top-1 ↑ / swapped top-1 (chance .04) | .208 / .041 |
| Validation | build 20 s once; 13 s per pass, twice (real + swapped) |

Before these changes (profile-v2, random widths mixed in a batch, eager encoder with activation checkpointing) a
micro-batch took 0.256 s and 93% of it was the encoder's eager backward. Now the loader and the GPU run at about the
same rate; more workers barely help (28: ~78 lists/s), and the remaining list-building cost is the derivative decoys.
Eleven GraphEncoder `global_*` biases receive exactly zero gradient: in the pretrained encoder the global path of
layers 0-1 (and three `global_feed` first layers) gets no gradient even from the encoder's own molecule output (checked
against `graph-encoder.pt` alone), so it is dead in the pretrained weights, not cut by the ranker; its weight matrices
move only by weight decay. Every other parameter moves. `in_order=False` makes the arrival order of micro-batches
non-deterministic across runs; sampling and list contents stay seeded.

The evaluator ran end-to-end on the smoke weights (`profile-v2/eval-smoke.json`; no conclusions from smoke weights):
370 bench-main and 143 Gate 4 molecules inside same-formula groups of at least 2, and the rank family at λ 0
reproduces S98's bench-main MRR@25 (.7517 vs .7517). Every S98 top-20 candidate is found by `keys` in at least one
unit's scored file.

## Launch

The user launches it. ETA: ~31 lists a step (3.86 per micro-batch × 8) at ~60-64 lists/s is ~0.5 s per step (measured
~5 min per 500 steps with validation in the first launch of data-v3), plus 26 s of validation every 2,000 steps: ~17 min
per 2,000 steps. An epoch of 198k lists is ~6.4k steps (~1 h). Early stopping needs 4,000 steps past the best; with
the best between 6k and 16k steps the constant phase runs 10k-20k steps, then the cooldown 1k-4k: 11k-24k steps,
about 1.6-3.4 h, plus a few minutes of compilation at the start.

The first data-v3 launch (validation every 500 steps) was stopped at step ~1,040 to switch to 2,000; its reads were
val/loss 2.096 → 2.019, top-1 .327 → .355, swapped top-1 .048 → .057 at steps 500 and 1,000. Worker caches are 8,000
structures each and derivative SMILES are not cached (24 workers × 30,000 entries reached ~4.8 GB RSS each).

```bash
cd ../enveda-CASMI-cleavage-ranker && PYTHONPATH=src:. setsid nohup .venv/bin/python -m scripts.pipeline.train_cleavage_ranker fit --run-id cleavage-ranker-data-v3 > outputs/experiments/cleavage-ranker/logs/fit-data-v3.log 2>&1 &
```
