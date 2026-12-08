# CleavageRanker: peak-indexed cleavage-grounded top-25 isomer ranker

Ranks the same-formula isomers of a top-25 list from physics: each query peak is tied to the candidate fragment that
explains it, and a listwise model reads those peak–fragment pairs. Worktree `../enveda-CASMI-cleavage-ranker`, branch
`idea/cleavage-ranker` (off `idea/graph-isomer-pretrain`). Status: implemented and profiled; not trained (the user
launches it, [Launch](#launch)). Kaggle inference is out of scope.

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

`src/enveda_casmi/ranking/dataset.py`; cache `outputs/experiments/cleavage-ranker/data-v2` (`prepare`).

- **Training:** fold 1-4 `definitive` hold-outs, list world class 2, else 1, else 3 (the truth's row must exist, have a
  fragment, and the list hold at least 5 rivals or top-ups).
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
  next list's spectra (matching recomputed on them).

## Model

`src/enveda_casmi/ranking/model.py`. GeMS-A `SpectrumBackbone` (dim 512, 3 peak layers) and the width-384
isomer-pretrained `GraphEncoder` (activation checkpointing), both trained.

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
  (run without gradients) for 250 steps then warm-up 500 to 3e-5; bf16, clip 1.0, 8 micro-batches of 4 lists (2 at 64+ atoms) a step.
  Validation every 500 steps (`val/loss`, `top1`, `coconut_top1`, `mrr25`, `swapped_top1`); early stop on `val/loss`
  (min delta .002, patience 8); cooldown from `constant-best.ckpt` over clamp(.15 × best step, 1,000, 4,000) steps with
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

## Profile

## Launch
