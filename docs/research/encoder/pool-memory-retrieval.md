# Pool memory with a learned retrieval query

**Status, 2026-11-10.** Design note. Nothing here is built or queued yet. It follows the
[pool-prior probe](../../validation/runs/encoder-pretraining.md) (`outputs/training/pool-prior/summary.md`). That probe found
a large oracle ceiling and a small gain from a fingerprint lookup.

The note uses three tags:
- **[local]** measured for this note on files already on disk (CPU, 4 threads).
- **[est.]** an estimate or a judgement.
- **[hyp.]** a hypothesis that the experiment tests.

Scripts are in `outputs/analysis/pool-memory-retrieval/`. They were run from the session scratchpad, so their
intermediate paths point there.

## Recommendation

1. **Give the pool keys in the existing spectrum-memory space.** Train a cheap structure tower, fingerprint →
   256-d unit vector, so that `tower(fingerprint)` scores against the existing `encode(precursor)` query the way
   that structure's training spectra do. The query, `SHARPNESS` and the prior rule stay as they are.
   - Pool structures then become extra memory rows that have no spectra.
   - The prior is one top-32 over the union of training spectrum rows and pool keys.
   - **Why this option:**
     - The learned spectrum query is the better retriever. On the same training structures it finds a better best
       neighbour than a predicted-bit lookup: +.065 at K = 32, about the bit lookup's recall at K = 256.
     - The predicted bits owe almost all their retrieval power to the kNN prior. A bit lookup in the pool is
       therefore a two-hop search through the training neighbours, and it brings little new information.
2. **Do not build** these routes, since they cannot reach the ceiling:
   - a formula filter of the pool;
   - likelihood scoring with the full logits;
   - a learned re-ranker over a shortlist from the fingerprint lookup.
3. **Feed the pool neighbours through the prior only.** The oracle probe reached its whole gain through the prior,
   with a frozen model (found .21 → .59). Decoder conditioning is a later addition, and only if the prior route
   gains bits but found lags.
4. **Search the pool exactly, in a single streaming pass.** All test queries are known up front. The tower
   recomputes the keys on Kaggle from the 4.2 GB gap-encoded fingerprints, so no index is shipped and no
   approximate search (FAISS) is needed.

### Smallest decisive experiment: E1, frozen query with a new structure tower (no encoder training)

Checkpoint `ft-fixed-h` fold 0, the same 503 molecules and the same sample seed as the pool-prior probe, so that
the rows pair with the probe's.

| Step | What | Cost [est.] |
|---|---|---|
| 1 | Read `memory.embeddings` (2.54M × 256) and `owners` from the checkpoint. Train `tower = normalize(MLP(EmbeddingBag(4096 → 512)))` with listwise InfoNCE: each spectrum row is the query and its structure's tower key the positive. The other structures in the batch are the negatives, with soft targets `softmax(Tanimoto / .05)` as in `retrieval_loss`, at temperature 1/40 so that the cosines sit on the memory's scale. Hold out 5% of the training structures, split by structure, to check generalisation | ~10 GPU min |
| 2 | Encode the validation spectra with the checkpoint, as `probe_pool_prior.encode` does. Stream the 85.8M pool through the tower in chunks and keep the top 32 per spectrum query, for `pool` and for the `union` with the memory rows | ~10 GPU min |
| 3 | **Gate 1, neighbours only, no sampling.** Weighted and best Tanimoto to the truth, overall and novel, against the probe's training and bit-lookup rows | none |
| 4 | **Gate 2, only if gate 1 passes.** Sample 16 per molecule from the true formula with the `tower-pool` and `union` priors. Pair them against `base` | ~20 GPU min |
| Secondary | Simulate Class 2: add the truth's own tower key to the pool and report its hit@1 and hit@32 | seconds |

Total: about 0.75 GPU hours on the local 3090 once training frees it, or 0.5 hours if gate 1 stops it. The code
is a new ad hoc probe of about 150 lines that reuses `probe_pool_prior.py` (encode, gap decoding, condition
sampling).

| Gate | Pass | Reference values |
|---|---|---|
| 1, novel weighted Tanimoto to truth ↑ | ≥ .40 | training .249, bit lookup .315, oracle .743 |
| 1, all weighted ↑ | ≥ .52 | training .405, bit lookup .474, oracle .775 |
| 1, novel best ↑ | ≥ .55 | training .474, bit lookup .423, oracle .806 |
| 2, p̂ (`union` or `tower-pool` − base) ↑ | ≥ +.015, z ≥ 3 | `both` (bit lookup averaged) +.0087 ± .0031 |
| 2, novel p̂ ↑ | ≥ +.015 | `both` +.0049 ± .0040; oracle +.275 |

- **Why the gate-1 bars sit there.** In the probe, a +.1 to +.2 rise in weighted Tanimoto over the training prior
  went with true mass +.17 and p̂ +.037 ± .014 ([dose response](#dose-response-what-a-better-neighbour-set-buys-local)).
  The bars ask for about +.15 on novel molecules, twice what the bit lookup gave.
- **Stop rule.** Stop if the novel weighted Tanimoto stays at or below the bit lookup's .315. The spectrum space
  then does not carry over to structures that have no spectra. The only route left would be E2, an end-to-end
  fine-tune with epoch-refreshed pool neighbour lists ([training](#q2-training)). E2 is a fine-tune plus about
  30 GPU minutes of refresh per epoch, so it is not worth starting without E1's signal.
- **On a pass, next step:** the E2 fine-tune with the union prior. The decision comes on the 2,008 molecules.

## Local evidence

### The probe's gain is set by the query's quality [local]

Pool-prior probe rows (`ft-fixed-h`, 503 molecules), binned by the query's Tanimoto to the truth (`q`). Overlap is
the share of the oracle's top 32 that the bit lookup also retrieves.

| q bin | molecules | novel share | overlap with oracle | training weighted | pool weighted | oracle weighted | pool best | oracle best | Δp̂ pool | Δp̂ oracle |
|---|---|---|---|---|---|---|---|---|---|---|
| ≤ .4 | 187 | .73 | .001 | .186 | .224 | .756 | .303 | .818 | +.003 | +.257 |
| .4-.5 | 66 | .58 | .044 | .316 | .412 | .749 | .569 | .810 | −.004 | +.310 |
| .5-.6 | 64 | .50 | .155 | .421 | .547 | .771 | .718 | .836 | +.021 | +.203 |
| .6-.7 | 70 | .17 | .250 | .538 | .618 | .770 | .759 | .835 | −.023 | +.180 |
| > .7 | 116 | 0 | .540 | .720 | .787 | .825 | .857 | .881 | +.017 | +.058 |

- **The bit lookup returns the neighbourhood of the query, not of the truth.** The pool's weighted Tanimoto
  correlates .95 with q. For 51% of molecules the lookup shares none of the oracle's 32 neighbours.
- **The weak queries are where the oracle gain is.** 37% of molecules, 73% of them novel, have q ≤ .4. There the
  lookup finds almost nothing (best .30), yet the oracle gains +.26.
- **Novel molecules are not short of pool neighbours.** Their nearest pool structure is at .81 in every q bin; the
  lookup's best rises from .23 to .70 only as q rises.
- **Size matters too.** For small molecules (≤ 20 atoms) the oracle gain is +.43 against +.015 for molecules over
  30 atoms. Those small molecules have q .45 and overlap .12.

### The learned spectrum query against a predicted-bit lookup on the same structures [local]

Saved logits of `encoder-screen-base` (`outputs/analysis/novel-signal/base`, 2,008 fold-0 molecules).
- **Bit lookup:** top-round(Σp) bits, exact Tanimoto over the 266,635 training structures (all labelled structures
  minus the held-out ones; the recomputed nearest-training Tanimoto matches the saved `nearest` for 98%).
- **Learned:** the model's own memory retrieval, saved by `ns1_infer.py`.

The rows below are the 1,003 molecules with one spectrum, so both sides have 32 shots.

| Retrieval | relatives top-1 ↑ | relatives best ↑ | novel top-1 ↑ | novel best ↑ |
|---|---|---|---|---|
| Learned spectrum memory, 32 rows | .612 | **.785** | .269 | **.424** |
| Bit lookup @32 | .612 | .719 | .283 | .374 |
| Bit lookup @64 / @128 / @256 | | .736 / .750 / .767 | | .392 / .408 / .428 |
| Nearest available | | .859 | | .551 |

Over all 2,008 molecules, with the bit-lookup weights set to an effective count of 11.76, learned against bit
lookup:

| Difference | relatives | novel |
|---|---|---|
| Best | +.061 ± .005 | +.065 ± .004 |
| Weighted | −.096 ± .004 | −.048 ± .002 |

The learned query reaches better best neighbours, but its exp(40·cos) weighting averages worse ones. The weighted
comparison is indicative, because the learned side's effective count is not matched.

**The same pattern appears in the pool probe.** There the pool's average is better and its best worse (.474 against
.405, .582 against .654). So that pattern belongs to bit lookup as such, not to the pool.

### Where the predicted bits get their retrieval power [local]

Same 2,008 molecules, bit lookup over the training structures.

| Query | relatives best ↑ | novel best ↑ | relatives weighted ↑ | novel weighted ↑ |
|---|---|---|---|---|
| Final logits (spectrum term + kNN prior), hard top-Σp | .732 | .379 | .599 | .274 |
| Final logits, Bernoulli likelihood (`F · logit`) | .684 | .330 | .532 | .198 |
| Spectrum term alone, hard | .295 | .167 | .185 | .107 |
| Spectrum term alone, likelihood | .385 | .267 | .240 | .148 |

- **The predicted bits retrieve through the kNN prior.** The spectrum term alone retrieves almost nothing. It is a
  residual on the prior and is not calibrated to stand alone; the fair prior-free number is `noknn`'s bit precision
  of .378 against .466. A fingerprint lookup in the pool is therefore close to "pool neighbours of the training
  neighbours' average", which explains why it adds little.
- **Likelihood scoring with the full logits is worse than the hard Tanimoto query.** Best −.048 ± .005 (relatives)
  and −.049 ± .004 (novel); weighted −.068 and −.076. So "use the whole probability vector" is not a cheap upgrade.

### Dose response: what a better neighbour set buys [local]

Pool-prior probe, per molecule. Rise in weighted Tanimoto over the training prior (Δw) against Δp̂ and Δ true mass
in the 64 tokens:

| Δw | pool: molecules | pool: Δp̂ | pool: Δ true mass | oracle: molecules | oracle: Δp̂ | oracle: Δ true mass |
|---|---|---|---|---|---|---|
| < 0 | 125 | −.025 ± .009 | −.017 | 27 | +.081 ± .042 | −.060 |
| 0-.1 | 215 | −.002 ± .004 | +.074 | 53 | +.065 ± .022 | +.043 |
| .1-.2 | 101 | +.037 ± .014 | +.171 | 46 | +.121 ± .026 | +.117 |
| .2-.3 | 48 | +.014 ± .015 | +.237 | 57 | +.121 ± .026 | +.223 |
| .3-.5 | 14 | +.080 ± .044 | +.323 | 158 | +.243 ± .023 | +.361 |

- **True mass follows Δw linearly** under both priors, about +.11 per +.1. It is the reliable intermediate metric.
- **p̂ rises faster under the oracle at the same Δw.** Oracle neighbours sit around the truth, not around the
  query.
- **Rule of thumb [est.]:** p̂ gains about +.02 to +.03 per +.1 of Δw, if the neighbours are centred on the truth.

### The mass window is a cost lever, not a quality lever [local]

From the pool-coverage rows (2,008 molecules), the truth against its nearest pool structure:

| | relatives | novel |
|---|---|---|
| Same mass (±.01 Da) | .065 | .075 |
| Within ±50 Da | .62 | .77 |
| Within ±3 heavy atoms | .63 | .78 |
| Within ±6 heavy atoms | .76 | .87 |
| Median absolute mass difference | 30.0 Da | 16.0 Da |

- **Pool share kept by a heavy-atom window:** ±3 heavy atoms keeps 21% of the pool on average and ±6 keeps 38%.
- **A formula filter, as MADGEN uses, would remove 93% of the nearest neighbours.**
- **A ±3 window cuts search cost about 5×.** It loses the nearest neighbour for 22% of novel molecules.
- **Use:** a window is only worth it to speed up the training-time refresh. The `gate-mass` neighbour bias was
  level, so a window is not expected to raise retrieval precision [est.].

## Q1: What the learned query retrieves against

| Option | What it is | Part of the oracle gap it can close | Verdict |
|---|---|---|---|
| a. Fingerprint lookup from the predicted bits | Done: the probe | Recall where q > .6 only. It is a two-hop search through the training prior ([evidence](#where-the-predicted-bits-get-their-retrieval-power-local)) | Measured: p̂ +.004 alone, +.009 averaged |
| a′. Same with likelihood scoring | `F · logit` | None: worse than (a) [local] | Rejected |
| b. **Structure tower into the existing memory space** (E1) | `tower(fp)` keys searched by today's query; union with the spectrum rows | Recall for every q. The query is the one-hop spectrum retriever, worth about 8× shortlist depth in best-neighbour recall [local]. Weighting stays as noisy as today's cosine | **Recommended first**: no encoder change, no cold start |
| c. Two-tower trained end-to-end against the pool (E2) | (b), then a fine-tune with pool candidates in `retrieval_loss` | As (b), plus a query trained on the test task itself: rank pool structures by Tanimoto to the truth | Second, if E1 passes gate 1 |
| d. Formula or mass-filtered pool | Restrict candidates | Only cost ([table](#the-mass-window-is-a-cost-lever-not-a-quality-lever-local)) | A cost lever for training refresh |
| e. Learned re-ranker on a fingerprint shortlist | Top-K by (a), re-scored | Bounded by the shortlist's recall: overlap .001 at q ≤ .4, where the oracle's gain is. On training rows a learned re-scorer of 32 reached a tenth of the oracle ([Screen round 3](screen-round-3.md#why-not-a-learned-re-scorer-of-the-32-the-fpkey-question)) | Rejected |
| f. Give the pool predicted spectra (forward model) and search spectrum to spectrum | The in-silico-library route of the 2025 preprint below | Same target as (b); (b) is its cheap version, predicting the spectrum embedding rather than the spectrum | Only if (b) fails because the tower generalises poorly |

**Risks for (b) [hyp.]:**
- **Generalisation.** The tower sees spectrum embeddings for 266k structures and must place 85.8M unseen ones.
  The 5% structure hold-out and gate 1 measure this directly.
- **Structure-level keys lose to spectrum rows on training structures.** In the round-3 pre-check, `centroid`
  lowered novel S precision by .017 ([Screen round 3](screen-round-3.md#2-centroid-one-key-per-training-structure)).
  The union keeps the rows for training relatives, so only pool structures use structure keys.
- **Cold start does not apply here.** `fpkey` learned slowly from a cold start and sparse rare bits. That does not
  carry over: here the targets are fixed embeddings and the query is frozen.

## Q2: Training

### E1

Train the tower only.
- **Pairs:** each training spectrum row's memory embedding with its structure's fingerprint.
- **Loss:** listwise InfoNCE over the batch's structures with soft Tanimoto targets.
- **Exclusions:** validation structures already have no rows, so they stay out by construction. Hold out a further
  5% of the training structures, split by structure, to measure generalisation.

### E2: end-to-end fine-tune

- **Query and keys:** the query stays `encode(precursor)`. Keys are the union of the spectrum rows (as now) and
  `tower(fp)` for the pool.
- **Fetched set per spectrum:**
  - today's 256 memory rows;
  - the spectrum's 256 pool neighbours, from an epoch-refreshed list searched with the detached query against
    frozen pool keys, like `refresh_memory`;
  - about 1k random pool structures.
- **Live scores on the fetched set.** Recompute `tower(fp)` for the fetched pool rows, so the tower gets gradient.
- **Targets:** `softmax(Tanimoto(truth, candidate) / .05)`. These are exact from the fingerprints and need no
  spectra for pool structures. This trains the query on the test-time task: rank the pool minus the truth.
- **Alignment:** keep the step-1 InfoNCE (spectrum row ↔ own structure's tower key) as an auxiliary loss, so pool
  keys stay comparable with spectrum rows in the union softmax.

### Leakage and copy bias

- **The pool already lacks every labelled key**, so in training the truth is never a pool neighbour. That matches
  Class 3. Do not add the truth to the pool in training: that would teach copying and make validation leaky.
- **Never build the training prior from oracle candidates.** Its neighbours must come from a real search with the
  query, or the head learns to over-trust a prior that is better than the one it gets at test time. Oracle
  candidates may enter only the loss's fetched set.
- **Class 2 at test.** The truth is then in the pool, so the prior can contain an exact copy that training never
  showed. The head will under-trust it, which is conservative. E1's secondary simulation measures how often the
  truth would be retrieved.
- **Identical fingerprints.** 234 of 2,008 rows have a pool structure with an identical fingerprint, none with the
  same metric key. This is harmless for a fingerprint prior.
- **Decide on the 2,008 held-out molecules** (`validation.held_out`), not by tuning on the 503.

## Q3: Index size and search cost

| Representation of 85,762,833 structures | Size |
|---|---|
| 256-d bf16 keys | 43.9 GB |
| 128-d fp16 keys | 22.0 GB |
| 64-d fp16, or 128-d int8 | 11.0 GB |
| 256-bit binary codes | 2.7 GB |
| Gap-encoded fingerprints (exist today) | 4.2 GB + 86 MB counts |

**Kaggle inference (T4 16 GB, 9 h) [est.]:**
- Ship the gap-encoded fingerprints and the tower weights; do not ship keys.
- All test queries are known before the search: about 1,500 to 2,500 spectra.
- One streaming pass decodes a chunk, embeds it (an EmbeddingBag over about 45 on-bits per structure), scores it
  against every query and keeps a running top 32.
- Compute is 2,500 × 85.8M × 256 × 2 ≈ 1.1e14 FLOP, seconds on a T4. The pass is bound by decoding and reading
  4.2 GB, a few minutes.
- No approximate index is needed, and FAISS is not in the pins.
- Kaggle dataset and RAM limits fit 4.2 GB comfortably (unverified for this account; the 44 GB alternative would
  not be needed).

**Local training [est.]:**
- **Per-step search is not possible.** The local GPU is a 3090 with 24 GB, the host has 39 GB RAM, and even 128-d
  fp16 keys (22 GB) do not fit beside training.
- **E1 needs no per-step search.** It runs only the one streaming pass, as on Kaggle.
- **E2 refreshes pool neighbour lists once per epoch** for 2.54M spectrum queries: 2.54M × 85.8M × 128 × 2 ≈
  5.6e16 FLOP, about 30 min at a realistic 30 TFLOP/s.
- **Ways to cut that:** use 64-d keys (×.5), a ±3 heavy-atom window (×.2), or one query per molecule for the
  refresh (×1/9.5, though the per-spectrum query was better for the prior; `molquery` pre-check). With these it is
  about 5 to 10 minutes.

**Does a subset suffice?**
- **COCONUT alone does not.** 23.5% of novel molecules reach a ≥ .7 neighbour in COCONUT, against 84% in the full
  pool.
- **Inference does not need a subset**, since the streaming pass is cheap.
- **Training may use a fixed random subset** for the refreshed lists if the time matters. Reach at subset sizes is
  not measured: a re-run of `probe_pool_coverage.py` on a row stride would answer it in about a minute of GPU.

## Q4: How the neighbours enter

- **Prior only, through the union softmax** at today's `SHARPNESS`. The oracle probe shows the prior route alone
  carries the ceiling: p̂ .06 → .26 and found .21 → .59 with a frozen model and no decoder change.
- **Formula votes stay on the training rows.** Pool neighbours share the exact mass only 7% of the time, and pool
  formulas are not stored, so `formula_votes` should ignore pool rows.
- **E1 changes no training.** E2 fine-tunes so the bit head recalibrates to a different prior. In the frozen
  probe, the pool prior alone lowered precision by .019 while true mass rose .093, which is a calibration mismatch.
- **Decoder conditioning on neighbour structures (graph tokens) is an addition.** Consider it only if a pool prior
  raises true mass but not found.

## Literature

- **[MADGEN](https://arxiv.org/abs/2501.01950)** (Wang et al., ICLR 2025): a CLIP-style dual encoder (spectrum MLP,
  scaffold GNN, in-batch contrastive loss) retrieves a scaffold, then a generator completes it.
  - Candidates are PubChem molecules of the same formula.
  - Predictive against oracle retrieval, top-1: MassSpecGym 1.31% against 10.5%, NIST23 4.6% against 49.0%.
  - **What transfers:** the same oracle-gap pattern as our probe, and that plain contrastive retrieval recovers
    little of it. We use neighbours, not one scaffold, which is more forgiving. Their formula filter does not suit a
    neighbour pool ([table](#the-mass-window-is-a-cost-lever-not-a-quality-lever-local)).
- **[JESTR](https://arxiv.org/abs/2411.14464)** (Kalia et al., Bioinformatics 2025): a spectrum–molecule joint
  embedding for ranking candidates.
  - Rank@1 11.85% on MassSpecGym against SIRIUS's 19.04% on the full set.
  - It wins on the subset that excludes SIRIUS's training molecules (13.65% against 10.41%).
  - **What transfers:** contrastive structure towers generalise to unseen structures about as well as
    fingerprint-based ranking, not dramatically better. SIRIUS itself is not allowed here.
- **[MassSpecGym](https://arxiv.org/abs/2410.23326)** (Bushuiev et al., NeurIPS 2024 D&B): its retrieval task
  defines candidates by mass or formula. The fingerprint-prediction baseline (MIST) leads its original retrieval
  table.
- **In-silico spectral library as structural prior** ([Research Square preprint
  rs-10484307](https://www.researchsquare.com/article/rs-10484307/v1), 2025; called SiTGen in search results).
  - Searches 862,963 structures with predicted spectra, re-ranks with spectrum and formula features, and conditions
    a Transformer on the retrieved references.
  - Reports 9.48% top-1 on MassSpecGym. The abstract could not be read; the figures come from the search snippet
    and are unverified.
  - **What transfers:** it supports option (f), and option (b) as its cheap form, by giving pool structures a
    spectrum-side representation.
- **[MARASON](https://arxiv.org/abs/2502.17874)** (Wang et al., 2025): retrieval-augmented spectrum *simulation*
  with neural graph matching (top-1 28% against 19%).
  - **What transfers:** retrieved neighbours help most when aligned to the query. This is the forward direction,
    so it is supporting evidence only.

## Sources

| Source | What it gave |
|---|---|
| `outputs/training/pool-prior/` (`neighbours.parquet`, `rows-*.parquet`) | Probe rows of `ft-fixed-h`; [probe script](../../../scripts/adhoc/probe_pool_prior.py) |
| `outputs/training/pool-coverage/rows.parquet` | Nearest pool structure per held-out row |
| `outputs/analysis/novel-signal/base/` | `encoder-screen-base` logits and memory statistics, 2,008 molecules |
| `data/prepared/structures-v1-8b38dd6ea23b/fingerprints.npy` | Training structure fingerprints |
| `data/prepared/pretraining-v1.1-da70167cce11/graph_atom_counts.npy` | Pool atom counts |
| `bins.py`, `recall.py`, `dose.py` | Query bins and dose response |
| `bitlookup.py`, `bitlookup2.py` | Learned against bit lookup |
| `likelihood.py` | Likelihood and spectrum-term queries |
| `mass.py` | Mass window |

The scripts are in `outputs/analysis/pool-memory-retrieval/`.

Related notes:
- [Novel truth rate](novel-truth-rate.md#2-structure-keyed-memory-over-the-pretraining-structures-gated-by-a-nearest-neighbour-probe):
  the coverage gate.
- [Retrieval training](retrieval-training.md#4-structure-keyed-cross-modal-memory): the earlier structure-keyed
  design, with keys learned from scratch.

## E1 result (2026-11-11): gate 1 fails

Run `pool-tower` (`scripts/adhoc/probe_pool_tower.py`, `ft-fixed-h`, the same 503 molecules; summary
`outputs/training/pool-tower/summary.md`). The tower trained to in-batch top-1 .67 on training structures and .55 on
held-out ones (3,000 steps of 4,096 memory rows); the 85.8M-structure search took 0.3 min.

| Neighbours | all weighted ↑ | novel weighted ↑ | all best ↑ | novel best ↑ |
|---|---|---|---|---|
| training memory | .405 | .249 | .654 | .474 |
| tower-pool | .242 | .181 | .483 | .369 |
| union | .405 | .249 | .656 | .477 |
| gate 1 | ≥ .52 | ≥ .40 | | ≥ .55 |

Tower keys never outscore the memory rows (the union equals the training memory), and the truth's own key reaches
the top 32 for 12.7% of molecules (top 1: 3.2%). By the stop rule (novel weighted at or below .315) the frozen-query
tower route is closed; only E2 is left. The same-molecule probe gives a consistent picture of the predicted
fingerprint as a structure query: the true structure ranks first among 268,643 for about 4% of molecules
([same-molecule recognition](same-molecule-and-conditions.md)).
