# Encoder exploration beyond knngrad

**Status, 2026-11-08.** Idea 1 was adopted (`clean-fade2k3-knngrad-distill-e5`). Idea 2 was rejected
(`knngrad-permol`, unstable after the epoch-2 memory refresh), but its follow-up, structure-deduplicated neighbours,
was adopted (`gate-dedup`). Idea 3 was level and not adopted (`gate-mass`). Idea 4 was tried in the retrieval stage after the pool-neighbour probe passed its go bar, and closed when E1
failed its first gate ([closed ideas](../../backlog/closed-ideas.md#retrieval-and-ranking)). The warm
memory was rejected (`knngrad-warm`). Rows in the [rankless night](../../validation/runs/rankless-night.md).

Design note of 2026-11-06. Sources: knngrad's variant code (identical to
`outputs/training/clean-fade2k3-knngrad-e5/code`), the validation rows of
`outputs/training/clean-fade2k3-{e5,norank-e5,noknn-e5,hardrivals-e5,knngrad-e5}/fold-0/metrics/metrics.csv`, and the
[head simplification](head-simplification.md), [token-head contrast](token-head-contrast.md) and
[light encoder](light-encoder-ideas.md) notes.

## Short answer

knngrad showed that training the retrieval space is the lever: one BCE through 32 differentiable neighbour scores
took bit precision from .398 (norank) to .466 with no other encoder loss. Each idea below changes how retrieval is
trained or used. All are encoder-only, rankless, and fit one 5-epoch fine-tune. Ranked by expected benefit × simplicity:

| # | Idea | Replaces | Code size | Expected |
|---|---|---|---|---|
| 1 | **Tanimoto-distilled retrieval over all 256 fetched rows** | the BCE path through the 32 prior scores | ~35 lines, 1 loss | Largest: the query can promote good neighbours it does not yet retrieve |
| 2 | **Molecule-level neighbour softmax** | per-spectrum softmax, then mean over spectra | ~10 lines, no parameters | Moderate: the best-matching spectrum dominates instead of counting 1/n |
| 3 | **Mass-difference neighbour bias** | mass-blind neighbour weights | ~15 lines, a 6k-parameter MLP | Moderate to low: down-weights size-mismatched neighbours, which an exact, never-stale input supports |
| 4 | **Structure-keyed cross-modal memory** | the 2.5M-row spectrum memory, its per-batch writes and the 90 s refresh | ~80 lines, 1 loss | High variance: level at best on training structures, but opens a PubChem/COCONUT pool and removes staleness |

Noise for the verdicts (from earlier notes): found ±2 points between runs (503 molecules), top-64 precision ±.004
overall and ±.008 novel. Judge on the final epoch. A win needs **final precision ≥ .472 with found ≥ 12.5%, valid
≥ 94.5% and formula top-1 ≥ 90%**. Each idea also has its own criterion below.

## What knngrad's numbers say (local evidence)

| Final epoch | champion (rank loss) | norank | noknn | hardrivals | knngrad |
|---|---|---|---|---|---|
| found ↑ | 13.1% | 7.6% | 6.6% | 13.3% | 13.1% |
| bit precision ↑ | .450 | .398 | .378 | .421 | .466 |
| relatives (nearest ≥ .7) ↑ | .540 | .476 | | .513 | .563 |
| novel ↑ | .331 | .297 | .298 | .300 | .339 |
| small / medium / large ↑ | .291/.423/.633 | | .254/.356/.523 | | .301/.446/.647 |
| fingerprint BCE ↓ | .0273 | .0316 | .0334 | .0316 | .0266 |

- **The gain is mostly on relatives** (+.023 against +.008 on novel molecules). So the gain comes from retrieving the
  right relative, as the relatives test said: hiding relatives from the kNN cost relatives 72.5% → 65.2% precision.
- **The current gradient only reorders the top few rows.** `prior = Σ w_j f_j` with `w = softmax(40 s)`, so
  `∂prior/∂s_j = 40 w_j (f_j − prior)`. That is proportional to `w_j`, and at sharpness 40 a cosine gap of .05 already
  means a weight ratio of e². Rows 10-32 get almost no gradient. Rows 33-256 (`FETCHED`, already scored in `search`)
  get none. The query can sharpen what it already retrieves but cannot learn to pull up a better neighbour.
- **Neighbours are rows, not structures.** The memory holds 2,539,608 spectra of 268,643 structures, about 9.5 rows per
  structure. Several of the 32 slots often belong to one structure, so the prior has a popularity bias.
- **Aggregation is inconsistent.** `prior` normalises per spectrum and then averages over the molecule's spectra.
  Validation draws about 3-4 spectra per molecule (geometric with p = .25, at most 16). `formula_votes` pools all
  spectra's neighbours into one softmax per molecule.
- **The memory starts empty.** The fine-tune loads only `DECODER_PREFIXES`, so the encoder is random and
  `owners = −1`. `num_sanity_val_steps=0`, so the first refresh happens after epoch 0. During epoch 0 only per-batch
  writes fill the memory (roughly a third to half of the rows). This is not clearly what slows knngrad early: its
  epoch-0 precision (.366, found 2.6%) is below the champion's (.385, 5.4%), but hardrivals, with a detached query,
  is lower still (.338, 2.4%). So the epoch-0 gap comes from losing the rank loss, not from the query gradient. See
  the side note at the end.
- **Already closed:** neighbour count and sharpness (inference probe: K 16-128 and sharpness 30-50 within .0016),
  learned sharpness (`sharpness-e5`), confidence features into the head (`confidence-e5`, `gate-e5`), the summary
  into the bit feature (`fusion-e5`), more prior-free heads (`foldweight`, `fold4096`), peak augmentation, deeper
  peak encoder, denser mass grids, subformula tokens, and contrast on the token head (hurts it: `contrast2`,
  `hardrivals`).

## 1. Tanimoto-distilled retrieval over all fetched rows

**Mechanism.** Train the query directly to rank the 256 fetched memory rows by how close their structure is to the
truth. The loss is the listwise cross-entropy between `softmax(T_j / τ)`, where T_j is the Tanimoto of row j's
fingerprint to the truth, and `softmax(40 s_j)`, the retrieval distribution the prior uses. The gradient on `s_j` is
`40 (w_j − t_j)`. A high-Tanimoto row at rank 150 therefore gets a strong pull even though `w_j ≈ 0`, which the BCE
path cannot do. This replaces knngrad's BCE path: the prior's 32 scores are detached again, the token BCE trains only
the head (and the pooled feature), and the retrieval space gets one explicit, bounded objective. It is the C2 fallback
of [Encoder head simplification](head-simplification.md), extended from 32 rows to 256. That extension is what makes it a different
mechanism from knngrad, not a reweighting of it.

**Why it should beat knngrad.** knngrad's +.068 precision over norank came only from shaping the retrieval space,
and its gain lands on relatives, where the right neighbour matters most. The BCE path is limited by the `w_j` factor
above, and its per-neighbour signal is diluted by the 1/4096 bit mean. With Tanimoto as the target, the target is
also exactly "which structure is closest", without detours through bits that every neighbour shares.

**Differs from what was tried.** The light-v2 similarity loss (form unrecorded, older encoder, detached prior; moved
nearest-neighbour Tanimoto .254 → .264). Contrast2 and hardrivals (contrast of the token head against rival
molecules, which hurt the head and never touched the retrieval space). speccontrast (positives from the same molecule,
which the memory excludes). Here the targets are the cross-structure rows the prior actually uses, in its own space
and at its own sharpness.

**Code (`memory.py`, `encoder.py`, `lightning.py`).**
- `search`: keep all `FETCHED` rows, sorted (`order = values.argsort(...)` without `[:, :NEIGHBOURS]`). The caller
  slices `[:, :NEIGHBOURS]` for the prior and the votes.
- `POPCOUNT = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int16)` as a buffer.
- New `@torch.compiler.disable` method `retrieval_loss(found, live, structures)`:
  `truth = self.fingerprints[structures]` (packed `[S, 512]`; the table covers every structure, so validation can
  log it too); `rows = self.fingerprints[found.clamp(min=0)]` (`[S, 256, 512]`, about 56 MB at S ≈ 430);
  `inter = POPCOUNT[(rows & truth[:, None]).long()].sum(-1)`, union = `count(rows) + count(truth) − inter`;
  `T = inter / union`; `valid = found >= 0`; `target = (T / TAU).masked_fill(~valid, -inf).softmax(-1)`;
  `logp = (SHARPNESS * live).masked_fill(~valid, -inf).log_softmax(-1)`;
  `loss = -(target * logp.masked_fill(~valid, 0)).sum(-1).mean()`. Use `TAU = .05`. Chunk by `SEARCH_CHUNK` if the
  int64 index tensor (about 450 MB) is too large.
- `neighbour_prior`: `live = self.memory.scores(queries, slots)` over all 256 rows. The prior gets
  `live[:, :NEIGHBOURS].detach()`, so the BCE gradient into the query is gone. Return the loss through a new
  `ConditionedTokens.retrieval` field. `losses` adds `"retrieval": RETRIEVAL_WEIGHT * tokens.retrieval` with
  `RETRIEVAL_WEIGHT = .025`. At about 40·|w − t| the gradient matches the old rank term's scale; check
  `train/retrieval` and the precision at epoch 1 against knngrad's .431.
- Log `val/prior_precision` (top 64 of the prior alone) and `val/top32_oracle` (the share of molecules whose
  best-Tanimoto fetched row lands in the top 32). Both use tensors already in hand.

**Success.** Final precision ≥ .472 and relatives ≥ .57, with `val/top32_oracle` rising over the epochs. Stop at
epoch 1 if precision is below .41. If it ends level with knngrad, the BCE path was already enough, and the
retrieval target adds nothing.

## 2. Molecule-level neighbour softmax

**Mechanism.** Each molecule's prior comes from one softmax over all its spectra's neighbours,
`w = softmax_m(40 s)` over the `n_spectra × 32` rows, instead of a softmax per spectrum averaged with weight
1/n_spectra. A spectrum that finds a near-exact relative at s = .95 then outweighs three spectra whose best rows sit
at .7 by e¹⁰, where the mean would give the relative a quarter. With knngrad's live scores, the encoder can learn to
give uninformative spectra (low energy, few peaks) low similarities, because their neighbours then stop polluting
the prior. Confidence becomes learned, with no confidence feature, gate or extra parameter.

**Local evidence.** `formula_votes` already uses exactly this rule (one exp(40 s) mass per molecule over all spectra),
and the votes carry formula top-1 (votes gave .71 → .78; no kNN gives 87.3% against 90.5%). The bit prior is the
only consumer that averages per spectrum. `confidence-e5` and `gate-e5` failed by giving the head confidence features
to learn from. Here the weighting happens inside the prior, where knngrad's gradient already acts. The relatives
gain shows that one good match is worth a lot.

**Differs from what was tried.** `sharpness-e5` learned one global scalar. The K and sharpness probes changed the
number and temperature of rows per spectrum. Neither changed how spectra combine. The mean-pooling result
("attention pooling did nothing") concerns pooling the features, not the prior.

**Code (`memory.py` `prior`, about 10 lines; no compile issue).**
`logits = SHARPNESS * scores masked to −inf where found < 0`;
`top = logits.amax(1).new_full((molecules,), -inf).scatter_reduce(0, owners, logits.amax(1), "amax")`;
`weights = (logits − top[owners, None]).exp()`;
`totals = new_zeros(molecules).index_add(0, owners, weights.sum(1))`;
`prior = new_zeros(molecules, bits).index_add(0, owners, (weights[..., None] * unpack(found)).sum(1)) / totals[:, None]`,
and the marginal where `totals == 0`. Votes unchanged.

**Risk.** The mean is a robust ensemble. A spurious match on a few-peak spectrum can now dominate. Watch small
molecules (.301), which have the fewest peaks.

**Success.** Precision ≥ .472, with relatives up and small molecules not down by more than .008; found ≥ 12.5%.
Follow-up only if it wins: dedupe rows per (molecule, structure) by max score, removing the 9.5-rows-per-structure
popularity bias. That is a separate change.

## 3. Mass-difference neighbour bias

**Mechanism.** Add a learned function of the exact neutral-mass difference to each neighbour's score:
`s'_j = s_j + b(ΔM_j) / 40`, with `ΔM_j = M_query − M(row j's structure)` and `b` a small MLP on `encode_mz(ΔM)`.
Its last layer is zero-initialised, so it starts exactly at knngrad. The prior and its BCE gradient use `s'`. A row
200 Da heavier than the query brings bits for 15 atoms the query does not have. An isomer (Δ = 0) or a common edit
(+CH₂, +O, +hexose 162.05) brings mostly the right ones. Cosine on the precursor token cannot express this cleanly:
the mass is mixed with spectral content through three layers and a LayerNorm. Δ is computed from exact masses (the
batch's `neutral_masses` and the structure formulas), so it is never stale. That is why it can work where
`sharpness-e5`'s learned scalar drifted on the stale memory.

**Local evidence.** Exact mass has paid every time it was made explicit: the ppm term in formula ranking
(`massprior-e5`, top-1 81% → 86%) and exact mass-defect frequencies (`massdefect-e5`, precision .418 → .449, the largest
single encoder gain before knngrad). Relatives are typically a known structure plus or minus an edit (backlog:
rule-based analogues), and only 64 of 499 molecules have a top neighbour with the same heavy atoms. Literature
support, briefly: GNPS's modified cosine and MS2Query's analogue ranker both use the precursor mass difference
explicitly.

**Differs from what was tried.** It is a per-neighbour weight inside the prior, not a feature into the head
(`confidence-e5`) and not a global temperature (`sharpness-e5`).

**Code (`memory.py`, `encoder.py`, about 15 lines).** Add a buffer `masses = formulas.float() @ EXACT_MASSES`
(the element order matches `FORMULA_ELEMENTS`) in `load_structures`. In `neighbour_prior`:
`delta = batch["neutral_masses"].float()[owners, None] − self.memory.masses[found.clamp(min=0)]`;
`live = live + self.shift(encode_mz(delta)).squeeze(-1) / SHARPNESS`, with
`self.shift = Sequential(Linear(2 * MZ_FREQUENCIES, 64), GELU(), Linear(64, 1))` and the last layer zeroed. Votes keep
the raw scores, which isolates the bit effect. Applying the bias to votes is the follow-up, since it may also lift
formula top-1. After the run, read `b` over Δ ∈ [−300, 300] from the checkpoint to see what it learned.

**Risk.** It may simply learn "prefer Δ ≈ 0". Isomers share formula-implied bits, which raise precision but give the
decoder little, since it already has the formula. Judge on found as much as on precision.

**Success.** Precision ≥ .472, medium molecules ≥ .455, found ≥ 13%. If precision rises but found does not, the
bias bought formula-implied bits only.

## 4. Structure-keyed cross-modal memory

**Mechanism.** Replace the spectrum-keyed memory with a structure-keyed one. Keys are
`normalize(Linear(4096 → 256)(fingerprint))` for every training structure, a cheap learned function of fixed
fingerprints. The precursor-token query searches structures directly. Three things follow from one change:
- **No staleness.** A full key refresh is one matmul over 268k fingerprints (well under a second), so the table can
  be rebuilt every 100 steps. The 90 s refresh per epoch and the per-batch writes go away.
- **Structures, not rows.** No duplication, and the search is about 10× smaller (it costs about 18 ms of the step today).
- **The pool can grow without spectra.** The 4.4M pretraining structures exclude every labelled key, so they are
  leak-free for validation. For the hidden test, Class 2 is defined as present in PubChem or COCONUT.

Retrieval is trained by knngrad's BCE through the prior, now with gradient on both sides: recompute the 32 retrieved
keys live from their fingerprints. An in-batch InfoNCE between each spectrum's query and its own structure's key, at
temperature 1/40, aligns the two modalities from the random start. Without it the prior is noise for the first
epoch. Neighbours in key space are fingerprint neighbours, so the prior becomes "average fingerprint of the
structures nearest to what the spectrum predicts".

**Local evidence and risk.** For: knngrad shows retrieval-space training is the lever; staleness and duplication
are the structural weak points of the current memory (above), and novel molecules (.339 precision, 45% of validation)
have no training relative by definition, so only a larger pool can give them neighbours. Against: spectrum-to-spectrum
similarity is what made `knn-bits-e5` work, and relatives (.563) may lose shared-fragment matches that a learned
cross-modal map must relearn in 5 epochs. Literature: same-formula retrieval favours contrastive embeddings over BCE
ones (MassSpecGym, De Waele et al., in [Light encoder ideas](light-encoder-ideas.md)), and CLIP-style spectrum-structure models (JESTR and
similar) work, though not as a kNN prior and not rechecked.

**Code (about 80 lines, mostly in `memory.py`; at the 1-hour limit).** A `keys` Linear plus a key buffer
`[structures, 256]`. `refresh` unpacks the fingerprints in chunks and writes the keys of training structures only.
Validation structures must be masked out (`owners < 0`) because `memory_structures` includes them. That mask is the
leak guard. Search is as now (exclude own structure); `found` is the structure index itself. Live scores come from
`keys(unpack(found))`. Add the InfoNCE term (weight .1, to set by gradient norm in the first logs). Remove
`memory_rows`, the row buffers, `update` and `refresh_memory` over spectra. The bundle then needs only the key
weights, fingerprints and formulas.

**Success.** On training structures alone it can at best be level. Pass if final precision ≥ .456 (within .01 of
knngrad), relatives ≥ .55 and found ≥ 12%. Stop at epoch 1 if precision is below .40. A pass justifies the real test:
the same code with the 5M pretraining structures in the pool (`data/prepared/pretraining-v1.1-4a732d200b2c`, about 2.3 GB
of keys and packed fingerprints on the GPU), judged on novel precision ≥ .35.

## Side note: warm memory at fit start (a fix, not an idea)

`on_train_start: refresh_memory(self.model.encoder, self.trainer.datamodule.train_set)` gives epoch 0 a complete
(random-feature) table instead of an empty, partly written one. It costs 90 s and two lines. The evidence that it
matters is weak (see above: hardrivals lags just as much at epoch 0 with no query gradient), so it should not
pre-empt the ideas. Idea 4 makes it moot.

## Considered and not proposed

- **A separate retrieval token beside the precursor token:** an addition. The queued nohead run says whether the
  precursor token's head role competes with retrieval at all.
- **Bit-token selection** (count from Σp, thresholds, sampled sets): it changes the decoder's inputs, not the
  encoder. bits40, bits128, sampledbits, pooledbits and bitdrop were all within the noise.
- **Smoothing the prior** (marginal backoff, two temperatures): the K and sharpness probes leave under .002 on the
  table.
- **Second-hop retrieval by the predicted fingerprint, cross-attention to neighbour spectra:** the first brings
  little new information (prior-free head .378). The second is not light (32 extra encodings per spectrum).
- **Peak-encoder inputs:** the mass grid, subformulas, augmentation and depth are closed. Nothing left there targets
  the retrieval space, which is where the evidence points.
