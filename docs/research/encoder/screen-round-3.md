# Encoder screen, round 3: query, keys and target of the kNN prior

**Status, 2026-11-08.** `molquery` and `centroid` dropped before screening: the offline memory pre-check (`r3c`) gave a worse prior for a mean query and for centroid keys ([Encoder-only screen](../../validation/runs/encoder-screen.md)); `fpkey` and `formbias` were screened (rejected and level). `liketarget` not run: on 512 training queries of the nopair checkpoint, the likelihood target (ε .2, temperature 15.2 to match the Tanimoto target's entropy 1.87) correlates .975 (median, within each fetched set) with Tanimoto, so it would barely change the training signal (`outputs/analysis/screen-round-3/calibrate_liketarget.py`).


Light CPU analysis, no model run on GPU. Sources:
- The saved per-bit logits, prior and 32 neighbours per spectrum of `encoder-screen-base` in
  `outputs/analysis/novel-signal/` ([Novel signal](novel-signal.md)), 2,008 fold-0 molecules, 924 novel.
- `encoder-screen-nopair` rows `fold-0/validation/epoch-4.parquet` for the reference.
- The `fpkey` variant code in `outputs/experiments/encoder-screen/fpkey/`.
- Scripts and outputs: `outputs/analysis/screen-round-3/` (`r3a`: within-list signals; `r3b`: cross-fitted learned
  scorer; `r3c`, `r3d`: pre-checks written but not run, see below).

Tags: **[local]** measured here; **[est.]** judgement. Novel S = nearest training Tanimoto < .7 and < 20 atoms
(316 molecules). Common = training frequency ≥ 5%; complete = no common true bit missed.

Reference, `encoder-screen-nopair` final epoch, novel S [local]: precision .265, common recall .910, complete .424,
true mass .338, formula top-1 .905.

## Chosen experiments, ranked

| # | Run | Replaces or removes | Code | Why novel bits | Expected (novel S, screen) [est.] | Risk |
|---|---|---|---|---|---|---|
| 1 | `molquery` | The per-spectrum kNN search and the per-spectrum prior average become one search per molecule, with the normalised mean of its spectra's queries | `encoder.py` `neighbour_prior`, lines 91-109, about 8 lines; `memory.py` unchanged | The cosine ranks the 32 almost at random (within-list Spearman .16 with Tanimoto); averaging 2.7 noisy spectrum queries is the cheapest learned denoiser, and fusion's cross-spectrum query cut retrieval loss 12% | Precision +.003 to +.010, complete +.01 to +.04; one-spectrum molecules unchanged | Mean queries live off the key distribution (keys stay single spectra) |
| 2 | `centroid` | The 2.5M spectrum rows as keys, and the structure dedup in `search`, become 268k structure centroids (mean of a structure's spectrum queries) | `memory.py` `__init__`, `search` lines 71-103, `update` 193-197; about 20 lines | A centroid averages over the ~9.5 spectra of each training structure, so a relative is no longer judged by one spectrum at one energy; fetch is 9× cheaper | Precision level to +.006; relatives up more than novel | Mixed-polarity or mixed-energy structures blur |
| 3 | `liketarget` | The retrieval target `softmax(Tanimoto / .05)` becomes `softmax(ℓ_j / τ)`, ℓ_j the log-likelihood of the truth's bits under neighbour j's smoothed fingerprint | `memory.py` `retrieval_loss`, lines 116-136, about 10 lines | Locally, the same neighbour scorer trained on the bit loss beats it trained on the Tanimoto target (+.0057 against +.0017 novel S precision); Tanimoto counts every bit equally, the prior's use does not | Rare recall up, precision +.002 to +.006 | A hand-set ε; heavier weight on rare bits could cost common recall |

Read each on novel S: precision, common recall and complete, with the pass bars of
[Screen round 2](screen-round-2.md#chosen-experiments-ranked) (common recall ≥ .916, complete ≥ .49, or precision
≥ .271 with common recall ≥ .907). Add `val/retrieval` as a guardrail (≤ nopair's).

## Why not a learned re-scorer of the 32 (the fpkey question)

**Why fpkey learned slowly** (its code against `src`):

| Cause | Effect |
|---|---|
| The random fingerprint keys replaced the cosine both in choosing the 32 of 256 and in weighting them | From step 0 the prior was a random draw of the 256 fetched rows weighted by `exp(40 · noise)`; a random 256-d cosine has SD ~.06, about 2.5 nats at sharpness 40. The head trained on a broken prior: bits −.056 at epoch 1 |
| The retrieval loss moved from the spectrum keys to the fingerprint keys | The fetch space, still spectrum against spectrum, lost its only direct training signal. Validation retrieval .110 against .101 |
| Keys were `Linear(4096 → 256)` of binary fingerprints, trained only by the retrieval CE | Each column moves only when its bit is on in a fetched row; rare bits almost never. Adam makes the .025 weight irrelevant, so the slowness is sparsity and the cold start, not the loss weight |

**Is there a fast-learning replacement?** The two probes test whether any signal available at inference ranks the 32
fetched neighbours [local, `r3a`, `r3b`]:

| Signal (per neighbour) | Within-list Spearman with true Tanimoto, novel S (relatives S) |
|---|---|
| Spectrum cosine (today's weight) | .16 (.28) |
| Weighted centrality: mean Tanimoto to the other 31 | **.48** (.73) |
| Unweighted centrality | .40 (.62) |
| Recurrence: weight of the same structure in the molecule's other spectra | .18 (.28) |

Centrality ranks well, but re-weighting by it lowers bits: weighted Tanimoto rises .230 → .242-.255 while novel S
precision falls −.002 to −.025 and common recall −.010 to −.078 (β .5 to 4). It concentrates the prior on generic,
central fingerprints and loses the averaging that carries common bits. Recurrence behaves the same.

A cross-fitted learned scorer (2 folds by structure, θ zero-initialised, `40 · cos + θ · features`), on all eight
signals (the three above, spectrum-term and formula log-likelihood of the neighbour, heteroatom and heavy-atom
distance to the predicted formula, z-scored cosine):

| Scorer, trained by | Novel S precision ↑ | Novel S common recall ↑ | Novel S rare recall ↑ | Novel S complete ↑ | Relatives precision ↑ |
|---|---|---|---|---|---|
| Oracle `exp(T / .05)` (reference) | +.055 ± .003 | +.037 | +.213 | +.149 | +.073 |
| All 8, **bit BCE through the prior** | **+.0057 ± .0014** | −.003 ± .003 | +.029 ± .005 | −.016 ± .015 | +.0062 ± .0011 |
| All 8, free sharpness (fell to 28), BCE | +.0059 ± .0013 | −.005 | +.031 | −.013 | +.0065 |
| All 8, **Tanimoto CE** (today's retrieval target) | +.0017 ± .0016 | −.005 | +.016 | +.016 ± .018 | −.0015 ± .0012 |
| Centrality and recurrence only, BCE | +.0013 ± .0008 | −.004 | +.012 | .000 | +.0043 |
| Spectrum and formula likelihood only, BCE | +.0033 ± .0011 | −.002 | +.016 | −.006 | +.0024 |

- **The 32 cannot be re-ranked much from what the model sees.** The best learned scorer recovers a tenth of the
  oracle's precision and none of its completeness. Its largest weights sit on the formula likelihood and heteroatom
  distance, which `formbias` already feeds the readout.
- **So (a) is a query and key problem, not a weighting problem.** The right relative is fetched because some
  cosine is high; it is under-weighted because one spectrum's cosine is noisy. Runs 1 and 2 cut that noise on the
  query and key side, with no parameters and no cold start.
- **The bit loss is the better target than Tanimoto for an imperfect scorer** (+.0057 against +.0017 for the same
  features, and relatives +.006 against −.002). That is run 3's evidence.

## 1. `molquery`: one kNN query per molecule

**Hypothesis.** Each spectrum's query is a noisy estimate of the structure's place in the retrieval space; it ranks
the fetched neighbours with Spearman .16. The molecule's spectra are independent draws (other energies, adducts),
so their normalised mean is a better estimate. The cosine to the mean query is the mean of the spectra's cosines,
a product of experts over spectra, where today's prior is a mixture (an average of per-spectrum softmaxes). The
`permol` softmax pooled neighbours, not queries, and was level (−.001); fusion's cross-spectrum query cut validation
retrieval loss by 12% (.0973 → .0856) but its readout lost bits, so the query side never ran alone.

**Replaces** the per-spectrum search and the 1/n average in `prior`. Memory rows stay per spectrum.

**Code** (`encoder.py`, `neighbour_prior`, lines 91-109):

```python
owners = batch["spectrum_molecule"]
molecules = batch["molecules"]
queries = self.memory.encode(precursor)
pooled = F.normalize(queries.new_zeros(molecules, queries.shape[1]).index_add(0, owners, queries), dim=-1)
targets = batch["spectrum_structures"].new_zeros(molecules).index_copy(0, owners, batch["spectrum_structures"])
ones = torch.arange(molecules, device=owners.device)
found, scores, fetched, fetched_owners = self.memory.search(pooled.detach(), targets)
prior = self.memory.prior(found, scores, ones, molecules)
retrieval = self.memory.retrieval_loss(pooled, fetched, fetched_owners, targets)
```

Import `torch.nn.functional as F`. `update` keeps writing the per-spectrum `queries.detach()`; `formula_votes` takes `ones` as owners. `refresh_memory`
is unchanged. Search cost drops by the mean spectra per molecule (about 3×).

**Why novel bits.** Novel S has 2.7 spectra in validation and 6.5 at prediction; the all-spectra probe gained
precision +.006 and complete +.032, nearly all through the prior. A per-molecule query turns more spectra into a
sharper query instead of a flatter average, which the found molecules need: their retrieved top-1 Tanimoto is .39
against .22.

**Why fast.** No parameters, no cold start: a one-spectrum molecule (25% of training draws) is exactly today's
model, and the trunk keeps the same retrieval loss.

**Expected.** Precision +.003 to +.010, complete +.01 to +.04 on novel S; the gain should grow with the spectra per
molecule (split the paired difference by `spectra ≥ 2`) [est.].

**Pre-check** (`r3c_memory.py`, CPU, about 2 GB, not run here: it was stopped to free the CPU before it printed).
It uses the nopair checkpoint's refreshed memory, takes training rows of novel-like structures (nearest other
training structure < .7) as queries with their own structure excluded, and compares prior-only precision,
completeness and best-fetched rank for the per-spectrum query, the mean query, centroid keys and both. Run it under
`nice -n 19`, `OMP_NUM_THREADS=4`, with `-u` for unbuffered output. Skip `molquery` if the mean query is not ahead
on novel-like S molecules with ≥ 2 spectra.

**Risk.** The keys stay single spectra while the queries become means, so the pooled query sits nearer the centre of
the space than any key. If sharpness 40 then flattens the prior, the fix is run 2, not a sharpness change.

## 2. `centroid`: one key per training structure

**Hypothesis.** A relative is fetched through its best single spectrum row (structure dedup keeps the top row).
That row matches the query on energy and adduct as much as on structure. The mean of a structure's ~9.5 spectrum
queries keeps the structural part and averages the acquisition part out.

**Replaces** the 2,539,608-row key table and the `repeated` dedup (lines 85-88) with 268,643 structure keys. The 256
fetched become 256 distinct structures.

**Code** (`memory.py`):

| Place | Change |
|---|---|
| `__init__` | Add `self.register_buffer("sums", torch.zeros(structures, MEMORY_DIM))`; keep `embeddings` and `owners` (rows), so updates can subtract the old row |
| `update` (193-197) | `self.sums.index_add_(0, structures, queries.float() - self.embeddings[rows].float() * (self.owners[rows] >= 0).unsqueeze(1))` before the row write; `owners` write unchanged |
| `search` (71-103) | Score against `F.normalize(self.sums, dim=-1).bfloat16()`; owners are `arange(structures)`; mask `sums.norm == 0` and the own structure; drop the `earlier`/`repeated` dedup |
| `scores` (105-107) | Gather the normalised `sums` rows instead of `embeddings[slots]` |
| `refresh_memory` | Zero `sums` before the loop |

**Why novel bits.** The kNN top-1 Tanimoto is the strongest single predictor of novel S completeness (+.025 common
recall per +.1). A centroid compares structures, not acquisitions.

**Why fast.** No parameters; the keys are built from the same encoder. Search is 9× cheaper.

**Expected.** Level to +.006 novel S precision; relatives may gain more [est.]. The `r3c` pre-check covers it.

**Risk.** Structures measured in both polarities average two separate clusters into a point near neither.

## 3. `liketarget`: bit-likelihood retrieval target

**Hypothesis.** The prior averages neighbour fingerprints, and its value is the BCE of that average. Tanimoto counts
a shared common bit and a shared rare bit the same, and ignores which bits the prior can use. Scored by the
likelihood of the truth's bits, a neighbour that shares the rare heteroatom bits gets more credit.

**Replaces** the target in `retrieval_loss` (lines 124-129). The query side, the 256 fetched, `SHARPNESS` and the
weight stay.

**Code** (`memory.py`, `retrieval_loss`):

```python
with torch.no_grad():
    rows = self.unpack(owners.clamp(min=0))
    truth = self.unpack(structures)
    m = self.marginal().clamp(1e-4, 1 - 1e-4)
    on = ((1 - EPSILON) + EPSILON * m).log() - (EPSILON * m).log()
    off = (1 - EPSILON * m).log() - (EPSILON * (1 - m)).log()
    gains = truth * on - (1 - truth) * off
    likelihood = (rows * gains.unsqueeze(1)).sum(-1)
    targets = (likelihood / TARGET_TEMPERATURE).masked_fill(~valid, MASKED_LOGIT).softmax(dim=1)
```

`EPSILON = .2`, and `TARGET_TEMPERATURE` set so the target entropy matches today's on a batch. Unpack in
`SEARCH_CHUNK` slices: 256 rows × 4,096 bits per spectrum. `tanimoto` has no other caller and is deleted.

**Why novel bits.** The cross-fit above: the scorer trained toward the bits was 3× better on novel S precision than
the one trained toward Tanimoto, and only it improved relatives.

**Why fast.** The query already trains on this loss; only the target changes, with the same scale.

**Expected.** Novel S precision +.002 to +.006 and rare recall up [est.].

**Pre-check** (`r3d_target.py`, not run): the oracle within the 32 with the entropy-matched likelihood weights
against `exp(T / .05)`. Skip the run if the likelihood oracle is not at least level on novel S complete.

**Risk.** Rare-bit weight has twice swapped common bits for rare ones and lost p̂ ([Novel bit misses](novel-bit-misses.md)).
Watch novel S common recall; a fall beyond .005 rejects it.

## Considered, not chosen

| Idea | Why not |
|---|---|
| fpkey with a zero-initialised residual, keeping the cosine fetch | Fixes the cold start, but the cross-fit puts the ceiling of a re-scorer at about +.006 novel S precision with complete down |
| Learned neighbour-set scorer (attention over the 32, centrality, recurrence) | Same ceiling; centrality alone lowers bits at every strength |
| Re-scoring by the bit head's own logits | Spectrum likelihood of the neighbour gets θ ≈ 0 in the cross-fit |
| Learned bilinear metric on the query | The same as the identity-initialised query projection `gate-query`, rejected |
| Heavier retrieval weight | `gate-w01` rejected; for parameters trained by this loss alone Adam ignores the weight |
| Training on all spectra (≤ 16) per molecule | A data change, not a model change; pair it with `molquery` only if run 1 wins |
| Validating on all spectra | An evaluation change; it breaks comparability with every screen so far |
| Learned m/z Fourier frequencies | Peaks add little on novel molecules ([Novel signal](novel-signal.md#5-peaks-what-the-bag-of-peaks-probe-says)); `ppm` was level |
| Sharpness, K or per-query temperature | The closed prior-recalibration family (`sharpness-e5`, section 2 of [Novel signal](novel-signal.md)) |
