# What limits the truth rate on novel molecules

**Status, 2026-11-08.** Idea 1 was adopted as `clean-fade2k3-dedup-peaks-e5` (novel p̂ .0190 against .0176, below the
paired standard error). Idea 2's probe ran: 54.4% of novel molecules have a pool neighbour at Tanimoto ≥ .7, past the
40% go bar, but the build is deferred to retrieval. Ideas 3 (`dedup-lift`) and 4 (`peaks-trust`) were rejected
([rankless night](../../ongoing/autoresearch/rankless-night.md)).

Analysis of 2026-11-07, without GPU or model loading. Sources:
- p̂ rescore rows of five runs, `outputs/benchmark/rescore/<run>/validation/epoch-0.parquet` (503 fold-0 molecules,
  final checkpoints, 16 samples).
- Bit-token probe rows on knngrad, `outputs/benchmark/rows/probe-knngrad-{pred,pred-clean,strength-oracle,recall-oracle,true}.parquet`
  (485 molecules, true formula, 16 samples). These are joined to `nearest` through `structure`, which is the same id
  space in `structures-v1-81bf221094c1` and `structures-v1-8b38dd6ea23b` (identical `labels.parquet`).
- `data/prepared/structures-v1-81bf221094c1/novel_structures.parquet` (15,473 structures absent from PubChem and COCONUT).
- Champion code in `outputs/training/clean-fade2k3-gate-dedup-e5/code`.

Scratch scripts: `novel.py` and `novel2.py` in the session scratchpad.

Definitions:
- Novel: nearest training Tanimoto < .7 (217 molecules). Relatives: nearest ≥ .7 (286).
- Sizes: S < 20 atoms, M 20-29, L ≥ 30.
- Rare bit: training frequency under 5%.
- Recall is measured within the 64 tokens.

## Short answer

1. **Rare-bit recall limits novel p̂. False-token strength and the formula matter much less.**
   - Novel molecules miss 18.5 true bits each, against 11.1 for relatives. 16.3 of those 18.5 (88%) are rare bits.
   - Rare recall is .29 on novel against .67 on relatives. Common-bit recall is .89 against .95.
   - The kNN cannot supply rare bits for a molecule with no relative. The only other path is a linear head on one
     pooled 256-d precursor token, and that head adds little (nohead cost .008 precision).
2. **The decoder is not what holds novel molecules back.**
   - Given true bits, the decoder finds 58.1% of novel molecules, against 39.9% of relatives (they are smaller).
   - By size, novel S 88%, M 50%, L 12%.
   - Given predicted bits, novel found is 6.9%. Removing the false tokens lifts it to 18.4%. Adding the missing true
     bits lifts it the remaining 40 points.
3. **The formula's ceiling is small:** at most +.0024 novel p̂ (about 13%). It sits mostly in 11 small novel
   molecules with a wrong top-1 formula, 8 of which have the true formula in the top 5.
4. **Novel p̂ is almost entirely the near-novel band.**
   - Small molecules give 89% of it: novel S p̂ .042, M .004, L 0.
   - The .5-.7 nearest band gives 98% of it. The 50 molecules below .5 have p̂ .0013 (one molecule found once).
   - De novo on truly distant chemistry is effectively zero today.
5. **`novel_structures.parquet` is a poor proxy for "no close relative".**
   - The 56 validation molecules absent from PubChem and COCONUT are all from GNPS, and 47 of them have a training
     relative at ≥ .7 (mean nearest .81).
   - Their p̂ is .084, 2.5 times the overall rate.
   - Their SMILES are multiplexed-synthesis analogue series, such as N-acyl amino acids and amines, and amine
     conjugates of bile acids and other acids. Their siblings are in training.
   - For "no known relative", the nearest-based slice is the right one. It is the stricter slice, and it is better
     split at .5 and .6.
6. **Best lever, ranked:**
   1. A peak-level bit readout that replaces the pooled linear head. It targets rare bits from fragment evidence.
   2. A probe of nearest Tanimoto to the pretraining structures (now the 85.8M full-PubChem cache; queued as a GPU
      probe on 2026-11-09, see section 2). It decides whether a
      structure-keyed memory over that pool can give novel molecules neighbours.

## 1. Diagnosis

### Novel against relatives (champion gate-dedup, rescore)

| Metric | Relatives (n 286) | Novel (n 217) |
|---|---|---|
| p̂ ↑ | .0450 | .0176 |
| Found ↑ | 17.8% | 11.1% |
| Formula top-1 ↑ | .927 | .894 |
| Bit precision ↑ | .583 | .352 |
| Bit recall ↑ | .787 | .562 |
| Common-bit recall ↑ | .950 | .887 |
| Rare-bit recall ↑ | .668 | .290 |
| True bits missing from the 64 ↓ | 11.1 (10.0 rare) | 18.5 (16.3 rare) |
| Strength of true tokens ↑ | .696 | .559 |
| Strength of false tokens ↓ | .275 | .239 |
| Median atoms | 27 | 23 |
| Found molecules hit in 1-2 of 16 samples (borderline) | 45% | 71% |

- **False tokens are not stronger on novel molecules; true tokens are weaker.** The strength gap is .32 against .42.
  Recalibrating the prior's confidence would lower both strengths. Section 3 lists the times that was tried.
- **Standard error of novel p̂:** .0047 across molecules. For a paired difference between two runs it is .0034
  (gate-dedup minus distill-gate: −.0011). Separating novel p̂ gains below about .007 needs a larger novel slice.

### By nearest-similarity bin and size (gate-dedup)

| Nearest bin | Size | n | p̂ ↑ | Found (n) ↑ | Formula top-1 ↑ | Recall ↑ | Rare recall ↑ | Strength true ↑ | Strength false ↓ | Share of novel p̂ |
|---|---|---|---|---|---|---|---|---|---|---|
| < .5 | S | 17 | .0037 | 1 | .71 | .46 | .14 | .49 | .18 | 2% |
| < .5 | M | 19 | 0 | 0 | .89 | .45 | .13 | .56 | .27 | 0 |
| < .5 | L | 14 | 0 | 0 | .79 | .39 | .09 | .60 | .32 | 0 |
| .5-.6 | S | 32 | .0371 | 10 | .91 | .58 | .27 | .50 | .17 | 31% |
| .5-.6 | M | 36 | 0 | 0 | .97 | .54 | .25 | .55 | .26 | 0 |
| .5-.6 | L | 10 | 0 | 0 | .90 | .49 | .26 | .64 | .32 | 0 |
| .6-.7 | S | 32 | .0664 | 10 | .91 | .67 | .44 | .55 | .17 | 56% |
| .6-.7 | M | 48 | .0091 | 3 | .94 | .64 | .41 | .60 | .25 | 11% |
| .6-.7 | L | 9 | 0 | 0 | .78 | .55 | .34 | .61 | .41 | 0 |
| ≥ .7 | S | 65 | .1490 | 35 | .97 | .82 | .67 | .63 | .16 | |
| ≥ .7 | M | 98 | .0230 | 13 | .94 | .78 | .65 | .66 | .25 | |
| ≥ .7 | L | 123 | .0076 | 3 | .89 | .77 | .68 | .76 | .36 | |

Rare recall climbs with nearest similarity (.12 → .26 → .41 → .67), and p̂ follows it. Small molecules in the
.6-.7 band already reach p̂ .066; at < .5 they are at .004.

### Within novel small molecules (81), by tertile of each statistic

| Statistic | Low tertile: value, p̂ ↑ | Mid | High | Correlation with p̂ |
|---|---|---|---|---|
| Bit recall | .43, .000 | .59, .030 | .79, .0995 | +.47 |
| Rare recall | .06, .016 | .27, .014 | .60, .095 | +.39 |
| False strength | .12, .104 | .17, .016 | .23, .005 | −.44 |
| Bit precision | .16, .045 | .26, .042 | .39, .037 | −.04 |

- **A novel small molecule with relative-like recall (.79) reaches p̂ .10,** close to relatives' small molecules
  (.149). Precision carries no signal.
- **True strength does not track p̂ on novel molecules** (r −.03), while it does on relatives (r +.41). On novel
  molecules a higher true strength mostly means confident common bits.

### What the bit-token probe says for novel molecules (knngrad, true formula, found)

| Token set | Relatives (n 286) ↑ | Novel (n 217) ↑ | Novel S (81) ↑ | Novel M (103) ↑ | Novel L (33) ↑ | Novel < .5 (50) ↑ |
|---|---|---|---|---|---|---|
| Predicted 64 | 17.8% | 6.9% | 16.0% | 1.9% | 0 | 0 |
| All true bits plus the most probable false ones | 19.2% | 12.0% | 30.9% | 1.0% | 0 | 4% |
| False tokens at strength 0 | 25.5% | 18.4% | 42.0% | 5.8% | 0 | 8% |
| False tokens removed | 25.2% | 18.4% | 42.0% | 5.8% | 0 | 4% |
| True bits only | 39.9% | 58.1% | 87.7% | 49.5% | 12.1% | 48% |

The novel gap of 51 points, from predicted bits to true bits, splits in two:
- **False tokens:** 11.5 points. Relatively they cost novel molecules more: removing them multiplies novel found
  by 2.7, relatives' by 1.4.
- **Missing true bits:** 39.7 points.

The two multiply. Adding all true bits while the false ones stay helps novel molecules by only 5 points. For novel
S, true bits only give 88% against relatives' 95%. For novel M they give 50% against relatives' 45%. The decoder is
ready for novel chemistry; only novel L (12%) is decoder-bound.

### Where the novel failures sit (ceilings on novel p̂ of .0176)

| Component | Evidence | Ceiling on novel p̂ |
|---|---|---|
| Formula | 23 novel molecules with a wrong top-1 formula, p̂ .0027. Formula-right novel molecules have p̂ .0193 (S .047). 11 of the 23 are small | ≤ +.0024 |
| False-token strength | Probe: novel found 6.9% → 18.4% at strength 0. But false tokens are already weaker on novel molecules (.239), and the five rescored runs keep it at .23-.25 | About ×2.5 in found, but only reachable by separating true from false tokens within each molecule |
| Missing true bits (88% rare) | Probe: 18.4% → 58.1% once false tokens are gone. Rare recall .29 against .67 | The largest |
| Decoder | True bits give 58% novel found (L 12%) | L molecules only (0 p̂ today) |

### Across the five rescored runs (p̂ ↑, final checkpoints)

| Slice | gate-dedup (champion) | distill-gate (parent) | gate-mass (level) | gate-sharp (level) | gate-focal2 (level) |
|---|---|---|---|---|---|
| Novel overall | .0176 | **.0187** | .0176 | .0170 | .0164 |
| Nearest < .5 (50) | .0013 | 0 | 0 | .0013 | .0013 |
| Nearest .5-.6 (78) | .0152 | **.0200** | .0144 | .0152 | .0112 |
| Nearest .6-.7 (89) | .0288 | .0281 | **.0302** | .0274 | .0295 |
| Novel S (81) | .0417 | **.0448** | .0409 | .0424 | .0417 |
| Novel M (103) | .0042 | .0042 | **.0049** | .0024 | .0018 |
| Novel L (33) | 0 | 0 | 0 | 0 | 0 |
| Relatives (286) | **.0450** | .0372 | .0448 | .0406 | .0402 |
| Relatives S (65) | .149 | .119 | **.150** | .135 | .125 |

- **Every retrieval change moved relatives by up to .0078 and novel by at most .0023 either way.**
  Focal2 raised rare recall overall (.530 against .510) and has the lowest novel p̂ (.0164).
- **Dedup's flatter prior cost the .5-.6 band .0048 against distill-gate.** That band is where the prior is most
  diffuse.

### Natural products

- `enveda-np-examples`, the closest slice to the test set, is 16 novel molecules at p̂ .0039 (1 found) and 43
  relatives at p̂ .0247, against .0486 for other relatives.
- Natural products are larger (relatives' median 29 atoms) and have lower rare recall among relatives (.59 against
  .68).
- The slice is too small to steer decisions on its own.

### Is "novel" a good Class 3 proxy?

| Slice | n | Mean nearest | p̂ ↑ | Found ↑ |
|---|---|---|---|---|
| In `novel_structures` (absent from PubChem and COCONUT) | 56 (all GNPS) | .81 | .084 | 33.9% |
| of which nearest < .7 | 9 | .63 | .007 | 1 molecule |
| Not in `novel_structures` | 447 | .71 | .027 | 12.5% |

- **The two proxies measure different things.**
  - The database proxy, as it lands in our validation, is new members of known synthetic series with siblings in
    training, which the kNN serves well.
  - The nearest-based proxy is "no close labelled relative". That is what de novo generation must solve, and it is
    the harder one.
- **Two proxies fit this project better.**
  1. Novel p̂ split at .5 and .6.
  2. A molecule with no relative ≥ .7 in either the labelled set or the PubChem/COCONUT pretraining
     structures. That probe is idea 2's first step.
- **Neither proxy says how close test Class 3 molecules sit to known chemistry.** The backlog's leaderboard note
  (analogue edits scored .451 against .472 without them) hints they are mostly beyond one or two edits, which is
  the < .6 regime, where p̂ is .009 today.

## 2. Ideas, ranked by expected lift on novel p̂ × simplicity

Bar for every idea:
- Novel p̂ ≥ .024 (+.0064, about two paired standard errors), relatives p̂ ≥ .044, formula top-1 ≥ .91 and
  valid ≥ 94%.
- Report the .5-.6 and .6-.7 bands and novel rare recall alongside.
- All ideas are rescored with the same validation code.

### 1. Peak-level bit readout in place of the pooled linear head (encoder; replaces `head(features)`)

- **Mechanism.**
  - Today's logits are `head(mean over spectra of LN(precursor token)) + logit(prior)`: one 256-d vector, through a
    linear map, to 4,096 bits.
  - Rare bits are specific radius-1/2 environments. Each tends to leave a specific fragment ion or neutral loss.
  - A per-peak readout lets each peak token vote for the bits its fragment implies, and pools those votes with a
    smooth max. The bit is on if any fragment supports it.
  - The precursor token is token 0 of each spectrum, so today's head is the special case that always picks token 0.
- **Local evidence.**
  - 88% of novel molecules' missing true bits are rare (rare recall .29 against .67).
  - Within novel small molecules, recall is the strongest per-molecule predictor of p̂ (tertiles .000 / .030 /
    .0995).
  - The probe says the decoder converts recovered true bits: true bits give novel found 58%.
  - The current head adds little beyond the prior (knngrad-nohead: −.008 precision, found level).
  - The head alone is weak on novel molecules (noknn era: novel precision .298 against .331).
  - fusion-e5 (summary into the bit feature) and mean against attention pooling of features are different: both kept
    a single pooled vector feeding the bits.
- **Code** (`bits.py`, `encoder.py`, about 15 lines):
  - `logits` takes the peak-encoder tokens `[spectra, 101, dim]` and `padding` from `backbone_tokens` instead of
    `precursor`.
  - `scores = self.head(self.norm(tokens)).float().masked_fill(padding[..., None], -inf)`
  - `per_spectrum = scores.logsumexp(1) - (~padding).sum(1, keepdim=True).log()`
  - Average `per_spectrum` over each molecule's spectra with the existing `index_add`/`sizes`, then add the prior.
  - Delete `self.isomer` and `self.folds`: their losses are 0 in the champion, so their outputs are unused.
  - Activation memory is about 450 spectra × 101 × 4,096 in bf16, about 370 MB.
  - Use the per-spectrum peak tokens, not the mixer output, so the decoder's conditioning path stays as it is
    (onepool showed that sharing the mixer output hurt).
- **Risk.**
  - Less bit gradient flows through the precursor token, which also serves retrieval. gate-query showed that
    changing what shapes that token can cost about 6 molecules.
  - Token 0 is still in the pool, so the old path remains available.
- **Success.**
  - The bar, with novel rare recall ≥ .34 and the .5-.6 band p̂ ≥ .020.
  - If rare recall rises with no p̂ gain, the new rare bits are the wrong ones.

### 2. Structure-keyed memory over the pretraining structures, gated by a nearest-neighbour probe

- **Mechanism.**
  - Rare recall rises steeply with nearest similarity (.12 / .26 / .41 / .67 across the bins), because neighbours
    supply rare bits.
  - A novel molecule can only gain neighbours from a larger pool.
  - The pool is now the decoder-pretraining cache: 85,762,833 structures: PubChem plus 416,338 COCONUT structures (COCONUT
    first in input order; `data/prepared/pretraining-v1.1-da70167cce11`, gap-encoded on-bits of the same fingerprint, about 44 GB packed). The
    earlier 4,381,818-structure cache (`pretraining-v1.1-4a732d200b2c`) is a subset. Both exclude every labelled key. Validation against them therefore behaves exactly like Class 3:
    the truth is never in the pool, though its analogues may be.
- **Step 1, the decisive probe** (Kaggle CPU notebook, about 30 lines, no model):
  - For the 503 fold-0 validation structures, compute the max Tanimoto to the pool. Pack the sparse on-bits into
    `uint64[4096/64]` and process the pool in 100k-row chunks with `np.bitwise_count`, single-threaded.
  - **Result (2026-11-10):** 84.0% of novel held-out rows reach ≥ .7 in the 85.8M pool (median .812 against .573 to
    training); Go. Details in [Encoder pretraining](../../ongoing/encoder-pretraining.md#pool-coverage-probe-pool-coverage-0428-outputstrainingpool-coveragesummarymd).
  - Superseded on 2026-11-09 by a GPU probe over the full 85.8M pool on the 2,008 held-out molecules
    (`scripts/adhoc/probe_pool_coverage.py`, queued as `pool-coverage`); about 44 GB packed, so it streams chunks.
  - Output: a nearest-to-pool column per structure, plus the transition table of the labelled bins against the pool
    bins.
  - **Go** if at least 40% of novel molecules (≥ 87 of 217) reach ≥ .7 in the pool; those are the ones that could
    move from p̂ ≈ .02 toward .045.
  - **Stop** if under 20% do: then no retrieval route exists for novel molecules, and idea 1 is the only
    encoder-side lever.
- **Step 1b, the pool-prior probe** (`scripts/adhoc/probe_pool_prior.py`, queued as `pool-prior` on `ft-fixed-h`; no
  training, about 25 GPU minutes):
  - Question: does swapping the training-neighbour kNN prior for one built from pool neighbours, with the frozen model,
    already raise the bit tokens and p̂, especially for novel molecules? Step 1 measured reach with the true fingerprint;
    this measures what a query from predicted bits retrieves and whether the model's spectrum term uses it.
  - Logits are the model's spectrum term plus logit(clamp(prior, .01, .99)); only the prior changes. Conditions: `base`
    (training prior; reproduces the model's logits, exact on CPU), `pool`, `both` (mean of the two priors) and
    `oracle-pool` (pool prior from the true fingerprint, the ceiling of the query).
  - Query: the top round(Σp) bits of the predicted probabilities, since Σp / on-bits is about 1 for these models, so the
    query has the truth's expected cardinality; p > .5 would shrink it for uncertain molecules and bias Tanimoto
    towards small pool structures. Top 32 by exact Tanimoto over the 85.8M pool.
  - Weights exp(β·Tanimoto), with β bisected so that the median effective neighbour count (1 / Σw²) equals that of the
    training prior per molecule (pooled over its spectra, over distinct structures), fitted separately for the predicted
    and the true query: both priors then average over as many structures as the training prior does.
- **Step 2, the build** ([Retrieval training](retrieval-training.md) idea 4, about 80 lines; backlog "Structure-keyed kNN
  memory"):
  - Keys are `normalize(Linear(4096 → 256)(fingerprint))`, with one row per structure and no staleness.
  - Query from the precursor token; the Tanimoto-distilled listwise loss over fetched rows trains the retrieval.
  - Labelled training structures plus the pool go in, validation structures are masked out.
  - Keys are about 2.2 GB in fp16 on the GPU.
  - This replaces the 2.5M-row spectrum memory, its per-batch writes and the 90 s refresh. Keep the spectrum memory
    only if relatives fall.
- **Risk.**
  - Cross-modal spectrum-to-structure retrieval must replace spectrum-to-spectrum matching, which is what
    knn-bits-e5 and the relatives' gains rest on.
  - A run on the labelled pool alone first (expected level at best) isolates that cost.
- **Success.**
  - Labelled-only run: relatives p̂ ≥ .040.
  - Pool run: novel p̂ ≥ .026 and the .5-.6 band ≥ .025.
  - The new nearest-to-pool column shows whether gains land where the pool added neighbours.

### 3. Rank the 64 tokens by lift over the marginal instead of by p (selection key; one line)

- **Mechanism.**
  - Tokens are the top 64 by p. On novel molecules, common bits fill them: common recall .89, and those are the bits
    found-bottleneck showed the decoder nearly gets for free from the formula.
  - Rare true bits with p of about .1 sit outside the 64.
  - Ranking by `logit(p) − logit(marginal)` puts elevated rare bits in place of confident common bits.
  - Pretraining's teacher set (all true bits) is unchanged, since the order among true bits does not matter.
- **Local evidence.**
  - Rare recall within the 64 is .29 on novel molecules.
  - Selection changes tried so far (count, thresholds, sampled sets, bits 40 and 128) all kept p-order.
  - Against it: the probe's "all true bits plus false ones" gave only +5 points on novel molecules, so extra true
    bits pay only if the false ones do not grow too.
- **Step 1** (inference only, GPU, later): on the champion, recall within 64 of rare true bits under both keys on
  novel molecules. Proceed if rare recall rises by ≥ .08 with false strength not above .26.
- **Code** (`bits.py` `tokens`): `chosen = (scores.logit() - marginal_logit).topk(...)`, keep strengths as p,
  `marginal_logit` from `memory.marginal()`.
- **Success.** The bar, with novel rare recall ≥ .36.

### 4. Per-bit trust in the prior (replaces the fixed coefficient 1; [Rankless night review](rankless-night-review.md) idea 4)

- **Mechanism.**
  - `logits = head + trust_b · logit(prior)`. Rare bits voted by distant neighbours are mostly false on novel
    molecules, so the BCE can lower `trust_b` for bits whose neighbour votes mislead.
  - It acts per bit, which none of the global recalibrations (conf, gate, sharpness) could.
- **Evidence.** Novel false strength comes with a diffuse prior: dedup flattened the prior and cost the .5-.6 band
  .0048. It does not address recall, so the expected novel lift is small.
- **Code.** Two lines in `bits.py`, with `trust = nn.Parameter(torch.ones(bits))` kept out of weight decay.
- **Success.** The bar, with novel false strength ≤ .22 at true strength ≥ .55.

### 5. Formula on small novel molecules (bounded; for completeness)

- **Ceiling.** +.0024 novel p̂: 11 small novel molecules with a wrong top-1 formula, 8 of them with the true formula
  in the top 5.
- **Check before any change.** Votes only count exact formula matches among mass-fitting candidates
  (`ranked_formulas`). An inference-only check of formula top-1 on these 11 with `votes=None` shows whether distant
  neighbours' votes caused the errors. Change something only if it flips ≥ 5 of them.

### Already tried, not proposed again

| Idea | Runs | Outcome |
|---|---|---|
| Neighbour confidence into the head, or a fallback to the head when neighbours are far | confidence-e5, gate-e5 | Level or worse on novel precision (.327 against .331; .288 against .293). gate-e5's gate shrank the evidence more when neighbours were similar |
| Learned or tuned kNN sharpness and neighbour count | sharpness-e5; K 16-128 and sharpness 30-50 probe | Novel precision within .0016 |
| Strength recalibration | gate-count, dedup-conf, knngrad-live, gate-focal2 | Found level or worse. The decoder adapts to any monotone calibration. Focal2 has the lowest novel p̂ (.0164) |
| Prior-only logits | knngrad-nohead | −.008 precision |
| Sharper retrieval targets | gate-sharp | Novel p̂ .0170 against .0176 |
| Mass-aware neighbours | gate-mass | Novel .0176, level |
| Decoupled query | gate-query | Lost about 6 molecules |

Local evidence against a "fallback when neighbours are far" in its usual form:
- On novel molecules the prior is not overconfident: false strength is .239, below relatives' .275.
- It is under-informative: true strength is .559.
- A backoff lowers both strengths. That is the recalibration the decoder already absorbs.

## 3. Decoder and sampling side (later)

- **Per-sample token sets at inference.** Draw the 64 tokens per sample with Gumbel-top-64 on the logits, so each
  false token is absent from some of the 16 or 64 samples.
  - Evidence: the probe's 6.9% → 18.4% on novel molecules without false tokens. 71% of found novel molecules are
    borderline (1-2 of 16 samples hit).
  - The tried `sampledbits` perturbed tokens only in training.
  - Inference-only probe: the champion's novel p̂ with deterministic against sampled token sets.
- **Pool samples across checkpoints.** The union over six runs finds 21.9% of molecules, against at most 15% for one
  run. Splitting the sample budget across two or three fine-tunes is an inference-time ensemble, with no training.
- **Large novel molecules are decoder-bound.** Even true bits give 12%. Nothing on the encoder side helps them.
- **Validation size.** Novel p̂ has a standard error of .0047, and a paired run difference .0034. The 2,048-molecule
  fine-tune validation planned in [Decoder metric](../evaluation/decoder-metric.md) would bring the paired standard error near .0017, enough to
  see +.004 on novel molecules.

## 4. Literature (brief)

- **Peak-level fingerprint prediction.** CSI:FingerID (fragmentation trees) and MIST (a set transformer over
  formula-annotated peaks) predict fingerprint bits from fragment evidence. MIST's gain over binned-spectrum models
  is largest on substructure bits. This supports idea 1's per-peak readout.
- **Retrieval-augmented de novo models.** These depend on analogues in a large pool; MS2Query's analogue search and
  GNPS's modified cosine use the precursor mass difference. Novel molecules gain only where the pool has analogues,
  which is what idea 2's probe measures.
