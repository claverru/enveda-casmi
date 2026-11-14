# Why rare true bits did not raise novel p̂, and what to try next

**Status, 2026-11-08.** E1 ran as `clean-fade2k3-peaks-common-e5` and E3 as `clean-fade2k3-peaks-hide-e5`; both were
rejected on novel p̂ ([rankless night](../../ongoing/autoresearch/rankless-night.md)). E2 and the sampling- and
decoder-side levers were not run.

Analysis of 2026-11-07, without GPU or model loading. Sources:
- Final-epoch per-molecule rows `outputs/training/<run>/fold-0/validation/epoch-4.parquet` of dedup-peaks
  (incumbent), peaks-rare, rare-cal and dedup-lift.
- The p̂ rescore rows of gate-dedup and four close runs, `outputs/benchmark/rescore/*/validation/epoch-0.parquet`.
- Spectra per molecule and mean raw peak count from `data/prepared/spectra-v2-9f0d26c510ae/spectra.parquet`, joined
  through `labels.parquet` on structure and library.
- Code in `outputs/training/clean-fade2k3-dedup-peaks-e5/code`.

All rows are aligned by position: 503 molecules, 485 structures. Scratch scripts are `nv1.py` to `nv7.py` in the
session scratchpad.

Definitions:
- Novel: nearest training Tanimoto < .7 (217 molecules). Sizes: S < 20 atoms, M 20-29, L ≥ 30.
- Rare: training frequency < 5%. Common: ≥ 5%.
- Per molecule, hits = 64 × precision, true bits = hits / recall, and rare hits = rare recall × rare bits.
  Common hits and misses follow from those.
- Convertible: a novel S molecule with **no missed common bit and at most 6 missed rare bits**.

Caveats on the runs' own metrics:
- dedup-lift's validation token metrics read the top 64 by p, not its lift-ranked tokens.
- rare-cal's strength columns read the inflated p.

## Short answer

1. **Novel p̂ is set by how many small molecules are convertible.**
   - In every run the convertible cell holds 58-73% of novel S p̂, at a near-constant p̂ of .16-.21 per molecule.
     The runs differ in the cell's size: 15, 13, 8, 9 and 14 molecules.
   - Each missed bit multiplies a novel S molecule's truth count. A Poisson fit over the 81 novel S molecules gives
     ×.61 per missed common bit and ×.77 per missed rare bit.
   - Missing one common bit costs more than missing one rare bit. 61% of novel S molecules miss at least one.
2. **The rare-weighted BCE swapped common true bits for rare ones, and the swap is what lost p̂.** Put plainly, it
   gained rare bits where they cannot convert and lost common bits where they do.
   - On novel S the swap was +0.6-0.7 rare hits against −1.4-1.5 common hits.
   - The share of novel S with complete common bits fell from .395 to .16 (rare) and .22 (cal).
   - The rare gains landed on the 41 molecules missing more than 9 rare bits: −1.0 to −1.2 misses there, but they
     still miss about 9 or more, and their p̂ is 0 in every run.
   - On the 17 molecules that were already near the threshold (≤ 5 missed rare bits), rare gained nothing (−.06 and
     +.29 misses) and lost .5-.7 common bits. Their p̂ fell .118 → .074 (rare) and → .107 (cal).
3. **False-token count does not matter; false strength does, and it tracks atoms.**
   - Novel S always has about 47 false tokens. Their count has no correlation with p̂ (r −.02).
   - False strength correlates with atoms at r .74 within S. Beyond the misses, it adds ×.83 per .1 on novel S and
     ×.39 per .1 on relatives S.
4. **Formula, validity and peak count are secondary.**
   - Formula-wrong novel S molecules have p̂ .006 against .049. They also miss far more common bits (2.9 against
     1.1; complete-common share .09 against .44), so the formula and the common bits share information.
   - Validity is 14.9 of 16 samples on novel S.
   - Many-peak spectra (> 40 peaks: 121 of 217 novel molecules, p̂ .006) are explained almost entirely by more on-bits
     and misses: ×.96 per doubling of the peak count once those are controlled.
   - More spectra per molecule help: ×1.19 per doubling on novel S.
5. **Three new encoder changes are proposed, each one change on dedup-peaks:**
   1. A common-first token selection key (one line; it mirrors lift, the one direction not yet tried).
   2. A bit readout on the mixed molecule tokens instead of the per-spectrum peak tokens.
   3. Masking training relatives from the kNN prior, so the readout learns the novel regime.

## 1. Evidence

### Runs on the novel slices (final epoch; gate-dedup from the rescore)

| Metric | gate-dedup (parent) | dedup-peaks (incumbent) | peaks-rare (rejected) | rare-cal (not adopted) | dedup-lift (rejected) |
|---|---|---|---|---|---|
| Novel p̂ ↑ | .0176 | **.0190** | .0124 | .0135 | .0158 |
| Relatives p̂ ↑ | .0450 | .0479 | .0481 | **.0553** | .0490 |
| Novel S p̂ ↑ | .0417 | **.0432** | .0309 | .0324 | .0378 |
| Novel rare recall ↑ | .290 | .302 | **.359** | .346 | .296 (p-order) |
| Novel S common hits ↑ (of 13.4) | 12.01 | **12.14** | 10.65 | 10.72 | 12.06 (p-order) |
| Novel S rare hits ↑ (of 15.1) | 4.73 | 4.79 | **5.48** | 5.41 | 4.77 (p-order) |
| Novel S false tokens ↓ | 47.3 | **47.1** | 47.9 | 47.9 | 47.2 (p-order) |
| Novel S with no missed common bit ↑ | .370 | **.395** | .160 | .222 | .383 (p-order) |
| Novel S with ≤ 6 missed rare bits ↑ | .284 | .259 | **.309** | .259 | .272 (p-order) |
| Convertible molecules (n) ↑ | **15** | 13 | 8 | 9 | 14 |
| p̂ of convertible molecules ↑ | .163 | .183 | .180 | **.208** | .161 |
| Share of novel S p̂ in the convertible cell | 72% | 68% | 58% | 71% | 73% |

### Incumbent, novel S: p̂ by common and rare misses (n, p̂ ↑)

| | ≤ 6 rare missed | > 6 rare missed |
|---|---|---|
| No common missed | 13, **.183** | 19, .023 |
| ≥ 1 common missed | 8, .070 | 41, .003 |

Novel M follows the same pattern: 3 molecules in the convertible cell at p̂ .104 and 80 in the opposite corner at
.0008. Relatives S miss a common bit far less often (47 of 65 miss none).

### Paired, novel S: where peaks-rare's and rare-cal's changes landed (bands from the incumbent's rare misses)

| Incumbent's missed rare bits | n | Δ missed rare, rare / cal ↓ | Δ missed common, rare / cal ↓ | p̂: incumbent → rare / cal ↑ |
|---|---|---|---|---|
| ≤ 5 (near the threshold) | 17 | −.06 / +.29 | +.53 / +.71 | .118 → .074 / .107 |
| 6-9 | 23 | −.61 / −.22 | +1.09 / +.91 | .063 → .054 / .035 |
| > 9 | 41 | −1.00 / −1.22 | +2.10 / +2.00 | .002 → 0 / 0 |

Poisson fit of the truth count, multiplier per unit:

| Covariate | Novel S (81) | Relatives S (65) |
|---|---|---|
| Missed common bit | ×.61 | ×.94 |
| Missed rare bit | ×.77 | ×.75 |
| +.1 false strength | ×.83 | ×.39 |
| Doubling of peaks | ×.96 | ×.92 |
| Doubling of spectra | ×1.19 | ×.93 |

**Why more rare bits did not convert.**
- Recall moved on the wrong molecules and paid for itself with the wrong bits.
- The decoder converts a molecule once almost all its bits are present (the q^n picture of [Found bottleneck](found-bottleneck.md)).
  Moving the 41 far molecules toward that point needs about 5 or more extra rare hits each, against the 1 that the
  weighting gave.
- Novel S molecules carry only about 13 common bits, so each common bit given up is a large share of their
  scaffold vocabulary.
- rare-cal's best relatives p̂ fits the same picture: relatives start from complete common bits (0.2-0.8 misses), so
  for them the trade is mostly rare gain.

## 2. Encoder ideas (one change each on dedup-peaks)

Shared bar:
- Novel p̂ ≥ .024, about +.005, roughly 1.5 paired standard errors (.0034).
- Guardrails: relatives p̂ ≥ .044, formula top-1 ≥ .90 and valid ≥ 94%.
- Report the convertible-cell count and the novel S complete-common share as diagnostics. Compute validation token
  metrics on the tokens actually chosen.

### E1. Common-first token selection (replaces the selection key; no parameters)

- **Mechanism.**
  - Select the 64 tokens by logit p + α · logit m, with m the bit's training frequency and α = .5. Strengths stay
    p (calibrated).
  - Common bits gain about 1.2 nats over rare ones. That is the mirror of peaks-rare's shift, which was about
    log w: 2.3 for bits under 1% against 1.2 for 5-20%.
  - The tokens that drop out are the lowest-p rare tokens, which on novel S are mostly false (47 of 64 tokens are
    false).
  - Under the teacher (p = 1 for true bits) the true bits stay first, so pretraining and the fade are unchanged.
- **Local evidence.**
  - A missed common bit costs ×.61 on novel S.
  - The three moves toward rare bits lost novel p̂ in the order of their size: lift −.0018 against its parent,
    rare-cal −.0055 and peaks-rare −.0066 against the incumbent.
  - Within molecules, losing about .5-.7 common bits near the threshold cost ×.63-.91.
- **Code** (`bits.py` `tokens`, about 4 lines; register `marginal_logit = memory.marginal().clamp(1e-4, 1 - 1e-4).logit()`
  as a buffer at `load_structures`):

  ```python
  key = scores.clamp(1e-6, 1 - 1e-6).logit() + COMMON_TILT * self.marginal_logit
  indices = key.topk(TOP_BITS, dim=1).indices
  strengths = scores.gather(1, indices).unsqueeze(-1)
  values = self.embedding(indices) + self.strength(strengths.to(dtype))
  ```

  The training-step validation metrics must read the same `indices`.
- **Pre-test, no training.** Run the incumbent's `last.ckpt` with α ∈ {0, .25, .5} on a Kaggle CPU notebook, using
  `validate_checkpoint.py` with this `tokens()`.
  - Go if the novel S complete-common share is ≥ .50 and novel p̂ at α > 0 is ≥ α = 0 on the same draws.
  - If it passes, the retrain lets the decoder adapt to the new token mix.
- **Success.** The bar, with ≥ 17 convertible molecules (13 now). Relatives may lose some rare hits; hold them at
  ≥ .044.

### E2. Bit readout on the mixed molecule tokens (replaces the readout's input)

- **Mechanism.**
  - Today the per-peak readout reads each spectrum's peak-encoder tokens, takes a logsumexp per spectrum, and
    averages over spectra.
  - E2 reads the mixer's output instead: up to 128 tokens per molecule, after one attention layer across all its
    spectra. It takes one logsumexp − log n per molecule.
  - Two gains:
    - A fragment seen in one spectrum is no longer diluted by the mean over the others.
    - The readout reads the features that already carry the formula (the formula head reads their summary).
- **Local evidence.**
  - Formula-wrong novel S molecules miss 2.9 common bits against 1.1, so common bits and formula share
    information.
  - onepool showed that the per-spectrum precursor token carries less formula information than the mixer summary
    (formula top-1 .859 against .887 at epoch 1). Today's readout reads the pre-mixer tokens.
  - More spectra help on novel S (×1.19 per doubling), but the mean over spectra treats them alike.
  - Not tried: [Novel truth rate](novel-truth-rate.md) chose the pre-mixer tokens only to protect the decoder's input, with no run
    behind that choice.
- **Code** (`encoder.py` `forward`, about 3 lines):

  ```python
  logits, isomer, folds = self.predictor.logits(
      spectrum.values, spectrum.padding, torch.arange(len(spectrum), device=owners.device), prior
  )
  ```

  `isomer` and `folds` have weight 0, so their `normed[:, 0]` feature is irrelevant.
- **Risk.**
  - The bit BCE now trains the mixer that feeds the decoder; changing shared features cost about 6 molecules in
    gate-query and onepool.
  - Watch formula top-1 from epoch 1.
- **Success.** The bar, with the novel S complete-common share ≥ .45 and formula top-1 ≥ .90.

### E3. Relatives hidden from the training prior (replaces the own-structure-only mask)

- **Mechanism.**
  - In training, the kNN prior for a random half of the molecules excludes neighbours with Tanimoto ≥ .7 to the
    truth, so its 32 neighbours look like a novel molecule's.
  - Retrieval targets and validation are unchanged.
  - Where a relative already supplies a rare bit, the BCE gradient on the readout, p − y, is close to 0. So today the
    readout learns rare-bit evidence mostly from the roughly 43% of molecules without a relative.
- **How it differs from gate-e5's prior dropout.** That run replaced the prior with the marginal, and the head,
  trained to stand alone, double-counted. Here the head always sees a real prior, only a distant one, which is the
  condition novel molecules meet at inference.
- **Local evidence.**
  - Rare recall climbs with nearest similarity (.12 / .26 / .41 / .67).
  - The per-peak readout gained only +.012 novel rare recall.
  - Hits on novel S need both common and rare completeness, which today must come from the readout when no relative
    exists.
- **Code** (`memory.py` `search`, `encoder.py` `neighbour_prior`, about 8 lines):

  ```python
  hide = (torch.rand(molecules, device=owners.device) < HIDE_SHARE)[owners] if self.training else None
  # in search, per chunk, after `excluded`:
  if hide is not None:
      close = self.tanimoto(structures[start : start + SEARCH_CHUNK], owners) >= RELATIVE_CUTOFF
      values = values.masked_fill(close & hide[start : start + SEARCH_CHUNK, None], EXCLUDED_SCORE)
  ```

  Use `HIDE_SHARE = 0.5` and `RELATIVE_CUTOFF = 0.7`. `fetched_owners` keeps `excluded` only, so the retrieval
  loss still sees relatives.
- **Risk.**
  - Calibration can drift on relatives, because the readout adds evidence on top of a strong prior (the gate-e5
    pattern).
  - Focal2 showed that the decoder absorbs monotone calibration. Hold relatives at ≥ .044.
- **Success.** The bar, with novel rare recall ≥ .33 and the novel S complete-common share not below .39.

### Not proposed

- **Formula as a bit-head input:** tried as formula-bits-e5 (early iterations; fingerprint loss worse). E2 reaches
  formula information without a new input.
- **Intensity-weighted pooling or peak-noise handling:** the peak-count effect vanishes once misses are controlled
  (×.96 per doubling).
- **Further rare weighting or reserved rare budgets:** section 1.
- **The running peaks-trust run:** expect it to be level on novel p̂. Read its novel S complete-common share: a rise
  would mean the trust is suppressing misleading rare neighbour bits.

## 3. Sampling-side levers (for scoping)

| Lever | Evidence | Expected effect |
|---|---|---|
| Per-sample token sets (Gumbel-top-64 on the logits, per sample) | 13 of 27 hit novel molecules hit in 1 of 16 samples. Probe: false tokens at strength 0 lift novel S found from 16% to 42%. A sample that happens to drop false tokens or admit a missed common bit converts | Raises p̂ on borderline molecules. Inference-only probe on the incumbent: deterministic against sampled sets, same draws |
| More samples (Kaggle uses 64) | With per-molecule p̂ pooled over 9 runs, expected novel found is 10.4% at 16 samples, 14.8% at 64 and 16.7% at 256 | Found and MRR, not p̂. 180 of 217 novel molecules are never hit by any run, so the gain flattens fast |
| Split samples across fine-tunes | The union over 9 runs hits 37 novel molecules, against at most 27 for one. At 64 samples, pooled p gives 14.8% expected novel found against 12.3% for the incumbent alone | +2-3 points of novel found at a fixed budget, no training |
| Formula on small novel molecules | 11 novel S molecules with a wrong top-1 formula, p̂ .006 against .049 | At most +.0024 novel p̂ ([Novel truth rate](novel-truth-rate.md)) |

## 4. Decoder-side levers (for scoping)

| Lever | Evidence | Expected effect |
|---|---|---|
| Decoder training budget | Novel p̂ by epoch .0009 / .0095 / .0101 / .0124 / .0190, still rising steeply at the last epoch | The largest unexploited trend for novel molecules |
| Robustness to missing common bits | A missed common bit costs ×.61 on novel S, against ×.94 on relatives. Clean pretraining always shows all true bits | Train the decoder with a few true common bits dropped. This matches what the encoder delivers on novel molecules |
| Capacity for large molecules | Novel L p̂ 0 in every run. Even true bits give 12% found (probe), against 50% for novel M and 88% for novel S | Only a decoder change helps L. The encoder ideas above do not |
| False-token robustness from pretraining | The probe gives ×2.7 on novel found with false tokens removed, but a decoder pretrained with simulated false tokens ended level after fine-tuning | Low priority |
