# Analogue channel (mass-shifted analogue propagation)

Measured 2026-11-11, CPU only, no model run: fold-0 validation of `ft-gate-h` (the saved lists of
`probe-unified-list-s3-smiles` and the features of `probe-candidate-features-s3`, `configs/baseline.yaml` with
`--validation.molecules 2048`, code at `2227ec1` plus working changes). Context: [public notebooks](../public-notebooks.md),
[candidate re-ranking](candidate-reranking.md).

## Answer

- **Update 2026-11-11 evening: removed from the inference.** Inside the full candidate scorer the analogue features
  did not transfer to test-like data: on the timsTOF set the MLP scorer with them scored .806 on the natural-product
  subset against .864 without them (and the step features), and the whole set .697-.698 against .759
  ([ranker capacity against domain](../evaluation/timstof-eval-set.md#ranker-capacity-against-domain)). The search also cost
  7.6 of 25.5 min on the Kaggle T4. `src/enveda_casmi/inference/analogues.py` was deleted; the probe below stays as
  the record.

- **Recommendation: add the channel to the candidate scorer as two features, using a training-free entropy search,
  not the encoder.** The features are `analogue` = max over the top 80 analogues of similarity³ × Tanimoto(candidate,
  analogue structure), and `analogue_foreign`, the same score with analogues identical to the candidate left out.
  The references are one training spectrum per structure and polarity, read from the raw peaks.
- **Value on our data:** on the fingerprint list (1,496 molecules with the truth in the top 25), the linear scorer's
  hit@1 goes from .639 to .698 with the ten features and the database priors, and MRR within the list from .752 to
  .797. Novel molecules go from .534 to .585, and `enveda-np-examples` from .864 to .955 (44 molecules). Without
  the priors the gain is .531 → .555.
- **Cost:** 11 min for 2,008 molecules (≤ 32 spectra each) on 4 CPU processes, with no GPU. The hidden test's 400
  molecules need about 2-3 min plus building the index, which fits beside the GPU encoding on a T4 with 4 CPUs. RAM is
  about 1-2 GB.
- **The encoder embedding cannot replace it.** Each adduct of the same molecule is embedded in a different place
  (same-molecule hit@1 across adducts ≤ .046), so the embedding will not match spectra across a ±200 Da shift. The 32
  neighbours the encoder fetches already feed the predicted bits through the kNN prior, and the entropy channel still
  adds on top of them. The added information is therefore peak-level and shift-aware.
- **The analogue channel is evidence, not a candidate source.** The public line keeps it as a ranking feature;
  generating structures by editing analogues lost on the board (.451 against .472,
  [backlog](../../backlog/untried-ideas.md)).

## What the public notebooks do

Code read in `outputs/analysis/public-notebooks/`: prvsiyan's original as copied in
`beraterolelk_0-336-sota-enveda-casmi26-analog-ranker` (cells 4, 8, 9, 14, 23), and the engine files embedded in
canqiang's E006 (`ENG_FILES`: `pv.py`, "prvsiyan analog-propagation pipeline components, version of 2026-09-16",
and `casmi_engine.py`). The later .47-.49 notebooks run the same engine unchanged.

| Aspect | Public code |
|---|---|
| Peak cleaning | `_clean`: drop peaks below 0.002 × base peak, keep the 256 most intense, intensity^1, normalise to sum 1. Entropy weighting (Li et al. 2021) when the entropy S < 3: intensity^(0.25 + 0.25·S), renormalised |
| Similarity | `entropy_sim`: spectral entropy similarity, greedy merge of the two sorted peak lists at 0.01 Da |
| Shift | `entropy_sim_shift`: every reference peak is moved by (query neutral mass − reference neutral mass), and the score is the max of the direct and the shifted score. The shift is skipped when \|Δ\| < 0.001. Shifting every peak at once is equivalent to matching in neutral-loss coordinates (M − m/z), not a hybrid per-peak search |
| References | `build_rep` (prvsiyan) keeps one spectrum per structure, the one with the most peaks; three per structure did worse (.49 against .52). `casmi_engine._reps` prefers a timsTOF spectrum and then the most peaks. `build_index` adds polarity-split sets (`I["pos"]`, `I["neg"]`) |
| Mass range | `analog_sim` / `analog_search`: references within ±200 Da of the molecule's median neutral mass (±400 gave .520 against .521) |
| Query | every spectrum of the molecule; for each reference, the max over the spectra |
| Kept | `top_analogs`: top 80 structures (`N_ANALOG`; 40 gave .515; one fork uses 100) |
| Candidate score | `rank_features`: `ap` = max_a sim_a^3 · Tanimoto(f_c, f_a) (`P_SIM` 3; the notebook's CFG has 3.2: p = 1 gave .498, 3 gave .521, 4 gave .525). Also `a1` (p = 1), best Tanimoto, Tanimoto to the top analogue, sim³-weighted mean Tanimoto, top similarity, plus rank-normalised and minus-max versions. `casmi_engine._analog_feats` adds p = 6 and a polarity-matched copy (`blk_anapol`). The fingerprint is ECFP4 (4,096) ‖ ECFP6 (4,096) ‖ RDKit FP (2,048) ‖ MACCS, reduced to 6,930 bits |
| Use | features of a gradient-boosted ranker (HistGBM, then LightGBM) over a fixed pool (train plus COCONUT, ±10 ppm, median 56 candidates). Analogues never add candidates; the second engine's AFIX edits analogues into new structures separately |

Gains stated in the notebooks (their simulation: 250 natural products with their spectra removed from the library,
MRR@25 over the 56-candidate pool):

| Ranking | Class-2 MRR |
|---|---|
| random / mass error | .138 / .164 |
| analogue propagation alone | .521 (.516 on 569 obscure structures) |
| fragmentation alone / analogue + fragmentation | .259 / .545 |
| fingerprint model alone / analogue + model / all four channels in the ranker | .468 / .567 / .612 |
| soft consensus fingerprint over the analogues instead of the max | .43 |

On the board: library only .151, analogue propagation with the calibrated ranker .233 (haideptry's ladder: .205 →
.266 together with MetFrag-lite and the GBDT). The author's caveat matters for us: analogue Tanimoto rewards
near-duplicates of the analogues, so adding PubChem isomers to their pool dropped analogue-only MRR from .52 to .35.
Our candidates come from the 85.8M PubChem plus COCONUT pool, which is why the probe below measures the channel on our
own lists.

## Probe

Script `scripts/adhoc/probe_analogue_channel.py`, run `outputs/training/probe-analogue-channel-s3/` (`summary.md`,
`analogues.parquet` with the top 80 per molecule, `candidates.parquet` with the features).

- **References:** the fold-0 training rows from `fold_rows` (the held-out structures are never references), one per
  structure and polarity, 348,230 in total, timsTOF first, then most peaks.
- **Queries:** up to 32 spectra per molecule, the ones with the most peaks.
- **Matching:** the public cleaning and entropy similarity on our prepared peaks (top 100, ≤ precursor + 2), direct
  and in loss coordinates, matched one to one, ±200 Da, polarity-matched.
- **Tanimoto:** on our 4,096-bit Morgan fingerprints.
- **Scorer:** the softmax scorer of `probe_candidate_features.py`, with the same folds (5 by molecule).

### Analogues against the truth (2,008 class-2 molecules)

| Molecules | count | median top similarity | Tanimoto of top analogue ↑ | best of top 5 ↑ | best of top 80 ↑ | best of 80 ≥ .7 ↑ |
|---|---|---|---|---|---|---|
| all | 2,008 | .748 | .388 | .497 | .609 | .419 |
| novel (nearest training Tanimoto < .7) | 924 | .727 | .241 | .321 | .428 | .000 |
| not novel | 1,084 | .761 | .514 | .647 | .764 | .777 |

### Re-ranking the fingerprint list (truth in the top 25: 1,496 molecules)

| Single feature | re-ranking hit@1 ↑ | class 2 against class 3 AUC ↑ |
|---|---|---|
| cosine (list order) | .431 | .569 |
| `analogue` (self kept, the public score) | .392 | .530 |
| `analogue_foreign` (self dropped) | .437 | .533 |
| `analogue_linear_foreign` (similarity¹) | .445 | .554 |

| Linear scorer features | hit@1 ↑ | MRR in list ↑ | hit@1 novel (532) ↑ | hit@1 `enveda-np-examples` (44) ↑ |
|---|---|---|---|---|
| ten features | .531 | .661 | .359 | .568 |
| ten + analogue set | .555 | .684 | .397 | .682 |
| ten + priors (COCONUT, log10 CID) | .639 | .752 | .534 | .864 |
| ten + priors + `analogue` only | .646 | .758 | .538 | .886 |
| ten + priors + analogue set, self kept | .664 | .773 | .558 | .932 |
| ten + priors + analogue set, self dropped | .683 | .787 | .573 | .932 |
| ten + priors + both analogue sets | **.698** | **.797** | **.585** | **.955** |

- The analogue set holds five features (max sim³ × Tanimoto, max sim × Tanimoto, best Tanimoto, sim³-weighted mean
  Tanimoto, Tanimoto to the top analogue). The `foreign` copy drops analogues whose fingerprint equals the candidate's.
- Self-kept and self-dropped carry different information. A candidate that is itself a well-matching library
  structure is never the class-2 truth, the same signal as `spectral_neighbour_tanimoto`, while its relatives point to
  the truth. At test this reverses for class 1, which the unified scorer sees through its class-1 rows.
- The gain holds on novel molecules (+.051), where no analogue reaches Tanimoto .7. Partial relatives (best .43)
  still help.
- The channel does not separate class 2 from class 3 (AUC ≤ .557); it is a ranking signal only.
- **Many-to-many matching is wrong.** A first run without one-to-one matching let one peak match several peaks, so
  similarities saturated at 1 (median top similarity 1.000), the top analogue's Tanimoto fell to .235 and the
  combined gain to .688. One-to-one matching, as in the public greedy merge, is required.
- **Validity caveats:**
  - Our fold split is random by structure, so validation truths keep their relatives in the library. Hidden class-2
    molecules (no public spectra) may have fewer close relatives; the novel subset is the conservative read.
  - The two scorer folds (molecule) and the list ordering are as in [candidate re-ranking](candidate-reranking.md);
    no merged-list or class-mix MRR is measured here.

## Design for our pipeline

### Plug-in

- `inference/ranking.py`: `MoleculeInputs` gains the analogue structures' bits and similarities.
  `candidate_table` adds `analogue` and `analogue_foreign` (or both five-feature sets if the refit agrees) for every
  candidate, from spectral, fingerprint and de novo lists alike. The bits come from the labelled fingerprints the
  memory already holds (`memory.fingerprints`), so no new structure store is needed.
- `CandidateScorer` is refitted with the new feature names (`scripts/tools/`), on the unified rows with all three
  classes, so the self-kept feature learns its class-1 sign.
- The bank's embeddings are not used: the memory has owners and embeddings, but no peaks.

### References and index

- **References:** one spectrum per (structure, polarity) from every usable `train.parquet` row, not only fold 0
  (363,797 spectra, 29.6M peaks before the floor; 69% timsTOF). Build them at inference from `train.parquet`, as the
  public notebooks rebuild their training half, so no competition data is redistributed.
- **Index:** two bin-sorted peak stores at 0.01 Da, m/z and neutral loss (M − m/z), with the owner, the cleaned
  weight and w·ln w. A query peak gathers the contiguous range of bins b − 1 … b + 1, keeps references inside
  ±200 Da and of the same polarity, matches one to one, and sums f(a, b) = (a+b) ln(a+b) − a ln a − b ln b over the
  matched pairs.
  - This sum equals 1 − (2 S_AB − S_A − S_B)/ln 4 exactly for one-to-one matches of two normalised spectra, so only
    matched pairs cost anything.
  - In float32 the index is about 1 GB, built once in seconds to a minute.

### Efficiency (hidden test: 400 molecules, 2.54M spectra, T4 plus 4 CPUs)

- The probe ran 0.17 s per query spectrum per process. 400 molecules at about 8 spectra each is about 3,200 spectra,
  so about 2-3 min on 4 processes; the earlier many-to-many version was 5× faster, so one-to-one deduplication is the
  cost. The search runs in a CPU pool and can overlap the GPU encoding.
- If more speed is needed, deduplicate only on references whose rough sum clears a threshold. Numba is not in our
  environment, and the Kaggle image's numba would need a pin.

### Encoder embedding instead of entropy

- **Shift across masses:** the embedding sees the precursor m/z. Across adducts of the same molecule (a pure mass
  shift with identical structure) it finds the molecule first ≤ 4.6% of the time
  ([same-molecule probe](same-molecule-and-conditions.md)), so it will not align spectra that differ by a
  substituent.
- **Neighbours already used:** its 32 fetched neighbours already shape the predicted bits through the kNN prior,
  and the entropy channel adds on top of features computed from those bits.
- **What could change this:** a loss-coordinate (precursor-relative) embedding trained for shift-invariant
  analogue retrieval. That would be a new training objective, not a drop-in, and the entropy search is cheap enough
  that it is not needed.

## Other pieces the public pipelines have and we lack

Our scorer already has COCONUT and lowest-CID priors and a MetFrag-like explained share
(`inference/ranking.py` `FEATURES`). Still missing, ranked by expected value:

1. **Documentation prior** `ln(1 + PubChem substances) + ln(1 + PubMed articles)`, plus NP-membership and
   spectral-depositor bonuses. On their ladder it was part of .373 → .386, and the PubChem promotion gate keys on it.
   Our lowest-CID proxy gave .531 → .614 hit@1 offline; the full counts should add more on PubChem-sized pools. It is
   being rebuilt now (CID-SID, CID-PMID; `outputs/analysis/database-membership/documentation.py`).
2. **Rank-1 policy:** lock the library leader when the match is ≥ .9 and let other evidence fill ranks 2-25. Moving
   rank 1 with weaker signals cost .472 → .359 to .448 on their board, and our fusion dilutes class 1 .884 → .752.
   The conditional logit can learn it; check its class-1 hit@1 on the unified rows before adding a rule.
3. **Nonlinear ranker:** LightGBM over 31 features, several seeds and class weightings, against our linear
   conditional logit. Their features include interactions (library × fingerprint-rank agreement, `xfeat` in
   `pv.rank_features`). Expected small to medium; it is cheap to test on the saved candidate tables.
4. **Forward-model same-formula ordering** (ICEBERG, GLACIER): about +.02 on their ladder (.366 → .373, plus the
   ICEBERG fallback inside .410 → .440). Our explained share is the training-free stand-in.
5. **Shifted library match for other adducts of the same molecule** (`search_shift_rows`, precursor-m/z difference
   within ±10 ppm) and a bank over every row: about 4% of class 1 ([public notebooks](../public-notebooks.md)). The
   analogue index above serves both if references keep every adduct within the ±10 ppm window.
6. **External-library rank-1 overlay** (MassBank, extlib): +.003 to +.009 on the board.
