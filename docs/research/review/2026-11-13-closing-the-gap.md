# Closing the gap, 2026-11-13: a fragment-grounded candidate scorer

An independent proposal for the one change that moves class 2 most, after submission 5 (`gate-512-b3-gated-full`,
public .329) against the best public notebook (.488) and the top team (.540). Read-only on docs, code and saved
tables, plus two CPU probes on saved candidate tables; nothing trained, nothing submitted. Code revision `2227ec1`
plus working changes. Context: [gap to the top](2026-11-12-gap-to-top.md),
[failure analysis](2026-11-12-failure-analysis.md), [ranking levers](../encoder/analogue-channel.md#two-regime-scorer-with-analogue-features-2026-11-12),
[stage-4 ranker](../encoder/stage4-ranker.md). Tags: **[local]** measured here, **[est.]** my estimate, **[lit.]**
literature as recorded in our docs.

## Verdict

- **Diagnosis.** Class 2 is an isomer-ranking problem (a median list is 135 candidates, 121 with the truth's
  formula), and every learned parameter we have answers it without looking at the candidate: the encoder predicts
  a fingerprint from the spectrum alone, and candidates are then compared with that one prediction. The only
  candidate-conditioned evidence is `explained`, a training-free share of intensity matched by one- and two-bond
  cuts. Even in that form it puts the truth first about as often as the fingerprint and is almost uncorrelated
  with it ([evidence](#1-diagnosis)). The public line's extra channels (forward models, fragment check, neural
  spectrum-structure scorer) are all candidate-conditioned.
- **Proposal.** Train one model that reads the spectra **and** the candidate's graph and scores "did this structure
  produce these peaks", with exact-mass fragment matches computed outside the network and handed to it as the
  peak-to-atom wiring. Train it on every labelled molecule against same-formula pool isomers. It replaces the
  bit-match feature family, `explained` and the MLP of the open regime; the fingerprint keeps one job, building the
  shortlist.
- **Expected gain [est.]:** class-2 board rows .42 → .52-.58 locally, which is +.045 to +.07 at a class-2 share of
  .45; plan on **+.03 to +.05 on the board (.36-.38)** after the shrink seen between local and board gains, and up to
  .40 with the deeper shortlist and de novo re-ranking it unlocks. That is the largest single step I can find and it
  is a quarter to a third of the gap to .488, not most of it: their score is the sum of about fifteen steps, and
  nothing on disk supports one change worth +.16.
- **First experiment:** the same model without the graph tower (fragment descriptors only), trained on 20k training
  molecules and read on the board class-2 rows. About one day of code, 1-2 h of CPU, no GPU needed
  ([first experiment](#4-first-experiment)).

## 1. Diagnosis

### Class 2 is isomer ranking inside the fingerprint's blind spot

Board class-2 rows (novel, undocumented truth) of `probe-failure-analysis-512-leak-fixed-rel-bw10`, 334 rows, truth
listed in 281 [local]:

| Per row, mean | value |
|---|---|
| Candidates (median) | 135 |
| Candidates with the truth's formula (median) | 121 |
| Candidates scored above the truth | 8.7 |
| of those, same formula | 7.9 |
| of those, with a **lower** fingerprint cosine than the truth | 4.6 |
| of those, with a lower explained share than the truth | 2.9 |

- Formula is solved (top-1 formula right for 95% of these rows with epoch metrics); 91% of what outranks the truth
  is an isomer.
- Half of the candidates above the truth match the predicted fingerprint worse than the truth does. They win on
  priors and list rank, because nothing else in the table speaks about the candidate's structure against the peaks.
- Class-2 MRR follows the predicted bits: .23 in the lowest quartile of bit recall (.39), .56 in the highest (.79),
  73 rows. The bits come largely from the kNN prior, which is weakest exactly on novel molecules (bit recall .59
  on board rows against .76, [gap to the top](2026-11-12-gap-to-top.md#ranked-levers)).

### The candidate-conditioned channel is strong and independent even untrained

Board class-2 rows of `probe-analogue-tables-512-b3` (submission 5's tables), 359 rows, truth in the fingerprint
list for 294, ranks inside the fingerprint list, ties counted against the truth [local]:

| Single channel | truth first ↑ | MRR@25 ↑ | median truth rank ↓ |
|---|---|---|---|
| pre-ranker order (`fingerprint_reciprocal`) | 87 | .354 | 4 |
| predicted-fingerprint `cosine` | 89 | .342 | 4 |
| `on_bit_log_p` | 78 | .326 | 4 |
| `explained` (two-bond cuts, no training) | 56 (90 with ties) | .254 | 7 |
| `analogue_strong` | 79 | .313 | 5 |
| `analogue_weighted` | 67 | .263 | 10 |
| `articles` | 1 | .003 | 100 |

| Combination | truth first ↑ | MRR@25 ↑ |
|---|---|---|
| cosine and explained, sum of log ranks, nothing fitted | 100 | .389 |
| cosine, explained and analogue, sum of log ranks | 101 | .388 |
| truth first by cosine or explained (oracle choice) | 120 | — |
| best of the three per row (oracle) | 132 | .482 |

Spearman correlation of the truth's rank between channels: cosine against explained **.23**, cosine against
analogue .56, explained against analogue .17.

- The analogue channel shares the fingerprint's source (library neighbours), so it adds little to it (.56).
- The explained share is nearly independent of both, and a fit-free rank sum with the cosine already gives +.047
  MRR over the cosine. It is a scalar that discards which peaks matched, their intensity, how many and which bonds
  broke, and the hydrogen shifts ([`fragments.py`](../../../src/enveda_casmi/inference/fragments.py)). All the
  learning we have done went into the other channel.
- Documentation is no help on these rows (`articles` puts the truth first once), so priors cannot be what ranks the
  hidden class 2 unless it is documented, and the board-like match says it is not.

### Why this is the structural difference to the public line

- Their class-2 evidence beyond the fingerprint: ICEBERG and GLACIER predicted spectra on same-formula groups, a
  fragment check, a neural spectrum-structure scorer ([public notebooks](../public-notebooks.md)). Each reads the
  candidate. Ours: one scalar.
- Our neural rankers failed for a different reason: an MLP over 45 hand features of 2,000 validation molecules
  learns the simulation (class-1 cosine levels, mass error, list shapes) and the gain shrinks to a sixth on the
  board (+.054 local, +.009). More capacity over the same features is not the lever; a new evidence source trained
  on 270k molecules is.
- The stage-4 design chose candidate bits over a graph because the denoiser's likelihood ranks worse than the
  cosine (hit@1 .41 against .56). That model was never trained to discriminate and has no access to exact fragment
  masses; it is not evidence against a graph reader trained for the task.

## 2. Proposal: fragment-grounded candidate scorer

### What it is

One network, `s(spectra, candidate graph) → scalar`, comparable across the candidates of one molecule.

| Part | Form |
|---|---|
| Candidate encoder | Graph network over the candidate's atoms and bonds (`GraphLayer` blocks, 4 layers, width 256), giving one embedding per atom. No fingerprint, no priors, no list features |
| Fragment matcher (no parameters) | `fragments.py` extended to keep, for each fragment, its atom mask and the cut bonds. A peak is matched when a fragment mass with −2 to +2 hydrogens and the proton or the adduct carrier is within max(10 ppm, 5 mDa), as today |
| Evidence tokens | One per peak, matched or not: square-root intensity, m/z over precursor, collision energy, adduct, plus, for up to four cheapest matches, the mean atom embedding over the fragment, the embeddings of the atoms at each cut bond, the number of cuts, the hydrogen shift, and a ring-cut flag. Unmatched peaks carry a learned "no fragment" vector. One candidate token (mean of atoms) |
| Reader | Two transformer layers over the ≤ 128 evidence tokens of the molecule's spectra and the candidate token; the score is a linear readout of the candidate token |

About 4M parameters [est.]. The network never sees a mass error, a list rank or a database prior.

### What it replaces

| Today | After |
|---|---|
| `cosine`, `bernoulli`, `on_bit_log_p`, `unexplained_mass`, `tanimoto_top_bits` and their gap features | removed from the scorer; the predicted fingerprint only builds the shortlist and contributes `fingerprint_reciprocal` |
| `explained`, `explained_gap` | removed; the evidence score is their learned form |
| MLP 64 of the open regime | removed; open regime is linear over the evidence score, its gap to the row's best, list memberships and ranks, priors and the "none" logit |
| Queued bit cross-attention head of stage 4b | superseded: same slot, graph and fragments instead of bits |
| Forward-model lever (ICEBERG, GLACIER weights) | not needed: same information, our own training, no licence or NIST question |

The matched regime (best spectral cosine ≥ .90, today's linear scorer) is untouched, so class 1 and the visible
test keep their safety.

### Training

| Item | Choice |
|---|---|
| Molecules | Every labelled structure with a graph in the fine-tune training folds; fold 0 held out as today. Spectra subsampled per step to the test's count (1-16, median 3) and adducts. Libraries weighted so `enveda-180` (synthetic, timsTOF) is at most half |
| Truth | Read through its pool row where it has one (82% of labelled structures have a PubChem entry, [pool round trip](2026-11-12-gap-to-top.md#truth-as-a-pool-row)), so truth and negatives share one decoding path |
| Negatives, 47 per molecule, mined once on CPU | 24 nearest to the truth by Tanimoto among same-formula pool rows in the ±10 ppm window; 16 random same-formula rows; 7 other-formula rows in the window. Labelled structures that are isomers are included as negatives. No in-batch negatives (other masses are trivially easy) |
| Objective | Listwise softmax over the 48 candidates, target the truth. No "none" option here; the class decision stays in the final scorer |
| Independence from the encoder | Inputs are prepared peaks and graphs, negatives come from the truth, not from the encoder's lists. So no in-sample over-trust path from stage 3, no re-mining per checkpoint, and no dependence on the mined-table mismatch of the [stage-4a audit](../encoder/stage4-4a-audit.md) |

The final scorer is refitted on validation tables as today, with the evidence score as one cross-fitted-by-design
feature (the scorer was not trained on fold 0).

### Ranking at test time

1. Lists as today: spectral, pre-ranked fingerprint (depth 100 first; 250 and 1,000 once the score can rank them),
   de novo.
2. Every candidate with a graph is fragmented and scored against the molecule's spectra. Graphless rows (5% of
   truths: formal charges, over 80 atoms) keep a "no evidence" flag.
3. Two-regime scorer: matched regime unchanged; open regime linear over the reduced feature set above.

### Classes

| Class | Effect |
|---|---|
| 1 | Unchanged above the gate. Below it (cross-instrument references at cosine < .90), the reference's structure gets independent support |
| 2 | The target: isomers above a listed truth are .35 of class-2 MRR. A score that ranks inside 1,000 candidates also makes the deeper shortlist pay (truths outside the top 100 are .16 of class-2 MRR and gave nothing at depth 250 because they ranked low) |
| 3 | Generated structures are scored on the same footing as database rows, the first evidence feature that is not zero by construction for them. Addresses de novo truths under database isomers (.049 board-like lost). The class 2 against 3 decision itself is not solved by this |

### Why it should generalise to unseen structures

- Structure enters only as local atom environments and as which bonds must break to give a matched mass. Nothing
  indexes a molecule or a scaffold, and there is no neighbour lookup, so there is no library prior to lose on novel
  molecules, which is where the fingerprint fails.
- Exact-mass matching is done by enumeration, not learned. A 10 ppm match is what the instrument gives for free and
  what a network approximates badly; the network learns only which matches are chemically plausible and how much
  intensity they deserve.
- Hard negatives are the test's competitors: same formula, nearest by Tanimoto.
- Literature [lit.]: on MassSpecGym formula candidates, peak-to-atom alignment (FLARE) reports 22.7% rank@1 against
  9.6% for MIST's fingerprint route and 11.9% for JESTR's whole-molecule embedding; ICEBERG 29% against 20% on a
  natural-product retrieval set; JESTR gains +5.7 to +11.4 points from isomer negatives
  ([sources](../encoder/same-molecule-retrieval-research.md#what-raised-exact-structure-rank1-in-the-literature)).
  The methods that rank isomers are the ones grounded in fragments. FLARE is a preprint.

### What could make it fail

| Risk | Sign | Guard |
|---|---|---|
| **Library-membership shortcut:** truths are library compounds, negatives are pool rows; the graph alone may tell them apart | A spectrum-blind copy (peaks swapped between molecules of the batch) ranks above chance | Report the blind score with every run; truth through the pool path; labelled and COCONUT isomers among the negatives; if still above chance, subtract the blind score |
| **Mass-error shortcut:** validation truths sit at .26 ppm, test-like ones at .6-2.1 | — | The network gets matches, never errors |
| **Ring systems:** two cuts cannot open two rings; polycyclic natural products explain few peaks (truth share .525 against .417 for others) | Gain concentrated in acyclic and glycosidic rows | Unmatched peaks stay as tokens with their neutral loss; a third cut restricted to ring bonds if the first experiment shows the pattern |
| **Regio-isomers with identical fragment sets** (18 of 20 timsTOF-set failures are bile acid, isoflavone and anthraquinone regio-isomers) | No gain on those rows | Only intensities can separate them; this is the ceiling, shared by the forward models |
| **Chemistry shift:** two thirds of training molecules are synthetic | Validation gain on `gnps` and `riken` rows below `enveda-180` rows | Library weighting; read natural-product rows separately |
| **Rank-1 damage in class 1** | timsTOF set or visible test drops | Matched regime untouched; the decision rule of [ranking levers](../encoder/analogue-channel.md#two-regime-scorer-with-analogue-features-2026-11-12) |
| **CPU cost of fragmenting** | — | Section 5; cached per structure |

## 3. Expected gain

| Step | Reasoning | Class-2 board rows ↑ | Board [est.] |
|---|---|---|---|
| Today | gated scorer | about .42 (linear recipe on submission 4's tables) | .329 |
| Evidence score in the open regime | The untrained scalar already matches the fingerprint's truth-first count with ties and adds +.047 MRR by rank sum; the literature ratio of fragment-grounded to fingerprint ranking on isomers is 1.5-2.4×. I take truth first on 42-48% of rows against 30% | .52-.58 | +.045 to +.07 at class-2 share .45 locally; **+.03 to +.05** planned |
| Shortlist depth 250-1,000 | 53 of 334 board truths are outside the top 100 (.16 of class-2 MRR); recoverable only once something ranks them | +.02 to +.04 | +.01 to +.02 |
| De novo candidates on the same footing | .049 board-like is lost to database isomers above a generated truth | — | ≤ +.01 |

- Local gains have reached the board at between a sixth (MLP on hand features) and in full (board weighting,
  +.022 local, +.020 board). A feature trained on other molecules and not selected on validation should sit near the
  second; the planned figure assumes about two thirds.
- **Total: .36-.40.** The remaining .09-.13 to .488 is what their other channels and second engine add; I found no
  local evidence for a single change of that size.

## 4. First experiment

**Learned peak explanation without the graph tower.** It tests the one uncertain claim, that learning the
candidate-conditioned channel pays on novel molecules, at a fraction of the cost.

| Item | Setting |
|---|---|
| Tokens | Per peak: square-root intensity, m/z over precursor, energy, matched flag, least cuts, hydrogen shift, cut-bond types (ring, aromatic, C-C, C-heteroatom), fragment share of heavy atoms. No atom embeddings |
| Model | Two transformer layers, width 128, over the peak tokens; listwise softmax |
| Training rows | 20,000 training molecules (the selection of `probe-candidate-tables-training`), truth plus 31 negatives mined as in section 2 |
| Evaluation | (a) score alone inside the fingerprint lists of the board class-2 rows of `probe-analogue-tables-512-b3`, against cosine .342 and `explained` .254; (b) as one feature of the gated scorer, 5-fold by structure, board-like against .372; (c) timsTOF set and visible test from the `probe-eval-tables-512-b3-levers-*` tables; (d) the spectrum-blind control |
| Go | (a) ≥ .34, or (b) class 2 on board rows +.04 paired with the interval above 0, and (c) no drop |
| Stop | (a) < .30 and (b) < +.015 |

Cost [est.]: fragmenting 640k training and 36k evaluation candidates at about 12 ms each is 2.3 CPU-hours, 35 min
on 4 threads at nice 19; training about 1 h on CPU or 10 min on the 3090 when it is free; one day of code
(`fragments.py` returning matches, a mining probe, the small model).

## 5. Cost of the full version

| Stage | Cost [est.] |
|---|---|
| Negative mining (popcount in the mass window, once) | under 1 h CPU, as estimated for the stage-4 hard isomers |
| Fragment matches for 150k molecules × 48 candidates | 24 CPU-hours: 6 h on 4 local threads, or shards on Kaggle CPU notebooks; cached per structure and reused across epochs and checkpoints |
| Training on the 3090 | 32 molecules × 48 graphs per step, about .2 s; 16 min per epoch, 10 epochs about 3 h; under 8 GB |
| Kaggle T4 inference, 400 molecules | Fragmenting at depth 250: 5 min on 4 CPUs (depth 1,000: 20 min); network under 2 min. Today's run is 25.7 min of 9 h |
| Bundle | One checkpoint of about 16 MB; no new external data or weights, so no licence question |

## 6. Full version with class 1 inside the scorer

Added 2026-11-13 at the user's request: the full version ranks class 1 itself instead of leaving it to the gate at
spectral cosine .90. Sections 2 to 5 describe the scorer on its own inputs; this section changes three things.

### What changes

| Part | Sections 2-5 | With class 1 inside |
|---|---|---|
| Reference evidence | none; the matched regime keeps today's linear scorer | Each candidate with bank spectra carries reference tokens: for up to two of its references, the similarity to each query spectrum, same adduct or not, timsTOF reference or not, and the candidate's margin over the best reference of any other structure. Candidates without references carry a learned "no reference" token |
| Class condition in training | truth never has a reference | Each training molecule is drawn into a class-1 condition (its own references visible) or a class-2/3 condition (its own structure removed from the bank, as `EmbeddingMemory.search` already does). Negatives keep their references in both |
| Spectrum side | raw peaks, own small reader | The scorer reads the encoder's peak tokens and the reference similarity is the encoder's own cosine, so the ranking loss trains the encoder together with the bit, formula and retrieval losses of stage 3 |
| Regimes | gate, two scorers | One scorer; the gate becomes a check, not a component |

### How it is built

1. **Graph tower on frozen inputs** (sections 2-5, after a go from the first experiment). Nothing else moves, so its
   gain is read cleanly.
2. **Reference tokens and class conditions with the encoder frozen.** Reference similarities come from the existing
   bank embeddings (`memory.scores`), precomputed once. This step decides whether one scorer can replace the gate:
   it is cheap, and it is where the safety sets are read first.
3. **Shared encoder.** The candidate reader moves onto `ConditionedTokens.spectrum` and the ranking loss becomes a
   term of the stage-3 fine-tune. Reference spectra of the listed candidates are encoded live (two per candidate
   with references), so gradients reach both sides and no stale bank is ranked against; the bank refresh stays as it
   is for the kNN prior.

Class-condition details that decide whether the class-1 half is honest:

- **Query and reference never share an acquisition.** Class-1 rows take the query from one library and the
  references from the others, with re-deposits removed by the loose key of `probe_spectral_dedup.py`. Where a
  structure has timsTOF and non-timsTOF spectra (4,868 structures,
  [stage-4 ranker](../encoder/stage4-ranker.md#measured-2026-11-11-cross-instrument-class-1-supply)), the timsTOF
  spectra are the query and the query's timsTOF input is off, as at inference. Those rows get the larger weight,
  because validation truths match at cosine .981 and test-like ones at .966.
- **Draw rate:** class-1 condition for about a third of the molecules that have a usable reference pair, class-2/3
  for the rest. Class 3 needs no separate condition here: with the truth absent there is no listwise target, so the
  "none" option and the de novo calibration stay in a few weights fitted on held-out rows, as today.
- **False leaders are in the lists.** In the class-2/3 condition the spectral list's structures are negatives with
  their real reference similarity (median .70 to .74 for a false leader on board rows), so the scorer sees that a
  high reference similarity can lose. This is what the gate cannot learn.

### Safety checks

| Check | Bar | Why |
|---|---|---|
| Visible test, real inference | 1.000, and every top-1 equal to submission 5's | Rank-1 damage on class 1 is how every non-linear ranker has failed here (.06 to .50) |
| timsTOF set, real inference | ≥ .919 overall; spike-ins ≥ .933, `enveda-np-examples` ≥ .896 | Cross-instrument class 1 and natural products move in opposite directions under a lock or an MLP |
| Board class-1 rows, 5-fold | ≥ .816 | The gated scorer's class 1 |
| Reference-similarity response | A candidate's score never falls when only its reference similarity rises, on the evaluation tables | A direct test of the failure the gate protects against |
| Stage-3 gates after step 3 | novel p̂, bit recall and formula top-1 of the fine-tune not below the same run without the ranking term | The encoder also feeds the decoder and the bank |
| Spectrum-blind control | at chance | As in section 2 |

The visible test is not electron-corrected, so it is read on the corrected copy as well. If step 2 fails the first
two rows, the gate stays as a backstop over the one scorer and step 3 is judged with it in place; the gate is
removed only when the ungated scorer passes.

### What could go wrong that the gated version avoids

- **In-sample over-trust of references.** With the encoder trained on the same molecules, reference similarity is
  inflated in training. The cross-library pairing above is the guard; the sign is a class-1 gain on validation with
  a loss on the timsTOF set.
- **Encoder drift.** A ranking term can pull the embedding towards same-molecule identity and away from the
  Tanimoto-ranked neighbours the kNN prior needs. The stage-3 gates catch it; a low weight on the term and the
  class-2/3 condition for most molecules limit it.
- **Coupling.** The scorer is no longer independent of the checkpoint: each fine-tune carries its own scorer, and
  the fragment cache is the only part reused.

### Cost [est.]

| Step | Cost |
|---|---|
| 1, graph tower | Section 5 |
| 2, reference tokens, frozen encoder | Reference pairs and similarities for 150k molecules from the bank: under 1 h GPU. Training as section 5 plus the reference tokens, about 3-4 h. Real inference on the two safety sets: minutes |
| 3, shared encoder | One stage-3 fine-tune with the ranking term. Per molecule the encoder also reads about 16 reference spectra beside 3 to 8 query spectra, and the reader 48 candidates, so expect 2-3× a plain fine-tune of the same length, and a bundle refresh plus the stage-3 validation after it |
| Kaggle T4 | Unchanged: the bank similarities are already computed for the spectral list; live reference encoding adds at most 400 × 50 spectra |

## Reproduce

The two probes are read-only Polars passes over saved tables (seconds, under 1 GB), run inline and not kept as
scripts:

- failure-analysis table: `outputs/training/probe-failure-analysis-512-leak-fixed-rel-bw10/{scores,outcomes}.parquet`,
  rows with `board` and class 2; candidates with the truth's formula counted as equal `formula_density` within a row;
- channel table: `outputs/training/probe-analogue-tables-512-b3/tables.parquet`, class 2 with `novel` and not
  `documented`, candidates with `in_fingerprint` > 0, ranks per row with ties resolved against the truth
  (`rank('max')`).
