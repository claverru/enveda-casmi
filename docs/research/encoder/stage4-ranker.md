# Stage 4: the candidate ranker as a fine-tuning stage

Design only, written 2026-11-11; nothing was run. Sources: the code at `2227ec1` plus working changes
(`inference/pipeline.py`, `inference/ranking.py`, `modeling/bits.py`, `modeling/memory.py`, `training/lightning.py`),
[timsTOF evaluation set](../evaluation/timstof-eval-set/INDEX.md), [candidate re-ranking](candidate-reranking.md),
[analogue channel](analogue-channel.md), [public notebooks](../public-notebooks.md). Tags: **[local]** measured in
this repository, **[est.]** my estimate, **[lit.]** literature as recorded in our docs or from memory, not re-read
today.

## Recommendation

- **Build stage 4, in two steps, and expect the gain from the data, not from the head.** Every local result says
  ranker capacity is not the limit: more flexible rankers gain on validation and lose on test-like class 1, because
  they are fitted on 2,000 molecules under a class-1 simulation that is wrong [local]. Stage 4's real contribution is
  10-25× more molecules and class-1 rows built from true cross-instrument pairs.
- **Step 4a (first experiment, no new architecture):** mine candidate tables for about 20k training molecules and fit
  today's scorers on them. It tells whether training-molecule rows break the capacity-against-domain trade-off.
- **Step 4b (the head):** a copy of the stage-3 bit detector (two decoder layers, about 2.1M parameters at width
  256) that reads each candidate as its on-bit tokens and cross-attends to the frozen spectrum tokens. Its score
  enters today's small listwise scorer beside the fixed features. It replaces `CandidateScorer` and `scorer.json`.
- **Stage 3 stays frozen.** The decoder, the bank and the pool search all depend on the encoder's outputs, and
  frozen weights are what makes "rerun only stage 4" true.
- **The user's over-trust view holds for the spectral and fingerprint lists**, which inherit the own-structure
  exclusion of `EmbeddingMemory.search`. It does not hold for the de novo list: the decoder was trained on those
  exact graphs. De novo features and the "none" bias are calibrated on the held-out fold-0 molecules, a few
  parameters, as today.
- **No graph tower.** The denoiser's likelihood ranks database candidates worse than the bit cosine (hit@1 .412
  against .557) [local]; it is the last thing to try.
- **Honest ceiling:** on the timsTOF set the best scorers (.825 linear, .864 for the adopted MLP 64 on the
  natural-product subset) are already close to the truth-in-any-list ceiling (about .886 overall from the group
  ceilings) [local]. Stage 4 can only show its value on
  validation class 2 (novel molecules) and on the board; recall (truth in no list for 12-18%) is a separate lever.

## Intuition and local evidence

| Evidence [local] | What it says for stage 4 |
|---|---|
| Before de-duplication: linear robust .821 on the timsTOF set; MLP 64 .726; MLP 256 × 2, cross network and two-tower .48-.63, all better on validation | A neural head trained on today's tables would be the worst of them. The data must change before the head does |
| Validation class-1 truths match at median cosine .981, test-like ones at .966; step features learn hard thresholds | Class-1 rows must come from cross-instrument pairs, with re-deposits removed |
| With re-deposits removed (`probe-ranker-architectures-dedup`) the MLP 64 leads on the 90 natural-product-like molecules (.864 against .833 linear) and fails on plasma metabolites (.616 against .815); MLP 256 × 2, two-tower and cross network lose on both (.70-.77 and .31-.49). Adopted: MLP 64 robust, `gate-scorer5` | De-duplication alone does not make capacity pay: larger rankers still lose with 2,000 molecules. More and test-like rows are the untested lever |
| `gate-scorer3` fell on class 1 because the analogue store did not hold the truth's reference as the test does | Every list and store must be simulated as the test sees it, per class |
| Class 2 on `enveda-np-examples` is .84-.86 for every ranker, ceiling .881 | Ranking headroom there is .02-.04; the rest is recall |
| Mean log p over a candidate's on-bits is the best single feature (hit@1 .446); the detector already scores "is this bit supported by the spectrum" | A per-bit, spectrum-conditioned support score over the candidate's bits is the natural learned feature |
| Frozen structure tower into the memory space failed (truth in the top 32 for 12.7%) | A bi-encoder on the frozen query is weak; a cross-encoder over a short list is the form left |
| Decoder likelihood: hit@1 .412 against .557 for the cosine, no class-2/3 signal | Do not score graphs through the denoiser without training it for the task |
| Public line: a neural spectrum-structure scorer blended at weight .25 gives +.001 to +.02; replacing the order with it scored .460 against .480 | The neural score enters as one feature of the scorer, not as the scorer |
| Priors are essential (.452 without them on the timsTOF set) | Fixed features stay; the head adds to them |

## 1. The head

**Inputs from the frozen stage-3 model**, per molecule: `ConditionedTokens.spectrum` (≤ 128 mixed peak tokens),
the bit logits, the formula head, and the 64 chosen bit tokens with their detection logits. Per candidate: its
packed 4,096-bit fingerprint (the memory for labelled structures, `fingerprint_gaps.npy` for the pool, computed
for generated ones), formula and priors.

**Candidate encoder: bits, not a graph.**

- A candidate becomes the sequence of its on-bits (about 40-90 [est.], capped at 96): the predictor's
  `embedding(bit)` plus `strength(p̂ of that bit)`. This is exactly the token form the stage-3 detector consumed.
- Two `TransformerDecoderLayer`s (self-attention among the candidate's bits, cross-attention to the spectrum
  tokens), **initialised from `predictor.detector`** and then trained; the bit embedding is shared and frozen.
- Outputs per candidate:
  - `support`: mean over on-bits of log σ of a per-token logit, a learned version of `on_bit_log_p`;
  - `readout`: a linear layer on the mean-pooled tokens.
- The missing side needs no parameters: the chosen bits the candidate lacks, weighted by p̂ · σ(detection), a
  gated `unexplained_mass`.
- Self-attention among a candidate's own bits is what a per-bit probability cannot express: whether the spectrum
  supports this combination of substructures.

**Fixed features** enter through a wide part: score = f(φ) + a · support + readout + (list z-score terms), with
φ the robust set of `ranking.FEATURES` (no `spectral_above_*`, `leader_above_*`; analogue features only if step 4a
keeps them). One learned "none" logit as today. The wide part f keeps today's adopted form (one hidden layer of
64) and no more, because the small scorer is the one that transfers; larger ones lose on test-like data.

**Parameters:** 2 layers × 1.05M = 2.1M new at width 256 (8.4M at 512), about 2.5k for the wide part.

**Graph through the denoiser layers:** deferred. One clean-graph pass over 100 candidates costs about one
diffusion step of 100 samples, 20-40 s on the T4 for the test [est.], so inference is not the obstacle. Training
is: 128 molecules × 32 candidates is 32× a stage-3 step (166 ms), about 3.4 h per epoch [est.], for a module whose
untrained likelihood is negative evidence. Try it only if 4b gains and same-fingerprint isomers remain as errors.

## 2. Training data

**Molecules.** Stage-3 training groups (structure × library), about 292k per epoch [local]. Stage 4 needs far
fewer: 20k for step 4a, 50k for 4b, chosen in this order:

1. `enveda-np-examples` outside fold 0 (191 molecules; the fold-0 59 stay in the timsTOF set);
2. every structure with a timsTOF query and a non-timsTOF reference in another library: `enveda-180` against the
   public libraries, and the GNPS ion-mobility (7,293 structures) and REFRAME-CCS (5,356) rows inside `gnps`
   against the rest. **The count is not measured; it is the first number to get**;
3. natural-product libraries (`gnps`, `riken`, COCONUT members);
4. a seeded sample of the rest, `enveda-180` capped so synthetic chemistry does not dominate.

**Lists, mined once per stage-3 checkpoint** into `data/prepared/candidates-<hash>/` as id arrays:

| List | Mining | Cost for 50k molecules [est.] |
|---|---|---|
| Fingerprint | `PoolIndex.lists` at depth 256 from the frozen model's bits (own structure excluded in the memory search, as in training), re-ranked online to 100 with the epoch's bits. Only bits, formulas and priors are read, by pool row; no SMILES | 0.15-0.2 s per molecule on the T4 [local], perhaps 0.06 s on the 3090: about 1 h GPU |
| Hard isomers | The 64 pool rows nearest to the truth by Tanimoto inside the ±10 ppm window (median 4,940 rows [local]); independent of the checkpoint, mined once | CPU popcount over the window: under 1 h |
| Spectral | Online: `memory.search` with the own structure excluded, as stage 3 does | none |
| Class-1 references | Offline per molecule: bank rows of the same structure from another library, minus re-deposits (the loose key of `probe_spectral_dedup.py`), flagged timsTOF or not. Online: `memory.scores` on those rows, merged into the spectral list | minutes |
| Fragmentation | `explained_share` for the top 100 and the hard isomers; needs SMILES decoding | about 8 ms per candidate per worker [local]: 3-4 h on 4 CPUs; 1.4 h for 20k |
| Analogues | Skipped in the first version (robust features). Later: a 20k subset with the own structure masked, kept for class-1 rows as in `gate-scorer4` | 1.1 s per molecule on 4 workers [local]: 6 h for 20k |
| De novo | Skipped for training molecules; see section 4 | 0.4 s per molecule on the 3090 [local]: 5.5 h for 50k if ever wanted |

The truth is identified by pool row and labelled id (the [database membership](database-membership.md) mapping),
not by decoding SMILES.

**Class simulation**, drawn per molecule each epoch:

| Class | Spectral list | Fingerprint list | Target |
|---|---|---|---|
| 1 | own-structure references from other libraries included, re-deposits removed; timsTOF queries against non-timsTOF references wherever they exist; the query's `timstof` input 0 as at inference | truth kept | truth |
| 2 | own structure excluded | truth kept if it survives the top 100, else the row is a "none" row (recall is .833 at depth 100 [local]) | truth or none |
| 3 | own structure excluded | truth's pool and labelled rows removed | none |

Class-1 rows with a timsTOF query and non-timsTOF references are the test condition; same-instrument rows are
kept at a lower weight. Spectra are subsampled per epoch to the test's count distribution (1-16, median 3).

## 3. The objective

- **Listwise softmax with "none"**, the loss of `fit_candidate_scorer.py`: −log softmax over the candidates and
  the none logit, the target being the truth or none.
- **Class weighting:** draw classes 1/2/3 at 40/40/20 and weight rows back to the prior .22/.325/.455. Class-3
  rows only calibrate "none", so they need fewer draws. Report the two older mixes (16/45/39, 28/20/52) as well.
- **Negatives:** the list itself (top 100 by predicted cosine, hard by construction), the 64 nearest isomers of
  the truth, and the spectral list's structures. No in-batch negatives: other molecules' candidates fall outside
  the mass window and are trivially easy.
- **Batching:** 32 molecules × up to 128 candidates × up to 96 bit tokens. About 0.1-0.2 s per step on the 3090
  [est.]; 50k molecules is about 1,560 steps, so about 5 min per epoch with the frozen encoder forward.
- No per-step logging beyond the loss; MRR@25 by class at validation.

## 4. Frozen, tuned, and over-trust

**Frozen:** encoder, memory, decoder, formula head, bit embedding. **Trained:** the two head layers, the readout
and support projections, the wide weights, the none logit. A lightly tuned encoder would shift the bits the
decoder was trained on and stale the bank, and would force stage-3 validation to be redone.

**Over-trust, with the decoder's mechanisms:**

| Mechanism in stage 3 | In stage 4 |
|---|---|
| The memory search excludes the molecule's own structure | Inherited: the kNN prior, the spectral list and the pool query are honest for classes 2 and 3 |
| The decoder consumes predicted bits (teacher faded to 0) | The head only ever sees predicted bits and strengths |
| The detection gate learns to distrust unsupported bits | The head is that detector, applied to candidate bits |
| Spectra are subsampled per molecule | Same, at the test's count distribution |

What these do not cover:

- **The bit head's spectrum term has seen the molecule.** If the truth ranks much better in training lists than
  the validation hit@1 .32 and hit@25 .74 [local], the ranker will lean on bit match and too little on priors and
  fragmentation. Step 4a measures this gap directly. If it is large: dropout on the bit-match features first; then
  the calibration below widened to the whole wide part.
- **The de novo list.** In-sample generation is as optimistic as a training loss. So the four de novo features
  and the none bias are fitted on the 2,008 held-out fold-0 rows (5-fold, as today) with the head frozen.
- **Cross-fitting is not available to a head that reads tokens:** tokens differ between checkpoints, so the head
  must be trained on the deployed checkpoint, in-sample, as the decoder is. Cross-fitting (a stage-3 run with all
  of fold 0 held out, 53.7k honest structures, about 1 h) only serves a features-only ranker and breaks "rerun
  only stage 4". Keep it as the fallback if 4a shows a large gap.

## 5. Cost

| Item | 3090 [est.] | T4, 400 molecules [est.] |
|---|---|---|
| Mining for 20k molecules (step 4a) | 20 min GPU, 1.5-2.5 h on 4 CPUs | — |
| Mining for 50k molecules (step 4b) | 1 h GPU, 4-5 h on 4 CPUs | — |
| Stage-4 training, 5 epochs | 30 min | — |
| Held-out calibration of de novo and none | seconds | — |
| Head at inference: about 52k candidates × up to 96 tokens | — | 2-5 s on top of 25.5 min |

Stage 4 adds nothing material to the Kaggle run; the 9 h limit is not in play. The pool-structure reads (229 s
cold) and the analogue search (456 s) stay the inference's CPU costs and are untouched.

## 6. Integration and validation

- `src/enveda_casmi/modeling/ranker.py`: `CandidateRanker`, a member of `MoleculeModel`, so its weights travel
  in `model.pt`. `CandidateScorer`, `scorer.json` and `scripts/tools/fit_candidate_scorer.py` are removed.
- `inference/pipeline.py`: `Candidates` keeps the `ConditionedTokens`; `predict.py` calls the ranker with the
  tokens, the candidates' bits and `candidate_table`'s features (the fragile columns deleted from `FEATURES`).
- `scripts/tools/mine_candidates.py` writes the candidate cache; `scripts/pipeline/train_ranker.py` with a
  `RankerModule` in `training/ranking.py` loads a stage-3 checkpoint, freezes it and trains the head; `export.py`
  drops the scorer file. A `ranker` config section holds epochs, learning rate and molecule count only.
- **Validation**, both every run:
  - fold-0 held-out molecules (2,008) under the three simulated classes with re-deposits removed, by class and
    weighted, with the novel subset of class 2 read separately;
  - the timsTOF set (158), by group, against `data/prepared/timstof-eval/solution.csv`.
- **Bars** (re-deposit-free tables, robust features, timsTOF set): the adopted MLP 64 (`gate-scorer5`) .864 on
  the natural-product-like 90, .616 on plasma, .759 overall; linear .833, .815, .825. The natural-product subset
  decides; plasma is a guard against collapse.

## 7. Decision points

**Smallest first experiment (step 4a), no new model code:**

1. Count cross-instrument class-1 structures in training. Under about 1,000, class 1 cannot be taught at test
   conditions and stage 4 loses its main argument.
2. Mine the tables for 20k training molecules (robust features, no de novo, no analogues).
3. Fit the linear, MLP 64 and MLP 256 × 2 robust scorers on them; score on the held-out fold-0 tables and the
   timsTOF tables.

| Reading | Decision |
|---|---|
| MLP 64 fitted on training rows beats `gate-scorer5` on the natural-product subset (> .864) and recovers plasma toward the linear .815; MLP 256 × 2 no longer loses to MLP 64 | Scale and simulation were the limit. Build 4b |
| Larger rankers still lose and plasma stays near .62 | The domain gap is not a data-size problem. Stop; keep `gate-scorer5` and work on recall |
| Training-list truth ranks far above validation's (hit@1 well over .32) and held-out scores fall below the validation-fitted scorer | In-sample over-trust is real for rankers. Use the cross-fitted fallback, features only |
| All scorers within noise of today's | Ranking is saturated on our sets; a board submission is the only finer instrument |

**Then 4b:** the head on 50k molecules. It stays only if it beats step 4a's best scorer on validation class 2
(novel subset) without losing on the timsTOF set.

**Risks:**

- **No sensitive instrument.** The timsTOF set is 158 molecules near its ceiling, and its class-2 molecules are
  well-documented standards; validation is biased toward library compounds. A real gain on obscure natural
  products may be invisible locally.
- **Chemistry shift.** Cross-instrument class-1 rows are mostly synthetic and drug-like (`enveda-180`, REFRAME),
  not natural products.
- **Checkpoint coupling.** Every new stage-3 checkpoint needs the pool search and stage 4 again (about 1.5 h
  GPU). Fragmentation and hard isomers are reusable only where the lists overlap.
- **Rank-1 damage.** The public board shows that moving rank 1 with a weaker signal loses (.359-.448 against .472
  with rank 1 locked) [local notes]. The small wide part and the support term's single weight limit this; watch
  class-1 hit@1.
- **Priors learned too strongly.** Training truths are library compounds, old and well documented; the prior
  weights could be frozen from the validation-fitted scorer if they grow.

## Literature

- **Cross-encoders for re-ranking a short list** (monoBERT-style) beat bi-encoders at equal data because query and
  candidate interact before scoring; the cost is one forward pass per candidate, affordable at 100 candidates
  [lit., memory].
- **Late interaction (ColBERT, FILIP)** keeps token-level matching with a cheap max-over-pairs score. FLARE applies
  it to peak tokens against atom nodes and reports 43.15% rank@1 on MassSpecGym mass candidates, against 26.37% for
  MVP and 15.13% for JESTR (preprint) [lit., [same-molecule retrieval research](same-molecule-retrieval-research.md)].
  This is the best outside argument that fine-grained matching beats a predicted fingerprint, and the reason a
  graph tower stays on the list.
- **JESTR** gains +5.7% to +11.4% rank@1 (by paper version) from using same-formula candidates as negatives
  [lit., [class decision signals](class-decision-signals.md)]: the hard-isomer negatives above.
- **Listwise softmax** (ListNet's top-one form) with a null option is the conditional logit already in use.
- **Stacking:** a second-level model fitted on first-level predictions made in-sample over-trusts them; the
  standard cures are out-of-fold predictions or a small held-out combiner [lit., memory]. Section 4 uses the second.

## Measured 2026-11-11: cross-instrument class-1 supply

Structures in the prepared spectra with both timsTOF and non-timsTOF spectra: **4,868** of 277,566 (GNPS
ion-mobility and REFRAME 2,516 with 9,259 timsTOF spectra; `enveda-180` 2,173 with 13,970; `enveda-np-examples` 251
with 1,524), carrying 188,131 non-timsTOF reference spectra. Above the 1,000 bar of step 4a.


## Measured 2026-11-11: training molecules as ranker data

Mining (`probe-training-lists-s3`, `probe-candidate-tables-training`): 19,688 training molecules (4,688
cross-instrument structures as timsTOF queries against other-instrument references, own rows and loose-key
re-deposits excluded; 15,000 random others), 43,988 rows (4,618 class 1), 5.06M candidates; lists 6 min, tables 20 min
after parallelising the pool decoding and fragmentation.

A ranker fitted on these training rows alone (`probe-ranker-training-only`) fails on held-out data:

| Fitted on training molecules only | validation class 2 ↑ | validation weighted ↑ | timsTOF set ↑ |
|---|---|---|---|
| linear | .145 | .136 | .363 |
| MLP 64 | .142 | .195 | .217 |

**Corrected 2026-11-12 ([4a audit](stage4-4a-audit.md)):** the collapse was mostly an artefact, not over-trust. The
training tables have no de novo candidates, so their four de novo columns were constant zero; standardised by
`std + 1e-9` with untouched initial weights, they scored every de novo candidate at about ±1e9 on validation and the
timsTOF set. With those columns dropped the linear ranker fitted on training rows reaches .387 weighted and .821 on
the timsTOF set (.844 without the bit-match features), level with validation-fitted scorers on the timsTOF set. The
MLP 64 still fails (cause not isolated). Over-trust is real but small: training molecules put the truth first by bit
cosine for .460 of class-2 rows against .363-.370 on honest rows.

## Measured 2026-11-11: cross-fitted ranker data

`ft-gate-x0` (the `ft-gate-h` recipe with all 14,839 fold-0 validation-library molecules held out; final val/mrr25
.365) gives honest predictions for 8,648 held-out molecules (`probe-heldout-lists-x0`, `probe-candidate-tables-x0`:
634 cross-instrument class-1 rows, 8,648 each of classes 2 and 3, no de novo). Added to the validation tables
(`probe-ranker-ablation-x0`):

| Ranker | fitted on | validation weighted ↑ | timsTOF set ↑ | visible test |
|---|---|---|---|---|
| linear | validation | .440 | **.862** | passes (.993) |
| linear | + 13,737 cross-fitted rows | .426 | .857 | passes (1.000) |
| MLP 64 | validation | .503 | .775 | fails (.337) |
| MLP 64 | + cross-fitted rows | .497 | .846 | fails (.463) |

No-go for cross-fitting folds 1-4 with the linear scorer: level on the timsTOF set, slightly lower on validation
(the new rows carry no de novo candidates). Honest extra data helps the MLP on the timsTOF set (+.07) but it still
fails the visible-test check, so cross-fitting matters only together with a ranker robust enough to use it.

## Built 2026-11-12: the held-out variant, queued

Step 4a's gap was large (training-molecule rankers .136-.195 weighted against .44), so the head is trained on
molecules a dedicated stage-3 run held out (the fallback of section 4), and deployed with that run. The gap later
proved mostly a constant-column artefact ([4a audit](stage4-4a-audit.md)); the variant was kept (decision
2026-11-12, 23:55) because a neural ranker on training rows still fails, and only held-out rows carry honest de novo
lists and bit tokens.

- Code copy `outputs/experiments/stage4/code` (stage-4 jobs run with it on `PYTHONPATH`; `src/` unchanged until
  measured): `modeling/ranker.py` (`CandidateRanker`: two layers started from `predictor.detector`, self-attention
  over the candidate's on-bit tokens with padding masks, cross-attention to the frozen spectrum tokens; support,
  pooled readout, a wide float32 linear part over `FEATURES`, a none logit), `inference/head.py` (`HeadRanker`),
  `Candidates` carrying the predictor and spectrum tokens, a chunked pool-bit read. `scripts/pipeline/predict.py`
  uses the head when the bundle has `ranker.pt`.
- Training (`scripts/adhoc/train_stage4.py`): re-ranks a linear scorer's top 96 (fitted on the head's training rows,
  saved with the head); listwise loss with none, class prior and board-like weights; frozen stage-3 model; 5 epochs at
  2e-4; validation on a fifth of the structures plus every `enveda-np-examples` molecule, so the timsTOF set's natural
  products are never head training rows.
- Queue `outputs/experiments/stage4/queue-stage4.sh`, after the encoder-depth runs: the depth with the best final-epoch
  novel p̂; `ft-512-x0` (`--validation.held-out 100000`, every fold-0 validation-library molecule out); the table chain
  over all of them (the pre-ranker fit on 2,048); `train-stage4-x0`; bundles `gate-x0` (linear) and `gate-x0-head`,
  each through real inference on the timsTOF set and the visible test.
- Review (reviewer, 2026-11-12) fixed: pre-ranker memory, a dense pool-bit read (about 40 GB), the wide part in bf16.
  Caveat: head training rows never have their truth's references in the bank, so class-1 inputs at test (the spike-ins)
  are outside its training; read the timsTOF groups separately.

## Measured 2026-11-13: the held-out variant fails

Run on the 5-pass GeMS warm start (`ft-512-x0`), picked on a tie in novel p̂; see the
[depth audit](depth-audit.md). Head validation (`train-stage4-x0`), MRR@25:

| Epoch | Ranker | class 1 ↑ | class 2 ↑ | class 3 ↑ | weighted ↑ | board-like ↑ |
|---|---|---|---|---|---|---|
| — | linear | .815 | .604 | .067 | .406 | .326 |
| 2 | head | .784 | .618 | .089 | .414 | .335 |
| 5 (final) | head | .706 | .602 | .089 | .391 | .310 |

Real inference, bundles `gate-x0` (linear) and `gate-x0-head`: timsTOF set .900 against .768, visible test 1.000
against .126. The head gains on classes 2 and 3 early, loses class 1 throughout, and breaks on the class-1 inputs it
never trained on (the caveat above). Verdict: the head does not ship; the linear scorer stays.
