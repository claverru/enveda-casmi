# Edit-aware neighbours

CPU probe, 2026-11-15, code revision `10a24e2` plus working changes. Question: can the formula difference between a
query and its training neighbours (the composition of the edit, e.g. +O, +CH2, +C6H10O5) let a neighbour-vote model
add the groups its neighbourhood lacks, which the [fingerprint-gap review](../review/2026-11-15-fingerprint-gaps.md#verdict)
found to be most novel radius-1 misses? Probe and outputs: `outputs/experiments/edit-neighbours/` (`build.py`,
`train.py VARIANT`, `evaluate.py`, `run.sh`; `probe.csv`, `validation.csv`; run from the repository root).

## Verdict

**No go: the formula delta does not name the missing group.** With the same neighbours, adding the per-neighbour
delta moves novel radius-1 recall of bits absent from the ten nearest training structures (share 0) by −.01 to +.05,
far below the +.10 bar, and no blend reaches the ≥ .77 novel radius-1 bar (best realistic .735 against .742 for the
66k mean alone). Even with oracle neighbours (true structure Tanimoto) the delta model recalls .04-.07 of share-0
radius-1 bits and ranks them worse (median rank 378-513) than today's spectral predictors (188-299): the edit's
composition says how many atoms of which element changed, not where they attach or which radius-1 environment they
form. What the delta does buy is a re-weighting of bits some neighbours already carry (oracle share ≤ .3 band +.02 to +.03 over
the query formula alone, +.06 to +.11 over neighbours alone), and that gain disappears with realistic neighbours.
Task 2 (the GPU design replacing `EmbeddingMemory.prior`) is not justified and was not written.

## Setup

- **Training pairs.** 80,000 queries drawn from the 242,422 joint-annotation training structures (seed 20261115);
  for each, the 64 nearest other training structures by Morgan-4096 Tanimoto, excluding the query's `metric_key`
  (no stereo or tautomer twins, as test molecules have none). Half the batches use the ten nearest below Tanimoto .7
  so the model sees novel-like neighbourhoods (64% of queries already have nearest < .7).
- **Model** (`train.py`, torch, CPU bf16, 8 epochs, batch 512, AdamW 1e-3 one-cycle, about 2.5 min a variant). Per
  neighbour: linear embedding of its 4,096 bits + rank embedding, optionally + query-formula MLP and + delta MLP (12
  element/DBE/mass-delta values as x/4, tanh x, x = 0); a residual MLP; softmax attention over the ten; logits = MLP of
  the pooled state + per-bit weight × attention-weighted neighbour vote + per-bit offset. BCE over all bits.
  Variants: `neighbours` (bits and rank only), `formula` (+ query formula), `delta` (+ query formula + per-neighbour
  formula delta). `vote` is the unweighted share of the ten neighbours, no training.
- **Neighbour sources at evaluation**, all from the 242k training structures: *oracle*, the ten nearest by true
  Tanimoto; *real*, the ten nearest by cosine to the predicted fingerprint (probe: the 66k-MIST plus encoder mean;
  validation: the joint-novo encoder output). Real neighbours share 41% of the oracle ten on the probe. The encoder's
  own spectral kNN neighbours are not stored; the encoder's output itself is the kNN-prior baseline (its spectrum head
  moves bit recall by −.003 to +.001, [peak-substructure supervision](peak-substructure-supervision.md)).
- **Evaluation.** Probe: the 140 validation-300 [M+H]+ molecules of the review (77 novel, true formula,
  `truebits.parquet` radii). Validation: the 1,860 structures of the 2,016-molecule set
  (`joint-novo/encoder-outputs.npz`, 943 novel by nearest training Tanimoto < .7), radii from `bit_radii`, blended with
  the encoder only (no true-formula MIST on disk for them). Share bins: fraction of the oracle ten carrying the bit, as
  in the review but over all environment frequencies. Recall of true bits in the top 64.

## Results

Novel molecules, top-64 recall ↑ (false bits a molecule ↓):

| Probe (77 novel) | r1 | r2 | r1 share 0 | r1 share ≤ .3 | r2 share 0 | false bits ↓ |
|---|---|---|---|---|---|---|
| Mean 66k (today) | .742 | .416 | .271 | .551 | .059 | 34.4 |
| Encoder alone (kNN prior) | .654 | .338 | .084 | .471 | .035 | 37.5 |
| Vote, oracle | .854 | .694 | .000 | .662 | .000 | 27.7 |
| Neighbours, oracle | .817 | .565 | .047 | .555 | .000 | 30.6 |
| Formula, oracle | .833 | .573 | .028 | .636 | .004 | 30.0 |
| Delta, oracle | .841 | .590 | .037 | .665 | .004 | 29.7 |
| Vote, real | .614 | .376 | .131 | .364 | .028 | 38.0 |
| Neighbours, real | .641 | .355 | .187 | .397 | .016 | 37.8 |
| Formula, real | .638 | .353 | .159 | .434 | .020 | 37.8 |
| Delta, real | .629 | .359 | .178 | .397 | .024 | 37.9 |
| Mean 66k + .25 delta, real | .734 | .421 | .290 | .540 | .055 | 34.4 |
| Mean 66k + .25 neighbours, real | .735 | .420 | .280 | .548 | .055 | 34.4 |
| Mean 66k + .5 delta, oracle | .861 | .565 | .243 | .699 | .043 | 29.6 |

| Validation (943 novel) | r1 | r2 | r1 share 0 | r1 share ≤ .3 | r2 share 0 | false bits ↓ |
|---|---|---|---|---|---|---|
| Encoder (today, kNN prior) | .644 | .326 | .222 | .394 | .072 | 38.9 |
| Vote, oracle | .835 | .643 | .000 | .575 | .000 | 30.4 |
| Neighbours, oracle | .814 | .531 | .019 | .561 | .002 | 32.5 |
| Formula, oracle | .826 | .534 | .052 | .603 | .009 | 32.2 |
| Delta, oracle | .833 | .543 | .070 | .625 | .008 | 31.9 |
| Neighbours, real | .569 | .284 | .070 | .290 | .018 | 41.5 |
| Formula, real | .584 | .293 | .092 | .320 | .022 | 40.9 |
| Delta, real | .586 | .293 | .101 | .326 | .024 | 40.8 |
| Encoder + .25 delta, real | .647 | .331 | .208 | .390 | .068 | 38.7 |
| Encoder + .25 neighbours, real | .641 | .327 | .204 | .382 | .066 | 38.9 |

Full tables with relatives, radius 0, λ = .5 and radius 0-1 precision: `probe.csv`, `validation.csv`.

Novel share-0 radius-1 bits (probe 107, validation 1,291), rank among the 4,096 bits ↓:

| | Probe median rank | Probe recall@256 | Validation median rank | Validation recall@256 |
|---|---|---|---|---|
| Today (mean 66k / encoder) | 188 | .542 | 299 | .469 |
| Neighbours, oracle | 390 | .318 | 693 | .255 |
| Delta, oracle | 378 | .393 | 513 | .317 |
| Delta, real | 349 | .439 | 579 | .330 |

## Against the bar

| Bar | Needed | Measured (probe / validation) |
|---|---|---|
| Novel r1 share 0, delta − no-delta, real neighbours | ≥ +.10 | −.009 / +.031 |
| Blended novel r1 | ≥ .77 | .734 (mean 66k + .25 delta) / .647 (encoder + .25 delta, against .644) |

## What it rules out

- A formula-delta-conditioned kNN prior as a replacement for `EmbeddingMemory.prior`: the oracle upper bound on the
  missing-group bins is −.01 to +.05 over the same neighbours without the delta, and the spectral predictors already
  rank those bits higher than any neighbour model can.
- Retrieval by predicted fingerprint as a second neighbour source: real neighbours are worse than the predictor that
  found them (novel r1 .57-.64 against .64-.74), the two-hop loss the [pool memory study](pool-memory-retrieval.md)
  measured.
- The share-0 misses need evidence of where the edit sits (peak and neutral-loss shifts against the neighbour's
  spectrum, or the decoder-sample posterior of the review's lever 3), not its composition. A spectrum-shift term was
  not probed here: with the oracle bound this low for the composition alone, it would have to carry the whole gain.
