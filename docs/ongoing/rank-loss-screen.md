# Rank-loss encoder screen

Started 2026-11-13. Question: does training the encoder to rank the true structure above its same-formula isomers
make it separate close spectra? Nothing in the encoder's losses rewards that today: the fingerprint loss is satisfied
by bits isomers share, the formula loss cannot see isomers, and the retrieval loss softens its targets by Tanimoto and
only sees library molecules. This screen adds a listwise rank loss over mined isomers to an encoder-only screen
(stage 2), with the ranker cross-attending to the encoder's spectrum tokens, so the rank gradient reaches the encoder.

## Setup

| Item | Setting |
|---|---|
| Base | Encoder-only screen as `encoder-screen-512-gems-3p`: `pre-512-gems-3p-cool/encoder.pt`, 4e-4, 2,048 validation molecules, 5 epochs, the two-per-batch sampler |
| Candidates | `outputs/training/rank-candidates-20k` (`scripts/adhoc/build_rank_candidates.py`): the truth and about 31 negatives per structure from `probe-isomer-negatives-20k` (19.5k training structures) and `rank-negatives-validation-2048` (1,860 validation structures, `mine_isomer_negatives.py --split validation`); 16 nearest same-formula isomers by Tanimoto, 10 random isomers, 5 other-formula rows of the mass window; every candidate, the truth included, parsed from SMILES the same way (canonical tautomer, `graph_of`, Morgan fingerprint) so none carries its source |
| Ranker | `CandidateRanker` (code copy `outputs/experiments/rank-loss/code`, `modeling/ranker.py`): atom, cycle, fragment and neighbour features, two `GraphLayer`s at width 256 cross-attending to the molecule's spectrum tokens, readout of pooled atoms and globals |
| Loss | Listwise softmax with the truth first (`chosen_nll`), up to 16 molecules with candidates per batch, weight `rank_weight` |
| Baseline | `encoder-screen-512-gems-3p` (no rank loss), its final checkpoint validated once through the code copy for `fingerprint_rr`; no separate control run |
| Metrics | Per validation molecule with candidates: the truth's reciprocal rank among its candidates by the ranker (`val/rank_rr`) and by the cosine of the predicted fingerprint to each candidate's fingerprint (`val/fingerprint_rr`), all, relative and novel; the usual screen metrics |

## Decision

- **Encoder learned to separate isomers:** `fingerprint_rr` (the encoder alone, no ranker) rises against the baseline on
  novel molecules, with true mass and formula top-1 not lower.
- **Ranker worth attaching:** `rank_rr` above `fingerprint_rr` on novel molecules.

## Runs

- **Baseline** (`rank-baseline-encoder-screen-512-gems-3p`, `validate_rank_baseline.py`): the predicted fingerprint's
  cosine puts the truth at reciprocal rank .518 among its candidates (novel .393, relative .633); true mass .502
  reproduces the screen's final epoch.
- **`encoder-screen-512-gems-3p-rank-loss`** (rank weight .02, log(1 + CE), 16 molecules a step): out of GPU memory at
  step 1,970 of epoch 0 (24.2 GB, the ranker's pair tensors on large molecules). Before that the ranker barely
  learned: training cross-entropy 3.40 at the start, 3.14-3.30 from step 250 to 1,750, against 3.43 for a uniform
  pick among 32. A from-scratch two-layer graph ranker on spectrum tokens does not pick up which atoms explain which
  peaks in one epoch. Stopped there; the encoder objective is being redesigned
  ([encoder identity objective](../research/encoder/encoder-identity-objective.md), in progress).
