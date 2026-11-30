# Fragment-grounded candidate scorer (2026-11-13, closed)

The graph-free first experiment of the
[closing-the-gap proposal](../../research/review/2026-11-13-closing-the-gap.md#4-first-experiment): does learning the
candidate-conditioned evidence (which peaks a candidate's fragments explain, and how) pay on novel class-2 molecules,
before a graph tower is built?

**Outcome:** as a feature of the gated scorer it gained +.037 [+.017, +.058] on 359 board class-2 rows, between the
stop bar (+.015) and the go bar (+.04). Stopped by the user before the timsTOF and visible-test checks, in favour of
the end-to-end [rank-loss screen](rank-loss-screen.md); not integrated. Candidate-specific fragment evidence carries
signal the current features miss and can become an input of an end-to-end ranker. Simulated isomer families add
nothing.

## Setup

| Item | Setting |
|---|---|
| Fragments | [`fragments.py`](../../../src/enveda_casmi/inference/fragments.py) `fragment_table`: one- and two-bond cuts, each fragment mass keeping its least-cut origin: number of cuts, ring, aromatic and multiple-bond cuts, C-C, C-heteroatom and heteroatom pair cuts, share of heavy atoms |
| Match features, per candidate and peak (15) | `match_features`: matched, intact, one cut, two cuts, hydrogen shift and its size, the cut traits, heavy-atom share, number of matching fragments, adduct carrier. Match at max(10 ppm, 5 mDa), −2 to +2 hydrogens, proton or adduct carrier; the cheapest match (fewest cuts, then smallest hydrogen shift) describes the peak. No mass error enters |
| Peak features, per molecule and peak (8) | root intensity, intensity rank, m/z over precursor, collision energy and its missing flag, polarity, spectrum index, adducted |
| Tokens | Up to 4 spectra per molecule (seeded draw), 32 strongest peaks each, 128 tokens |
| Model | Linear embedding of the 23 inputs, a candidate token, two transformer layers (width 128, 4 heads), linear readout of the candidate token; listwise softmax over a molecule's candidates |
| Training molecules | 20,000 (structure × library) of the fold-0 training rows with a test adduct within 10 ppm, seeded draw, half `enveda-180` and half the other libraries (19,487 structures); the last 512 of a seeded permutation held out as a check. The proposal's `probe-candidate-tables-training` molecules were not used: only 10,491 have a test adduct within 10 ppm, 81% from `enveda-180` |
| Negatives | Mined once, independent of the encoder: per structure the 16 nearest same-formula isomers by Tanimoto among pool rows within ±10 ppm of the true mass and labelled structures, 10 random same-formula pool rows, 5 other-formula rows of the window |
| Structure form | Labelled structures are read through their stored graphs, as pool rows are, so truth and negatives share one decoding path; the pool holds no labelled structure |
| Spectrum-blind control | The same model trained and scored on the match features of each candidate against the next molecule's peaks |
| Seed | 20261101 (`configs/baseline.yaml`) for the draws, the mining and the training |

| Step | Script | Run |
|---|---|---|
| Negatives | [`mine_isomer_negatives.py`](../../../scripts/adhoc/mine_isomer_negatives.py) | `probe-isomer-negatives-20k` |
| Tokens | [`probe_fragment_tokens.py`](../../../scripts/adhoc/probe_fragment_tokens.py) | `probe-fragment-tokens-training-20k`, `probe-fragment-tokens-validation-512-b3` |
| Training and the score alone | [`probe_fragment_scorer.py`](../../../scripts/adhoc/probe_fragment_scorer.py) | `probe-fragment-scorer`, `probe-fragment-scorer-blind` |
| Feature of the gated scorer | [`probe_fragment_scorer_gate.py`](../../../scripts/adhoc/probe_fragment_scorer_gate.py) | `probe-fragment-scorer-gate` |

Decision rule, fixed before the run, on the board class-2 rows (novel, undocumented truth) of
`probe-analogue-tables-512-b3`: **go** if (a) the score alone reaches MRR@25 ≥ .34 inside the fingerprint lists
(cosine .342, `explained` .254), or (b) as one feature of the gated scorer, 5-fold by structure, class 2 on board
rows gains +.04 paired with the interval above 0, and the timsTOF set and the visible test do not drop; **stop** if
(a) < .30 and (b) < +.015.

## Results

`probe-fragment-scorer-gate`, 5-fold by structure on `probe-analogue-tables-512-b3`: with the fragment score as a
feature the gated scorer goes from board-like .372 to .387, board class 2 .480 → .517; paired on 359 board class-2
rows +.037 [+.017, +.058]. The timsTOF set and the visible test were not checked.

### Simulated isomer families

Trained on the 20k real molecules plus 60k simulated pool families (`pool-isomers-60k` from `simulated-fragments-1m`,
tokens `probe-fragment-tokens-simulated-60k` from `probe_fragment_tokens.py --simulated`, sources mixed per batch):

| Training | Score alone, board class-2 MRR@25 ↑ | Gated scorer board-like ↑ | Board class 2 ↑ | Paired on 359 rows ↑ |
|---|---|---|---|---|
| Real 20k (`fragment-scorer-real`, rerun) | .355 | .372 → .388 | .480 → .517 | +.038 [+.018, +.059] |
| Real 20k + simulated 60k (`fragment-scorer-real-simulated`) | .357 | .372 → .387 | .480 → .518 | +.038 [+.020, +.057] |

The fragment-simulator spectra carry no isomer signal the real families lack. The miner (`mine_pool_isomers.py`) and
the `--simulated` tokens remain for a more realistic simulator ([forward models](../../research/encoder/forward-models/INDEX.md)).
