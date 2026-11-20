# Public gap ranking, 2026-11-16

What separates submission 15 (.389) from the top public notebooks (.492-.494), keeping only gaps that could move
the board by about .02 or more. Research only: Kaggle CLI listing and pulls (10 new notebooks in
`outputs/analysis/public-notebooks-2026-11-16/`), the earlier pulls, our code and docs. Nothing run, trained or
submitted. Tags: **[board]** public LB as a notebook or our submissions report it (one molecule ≈ .004);
**[second-hand]** quoted inside a notebook and not checkable; **[local]** our docs; **[est.]** my arithmetic. Builds
on the [channel audit](2026-11-15-channel-audit.md), [class-2 board gap](2026-11-16-class2-board-gap.md),
[gap to the top](2026-11-15-gap-to-top.md) and [public notebooks](../public-notebooks.md).

## Ranked gaps (≥ .02 potential)

Board gain = class-2 weight .45 × class-2 MRR change, less any class-1 loss. The hidden class 2 is taken as about 80%
COCONUT, with board truths as pool rows ([board gap](2026-11-16-class2-board-gap.md#2-which-local-set-matches-the-boards-class-2)).

| # | Gap | Class, share, MRR change | Board ↑ [est.] | Evidence | Cost | In 17? |
|---|---|---|---|---|---|---|
| 1 | **Spectrum-grounded isomer evidence in the final order, with no priors in the ranker.** Analogue propagation, multi-family fingerprint agreement and the tuned fragment share scored for every top-25 and same-formula member, fitted on pool-row truths. The prior stays outside the ranker. | Class 2 (45%). It goes after the 35 points of pool-row COCONUT MRR lost to same-formula isomers inside the top 25. Recovering a quarter to a half is +9 to +17 points. | **+.03 to +.06** (low end if it only matches the scorer stage) | Their ladder: analogue + MetFrag-lite + GBDT .205 → .266 [board]; FPNet .266 → .30-.34 [board]. Both moved class 2 by +.13 to +.30 MRR on a weak base. In their 56-candidate NP simulation: fingerprint alone .468, analogue alone .521, all four channels .612 [second-hand]. Ours: 77% of the pool-row loss happens in the union logit [local]. The union has no analogue, fragment-share or interaction inputs, and its same-formula members are unscored. Our analogue features add +.059 hit@1 with priors but only +.024 without [local]. | 2-3 days CPU: extend the [GBDT ranker](../../validation/runs/class2-ranking/gbdt-class2-ranker.md) features to the union; the kernel needs the analogue store and fragment enumeration for members | no |
| 2 | **The class-1 identity measure behind the leader lock and labelled competitors.** They gate on library entropy similarity (`lib_max` ≥ .9 over all 2.54M rows, direct + shifted); we gate on encoder kNN cosine ≥ .90. | Class 2 in the matched regime: 21.8% of undocumented class-2 rows, at .453 against .682 open [local]. Lifting them to about .60 is +3 points of class 2. In the open regime, a labelled spectral-list structure is the top competitor in 46-69% of beaten rows [local]; removing every labelled competitor gives about .63 against .57 [local], +6 points before class-1 losses. | **+.01 to +.03** | No public step isolates it. Our encoder is trained to embed spectra near structurally related ones, so a cosine ≥ .9 can be an analogue; entropy ≥ .9 between different structures is rarer [est.]. 26% of class-1 lists sit in our open regime [local], which forces the open scorer to keep labelled matches high. | Hours to check on saved tables if the boosted build's own-structure shifted entropy column covers the spectral list; 1 day to ship | check only |
| — | Everything else found | ≤ .01 each | — | below | — | — |

**Below the bar** (knob-level or measured small):

- Test-set network rerank: LAM 0 / .15 / .25 / .35 / .50 gives .487 / .487 / .488 / .492 / .484 [board]. The curve is
  non-monotonic, ±1 molecule, so it is a public-board fit.
- External-library overlay: +.003 to +.009 [board].
- Rank-1 judge M5: .489 → .494 [board], with its taus fitted with probe submissions. Ours is already in 17.
- Rank-2 inserts, documentation-prior weights, InChIKey-14 dedup, mass prior, fragment-check margins: each ≤ .005
  [board].
- Recall for COCONUT truths: cutting our candidates to their labelled ∪ COCONUT pool is worth only +1.1 to +2.3
  points of class 2 [local].

## The single difference behind .72 against .43

**No single mechanism is proven. The best-supported one is gap 1: how same-formula natural-product isomers are
ordered at the last stage.**

They order them with spectrum- and library-grounded evidence, learned without priors: GBDTs over the 31
`pv.rank_features` (library, analogue propagation, FPNet f·z forms, fragment share, interactions), fitted on
simulation rows with the truth's spectra withheld. Class-1 simulation rows are weighted .30-.60 against class-2 rows
at .40-.70 (`fit_pv_rankers`, `RANK.W_A` in E006). The documentation prior enters only afterwards, as `+.15·pop`,
and is worth about +.014 board in all [board].

Our final union order reads the scorer score, GLACIER and MIST statistics, and ChEBI/PubChemLite/annotation and
prior terms. Submission 17 moves weight off the priors, but the pre-ranker (+1.14 per log substance) and the scorer
still carry them. Same-formula members have no candidate-level evidence beyond GLACIER and MIST.

Why this is the best-supported reading:

- The counterfactual shows that our class-2 order leans on priors that board truths lack: .727 → .571 [local].
- Their whole stack moves only +.014 board on priors [board], so their ordering cannot depend on them.
- The competitors that beat our truths are same-formula COCONUT or labelled isomers that are present in their pool
  too [local].

What does not fit, and the evidence missing to decide:

1. **Their own NP simulation reads .612** [second-hand], below the .72 the board implies. Either the board's class 2 is
   easier than `enveda-np-examples` (relatives in the library or the test, documented vendor standards), or the
   later channels (PubChem tier, forward models, neural scorer) add about 10 points. *Missing:* our pool-row set
   scored by a public-style analogue-propagation score alone and by an all-channel prior-free GBDT, on the same
   ~56-candidate labelled ∪ COCONUT cut, to compare with .521 and .612.
2. **Our pool-row level (.57) is still 14 points above our board level (.43)**, and this gap is unexplained.
   Validation has few timsTOF spectra, while the board's class 2 is all timsTOF. *Missing:* a timsTOF-only pool-row
   slice. If it reads near .43, the gap is instrument shift in our encoder bits, not ranking machinery, and gap 1
   is smaller than stated.
3. *Missing on the board:* whether hidden class-2 truths are documented. The pool-row refit moving the board
   (submission 17 against 16) is the first direct read: a gain of +.007 or more supports pool-row truths.

## Notebooks pulled 2026-11-16

`kaggle kernels list --competition … --sort-by scoreDescending` (no score column; scores are what titles and
markdown claim). Every new top notebook is the alexchilton .488 network line or the heliosli .494 line.

| Notebook | Claimed LB | What is new against what we had |
|---|---|---|
| heliosli/casmi26-0-494-new-public-dataset | .494 | unchanged since this morning's pull (same hash); M5 judge ([public notebooks](../public-notebooks.md#heliosli-494-new-public-dataset-read-2026-11-16)) |
| heetp0/notebook0b6a5a21c6 | .492 (title) | lam035 line plus two rank-1 rules: library-flag leader promotion (leader with no spectral-library depositor, rank 2 with one, both ≤ rank 3) and NP promotion (rank 2 in the NP table, leader not, score margin .048, `lib_max` < .80); LOTUS dataset attached; no board deltas |
| mathleteutd/casmi26-0-492-test-set-network-rerank | .492 | lam035 with the LAM sweep above; a learned re-ranker fitted on Enveda-180 molecules absent from the library went .27 → .38 offline and **.08-.17 on the board** [board]: with no library hits in training it learned to distrust the list |
| rogersjohnson/casmi26-l4-lam035 (= p5-placebo = huangkx666/enveda-p2s-lam035, identical files) | .492 | alexchilton .488 with N-1c LAM .25 → .35 |
| alexchilton/casmi26-0-492-what-moved-the-board-59-arms (= adityaraj0612 exp308, identical) | .492 | same code; 168-submission table: 4 of 59 one-knob arms gained > .002, largest +.006; retrained FPNets lost .013-.024 on 7 swaps; neural weight pushed too far lost up to .047 [board] |
| adityaraj0612/casmi26-exp309-groundtruth-network-apex | .493+ (title, no score shown) | network on all adducts, neighbour weight 1/rank^1.35, LAM .38, external overlay re-run after the network |
| subsh2004/casmi26-imperial-gold-network-synergy-lb-0-492 | .492 | lam035 plus a logistic re-ranker on 400 rehearsal molecules (.267 → .358, no board score) |
| ozertuu/casmi26-apex-gold-486 | .488 | V21-V31 ladder: RR8 isomer reranker α 1.0 .466, α .5 .487, network .488 [board] |

## Class-2 mechanisms against ours

| Mechanism | Public form, board effect | Ours (file) | In 17 |
|---|---|---|---|
| Labelled candidates without a strong library match | No demotion. GBDTs weight class-1 simulation rows .30-.60 against class-2 rows. RR3 FREEZE keeps training structures in their slots because its isomer model scores them .34 sd low; RR3 + FRIGID .477 → .489 with private data [board, no split]. | Spectral list in the union, `in_spectral` and `spectral_cosine` judge flags (`challenge.py`); spectral rank 1 never challenged | on |
| Same-formula COCONUT isomers | GBDT over library, analogue, FPNet and fragment features; GLACIER/ICEBERG released weights in same-formula groups (+.007 to +.025 [board]) | union logit over top 25 + same-formula members (`forward_rerank.py`, `formula_pool.py`), fine-tuned GLACIER, MIST | on |
| Fingerprint models | three FPNet families, 6,930 bits, six z / rank / minus-max forms (+.04 to +.07 [board] on the .266 base) | encoder bits with kNN prior (`retrieval.py`, `ranking.py`); MIST cosine in the union | on |
| Analogue propagation | `ap` = max sim³·Tanimoto over ≤ 200 references within ±200 Da, plus 13 related forms | 10 features in the open-regime scorer (`analogues.py`, `ranking.py`); not in the union | scorer only |
| Fragment checks | MetFrag-lite share in the GBDT; fragment-check leader moves .472 → .477 [board, margins fitted] | `explained` feature; tuned share in `boosted.py` (not shipped) | partial |
| Candidate pools | labelled ∪ COCONUT (31-56 in the window) plus a PubChem tier gated at `lib_max` < .9 | one pool, 85.8M rows, pre-ranker top 100 | on |
| Priors | `+.15·pop` after the ranker; NP and depositor bonuses (+.004 to +.010 [board]) | inside pre-ranker, scorer and union; union weights refitted negative in 17 | on |
| Fusion and leader rules | `lib_max` ≥ .9 lock; RRF w_top .25 / w_mid .75; M5 swap | encoder cosine ≥ .90 keeps scorer order; union logit; rank-1 judge | on |
| External libraries | rank-1 overlay at cosine ≥ .80 (+.003 to +.009 [board]) | none | off |
| Test-set network | N-1c, +.001 to +.005 [board, fitted] | none | off |

## For submission 17

Neither gap fits into 17 within a few hours. Gap 2's check runs on saved tables in hours (CPU, 4 threads). It is
the only one that could reach 17 if it reads clearly, and it would need a kernel change to compute entropy for the
spectral list. Gap 1 is the next build after 17: the GBDT ranker extended to the union and its members, judged on
pool-row rows. Mathleteutd's loss of about .32 to .41 on the board is the warning: a ranker fitted on library-less rows learns to
distrust the list, so keep the matched regime and class-1 union rows in every fit.
