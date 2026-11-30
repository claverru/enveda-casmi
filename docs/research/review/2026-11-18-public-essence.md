# What the public line does in essence, 2026-11-18

Why the public notebooks sit at .487-.488 and we at .431 after porting many of their pieces. Read-only: notebook
sources in `outputs/analysis/` and our docs; nothing run. Tags: **[code]** read in a notebook's source,
**[reported]** a number its authors state (not checked), **[local]** our docs, **[inference]** my reasoning.
Notebooks: *E006* = `public-notebooks/canqiang_casmi26-e006-…`, *analog-ranker* =
`public-notebooks/beraterolelk_0-336-…`, *59-arms* = `public-notebooks-2026-11-16/alexchilton_casmi26-0-492-…`,
*replay* = `public-notebooks-2026-11-15/prvsiyan_what-the-library-has-not-heard`. Earlier reviews:
[public notebooks](../public-notebooks.md), [channel audit](2026-11-15-channel-audit.md),
[public gap ranking](2026-11-16-public-gap-ranking.md), [calibration](../evaluation/local-board-calibration.md).

## Verdict

The gap is not a missing channel. We own a version of nearly every piece they have. Three things differ in kind,
ranked by the board they plausibly explain [inference]:

1. **They rank by agreement of independent witnesses; we rank by one reading.** About .03-.05.
2. **They learn only what a simulation can identify and measure the rest on the board; we fit everything on
   validation rows.** About .02-.03, and it is why our ranker work reads zero.
3. **They conserve the list and amend it; we regenerate it.** About .01-.03, and most of our losses (18, 22, 23).

Part of their .488 is not a method at all: it is selection on the 124 public molecules
([what is not a difference](#what-is-not-a-difference)). The sizes are judgement, not measurement, and they
overlap; they describe a class-2 deficit of about .09-.10, of which our de novo list wins back .03-.05 to leave
the net .057 [inference].

**Why the ports failed, in one sentence:** we carried their *features* into our scorer, behind our fingerprint
cut, fitted on our validation rows, and left behind what made them work: a list the fingerprint does not gate, a
fit that excludes what simulation cannot identify, board-set weights, and a frozen list to amend.

## 1. Independent witnesses against one reading

**Theirs.** The learned fingerprint is one witness among several; it gates nothing in the main pool.

- Every structure of the mass window is scored, with no learned cut: `pool_window`, then `rank_features` over
  library entropy, shifted entropy, analogue propagation, fingerprint `f·z` and fragment share, as within-list
  rank, z and minus-max forms [code, E006 `compute_channels`, `rank_features`]. The library and analogue columns
  compare raw peaks at test time, with no model in between.
- Inside an engine these columns are combined by fitted boosted trees, as in our scorer (`fit_rankers`,
  `fit_pv_rankers`), but on simulation rows without provenance columns ([difference 2](#2-learned-against-measured)).
- The analogue witness is a maximum over single library spectra (`sim³ × Tanimoto`), not a consensus; the
  consensus form read .43 against .52 [reported, analog-ranker]. With no matching analogue it is near zero and
  the other columns decide [inference].
- Across engines and overlays nothing is fitted: two engines by different authors fused by rank (`fuse2`) [code,
  E006]; neural scorers enter by rank at `w_top` .25 / `w_mid` .75 [code, 59-arms `leader_safe_order`].
- The largest clean step of their climb is a fusion of two authors' lists, +.029, then +.007 and +.010 for a
  second list and the forward-model union. The other large step, +.030, is a whole-notebook switch. After .433
  no step exceeds +.006 [reported, 59-arms climb table].
- Rank 1 is mostly gated by agreement: the fragment check needs a fragment margin, 70% of energies, a neural
  margin, engine support and no forward-model veto at once [code, 59-arms `decision`]; a PubChem proposal leads
  when it is a fingerprint outlier and documented (`S > 6` and `pop ≥ 5`). Exceptions on one signal: `rel > 250`
  in the same rule, the external-library overlay at cosine ≥ .80, and the neural term at `w_top` .25 [code].
- A better single witness does not help them: seven swaps to fingerprint nets retrained to better offline
  numbers lost .007-.024 each [reported, 59-arms arms tables].

**Ours.** One learned fingerprint (encoder bits, kNN prior, MIST, fused) decides the pool cut from about 2,400
to 100, the base score, the de novo conditioning, most scorer inputs and the union [local,
[one-model ranker](../encoder/one-model-ranker-design.md#what-it-replaces)]. Its failures follow distance from the
library, not isomer closeness [local, [ranker ideas](2026-11-17-ranker-ideas.md#diagnosis)]. When it
misreads, every stage inherits the misreading and none can dissent. "One encoder" is our rule; theirs is the
opposite.

**What it explains.**

- **Refits give zero:** sub 19 = sub 21 = .431; subs 2, 11, 13, 17 between −.011 and +.003. A refit re-weights the
  same reading [inference].
- **Only new witnesses moved our board:** fine-tuned GLACIER +.035 (forward direction; truth first for GLACIER
  51%, fingerprint 38%, either 61% [local]), the de novo list +.017, MIST blended at the source +.022.
- **Ported witnesses read flat:** analogue features, tuned fragment share, shifted library similarity and
  analogue settings entered as columns of a scorer fitted where the fingerprint is strongest (validation truths
  are library molecules), so they got small weights and no vote [local,
  [GBDT ranker](../../validation/runs/class2-ranking/gbdt-class2-ranker.md), [analogue variants](../../validation/runs/class2-ranking/analogue-variants.md)].
  Four heads over the same inputs tied [local].

**In principle:** gain comes from another witness with different errors and its own vote, not from a better
reader of the evidence we have.

## 2. Learned against measured

**Theirs.** They split quantities in two.

- *Learned on simulation:* only within-list spectrum evidence, 25-31 features, shallow boosted trees
  (`min_samples_leaf` 80). Provenance and NP-likeness are excluded on purpose: "in the Class-2 simulation the
  answer is always a training-library structure, so those columns leak" (.94 against an honest .55) [code; numbers reported,
  analog-ranker feature module and ranker section].
- *Measured on the board:* everything a simulation cannot identify. The class weight is solved from two board
  readings (.42-.43, not the .16 share) and called "the single most leveraged constant"; the board model
  `f₁c₁ + f₂·recall·c₂` predicted .247 against .245 [reported, analog-ranker]. Prior weights (`+.25·pop`, `pop ≥ 5`),
  gates and fusion weights are hand scalars, each kept on a board read [code, E006; 59-arms: 168 submissions by
  one author].
- A local replay "may judge a change" only after it reproduces the board's order of known layers and a known
  board failure [code, replay markdown]. Their offline panels misled them as ours do (+.012 offline, −.001 board) [reported].

**Ours.** Priors, memberships, the regime gate, the union and the class mix are fitted inside rankers on
validation rows whose truths are library molecules, and changes are accepted on local deltas. The quantity those
rows cannot identify, how much a hidden truth looks like a library molecule, is exactly what the fits absorb.

**What it explains.**

- **Memberships** +.011 local, +.001 board. **Sub 17** −.011: the pool-row world was a second local guess at the
  same unidentifiable quantity, wrong in the other direction. It does not show priors belong inside the fit.
- **The one refit that transferred** (3 → 4, +.020) changed the row weighting toward the board, our form of
  their class weight.
- **Local class 2 at .73 against about .43 on the board** (derived at sub 15, .389; not re-derived at .431), and every refit false positive (+.009 to +.054
  locally) [local, calibration].
- **Failed ports judged locally:** the leader lock, rank-1 judge, listwise ranker and analogue variants were
  closed on tables that cannot rank submissions 16-19; the judge "learns the pool-row prior correction" [local,
  [rank-1 challenge](../../validation/runs/class2-ranking/rank1-challenge.md)].

**In principle:** keep out of every fit what validation cannot identify (prior strength, class mix, rank-1
trust) and set each as one scalar with one clean submission.

## 3. Conserve against regenerate

**Theirs.** The base is frozen and pinned by hash; each later layer is an overlay with a jurisdiction: ranks
2-25 (`w_top` .25, `w_mid` .75), same-formula groups, lists with library match under .87-.9, PubChem at slots
2, 4, 6. Layers are audited by "rank 1 changed" counts and `assert_monotone` [code, E006 final audit; 59-arms
`leader_safe_order`, layer audit]. Changing anything inside the base loses [reported]: model swaps −.007 to −.024, neural
weight on rank 1 above .25 −.020 to −.047, a learned isomer reranker −.021 (59-arms tables).

**Ours.** Each submission regenerates every list from a swapped model and often a refitted stack. Sub 19 changes
about 14% of ranks on the 332 set (30 better, 17 worse) for a net of about three public molecules [local,
calibration]. The same re-roll gave sub 18 −.036, sub 22 −.014, sub 23 −.008 against their parents.

**What it explains.** Our swings of ±.02-.04 per model swap, in both directions, and why a ported rank-1 rule
does little: the [leader lock](../../validation/runs/class2-ranking/gbdt-class2-ranker.md) (.564 → .562) protects a leader inside one
run, not the best submitted list across versions.

**In principle:** a new model enters first as a voter on the best submitted list (ranks 2-25, rank 1 only where
it agrees with a second witness), so its downside is bounded; it replaces the base only after that read. Our
board gains did come from new models, so this limits losses and does not replace model work.

## What is not a difference

- **Candidate universe and recall.** Their small labelled ∪ COCONUT pool looks decisive (adding PubChem to it:
  .52 → .35, and .73 → .38 with the fingerprint model [reported, analog-ranker]). That reads as measured with no prior and
  no shortlist, so every PubChem isomer competes as an equal [inference]. Ours has both, which is the same tiering done
  softly: cutting to their pool gives +1.1 to +2.3 points locally and COCONUT-first lost .014 on the board (sub 6).
  The warning applies only if we remove the priors from the cut ([below](#the-one-model-ranker)).
- **The documentation prior.** Both have it; hidden truths carry it (sub 17). Only who sets its weight differs.
- **Rank-1 thresholds, analogue settings, ranker family or capacity.** Closed locally and on their board (59
  one-knob arms: 4 gained more than .002, 33 fell) [code, 59-arms].
- **Fingerprint or forward-model quality.** Ours are probably at least as good [inference]; their better fingerprints lost.
- **Class-1 lookup, timsTOF shift, de novo.** Class 1 is about .156 for both; the visible replay rules out the
  shift [local, [direction memo](2026-11-16-direction-memo.md)]; de novo is ours alone.
- **Part of the number itself.** Their climb from .433 is 27 steps of +.001 to +.006 on 124 molecules, picked by
  thousands of teams; five rows with one description scored .447-.467; taus carry board-probe notes [code, 59-arms;
  [heliosli .494](../public-notebooks.md#heliosli-494-new-public-dataset-read-2026-11-16)]. Some of the last .02-.03
  is public-split fit that no port reproduces and the private board may not keep [inference].

## The one-model ranker

It is a model change, the kind that transfers, and "the board decides, one change" is right. Four premises of
the [design](../encoder/one-model-ranker-design.md) run against the findings:

| Premise | Finding | Change in principle |
|---|---|---|
| Its order is the submission; no gate anywhere | 3: learned rerankers given rank 1 lost, theirs (−.020 to −.047 [reported]) and ours (subs 8, 17). The exception is sub 9: an in-domain new witness, fine-tuned GLACIER, reordered the open top 25 for +.035 | First board read as an amendment of sub 21's list (ranks 2-25; rank 1 where it agrees with the current leader or a second witness) |
| Pool cut by the plain Bernoulli score, no priors | 1 and the universe note: the single reading becomes the only gate, and the soft tiering goes. Their prior-free ranking over PubChem halved class 2. Stage 0 reads depth on validation, where the fingerprint is strongest | Keep the prior-weighted cut until a board read says otherwise |
| Analogue and fragment evidence dropped in milestone 1 | 1: it leaves two witnesses (fingerprint, GLACIER) and removes their largest class-2 one | Restore before the parity read, as own tokens with a max-over-analogues form, not as a weight |
| Worlds at raw shares .17/.45/.38; priors inside, dropout rate chosen on E180, the 332 and NP 59 | 2: share is not value, and those sets misordered 17 and 19 | Class mix and prior strength as board-set scalars outside the network |

Rows 1 and 4 run against the standing replace-over-add and deep-ranker preferences; that trade is the user's call.
Without a new witness among its inputs it is a fifth reader of the same evidence, and four have tied [local].
