# Ranking literature against the one-model ranker, 2026-11-18 (second pass)

What search, recommender and learning-to-rank work offers the first version of the
[one-model ranker](../encoder/one-model-ranker-design.md) ([code notes](../../validation/runs/one-model-ranker/implementation.md)),
as arms for tonight's queue. It replaces a first pass whose arms A and B only protected parity. Read-only: code,
docs and web pages; nothing run. Tags: **[code]** read in `src/enveda_casmi/` or `scripts/adhoc/`, **[local]** our
docs and our board scores, **[reported]** a page opened today or a third party quoted in our docs,
**[inference]** my reasoning, recall or estimate. Data arms: [ranker data](2026-11-18-ranker-data.md) (arms 1-3).

## Verdict

- **Selection rule.** Hidden class 2 reads about .43 for us against .72-.74 for the public line, and the loss is
  the order of same-formula COCONUT isomers: 35 points inside the top 25 against 8 of recall; 93% of the candidates
  that beat a COCONUT truth are COCONUT and 92-99% share its formula [local estimates derived at sub 15 (.389),
  not re-derived at .431, part on the pool-row set that sub 17 later refuted,
  [class-2 gap](2026-11-16-class2-board-gap.md#verdict)]. An arm is drafted only if it changes what separates
  those candidates. The .02 bar is 4.5 to 6 points of class-2 MRR [local, ranker ideas].
- **The fields' large gains came from three places, and none is a loss or a gate** [inference]: a memory of
  labelled neighbours read per candidate; training the reranker on the candidates it will serve; and keeping a
  feature whose meaning shifts between training and serving on its own additive path.
- **Four arms, ranked by fit, each against tonight's `full`:** **D**, the analogue witness with analogue decoys
  (the user's decision, kept); **B**, a fingerprint-free stream with its own loss; **E**, list frequency of
  predicted peaks; **G**, priors on an additive tower whose scale the board sets. **Sizes are not known:** D has
  board evidence of the right size from other teams, B and E rest on local GLACIER numbers, G on our own board
  swings. No one-model run exists yet [local, no `runs/` folder].

## Techniques by fit

Problems: 1 dominant feature, 2 novel truths, 3 near-identical negatives, 4 losses, 5 two modalities, 6 fusion, 7 other.

| Problems | Technique and its result in its field | Maps to | Arm |
|---|---|---|---|
| 2, 3 | **Train the reranker on the retriever it serves** (localized contrastive estimation): a reranker's quality "drops severely" when its training negatives come from another retriever; with negatives from the serving retriever's top 100, MRR@100 40.84 → 43.38 [reported, [arXiv 2101.08751](https://arxiv.org/abs/2101.08751)]. Submission 25 is that failure: analogue-chosen candidates under an unrefitted ranker, .417 against .431 [local, [entry routes](../evaluation/candidate-entry-routes.md#results)] | Hard negatives chosen by every witness that can promote a candidate | D |
| 2, 7 | **A neighbour memory, read per candidate.** kNN over a domain datastore adds 9.2 BLEU on average in zero-shot transfer with no training, against 1.5 on the base model's own task [reported, [arXiv 2010.00710](https://arxiv.org/abs/2010.00710)]. Target attention computes the history's representation per candidate (Deep Interest Network, deployed at Alibaba) [reported, [arXiv 1706.06978](https://arxiv.org/abs/1706.06978)]; RIM feeds retrieved labelled rows to the predictor, "significant improvements" on 11 datasets [reported, [arXiv 2108.05252](https://arxiv.org/abs/2108.05252)]; neither abstract gives a figure. Local twin: the fingerprint's failures follow distance from the library [local, [ranker ideas](2026-11-17-ranker-ideas.md#diagnosis)] | The query's raw-peak analogues as memory tokens, keyed by the candidate's Tanimoto | D |
| 1, 2, 6 | **Bias-only expert in an ensemble** (Clark et al.): the main model trains beside a model that sees only the known bias; +12 points on changing-prior VQA, +9 on adversarial QA [reported, [arXiv 1909.03683](https://arxiv.org/abs/1909.03683)]. **Per-modality losses**: "the best single-modal network always outperforms the multi-modal network" because modalities "overfit and generalize at different rates" [reported, [arXiv 1905.12681](https://arxiv.org/abs/1905.12681)]. Together a product of experts: summed logits, each expert trained to stand alone [inference]. Cold-start twin: models "explicitly trained for cold start through dropout" [reported, [DropoutNet](https://proceedings.neurips.cc/paper/2017/hash/dbd22ba3bd0df8f385bdac3e9f8be207-Abstract.html)] of the warm input [inference, recalled]. Importance weighting towards the shifted group is weaker: its effect "diminishes over successive epochs" [reported, [arXiv 1812.03372](https://arxiv.org/abs/1812.03372)] | Fingerprint as an additive expert only; the rest of the network, the content path, with its own loss on every list. The novelty weight (C) is not drafted | B |
| 3, 5, 7 | **Term weighting and a comparing stage.** Inverse document frequency: a term every document holds separates none [inference, textbook]. Late interaction sums token-level matches; ours is the match bit on a shared m/z [code]. duoBERT adds a pairwise stage after the pointwise one [reported, [arXiv 1910.14424](https://arxiv.org/abs/1910.14424)]; PRM a transformer over the list [reported, [arXiv 1904.06813](https://arxiv.org/abs/1904.06813)]; neither page gives a figure. Denoised negatives (RocketQA) [reported, [arXiv 2010.08191](https://arxiv.org/abs/2010.08191)] do not apply: candidates merge by metric key [code] | A peak's frequency across the list; the reader already works at readout level | E |
| 2, 4 | **Additive tower for a feature whose meaning shifts**: YouTube mitigates selection bias with a Wide & Deep split [reported, [abstract](https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/)]; the bias feature feeds a shallow tower and is set at serving [inference, recalled]. **Post-hoc logit adjustment** by the serving priors [reported, [arXiv 2007.07314](https://arxiv.org/abs/2007.07314)] | Documentation priors | G |
| 4 | Softmax cross entropy "bounds Mean Reciprocal Rank as well as NDCG" under binary relevance [reported, [Bruch et al.](https://research.google/pubs/pub48321/)] | Built (`metrics.listwise_loss`) | — |

Closures, one line each:

- **Kept: losses.** A per-list metric needs no calibration across lists. The open offset is between candidate
  groups (labelled, pool, de novo): a class prior no local set identifies, a board scalar of G's kind [inference].
- **Kept: learned gates** (context fusion .372 against .386 [local, postmortem §3]; a thin fit, but a gate needs
  lists where reliability varies as on the board) and **ranker → cut distillation** (recall is 8 of 43 points).
- **Reopened: "list context" and "late interaction"** ([kill list](2026-11-17-ranker-ideas.md#kill-list)).
  The closed forms pooled per candidate (listwise MLP, comparator .623 against .620) or matched peaks to mass-free
  atoms (FLARE). E gives each peak a fact about the other candidates, which none of them saw.
- **Reopened: "a residual objective"** (same list). It was closed for mass-free atoms; the stream now holds GLACIER
  peaks, worth +.035 on the board [local]. B is no dropout schedule either: nothing returns to wash out.

## Overnight experiments

Each arm is `train_crossencoder.py fit` beside `full` on the same caches, then `score` and
`read_ranker_decision.py`; a training is 20-25 min [inference, the design's estimate]. **Read for all:** held-out
novel class-2 MRR@25 and own minus rolled against `full`; class 1, class 3 and validation board-like as breakage
checks; then one board slot per arm, with the user's approval. Held-out lists share tier A's skew, so D's decoys
and G can only be read on the board. **Order:** the design's seven trainings; B0, B and G (about an hour of code
each); E after a profile; D tonight only if its code and search are done by about 05:00, else first tomorrow.

### D. Query-keyed analogue tokens with analogue hard decoys

- **Idea.** The query's 8 nearest library spectra by raw-peak similarity (entropy and shifted entropy, no model)
  become shared memory tokens: similarity, mass shift, polarity. A candidate reaches each through its Tanimoto to
  that analogue. Today the only analogue input is `neighbour`, one scalar from the encoder's own spectral list
  (`candidates.py:412`) [code].
- **Why .02.** It is the public line's main class-2 witness, a maximum over single analogues of
  `sim³ × Tanimoto`: their ladder went .205 → .266 on it with fragments and a ranker, and it reads class 2 at
  .52 against .43 for a consensus [reported, [public notebooks](../public-notebooks.md),
  [public essence](2026-11-18-public-essence.md#1-independent-witnesses-against-one-reading)]. Ours entered as
  scorer columns fitted where the fingerprint is strongest and read flat [local]. Size here: unknown.
- **Analogue hard decoys (user decision, 2026-11-18).** 8 of the 31 hard slots go to the wrong candidates with the
  highest `sim³ × Tanimoto`; 23 stay by Bernoulli. Today every hard negative is a fingerprint negative
  (`batches.py:52-84`) [code], so the ranker would meet analogue-favoured wrong candidates only at serving, the
  failure of submission 25. **Pool tonight:** rows already listed at depth 250, so no new structure or
  prediction. If the kernel later adds an analogue entry route, training must add those window structures too:
  up to 25 a molecule and world, about 25 min of GLACIER [inference].
- **Change.**
  - `build_crossencoder_caches.py`: stage `analogues` before `candidates`, with `AnalogueIndex.from_rows` and
    `molecule_analogues` as in `mine_coconut_class2.py:439-456`. Excluded group: the truth's structure in classes
    2 and 3; in class 1 the molecule's banned rows under a per-molecule group id (as `worlds.Exclusion.ids`).
    Analogues lie within 200 Da, outside the registry, so the stage stores their packed bits in the pack.
  - `candidates.finished`: column `analogue` beside `neighbour`, Tanimoto ≥ `analogues.SAME` zeroed;
    `store.Lists` reads it and `batches.hard_rows` uses it. `ListBatches.query`: the analogue arrays under the
    prefix, so the rolled pass gets the partner's analogues and own minus rolled stays a valid read.
  - `model.py`: 8 memory tokens; Tanimoto from the packed fingerprints on the GPU, banded into keys by the flag
    mechanism of `Attention.project_memory`; identity (≥ .999) masked, so the tokens do not repeat the `bank` flag.
    `analogues` joins `model.FAMILIES` (`batches.FAMILY_COUNT` 4 → 5). `neighbour` stays until the read.
- **Cost.** Half a day of code. Search: 41 ms a query spectrum on a T4 [local,
  [inference speed](../../engineering/kaggle-inference-speed/measurements.md#gpu-analogue-search)], so a GPU slot of about 1 h for tier
  A's two worlds; on 4 CPU threads beside training it would take 7-9 h. Profile the step once [inference].
- **Risks.** A class-1 truth's own reference votes for its relatives and the spectral scalars must outvote it:
  read class 1 first. Tier A truths have closer analogues than board truths.

### B. A fingerprint-free stream with its own loss

- **Idea.** Two experts, summed. Today the fingerprint is the additive term (`model.py:412`) and also enters the
  stream: four match features, the centred score, `fingerprint_reciprocal`, 64 flagged bit keys
  (`model.py:325-346`, `390-397`) [code]. By those routes the first head became a fingerprint matcher, flags .489
  of .534 [local, [postmortem](2026-11-17-cross-encoder-postmortem.md#postmortem)]. In B the stream never
  sees it, and the reader's logit gets its own listwise loss, so the other witnesses must rank every list alone.
  It merges the first pass's A and B: once the stream is blind, no second forward is needed.
- **Why .02.** On novel [M+H]+ isomer lists GLACIER ranks at .707 and the fingerprint at .458; truth first is
  51%, 38%, and 61% for either (released weights) [local, [bets](../encoder/forward-model-bets.md#bet-1-readouts),
  ranker ideas]. The stack gave GLACIER a rerank weight fitted where the fingerprint is strongest. B trains it at
  full strength on every list, and the sum lets either expert carry a list. Size: unknown, bounded by those gaps.
- **Change.** `model.py`: a family `match` that zeroes the four match features and the centred feature in
  `scalar_tokens`; `read` also returns the reader logit. `batches.py`: zero `fingerprint_reciprocal` as `novo` is
  zeroed; `match` joins `novo` in `training.EXCLUDABLE`. `training.training_loss`: loss of the sum plus loss of
  the reader logit, behind a flag; log the reader-alone MRR. Run with `--exclude '["flags","match"]'`. No cache
  change, 64 fewer keys a molecule. **Two runs, one change each:** B0 is the blind stream without the reader
  loss, B adds it; `full` → B0 reads the removal, B0 → B the loss.
- **Risks.** The reader no longer sees the fingerprint margin; bit × peak interactions are gone. Watch class 1.

### E. List frequency of predicted peaks

- **Idea.** Same-formula isomers share most predicted peaks, so a pointwise similarity is decided by peaks that
  separate nobody. Today a predicted peak knows only itself and the query (`model.py:83-98`, `285-323`) and the
  reader sees one pooled readout a candidate [code]. Each predicted peak gets one more number: the share of the
  list's other candidates predicting a peak within .01 Da under the same condition and energy. Each raw peak
  gets the mirror: the share of candidates that explain it. It is inverse document frequency, by arithmetic.
- **Why .02.** It aims at the measured loss, isomer order, through the witness that does not degrade with novelty
  [local]. GLACIER read pointwise is worth +.035 [local]; 4.5 points is an eighth of the 35 lost inside the top
  25. How often isomers' predictions differ was never measured (ceiling read 2 unrun): size unknown.
- **Change.** `model.py`: a function beside `peak_matches` (sort the m/z of each molecule, condition and energy;
  count neighbours within `MATCH_TOLERANCE`); `match_in` takes 3 features, the raw-peak token 1 more. Shares are
  taken over the candidates of the batch's list. No cache change. One training; profile the sort first.
- **Risks.** The share is taken over 64 hard rows in training (truth included, and only documented decoys in the
  30% matched lists) and over the whole list at scoring; if the read suffers, the share moves to a cache built
  on a truth-blind set. If GLACIER predicts near-identical spectra for close isomers the feature is constant.

### G. Priors on an additive tower, scale read on the board

- **Idea.** Priors sit in the scalar token with dropout r = .3 (`model.py:342-345`) [code], so their strength is
  learned on documented library truths (median 100 substances against 9 for a COCONUT pool row [local, class-2
  gap]) and fixed after training. No local set says how far that is from the board. So the priors leave the
  stream: logit += `prior_scale` · tower(priors), trained at scale 1; at scoring the scale is the board's.
- **Why .02.** Our board moved −.011 to +.020 on how priors and rows are weighted (subs 17 and 4) [local];
  another team's prior read +.50 locally and +.075 on the board [reported,
  [forum](2026-11-18-forum-board-tracking.md) row 6]. The sets that choose the design's prior rate misordered
  subs 17 and 19 [local].
- **Change.** `model.py`: `prior_in` feeds a zero-initialised scalar head added in `read`; the `bank` flag moves
  to the scalar token (class-1 evidence, not documentation); prior dropout zeroes the term.
  `train_crossencoder.py score`: `--prior-scale`. No cache change. One training.
- **Read.** Two board slots (scale 1 and .5); local reads only catch breakage. The three prior-rate trainings
  still run tonight; G makes them unnecessary only once the board has read it.
- **Risks.** Prior × evidence interactions are lost; the scale corrects strength, not which prior counts. Moving
  `bank` also takes it out of prior dropout, a second difference from `full`. It departs from design §3 (priors
  inside): the user's call.

## Not drafted

| Idea | Why |
|---|---|
| A, a fingerprint-blind second pass; C, a novelty weight in the draw | A is folded into B at half the cost. C changes the mix, not what separates isomers; B's reader loss already trains every list without the fingerprint. Same code line as [arm 2 of the sibling review](2026-11-18-ranker-data.md#2-class-2-and-class-3-worlds-without-enamine-truths) |
| Library-wide pretraining of the analogue path | D's path has no fold-dependent model, so it can train on every labelled structure; a second change, drafted as [arm 1 of the sibling review](2026-11-18-ranker-data.md#1-library-wide-relative-masked-lists-as-the-start-of-arm-d) |
| Rank fusion with the shipped list (public line: +.029 for two authors' lists [reported, public essence]) | A submission form, not a training arm; the first board read of any arm can use it |
| Test-time adaptation on the hidden set | The public test-set network gave +.001 to +.005 [reported, ranker ideas] |
