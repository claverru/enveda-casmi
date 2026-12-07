# Closed ideas

Backlog ideas that were built, measured or dropped, with the result or the reason, so they are not re-proposed.
Open ideas are in [Untried ideas](untried-ideas.md). The backlog text before 2026-11-03 is in
`outputs/doc-snapshots/untried-ideas-2026-11-03.md`.

## Dropped 2026-12-03: upstream model training

The user dropped every untried idea that trains an upstream model (encoder, MIST, decoder, joint, GLACIER, formula
head) to spend the slots left before the 2026-12-07 merger deadline on the ranker and the kernel. Full text and
evidence of each in `git show 8ad2bc7:docs/backlog/untried-ideas.md`:
- Decoder training: kNN memory refresh at each joint epoch; a third decoder pretraining pass; the joint fine-tune with
  the encoder's fingerprint at full weight; cross-fitted MIST, the bit-noise joint and the rejection audit's de novo
  items on merged-64; decoder input and loss simplification; isomer spectrum margin; charged structures; DualLGD or
  DiffMS decoders.
- Encoder and representation: encoder fingerprint losses; distillation as encoder pretraining; encoder ensembling;
  curation and more spectra; the ring-system head; the ranker inside the joint fine-tune.
- Formula: the autoregressive formula head.
- Validation that needs retrained upstream models: natural-product retrieval from 5-fold joint models, a scaffold
  split, the MassSpecGym MCES benchmark, the fixed-noise ELBO screen.
- A standalone spectrum-to-structure scorer (contrastive spectrum to Morgan fingerprint, hard same-formula negatives)
  fused with the ranker ensemble by rank fusion, from a public-stack gap analysis: a new upstream model family against
  the one-model-ranker rule.

## Retrieval and ranking

- **`S94++` bundled upgrades (`v1`/`v2`/`v3`, `S110`/`S111`, closed 2026-12-06).** Hard rollback to the `S94` (`.466`) / `S98` (`.470`) backbone. `idea/s94-pp` (`v1`, stopped after Gate 4 / Class-1 failure), `idea/s94-pp-v2` (`S110`: BondGraphCleavage, MultiScan288, RDKitChem, WideMatchV2, forward_drop 0.08, prior-gate fix -> `.451` public LB, `-0.015` vs `S94`), and `idea/s94-pp-v3` (`S111`: adds QueryLadder, AdductLL, SpecGraphInfoNCE, DualReader -> `.453` public LB, `-0.013` vs `S94`, `-0.017` vs `S98`) all beat `S94` on local fold-0 gates (`W0_all_5p`, `W1_tnoec_5p`, `C2u COCONUT`) yet regressed sharply on the public leaderboard. On zero-shot derivative ranking (`outputs/experiments/one-model-ranker/reads/angle-b/{report-s111-vs-noderiv.json,report-s94-vs-noderiv.json}`), `S111` also dropped `-11.1 pts` on `Class 3 np_examples` (`0.4291` vs `S94` `0.5400`) and `-1.4 pts` on `Class 3` (`0.2411` vs `0.2554`). Bundled multi-feature/architecture changes on the token ranker are closed; keep the clean `S94`/`S98` backbone and test strictly single-variable changes.
- **Inference-only `C1` raw-peak promote overlay & per-candidate Raw-Peak Bank-Veto (closed 2026-12-06).** Leak-free fold-0 pack-0 gate on `S94` (`13,300` held-out molecules, `1,062,030` candidate pairs against `bank-peaks-v3` + `bank-extra-v2-definitive` and `272,170` own bank pairs; `outputs/experiments/one-model-ranker/reads/c1-raw-peak/{sweep-s94-pack0.json,bank-veto-own-s94-pack0.json}`):
  - **Raw-peak promote overlay (`C1`):** promoting raw-peak hits below the existing `.995`/`.85` shield tier (`S74`, already tested at `.455` vs `.455` LB) trades Class-1 gains directly for `C2_undoc_coc` collisions: at `direct_r1 >= 0.85, pk >= 4, p < 0.70`, `C1_all` rises `0.8225 -> 0.8542` (`493/130`) while `C2_undoc_coc` drops `0.6857 -> 0.6708` (`0/6`, worse than `S74` `0.6857`), and looser thresholds (`0.80`) drop `C2_undoc_coc` further to `0.6551` (`0/13`).
  - **Per-candidate Raw-Peak Bank-Veto (`own_best < tau` penalty):** even the best setting (`abs_nohr_t0.70_g-2.0`) raises `C2_undoc_coc` (`0.6857 -> 0.7085`, `8/0`) and `C2_all` (`0.7871 -> 0.7906`, `57/0`), but destroys cross-instrument/cross-energy Class-1 matches: `C1_all` falls `0.8225 -> 0.7620` (`37/643`), `C1_e180` falls `0.7726 -> 0.6568` (`3/561`), `C1_non_e180` falls `0.8667 -> 0.8550` (`34/82`), and `C1_tims` falls `0.9087 -> 0.9003` (`2/5`). Both rules rejected.
- **Hybrid derivative parent pool (`C9`, `idea/c9-parent-pool`, closed 2026-12-05/06).** Pack-0 funnel (`scripts/adhoc/check_c9_parent_pool.py`, `reads/class3-candidates/c9-parent-pool-pack0.parquet`, 20 rows a list): dropping `enveda-180`-only parents or reserving 15 of 40 slots for COCONUT parents changed nothing (COCONUT novel truth listed `.375`, channel MRR `.207`; `enveda-180`-only parents never yield a truth no other parent yields). Only the `.45` cosine floor moved recall (`.419`), which later lost in `S108` (`.465` LB), and the remaining `B7` spectral-neighbour sub-budget half closed in Gate A2/A3.
- **Cross-unit unified candidate lists & 5-fold GLACIER consensus (`idea/unify-consensus`, Move 1 + Move 2, commit `5bb92be`, closed 2026-12-06).** Strict 5-fold leak-free GPU gate on `bench-5fold-clean` (`n = 311` molecules with 0 `ik14` overlap against all `358,233` training keys; `156` COCONUT, `311` undocumented; `outputs/experiments/one-model-ranker/reads/s94pp-v3/unify-consensus-gate-bench.json`) scored with `S94++ v3` (`unit0..4`, RRF `k = 0`). Every unified arm lost decisively to `arm0_control` (`mrr25 = 0.6356`, `hit25 = 0.8167`, `top1 = 0.5434`, `coconut mrr25 = 0.8816`, `coconut top1 = 0.8077`): `arm1a_own_pk` (`0.6261` / `-0.0095`, `hit25 0.7942` / `-2.25 pts`, `coc 0.8733`), `arm1b_mean_probs` (`0.6263` / `hit25 0.7910` / `coc 0.8700`), `arm2_own_pk` (`0.6265` / `hit25 0.7974` / `coc 0.8725`), `arm2_mean_probs` (`0.6251` / `hit25 0.7910` / `coc 0.8678`). Unifying the 5 units onto one shared candidate/320-draw-top-25 novo/derivative list destroys the cross-unit union diversity that RRF `k = 0` exploits, and 5-fold GLACIER consensus (Move 2) added only `+0.0004` (`-0.0009` COCONUT) over Move 1. Keep independent 5-unit candidate generation + RRF `k = 0`.
- **Spectral-neighbour derivatives (`B7`, `idea/b7-spectral-deriv`, commit `a0289b9`, closed 2026-12-06).** 1-step and 1+2-step spectral-neighbour derivative expansion built on `fold0-definitive-v2` and scored end-to-end in Gate A2/A3 (`outputs/experiments/one-model-ranker/reads/b7/gate-a2a3/report.json`) with both `S94` and `S94++ v2`. On `S94++ v2` (`fp_055` vs `b7_1step` vs `b7_1plus2step`), Class-3 (n = 442) gained only `+0.0016` MRR@25 (`0.2277 -> 0.2293 -> 0.2288`, Rank-1 flat at `0.176`), novel COCONUT (n = 389) gained `+0.0010` (`0.1782 -> 0.1792`), and `np_examples` (n = 60) gained `+0.0056` (`0.5964 -> 0.6020`), while on `S94` Class 2u (n = 74) fell `-0.009` (`0.4178 -> 0.4089`, `led_by_derivative` `6.8% -> 9.5%`). Below submission-slot ROI; keep the `fp_055` derivative baseline.
- **Move 1 Stage 2 transductive test-set sibling edits (`transductive_edits.py`, `idea/move1-unify-transductive`, commit `b67504d`, closed 2026-12-06).** Gate M1-B `cov100` (`outputs/experiments/one-model-ranker/reads/move1/gate-m1b-full-cov100.json`) across 2,924 populated cohort molecules (1,683 unlisted Class-3 across `enveda-np-examples`, `pluskal_ms2`, `gnps`, and `riken`) added `0.366` candidates/molecule and recovered only `1/1,683` (`0.059%`) unlisted truths (`0.0%` top-1). Closed; Stage 1 (`320`-draw cross-unit de novo unification) stays separate.
- **Native-ranker axial evoformer line (`native-ranker` .. `native-v4-graphspec`, S103–S109, closed 2026-12-06).** S109 (`native v4 GraphSpec`: candidate graphs, 288-peak scans, native mass, 300-peak wide GLACIER pairs, formula lists, zero-shot derivatives at `.45` on staged parent keys) finished at `.435` LB (`+.003` over S107 `.432`, `+.008` over S104 `.427`, `+.014` over S105 `.421`, `-.031` vs S94 `.466`, `-.035` vs S98 `.470`). Every `native-*` variant trailed the S94 token-stream ranker decisively on the board, closing the standalone `native-*` branch; its winning ingredients (`scans288` + candidate cleavage graphs + `wide-match-v2` + formula lists) carry onto the S94 token backbone in `S94++` / `S94++ v2`. ([submissions](../validation/submissions.yaml), [native ranker line](../validation/runs/one-model-ranker/native-ranker-line.md))
- **Inference-only derivative threshold 0.45 + relabelled derivative-only rows** (closed 2026-12-06). S108: S94's five inner-0 rankers with `--deriv-min-cos 0.45 --relabel-derivatives` (giving derivative-only rows `in_novo = 1`, `novo_share = 1/64`, and de novo ranks after real de novo). Board .465, −.001 against S94 (.466) ([submissions](../validation/submissions.yaml)). Keep default `deriv_min_cos = 0.55` without relabel.
- **Attention temperature sharpening inside ensemble members** (A3, closed 2026-12-06). S106: S98's 25 inner-fold rankers (`rrf k = 0`) with `--attention-temperature 0.75` (`scale = (d_k**-0.5) / 0.75` across all 10 Attention layers). Board .466, −.004 against S98 (.470) ([submissions](../validation/submissions.yaml)).
- **LambdaRank loss on MRR@25** (closed 2026-12-05). S102: S94's recipe plus `--lambdarank`, pairwise RankNet
  truth-vs-candidate terms weighted by the reciprocal-rank change at cutoff 25 (worktree commit 1531155). Fold-0 read
  −0.5 board-like (.617 against .622, every pack −0.2 to −0.6, mostly class 1); board .455, −.011 against S94 (.466)
  ([single-change retrains](../validation/runs/one-model-ranker/clean-ranker-line.md#single-change-retrains-on-s94-s99s102), [submissions](../validation/submissions.yaml)). The worktree was removed;
  the branch `idea/lambdarank-mrr` keeps the code.
- **Band-aligned wide match** (B3, closed 2026-12-04). S101: S94's recipe plus `--band-match`, the wide GLACIER match
  computed per collision-energy band (30 and 50 eV edges, 38 features in `wide-match-bands.parquet`; worktree commit
  a24b04b). Fold-0 read +0.5 board-like (.627 against .622, every pack +0.4 to +0.7); board .460, −.006 against S94
  (.466) ([single-change retrains](../validation/runs/one-model-ranker/clean-ranker-line.md#single-change-retrains-on-s94-s99s102), [submissions](../validation/submissions.yaml)). Its band caches,
  units and worktree were deleted; the branch `idea/b3-band-match` keeps the code.
- **Merged unique-peak GLACIER tokens in the token-stream ranker** (B2, closed 2026-12-04). S100: S94's recipe with
  `predicted-wide-tokens/` (16 strongest peaks at each of 20, 40 and 60 eV) swapped for `predicted-merged-tokens/` (the
  three energies merged within 0.01 Da, the 48 with the largest summed square-root height, three heights each;
  `--merged-tokens`, worktree commit cab463c). Fold-0 read −0.4 board-like (.618 against .622, every pack −0.2 to
  −0.7, class 1 −1.2); board .460, −.006 against S94 (.466) ([single-change retrains](../validation/runs/one-model-ranker/clean-ranker-line.md#single-change-retrains-on-s94-s99s102),
  [submissions](../validation/submissions.yaml)). In S94's architecture, where `wide_match` does the matching, the
  per-energy tokens stay. The merged-token caches stay on disk as the native ranker's candidate fragments
  ([native ranker line](../validation/runs/one-model-ranker/native-ranker-line.md)), a different use not judged by this result.
- **Derivative candidates in the ranker's training packs** (closed 2026-12-04). S99: S94's recipe plus `--derivatives`
  on pack `definitive-deriv`, with the training pool priors ported to the kernel's de novo and derivative rows (parity
  on 40 fold-0 holdout molecules). Board .444, −.022 against S94 (.466), although the fold-0 read gained +1.1
  board-like points ([single-change retrains](../validation/runs/one-model-ranker/clean-ranker-line.md#single-change-retrains-on-s94-s99s102), [submissions](../validation/submissions.yaml)). The
  kernel ran clean (parity on 40 molecules, 10 of 10 visible rank 1 equal to S94). Paired autopsy on the 86,646 novel
  non-MassSpecGym inner-fold-0 lists of the five packs, S99 against S94:
  - derivative-only decoys took rank 1 on natural-product lists: world-1 COCONUT .738 → .713 (10.8% of undocumented
    COCONUT lists won by one), world-0 COCONUT .828 → .820. Training taught an inverted prior signal: derivative-only
    truths always had masked priors, while `pool_key_priors` gave real priors to derivative-only decoys found in the
    pool, so a derivative-only candidate with no prior scored above one with a prior (pack 0, world-1 COCONUT median
    logit −6.75 against −9.11);
  - `derivatives_in` has no family dropout, unlike priors (`--prior-drop`), wide match and analogues; its input weight
    norm grew to 8.19, about twice the other scalar inputs. Derivatives fired on 36% / 29% / 53% of world 0 / 1 / 2
    non-`enveda-180` truths, with the parent guard dropped so `enveda-180` series served as parents;
  - the local read's +1.1 came from `enveda-180` (world 0 +3.7, world 1 +1.2) and from S94's local pack having no
    derivatives at all, while S94's kernel already runs the derivative channel zero-shot (+.006, sub 65).

  A retrain would need derivative-only decoys out of the prior inversion and dropout on `derivatives_in`. The
  full-pool derivative index with a plausibility prior and parent-spectrum similarity is closed with it; wider settings
  zero-shot on the plain ranker and mass-shifted spectral-neighbour edits stay [untried](untried-ideas.md).
- **Merging the 25 inner-fold rankers by probability, and sharper rank fusion** (closed 2026-12-04). One
  softmax(logit / 0.5) average over all 25 members in place of rank fusion: S97 .465, −.005 against S95 (.470), as sub
  87's probability merge lost at T 1 (.399 against .411). Softmax(logit / 0.5) averaging inside units: S96 .469, −.001.
  Rank fusion with k 0 (1/rank): S98 .470, listed just above S95, a rounding-level gain. The merge stays rank fusion
  over the plain logit mean; no further temperature or k sweeps.
- **ICEBERG as isomer evidence beside GLACIER, and distilling it into GLACIER** (closed 2026-12-03). On S93's
  rankings, inner fold 0 of the five packs, matched-peak cosine (0.01 Da, 16 peaks at 20 and 40 eV) of truth against
  the rival (`outputs/training/logs/class2_iceberg_check.py`, outputs in
  `outputs/experiments/one-model-ranker/reads/iceberg-check/`). Truth preferred, GLACIER / ICEBERG:
  - released `msg_all` (leak-free here): COCONUT ranker wrong .533 / .500 (n = 90), right .694 / .561 (n = 98);
    enveda-180 wrong .525 / .467 (n = 120). Where GLACIER prefers the rival on COCONUT, ICEBERG prefers the truth in
    only 33%;
  - fine-tuned `03d0610e` on clean molecules (`held_out.parquet`): pooled ranker-wrong lists .49 / .52 (n = 171),
    COCONUT .421 / .474 (n = 19, about ±.12);
  - blending the two margins at ICEBERG weight 0 to 1: .531 → .465 (released, n = 243), .485 → .520 (fine-tuned,
    n = 171), no consistent gain.

  Neither ICEBERG carries isomer signal GLACIER lacks, so an ICEBERG second stage, ICEBERG statistics or distillation
  into GLACIER are not worth building.
- **GLACIER sqrt targets and an enveda-180 instrument token** (closed 2026-12-02): fold 0 retrained, strict .588
  against the post-hoc sqrt read of the old model .588 (a tie), ext NP .589 against .615; no QTOF fix
  ([result](../validation/runs/glacier-finetune.md#fold-0-sqrt-retrain-2026-12-02-no-go)). Its other half, the wider store (100 peaks at 20, 40 and 60 eV),
  shipped as `--wide-match` in S93 (.445) and as wide tokens in the inner-fold rankers. A sqrt-trained GLACIER's outputs
  must be squared back before storing, since the ranker takes the square root of stored heights.
- **GLACIER: keep the natural-product gain past pass 1** (closed 2026-12-02): novel COCONUT peaked at pass 1 and fell
  after it (1.5 passes −.019 ± .006). `WiSE-FT`, checkpoint averaging, `--per-structure 9`, uncapped `--per-group` and
  `--np-weight 2.0` all lost ([GLACIER fine-tune](../validation/runs/glacier-finetune.md)); superseded by
  `glacier-fold0-fixed`.
- **Ranker training-process fixes of 2026-12-02** ([read](../research/encoder/one-model-ranker-design.md#training-process-refinements-2026-12-02)):
  whole lists in place of hard lists and the class-1 library drop shipped in S93 (`--whole-lists
  --drop-class1-libraries`, .445). The two-stage form (pass 1 full list, pass 2 its top 40) lost: S91 (`clean-ts-k40`)
  .373 against S90's .417; pass 1 cut the truth's top-40 coverage on e180-replay class 2 from 92.4% to 88.9% and
  doubled bank decoys in the top 40. This also closes the user's rank-then-rerank idea of 2026-11-19.
- **Ranker instrument: flip QTOF→Orbitrap at inference, or hide it** (closed 2026-12-02): `--dropped-libraries
  enveda-180` made a timsTOF query read as class 1 (sampled class shares .524 / .325 / .152). The flip lifted local reads
  but was not submitted; hiding the instrument and its proxies (`--blind-instrument`) went in instead: S92 .417 (level
  with S90), and with `--wide-match` S93 .445.
- **One-model ranker gap-closing queue of 2026-11-25** (from the public top notebooks), each on the board:
  - raw-peak library matching: sub 56 .426 (−.023 against 53), sub 60 .426 with everything else, Clean Pack v3 subs
    66/67 .405 / .416, the inference-only library shield sub 74 .455 (below 69's .455)
    ([audit](../research/review/2026-11-25-libmatch-submission-audit.md));
  - ±200 Da library analogues: sub 57 .405, zero-shot sub 78 .444 (−.011 against 69);
  - test-set molecular networking: sub 64 .450 (+.001 against 53), kept in sub 68 onwards;
  - 1-step derivatives: zero-shot in sub 65 (+.006, kept); training on them is open in
    [untried ideas](untried-ideas.md#ranker-retrains), with the
    natural-product priors.
- **Depositor priors** (data fix C3, closed 2026-11-23): PubChem depositor classes and the adduct-pattern prior as
  `--extra-priors`; sub 53 .449 (+.007), in every ranker since ([depositor priors](../research/encoder/depositor-priors.md)).
- **External and newer public spectra as bank references** (data fix C2, closed 2026-11-27): Multiplex, MassBank
  2026.03, GNPS and the e180-replay timsTOF spectra form `bank-extra-v2`, in every kernel since sub 52 (.442, level
  with 41) ([external spectra](../research/external-spectra.md)).
- **Multiplex lists in fold-0 ranker training** (closed 2026-11-24): sub 42 .440 against 41's .442; class 1 novel +2.2
  and class 2 novel undocumented −1.9. Multiplex truths teach that the de novo leader wins (truth a de novo candidate
  in 75%, Bernoulli leader at median rank 1); the same-formula-rivals arm and `--extra-novo-blind` kept the class-2
  loss ([fold-0 results](../validation/runs/one-model-ranker/fold0-arms.md#results)). Multiplex reached training
  through `roles-v2` instead; the class-1-only form was never built.
- **ICEBERG at inference on the one-model ranker** (closed 2026-11-24): every inference-only use lost on the board
  against its parent. Submission 49 (the champion's ICEBERG step, .90 scope) −.011; 54 (GLACIER and ICEBERG peaks
  blended per block) −.022; 55 (L1 blend, open lists only, on sub 53) −.019. As trained tokens (46) it was fitted on
  leaked fold-0 truths. Distillation into GLACIER is closed above; an
  ICEBERG store for training is too costly ([store cost](../validation/runs/one-model-ranker/fold0-sets.md#cost)).
- **Known structures and library search** (closed 2026-11-11): built as the spectral and fingerprint lists of the
  inference (`src/enveda_casmi/inference/retrieval.py`): the kNN bank's structures by spectrum-embedding cosine, and
  the labelled set plus the 85.8M PubChem + COCONUT pool by predicted-fingerprint cosine, both within ±10 ppm.
  timsTOF evaluation set .381 → .607 ([timsTOF evaluation set](../research/evaluation/timstof-eval-set/INDEX.md)).
- **Documentation prior from PubChem counts:** built (`substances.npy`, `articles.npy`, the pre-ranker's substance
  and article terms; [database membership](../research/encoder/database-membership.md)). Natural-product priors on
  top of it gave nothing ([data rules](../data/data-rules.md)).
- **Analogue channel** (2026-11-11, then 2026-11-13): mass-shifted entropy analogues as ranking features. Removed at
  first because inside the one-regime scorer they did not transfer to the timsTOF set (natural products .806 against
  .864); back since submission 7 in the open regime of the two-regime scorer only, public .329
  ([analogue channel](../research/encoder/analogue-channel.md#two-regime-scorer-with-analogue-features-2026-11-12)).
- **Protected rank 1:** as a lock of the spectral leader in the candidate scorer, rejected (+.011-.015 board-like but
  timsTOF set −.06, the natural products' high-cosine leaders are wrong;
  [analogue channel](../research/encoder/analogue-channel.md#two-regime-scorer-with-analogue-features-2026-11-12)). As
  strong library matches (cosine ≥ .90) kept in scorer order by the GLACIER rerank, adopted: version 3, public .368
  ([forward models](../research/encoder/forward-models/glacier-rerank.md#version-2-fine-tuned-glacier-four-adducts)).
- **Same-formula re-ordering by a forward model:** the GLACIER rerank of the top 25, public .323 (released weights),
  .364 (fine-tuned, four adducts), .368 (strong matches kept)
  ([forward models](../research/encoder/forward-models/glacier-rerank.md#rerank-of-the-submission-shortlist)).
- **Learned spectrum-space comparator** (forward-model bet 2): no go, +.005 board class 2 over the entropy feature;
  five fixed match statistics in a linear fusion carry the signal
  ([forward-model bets](../research/encoder/forward-model-bets.md#outcome-2026-11-14)).
- **Isomer-contrastive GLACIER fine-tune** (bet 1b): no go; same-formula pool decoys were easy from the start and the
  ranking term traded realism for nothing ([forward-model bets](../research/encoder/forward-model-bets.md#outcome-2026-11-14)).
- **Bank of all spectra at inference:** not worth it, +2% rows
  ([retrieval capacity](../research/encoder/retrieval-capacity.md)).
- **Pool kNN memory with a learned query:** E1 (a fingerprint → key tower over the frozen query) failed its first gate,
  novel weighted Tanimoto .181 against .249
  ([pool memory retrieval](../research/encoder/pool-memory-retrieval.md#e1-result-2026-11-11-gate-1-fails)). Pool
  rows as GLACIER-simulated memory entries (bet 3) lowered novel bit recall .604 → .522
  ([forward-model bets](../research/encoder/forward-model-bets.md#outcome-2026-11-14)).
- **COCONUT-first candidate tiers:** diagnostic submission 6, .306 against .320; the hidden class 2 is not mostly
  COCONUT ([gap to the top](../research/review/2026-11-12-gap-to-top.md#diagnostic-submissions)).
- **Natural-product membership priors (data fix A5):** no gain; the COCONUT flag and the documentation priors already
  carry the signal ([data rules](../data/data-rules.md)).
- **Forward model scoring same-formula candidates (data fix C1):** superseded by the GLACIER rerank.
- **Spectrum-graph cross-encoder in place of the scorer, gate, rerank and union** (2026-11-16 to 18): built and
  trained; it ended as a fingerprint matcher (frozen GLACIER atoms unused, query-blind neighbours, fusion below the
  stack) and was replaced in place by the one-model ranker
  ([postmortem](../research/review/2026-11-17-cross-encoder-postmortem.md)).
- **Pool-row class-2 rows** (give validation class-2 truths the priors of a same-mass pool row, refit on them):
  submission 17 lost −.011 on the board; class 2 is decided on plain rows
  ([direction memo](../research/review/2026-11-16-direction-memo.md)).
- **LightGBM class-2 scorer, listwise MLP over union features, rank-1 judge, analogue-search variants** (2026-11-16):
  level or prior-driven, none ahead of the version 5 union logit; the user closed the GBDT line
  ([class-2 ranking runs](../validation/runs/class2-ranking/INDEX.md)).
- **FLARE-form spectrum-structure scorer** (2026-11-15): trained with its blind control and refit into the version 5
  rows; no go (class-2 COCONUT +.002, board-like −.003) ([FLARE scorer](../validation/runs/flare-scorer.md)).
- **Refit of the champion stack on the role-table joint** (2026-11-22): the v14 gated scorer and union weights refit on
  the role table's hold-out with the role-table MIST; dropped by the user after the fold-0 one-model ranker's board
  scores, with parity and the smoke run passed and the tables stage stopped
  ([stack refit](../validation/runs/stack-refit-new-joint.md)).

## Bit tokens and the decoder

- **Second full-cache pass at token width 512** (2026-11-20 → 21): `pretrain-full-t512` pass 2 with a cooldown from
  step 1,500k read p̂ .833 against .796 for the pass-1 cooldown (+.037 ± .0035 paired on 1,024 molecules); the role-table
  joint started from it ([role-table length runs](../validation/runs/role-table-length-runs.md)).
- **Silence false bit tokens:** the learned detection gate (`ft-clean-gate`) was level on the clean re-validation, and
  P0's pool recalibration of the 64 strengths was level (p̂ +.0007 ± .0021); decoder-side gates open to full strength
  ([gate night](../validation/runs/gate-night-2026-11-09.md), [false strength](../research/encoder/false-strength.md)).
  The context detector (P1 of [ELECTRA bit pretraining](../research/decoder/electra-bit-pretraining.md)) was not built
  because P0 was level.
- **Retest pooled bit tokens:** dropped. Bit-token count and form (bits40, bits128, sampled, pooled, bitdrop) were all
  within the noise, and decoder-side token changes do not move p̂
  ([gate night](../validation/runs/gate-night-2026-11-09.md)).
- **Peak-token ablation:** `ft-nopeak-h` (decoder cross-attends to bit tokens only) was rejected, bit quality −.010:
  the decoder's attention to spectrum tokens trains the shared encoder usefully
  ([gate night](../validation/runs/gate-night-2026-11-09.md)).
- **SAFE string decoder** (`safe-e5`, `hybrid-e5`): grammar-masked SAFE decoding never gave usable drafts, 11% valid
  at epoch 1 of `hybrid-e5`. Superseded by FRIGID. Code removed on 2026-11-05; the last copy is
  `outputs/training/pretrain-5m-rewire/code/enveda_casmi/modeling/safe_decoder.py`.
- **Pointer decoder** (`modeling/pointer_decoder.py`, action sequences over atoms and bonds): no recorded run; code
  removed on 2026-11-05, last copy beside the SAFE decoder's.
- **Final-step sharpening:** sampling temperature .5 or sharpened last steps did not recover medium molecules from
  t=20 and cut validity to 28% (size investigation on `intensity-e5`).
- **Closed by the [generation audit](../research/evaluation/generation-audit.md)** (2026-11-04): reranking by decoder
  likelihood (MRR .38 against .60 for the rank score within the candidate pool), a formula-probability ranking term,
  scoring the spanning tree by bond probability, and decoding the sampled or argmax graph instead of the solver
  changed nothing or hurt.
- **FRIGID only in the final validation:** moot, `generation.frigid_samples` is 0.

## Built and kept (before 2026-11-06)

- Isomer-weighted bit loss and same-formula rank rivals (`isomer-head-e5`), the light peak encoder with live kNN
  (`light-e5` onward), peak-difference attention bias, the kNN formula vote (top-1 .71 to .78 on 299 molecules), the
  live-table refresh before each validation, Tier A plausibility rules (`inference/plausibility.py`), the hydrogen
  head and bond solver (`hydrogen-e5`, replacing post-hoc valence repair and the feasible-draw idea), FRIGID as a
  frozen draft decoder (`frigid-e5`), and decoder pretraining (`pretrain-coconut`).
- Training-data cleaning: exact repeats of a structure's top 100 peaks are .55% of training rows and are dropped;
  identical peaks under different formulas are .15% and kept; no training spectrum matches a validation spectrum
  exactly.
- Batch memory limit: `MAX_BATCH_PAIRS` is 150,000, and the light encoder replaced the live DreaMS runs that spilled
  VRAM.
- Encoder night 2026-11-03/04 ([run log](../validation/runs/encoder-night.md)): the light encoder frequency grid
  became exact mass-defect banks (`massdefect-e5`, kept; doubling them in `dense-e5` added nothing); annotated peak
  tokens (`subformula-e5`) gave nothing at 20% more training time. Also closed by measurement: focal, asymmetric and
  listwise fingerprint losses, test-time augmentation and other spectrum aggregation
  ([Light encoder ideas](../research/encoder/light-encoder-ideas.md)).
- Deeper light encoder: `deep-e5`, worse and 13% slower. PubChem-absent validation: built as `just novelty`, kept out
  of validation because without retrieval every held-out structure is equally unseen.

## Encoder

- **Differentiable kNN into `BitFusion` + cross-spectrum `OwnBitHead` on mixed `spectrum.values`** (closed 2026-11-26):
  `encoder-screen-roles-electra-e2e-diffknn` (exact `encoder-screen-roles-electra-e2e-diag` flags, `lr=2e-4`, stopped
  after 4 epochs) trailed reference on every epoch: `isomer_rr` ep 0–3 `.2855/.3539/.3811/.3811` vs `.2935/.3727/.3995/.4083`
  (`-.0272` at ep 3, flat from ep 2), `rare_recall` `.3259` vs `.3328`, `bit_recall` `.5773` vs `.5833`, and `timsTOF`
  retrieval `4.0045` vs `3.9893` (only `formula_top1` rose `.8969` vs `.8882`). Reverted `encoder.py` and `memory.py`.
- **Encoder pretraining on GeMS:** built as stage 1 (GeMS-A, replaced-peak ELECTRA with the clean donor draw;
  [run log](../validation/runs/encoder-pretraining.md), [objectives](../research/encoder/pretraining-objectives.md)).
- **Simulated spectra for the encoder:** the simulated-fragment stage on unmeasured pool structures; gains on the
  direct path wash out in the screen ([run log](../validation/runs/simulated-fragments.md)). GLACIER spectra in the
  same slot were predicted to tie and not run
  ([forward-model bets](../research/encoder/forward-model-bets.md#rejected-for-tonight)).
- **Labelled-spectra pretraining (data fix B3):** no gain, removed ([data rules](../data/data-rules.md)). With the
  encoder-depth runs (3-5 GeMS passes indistinguishable, [depth audit](../research/encoder/depth-audit.md)) this is
  why GeMS-C (41% QTOF) as more stage-1 data (data fix C4) was dropped.
- **Rare-bit recall on novel molecules:** the prior-free and rare-weighted variants were superseded: rare
  calibration (`clean-fade2k3-rare-cal-e5`) raised overall p̂ but cut novel p̂ (.0135 against .0190), and more rare
  bits did not raise novel p̂ ([rare-bit recall](../research/encoder/rare-recall.md),
  [novel bit misses](../research/encoder/novel-bit-misses.md)).
- **Isomer-likelihood objective in the screen:** weight .1 broke calibration (false strength .61) and was stopped
  ([run log](../validation/runs/simulated-fragments.md)); a retry with a fixed temperature and a much smaller weight
  was never run.
- **Light sibling term** (`-simulated-sibling-light`): stopped in epoch 0; the full sibling term raised class-1
  identity but cost bit recall .039 ([multi-spectrum signal](../research/encoder/multi-spectrum-signal.md)).
- **MSA neighbour editor:** failed the screen by sharpening ([gate night](../validation/runs/gate-night-2026-11-09.md)).
- **DreaMS:** live fine-tuning collapsed (`live-b128-e5`), and the light encoder matched it. Code removed on
  2026-11-05 with everything that only served it: the cached and live encoder modes, the frozen kNN files
  (`embed.py`, `neighbours.py`, `model.neighbours: frozen`), `extract_dreams_weights.py` and
  `trainer.encoder_learning_rate`. The last copies are `outputs/training/pretrain-5m-rewire/code/` for `src` and
  `outputs/backup-2026-11-05-before-refactor/scripts/` for the scripts.
- **Second fingerprint predictor:** built as the fine-tuned MIST, blended .5 with the encoder's bits in retrieval, the
  scorer and the decoder since submission 19 ([MIST fine-tune](../validation/runs/mist-finetune/INDEX.md)).
- **Separate identity head (E2, 2026-11-17):** class-1 embedding gain (332 held-out hit@1 .512 → .533) and a
  fingerprint tie, but its joint model lost de novo (p̂ .141 → .117, formula top-1 .917 → .785)
  ([overnight 2026-11-17](../validation/runs/overnight-2026-11-17.md)).
- **Peak cap at 150 with augmentation (E3, 2026-11-17):** novel recall +.006, inside the control spread; embedding flat
  ([overnight 2026-11-17](../validation/runs/overnight-2026-11-17.md)).

## Formula

- **MIST-CF as the formula step** (2026-11-14, released MassSpecGym weights): top-1 .79 against our encoder's .855 outside MassSpecGym on MIST-CF's element alphabet, .21 against .92 on our full candidate lists; fusion no better. Closed ([MIST-CF](../research/encoder/mist-cf.md)).
- **Formula draw split**, measured 2026-11-04 on `unfold-e5` (scratchpad `diag_draws_*.py`): the truth ranks first
  for 454 of 503 molecules, 2-5 for 32, 6-20 for 10, lower for 6, absent for 1; the top formula's probability is
  above .9 for 87%. Draws are with replacement from softmax(score), so 14.2 of 16 samples land on the truth on
  average. All 16 on the top formula adds 1.4% samples on the truth; spreading samples over ranks 2-5 raises coverage
  from .945 to .966 but costs 4-12 found molecules under an independent-sample model. Current rule kept; the formula
  headroom is ranking quality.

## Validation and tooling

- **Larger fine-tune validation:** built as the 2,008-molecule × 32-sample re-validation
  (`scripts/adhoc/validate_checkpoint.py`; [metric transfer](../research/evaluation/metric-transfer.md#6-when-the-503-molecule-read-is-enough)).
- **Diagnostic submissions:** spectral list only .156 (class 1 is about .17-.18 of the test), COCONUT first .306
  ([gap to the top](../research/review/2026-11-12-gap-to-top.md#diagnostic-submissions)). No de novo (sub 83, sub 69 with
  `--samples 0`) .438 against .455: de novo adds .017 on the board, closest to the bench-multims2 read (-.021).
- **Class 1 proxy** (hold out spectra of structures kept in training through another library): superseded by the
  [timsTOF evaluation set](../research/evaluation/timstof-eval-set/INDEX.md), whose cross-instrument spike-ins are class 1
  at test conditions.
- **Submission automation:** submissions run through the Kaggle Inference session with a staging folder, upload
  script and log per submission ([data registry](../data/registry.md)).
- **Prediction script hygiene:** `predict.py` now seeds torch (`inference/pipeline.py`), and submissions 1-10 ran it
  on the Kaggle T4 ([submissions](../research/evaluation/timstof-eval-set/INDEX.md)).
- **Refactor of 2026-11-05:** the SAFE, pointer and DreaMS removals above, plus the frozen kNN mode, with every config
  field, script and branch that only they used; duplicated training, data and inference code was merged
  (`training/losses.py`, `training/runs.py`), and maintained Python went from 7,621 to 6,212 lines. On CPU, in eager
  mode with fixed seeds, every behavioural check (model structure and initial weights, batches, losses and gradients,
  sampling, generation with and without FRIGID, validation logs, optimisers, the training scripts' trainers and
  outputs) matched the old code exactly, and both pretrained decoders loaded with the same missing keys;
  `torch.compile`, CUDA graphs and the GPU were not exercised. `outputs/backup-2026-11-05-before-refactor` is not the
  pre-refactor `src`: its `src` and `configs/baseline.yaml` predate joint hydrogens, while its `scripts/` and `docs/`
  match. The reference `src` is `outputs/training/pretrain-5m-rewire/code/enveda_casmi`. The CPU NaN those checks hit
  (the attention fast path under the `-inf` key mask) is avoided by `LightPeakEncoder`, which disables the fast path.
- **Exact hydrogen inputs**, built 2026-11-07. `implicit_hydrogens` (smallest allowed valence that fits the bonds,
  clipped at 3) gave methane's carbon 3 hydrogens, hypervalent iodine (`O=I(=O)c1ccccc1`, valence 3 or 5 in RDKit) 3
  instead of 0, and bracket P/S hydrides whose valence is above the smallest fit (`O=[PH2]O`, `C[SH2]C`) too few.
  `chemistry.graph_hydrogens` replaces it: iodine gets valences 1, 3 and 5, the smallest-fit counts are raised by
  valence steps until they reach the stored formula total, and the per-atom classes go from 4 to 7 (0-6, the largest
  valence), so nothing is clipped. Collate (`data/dataset.py`) passes the stored totals, FRIGID repair
  (`inference/generation.py`) the draft's own; a graph that cannot reach its total raises. `MAX_VALENCES` follows
  `ALLOWED_VALENCES` (iodine 1 to 5, used by the capacity input and the solver's slack fallback); hydrogen marginals
  are unchanged, padded with zeros. Decoders trained before it cannot be loaded: the hydrogen head and input embedding
  change shape. Checked against RDKit `GetTotalNumHs` (scratchpad `measure.py`): all 268,643 labelled structures are
  unchanged and exact before and after; 15,000 store rows, canonical tautomers in the cached atom order, exact after,
  6 molecules (11 atoms) wrong before. Cache samples of 200,000: 62 molecules (65 atoms, .031%) change in the 5M cache
  and 59 (60 atoms) in the full one, all hypervalent iodine; a 60,000-row store sample had 20 hypervalent iodines, one
  P hydride and no atom above 3 hydrogens. Not exact when the missing hydrogens could sit on more than one P, S or I
  atom: the lowest-index one takes them (`OP(O)CC[PH2]=O` is misassigned); no such molecule in the 415,000 sampled.
  Making that exact needs per-atom data in the caches. Decoding still builds molecules with RDKit's default valences
  (`molecule_from_graph`), so a sampled hydride loses its extra hydrogens.
