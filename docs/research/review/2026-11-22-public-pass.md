# Public notebooks and forum pass, 2026-11-22

Read-only pass over the Kaggle Code tab, forum and public board, 2026-11-22 about 22:00 UTC. New since the
[forum sweep of 11-18](2026-11-18-forum-board-tracking.md) and the
[notebook reads of 11-16 and 11-19](../public-notebooks.md). Sources: the 498 notebooks run since 11-14 (CLI listing; nearly all forks of one stack), 51 pulled sources (text
only, nothing run), all 177 forum threads listed and 26 of the 31 active since 11-17 read with comments (not read:
D/759222, D/760327, D/760137, D/758596, D/759873, none of them host or method threads by title), the public board
download. Ideas only; none of their code, weights or datasets is ours to ship.

Links: `D/<id>` = `https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<id>`,
`K/<ref>` = `https://www.kaggle.com/code/<ref>`. Tags: **[board]** the author's public score for one submission,
**[offline]** their local read, **[host]** organiser statement, **[code]** read in our repository, not run,
**[inference]** mine. All board figures are other teams' reports, unverified by us.

## Verdict

- **Nothing new measures .01 on the board.** The public line went .495 → .501 in four steps of +.001 to +.003
  (about 125 public molecules; one rank 2 → 1 move is .004; reruns differ by .002).
- **The one lever near .01 is old and still unbuilt here:** reference spectra from outside `train.parquet` at
  inference. Switching it off costs the public line .007, measured on two bases. The hosts cleared Multiplex for
  this use on 11-21, which was the answer our backlog entry waited for. Our shipped bank holds labelled spectra only.
- **One new signal fits the ranker as an input:** the likelihood of the molecule's observed adducts under each
  candidate (+.003 [board]). It is idea 10 of the [ranker ideas](2026-11-17-ranker-ideas.md#10-the-adduct-set-as-evidence),
  never run.
- **Rank 1 moved by soft evidence keeps losing in public** (−.039, −.004), as in our submissions 35 and 37. The one
  counterexample is inside rerun noise: the adduct prior free at rank 1 except for leaders with a library match
  ≥ .90, +.001.
- **Hosts said nothing new about the hidden test** (class mix, instruments, adducts, energies). They answered about
  twenty compliance questions on 11-21 and 11-22.

## Ideas, ranked

Reference rows: our champion stack, submission 38, public .451; our ranker, submission 41, .442; best public
notebook .501; board top .552.

| # | Idea | Source, reported | Why it transfers to the ranker | Tried here | Cost |
|---|---|---|---|---|---|
| 1 | **Outside reference spectra at inference** (Multiplex ALL, MassBank, GNPS, MoNA, MSnLib): a test molecule whose structure has a public spectrum outside `train.parquet` becomes a class-1 case | [K/goodpjw2008/enveda-casmi-stack-aprior-uniq-lb-0-498](https://www.kaggle.com/code/goodpjw2008/enveda-casmi-stack-aprior-uniq-lb-0-498): overlay off .495 → .488; [K/omerfarukmerey/casmi26-0-500-aprior-stack-fr-after-p5-tail](https://www.kaggle.com/code/omerfarukmerey/casmi26-0-500-aprior-stack-fr-after-p5-tail): off .496 → .489, and matches kept only at cosine ≥ .95 also .489 [board]. Their library is 198,581 spectra, 194,652 of them Multiplex ALL | As bank rows, not an overlay: the spectral list and the measured-peak tokens then cover unlabelled structures, and the ranker learns when a .80-.95 match is the answer. The whole public gain sits in that band, where submission 41 demotes exact matches (visible .822; fold-0 exact copies .950 → .815). The public on/off does not separate new reference structures from simply trusting .80-.95 matches; the second part needs no new data and is [queue arm 3](../../validation/runs/one-model-ranker/fold0-arms.md#gpu-queue) | No. [Backlog](../../backlog/untried-ideas.md#inference-only-tools) entry "External and newer public spectra as bank references" waited on the Multiplex ruling; [ranker queue](../../validation/runs/one-model-ranker/fold0-kernel.md#kernel-and-board) lists MassBank and the GNPS delta as board-only. The exported bank is labelled-only: 2,490,309 spectra in `casmi-joint-novo-roles`' manifest, `bank_rows` reads `labelled_spectra` [code], against the [data-splits](../../data/data-splits.md) plan of Multiplex no-isomer rows in the shipped bank | CPU hours to parse and dedupe, 20-50 min to encode [est., ranker queue], then a re-export of the joint's bank (`export_joint.py`) and a rebuilt bank-references store; no fold-0 read possible, one board slot. Risk we measured: lists changed at inference without a refit lost .014 and .031 (submissions 25, 26) |
| 2 | **Adduct-pattern likelihood** (APRIOR): a model of P(adduct observed \| structure) fitted on the 182,941 `enveda-180` molecules; each candidate scored by the log-likelihood of the molecule's recorded adducts. Extension: a regressor of log base-peak intensity per adduct | Same notebook: ranks 2-25 only, .495 → .498, same score on a second account; weight .65 or .75 → .499 against .498 and .500 bases; a gated rank-1 version .459 [board]. Held-out AUC [M−H]− .946, formate .903, [M+H]+ .824, [M+Na]+ .751; over-confident on the 250 `enveda-np-examples`. Intensity: true structure above 68.3% → 70.5% of same-formula isomers [offline, [K/mathleteutd/casmi26-aprior-base-peak-intensity-prior](https://www.kaggle.com/code/mathleteutd/casmi26-aprior-base-peak-intensity-prior)]; no isolated board figure | A candidate prior column (four to seven probabilities) beside the condition token's adduct set. Today the candidate reaches the ranker as flags on the query's top 64 predicted bits, predicted peaks and database priors ([inputs](../encoder/one-model-ranker-design.md)), so its acid and base groups are visible only when the query's bits name them. Training size is not the obstacle: folds 1-4 hold about 50,600 molecules, most of them `enveda-180`, the public model's size. It separates functional-group isomers (acid against ester), which fingerprints and predicted peaks confuse least, so the gain may overlap. Base-peak intensity is not in the condition token | No run recorded ([idea 10](2026-11-17-ranker-ideas.md#10-the-adduct-set-as-evidence): "under 1 h") | CPU about 1 h for the model and the column, one 25 min fit; readable on fold 0 |
| 3 | **Test-set neighbour network with known-structure anchors** (D-L1): test molecules linked by modified cosine ≥ .6 share their top-5 candidates; train consensus spectra join as nodes; mass-difference edge weights; two propagation steps | [K/taeyangg4/casmi26-lb-0-495-network-fr-p5-tail](https://www.kaggle.com/code/taeyangg4/casmi26-lb-0-495-network-fr-p5-tail): λ .35 network .490 → .494, anchors and second step .495; rank-1 lock off .491 [board]. Earlier: λ .25 / .35 / .40 / .50 = .488 / .492 / .490 / .484 | A list-level input: tokens for the top candidates of the query's spectral neighbours in the test set. No public or local signal sees other test molecules today | Not built ([channel audit](2026-11-15-channel-audit.md), rated +.001; [ranker ideas](2026-11-17-ranker-ideas.md) row "test-set network") | 1-2 days of code [est.]; fold-0 read only by treating the read fold as one test set |

Below .01 and close to things we measured; listed so nobody rebuilds them:

| Idea | Source, reported | Ours |
|---|---|---|
| E180X: `enveda-180` structures outside COCONUT, LOTUS and NPAtlas go to the end of every list | goodpjw2008, +.001 (.498 → .499; .500 → .501) [board] | Submission 38 (labelled decoys out of open lists) +.001; `no-enamine-e4` worse by 4.2 points board-like ([follow-ups](../../validation/runs/one-model-ranker/tier-a-followups.md)) |
| NPX: learned P(natural product \| structure), COCONUT / LOTUS / NPAtlas against `enveda-180` | [K/kozykappa/casmi26-0501-0502-e180x-npx](https://www.kaggle.com/code/kozykappa/casmi26-0501-0502-e180x-npx): "reached .500, not more" [board, second-hand] | NP-likeness and COCONUT fields: no gain ([data rules](../../data/data-rules.md)) |
| UNIQ: one structure leads at most one test molecule | four variants, all .495 → .495 [board] | — |
| FR 3-25 learned fragment re-ranker; P5 tail (generated analogues into ranks 3-25); FR after P5 | +.001; +.002; +.001 to +.002 [board] | Forward models cover the first; analogue list −.014 (submission 25) |
| Neutral-loss rules as candidate rewards | [K/coltondowning/neutral-losses-dont-rank-candidates](https://www.kaggle.com/code/coltondowning/neutral-losses-dont-rank-candidates): P(group \| loss) at most .41, every rule loses to mass order [offline] | — |

## Negative results worth keeping

- **Rank 1.** APRIOR allowed to change rank 1 through a gate: .498 → .459, about nine wrong leaders, after reading
  best offline. Network lock off: −.004. Their reading: the stack's leader carries evidence the challenger's
  model does not see [board, goodpjw2008, alexchilton].
- **A strict library match is as bad as none.** A held-out replay of the overlay called 9 of 11 promotions at
  cosine .80-.95 wrong; the board gave .489 strict against .496 loose. timsTOF test spectra match a library
  spectrum of their own structure at lower cosine than library spectra match each other [board, omerfarukmerey].
  It bears on the ranker's class-1 arm ([queue arm 3](../../validation/runs/one-model-ranker/fold0-arms.md#gpu-queue)).
- **`enveda-180` as references does not pay.** 3,719 Zenodo Enveda-180 structures absent from train as overlay
  references: .490 → .490 [board, taeyangg4]. Promoting matches from extra libraries, `enveda-180` among them:
  .492 → .478 [board, second-hand: goodpjw2008 quoting flexonafft v5/v6, whose current version no longer shows it].
  Flag for arm 3's `--own-reference`; no verdict.
- **Which library carries the overlay's gain is not isolated.** The swap to the Multiplex-heavy rebuild scored
  .487 → .487, and 1,653 added rows of structures outside train were flat too.
- **Documentation features, again.** A from-scratch pipeline scored .904 offline and .219 on the board with
  popularity, COCONUT and annotation features; .806 and .289 without
  ([K/muhakabartay/casmi26-why-your-cv-lies-cpu-only-pipeline](https://www.kaggle.com/code/muhakabartay/casmi26-why-your-cv-lies-cpu-only-pipeline)).
  Its second finding is a check for us: within-list rank features with ties broken by row order passed the prior
  to a ranker trained without it (.15 of a .742 offline score).
- **Board probing in public [unverified].** A set of notebooks of 11-19 (`diff-g1` to `g4` and a placebo; `g1` read) swaps ranks 1 and 2 on
  eight named molecule ids and asserts 400 rows ([K/rogersjohnson/casmi26-diff-g1](https://www.kaggle.com/code/rogersjohnson/casmi26-diff-g1)).
  That only informs if the ids exist in the hidden set, which the hosts denied for the visible ids (D/745715); no
  result is published.
- **67 one-knob arms** on fixed public bases: 4 gained more than .002, the largest +.006 (overlay threshold
  .85 → .80); 38 fell ([K/alexchilton/casmi26-0-499-what-moved-the-board-67-arms](https://www.kaggle.com/code/alexchilton/casmi26-0-499-what-moved-the-board-67-arms)).

## Facts

### Host statements since 11-17 (Marie Killian unless noted)

| Statement | Where, date |
|---|---|
| GNPS MULTIPLEX-SYNTHESIS-LIBRARY-ALL "as an external reference spectral library at inference time", with URLs, checksums and build script published: "That is fine." GNPS-NIST14-MATCHES is an approved source too. The question was about inference; training use rests on D/750330 | D/757307, 11-21 |
| A PubChem depositor flag that includes the NIST Mass Spectrometry Data Center is allowed: "If this information is available through PubChem, then it is allowed" | D/760328, 11-21; D/744470, 11-22 |
| Non-commercial data (CC BY-NC) is allowed in prize-eligible solutions; MassSpecGym is allowed | D/744470, 11-22; D/760376 |
| Public checkpoints and datasets may be used unchanged if the training code and permitted data are available; reproduction within "a reasonable delta", not bit-identical; intermediate artifacts must be reproducible | D/760397, D/753775, D/753662, D/756893, D/748882, 11-21 and 11-22 |
| Official DreaMS `ssl_model.ckpt` is allowed | D/760397, D/754610 |
| ICEBERG PubChem atlas permitted with the retrieval code; ICEBERG predicted spectra allowed as training data | D/745134, 11-17 |
| COCONUT allowed; historical CASMI records permitted | D/759916, D/760376 |
| Fingerprint index lists shipped in datasets need a stated selection rule | D/758233, D/754610 |
| LLMs are allowed, "including sharing competition data and code with them" | D/760683, 11-22 |
| One disqualified final submission does not disqualify the other; leaderboard position reflects eligible submissions only | D/753502, D/756893 |

Unanswered: which key the class-3 lookup used, full InChIKey, first block or metric key (D/761105, 11-22); a
request to close new public notebooks (D/761119, 11-22).

### Participant claims about the test [unverified]

- The hidden molecules come from biological extracts measured in the `enveda-180` campaign; `enveda-180` itself
  holds 4 of 151,885 LOTUS structures, 46 COCONUT structures and none of the 250 `enveda-np-examples` (goodpjw2008).
- The visible test keeps about half of each molecule's spectra: 3.0 a molecule against 6.3 in `enveda-180`;
  [M+H]+-only molecules 64.5% against 55.4%. This is the visible file, not the hidden one; an absent adduct is
  weak evidence (goodpjw2008).

### Board, 2026-11-22 22:03 UTC

| | Public ↑ | Earlier |
|---|---:|---|
| Rank 1 | .552 | .549 on 11-15, .540 on 11-11 |
| Rank 2, 3, 5, 10 | .542, .539, .530, .521 | |
| Gold line (rank 21 of 5,801 teams) | .511 | .503 at rank 20 on 11-15 [second-hand] |
| Top 5% / top 10% | .500 / .496 | silver line .488 on 11-15 [second-hand] |
| Best public notebook | .501 (36 teams at .501, 216 at .500, 399 at .495) | .494 on 11-16 |
| Submission 38 | .451, rank about 2,713 | |

- Titles such as ".505+" and ".520+" are targets; the pages score .500-.501.
- The top 60 teams wrote none of the 498 notebooks run since 11-14 and no forum topic. In the 26 threads read,
  two of them commented: rank 22 (.510), "You do not need NIST or any additional data for a better score"
  (D/744470, 10-09); a member of rank 40 asks about the public Engine-1 weights, so that team runs the public
  stack (D/748882, 11-05). What the top ten use is unknown.

## Lines in other documents this pass makes stale

Not edited here:

- [Closed ideas](../../backlog/closed-ideas.md#retrieval-and-ranking), external spectra entry: "pending a forum answer on
  Multiplex" is answered (D/757307).
- Same file, depositor priors, and [ranker queue](../../validation/runs/one-model-ranker/fold0-arms.md#gpu-queue) arm 4: "never the NIST
  depositor" is stricter than the hosts' ruling (D/760328).
- [Data splits](../../data/data-splits.md): "Multiplex enters the shipped bank with its no-isomer rows only"
  does not match the exported bank (2,490,309 labelled spectra).

## Routes

- `kaggle kernels list --competition … --sort-by dateRun` (5 pages of 100) and `--sort-by scoreDescending`;
  `kaggle kernels pull -m` for sources; `kaggle competitions leaderboard --download` for the board.
- Forum: anonymous `POST /api/i/discussions.DiscussionsService/GetTopicListByForumId` with body
  `{"forumId":11293906,"page":n}` (any sort field returns "Bad request") and `GetForumTopicById` with
  `includeComments`, XSRF cookie from one page load, 3.5 s between calls, no 429 in about 40 calls.
