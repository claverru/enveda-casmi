# Data for the one-model ranker, 2026-11-18 (second pass)

Which data the [one-model ranker](../encoder/one-model-ranker-design.md)
([code notes](../../validation/runs/one-model-ranker/implementation.md)) should train on, as arms for the overnight queue.
It replaces the first pass of the same day. Read-only: code, docs, logs, manifests, notebook sources and six web
pages; nothing run, no parquet opened. Tags: **[code]** read in `src/enveda_casmi/` or `scripts/`, **[local]** in
our docs, logs, manifests or board scores, **[reported]** stated by a third party, **[inference]** my reasoning or
arithmetic. The .02 bar is about 4.5 points of class-2 MRR [local, ranker ideas]. Model arms on the same caches
(D, B, E, G) are in the sibling [ranking literature](2026-11-18-ranking-literature.md) review.

## Verdict

- **The gap is which molecules train the ranker, not how many spectra exist.** Tier A is 16,305 molecules, half
  or more of them Enamine screening compounds, with about 1,500 to 4,157 natural-product truths, at most 136 of
  those on timsTOF. The board's class 2 is timsTOF and put at about 80% COCONUT [local estimate, class-2 gap]. The
  library holds up to 56,894 non-Enamine COCONUT molecules; tier A uses 3-7% of them
  ([counts](#what-trains-the-ranker-today-counted)).
- **The rest are shut out for three input families only.** Predicted peaks, the fingerprint inputs and the de
  novo scalars need out-of-fold upstream models. Raw peaks and arm D's analogue tokens need none: the search is
  entropy matching on peaks, direct and shifted [code, `inference/analogues.py`]. That witness is the public
  line's class-2 base [local, [public essence](2026-11-18-public-essence.md#1-independent-witnesses-against-one-reading)].
  On that path any library truth can be made novel by masking its relatives in the analogue store.
- **One external source was closed on a formality.** Multiplex: 80,262 structures no upstream model saw, CC0 1.0
  on its four MassIVE records [reported, read today]; 8,122 are pool rows, the board's class-2 kind [local].
- **Three training arms, none behind a read.** Only [arm 2](#2-class-2-and-class-3-worlds-without-enamine-truths)
  trains tonight without new code. [Arm 1](#1-library-wide-relative-masked-lists-as-the-start-of-arm-d) needs arm
  D, arm B's `match` family and half a day of code; [arm 3](#3-multiplex-truths-that-no-upstream-model-saw) half
  a day of code and 2 h of GPU. Tonight their builds start: the library set and search, the Multiplex set. No
  size is measured; each arm states its nearest measured precedent and the read against it.
- **Kept closed** ([why](#closures-challenged-and-kept)): simulated queries, pool self-supervision, a two-tower,
  MSn trees, public-notebook data.

## What trains the ranker today, counted

| Fact | Number | Source |
|---|---|---|
| Tier A | 14,277 training + 2,028 held-out molecules, from the 19,487 structures all three fine-tunes held out, minus MassSpecGym's training fold | [local] `logs/tier-a-set.log`; [code] `build_crossencoder_lists.Select` |
| Enamine share | "half `enveda-180`" before the MassSpecGym filter, which cannot remove Enamine compounds, so half or more after it | [local] [bets](../encoder/forward-model-bets.md); [inference] |
| Natural-product truths | at most 4,157 (the mined COCONUT molecules of the 20k, 25%); about 1,500 (9%) if the filter cut them as it cut the mined held-out set, 190 of 512 kept. At most 136 have timsTOF spectra. The split's own count is not on disk | [local] [COCONUT refit](../../validation/runs/class2-ranking/class2-coconut-refit.md), `reference-crossencoder-stage1.json`; [inference] |
| The library | 268,643 structures, 22,673 in COCONUT; `enveda-180` 181,874 with 46 in COCONUT. Non-Enamine (structure, library) pairs: 142,815, of them COCONUT 56,894 (by-library table summed; before adduct filters, so upper bounds) | [local] `outputs/analysis/database-membership/membership.md` |
| Cross-instrument structures | 4,868 with timsTOF and other-instrument spectra, 188,131 other-instrument references | [local] [stage 4](../encoder/stage4-ranker.md#measured-2026-11-11-cross-instrument-class-1-supply) |
| Families that need tier A | predicted peaks (GLACIER fine-tune); probabilities, flags, encoder tokens, spectral scalars (joint encoder, MIST); de novo scalars | [code] `store.py`, `model.py`; [local] design §3 |
| Families that need no fold | raw peaks, condition, mass error, priors and `bank`; arm D's analogue tokens. They do not need the MassSpecGym block either: it exists for the released GLACIER and MIST weights | [code] `model.query_memory`, `analogues.molecule_analogues`, `sets.blocked_structures`; [inference] |
| Public rankers' rows | about 143,000 candidate rows, 31 features (about 2,500 lists at their median of 56 [inference]); their analogue score alone reads .521 ↑ on 250 natural products, their fingerprint alone .468 | [reported] prvsiyan and analog-ranker notebooks |

## Gaps, ranked by expected board value

| # | Gap | Mechanism on a class-2 truth | How deep learning uses it | Value [inference] |
|---|---|---|---|---|
| 1 | **The model-free witness has no training set of the board's kind.** Novel truths have no analogue at Tanimoto ≥ .7 by definition (best of 80: .428 against .764 for the rest) [local, [analogue channel](../encoder/analogue-channel.md)]; tier A's natural products are few and its timsTOF queries are Enamine | Arm D learns how far a query's library analogues vote for a candidate. Tier A teaches that on close relatives and drug-like lists; on the board the analogues are distant, and analogue-favoured wrong candidates cost slots (submission 25: 8.7 of 25 slots, −.014 [local]) | Pretrain the stream on the library's natural products with truth and relatives masked: [arm 1](#1-library-wide-relative-masked-lists-as-the-start-of-arm-d) | +.01 to +.03 over D on tier A |
| 2 | **Half the class-2 and class-3 lists are Enamine truths.** 46 of 181,874 `enveda-180` structures are natural products [local]. In tier A timsTOF means Enamine, and the instrument is embedded on every predicted-peak token [code, `model.predicted_tokens`] | Trust in each witness on a timsTOF query is set where GLACIER is at its best (half its fine-tune molecules are `enveda-180`, truth entropy .705 there [local, bets]) and on drug-like windows | Remove them from the two worlds: [arm 2](#2-class-2-and-class-3-worlds-without-enamine-truths) | −.01 to +.02 |
| 3 | **Truths are seen the wrong way round.** The joint encoder's starting weights saw tier A; the decoder never saw its structures. A board class-2 truth is the reverse: spectra unseen, structure a decoder pretraining row [local, design §3, [E180 replay](../evaluation/timstof-eval-set/e180-replay.md#e180-replay-set)] | Flags are cleaner and the de novo share of a pool truth lower in training than at serving [inference] | Real spectra of unseen pool rows: [arm 3](#3-multiplex-truths-that-no-upstream-model-saw) | 0 to +.02 |
| 4 | **A labelled candidate is judged by the encoder's cosine alone** [code, `store.SCALARS`]. timsTOF query against other-instrument references: hit@1 .564 ↑ in the mass window against .934 within one instrument kind [local, [same molecule](../encoder/same-molecule-and-conditions.md), `ft-gate-h`]. A labelled isomer leads 46-69% of the rows where a COCONUT truth is beaten [local, class-2 gap] | The truth loses to a measured wrong structure whose spectrum is merely similar | Not drafted: a parity item for arm D, which should keep the identity entries it zeroes as an own-reference similarity scalar (the stack's `library_shifted`, second input by gain [local]). No gain over the stack is shown: a lock at library similarity ≥ .9 read .564 → .562 [local] | parity |
| 5 | Prior strength; query cut to 4 spectra × 32 peaks | No data identifies the first (arm G's board-set scale). The second is not a data gap: training molecules average 7.3 spectra, the test median is 3 [local, [multi-spectrum](../encoder/multi-spectrum-signal.md)] | — | < .005 |

## Overnight experiments

Read for all, as the design's §5: held-out novel class-2 MRR@25 ↑ and own minus rolled against the named control;
class 1, class 3 and validation board-like as breakage checks; then one board slot per arm with the user's
approval. Build rates are tier A's on the RTX 3090 (16,305 molecules: encode 458 s, pool 643 s, pool names
3,599 s, masked draw 7,239 s; GLACIER 621 pairs/s) [local, `logs/chain-tier-a.log`, `glacier-rate-b256.json`]. A
training is 20-25 min [inference, the design's estimate].

### 1. Library-wide relative-masked lists as the start of arm D

- **Change.** One pretraining pass of arm D's stream on a second set, `library`, then D's own training on tier A
  from that checkpoint. Control: D trained on tier A only. The sibling review left this second change open.
- **Set.** Every non-Enamine (structure, library) molecule with a test-adduct spectrum whose structure is in
  COCONUT, plus the 4,868 cross-instrument structures as timsTOF queries: at most 60,000 molecules [inference].
  Out by metric key: fold-0 validation, tier A's held-out split, the external sets. No MassSpecGym block.
- **Lists, with no model in them.** Labelled ∪ COCONUT rows of the ±10 ppm window (median 31.5-46 [local,
  class-2 gap]) plus the 8 window structures with the highest `sim³ × Tanimoto`, D's analogue decoys. Class-2
  world only: the truth's rows leave the analogue store, and in half the lists so does every analogue at
  Tanimoto ≥ .7 to the truth (search 80, keep the first 8 that pass). That makes the truth novel, as the
  board-like rows are [local, [board-like metric](../evaluation/board-like-metric.md)].
- **Priors and `bank` are off in the pass.** Every truth is a labelled, documented structure among pool rows, so
  with them on provenance solves the lists (.94 against an honest .55 in the public simulation [reported]).
- **Files.** `build_crossencoder_sets.py`: stage `library`, the `Control` stage without its tier-A-source and
  MassSpecGym exclusions and with the COCONUT filter. `build_crossencoder_caches.py`: D's `analogues` stage with
  the relative mask; a `window` stage from `PoolIndex`, as `inference/analogue_list.py` of
  `outputs/kaggle/variant-analogue-list/overlay` does. `train_crossencoder.py fit`: `--init`, and
  `--exclude '["predicted","flags","encoder","novo","match","priors"]'` (`match` is arm B's family; the
  Bernoulli term is off on this set). Half a day of code after D [inference].
- **Data.** On disk: `data/prepared/spectra-v3-9f0d26c510ae`, `structures-v2-8b38dd6ea23b`,
  `retrieval-v1-62af54aa18f0` (pool rows), `outputs/bundles/gate-512-b3-gated-full/analogues` (references).
- **Cost.** Search 41 ms a query spectrum on a T4 [local,
  [inference speed](../../engineering/kaggle-inference-speed/measurements.md#gpu-analogue-search)]: 1.4 h for 60,000 molecules × 2
  spectra, less batched. Lists: CPU minutes. The pass, 2 stream tokens a candidate: under 15 min [inference].
- **.02 because.** Analogue features added to a linear scorer: MRR in list .752 → .797 ↑, hit@1 on novel
  molecules .534 → .585 ↑ [local, analogue channel]. The public analogue score alone beats their fingerprint
  alone (.521 against .468) [reported]. Ranker rows moved another team more than its model (.061 against .014
  [reported, [forum](2026-11-18-forum-board-tracking.md) row 3]). Library evidence fitted with the truth present
  cost .07-.30 with it absent [reported, forum row 8]; every list here has it absent.
- **Against.** The same features lost on the natural products of the timsTOF set at fixed weights (.806 with,
  .864 without) [local, analogue channel]. 13,737 honest extra rows left a linear scorer level (timsTOF set
  .862 → .857) and lifted only an MLP (.775 → .846) [local,
  [stage 4](../encoder/stage4-ranker.md#measured-2026-11-11-cross-fitted-ranker-data)].
- **Read on the pass itself.** Own minus rolled on a held-out tenth; near zero means the path was not learned.
- **Risks.** The window lists are not the served lists and class 1 is not in the pass; D's training on tier A
  afterwards has to restore both, so read class 1 first.

### 2. Class-2 and class-3 worlds without Enamine truths

- **Change.** `batches.training_plan`: the class-2 and class-3 pools keep molecules whose `library` is not
  `enveda-180` (a column of `molecules.parquet` [code, `sets.write_set`]). Class 1 keeps them: the visible test
  is `enveda-180`. A removal on tier A as built; no cache change. Control: `full`. One training, tonight.
- **.02 because.** Our one transferring refit moved rows toward the board, +.020 [local, submission 4]. Held-out
  Enamine compounds ordered three rankers opposite to the board while natural products ordered them right, and
  the rows moved more than the model (.061 against .014) [reported, forum rows 3-5].
- **Against and risks.** Another team decides on Enamine structures only and reports the right sign every time
  [reported, forum row 6]. The two worlds fall to about 6,000 molecules [inference] and timsTOF class-2 queries
  become rare; one epoch saturated the first head [local, postmortem], so size is the smaller risk.

### 3. Multiplex truths that no upstream model saw

- **Change.** `full` plus one training source. Control: `full`.
- **Data.** `data/external/multiplex/*.mgf` (522 MB, on disk): 80,262 new structures, 203,175 spectra on test
  adducts, positive Orbitrap; 8,122 pool rows and 72,140 outside the pool [local,
  `outputs/experiments/database-members/banks/report.json`]. CC0 1.0 on MSV000098628, 637, 639 and 640
  [reported]. First the 8,122 pool rows, in the class-2 world.
- **Files.** `scripts/tools/build_multiplex_replay.py` (the `build_e180_replay.py` rules over
  `probe_external_banks.multiplex_records`); `build_crossencoder_sets.py external --source multiplex`, then the
  shared stages. `train_crossencoder.py fit`: a second `--root`, whose lists train with priors off
  (`drops[:, 3]` forced [code, `batches.py:229-232`]) and with same-formula candidates at Tanimoto ≥ .8 to the
  label left out of the softmax. Half a day of code [inference].
- **Why those two rules.** The truths are synthetic conjugates of unknown documentation, so the lists must teach
  nothing about priors (submission 17, −.011 [local]). The label is the expected product among positional
  isomers: 42% of spectra have five or more known ones [local,
  [external spectra](../external-spectra.md#multiplex-synthesis-library)].
- **Cost.** About 2 h of GPU for 8,122 molecules (masked draw 1 h, predictions 45 min) [inference from tier A's
  rates], then one training.
- **.02 because.** A ranker scored with a model other than the one its rows came from lost .017 [reported, forum
  row 14]; tier A's rows come from an encoder that saw their truths and a decoder that did not. The only other
  unseen pool-row truths on disk are E180's 1,894, Enamine, truth listed for 513 of 1,954 [local].
- **Against and risks.** The honest-rows read of arm 1. Orbitrap, positive only, narrow conjugate chemistry.
  Labels wrong beyond positional isomers teach noise: read the 25% of spectra with no known isomer apart. The
  72,140 outside the pool are class-3 truths, built only if this arm reads above `full`.

**Order.** The design's seven trainings, then arm 2; the `library` set, its search (once D's stage exists) and
the Multiplex set are built meanwhile. Arm 1 follows D; arm 3 follows its build.

## Closures challenged and kept

| Closure | Verdict |
|---|---|
| Tier A is the only training set; tier B waits for a final joint | Holds for three families. Reopened for the model-free one (arm 1) |
| Analogue tokens (kill list) | The killed tokens were the candidate's own neighbours, query-blind (.132 own, .137 rolled [local]). D's are the query's analogues; a rolled query changes them |
| Multiplex: licence unverified | CC0 1.0 on the four records. Reopened (arm 3); its class status matters to the bank, not to training |
| Honest extra rows do not help | Measured for a linear scorer and it stands there; an MLP used them [local]. The main risk of arms 1 and 3 |
| Simulated queries (`glacier-pool-coconut-finetuned`, 416,232 structures; `comparator/spectra-finetuned`, 620,858) | Kept. The query and the truth's predicted tokens come from one model, so they match by construction. With that family dropped, what is left is the encoder on simulated spectra, where three tries failed (washed out, −8 points, +.5) [local]. It reopens only with a second forward model |
| Self-supervision over the 86M pool | Kept. The candidate side is exact already (bits, formula, predicted peaks). The one target a pool offers, which rows look like truths, is provenance: it leaks in simulation [reported] and was refuted on the board [local]. The pool's use is decoys (arm 1) |
| Contrastive two-tower | Kept. The fingerprint is that tower [local]; the public dual encoder is worth +.006 to +.014 at rank weight .25 and −.02 alone [reported] |
| GLACIER 2-fold for honest predicted peaks library-wide | Not now: 2 h a fold, and fold models are weaker than the served one [inference]. After arm 1 reads |
| MSnLib MSn trees; MassBank 2026.03; unlabelled timsTOF runs; E180 not in train; public-notebook datasets | MSn: CC BY 4.0 [reported], Orbitrap, days of preparation. MassBank: 2,880 test-adduct spectra, CC BY-NC mixed in. Pseudo-labels: 0 to +.02 [local]. E180 stays the external read. Notebooks: small ranker tables, non-commercial licences [reported, local] |

Web pages read: MassIVE MSV000098628, 637, 639 and 640 (`massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=…`,
each "CC0 1.0 Universal"); the [Multiplex preprint](https://www.biorxiv.org/content/10.1101/2025.11.18.689170v1.full)
and the [GNPS library page](https://external.gnps2.org/gnpslibrary) (neither states a licence).
