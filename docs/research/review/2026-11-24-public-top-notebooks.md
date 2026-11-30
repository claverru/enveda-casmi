# Top public notebooks, 2026-11-24

- **Only one step is a measured pair: the virtual natural-product tier, .505 → .509 (+.004)** [reported, same
  account]. It enumerates 47.7M one-step derivatives of the 710k candidate pool, scores them by fingerprint dot product
  and inserts the winners into existing lists.
- **NPX** (a learned natural-product prior on ranks 2-25) is worth .501 → .505 only page to page across accounts. On
  11-22 the same author's NPX "reached .500, not more" [reported].
- **Unlocking APRIOR at rank 1** (leaders with `library_max` ≥ .90 protected) gave +.004 on .501 but tied on the NPX
  base (.506 = .506) [reported]. It does not stack with NPX.
- **The ".515" notebook scores .509 on the board**, a tie: its extras are a .35 → .38 weight and two pieces that never
  run [code]. The board top is .509, about 11 notebooks tied.
- **No new .90 gate and no new forward-model scoping.** The new cut is the tier's `library_max` ≥ .825, and it scopes
  the tier to *confident* molecules, not weak ones.

Context: this follows the [11-22 pass](2026-11-22-public-pass.md), which covers the steps .495 → .501 (APRIOR, UNIQ, FR
after P5, E180X). Read-only: notebook sources only (the frozen .465 base decoded to text), nothing run. Real scores come
from the Kaggle Code page.

Notebooks (real public scores): *515* = `ozertuu/0-515-casmi26-dual-neural-physical-isomer` (.509); *509* =
`ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products` (.509); *506* =
`alexchilton/casmi26-0-506-what-moved-the-board-70-arms` (.506); *505* = `kozykappa/casmi26-lb-0-505` (about .505,
unverified); *frozen* = the .465 base embedded as `FROZEN_B64` in *515* cell 10.

Cells are the `#### CELL i` headers. Tags: **[reported]** a notebook's own claim or title, **[code]** read in the
source, **[est.]** my inference. Reference rows: our submission 38 .451, the ranker .449.

## Steps from .501 to .509

| Step | Notebook | Board delta | Source | What it is |
|---|---|---|---|---|
| NPX natural-product likeness | *505* (kozykappa), cells 21-22 | .501 → .505, page to page, not an on/off pair. *509*'s rerun of the stack without its own cell scored .505 (sub 58800618); 11-22 had this NPX at "reached .500, not more". The rank-1 swap may be the difference [est.] | [reported] | LightGBM on 1,043 stereo-free features, 25k NP-table structures against 25k `enveda-180`. Ranks 2-25 re-ordered by `-1.5 ln(rank) + .35 clip(logit p_np, ±4)`. Rank 1 swapped only if the leader has p < .02 and is in no NP table while a table NP with p > .6 sits at ranks 2-5. Switches itself off unless the held-out AUC is ≥ .90 and the median p on the 250 `enveda-np-examples` is ≥ .60 [code] |
| APRIOR may change rank 1, with a library shield | *506*, cell 51 table; code *506* cell 33 | +.004 on .501 (.505, sub 58757554); +.001 on .498; .506 on pablodiegoo v30, the same as v30's page, so +.000 on the NPX base | [reported] | `APRIOR_KEEP1 = False` plus `APRIOR_PROTECT_LIB = .90`: leaders with `library_max` ≥ .90 keep rank 1 [code]. The earlier gated version (APRIOR-G, fingerprint z gap ≤ .5) scored .459 (−.039) [reported, *509* cell 44] |
| pablodiegoo v30 base | *506* cells 0, 2; mass sync *515* cell 23 | page .506, +.001 over .505 (within ±.002 rerun noise) | [reported] | The .505 stack plus a dual-polarity neutral-mass sync: on molecules with both [M+H]+ and [M−H]−, ranks 2-25 more than 3 ppm from the consensus neutral mass (timsTOF −1.5 ppm correction) move to the end of the top 25 [code]. Its "dual-neural v1 + v80" 50/50 z-blend is not new: the .505 and .509 lines already carry v80 as the second scorer (`_swap_to_ours`, *505* cell 7) [code] |
| Virtual NP tier | *509* cells 0, 48-49 | .505 → .509 (+.004), the only paired step. Other bases: .492 → .500, no-ExtLib .485 → .493, .495 → .497, .500 → .501 | [reported] | [Q3](#3-the-virtual-natural-products-tier) |
| *515* extras | *515* cells 0-2, 35, 37, 50 | none: real .509, the same as *509* | [code] | NPX λ .38, `APRIOR_KEEP1` reverted to True, a dead E180X variable, an unused cache ([Q4](#4-what-515-adds-over-509)) |

Board-moving arms in the 70-arm table (*506* cell 51; deltas on fixed bases, all [reported]):

- **Gains above .002 (5 of 70):** ExtLib TAU .85 → .80 +.006; APRIOR rank 1 unlocked +.004; N-1c λ .25 → .35 +.004;
  `w_top` .25 / `w_mid` .75 +.004; engine-2 GBM depth 6 → 7 +.004 on one base, −.006 on three others.
- **Largest losses:** neural RRF weight .75 at offset 3 −.047; PubChem join −.035; V8 RR/BOTH isomer reranker −.020;
  `w_top` .35 −.020; every FPNet retrain swap −.007 to −.024, although the retrains were better offline.
- **Dropped offline:** cross-channel top-2 swaps on low-confidence molecules lowered held-out MRR by .018-.030.

## 2. The .90 thresholds

- **What `library_max` is.** Every gate reads it: the v4g engine's best library match per molecule.
  `V1FE.run(...)` returns `info['lib_max']` (*frozen* cell 39), it is stored as `BASE[mid][2]` and exported to
  `frozen_candidate_evidence.parquet` (*515* cell 10, `export_evidence.py`) [code].
- **The similarity behind it.** The engine code sits in an attached dataset, not in the notebook. The 11-16 read takes
  it to be spectral-entropy similarity over the base's 2.54M-spectrum train library, direct plus precursor-shifted
  ([gap ranking](2026-11-16-public-gap-ranking.md)); this pass did not re-check that.
- **The ExtLib overlay scores differently:** a √-intensity greedy cosine against `taeyangg4/casmi26-extlib-gnps-full`
  ([channel audit](2026-11-15-channel-audit.md)).

| Gate | Threshold | Where (*515*) | Tuned? |
|---|---|---|---|
| ExtLib overlay skips the molecule | `library_max` ≥ .90 (`EXTLIB_LIB_TAU`) | cells 1, 25 | LIB_TAU .90 → .95: .484 = .484 [reported] |
| ExtLib promotion to rank 1 / rank-2 hedge | ExtLib cosine ≥ .80 / [.72, .80) | cells 1, 25 | TAU .85 → .90 +.000, .85 → .80 +.006, .80 → .75 +.000; the hedge +.002; strict ≥ .95 .489 against .496 [reported] |
| N-1c network may not change rank 1 | ≥ .90 (`N1C_LIB_SHIELD`) | cells 1, 20 | no sweep |
| V8 mass rule on rank 1 | leader > 5 ppm and library < .90 (`MASS_LIB_TAU`) | cells 1, 18 | no sweep of .90 |
| Isomer reranker | leader ≥ .90 → `library_protected` | cell 15 | inactive: `V8 = 'MASS'` turns off `RR8`; RR was −.020 [reported] |
| Fragment-check leader move | leader library < .87 | cell 12 | no sweep |
| DocPrior spectral bonus | ≥ .78 (`LIB_HIT_GATE`) | cell 1 | .75 → .78 +.000 [reported] |
| APRIOR rank-1 shield (when unlocked) | ≥ .90 (`APRIOR_PROTECT_LIB`) | cell 31 | no sweep |
| PubChem tier merge | only below .90 (`LIB_TAU`) | *frozen* cells 26, 43 | [channel audit](2026-11-15-channel-audit.md); no new sweep |
| Virtual tier stratum | runs only if `library_max` ≥ .825, or ExtLib changed rank 1, or the molecule has a negative spectrum | *509* cell 49 (`strat: notrestpos`) | no sweep. Probes on the complement ("weak group", .127 of the .500 score) all scored zero [reported, cell 0]. No .90 shield: the tier can take rank 1 (margin 1.5) on library-locked leaders too [code] |

- **No NP promotion below .80.** `NP_PROMO_MARGIN = None` (off) in the .506 base; a .048 → .030 arm scored +.000
  [reported].
- **Forward models: soft scoping only, unchanged since 11-19.** In *frozen* cell 41, ICEBERG processes molecules in
  ascending `library_max` order, so low-match lists get it first under the time budget. It adds the PubChem-only
  candidates to its input only when `library_max` < .90. There is no hard skip of high-match lists, and the re-order
  stays a same-formula top-40 permutation ([11-19 read](2026-11-19-public-forward-models.md)) [code].

## 3. The virtual natural-products tier

*509* cells 0, 48, 49; helper modules base64-embedded in cell 49 (`vt_core.py`, `vt_runner.py`), plaintext in *515*
cell 50, byte-identical [code].

- **What it is.** Every structure in Ahmed Berat Özer's 710,701-structure pool (train, COCONUT, LOTUS) put through the
  45 single-step transforms of the pipeline's own `derive.py`:
  - a methyl, hydroxyl or acetyl on or off
  - a sugar on or off
  - one double bond more or less

  Products already in the pool are dropped, the rest stored mass-sorted (`casmi26-vt0`). Each row carries its number of
  pool parents, a transform bitmask and a PubChem flag [reported plus code]. Plain enumeration: no biosynthetic rules
  and no generative model.
- **Scoring.**
  - **Window.** Rows at −3.0 to +4.6 ppm of the precursor-derived neutral mass, about 2,800 per molecule [code;
    reported].
  - **Score.** `s = z(f·z) + .25 · learned prior`. `f·z` is the predicted fingerprint logits (the PubChem channel's
    A + B + fold-0 FPNet bank) dotted with each row's selected fingerprint bits, z-scored inside the window. The learned
    prior (`casmi26-vtlp`, one float16 per row) is the log-odds that the derivative is a real reported structure,
    trained leave-one-out on the pool. The transform-log-odds and parent-count terms exist but are set to 0
    (`W_TF = W_NP = 0`) [code].
  - **Shortlist.** Rows are deduplicated by metric key, pool keys are removed and the top 50 kept. The first 40 are
    re-ordered by `s + .125 z(scorer-v2) + .375 z(x1full)`; each keeps its own `s` for the merge [code].
- **Merging** (`merge`, mode `score`, [code]):
  - A tier candidate goes in front of pipeline answer *i* if `s_j > z_i + 1.0`, where `z_i` is that answer's f·z
    z-scored in the same window.
  - For rank 1 the margin is 1.5. At most 10 inserts per molecule.
  - Afterwards the 8 best tier candidates not yet placed fill from rank 3, or from below wherever the pipeline's own
    ranks 1-2 now sit.
  - It must run last: NPX run after it pushed the inserts down [reported].
  - Its gains land mostly at ranks 3-10 [est.].
- **Which class it helps.**
  - The tier holds only structures absent from the pool, so any hit is a derivative not in train, COCONUT or LOTUS:
    class 3, or class 2 if PubChem has it (`vt_pc`) [est.].
  - It runs only on molecules with `library_max` ≥ .825, an ExtLib change or a negative spectrum. The likely reason
    [est.] is that a .825-.90 library match there is an analogue whose one-step derivative is the answer.
  - Its own top 25 scored .000 on the weak group and .024 elsewhere; the weak group is "rank 1 or absent" (reversing
    its lists fell .127 → .006) [reported].

## 4. What *515* adds over *509*

*515* runs pablodiegoo's v30 (the *506* base) and appends *509*'s tier cell unchanged [code, diff of the sources]:

- **Kept from v30:** the dual-polarity mass sync and the Tier-2 ExtLib hedge, reverting *506*'s one change (back to
  `APRIOR_KEEP1 = True`, cell 1).
- **NPX λ .35 → .38** (cells 1, 35): "verified by dennis6886 on the public leaderboard", no number given [reported].
- **"E180X 1.1 multi-library exemption"** (cell 37): `_EX_COMMON_MIN = 2` is assigned and never read, so E180X runs as
  1.0 [code].
- **"Quantum linalg cache"** (`ozertuu/quantum-sim-linalg-cache`, cell 2): globbed and its file name printed, nothing
  else. "Physical isomer" in the title is the old fragment check [code].
- **LOTUS** (`qwertykeypadapple/casmi26-lotus-candidates`), inherited from v30 (*506* attaches it too), not new.
  Cell 18 reads `candidates_lotus.parquet` for the DocPrior's NP flag and a 15 ppm backfill of lists shorter than 25;
  *509* does not attach it, so both skip there [code].
- **Virtual tier:** identical `VT_RULE`, `VT_CFG` and modules [code].

Net: real .509, a tie with *509*. Nothing in it is a measurable gain.

## 5. The scorers

All are the sanpier/bgunshui public kit `SpectrumCandidateModel` (`vt_kit_model.py`; *515* cell 10
`neural_scores.py`) [code]:

- **Architecture.** A transformer over up to 96 peaks with Fourier m/z and intensity features. A CLS token carries
  metadata (precursor, collision energy, mode) and an adduct embedding.
- **Outputs.** A normalised embedding contrasted against an MLP over a Morgan fingerprint of the candidate, plus a
  fingerprint head.
- **Score.** `cos/temperature + fp_score_weight · (P·F)/fp_bits`, averaged over every query spectrum.

| Scorer | Training | Use |
|---|---|---|
| `sanpier/casmi-spectrum-model-v1` | public kit | the pipeline's v1 |
| `popwenman/casmi26-scorer-train-v80` | the kit, 80 epochs on train (val MRR@25 .660 [reported, *506* cell 2]) | 50/50 per-molecule z-blend with v1 on ranks 2-25 (the .480 lineage) |
| `bgunshui/casmi26-scorer-v2-model` | the kit | virtual-tier re-order, weight .125 |
| `ishankarnick/casmi-scorer-x1full` | the kit on train only, bgunshui's code | virtual-tier re-order, weight .375 |

None is a cross-encoder or uses candidate peaks; replacing v1 with a retrained model lost (−.020) and only blending
helped (+.001) [reported, *509* cell 7].
