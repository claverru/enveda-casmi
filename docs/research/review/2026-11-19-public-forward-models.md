# Forward models in the public notebooks (review, 2026-11-19)

Do the best public notebooks use ICEBERG and GLACIER, with which weights, and how? Read-only survey of the 52
notebook folders in the three local snapshots plus the weight datasets' Kaggle pages. Nothing was run and no
embedded blob was decoded. Our use for comparison: [forward models](../encoder/forward-models/INDEX.md),
[forward-model bets](../encoder/forward-model-bets.md).

Tags: **[code]** read in a notebook or dataset file; **[reported]** the author's claim; **[inference]** mine.
Paths: `PN` = `outputs/analysis/public-notebooks`, `PN15` = `…-2026-11-15`, `PN16` = `…-2026-11-16`;
`gluz-data` = `PN/dmitriigluzdov_casmi-26-the-data-behind-spectra-to-structures/*.ipynb`;
`gluz-main` = `PN/dmitriigluzdov_casmi-26-from-spectra-to-structures/*.ipynb`;
`h494` = `PN16/heliosli_casmi26-0-494-new-public-dataset/*.ipynb`;
`a59` = `PN16/alexchilton_casmi26-0-492-what-moved-the-board-59-arms/*.ipynb`.

## Verdict

- **Yes, all of them, and all the same way.** 38 of the 52 notebooks, every one at .48-.494, embed one frozen base
  (`FROZEN_SHA256` `d1e757c2b7…`, "the public 0.465 pipeline notebook, byte for byte" [reported, `h494`]); its
  plaintext is taken to be `gluz-data`, the notebook that scored .465 [inference; the blob was not decoded]. Their
  forward-model code is that base's; the overlays add a vote and features, not a new model [code, hash sweep over
  all `*.ipynb`].
- **Released weights in every local notebook.** One package each by Ahmed Berat Özer, version 1, never updated:
  ICEBERG 2.1 `msg_all` (generator + intensity) of 2026-09-26 and GLACIER MassSpecGym `ckpt/glacier.pt` of
  2026-09-28, "stripped" ms-pred checkpoints [reported, dataset READMEs; no checkpoint hashed]. No local notebook
  mentions fine-tuning a forward model [code, grep outside the blobs].
- **A fine-tuned ICEBERG is public, outside our snapshots:** `hjyact/casmi26-timstof-iceberg` (2026-10-28, MIT,
  1,050 downloads, 3 kernels). Released generator kept, intensity network fine-tuned on the competition's timsTOF
  spectra (two checkpoints, ranks averaged); it reorders the top 20 of a finished submission by
  `1/(3 + r_list) + .5/(3 + r_ICE)`. On its two held-out 400-query sets: released ICEBERG −.018 / −.004, fine-tuned
  +.030 / +.018, both checkpoints +.036 / +.017 MRR@25 [reported, dataset page]. No board figure and none of our
  52 notebooks attach it. This is the same recipe as our
  [ICEBERG intensity fine-tune](../encoder/forward-models/iceberg.md#iceberg-intensity-fine-tune-2026-11-19).
- **heliosli's "ICE-T fullT"** (.494 notebook) is an own ICEBERG package (`fullT/ckpt/gen.pt`, `inten.pt`,
  `icet_cond.py`) feeding a learned rank-1 judge; probably a timsTOF fine-tune too [inference from the name and
  its natural-product remark]. Its package is not among the notebook's attached datasets and its public copy holds
  "initialized demo weights", so as published the stage fails closed and changes nothing [code, reported].
- **What they do that we don't:**
  1. **Slot-preserving within-formula reorder**: a forward model only permutes same-formula candidates among the
     positions they already hold. Ours reorders the top 25 and the leader's same-formula union freely.
  2. Forward scores as a **support and veto vote on rank-1 changes** proposed by another witness. Our nearest
     piece is rule 6's confident-leader lock.
  3. **[M+NH4]+ / [M−H2O+H]+ spectra as [M+H]+ proxies** for GLACIER (+.008 [reported]) and **ICEBERG where
     GLACIER is blind** ([M+Na]+ without [M+H]+, +.003 [reported]).
  4. Forward scores on **proposals before the merge** (the PubChem list, before its slots are assigned).
- **What we do that they don't:** a fine-tuned GLACIER (theirs scores [M+H]+ only, restricted for +.006 because
  the released weights hurt elsewhere), negative-mode adducts, five match statistics, a fitted fusion, a
  same-formula pool union far wider than their 40 to 60. Their separable forward-model steps are each +.003 to
  +.013 on the board [reported]; ours is +.035 in one. **No local notebook has a better forward model than ours;
  the differences are in where the score may act. The one thing public and unmeasured by us is a timsTOF
  fine-tuned ICEBERG fused by rank.**

## Notebooks

One row per distinct forward-model use. Clones are named in the row they copy.

| Notebook (board) | Models, weights | Candidates scored | Adducts, energy, similarity | How the score enters | Budget | Reported gain |
|---|---|---|---|---|---|---|
| **Shared base**: `gluz-data` (.465), same settings in `gluz-main` (.455), `PN/canqiang_…e006…` (.440), `PN/avazaku_casmi26-evidence-lab`, `PN/evgendvorkin_enveda-casmi-2026`, `PN15/kingdamon_…wsp-dual-encoder…` (canqiang and kingdamon predate the proxy step) | ICEBERG 2.1 `msg_all` and GLACIER MassSpecGym, released, `ahmedberatozer/casmi26-iceberg` v1 and `casmi26-glacier` v1; attached directly (canqiang, kingdamon `kernel-metadata.json`) or through `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` [code; inference for the re-bundle] | Per molecule: main-list top 60 ∪ second-engine top 40, kept only if the formula occurs at least twice; plus the 25 PubChem proposals when library match < .9. Molecules without a library match go first [code, `gluz-data` cell `v43-110`, `fuse.py`] | ICEBERG: positive [M+H]+, [M+Na]+. GLACIER: [M+H]+ only. Each spectrum's own adduct, instrument (Orbitrap or QTOF token) and the 5 eV bucket of its mean energy; no energy → 20/40/60 merged. Entropy similarity, entropy-weighted, .01 Da or 20 ppm, top 256 peaks, .2% floor; mean over the molecule's covered spectra [code, `gl_runner.py`] | (a) PubChem list: `z(fingerprint) + 1·z(ICE) + 1·z(GL)` within formula, top 25, before the slot merge. (b) Final 40 fused identities, within formula, slot-preserving: `z(fused) + 1·z(GL)`; ICEBERG only where GLACIER has no score; MetFrag-lite at .5 where neither. Main-list ICEBERG fusion is off (`BASE_ICE = False`, `CELL19_ICE = False`). Groups need 2 finite scores; z uses the group's sd [code] | ICEBERG 5,400 s, GLACIER 4,000 s, proxies 1,200 s, each a subprocess that stops cleanly; computed on the hidden test, nothing precomputed. README estimate 25-30 min on a T4 for 400 molecules [code, reported] | ICEBERG +.013 and GLACIER +.006 (in-code note); ladder: GLACIER +.007 (.366 → .373), GLACIER alone in the final pass +.007 (.415 → .422); real ICEBERG on the main list −.009 to −.015 (b420 .402 against b416 .417) [reported, `gluz-main` §14 and cell `v43-110`] |
| **Proxy step** (in `gluz-data`, avazaku, evgendvorkin and the frozen base; from seyitkaangunes and flexonafft) | Same GLACIER | Molecules with no [M+H]+ spectrum but an [M+NH4]+ or [M−H2O+H]+ one | Spectrum relabelled [M+H]+: precursor shifted to M + 1.007276, peaks from 1.5 Da below it dropped. One prediction per distinct energy bucket, merged. [M+Na]+, [M+K]+, [M−2H2O+H]+ never proxied | Enters (a) and (b) as GLACIER scores, jointly with ICEBERG for these molecules. Proxies where a real [M+H]+ exists: −.047 on their bench, not done [code, `gluz-data` lines 2841-2870 of the converted text] | 1,200 s | +.001 alone, +.008 with the joint reorder (.456 → .464) [reported, `gluz-data` §14] |
| **Fragment-check overlay** (Roman Tamrazov's, carried by all 38 frozen-base notebooks, `PHYSICAL = True` in the 12 of `PN16`: heliosli .486-.494, alexchilton .487-.492, subsh2004 .492, mathleteutd .492, adityaraj0612, ozertuu, mizeroluckygall, heetp0, rogersjohnson, huangkx666, mohitnehete2005, lucifer19, zz3t3rn41, guhongbin, youyouwou, bgunshui, prvsiyan, flexonafft, pablodiegoo, evgendvorkin EDA, romantamrazov) | No new prediction; reads the base's `ICE_SCORES` and `gl_of` | The final 25 | — | **Vote on rank-1 moves.** A same-formula challenger from ranks 2-6 needs engine top-5 support or a forward model scoring it at least as high as the leader, and is vetoed if a forward model scores it .35 lower (second rule: −.025 / −.30). Also `ice_z`, `gl_z`, `ice_missing`, `gl_missing` among 29 features of the leader-safe reranker [code, `a59` `simulator_vote`, `source_votes`, `BASE_FEATURES`] | none | not isolated; the fragment check with leader moves is +.005 (.472 → .477) [reported, `h494` §7] |
| `PN16/subsh2004_…imperial-gold-network-synergy-lb-0-492` | as overlay | final 25 | — | Adds raw and z-scored `ice`, `gl` to a second learned model (`R_MODEL`, 24 features) [code] | none | not stated |
| `h494` (.494) and `PN16/heliosli_0-494-repull` | Base, plus **ICE-T fullT**: own ICEBERG generator and intensity checkpoints with ms-pred source and a cp313 runner, in `heliosli/casmi26-m5-v2d` (public copy: demo weights, "not a reproduction of 0.494") [code, `m5_manifest.json`; reported] | Rank 1 against ranks 2..25 (10 if time is short) of each list, lists ordered by a confidence gate | "every candidate at every test spectrum", batch 1; details inside the package | Predictions and MAGMa structure records become evidence units for five fold models (M3) giving z(challenger over rank 1); swap to rank 1 above a threshold (3.38; 5.0 on natural-product lists, where "ICE-T errs 5-10x more"). Separately `ice_top/gap/na`, `gl_top/gap/na` are features of the list-confidence gate [code, `h494` cells "M5 part A" and `GP1_CFG`] | 9,000 s, ends by hour 7.9. Package `casmi26-m5-v2d` is not in either copy's `kernel-metadata.json`; a missing package prints "failed; the submission is unchanged" [code] | ".495" in a code comment for one setting; no isolated figure [reported] |
| `a59` arms and `gluz-main` §13 (board tests of variants) | Same released weights | — | — | — | — | GLACIER [M+H]+ only +.006 to +.008; union of engine-2 candidates into the simulator input +.010; "ICEBERG where GLACIER is blind" +.003; weights 1.0 → 1.5 +.000 to −.020 (five unexplained rows); GLACIER at every stepped energy −.004; MSEntropy centroiding .000; fragment score added to ICEBERG −.001; CFM-ID 4 LOTUS spectra .000 at weight .25, −.018 at 1.0 [reported] |

No forward model: `PN/sanpier_pubchem-neural025-lb-0-466` (own spectrum-structure model),
`PN/beraterolelk_…`, `PN/haideptry_…`, `PN/inversion_…`, `PN15/bill123987_rr8train`,
`PN15/seanconnolly_…` [code, zero mentions]. `PN/heliosli_happy-to-make-the-dataset-public…` (hash `aa1a43cd…`) and
`PN15/theomainetucker_…` (`f9db4428…`) embed other versions of the same base [inference from their credits and
identical overlay strings].

## Patterns

- **One implementation.** Everything descends from Ahmed Berat Özer's v4f-v4h (2026-09-26/28). Later authors
  changed where the scores apply, never the models. The weights are the ones we measured as "released" (GLACIER
  [M+H]+ isomer RR .643 against .713 fine-tuned; [bet 1](../encoder/forward-model-bets.md#bet-1-readouts)).
- **They learned on the board that released weights are narrow.** GLACIER off every adduct but [M+H]+ (+.006);
  ICEBERG off the main list (−.009 to −.015 when on); heavier weights lost; heliosli switches its judge down on
  natural products. Each step removes the model from a place where it was wrong.
- **Within-formula, slot-preserving.** The score is z-scored inside a same-formula group of the top 40 or 60 and
  the group is permuted in place. Class 1 is protected by construction when the library truth has no same-formula
  rival in the window, and a wrong forward preference cannot push a candidate below a different formula.
- **Weight 1 on z, unfitted.** No learned fusion; raised from .5 to 1.0 once (v4l, .380 [reported, `gluz-main` line
  1245]) and not beyond.
- **Scored set is wider than the final list:** main 60 ∪ engine-2 40 ∪ PubChem 25, so the forward model orders
  proposals before a gate decides their slots.
- **As a vote.** In the .47+ line the forward models' only new role is to confirm or veto a rank-1 swap proposed by
  the fragment check and the neural scorer.

## Against our use

| | Public | Ours (fine-tuned GLACIER, top 25 + same-formula union) |
|---|---|---|
| Weights | Released ICEBERG `msg_all` + GLACIER (fine-tuned ICEBERG only in `hjyact`'s dataset) | GLACIER fine-tuned on our spectra; released ICEBERG as rule 6 ([M+H]+, half GLACIER's weight); ICEBERG intensity fine-tune .630 against GLACIER .712, not packaged |
| Adducts | GLACIER [M+H]+ (+ NH4 and water-loss proxies); ICEBERG [M+H]+, [M+Na]+ as fallback | [M+H]+, [M−H]−, formate, chloride natively; no [M+Na]+, no proxies |
| Energy | Spectrum's own, 5 eV buckets; 20/40/60 merged if missing | 20 and 40 eV grid, nearest |
| Match | Entropy similarity only | Five statistics |
| Fusion | `z + 1·z` inside formula groups, positions kept | Fitted weights per regime over the top 25 and union, free reorder |
| Rank 1 | Changes only through a multi-witness vote | Open to the rerank outside the matched regime; rule 6 keeps a leader with probability ≥ .5 |
| Applied to | PubChem proposals pre-merge, final 40 (formula groups of the main 60 ∪ engine-2 40), rank-1 vote | Top 25 plus the leader's same-formula pool members (up to 2,000) |

Not reproduced here and worth a check against our own numbers [inference]:

- **Rank fusion of a timsTOF fine-tuned ICEBERG** (`hjyact`): its reported sign flip from released to fine-tuned
  (−.018 → +.030) matches our GLACIER experience, while our own intensity fine-tune moved isomer RR only .607 →
  .630. The two reads differ in fusion (rank against entropy weight) and in the list being amended.
- **Slot-preserving within-formula reorder** as the form of our rerank: the cheapest of their differences, and it
  targets the class-1 loss our free reorder showed (.736 → .720 with released weights).
- **[M+NH4]+ / [M−H2O+H]+ handling.** Their proxy trick exists because the released GLACIER has one adduct; ours
  is trained on all ten, so the question is whether our rerank already averages those spectra or leaves them out.
- **[M+Na]+** stays uncovered on both sides in practice: their ICEBERG fallback is worth +.003, our reads put both
  models below the fingerprint there.

## Checks on our earlier notes

- [`public-notebooks.md`](../public-notebooks.md) "ICEBERG fullT predicts every candidate at every test spectrum":
  right as a quote of the code comment, but fullT is heliosli's own ICE-T package, not the shared
  `casmi26-iceberg`; its published weights are placeholders and the package is not attached.
- Same document, "Same-formula isomers … +.02 on their ladder": not checkable as one number. The reported steps
  (ICEBERG +.013, GLACIER +.006/.007, [M+H]+ only +.006 to +.008, proxies +.008, fallback +.003) come from
  different lineages and partly from switching ICEBERG off, so they do not add; +.02 to +.03 net is a fair
  reading [inference].
- [`public-essence`](2026-11-18-public-essence.md) "no forward-model veto" in the rank-1 gate: confirmed, and it is
  also a support condition (engine top-5 support or a forward model at least level with the leader) [code, `a59`].
- Same document, "forward-model quality: ours probably at least as good": holds for every local notebook
  (released weights); `hjyact`'s fine-tuned ICEBERG is the one public model not compared.

## Not reached

- Notebooks newer than 2026-11-16, and the 3 kernels using `hjyact/casmi26-timstof-iceberg`: the kernel listing
  API returns 401, kernel pull 403, and notebook pages an empty shell.
- `hjyact`'s files (README 404; description read) and any board score for it.
- `heliosli/casmi26-m5` (403); only the manifest of `casmi26-m5-v2d` was read, not the tar contents
  (`icet_cond.py`, `m5_icet_worker.py`), so ICE-T's adducts, energies and similarity are unknown.
- `ice_runner.py` and the checkpoint files of `casmi26-iceberg` (README and `fuse.py` read); samanyu1808,
  wangpenghua and ahmedberatozer v7c notebook pages (known only through the credits and arm tables above).
- Other forward-model packages seen in the dataset search and not opened: `prvsiyan/casmi26-forward-reference-stack`,
  `seyitkaangunes/casmi26-glacier`, `studyexchange/enveda-casmi26-s46-iceberg-assets` (all described as MassSpecGym
  weights), `bivelio/casmi26-glacier-public-inference`.
- Reached, anonymous: `GET /api/v1/datasets/view/<owner>/<slug>`, `/api/v1/datasets/download/<owner>/<slug>/<file>`
  and `/api/v1/datasets/list?search=…`.
