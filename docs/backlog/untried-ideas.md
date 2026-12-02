# Untried ideas

Ideas not yet run, with the evidence behind each. Built, measured or dropped ideas are in
[Closed ideas](closed-ideas.md); active work is in [Ongoing work](../ongoing/INDEX.md). Board values are public
leaderboard MRR@25; "board-like" is the [validation metric that tracks it](../research/evaluation/board-like-metric.md).

## Top priority: GLACIER and ranker training fixes (2026-12-02)

Both come from agent reads checked against the code; the measurements are local, none has reached the board. Both can
run locally the same day: the ranker change needs no rebuild (about 40 min training plus 15 min scoring on the 3090),
GLACIER fold 0 about 3 h (1.4 h training, store about 1.5-2 h), folds 1-4 about 12 h more.

1. **GLACIER: sqrt targets, a separate enveda-180 instrument token, a bigger peak budget with 60 eV**
   ([diagnosis](../research/encoder/forward-models/assessment.md#natural-product-bottleneck-and-what-could-fix-it-2026-12-02)).
   - Evidence: GLACIER trains on linear max-normalized intensities with plain cosine (`glacier/training.py`
     `cosine_loss`), while the released ms-pred GLACIER uses sqrt intensities (`ms_pred/common/misc_utils.py:2210`).
     The base peak dominates, and the minor fragments that separate isomers barely count. On ranker-wrong fold-0
     COCONUT, taking sqrt of 100 predicted peaks raised GLACIER's truth-over-best-rival preference from 61.5% to
     73.1% (n=52), but only 47.2% to 48.3% at 16 peaks (n=176, another subset). It cost enveda-180 57.7% to 53.8%.
   - The store keeps 16 peaks at 20 and 40 eV only (`crossencoder/store.py:38`, 32 per pair on disk). Peaks 17-100
     carry 32-41% of the matched intensity on glycosides and molecules of 600 Da or more. 30-39% of test and bench
     spectra are at 60 eV; on bench-multims2 60 eV spectra, scoring at the spectrum's own energy lifts entropy
     similarity .327 to .447.
   - 85% of the QTOF training rows are enveda-180 (`glacier-fold0-fixed/data.json`). Scoring real timsTOF
     natural products (reframe-timstof, n=89) as Orbitrap raised entropy .507 to .548.
   - Every earlier GLACIER fine-tune kept linear cosine, hard bins and the shared QTOF token.
   - Cost: five fold trainings plus five store rebuilds, then a ranker retrain. The wider store widens the ranker's
     input, so extra peaks could go to pass 2 (top 40) only.
   - First check: fold 0 on GLACIER's own reads (OOD strict, reframe timsTOF, inner-fold-0 COCONUT preference) before
     folds 1-4.
   - Built 2026-12-02 and reverted after the no-go (never committed): sqrt targets in `cosine_loss`, and a
     training-only enveda-180 token (5th one-hot column started as QTOF's; step-0 parity with the released model exact). `read_glacier_ood` takes `--peaks`, `--energies` and
     `--power`. Launch script `outputs/training/logs/glacier-fold0-sqrt.sh`.
   - Baseline reads of `glacier-fold0-fixed` (`forward-models/reads-sqrt-gate`), glacier score / strict / reframe
     timsTOF / ext NP / e180 timsTOF ↑: 16 peaks at 20, 40 eV .586 / .566 / .577 / .592 / .596; 100 peaks at 20, 40,
     60 eV .599 / .580 / .589 / .606 / .609; the same with post-hoc sqrt .604 / .588 / .599 / .615 / .593; released
     GLACIER at 100 peaks .539 / .530 / .574 / .546 / .448. The retrain has to beat the post-hoc sqrt row (strict
     .588) at 100 peaks without losing e180; otherwise only the wider stores are worth building.
   - Fold 0 retrained 2026-12-02: strict .588 (a tie), e180 .617, ext NP .589 against .615; own diagnostic
     shows no gain over the old model read in sqrt space and no QTOF fix ([result](../ongoing/glacier-sqrt.md#fold-0-result)).
     No-go for the retrain; the wider store on the current fold GLACIERs remains.
   - Store scale: the ranker takes the square root of stored predicted heights (`crossencoder/model.py`, as for raw
     query heights), so a sqrt-trained GLACIER's raw outputs would reach it as intensity^0.25. Square them back
     before storing unless a read says otherwise; the launch script also reads the new model squared (`--power 2`).
   - The in-training reads (`finetune_glacier.py` `Reads`) still score 16 peaks at 20 and 40 eV; harmless for the
     fixed 1-pass fold-0 run, but a cooldown pick or early stop would use that budget. A soft-bin or entropy loss and a hard-isomer contrastive stage come after, if this clears.
2. **Ranker: the full list in pass 1, the live top 40 in pass 2, and a clean class-1 pool**
   ([training-process read](../research/encoder/one-model-ranker-design.md#training-process-refinements-2026-12-02)).
   - Evidence: training lists are hard lists (`crossencoder/batches.py` `hard_rows`): the truth, spectral and de novo
     candidates, the bit-match top 31, then a random fill to 64. About 70% of class-2 lists get no fill, so the ~65
     tail candidates appear about 3.3% of the time while a tail truth always does. That makes a tail candidate about
     13× likelier to be the truth than in the full list, and it hides 93% of tail decoys ranked high by
     fingerprint and 47% of same-formula COCONUT isomers. At inference the full list (median ~145) goes through: 38%
     of pass 2's top 40 on COCONUT come from that tail, and 14-18% of wrong COCONUT picks too.
   - Matched draws (`MATCHED_SHARE` 0.3) shrink COCONUT lists to a median of 10-14.
   - Class 1: the unconditional same-adduct filter (`store.py` `trainable`) drops 46% of non-copy class-1 lists;
     with structure balance, exact copies make up 50% of class-1 draws. Keeping enveda-180 only in class 1 (the clean
     setup) makes a timsTOF query read as class 1 (52% vs 13%).
   - Change: drop `hard_rows` and matched draws for two-stage training; pass 1 (no GLACIER, 2 tokens a candidate)
     ranks the full list, pass 2 takes its live top 40. In class 1, gate same-adduct, drop exact copies and
     enveda-180. Measured as 4-8% more tokens per batch; no cache rebuild.
   - Differs from `whole-lists-e4` (.430 local, never submitted), which ran one pass with GLACIER on every
     candidate.
   - Mixed K (`--train-tops`) did not lift COCONUT (`clean-ts-kmix`, [ranker queue](../ongoing/ranker-queue.md)),
     consistent with the hard lists being the cause rather than K.
   - Next after it: put the MassSpecGym-train natural products back into classes 2 and 3 with pass 1's loss only
     (about 10.7k more COCONUT structures; fold-0 candidate rebuild about 1.8 h).
   - **Settle after items 3-5:** this item's class-1 pool changes overlap item 4's instrument fix, and it was written
     for two-stage training, which item 6 parks.
3. **Board test: S90 with the ranker's instrument flipped QTOF→Orbitrap at inference** (sent to the Submission
   session 2026-12-02, user-approved).
   - Evidence (S86-S91 forensic read): `--dropped-libraries enveda-180` drops enveda-180 from classes 2 and 3 only
     (`train_crossencoder.py`), so with structure balance a timsTOF query reads as class 1. On timsTOF the sampled
     class-1/2/3 shares are .524/.325/.152 against R_0-R_4's .053/.481/.466.
   - The test is all timsTOF, encoded as QTOF.
   - Flipping only the ranker's instrument token in S90's checkpoint lifts local reads: reframe-timstof undocumented
     .662 to .711, reframe-timstof all .861 to .889, e180-replay class 2 .185 to .196 (bank share at rank 1 15.5% to
     12.4%).
   - GLACIER keeps the real instrument. No training needed.
4. **Ranker without an instrument input, plus `--wide-match`, one pass** (clean recipe otherwise).
   - Remove the instrument from the ranker's condition vector and from the peak tokens' instrument embedding, with its
     proxies (energy summary, spectrum count, timsTOF share): `--blind-instrument`, first run `clean-blind` without
     wide-match ([ranker queue](../ongoing/ranker-queue.md)). GLACIER stays instrument-conditioned. This changes what the model sees rather than filtering data; dropping enveda-180
     from class 1 too would remove the only timsTOF class-1 data, and data filters have lost on the board.
   - Add the wide match statistics ([wide store and statistics](../ongoing/glacier-sqrt.md#wide-match-statistics-2026-12-02-written-tables-building)).
   - Gate before submitting, from the forensic read: reframe-timstof undocumented above .711, multims2-unseen above
     .136, e180-replay class-2 bank share at rank 1 below 8%, and a QTOF→Orbitrap flip delta near zero.
   - About 40 min a run, no cache rebuild beyond the wide-match tables.
5. **Average the planned fold rankers per unit before the five-unit RRF** (S89's lift: .411 to .421 over S88), on
   item 4's recipe.
6. **Two-stage stays parked:** S91 (`clean-ts-k40`) lost .044 against S90 (.373 vs .417).
   - Pass 1 has no GLACIER and cuts to 40 from a median of ~145 candidates while training saw hard lists of about 64.
     On e180-replay class 2 the truth's top-40 coverage fell 92.4% to 88.9%, and bank decoys in the top 40 rose
     12.5% to 26.9%.
   - Revisit only after items 3-4, with whole lists in pass 1 (item 2); `--wide-match` gives pass 1 a GLACIER
     signal.
   - The read that a one-pass run of the two-stage checkpoint is also bad does not prove shared-weight poisoning:
     that mode was never trained.

## High priority: fundamental changes from the public notebooks (2026-12-02)

From the [fundamental-ideas read](../research/public-notebooks.md#fundamental-ideas-for-our-setup-2026-12-02) (agent,
numbers spot-checked against the notebooks). The public board has about 130 molecules (`ishankarnick` .512 notebook:
rank 1 alone scored .464, ranks 1-2 .500, all 25 .509), so one molecule moves it by roughly .004-.008.

1. **Train the ranker on cross-instrument natural-product matches.** `yuna5577`'s leak-free benchmark: timsTOF
   natural products matched against libraries from other instruments get the answer first 86.8% of the time (97.3% on
   enveda-180 queries), and with the answer removed from the library the match rule still promotes a wrong structure
   for 32% (4% on enveda-180). In our five fold packs (320,796 lists) the board's case, a timsTOF natural-product query
   against references from other instruments, is rare: enveda-180 lists are all timsTOF, but only 4.6% of the other
   141,103 have mostly timsTOF spectra; 7.8% of lists are exact copies. So the ranker learns how much to trust a match
   mostly from enveda-180, where a strong match nearly always means the truth. Change: weight or build class-1 training
   lists towards timsTOF natural-product queries with only other-instrument references (hide the truth's
   same-instrument references), and average library similarity over all query
   spectra (zero for unmatched ones) instead of the best. Keep enveda-180 out of classes 2 and 3 (the
   [clean ranker](../ongoing/ranker-queue.md)). First check: a cross-instrument class-1 read slice on inner fold 0,
   then one retrain on the five packs.
   **Reference check (2026-12-02, CPU).** Of the 166,326 class-1 lists in the five packs, 53% are enveda-180 and 97%
   of those have no reference outside enveda-180 (truth match median .54). COCONUT lists (47,791) almost never have a
   timsTOF query (1.2%); 83% see only other-instrument references, with the truth matching at median .96. The
   board's case, a timsTOF query with only other-instrument references, is 2,948 lists (1.8%), and only 716 of them
   are natural products (`gnps` 540, `enveda-np-examples` 176). References here are spectra of the same structure in
   other libraries, which approximates what each fold's bank holds. So reweighting alone cannot teach the board's
   case; it needs more timsTOF natural-product queries (script
   `outputs/training/logs/class1_reference_check.py`).
   **Class-2 natural-product breakdown (2026-12-02, clean ranker, inner fold 0 of the five packs,
   `outputs/training/logs/class2_np_breakdown.py`).** Undocumented novel COCONUT class-2 lists (n = 343, so about
   ±.03): truth at rank 1 in 52%, ranks 2-5 in 19%, ranks 6-25 in 12.5%, below 25 in 5%, not listed in 11%. The
   loss is mostly ranking. When the truth is not first, the winner has the truth's formula in 90% of lists but is
   structurally far from it (Tanimoto median .30, only 6% at .7 or more); 31% of winners come from the library
   spectral list and 24% from de novo. On enveda-180 the winners are close isomers (Tanimoto .62, same formula 99.7%,
   84% from de novo). So on natural products the ranker cannot tell distant same-formula isomers apart, and library
   matches sometimes push a wrong isomer to the top.
   **GLACIER on those isomers (2026-12-02, `outputs/training/logs/class2_glacier_check.py`).** Matched-peak cosine
   (0.01 Da) between the query and GLACIER's predicted spectrum, averaged over the query's conditions, truth against
   the rival (the winner when the ranker is wrong, rank 2 when it is right). On natural products GLACIER fits poorly
   and cannot separate them: where the ranker is wrong it prefers the truth in 48% of lists (n = 126), with fits of
   .30 against .29; where the ranker is right, 59% (n = 179, .44 against .35). On enveda-180 the fits are about .62
   and GLACIER prefers the truth in 57-64%. So for natural-product isomers the forward model, not the ranker, is the
   bottleneck: a better natural-product forward model is the lever (the ICEBERG-distilled GLACIER idea under
   [Retrieval](#retrieval); the public `exp355` ICEBERG + GLACIER isomer step gave +.003).
2. **A full-pool derivative and analogue channel with parent-spectrum evidence, replacing `derivatives.py`.** Public
   gains: the virtual natural-product pool +.004 to +.008 (`ishankarnick` .509), parent spectra +.001 to +.002, the
   analogue channel +.005 (`josepedrosolano/casmi26-v66ag`, .517). Ours searches 40 fingerprint-cosine parents with no
   plausibility prior. Extends lever 3 below (1-step derivatives, recall gate passed) with a learned plausibility prior
   and parent-spectrum similarity as ranker inputs, not overrides. First check: recall@25/@50 on the 329 missing
   fold-0 class-3 COCONUT truths, current against full-pool.
3. **Natural-product recall before the ranker.** `preranker.json` cuts 85.8M PubChem and COCONUT structures to 100
   with a linear formula using unsigned ppm error and no natural-product priors, blind to timsTOF's about −1.5 ppm
   shift. Change: a pre-ranker with signed ppm error and COCONUT, LOTUS and NPAtlas membership (overlaps lever 4 below,
   which targets the ranker's priors rather than recall). First check: truth recall in the top 100 on masked class-2
   `enveda-np-examples`, current against the new pre-ranker.

## High priority: one-model ranker gap-closing queue (2026-11-25)

Ordered levers adapted from the top public notebooks (real board ceiling .509 vs our best ranker submission 53 at .449; [public top notebooks](../research/review/2026-11-24-public-top-notebooks.md)) to our one-model deep ranker. None requires retraining the joint model, encoder, decoder, MIST, or GLACIER; all sit downstream of the joint pack and retrain only the ranker (~25 min).

| # | Lever | Est. board ↑ | Component(s) affected | Retrain / new store needed |
|---|---|---:|---|---|
| 1 | Direct raw peak-to-peak library matching (`train + ExtLib`) — **validated on fold 0 (2026-11-25): `+1.5 ± 0.2` unbiased, `+0.9 ± 0.4` truly clean vs sub 53; pending board** | +.020 to +.035 | `crossencoder/` (`library_match.py`, `model.py`), `predict_ranker.py`, Kaggle `bank_peaks` | Done on `fold0` (`fold0-libmatch-cool-e3-0.5`; [ranker queue](../ongoing/ranker-queue.md)); remaining: visible replay + Kaggle `bank_peaks` upload. |
| 2 | Cross-mass library analogue propagation (±200 Da) — **validated on fold 0 (2026-11-25): `+0.4 ± 0.1` over `libmatch`, `+1.9 ± 0.2` over baseline, `+1.6 ± 0.5` truly clean vs sub 53** | +.010 to +.025 | `crossencoder/analogue_match.py`, `build_crossencoder_caches.py`, `predict_ranker.py` (reuses `bank_peaks/`, zero new Kaggle datasets) | Done on `fold0` (`fold0-libmatch-anamatch-constant/checkpoints/epoch-6.ckpt`; [ranker queue](../ongoing/ranker-queue.md)); ready for board or Wave B. |
| 3 | 1-step biosynthetic derivatives (`Virtual NPs` / `P5 Tail`) as a 4th candidate channel — **CPU recall gate PASSED (2026-11-25): 41.6% strict 1-step recall on missing class-3 novel COCONUT truths (`16.7% → 51.4%` upper bound)** | +.006 to +.020 | Candidate generation (`Candidates` + derivative store/generator), `predict_ranker.py`, shared GLACIER store (`predict_missing`) | Gate passed; next: derivative store + rebuild `candidates` + incremental GLACIER + Wave B ranker fit (~25 min). No joint or de novo rebuild. |
| 4 | Natural-product source priors (`NPX`, LOTUS, NPAtlas, `enveda-180`) + NP-aligned training / decoupled prior head (+ signed −1.5 ppm mass error) | +.005 to +.015 | `crossencoder/priors.py` (sidecar prior table + LightGBM `NPX`), `training.py` (NP reweighting or decoupled prior head), `predict_ranker.py`, Kaggle priors dataset | Ranker retrain (~25 min) + rebuild `priors/` (~30–60 min CPU) + update Kaggle `casmi-ranker-priors` dataset. *(Only needs `candidates`/de novo/incremental GLACIER if un-banning `massspecgym_train` NPs from class 2/3.)* |
| 5 | Two-pass transductive test-set neighbour network (`Omni-Adduct N-1c`) | ≤ +.005 | `crossencoder/` (`batches.py`, `model.py` analogue/network inputs), `predict_ranker.py` (two-pass inference loop over `test.parquet`) | Ranker retrain (~25 min) + within-fold spectral graph & Pass-1 OOF cache on `fold0` (~15–30 min). No new Kaggle reference store (computed live on `test.parquet`). |

1. **Direct raw peak-to-peak library matching (`train + ExtLib`) inside the ranker — stop demoting exact library matches (2026-11-22 → 2026-11-25).** Submission 41 (`fold0-full-e4`, public .442) scored visible .822 against .957 for sub 31 (76 of 238 visible exact hits at ranks 2-5); submission 53 (`fold0-priors-e4`, public .449) is still .830 against the stack's .998. On fold 0 (`fold0-priors-e4`), exact copies score rank-1 .704 / MRR .823 against the base's .950 (timsTOF −20.5); on the 305 lost exact copies, 99.7% had `spectral_rank == 0` (median `spectral_score` .962) yet lost to a non-bank candidate 94.4% of the time. Simultaneously, on clean class-2 COCONUT losses (`54 / 437`), 59.3% are beaten by a labelled `bank` decoy from the spectral list, and `--bank-extra` through encoder cosine gave +.000 (sub 52) while public `ExtLib` raw-peak matching gives +.007. Earlier attempts: `own-timstof-reference-e4` on tier A (.978 against .453 on those lists, losses elsewhere), and `--reference-peaks` (lifted fold-0 exact copies .849 → .906, but failed on visible in sub 47: .809, .910 when truths' blocks were blanked; [fold-0 fits](../validation/runs/one-model-ranker/fold0-arms.md#first-fold-0-fits-queued-2026-11-22), [lookup arms](../validation/runs/one-model-ranker/lookup-arms.md), [fold-0 kernel](../validation/runs/one-model-ranker/fold0-kernel.md#reference-peaks-in-the-kernels-class-2-world-2026-11-23-0905)). Root cause in `references.py` / `batches.py`: `--reference-peaks` overwrote GLACIER's 32 peaks with 16 peaks of one static bank spectrum picked by peak count (`MEASURED_SPECTRA = 1`), and `measured=True` was a negative in 83% of training lists. Next form: full-resolution raw-peak match scalars per candidate (`max_direct_entropy`, `max_shifted_entropy`, `matched_peaks`, `n_ref_spectra`, gap to list best) computed across all allowed `train + bank-extra` spectra, identically in worlds 0/1/2 and the kernel, **without** overwriting GLACIER peaks. On tier A the leader's raw-peak similarity is median 1.000 for copy truths and at most .978 for class-2 decoy leaders; on fold 0 exact-copy AUC is .9998 (.935 non-copy class 1).
2. **Cross-mass library analogue propagation (±200 Da) in the ranker (2026-11-25).** `fold0-priors-e4` trains and serves with `analogues = False`, seeing only `neighbour` (max Tanimoto to same-mass ±10 ppm top-5 spectral hits). In the public stack, ±200 Da precursor-shifted modified-cosine / entropy analogue propagation against the reference library is the single strongest class-2 NP witness (.521 class-2 NP MRR alone against .468 for fingerprints; [public gap ranking](../research/review/2026-11-16-public-gap-ranking.md)). Most of the code already exists (`inference/analogues.py` and `model.py`'s `analogue_inputs`, never run on `fold0/holdout/packs/roles`); run the `analogues` cache stage on fold 0 and enrich with summary scalars (`max sim³·Tanimoto`, `sim⁶·Tanimoto`, `sim¹·Tanimoto`, polarity-matched forms, and 23-edit chemical mass-difference plausibility) alongside the analogue memory tokens. Also creates the interface reused by item 5.
3. **1-step biosynthetic derivatives (`Virtual NPs` / `P5 Tail`) as a 4th candidate channel (2026-11-25, consolidates rule-based analogues).** On `fold0-priors-e4`, class-3 novel COCONUT truths (`n = 395`) have only **16.7%** `listed` recall from our diffusion decoder (`MRR@25 = .105`), against 47.4% on `enveda-180` synthetics (`.385`); yet when a class-3 COCONUT truth *is* listed, our ranker scores it at **.665 MRR** (`.627` novel). In the public line, the only clean paired gain above .505 is 47.7M 1-step biosynthetic derivatives of the 710k COCONUT/LOTUS/train pool (`casmi26-vt0`, ~45 single-step edits `±Me, ±OH, ±O, ±Ac, ±sugar, ±H2`: .505 → .509 `+.004` paired, and `+.008` on .492 → .500), plus Engine-1 transformable-first analog derivation (`P5 Tail`, `+.002`; [public top notebooks](../research/review/2026-11-24-public-top-notebooks.md)). Earlier unverified reports on ~34 edits / 46 one-step rules gave 39–65% candidate recall and .175–.37 MRR@25 on close-relative hidden NPs (median nearest Tanimoto .80), though standalone replacement scored .451 vs .472 on an earlier board. First step (10-min CPU gate): measure what fraction of our 83.3% missing fold-0 class-3 novel COCONUT truths are 1-step biosynthetic derivatives of another COCONUT/LOTUS/train structure. If recall jumps, shortlist top derivatives by predicted-fingerprint `f·z` + leave-one-out plausibility prior and inject them into `Candidates` so GLACIER + our one-model ranker score them natively alongside pool and diffusion candidates.
4. **Natural-product source priors (`NPX`, LOTUS, NPAtlas, `enveda-180`) + NP-aligned training or decoupled prior head (2026-11-24 → 2026-11-25).** Add LOTUS, NPAtlas and `enveda-180` membership plus a learned stereo-free natural-product likeness logit (`NPX`, LightGBM on NP registries vs `enveda-180` synthetics) as candidate prior columns beside `coconut` (`store.PRIORS` / `crossencoder/priors.py`), plus signed / timsTOF-calibrated ppm error (timsTOF offset about −1.5 ppm; today `mass_error` is unsigned, median `|ppm|` 2.02 on `enveda-180` vs 0.19 on MassBank). Public evidence: the 710k train ∪ COCONUT ∪ LOTUS pool + `NPX` (about +.004 across pages) + `E180X` (`enveda-180` non-NPs demoted, +.001) ([public top notebooks](../research/review/2026-11-24-public-top-notebooks.md)); depositor classes read mostly redundant locally ([depositor priors](../research/encoder/depositor-priors.md)) yet gained +.007 on the board (sub 53). Earlier local read: NP-likeness and COCONUT fields no gain ([data rules](../data/data-rules.md)). **Anti-inversion requirement (2026-11-25):** on `fold0/holdout`, because `massspecgym_train` removes most GNPS/MoNA/RIKEN/MassBank NPs from class 2/3, only **9.3%** of class-2 truths (`985 / 10,595`) and **2.7%** of class-3 truths (`164 / 6,102`) are COCONUT while **66%–79%** are `enveda-180` synthetics. Naive fitting on unweighted `fold0` will invert `NPX` and `enveda-180` weights; pair these columns with NP-reweighted training (or restoring `massspecgym_train` NPs under `--mask-seen-forward` / role-split GLACIER) or an explicit decoupled additive prior head.
5. **Two-pass transductive test-set neighbour network (`Omni-Adduct N-1c`) (2026-11-25).** The one remaining external information source our ranker lacks: other test molecules' candidates from the same biological extract (`≤ +.005` public board across `Omni-Adduct N-1c` + `D-L1`; [public pass](../research/review/2026-11-22-public-pass.md)). Native form: Pass 1 scores all test molecules with network features dropped; build a same-adduct modified-cosine graph over `test.parquet` (`≥ .60`, `≥ 6` matched peaks, down-weighted `0.5×` off the 23 NP edit masses); Pass 2 feeds each candidate's Pass-1 neighbor-propagated Tanimoto support (`Σ w_ij⁴ Σ_k p_j(k) Tan(c, k)`) into item 2's analogue channel (trained on fold 0 with a within-fold spectral graph, self-structure masked, and family dropout so Pass 1 stays in-distribution). Lowest priority of the five: small ceiling for 1–2 days of code, cleanest after item 2 lands.

## Retrieval

- **Fold-0 ranker: Multiplex's class-1 gain without its class-2 loss in one training (user, 2026-11-22).** Adding the
  fold-0 Multiplex set (`fold0-multiplex-e4`, `--extra-root fold0/multiplex`) gave, paired against `fold0-full-e4`, class 1
  novel +2.2 ± .2 and class 2 novel undocumented −1.9 ± .2, so board-like stayed level (public .440 against .442). The
  aim is one training that keeps both. The fix must change what the model sees, not a share or weight knob
  ([fold-0 fits](../validation/runs/one-model-ranker/fold0-arms.md#first-fold-0-fits-queued-2026-11-22)).
  Flip read (CPU, 2026-11-22, saved fold-0 scores): the Multiplex lists are easy. Their truth is a de novo candidate in
  75% (hold-out class 2: 58%), with a de novo share of .38 against .20, and it is the Bernoulli leader (median rank 1
  against 2), because isomer-free molecules have no same-formula rivals. So the Multiplex ranker moves score towards de
  novo candidates and high Bernoulli in every world: within-list correlation of the score shift with `novo` is .19 /
  .35 / .42 and with `bernoulli` .19 / .38 / .46 for classes 1 / 2 / 3. In class 1 that lifts `enveda-180` (+3.3 on
  2,474 lists), where the truth is often the top de novo sample. In class 2 it loses 616 lists, mostly `enveda-180`
  (−2.0 on 4,804). There the new winner is a de novo candidate in 81% of the lost lists; the truth is in 38%.
  Candidate fixes: Multiplex molecules as class-1 lists only, where the gain is; or Multiplex class-2 lists given
  same-formula rivals, so they stop teaching that the de novo leader wins.
  The second fix is built as arm 2: the label's close isomers are no longer masked
  ([ranker queue](../validation/runs/one-model-ranker/fold0-multiplex-priors.md#arm-2-multiplex-without-the-de-novo-lesson)). It moves the leader shares
  by only 1-2 points of a 20-point gap: Bernoulli leader .609 → .603 against .414 on the hold-out, top de novo .550 →
  .529 against .341. The lists already hold about 100 same-formula rivals (hold-out 104). The rivals are there; they
  lose because the joint's draw and bits are surer on Multiplex chemistry (truth Bernoulli +4.6 over the best rival,
  hold-out −4.6). The class-1-only fix needs Multiplex spectra in the bank export, so it is not built.
  A third route, de novo scalars zeroed on Multiplex lists (`--extra-novo-blind`), is built and queued under arm 2.
  Read 2026-11-23 (before the 2026-11-24 fixes): `fold0-combined-multiplex-blind-e4` lost class 2 novel undocumented
  −1.8 ± .2 against the combination, so Multiplex lists cost class 2 even without the de novo inputs; the rivals arm was
  the night's filler and has no read ([fold-0 results](../validation/runs/one-model-ranker/fold0-arms.md#results)).
- **Own collision energy for the ranker's predicted peaks (held for later by the user, 2026-11-22).** Submission 36
  gained +.001 on the stack by predicting GLACIER and ICEBERG at each spectrum's own mean energy, rounded to 1 eV, in
  place of the nearer of 20 and 40 eV. On the fold-0 hold-out, 14% of spectra have no energy and 40% sit at 20 or 40 eV.
  79% of molecules have a spectrum elsewhere: 60 eV (49.6k spectra), then 10-14 and 24-30 eV. Exact own energy adds
  about 0.96× the current ICEBERG pairs, about 15 h [est.], because ICEBERG builds one tree per energy. A 60 eV pair for
  molecules with a spectrum at 50 eV or more adds 0.32×, about 5 h. GLACIER at exact energy costs under an hour. The
  stores key pairs by structure and condition class, so the energy has to join the key, and the kernel needs the same
  rule.
- **Distil ICEBERG into GLACIER (2026-11-24).** Fine-tune the role-table GLACIER on ICEBERG's predicted spectra for
  structures outside fold 0 (bank and pool candidates), beside its measured targets. ICEBERG's chemistry then reaches
  the ranker through the GLACIER peaks it already reads, so neither the ranker nor the kernel needs an ICEBERG store or
  stage. Evidence: ICEBERG as an inference-only rerank lost .011 (submission 49) and as ranker tokens .032 (46, a
  leaked fit), while on the stack it gained +.018. The ranker on GLACIER peaks alone (41, .442) already matches the
  stack with ICEBERG (29, .442), so ICEBERG adds little beside GLACIER at inference. It may still teach GLACIER.
  Leak rule: no fold-0 structure may appear among the distillation targets.
- **One-model ranker as rank, then rerank the top 25 (user's idea, 2026-11-19).** One training with two heads. Head 1
  scores the whole list from the spectral match, fingerprint and priors. Head 2, the cross-encoder with predicted-peak
  tokens, sees only head 1's top 25 and adds a residual starting at zero. The cut is detached, and each head has its own
  listwise loss. This mirrors the stack's rank then forward-model rerank. Evidence: the stack takes the encoder's
  spectral order by default (.963 plain spectral order against .968 for the fast base on the class-1 replay), while the
  one-model ranker re-decides every list and steps over true leaders at about the rate of its training draw.
  Submission 31 scored .412, against .431 for the fast base
  ([review](../research/review/2026-11-19-ranker-vs-champion.md), [board](../validation/runs/one-model-ranker/external-truths.md)).
  The ranker sees GLACIER peaks only; ICEBERG tokens are a candidate input for head 2. Fine-tuned ICEBERG moved the
  board on the fast base: submission 29 .442 against .431 ([ICEBERG submissions](../validation/submissions/iceberg-submissions.md)).
  GLACIER is cached for every list candidate; ICEBERG needs a new cache, about 12 h on the local GPU for tier A [est.,
  not profiled]; fold 0 of [data splits](../data/data-splits.md) is about 2.5× tier A, because it builds each fragment tree step by step.
- **Ring-system head read on its own, bias at the label prior.** The topology oracle says a perfect ring-system
  predictor lifts the 1,925 held-out class-2 lists from MRR .569 to .734. The overnight multitask (2026-11-18) left
  the ring head underfit: zero-bias start, recall@1 .25. It also cost bits (`[M+H]+` isomer RR .758 → .745). First
  read: a ring head on frozen carrier-MIST embeddings, bias initialised at log(prior), judged on recall@k and then on
  the unfitted candidate term ([overnight 2026-11-17](../validation/runs/overnight-2026-11-17.md#mist-topology-fine-tune-results-0431-0450-no-go)).
- **Ranker inside the joint fine-tune.** Train the one-model ranker in the same run as the joint encoder → MIST →
  decoder model, so the ranking loss teaches the encoder to separate isomers. Lists are refreshed every few epochs
  (structure-keyed GLACIER cache stays valid); leakage of training structures is the decoder's problem too and gets
  the same answer (bit noise). Only ICEBERG's intensity network could join end to end; its fragment generator cannot.
- **External and newer public spectra as bank references** (data fix C2). Strong matches from libraries outside
  `train.parquet` promoted late gave about +.003 to +.009 in the public notebooks. Sources: MassBank 2026.03 (about
  3.1k CyanoMetDB plus 1.4k other spectra), the GNPS export delta (1.0M against our 220,849), and the Multiplex
  Synthesis Library (211,818 spectra of 77,177 new passing structures, positional labels often wrong;
  [audit](../research/external-spectra.md#multiplex-synthesis-library)). The host allows Multiplex as an inference-time reference library (D/757307, 2026-11-21).
  2026-11-14 [key audit](../research/external-spectra.md#massbank-202603-and-multiplex-against-our-labelled-structures-2026-11-14):
  MassBank 2026.03 adds only 2,880 new test-adduct spectra; Multiplex 203,175, unmeasurable on validation.
  0.5-2.2 GB of downloads, bank refresh only, no training
  ([data audit](../research/review/2026-11-12-data-audit.md)).
- **Depositor priors** (data fix C3). PubChem `SID-Map` depositor classes; a flag including the NIST depositor is allowed (D/760328, 2026-11-22). A candidate
  prior for the one-model ranker. ChEBI and PubChemLite membership gave +1.1 board-like as features
  ([version 5](../research/encoder/forward-models/glacier-rerank.md#version-5-database-memberships-2026-11-14)). Table built and read
  on fold 0 without a fit (2026-11-22, [depositor priors](../research/encoder/depositor-priors.md)): with the SID-count
  bin held, the natural-product and metabolome classes match ChEBI and PubChemLite, and holding those flags too takes
  them to chance. What remains is small and of doubtful transfer: spectral (likely leak), vendors +.03, patents −.03,
  medchem. Low priority for a fit.
  Fitted 2026-11-23 as `--extra-priors` with the adduct-pattern prior (arms 4 and 4b): class 2 novel undocumented +.9 ±
  .2 on fold 0 against the ICEBERG parent, before the 2026-11-24 fixes; ranker B (energy bands plus these priors) is
  unread ([fold-0 results](../validation/runs/one-model-ranker/fold0-arms.md#results)).
- **GLACIER: keep the natural-product gain past pass 1 (2026-11-23).** In the role-table GLACIER run
  ([GLACIER fine-tune](../validation/runs/glacier-finetune.md)) novel COCONUT truths peak at
  pass 1 and fall after it, paired against pass 1 on 1,688 molecules: 1.5 passes −.019 ± .006, 2.0 −.011 ± .006, and a
  tenth-of-a-pass cooldown from pass 1 −.017 ± .005 (the same sign in both random halves each time); all COCONUT is
  flat, and non-COCONUT truths keep rising (+.014 ± .010 at 2.0). COCONUT is 30% of the training rows but 9% of the
  distinct structures (about 19k of 212k; RIKEN, GNPS, MoNA hold many spectra a structure, `enveda-180` is 656k rows
  of synthetic chemistry), so later passes and the cooldown fit the training chemistry at the expense of new natural
  products. Candidates: weight averaging with the pass-1 or released weights, weight decay, or more distinct natural
  products in training (external spectra); decide on novel COCONUT. *(Update 2026-11-28: `WiSE-FT`, checkpoint averaging, `--per-structure 9`, uncapped `--per-group`, and `--np-weight 2.0` all lost in [GLACIER fine-tune](../validation/runs/glacier-finetune.md) and `glacier-np-fold0`; active fix in [48-hour queue](../validation/runs/post-phase-3-queue/glacier-fold0-clean.md) restores `batch_size = 32, lr = 1e-4` with `0.5`-pass cooldowns and replaces Orbitrap-heavy `list_read.py` with external `GlacierOODEvaluator`.)*

## Decoder training

- **Refresh the joint's kNN memory every epoch.** Both `joint-roles` runs (2026-11-21) blew up their formula
  loss early in epoch 6 after a stable stretch: at 2e-4 from step 9,509 (.010 → .03-.11, retrieval up, epoch-6 encoder
  formula top-1 .686), at 1e-4 from step 9,760 (.005 → .085 within 50 steps). Same seed and batch order but 250 steps
  apart, and the joint has no epoch schedule (teacher fade off, constant rate). The joint only updates the memory
  online for the rows a batch visits (`modeling/encoder.py:143`), while the encoder screen re-embeds the whole bank each
  epoch (`refresh_memory`, `training/lightning.py:360`) and stayed stable at 2e-4; stale keys for unvisited rows as the
  encoder drifts is the hypothesis (unverified). Test: `refresh_memory` at each joint epoch start, read on the loss
  watcher and the epoch reads.

- **Third decoder pretraining pass.** Pass 2 of `pretrain-full-t512` was still rising at its last reads (novel p̂
  with the true fingerprint and formula, 1,024 deciding molecules × 16: pass-1 end .719, 1,100k .784, 1,300k .798,
  1,400k .807, 1,500k .812), about +.007 a 100k steps, with no plateau
  ([training length](../validation/length-recipe.md)). About 13 GPU hours from `pass-2.ckpt` at constant rate with
  the same stop rule. Check first how much of pass 2's gain survives cooldown (pass-2 + cooldown against pass-1 +
  cooldown in the night chain's pick). Deferred by the user 2026-11-21.

- **Joint fine-tune with the encoder's fingerprint at full weight.** The joint fine-tunes (v4, v5) weight the
  encoder's bit BCE at 0.1, against 1.0 in `ft-512-b3`, and let the decoder's gradient reach the encoder bits through
  the .5 blend (`detach_encoder_bits` off; `scripts/adhoc/train_joint_pipeline.py:70,562`). On the 59 natural
  products the joint v4 encoder's bits alone rank the truth worse than `ft-512-b3`'s: cosine top-1 .27 against .39,
  MRR .410 against .477. The blend with MIST is the best (.53 / .645)
  ([dump tables](../validation/submissions/sub18-diagnosis.md#refit-result-1635), `outputs/experiments/sub18-diagnosis/tables-*`).
  Only worth running if retrieval goes back to the encoder's bits alone. The shipped blend kernel (submission 19) reads
  the blend everywhere: retrieval, scorer bit features, the decoder. Raising the weight would make the bits better alone
  but less complementary to MIST, and could weaken the blend, which is the best fingerprint we have.

- **Parked 2026-11-16 until the class-2 gap is closed: de novo and fingerprint follow-ups** (class 3; the user set
  class 2 as the day's only focus). Re-weigh them: submission 16's merged-64 joint (2,016 × 16 found@16 +.021, novel
  RR +.031) moved the board +.020, about four times the estimate.
  - **Cross-fitted MIST on the merged-64 recipe.** Two fold MISTs (merged-64, 20,000 steps), with the decoder reading
    out-of-fold bits. The merged-20 version at 2,016 × 64 against merged-20: found@64 +.019 ± .007 all, +.017 ± .011
    novel, +.022 ± .010 relatives; RR −.001 / +.007 / −.009; p̂ −.030 ([bit noise](../validation/runs/bit-noise.md)).
  - **Job and cost.** `outputs/training/queue-overnight.done/97-joint-e2e-cross-fit-merged-64-mist.sh` was stopped at
    10:27 at step about 200 of fold 0; rerun it as is. About 5.5 h on the 3090 (fold MISTs 1.8 h each at 0.32 s a
    step, then the joint run), and about 14 GB of host RAM while the fold MISTs train.
  - **Bit-noise joint.** It crashed at its profile on a `torch.compile` pattern error in `noised_bits`
    (`outputs/training/queue-overnight.done/93f-joint-e2e-bit-noise.sh`); fix it, then run it on merged-64.
  - **Rejection audit's de novo items.** The MIST formula judge, the simulated-fragment encoder stage, simulated-COCONUT
    MIST, rank-loss MIST, the bit refiner and isomer-contrastive MIST, each on merged-64
    ([rejection audit](../research/review/2026-11-16-rejection-audit.md)).
- **Decoder input and loss simplification.** On the 2026-11-04 short pretrainings, dropping the per-atom cycle counts
  and six-walk, dropping the pair walk counts, and RRWP (K = 16) in place of four structural feature groups all came
  out level, RRWP also on the best decoder; none was ported, and `src` still computes the adjacency powers twice
  (`cycle_features` and `small_rings`). Untested removals: the valence-gap input (an exact linear function of the
  neighbour counts), strain flags, the ring-pair loss weight, the valence and hydrogen-total losses, fragment
  features and `endpoint_product`. A change for the next re-pretraining
  ([Decoder simplification audit](../research/decoder/simplification-audit.md)).
- **Isomer spectrum margin.** On identical noise, require lower graph loss with the right spectrum than with a
  same-formula isomer's spectrum, turning the right-against-wrong cliff gap into a training target.
- **Charged structures.** Graphs hold neutral atoms only; retrieval reaches charged structures through graphless
  rows since the data fixes, but the decoder cannot (five-valent nitrogen needs a new pretraining for about +.002 on
  class 3; [data rules](../data/data-rules.md)).
- **DualLGD or DiffMS decoder.** Allowed, downloaded in `data/external/{duallgd,diffms}/`, taking 2048 bits, which our
  4096-bit predictions fold to. Using them means replacing our decoder and losing peak tokens, the hydrogen head and
  the solver; both need porting from Python 3.10 and torch_geometric, saw only exact fingerprints, and DiffMS is too
  slow for 9 hours. Their other ideas, attention across all pair tokens and stronger fingerprint conditioning, are
  untried here.

## Sampling and inference

- **Speed up the de novo draw's large-molecule tail.** The fold-0 masked draw (`sample_crossencoder_novo.py --world
  masked`, 417 batches in molecule-size order, 2026-11-21) ran at 100% GPU and 333 W of 350 W, so it is compute-bound,
  and its batch time grew from about 19 s to about 150 s at the largest molecules (about 5.5 h in all), consistent with
  the denoiser's atom-pair attention growing with the square of the atom count. Profile the tail batches, then try the
  output-identical levers first: fused attention (SDPA or flash) in the denoiser, bf16 through the sampling loop,
  batches cut by an atom budget. Fewer diffusion steps or samples change the draws and need a paired read.
- **Speed up the ranker pack's `candidates` stage.** On the `w24` hold-out (2026-11-28) about 23 of 25 min went to
  RDKit work (decoding 521k new pool names, 5.5M cached, and parsing de novo draws) on 8 workers of 32 cores: the cap
  is RAM, because the parent holds 23 GB before it forks. `world_frame` (about 100 s per world) and `finished` are
  single-threaded Python loops (`crossencoder/candidates.py`), and the pool-name cache is per set, so benches do not
  share decoded rows. Levers: fork before loading the big tables (or load them in the workers) to lift the worker
  cap, one shared name cache across sets, vectorised `finished`. Profile first; py-spy needs ptrace permission here.

Evidence for the next four items is the [generation audit](../research/evaluation/generation-audit.md) of 2026-11-04
on `unfold-e5` (CPU probes on the 256 validation molecules under 30 heavy atoms, 64 samples for small and 32 for
medium molecules). For molecules of about 25 heavy atoms, the bulk of the hidden test, inference changes give 1-2%
found at best: the gains there come from training the decoder. Since retrieval, de novo matters mostly for class 3.

- **Validate at the Kaggle setting.** Validation uses 16 samples and Kaggle 64, and the better ranking flips between
  them (count ranking hurts at 16, helps at 64). Score at least the final epoch with 64 samples and the submitted
  ranking.
- **Fewer steps, more samples.** 25 steps with the exact two-step posterior (the noise kernels compose): found from
  noise 23.4% at both 50 and 25 steps. Found on small molecules 24.8%, 30.0% and 34.7% at 16, 32 and 64 samples;
  medium 1.3% to 1.8% from 16 to 32. Spend the saved steps on samples (up to about 500), weighted toward small
  molecules.
- **Formula-kept repair.** 4.1% of valid samples lose their formula; in all 62 of 62 mismatches one atom ends 2 bond
  orders short after the greedy upgrades (C 49, N 13) and RDKit adds 2 H. A hydrogen-transfer repair fixed 60 of 62.
  None was the truth, so the gain is about 4% more usable samples. Recheck on the joint solver, whose fallback keeps
  the old greedy loop.
- **Disconnected samples.** 1.4% of samples are invalid because the spanning tree runs out of atoms with spare
  valence.
- **FRIGID drafts back in the inference.** `generation.frigid_samples` is 0. Using them needs: the export to bundle
  FRIGID's checkpoint, tokenizer and length table (it does not, so a submission with FRIGID would fail); an atom
  projection so every draft is repairable (only drafts with exactly the formula's heavy atoms are, about a quarter);
  and, optionally, a repair fine-tune on drafts aligned to their truths by maximum common substructure (FRIGID makes
  about 18 drafts a second, so 40,000 molecules take about 40 minutes).
- **Pool candidates across fine-tunes.** Six final rankless fine-tunes each find 13.3-14.9% of fold-0 molecules, but
  their union finds 21.9% (110 of 503), and each gains 14-24 and loses 12-18 molecules against another
  ([rankless night](../validation/runs/rankless-night.md)).
- **Query diversity.** Vary bit tokens per sample and rank by frequency. MARLIN loses 4.11/8.60 top-1/top-10 without
  30% per-sample bit dropout.
- **Forward-model refinement.** FRIGID rose 20.15 to 25.27 top-10 on NPLIB1; DiffMS 8.34 to 13.33 top-1 at 10x
  compute. Our fine-tuned GLACIER is the natural selector.
- **Repeated refinement.** Demoted by the audit: for small molecules not found, the best candidate's median Tanimoto
  to the truth is .335 and none reach .7, so there is little close enough to refine; a corrector re-noising variant
  was worse (38.3% against 47.7% found from t=20).
- **Analogue start and inpainting.** Noise a kNN neighbour with the same heavy atoms to t=5-10, then denoise: on
  `isomer-head-e5` 8 of 64 molecules found from t=5 against 1 of 64 from pure noise, but only 13% of validation
  molecules have such a neighbour. Inpainting locks bonds of atoms whose peaks stay unshifted against a neighbour
  (ModiFinder, RePaint); a top-8 neighbour is within 6 edits for 69% of natural products, 39% once the true scaffold
  is excluded. ModiFinder's licence is unconfirmed.
- **Sampler variants.** Decoy guidance ((1+w) x right − w x decoy logits; 2x sampling), chromatic pair updates (from
  t=20, update random pair classes in turn; 1.4-2.2x sampling), DeFoG target guidance and 4x substeps (validity at
  10% of its steps 91.7% against 99.0%). No exact-recovery evidence for any.
- **Motif particles.** Lock a neutral-loss motif into a share of samples equal to its precision. Precision against
  base rate: hexose 64%/4.7%, ketene 44%/6.5%, glucuronic 36%/0.3%, deoxyhexose 23%/1.3%, pentose 5%/0.7%; too weak
  for hard locks.
- **Real-molecule rules and soft penalties.** Beyond Tier A, compare generated graphs with training structures on
  strain, unstable groups, SA score and NP-likeness. Rules such as bridged rings of 4 or fewer (.09% real, 52%
  rewired) fire on real natural products, so use them as ranking penalties only; PAINS, BRENK, MOSES and SA filters
  reject natural products. A participant reports that GFN2 energies did not separate generated isomers from real
  ones.

## Formula

- **MIST formula judge in the joint step.** The judge re-weights the encoder's top-4 formulas by
  encoder log-probability plus the mean judge logit over the molecule's spectra, with no fitted weights:
  - checkpoint `outputs/experiments/mist-formula-judge/run/checkpoints/final.ckpt` (288 MB);
  - `--formula-judge` in `scripts/adhoc/sample_joint_novo_lists.py`.

  Evidence so far:
  - Formula top-1 .902 → .930 (novel .875 → .905) on 1,860 validation molecules (`readout/summary.json`).
  - Merged-64 joint at 2,016 × 16, found: all .3125 → .3175, novel .2474 → .2652, relative .3710 → .3644
    (`outputs/training/queue-overnight-joint.log`, 2026-11-16).
  - The truth is in the top 4 for 95.5%, so re-ranking those 4 can add at most 2.5 points of top-1.
  - `joint-novo-v5` at 2,016 × 64 (2026-11-17), found: all .3924 → .3978, novel .3239 → .3365, relative .4539 → .4529.
    It holds at 64 samples.

  Next:
  1. Rebuild the one-model ranker's sets with it and refit. The formula weights also change MIST's
     retrieval fingerprint, so the ranker must be fitted on judged inputs.
  2. Ship the judge checkpoint as a dataset, with the re-weighting in the kernel's joint step.

  Left out of the 2026-11-16 submission because that refit was fitted without it. If the judge moves found, a
  fine-tuned MIST-CF ranking the full candidate list, with a listwise objective, could pass the 95.5% ceiling.
  Never tried: the 2026-11-14 probe used released weights only ([MIST-CF](../research/encoder/mist-cf.md)).

- **Autoregressive formula head.** A chain over the 8 hetero counts with prefix masks from the enumerated list
  replaces the Gaussian head, the 512 sampled negatives and `chosen_nll`; exact likelihood, proper top-4 weights, a
  sampler without votes. Expected 0 to +1.5 points of top-1 [est.], a likely tie at one screen's resolution: 324 of
  382 roles-screen errors are rare-element isobaric swaps and the full-list softmax gave no gain. Design and screen in
  [formula decoding head](../research/encoder/formula-decoding-head.md#6-screen).
- **Formula scoring from fragments.** SIRIUS and its derivatives are banned; MIST-CF is named on the data page.
  Measured 2026-11-03 on frigid-e5 (503 molecules, top 256 candidates): the share of MS2 intensity explained by
  protonated or deprotonated closed-shell subformulas raised top-1 from 80.7% to 82.1% (cross-validated +0.8 and
  +1.5 points); the true formula explains 73% of intensity, a typical wrong one 55%. Untried: radical and
  adduct-carrying fragments, neutral-loss checks between peaks (a fragmentation tree), and a MIST-CF style learned
  reranker over the top 30-64 formulas (annotation code in `outputs/tasks/subformula-e5.patch`). Formula top-1 is
  now about .90 and formula gains have not raised found. MS2 isotope pairs are no help.
- **Higher halogen limits.** `candidate_formulas` caps Br and I at 3 (`HETERO_LIMITS`), excluding 30 natural
  products; raising them to about 6 is a recall gain.

## Representation

- **Encoder fingerprint losses** (user, 2026-11-21). Every encoder screen kept the per-bit BCE
  (`src/enveda_casmi/training/lightning.py:392`, weight 1.0, `certain`-weighted); no fingerprint-loss variant was
  screened. MIST's fine-tune trains its sigmoid bits on cosine distance + 0.1 Tanimoto distance + 0.4 iterative
  cosine on the intermediate outputs (`scripts/adhoc/finetune_mist.py:394`), with weighted, rank and isomer
  variants available, and it beats the encoder on isomer ranking (.672 against the encoder bar .518), though part of
  that gap is its subformula-annotated input. Explore the loss family on the encoder-screen recipe (2e-4): MIST's
  set loss in place of BCE, the listwise and isomer-decoy terms, and weighted bits. Read bit recall and precision,
  the timsTOF retrieval loss and isomer RR, and check calibration: the bit probabilities feed the decoder's bit
  tokens and the Bernoulli likelihood terms, so a cosine-trained head needs a fitted scale before those reads, and
  the .5 blend with MIST may gain less from a MIST-like encoder. About 1 h a screen; a new encoder means a new
  joint and new fold-0 lists.

- **Distillation as encoder pretraining** (set aside 2026-11-08 by the user;
  [pretraining alternatives](../research/encoder/pretraining-alternatives/INDEX.md)). Noisy-student on GeMS-A (option 1): a
  frozen fine-tuned encoder with its kNN memory labels clean GeMS spectra with its query and bit probabilities, and a
  new backbone regresses both from noised copies; the only option that trains the kNN query and the readout on the
  real task's targets; needs a teacher-init control. DreaMS-embedding distillation (option 4): a one-minute probe,
  level expected.
- **Encoder ensembling.** Average fingerprint logits from 2-3 seeds; each model needs its own memory table (about
  1.3 GB). For the final submission only ([light encoder ideas](../research/encoder/light-encoder-ideas.md)).
- **Curation and more spectra.** The data page lists deisotoping, per-window top-N and intensity floors.
  [FragHub](https://github.com/eMetaboHUB/FragHub) overlaps the training data and may add spectra; data size is the
  last lever, after B3 (labelled-spectra pretraining) gave nothing.

## Validation

- **Encoder decisions on natural-product retrieval, from 5-fold models.** The encoder's bit metrics favoured v5 over
  v4 in every validation group, timsTOF ones included, yet v5's retrieval lost natural products and sub 18 fell
  −.036. On the 332 held-out timsTOF molecules only the 60 natural products ordered sub 16 and 18 as the board did;
  GNPS and Enveda-180 queries did not ([held-out replay](../validation/submissions/sub18-diagnosis.md#held-out-timstof-replay-six-kernels-1505)).
  Joint models trained on 5 folds would make all 250 `enveda-np-examples` structures held-out natural-product queries
  for an encoder retrieval read, and give the ranker out-of-fold training rows. [Data splits](../data/data-splits.md#roadmap-user-2026-11-20) keeps it open as a later, optional
  preranking K-fold.

- **Scaffold split.** Hold out whole Murcko scaffolds as a class-3 proxy, because a random split leaves close
  analogues in training.
- **Hidden natural products by distance.** Hide natural products from the reference library and every candidate pool,
  so only generation or editing can reach them, and report MRR@25 and found by the Tanimoto to the nearest remaining
  pool structure (under .5, .5-.7, over .7). The far bins test de novo generation, the near ones retrieval plus
  editing. Our validation has only about 59 natural products per fold.
- **MassSpecGym benchmark.** MIT licence; 231,104 spectra of 28,929 molecules, positive mode only, almost all in our
  training data by InChIKey first block, so its value is the MCES split: remove its 2,998 test molecules from our
  training and score with its known-formula protocol for a like-for-like comparison with DiffMS 2.3% and FRIGID 8.2%
  top-1. Its labels (`outputs/experiments/forward-models/massspecgym/labels.parquet`) already serve the GLACIER
  leakage split. Check the competition ruling before use.
- **Fixed-noise ELBO.** A diffusion ELBO of the true graph with one fixed noise draw per step costs about 1/16 of a
  16-sample evaluation and gives every molecule a deterministic score, as a screen for model and training changes
  (blind to sampler changes); needs the check on saved checkpoints first
  ([Decoder metric](../research/evaluation/decoder-metric.md)).
