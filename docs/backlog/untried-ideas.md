# Untried ideas

Ideas not yet run, with the evidence behind each, ordered for the slots left: the merger deadline is 2026-12-07 and
final submissions 2026-12-14 (five a day). Upstream models (encoder, MIST, joint, decoder, GLACIER weights) are frozen;
ideas that retrain them are [closed](closed-ideas.md#dropped-2026-12-03-upstream-model-training). Each idea is a single
change against the incumbent: the board decides, local reads only catch breakage. Built, measured or dropped ideas are
in [Closed ideas](closed-ideas.md); active work is in [Ongoing work](../ongoing/INDEX.md). Board values are public
leaderboard MRR@25.

## Where the gap sits

**Board.** S98 (five inner-fold rankers a unit, logits averaged, rank fusion with k 0) .470 is the best, just above
S95 (k 1) .470; S94 (inner ranker 0 alone) .466. The public top is about .52. The board has about 130 molecules
(`ishankarnick` .512 notebook: rank 1 alone .464, ranks 1-2 .500, all 25 .509), so one molecule moves it by about
.004-.008 ([fundamental-ideas read](../research/public-notebooks.md#fundamental-ideas-for-our-setup-2026-12-02)).

**Reads (S93 `clean-full-blind`, inner fold 0 of the five packs).** Truth listed / in the top 25 / MRR@25: class 1
.994 / .991 / ≈.81, class 2 .970 / .966 / ≈.76, class 3 .586 / .586 / ≈.43. Once listed, the truth is almost always in
the top 25, so the loss is retrieval (class 3) and reordering the top 25 (all classes); weighted by the class prior
22 / 32.5 / 45.5 each is worth about .18-.20 of MRR. Every listed class-3 truth comes from de novo: .587 of
non-COCONUT molecules (n = 51,965) but only .055 of COCONUT ones (n = 12,637).

## Ensemble and merge

Kernel only, no training. The kernel runs 5 inner-fold rankers in each of 5 upstream units and merges the units by
rank fusion, 1/(k + rank) with k = 0 (S98). The probability merge and the merge sweeps are
[closed](closed-ideas.md#retrieval-and-ranking).

- **A3. Attention temperature inside the members.** One scalar on the attention logits (`crossencoder/model.py`
  `attend`, the `scale` of `scaled_dot_product_attention`): on the cross-attention to the query spectrum, on the
  reader across candidates, or on all; τ about 0.75-0.85 on the 25-member ensemble first. Evidence from the
  knee-abnormality competition (`../knee-abnormality`,
  `docs/validation/results/pooling-and-attention/2026-10-22-attention-temperature.md`): on unseen data AUC fitted
  a(τ) − v(τ)/N; sharpening adds per-model variance that averaging removes. Single models gained only up to about the
  training attention width, while the 60-model ensemble kept gaining: the board picked τ 0.4-0.43 against 0.85 from
  local validation. Board only: every inner-fold ranker trained on the other folds' packs, so no local read of the
  ensemble is leak-free.
- **A4. Test-set networking after the five-unit merge** instead of inside each unit. Networking itself was +.001
  (sub 64) and ±.000 later; check whether S95's kernel still runs it.

## Ranker retrains

One ranker model on the incumbent recipe with one change, then the five inner-fold rankers if it wins. Training and
kernel must build the same inputs. Merged unique-peak GLACIER tokens, wide match with energy bands and a LambdaRank
MRR@25 loss are trained or training in the [ranker queue](../ongoing/ranker-queue.md); derivative candidates in training
lost on the board ([closed](closed-ideas.md#retrieval-and-ranking)).

- **B4. Natural-product likeness as a prior column (`npx_v2`).** Built, not trained: worktree
  `enveda-CASMI-b4-npx-prior` (`PRIORS_DIR = "priors-npx"`), priors per set from source folders that link `priors-v4*`
  plus `priors-v3`'s `npx_v2/`, trained with `--prior-width 17` (keeps `npx_v2`, drops `e180_only_non_np`). Public:
  the train ∪ COCONUT ∪ LOTUS pool with `NPX` about +.004. `npx_v2` reached the board only bundled in Clean Pack v3
  (subs 66/67, .405 / .416). The kernel needs the `npx_v2` model staged on Kaggle. Taken out of the queue by the user
  on 2026-12-04 for deep-learning-native ranker work. The NP-aware signed-ppm pre-ranker was dropped: its −1.5 ppm
  timsTOF shift predates the electron-mass fix ([ranking audit](untried-ideas-ranking.md)).

- **B5. Bank inflation on undocumented COCONUT queries.** Since S93's `--drop-class1-libraries`, the world-0 share
  among COCONUT training queries rose .311 → .399, and on world-1 undocumented COCONUT queries the rank-1 pick comes from
  the bank in .230 of lists; MRR there .536 in S94 against .605 in S92. Prior-only MRR also rose (world-1 documented
  .290 → .344, undocumented COCONUT .183 → .233) with 47% more training steps (21,786 against 14,845). Fix in what the
  model sees, not in class mix or loss weights.
- **B6. Neutral-loss and bond-cleavage features (new, 2026-12-03).** No candidate feature says which labile bonds a
  structure has. Per candidate, pure RDKit: its glycoside, ester, sulfate and phosphate losses and 1-2 bond cleavage
  masses, matched against the query peaks at about 4 mDa. Public `NLC` and `FRNet` use this beside their scorers
  ([public notebooks](../research/public-notebooks.md)).
- **B7. Mass-shifted spectral-neighbour edits** (2026-12-03): match the query against library spectra outside
  `enveda-180` by modified cosine at known 1-2 step biotransformation mass shifts, and apply the site-specific RDKit
  edit to the neighbour's structure (public `josepedrosolano/casmi26-v66ag` analogue channel +.005, .517). The ±200 Da
  library analogues without edits lost (sub 57 .405, zero-shot sub 78 −.011), and derivative candidates in training
  lost (S99 .444). First check: recall@25/@50 on the 329 missing fold-0 class-3 COCONUT truths, current against it.
- **B8. Deeper pool lists, trained at depth 200.** Depths 150 / 250 / 500 gave −.001 / −.003 / ±.000 at inference only
  (subs 45 / 43 / 44) on a ranker trained on hard lists of about 64; S93 onwards train on whole lists at depth 100, so
  candidates 101 onwards are unseen in training. Packs and GLACIER pairs at depth 200, riding on another retrain;
  profile the kernel first (S95 scored in 220 of 540 minutes).
- **B9. More timsTOF natural-product queries with other-instrument references.** `yuna5577`'s benchmark: timsTOF
  natural products matched against other instruments' libraries get the answer first 86.8% of the time, and with the
  answer removed the match still promotes a wrong structure for 32% (4% on enveda-180). Of 166,326 class-1 lists in the
  five packs, the board's case (timsTOF query, only other-instrument references) is 2,948 (1.8%), 716 natural products
  (`outputs/training/logs/class1_reference_check.py`); reweighting alone cannot teach it. On 343 undocumented novel
  COCONUT class-2 queries the truth is at rank 1 for 52%, ranks 2-5 19%, 6-25 12.5%; wrong winners share the truth's
  formula in 90% (Tanimoto median .30), and where the ranker is wrong GLACIER prefers the truth in 48%.
- **B10. MassSpecGym-train natural products back into classes 2 and 3** (about 10.7k more COCONUT structures; fold-0
  candidate rebuild about 1.8 h). They are in GLACIER's training, so their lists need GLACIER inputs masked
  (`--mask-seen-forward`).

## Inference-only tools

Kernel only. Hand-coded overrides were ruled out to keep the ranker from learning shortcuts; since local reads have
mispredicted the board, each is worth one single-change board test (user, 2026-12-03).

- **C1. Raw-peak library matching in the .72-.95 band.** On the board four times, all on rankers trained with
  `enveda-180`-heavy lists: sub 56 .426 (−.023), sub 60, subs 66/67 .405 / .416, and the shield at ≥ .95 sub 74
  (±.000 against 69) ([closed](closed-ideas.md#retrieval-and-ranking)). The public form uses query-averaged entropy
  and precursor-shifted entropy against train plus NIST-clean GNPS, Multiplex and MassBank spectra, promoting matches
  at ≥ .80 with an exact-mass gate and placing .72-.80 at rank 2; its gain sits below .95, which sub 74 never tested.
  One slot.
- **C2. Lock the spectral leader at ≥ .90.** +.004 on the stack (sub 10). S93's five-pack reads: .6219 → .5991 at
  ≥ .90, .6210 at ≥ .98.
- **C3. Demote labelled decoys in open lists** (best spectral match below .90: every spectral structure except the best
  match demoted). +.001 on the stack (sub 38). S93's reads: .6219 → .5985 (class-1 W0 .809 → .701, undocumented
  COCONUT .548 → .555).
- **C4. Same-formula pool union** (the top predicted formula's `FormulaPool` members): +.001 on the stack (sub 11),
  never split from depth on the ranker.
- **C5. Narrow ICEBERG: a strictly same-formula, low-weight top-25 step** (public `exp355` +.003). It gained +.011 and
  +.007 on the stack's board (subs 29, 33); the four ranker ports lost (subs 48, 49, 54, 55: −.013 to −.022), none of
  them this narrow form. Local checks showed no isomer signal beyond GLACIER. Last of the board slots.
- **C6. GLACIER in fp32.** GLACIER runs under bf16 autocast and some pairs are not reproducible: fold 0's wide store
  (local 3090) disagrees with its narrow store on the shared 20/40 eV peaks by more than 0.05 for 7.1% of 20,000
  sampled pairs (fold 4: 5.9%; folds 1-3, built on Vast: 2.2-2.6%, median 0). Recomputing 200 disagreeing pairs
  matched neither copy (median worst-peak difference .29 and .36), and 100 agreeing pairs moved by a median .006. Every
  cache and kernel run draws its own noise on a few percent of pairs. First check: the same pairs at batch 1 and 128,
  then fp32 cost; fp32 in both the caches and the kernel.
- **C7. Own collision energy for the predicted peaks.** +.001 on the stack (sub 36, GLACIER and ICEBERG at each
  spectrum's mean energy). Low value for the board: `enveda-180` is 100% at 20/40/60 eV and `enveda-np-examples` 76%
  within ±5 eV of them (12% at 80 eV). GLACIER at exact energy costs under an hour; the stores would key pairs by
  energy, and the kernel needs the same rule.
- **C8. Wider derivative settings, zero-shot.** `DERIV_MIN_COS` .55 → .45, `DERIV_MAX_PARENTS` 40 → 100,
  `DERIV_TOP_K` 20 → 35 on the incumbent ranker, which never trained on derivatives; 40-64% of out-of-distribution
  molecules get no derivative today. The channel gave +.006 zero-shot (sub 65); training on it lost (S99,
  [closed](closed-ideas.md#retrieval-and-ranking)). One slot, expected ±.000 to +.004; parked by the user (2026-12-04) as
  a filler for when other ideas run out.

## Later: de novo draws, formula and validation

Not planned before the merger deadline: the de novo draws are built once, and these change them or need new reads.

### Sampling and inference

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

### Formula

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

- **Formula scoring from fragments.** SIRIUS and its derivatives are banned; MIST-CF is named on the data page.
  Measured 2026-11-03 on frigid-e5 (503 molecules, top 256 candidates): the share of MS2 intensity explained by
  protonated or deprotonated closed-shell subformulas raised top-1 from 80.7% to 82.1% (cross-validated +0.8 and
  +1.5 points); the true formula explains 73% of intensity, a typical wrong one 55%. Untried: radical and
  adduct-carrying fragments, neutral-loss checks between peaks (a fragmentation tree), and a MIST-CF style learned
  reranker over the top 30-64 formulas (annotation code in `outputs/tasks/subformula-e5.patch`). Formula top-1 is
  now about .90 and formula gains have not raised found. MS2 isotope pairs are no help.
- **Higher halogen limits.** `candidate_formulas` caps Br and I at 3 (`HETERO_LIMITS`), excluding 30 natural
  products; raising them to about 6 is a recall gain.

### Validation

- **Hidden natural products by distance.** Hide natural products from the reference library and every candidate pool,
  so only generation or editing can reach them, and report MRR@25 and found by the Tanimoto to the nearest remaining
  pool structure (under .5, .5-.7, over .7). The far bins test de novo generation, the near ones retrieval plus
  editing. Our validation has only about 59 natural products per fold.