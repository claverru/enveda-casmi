# Untried ideas

Ideas not yet run, with the evidence behind each. Built, measured or dropped ideas are in
[Closed ideas](closed-ideas.md); active work is in [Ongoing work](../ongoing/INDEX.md). Board values are public
leaderboard MRR@25; "board-like" is the [validation metric that tracks it](../research/evaluation/board-like-metric.md).

## Top priority: class-3 recall and natural-product ranking (2026-12-03)

**Where the gap sits (S93 `clean-full-blind` reads, inner fold 0 of the five packs).** Truth listed / in the top 25 /
MRR@25: class 1 .994 / .991 / ≈.81, class 2 .970 / .966 / ≈.76, class 3 .586 / .586 / ≈.43. Once listed, the truth is
almost always in the top 25, so the loss is retrieval (class 3) and reordering the top 25 (all classes); weighted by
the class prior 22 / 32.5 / 45.5 each is worth about .18-.20 of MRR. The public board has about 130 molecules
(`ishankarnick` .512 notebook: rank 1 alone .464, ranks 1-2 .500, all 25 .509), so one molecule moves it by about
.004-.008 ([fundamental-ideas read](../research/public-notebooks.md#fundamental-ideas-for-our-setup-2026-12-02)).

1. **Derivative candidates built into the training packs.** S93's recipe with the kernel's derivative channel
   (`DERIV_TOP_K` 20 a list, `DERIV_MIN_COS` .55, `DERIV_MAX_PARENTS` 40) added to the five packs' candidates, not
   replacing de novo (dropping de novo cost −.017, sub 83), as one change against S93.
   - Class-3 retrieval by channel: every listed class-3 truth comes from de novo, .587 of non-COCONUT molecules
     (n = 51,965) but only .055 of COCONUT ones (n = 12,637). The packs hold no derivative candidates (pack 1 class 3:
     0 rows with `deriv_rank` ≥ 0 against 991,194 de novo rows), so S93-era rankers meet derivatives only zero-shot in
     the kernel, where they gave +.006 (sub 65). Training with derivatives reached the board only in sub 60 (.426),
     together with library match, energy bands, match statistics and GLACIER v14, so it was never isolated.
   - Recall gate (2026-11-25, `fold0-priors-e4`): 41.6% of missing class-3 novel COCONUT truths are strict 1-step
     biosynthetic derivatives (±Me, ±OH, ±O, ±Ac, ±sugar, ±H2) of a COCONUT, LOTUS or training structure (listed
     recall upper bound 16.7% → 51.4%). Public: the 47.7M 1-step virtual natural-product pool (`casmi26-vt0`) gave
     +.004 to +.008 paired, Engine-1 analogue derivation +.002 ([public top
     notebooks](../research/review/2026-11-24-public-top-notebooks.md)).
   - Follow-up if it lifts the board: a full-pool derivative index with a leave-one-out plausibility prior and
     parent-spectrum similarity as ranker inputs, replacing `derivatives.py`, which searches 40 fingerprint-cosine
     parents with no prior (public parent spectra +.001 to +.002, analogue channel +.005 in
     `josepedrosolano/casmi26-v66ag` .517). First check: recall@25/@50 on the 329 missing fold-0 class-3 COCONUT
     truths, current against full-pool. The decoder's analogue start (under [Sampling and
     inference](#sampling-and-inference)) could refine rule edits it cannot reach.
   - Second follow-up: wider derivative settings (`DERIV_MIN_COS` .55 → .45, `DERIV_MAX_PARENTS` 40 → 100,
     `DERIV_TOP_K` 20 → 35); 40-64% of out-of-distribution molecules get no derivative today. Training and kernel
     must use the same settings, so this is a retrain, not a kernel switch.
2. **Natural-product recall before the ranker.** `preranker.json` cuts 85.8M PubChem and COCONUT structures to 100
   with a linear formula using unsigned ppm error and no natural-product priors, blind to timsTOF's about −1.5 ppm
   shift (median `|ppm|` 2.02 on `enveda-180` against 0.19 on MassBank). Change: a pre-ranker with signed ppm error and
   COCONUT, LOTUS and NPAtlas membership, plus a learned natural-product likeness (`NPX`, LightGBM on NP registries
   against `enveda-180` synthetics) as ranker prior columns beside `coconut`. Public: the 710k train ∪ COCONUT ∪ LOTUS
   pool with `NPX` about +.004, `E180X` +.001. Anti-inversion: only 9.3% of class-2 and 2.7% of class-3 truths in
   `fold0/holdout` are COCONUT and 66-79% are `enveda-180`, so a naive fit inverts `NPX`; pair it with NP-reweighted
   training or a decoupled prior head. `npx_v2` and `e180_only_non_np` priors (`priors.py`) went to the board only
   inside Clean Pack v3 (subs 66/67, .405 / .416) with other changes, trained on enveda-180-heavy folds. An earlier local read of NP-likeness and COCONUT fields gave no gain ([data
   rules](../data/data-rules.md)). First check: truth recall in the top 100 on masked class-2 `enveda-np-examples`,
   current against the new pre-ranker.
3. **More timsTOF natural-product queries with other-instrument references in training.** `yuna5577`'s leak-free
   benchmark: timsTOF natural products matched against other instruments' libraries get the answer first 86.8% of the
   time, and with the answer removed the match still promotes a wrong structure for 32% (4% on enveda-180).
   - Reference check (2026-12-02, `outputs/training/logs/class1_reference_check.py`): of 166,326 class-1 lists in the
     five packs, 53% are enveda-180 and 97% of those have no reference outside enveda-180; the board's case, a timsTOF
     query with only other-instrument references, is 2,948 lists (1.8%), 716 of them natural products. Reweighting
     alone cannot teach it; it needs more such queries.
   - Class-2 breakdown (clean ranker, `class2_np_breakdown.py`, n = 343 undocumented novel COCONUT): truth at rank 1
     52%, ranks 2-5 19%, 6-25 12.5%, below 25 5%, not listed 11%. Wrong winners share the truth's formula in 90% but are
     far from it (Tanimoto median .30); 31% come from the library spectral list, 24% from de novo.
   - GLACIER on those isomers (`class2_glacier_check.py`): where the ranker is wrong it prefers the truth in 48%
     (n = 126, fits .30 against .29), so for natural-product isomers the forward model is the bottleneck. Neither
     ICEBERG adds isomer signal ([closed](closed-ideas.md#retrieval-and-ranking)).
4. **MassSpecGym-train natural products back into classes 2 and 3** (about 10.7k more COCONUT structures; fold-0
   candidate rebuild about 1.8 h). They are in GLACIER's training, so their lists need GLACIER inputs hidden or masked
   (`--mask-seen-forward`).
5. **Revisit the inference-only tools on S93's kernel (user, 2026-12-03).** Hand-coded overrides were ruled out to
   keep the ranker from learning shortcuts; each is now worth a single-change board test on top of S93, since local reads
   have mispredicted the board. Candidates, with their history:
   - Demote labelled decoys in open lists (best spectral match below .90: every spectral structure except the best
     match demoted): +.001 on the stack (sub 38), never on the board with the ranker. S93's five-pack reads: board-
     weighted .6219 → .5985 (class-1 W0 .809 → .701, undocumented COCONUT .548 → .555); soft penalties also negative.
   - Lock the spectral leader when the best match is at or above .90: +.004 on the stack (sub 10); the raw-peak shield
     at ≥ .95 on the ranker gave ±.000 (sub 74 against 69). S93's reads: .6219 → .5991 at ≥ .90, .6210 at ≥ .98.
   - Deeper pool lists: depths 150 / 250 / 500 gave −.001 / −.003 / ±.000 (subs 45 / 43 / 44) on S41's ranker, which
     trained on hard lists of about 64 candidates; S93 trains on whole lists, so its answer may differ. Packs are built
     at depth 100, so candidates 101 onwards stay unseen in training: train at the depth the kernel uses (packs and
     GLACIER pairs at depth 200), riding on the next retrain. S94 scored in 213 of 540 minutes; profile depth 200 first.
   - Explicit same-formula pool union (the top predicted formula's `FormulaPool` members): +.001 on the stack
     (sub 11), never split from depth on the ranker.
   - Own collision energy for the predicted peaks: +.001 on the stack (sub 36); the wide tokens add 60 eV, exact own
     energy is not covered. Low value for the board: `enveda-180` is 100% at 20/40/60 eV and `enveda-np-examples` 76%
     within ±5 eV of them (12% at 80 eV).
   - Test-set networking after the five-unit merge instead of inside each unit, and the merge's RRF form (k, 1/rank
     against 1/(1+rank)): untested; networking itself was +.001 (sub 64) and ±.000 later.
   - ICEBERG, as a strictly same-formula, low-weight top-25 step (public `exp355` +.003). Local reads never showed
     much: about +.015 [M+H]+ isomer RR within 1-2 SE for the blend
     ([ICEBERG](../research/encoder/forward-models/iceberg.md)), and no isomer signal beyond GLACIER in the 2026-12-03
     checks, yet it gained +.011 and +.007 on the stack's board (subs 29, 33). The four ranker ports lost on the board
     (subs 48, 49, 54, 55: −.013 to −.022), but none was this narrow form
     ([closed](closed-ideas.md#retrieval-and-ranking)).
   Fold-ranker averaging per unit (S89 +.010) is already planned with the inner-fold rankers
   ([ranker queue](../ongoing/ranker-queue.md)).
6. **Temperature τ for the fold-ranker ensemble (user, 2026-12-03).** Sharpen each member's output before combining,
   at the two combination steps of the five-ranker kernel (5 inner-fold rankers × 5 units):
   - **Within a unit:** today the members' raw logits are averaged, which is linear, so a temperature changes nothing.
     Averaging softmax(logit / T) over the members instead makes T a knob: large T gives back the logit mean's order,
     small T tends to a vote over each member's top candidate. Choose T against the members' typical top-1 to top-2
     logit gap. Two variations: within a unit only, keeping rank fusion across units; or within and between units, one
     softmax(logit / T) average over all 25 members in place of rank fusion (sub 87's probability merge was this at
     T = 1 with one ranker a unit).
   - **Across units:** the merge is 1/(k + rank) with k = 1, and k acts as the temperature (smaller k weighs the top
     ranks more). The board already favoured the sharper merge: rank fusion .411 against the probability merge's .399
     (subs 88 and 87).
   - **Next after S95-S97 (A: five-ranker mean, B: T 0.5 within units, C: one T 0.5 softmax average over 25):** if the
     probability merge wins, T 0.35 and 0.7 around it; if rank fusion wins, k 0 and 0.5.
   - **Also to try, inside the members:** one scalar on the attention logits (`crossencoder/model.py` `attend`, the
     `scale` of `scaled_dot_product_attention`), on the cross-attention to the query spectrum, on the reader across
     candidates, or on all; τ about 0.75-0.85 on the 25-member ensemble first.
   - Evidence from the knee-abnormality competition (`../knee-abnormality`,
     `docs/validation/results/pooling-and-attention/2026-10-22-attention-temperature.md`): on unseen data AUC fitted
     a(τ) − v(τ)/N. Sharpening adds per-model variance that averaging removes. Single models gained from sharpening
     only up to about the training attention width, while the 60-model ensemble kept gaining further: the board picked
     τ 0.4-0.43 against 0.85 from local validation (S188 0.968, first of seven 0.968s). The ensemble part was never
     explained locally.
   - Board only: every inner-fold ranker trained on the other folds' packs, so no local read of the ensemble is
     leak-free. Local reads only check for breakage.

7. **Merged unique-peak GLACIER tokens (2026-12-03).** GLACIER's weights look capped (`glacier-fold0-sqrt` tied
   `glacier-fold0-fixed` on strict out-of-distribution .5880 against .5882; [GLACIER sqrt](closed-ideas.md#retrieval-and-ranking)),
   but the ranker's use of them is not. S94's tokens, the 16 strongest peaks at each of 20, 40 and 60 eV, repeat the
   same m/z across energies: on fold 0's `predicted-wide` (5,000-50,000 rows) they cover a median of 28 unique peaks of
   the store's 140, 55.3% of the merged sqrt mass (top 16 alone: 46.6% at 40 eV, 44.2% at 60 eV). Merging the three
   energies by m/z (0.01 Da) into the 48 strongest unique peaks, each token carrying its three heights
   (sqrt(h20), sqrt(h40), sqrt(h60)), gives 48 unique peaks and 72.4% of the mass at the same token count and speed
   (64 tokens: 80.9%). Replaces S94's tokens; built from the `predicted-wide` stores on disk, no GLACIER rerun; the
   kernel builds tokens the same way. Single change against the incumbent ranker recipe.
8. **Wide match with linear power and energy bands (2026-12-03).** `crossencoder/wide_match.py` computes its
   statistics at power 0.5 only, which flattens the spectral entropy (H 4.58; entropy weighting never active), and
   matches each of 20/40/60 eV against the energy-merged query peaks (`match_mz`, `match_height`), not against the
   query's low/mid/high-energy bands already stored per set (`match_band_mz.npy`, `match_band_height.npy`). Add
   power-1 statistics and band-aligned matching (each predicted energy against its band). An addition, so tested
   after item 7 and on its own.
9. **Bank inflation on undocumented COCONUT queries (2026-12-03).** Since S93's `--drop-class1-libraries`, the
   world-0 share among COCONUT training queries rose .311 → .399, and on world-1 undocumented COCONUT queries the
   ranker's rank-1 pick comes from the bank in .230 of lists; MRR there .536 in S94 against .605 in S92. Prior-only MRR
   also rose (world-1 documented .290 → .344, undocumented COCONUT .183 → .233) with 47% more training steps (21,786
   against 14,845), without raising the prior's share on normal queries. Fix in what the model sees, not in class mix
   or loss weights. After the merger deadline unless time remains.

## Retrieval

- **GLACIER predictions in fp32 (found 2026-12-03).** GLACIER runs under bf16 autocast, and some pairs are not
  reproducible between computations. Fold 0's wide store (local 3090) disagrees with its narrow store on the shared
  20/40 eV peaks by more than 0.05 for 7.1% of 20,000 sampled pairs (fold 4: 5.9%), against 2.2-2.6% on folds 1-3
  (Vast, median difference 0). Recomputing 200 of fold 0's disagreeing pairs with the same checkpoint and code matched
  neither copy (median worst-peak difference .29 against the narrow cache, .36 against the wide), and 100 agreeing
  pairs moved by a median .006. So every training cache and every kernel run draws its own noise on a few percent of
  pairs; the kernel's Kaggle GPU adds another. Not yet known: how much is batch-neighbour dependence and how much is
  the hardware. First check: the same pairs at batch 1 and 128, then fp32 cost; fp32 in both the caches and the
  kernel removes the mismatch.
- **Own collision energy for the ranker's predicted peaks (held for later by the user, 2026-11-22).** Submission 36
  gained +.001 on the stack by predicting GLACIER and ICEBERG at each spectrum's own mean energy, rounded to 1 eV, in
  place of the nearer of 20 and 40 eV. On the fold-0 hold-out, 14% of spectra have no energy and 40% sit at 20 or 40 eV.
  79% of molecules have a spectrum elsewhere: 60 eV (49.6k spectra), then 10-14 and 24-30 eV. Exact own energy adds
  about 0.96× the current ICEBERG pairs, about 15 h [est.], because ICEBERG builds one tree per energy. A 60 eV pair for
  molecules with a spectrum at 50 eV or more adds 0.32×, about 5 h. GLACIER at exact energy costs under an hour. The
  stores key pairs by structure and condition class, so the energy has to join the key, and the kernel needs the same
  rule. The wide store (S93's `--wide-match`) already adds GLACIER at 60 eV; exact own energy remains. Low value for the
  board: `enveda-180` is 100% at 20/40/60 eV and `enveda-np-examples` 76% within ±5 eV of them.
- **Ring-system head read on its own, bias at the label prior.** The topology oracle says a perfect ring-system
  predictor lifts the 1,925 held-out class-2 lists from MRR .569 to .734. The overnight multitask (2026-11-18) left
  the ring head underfit: zero-bias start, recall@1 .25. It also cost bits (`[M+H]+` isomer RR .758 → .745). First
  read: a ring head on frozen carrier-MIST embeddings, bias initialised at log(prior), judged on recall@k and then on
  the unfitted candidate term ([overnight 2026-11-17](../validation/runs/overnight-2026-11-17.md#mist-topology-fine-tune-results-0431-0450-no-go)).
- **Ranker inside the joint fine-tune.** Train the one-model ranker in the same run as the joint encoder → MIST →
  decoder model, so the ranking loss teaches the encoder to separate isomers. Lists are refreshed every few epochs
  (structure-keyed GLACIER cache stays valid); leakage of training structures is the decoder's problem too and gets
  the same answer (bit noise). Only ICEBERG's intensity network could join end to end; its fragment generator cannot.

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
