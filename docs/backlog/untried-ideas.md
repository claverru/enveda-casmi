# Untried ideas

Ideas not yet run, with the evidence behind each. Built, measured or dropped ideas are in
[Closed ideas](closed-ideas.md); active work is in [Ongoing work](../ongoing/INDEX.md). Board values are public
leaderboard MRR@25; "board-like" is the [validation metric that tracks it](../research/evaluation/board-like-metric.md).

## Retrieval

- **One-model ranker as rank, then rerank the top 25 (user's idea, 2026-11-19).** One training with two heads. Head 1
  scores the whole list from the spectral match, fingerprint and priors. Head 2, the cross-encoder with predicted-peak
  tokens, sees only head 1's top 25 and adds a residual starting at zero. The cut is detached, and each head has its own
  listwise loss. This mirrors the stack's rank then forward-model rerank. Evidence: the stack takes the encoder's
  spectral order by default (.963 plain spectral order against .968 for the fast base on the class-1 replay), while the
  one-model ranker re-decides every list and steps over true leaders at about the rate of its training draw.
  Submission 31 scored .412, against .431 for the fast base
  ([review](../research/review/2026-11-19-ranker-vs-champion.md), [board](../ongoing/ranker-external-truths.md)).
  The ranker sees GLACIER peaks only; ICEBERG tokens are a candidate input for head 2. Fine-tuned ICEBERG moved the
  board on the fast base: submission 29 .442 against .431 ([ICEBERG submissions](../validation/submissions/iceberg-submissions.md)).
  GLACIER is cached for every list candidate; ICEBERG needs a new cache, about 12 h on the local GPU for tier A [est.,
  not profiled]; fold 0 of [data splits](../ongoing/data-splits.md) is about 2.5× tier A, because it builds each fragment tree step by step.
- **Ring-system head read on its own, bias at the label prior.** The topology oracle says a perfect ring-system
  predictor lifts the 1,925 held-out class-2 lists from MRR .569 to .734. The overnight multitask (2026-11-18) left
  the ring head underfit: zero-bias start, recall@1 .25. It also cost bits (`[M+H]+` isomer RR .758 → .745). First
  read: a ring head on frozen carrier-MIST embeddings, bias initialised at log(prior), judged on recall@k and then on
  the unfitted candidate term ([overnight 2026-11-17](../validation/runs/overnight-2026-11-17.md#mist-topology-fine-tune-results-0431-0450-no-go)).
- **Prior-free reading far from the library.** With the prior-dropout encoder, the truth's Bernoulli median rank
  without the prior beats the prior below nearest Tanimoto .6: 6,941 vs 19,157 (<.4), 768 vs 1,375 (.4-.6). The
  prior wins above .6. Needs a prior-dropout encoder off the simulated line and a gate on the best-neighbour cosine,
  which I1's fusion already conditions on
  ([overnight](../validation/runs/overnight-2026-11-17.md#e4-prior-dropout-by-distance-band-0055)).
- **Ranker inside the joint fine-tune.** Train the one-model ranker in the same run as the joint encoder → MIST →
  decoder model, so the ranking loss teaches the encoder to separate isomers. Lists are refreshed every few epochs
  (structure-keyed GLACIER cache stays valid); leakage of training structures is the decoder's problem too and gets
  the same answer (bit noise). Only ICEBERG's intensity network could join end to end; its fragment generator cannot.
- **Fragment-match score as a scorer feature.** The graph-free fragment scorer gave +.037 [+.017, +.058] on 359 board
  class-2 rows as a feature of the gated scorer (board-like .342 → .352 outside MassSpecGym training), but was never
  checked on top of the GLACIER rerank, on the timsTOF set or on the visible test
  ([fragment scorer](../validation/runs/fragment-scorer.md)).
- **External and newer public spectra as bank references** (data fix C2). Strong matches from libraries outside
  `train.parquet` promoted late gave about +.003 to +.009 in the public notebooks. Sources: MassBank 2026.03 (about
  3.1k CyanoMetDB plus 1.4k other spectra), the GNPS export delta (1.0M against our 220,849), and the Multiplex
  Synthesis Library (211,818 spectra of 77,177 new passing structures, positional labels often wrong;
  [audit](../research/external-spectra.md#multiplex-synthesis-library)), pending a forum answer on Multiplex.
  2026-11-14 [key audit](../research/external-spectra.md#massbank-202603-and-multiplex-against-our-labelled-structures-2026-11-14):
  MassBank 2026.03 adds only 2,880 new test-adduct spectra; Multiplex 203,175, unmeasurable on validation.
  0.5-2.2 GB of downloads, bank refresh only, no training
  ([data audit](../research/review/2026-11-12-data-audit.md)).
- **Depositor priors** (data fix C3). PubChem `SID-Map` depositor classes (never the NIST depositor). ChEBI and
  PubChemLite membership already gave +1.1 board-like in the open-regime union
  ([version 5](../research/encoder/forward-models.md#version-5-database-memberships-2026-11-14)); depositor classes are
  the untried remainder.
- **Protected candidate merge.** Keep generated candidates below a protected database list. Participants report
  generated parents lowering .464 to .456, and the oracle agrees that de novo adds little above a database list
  ([retrieval next steps](../research/encoder/retrieval-next-steps.md)); today one scorer ranks all lists.
- **Rule-based analogues: search, edit, rank.** Natural products come in families, so a new one is often a known one
  plus or minus a sugar (162.05 Da), a hydroxyl (16.00), a methyl (14.02), an acetyl and similar. For each of about
  34 common edits of mass Δ, look up pool structures of mass M − Δ, keep the ~20 whose fingerprint best matches the
  predicted one, apply the edit at every possible site with about 46 one-step reaction rules (~40 candidates of the
  right mass), and rank them on fragment explanation, fingerprint match and similarity. Reported elsewhere
  (unverified): on natural products hidden from library and pool, the truth reaches the candidate set for 39-65% and
  MRR@25 is .175-.37 against .10-.26 without it; fingerprint match alone as the ranker added only .016. Those
  benchmark molecules almost all have a close pool relative (median nearest Tanimoto .80), and on the leaderboard the
  approach scored .451 against .472 without it, so try it as evidence or for close relatives only.

## Decoder training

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
- **Second full-cache pass at token width 512.** `pretrain-full-t512 --resume --pretraining.epochs 2`, then a
  `-cool2` branch from `pass-2.ckpt`. Pass 1 was still falling at its end (graph .0957 → .0935 over the last 175k
  steps, .0919 after the cooldown), and the full cache against 5M is worth p̂ +.0214 ± .0042. About 12.6 h plus 1.3 h;
  taken off the queue on 2026-11-12 for encoder passes
  ([full-cache pretraining](../validation/runs/full-cache-pretraining.md)).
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

- **ICEBERG at each spectrum's own collision energy.** Rule 6 predicts at the nearer of 20 and 40 eV to the list's
  mean energy. In `enveda-np-examples`, 26% of spectra are at 60 or 80 eV and 34% are stepped (20/50, 20/40/60,
  20/40/60/80), and the generator-tuned ICEBERG trains on energies rounded to 1 eV. It changes scores, not reach,
  so it belongs with whichever rank-1 setup wins
  ([setups](../research/review/2026-11-20-iceberg-submission-setups.md)).

Evidence for the first five items is the [generation audit](../research/evaluation/generation-audit.md) of 2026-11-04
on `unfold-e5` (CPU probes on the 256 validation molecules under 30 heavy atoms, 64 samples for small and 32 for
medium molecules). For molecules of about 25 heavy atoms, the bulk of the hidden test, inference changes give 1-2%
found at best: the gains there come from training the decoder. Since retrieval, de novo matters mostly for class 3.

- **Rank fusion.** Rank by rank score + 2·ln(sample count) + 0.02·(log-likelihood of the candidate's bits under the
  predicted bit probabilities). At 64 samples MRR .122 to .146 under 30 atoms and .203 to .246 on small molecules,
  cross-validated on two halves; neutral at 16 samples. Weights rest on 52 found molecules. Today the de novo list is
  ranked by count inside the candidate scorer.
- **Validate at the Kaggle setting.** Validation uses 16 samples and Kaggle 64, and the better ranking flips between
  them (count ranking hurts at 16, helps at 64). Score at least the final epoch with 64 samples and the submitted
  ranking, or fusion cannot be tuned.
- **Fewer steps, more samples.** 25 steps with the exact two-step posterior (the noise kernels compose): found from
  noise 23.4% at both 50 and 25 steps. Found on small molecules 24.8%, 30.0% and 34.7% at 16, 32 and 64 samples;
  medium 1.3% to 1.8% from 16 to 32. Spend the saved steps on samples (up to about 500), weighted toward small
  molecules, after rank fusion so MRR follows.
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
  1. Rebuild the validation and mined tables with it and refit. The formula weights also change MIST's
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

## Representation

- **Distillation as encoder pretraining** (set aside 2026-11-08 by the user;
  [pretraining alternatives](../research/encoder/pretraining-alternatives.md)). Noisy-student on GeMS-A (option 1): a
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
  for an encoder retrieval read, and give the ranker out-of-fold training rows. [Data splits](../ongoing/data-splits.md#roadmap-user-2026-11-20) keeps it open as a later, optional
  preranking K-fold.
- **One `refit_ranker` command per retrieval bundle.** Sub 18 shipped a scorer fitted on another encoder's features.
  Today's refit chain (`outputs/experiments/joint-retrieval/v4blend`) took validation lists, mined lists, tables,
  GLACIER union features and fits by hand. One command from the kernel's own code would run after every encoder
  export, about an hour.
- **Shared content-keyed caches.** GLACIER statistics, member names, Morgan bits, MIST spectrum outputs and fragments
  live in each run's work folder, so new runs recompute them unless seeded by hand. On 2026-11-17 that cost about
  45 GPU minutes plus two name decodes of 450k structures. One cache under `outputs/cache/`, keyed by spectra,
  candidate and checkpoint hashes, removes the step.

- **No-de-novo diagnostic submission.** The current bundle without the de novo list reads what the decoder line is
  worth on the board (expected .012-.018); the other two diagnostics ran (submissions 5 and 6,
  [gap to the top](../research/review/2026-11-12-gap-to-top.md#diagnostic-submissions)). Locally, dropping the de
  novo list costs validation weighted .440 → .369 (class 3 → 0) and the timsTOF set .862 → .849
  ([feature ablation](../research/evaluation/timstof-eval-set.md#feature-ablation-of-the-linear-scorer)).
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
