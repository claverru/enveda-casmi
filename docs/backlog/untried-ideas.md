# Untried ideas

Ideas not yet built, with the evidence behind each. Tried or built ideas and their results are in
[Closed backlog ideas](../ongoing/autoresearch/closed-backlog-ideas.md). Evidence is from the competition's data
page, read on 2026-11-01, unless stated otherwise.

## Retrieval

- **Documentation prior from PubChem counts.** Score database candidates by ln(1 + PubChem substance records) +
  ln(1 + PubMed articles). In the public notebooks this prior, with PubChem candidates and forward models, took the
  board from .30-.34 to .44-.465 ([public notebooks](../research/public-notebooks.md)); our lowest-CID proxy
  already lifts validation re-ranking (hit@1 .531 → .614, [candidate re-ranking](../research/encoder/candidate-reranking.md#database-priors)).
  The counts come from public NLM downloads (CID-SID, CID-PMID), rebuilt by us.
- **Protected rank 1.** Keep the library leader at rank 1 when its spectral match is very strong and let other
  signals reorder ranks 2-25; letting a weaker signal change rank 1 cost .359 against .472 in a public notebook. Our
  candidate scorer can learn this; check its class-1 hit@1.
- **Protected rank 1, measured.** Putting the spectral leader first when its cosine is ≥ .85-.90 gives board-like
  +.012 to +.014 on submission 4's tables (class 1 .752 → .81-.82, classes 2 and 3 unchanged), and makes a boosted or
  MLP ranker safe below it ([gap to the top](../research/review/2026-11-12-gap-to-top.md#rank-1-lock)).
- **Analogue features back in the linear scorer.** Removed with the MLP scorer; with the linear scorer and board
  weighting they give class 2 +.044 [+.015, +.075] on board rows of the `s3-analogue2` tables
  ([gap to the top](../research/review/2026-11-12-gap-to-top.md#analogue-features)). Re-check the timsTOF set after
  the rank-1 lock.
- **Second fingerprint predictor.** A binned-spectrum MLP without the kNN prior as extra pre-ranker and scorer
  features: the scorer's class-2 order follows the single encoder's bits 96% of the time, and those bits are weakest
  on novel molecules ([gap to the top](../research/review/2026-11-12-gap-to-top.md#ranked-levers)).
- **Bank of all spectra at inference.** The deployed kNN bank is a fold-0 training refresh (1.89M of 2.54M rows):
  2,048 held-out structures and spectra failing the test-adduct, 20 ppm or 5-peak filters are missing, about 3.8% of
  structures. A submission bundle should refresh the bank over every usable train spectrum
  (`scripts/pipeline/refresh_memory.py`).
- **Same-formula re-ordering by a forward model.** The public notebooks reorder same-formula candidates with
  forward models (GLACIER, ICEBERG; about +.02 on their ladder). Our fragmentation score is a training-free stand-in.
- **External spectral libraries overlay.** Strong matches from MassBank or other public libraries outside
  `train.parquet` promoted late, about +.003 to .009 in the public notebooks; check licences first.
- **Protected candidate merge.** Keep generated candidates below a protected database list. Participants report
  generated parents lowering .464 to .456, and no displacement of leaders with score-frozen insertion.
- **Rule-based analogues: search, edit, rank.** Natural products come in families, so a new one is often a known one
  plus or minus a sugar (162.05 Da), a hydroxyl (16.00), a methyl (14.02), an acetyl and similar. For each of about
  34 common edits of mass Δ, look up pool structures (training, COCONUT, PubChem) of mass M − Δ, keep the ~20 whose
  fingerprint best matches the predicted one, apply the edit at every chemically possible site with reaction rules
  (about 46 rules, one step, ~40 candidates of exactly the right mass), and score them with a trained ranker on
  fragment explanation, fingerprint match and similarity. Reported elsewhere (unverified): on natural products hidden
  from both the spectral library and the candidate pool, the truth reaches the candidate set for 39-65% and MRR@25 is
  .175-.37 against .10-.26 without it; fingerprint match alone as the ranker added only .016, so ranking the edits
  is what matters. Those benchmark molecules almost all have a close relative in the pool (median nearest Tanimoto
  .80), and on the leaderboard the approach scored .451 against .472 without it, so the hidden test's novel molecules
  seem mostly beyond one or two edits. Earlier report: reaching 46% of truths, 16.5% at a Tanimoto cap of .55, Class 3
  MRR .03-.08. Complementary to the decoder: edits cover molecules with a close known relative, generation the rest;
  pool both before ranking. Analogue start (decoder training section) is the generative counterpart.
- **Pool kNN memory with a learned query (structure-keyed).** Pool structures are neighbours that shape the prior,
  never candidates. Evidence:
  - The pool-coverage probe: 84% of novel held-out molecules have a ≥ .7 neighbour among the 85.8M leak-free
    PubChem plus COCONUT structures (`data/prepared/pretraining-v1.1-da70167cce11`).
  - The pool-prior probe on `ft-fixed-h`: an oracle pool prior gives p̂ .06 → .26, but a predicted-bit Tanimoto
    lookup gives only +.004 alone and +.009 averaged with the training prior.
  - Local analysis: the predicted bits retrieve almost entirely through the kNN prior, while the learned spectrum
    query finds better best neighbours (+.065, about 8× the shortlist depth).
  - Next step: give pool structures keys in the existing memory space with a fingerprint tower and search them with
    today's frozen query (E1: no encoder training, about 0.75 GPU hours; gates on weighted and best Tanimoto, then
    p̂). Inference is one exact streaming pass over 4.2 GB of gap-encoded fingerprints on Kaggle, with no index.
  - Design and gates: [Pool memory retrieval](../research/encoder/pool-memory-retrieval.md). The earlier
    cold-start design is in [Retrieval training](../research/encoder/retrieval-training.md) (idea 4).
- **Silence false bit tokens.** On the knngrad checkpoint, padding the false tokens among the 64 or setting their
  strength to 0 lifts found from 13.4% to 22.5-22.9% (bit-token probe, rankless night). False tokens keep strength
  .27-.33 in every encoder tried; live strengths, a count-matched set, focal loss and a learned gate did not lower it.
  Untried: a per-token true/false classifier on the chosen 64 (features: probability, prior agreement, neighbour
  vote share), trained with BCE on the token's truth and used as the strength.

## Decoder training

- **Retest pooled bit tokens on the next pretrained decoder.** pooledbits-e5 (8 pooled tokens over all 4,096 bits added
  to the top 64) led the epochs 3-4 MRR average of the 2026-11-05 fine-tuning night (.0904 against .0778 without a
  teacher) within the run-to-run spread, at about 2 points of validity. Retest it on the champion recipe (clean
  pretraining, 2-epoch fade) against clean-fade2k3-e5. Code: `outputs/training/pooledbits-e5/code`.
- **Decoder input and loss simplification.** On the 2026-11-04 short pretrainings, dropping the per-atom cycle counts
  and six-walk, dropping the pair walk counts, and RRWP (K = 16) in place of four structural feature groups all came
  out level, RRWP also on the best decoder; none was ported, and `src` still computes the adjacency powers twice
  (`cycle_features` and `small_rings`). Untested removals: the valence-gap input (an exact linear function of the
  neighbour counts), strain flags, the ring-pair loss weight, the valence and hydrogen-total losses, fragment
  features and `endpoint_product`. A change for the next re-pretraining
  ([Decoder simplification audit](../research/decoder/simplification-audit.md)).
- **Repair trained on FRIGID drafts.** The graph decoder repairs FRIGID drafts from t=5 but trains only on noised
  true molecules. A one-pass fine-tune on drafts from predicted fingerprints, aligned to their true molecules by
  maximum common substructure and mixed with the usual noised truths, would match its training to its use.
  FRIGID makes about 18 drafts a second, so 40,000 molecules take about 40 minutes. Only drafts with the right
  heavy atoms can be aligned.
- **Isomer spectrum margin.** On identical noise, require lower graph loss with the right spectrum than with a
  same-formula isomer's spectrum, turning the right-against-wrong cliff gap into a training target.
- **Peak-token ablation.** Train once with bit tokens but no peak tokens. FRIGID works from fingerprints alone, and
  the cliff test's wrong-spectrum gap mixes peaks and bits, so whether our decoder uses the peaks is unmeasured.
- **Simulated spectra.** Train on GLACIER simulations (MIT). MIST rose .262 to .433 Tanimoto on MassSpecGym, but we
  hold ten times its structures.
- **Charged structures.** Graphs hold neutral atoms only, so about 1.7% of training structures, including nitro
  groups, are excluded and unreachable. Measured on 2026-11-01.
- **DualLGD or DiffMS decoder.** Allowed, downloaded in `data/external/{duallgd,diffms}/` and taking 2048 bits,
  which our 4096-bit predictions fold to. Their weights do not fit our network, so using them means replacing our
  decoder and losing peak tokens, the hydrogen head and the solver; both need porting from Python 3.10 and
  torch_geometric, saw only exact fingerprints, and DiffMS is too slow for 9 hours. DualLGD is the fallback if our
  pretraining disappoints. Its other ideas, attention across all pair tokens and stronger fingerprint conditioning,
  are untried here.

- **Context detector for bit tokens.** A token mixer with a per-token detection loss, replacing the fixed gate, pretrained
  on calibrated donor fakes and kept in fine-tuning on real encoder tokens. Ceiling +9.5 found (false tokens at strength 0);
  a same-formula pool posterior adds only +.03 within-top-64 AUC on novel S, so gate it first with the inference-only
  recalibration probe ([ELECTRA bit pretraining](../research/decoder/electra-bit-pretraining.md)).

## Sampling and inference

Deferred to the decoding and submission stage. Evidence for the first five items is the generation audit of
2026-11-04 on `unfold-e5` ([Generation audit](../research/evaluation/generation-audit.md); CPU probes on the 256 validation molecules under 30
heavy atoms, 64 samples for small and 32 for medium molecules). The audit found the sampler, solver, plausibility
filter, metric key and deduplication correct, and that for molecules of about 25 heavy atoms, the bulk of the
hidden test, inference changes give 1-2% found at best: the gains there come from training the decoder.

- **Rank fusion.** Rank by rank score + 2·ln(sample count) + 0.02·(log-likelihood of the candidate's bits under the
  predicted bit probabilities); `rank_by_score` ignores both. At 64 samples MRR .122 to .146 under 30 atoms and
  .203 to .246 on small molecules, cross-validated on two halves; neutral at 16 samples. Weights rest on 52 found
  molecules, so confirm before freezing. Free.
- **Validate at the Kaggle setting.** Validation uses 16 samples and Kaggle 64, and the better ranking flips between
  them (count ranking hurts at 16, helps at 64). Score at least the final epoch with 64 samples and the submitted
  ranking, or fusion cannot be tuned.
- **Fewer steps, more samples.** 25 steps with the exact two-step posterior (the noise kernels compose): found from
  noise 23.4% at both 50 and 25 steps. Found on small molecules 24.8%, 30.0% and 34.7% at 16, 32 and 64 samples;
  medium 1.3% to 1.8% from 16 to 32. Spend the saved steps on samples, weighted toward small molecules, after rank
  fusion so MRR follows.
- **Formula-kept repair.** 4.1% of valid samples lose their formula; in all 62 of 62 mismatches one atom ends 2 bond
  orders short after the greedy upgrades (C 49, N 13) and RDKit adds 2 H. A hydrogen-transfer repair (give the short
  atom 2 H, take one from each of the two cheapest donors, refit) fixed 60 of 62. None was the truth and they rank
  last, so the gain is about 4% more usable samples. Recheck on the joint solver (`jointh-e5`), whose fallback keeps
  the old greedy loop.
- **Disconnected samples.** 1.4% of samples are invalid because the spanning tree runs out of atoms with spare
  valence.
- **More samples.** 64 to about 500 at inference, no retraining. See fewer steps, more samples above.
- **Repeated refinement.** Demoted by the audit: for small molecules that were not found, the best candidate's median
  Tanimoto to the truth is .335 and none reach .7 (medium: 2.7%), so there is nothing close enough to refine. A
  corrector re-noising variant was worse, 38.3% against 47.7% found from t=20. Earlier evidence: `dropout-e10`
  recovers 66.8% from t=10 with the true formula; FRIGID's forward-model refinement raised NPLIB1 top-10 from 20.15
  to 25.27.
- **Atom projection for FRIGID drafts.** Only drafts with exactly the formula's heavy atoms are repaired, about a
  quarter in the true-fingerprint check. Map matching atoms, drop extras and add missing ones unbonded, then repair
  from t=10-15 so every draft becomes repairable. No retraining.
- **FRIGID only in the final validation.** FRIGID adds about 7 minutes to each validation pass for numbers read once;
  run it in the last epoch only. `generation.frigid_samples` is 0 for now.
- **Query diversity.** Vary bit tokens per sample and rank by frequency. MARLIN loses 4.11/8.60 top-1/top-10 without
  30% per-sample bit dropout.
- **Forward-model refinement.** FRIGID rose 20.15 to 25.27 top-10 on NPLIB1; DiffMS 8.34 to 13.33 top-1 at 10x
  compute.
- **Sampler retune.** DeFoG target guidance and 4x substeps. Validity at 10% of its steps is 91.7% against 99.0%;
  DiffMS uses 500 steps. No exact-recovery evidence, and the solver already makes nearly every sample valid.
- **Analogue start.** Noise a kNN neighbour with the same heavy atoms to t=5-10, then denoise. On `isomer-head-e5`:
  8 of 64 molecules found from t=5 and 6 of 64 from t=10, against 1 of 64 from pure noise. Only 13% of validation
  molecules have such a neighbour.
- **Analogue inpainting.** Lock bonds of atoms whose peaks stay unshifted against a neighbour, as in ModiFinder and
  RePaint. A top-8 neighbour of any formula is within 6 edits for 69% of NP, but 39% once the true scaffold is
  excluded. ModiFinder's licence is unconfirmed.
- **Decoy guidance.** Use (1+w) x right - w x decoy logits, with a same-formula spectrum or an early checkpoint as
  the decoy. Costs 2x sampling.
- **Chromatic pair updates.** From t=20, update random pair classes in turn, rerunning the denoiser between them.
  Costs 1.4-2.2x sampling.
- **Motif particles.** Lock a neutral-loss motif into a share of samples equal to its precision. Precision against
  base rate: hexose 64%/4.7%, ketene 44%/6.5%, glucuronic 36%/0.3%, deoxyhexose 23%/1.3%, pentose 5%/0.7%; too
  weak for hard locks.
- **Real-molecule rules.** Beyond Tier A, compare generated graphs with training structures on strain, unstable
  groups, SA score and NP-likeness, and reject or guide with the rules that separate them. A participant reports
  that GFN2 energies did not separate generated isomers from real ones.
- **Soft structure penalties.** Bridged rings of 4 or fewer (.09% real, 52% rewired) and similar rules fire on real
  natural products, so use them as ranking penalties only. PAINS, BRENK, MOSES and SA score filters are not
  validity tests and reject natural products.
- **Fragment rescoring.** Weak on its own: truth beat random isomers 71-76% of the time, but kNN isomers only
  47-65%.
- **Pool candidates across fine-tunes.** Six final rankless fine-tunes each find 13.3-14.9% of fold-0 molecules, but
  their union finds 110 of 503 (21.9%), and each gains 14-24 and loses 12-18 molecules against another; candidates
  from several encoders (or more samples per formula) reach far more truths before ranking (rankless night,
  per-molecule found sets).

## Formula

- **Formula scoring.** Add evidence from fragment sub-formulas. SIRIUS and its derivatives are banned; MIST-CF is
  named on the data page. Measured 2026-11-03 on frigid-e5, 503 validation molecules, top 256 candidates: adding
  the share of MS2 intensity explained by protonated or deprotonated closed-shell subformulas raised top-1 from
  80.7% to 82.1% (cross-validated +0.8 and +1.5 points) and top-5 from 92.8% to 93.4%. The true formula explains
  73% of intensity, a typical wrong candidate 55%. Untried: radical and adduct-carrying fragments, and neutral-loss
  checks between peaks (a fragmentation tree). Scripts: scratchpad `explain.py`, `explain_report.py`. MS2 isotope
  pairs are no help: Cl-like 1.997 Da pairs appear in 33% of chlorine spectra against 24% of spectra without Cl,
  Br or S.
- **Higher halogen limits.** `candidate_formulas` caps Br at 3 and I at 3, excluding 30 natural products; raising
  them to about 6 is a recall gain.

## Representation

- **GNPS Multiplex Synthesis Library as extra encoder data.** Checked 2026-11-06 ([External spectra](../research/external-spectra.md),
  keys in `data/external/overlap-check/work/library_keys.parquet`): the FILTERED partitions hold 270,901 spectra of
  82,996 structures, 80,207 not in our training data and 77,177 passing our structure filters (211,818 spectra), 28% of
  our train keys. Positive mode only, Orbitrap, all test adducts; narrow chemistry (ester and amide conjugates of bile
  acids, fatty acids, amino acids, phenolic acids, catechins). Labels are expected reaction products with positional
  isomers unresolved: only 25% of spectra report no known isomers. Use for encoder pretraining or as down-weighted
  extra training data, kept out of validation; the zero-isomer subset (about 67k spectra) is the clean start. Every
  other library checked (GNPS ion-mobility, ReFRAME-CCS, TIMS-Bench, 12 small natural-product libraries) adds almost no
  structures.
- **Peak cap.** We read 100 peaks. About half of `enveda-np-examples` spectra exceed 128 peaks, and the 99th
  percentile is 1,446, but in the visible test the top 100 peaks hold 98.3% of intensity (research agent,
  2026-11-03, [Light encoder ideas](../research/encoder/light-encoder-ideas.md)). Low priority; if tried, 150 peaks with an intensity floor.
- **Rare-bit recall on novel molecules.** On `unfold-e5`, 75% of missed true bits on novel molecules have a kNN
  prior under .05 and the residual head pushes them lower; recall is .925, .567 and .233 for Morgan radius 0, 1
  and 2. Prior-free fold heads helped (+1 point novel); prior dropout with a gate, a neighbour-confidence input and
  a learned sharpness did not. Untried: a prior-free head whose output is mixed only for bits the prior rates
  rare, and per-bit loss weighting on the prior-free heads.
- **Learned formula reranker.** MIST-CF style transformer over candidate-annotated peaks for the top 30-64
  formulas (MIT). After the ppm term, the share of intensity explained by subformulas adds only +0.6 to +1.2 points
  of top-1, and formula gains have not yet raised found. The annotation code is in `outputs/tasks/subformula-e5.patch`.
- **Encoder pretraining on GeMS (next after the decoder pretraining line).** Decided 2026-11-06 to choose the task by
  transfer to fine-tuning ([Encoder pretraining objectives](../research/encoder/pretraining-objectives.md)): shortlist masked peak m/z (with the
  pair-bias, neutral-loss and isotope leaks closed), data2vec-style masked latent prediction, and fake-peak detection
  (replace rather than insert, donors near the precursor, a shortcut test), self-training on our own fingerprint
  predictions as fallback; screen each by an encoder-only fine-tune on all of fold 0 read on bit precision and
  fingerprint loss, then the full fine-tune for the winner. Data: GeMS
  (MIT, `huggingface.co/datasets/roman-bushuiev/GeMS`), positive mode only, mostly Orbitrap; GeMS-A about 42M spectra,
  random slices of 50k, 500k and 5M (`data/external/gems/`, 50k and 500k downloaded). Per spectrum it stores the top 128
  peaks (m/z, intensity normalised to the base peak; median 48 peaks), precursor m/z, charge (always 1), retention time
  and the source MassIVE run (50k spectra from about 20k runs). All encoder inputs map: peaks through `clean_peaks`
  (top 100, below precursor + 2 Da), collision energy, signal level, precursor shift missing, timsTOF 0, adduct
  `OTHER_ADDUCT`; the DreaMS embeddings are ignored. Reading HDF5 needs `h5py` (not a dependency; use
  `uv run --with h5py` for the one-time conversion). Our own training spectra are not used: only the training folds
  would be leak-free, and they add no information the supervised loss does not already see. Earlier evidence against
  (DreaMS never beat the light encoder) concerns DreaMS's architecture, not pretraining our encoder.
- **Encoder ensembling.** Average fingerprint logits from 2-3 seeds; each model needs its own memory table (about
  1.3 GB). For the final submission only.
- **More spectra.** [FragHub](https://github.com/eMetaboHUB/FragHub) overlaps the training data and may add
  spectra. GNPS propagated annotations were excluded for their inferred labels.
- **Curation.** The data page lists deisotoping, per-window top-N and intensity floors.
- **Instrument adaptation.** `enveda-180` shares the test instrument but not its chemistry; `enveda-np-examples`
  shares both but holds 250 structures.
- **MIST encoder.** Dropped 2026-11-03. The MassSpecGym checkpoints (MIT, formerly `data/external/mist/`, deleted 2026-11-07) are positive mode
  only, take the formula and peak subformulae as their only inputs and saw no timsTOF data; the NPLIB1 ones are
  probably a banned SIRIUS derivative. Fingerprint Tanimoto .433 on MassSpecGym. Retraining the architecture on our
  data with negative adducts is the only way back in.

- **Distillation as encoder pretraining (set aside 2026-11-08).** Two options from
  [Pretraining alternatives](../research/encoder/pretraining-alternatives.md), deferred by the user in favour of
  the non-distillation ones:
  - **Noisy-student on GeMS-A** (its option 1): a frozen fine-tuned encoder with its kNN memory labels clean GeMS
    spectra with its kNN query and prior-informed bit probabilities; a new backbone regresses both from noised
    copies (cosine on the query, soft BCE on the bits). The only option that trains the kNN query and the readout
    on the real task's targets. About 90 lines, about 2 h per GeMS-A pass (estimate); needs a teacher-init control
    so a gain is not just extra epochs.
  - **DreaMS-embedding distillation** (its option 4): regress a projection of the precursor token onto the 1,024-d
    `DreaMS_embedding` stored in the GeMS A1 slices. About 45 lines, a one-minute probe; a level result is expected,
    since DreaMS never beat the light encoder.

## Validation

- **Diagnostic submissions.** Spectral list only, current without the de novo list, and COCONUT and labelled
  candidates above the other PubChem rows: three board reads of the class-1 share, the decoder's board value and
  whether the hidden class 2 is mostly COCONUT ([gap to the top](../research/review/2026-11-12-gap-to-top.md#diagnostic-submissions)).
  The two public scores already say class 2 is .37-.50 of the test, not .325.
- **Scaffold split.** Hold out whole Murcko scaffolds as a Class 3 proxy, because a random split leaves close
  analogues in training.
- **Class 1 proxy.** Hold out spectra of structures that stay in training through another library.
- **Hidden natural products by distance.** Hide natural products completely, their spectra from the reference library
  and their structures from every candidate pool, so only generation or editing can reach them, and report MRR@25
  and found by the Tanimoto to the nearest remaining pool structure (for example under .5, .5-.7, over .7). The far
  bins are the fair test of de novo generation, the near ones of retrieval plus editing, and the split shows whether
  the two add up. Our validation has only about 59 natural products per fold, with natural-product MRR of
  .003-.035 so far.
- **MassSpecGym benchmark.** MIT licence, downloaded to `data/external/massspecgym/` on 2026-11-03 and deleted on 2026-11-07
  ([Run artifacts](../validation/run-artifacts.md)): 231,104 spectra
  of 28,929 molecules, positive mode only ([M+H]+ 84%, [M+Na]+ 16%), Orbitrap 74% and QTOF 23%, parent mass median
  354. Almost all of it is in our training data by InChIKey first block: 99.5% of its train molecules, 98.5% of val
  and 97.9% of test, spread over pluskal_ms2, gnps, riken, mona, msdial and massbank. So it adds nothing for
  training or pretraining; its value is the MCES split. Remove its 2,998 test molecules from our training, then
  score with its known-formula protocol (top-1 and top-10) for a like-for-like comparison with DiffMS 2.3% and
  FRIGID 8.2% top-1. Unlike the hidden test it has no timsTOF, no negative mode and 2 of the 10 test adducts. Check
  the competition ruling before use.
- **Fixed-noise ELBO and a larger fine-tune validation.** A diffusion ELBO of the true graph with one fixed noise draw
  per step costs about 1/16 of a 16-sample evaluation and gives every molecule a deterministic score, as a screen for
  model and training changes (blind to sampler changes). Validating on 2,048 held-out molecules with seeded sampling
  would bring the paired standard error of novel p̂ from .0034 to about .0017. Both need the check on saved
  checkpoints first ([Decoder metric](../research/evaluation/decoder-metric.md)).
- **Seed noise.** Rerunning `dropout-e5`'s validation with other sampling seeds found 9 molecules against 21, so
  differences of a few molecules are noise. Average two or three generation seeds, or use more samples, before
  calling small gains.

## Tooling

- **Kaggle bundle for FRIGID.** Export does not bundle FRIGID's checkpoint, tokenizer or length table, so a
  submission with `frigid_samples` above 0 would fail. `just export` and a full submission are both untested.
- **Prediction script hygiene.** From the [generation audit](../research/evaluation/generation-audit.md), 2026-11-04:
  `scripts/pipeline/predict.py` seeds only NumPy, so torch sampling makes submissions irreproducible. Prediction now
  runs fp16 with a compiled denoiser ([optimisation pass](../ongoing/training-speed.md#optimisation-pass-2026-11-10));
  its T4 speed, and whether Triton compiles there, need one Kaggle GPU dry run.
- **Submission automation.** The knee-abnormality repository's `submission_job` and `submit-to-kaggle` skill
  upload a bundle, run the notebook and record the score.
