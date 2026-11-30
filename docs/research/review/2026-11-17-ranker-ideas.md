# Ranker ideas after the cross-encoder (research, 2026-11-17)

Read-only research after the [cross-encoder postmortem](2026-11-17-cross-encoder-postmortem.md), whose three ideas the user
judged repackagings. Sources: the repository docs named in each item, `outputs/experiments/cross-encoder/hard.json`
and a web search. Nothing was run; no parquet or npz was opened. Tags: **[local]** in our docs, **[board]** public
leaderboard, **[est.]** my arithmetic or estimate, **[lit.]** a page fetched today, **[second-hand]** a search
summary, a recalled paper or a claim quoted elsewhere, not read at the source, **[check]** a fact to confirm before
relying on it. Deep learning only: no boosted trees, no hand-tuned rules.

One discrepancy to settle: the brief says about 800 hidden molecules, [competition facts](../../metadata/competition.md)
say about 400, and our "one public molecule ≈ .004" implies about 250 public molecules, so about 800 **[check]**.

## Verdict

- **The binding constraint is information, and on the fingerprint side it is reach.** The Morgan target ranks the
  truth first among isomers (.99); the prediction does not (.52, novel .39), and its failures follow distance from
  the library, not closeness of the isomers. Heads over the existing channels are saturated: four have tied.
- **The forward model is the open question.** Fine-tuned GLACIER does not degrade with novelty (isomer rank .707
  novel against .713 all) but stops at .71. Nothing on disk says whether .71 is the spectrum's ceiling or the model's
  resolution. The [ceiling plan](#ceiling-analysis-plan) is CPU only and decides which half of the ideas is alive.
- **Close competitors are not where the head loses most.** Lists with a competitor at Tanimoto ≥ .8 read .685;
  the other 1,364 read .52 (arithmetic on `hard.json`). The loss sits where the spectrum is badly read.
- **Rank ideas by whether they change what a candidate is compared with.** Top five: calibrated evidence from the
  best available spectrum of each candidate; a retrieval-augmented forward model; global-topology targets beside
  Morgan bits; a dense structure verifier; fragmentation ancestry from MSnLib.
- **Boldest bet:** fragmentation ancestry learned from the MSnLib MS3 trees, a real-data replacement for the
  fragmentation trees we may not use.

## Diagnosis

| Evidence | Number | Reading |
|---|---|---|
| Truth's reciprocal rank among mined isomers with the true fingerprint ↑ | .99; an identical-fingerprint candidate in 1.7% of lists [local, [identity objective](../encoder/encoder-identity-objective.md#1-diagnosis)] | The target separates isomers. The objective is not the limit |
| Same with the predicted fingerprint ↑ | .518, novel .393 [local] | The prediction is the limit |
| What predicts failure | Spearman with bit recall .60, with the nearest isomer's Tanimoto −.08 [local] | Reading quality, not isomer closeness |
| Cross-encoder without atoms, held-out class 2 ↑ | truth listed .569 (1,925); closest ≥ .8 .685 (561); novel closest ≥ .8 .624 (213) [local, `hard.json`] | The other 1,364 lists read .52 [est.]. A close competitor marks well-covered chemistry |
| Same, all held-out novel ↑ | .436 [local, training-time validation, another report] | Novel lists without a close competitor are probably lowest [est.]; the cell is not on disk |
| Fine-tuned GLACIER, [M+H]+ isomer rank ↑ | .713, novel .707; fingerprint .588 / .458 [local, [bets](../encoder/forward-model-bets.md#bet-1-readouts)] | The forward direction does not lose to novelty; it is flat at .71 |
| GLACIER realism (truth entropy similarity) ↑ | released weights: .588 in its training subset, .469 outside; fine-tuned: .705 on held-out Enveda-180 [local, [forward models](../encoder/forward-models/assessment.md#realism-the-truths-predicted-spectrum-against-the-real-one)] | A 12-point seen/unseen gap for the released model; unmeasured for the fine-tuned one on natural products |
| Truth first: GLACIER, fingerprint, either ↑ | 51%, 38%, 61% (released weights) [local] | Complementary errors; a channel with different errors has room |
| Decoder samples as a fingerprint, novel top-64 recall ↑ | radius 1 .726 against the input's .753; radius 2 .444 against .411 [local, [fingerprint gaps](2026-11-15-fingerprint-gaps.md#decoder-samples-as-a-fingerprint)] | The decoder is as neighbourhood-bound as the predictors |
| Heads over existing inputs | FLARE +.2 points, listwise 0, comparator +.8, cross-encoder below the stack [local] | The combiner is saturated |
| Board transfer | model changes +.035 and +.020; refits −.011 to +.003 [board, [direction memo](2026-11-16-direction-memo.md)] | Only new evidence from a model moves the board |
| Public fingerprint nets retrained 26.5% better offline | lost .013 to .024 on seven board swaps [board, theirs] | Contrary evidence: in a 56-candidate pool, better bits did not pay. It limits what idea 3 can claim |

- **Information:** binding. The inverse model reads through library neighbours; the forward model is flat for a
  reason not yet measured.
- **Data:** binding only as structures with real spectra. One epoch saturated the head; more of the same is not.
- **Objective:** not binding. The target separates isomers; listwise, contrastive and rank losses all tied.
- **Ceiling:** unknown. It decides whether the forward ideas (2, 7, 8, 9) have room.
- **Measurement:** a second constraint, on decisions. No local set reproduces the board's class 2 (about .43
  [est.] against .73 locally), and the 213 are 11% of the truth-listed lists. **Every idea below carries this
  mismatch**: read each on the 1,925, on novel rows, and on the
  [natural-product replay](../evaluation/np-replay.md) before a submission.

### Ceiling analysis plan

CPU only (a Kaggle CPU notebook), no training. Three reads, in this order.

1. **Real-spectrum oracle (a perfect forward model).**
   - *Rows:* labelled structures with two or more spectra under one condition (same adduct, same instrument kind,
     energy within 5 eV) that also have labelled same-formula isomers measured under that condition. Enveda-180 is
     the natural source: the test instrument, 183k structures, combinatorial isomers. Add a `riken` and `gnps`
     natural-product slice.
   - *Read:* query with one replicate of the truth; each candidate is represented by its own real spectrum, the
     truth by its other replicate. Rank by entropy similarity. Report the pairwise confusion rate (an isomer's real
     spectrum closer to the query than the truth's replicate) by Tanimoto band (< .6, .6 to .8, ≥ .8) and by
     replicate kind (same library, other library).
   - *Cap:* with n competitors in a band and confusion rate p, expected reciprocal rank ≈
     E[1 / (1 + Binomial(n, p))], with n per band taken from the 1,925 lists. That number caps every forward idea.
   - *Biases:* only labelled isomers have spectra; same-library replicates are optimistic and other-library ones
     pessimistic, so report both; Enveda-180 is synthetic chemistry.
2. **Forward-model resolution.** On the lists with GLACIER predictions on disk, the entropy similarity between the
   predicted spectra of the truth and of each candidate above it. If two predictions agree above .9, no scorer over
   them separates the pair. The share of lost lists in that state needs a better forward model; the rest needs a
   better comparison.
3. **Oracle channel split.** On the 1,925: truth first with the true fingerprint, with GLACIER, with either, by
   novelty and by closest-competitor band. It fills the missing "novel, closest < .8" cell.

Literature prior: GLACIER's authors report recall@1 near 50 with same-formula candidates against 70 with same-mass
ones on MassSpecGym **[second-hand]**, so same-formula lists may sit well below the mass-list level whatever we do.

## What the literature uses that we lack

| Method | Its signal | Do we have it | Separates isomers |
|---|---|---|---|
| CSI:FingerID, SIRIUS trees [second-hand] | Fragmentation-tree kernels; thousands of substructure properties, not only hashed Morgan bits | No trees (banned; idea 5 learns ancestry from data); Morgan only (idea 3) | Scaffolds yes, positional weakly |
| COSMIC, CASMI 2016 [local, [class signals](../encoder/class-decision-signals.md)] | Confidence of the top hit; reference counts alone solved 143 of 208 against 82 for six fragmenters | Priors yes; calibrated confidence no (idea 1) | No; it decides when to trust |
| MIST, MIST-CF | Subformula tokens, simulated-spectra pretraining | Yes, fine-tuned | As our fingerprint |
| ICEBERG, GLACIER, SCARF, FraGNNet [second-hand for the last two] | Predicted spectrum per candidate | Yes (GLACIER). FraGNNet has no code licence found | .71 locally |
| MARASON [lit.] | Forward prediction that reads retrieved reference spectra | No (idea 2) | Where the aligned fragments differ |
| ESP, MassFormer [second-hand] | Binned-spectrum predictors, ensembles | Superseded by fragment models | Weakly |
| JESTR, SpecBridge, GLMR [second-hand] | Joint embedding of spectrum and molecule | The fingerprint tower is this | Weak on same-formula lists |
| DreaMS [local] | Self-supervised spectrum embedding | Our stage 1; live DreaMS collapsed | No |
| MS-BART, DiffMS, MADGEN, FRIGID [local] | Generation from fingerprints or scaffolds; FRIGID checks drafts with a forward model | Joint decoder; likelihood ranks at .38 against .60 | No as rankers |
| ModiFinder, analogue search [local] | Peaks shifted against a known analogue | Analogue features; differential reading capped at +1.8 points | Single edits only |
| GNPS networking, NetID, propagation [second-hand] | Relations among unknowns in one sample | Test-set network on the board +.001 to +.005; source co-occurrence untried (idea 6) | No |
| Test-time tuning [second-hand] | Adapting a generator on test spectra | Judged equal to the rerank locally | No |
| MassSpecGym leaders [second-hand] | Forward models with contrastive fine-tuning (GLACIER 70 by mass) | Yes | About 50 by formula |
| CASMI 2022 [second-hand] | Fingerprint and tree entries led | Nothing new for ranking | — |
| Cascades, energy-based reranking, late interaction (general) | Staged scoring; a scalar energy per pair; token-level matching | Pipeline is a cascade; idea 4 is an energy over atoms; late interaction is the fragment scorer | Only with new inputs |

## Ideas, ranked

Board values are **[est.]**: one point of class-2 MRR is about .0045 on the board. Costs are for the 3090 unless
stated. Every experiment needs a rolled-spectra control (FLARE's blind model ranked .33 of truths first), negatives
that are hard under the fingerprint, class-1 lists in every fit, and the final-epoch read. Each idea names its
nearest local precedent and the difference.

### 1. Calibrated evidence from each candidate's best available spectrum

- **Mechanism.** Compare the query with each candidate's best spectrum: its real library spectrum when one exists
  under a comparable condition, else GLACIER's prediction. A small head on GLACIER's graph state predicts how
  realistic the prediction is for this candidate, adduct and energy; a real spectrum gets the measured replicate
  reproducibility. A monotone network turns (similarity, reliability) into a log-likelihood ratio, summed over the
  molecule's spectra. It replaces the .90 gate, the per-adduct on/off rules (sodium), the `labelled` weight and the
  five statistics with constant weights.
- **Signal we lack.** Per-candidate reliability of the evidence. An accurate spectrum of a wrong structure is valid
  negative evidence and a poor prediction of the right one is weak evidence; one constant weight treats them alike.
- **Evidence.** A labelled spectral-list structure is the top competitor in 46 to 69% of beaten open-regime rows;
  without labelled competitors class 2 reads about .63 against .57 [local,
  [public gap](2026-11-16-public-gap-ranking.md)]. The gate misroutes 21.8% of undocumented
  class-2 rows (.453 against .682 open) [local]. heliosli switches its judge off for natural-product lists because
  the forward model errs more there [second-hand]. On MassSpecGym, uncertainty over the retrieval predicts success
  and uncertainty over fingerprint bits does not [lit., [arXiv 2603.10950](https://arxiv.org/abs/2603.10950)].
- **Isomers and COCONUT.** It does not sharpen the prediction for a novel truth. It stops well-measured wrong
  candidates and badly predicted adducts from outvoting it. Part of this the head already found as a query-blind
  labelled flag (.564 → .685 on the 561); the increment is the query-conditional, class-1-safe part.
- **Nearest precedent.** The cross-encoder's Tanimoto-1 neighbour (never compared with the query) and the leader
  lock at library similarity ≥ .9 (level, .564 → .562). Here the comparison is computed outside the network and only
  its reliability is learned.
- **Risks.** Class 1 must hold (visible test, spike-ins). The reliability head trains on the 21,377 structures
  GLACIER held out, which are not natural-product pool rows. Mismatch: the labelled-competitor share on the board is
  unknown.
- **Smallest experiment.** (a) No training, CPU: on held-out lists, score each labelled decoy by its real spectrum
  in place of the prediction and re-read. (b) Reliability head, 5-fold on the held-out structures, about 15 min.
  (c) The monotone scorer on tier A, 30 min. One day of code. Two GLACIER fold fine-tunes (2 h each) only if (c)
  shows the scorer needs more unseen truths than tier A has.
- **Read.** The 1,925 against .569; the share of lost lists whose top competitor is labelled; class-1 lists not
  lower. Expected +.005 to +.02.

### 2. Retrieval-augmented forward model

- **Mechanism.** GLACIER predicts a candidate's spectrum while reading the real spectra of that candidate's nearest
  labelled structures, with a learned alignment between the two graphs so a reference peak informs only the fragments
  both share. The comparison with the query stays the fixed entropy similarity, so the references cannot become a
  query-blind shortcut.
- **Signal we lack.** Real fragment intensities of a relative, transferred to the candidate. The forward model uses
  the library only through its weights.
- **Evidence.** MARASON adds this to ICEBERG: top-1 retrieval 28% against 19% without retrieval
  [lit., [arXiv 2502.17874](https://arxiv.org/abs/2502.17874)]; cosine +5.2% on a random split and +3.7% on a
  scaffold split [second-hand]. Locally the released GLACIER is below the fingerprint on relatives (.701 against
  .748 outside MassSpecGym), where references exist.
- **Isomers and COCONUT.** Two isomers share references but not the aligned fragments, so their predictions differ
  where they differ. Natural products come in families; a truly novel scaffold gets no reference.
- **Nearest precedent.** The cross-encoder's neighbour spectra (query-blind) and GLACIER-simulated memory rows
  (−8 points of bit recall: simulated spectra in the inverse model). This puts real spectra into the forward model.
- **Risks.** The largest build here. Training must hide the candidate's own spectra and near-duplicates. MARASON's
  weights use NIST and are banned; only the idea is used. Dead if ceiling read 1 puts .71 at the cap. Mismatch:
  board truths may have fewer labelled relatives than validation ones.
- **Smallest experiment.** CPU first: transplant the nearest reference's peaks whose subformula fits the candidate
  into the GLACIER prediction, on the validation-300 isomer lists; the paper says this naive form is a lower bound
  [second-hand]. Then reference tokens in the GLACIER fine-tune, about 3 to 4 h plus 2 days of code.
- **Read.** Fine-tuned GLACIER's [M+H]+ isomer rank on relatives and on novel (.707). Expected +.01 to +.03.

### 3. Global-topology targets beside Morgan bits

- **Mechanism.** A second structure code predicted by MIST and the encoder: ring-system identity (a vocabulary of the
  few thousand ring systems of the pool), counts (rings, aromatic rings, hydroxyls, carbonyls, sugar units) and the
  natural-product class where COCONUT annotates it **[check: CSV columns]**. Candidates get the same code from RDKit;
  agreement enters the ranker as one learned term.
- **Signal we lack.** Structure beyond radius 2, and counts. Novel recall is .97 at radius 0, .75 at radius 1 and .41
  at radius 2 [local, [MIST bottleneck](2026-11-15-mist-bottleneck.md)]; presence bits cannot say
  "two sugars" or "this ring system".
- **Evidence.** Classes are predictable for unknowns without close references (CANOPUS, 2,497 classes)
  [second-hand]. The decoder audits conclude "the failure is the scaffold" [local]. Against: the truth's radius ≤ 1
  set is already unique among its isomers for 84% of molecules, and the public line's better bits did not pay.
- **Isomers and COCONUT.** Separates same-formula candidates of other scaffolds and classes, most of a 121-isomer
  list. Positional isomers on one scaffold stay tied.
- **Nearest precedent.** Motif particles from neutral losses (too weak); FPNet beside MIST (worse, with an untrained
  BCE). A global, count-aware code on our own best models is untested.
- **Risks.** Redundant with radius 0-1 bits; long-tailed labels. Mismatch: small.
- **Smallest experiment.** CPU oracle: on the 1,925 lists, how many candidates above the truth differ from it in
  the true ring-system set or the true counts. Build only if that removes half of them. Then one MIST fine-tune
  with the extra heads, 20,000 steps, about 1.8 h.
- **Read.** Oracle share; then the 1,925 and novel rows. Expected +.005 to +.02.

### 4. Dense structure verifier: which atoms of this candidate are wrong (bold)

- **Mechanism.** A graph model reads the spectra and one candidate and labels every atom right or wrong, where
  "right" means its radius-1 environment exists in the truth. Fragment matches are computed outside the network and
  wired to the atoms they contain. Negatives are decoder samples and fingerprint-hard isomers. The candidate score
  is the pooled atom verdict, an energy over the graph; a listwise term sits beside the dense one.
- **Signal we lack.** None in the inputs. About 30 labels per candidate instead of one per list, placed where
  isomers differ, which is the gradient the graph rankers never had.
- **Evidence.** A perfect verifier over decoder samples is worth +10 points of novel radius-1 recall; rule-based
  credit got none of it [local, [next fingerprint lever](2026-11-15-next-fingerprint-lever.md)].
  Against: FLARE, with the same inputs and a listwise loss, added +.2 points over version 5.
- **Isomers and COCONUT.** The only idea aimed at positional isomers. It also re-weights de novo samples, 38% of
  the metric.
- **Nearest precedent.** FLARE (one label per list) and environment credit (rules, no learning).
- **Risks.** A training change over existing information; a structure-only prior. Mismatch: decoder samples for
  board truths differ from tier A's.
- **Smallest experiment.** Decoder samples for tier A (about 2.5 h), labels on CPU, 4 epochs (about 30 min).
- **Read.** Atom-level AUC against the rolled control; the 213 against .624; novel radius-1 recall of
  verifier-weighted samples against .694.

### 5. Fragmentation ancestry from MSnLib MS3 trees (boldest)

- **Mechanism.** MSnLib holds over 2M MSn spectra of 30k molecules: the MS3 spectrum of a fragment says which MS2
  peaks descend from it. Pretrain the peak encoder to predict ancestry between peak pairs, and train GLACIER on the
  fragment-to-children intensities. At test, with MS2 only, a candidate must explain parent-to-child chains, not a
  bag of masses.
- **Signal we lack.** Peak ancestry, the content of fragmentation trees, from real data instead of the banned
  SIRIUS.
- **Evidence.** Two-cut matches credit common groups whatever the spectrum [local]. Tree kernels were the basis of
  CSI:FingerID [second-hand]. MSnLib: [Nature Methods 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12510872/)
  [second-hand], [Zenodo 11163380](https://zenodo.org/records/11163380), licence **[check]**.
- **Isomers and COCONUT.** Positional isomers that share fragment masses can differ in which fragment yields
  which; ancestry is the evidence for that. MSnLib includes natural-product libraries [second-hand].
- **Nearest precedent.** Per-peak substructure targets (lost twice: simulated labels, then real ones −.9 points)
  and signed peak differences. Those labelled peaks from the structure; this labels peak pairs from measurement.
- **Risks.** Orbitrap only; one to two days of data preparation; high variance. Mismatch: timsTOF queries.
- **Smallest experiment.** Ancestry labels for the MSnLib molecules already in `pluskal_ms2`; a 1 h ancestry
  pretraining; the encoder screen.
- **Read.** Novel isomer rank and bit recall against the screen's control.

### 6. Source co-occurrence across the test set (bold, set level)

- **Mechanism.** Hidden molecules come from an isolation platform, so they share organisms and families. Infer a
  distribution over taxa from the confident identifications, then weight each candidate by its organisms' fit
  (LOTUS structure-organism pairs, CC0 [second-hand]). A set transformer trained on simulated plates drawn from
  LOTUS organisms replaces the fixed update.
- **Signal we lack.** A latent shared source. Our priors score each candidate alone.
- **Rules.** Unsupervised processing across test spectra is allowed by an organiser ruling [local, **check** the
  thread]. It must run offline in the kernel.
- **Evidence.** Taxonomic re-ranking raised F1 1.5 to 7 times across three tools (Rutz et al. 2019) [second-hand].
  Against: per-candidate natural-product and LOTUS bonuses read .451 → .448 and the test-set network +.001 to +.005
  [board].
- **Isomers and COCONUT.** Isomers from different organisms separate; isomers from one plant do not. Only COCONUT
  candidates carry organisms.
- **Nearest precedent.** Documentation and natural-product priors (no transfer); the public test-set network.
- **Risks.** It is a prior, and priors transferred at zero; the test set may be curated for diversity. Mismatch:
  the largest here, since no local set has the board's source structure.
- **Smallest experiment.** CPU: do the 250 `enveda-np-examples` structures concentrate in few genera against a
  random COCONUT draw? Then leave-one-out on the 59 replay molecules.
- **Read.** Genus concentration; replay against .933.

### 7. Forward-model self-training on unlabelled natural-product spectra

- **Mechanism.** Label unlabelled real spectra (GeMS-A; timsTOF runs from the ten MassIVE datasets TIMS-Bench lists)
  with the pipeline's confident COCONUT identifications, selected by fingerprint and analogue margins and never by
  GLACIER's own similarity. Fine-tune GLACIER on them beside the labelled spectra.
- **Signal we lack.** Real spectra for structures outside the 275k.
- **Evidence.** Fine-tuning GLACIER on our spectra is the largest board gain (+.035). Against: the fine-tuned
  model's isomer rank does not fall with novelty, so coverage may not be its limit.
- **Isomers and COCONUT.** Targets COCONUT coverage. Pseudo-labels are wrong at the positional level, so it teaches
  class-level fragmentation only.
- **Nearest precedent.** [Pipeline distillation into the encoder](../encoder/gems-better-use.md); the
  forward model was never the student.
- **Risks.** Confirmation bias; the user's rule that data size comes last; GeMS has no adduct label.
- **Smallest experiment.** CPU: fine-tuned GLACIER's realism on held-out structures by nearest training Tanimoto.
  Build only on a clear slope between .4 and .8. Then 50k pseudo-labelled spectra in one 2 h fine-tune.
- **Read.** Realism and isomer rank on novel rows against .707. Expected 0 to +.02.

### 8. A second fine-tuned forward model with a different bias

- **Mechanism.** Fine-tune ICEBERG on our spectra as GLACIER was; sum the two log-likelihood ratios under idea 1.
- **Signal we lack.** A forward channel with different errors.
- **Evidence.** Released GLACIER lost .006 on the board and the fine-tuned one gained .035, so the released
  ICEBERG's −.004 says nothing about a fine-tuned one. Unknown: whether their errors differ (rank difference
  +.004 on 100 molecules).
- **Isomers and COCONUT.** As GLACIER; a gain only where the two disagree.
- **Risks.** About 10 h of fine-tune [est.] and 8 times slower in the kernel. Seed ensembles of one model were
  judged useless locally.
- **Smallest experiment and read.** CPU: per-molecule correlation and "either first" on the 100 molecules on disk.
  Build only if either-first beats GLACIER by 5 points.

### 9. Pairwise comparison on the peaks where two predictions differ

- **Mechanism.** For the top candidates, a small network reads the query and two predicted spectra and scores only
  the peaks present in one prediction and absent in the other.
- **Signal we lack.** None new; it removes the shared peaks that dominate entropy similarity between close isomers.
- **Nearest precedent.** The pointwise comparator (+.8 points) and the rank-1 judge (pairwise, over features).
- **Risks.** A repackaging unless ceiling read 2 says otherwise.
- **Gate and read.** Build only if lost pairs have predictions that differ (similarity below .9). Read on the 213.

### 10. The adduct set as evidence

- **Mechanism.** A graph model trained on Enveda-180 predicts which of the ten test adducts a structure forms; the
  observed set's likelihood under each candidate is one term of idea 1.
- **Signal we lack.** Ionisation behaviour as an observation, not only as a condition.
- **Evidence.** Sodium-adduct propensity adds selectivity for about a quarter of exact masses (Costalunga et al.
  2022) [second-hand]. Only 33% of visible-test molecules have two adducts and 31% both polarities [local].
- **Isomers and COCONUT.** Functional-group isomers (acid against ester), not positional ones.
- **Risks.** One or two bits; libraries choose which adducts to deposit, so only Enveda-180 is an honest source.
- **Smallest experiment and read.** Under 1 h. Its score alone against a rolled control on the E180 replay lists.

### 11. Decoder samples as a kernel over database candidates

- **Mechanism.** Score a candidate by its similarity to the joint model's samples, log Σ exp(Tanimoto / τ).
- **Precedent says expect little.** The sample-count fingerprint is below the input bits at radius 1 (.726 against
  .753) and above at radius 2 (.444 against .411); "as neighbourhood-bound as the predictors" [local]. Untested as
  a candidate score, and it costs minutes of CPU on the held-out lists with samples on disk.
- **Read.** The 1,925 against .569 after a one-weight fusion; keep only on a positive read on novel rows.

## Kill list

| Idea | Why it will not work here |
|---|---|
| Predicted-peak tokens in the head, a residual objective, de novo lists in training | The comparator over the same peaks gave +.8 points; no objective creates absent signal; the third is plumbing |
| A larger or longer head, unfreezing Graphormer on mass-free atoms | One epoch saturates; three graph rankers failed on the same arithmetic |
| Two-tower contrastive spectrum-structure models | The fingerprint is already that tower; FLARE's blind control shows the structure-only shortcut; published numbers use other candidate sets [second-hand] |
| Late interaction of peaks with atoms or fragments | It is the fragment scorer and FLARE: +.2 points over version 5 |
| Isomer-contrastive fine-tuning of the forward model | Local .710 against .713. GLACIER's authors: +14 points on a random NIST split, +.3 on MassSpecGym, "benefits in-distribution data" [lit., [arXiv 2606.29161](https://arxiv.org/abs/2606.29161)] |
| Listwise or set losses, list context, experts by query type, context fusion | The listwise ranker tied; the context fusion lost to the constant one (.372 against .386) |
| Distilling the forward model into the first stage, deeper shortlists, generative retrieval | Recall is not the gap (truth in the final 25 for 92%); decoder likelihood ranks at .38 against .60 |
| Test-set spectral network rerank | +.001 to +.005 on the board, non-monotonic |
| Per-molecule test-time fitting of the inverse model | It is the GLACIER rerank with a model in between [local] |
| Simulated spectra to scale the inverse model | Three tries: washed out, −8 points, +.5 points |
| More bits, seed ensembles, a public fingerprint net beside MIST | Closed; fusion lowered MIST |
| Uncertainty over fingerprint bits | A poor proxy for retrieval success [lit., arXiv 2603.10950]; idea 1 uses evidence-level reliability |
| Neighbour-differential reading | Ceiling +1.8 points in the bands that matter [local] |
| Prior refits, pool-row worlds | Refuted on the board (submission 17) |
| Retention time, ion mobility | Not in the test columns |
| SIRIUS, CSI:FingerID, CANOPUS, COSMIC code; NIST-trained weights | Banned; ideas only |

## References

- MARASON: Wang et al., ICML 2025, [arXiv 2502.17874](https://arxiv.org/abs/2502.17874) (abstract read).
- GLACIER: Wang, Wang, Coley, [arXiv 2606.29161](https://arxiv.org/abs/2606.29161) (abstract and first part read;
  the contrastive appendix was not).
- Selective prediction for retrieval: [arXiv 2603.10950](https://arxiv.org/abs/2603.10950) (abstract read).
- [second-hand], search summaries only: test-time tuning ([arXiv 2510.23746](https://arxiv.org/abs/2510.23746));
  MSnLib ([PMC12510872](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12510872/)); LOTUS
  ([eLife 70780](https://elifesciences.org/articles/70780)); taxonomically informed scoring
  ([PubMed 31708947](https://pubmed.ncbi.nlm.nih.gov/31708947)); CANOPUS
  ([Nat. Biotechnol. 2020](https://www.nature.com/articles/s41587-020-0740-8)); sodium-adduct prediction
  ([Costalunga et al.](https://research.uni-luebeck.de/en/publications/sodium-adduct-formation-with-graph-based-machine-learning-can-aid/));
  FraGNNet ([arXiv 2404.02360](https://arxiv.org/abs/2404.02360)); ICEBERG 2025
  ([PMC12154671](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12154671/)); CASMI 2022
  ([results page](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results)).
- Recalled, not searched today: SCARF, ESP, MassFormer, JESTR, NetID, network annotation propagation.
