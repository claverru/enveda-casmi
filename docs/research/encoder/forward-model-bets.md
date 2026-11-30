# Forward-model bets for one night (research, 2026-11-13)

Which two or three large bets use GLACIER (and what it can be turned into) to improve the encoder and the ranking in
about 10 hours of one RTX 3090. **Run 2026-11-13/14; all closed, outcome [below](#outcome-2026-11-14).** The plan
was written read-only on docs, code, the ms-pred clone and saved tables. Code revision `2227ec1` plus working
changes; ms-pred commit `e2fc3a9`. Evidence base: [forward models](forward-models/INDEX.md),
[screen convergence](screen-convergence.md), [simulated fragments](../../validation/runs/simulated-fragments.md),
[pool memory retrieval](pool-memory-retrieval.md), [failure analysis](../review/2026-11-12-failure-analysis.md),
[fragment scorer](../../validation/runs/fragment-scorer.md). The GLACIER rerank of the submission shortlist
([rerank](forward-models/glacier-rerank.md#rerank-of-the-submission-shortlist)) was assumed to exist and is not planned here.

Tags: **[local]** measured here or in the linked doc; **[code]** read in the ms-pred source; **[est.]** my estimate;
**[hyp.]** what the experiment tests.

## Outcome (2026-11-14)

Only bet 1 paid; it ships through the submission rerank. Artifacts under `outputs/experiments/forward-models/`.

| Bet | Outcome |
|---|---|
| 1. Fine-tune GLACIER on our spectra | **Go, shipped.** `scripts/adhoc/finetune_glacier.py` → `glacier-finetune-all-adducts` (72,000 steps, batch 32, LR 1e-4 cosine, 21,377 held-out structures, 1.44M capped rows a pass, about 0.10 s a step, about 2 h). Every go bar met except [M+Na]+, so sodium stays off GLACIER ([readouts](#bet-1-readouts)). Used by the [version 2 and 3 reranks](forward-models/glacier-rerank.md#version-2-fine-tuned-glacier-four-adducts): public .364 and .368 (submissions 9 and 10) |
| 2. Learned comparator in spectrum space | **No go.** Fine-tuned GLACIER spectra. (a) validation-300 isomer RR: learned .623 against entropy .615 (+.008, bar +.03), linear .620, crossed .622; outside MassSpecGym training +.009 (novel outside, 77 molecules, +.035). (b) As the gated-scorer feature on validation-512-b3: board-like .377 against .376 with entropy and .377 with the linear five statistics (.342 without GLACIER); board class 2 paired +.005 [−.009, .019] over entropy, +.002 [−.012, .016] over linear. The five statistics in a linear fusion carry the signal. `comparator/scorer-finetuned`, `comparator/gate-finetuned-vs-*` |
| 3. GLACIER-simulated memory rows | **No go.** 416,232 COCONUT structures, 1.66M spectra (fine-tuned GLACIER, [M+H]+ and [M-H]-, 20/40 eV) added to the frozen `encoder-screen-512-gems-3p-simulated` memory at weight 1: bit recall novel .604 → .522, relative .822 → .762, all .717 → .647; fingerprint hit@10 novel .287 → .259 (median rank 155 → 318); rare recall novel .360 → .308; memory hit@1 −.003; formula top-1 .906 → .908. The simulated rows pull the prior towards wrong neighbours. True mass came out NaN with the extra rows, and the weight-.25 variant crashed with a CUDA illegal memory access in the next validation (not rerun: at weight 1 the loss is 8 points against a +1 point bar). `simulated-memory-screen/summary.json` |
| 1b. Isomer-contrastive GLACIER fine-tune | **No go.** Listwise over same-formula pool decoys from the bet 1 final weights ([design](#bet-1b-isomer-contrastive-glacier-fine-tune-2026-11-14); 70 min). Against the starting weights, outside MassSpecGym training: [M+H]+ isomer RR .710 against .713, novel .705 against .707; [M-H]- .470 against .572 (18 molecules); [M+Na]+ .525 against .455 (26 molecules, still below the fingerprint's .669); `enveda-180` truth entropy [M+H]+ .691 against .705, [M-H]- .495 against .530. The truth was on top of its 7 decoys for 81% of spectra by step 200 and 88% at the end: the pool decoys were easy from the start, and the ranking term traded realism for nothing on the readout's isomers. `glacier-finetune-isomer-contrast`, `finetune-reads/contrast-final` |
| 4. GLACIER on every same-formula pool candidate | **+1.5 board-like on validation, not integrated** ([result](forward-models/glacier-rerank.md#same-formula-pool-candidates-2026-11-14)) |

### Bet 1 readouts

`read_glacier_finetune.py`, energies 20 and 40, validation-300 molecules outside MassSpecGym training; timsTOF rows
from the held-out structures. Kill test passed at 30 minutes.

| Read | Released | step 17,649 | step 36,080 | step 54,105 | final (72,000) |
|---|---|---|---|---|---|
| [M+H]+ isomer RR ↑ (fingerprint .588) | .643 | .683 | .703 | .710 | .713 |
| [M+H]+ isomer RR, novel ↑ (fingerprint .458) | .596 | .678 | .697 | .702 | .707 |
| [M-H]- isomer RR ↑, 18 molecules (fingerprint .376) | .423 | .468 | .515 | .491 | .572 |
| [M+Na]+ isomer RR ↑, 26 molecules (fingerprint .669) | .375 | .538 | .420 | .459 | .455 |
| `enveda-180` [M+H]+ truth entropy similarity ↑ | .544 | .678 | .696 | .702 | .705 |
| `enveda-180` [M-H]- truth entropy similarity ↑ | .194 | .488 | .515 | .528 | .530 |

The first run saved checkpoints on a 30-minute timer only, so its step-72,000 weights were lost (`last.ckpt` is step
54,105). `finetune_glacier.py` now saves `final.ckpt` at the end and takes `--initial` / `--start-step`; the cosine
tail (steps 54,105-72,000, same batch plan and schedule, fresh AdamW state) ran as
`glacier-finetune-all-adducts-tail`, whose `final.ckpt` is the fine-tuned GLACIER every later step reads.

## Plan

| Rank | Bet | Classes it moves | GPU [est.] | Decisive readout |
|---|---|---|---|---|
| 1 | **Fine-tune GLACIER on our own labelled spectra**: timsTOF, all ten test adducts, both polarities | 2 and 3 directly (every spectrum gets the forward channel, not 56%); feeds bets 2 and 3 | 4.5 h training + 0.3 h reads | Isomer reciprocal rank on validation molecules outside MassSpecGym training, per adduct, against the fingerprint and the released weights |
| 2 | **A learned comparator in spectrum space**: the fragment scorer's listwise transformer, its combinatorial match features replaced by matches to GLACIER's predicted peaks | 2 (isomer ranking), 3 (ranks de novo samples the same way), 1 only as a tie-break | 1 h (predictions) + 0.3 h | Board class-2 MRR as a gated-scorer feature against plain entropy similarity as that feature |
| 3 | **GLACIER-simulated memory rows**: pool and COCONUT structures enter the encoder's kNN memory as simulated spectra, so the neighbour prior reaches beyond the labelled library | 3 (decoder conditioning through the prior), 2 (fingerprint and shortlist), 1 untouched | 0 for the kill test (CPU), then 1.5-2.5 h | Novel bit recall with the extended memory; before that, whether a real query finds its own structure's simulated row |

- **Why this order.** Our lesson is that the prediction is the kNN prior's, so anything taught to the encoder's direct
  path washes out in the screen (+.04 frozen, +.006 after the screen; three "more realistic" stage variants lost).
  Bets 1 and 2 do not pass through the encoder at all; bet 3 changes what the prior can fetch instead of fighting it.
- **The single most important local fact:** we hold 2.18M labelled spectra with a test adduct over about 270k
  molecules, 822k of them timsTOF, against the 119k spectra and 17k molecules ([M+H]+, Orbitrap and QTOF) that the
  released GLACIER was trained on [local]. The forward model is the one component here that is data-starved
  relative to what is on disk.
- **Not tonight:** GLACIER spectra in place of the fragment simulator in the simulated stage, a contrastive term in
  the query space, ICEBERG ([why](#rejected-for-tonight)).

## What the data and the code allow

### Our labelled spectra by adduct [local]

`data/prepared/spectra-v3-9f0d26c510ae/spectra.parquet`, metadata columns only (2,539,608 rows, 277,566 structures):

| Adduct | Spectra | Structures | of which `enveda-180` (timsTOF) spectra / structures |
|---|---|---|---|
| [M+H]+ | 1,324,585 | 245,383 | 588,507 / 167,196 |
| [M-H]- | 465,688 | 99,274 | 184,747 / 65,874 |
| [M+Na]+ | 178,092 | 25,381 | 15,957 / 8,802 |
| [M+CH2O2-H]- | 83,188 | 20,749 | 24,556 / 10,252 |
| [M+NH4]+ | 53,452 | 9,035 | 4,702 / 1,569 |
| [M+Cl]- | 27,511 | 7,167 | 2,407 / 1,133 |
| [M-H2O+H]+ | 21,682 | 5,625 | 0 |
| [M+K]+ | 18,955 | 4,487 | 1,084 / 499 |
| [M-2H2O+H]+ | 3,439 | 1,002 | 0 |
| [M-H2O-H]- | 285 | 151 | 0 |

- `enveda-180` energies are 20, 40 and 60 (median 40); every row has one. It is never a validation library: the
  300-molecule probe sample is gnps 185, riken 41, mona 33, massbank 32, `enveda-np-examples` 9.
- So the validation read is a public-library read. A timsTOF gain shows only on a held-out `enveda-180` slice and on
  the [timsTOF set](../evaluation/timstof-eval-set/INDEX.md).

### How GLACIER takes adducts, instruments and labels [code]

- **Adduct and instrument are fixed one-hot inputs, and every test adduct already has a slot.**
  `common/chem_utils.py` `ion2onehot_pos`: [M+H]+ 0, [M+Na]+ 1, [M+K]+ 2, [M-H2O+H]+ 3, [M+NH4]+ 4, [M-2H2O+H]+ 6,
  [M+CHO2]- 9 (our [M+CH2O2-H]-), [M-H]- 10, [M+Cl]- 11, [M-H2O-H]- 12, plus a nine-way multi-hot (positive,
  negative, alkali, add proton, lose proton, halogen, lose water, ...). `joint_model.py` concatenates them, the
  sinusoidal energy and the instrument one-hot (Orbitrap, QTOF, IT-FT, Unknown) to every atom's features. The
  released checkpoint therefore has the input columns for all adducts; they are untrained. No shape surgery, only
  the `supported_adducts` list.
- **Fragment masses** are sub-formula mass plus hydrogen shifts plus `ion2mass[adduct]`, which holds all the ions
  above, negative mode included.
- **Missing energy** has a path (NaN → a zero `collision_embed_merged` vector), never used by the released weights;
  training on our rows without an energy would train it.
- **MAGMa labels are a warm-up aid, not a requirement.** The plain training step mixes a MAGMa-guided intensity loss
  and a fragment loss with weight `.9 ** (step // 2500)` after 2,500 steps; the end-to-end intensity loss (cosine on
  150,000 bins of .01 Da) needs only peaks. Upstream's dataset reads spectra out of the MAGMa file, so a fine-tune
  without MAGMa needs its own dataset and a step without the fragment term. Correction (2026-11-28): the intensity
  loss does not train the breakpoint decoder. Fragments are picked under `no_grad`, so without the fragment term
  the decoder gets no gradient (the intensity-only fine-tunes froze it). Training it needs MAGMa targets
  ([Step 2.5b′](../../validation/runs/post-phase-3-queue/glacier-fold0-clean.md)).
- **A contrastive retrieval fine-tune exists upstream** (`train_contr_joint.py`,
  `configs/glacier/joint_contr_finetune_msg.yaml`): per spectrum 5 decoys (mutations and PubChem same-formula
  isomers), a Sinkhorn top-1 loss on the entropy similarity of each decoy's predicted spectrum to the real one. The
  released checkpoint's recorded config is `joint_train_msg_simulation.yaml`, so it appears to be the plain stage
  [inferred from the config name, not confirmed].
- **Our port** (`src/enveda_casmi/glacier/`, plain torch, project environment with CUDA) is inference only. The
  isolated ms-pred environment is CPU torch. The fine-tune should be written on the port: a dense binned output from
  `Glacier.intensities`, the cosine loss, a Lightning module, a dataset over the memory-mapped prepared peaks.

## Bet 1: fine-tune GLACIER on our spectra

### Mechanism

- The released model ranks isomers at .651 against .588 for the fingerprint on unseen molecules, from 17k training
  molecules on other instruments and one adduct. Our set is 15 times the molecules, on the test instrument, with the
  adducts the test uses. Forward models are the regime where more labelled spectra still pay, and here they are free.
- **Class 2:** the rerank covers every spectrum and molecule (today 56% of validation spectra; 16% of molecules with
  candidates have no [M+H]+ spectrum), and its per-spectrum evidence is sharper on timsTOF.
- **Class 3:** the same score ranks de novo samples; a forward model that covers all adducts lets the decoder sample
  wider and leave selection to it.
- **Class 1:** no direct effect; spectral match stays ahead where a reference exists.
- **Bets 2 and 3** both consume its spectra, so its quality and coverage bound them.

### Experiment

| Item | Setting |
|---|---|
| Start | Released weights (`weights/glacier-msg/best.ckpt`) through the port |
| Data | Fold-0 training rows of `spectra-v3` with one of the ten test adducts, every library (keeps the public-library skill the validation measures); at most 4 spectra per structure × adduct × energy band per pass, drawn anew each pass; structures within GLACIER's limits (≤ 100 heavy atoms, one component, its elements) |
| Held out of the fine-tune | (a) all fold-0 validation structures; (b) the 19,487 structures of `probe-isomer-negatives-20k` (half `enveda-180`): they already have mined negatives and query tokens, and become bet 2's training set and the timsTOF read; matched by metric key and InChIKey first block |
| Instrument input | `enveda-180` and other timsTOF rows as QTOF; the rest by library (Orbitrap, QTOF, Unknown) |
| Loss | End-to-end cosine intensity loss only; no MAGMa, no fragment term |
| Schedule | One cosine cycle sized to the time budget after a 10-minute throughput measurement; peak 1e-4 (a quarter of the from-scratch 4e-4), batch 32 [est.]; fixed budget 4.5 h |
| Throughput | Not measured. Inference is 1.3 ms a spectrum [web]; at 4-6 ms a training sample, 4.5 h is 2.7-4M samples, about one pass over the capped set [est.] |
| Optional last hour | The contrastive step with our mined isomers (`rank-candidates-20k`, minus the held-out structures) as decoys in place of mutations; only if the plain fine-tune passed its 30-minute check and bets 2-3 are not waiting |
| Seed | 20261101 |

### Readout and bars

All isomer reads with `probe_forward_model_isomers.py` on `validation-300` (extend the export to the molecules
without an [M+H]+ spectrum for the adduct rows), fingerprint baseline from `rank-baseline-encoder-screen-512-gems-3p`.
Decide on the rows **not in MassSpecGym training** (the released weights memorised the others; the fine-tune adds no
new leak because validation structures are excluded).

| Read | Released | Go | Stop |
|---|---|---|---|
| [M+H]+ isomer reciprocal rank, not in MassSpecGym training ↑ (140) | .651 | ≥ .68 | < .64 |
| same, novel ↑ (77) | .610 | ≥ .64 | < .59 |
| [M-H]- isomer rank, same molecules' negative spectra ↑ | none | fingerprint on those rows + .05 | below the fingerprint |
| [M+Na]+ isomer rank ↑ | ICEBERG .362, fingerprint .618 (25) | at or above the fingerprint; otherwise sodium stays off | — |
| Truth's predicted-against-real entropy similarity, held-out `enveda-180`, [M+H]+ and [M-H]- ↑ | to measure at step 0 | [M+H]+ + .05; [M-H]- ≥ .40 | [M+H]+ not above step 0 |
| Isomer rank on 1,000 held-out `enveda-180` structures with their mined negatives ↑ | to measure at step 0 | + .04 | below step 0 |

An adduct is switched on in the rerank only where its row beats the fingerprint. The 140 molecules give a paired
standard error near .03, so the [M+H]+ row decides only together with the held-out `enveda-180` rows.

### Risk and the cheapest kill test

- **Risk 1: metal adducts.** Fragments keep or lose the metal (our simulator's carrier rate is .47); ICEBERG trained
  on 36k sodium spectra still failed. Expect [M-H]-, formate and ammonium to work and sodium, potassium to be weak.
- **Risk 2: forgetting.** A fine-tune dominated by `enveda-180` can lose the public-library skill that validation
  measures while gaining on the test instrument. The library mix and the two in-domain reads are there to see both.
- **Risk 3: engineering.** The training path of the port is new code; featurization is .009 s a structure, so 12
  loader workers are needed to feed the GPU.
- **Kill test, 30 minutes in:** predict 500 held-out `enveda-180` spectra per polarity and the 140 validation
  molecules from the current weights (2 minutes). Continue only if the [M+H]+ truth similarity on `enveda-180` is up
  by ≥ .03, the [M-H]- one is above .25 and rising, and the validation [M+H]+ isomer rank is not below .63.

## Bet 2: a learned comparator in spectrum space

### Mechanism

- Entropy similarity is a fixed rule and already the difference between .649 and .571 (cosine): how the predicted
  and the measured spectrum are compared is worth as much as the model. The truth's predicted spectrum scores only
  .49 against .22 for other candidates; 64% of real intensity is unexplained by any fragment; energies are often
  unknown; a molecule has several spectra and adducts. A rule cannot learn which predicted peaks are reliable, that
  a predicted-but-absent strong peak is evidence against, or how to weigh adducts.
- The graph-free fragment scorer already learns this kind of evidence from combinatorial two-cut matches and gave
  +.037 on board class-2 rows. Its match features carry no intensity and no energy. **Replace them** with matches to
  GLACIER's predicted peaks, which carry both. One model then replaces the fragment scorer, `explained` and the
  entropy-similarity term.
- **Class 2:** isomer ranking inside the shortlist. **Class 3:** de novo samples are candidates like any other, so
  it also replaces vote counts as the selector. **Class 1:** only below a strong spectral match.

### Experiment

| Item | Setting |
|---|---|
| Tokens | As `probe_fragment_tokens.py`: up to 4 spectra × 32 peaks, the 8 peak features. Per candidate and query peak: matched to a predicted peak within max(10 ppm, 5 mDa); predicted intensity and its rank at the nearest grid energy and at the neighbours; plus the 16 strongest predicted peaks as their own tokens with a matched flag, so absence counts |
| Model and loss | `probe_fragment_scorer.py` unchanged: two layers, width 128, listwise softmax over the truth and its mined candidates |
| Training molecules | The held-out structures of bet 1 (`probe-isomer-negatives-20k`), minus any in MassSpecGym's training fold, so the forward model has seen none of them; candidates and negatives as mined |
| Predictions | Bet 1's weights (the released ones if bet 1 stops), each candidate under the adduct and grid energies of the molecule's sampled spectra: about 620k structures × 2.5 conditions = 1.5M spectra, 35-45 min on the 3090; validation lists of `probe-fragment-tokens-validation-512-b3` about 200k spectra, 5 min [est.] |
| Controls | Entropy similarity from the same predictions as a single feature; the spectrum-blind control of the fragment scorer |

### Readout and bars

| Read | Reference | Go | Stop |
|---|---|---|---|
| Board class-2 MRR as one feature of the gated scorer, 5-fold by structure (`probe_fragment_scorer_gate.py`), rows not in MassSpecGym training ↑ | the same table with entropy similarity as the feature (measured tonight by the rerank probe) | ≥ + .02 over the entropy feature, interval above 0 | < + .005 |
| Isomer reciprocal rank on `validation-300`, not in MassSpecGym training ↑ | entropy similarity from the same weights | ≥ + .03 | below it |
| timsTOF set and visible test | current shipped scorer | no drop | any drop |

### Risk and the cheapest kill test

- **Risk: in-sample over-trust**, the failure of stage 4a: a comparator trained where the forward model memorised
  the truth learns to trust it too much. The held-out split fixed before bet 1 starts is the whole defence; it
  cannot be added afterwards.
- **Risk: domain.** Half the training molecules are `enveda-180`; that matches the test, not the validation.
- **Kill test (CPU, minutes, before any training):** on the held-out structures, fit a logistic over three statistics
  of the same matches (entropy similarity, matched share of predicted intensity, unmatched predicted share) by
  structure-level cross-fitting. If it does not beat entropy similarity alone by ≥ .01 isomer rank, the comparison
  rule is not the bottleneck and the transformer is not trained.

## Bet 3: GLACIER-simulated memory rows

### Mechanism

- The encoder's bits are the kNN prior's (prior alone within .003 of the full readout); novel molecules fail because
  the memory holds only labelled structures. Oracle pool neighbours lifted found from .21 to .59 through the prior
  alone, with a frozen model. The attempt to reach it, a fingerprint → key tower (E1), failed its first gate (novel
  weighted Tanimoto .181 against .249): a tower trained on labelled structures does not place unseen structures.
- GLACIER is that tower with physics inside: structure → predicted spectrum → **the same spectrum encoder** → key.
  No new embedding space, no tower training; the memory simply gains rows for structures nobody measured.
- **Class 3:** a novel natural product's COCONUT analogues become neighbours, so the bit tokens the decoder reads
  improve where they are worst (bit recall .59 on board rows against .76). **Class 2:** the truth's own simulated row
  can be fetched, which turns part of class 2 into a spectral match and sharpens the fingerprint that builds the
  shortlist. **Class 1:** real rows keep winning where they exist.
- This is the only encoder bet that the screen cannot wash out, because it acts on the prior's contents.

### Experiment

| Step | What | Cost |
|---|---|---|
| 0, kill test | No training, CPU. Encode the 46k predicted spectra already on disk (`validation-300/glacier-spectra`: truth and about 30 isomers × 5 energies) with the final checkpoint of `encoder-screen-512-gems-3p-simulated`, as [M+H]+ rows at their grid energy. Read (a) the truth's reciprocal rank among its isomers by query-key cosine; (b) with these rows added to the real memory, how often the truth's row is in the top 1 and top 32 and what share of the 32 is simulated; (c) with the truth's rows removed, the weighted Tanimoto of the 32 to the truth against today's | about 20 min CPU [est.] |
| 1 | Simulate the pool's COCONUT members (about 410k within 100-1,500 Da) with bet 1's weights at [M+H]+ and [M-H]-, 20 and 40: 1.6M spectra, written in the prepared layout by `predict_forward_spectra.py`'s format | 35-45 min GPU [est.] |
| 2 | Frozen encoder: add the simulated rows to the memory at validation only (`validate_direct_path.py`'s pattern, prior from the extended memory); read bit recall and the same-molecule probe | 15 min GPU |
| 3, only if step 0 (a) is weak but (c) is positive | The standard screen from the simulated stage's weights with the simulated rows in the bank, so the Tanimoto-distilled retrieval loss learns to use them (`simulated-in-screen` copy as the starting point) | 50 min GPU |

Validation truths are labelled, so they are in no pool: step 2 is the class-3 condition as it stands, and the
class-2 condition adds the validation truths' simulated rows. The mined isomers of step 0 are the nearest by
Tanimoto, so read (c) is an upper bound.

### Readout and bars

| Read | Today | Go | Stop |
|---|---|---|---|
| Step 0 (a): isomer rank by embedding, not in MassSpecGym training ↑ | fingerprint .588, entropy similarity .651 | ≥ .60 | < .45 |
| Step 0 (b): truth's simulated row in the top 32 ↑ | — | ≥ 50% | < 15% |
| Step 2: novel bit recall, class-3 condition ↑ | .604 (σ of a comparison .0025) | ≥ + .010 | ≤ 0 |
| Step 2: novel fingerprint hit@10 among structures, class-2 condition ↑ | .273 | ≥ .40 | ≤ .29 |
| Step 2: all and relative bit recall, memory-query hit@1 | .71, .864 | within ± .004, ± .01 | lower |

### Risk and the cheapest kill test

- **Risk 1: simulated rows live apart from real ones.** Predicted spectra are clean top-100 lists, real ones are
  mostly unexplained peaks, and the encoder never saw GLACIER output. Step 0 measures exactly this for nothing.
- **Risk 2: confident wrong neighbours.** A simulated near-miss that outranks a real analogue lowers the prior for
  relatives; the no-regression rows guard it, and a per-source weight in the prior is the fix.
- **Risk 3: memory mechanics.** Bank rows are refreshed as they pass through batches; 1.6M extra rows may go stale
  in step 3. Check how the memory is refreshed before choosing the row count.
- **Leakage.** Simulate with weights that excluded validation structures; read on the MassSpecGym split as above.

## Rejected for tonight

| Idea | Why not |
|---|---|
| GLACIER spectra in place of the fragment simulator in the simulated stage | The stage reaches the prediction only through the direct path: +.002 to +.004 bit recall after the screen. The more realistic energy-aware simulator lost to the crude one (−.008), as did per-peak targets and the COCONUT draw. A better simulator in the same slot predicts a tie |
| Contrast between real spectra and predicted spectra of hard isomers in the query space | The sibling term showed that identity pressure in the query space costs the prior (bit recall −.039), and two listwise isomer terms broke calibration. If bet 3 step 0 shows a gap, the screen with simulated bank rows closes it through the existing retrieval loss, with no new term |
| ICEBERG | Ties GLACIER on [M+H]+, fails on sodium, 8 times slower, DGL layers |
| Scoring every same-formula pool candidate, and wider de novo sampling with the forward model as selector | Strong and cheap to follow (16% of board class-2 truths are outside the shortlist, .052 board-like), but it is inference work that wants bet 1's adduct coverage first; next after the rerank lands |

## CPU kill tests (2026-11-14)

Bet 3 step 0 (reads a and b) and bet 2's kill test, CPU only (4 threads, nice 19, no GPU), on the `validation-300`
sample above with the released GLACIER weights' spectra already on disk. Nothing trained.

### Bet 3 step 0: simulated rows in the encoder's space

- **Setup.** `probe_glacier_memory.py`: the encoder of `encoder-screen-512-gems-3p-simulated` (`last.ckpt`, the
  normalised precursor embedding that the memory stores) encodes the 46,015 GLACIER rows (9,203 structures × 5
  energies) as [M+H]+ spectra at their grid energy (equal m/z merged, precursor = exact mass + proton, no signal
  level, not timsTOF) and the 2,169 real [M+H]+ query spectra of the 300 molecules. fp32 on CPU; the bank was written
  in bf16 on the GPU (rounding-level difference). 12 minutes.
- **Read (a), isomer rank.** Per query, cosine to each candidate's simulated row at the grid energy nearest the
  query's (all five averaged when it has none), averaged over the molecule's spectra, truth ranked with ties against
  it. The nearest-energy read is the pre-set one; the best-energy and mean-embedding reads are shown only as a check.
- **Read (b), memory.** The full saved bank (2,422,864 filled rows, none of a validation-300 truth) plus all 46,015
  simulated rows; per real query the 32 nearest structures with the search's one-row-per-structure rule (a labelled
  candidate's simulated and real rows count as one structure); the truth's own row is not excluded.

| Molecules | n | Fingerprint ↑ | GLACIER entropy ↑ | Embedding, nearest energy ↑ | Best energy ↑ | Mean embedding ↑ | Truth / others cosine |
|---|---|---|---|---|---|---|---|
| All | 300 | .519 | .649 | .564 | .574 | .570 | .814 / .700 |
| Novel | 155 | .383 | .645 | .546 | .560 | .547 | .807 / .700 |
| Not in MassSpecGym training | 140 | .588 | .651 | **.567** | .584 | .573 | .792 / .671 |
| same, novel | 77 | .458 | .610 | .509 | .538 | .528 | .779 / .666 |

- Paired, embedding minus fingerprint: all +.045 ± .026, not in MassSpecGym training −.021 ± .035. Embedding minus
  GLACIER entropy: −.085 ± .020 and −.084 ± .029.

| Queries | Spectra | Molecules | Truth's simulated row first ↑ | in the top 32 ↑ | same, mean over molecules ↑ | Simulated share of the 32 | Median place when in |
|---|---|---|---|---|---|---|---|
| All | 2,169 | 300 | 16.6% | **64.4%** | 77.3% | 33% | 3 |
| Novel | 1,051 | 155 | 25.7% | 75.5% | 78.1% | 40% | 2 |
| Not in MassSpecGym training | 333 | 140 | 11.1% | **63.7%** | 73.8% | 22% | 3 |
| same, novel | 175 | 77 | 14.3% | 67.4% | 73.5% | 25% | 2 |

- **(a) neither go nor stop: .567 against the bar's .60 / .45.** The encoder ranks isomers through GLACIER's spectra
  better than a coin and about as well as its own fingerprint (+.045 all, −.021 on the honest rows), but .08 below
  GLACIER's entropy similarity on the same spectra. The query-key space keeps less of the isomer-level difference
  than a direct spectrum comparison does.
- **(b) go: 64% against the 50% bar** (64% on molecules outside MassSpecGym training). Simulated rows do not live
  apart from real ones: the truth's simulated row is usually among the nearest 32 structures of 2.4M real rows,
  typically in place 2-3, and simulated rows take a third of the 32. Risk 1 of bet 3 is refuted.
- **Caveat on (b).** The added rows are the truth and its ~30 mined isomers per molecule, not 1.6M pool spectra.
  The truth competes with its own isomers' simulated rows (which is why it is first only 17% of the time), but a
  large simulated pool would add more competitors from other formulas; the top-32 rate is an upper bound for the
  class-2 condition at pool scale. The high simulated share also shows the opposite risk (2): simulated rows of the
  query's isomers crowd into the neighbour list, so a per-source weight in the prior is likely needed.
- **Decision under the plan.** (a) weak and (b) strong: bet 3 is not stopped. Step 3 (the screen with simulated bank
  rows) was planned for "(a) weak but (c) positive"; (c), the Tanimoto of the 32 with the truth's rows removed, was
  not run here. Step 1-2 (simulate the pool, frozen read of bit recall) is the cheaper next read.

### Bet 2 kill test: a learned comparison rule

- **Setup.** `probe_glacier_comparator.py`: per real [M+H]+ spectrum and candidate, against the prediction at the
  nearest grid energy (merged when none), five statistics at 0.01 Da: entropy similarity, cosine, share of predicted
  intensity matched by a measured peak, share of measured intensity explained by a predicted peak, share of the 16
  strongest predicted peaks absent; averaged over the molecule's spectra. A listwise linear softmax (L2 1e-3,
  standardised features) cross-fitted 5 folds by molecule (seed 0). Entropy alone reproduces the probe exactly.

| Molecules | n | Fingerprint ↑ | Entropy alone ↑ | Cosine ↑ | Predicted matched ↑ | Measured explained ↑ | Strong absent ↑ | **Learned ↑** | Gain over entropy |
|---|---|---|---|---|---|---|---|---|---|
| All | 300 | .519 | .649 | .571 | .602 | .437 | .501 | **.673** | +.024 ± .012 |
| Novel | 155 | .383 | .645 | .580 | .630 | .394 | .507 | **.687** | +.042 ± .016 |
| Not in MassSpecGym training | 140 | .588 | .651 | .584 | .600 | .516 | .532 | **.677** | +.025 ± .015 |
| same, novel | 77 | .458 | .610 | .546 | .599 | .434 | .481 | **.646** | +.035 ± .022 |

- Weights per raw unit, stable across folds: entropy 14-18, predicted matched 5.8-6.9, strong peaks absent −2.0 to
  −3.4, cosine 1.2-1.8, measured explained −1.4 to +.08. The gain comes from the predicted-side statistics: how much
  of what GLACIER predicts is found, and strong predicted peaks that are missing.
- **Go: +.024 all, +.025 outside MassSpecGym training against the ≥ .01 bar.** The comparison rule is a bottleneck;
  five fixed statistics with five weights already recover a quarter of the gap the transformer is meant to close.
  The interval on the honest rows (± .015) is wide; the effect is the same sign and size in every group.
- These five statistics are also a cheap replacement for entropy similarity alone in the GLACIER rerank, without
  the transformer.

Artifacts: `outputs/experiments/forward-models/validation-300/glacier-memory/` (`molecules.parquet`,
`queries.parquet`, `summary.json`, log beside it) and `.../glacier-comparator/` (`molecules.parquet`,
`features.parquet`).

## Bet 3 steps 1-2: pool simulation and frozen read

Result in the [outcome](#outcome-2026-11-14).

### Step 1: simulate the pool's COCONUT members

`scripts/adhoc/simulate_glacier_pool.py`, with the plain-torch port (`Glacier.load`, `predict_spectra`).

- **Structures:** the COCONUT members of the retrieval pool's graph part with neutral mass 100-1,500 Da (about 410k,
  the same draw as `simulate_fragment_spectra.py --coconut-share`), decoded to SMILES, then GLACIER's
  `canonical_smiles` limits (3-100 heavy atoms, one component, its elements).
- **Leakage:** pool members whose metric key is any fold-0 labelled structure (54,650 keys) are dropped and counted
  (`held_out`). The pool already excludes labelled structures, so this should remove close to none.
- **MassSpecGym overlap is not removed.** Pool members in MassSpecGym's training fold were memorised by the released
  weights, so their simulated rows are more realistic than the rest. That does not leak into our read, which is on
  fold-0 structures. To count the overlap afterwards, join `rows.parquet` `metric_key` (InChIKey first block) with
  `outputs/experiments/forward-models/massspecgym/labels.parquet`.
- **Spectra:** 20 and 40 eV, Orbitrap. `--checkpoint` is the slim released file
  (`weights/glacier-port/glacier-released.pt`), which simulates [M+H]+ only through `predict_spectra`.
  `--finetuned` loads a fine-tune's Lightning checkpoint on top of it (`load_finetuned`, `predict_conditioned`). With
  that, `--adducts` can take any of the ten test adducts; the plan is [M+H]+ and [M-H]-. The fine-tune held out every
  fold-0 validation structure, so it adds no leak to our read. `predict_conditioned` gained a `workers` argument
  (spawn pool, as in `predict_spectra`), so featurization is no longer serial.
- **Output:** `shard-NNNN/` of 20,000 structures each: `mzs.npy` and `intensities.npy` (rows × 100), `rows.parquet`
  (`pool_id`, `structure`, `smiles`, `metric_key`, `adduct`, `energy`, `precursor_mz`, `count`), packed
  `fingerprints.npy` and
  `formulas.npy` per structure, and `stats.json`. Each shard is written to a `.partial` folder and renamed when done,
  so a restart skips finished shards. `manifest.json` sums the shards at the end.
### Step 2: validate the frozen screen with the simulated rows in its memory

`scripts/adhoc/validate_simulated_memory.py` on `encoder-screen-512-gems-3p-simulated`, following
`validate_prior_weight.py`.

- **Memory:** the bank is refreshed once. Each simulated spectrum is then encoded by the screen's encoder (normalised
  precursor embedding, as for the bank) and added as a memory row. Its owner is a new structure id after the labelled
  table, carrying that structure's fingerprint and formula, so the prior and the formula votes read the pool
  structure. The fingerprint marginal (empty prior, rare bits) stays the labelled one.
- **Variants:** first the screen as it is, then once per `--weights` value. The weight multiplies a simulated
  neighbour's kernel weight in the prior and the formula votes. The 32 neighbours are still chosen by plain cosine.
- **Readouts per variant:**
  - The validation metrics: bit recall all, novel and relative, true mass, rare recall novel, formula top-1.
  - The true fingerprint's Tanimoto hit@10 and median rank among the labelled structures (top round(Σp) bits, per
    molecule).
  - Memory hit@1, any and same adduct: a validation spectrum's sibling above every memory row, simulated rows
    included, as in `probe_same_molecule.py`.
- **What it covers:** the class-3 condition only. Validation truths are not simulated (step 1 excludes them), so
  hit@10 here shows what pool neighbours add to the fingerprint. It is not the class-2 bar (.273 → ≥ .40), which
  needs the truths' own simulated rows. Step 0 already showed that those rows are found (64% in the top 32).
| Read (decide on these) | Go | Stop |
|---|---|---|
| Novel bit recall, simulated against the screen variant of the same run ↑ | ≥ + .010 | ≤ 0 |
| All and relative bit recall ↑ | within ± .004 | lower |
| Memory hit@1, any reference ↑ | within ± .01 | lower |
| Novel fingerprint hit@10 ↑ | reported; no bar (class-3 condition) | |

If weight 1 lowers relative recall or memory hit@1, the weight below 1 is the per-source fix that the risk list
anticipates.

## Bet 2: comparator design

The learned comparator in spectrum space, in four scripts (`predict_comparator_spectra.py`,
`build_comparator_tokens.py`, `probe_spectrum_comparator.py`, `probe_fragment_scorer_gate.py`), run on the fine-tuned
GLACIER; result in the [outcome](#outcome-2026-11-14).

### Design

| Item | Setting |
|---|---|
| Training molecules | The 20,000 molecules (19,487 structures) of `probe-isomer-negatives-20k` minus 3,687 in MassSpecGym's training fold (raw InChIKey first blocks and metric key, as `probe_forward_model_isomers.py`): **16,313 molecules, 513,835 candidates**, truth at slot 0 and the mined negatives. Every one is in the fine-tune's `held_out.parquet` |
| Validation | `validation-300` (all 300; the readout splits by MassSpecGym membership and novelty) and the 990 molecules of `probe-fragment-tokens-validation-512-b3` outside MassSpecGym training (the gate's rows; the same 990 as the rerank probe), 125,529 candidates |
| Measured side | As `probe_fragment_tokens.py`: up to 4 spectra a molecule (seeded draw), 32 strongest peaks each, the same 8 peak features. Spectra limited to the ten test adducts, which GLACIER can take. The training run keeps its mass-tolerance filter |
| GLACIER condition | Per spectrum: its adduct and instrument class (`instrument_class`, timsTOF as QTOF), at 20 and 40 eV. The released weights fall back to [M+H]+ and Orbitrap |
| Per measured token (7) | covered; at 20 and at 40 eV: matched within .01 Da, root predicted intensity, predicted rank / 100 |
| Predicted-peak tokens (64) | per spectrum the 16 strongest peaks of the prediction at the nearest grid energy (both merged without an energy): root intensity, rank, m/z over precursor, found in the full measured spectrum, root measured intensity there, slot, energy used |
| Candidate token | learned vector plus a linear map of the five kill-test statistics (averaged over covered spectra) and the covered share, standardised on the training lists |
| Model and loss | `probe_fragment_scorer.py` unchanged: two layers, width 128, 4 heads, listwise softmax, AdamW 3e-4 one-cycle, 10 epochs, 64 molecules a step, 512 molecules held out as a check; readout in fp32 so bf16 rounding makes no ties |
| Training lists | Covered candidates only, of molecules whose truth is covered; otherwise "no prediction" would teach "not the truth" |
| References | Entropy similarity alone and a listwise linear over the five statistics fitted on the training lists, from the same predictions; on validation-300 also the kill test's 5-fold cross-fitted linear |

**Deviations from the plan above.** One tolerance (.01 Da) for every input, the one the kill-test statistics and
entropy used, instead of max(10 ppm, 5 mDa). The measured tokens carry the matches at both grid energies by energy
(20 and 40), not nearest and neighbour, since the token already carries the measured energy and the missing flag.
No spectrum-blind control: the entropy and linear references are the controls this bet is decided on.

**Leak note.** 18,854 of the 20,787 labelled negatives were not held out of the fine-tune, so their predictions can
be memorised-quality. The same holds for labelled candidates at validation and test, so the comparator sees the
same mix it will meet; the truths are all held out.

### Readout and bars

| Read | Reference | Go | Stop |
|---|---|---|---|
| (a) validation-300 isomer RR, not in MassSpecGym training ↑ (`isomers["not in MassSpecGym train"]`) | entropy alone, same predictions | learned − entropy ≥ + .03 | below 0 |
| same, against the five-statistic linear (training-fitted and cross-fitted) | the kill test's +.024 to +.025 | reported | |
| (b) board class-2 MRR as a gated-scorer feature, 990 molecules outside MassSpecGym training ↑ (`board_class_2_paired_over_reference`) | entropy as the feature | ≥ + .02, interval above 0 | < + .005 |

For scale, the gate check of the edited script (the fragment scorer's `fragment-scorer-real` scores as both evidence
and reference, same 990 molecules): board-like .342 → .352, board class 2 .468 → .493, paired on 250 board class-2
rows +.025 [+.003, +.046]. The fragment scorer's +.038 on all 2,016 molecules is +.025 outside MassSpecGym training.

## Bet 1b: isomer-contrastive GLACIER fine-tune (2026-11-14)

The contrastive hour of bet 1: train the fine-tuned GLACIER to rank the measured spectrum's truth above same-formula
pool decoys, the ranking the submission's shortlist rerank uses. Result in the [outcome](#outcome-2026-11-14).

### Design

| Item | Setting |
|---|---|
| Start | `glacier-finetune-all-adducts-tail/checkpoints/final.ckpt` (the bet 1 final weights), fresh AdamW |
| Decoys | `mine_glacier_decoys.py` → `outputs/experiments/forward-models/glacier-decoys/decoys.parquet`: for each labelled structure outside the fine-tune's `held_out.parquet`, up to 512 pool members with its exact formula drawn at random (graph part and graphless rows, formula as a hashed count vector, Polars joins), the 16 with the highest fingerprint Tanimoto to the truth kept. 251,102 structures have decoys (246,679 have all 16), 3.98M decoys; mean Tanimoto .475 at rank 1, .28 at rank 16 (the 20k probe's `nearest` negatives: .403). About 8.5 min on 4 CPU processes |
| Excluded as decoys | The truth's own metric key; the keys of all 21,377 held-out structures; the 9,217 `validation-300` candidates the readout ranks against; the mined negatives of `probe-isomer-negatives-20k` (the held-out timsTOF read). 47,279 keys in all |
| Training rows | Bet 1's rows (same exclusions) whose structure has decoys: 1,601,046 of 1,604,694; `--per-group 1` (one spectrum per structure × adduct × 10 eV band a pass), 896,948 capped rows a pass |
| Step | 16 spectra; each spectrum's truth plus 7 decoys drawn from its structure's 16 (seeded per batch), all predicted under the spectrum's adduct, energy and instrument: up to 128 GLACIER forwards a step. Decoys are isomers, so they share the truth's heavy-atom count and the atom-sorted batches stay tight. Featurization in 12 loader workers (about 1.2 s of CPU a batch, 0.1 s a step across workers) |
| Loss | Listwise softmax cross-entropy over the binned cosine similarity (1 − `cosine_loss`) of each candidate's prediction to the measured spectrum, truth as the positive, temperature **.05** (an .05 cosine gap is one logit), plus **1.0** × the truth's cosine loss as anchor. Fragment decoder frozen as in bet 1. Logs `train/ranking`, `train/anchor`, `train/truth_top` (truth on top of its list) every 100 steps |
| Schedule | 12,000 steps, warm-up 300, peak 5e-5 (half of bet 1's), cosine to zero, bf16; 192k spectra, 0.21 of a capped pass |
| Seed | 20261114 (mining and training) |

Cosine, not entropy similarity: the rerank scores by entropy, but cosine is the loss bet 1 already trains on and
needs no new differentiable code; the two track each other on these spectra.

### Readout

Against the starting weights' read (`finetune-reads/final`): the go read is [M+H]+ isomer RR outside MassSpecGym
training (.713) and its novel row (.707) up, with the [M-H]- row (.572) not lower; the `enveda-180` truth entropy
(.705 / .530) is the anchor's check and may drop slightly without failing the bet. A go feeds the rerank probe
(`probe_forward_rerank.py`) with the new weights.

**Leak note.** The readout's candidates and the held-out read's negatives are excluded as decoys, so those reads are
clean. Other validation shortlist members (the rerank probe's 512-b3 lists) can be training decoys and would be pushed
down there, which flatters the truth; read the rerank probe's gain with that in mind.
