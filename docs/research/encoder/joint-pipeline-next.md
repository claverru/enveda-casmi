# Joint pipeline: what to run next (2026-11-14, 23:20)

Research on the day's joint runs ([modular joint pipeline](../../validation/runs/modular-pipeline/INDEX.md)); nothing trained
here. CPU probes on saved rows and samples, scripts and outputs in
`outputs/experiments/modular-pipeline/next-probes/` (`novo*.py` samples, `rows.py` evaluation rows, `bits*.py` bit
tokens, `cls.py` classes, `rr.py` run flips and rerank).

**Predates the 2026-11-24 fixes.** Every joint run here was trained before the
[teacher-fade and joint-sampler fixes](../../validation/runs/role-table-length-runs.md#cooldown-and-joint-sampler-fixes-2026-11-24)
(each joint epoch redrew the same weighted sample), so its local reads may be off; board scores are unaffected.

## Overnight line

**Make the joint model three clean modules, then widen the decoder's view of MIST.** The encoder gains nothing from
the joint fine-tune and is the source of every collapse, so freeze it (formula and prior only, no losses). Then test
whether the decoder loss needs to reach MIST at all, whether the encoder's bits are needed beside MIST's, and
whether the decoder does better reading MIST's fragment tokens than 64 Morgan-bit strengths alone. Of the 39 points
between the joint model and the ceiling, the fingerprint holds all of them (191 of 480 molecules are found with the
true fingerprint and missed with the predicted one; 3 the other way); formula errors cost 1.5 points; the 32% the
ceiling misses are molecules over 30 heavy atoms, a decoder-pretraining matter, not tonight's. Sampling is worth
+7 points found from 16 to 64 samples, already what Kaggle runs.

## Findings

### 1. Why MIST helps the decoder more than the encoder's bits

140 held-out molecules outside MassSpecGym training (kill-test set, true formula, MIST pooled over the molecule's
spectra, pieces before joint training), top 64 bits:

| Novel molecules (77) | Encoder | MIST | Mean |
|---|---|---|---|
| Recall ↑ | .614 | .673 | .688 |
| Precision ↑ | .414 | .454 | .465 |
| Recall of rare bits (< 1% of training structures) ↑ | .275 | .335 | .366 |
| Recall of bits at 1-10% ↑ | .541 | .674 | .677 |
| Recall of common bits (> 10%) ↑ | .936 | .943 | .958 |
| False tokens with strength > .5 ↓ | 4.9 | 7.4 | 3.6 |
| A training structure fits the predicted fingerprint better than the truth ↓ | 96% | 73% | 79% |

Relatives (63): the same last row reads 68% / 59% / 46%; recall .838 / .799 / .870.

- **The encoder's fingerprint on a novel molecule is a training neighbour's fingerprint.** For 96% of novel
  molecules some training structure has a higher cosine to it than the truth has. It is self-consistent and wrong,
  and a decoder that inverts fingerprints draws the neighbour: no MIST gives novel found .102. Top-64 recall hides
  this (encoder .715 against MIST .731 over all molecules).
- **MIST's gain is in the discriminative bits**: +.13 recall on bits at 1-10% frequency, +.06 on rare ones; common
  bits are level.
- **The mean is a confidence filter, not a third view.** Tokens in both top-64 lists (36 of 64 on novel molecules)
  are true 64% of the time; encoder-only tokens 11%, MIST-only 20%. The mean halves MIST's confident false tokens
  (7.4 → 3.6) and its strengths are calibrated (strength > .9 is true 98% of the time on novel molecules).
- **27% of a novel molecule's true bits are in neither top 64.** No reweighting of the two sources reaches them; the
  decoder needs information that is not in the 64 chosen bits.

Implications: more of MIST's information rather than a different weight (the weight is flat from .25 to .75);
MIST's fragment tokens beside the bit tokens is the way to pass what the Morgan top 64 drops; more samples help
found but not the first rank (below).

### 2. Where the gap to the ceiling is

480 molecules, `joint-finetune/evaluation/rows.parquet`, 16 samples:

| Heavy atoms | Molecules | Found, joint ↑ | Found, true fingerprint ↑ | Truth rate, joint / true fingerprint ↑ |
|---|---|---|---|---|
| ≤ 15 | 73 | .562 | .945 | .260 / .842 |
| 16-20 | 81 | .519 | .975 | .247 / .770 |
| 21-25 | 96 | .323 | .823 | .107 / .479 |
| 26-30 | 80 | .225 | .637 | .034 / .234 |
| 31-40 | 86 | .058 | .523 | .013 / .166 |
| > 40 | 64 | .016 | .047 | .004 / .007 |

- **Fingerprint: 40% of molecules.** Found by the ceiling and not by the joint model: 191; by both 135; by neither
  151; by the joint model only 3. Even where the decoder is sure with the true fingerprint (truth rate > .6, 181
  molecules) the joint model finds 55%.
- **Decoder: 32% of molecules** are missed with the true fingerprint, nearly all over 30 heavy atoms (8% have more
  than 64 on-bits, ceiling .10). That is decoder pretraining, outside an overnight of 40-minute runs.
- **Formula: 1.5 points** (.287 → .302 with the true formula). The 38 molecules with a wrong top-1 formula are all
  missed; the MIST judge (.902 → .930) would recover about a third of them.
- **Sampling** (joint model, 2,016 molecules, `joint-novo/samples`): found .297 at 16 samples, .367 at 64 (novel
  .215 → .294); top-1 .183 → .202; MRR .217 → .247. More samples add found at low ranks.
- **Sample agreement is the confidence.** At 64 samples, 55% of molecules have no candidate drawn more than 3
  times (mean 34 heavy atoms): found .06, best Tanimoto to the truth .49. Where the leader holds over 40% of samples
  (20% of molecules), it is the truth 63% of the time and the truth is listed 83%.
- **Reranking the generated list by the fingerprint gives little**: on the 140 molecules, MRR .304 by count, .333
  by count plus cosine to the mean fingerprint, with .429 found. The first-rank gap is for GLACIER in the scorer.
- **Runs differ by about the noise.** Against the first run, prior only gains 17 and loses 27 molecules of 480 (−.021,
  standard error .014; novel −.044, .022); fragment cap +20 / −24; teacher fade +20 / −28; only no MIST is clear
  (+14 / −73). The union of the five runs finds .379 at 16 samples each, about one run at 64. **Decide on the 2,016
  molecules at 16 samples** (4.3 min of sampling; baseline .297, novel .215, relative .372; a .015 difference is
  2 standard errors).

### 3. What can go

- **The encoder's training in the joint model.** Every run that trained the bit head and logged validation had an
  encoder jolt: formula top-1 .656 at epoch 0 (fragment cap), .586 at epoch 1 (teacher fade), .719 and .801 (no
  MIST), with `train/formula` and `train/retrieval` rising together (.073 / .126 against .012 / .096). Prior only,
  with no bit head and no decoder gradient into the encoder, stayed at .898-.914 with retrieval at .096-.100. The
  encoder ends where it started (formula top-1 .90-.91 on 256 molecules, the screen's .902): it was already
  trained on these spectra at the same rate, and its formula loss on training molecules is 1e-4. It takes 75 of the
  171 ms a step.
- **The decoder loss into MIST**, if stopping it is level (the one ablation the earlier plan asked for, never run):
  the pipeline becomes MIST trained alone, then a decoder fine-tune on fixed fingerprints.
- **The encoder's bits in the decoder's fingerprint**, for de novo: on novel molecules MIST alone has recall .673
  against the mean's .688 and is pulled to a training structure less often (73% against 79%); the mean's gain is on
  relatives, which retrieval serves. The bit head alone is not shown to matter (prior only is inside 2 standard
  errors).
- Closed today, stay closed: fragment cap, teacher fade, memory prior inside MIST, MIST-CF.

### 4. How the joint model reaches the board

Refit of version 4 with the joint list in place of the submission's (`joint-novo/v4-16/bet4/report.json`, 746 board
rows):

| | board-like ↑ | class 1 ↑ | class 2 ↑ | class 3 ↑ |
|---|---|---|---|---|
| Version 4, submission's list (64 samples) | .3915 | .742 | .568 | .096 |
| Version 3 + bet 4, joint list (16 samples) | .409 | .759 | .557 | .134 |
| Version 3 + bet 4 + MIST, joint list (16 samples) | .406 | .759 | .552 | .132 |

- +1.5 to +1.8 board-like from the list alone at 16 samples, class 3 +3.6 to +3.8; the 64-sample refit was still
  running at 23:20 (`v4-64.log`).
- **Class 2**: the generated leader is among the fingerprint list's top 25 on 31% of rows (626 of 2,016) and is
  then the truth 64.5% of the time, against 52.7% for the list's own leader on those rows; on the other rows the
  generated leader is never the truth. `in_novo` already carries part of this; a linear logit cannot carry "generated
  and in the database". One feature to add in the CPU refit: `novo_share × in_fingerprint`.
- Decoder likelihood of candidates stays closed (MRR .38 against .60, generation audit), and MIST's cosine added
  nothing to version 4.
- **The experiment that moves the submission is packaging**: joint model for the de novo list at 64 samples inside
  version 5 (ChEBI and PubChemLite priors), refit on CPU, then a bundle. Submission needs the user's approval.

### 5. Stability

The jolt enters through the encoder's bit head (finding 3). Freezing the encoder removes it by construction, with
three loss terms and about a quarter of the step. A lower encoder rate or tighter clip would be tuning of a part
that learns nothing here.

## Ranked queue

All trainings: `train_joint_pipeline.py` recipe of `joint-finetune` (5 epochs, per-epoch validation on 256
molecules), a 400-step profile before each launch, final read on 2,016 molecules × 16 samples (the
`joint-novo/gpu.sh` path, 16 samples only) beside the usual 480. Baseline: found .297, novel .215, relative .372.

| # | Experiment | Hypothesis and evidence | Change | Cost | Go / no-go |
|---|---|---|---|---|---|
| 0 | Oracle ladder and sample curve on `joint-finetune/checkpoints/final.ckpt` (no training) | Splits the 40-point fingerprint loss into missing true bits against false tokens, and prices samples beyond 64 | `evaluate_joint_pipeline.py` conditions on 480 molecules: blend with false tokens padded out; true bits at 1 plus the blend's false tokens; blend with 256 samples | about 25 min | Missing bits cost more than false tokens (expected: 22.9 against 48.5 on the old decoder) → 3 first. Found at 256 ≥ found at 64 + .05 → raise the Kaggle sample count |
| 1 | **Frozen encoder** | Finding 3: the encoder only jolts | Encoder in `eval()` under `no_grad`; drop formula NLL, retrieval loss, encoder bit BCE and the encoder's optimizer group | about 35 min (step about 130 ms [est.]) | Found ≥ .285 on 2,016 and formula top-1 ≥ .89 at every epoch → new base. Below → keep training it with the decoder gradient detached from the bit head |
| 2 | Decoder loss stopped before MIST (on 1) | End to end into MIST adds nothing beyond MIST's own loss; never measured | `detach()` on the mixed MIST probabilities; MIST keeps its fingerprint loss | about 35 min | Within ±.015 → MIST and decoder train apart from here (fixed fingerprints, decoder step about 55 ms). Lower by > .015 → end to end stays |
| 3 | **Decoder reads MIST's fragment tokens** (on 1) | 27% of novel true bits are in neither top 64; each MIST token is a fragment formula the decoder can place, information the Morgan top 64 drops; the old fine-tune's decoder used peak tokens (`ft-nopeak-h` −.010 bit quality) | MIST's token states before its last layer (truth's annotation in training, top-1 formula at evaluation, up to 4 spectra) → one zero-initialised `Linear` to the token width → concatenated to the 64 bit tokens | about 45 min; profile the longer memory first | Found +.03 on 2,016 or novel +.03 → keep, then 3b: bit tokens from MIST only. Under +.015 → the interface is not the limit; close |
| 4 | MIST-only fingerprint (on 1) | Finding 1: on novel molecules the encoder's bits add recall .015 and pull to neighbours; de novo is for class 3 | `--mist-weight 1` in training and evaluation (cannot be run: the flag was removed on 2026-11-29, the blend is fixed at 0.5/0.5); the encoder gives the formula list only, so training needs no encoder forward (candidates are cached) | about 25 min (step about 100 ms [est.]) | Novel ≥ base − .01 and all ≥ base − .02 → the encoder leaves the fingerprint path. Else the mean stays |
| 5 | MIST on all spectra (`96-joint-all-spectra.sh`, built; not started at 23:20, GPU idle) | Training sees one spectrum, evaluation the pooled set; pooled MIST is +.04 cosine on novel | `--spectra-per-molecule 4` | about 50 min [est.] | Found +.015 on 2,016 → default. Run it on the frozen-encoder base if 1 passes |
| 6 | CPU, beside the GPU: version 5 refit with the joint list at 64 samples and `novo_share × in_fingerprint` | Finding 4 | `probe_joint_novo_rerank.py` with the version 5 priors | about 30 min CPU | Board-like ≥ .415 (version 5 is .402) → package for the user's decision |

Not queued: encoder rate or clip changes (tuning), more epochs, new data, decoder pretraining for large molecules
(the 32%: a weekend job, the next big lever once the fingerprint line settles), the MIST judge in the joint formula
step (about +.01 found; fold in at packaging).

## Decision tree

1. Run 0 and 1 first (0 needs no new training code; 1 is the base for the rest).
2. **1 passes** → 2, 3, 4 run on the frozen base, in that order. **1 fails** → rerun with only the decoder
   gradient detached from the encoder's bits; if that also fails the encoder does learn from the decoder: stop
   removing, run 3 and 5 on the original recipe.
3. **2 level** → MIST is frozen in 3 and 4 too (cheaper steps), and the fine-tune is a decoder fine-tune on fixed
   fingerprints. **2 lower** → keep the gradient into MIST.
4. **0 says missing bits dominate and 3 passes** → 3b (MIST tokens plus MIST-only bits, combining 3 and 4), then 5
   on top. **0 says false tokens dominate** → 4 before 3 (MIST alone has more confident false tokens: expect 4 to
   fail), and the mean stays.
5. **3 and 4 both fail** → the remaining fingerprint loss is MIST's own accuracy on novel molecules (per-spectrum
   cosine .615 before and after its fine-tune): the next line is MIST's training, not the interface.
6. Whatever wins, the morning's submission candidate is the best checkpoint's 64-sample list through experiment 6.

## First experiment

**Frozen encoder (1), with the oracle ladder (0) run while it is profiled.** Every other run inherits its
stability and speed; today's variants could not be told apart partly because each drew its own encoder jolt. The
evidence is direct: four of four runs with a trained bit head jolted, the one without did not, and the encoder's
formula top-1 ends at the screen's value in all of them.

## Literature, from memory, not re-read

- DiffMS fine-tunes MIST and a fingerprint-pretrained graph diffusion decoder end to end with the true formula:
  the same interface as ours, so it is no precedent for 3.
- MADGEN and MS-BART condition generation on spectrum-side tokens or scaffolds rather than a fingerprint alone;
  the precedent for 3 is weak, the local evidence (27% of bits in neither list) carries it.
