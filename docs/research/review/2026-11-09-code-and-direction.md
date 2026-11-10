# Code and direction review, 2026-11-09

**Status, 2026-11-09 22:00.** Review only: no source, config or queue file was changed, nothing ran on the GPU.
CPU checks ran at nice 19 on 4 threads from saved validation rows, logs and `structures.parquet`. Proposals are not
built. Scratch scripts: `leak.py`, `leak2.py`, `dose.py`, `size.py`, `taut.py`, `near.py`, `metrics.py`, `order.py`
in the session scratchpad `review/`.

Scope: `src/enveda_casmi/` (data, modeling, training, inference, evaluation, chemistry, config),
`scripts/pipeline/`, `scripts/adhoc/{validate_checkpoint,probe_strength_dose,probe_pool_recalibration}.py` and the
queue runner. Not reviewed in depth: `modeling/frigid.py` (off, `generation.frigid_samples: 0`),
`scripts/pipeline/prepare.py`, the internals of `modeling/graph.py` beyond its token conditioning, `scripts/tools/`.

## Short answer

1. **The 2,008-molecule re-validation is contaminated.** 1,436 of its 2,008 rows are molecules the fine-tune
   trained on, because fine-tunes hold out 512 molecules and the re-validation draws 2,048. On the 572 clean rows
   stages 1 and 2 keep their overall p̂ gains (3.5 and 3.1 standard errors), but stage 2's novel p̂ gain falls to
   +.0026 ± .0025. Levels quoted at 2,008 are inflated.
2. **The gate result stands at 503 molecules, but the learned gate is close to the strength itself.** Gate on true
   tokens .714 against strength .676; on false .302 against .272. Detection BCE has no train/validation gap. The
   run cannot be re-validated cleanly: only 572 of 2,008 rows are unseen.
3. **Validation time is tautomer canonicalisation of large molecules.** Molecules of 45 heavy atoms or more are 9%
   of the molecules, carry .001 of the p̂ mass and take most of the 38-48 minutes.
4. **No bug found in `clean_masses`, `graded_losses`, the Sinkhorn objective, the teacher and centre updates or the
   gate's zero-initialised equivalence.** Config and seeds are consistent across today's compared runs.
5. **Tonight: fine-tuning front, the bit-token interface.** Settle the gate on clean held-out molecules, then three
   single-change ideas: a frozen stage-2 encoder, teaching through the gate, and the gate as soft padding.

## 1. Findings, ranked

| # | Severity | Where | Finding | Affects reported results |
|---|---|---|---|---|
| 1 | High | `training/lightning.py:70-87` (`fold_rows`), `scripts/adhoc/validate_checkpoint.py:33-53` | Re-validation at `--validation.molecules 2048` scores molecules the checkpoint trained on | Yes: every `rv-*` level, part of the stage-2 novel claim, `sd-ft-clean-warm` levels, the 2,008-molecule tables in [False strength](../encoder/false-strength.md) and [Metric transfer](../evaluation/metric-transfer.md) |
| 2 | High (process) | whole repository; `training/runs.py:76` | No commit exists; every manifest has `git_revision: null`, and the runner imports `src` at launch | Comparisons across today's code changes cannot be reproduced or audited |
| 3 | Medium | `inference/generation.py:64-71, 78-101, 196-203`; `chemistry.py:94-99` | Per-sample RDKit work is serial; tautomer canonicalisation is ≥ 95% of it | No (speed only) |
| 4 | Medium | `scripts/pipeline/train.py:30-33`, `training/lightning.py:156-166` | `--resume` clears `decoder_weights` but not `encoder_weights`: the pretrained encoder overwrites the resumed one | No run was resumed with `encoder_weights`; latent |
| 5 | Medium | `training/lightning.py:227-243` | The gate's promised reads (detection AUC against strength AUC, share of false tokens closed) are not logged | The gate cannot be judged by its own pre-set criterion |
| 6 | Medium | `scripts/adhoc/probe_pool_recalibration.py:251-255` (`bit_values`), both probes' weight checks | Probes rebuild the old fixed gate and reject missing keys: they now fail on every checkpoint | No (they ran before the gate landed) |
| 7 | Low | `training/lightning.py:162-166`, `scripts/adhoc/validate_checkpoint.py:41-43` | `strict=False` loads check unexpected keys only | No drift found today; a silent path |
| 8 | Low | `scripts/pipeline/predict.py:59, 85` | A test molecule whose spectra all carry an unlisted adduct has a null neutral mass and crashes the run | No |
| 9 | Low | `evaluation/similarity.py:4-11` | `nearest_similarity` on bytes: about 2-4 minutes of every 2,048-molecule setup | No |
| 10 | Low | `training/lightning.py:256-264` | Validation sampling seeds NumPy per batch but not torch: no common random numbers across runs | Adds variance, no bias |
| 11 | Low | `outputs/experiments/encoder-screen/runner.sh:10` | Runner deadline is 2026-11-10 10:24:56; nothing launches after it | Tonight's queue fits |
| 12 | Low | `modeling/bits.py:60-62, 68-73` | During the 2-epoch fade the detector's input strengths carry the label | Known; the detector learns in epochs 2-4 |
| 13 | Low | `modeling/tokens.py:31-37` | `ConditionedTokens.select` drops `detection`, `chosen`, `votes`, `retrieval` | No (samplers do not read them) |

### 1.1 Re-validation scores trained molecules (high)

- **Mechanism.** `fold_rows` removes only the `validation.molecules` chosen molecules from training. Fine-tunes run
  with 512, so they train on every other fold-0 molecule. `validate_checkpoint.py` rebuilds the split with 2,048 and
  scores all of it. The kNN memory is refreshed from the re-validation's own training set, so it excludes them, and
  `nearest` (the novel label) is computed against that set too: trained molecules are labelled novel.
- **Check** [local]. The 485 structures of `ft-clean`'s 503 rows are a subset of the re-validation's 1,846 structures,
  which equal the screens' set. So stage 2 (screens, 2,048 held out) is clean, and 1,436 of 2,008 re-validation rows
  were in stage 3's training set for all three checkpoints.
- **Effect on levels** (`rv-ft-clean-warm`, public libraries, 32 samples):

| Rows | Relatives p̂ ↑ | Novel p̂ ↑ | Relatives true mass ↑ | Novel true mass ↑ |
|---|---|---|---|---|
| Unseen by stage 3 (280 / 233) | .0869 | .0280 | .623 | .370 |
| Trained in stage 3 (761 / 675) | .0966 | .0300 | .672 | .395 |

  Clean levels on the 572 unseen rows: `ft-nopair` .0389, `ft-clean` .0480, `ft-clean-warm` .0574 (reported .0449,
  .0521, .0630).
- **Effect on the stage decisions** (paired, ± standard error):

| Comparison | Rows | p̂ ↑ | Novel p̂ ↑ | Found ↑ | True mass ↑ |
|---|---|---|---|---|---|
| `ft-clean` − `ft-nopair` (stage 1) | all 2,008 | +.0072 ± .0013 | +.0039 ± .0015 | +.022 ± .007 | +.024 ± .001 |
| | unseen 572 | +.0091 ± .0026 | +.0069 ± .0033 | +.028 ± .012 | +.024 ± .003 |
| `ft-clean-warm` − `ft-clean` (stage 2) | all 2,008 | +.0109 ± .0015 | +.0067 ± .0017 | +.023 ± .007 | +.030 ± .001 |
| | unseen 572 | +.0094 ± .0030 | +.0026 ± .0025 | +.014 ± .012 | +.024 ± .002 |
| `ft-clean-warm` − `ft-nopair` | unseen 572 | +.0185 ± .0036 | +.0095 ± .0043 | +.042 ± .014 | +.048 ± .003 |

- **Verdict.** Both stages stay adopted on overall p̂. Stage 1's novel gain holds at 2.1 standard errors. Stage 2's
  novel gain is not established: its 3.9 standard errors came from molecules stage 3 had trained on.
- **Dose response** (`sd-ft-clean-warm`, same contamination): the conclusion holds on the 387 unseen molecules.
  `false-zero-fifth` +.0129 ± .0024, share .20 of `false-zero-all` (+.0636 ± .0063); `false-shift` +.0065 ± .0016;
  `temperature` +.0010 ± .0019.
- **Memorisation is mild.** Five epochs on a molecule raise its true mass by about .03-.05 and its p̂ by about a
  tenth when its own spectra are absent from the kNN memory. The bits, not decoder generalisation, cap p̂.
- **Fix.** Hold out the re-validation set in every fine-tune:
  - `config.py` `ValidationConfig`: add `held_out: PositiveInt`; `configs/baseline.yaml`: `held_out: 2048`.
  - `fold_rows`: draw `held = closest + others.sample(max(max(held_out, molecules) − closest.height, 0), seed)` and
    `chosen` as now; raise if `chosen`'s structures are not all in `held`; anti-join `held` (not `chosen`) to build
    `train`. The 503-row validation set is unchanged; training loses 1,361 structures of 268,643.
  - `validate_checkpoint.py`: raise when the checkpoint's saved `validation.held_out` (absent means its
    `molecules`) is below the requested `validation.molecules`.
  - Until then, read `rv-*` rows only on structures in the fine-tune's own `epoch-4.parquet` (572 rows).

### 1.2 No code version behind any run (high, process)

- `git log` has no commit; `manifest.json` records `git_revision: null`. The runner launches from `src` as it is
  at launch time, and today replaced the donor draw and the fixed gate in place.
- Scenario: `ft-clean-gate` against `ft-clean-warm` differs by every edit between 14:27 and 20:04, and the fixed-gate
  code no longer exists to rerun the baseline.
- Fix: commit before each queue launch, or copy `src/enveda_casmi` into the run folder as the rankless night did
  (`outputs/training/<run>/code`).

### 1.3 Validation's serial RDKit work (medium, confirmed)

- **Where the time goes** [local, true molecules rebuilt through `molecule_from_graph`, one thread at nice 19]:

| Heavy atoms | Tautomer canonicalisation | Everything else | Worst case |
|---|---|---|---|
| < 20 | 0.8 ms | 0.5 ms | 4 ms |
| 20-29 | 7.3 ms | 0.6 ms | 66 ms |
| 30-44 | 8.8 ms | 0.8 ms | 156 ms |
| 45-59 | 52 ms | 1.0 ms | 482 ms |
| ≥ 60 | 107 ms | 1.4 ms | 469 ms |

- **Where the molecules are.** Validation groups are sorted by structure index, which follows size. In
  `rv-ft-clean-warm` the first 10 of 16 batches (1,280 molecules, up to about 30 atoms) took 5.4 min; the last 6
  took 42 min (`rv-ft-clean`: 5.3 and 32 min).
- **What the large ones are worth.** Molecules under 45 atoms carry .999 of the p̂ mass and .996 of found; under 30,
  .922 and .900. The paired stage-2 delta is +.0109 ± .0015 with or without the 190 molecules of 45 atoms or more.
- **Fix A, exact: a process pool in `generate`.** Move `describe_graph` and `start_worker` from
  `scripts/adhoc/probe_pool_recalibration.py` into `inference/generation.py`.
  - `collect_graphs` takes an optional pool. With one, it submits
    `pool.map_async(describe_graph, [(atoms[row, :size], bonds[row, :size, :size]) ...])` and appends
    `(owners, formulas, graphs, handle)` to a pending list.
  - `generate` drains the list after its sampling loop: `collector.parsed.setdefault(smiles, described)`, then
    `collector.add(...)` in the original order. Keys and counts are identical to the serial path.
  - Create the pool once, before CUDA starts (`MoleculeModule.setup`, `spawn` or `forkserver`), 16 workers; the
    probes already run this pattern with 16.
  - `scripts/pipeline/predict.py` passes a pool of `os.cpu_count()` (4 on Kaggle).
  - Expected [est.]: the 2,008 × 32 pass from 38-48 min to about 20 min, then GPU-bound on 512-graph chunks of
    60-79 atoms; the per-epoch 503 × 16 pass from 2.1 min to about 1.2 min.
- **Fix B, for decisions: cap re-validation at 45 heavy atoms.** It keeps .999 of p̂ and removes about half the
  remaining time: about 8 min with the pool [est.]. Report it as p̂ under 45 atoms.
- Not recommended: `TautomerEnumerator` limits (they change keys against the metric).

### 1.4 `--resume` reloads the pretrained encoder (medium, latent)

- Lightning restores the checkpoint before `on_fit_start` (`trainer.py:1046` before `:1058`). `train.py` therefore
  nulls `decoder_weights` on resume, but `encoder_weights`, added on 2026-11-08, is left set.
- Scenario: resuming `ft-clean` after a crash loads `pre-clean/encoder.pt` over the resumed peak transformer,
  context and adduct weights, with the optimiser state and every other module continuing.
- Fix: `resolved["paths"]["encoder_weights"] = None` beside the existing line.

### 1.5 Gate reads missing; probes stale (medium)

- `validation_step` logs only `gate_true` and `gate_false` means. Add per-molecule token AUC of the detection
  logit and of p over the 64 tokens, and the shares of false and of true tokens with gate < .2. The pre-set
  criterion in [False strength](../encoder/false-strength.md) needs them.
- `bit_values` in `probe_pool_recalibration.py` (used by `probe_strength_dose.py`) rebuilds
  `sigmoid(slope · (p − centre))`. A gate checkpoint fails its reconstruction check; a pre-gate checkpoint fails the
  probes' missing-key check. Both fail loudly, so no wrong numbers, but the dose probe cannot run on a gated model
  until `bit_values` calls the detector.

### 1.6 Smaller items

- **`strict=False` loads.** Today's loads were as intended: `clean-warm-start.pt` lacks the detector keys, the head
  is zero-initialised, so step 0 equals the old gate; validating a pre-gate checkpoint under the new code is also
  exact. Print `loaded.missing_keys` so an unintended miss is visible.
- **`predict.py`.** `neutral_mass` is null for adducts outside `ADDUCT_SHIFTS`; a molecule with only such spectra
  passes `None` to `candidate_formulas`. The hidden set is stated to use ten adducts, so the risk is low, but a failed
  notebook can silently score an older submission. Give such a molecule the fallback guess.
- **`predict.py` mass correction.** Correct as written: the hidden data is already corrected, training is shifted to
  match.
- **`nearest_similarity`.** Viewing the packed fingerprints as `uint64` gives identical values 3.7× faster (60 → 16
  ms a query on 2,048-bit rows) [local]; or cache the result per split.
- **Common random numbers.** Seeding torch per validation batch (saving and restoring the generator state around
  `generate`) would pair the sampling noise across runs and shrink paired standard errors.
- **Detector in encoder-only screens.** `BitPredictor.tokens` still runs its 2-layer detector with no loss on it;
  the cost is negligible.

## 2. Checked and found correct

- **`clean_masses`** (`encoder_pretraining.py:266-291`): one donor per row; chosen peaks take distinct donor peaks
  by rank; a fake is dropped when the donor runs out, at or above the precursor, within 10 mDa of any anchor peak, or
  when the donor shares the precursor. Labels equal the applied replacements in `replaced`, `gauge` and `mixed`.
- **`graded_losses`** (`:306-347`): same-nominal-mass candidates come from 4 donors, masked for distinct precursor,
  collisions and the precursor limit; repeated fake masses are dropped before the labels are built.
- **Sinkhorn** (`balanced_assignments`, `dino_losses(balanced=True)`): absent rows are masked before and after each
  iteration, present rows sum to 1, the centre is neither returned nor updated, and the teacher update runs after the
  optimiser step. `pre-sinkhorn` is healthy at step 48k: entropy 6.93 → 1.55, about 925 of 1,024 prototypes used,
  agreement .32.
- **Gate** (`bits.py:56-76`): zero-initialised head plus `slope · (p − centre)`; selection and logits are
  detached; detection BCE is taken on the logit against `fingerprints.gather(chosen)`; no label reaches the
  detector at validation. Train detection BCE .387 against validation .392 at the final epoch.
- **Config and seeds.** `ft-clean-gate` differs from `ft-clean-warm` only by `detection_weight`; `pre-clean`,
  `pre-graded`, `pre-gauge` and `pre-sinkhorn` share `replace_fraction` .185; every run uses seed 20261101.
- **Train and validation bits.** Fingerprint BCE .0213 in training against .0227 in validation, so training-time
  tokens resemble validation tokens.

## 3. Direction

### What the evidence says

- **Stage 1 objectives are at a plateau.** `clean`, vanilla and `graded` are level within ± .002; ten other
  objectives are below. The objective is no longer the limit.
- **The token interface is information-limited.** The dose response pays for knowing which tokens are false (a
  strength of 0 at a gate of .67), and every measured source adds at most +.014 to +.03 token AUC. The learned
  gate reproduces p (section 1, short answer 2).
- **The gate's gain is concentration, not separation.** Against `ft-clean-warm` at 503 molecules: p̂ +.0108 ± .0045;
  the truth rate on the 76 molecules both runs find rises from .317 to .412; found moves by 20 gained against 30
  lost, within the usual flip pool. Its gain sits on relatives (S +.035 ± .017, M +.019 ± .014).
- **Stage 3 barely moves the bits.** `ft-clean-warm`'s bit precision goes .498 → .503 over its 5 epochs and false
  strength stays flat, while its novel p̂ gain over stage 1 is unproven on clean rows.

### Tonight: fine-tuning front, the bit-token interface

One front, because the pending decision (the gate) and the cheapest informative runs are all full fine-tunes from
`clean-warm-start.pt`. The pretraining front has one strong idea left (section 3, beyond tonight), which cannot fill
a night without epoch or weight sweeps.

**Build and check before launch** (CPU only):

1. The held-out split of section 1.1 in `src` (needed by every job below).
2. The gate reads of section 1.5 in `src`.
3. The `encoder_weights` resume line of section 1.4.
4. Optional: the pool of section 1.3; without it each `rv-*` job takes 40-50 min.
5. Three code copies of `src/enveda_casmi` under `outputs/experiments/encoder-screen/<variant>/`, each with one
   change:

| Variant | Change | Exact logic |
|---|---|---|
| `frozen` | Stage 3 keeps stage 2's encoder | `training/lightning.py` `configure_optimizers`: set `requires_grad_(False)` on parameters named `model.encoder.peaks.*`, `model.encoder.context.*`, `model.encoder.adduct.*`, `model.encoder.predictor.norm.*`, `model.encoder.predictor.head.*`; pass only trainable parameters to AdamW. The mixing layer, its norm, the formula head, the token embedding, strength and detector, and the denoiser stay trainable. Losses unchanged |
| `teach` | The teacher acts on the gate, not on the scores | `modeling/bits.py` `tokens`: delete the score mixing (lines 60-62), so the 64 tokens and their strengths are always the predicted ones. After `detection` is computed: `gate = sigmoid(detection)`; in training `gate = teacher · true + (1 − teacher) · gate` with `true = batch["fingerprints"].gather(1, chosen.indices)`; `values = values · gate`. The detection BCE stays on the raw logit |
| `bias` | The gate is soft padding, not a value scale | `modeling/bits.py`: do not multiply `values`; return `logsigmoid(detection)` cast to `values.dtype` in place of the boolean bit padding. `modeling/encoder.py:138`: concatenate a float mask, 0 for kept spectrum tokens and −inf for padded ones, with that log-gate (the inner `spectrum` tokens keep their boolean mask). `modeling/tokens.py` `summary`: for a float mask use weights `padding.exp()`. `graph.py:266` is unchanged: `MultiheadAttention` adds a float `key_padding_mask` to the attention logits. Check one forward under bf16 autocast on CPU |

Why each:

- **`frozen`.** A removal. Bits do not improve in stage 3, and `ft-nomix` showed the graph loss and the bit readout
  pull on the same peak tokens. Frozen, the tokens and the kNN memory are stationary from step 0 and equal stage
  2's, so screens would predict stage 3 exactly. If it loses, stage 3 co-adaptation matters and screens miss it.
- **`teach`.** A replacement. Today the teacher changes which tokens exist (true bits at strength 1) and leaks the
  label into the detector's input for 2 epochs. Through the gate, the decoder starts from predicted tokens with the
  false ones closed, the regime the dose response rewards, and the detector trains on honest inputs from step 0.
- **`bias`.** A replacement. Keys are the scaled values, so a closed token's attention logit goes to 0, not to −∞:
  it stays in the softmax as a null token and in the summary mean. A log-gate bias makes gate 0 equal to padding,
  the condition that lifted found from 13.4% to 22.5% in the bit-token probe.

**Queue**, in order (`W` = `outputs/experiments/encoder-screen/clean-warm-start.pt`,
`T` = `outputs/training`, `E` = `outputs/experiments/encoder-screen`; expand before
appending):

```
ft-gate-h||--paths.decoder-weights W|
ft-free-h||--paths.decoder-weights W --trainer.detection-weight 0|
rv-ft-gate-h||--checkpoint T/ft-gate-h/fold-0/checkpoints/last.ckpt --validation.molecules 2048 --generation.validation-samples 32|scripts.adhoc.validate_checkpoint
rv-ft-free-h||--checkpoint T/ft-free-h/fold-0/checkpoints/last.ckpt --validation.molecules 2048 --generation.validation-samples 32|scripts.adhoc.validate_checkpoint
ft-frozen-h|E/frozen|--paths.decoder-weights W|
ft-teach-h|E/teach|--paths.decoder-weights W|
ft-bias-h|E/bias|--paths.decoder-weights W|
rv-ft-frozen-h|E/frozen|--checkpoint T/ft-frozen-h/fold-0/checkpoints/last.ckpt --validation.molecules 2048 --generation.validation-samples 32|scripts.adhoc.validate_checkpoint
```

About 6.5 h without the pool (5 fine-tunes at 45 min, 3 re-validations at 45-50 min), after `pre-sinkhorn` and its
screen end near 22:20; it ends before the runner's 10:24 deadline.

| # | Job | Question | Expected | Read and rule (final epoch, paired by molecule) |
|---|---|---|---|---|
| 1 | `ft-gate-h` | Reference for the night; the gate on a clean split | p̂ near .067 at 503 | Reference. Against `ft-clean-gate` it also shows what 1,361 fewer training structures cost |
| 2 | `ft-free-h` | Is the gain the detection supervision, or the detector's capacity? Same network, no BCE | p̂ near `ft-clean-warm`'s .056, gates open (true and false above .8) | The clean no-supervision baseline. If its p̂ matches job 1 within 1 standard error, the BCE is not the cause |
| 3-4 | `rv-ft-gate-h`, `rv-ft-free-h` | Adopt the gate? | Novel p̂ resolved to about ± .002 | 2,008 clean rows. Adopt the gate if p̂ is up by 2 standard errors and novel p̂ is not below −1; report found beside it |
| 5 | `ft-frozen-h` | Does stage 3 need to train the encoder? | p̂ level; bits equal to the stage-2 screen | Against job 1 at 503: reject at z ≤ −2; otherwise job 8 decides |
| 6 | `ft-teach-h` | Does teaching through the gate train a better gate and decoder? | Wider gate separation than job 1's .41; p̂ level or up | Against job 1 at 503: accept at z ≥ 3, reject at z ≤ −2, otherwise re-validate in the morning. Check token AUC of the gate against p |
| 7 | `ft-bias-h` | Is soft padding a better way to close a token than scaling it? | p̂ at or above job 1 with found recovered | Same rule as job 6 |
| 8 | `rv-ft-frozen-h` | Adopt the removal? | | Against job 3: adopt if p̂ and novel p̂ are within −1 standard error |

Watch at launch: `ft-free-h`'s `val/gate_false` should rise above job 1's by epoch 1; `ft-teach-h`'s training
detection loss should start near .06 (weighted), not .027, since the label no longer leaks; `ft-bias-h` must reach
job 1's validation graph loss (about .139) at epoch 0, or the mask is wrong.

### Beyond tonight

1. **Encoder scale under GeMS pretraining (a pretraining night).** The peak transformer has 3 layers of width 256,
   about 2.4M parameters, for 41.9M spectra, and thirteen objectives end within ± .002 of each other or below.
   Raise `PEAK_LAYERS` to 6: the token width, the decoder weights and stages 2 and 3 stay as they are. One `clean`
   pass (about 100 min [est.]) and its 2,048-molecule screen read it; win bar as for `clean`, novel true mass up 2
   standard errors against `encoder-screen-pre-clean`. Stage 1 is the largest clean gain measured so far (p̂
   +.0091 ± .0026).
2. **Neighbour-level detection.** The only measured source with headroom for separating tokens is which neighbour
   voted them: re-weighting the 32 fetched neighbours by true Tanimoto gives novel S precision +.055 and complete
   +.149, and 62% of the false mass sits on neighbour bits. Let the gate's detector attend over neighbour tokens
   (each neighbour's fingerprint restricted to the 64 chosen bits, plus its weight), trained by the detection BCE.
   It is `fpkey`'s question asked with a token-truth target in stage 3, where `teach` or `bias` would carry its
   decisions to the decoder.
3. **Evaluation power.** With the held-out split, the 45-atom cap, the pool and common random numbers, a
   re-validation costs about 8 min and can follow every fine-tune. Decisions that now sit at 1-2 standard errors on
   503 molecules, as the gate does, then close the same night.
