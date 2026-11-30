# Encoder roles screens: the overnight queue (2026-11-23 → 24)

Status: finished 2026-11-24. The encoder picked here fed the stopped [joint with DCA](joint-listfree-dca.md); the encoder used today is `clean-encoder-fold0-v2` of the [upstream rebuild](../../ongoing/upstream-rebuild.md). Analysis behind the runs: [encoder fingerprint losses](../../research/review/2026-11-23-encoder-fingerprint-losses.md).

## Where it stands (07:30)

- **Kept:** run 1 (detector removed; level on isomer RR and retrieval, about 1 point of true mass lost) and run 2
  (chain formula head; level overall, better above 500 Da, and stable where the Gaussian head collapses). Run 2's pick
  `encoder-screen-roles-formula-chain/cooldown/epoch-epoch=6/final.ckpt` is the current encoder candidate.
- **Closed:** run 3 (MIST set loss: worse everywhere), run 4 (formula-conditioned FiLM: true-mass gain is calibration
  only, retrieval worse), run 6 (listwise isomer score: +.007 ± .008 over its own bits). Their code and switches are
  removed.
- **Run 5 (list-free chain):** passes its rule. Reread with a width-64 beam (now the default `DECODE_BEAM`; .33 ms a
  molecule), paired against run 2's pick: head top-1 +.008 ± .005, head top-5 +.008 ± .003, rare-element +.015 ± .008 /
  +.012 ± .006, 500-700 Da +.039 / +.041; truth outside the beam 1.0% (width 8: 4.2%); >700 Da −.118 ± .071 on 25.
  Its isomer RR −.011 at the pick came from the picks: at matched averaging windows it is level (see weight averaging).
- **Found on the way:** the Gaussian formula head is unstable at constant rate (every such screen); training past the
  early stop trades timsTOF retrieval for isomer RR and true mass (run 6: 16 epochs against run 2's 6, retrieval 4.12
  against 3.94, isomer RR +.010, true mass +.016).
- **Next (morning):** port the chain head to inference, joint and kernel (`predict_formula` users: inference
  pipeline, ranking features, joint, kernel), then a joint run on run 2's pick.

Encoder-only roles screens from `pre-512-gems-3p-cool`, run by `outputs/training/logs/encoder-screen-chain.py`:
`--validation.subset encoder --validation.molecules 100000 --trainer.encoder-only --trainer.learning-rate 0.0002
--trainer.epochs 16`; stop when the deciding read, formula top-5 and retrieval are two reads below their best and bit
recall is flat within .002; cooldowns of a tenth of an epoch from the best two epochs; pick the best of epochs and
cooldowns; reads paired by structure (per-structure means). Epoch cap 40, resumed by 20 more when the cap is reached still improving (user, 2026-11-23). Order and specs from the Encoder session (user-agreed).

| # | Run | Change | Control | Deciding read | Status |
|---|-----|--------|---------|---------------|--------|
| 1 | `encoder-screen-roles-nodetector` | detector, `refined`/`grouped` bit paths removed; head-only formula reads added | `encoder-screen-roles-2e-4` cooled e7, reread on its own detector code with the new reads (`reread-e7-cooled-detector`) | formula top-1 | done 00:26: stop rule at e13; pick e10 + cooldown (formula top-1 .8975). Paired against the control (2,148 structures): isomer RR .000 ± .005, formula top-1 +.006 ± .005, top-4 NLL −.033 ± .022, bit recall −.003 ± .002, rare recall −.014 ± .002, true mass −.010 ± .001 (calibrated −.005 ± .002), timsTOF retrieval 3.956 against 3.954. Kept: a removal level on isomer RR and retrieval |
| 2 | `encoder-screen-roles-formula-chain` | `--model.formula-head chain`: autoregressive I, Br, Cl, S, P, F, N, O counts cross-attending peak tokens, masked by the enumerated list | run 1 | head-only formula top-1 | done 01:25: stop rule at e9; pick e6 + cooldown (head top-1 .8925). Paired against run 1's pick: head top-1 −.002 ± .005 overall, 500-700 Da +.070 ± .036 (111), >700 Da +.059 ± .065 (25), 400-500 Da −.031 ± .018 (370), rare-element +.001 ± .009; head top-5 −.009 ± .004; top-4 NLL +.025 ± .025; isomer RR +.002 ± .005; true mass −.008 ± .001 (calibrated −.002 ± .001); rare recall −.006 ± .002; timsTOF retrieval 3.937 against 3.956. No collapse (run 1's Gaussian head fell to .698 at e4). Kept: meets the bar (level overall, better above 500 Da); porting it to inference, joint and kernel is open |
| 3 | `encoder-screen-roles-bit-setloss` | per-bit BCE → MIST set loss (cosine + .1 soft Tanimoto) on final logits, calibrated reads | run 1 | novel isomer RR (read-fold lists) | done 02:13, closed: stop rule at e8; pick e6 (cooldowns lower). Paired against run 1's pick: isomer RR −.017 ± .006, bit recall −.015 ± .002, rare recall −.027 ± .003, true mass −.019 ± .001 (calibrated −.015 ± .002), head formula top-1 −.147 ± .008, timsTOF retrieval 4.09 against 3.96. The set loss is about 15× BCE's size and the Gaussian formula head never settled. `fingerprint_loss` removed |
| 4 | `encoder-screen-roles-formula-conditioned-bits` | FiLM on per-peak tokens from run 2's detached chain posterior features | run 2 | novel isomer RR or true mass | done 05:36, closed: stop rule at e11; pick e8 (cooldowns lower). Paired against run 2's pick: isomer RR −.003 ± .005, true mass +.016 ± .001 but calibrated +.001 ± .001 (the gain is calibration, mass ratio +.008), rare recall +.010 ± .002, head formula top-1 −.011 ± .005, timsTOF retrieval 4.008 against 3.937. Fails the rule (retrieval lower). FiLM code and `formula_film` removed |
| 5 | `encoder-screen-roles-formula-chain-listfree` | chain masks from mass arithmetic, carbon step, H fixed by mass; no enumeration | run 2 | level with run 2 | done 08:20: stop rule at e11; pick e7 + cooldown (head top-1 .9001). Paired against run 2's pick: head top-1 +.007 ± .005 (400-500 Da +.038 ± .016, 500-700 +.030 ± .028, >700 −.118 ± .071 on 25, rare-element +.013 ± .008), head top-5 +.001 ± .003, top-4 NLL −.024 ± .020; isomer RR −.011 ± .005; true mass +.004 ± .001; timsTOF retrieval 3.951 against 3.937; truth outside the width-8 beam 4.2% (list 0.1%), decode .12 ms a molecule. Passes its rule (a removal level with run 2); the isomer-RR loss is open. First attempt OOM-killed (per-worker widened candidate caches); masks moved to the GPU (`prefix_masks`, identical to the CPU masks) |
| 6 | `encoder-screen-roles-chain-isomer-score` (on run 2's chain head) | listwise isomer score (researcher's top pick): zero-initialised evidence head on the pooled peak features, score 20·cos(p.detach(), c) + ⟨c, g⟩/√|c|, truth-first listwise loss over the training-role lists `outputs/experiments/isomer-score-lists/training`, weight .05; bits untouched | run 2 | `isomer_score_rr` against the control's `isomer_rr` | done 07:15, closed: stopped by hand at e16 (isomer_score_rr crept at noise level, .415-.425 since e3, while timsTOF retrieval worsened five epochs in a row); pick e16. Paired against run 2's pick: score .444 against .427 (+.017 ± .008), but its own plain isomer RR is .437 (+.010 ± .006), so the score adds +.007 ± .008 over its own bits; true mass +.016 ± .001, formula head top-1 −.009 ± .005, timsTOF retrieval 4.12 against 3.94. The gain is mostly the longer training (16 epochs against 6 + cooldown), which trades retrieval for isomer RR and true mass. Score code and switches removed |

Reads added to every encoder validation (`lightning.py`): `isomer_rr` (cosine of the predicted probabilities against
the `outputs/experiments/mist-read-fold` same-formula lists, `paths.isomer_lists`), `formula_nll4` and `formula_p1`
(head-only top-4 posterior), `calibrated_*` (scale and offset fitted on even rows, read on odd rows) and, for the
list-free head, `decode_seconds`. Runner: `outputs/training/logs/encoder-queue-runner.py` over
`encoder-queue-steps.json`.

Run 5's masks come from the enumerated list, which applies the same rules (limits, RDBE, mass window) as the arithmetic
feasibility of the spec, so the accuracy read is the same; the pipeline removal is the beam decode.

Then autonomous work until 10:00: fingerprint losses from the researcher's report
(`docs/research/review/2026-11-23-encoder-fingerprint-losses.md`), bits attending each other, own ideas.

Note: `bit_candidates`, `detector_layers` and `bit_queries` left `ModelConfig`, so `config.yaml` files of older runs no
longer load.

## Formula-loss instability (2026-11-24 02:50, queue paused at the user's request, then resumed)

- **Cause:** the Gaussian formula head (per-element mean and learned variance). As the variance shrinks, a one-atom
  miss gives a huge gradient through the shared trunk. Per-epoch train/formula: the current encoder (with detector)
  bumped at e4 (.0022, max .014) and e8; run 1 burst at e4-e5 (.0034/.0050, max .034) and its validation formula top-1
  fell to .698 at e4; run 3 never settled (set loss also about 15× BCE's size).
- **History:** every constant-rate roles screen with the Gaussian head shows it; the older screens ran ≤2 epochs, too short
  to show it. `encoder-screen-roles` (4e-4) fell .174 at e4 (.807 → .639), which is why the current encoder runs at 2e-4;
  `encoder-screen-roles-2e-4` lost .031 by e8; run 1 −.171 at e4; run 3 −.04 to −.12 over e3-e8; run 2 (chain) none.
- **Fix:** the chain head (run 2): train/formula falls every epoch and validation formula top-1 never collapsed (.830 →
  .892). Every remaining run uses it; run 6 moved onto it with run 2 as control. The production encoder (joint, kernel)
  still uses the Gaussian head and has the same bursts; porting the chain head there is open.
- **Speed (run 4):** four causes, fixed in turn. (1) The collate's candidate keys (1.9 s a batch) were vectorized from
  precomputed tables (.26 s). (2) Matmuls in the collate oversubscribed BLAS threads in the loader workers; they became
  mass lookups. (3) The run still slowed every epoch (10 → 5 it/s, main thread at 100%, GPU idle): the size-grouped
  sampler makes heavy batches with up to 16.8M candidate rows, built on CPU, pinned and copied each step. Candidates are
  now generated on the GPU from cached tables (`formula_chain.candidate_keys`; identical sets; 33 ms for 11M rows), and
  the posterior beam runs outside the compiled loss. (4) The CUDA cache is emptied after each validation. Profile after
  the fixes: 9-12 it/s in the first epoch, memory flat at 3.3 GB allocated.

## Weight averaging along the constant-rate runs (08:45-09:15)

`scripts/adhoc/average_encoder.py` (uniform average of epoch checkpoints, optimizer state from the last one) read by
`validate_encoder.py`; paired against run 2's pick (e6 + cooldown, timsTOF retrieval 3.937):

| Checkpoint | head top-1 | head top-5 | top-4 NLL | calibrated true mass | rare recall | isomer RR | timsTOF |
|---|---|---|---|---|---|---|---|
| run 2, average e3-7 | +.007 | +.004 | −.037 | +.003 | +.005 | −.010 ± .003 | 3.972 |
| run 2, average e4-9 | +.007 | +.006 | −.039 | +.006 | +.011 | −.003 ± .003 | 3.986 |
| run 5, average e4-8 | +.007 | +.012 | −.071 | +.005 | +.011 | −.013 ± .005 | 3.976 |
| run 5, average e5-11 | +.015 ± .004 | +.011 ± .003 | −.086 | +.009 | +.019 | −.004 ± .005 | 4.034 |
| run 5, average e5-11 + cooldown | +.010 | +.009 | −.062 | +.007 | +.015 | −.005 | 4.052 |
| run 6, average e8-16 | +.001 | +.005 | −.046 | +.006 | +.021 | +.010 ± .005 | 4.128 |

- Averaging lifts formula, true mass and rare recall well beyond their errors but always costs timsTOF retrieval
  (+.035 to +.19); the later the window, the larger both. A cooldown from the average does not win retrieval back.
- At matched windows the list-free chain is level with the enumerated chain on isomer RR (e5-11 against e4-9: −.001 ±
  .005; e4-8 against e3-7: −.003 ± .005) and ahead on head top-5 (+.005, +.008) and rare recall (+.008, +.006): run 5's
  −.011 at the pick came from the picks, not the head. The list-free chain can replace the enumerated one.
- Open for the morning: whether timsTOF retrieval or formula/true mass matters more downstream (the joint decides on
  novel p̂, p̂ and true mass); run 5's e5-11 average is the strongest formula and bit checkpoint
  (`encoder-screen-roles-formula-chain-listfree/averages/e5-11.ckpt`), run 2's pick the best on retrieval.
