# GLACIER fine-tune on the role table

The GLACIER that feeds ranker training: refit on the role table's training role (fold 0 now, five folds later), its
length measured with the [training-length recipe](../length-recipe.md#recipe), then iterated (user, 2026-11-23).
Status: picked model below; iteration stopped (user, 2026-11-23 16:00) with no arm beating the pick ([arms](#iteration-arms)). Speed work on this code is in the
[optimization reference](../../engineering/optimization-reference.md#glacier-training-3090-2026-11-23).

## Data

- `scripts/adhoc/finetune_glacier.py` from the released weights (`glacier-msg`, not the shipped fine-tune, which saw
  73% of the fold-0 hold-out), the role table's training rows with a test adduct: 1.53M rows, 212,884 structures,
  all ten test adducts and every instrument; at most 4 spectra a structure × adduct × 10 eV band a pass (1.33M rows,
  10,358 steps of 128).
- No training row shares a structure, metric key or raw InChIKey first block with the hold-out (checked 2026-11-23).
- The released weights trained on MassSpecGym's training fold, which holds 4,533 fold-0 structures: the read leaves
  them out, and the next ranker masks or reads them apart ([fold-0 forward leak](one-model-ranker/fold0-forward-leak.md)).
- COCONUT is 30% of the training rows (22% after the cap) but 9% of the distinct structures (about 19k): RIKEN,
  GNPS and MoNA hold many spectra a structure, `enveda-180` (656k rows) is synthetic.

## Deciding read

`enveda_casmi.glacier.list_read` (in-process at every checkpoint; `scripts/adhoc/read_glacier_lists.py` for any
checkpoint) reads what the ranker gets. For each truth of the fold-0 hold-out outside MassSpecGym with its class-2
list, the truth and the list's 24 highest-Bernoulli other candidates are predicted as the store does (each of the
molecule's conditions at 20 and 40 eV, the 16 strongest peaks of each) and scored by entropy similarity to the
condition-merged query peaks; the metric is the truth's reciprocal rank.

- **Novel COCONUT truths decide** (1,688 molecules): the board's hidden class 2 is novel and mostly COCONUT, and MIST
  and the joint decide on novel molecules. Beside it: all COCONUT (4,292), COCONUT timsTOF (134), other novel (706),
  other (1,000 sampled). Paired differences on the deciding slice resolve about ±.006.
- Per-molecule rows of every read are kept (`reads/<checkpoint>.parquet`), so arms are compared paired.
- The old `read_glacier_finetune.py` read cannot decide (old-split `validation-300`, 18 [M-H]- and 26 [M+Na]+
  molecules).
- Released weights: novel COCONUT .412, all COCONUT .374, other .457 (chance about .15).

## Length run and pick

`outputs/training/logs/glacier-roles-chain.py`, output `outputs/experiments/forward-models/glacier-roles`, started
2026-11-23 11:28 (a first launch at batch 32, 10:39, was stopped after 20 minutes for the speed work): batch 128,
1e-4 constant after a 1,000-step linear warm-up, a full checkpoint and read every half pass, stop after two reads in a
row below the best, at most 10 passes (user). Cooldowns (user): a tenth of a pass from the best two, a quarter and a
half pass from the best. Pick (user): the best branch; a tie within 2 paired standard errors on the deciding slice is
broken by all COCONUT, then the other slices, not by length.

| Model | Novel COCONUT ↑ | All COCONUT ↑ | COCONUT timsTOF ↑ | Other novel ↑ | Other ↑ |
|---|---|---|---|---|---|
| Released (step 0) | .412 | .374 | .528 | .471 | .457 |
| Constant 0.5 pass | .492 | .485 | .618 | .554 | .537 |
| Constant 1.0 | .497 | .496 | .613 | .577 | .564 |
| Constant 1.5 | .478 | .483 | .604 | .583 | .570 |
| Constant 2.0 (stop rule) | .486 | .492 | .644 | .594 | .578 |
| Constant 2.5 (resume, user: check whether pass 2 was coming back) | .497 | .499 | .573 | .599 | .593 |
| 1.0 + 0.1 cooldown | .481 | .491 | .621 | .585 | .576 |
| 1.0 + 0.25 cooldown | .484 | — | — | — | — |
| 0.5 + 0.1 cooldown | .496 | .485 | .620 | .576 | .557 |
| **1.0 + 0.5 cooldown (picked)** | **.497** | .497 | .633 | .598 | .584 |

- **Picked:** `glacier-roles/cooldown/step-10358-0.5/checkpoints/final.ckpt` (`glacier-roles/pick.json`). Against
  0.5 + 0.1 (the length rule's choice): novel COCONUT +.001 ± .006 (tie), all COCONUT +.013 ± .004, other novel
  +.022 ± .011, other +.027 ± .009. The 2.5-pass constant read ties it on every slice (novel COCONUT −.000 ± .006,
  other +.008 ± .010).
- **Against the shipped GLACIER** (`glacier-finetune-all-adducts-tail`), paired on the molecules it never trained on
  (its `held_out.parquet`): novel COCONUT .517 against .494 (+.024 ± .011, 605 molecules), all COCONUT +.010 ± .007
  (1,569); released .418. On all molecules the shipped model reads higher (novel COCONUT .508 against .497): its leak.

## Natural products plateau at pass 1

Paired against pass 1, the direction checked on two random halves: novel COCONUT 1.5 passes −.019 ± .006, 2.0
−.011 ± .006, 1.0 + 0.1 cooldown −.017 ± .005 (both halves down each time); all COCONUT flat; non-COCONUT rising
(+.014 ± .010 at 2.0). No list holds a stereoisomer twin of its truth, so ties do not explain it. Later passes and
short cooldowns fit the synthetic training chemistry; natural products stop gaining at about one pass
([backlog](../../backlog/untried-ideas.md)).

## Iteration arms

User (2026-11-23): keep iterating on the GLACIER fine-tune, autonomously; training arms run one pass at the constant
rate (reads at 0.5 and 1.0), paired against constant pass 1 on the deciding slice; only a winner gets cooldowns and a
longer run.

| Arm | Novel COCONUT − pass 1 ↑ | All COCONUT ↑ | Other ↑ | Verdict |
|---|---|---|---|---|
| Average of the five constant checkpoints (`scripts/adhoc/average_glacier.py`) | .493 (pick .497) | .500 | .579 | no |
| Average of passes 1.0-2.5 | .489 | .495 | .586 | no |
| Released ↔ pass 1 at .5 (WiSE-FT) | .443 | .428 | .502 | no |
| Released ↔ pass 1 at .75 | .474 | .469 | .542 | no |
| Released ↔ pass 2 at .5 | .455 | .427 | .512 | no |
| At most 9 rows a structure a pass (`--per-structure 9`; natural products 14.9 rows a structure a pass against 5.4, 90th percentile 44; with the cap 5.8 against 4.8) | −.024 ± .007 | −.020 ± .004 | +.002 ± .010 | no: the repeated natural-product rows are signal |
| No per-group cap (`--per-group 100000`; natural-product rows 290k to 457k a pass, the rest about unchanged; 11,920 steps) | −.018 ± .007 | −.010 ± .004 | −.000 ± .010 | no, or noise (below) |
| Constant 2e-4 (the cooldowns lowered novel COCONUT: 1.0 + 0.1 .481); same batch plan as the baseline, so only the rate differs | −.005 ± .007 (0.5 pass −.006 ± .007) | −.002 ± .004 | +.009 ± .010 | no: level |
| Graph encoder kept at the released weights (`--frozen '["root_module"]'`, 6.7M of 10.7M weights trained); baseline batch plan | .441 at 0.5 pass against .492 for the baseline there (stopped at 0.5) | .435 against .485 | .487 against .537 | no: fine-tuning the graph encoder is where most of the gain is |

- **Training noise is unmeasured.** Fewer and more natural-product rows both lose about .02 on novel COCONUT against
  the baseline's pass 1, which points to run-to-run noise of that size (the batch plan changes with every arm; the ±
  above is molecule sampling only). One pass against one baseline cannot resolve smaller changes. A seed-only rerun
  would measure it, but variance-only reruns are not run without the user. The read now samples its molecules with a
  constant seed (`READ_SEED`), so a different training seed keeps the read paired.
- Pulling toward the released weights only undoes the fine-tune, so decay toward them (`--released-decay`, in the
  script, default off) is not run.
- Outputs: `outputs/experiments/forward-models/glacier-averages`, `glacier-arm-cap9`, `glacier-arm-uncapped`; queue
  log `outputs/training/logs/glacier-iterate.log`.

A research pass for further arms was started (15:35) and stopped with the iteration; no report was written.

## Store and kernel

**Predates the 2026-11-24 fixes.** These fold-0 reads were taken on packs, lists and adduct priors built before the
[class-3, adduct and read fixes](one-model-ranker/implementation.md#class-3-fingerprint-ranks-2026-11-24), so their local numbers may be
inflated; board scores are unaffected.

- **MassSpecGym leak, measured 2026-11-23** (`read_glacier_lists.py --world 1 [--massspecgym]`, picked GLACIER, class-1
  lists; MassSpecGym molecules have no class-2 or class-3 lists): on novel COCONUT truths GLACIER ranks the
  MassSpecGym ones .560 against .423 (+.137 ± .014), while the encoder's fingerprint, which never saw MassSpecGym,
  ranks both groups alike (.326 against .325); no extra advantage elsewhere (COCONUT not novel +.013 ± .013, others
  +.012 to +.018). So the ranker masks GLACIER on MassSpecGym class-1 lists (`--mask-seen-forward`, now keyed on
  `massspecgym_train`): nothing natural-product is lost in classes 2 and 3, and a missing block never occurs at
  inference.
- **Stores** (`outputs/training/logs/glacier-roles-stores.sh`, 16:15-18:19): `stores/glacier-roles` at batch 128 for the
  fold-0 hold-out (9,514,810 pairs, 2 h 0 min, GPU about 91% busy at 348 W) and Multiplex (375,267 pairs, 323,334 new) sets; the shipped GLACIER's arrays moved to `predicted-shipped-glacier/`. Then
  `fold0-glacier-roles-drop5-e4` (`fold0-full-e4`'s recipe plus the mask and, user 16:25, GLACIER hidden at random on 5% of
  the other training lists, `--forward-drop 0.05`, so a missing block does not mark MassSpecGym molecules;
  `outputs/training/logs/ranker-glacier-roles-chain.sh`),
  read against `fold0-full-e4` on all lists, on molecules the old GLACIER never trained on, and outside MassSpecGym.

- **Ranker result** (`fold0-glacier-roles-drop5-e4`, fit 18:21-18:36, 7.2% of training lists masked as MassSpecGym;
  reads in `one-model-ranker/runs/fold0-glacier-roles-drop5-e4/read-{all,clean,outside-massspecgym}.json`), paired
  against `fold0-full-e4` (old leaky GLACIER), points: all lists board-like −.9 ± .1 (class 2 novel undocumented
  −1.8 ± .2); molecules the old GLACIER never trained on (the fair comparison) board-like −.6 ± .4, class 2 novel
  undocumented −.7 ± .8, class 1 without an exact copy −2.1 ± .5, timsTOF −.8 ± .6. The all-lists read favours the old
  ranker by construction (its GLACIER saw 73% of the truths); the clean read is level on class 2 and below on class 1.
  Two changes at once (new GLACIER, mask plus 5% drop), so the class-1 loss is not attributed. The board decides
  whether removing the leak pays (sub 46 lost .032 to a forward-model leak that read as a local gain).
- **Ablation without the mask** (`fold0-glacier-roles-e4`, the new GLACIER only, 18:41-18:59), against `fold0-full-e4`:
  clean molecules board-like +.2 ± .3, class 1 without an exact copy +.9 ± .4, class 2 novel undocumented +.0 ± .7;
  all lists −.6 ± .1 (class 2 −1.4 ± .2, the old GLACIER's leak). So the new GLACIER is level where the comparison is
  fair, and the MassSpecGym mask plus the 5% drop cost about 3 points on class 1 (clean −2.1 against +.9): the
  ranker keeps no mask. **Corrected 19:05:** half of the clean read-fold molecules (1,631 of 3,161) are in
  MassSpecGym, where both GLACIERs memorised the class-1 truths. On truly clean molecules (unseen by the old GLACIER
  and outside MassSpecGym; 882 molecules, `read-truly-clean.json`) against `fold0-full-e4`: masked board-like
  −.3 ± .4 (class 1 −.1 ± .7), unmasked +.3 ± .4 (class 1 +1.2 ± .7), class 2 as before: the mask's class-1 loss was
  the leak's gain on MassSpecGym molecules. Tied there, the masked recipe is kept (it does not learn to trust a
  memorised signal); its length is measured as `fold0-glacier-roles-masked-constant`, whose per-epoch board-like read
  excludes MassSpecGym molecules.
- Prediction batch size changes the output through padding (against batch 64: 128 mean spectrum cosine .9996, 256
  .9995); a molecule's batch-mates differ between store and kernel at any batch size, so the store uses 128 (fastest)
  and the kernel matches it when this GLACIER ships
  ([reference](../../engineering/optimization-reference.md#glacier-prediction-and-stores)).
- Rankers trained on stores built with the old GLACIER code ship with the committed `glacier/` code (Submission's
  `build.sh` default); rankers on this GLACIER's stores use the new code (`GLACIER_CODE=live`).

## Fold-0 rebuild recipe and reads (2026-11-29)

The GLACIER of the [upstream rebuild](upstream-rebuild-reads.md) (recipe per fold there), retrained on the
role table's fold 0 after the 2026-11-29 board losses. Code changes are in `scripts/adhoc/finetune_glacier.py`,
`scripts/adhoc/build_glacier_magma_cache.py` and `src/enveda_casmi/evaluation/glacier_ood.py`, all reviewed:

- **Exclusions:** the role table's fold hold-out is the only one; `--exclude-keys` is removed from both scripts.
- **Missing energies:** rows without an energy stay in the intensity loss and are masked out of the fragment loss.
- **Multiplex:** the fold's isomer-free Multiplex rows with a test adduct are added (45,285 rows, 14,102 structures on
  fold 0, instrument `Unknown`, intensity loss only).
- **Fragment modules:** `fragment_decoder`, `frag_card_mapper` and `formula_mapper` get their own AdamW group at
  `--fragment-learning-rate`. Both that rate and the 0.1 loss weight decay by ms-pred's 0.9^((step − 2500) // 2500).
- **MAGMa cache:** rebuilt without the bench exclusion as `forward-models/magma-cache-all` (rule 2: 1,870,732 spectra
  over 265,382 structures).
- **Reads:** on the `roles` pack and `e180-replay-roles`; the stop rule decides on the regular `ood/glacier_score` (18 of
  314 ext-NP read molecules are now fold-0 training structures, about .02 of its weight) and strict is reported beside it,
  because strict rests on 84 reframe molecules carrying 45% of its weight.
- **Smoke run:** fold-0 hold-out overlap 0, 1,570,987 training rows over 225,938 structures, 9.5 it/s (about 75 min a
  pass).

Reference reads on the `roles` pack (`forward-models/reads-roles-pack/`):

| GLACIER | score ↑ | strict ↑ | reframe ↑ | ext NP ↑ | negative ↑ |
|---|---|---|---|---|---|
| released | .494 | .484 | .521 | .499 | .337 |
| glacier-roles | .572 | .562 | .575 | .573 | .543 |
| glacier-v14 | .581 | .553 | .580 | .583 | .577 |

glacier-v14 trained on 253 of the 337 reframe molecules (75%) and 55 of the 314 ext-NP molecules (18%), so its regular
score is inflated: the regular score compares fold-0 runs with each other and with glacier-roles, and any comparison with
v14 uses strict.

### Arms and winner (`finetune_glacier.py --fold 0 --magma-cache forward-models/magma-cache-all`)

- **Learning-rate arms** (one pass each, fragment-module LR 1e-4 and 3e-4, `logs/glacier-all-arms.sh`; done 16:03),
  compared after a 0.5-pass cooldown from each arm's pass-1.0 checkpoint, since at pass 1.0 the fragment rate has decayed
  only to .206 of its start. After the cooldowns (score / strict): 1e-4 .583 / .565, 3e-4 .580 / .559; **1e-4 wins** (at 1
  pass: .577 / .556 against .554 / .549).
- **Winner:** the 1e-4 arm resumed from 1 pass; the stop rule fired at 2.0 passes (reads 1.0 .577, 1.5 .570, 2.0 .576);
  0.5-pass cooldowns: 1.0 → .583 / .565 strict, 2.0 → .587 / .562 (reframe .583, ext NP .581, e180 .605, negative .593).
  Done 17:44; **pick 2.0 + cooldown** (user), `forward-models/glacier-fold0-all-winner.json`; P = 2.0 for folds 1–4.
- **Fixed-code retrain (2026-11-30):** `glacier-fold0-fixed`, the same recipe on the bug-fix batch's `merge` branch
  (fixes #1, #3, #7, #14 of the [bug-fix batch](../../research/review/2026-11-29-code-audit/fix-status-2026-11-30.md)),
  trained on the gcloud L4 VM; its reads are not comparable with the ones above. Shipped as sub 82 (.417, −.008 against
  sub 79); folds 1-4 then ran the fixed recipe at 1.0 pass + 0.5-pass cooldown as `glacier-fold{1..4}-fixed`
  ([upstream rebuild](upstream-rebuild-reads.md#fixed-glacier-and-folds-1-4-2026-11-30-to-12-01)).

## Fold-0 sqrt retrain (2026-12-02, no-go)

`forward-models/glacier-fold0-sqrt` (script `outputs/training/logs/glacier-fold0-sqrt.sh`): the fixed fold recipe
(released `glacier-msg`, `--magma-cache magma-cache-all`, fragment learning rate 1e-4, 1.0 pass, then a 0.5-pass
cooldown) with square-rooted targets and a training-only enveda-180 instrument token. Trained 14:02-14:52, cooldown to
15:08; checkpoint `cooldown/step-42281-0.5/checkpoints/final.ckpt`, export `export/glacier.pt`. The sqrt-target and
token code was reverted (never committed), so this five-column checkpoint no longer loads on the live tree. Go bar for
folds 1-4: at 100 peaks, strict above .588 (the post-hoc sqrt read of `glacier-fold0-fixed`) with e180 timsTOF not
below .609.

Gate reads (`forward-models/reads-sqrt-gate`), glacier score / strict / reframe timsTOF / ext NP / e180 timsTOF ↑:

| Read | Score | Strict | reframe | ext NP | e180 |
|---|---|---|---|---|---|
| `glacier-fold0-fixed`, 16 peaks at 20, 40 eV (the store then) | .586 | .566 | .577 | .592 | .596 |
| new, 16 peaks at 20, 40 eV | .590 | .567 | .593 | .574 | .610 |
| `glacier-fold0-fixed`, 100 peaks at 20, 40, 60 eV | .599 | .580 | .589 | .606 | .609 |
| the same, post-hoc sqrt (the bar) | .604 | .588 | .599 | .615 | .593 |
| new, 100 peaks at 20, 40, 60 eV | .598 | .588 | .598 | .589 | .617 |
| new, the same squared back | .589 | .585 | .586 | .572 | .625 |

Truth against the best same-formula rival on fold-0 inner-fold-0 undocumented class 2 (`diag_np_part34.py`,
entropy preference at 100 peaks unless noted); the new model's native output is sqrt-space, so it compares with the
old model's post-hoc sqrt column:

| Slice | Old native | Old post-hoc sqrt | New native | New squared |
|---|---|---|---|---|
| COCONUT, ranker wrong (n=52) | 61.5% | 73.1% | 65.4% | 71.2% |
| COCONUT, all (n=104) | 71.2% | 74.0% | 69.2% | 74.0% |
| enveda-180 (n=26) | 57.7% | 53.8% | 57.7% | 57.7% |
| COCONUT ranker wrong, 16 peaks at 20, 40 eV | 57.7% | | 67.3% | |
| COCONUT ranker right, 16 peaks at 20, 40 eV | 80.8% | | 71.2% | |

- The enveda-180 column of the atom encoder moved away from QTOF's (cosine .76 after training; QTOF's own column moved
  .91 from the released one), but on reframe timsTOF (n=29) scoring as Orbitrap still beats QTOF (entropy .512 against
  .546 before, .503 against .530 now); on fold-0 COCONUT QTOF lists (n=29) the preference fell from 69.0% to 51.7%.
- Untargeted checks held: breakpoint recall .646 against .646 on COCONUT; [M+Na]+ preference rose (52.9% to 76.5%),
  [M-H]- fell (66.7% to 50.0%), all small slices.
- **Verdict:** sqrt training does not beat reading the old model in sqrt space, strict only ties the bar (.588), and
  the token did not remove the QTOF penalty; folds 1-4 were not trained
  ([postmortem](../../research/encoder/forward-models/assessment.md#fold-0-sqrt-retrain-why-it-did-not-help-2026-12-02)).
- The ranker already square-roots stored heights (`crossencoder/model.py` `height_in(height.sqrt())`), so the
  post-hoc sqrt gain is largely in place; the stores lacked budget: 100 peaks at 20, 40 and 60 eV read +.014 strict
  over 16 at 20 and 40 eV on the same GLACIER. That became the
  [wide store and wide match](one-model-ranker/clean-ranker-line.md#wide-glacier-store-and-wide-match-statistics).
