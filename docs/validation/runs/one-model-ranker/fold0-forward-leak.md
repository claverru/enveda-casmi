# Forward-model leak on fold 0 (2026-11-23)

Why the forward-model arms of the [fold-0 arms](fold0-arms.md) read high locally and fell on the board, the clean-molecule
re-read, and the fit options that remove forward models or mask seen truths.

**Predates the 2026-11-24 fixes.** These fold-0 reads were taken on packs, lists and adduct priors built before the
[class-3, adduct and read fixes](implementation.md#class-3-fingerprint-ranks-2026-11-24), so their local numbers may be
inflated; board scores are unaffected.

## Forward-model leak on fold 0 (2026-11-23 08:15)

Sub 46 (`fold0-iceberg-e4`) scored public .410, −.032 against sub 41 (.442), after a fold-0 read of +.7. Cause found
on CPU: the GLACIER and ICEBERG fine-tunes trained on the old split's fold-0 training rows. 47,235 of the 64,373
fold-0 hold-out molecules (73.4%) have their structure in the ICEBERG generator's training rows; the clean ones are the
21,377-structure GLACIER held-out record (`forward-models/glacier-finetune-all-adducts-tail/held_out.parquet`): 3,161
molecules in inner fold 0. Forward-model peaks of seen truths fit better than those of unseen molecules, so the ranker
learns to over-trust them and the all-molecule fold-0 read overstates every forward-model arm.

Read on clean inner-fold-0 molecules only (paired against `fold0-full-e4`, 2,735 board-like lists):

| Arm | Board-like ↑ | Class 1 novel ↑ | Class 2 novel undocumented ↑ |
|---|---|---|---|
| `fold0-iceberg-e4` | +.1 ± .3 | +1.0 ± .4 | +.1 ± .7 |
| `fold0-iceberg-reference-e4` | +.9 ± .4 | +4.0 ± .7 | +.5 ± .8 |
| `fold0-iceberg-priors-e4` | +.8 ± .4 | +.2 ± .4 | +2.4 ± .9 |
| `fold0-iceberg-reference-priors-e4` | +1.4 ± .4 | +3.8 ± .7 | +1.0 ± .9 |

ICEBERG's gain is the leak; reference peaks and priors survive it. `fold0-noforward-priors-e4` (no GLACIER or ICEBERG peaks, `--exclude '["predicted"]'`, priors kept; fit 09:02-09:07) against `fold0-full-e4`: all lists board-like −6.3 ± .2, clean lists −3.9 ± .5 (class 2 novel undocumented −8.2 ± 1.3): GLACIER's value is mostly real; the leak inflates it from about 3.9 to 6.3 points. Reference peaks as built lose at inference (class-2 lists never show the truth with a measured block, so the ranker learns a measured block means a decoy; the kernel's exact copies show one: visible .811, .910 with the truths' blocks blanked; Submission's replay, `outputs/kaggle/ranker-roles/replay-visible/`), so the reference arms need that training fix before they ship. From now on, decide forward-model arms on clean
molecules (or after refitting GLACIER and ICEBERG on the role table's training role). `fold0-reference-priors-e4`
(reference peaks plus priors, GLACIER only, no ICEBERG; fit 08:14-08:31) reads, against `fold0-full-e4`: all fold-0 lists board-like +3.0 ± .1 (class 1 +12.4, class 2 novel undocumented +.5, class 3 +.3); clean lists +1.1 ± .3 (exact copy +13.2 ± 3.7, class 2 novel undocumented +1.1 ± .7), within noise of the ICEBERG combination's +1.4 ± .4 clean. It is the no-ICEBERG candidate for the next slot. `fold0-reference-priors-match-e4` (plus `--reference-match`, the best and mean peak-match cosine to the candidate's measured reference blocks; fit 08:34-08:52) against it: all lists board-like +.5 (class 2 novel undocumented +1.0, exact copy −.4); clean lists +.3 ± .3 (class 2 +.7 ± .5, exact copy −1.8 ± 1.9), within noise. Kept marginally by the rule; it did not move the exact copies it targeted.
- **Board (2026-11-23):** sub 46 (`fold0-iceberg-e4`) .410; sub 47 (`fold0-iceberg-ref-priors-e4`) visible .809 against 41's .822, public .402 (−.040 against sub 41), consistent with the reference-peaks mismatch below; sub 48 (`fold0-full-e4` plus sub 36's inference-only ICEBERG rule 6, share .5) public .429 (−.013), so the old stack's inference-only ICEBERG blend does not carry over to the one-model ranker. Sub 49 (`fold0-full-e4` plus the champion's ICEBERG step as shipped, `casmi-inference-ranker-fold0-full-e4-champion`) public .431 (−.011); its code snapshot carried the live tree's GLACIER edits (bf16 slot decoder, GPU packing; [GLACIER fine-tune](../glacier-finetune.md)), which moved 14 of 400 visible rank 1s, so the result mixes the ICEBERG step with a GLACIER code mismatch. Rankers trained on old-code stores ship with the committed GLACIER code. The visible drop with reference peaks points to a kernel-side mismatch in reference peaks or priors; the Submission session replays the GLACIER-only `fold0-reference-priors-e4` locally on visible to find it (09:00). The board drop beyond
the clean read's 0 may also hold a kernel-side ICEBERG difference on hidden; not checked.
- **Champion ICEBERG step read offline (2026-11-23, Research):** sub 49's step
  ([spec](../../../research/review/2026-11-23-ranker-champion-iceberg.md)) applied to `fold0-full-e4` on the clean inner-fold-0
  lists with best spectral score under .90 (3,290 lists). Inputs: CPU fp32 ranker scores with and without the predicted
  family, for GLACIER's vote; ICEBERG entropy from the fold-0 `predicted-iceberg` store (20 and 40 eV merged, not each
  spectrum's own energy). Rank 1 changed on 407 lists and 2,440 were locked; the dose ratio sd(vote) / sd(score) had
  quartiles .58 / .75 / .96. Against plain on clean molecules: board-like −.2 ± .2 (class 2 novel undocumented
  −.0 ± .5, class 1 novel −.1 ± .2, class 3 −.4 ± .2); timsTOF board-like −.3 ± .4; under .90 −.3 ± .3. On its own
  this read cannot close ICEBERG: the stack's local ICEBERG read was also within noise (+.01 to +.02 [M+H]+ isomer RR,
  1-2 SE; [forward models](../../../research/encoder/forward-models/iceberg.md#iceberg-port-and-rule-6-2026-11-15)), yet the stack
  gained +.018 on the board. Sub 49 (−.011) is the board read. Its GLACIER code drift (bf16 slot decoder) is
  rounding-sized: spectrum cosine .9996 to fp32 (Main, 3090), and on the kernel's T4 it changed rank 1 on 14 of 400
  visible lists. That is the same rate as plain CPU-against-T4 rounding (7 of 238), and visible moved +.002. Sub 51
  (sub 41 with only that GLACIER code, 14 of 400 rank-1 changes, visible .824) scored public .441, −.001 against 41, so
  the drift is harmless on the board. The −.011 is the ICEBERG step's, and ICEBERG is closed for the one-model ranker;
  sub 50's −.010 is its bands ranker's own. Scratch scripts and outputs are in the Research session's scratchpad (`iceberg_fold0/`).
- **Priors alone and the seen-truth mask (fit 09:14-09:52):** `fold0-priors-e4` (GLACIER plus depositor and adduct
  priors, no reference peaks) against `fold0-full-e4`: all lists board-like +.3 ± .1, clean +.5 ± .3 (class 2 novel
  undocumented +1.2 ± .7, timsTOF +.0 ± .4). `fold0-priors-masked-e4` (plus `--mask-seen-forward`): all −.2 ± .1,
  clean +.6 ± .4 (class 2 novel undocumented +.7 ± .9, timsTOF −.2 ± .7), level with priors alone. Reads in
  `runs/fold0-priors-masked-e4/read-{all,clean}.json`.
- **Next ranker training (user, 2026-11-23):** with the role-table GLACIER refit, the only remaining forward-model
  leak is MassSpecGym: the released GLACIER weights trained on MassSpecGym's training fold, which holds 4,533 fold-0
  structures (`massspecgym_train` in the set's `molecules.parquet`). Mask GLACIER peaks on those molecules in ranker
  training (`--mask-seen-forward` with the MassSpecGym flag) or read them apart; never read forward-model arms on them.

### Reference peaks without forward models and the seen-truth mask (2026-11-23)

Two fit options, both checked on CPU (real fold-0 batches, SHA-1 of every tensor):
- **`--exclude '["predicted"]' --reference-peaks`:** no GLACIER or ICEBERG store is loaded. Each candidate keeps one
  32-place block holding only its measured reference peaks. Unlabelled candidates have all-zero heights, so they are
  masked like an absent condition. The model keeps `forward_sources` (0,), so its state dict matches the GLACIER-only
  reference run. Scoring follows the checkpoint. `predict_ranker` builds no forward stage for such a checkpoint, and
  `--glacier` is optional there.
- **`--mask-seen-forward`:** applies to training batches only. In every list whose molecule's `metric_key` is outside
  the GLACIER held-out record (`glacier-finetune-all-adducts-tail/held_out.parquet`), all candidates lose their
  forward-model peaks (GLACIER and ICEBERG). The heights and m/z are zeroed, which is the absent-condition
  representation and masks attention the way a family drop does. Measured reference blocks stay. Evaluation, scoring
  and the kernel are unchanged. The option is refused with `--extra-root` or with the predicted family excluded.
  Over the 4-epoch plan, 86.6% of training lists are masked (class 1 65.9%, class 2 89.6%, class 3 92.3%). That is
  84.5% of the training molecules: the record is the clean set, so molecules missing from it also count as seen.
- **Checks:**
  - Option off: byte-identical against the tree before the change (3 evaluation worlds and 3 training batches each)
    for plain, `--exclude predicted`, GLACIER with reference peaks and priors, and GLACIER plus ICEBERG with reference
    peaks and priors.
  - No-forward mode against GLACIER with reference peaks and priors: the plan and keys are the same. The predicted
    arrays equal that run's at measured places and are zero elsewhere.
  - Mask on: evaluation batches are identical. In training batches only the predicted arrays change. Clean lists are
    unchanged, masked lists have every forward peak zeroed (0 left of 90-121k a batch), and their reference blocks are
    unchanged.
  - CPU forward and backward passes are finite in both modes. All parameters get gradients in the no-forward model.
  - Not run compiled, in bf16 or through the kernel.

```
$P.train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --epochs 4 --compile \
  --exclude '["predicted"]' --reference-peaks --extra-priors '["depositors", "adducts"]' \
  --output $X/runs/fold0-reference-priors-noforward-e4
$P.train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --epochs 4 --compile \
  --reference-peaks --extra-priors '["depositors", "adducts"]' --mask-seen-forward \
  --output $X/runs/fold0-reference-priors-masked-e4
$P.train_crossencoder fit --root $F/holdout --pack $N --read-fold 0 --epochs 4 --compile \
  --forward-models '["glacier", "iceberg"]' --reference-peaks --extra-priors '["depositors", "adducts"]' \
  --mask-seen-forward --output $X/runs/fold0-iceberg-reference-priors-masked-e4
```
Score each with `score --split heldout --fold 0 --checkpoint <run>/checkpoints/last.ckpt --output
<run>/scores-fold0.parquet`, and read on clean molecules.
