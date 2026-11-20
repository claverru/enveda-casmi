# Submission 18 diagnosis (from 2026-11-17)

Submission 18 scored .373 against sub 16's .409. This page tracks what explains the −.036 without spending
submissions. The change list and suspects are in the [overnight summary](../runs/overnight-2026-11-16.md#1-submission-18-scored-373-sub-16-409-sub-17-398).

## Ruled out so far

- **A kernel or file mistake.** The commit run's working folders match the validated artifacts exactly: the
  pre-ranker, scorer, union weights, `pipeline.py`, `joint_novo.py` and the retrieval `model.pt` (488 tensors, none
  different).
- **The pre-ranker refit.** Its weights are close to the gate's. On the clean validation set (2,016 molecules, unseen
  by the encoder and MIST) it recalls the truth better:

  | Pre-ranker | recall@25 | recall@100 |
  |---|---|---|
  | gate | .907 | .953 |
  | refitted, on the blend | .925 | .970 |

- **The scorer revert (change 5) as the main cause.** The class-2 refit came with sub 15 together with the merged-20
  joint model, and the two moved the board only +.003 (.386 → .389).
- **De novo crowding.** On the commit run's 400 visible-test molecules, de novo candidates take a similar or slightly
  smaller share of the top 5 in sub 18 (.72–.75 against .78).

## What the commit outputs show

On the 400 visible-test molecules, against sub 16:
- rank 1 is the same for 98.8–100%;
- only about 63% of the top-5 candidates and 66–68% of the top 25 are shared.

Sub 17 (−.011) shares 99%. The 238 known molecules are exact library hits, so every submission scores 1.0 on them,
and the remaining 162 have no answers. So the visible test shows where sub 18 changed things, not whether the
changes were better.

## Configurations

The exact kernels on 500 E180 replay molecules (`outputs/experiments/sub18-diagnosis`): timsTOF spectra of
structures absent from training and every bank, 440 class 2 and 60 class 3, 66% novel, 2% documented.

| Run | De novo model | Retrieval | Ranker |
|---|---|---|---|
| A = sub 16 | v4 | `ft-512-b3` | GLACIER v10 |
| B = sub 18 | v5 | v5 encoder + blend | refitted pre-ranker, v8 scorer, refitted union |
| C | v5 | `ft-512-b3` | GLACIER v10 |
| D | v4 | merged-64 encoder + blend | GLACIER v10 |
| E | v5 | v5 encoder + blend | sub 18 with sub 16's v10 union weights |

Score with `scripts/adhoc/score_replay_submissions.py`.

## The mismatch between the local tables and the kernel (confirmed 09:40)

Another session found it; I confirmed each point against the code:
1. **The scorer measured was not the one shipped.** For validation rows, the refit's `old` arm takes its scores from
   `joint/v4-64/rerank/scored.parquet`, the rerank step's own refit, not the v8 scorer (`refit_coconut_class2.scorer_stage`).
   v8 was applied only to mined rows, so the .460 measured a different scorer from the shipped one.
2. **The union features came from the wrong encoder.** Validation's `blend_cosine` used the old `ft-512-b3` encoder's
   probabilities: `probe_joint_novo_rerank.encoder_cache` reads `forward-models/bet4-mist-512-b3/encoder.npz` and fills
   only missing molecules. The kernel computed it from the joint blend.
3. **The shipped union was fitted on those mismatched validation rows only** (arm `old`: no mined rows). Its MIST
   weights flipped against sub 16's:

   | Feature | sub 16 (v10) | sub 18 |
   |---|---|---|
   | `mist_cosine` | −.674 | +4.216 |
   | `blend_cosine` | +2.964 | −6.274 |

4. **The mined lists used the gate's pre-ranker,** not the refitted one. This one is small.

**Lead suspect: the union refit on mismatched features.** In the kernel, the −6.27 weight lands on a `blend_cosine` built
from the joint blend, a distribution it was never fitted on.

**Test queued:** E180 replay configuration E, sub 18 with sub 16's v10 union weights, then a five-way report.

## E180 replay result (10:33)

The exact kernels on 500 E180 molecules (`outputs/experiments/sub18-diagnosis/report.json`), MRR@25:

| E180 | A sub 16 | B sub 18 | C v5 only | D retrieval only | E sub 18 with v10 union |
|---|---|---|---|---|---|
| all (500) | .139 | .161 | .134 | .144 | .163 |
| class 2 (440) | .152 | .181 | .151 | .159 | .183 |
| class 2 novel undocumented (279) | .136 | .173 | .137 | .142 | .174 |
| class 3 (60) | .040 | .015 | .015 | .038 | .015 |
| better / worse than A | — | 45 / 19 | 27 / 30 | 30 / 17 | 46 / 19 |

**E180 does not reproduce the drop.** On these synthetic, unseen structures, sub 18's retrieval and ranker help class 2,
and the flipped union weights make no difference (E ≈ B).

v5's de novo model is slightly worse on unseen timsTOF molecules:

| E180, de novo only | v4 | v5 |
|---|---|---|
| truth in the 64-sample list | .158 | .152 |
| de novo MRR@25 | .101 | .092 |
| novel, truth found | .152 | .140 |

Through class 3 that is perhaps −.004 on the board.

**Left untested by E180:** class 1, which E180 doesn't contain, and natural-product class 2.

**Class 1 is ruled out.** Held-out spectrum against the bank (`probe_same_molecule`): hit@1 .867 for `ft-512-b3`
against .869 for the joint v5 encoder that drives sub 18's spectral list.

## Natural-product timsTOF result (11:24): the drop reproduces

The only local spectra like the hidden class 2 are the 59 `enveda-np-examples` molecules that fold 0 holds out
(timsTOF natural products, unseen by both joint models). The kernel's bank holds their own spectra, so the local kernel
copies (`code-plain`, `code-blend`) simulate class 2 with `TRUTH_EXCLUDE`, the way `mine_coconut_class2` does it:
- the truth's structure masked in the kNN prior (`--exclude-truths` in the joint step too);
- removed from the spectral list;
- grouped out of the analogue store.

The truth stays in the fingerprint list. Set: `outputs/experiments/sub18-diagnosis/np59`; report `np-report.json`.

| 59 NP, own structure excluded | A sub 16 | B sub 18 | C v5 only | D retrieval only | E sub 18 with v10 union |
|---|---|---|---|---|---|
| MRR@25 ↑ | .933 | .879 | .924 | .909 | .886 |
| top-1 ↑ | .898 | .814 | .881 | .848 | .814 |
| better / worse than A | — | 1 / 6 | 0 / 1 | 2 / 3 | 1 / 6 |

**This slice orders A and B as the board does** (sub 18 −.054 here, −.036 on the board); E180 did not. Split by change:
- v5 de novo alone (C): −.008, one molecule;
- the retrieval swap alone (D): −.024; it moves three truths from rank 1 to 2 (`t_22`, `t_35`, `t_51`);
- the refitted pre-ranker, scorer and union on top (B against D): −.030 more (`t_14` 1 → 3, `t_51` 2 → 9, `t_57` 2 → 3);
- the union weights alone (E against B): +.007, so the flipped weights are not the main cause.

The candidates that beat the truth under the swap are not close analogues: Tanimoto .49, .17 and .62 to the truth, for
truths the sub-16 kernel ranked first. The joint encoder's features (spectral cosines, the blend) push dissimilar
labelled structures up, and the refit on mismatched validation tables adds to it.

**Where the truths are lost (feature dump, `dump_tables.py`, 11:50).** The candidate scorer alone ranks the three
kernels alike. The GLACIER rerank and union separate them:

| 59 NP, MRR@25 | A sub 16 | D retrieval only | B sub 18 |
|---|---|---|---|
| after the candidate scorer ↑ | .907 | .906 | .894 |
| after the GLACIER rerank and union (final) ↑ | .932 | .909 | .879 |
| molecules the rerank lifts / drops | 3 / 0 | 1 / 1 | 0 / 1 |

So sub 16's rerank recovers three truths (`t_14`, `t_51` and one more) that the scorer had at rank 2 or 3. With the
blend fingerprint it recovers one; with sub 18's refitted union it recovers none and drops `t_51` from 1 to 9. The
raw match is also worse for some truths under the blend: for `t_35` the competitor's predicted-bit cosine is .917
against the truth's .750; under sub 16's bits it was .754 against .768. A refit can fix the union's weights, not
that match. All of this rests on 3-4 molecules.

**How sub 18's ranker was made** (traced from `outputs/experiments/joint-retrieval/sim/chain-*.sh` and checksums):
- the candidate scorer is byte-identical to GLACIER v8's `scorer.json`, fitted on `ft-512-b3` features; nothing was
  refitted for the joint encoder;
- `rerank.json` is v8's settings with the `old` arm's union weights, fitted on validation rows only;
- the pre-ranker is `probe-preranker-joint-sim`;
- the files in `check/` were packed by hand after `final-pack.sh` failed at 00:09.

No tables builder runs the kernel's own `molecule_candidates` over validation with exclusion; the validation tables
also differ from the kernel in the timsTOF flag of queries and in dropping the truth after listing rather than before.

The slice is easy (sub 16 .933 against about .49 on the board's class 2) and small, so read the order, not the sizes.

On the 158-molecule timsTOF set without exclusion, the 59 natural products score 1.0 in every configuration, and the
spike-ins favour A and C slightly (all 158: A .962, C .964, B .952, D .954, E .952; `tims-report.json`).

**Use for later candidates:** this exact-kernel replay on `np59` is the first local read that agrees with the board on
sub 16 against sub 18. Score kernel changes with it before submitting; the five predicts run in parallel in about
15 minutes (`parallel.sh`).

## Replay of submissions 15-18 and joint-encoder retrieval variants (12:16)

`scripts/tools/np_replay.py run` from each kernel's saved `result/code` (`outputs/experiments/np-replay/`). It
reproduces the hand-run replay exactly (sub 16 .9325, sub 18 .8793).

| Kernel, 59 NP | board ↑ | replay MRR@25 ↑ | better / worse than sub 16 |
|---|---|---|---|
| sub 15 | .389 | .930 | 0 / 1 |
| sub 16 | .409 | .933 | — |
| sub 17 | .398 | .852 | 0 / 7 |
| sub 18 | .373 | .879 | 1 / 6 |

**The replay does not order the board.** It puts sub 16 first, as the board does, but ranks sub 17 last
(board: second). Sub 17's change was the LightGBM open-regime scorer; it loses seven natural products here and only
.011 on the board, so whatever it gained elsewhere on the board does not show in these 59. Sub 15 and 16 differ only
in the de novo model, which this set barely exercises (its truths are reachable through retrieval).

Retrieval from the joint model's own encoder, everything else as sub 16 (v10 pre-ranker, scorer and union; joint v4
de novo unless noted):

| Retrieval fingerprint | MRR@25 ↑ | top-1 ↑ | better / worse than sub 16 |
|---|---|---|---|
| sub 16: `ft-512-b3` bits | .933 | .898 | — |
| v4 (merged-64) bits | .919 | .881 | 1 / 2 |
| v4 .75 bits + .25 MIST | .915 | .864 | 2 / 3 |
| v4 .5 bits + .5 MIST (run D) | .909 | .848 | 2 / 3 |
| v4 MIST only | .927 | .881 | 3 / 2 |
| v5 bits, joint v5 de novo | .894 | .831 | 0 / 5 |

- **The v5 encoder is what hurts retrieval:** 0 better and 5 worse with bits alone, and 1 / 6 in sub 18 with the blend.
- **The v4 joint encoder is level with `ft-512-b3`** within one or two molecules, with the gate-fitted ranker
  unchanged. MIST's share in the fingerprint does not order the variants (MIST only is the best of them, the .5 blend
  the worst); at 59 molecules these are 1-3 molecule swaps.

Class 1 on the timsTOF set's 99 spike-ins (no exclusion; `tims-class1-report.json`), same kernels:

| Retrieval | spike-ins MRR@25 ↑ | all 158, better / worse than sub 16 |
|---|---|---|
| sub 16: `ft-512-b3` bits | .939 | — |
| v4 .5 blend (D) | .927 | 1 / 3 |
| v4 bits | .923 | 0 / 3 |
| v4 MIST only | .917 | 2 / 9 (also 3 natural products with their own spectra in the bank) |

**Verdict:**
- Every retrieval from the joint encoder, with the gate-fitted ranker, sits a little below sub 16 on both local reads.
  The gaps are 1-3 molecules each, and none is a gain.
- MIST alone harms class 1 and loses molecules whose own spectra are in the bank, so it is out.
- The v5 encoder is clearly worse for retrieval.
- The closest same-encoder kernel is v4 bits, prepared as `outputs/kaggle/submission-gate-512-joint-v4-retrieval-bits`
  (not pushed).
- The remaining lever is a ranker fitted on the joint encoder's own features. No tables builder runs the kernel's code
  over validation, so that has to be built first, leaving the 59 natural products out of the fit.

## Running: ranker refit for v4 joint-encoder retrieval (from 12:45)

**Stage split of v4-bits** (`dump_tables.py`):
- **On the 59:** the candidate scorer is level (.911 against sub 16's .907). The GLACIER rerank and union recover 1
  truth against sub 16's 3.
- **On the spike-ins:** the three lost molecules go at the scorer. For `t_89` and `t_113` the v4 encoder's spectral
  list ranks a competitor's reference spectrum above the truth's, which no refit reorders.
- **The .9 gate barely moves:** 92 spike-ins cross it under sub 16 against 88 under v4-bits.

So a refit can bring v4-bits back to sub 16's level at best.

**Switched to the .5 blend at 13:30** (user): summed over both sets, the .5 blend is −3 molecules against sub 16,
bits alone −4 and MIST alone −6. The bits chain was stopped before its tables.

Chain `outputs/experiments/joint-retrieval/v4blend/chain.sh` (log `chain.log`), last night's table pipeline with the
v4 (merged-64) encoder and these fixes:
- every encoder step runs under the joint MIST hook (`joint-retrieval/hook`, v4's MIST from `joint_validation_mist`),
  the GLACIER rerank step too, with an empty `bet4` cache, so `blend_cosine` comes from the blended probabilities as
  in the kernel;
- mined MIST from joint v4 (`joint_novo.py --samples 0`), blended .5 / .5 into the mined encodings;
- the gate's pre-ranker in validation lists, mined lists and the notebook;
- validation de novo lists from joint v4 (64 samples).

It reuses the bits run's converted checkpoint, de novo lists and mined encodings. The notebook is the prepared
`submission-gate-512-joint-v4-joint-retrieval` (.5 blend), with the refitted files mounted.

The refit script gained two settings for this run (`refit_coconut_class2.py`):
- **`REFIT_BASE`:** the baseline arm is the v10 scorer applied to every row, no saved scores.
- **`REFIT_EXCLUDE`:** dropped by structure from every fit. It is the 332 molecules of `timstof-heldout` (13:45,
  `handover.sh` runs the refit stages instead of the chain), so that set stays out of sample. That fit only judges
  the refit on the 332. It leaves out 74 of 215 class-1 rows and 361 of 2,016 class-2 and class-3 rows.
- **Shipped fit (agreed 13:50):** if the judged fit passes, the scorer and fit stages rerun on all rows, the 332
  included, reusing the GLACIER features (CPU, about 10 minutes).

**Larger held-out timsTOF set** (13:40, user: "we need to improve validation then"):
- `data/prepared/timstof-heldout` (`scripts/tools/build_timstof_heldout.py`) holds the 332 fold-0 held-out structures
  with timsTOF spectra in train: 244 GNPS, 60 `enveda-np-examples`, 28 Enveda-180, with 1,112 timsTOF spectra.
- Validation's 512 molecules held only 104 with timsTOF spectra.
- `np_replay.py run --data data/prepared/timstof-heldout` replays sub 16, v4 blend, bits and MIST, and sub 18 on it
  (`outputs/experiments/np-replay/heldout`).

Known remaining difference: `probe_spectral_dedup` does not zero the queries' timsTOF flag, as in v10's tables.
**Parity check before packing:** the pipeline's class-2 rows for the 59 against the kernel dump
a kernel dump of the .5-blend kernel on the 59, column by column.

## Would the encoder validation have caught v5? (13:55)

Final-epoch validation rows of the two encoder screens, `encoder-screen-512-gems-3p` (v4) and
`encoder-screen-512-gems-3p-simulated` (v5), on the same 2,016 molecules (`validation/epoch-4.parquet`):

| Group | n | true mass v4 → v5 ↑ | bit precision ↑ | bit recall ↑ | formula top-1 ↑ |
|---|---|---|---|---|---|
| all | 2,016 | .503 → .513 | .492 → .496 | .711 → .717 | .902 → .906 |
| novel | 965 | .371 → .384 | .372 → .378 | .595 → .604 | .873 → .881 |
| timsTOF spectra only | 197 | .447 → .462 | .503 → .510 | .641 → .649 | .858 → .863 |
| GNPS with timsTOF | 201 | .427 → .442 | .482 → .490 | .614 → .624 | .821 → .836 |
| `enveda-np-examples` | 60 | .503 → .509 | .554 → .546 | .742 → .734 | .983 → .967 |

**No.** The bit metrics favour v5 in every group, timsTOF ones included; only the 60 natural products dip, by about
one molecule. The regression is in retrieval, which structures rank first in the spectral and fingerprint lists, not
in the predicted bits. The encoder's validation needs a retrieval read on timsTOF queries. The candidate is the kernel
replay on `timstof-heldout`, with v4 bits against v5 bits as its calibration (queued in
`outputs/experiments/np-replay/heldout`).

**Latent kernel crash (13:48).** `inference/plausibility.py` `implausible` called `Chem.Kekulize` unguarded. One v5
de novo sample on `timstof-heldout` could not be kekulized and the whole joint step died. Every kernel's joint code
carries it. Fixed in `src` (an unkekulizable sample counts as implausible). The replay runs v5 from a patched copy,
`outputs/experiments/np-replay/joint-v5-patched`. Joint datasets built before the fix still carry the bug; a new
submission's joint step needs the fixed file overlaid.

**Parity check passed (14:00).** `outputs/experiments/joint-retrieval/v4blend/parity.py`: the pipeline's class-2
validation rows for the 59 against the kernel dump of the same configuration (`tables-D.parquet`: blend code,
merged-64 bundle, joint v4 de novo).
- 8,625 shared candidate rows.
- Every feature's mean shift is under .08 sd.
- The priors are identical; the spectral and list features correlate above .9; the bit-match features .96-.98.
- The largest shifts are `formula_density`, `on_bit_log_p_gap` and `spectral_top` (.758 against .777). They come
  from different spectrum draws and de novo samples, and from the de-duplication step not zeroing the timsTOF flag.

No column is built differently, unlike sub 18's `blend_cosine` and `old` scores.

## Held-out timsTOF replay, six kernels (15:05)

`outputs/experiments/np-replay/heldout` (`np_replay.py run --data data/prepared/timstof-heldout`). The ranker is sub
16's v10 everywhere except sub 18. The v5 joint step ran from the patched copy.

| MRR@25 ↑ | all 332 (better / worse than sub 16) | GNPS 244 | Enveda-180 28 | natural products 60 |
|---|---|---|---|---|
| sub 16 | .777 | .742 | .769 | .922 |
| v4 .5 blend | .781 (24 / 15) | .748 | .817 | .899 |
| v4 bits | .776 (20 / 14) | .742 | .787 | .909 |
| v4 MIST only | .790 (28 / 17) | .752 | .843 | .919 |
| sub 18 | .789 (29 / 23) | .758 | .843 | .890 |
| v5 bits | .776 (20 / 25) | .746 | .787 | .891 |

- **The full set does not reproduce sub 18's board drop:** sub 18 is ahead of sub 16 there, as on E180. Only the 60
  natural products order them as the board did. GNPS and Enveda-180 timsTOF queries behave like the synthetic replay,
  not like the board's natural-product class 2.
- **So the encoder's validation needs more natural products, not more timsTOF.** The 5-fold models would make all 250
  `enveda-np-examples` structures held out.
- **v4 and v5 bits tie overall** (.776); v5 trails on the natural products only (.891 against .909).

## Refit result (16:35)

The judged fit leaves out `timstof-heldout`; it is `outputs/experiments/joint-retrieval/v4blend/work/weights/new`.

Out of fold on the new tables:

| ↑ | v10 scorer and union | refit `new` |
|---|---|---|
| validation board-like | .422 | .421 |
| validation COCONUT metric | .405 | .418 |
| mined held-out COCONUT class 2 (512) | .767 | .785 |

Replay on `timstof-heldout`, out of sample for the refit (`judge-heldout`):

| MRR@25 ↑ | n | sub 16 | v4 blend, v10 | v4 blend, refit | refit against sub 16 (better / worse) |
|---|---|---|---|---|---|
| all | 332 | .777 | .781 | .788 | 30 / 17 |
| natural products | 60 | .922 | .899 | .903 | 4 / 4 |
| GNPS | 244 | .742 | .748 | .749 | 19 / 13 |
| Enveda-180 | 28 | .769 | .817 | .876 | 7 / 0 |

The refit adds over v10 on the same encoder (19 better / 12 worse). On the natural-product slice, the one that tracked
the board, it ties sub 16 in molecules (4 / 4) and trails by .019 MRR.

**Shipped choice: the full refit (`new`, all rows).** The hybrid on v10's recipe (v10's matched regime, refitted open
regime and union) was judged too:

| ↑ | sub 16 | v4 blend, v10 | refit | hybrid |
|---|---|---|---|---|
| held-out, all 332 | .777 | .781 | .788 | .784 (0 / 8 against the refit) |
| held-out, natural products 60 | .922 | .899 | .903 | .888 (0 / 4 against the refit) |
| class-1 spike-ins 99 | .939 | .927 | .915 (1 / 5 against sub 16) | .919 (1 / 4) |

The refitted matched regime helps class 2 more than it costs class 1, so the hybrid was not shipped. The shipped
weights are `work-all/weights/new`, refitted on all rows including the 332.

## Submission 19 (17:35)

`claverru/casmi-inference-gate-512-joint-v4-blend-refit` v1, submitted 16:35 UTC with the user's approval. The commit
run was clean: visible test .998, the plausibility overlay written, retrieval bundle 488 tensors and 2,539,608 bank
rows. Local expectation: about sub 16's level. It is ahead on the 332 held-out timsTOF molecules (.788 against .777),
level in molecules on the natural products (4 / 4, MRR .903 against .922), and 4 class-1 spike-ins behind.

**Scored .431, +.022 over sub 16 (.409): the new best.** Of the local reads, only the 332 held-out timsTOF set
ordered it right (.788 against .777). The natural-product replay put it below sub 16 (.903 against .922), its second
miss after sub 17. Diagnostics A (this kernel without the refit), B (MIST-only retrieval) and C (v5 de novo only)
were submitted at 18:50-19:45 UTC by the Submission session.

## Diagnostics 20-22 on the board (scored 2026-11-17 evening)

| Submission | Change against its parent | Board |
|---|---|---|
| 19 | joint v4 retrieval (.5 blend), ranker refitted, against 16 (.409) | .431 |
| 21 (A) | 19 without the refit | .431 |
| 20 (B) | joint v4 retrieval from MIST alone, v10 ranker | .428 |
| 22 (C) | 16 with only the de novo model swapped to v5 | .395 |

- **The ranker refit added little on the board:** 19 ranks above 21 on the sorted board, both .431 at three decimals, so the refit is worth under .001. Retrieval from the joint encoder is almost all of the +.022.
- **MIST alone as the retrieval fingerprint is level with the blend** (.428 against .431).
- **The v5 de novo model alone costs .014.** With 21 at .431, sub 18's −.036 is mostly the v5 model (de novo and its
  retrieval encoder); the mismatched refit cost little.
