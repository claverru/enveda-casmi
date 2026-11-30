# Peak-level substructure supervision on real spectra (design, 2026-11-15)

Proposal: annotate every real training peak, and its neutral loss to the precursor, with the truth's fragment that
explains it. Then train the encoder's peak tokens to predict the radius 0-1 Morgan environments inside that
fragment (ion side) and inside the lost part (loss side). The molecule fingerprint becomes a union over peaks, so the
evidence for a group comes from a peak rather than from library neighbours. Design probes on 127 structures (2
threads, nice 19, 0.6 GB); built and queued 2026-11-15 ([implementation](#implementation-2026-11-15),
state in [ongoing](../../validation/runs/peak-target-screen.md)). Code revision `10a24e2` plus working changes; the
code was removed on 2026-11-24 (in git history).
Probe script and outputs: `outputs/experiments/peak-substructure/` (`peak_env_probe.py`, `summ.py`).

Context: [fingerprint gaps](../review/2026-11-15-fingerprint-gaps.md) (missed bits are common radius-1 environments
the neighbourhood lacks), [radius-split oracle](../../validation/runs/modular-pipeline/overnight-frozen-encoder.md#0b-radius-split-oracle-on-joint-finetune-2026-11-15-1210-1221-radius-0-1-carries-the-gap)
(radius 0-1 carries 79% of the decoder gap), and [design 2](encoder-identity-objective.md#design-2-peak-level-fragment-targets)
together with [refinement 3](simulated-spectra-refinements.md#3-per-peak-fragment-targets) (per-peak targets inside
the simulated stage, lost).

Tags: **[probe]** measured here, **[local]** repo docs or code, **[memory]** recalled, not re-read, **[est.]** estimate.

## Verdict

- **Go, small and with a hard stop.** Real-spectrum per-peak targets have never been tested. The earlier loss used
  simulated labels, and it did not even move the head's own reading on real spectra
  (.431 against .429, below). Building it costs about a day of code, 3 min of CPU for the labels and about 35 min of
  GPU for one screen.
- **The evidence exists, but it is thin for the bits that matter.** On novel validation molecules, 52% of the
  missed radius-1 environments lie inside an explained fragment or neutral loss of at most 12 heavy atoms among the
  20 strongest peaks. With the spectrum of an unrelated molecule the figure is 33%, so about 20 points are real
  evidence. For hits the gap is 34 points (.71 against .37). Part of the misses are misses because their spectrum is
  silent.
- **Expected size.** Converting every evidenced miss would lift novel radius-1 recall by at most +.05 (.742 →
  .79). A third of that, +.015 to +.02, is realistic [est.], which is worth +.02 to +.03 novel found@16 on the
  optimistic linear oracle scale. That gain is real if it lands. It sits at the protocol's tie line on all-bit recall,
  so the screen decides on radius-1 recall in the neighbour-absent bands, not on overall bit recall.
- **The encoder screen is a weak vehicle.** Its final bits belong to the kNN prior: removing the head changes recall
  by −.003 to +.001 ([screen convergence](screen-convergence.md#final-checkpoints-prior-and-head-apart)). MIST has
  no prior and shows the same neighbourhood profile, so a pass in the screen should be ported to MIST (experiment 2),
  where a gain reaches the decoder directly.

### The encoder's fingerprint is essentially the kNN prior

This matters beyond this design, for any change to the encoder's head or to the neighbours it fetches (the parallel
edit-aware-neighbours work included). On the final checkpoints of six screens, removing the head moves bit recall
by only −.003 to +.001 ([screen convergence](screen-convergence.md#final-checkpoints-prior-and-head-apart)). The
head adds +.002 to +.008 on novel molecules and costs .006-.009 on relatives, and 86% of the 64 chosen bits are the
prior's own top 64. So:

- A change to the neighbours (which ones, how they are weighted) acts on almost the whole encoder fingerprint.
- A change to the head shows in the final bits only if the head becomes strong enough to override the prior.

## 1. Why it could work where design 2 lost

| | Design 2 as run (`-simulated-peaks`) | This design |
|---|---|---|
| Spectra and labels | Simulated: the label is the fragment the simulator drew for the peak (hand rates, two cuts, no rearrangements) | Real peaks, labelled by the truth's lowest-cost matching fragments; chance matches measured (17% of labelled peaks) |
| Where the term lives | Simulated stage only; the screen and fine-tune ran without it | Screen and fine-tune, every real batch, to the last step |
| Target | All of the fragment's bits (radius 0-2) on the shared 4,096 logits | Radius 0-1 environments only, radius 2 masked; ion side on `head`, loss side on a new head |
| Neutral losses | None (ion content only) | Separate loss-side target: the content of the lost part |
| Ambiguity | Not present in simulation | Several equally cheap fragments: positive only if inside all of them, masked if inside some |
| Read | All-bit recall with the prior | Novel radius-1 recall where the neighbours lack the environment |

What decided the earlier loss [local, [screen convergence](screen-convergence.md#final-checkpoints-prior-and-head-apart)]:

- **Not only washout.** The head's own reading on real validation spectra (kNN prior replaced by the marginal) was
  .431 for the per-peak stage weights against .429 for the plain stage, *before* the screen. The simulated labels did
  not teach a better real-spectrum reading even while the term was active. After the screen it was .431 against .448.
- **The read could not show a head gain.** 86% of the 64 chosen bits are the prior's own top 64, and removing the
  head moves final recall by −.003 to +.001 in every run, per-peak included.
- **So the loss is evidence against simulated labels, not against peak supervision.** The domain cannot be separated
  from the idea with that run. The probe below shows that real labels are precise enough to try.

Why per-peak supervision targets the actual failure:

- **The copying is not the kNN prior alone.** MIST has no memory and has the same neighbour-share profile as the
  encoder (radius 1, share 0: .333 against the blend's .290 [local]). Copying comes from a molecule-level loss on
  contextualised tokens: every peak token attends to the whole spectrum, so its logits can encode the neighbourhood
  guess.
- **The encoder's readout is already a union over peaks.** `BitPredictor.base_logits` takes a log-mean-exp over the
  per-peak `head` logits, averages over spectra and adds the prior. What it lacks is any signal that a peak should
  name *its own* fragment's groups and not the molecule's. Per-peak negatives (on-bits of the molecule outside the
  fragment) penalise exactly the global guess.
- **Radius-1 misses are common environments** (311 of 353 are in ≥ 100 training structures [local]), so each one has
  thousands of labelled peaks to learn from. This is not a rare-bit problem.
- **Losses carry the groups.** H₂O, NH₃, CO₂ and CH₃OH name OH, NH₂, COOH and OMe directly. The loss side gives as
  much evidence as the ion side (table below), and design 2 had no loss side at all.

What argues against it:

- MIST's original training graph had a MAGMa fragment head, a per-peak substructure auxiliary. The scaled release
  drops it as "unused" (`coleygroup-mist/src/mist/models/scaled_mist.py` [local]). Its ablation effect was small
  [memory]. That head was auxiliary only, did not feed the output and trained on a much smaller set.
- The fragment scorer saturated: only 6% of peaks are matched by the truth and by under a quarter of its 16 nearest
  isomers ([identity objective](encoder-identity-objective.md#exact-fragment-masses-are-evidence-the-encoder-is-never-taught-to-read-probe-local)).
  Peak labels help the recall of groups, which the decoder needs, more than identity among isomers that share them.
- FLARE learned peak-atom alignment end to end and gained +.002 ([FLARE](flare-scorer.md)). It scored candidates;
  here the structure enters only as training labels and inference needs no candidates.

## 2. Annotation

### Tool

The tool is our own enumerator, `enveda_casmi.inference.fragments.cut_parts` (project code on RDKit, BSD-3). It
enumerates every one- and two-bond cut, and the probe adds per-part Morgan environment masks (`bitInfo`, as
`environment_masks`). It needs no new dependency.
`fragment_parts` keeps one atom mask per mass; labels need every part, so the builder calls `cut_parts` directly.

- **Upgrade if coverage limits:** ms-pred's MAGMa engine (`src/ms_pred/magma/fragmentation.py`, MIT, cloned in
  `outputs/experiments/forward-models/ms-pred`). It removes atoms to depth 3 with up to 6 broken bonds, which opens
  the fused rings our two cuts cannot. Its cost is unmeasured, and it has more fragments and wider hydrogen shifts,
  so more chance matches.
- **Not usable:** SIRIUS and CSI fragmentation trees (banned), NIST anything.

### Matching rule

The 20 strongest peaks of each spectrum, ±1 hydrogen, proton carrier, 10 ppm or .005 Da. Each part is costed by cuts
× 100 + |H shift| × 10 + adduct carrier, as `match_features`. The peak takes every part at the lowest cost. Per
radius 0-1 on-bit:

- ion target 1 if the environment lies inside every chosen part;
- loss target 1 if it lies inside the complement of every chosen part;
- masked if it lies inside some chosen parts and not others;
- 0 otherwise, which covers environments straddling the cut and the molecule's off-bits.

Intact precursor matches carry no target. Radius-2 on-bits are masked.

### Coverage and label precision [probe]

"Blind" uses the spectra of the next molecule by mass against this molecule's fragments. It is the chance-match
floor.

| 20 strongest peaks | timsTOF training (enveda-180), 50 structures, 176 spectra | novel validation [M+H]+, 77 structures, 227 spectra |
|---|---|---|
| Peaks matched ↑ | .433 | .383 |
| Intensity matched ↑ | .692 | .638 |
| √intensity matched ↑ (intact precursor part) | .575 (.070) | .522 (.073) |
| Peaks with one lowest-cost part ↑ | .867 | .744 |
| Blind: peaks / √intensity ↓ | .075 / .071 | .087 / .094 |

- About 83% of labelled timsTOF peaks are real matches, against 64-68% for the loose rule (all 100 stored peaks,
  ±2 H, both carriers): .328 matched, .751 of intensity, but .115 blind.
- The loose numbers agree with the earlier probe on 3,000 molecules (.44 of peaks, .57 of √intensity at 32 peaks,
  ±2 H [local]).

### Evidence for the bits that matter [probe]

Radius-1 true bits, strict rule. The table gives the share with a labelled peak whose fragment (ion) or lost part
(loss) holds the environment and has at most 6 or 12 heavy atoms (median molecule: 22-23 heavy atoms). Hits and
misses are the blend of the 66k MIST and the screen encoder (top 64, `fingerprint-gap-probes`), as in the review.
Real against blind:

| Radius-1 true bits | bits | either side ≤ 6 | either side ≤ 12 | ion ≤ 12 | loss ≤ 12 |
|---|---|---|---|---|---|
| Novel, missed | 353 | .170 / .071 | **.524 / .329** | .408 / .229 | .346 / .153 |
| Novel, hit | 1,014 | .224 / .101 | .711 / .369 | .592 / .266 | .472 / .162 |
| timsTOF training | 915 | .232 / .062 | .810 / .331 | .711 / .258 | .546 / .118 |

- Of the novel radius-1 misses, about 20 points have localising evidence beyond chance at ≤ 12 atoms and 10 points at
  ≤ 6 atoms. The ion side and the loss side contribute about equally.
- Novel radius-2 misses: .410 against .226 at ≤ 12, which is not the target.
- The 353 misses reproduce the review's count, which confirms the join.

### CPU cost [probe]

| Step | Measured | ~245k structures, ~1.6M spectra (test adducts) |
|---|---|---|
| Part enumeration plus environment masks | .67 ms a structure (median 23 heavy atoms, 128 parts, max 206); worst novel case 4.5 ms (61 atoms, 816 parts) | 2.7 min on one core |
| Peak matching plus target sets | .41 ms a spectrum (100 peaks, loose rule; the strict rule is cheaper) | 11 min on one core |
| Total | | about 14 min on one core; 2-3 min on 8 workers |

**Cache.** Per structure, the sorted radius 0-1 on-bits. Per labelled peak (about 9 of the top 20), the stored peak
column (uint8) plus 128-bit ion, loss and possible masks over those on-bits. That is about 50 bytes a peak and
0.7 GB for 1.6M spectra, in CSR by spectrum row, memory-mapped. The encoder takes the stored peak columns in order
(`data/dataset.py`, `spectrum_tensors`), so a column index maps to a token directly. A new cache kind needs its own
`RULE_VERSIONS` entry and a [registry](../../data/registry.md) row.

## 3. Model changes

All changes are in `enveda_casmi.modeling.bits.BitPredictor` and the encoder's loss.

| Part | Change |
|---|---|
| Ion side | The existing `head` (per-peak 4,096 logits before pooling) gets a per-peak BCE on labelled peaks against the ion target, masked as above, mean over labelled peaks |
| Loss side | New `loss_head = nn.Linear(dim, 4096)` on the same normed peak tokens; per-peak BCE against the loss target. Weight 0, bias −10 at init, so a loaded checkpoint starts unchanged |
| Union | Spectrum scores = `logaddexp(LME_p head, LME_p loss_head)`: a soft OR of the two sides, each already a soft OR over peaks. Then the existing mean over spectra, plus the prior, plus the detector residual. No new gate |
| Loss | Pooled fingerprint BCE as today + 0.5 × (ion BCE + loss BCE) over labelled peaks. Unlabelled peaks (57% of the top 20) get only the pooled loss, which calibrates them inside the union |
| Downstream | Nothing else changes. The fingerprint, the top-64 bit tokens, retrieval, the joint pipeline's mean with MIST and the decoder all read the same logits. The joint fine-tune (`train_joint_pipeline.py`) carries the per-peak term too, so no stage drops it |
| Cost | One more 512 × 4,096 projection on valid tokens only (the packed layout exists): about +10% of the screen step [est.]. Measure it in a 3-min profile before launch |

Rejected variants:
- **A separate noisy-OR head added to the fingerprint.** The log-mean-exp already is the union, and its bias absorbs
  the log n offset.
- **An unfolded radius 0-1 vocabulary.** There are 5,422 environments for 4,096 bits, 1.3 per bit; the
  [review](../review/2026-11-15-fingerprint-gaps.md) found hashing is not the limit.
- **Radius-2 targets.** That is the closed line.

## 4. First experiment: encoder screen

**Run.** `encoder-screen-512-gems-3p-peak-targets`:

```
just train configs/baseline.yaml --paths.encoder-weights outputs/training/pre-512-gems-3p-cool/encoder.pt \
  --validation.molecules 2048 --trainer.encoder-only --trainer.learning-rate 0.0004 \
  --paths.peak-targets <cache> --trainer.peak-target-weight 0.5
```

It is paired with `encoder-screen-512-gems-3p` (`compare_screens.py --epoch 3` and `--epoch 4`), with
`regression-hunt-current` as a second pairing because of the control's chance jolt
([screen regression](../../validation/runs/screen-regression.md)).

**Reads**, all at the final epoch:

| Read | How | Bar |
|---|---|---|
| **Decides:** novel radius-1 recall in the top 64 where the neighbours lack the environment (share 0 and ≤ .3 of the 10 nearest training structures) | Dump the 2,048 molecules' probabilities from both screens; bands as `fingerprint-gap-probes/nn.py`; radii from `outputs/experiments/mist/bit-radii` | **Go** ≥ +.03 in the pooled 0-.3 band and novel radius-1 recall overall ≥ +.01; **stop** < +.015 |
| Protocol rows | [Protocol §3](experiment-protocol.md#3-protocol): stop at epoch 3 if paired bit recall ≤ −.002 all and novel; guards (true mass, novel precision, false strength, formula top-1, `val/retrieval`) | Must not stop. Overall go (+.004 / +.005) is not required; a tie is expected |
| Diagnostic: head with marginal prior | `validate_direct_path.py`, with a radius split added | Not decisive: prior dropout alone raised it .447 → .536 without helping the final read |
| Isomer read, go only | `validate_rank_baseline.py` | All ≥ −.01 (not expected to rise) |

**GPU time.** Profile 3 min, screen about 30 min (27.7 today + 10%), isomer read 2 min: **about 35 min**. The
labels need 3 min of CPU, built while the previous job trains.

### Experiment 2, only on a go: MIST

The same labels go onto MIST's subformula tokens. A token's formula picks the truth's parts of that formula (±1 H),
so mass coincidences across formulas disappear. A per-token `Linear(768, 2 × 4,096)` head carries the ion and loss
BCE at .5, and a zero-initialised residual adds the log-mean-exp union to MIST's output logits.

- **Run.** `finetune_mist.py` 66k steps, about 35 min, then the frozen decoder fine-tune, about 25 min.
- **Read.** `recall.py` and `nn.py` against the 66k checkpoint. Bars as the review's lever 1: novel radius-1 ≥ .77,
  +.05 in the share-0 and ≤ .3 bands, relatives within .01, isomer RR not lower. Then novel found@16 +.02 on 2,016.

## Implementation (2026-11-15)

Built as designed:

- **Code.**
  - `scripts/adhoc/build_peak_targets.py`: the matching rule above, 64 radius 0-1 bit slots a structure.
  - `enveda_casmi.data.dataset.PeakTargets`, attached to training batches only when `paths.peak_targets` is set.
  - `BitPredictor.loss_head` (bias −10) and the `logaddexp` union in `base_logits`; `BitPredictor.peak_logits`.
  - `training.losses.peak_target_loss` at weight .5 (`PEAK_TARGET_WEIGHT`), in every training step to the last.
  - Without `paths.peak_targets` nothing changes: no loss head, no targets.
- **Cache.** `outputs/experiments/peak-substructure/targets` (0.46 GB; 232 s on 4 workers):
  - 271,096 structures, 28.9 radius 0-1 bits each (62 at the 64-slot cap, 62 skipped);
  - 2,508,947 spectra, 2,019,020 with targets, 6.36 labelled peaks each among the 20 strongest (intact matches
    dropped).
- **CPU check** (`verify_peak_targets.py` in the session scratchpad; 6 structures, 49 spectra, uncompiled losses on
  the GeMS-A weights, marginal prior):
  - 5.5 labelled peaks a spectrum; per peak 30.7 radius 0-1 bits, 14.2 on the ion side, 16.3 on the loss side,
    0.48 ambiguous;
  - only the loss head is missing from the checkpoint;
  - peak-target loss .386, and gradients reach both heads.
- **Read.** `scripts/adhoc/read_peak_target_screen.py`. Its band logic was checked on CPU with random top-64 lists,
  which give a recall of .019 against 64/4096 = .016.

## 5. Risks

| Risk | Evidence | Mitigation or tell |
|---|---|---|
| The prior hides any head gain | Head changes move final recall −.003 to +.001 | Decide on the neighbour-absent bands; port to MIST |
| Ceiling: silent spectra | Misses have less peak evidence than hits (.52 against .71 at ≤ 12); excess about 20 points | Upper bound +.05 radius-1 recall; a stop below +.015 |
| Label noise | 17% of labelled peaks are chance matches; 13-26% have several cheapest parts | Strict rule, intersection targets, ambiguous bits masked |
| Two cuts miss rearrangements and fused-ring fragments | 57% of the top 20 peaks are unlabelled (31% of intensity) | MAGMa engine as a measured upgrade; unlabelled peaks keep the pooled loss |
| Shortcut: m/z lookup of common fragments (91 → benzyl) | That is the chemistry wanted; harmful only if it replaces reading context | Per-peak negatives on the molecule's other groups |
| Precedents are weak | MIST's MAGMa head was dropped as unused [local; effect from memory]; design 2 had no transfer | One screen, a hard stop, no follow-up variants on a stop |
| Isomer identity does not move | 6% of peaks are truth-specific among isomers | Not the target: the decoder needs group recall (the oracle) |
| Step cost | +1 projection | 3-min profile; drop the loss head to the radius 0-1 bits if > 15% |
| Leakage | Labels use only training truths; held-out structures excluded as in the screen; nothing at inference | — |

## Probes

`outputs/experiments/peak-substructure/peak_env_probe.py <out>` (environment `HS`, `CARRY`, `PPM`, `DA`, `TOPK`; the
strict rule is `HS=1 CARRY=1 PPM=10 DA=0.005 TOPK=20`, the loose one the defaults with `TOPK=100`). It runs on 50
random fold-1-4 enveda-180 structures (seed 20261115, up to 4 test-adduct spectra each) and on the 77 novel molecules
of `outputs/experiments/modular-pipeline/next-probes/bits.npz` (validation [M+H]+ spectra). Hits come from
`fingerprint-gap-probes/66k/bits.npz`. `summ.py <out>` prints the tables. Outputs: `probe-strict-top20/`,
`probe-loose-top100/` (`stats.parquet`, `evidence.parquet`, `timing.parquet`). Run time 1.2 s, RSS 0.6 GB.
