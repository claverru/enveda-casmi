# Ranker board runs (2026-11-19)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](data-splits.md); the runs here used the old sets.

Runs and reads that follow the [ranker board diagnosis](ranker-board-diagnosis.md): the list-cut read, the fixes, the
held-out lookup and check-3 table, and each next arm with its deciding read. The gate and stop rules are in the
diagnosis.

## Step 3 results

**Check 1 (CPU, 2 min):** `read_list_cuts.py` on validation, `v4` pack probabilities (one joint encoder). Each cut is
the fingerprint part of the class-2 list; the spectral and de novo parts are the pack's. Output:
`outputs/experiments/one-model-ranker/list-cuts/novel-class2.json`. Sub 21 and the `v4` list reproduce the [diagnosis table](ranker-board-diagnosis.md#why-it-loses-on-the-board).

| Cut | All novel (349) ↑ | COCONUT (117) ↑ | Documented (143) ↑ | Fingerprint part |
|---|---|---|---|---|
| Sub 21's scored list (bar) | .926 | .940 | .986 | about 100 |
| Bernoulli 250 (`v4`, now) | .837 | .786 | .839 | 235 |
| **Pre-ranker 100** | **.934** | **.957** | **.986** | **97** |
| Pre-ranker 250 | .960 | .974 | .993 | 235 |
| Bernoulli 250 + pre-ranker 100 | .946 | .966 | .986 | 269 |
| Bernoulli 250 + every COCONUT and labelled structure of the window | .908 | 1.000 | .930 | 301 |

- **The weight-free cut fails.** It lists every COCONUT truth but misses documented ones (.930 < .986): documented
  truths need the PubChem priors. In the class-2 world the truth reaches the list only through its labelled entry, which
  stands in for a pool structure, so it counts toward the window cut only when its own COCONUT prior is set.
- **Chosen: the fast base's pre-ranker at 100, the smallest list that passes all three.** It replaces the Bernoulli cut
  (`lists.BernoulliCut` deleted; `Pool` loads `preranker.json` of `--structures`, the bundle the kernel already mounts;
  `DEPTH_LISTED` 250 → 100). Lists are about 140 fewer candidates, so GLACIER and training cost less.
- **Pack `v4-preranker-100`** on validation and tier A: `v4`'s encode outputs hard-linked, then pool (CPU: validation
  160 s, tier A about 25 min), names and candidates (CPU), predicted (GPU, only the missing pairs).
  `queue/45-arm-d.sh` was pinned to `--depth 250`, since `v4a` is a Bernoulli-250 pack.
- **Run `preranker-lists-e4`:** full-e4's flags on the new pack (`queue/46-preranker-lists-e4.sh`), then the decision
  read with check 3, a held-out score and `lookups`.

## Step 3 and 4 runs (2026-11-19)

Both on pack `v4-preranker-100`, full-e4's flags, 4 epochs; read with `read_ranker_decision.py` (check 3) and
`read_ranker_round4.py lookups` (held-out tier A, 933 class-1 rows, 136 exact copies).

| Read | full-e4 | `reference-peaks-e4` (v4) | `preranker-lists-e4` | `reference-peaks-preranker-e4` | `all-peak-matches-e4` | `own-timstof-reference-e4` |
|---|---|---|---|---|---|---|
| Check 3 all novel, points (better / worse) ↑ | −2.7 (77 / 91) | n/a | +2.4 (81 / 69) | +1.2 (84 / 72) | +2.9 (88 / 72) | **+4.7 (93 / 58)** |
| Check 3 COCONUT ↑ | −10.5 (20 / 43) | n/a | −2.1 (20 / 35) | −3.4 (24 / 32) | −1.9 (23 / 34) | **+0.1 (25 / 32)** |
| Check 3 documented ↑ | −10.6 (19 / 43) | n/a | −0.9 (20 / 28) | −1.5 (24 / 24) | +0.5 (26 / 24) | **+2.6 (25 / 20)** |
| Held-out class 1 first, copy ↑ | .610 | .676 | .603 | **.721** | **.728** | .676 |
| Held-out class 1 first, no copy ↑ | .838 | .834 | .824 | **.856** | .848 | .802 |
| Held-out class 2 novel MRR ↑ | .752 | .765 | .773 | **.778** | **.779** | **.793** |
| Held-out class 2 COCONUT MRR ↑ | .669 | .690 | .713 | **.714** | **.734** | **.758** |
| Held-out class 3 MRR ↑ | .395 | .398 | .406 | .405 | **.406** | **.407** |
| Validation board-like ↑ | .449 | .435 | .453 | .443 | .442 | .429 |

- The new lists pass check 1 (listed .934 / .957 / .986) and turn check 3 positive on all novel rows; COCONUT stays
  slightly negative in both runs.
- Both fixes together are the best run on every held-out read; validation's 24 class-1 rows disagree, as for
  reference peaks alone.
- `all-peak-matches-e4` (R4-3, both fixes plus match bits against every cleaned peak, `match_*.npy`: per
  condition slot the merged cleaned peaks of all its spectra, up to 256): the best class-2 run (check 3 all +2.9,
  documented positive, COCONUT −1.9; held-out COCONUT .734) and level on class 1 (copy .728, no copy .848 against
  .721 / .856). Profile −4.6% compiled, −1.6% end to end against reference peaks; the fit took 382 s against 302 s.
- Not yet run: checks 2 and 4 (visible test, pseudo-hidden) need the kernel to load the reference store and the
  pre-ranker cut.
- `own-timstof-reference-e4` ([lookup arms](ranker-lookup-arms.md); set `tier-a-own-timstof`: tier A plus 6,267 own-reference rows, 5,541
  train and 726 held-out, built by `build_crossencoder_lists.py own-reference` and `build_crossencoder_caches.py
  merge`; tier A's lists in all three classes are unchanged, the rows have class-1 lists only; 1,701 steps against
  1,212, class shares unchanged; fit 370 s): **closed on its deciding read.** It learns the new lists (first on the
  726 held-out own-reference lists .978, against .453 for `all-peak-matches-e4` on the same lists) but loses the
  lookups it was meant to fix. Copy first .676 against .728, `enveda-180` copies 42 of 79 against 46, other copies
  50 of 57 against 53. No copy .802 against .848: `enveda-180` .945 against .962 (474), other libraries .597 against
  .688. Class 2 rises instead (check 3 all +4.7, COCONUT +0.1 points but 25 / 32 by counts, documented +2.6;
  held-out COCONUT .758, novel .793), and validation class 1 falls to .649 (board-like .429). Read: the easy own-copy
  lists, a third of the class-1 draw, teach "a labelled leader with matching measured peaks is the truth"; the
  copy losses are unlabelled same-formula winners, which this does not address, and lists whose only references
  come from other libraries lose. The class-2 gain is a side effect, not the arm's target. Its store also covers the
  8,459 labelled (structure, class) pairs of the pre-ranker lists that tier A's store, built from `v4` lists, left
  to GLACIER (2.4%), a small confound for both reads.

## Lookup arms

The arms after the run table, each with its design, deciding read and result (own timsTOF references, single-spectrum
blocks, one class-1 list per structure, the lost-copy cue and `own-reference-e4`), are in
[ranker lookup arms](ranker-lookup-arms.md).

## Labelled means referenced, and the local kernel replay (2026-11-19)

**Change.** Labelled now means referenced in class-1 lists. A class-1 truth with no unbanned bank spectrum of the query's adduct, in any of the query's condition classes, reads as unlabelled:
- `bank` is off, so it gets no measured block;
- its spectral listing is removed and the other candidates are re-ranked;
- it drops out of the list if spectral was its only source.

Where it lives: `store.unreferenced_molecules` and `unlabelled_truths`, applied when `Cache` loads world 0 with reference peaks. No cache changed on disk.
- Tier A: 4,161 of 7,147 class-1 truths are affected (1,849 were spectral-listed). No copy is affected.
- 37 truths leave their lists, and 5 held-out lists lose their truth.
- Classes 2 and 3 are unchanged (checked), and so is the kernel, which scores class 2 only.

Run `labelled-means-referenced-e4`: root `tier-a-own-timstof`, `v4-preranker-100`, `--reference-peaks`, single-spectrum blocks.

**Kernel replay.** `scripts/adhoc/replay_ranker_kernel.py` runs `predict_ranker.py`'s stages on CPU over the 158 pseudo-hidden tims_ molecules, with the check kernel's own joint_novo lists. Run time is about 20 min, most of it GLACIER on CPU; each further checkpoint takes about 1 min. Output is in `outputs/experiments/one-model-ranker/kernel-replay-tims`.
- It reproduces the Kaggle check: `all-peak-matches-e4` tims_ .634 (kernel .635) and `full-e4` .840 (kernel .840).
- So it is the local stand-in for check 4's tims_ half.

| tims_ (158) MRR@25 / first ↑ | All | np-examples (59) | Spike-ins (99) |
|---|---|---|---|
| Base (Kaggle) | .956 | | |
| `full-e4` | **.840** / .741 | **.889** / .814 | **.811** / .697 |
| `all-peak-matches-e4` | .634 / .500 | .840 / .746 | .511 / .354 |
| `single-spectrum-blocks-e4` | .472 / .323 | .612 / .475 | .389 / .232 |
| `labelled-means-referenced-e4` | .566 / .405 | .713 / .542 | .478 / .323 |

Held-out tier A, re-read with the new lists ("referenced" means the truth keeps an own block):

| Read ↑ | `single-spectrum-blocks-e4`, old lists | same, new lists | `labelled-means-referenced-e4` |
|---|---|---|---|
| Copy first (136) | .743 | .743 | .728 |
| No copy, referenced (305) | .597 | .597 | .610 |
| No copy, unreferenced (492) | .949 | .793 | .799 |
| Own-reference first (726) | .894 | | .861 |
| Check 3 all / COCONUT / documented (validation) | +5.2 / +2.8 / +3.9 | | **+5.9 / +5.0 / +3.9** (COCONUT 27 / 28) |

**Verdict.**
- The fix is right but not enough. It recovers .094 of tims_ MRR over the same model family (.472 → .566), and check 3 is the best yet. But tims_ stays .27 below `full-e4` and .39 below the base.
- The remaining failure is the labelled truth with a measured block. Held-out "no copy, referenced" is the closest local row group, and it stays near .60 in every run.
- Every reference-peaks run since `full-e4` lost the kernel's tims_, and the runs with the best local lookup reads lost the most (single-spectrum). Local class-1 reads did not predict the kernel, so from now on rank lookup arms on the replay.
- The likely cause is the training draw. Labelled candidates with measured blocks are almost always decoys: classes 2 and 3 hold .83 of lists and every labelled candidate there is a decoy. In the hidden set, most tims_ truths are labelled.
