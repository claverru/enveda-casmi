# Ranker class 1 on the kernel replay (2026-11-19)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](../../../data/data-splits.md); the runs here used the old sets.

Class-1 arms judged on the local kernel replay of the 158 tims_ pseudo-hidden molecules
(`scripts/adhoc/replay_ranker_kernel.py`, work directory `outputs/experiments/one-model-ranker/kernel-replay-tims`;
it matches the Kaggle check within .001). Check 3 against sub 21 comes second. Earlier lookup arms are in
[ranker lookup arms](lookup-arms.md); the board diagnosis is in [diagnosis](board-diagnosis.md).

## Why the ranker loses tims_ class 1 (read, CPU)

`scripts/adhoc/read_replay_class1.py` scores every candidate of the replay's class-2 lists for each checkpoint and
reads the truth, the winner and the full-resolution best cosine of their bank spectra against the query. Output:
`outputs/experiments/one-model-ranker/replay-class1/`.

- **The lost truths lead on every channel.** In lost spike-in lists the truth is the spectral leader (encoder cosine
  .96), fingerprint first and the top de novo sample, for all three runs. The winner is mostly an unlabelled
  same-formula pool candidate, absent from the spectral list (full-e4: unlabelled in 29%, all-peak-matches-e4 in 74%).
- **The model learned to step over such leaders.** In tier-A training lists, a spectral leader at cosine .95 or more
  that also leads on fingerprint and de novo is the truth in 93% of class-1 lists (1,095) and in none of the class-2
  or class-3 lists (259 each). Those class-2 leaders are real positional isomers: same formula, median Tanimoto .68 to
  the truth, mostly small `enveda-180` and `pluskal_ms2` molecules. Under the training draw the posterior is about .6.
- **Training class 1 rarely looks like test class 1.** 3,642 of the 6,217 class-1 training lists are timsTOF lists
  without an exact copy. There the truth is the spectral leader in 12%, and at cosine .95 or more in 0.4%, because
  an `enveda-180` molecule rarely has a reference left after its own query rows are banned. On the replay's tims_
  class 1 the truth leads in 94%, and at .95 or more in 80%.
- **Measured peaks add a second decoy cue.** A labelled candidate with a measured block is a decoy in every class-2 and
  class-3 training list, so measured peaks made the lost leaders look more like decoys (all-peak-matches-e4 .634).
- **Full-resolution similarity does not separate these.** The lost truths' best full-resolution cosine is .83 to .87:
  they are new measurements, not copies. reviewer's look-alike twins read about .94. Proposal 2 cannot help tims_
  class 1 and is not run.

## Arms

| Arm | Change | tims_ replay MRR / first ↑ | Spike-ins (99) | Check 3 all / COCONUT ↑ | Verdict |
|---|---|---|---|---|---|
| `all-peak-lists-e4` (base) | pre-ranker 100 lists, all-peak matches, no measured peaks | .822 / .709 | .780 / .646 | +3.1 / −2.3 | base |
| `own-timstof-lists-e4` | the base on `tier-a-own-timstof`: 5,541 training class-1 lists where another `enveda-180` measurement stays in the library (truth spectral leader in 90%, against 44% in the other class-1 lists) | .830 / .728 | **.826 / .737** | **+4.8 / +1.7** | partial: spike-ins +.046, np-examples .892 → .836 |
| `own-timstof-own-reference-e4` | `own-timstof-lists-e4` plus `--own-reference` (the analogue key with its full-resolution raw-peak similarity; the replay set got its analogues on CPU) | .815 / .709 | .774 / .657 | +4.0 / +1.5 | no: np-examples back to .883, spike-ins down |
| **`referenced-class1-e4`** | `own-timstof-lists-e4` with class-1 training lists limited to truths with a same-adduct unbanned reference (8,084 of 11,756) | **.889 / .816** | **.870 / .788** | **+5.5 / +2.8** | best so far; np-examples .922 |
| `referenced-class1-tier-a-e4` | the same rule on plain tier A, without the own-timstof rows (2,545 class-1 training lists) | **.907 / .848** | .875 / .798 | +2.0 / −4.0 | class 1 best (np-examples .961), class 2 below the bar |

- **`own-timstof-lists-e4`.** The re-measured class-1 lists fix the spike-ins: 12 of the 99 move up. np-examples fall
  because exact copies slip: the nine np-examples molecules that drop all have the truth as spectral leader at .97 to
  .99, and seven have a full-resolution cosine of .99 to 1.000. They lose to unlabelled pool candidates. The 942
  exact-copy lists are diluted by the 5,541 new ones, and the encoder cosine (.98) does not mark "identical". The
  own-reference key carries the full-resolution similarity: 28.5% of the tims_ molecules have a library analogue at
  .99 or more.
- **`own-timstof-own-reference-e4`.** The full-resolution key wins back the copies (np-examples .836 → .883) and costs
  the re-measured spike-ins (.826 → .774), whose best key is about .84: a high-but-not-identical key reads like the
  class-2 look-alikes. Not adopted. The kernel would also need the bank spectra uploaded to build analogues.
- **Next: class-1 training lists need a referenced truth.** `has_reference` accepts any unbanned own spectrum, of any
  adduct. 3,672 of 11,756 class-1 training lists have no same-adduct reference, and their truth leads the spectral list
  in 10%; the other 8,084 lead in about 90%, like test class 1 (94%). `Cache.trainable` now requires a same-adduct
  unbanned reference for class 1 (`same_adduct`, from `own_rows.npy`); scoring eligibility is unchanged and the class
  shares stay.
- **`referenced-class1-e4` and `referenced-class1-tier-a-e4`.** Requiring a same-adduct reference is the largest
  class-1 gain of the line (+.059 and +.085 on tims_ against `all-peak-lists-e4`). Without the own-timstof rows class
  1 reads higher (.907; np-examples .961 against the base's .956 overall), but check 3 falls below the bar (COCONUT
  −4.0, 20 / 34): the 5,541 own-timstof lists help class 2. With them, `referenced-class1-e4` holds check 3 at its
  best (+5.5 / +2.8) and reads .889. It is the candidate. The gap to the base is now about .07, mostly spike-ins (.870).

## Why arm 3 wins class 2 and arm 4 wins class 1 (read, CPU)

An epoch is the number of unique training molecules over the three pools (`batches.training_plan`). The own-timstof
rows add 5,541 molecules, all class 1, so they change how often everything else is drawn:

| | Arm 3 `referenced-class1-e4` | Arm 4 `referenced-class1-tier-a-e4` |
|---|---|---|
| Steps (4 epochs) | 1,680 | 1,201 |
| Class-1 training lists | 8,084 | 2,545 |
| Class-2 and class-3 draws over 4 epochs | about 35,700 | about 25,700 (−28%) |
| Exact-copy draws over 4 epochs (942 copy lists) | about 1,570 | about 3,590 (2.3×) |

- **Class 1:** on the replay, 19 of the 158 tims_ molecules rank differently. 5 of the 6 np-examples favour arm 4,
  3 of them exact copies (full-resolution cosine at least .99). The 13 spike-ins split 7 / 6. So the class-1 gap is
  the copies, diluted by the own lists.
- **Class 2:** the own lists are class 1 only, so their class-2 gain most likely comes from the extra class-2 and
  class-3 draws. That fits the epoch sweep on the v4 lists, where class 2 rose with length (e4 .565, e8 .588) while
  class 1 fell. A length run would separate the two, but it is outside the rules; the arm below tests it with data.
- **Arm 5, `own-rows-class23-e4`:** the own rows join the class-2 and class-3 pools instead of class 1
  (`candidates --own-rows class23`; root `tier-a-own-c23`, with a masked de novo draw for the rows). That gives arm
  4's class-1 pool, with copies concentrated, and arm 3's epoch size, with the extra class-2 draws.

### Arm 5 result

| Run | tims_ class 1 vs fast base (MRR) | np-examples | Spike-ins | Check 3 all / COCONUT vs sub 21 |
|---|---|---|---|---|
| **Fast base (champion)** | **0 (.956)** | **1.000** | **.930** | about 0 |
| Arm 3 `referenced-class1-e4` | −.067 (.889) | .922 | .870 | **+5.5 / +2.8** |
| Arm 4 `referenced-class1-tier-a-e4` | −.049 (.907) | .961 | .875 | +2.0 / −4.0 |
| Arm 5 `own-rows-class23-e4` | **−.038 (.918)** | .958 | **.894** | +1.6 / −3.4 |

- **Class 1:** arm 5 is the best ranker so far, with spike-ins at .894. Copies are concentrated, as in arm 4 (np-examples
  .958), and the class-1 pool is drawn 1.4× more often per epoch.
- **Class 2:** check 3 did not recover, so arm 5 fails its class-2 bar. The arm did not add what arm 3 adds. The own
  rows now take about 28% of the class-2 and class-3 draws, so the original tier-A class-2 lists are drawn about
  6,400 times an epoch, as in arm 4. Arm 3 draws them about 8,900 times.
- **What the arms say together:** class 2 follows how often the original class-2 lists are drawn, and class 1 follows
  how concentrated the class-1 pool is. With the class shares fixed, the only lever left that gives both is training
  length on plain tier A (arm 4's data at arm 3's 1,680 steps, or more). That is outside the rules (no epoch runs),
  so it is the user's call. No further arm is queued.
- `candidates --own-rows class23` stays as the switch that built arm 5's root (`tier-a-own-c23`); the default
  (`class1`) is unchanged.
