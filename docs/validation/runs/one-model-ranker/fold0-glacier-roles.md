# Ranker on the role-table GLACIER (2026-11-23)

Ranker runs on the stores of the [role-table GLACIER](../glacier-finetune.md): the truly clean read, the constant-rate
length run with cooldowns, match statistics, energy bands (submission 50) and ranker B.

**Predates the 2026-11-24 fixes.** These fold-0 reads were taken on packs, lists and adduct priors built before the
[class-3, adduct and read fixes](implementation.md#class-3-fingerprint-ranks-2026-11-24), so their local numbers may be
inflated; board scores are unaffected.

## Ranker on the role-table GLACIER (2026-11-23 evening)

The ranker trained on the role-table GLACIER's stores ([GLACIER fine-tune](../glacier-finetune.md)). Decisions are read
on **truly clean** molecules: never seen by the old GLACIER (`glacier-finetune-all-adducts-tail/held_out.parquet`)
and outside MassSpecGym, whose class-1 truths both GLACIERs memorised (882 read-fold molecules, 1,961 lists; half
of the old clean set, 1,631 of 3,161, was MassSpecGym). `fold0-full-e4`'s all-list numbers are leak-inflated and
are not used as a reference (user).

| Truly clean, against `fold0-full-e4` | Board-like ↑ | Class 1 novel ↑ | Class 2 novel undocumented ↑ |
|---|---|---|---|
| `fold0-glacier-roles-e4` (new GLACIER, no mask) | +.3 ± .4 | +1.2 ± .7 | +.0 ± .7 |
| `fold0-glacier-roles-drop5-e4` (plus MassSpecGym mask and 5% random GLACIER drop) | −.3 ± .4 | −.1 ± .7 | −.7 ± .8 |

The unmasked recipe is kept (better on every row, user). **Length** (`train_crossencoder.py fit` now runs a
3%-of-an-epoch warm-up then the constant rate, a full checkpoint and an in-loop board-like read every epoch with
MassSpecGym molecules excluded, a stop after two reads below the best, `--min-epochs`, `--resume` and
`--cooldown-from`; the cosine schedule is gone): `fold0-glacier-roles-constant`, up to 16 epochs, no stop before 5
(user; the first attempt stopped at 3 on a .0002 gap), resumed from epoch 3. In-loop references, 4 epochs cosine:
unmasked .606, masked .605. Constant reads: .600, .591, .600, .598, .602, .603, .597 for epochs 1-7; class 1 and
class 2 trade by .04-.075 between epochs at the constant rate (batches are well mixed: majority class 51% of a batch
against 45% at random), so the cooldowns decide. Cooldowns (`outputs/training/logs/ranker-cooldown-chain.py`): a
tenth of an epoch from the best two, a quarter and a half from the best; the best branch is scored on fold 0.
Constant reads .600, .591, .600, .598, .602, .603, .597, **.608**, .602, .602 for epochs 1-10 (stop at 10).
Cooldowns: epoch 8 + 0.1 .6076, epoch 6 + 0.1 .6069, epoch 8 + 0.25 .5992, **epoch 8 + 0.5 .6077 (picked,
`fold0-glacier-roles-cool-e8-0.5`)**. Against `fold0-glacier-roles-e4` (4 epochs cosine), points: truly clean
board-like +.1 ± .3 (class 1 −1.1 ± .8, class 2 +.6 ± .7); outside MassSpecGym board-like +.2 ± .1, class 2 novel
undocumented +1.3 ± .2, class 1 −1.7 ± .3 (no exact copy −3.0 ± .4), class 3 +.2 ± .1. Longer training moves the
class-1/class-2 balance toward class 2 at no net board-like gain; reads in `runs/fold0-glacier-roles-cool-e8-0.5/`.

**Next arm, match statistics** (`--match-statistics`; `outputs/training/logs/ranker-statistics-chain.py`, same
length and cooldown as the pick): the forward-peak match was a binary ±.01 Da hit plus the matched query height,
precision only. Added per candidate and condition: spectral entropy similarity, sqrt-cosine and the share of query
intensity explained (mean and maximum over conditions, into the scalar token), and per predicted peak the continuous
m/z error and the signed height difference (into the match features); checked on synthetic spectra (identical
spectra 1.0, 1.0, 1.0). **Result** (`fold0-glacier-roles-statistics-cool-e8-0.5`, epoch 8 + half-epoch cooldown like
the pick; reads in its run folder): in-loop board-like .6075 against .6077; paired against the pick, all lists
board-like +.0 ± .1 (class 2 novel undocumented −.3 ± .2, class 3 +.2 ± .1), truly clean +.3 ± .3 (class 1 +1.3 ±
.8, class 2 +.1 ± .6). Level: not adopted. Its constant-phase lead (.613 against .597 at epoch 7) was the class
swing and did not survive the cooldown. **Best checkpoints compared** (user, 21:50: a run's best checkpoint is its
candidate, epoch or cooldown; cooldowns did not beat the best constant epoch here): statistics epoch 7 against
baseline epoch 8, paired, all lists board-like +.3 ± .1 (class 1 +1.7 ± .2, class 2 novel undocumented +.7 ± .2,
class 3 −.7 ± .2), truly clean +.0 ± .4 (class 1 +1.9 ± .7, class 2 +.7 ± .7, class 3 −1.3 ± .4); reads
`runs/reads-glacier-roles/best-epochs-{all,truly-clean}.json`. A small gain on classes 1 and 2, paid in class 3.

**Energy bands** (`--energy-bands`, with the statistics; `fold0-glacier-roles-bands`, started 21:13): each
condition's query peaks also as a low band (≤ 30 eV, matched to the 20 eV predictions) and a high band (> 30 eV, to
the 40 eV ones), spectra without an energy in both, a band without spectra falling back to all
(`match_band_mz.npy`, `match_band_height.npy`, built by `query_arrays`, so the kernel builds them too; 18 s for the
hold-out set, the existing query arrays byte-identical; 37 and 43 peaks a band against 48 merged).
**Result:** constant reads .598, .598, .600, .602, .605, .604, .604, **.614** (epoch 8, the best of any run);
the half-epoch cooldown read .604, so the candidate is **epoch 8**
(`runs/fold0-glacier-roles-bands-constant/checkpoints/epoch-8.ckpt`). Against baseline epoch 8, paired: all lists
board-like **+.4 ± .1** (class 1 +1.3 ± .2, class 1 without an exact copy +.9 ± .2, class 2 novel undocumented +.6 ±
.2, class 3 −.1 ± .1; timsTOF +.8 ± .1); truly clean **+.4 ± .3** (class 1 +1.7 ± .7, class 2 +.2 ± .7, class 3
−.0 ± .4). Reads `runs/reads-glacier-roles/best-epochs-bands-{all,truly-clean}.json`. Unlike the statistics alone,
no class-3 cost. **Candidate for a board slot** (the kernel builds the band arrays itself through `query_arrays`;
ship with `GLACIER_CODE=live` and the role-table GLACIER at batch 128).
Submitted (user, 22:30): notebook `claverru/casmi-inference-ranker-glacier-roles-bands-e8` v2, mounts
`casmi-glacier-roles` (new) and `casmi-ranker-glacier-roles-bands-e8`, `--glacier-batch 128`, live code; commit run
from 22:33 (about 60 min), auto-submit; local visible replay skipped (user). Board due about 00:25.
Sub 50: visible .942 (41: .822; the visible truths are exact library copies, class 1), public .432: −.010 against 41
(.442), +.001 against 49 (.431), −.019 against 38 (.451); scoring 38 min. The fold-0 gain on truly clean molecules
(+1.3 ± .4 board-like against `fold0-full-e4`) reached the board as +.001 against 49. The live GLACIER code is not the
cause: sub 51 (sub 41 with that code only) scored .441, −.001 against 41.

Ranker B (`fold0-glacier-roles-bands-priors`, bands plus `--extra-priors`): best checkpoint constant epoch 8, in-loop
board-like .6143 against A's .6141; its cooldown (e8, half an epoch) .6080. Paired read against A not run yet.
