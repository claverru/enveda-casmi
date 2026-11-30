# One-model ranker follow-ups: round 4 (2026-11-19)

**Set superseded (2026-11-20):** tier A (`held_out.parquet`, `probe-isomer-negatives-20k`) and the fold-0 validation draw are replaced by the hold-out of [data splits](../../../data/data-splits.md); the runs here used the old sets.

Round 4 of the tier-A [follow-ups](tier-a-followups.md), after [rounds 2 and 3](tier-a-rounds-2-3.md).

## Round 4 (2026-11-19)

Read-only round: code, docs, logs and queue scripts; nothing run, no parquet or array opened. Tags as in Round 2. Rules of
03:15: every arm is one change against `full-e4` at its mix, and it changes what the model sees.

### Why `own-reference-e4` keyed 11 of 300 lists

- **The 300 is not a class-1 count.** Validation has 46 class-1 molecules after `pin` (`pin-validation.log`,
  `arm-candidates-v4a-validation.log`) [local], and `Analogues` leaves the class-1 slots of every other molecule empty
  (`build_crossencoder_caches.py:489`) [code]. A slice of 300 of the 990 holds about 14 that can key, so 11 is high
  coverage; if it held all 46, it is 24% [inference]. The arm is not doomed on this number.
- **R4-0 (CPU, seconds), before reading the arm:** lists with a truth key over `cache.eligible(0, …)` on validation (46)
  and held-out tier A (933, 136 copies), with the key's similarity. This is R3-2, which has no result yet.
- **Real limits [code].** The 8 slots are the best of all labelled structures within ±200 Da by direct or shifted
  similarity (`analogues.WINDOW`), so relatives compete with the own reference. Each structure has one bank spectrum per
  polarity (`reference_rows`), not the row nearest the query's adduct. In classes 2 and 3 a key sits only on decoys.

### Where the evidence is missing

- **Class 1.** The loss is a reorder among labelled isomers (R3-1), and both scalar forms of the encoder cosine failed
  [local]. No labelled candidate is compared with the query peak by peak: its stream holds GLACIER's prediction only
  (`model.readouts`) [code]. Peak tokens with match bits are what the model reads (−5.9 points dropped) [local].
- **Class 2.** Nothing derived from GLACIER can split R3-4's pairs. Two sources are independent of it. Measured spectra
  of labelled decoys: a labelled isomer leads 46-69% of the rows where a COCONUT truth is beaten, and class 2 reads .63
  against .57 without labelled competitors [local, public gap]. Combinatorial fragments (the stack's `explained`,
  dropped by the design): +.037 on board class-2 rows as a feature, never tried on top of GLACIER; against it, FLARE
  gave +.2 points and late interaction is on the kill list [local].
- **Class 3.** No ranker arm (R3-3).
- **Only one arm clears .02 on the evidence in hand.** The two reads after it open an arm only if they show a difference.

### The arm: a labelled candidate shows its measured peaks in place of GLACIER's prediction (`reference-peaks-e4`)

- **Board value [inference].** 0 to +.04: the tims_ gap to the fast base is .116 × .22 of weight, plus the labelled
  decoys of class 2. Not kernel-ready: the kernel needs a static store and a lookup, no search stage.
- **Change.** Tokens are replaced, none added: design milestone 2 item 1, cut to "same adduct, else the prediction".
  - Stage `references` (`build_crossencoder_caches.py`, CPU, after `set`): from `memory_owners.npy` and the spectra
    memmaps (as `AnalogueIndex.from_rows`), per bank structure and condition class the two spectra of that adduct with
    the most peaks, the class's instrument first, 16 strongest peaks each. It writes the predicted store's layout
    (`peaks.py`): `reference/pair_rows.npy` (structures × `CONDITION_CLASSES`), `reference_mz.npy`,
    `reference_height.npy`, `reference_instrument.npy`, and `own_rows.npy` (molecules × classes: the truth's rows
    outside `banned.npz`, so an exact copy keeps its query spectrum).
  - `batches.ListBatches.predicted`: a row with `lists.bank` and a reference for the slot's class reads that store (the
    class-1 truth through `own_rows`) and returns `measured`. `structures["labelled"]` gives a sid's bank structure
    (`candidates.Registry.table`) [code; check it is `memory_owners`' id space].
  - `model.Ranker.predicted_tokens`: `energy_embedding` gets a third id for measured blocks, whose instrument embedding
    is the reference's own; `peak_matches` is unchanged. Flag `fit --reference-peaks`.
- **Worlds and rolled pass.** The truth of classes 2 and 3 has no `bank` flag (`candidates.py:413`) and keeps GLACIER;
  bans touch only the molecule's own structure (`worlds.banned_rows`), so decoys need no per-molecule rows [code]. The
  rolled pass keeps the peaks and recomputes the match bits against the partner, as for predictions.
- **Cost.** About 150 lines, CPU minutes on both sets, no extra token, one training. The kernel needs the store as a
  dataset file and skips GLACIER for those pairs: tell Submission once R4-1 leaves the arm open.
- **R4-1, printed by the stage.** Held-out class 1: the share of truths that get a same-adduct block, with and without
  a copy; the hit share of the truth's block against the labelled decoys', there and in class 2. The arm is closed
  only if few no-copy truths get a block or the hit shares do not differ.
- **Deciding read (held-out, not validation's 24 rows).** Class 1 first ↑ with a copy (.610), not lower without
  (.838); truth first ↑ on read 5's 122 (0) and the 447 (.727); class-2 novel (.752) and COCONUT (.669) not lower,
  with fewer lost lists won by a labelled candidate; then tims_ by source against .956.
- **Risks.**
  - For a no-copy truth the block swaps a same-condition prediction for a spectrum that is often from another
    instrument: hit@1 .564 across instruments against .934 within one kind [local, data review gap 4]. If no-copy
    falls, the fallback is the measured block beside the prediction (32 more tokens on labelled rows).
  - Measured blocks sit on the truth only in class 1 (17% of lists) and on decoys elsewhere, the `bank` trap; here
    the match bits differ. A close relative's measured spectrum also hits many of the query's peaks.
- **With `own-reference-e4`'s held-out read.** Up: this is its exploit (every labelled candidate, peaks instead of one
  key). Flat: still run it unless R4-1 closes it, since a key is not the family the model reads.

### Reads that could open a class-2 arm (CPU, no training)

- **R4-2, fragments on R3-4's 545 lists.** `fragments.fragment_masses` for truth and winner (≤ 2 cuts, H −2..+2,
  proton or adduct carrier): the measured intensity that only one of them explains, as R3-4 did for GLACIER. If the
  truth explains more, the arm is a candidate-keyed flag on each raw-peak memory token (`Attention.project_memory`, as
  the bit flags), from a CPU stage over about 4M tier-A structures [inference] that must be profiled first.
- **R4-3, match-bit correctness.** A predicted peak is matched only against the 4 × 32 token peaks (`store.RAW_SPECTRA`,
  `RAW_PEAKS_EACH`); cleaning keeps 100 (`max_peaks`), the hidden set has up to 16 spectra a molecule, and the stack
  matched every spectrum whole at its own energy (`forward_rerank.candidate_statistics`) [code, local]. Read: the share
  of the truth's predicted peaks that hit only a dropped peak, on validation. If material, `peaks.query_arrays` writes
  every cleaned peak for `model.peak_matches`; tokens are unchanged, and the kernel reuses `set`.

### Combinations and merges

- `own-reference-e4` and `analogues-e4` both up: Round 3's `analogues-identity-e4`. The arm above then replaces its
  identity band (the same evidence at peak level); D's bands are a different part, so D plus the arm.
- The arm up: one removal run of the three spectral scalars it supersedes.
- Prior dropout and bit noise are training-side, so the better of them combines with the arm. `full-multiplex-e4` is
  not a success to stack: held-out class-2 novel −1.2 and COCONUT −2.3 points [local].

### Round 4 reads and build (2026-11-19, 09:00–09:40)

Scripts: `build_crossencoder_caches.py references` (store and R4-1) and `read_ranker_round4.py` (R4-0, R4-2, R4-3, lookup
gate). All CPU.

- **R4-0, truth keys** (`keys`, analogues of v4a's bit world 0, Tanimoto ≥ SAME to the truth):
  - Held-out tier A: all 136 copies are keyed (median similarity .999, key in first place in 134). Of the 797 no-copy
    lists, 342 are keyed (.429, median .832).
  - Validation: 22 of 46 (.478, median .884).
  - So `own-reference-e4`'s 11 of 300 was a slice effect. The key reaches every copy.
- **Reference store** (`references`, pack v4): tier A has 357,199 structure × class blocks wanted, 257,109 with a
  same-adduct spectrum; 23,876 own blocks wanted, 4,174 with a spectrum outside `banned.npz`. Validation has 16,941 and
  12,247, 1,429 and 94. Files in `<set>/reference/`; per-list R4-1 rows in `reference/separation.parquet`.
- **R4-1, held-out tier A** (hit share: the block's peaks within .01 of a same-class peak token; best decoy is the
  labelled decoy with the highest share):

| Lists | n | Own block | Truth measured ↑ | Truth GLACIER | Best decoy measured | Best decoy GLACIER | Truth above best decoy, measured ↑ | Same, GLACIER only |
|---|---|---|---|---|---|---|---|---|
| Class 1, copy | 136 | 1.00 | .988 | .556 | .512 | .436 | .939 | .694 |
| Class 1, no copy | 797 | .383 | .696 | .541 | .525 | .450 | .760 | .636 |
| Class 2, COCONUT | 340 | — | — | .345 | .405 | .317 | .432 | .469 |
| Class 2, other | 1,688 | — | — | .591 | .533 | .459 | .596 | .698 |

  - In class 2, "truth above best decoy" compares the truth's GLACIER block with the decoys' measured blocks.
  - Validation reads the same way: 46 class-1 lists, all with an own block, truth .463 against best decoy .450.
  - **The arm stays open.** The doc's two closing conditions both fail. The hit shares differ strongly: copies go from
    .69 to .94 truth-above-decoy, no copies from .64 to .76. No-copy coverage is 38%, which is not few.
  - **The risk is in class 2.** Measured decoy blocks beat the truth's prediction more often, by 4 points on COCONUT and
    10 on the other lists. This is the `bank` trap the risks list names; the deciding read must show class 2 not lower.
- **R4-2, fragments on R3-4's 545 lists** (`fragments`, ≤ 2 cuts, H −2..+2, √intensity weights):
  - The truth explains .577 of the peak tokens and the winner .578. Only-truth .020, only-winner .020.
  - The truth explains more in 31% of lists, the winner in 22%, ties in 47%.
  - **No class-2 fragment arm**: combinatorial fragments do not separate these isomers either.
- **R4-3, match bits against dropped peaks** (`dropped`, validation, truth's GLACIER peaks over every condition, 40,601
  peaks):
  - .353 hit a peak token; .442 hit some cleaned peak of a same-condition spectrum.
  - So .089 of the predicted peaks, a fifth of all hits (.201), match only peaks that the 4 × 32 tokens drop.
  - **Material.** The R4-3 arm (match `model.peak_matches` against every cleaned peak; tokens unchanged) is open. It is
    not built.
- **`reference-peaks-e4`, queued** as runner jobs `47a-reference-peaks-smoke.sh` and then `47b-reference-peaks.sh`.
  - **Smoke** (profiler on tier A, compiled and eager): passes if the measured energy row moves, compiled steps/s and
    end-to-end steps/s are within 10% of `full-e4`'s profiles (4.94 and 4.34), and loader wait is under .05. Otherwise
    47b skips.
  - **Arm:** `arm reference-peaks-e4 v4 --reference-peaks`, then a held-out score and the lookup gate
    (`lookups.json`, full-e4 .610 / .838 / class-2 novel .752 / COCONUT .669 / class 3 .395).
  - **Code:** `references.py`, `ListBatches.predicted` (measured blocks and their instruments), `Ranker` (a third
    energy id, own instrument for measured blocks), and `fit --reference-peaks`.
  - Not in the kernel yet.

**Submission 27 (2026-11-19 04:21 CET, `claverru/casmi-inference-ranker` v1, `full-e4`):** commit run about 22 min (joint_novo 488 s, predict_ranker 776 s, RAM peak 17.5 GiB). The visible test reads .793, against .998 for the fast base. The visible test is exact-copy class-1 lookups, so this is the class-1 weakness at full scale. **Public .356**, .075 below submission 19 (.431); hidden scoring 43 min.

**What the board says.**
- Validation board-like (+2.9 points over sub 21) had the wrong sign.
- The pseudo-hidden check (−3.3 against the fast base) had the right sign but less than half the size.
- The visible test (.793 against .998) was the closest warning.
- Superseded by [ranker-board-diagnosis.md](board-diagnosis.md): class-1 lookups explain only about .02-.03; the larger part (about .04) is novel COCONUT class-2 truths missing from the ranker lists (listed .786 against .940 in sub 21's).
- Until a ranker run closes the visible-test gap, no ranker run goes to the board, and validation board-like cannot rank ranker runs on its own.
