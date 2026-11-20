# Submission 18 audit (2026-11-17)

Read-only audit of `claverru/casmi-inference-gate-512-joint-v5-retrieval` v1 (.373) against submission 16 (.409).
Nothing was run; parquet and npz contents were not opened, so every number below is quoted from logs, JSON or docs.
Runs on the replay set are tracked in [the diagnosis page](sub18-diagnosis.md).

## Verdict

**Four confirmed mismatches between the local decision tables and the Kaggle path, all on the local side.** The
kernel itself is submission 16's code plus the blend line, with the intended weights, bank and JSONs.

1. The validation scores of the shipped `old` arm come from a scorer refitted on the new tables, not from v8.
2. The validation `blend_cosine` used the `ft-512-b3` encoder's probabilities; Kaggle uses the joint blend.
3. The shipped union weights were fitted on validation rows only, so on the inputs of 1 and 2.
4. The mined lists were cut by the gate's pre-ranker, not the refitted one that was shipped.

So the board-like .460 measured a pipeline that was not shipped. On the same joint tables, mined held out read
`old` .741, hybrid .765, `new` .781: the retrieval swap was flat against the `ft-512-b3` tables (.742 / .768 / .782)
and the shipped arm was the lowest of the three.

**Size.** The board bounds the ranker revert: submission 12 (v8 in both regimes, old-style union) scored .386 and
submission 15 (class-2 refit, merged-20) .389. Submission 18 is .013 below submission 12 with a better de novo model
locally. So about .03 of the −.036 belongs to changes 1–4, not to the scorer revert. Within those, finding 2's
flipped MIST weights and the unmeasured v8-on-joint-features read (finding 1) are the code-level candidates; the
timsTOF behaviour of the new encoder and MIST on unseen COCONUT structures are the distribution ones.

## Confirmed: local tables differ from the Kaggle path

All four are new in submission 18. The same scripts were faithful for submission 16, whose tables, scorer and
Kaggle encoder were all `ft-512-b3`.

### 1. The `old` arm's validation scores are not the v8 scorer

- **Where:** `scripts/adhoc/refit_coconut_class2.py:381-394`. For validation rows `old` is the `score` column of
  `sim/joint/v4-64/rerank/scored.parquet`; only the other rows get `gated_scores(old, frame)` with the v8 file.
- **What that column is:** `scripts/adhoc/probe_joint_novo_rerank.py:187` calls `rerank.scored(names)`, which is
  `scripts/adhoc/probe_forward_rerank.py:77-96`: a 5-fold refit of the matched and open scorers on the tables it is
  given (`folded_scores`). The file was written at 23:17 on the joint tables; `sim/joint-rerank.log` prints it as
  "cross-validated scorer", board-like .4516.
- **Kaggle:** the frozen v8 (`result/scorer.json` equals `glacier-rerank-v8/dataset/scorer.json`), fitted on
  `ft-512-b3` features.
- **Consequence:** v8 on joint + MIST features was never scored on validation. Classes 1 and 3 under v8 have no
  local read at all: mined rows are class 2 only and carry no de novo list.
- **Size:** unknown. On mined class 2, v8 alone reads .730 on the new features against .727 on the old ones, so class
  2 is not broken. The open-regime MLP on shifted `bernoulli`, `on_bit_log_p`, `tanimoto_top_bits` and de novo
  features is the unmeasured part; class 3 weighs .455.

### 2. `blend_cosine` on validation used the old encoder's probabilities

- **Where:** `refit_coconut_class2.py:597-603` reads `sim/joint/v4-64/bet4/encoder.npz`.
  `probe_joint_novo_rerank.py:321-345` builds it from the cache `forward-models/bet4-mist-512-b3/encoder.npz`
  (2026-11-14, `ft-512-b3`) and encodes only molecules missing from it. The file grew from 12.20 MB to 12.41 MB; the
  new part is 214 kB, about 13 molecules.
- **Those 13 differ too:** `chain-cpu2.sh` runs `joint-rerank` without the hook, so they are the joint encoder's
  bits without MIST.
- **Kaggle:** `forward_rerank.py:470-475` passes `molecule.probabilities`, which `pipeline.py:106-108` now sets to
  the .5 bits + .5 joint-MIST blend; `mist_features.py:138-140` averages it with the union MIST.
- **Consequence:** the union weights moved from submission 16's `mist_cosine` −.67 / `blend_cosine` +2.96 to
  **+4.22 / −6.27**. As fitted, the pair subtracts the `ft-512-b3` fingerprint from MIST. On Kaggle the second term
  is close to the first, so the pair nets to a penalty of roughly 2 on fingerprint agreement among same-formula union
  members [est.].
- **Size:** bounded on the mined rows, whose probabilities were blended correctly (`chain-cpu.sh`, `mined-blend`):
  the union adds +.011 there (.730 → .741), against +.015 for the earlier `old` arm (.727 → .742) and +.024 for the
  earlier `new` arm (.758 → .782). Mined rows are not timsTOF and not novel to the encoder.
- **Unverified:** `refit_coconut_class2.py:1120` substitutes all-zero probabilities for a molecule without an entry,
  which makes `blend_cosine` equal `mist_cosine`. Coverage needs the npz opened.

### 3. The shipped union weights were fitted on those validation rows only

- **Where:** `refit_coconut_class2.py:1379` (`"old": ("old", None, False)`) and `:1291-1294`: the `old` union fit
  takes validation rows, no mined rows.
- **Consequence:** every input that differs in findings 1 and 2 (`score`, `unscored`, `blend_cosine`) is in the fit,
  and no faithful row is. `unscored` went back from submission 16's .07 to 1.37; the earlier refit lowered it on
  evidence from mined COCONUT rows ([class-2 refit](../runs/class2-ranking/class2-coconut-refit.md#result-with-glacier-and-the-union)).

### 4. The mined lists used the gate's pre-ranker

- **Where:** `scripts/adhoc/mine_coconut_class2.py:382` loads `cli.bundle / PRERANKER`. The bundle is
  `outputs/bundles/joint-retrieval-sim`, whose `preranker.json` is hard-linked from the gate bundle
  (`build_joint_retrieval_bundle.py`, `linked`). `mined-lists` started at 22:48; the refit finished at 22:51.
- **Size:** small. The two weight sets are close (`bernoulli` mean −238 against −252, mass error −2.09 against −1.75).

### How the decision read on like-for-like rows

Mined held out is the only set scored with the shipped scorer on Kaggle-like features, and the three arms exist on
both table sets:

| Mined held out (512) ↑ | `old` (v8, old-style union) | hybrid (sub 16's recipe) | `new` |
|---|---|---|---|
| `ft-512-b3` tables | .742 | .768 | .782 |
| joint tables | .741 | .765 | .781 |

- Retrieval swap, same arm: −.001 to −.003.
- Shipped arm against submission 16's recipe on the joint tables: −.024. The `new` open scorer trained on mined-like
  rows, and the class-2 refit put its honest board value at +.005 to +.010; the board gave +.003 with merged-20.
- The write-up compared .741 with .742, the earlier `old` arm, which submission 16 did not ship.

Validation groups of the shipped arm (`sim/work/report.json`, subject to findings 1–3): class 2 COCONUT .707, not
COCONUT .739, class 3 novel .207. Submission 16's recipe on the earlier tables: .740, .675, .174. The board-like
gain sits in class 3 and non-COCONUT class 2, about 20% of the hidden class 2.

## Checked and consistent

- **Kernel code.** `diff -rq` of `result/code` between submissions 16 and 18: only `inference/pipeline.py`, by the
  blend line. `result/code` pipeline and `result/joint-code` `joint_novo.py` equal
  `outputs/experiments/joint-retrieval/kernel/`.
- **JSONs.** `result/retrieval-bundle/preranker.json` equals `probe-preranker-joint-sim/preranker.json`;
  `result/glacier-folder/rerank.json` equals `sim/work/weights/old/rerank.json`; `result/scorer.json` equals
  `weights/old/scorer.json` and GLACIER v8's.
- **Old code, new weights.** `joint.pt` holds the old predictor layout (`detection.*`, `gate_slope`, no
  `residual.*`), so the gate bundle's `encoder.py` / `bits.py` and the joint dataset's newer ones give the same
  logits (the residual loads as zero, `bits.py` `_load_from_state_dict`; `bit_readout` is `separate`).
- **Bank.** 2,539,608 rows on Kaggle and locally; 2,490,309 owned (manifest) = 2,422,823 + 67,486 held-out rows
  masked for validation (`finetune-layout.log`). Both sides use `structures-v2-8b38dd6ea23b`, so the gate's
  `memory.fingerprints`, `formulas` and `structures.parquet` line up with the joint owners. Bank spectra are embedded
  with their own timsTOF flag on both sides.
- **Table code.** `ranking.py`, `retrieval.py`, `analogues.py`, `fragments.py` in the snapshots that built the
  tables (`modular-pipeline/joint-novo/code`, `class2-coconut/code`) are identical to the kernel's.
  `forward_rerank.py`, `mist_features.py` and `mist/` of the refit equal the kernel's; GLACIER v8 and v10 share
  `mist.pt`, `glacier.pt`, `members.parquet` and `pool_keys.npy`.
- **Hook.** All five hooked steps log "joint MIST hook". It clamps at 1e-6, as `retrieval.py:290` and
  `ranking.py:218` do on Kaggle. `predict_formula` and the spectral queries do not read the logits.
- **Validation MIST.** Same functions as the kernel's joint step (`encoder_formulas`, top 4, `mist_fingerprints`,
  peak shifts applied); bf16 locally against fp16.
- **Pre-ranker.** Features, clamp and depth 100 match the refit's.
- **Regime gate on validation.** Open rows reranked: 1,427 of 2,026 on the joint tables against 1,487 on the
  `ft-512-b3` ones; mined open rows with GLACIER adducts 312 against 319. The gate moved about 3% of rows into the
  matched regime.
- **Commit log.** No fallback, empty list or shape warning. `glacier: 0it` is a tqdm bar without a total and appears
  in submission 16's log too. The first local pack check failed at 00:09 and passed on the rerun at 00:13.
- **Not verified:** the hooked steps ran `src`, whose `modeling/search.py` block sizes and `memory.py` chunk differ
  from the kernel's. The kernel's copy is the one submission 16 ran.

## Plausible, not confirmed

1. **timsTOF queries on the new encoder.** The spectral list zeroes the timsTOF input (`pipeline.py:94`), a choice
   validated on `ft-512-b3` / s3 only. `probe_spectral_dedup.py` does not zero it, and validation is mostly
   non-timsTOF. The regime gate (.90) and the matched scorer read these cosines, so on test spectra the gate may move
   much more than the 3% seen on validation.
2. **v8 on shifted features** (finding 1): classes 1 and 3 unmeasured.
3. **MIST on unseen COCONUT structures.** The blend lifted validation pre-ranker recall@25 by cosine from .731 to
   .826, the visible replay from .716 to .859 and mined held out by .003. Not a bug.

## Checks that would confirm

| Finding | Check | Cost |
|---|---|---|
| 1, 3 | Score `sim/joint/tables-64/tables.parquet` with `glacier-rerank-v8/dataset/scorer.json` (`gated_scores`) and report board-like, class 1, class 3 and the share of rows with `spectral_top` ≥ .9, next to the `old` column of `sim/work/scores.parquet` | CPU, seconds |
| 2 | Rebuild the validation `blend_cosine` from `sim/encoder-outputs.npz` (hooked, blended), apply the shipped `rerank.json` unchanged and reread validation | CPU plus cached GLACIER; MIST minutes |
| 1–3 | Rank the same validation and mined rows with submission 16's files (`class2-coconut/weights/submission-15`) on the joint tables | as above |
| 2, plausible 1 | Runs B and D of [the diagnosis](sub18-diagnosis.md#natural-product-timstof-result-1124-the-drop-reproduces) on the timsTOF replay, plus B with submission 16's `rerank.json`; log the share of molecules at `spectral_top` ≥ .9 under each encoder | already set up |
| change 1 | The prepared `submission-gate-512-joint-v5-only` (needs approval) | one submission |

The first row is the most informative: it is the only missing read of the scorer that was actually shipped.

## Pages this contradicts

- [Retrieval encoder swap](../runs/retrieval-encoder-swap.md#submission-18-2026-11-17-the-kernel-matched-its-design-the-local-tables-did-not): "no
  parity bug found" holds for the kernel, not for the tables.
- [Overnight log](../runs/overnight-2026-11-15.md#submission-of-the-night-of-2026-11-16--17-joint-retrieval-with-the-simulated-encoder-model):
  the column "`old` (v8 scorer, union refitted)" is v8 on mined rows only.
