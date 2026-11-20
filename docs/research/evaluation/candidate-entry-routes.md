# Candidate entry routes

Two single-change variants (finished 2026-11-19) that add a candidate route which bypasses the predicted fingerprint. Research asked for them on 2026-11-18, following [the public-essence review](../review/2026-11-18-public-essence.md). The user decides on submitting; nothing is submitted without the user's approval.

## Why

The predicted fingerprint gates the pool. The pre-ranker keeps the top 100 of about 2,400 structures in each 10 ppm window. Only the spectral and de novo lists add candidates without it. Each variant adds one route that does not use the fingerprint. Nothing else changes:

- no refit;
- no new feature column;
- the shipped scorer, rerank settings and union weights;
- the same joint v4 model.

New-list candidates get the "not listed" values in the list-membership columns.

## Parent

Both variants are built on the fast base, `outputs/kaggle/submission-base-fast`: submission 19's notebook (public .431, GLACIER v14 ranker) with the verified speed-ups. The user asked for the champion as parent. Every check compares a variant against the fast base's output on the same inputs.

Fast base checks:

- **Visible test:** .998, the same as submission 19. Every list that differs from submission 19's belongs to a molecule whose de novo output changed between the two runs. The joint step's GPU sampling is not reproducible: 73 of 400 molecules differed in their de novo lists.
- **Predict time:** 514 s against 920 s.
- **Predict RAM peak:** 17.2 GiB.
- **Forced GLACIER check** (`claverru/casmi-base-fast-check`): submission 19's code and the fast base on `casmi-pseudo-hidden-400`, the gate forced open, same de novo file.
  - All 400 top-25 lists are identical.
  - Predict time falls from 3,709 s to 2,217 s.
  - RAM peak rises from 11.7 GiB to 19.0 GiB.

## Variant A: analogue list

Overlay in `outputs/kaggle/variant-analogue-list/overlay`: `inference/analogue_list.py` (new), `pipeline.py`, `ranking.py`.

- **Search:** the analogue search (up to 80 library structures within 200 Da, spectral similarity clipped to 1) moves before candidate assembly.
- **Score:** every labelled and pool structure in the PoolIndex's 10 ppm window gets max over analogues of Tanimoto × similarity³. Tanimoto at or above .999 counts as the analogue itself and is zeroed. This is the existing `analogue_strong_foreign` form.
- **Selection:**
  - drop structures already in the spectral or fingerprint list;
  - take the 50 best with a score above 0;
  - name and dedupe them by key against every list, de novo included;
  - keep the first 25 as `MoleculeLists.analogue`.
- **Downstream:** candidates are added before the fragment-share pool, so they get explained shares. From there they pass through the same table, scorer, gate, GLACIER rerank and union as every candidate.
- **Caps:** no cap drops them. The candidate table has no cap. The rerank depth and the union act on the scorer's order, the same as for every other list.

## Variant B: GLACIER list

Overlay in `outputs/kaggle/variant-glacier-list/overlay`: `inference/glacier_list.py` (new), `pipeline.py`, `ranking.py`, `forward_rerank.py`, `predict.py`.

- **Which molecules:** every molecule with a measured spectrum under a GLACIER-listed adduct, whatever its gate.
- **Window:** all labelled and pool structures in the 10 ppm window, with the 3,000 closest by ppm kept.
- **Names:** come from the member-names store, at offset labelled count + pool id. The check kernel compares the store's keys with decoded pool names on 1,000 random ids before running.
- **Prediction:** GLACIER predicts each structure under the molecule's adducts and instruments at both energies.
- **Ranking:**
  - structures are ranked by the rerank statistics term alone, `statistics @ weights[STATISTICS]`; window structures have no scorer score;
  - structures with no canonical SMILES or no predicted peaks are left out;
  - the top 25 not already listed become `MoleculeLists.glacier`, filtered as in A.
- **Cache:**
  - the reranker is loaded once, before candidate assembly;
  - statistics are cached per (molecule, canonical SMILES) in `ForwardReranker.known`;
  - the rerank head and the same-formula union reuse them, so nothing is predicted twice.

## Checks

These catch breakage; they do not predict the board.

- **Kernels:**

  | Variant | Visible test | Stand-in |
  |---|---|---|
  | A | `claverru/casmi-analogue-list-check-visible`: base, A, A emptied | `claverru/casmi-analogue-list-check-pseudo`: base, A on `casmi-pseudo-hidden-400` |
  | B | `claverru/casmi-glacier-list-check-visible`: base, B | `claverru/casmi-glacier-list-check-pseudo`: base, B, B emptied on `casmi-pseudo-hidden-rerank` |

  B's stand-in is the hidden-load set: 389 of 400 molecules are reranked, against 197 in `pseudo-hidden-400`.
- **Inputs:** each kernel runs the joint step once, and every side reads the same de novo file.
- **Isolation:** an emptied variant (`LISTED = 0`) must reproduce the base. For B this also exercises the statistics cache.
- **Reads:** `read_check.py FOLDER visible|pseudo analogue|glacier` gives:
  - list sizes;
  - truths that enter only through the new list, and their ranks;
  - top-1 changes against the base;
  - MRR per side;
  - predict time and RAM peak.

  Truths come from the visible solution, `timstof-eval` and `e180-replay`.
- **Runtime limit:** 9 hours ([competition rules](../../metadata/competition.md)).

## Results

At the user's request both variants were submitted without the list checks: the stand-in kernels were dropped and the variant notebooks run directly.

- **Variant A**, submission 25 (`claverru/casmi-inference-analogue-list` v1):
  - **Visible test:** .998.
  - **Predict:** 719 s against the fast base's 514 s. RAM peak 17.5 GiB.
  - **Public:** .417, .014 below submission 19 (.431). The analogue candidates displace better ones under the unrefitted ranker.
  - **Hidden scoring:** 89 min against submission 19's 116 min.
  - **Post-hoc check, no bug found:**
    - The kernel log is clean.
    - The check uses the 327 visible molecules whose de novo output matched between the A and base runs.
    - With A's new structures removed, A's lists keep the base order on all 327. A only inserts candidates and leaves the existing ones' order alone.
    - Top-1 never changes. Visible MRR is level (.9975 both).
    - The new structures take 8.7 of the 25 slots per molecule on average (maximum 22; none in 2 molecules). The unrefitted scorer ranks them above many listed candidates, which pushes lower-ranked true answers down on the hidden set.
- **Variant B**, submission 26 (`claverru/casmi-inference-glacier-list` v1):
  - **Visible test:** .998.
  - **Predict:** 6,648 s against the fast base's 514 s, so the window predictions cost about 102 min. RAM peak 20.0 GiB.
  - **Public:** .400, .031 below submission 19 and .017 below A. Whole-window GLACIER candidates under the unrefitted ranker displace better ones more than A's analogues do.
  - **Hidden scoring:** about 169 min, against A's 89 min; the window predictions cost about 80 min on the hidden set.

## Verdict

Both entry routes lose on the board when added without a refit: A −.014, B −.031. New candidate routes need a ranker trained on the lists it serves.
