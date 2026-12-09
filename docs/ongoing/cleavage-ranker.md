# CleavageRanker: peak-indexed cleavage-grounded top-25 isomer ranker

Ranks the same-formula isomers of a top-25 list from physics: each query peak is tied to the candidate fragment that
explains it, and a listwise model reads those peak–fragment pairs. Worktree `../enveda-CASMI-cleavage-ranker`, branch
`idea/cleavage-ranker` (off `idea/graph-isomer-pretrain`). Status: v1 trained and read locally 2026-12-08
([v1 results](#v1-results-2026-12-08)); v2 trained and read locally 2026-12-08
([v2 results](#v2-results-2026-12-08)); a gated S98 post-step is built and staged for Kaggle, not uploaded or
submitted ([Kaggle post-step](#kaggle-post-step-on-s98)). Untested on the board: local reads only catch breakage, the
board decides.

## Cleavage engine

`src/enveda_casmi/ranking/cleavage.py`, on the store's heavy-atom graph (`graph_of`, H from `graph_hydrogens`), so
fragment bitmasks and cut bonds index the GraphEncoder's atoms and pairs directly.

- **Fragments:** a BFS spanning tree; each non-tree bond gets a random 64-bit label and each tree bond the XOR of the
  labels of the non-tree bonds whose cycle crosses it. Label 0 marks a bridge (1-cut, both sides); equal non-zero
  labels mark 2-edge cuts inside a ring block (both sides); every pair of bridges gives its internal fragment.
  Fragments are deduplicated by atom bitmask, keeping the simplest cut, and listed simplest first (1-cut, then ring
  pair, then bridge pair). Exact float64 neutral masses from the atoms' own hydrogens. A molecule with no fragment
  (3-edge-connected, e.g. cubane) has no cleavage and is never a candidate. A ring pair's two cuts are stored by (bond
  order, ring flag), and each cut bond is oriented (atom inside the fragment, atom outside).
- **Query peaks:** per spectrum, peaks below precursor − 2.0, base-peak normalised, scored by sqrt(relative
  intensity); peaks of all spectra within tolerance merged (same polarity), the strongest 64 kept, each with its
  source spectrum and position (for the backbone token) and its adduct's fragment-ion shifts (H+ or −H+, plus Na+,
  K+ or Cl− for those adducts).
- **Matching:** tolerance max(20 ppm, 0.015 Da), δH ∈ {−2..+2}; the best fragment per peak by (cut kind, |δH|,
  |Δppm|). Tolerance and neutral losses are unchanged in v2 (a wider tolerance and generic −H2O/−CO/−NH3/−CO2 losses
  were probed and hurt the true-zero-leak margin).
- **Features per (candidate, peak), 14:** explained, cut kind one-hot (3), δH/2, Δppm/20, log1p multiplicity,
  fragment atom share, cut bond orders/3 (2), cut-bond ring flags (2), share of the list's candidates explaining the
  peak, and (this candidate's cut kind − the list's simplest)/2. Unexplained peaks carry Δppm at the clip (5).
- **Fragment hits (v2, `fragment_hits`):** for each of a candidate's fragments, whether any of its ions (any δH)
  matches any query peak, and the highest matching peak score (`frag_obs`, sqrt relative intensity).
- **Precursor survival (v2, `precursor_survival`):** per spectrum, the strongest peak within tolerance of the
  precursor over the base peak, before the query drops it; per list the mean, the maximum and log1p(spectra).
- **Speed (CPU, 2,000 pool SMILES, median 17 heavy atoms):** 0.14 ms parse, 0.18 ms enumeration (median 80
  fragments, max 242), 0.04 ms matching per candidate.

## S98 out-of-fold scores

`scripts/adhoc/score_s98_oof.py` → `outputs/experiments/cleavage-ranker/s98-oof/f{f}-i{i}.parquet`. Fold f's
hold-out molecules of inner fold i are scored by `ranker-wt-full-blind-inner{i}-units/unit{f}.ckpt` (S98's inner
ranker i, which trained on all five packs except inner fold i, with unit f's bit table), forward only in bf16, on the
molecule's chosen list (class 2, else 1, else 3, where the truth is listed; no class-3 list has a listed truth in the
cache, so every chosen list is class 1 or 2). Checks: each checkpoint's `read_fold` is i and `unit` is f, its recipe
equals inner 0's apart from the schedule (`steps`, `steps_per_epoch`, `shares`), its bit table equals fold f's pack
`bit-embedding.npz`, and the state dict loads strictly into the live `enveda_casmi.crossencoder` ranker. Inner folds
are grouped by 14-character key in all five folds (0 keys in two inner folds) and no key spans two outer folds, so no
ranker saw the structure it scores.

- **Parity:** on fold 0's 427 class-2 lists of the angle-b read, OOF MRR@25 .829 against S94's read .827, 98% of truth
  ranks identical; all 10,592 fold-0 inner-0 class-2 lists .812.
- **Coverage:** 320,796 hold-out molecules, 303,437 scored (17,359 have no listed truth); blocks disjoint, one truth
  row per list, 0 non-finite scores.
- **Cost:** 1,074 s of GPU scoring for the 25 blocks (39-49 s each, RTX 3090), ~25 min wall with checkpoint and cache
  loads.
- **Scope of "out of fold":** the S98 ranker side is strictly out of fold. The upstream inputs inside each
  `fold{f}-definitive` pack (joint predictions, GLACIER peaks) were not re-audited here; the fold-0 forward-model leak
  note concerned earlier GLACIER weights.

## Data

`src/enveda_casmi/ranking/dataset.py`; cache `outputs/experiments/cleavage-ranker/data-v4` (`prepare`).

- **Training:** fold 1-4 `definitive` hold-outs scored in `s98-oof` (the truth's structure-table SMILES must have a
  fragment, and the list hold at least 5 rivals or top-ups). Molecules whose `metric_key` is in fold 0,
  `bench-ood-keys`, bench-main or bench-ead-confirm (`metric_key`, `metric_key_rdkit26`, `raw_ik14`) are dropped, and
  those keys never appear as decoys. Rivals: same formula as the truth, non-novo, deduplicated by key keeping the best
  S98 rank, ordered by S98's out-of-fold score, top 107, each with its S98 rank and score in the whole scored list (the
  truth's too), and a documented flag (COCONUT or labelled rows of the key). Sampling weight `1 / rows of the key` (structure balance), × 0.4 for `enveda-180`, × 2 for COCONUT;
  an epoch draws as many lists as there are keys.
- **Decoys per list (24, resampled each time), four buckets filled in order:** a derivative bucket of up to 4
  regioisomers (`--derivative-decoys`): an inverse then a forward `TRANSFORMS` edit of the truth and of S98's top-2
  same-formula rivals, up to 2 per seed, used only when at least two seeds yield products, equal shares per seed
  (`4 // seeds filled`, capped by the smallest yield; so the truth is never the only hub), with the rival seeds
  forced into the list; its slots are reserved first. Then hard 12 (the forced seeds plus random rivals from the
  first 25 same-formula rivals in S98 order), documented 4 (rivals with COCONUT or labelled rows, then FormulaIndex
  COCONUT top-ups), broader 4 (random from ranks 26-107), and any room left from all rivals at random, then top-ups.
  Prepare adds up to 16 top-ups per formula to lists with fewer than 4 documented rivals or fewer than 24 rivals.
  "S98's top-25 same-formula rivals" means the first 25 of the same-formula list, not the same-formula rows inside
  S98's overall top 25; the stored overall rank keeps the other reading available. 15% of lists are cut to 6-24
  candidates, and a short list drops the derivative bucket when it and its seeds do not fit; order is random. Mix on
  400 sampled training lists (`--derivative-decoys`): per list 12.48 decoys from the first 25 rivals, 7.39 from ranks
  26-107, 2.09 derivatives, .05 top-ups, 5.84 documented (overlapping the others); derivatives 0 / 2 / 3 / 4 in 102 /
  76 / 203 / 19 lists; 2.8% of lists hold a top-up.
- **Spectra per list:** 55% one, else 2-8 at random; 30% collision-energy dropout per spectrum; ±10% intensity jitter.
- **Validation:** 2,048 fold-0 molecules (1,024 COCONUT, 1,024 not, no `enveda-180`, no bench keys, at least 24
  rivals, one per key), truth + S98's top-24 same-formula rivals, the first 8 spectra, fixed order. Three sets are
  built once per run (8 workers, ~35 s) and reused: real, swapped (each list gets the next list's spectra, matching
  recomputed) and blind (peaks removed, precursor and metadata kept). Swapped and blind top-1 are also split by
  COCONUT and other truths (`val/swapped_coconut_top1`, `val/swapped_other_top1`, `val/blind_coconut_top1`,
  `val/blind_other_top1`), so a documented-structure prior shows on either side.
- **S98 #1 and S98-wrong:** inside the final list, the candidate with the best S98 rank among the non-truth
  candidates is S98's rival; the list is S98-wrong when that rival outranks the truth. `val/s98_wrong_pref` is the
  share of S98-wrong lists where the truth's logit beats that rival's; the evaluator's pairwise table uses the same
  rule on seat order.
- **data-v4 stats:** 236,154 training lists (the same molecules as data-v3), 2,048 validation (same keys as data-v3),
  8.44M structures; 0 key overlap with fold 0 and every bench after exclusion. 97.1% of training lists have at least
  18 rivals, 96.0% at least 24 (median 102); S98 ranks the truth above every same-formula rival in
  90.4% of training lists, and 19.7% of validation lists are S98-wrong. Truth-to-rival Morgan (r2, 2048) Tanimoto over
  the first 24 rivals, median over 2,000 training lists: max .579, mean .315 (data-v3 on the same code: .575, .328), so
  S98's rivals are no closer to the truth by fingerprint than the bernoulli rivals.
- **Batches:** the sampler groups lists by padded width (16, 24, … 80; a list's candidates share the truth's heavy-atom
  count): 4 lists per micro-batch below width 64, 2 from 64. 24 loader workers, unordered delivery, list caches
  capped at 2,000 entries per worker.

## Model

`src/enveda_casmi/ranking/model.py`. GeMS-A `SpectrumBackbone` (dim 512, 3 peak layers) and the width-384
isomer-pretrained `GraphEncoder`, both trained. In training steps the encoder's forward is compiled with fixed
shapes (`torch.compile`, `dynamic=False`) over every candidate slot (lists × 25, width): 9 shapes. Empty slots carry
a one-atom dummy graph, because an all-masked graph gives NaN outputs and NaN weight gradients; their outputs are
dropped. Without gradients (validation, the frozen phase) the eager encoder runs its fused Triton attention kernel.

- **Inputs:** peak tokens (backbone token of each query peak → 256); query vector (mean precursor token → 384);
  spectrum context `ctx` (256) from the mean of each spectrum's precursor/adduct/energy context plus the 3 survival
  features.
- **Fragment vector:** mean of the fragment's atom states + the sum and absolute difference of its two oriented
  cut-bond pair states + graph scalars, plus `ctx_to_frag(ctx)`.
- **Forward fragment head (replaces v1's unconditioned lability head):** from the conditioned fragment vector, an
  existence logit and an intensity logit; `p_exist` = sigmoid, ŷ = sigmoid (predicted sqrt relative intensity). Run
  on each candidate's first 128 fragments in engine order (bridges, then ring pairs, then bridge pairs; 51.75% of
  truths have more, and the cut keeps 99.7% of bridges and 87.3% of ring pairs on 500 fold-0 truths) and on the
  fragment matched to each query peak, searched over all fragments. The kept set never looks at the spectrum: picking
  matched fragments first inflated the kept bridge pairs' hit rate from .11 to .60, so the head learned the wrong
  lability order and the pool differed between real and blind spectra. Trained on the truth's 128 fragments: BCE of
  existence against `frag_hit` and Smooth-L1 (β .1) of ŷ against `frag_obs`, each as the mean of the positive mean
  and the negative mean, and 1 − cos(ŷ, `frag_obs`) on truths with at least one hit; weight .5 (`train/fwd_loss`, `val/fwd_bce`,
  `val/fwd_int`, `val/fwd_cos`).
- **Observed peak tokens (64):** peak token + (explained) fragment vector and its (logit, p_exist, ŷ), or a learned
  unexplained vector, + the 14 features + the peak contrast across the list's candidates: p − list mean p, p − list
  max p, ŷ − list mean ŷ, ŷ − list max ŷ (an unexplained peak counts as 0; the brief's "ŷ − list_mean_p" is read as
  ŷ's own mean and max).
- **Unmatched labile tokens (16):** the candidate's 16 unmatched valid fragments with the highest existence logit:
  fragment vector + (logit, p_exist, ŷ) + a learned unmatched vector, masked when fewer exist.
- **Peak block:** a Pre-LN layer per candidate over the 80 tokens; an axial layer across the list's candidates on
  each of the 64 peak-aligned slots (padding candidates masked), followed by a list-centred contrast residual
  `h + W(h − mean over candidates)`; the 16 unmatched slots are not mixed across candidates (they are not aligned); a
  second per-candidate layer; attention pooling with log peak score (observed) or log ŷ (unmatched) as prior.
- **Forward-consistency scalars (7) over the 128 fragments, plus list-centred copies:** cos(ŷ, `frag_obs`);
  entropy similarity of the L1-normalised ŷ and `frag_obs` (0 with no hit); missing intensity share Σŷ·miss / Σŷ;
  missing probability share Σp·miss / Σp; max p over missed fragments; mean of the 3 largest missed ŷ;
  observed precision Σ score · ŷ(peak's fragment) / Σ score over the query peaks. Observed recall Σŷ·hit / Σŷ is left
  out: it is 1 minus the missing intensity share.
- **Candidate vector:** [pooled peaks, global, 7 summary scalars (now with p_exist), 14 consistency scalars]. Global
  is unchanged: MLP of [molecule, query, product, cosine] (dropping it lowered P(truth > S98 rival) on bench-main and
  Gate 4). 2 listwise layers across candidates → logit. CE with label smoothing .02 over valid candidates.
- **Optimiser:** AdamW (.9, .95), weight decay .01 on matrices, heads 3e-4, backbone 1e-4 (warm-up 500), GraphEncoder
  frozen (run without gradients) for 250 steps then warm-up 500 to 3e-5; bf16, clip 1.0, 8 micro-batches a step.
  Validation every 2,000 steps (`val/loss`, `top1`, `coconut_top1`, `mrr25`, `s98_wrong_pref`, `fwd_bce`, `fwd_int`,
  `fwd_cos`, and `top1`, `coconut_top1`, `other_top1` on the swapped and blind sets); early stop on `val/loss` (min delta .002, patience 2); cooldown from
  `constant-best.ckpt` over clamp(.15 × best step, 1,000, 4,000) steps with its AdamW state; export
  `cleavage-ranker.pt`.

## Evaluation

`scripts/adhoc/eval_cleavage_ranker.py`, four suites: S98's bench-main and bench-ead-confirm (Gate 4) top-25 lists,
and S94's fold-0 out-of-fold top-25 lists from `reads/angle-b/s94-fp055.parquet`: class 2 without derivative rows
(427 molecules) and class 3 whose truth is a derivative (118). Fold 0 is outside the CleavageRanker's training, and
on the fold-0 suites "S98" is S94's inner-0 read (seat = S94 rank, log-probability = S94 log-softmax). Scores are
inside every in-domain same-formula group of at least 2 among the top 25. Baselines on the bench suites: S98's own
order, ICEBERG hybrid, GS-EGNN, MetFrag-lite (`forward-rerank-v2`); the fold-0 suites have none. Swapped controls
take the next molecule with a different truth key.

- Within-group top-1 / MRR@25, swapped, blind and blind-without-molecule-embedding top-1 against chance.
- **Pairwise table on every suite:** P(truth > S98's best rival) on S98-wrong and S98-right groups, by slice.
- **Fusion:** S98 rank (−α ln(seat + 1), α 1) or S98 log-probability, + λ × the cleavage logits raw-centred or
  list z-scored within each group, λ ∈ (.05, .10, .15, .25, .50), fixed before reading; + μ × ICEBERG on the bench
  suites. Weights picked on bench-main with λ > 0, gains against the same family's λ 0 base, checked on the other
  three suites. Ties rank pessimistically everywhere. The report carries no pass/fail bar: local reads catch
  breakage, the board decides.

## v2 results (2026-12-08)

Run `outputs/training/cleavage-ranker-v2` (commit `74ac097`, data-v4, seed 0, launched 18:12 Spain time): constant
phase validated every 2,000 steps, best `val/loss` 1.503 at step 14,000, early stop after step 18,000 (a mid-run user
rule, "stop at 16,000 unless 2 of top-1, COCONUT top-1 and MRR recover to step 12,000", passed 2/3); cooldown 4,000
steps from step 14,000 (15% of 14,000 rounded up to the 2,000-step validation interval); the cooldown won (1.410), so
`cleavage-ranker.pt` is `cooldown-best.ckpt` (step 4,000 of the cooldown). Wall time 4 h 18 min.

| Fold-0 validation (2,048 lists of 25, S98's top-24 rivals) | v2 constant best (14k) | v2 exported | v1 exported (bernoulli rivals) |
|---|---|---|---|
| val/loss ↓ | 1.503 | 1.410 | 1.438 |
| top-1 ↑ (chance .04) | .523 | .575 | .536 |
| COCONUT top-1 ↑ | .394 | .448 | .423 |
| MRR@25 ↑ | .659 | .698 | .672 |
| S98-wrong preference ↑ (402 lists) | .570 | .567 | — |
| swapped top-1, COCONUT / other | .092 (.107 / .077) | .105 (.118 / .092) | .083 |
| blind top-1, COCONUT / other | .084 (.104 / .063) | .094 (.119 / .068) | — |
| fwd_bce ↓ / fwd_int ↓ / fwd_cos ↑ | .484 / .113 / .626 | .465 / .108 / .645 | — |

At equal steps v2 trailed v1 by 3.3 top-1 points at 2,000 and led by 1.2 at 12,000 (v1's constant phase ended
there). The swapped and blind controls rose through training (swapped .068 → .105, blind .053 → .094).

**Evaluator** (`eval-v2.json`, groups in `eval-v2-groups.parquet`; same groups as v1):

| Top-1 within the same-formula group ↑ | Molecules | Chance | v2 | v1 | S98 order | v2 swapped | v2 blind |
|---|---|---|---|---|---|---|---|
| bench-main | 370 | .062 | .330 | .246 | .773 | .108 | .062 |
| Gate 4 | 143 | .060 | .364 | .189 | .720 | .119 | .084 |
| fold-0 class 2 | 391 | .059 | .345 | — | .760 | .110 | .082 |
| fold-0 class-3 derivative truths | 109 | .043 | .330 | — | .248 | .138 | .046 |

| Suite | S98 wrong: groups, P(truth > S98's pick) ↑ | S98 right: groups, P(truth > S98's pick) ↑ |
|---|---|---|
| bench-main | 84, .310 | 286, .717 |
| Gate 4 | 40, .425 | 103, .854 |
| fold-0 class 2 | 94, .426 | 297, .653 |
| fold-0 class-3 derivative truths | 82, .500 | 27, .963 |

Fusion, S98 log-probability + λ × z-scored v2 logits, λ .15 picked on bench-main (so bench-main is in-sample), MRR@25:

| Suite | S98 alone | S98 + v2 | Change | v1's change (its own pick, λ .25 centred) |
|---|---|---|---|---|
| bench-main | .757 | .759 | +.002 | −.002 |
| Gate 4 | .789 | .800 | +.011 | +.000 |
| fold-0 class 2 | .827 | .830 | +.004 | — |
| fold-0 class-3 derivative truths | .436 | .450 | +.014 | — |

- **Structure-only shortcut:** present in v2, unlike v1. Swapped spectra beat chance by 4.6-9.5 points on every
  suite (v1: .2-.3), and blind beats chance by 2.3 points on Gate 4 and fold-0 class 2; with the molecule input also
  removed, fold-0 class-3 is 10.4 points over chance. Part of v2's standalone gain is a structure prior, not peak
  evidence.
- **Against S98's mistakes:** where S98 ranks a rival first, v2 prefers the truth in 31-50% of groups, so it agrees
  with S98's wrong pick more often than not except on class-3 derivative truths.
- Local reads only: the fusion gains are small and need a board slot to count.

## v1 results (2026-12-08)

Run `outputs/training/cleavage-ranker-data-v3` (commit `b7b9fe5`, data-v3: bernoulli-ranked rivals, buckets of 8
top-25, 8 documented, 4 derivative, 4 Tanimoto < .4 decoys; 30% single-spectrum lists; `enveda-180` × .2; seed 0):
constant phase to step 12,000 (best step 8,000, val/loss 1.468), cooldown 1,200 steps; the cooldown won (1.438), so
`cleavage-ranker.pt` (128 MB) is `cooldown-best.ckpt`.

| Fold-0 validation (2,048 lists of 25, bernoulli rivals) | Constant best (step 8,000) | Exported (cooldown) |
|---|---|---|
| val/loss ↓ | 1.468 | 1.438 |
| top-1 ↑ (chance .04) | .519 | .536 |
| COCONUT top-1 ↑ | .396 | .423 |
| MRR@25 ↑ | .660 | .672 |
| swapped top-1 | .073 | .083 |
| lability ↓ | .407 | .398 |

**Bench, within the truth's same-formula group of S98's top 25** (`eval-data-v3.json`, groups in
`eval-data-v3-groups.parquet`):

| Top-1 ↑ | Molecules | Chance | Cleavage | S98 order | ICEBERG hybrid | GS-EGNN | MetFrag-lite | Swapped | Blind |
|---|---|---|---|---|---|---|---|---|---|
| main, all | 370 | .062 | .246 | .773 | .265 | .243 | .108 | .065 | .038 |
| main, true-zero-leak | 119 | .045 | .126 | .563 | .235 | .185 | .050 | .076 | .042 |
| Gate 4, all | 143 | .060 | .189 | .720 | .119 | .133 | .028 | .063 | .063 |
| Gate 4, true-zero-leak | 31 | .050 | .129 | .645 | .129 | .194 | .000 | .065 | .065 |

- **Structure-only shortcut:** none on the benches (swapped chance + .003, blind at or below chance).
- **Fusion with S98, MRR@25 change against the same base:** S98 log-probability + .25 × centred logits: main −.002
  all, −.004 true-zero-leak; Gate 4 ±.000 all, −.015 true-zero-leak. Ordering by S98's mean unit log-probability
  rather than its rank is itself +.005 main, +.018 Gate 4.
- **Overlap with S98:** right where S98 is wrong in 2.2% of main groups; order closer to ICEBERG's (Spearman .37)
  than S98's (.16); in 342 of 370 main groups a rival explains at least as much peak intensity as the truth.
- **Validation-to-bench gap:** fold-0 top-1 .536 against .246 on bench-main: bench groups are S98's own hardest
  same-formula isomers, while v1's fold-0 lists were bernoulli rivals. v2 trains and validates on S98's own rivals.
- **Inference cost:** 0.66 ms CPU per candidate for `cleavage_of`, 18 ms per list (v1, eager, bf16, RTX 3090).

## Profile

v2, 2026-12-08, the training code of the commit that adds this section (review fixes: engine-order fragment cut,
balanced decoy buckets, balanced β .1 intensity loss, 7 consistency scalars, 2,000-entry caches), data-v4, RTX 3090
(idle before), Ryzen 9 9950X3D (16 cores, 32 threads); `profile --output
outputs/experiments/cleavage-ranker/profile-v4/profile.json`, then `profile-v4/final-checks.json` (validation step,
training loop) and a 24-worker repeat of the loop.

| Read | Value |
|---|---|
| Truth's explained intensity share, real → swapped spectra (engine, 511 fold-0 lists) | .512 → .152 |
| List build in one process | 34 ms with derivative decoys, 15 ms without |
| Loader alone, 16 workers, unordered, 2,000-entry caches | 74.7 lists/s (19.4 batches/s) |
| Peak RSS | main 9.4 GB (three prebuilt validation sets), largest worker 8.1 GB (RSS counts pages shared with main; 24 workers at 8,000 entries had 7.2 GB PSS in total) |
| GPU per micro-batch, compiled (forward + backward) | width 16 41 ms, 24 53 ms, 32 66 ms, 40 90 ms, 48 111 ms, 56 135 ms (4 lists); 64 94 ms, 72 111 ms, 80 129 ms (2 lists) |
| GPU per list, weighted by the sampler's width mix (51% at width 24, 28% at 32) | 16.4 ms (~61 lists/s) |
| Peak VRAM by width | 1.8 GB (16) to 9.2 GB (56 and 80) |
| 50-batch smoke | 0 NaN, every parameter has a finite gradient; validation loss 2.865 after it (ln 25 = 3.22) |
| Fold-0 validation after the smoke: top-1 / coconut / other (chance .04) | real .178 / .106 / .249; swapped .027 / .025 / .028; blind .040 / .043 / .037 |
| `validation_step` on the three prebuilt sets (smoke weights) | every `val/*` finite: loss 2.865, mrr25 .338, fwd_bce .679, fwd_int .162, fwd_cos .366 (2,009 truths with a hit), s98_wrong_pref .468 (402 S98-wrong lists) |
| Training loop, loader and GPU together, compiled, 200 micro-batches after 60 warm-up | 24 workers: 0.62 s per 8-micro-batch step, 50 lists/s; 16 workers: 0.79 s, 39 lists/s (so the default stays 24); peak VRAM 9.2 GB |
| Validation | build 34 s once; 13 s per pass, three passes |
| Derivatives per list (500 training lists) | 0 / 2 / 3 / 4 in 101 / 123 / 250 / 26 |

The 10 GraphEncoder `global_*` biases that do not move are dead in the pretrained weights (v1 profile: their global
path gets no gradient even from the encoder's own output); their matrices move only by weight decay. Every other
parameter moves.

The evaluator ran end to end on the smoke weights (`profile-v4/eval-smoke.json`, 0 non-finite values; no conclusions
from smoke weights): 370 bench-main, 143 Gate 4, 391 fold-0 class-2 and 109 fold-0 class-3 derivative-truth molecules
inside same-formula groups of at least 2. At λ 0 the rank family reproduces S98's bench-main MRR@25 (.7517).

## Kaggle post-step on S98

`scripts/pipeline/cleavage_rerank.py`, run after `merge_units` on the original S98 notebook
(`build_cleavage_notebook.py` → `outputs/kaggle/ranker-roles/notebook-wt-blind-inner-rrfk0-cleavage`). It reorders the
members of each same-formula group (`heavy_signature`, size ≥ 2) among the group's own seats inside S98's top 25. The
score is −ln(seat + 1) + λ × raw-centred cleavage logits, so λ 0 is the identity (byte-identical on both benches).
A log-probability base was dropped: at λ 0 it re-sorts S98's RRF order and loses (bench-main TZ-COCONUT −.011,
class 3 −.010), the probability-merge regression already closed.

- **Library lock:** the molecule is skipped when its best spectral score over non-Enveda-180-only candidates is ≥ .85.
  A molecule with no pack rows or an unkeyed SMILES is also skipped.
- **Rank-1 lock:** when all 5 units' top key is the merged rank 1 and the mean-log-probability margin is ≥ 2, only
  ranks 2-25 move.
- **Pairwise guards over the whole final list:** an Enveda-180-only training key (`inchikey14` whose only
  `ingest_lib` is `enveda-180`, 180,653 keys) never ends above a non-E180 candidate S98 had ahead of it. An
  undocumented candidate (not COCONUT, not labelled, not in train) never ends above a documented one S98 had ahead.
  Groups are placed seat by seat; a candidate is allowed only if the rest, kept in S98 order, still satisfies every
  pair, so no group dead-ends.
- **Derivative exception:** a derivative ranked #1 by the cleavage logits, ≥ τ above the best non-derivative of its
  group, is exempt from the tier guard.
- **Fail-closed:** fp32, one list per forward (peak 0.6-1.4 GiB). With no open molecule it still runs a one-group
  probe forward. It raises on any guard breach or a changed-row count mismatch. The notebook keeps the base
  submission on any exception and asserts unchanged molecule order and list membership.

**Replay** (`eval_cleavage_rerank.py` → `eval-rerank-v2.json`, 36 points: λ .10/.15/.25 × τ .5/1/1.5 × locked keep/tail ×
centred/z-score). The point was picked on bench-main + fold-0 class 3 and checked on bench-ead untuned. Chosen: λ .25,
τ 1.5, tail, centred.

| MRR@25 change ↑ (S98 base) | bench-main | bench-ead-confirm | fold-0 class-3 derivative truth |
|---|---|---|---|
| all | +.0001 (.7517) | +.0215 (.7710) | +.0472 (.4362) |
| true-zero-leak | +.0002 | +.0357 | +.0472 |
| true-zero-leak COCONUT | +.0004 | +.0280 | – |
| class 1 | .0000 | +.0209 | – |
| class 2 | +.0003 | +.0245 | – |
| class 3 | .0000 | +.0208 | +.0472 |
| molecules gained / lost | 5 / 8 | 15 / 1 | 50 / 5 |
| rank-1 wins / losses | 1 / 1 | 5 / 0 | 5 / 0 |
| class-1 regressions, E180 promotions, tier breaches | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |

The library lock leaves 118 of 450 bench-main molecules in play (33 of 153 locked on bench-ead), so bench-main barely
moves. λ .25 is the edge of the grid, and the gain still rose with λ there. The standalone staged run (only
`dataset/code` on `PYTHONPATH`) writes the same lists. Scored from its CSVs: bench-main .75166 → .75175, bench-ead
.77096 → .79245, hit@1 .686 → .719. It takes 15 s and 0.77 GiB on bench-main (RTX 3090).

## Launch

v2 was launched with:
```bash
cd ../enveda-CASMI-cleavage-ranker && PYTHONPATH=src:. setsid nohup .venv/bin/python -m scripts.pipeline.train_cleavage_ranker fit --run-id cleavage-ranker-v2 > outputs/experiments/cleavage-ranker/logs/fit-v2.log 2>&1 &
```

v1's launch used the same form with `--run-id cleavage-ranker-data-v3`; its first try validated every 500 steps and was
stopped at step ~1,040 to switch to 2,000.
