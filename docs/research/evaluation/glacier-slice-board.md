# Which GLACIER OOD slice tracks the board

Research note, 2026-11-29: which slice of `evaluation/glacier_ood.py` should pick GLACIER checkpoints. Sources:
[submissions.yaml](../../validation/submissions.yaml), `forward-models/reads-roles-pack/`, the reads printed in
`outputs/training/logs/glacier-*.log` (the evaluator's pack before the
[rebuild](../../validation/runs/glacier-finetune.md#fold-0-rebuild-recipe-and-reads-2026-11-29), "pre" below), adduct columns of `data/raw/`.

## Answer

**The board cannot single out a slice.** Only four GLACIER weight sets ever shipped, which gives three contrasts.
Released → fine-tuned lifts every slice, so it ranks none. The two informative contrasts moved the board by one to
two public molecules (−.009, +.012; the public board is about 124 molecules, [±.03 is noise](board-like-metric.md)),
and each also changed the ranker recipe.

So the recommendation rests on composition and precision, not on the board:

- **Keep the regular `ood/glacier_score` as the decider.** It has the most molecules (1,055) and no slice beats it
  on the board evidence.
- **Not e180 alone** (moderate confidence). It has no natural products, it is half of every training pass, and its
  curve keeps rising while the natural-product slices plateau. Its one board read is consistent with that and cannot
  show it: fragsched read +.080 over glacier-roles on e180 (n 399) and −.009 on the board (75 vs 77).
- **Not strict alone** (moderate confidence). 45% of `ood/strict/glacier_score` sits on 82–84 reframe molecules; its
  sign is wrong on both contrasts, by ≤ .026.
- **Break near-ties on reframe + ext NP, not e180.** This is a composition prior: the slice table does not favour
  them over the composite (ext NP missed the fragsched sign too).
- **bench-ead as a warning is a hunch.** With regular reframe (flat, −.002) it is the only slice whose sign matches
  both contrasts; 3 of 12 slices would by chance, and it is 76 molecules of EAD, not CID.
- **Slice deltas between fine-tuned GLACIERs do not reproduce below about .02–.04.** The same v14 − roles delta
  moved by .021 (e180), .043 (negative) and .036 (ead) between the two packs.

The one experiment that would decide is [not cheap](#what-would-decide).

## GLACIER weights and pairs

Four weight sets shipped. Per the [registry](../../data/registry.md), `casmi-glacier-v2` to `-v15` carry the same
`glacier.pt` (hard links; only `rerank.json`, `scorer.json` and code differ), so subs 9–49 are one GLACIER.

| Weights | Kaggle dataset | Local weights | Subs | Roles-pack read |
|---|---|---|---|---|
| released (MassSpecGym) | `claverru/casmi-glacier` v2 | `forward-models/weights/glacier-msg/best.ckpt` | 8 | yes |
| v14 = `glacier-finetune-all-adducts-tail` | `claverru/casmi-glacier-v2` … `-v15` | `forward-models/glacier-finetune-all-adducts-tail/checkpoints/final.ckpt` | 9–49, 51–55, 59, 60, 62–65, 69, 73, 74 | yes |
| glacier-roles (`step-10358-0.5`) | `claverru/casmi-glacier-roles` | `outputs/kaggle/glacier-roles/dataset/glacier.pt` | 50, 56–58, 61, 66–68, 70–72, 77 | yes |
| glacier-fold0-clean-fragsched | `claverru/casmi-glacier-fold0-clean-fragsched` | `outputs/kaggle/glacier-fold0-clean-fragsched/dataset/glacier.pt` | 75, 76 | **pending** (pre-rebuild pack only) |

Never shipped: `glacier-fold0-clean`, `-clean-frag`, `glacier-np-fold0`, the running `glacier-fold0-all-frag*` arms.
Nothing needs a download. Pairs where the weights differ (champion: sub 69, .455, v14):

| Pair (public ↑) | GLACIER | Ranker matched to its peaks? | What else changed | Clean as a GLACIER read |
|---|---|---|---|---|
| 75 (.397) vs 77 (.406) | fragsched vs roles: **−.009** | both | ranker 4 vs 3 epochs; same e2e joint, lists, bank | best pair; epoch confound |
| 76 (.393) vs 77 (.406) | fragsched vs roles: −.013 | both | 4 vs 3 epochs and no mask-seen | medium |
| 69 (.455) vs 70 (.443) | v14 vs roles: **+.012** | both, own lists | ranker s53 (4-epoch, no mask-seen) vs R1 (3-epoch, mask-seen); joint and bank | medium: the matched diagonal |
| 69 (.455) vs 71 (.440) | v14 vs roles: +.015 | both; R1 off its training lists | ranker recipe | medium |
| 73 (.447) vs 70 (.443) | v14 vs roles: +.004 | both; s53 off its training lists | ranker recipe | medium |
| 53 (.449) vs 58 (.421) | v14 vs roles: +.028 | both | cosine vs constant + cooldown (sub 59 put the loss on the schedule) | low |
| 59 (.414) vs 56 (.426) | v14 vs roles: **−.012** | both | library match in both; 6 vs 3 epochs | medium; the one pair favouring roles |
| 41 (.442) vs 50 (.432) | v14 vs roles: +.010 | both | bands, match statistics, 8-epoch constant | low |
| 69 (.455) vs 68 (.432) | v14 vs roles: +.023 | both | Track A ranker (5 inner folds + e180) | low |
| 69 (.455) vs 72 (.414) | v14 vs roles: +.041 | 72 unmatched | only GLACIER and its batch (64 → 128) | measures mismatch ([lesson 9](../../validation/iteration-lessons.md#from-the-ranker-input-factorial-2026-11-28)), not GLACIER |
| 9 (.364) vs 8 (.323) | v14 vs released: +.041 | fused weights refitted | 4 adducts vs `[M+H]+` only; legacy rerank | sign only |

Same weights, so no pair: v2 → v15 (subs 9–23), the bf16 GLACIER code (51 vs 41, −.001), `--glacier-batch` (never
varied alone), ICEBERG reranks (28–36, 48, 49) and ICEBERG blended into the store (54 −.022, 55 −.019, unmatched).

v14 against roles: 6 of 7 matched pairs favour v14, by .004–.028 (three share sub 69); every one changes the ranker
recipe too. v14 trained on 73% of the ranker's fold-0 truths, so its board lead is not a clean read of forward-model
quality on unseen molecules. Leaks inside the read: v14 trained on 253 of the 337 reframe and 55 of the 314 ext-NP
read molecules, so its regular slices are inflated. glacier-roles trained on 0 reframe and 18 ext-NP read molecules
(`in_roles_train`); fragsched trained with `--exclude-keys bench-ood-keys` and saw none, a small tilt toward roles
on ext NP.

## Slice against board

Deltas in MRR ↑. "roles" = `reads-roles-pack/`; "pre" = the pre-rebuild reads of 2026-11-28/29 (n 327 / 313 / 399).
SE is the unpaired SE of one slice MRR at an assumed RR sd of .40; per-molecule RRs are not saved, so paired SEs are
[pending](#pending-reads). ✓ / ✗ = sign against the board, · = under .005.

| Slice | n | SE | v14 − roles (roles / pre) | fragsched − roles (pre) | v14 − released (roles) | Sign: v14, fragsched |
|---|---|---|---|---|---|---|
| **Public board** | ~124 | ~.03 | **+.012** (69 vs 70; pairs −.012 … +.028) | **−.009** (75 vs 77) | **+.041** (9 vs 8) | |
| `ood/glacier_score` | 1,055 | .013 | +.009 / +.009 | +.022 | +.087 | ✓ ✗ |
| `ood/strict/glacier_score` | 744 | .022 | −.008 / −.026 | +.007 | +.069 | ✗ ✗ |
| reframe timsTOF | 337 | .022 | +.004 / +.014 | −.002 | +.059 | ✓ · |
| ext NP | 314 | .023 | +.010 / +.007 | +.019 | +.085 | ✓ ✗ |
| e180 timsTOF | 404 | .020 | +.019 / −.002 | **+.080** | +.154 | ✓· ✗ |
| `[M+H]+` | 978 | .013 | +.020 / +.017 | +.035 | +.090 | ✓ ✗ |
| negative | 209 | .028 | +.035 / −.008 | +.028 | +.241 | ✓✗ ✗ |
| other positive | 74 | .046 | +.001 / −.016 | −.053 | +.066 | ·✗ ✓ |
| strict reframe | 84 | .044 | −.044 / −.072 | −.036 | +.015 | ✗ ✓ |
| strict ext NP | 256 | .025 | +.022 / +.019 | +.022 | +.091 | ✓ ✗ |
| bench-ead | 76 | .046 | +.041 / +.005 | −.049 | +.076 | ✓ ✓ |
| bench-ead strict | 47 | .058 | +.024 / −.004 | −.102 | +.089 | ✓· ✓ |

Weighted by cleanliness, 75 vs 77 is the better pair. There the board's sign sits with reframe (flat), other
positive, strict reframe and bench-ead, against e180, ext NP, negative and both composites; three of the four
agreeing slices rest on 74–84 molecules, and the board delta is about one molecule.

**Do the slices pick different checkpoints?** Among cooldowns, rarely: fragsched's shipped pick led on composite,
strict, reframe, ext NP and e180 alike. Along a constant run they do: on the running `glacier-fold0-all-frag1e-4`,
pass 1.0 → 2.0 reads reframe .568 → .564 and ext NP .600 → .588 against e180 .557 → .580 and negative .569 → .587,
with the composite level (.577, .576). In practice the slice question is "does e180 justify more passes".

## Test composition

The hidden set: Bruker timsTOF only, natural-product-like, ten adducts, median mass 348
([competition](../../metadata/competition.md#hidden-test-set)). Its adduct mix is unpublished; `enveda-np-examples`
(same instrument and pipeline) is the proxy. `data/raw/test.parquet` is the visible set, synthetic enveda-180 rows,
not a sample of the hidden one. Slice shares are over read conditions (molecule × adduct × instrument).

| Set | n molecules | Instrument | COCONUT share | `[M+H]+` | Negative | Other positive | Median mass |
|---|---|---|---|---|---|---|---|
| Hidden proxy: `enveda-np-examples` | 250 | Enveda timsTOF | natural products | .48 | .33 | .19 | – |
| Visible `test.parquet` | 400 | Enveda timsTOF | drug-like | .79 | .19 | .02 | – |
| reframe timsTOF | 337 | timsTOF, other lab | .40 | .88 | **0** | .12 | 401 |
| ext NP | 314 | Orbitrap .67, QTOF .33 | .62 | .67 | .31 | .02 | 452 |
| e180 timsTOF | 404 | Enveda timsTOF | 0 | .78 | .18 | .04 | 330 |
| bench-ead | 76 | ZenoTOF, EAD not CID | .72 | .74 | .17 | .09 | 402 |

No slice covers the hidden cell (natural product × Enveda timsTOF × a third negative, a fifth other positive):
reframe has the instrument family without negative mode, ext NP the chemistry and negative mode on other
instruments, e180 the lab without the chemistry. The negative group (n 209) is 120 ext-NP and 89 e180 molecules,
none of them timsTOF natural products; other positive (n 74) is mostly reframe `[M+Na]+`.

## Pending reads

One GPU read is needed (about 40 s; the three references ran with the CLI defaults):

```bash
PYTHONPATH=src .venv/bin/python -m scripts.adhoc.read_glacier_ood \
  --checkpoint outputs/kaggle/glacier-fold0-clean-fragsched/dataset/glacier.pt \
  --output /tmp/scratchpad/glacier-slices/fragsched.json \
  --ead --workers 12
```

Optional, for paired SEs (about 1 min each): a scratch wrapper around `GlacierOODEvaluator.suite_reads` that saves
each molecule's RR per suite and adduct group (session scratchpad; ran on CPU on 24 molecules, CUDA path untested).
A full CPU read takes about 30 min a model (37 predictions/s on 4 threads, 65k predictions), so none was run.

```bash
S=/tmp/scratchpad/glacier-slices
for pair in released:released \
  v14:outputs/experiments/forward-models/glacier-finetune-all-adducts-tail/checkpoints/final.ckpt \
  roles:outputs/kaggle/glacier-roles/dataset/glacier.pt \
  fragsched:outputs/kaggle/glacier-fold0-clean-fragsched/dataset/glacier.pt; do
  PYTHONPATH=src .venv/bin/python $S/per_molecule.py ${pair#*:} $S/rr-${pair%%:*}.parquet cuda 0 12
done
```

## What would decide

- **The one deciding experiment, not cheap:** two checkpoints of the rebuild's GLACIER winner that the slices order
  oppositely (pass 1.0 + cooldown, the NP best, against the latest pass + cooldown, the e180 best), each with its own
  store and the same ranker recipe. Cost: one extra store (about 2 h), one extra ranker, one slot. It settles the
  question only if the board gap is .03 or more; a pair of today's size moves the board by about one molecule. The
  fragsched store and the `w24` rankers are deleted, so 75 vs 77 cannot be repeated at equal epochs for less.
- **Cheap, but it does not decide (about 5 min of GPU, no slot):** the reads above. They put fragsched on the roles
  pack and give paired SEs, which show whether its ext-NP (+.019) and bench-ead (−.049) deltas against roles are
  real, not which slice tracks the board.
