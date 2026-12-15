# Class-3 candidates for natural products

Started 2026-12-05. Question: where is the board score that is still missing, and can a candidate channel that needs no
upstream training reach it? Local reads are not verdicts; the open question below needs the board.

## Where the missing score sits

Fold-0 reads of the five packs (novel, not in MassSpecGym training, inner fold 0), natural-product (COCONUT) molecules
only, S94 inner-0 against native-v2 Base; class 2 is the undocumented part:

| Row | Class 1 | Class 2 undocumented | Class 3 |
|---|---|---|---|
| Lists | 1,121 | 344 | 1,699 |
| Truth listed ↑ | 1.00 | .89 | .14 |
| S94 MRR@25 ↑ | .828 | .536 | .110 |
| Base MRR@25 ↑ | .856 | .658 | .121 |
| Base MRR@25 when the truth is listed ↑ | .857 | .740 | .864 |
| Weighted MRR missing (Base, 22 / 32.5 / 45.5): truth not listed | .000 | .036 | .391 |
| Weighted MRR missing (Base): listed but misranked | .032 | .075 | .009 |

Weighted by class, S94 reads .406 and Base .457 on this slice (S94's board is .466; the all-molecule board-like read is
.622). Candidates hold .43 of the missing score and ranking .12.

## Derivative channel on S99's pack (free read)

S99's reads (`reads/deriv-ranker/`, pack `definitive-deriv`, derivative rows at today's settings, trained ranker)
against S94's on class 3:

| Slice | Lists | Truth listed: S94 → S99 ↑ | MRR@25: S94 → S99 ↑ |
|---|---|---|---|
| COCONUT novel | 1,699 | .14 → .32 | .110 → .194 |
| Enveda natural-product examples (inner fold 0) | 103 | .07 → .85 | .054 → .611 |
| COCONUT novel, nearest known structure below .40 | 230 | .02 → .06 | .010 → .038 |
| COCONUT novel, nearest .40–.55 | 562 | .10 → .22 | .068 → .122 |
| COCONUT novel, nearest .55–.70 | 907 | .20 → .44 | .161 → .278 |

The board never showed this: the channel gave +.006 zero-shot (sub 65) and −.022 trained (S99).

## Funnel on pack 0

`scripts/adhoc/check_class3_derivative_recall.py` (CPU, 4 workers, 4 min 18 s, peak about 5 GB), output
`outputs/experiments/one-model-ranker/reads/class3-candidates/derivative-funnel-pack0.parquet`. Parents are every
labelled structure and the COCONUT pool, as in the kernel; masked probabilities; the truth is matched by `metric_key`.
"Channel" is the list `write_derivatives` would write; rank is its Bernoulli order, before any ranker.

| Row | COCONUT novel (525 lists, 212 structures) | Enveda examples (430 lists, 60 structures) |
|---|---|---|
| Truth listed by de novo today ↑ | .11 | .01 |
| Some 1-step parent yields the truth, no cut (ceiling) ↑ | .62 | .92 |
| Such a parent among labelled structures outside `enveda-180` ↑ | .40 | .75 |
| Such a parent only in the COCONUT pool | .22 | .17 |
| Today (cosine ≥ .55, 40 parents, 20 rows): parent kept ↑ | .42 | .77 |
| Today: truth in the channel ↑ | .38 | .75 |
| Today: truth first / in the first 5 of the channel ↑ | .15 / .26 | .49 / .67 |
| Today: channel MRR over all lists ↑ | .207 | .568 |
| Today: rows a list | 14.3 | 17.0 |
| Wider (C8: ≥ .45, 100 parents, 35 rows): truth in the channel ↑ | .45 | .85 |
| Wider: truth first / in the first 5 ↑ | .15 / .30 | .48 / .74 |
| Wider: channel MRR over all lists ↑ | .222 | .586 |
| Wider: rows a list | 29.7 | 31.3 |

- **C8 (wider settings):** +8 points of truths in the channel for twice the rows, none of them first and +4 in the
  first five. Weak on its own.
- **B7 (neighbour edits), 1-step:** its parents (labelled, outside `enveda-180`) are a subset of the channel's index
  and reach .40. Its room is better parent choice (105 of 525 lists lose a productive parent at today's cut: 40 to the
  40-parent cap, 22 below .45 cosine) and 2-step edits, not measured.
- **Reach falls with distance:** ceiling .23 / .54 / .77 for nearest known structure below .40 / .40–.55 / .55–.70.

## Open question: does this reach exist on the hidden set?

Locally the channel alone would score about .21 MRR on natural-product class 3 (.57 on Enveda's examples) before any
ranker. At 45.5% class weight that is .09 or more of board score, against about .02 the board gives class 3 today.
Either hidden class-3 truths are rarely one edit from a known structure (locally each truth leaves a dense database
that keeps its siblings), or the kernel's ranker misplaces derivative rows. Local data cannot separate the two.

Board record: de novo is worth +.017 (sub 83 against 69) and zero-shot derivative rows +.006 (sub 65 against 53), about
.023 of the .455 that class 3 weighs (5%, about 3 of some 59 public class-3 molecules). The +.006 fits one truth listed
and ranked first as well as about 20 listed around rank 10–15 by a ranker that never trained on such rows.

A derivative-rows-only diagnostic slot (S94's kernel, lists cut to derivative-only rows in channel order) was declined
by the user on 2026-12-05: no diagnostic slots this close to the merger deadline.

## Next: derivative rows relabelled as de novo rows

No training. In the kernel a derivative-only row has every source flag off, a row type no training row has. Relabelled
as a de novo row seen in 1 of 64 samples it becomes a type the rankers already rank: on pack 0's class-3 truths that are
such rows, S94 inner-0 reads rank 1 .19, top 5 .78, MRR .43 and native-v2 Base .25 / .81 / .47, and such decoys lead
2.0% / 1.2% of class-1 lists (about 15 a list).

Local check ordered by the user and handed to Main on 2026-12-05: the 812 funnel molecules with derivative rows added,
unlabelled against relabelled, scored by the existing S94 inner-0 and Base checkpoints. It reads the class-1 and
class-2 lists led by a derivative row and the rank of derivative truths in class 3; it cannot show whether hidden
class-3 truths are among the derivative rows. A slot needs the user's OK.

## Class-3 recall & decoder tracks (2026-12-09)

Added from the 2026-12-08/09 strictly bank-masked zero-leak empirical audit (`n=133` clean NPs: `out86_tz` 19 outside-86M
CASMI-2022 terpenoids, `in86_tz_np` 40 true-zero-leak COCONUT, `f0_np_ex_clean` 39 masked Enveda NP examples,
`f0_large_np` 35 novel COCONUT with 35–68 heavy atoms; all 10,054 test-structure bank spectra masked out and both
`raw_ik14` and RDKit-2026 `metric_key` removed from reference indices). Local reads only; none of these tracks has been
submitted on the board yet.

### Empirical findings motivating these tracks

- **Two fixable walls in our 44.8M `GraphDenoiser` (not lack of generalization):** On `out86_tz`, baseline `A1` (64
  draws, pred FP) scores `0.0%` (`0/19`), but Oracle FP (`A6`) jumps to **`84.2%` (`16/19`)** and Oracle FP + Murcko
  scaffold lock (`A8`) reaches **`94.7%` (`18/19`)**. Production failures split cleanly into:
  - **Wall A (encoder-to-decoder FP noise cliff):** 85.8M pretraining used 100% clean binary FPs (`bit_noise = 0`) and
    `0.49%` COCONUT; when Class-3 pred-FP cosine drops below `~0.70` (`out86_tz = 0.492`), the denoiser collapses into
    its unconditional ring prior (`7+` rings `51–76%`). Averaging the 5 existing `joint-definitive-fold0..4` FPs already
    adds `+0.025..+0.040` cosine for free.
  - **Wall B (`>=35`-heavy atom-level topology collapse + `TOP_BITS=64`):** Even with Oracle FP (`A6`), recovery drops
    from `98.4%` (`<25` heavy) to `51.4%` (`f0_large_np`, `67%` 7+-rings), and `20%` of `f0_large_np` exceed
    `TOP_BITS = 64` (`src/enveda_casmi/modeling/bits.py`, zero weight-shape change to raise to `128`).
- **Skeleton Construction + Fragment Assembly + Bond Refinement validated zero-shot:** Locking the Murcko scaffold during
  steps `50→10` then releasing for bond refinement (`rel=10`, zero retraining) lifts our existing decoder on pred FP from
  `37.5% → 62.5%` on `in86_tz_np` and `5.7% → 25.7%` (`4.5×`) on `f0_large_np` (`+23/-2` paired vs `A1`). Live
  zero-oracle retrieved-scaffold inpainting (`RetSc10`, `4×16=64` draws) beats `A1` (`32.3%` vs `30.8%` overall; `2×` on
  `f0_large_np` `11.4%` vs `5.7%`), while hard-locking without bond refinement (`rel=0`) drops live recall to `25.6%`
  (`0.0%` on `f0_large_np`), proving late bond refinement is load-bearing.
- **6-way channel complementarity on the 133 clean NPs:** Against `.534`'s existing store/1-step base
  (`np67m cnt>=2 + vt0 + 1-step = 46.6%`, `62/133`), pure-CPU exact-formula 2+3-fragment BRICS (`16.3s` CPU) adds
  **`+14` unique hits** (`in86_tz_np` `32.5% → 65.0%` combined) and covers `>500 Da` where `np67m` has `0.0%` coverage
  (`36.4%` of COCONUT is `>500 Da`). Chemical families split cleanly: modular NPs (esters/amides/glycosides) are
  `72–94%` BRICS/SAFE-splittable, whereas fused all-carbon terpenoids (`out86_tz`, `84%` CHO-only, `BRICS = 0/19`) need
  skeleton-conditioned graph diffusion.

### Track 1: Class-3 Recall — Zero-Training / $0 Compute (Not Started)

1. **Pure-CPU Exact-Formula 2+3-Fragment `BRICS` + 2-Step NP Derivatives** (`~3 h` build, `<30 s` Kaggle CPU, `$0`):
   - **What:** Package a compact 1,200-piece COCONUT 1-dummy BRICS fragment vocabulary (`<100 KB`) + exact-formula
     2+3-fragment recombination around each query's top-20 FP-cosine COCONUT/train analogs and top-3 predicted formulas,
     plus formula-pruned 2-step NP SMARTS derivatives (`+7.5pp` on `in86_tz_np`, `+5.7pp` pool on `f0_large_np`). Rerank
     outputs with `GLACIER` + `CleavageRanker v2`.
   - **Evidence:** Adds **`+14` brand-new zero-leak hits** on top of `np67m + vt0 + 1-step` (`32.5% → 65.0%` combined on
     `in86_tz_np`; `11.4% @25` on `f0_large_np`, covering `>500 Da`).
   - **Next:** Package into a clean standalone module, add a board item, and gate on local zero-leak recall + runtime.
2. **Un-starve `.535`'s existing `MS-GPT` block & relax `np67m` count filter** (`~2 h` build, `$0`):
   - **What:** In CentralyDS's `arch_ec_dedup.py` (`DN` block), replace the single `mist_rk1` reader with **5-fold
     averaged FPs** (`+0.025..+0.040` cos), generate over **top-2 formulas** instead of leader-only, raise `DN_ROWS`
     `1 → 3`, drop the `DN2_HA = 30` heavy-atom cap, rerank unique `MS-GPT` outputs with `CleavageRanker v2` / `GLACIER`,
     and test relaxing `np67m` `NP_MINC` `2 → 1` (`+10pp` recall on `in86_tz_np` at `<=500 Da`).
   - **Evidence:** Stock `MS-GPT` already gained `+0.25` answers on the real LB (`K-58405757`, `K-58494127`) despite
     being limited to 1 row, 1 weak reader, and leader-only formula.

### Track 2: Class-3 Decoders — Training Runs (Not Started, Needs User Go)

1. **#1 Decoder Bet — Adapt `MS-GPT` (`150.1M`, Apache-2.0 SAFE LM)** (`6–8 h` on rented Vast.ai `1× H100` at `$2.40/hr`
   or `2–3 h` on `4× RTX PRO 6000` at `$6.77/hr`, `~$18` total):
   - **Data & provenance:** Starts from Stage-1 molecule-only `ms_gpt_mlm.pt` (100M PubChem structures, zero spectra,
     zero NIST, Apache-2.0, already mounted in `.535`).
   - **Recipe:** (a) Continue training on our **12M NP mix** (`739k COCONUT × 4 + 150k LOTUS × 4 + 5M vt0 [>500 Da] +
     3.5M np67m`) encoded in **Murcko-scaffold-first SAFE format** (`<scaffold>.<frag1>.<frag2>...`) with up to 256
     Morgan r=2 bits and `30%` synthetic Class-3 bit noise; (b) train `r=16` LoRA on **250k strictly OOF 5-fold
     `joint-definitive` predicted FPs**; (c) at inference, sample **32 unconstrained + 32 retrieved-scaffold-prefix**
     SAFE draws and rerank with `CleavageRanker v2` + `GLACIER`.
   - **Local Go/No-Go Gate:** Must beat stock `MS-GPT` by `>= +8pp` exact recall on the 133 zero-leak NPs (especially
     `in86_tz_np` and `f0_large_np`).
2. **#2 Decoder Bet — Local RTX 3090 Pilot (`2.5 h`, `$0`) on our `44.8M` `GraphDenoiser`:**
   - **Why:** Complements `BRICS` and SAFE on fused all-carbon polycyclic terpenoids (`out86_tz`) where fragmentation
     cleavage fails (`BRICS = 0/19`, `A8 = 94.7%`). Loads our existing 44.8M `decoder.pt` with zero architecture surgery
     (`17.5 steps/s` measured on local RTX 3090).
   - **Recipe:** (a) Raise `TOP_BITS 64 → 128` (`src/enveda_casmi/modeling/bits.py`); (b) add Class-3 calibrated
     `bit_noise` (`src/enveda_casmi/training/pretraining.py`); (c) add **50% Murcko-scaffold-masked inpainting with 10%
     bond-refinement noise** (`src/enveda_casmi/training/losses.py`); (d) run a 15M NP-heavy pass (`~2.5 h` local RTX
     3090) + 20k-step OOF noisy-FP cooldown. Scale to 50M on rented GPU only if the local pilot clears the gate.
   - **Local Go/No-Go Gate:** Must beat `A1` (`30.8%`) and zero-shot `RetSc10` (`32.3%`) by `>= +10pp` on the 133
     zero-leak NPs, specifically lifting `out86_tz` (`0% → >=15–25%`) and `f0_large_np` (`11.4% → >=25–35%`).
