# Overnight 2026-11-17 → 18

The user's queue, set on the evening of 2026-11-17. It starts after the night submission is pushed and handed to the
Submission session, and runs until 09:30 on 2026-11-18. Results are recorded here as they land.

## Summary (morning of 2026-11-18)

| Item | Verdict | Key read |
|---|---|---|
| Sub 23 (v6 + v15 refit) | below 19 | public .423 against .431 |
| E1 timsTOF flag | keep today's setup | flag 0 everywhere did not beat today's |
| E2 identity head | **embedding gain**, fingerprint tie; its joint model loses on de novo | class 1 at flag 0: 332 held-out hit@1 .512 → .533, 60 NP .917 → .950; novel recall +.001 against the repeat control; joint p̂ .141 → .117 (formula top-1 .917 → .785) |
| E3 augmentation + 150 peaks | small lean, inside control spread | novel recall +.006; embedding flat |
| E4 clamp, refinement depth | no survivor | looser clamp trades ranks; refining more bits is slightly worse |
| E4 prior dropout by band | read, backlogged | prior-free ranks the truth better below nearest .6 |
| I1 learned fusion | **step-5 survivor**, kernel ready | board-like .420 → .431 (+.007 ± .002 over 1,620 rows; novel undocumented class 2 +.026 ± .011); exact replay level (332: .781 → .782) |
| 6 MIST topology targets | no go | heads cost bits (`[M+H]+` .758 → .745); the topology term lowers board-like at every weight |

Ready for a decision: the I1 kernel (`outputs/kaggle/submission-gate-512-joint-v4-fusion`, not pushed). Its exact
replay is level on the 332 held-out (.782 against .781) and np59 (.913 against .909). E2's joint fine-tune read worse
(p̂ .141 → .117, board-like .445 → .393 on its tables), but it ran on v6's code line, not v4's, so it is confounded.

## GPU queue

1. **E1, timsTOF flag (eval only).** Flag off everywhere (kNN prior, formula votes, bits, spectral search) against
   today's setup. Reads: same-molecule match on the 332 held-out molecules (`data/prepared/timstof-heldout`) and the
   natural products, and fingerprint match on validation.
2. **E2, same-molecule identity head.** A separate head trained with positives across instruments and adducts. One
   standard screen, judged on embedding match, fingerprint match and decoder representation.
3. **E3, augmentation and the peak cap.** Peak dropout, intensity noise, m/z jitter, and more than 100 peaks. One
   screen, the same three reads.
4. **E4, kNN prior reads,** a few minutes each, judged on novel fingerprint recall:
   - prior dropout, read by distance from the library;
   - a looser ±4.6 logit clamp;
   - detector refinement beyond the top 256 bits.
5. **Decision reads for survivors.** Rebuild the validation tables in sub 21's recipe (no refit) and read board-like,
   novel class 2 and class 3.
6. **MIST with global-topology targets** (ring systems, atom counts, natural-product class): one 20,000-step
   fine-tune, only if the CPU oracle shows signal. Otherwise the E4 winner as a fine-tune.

## CPU, alongside

- The topology-target oracle on the 1,925 lists.
- The E180 re-score by class and adduct.
- I1, a learned per-bit fusion of encoder bits, MIST and the kNN prior, conditioned on adduct, neighbour similarity
  and bit frequency, fitted on held-out validation outputs against the fixed .5 blend.
- The table builds for step 5.

## Rules

- Profile each GPU job before launch, give its ETA, attach a watcher.
- No ranker refits, and no simulated-encoder line.
- Isomer rank and found only screen candidates; board-like through sub 21's recipe decides.
- If short of 09:30 when the queue is done, keep iterating on its findings.

## Results

### E180 re-score by class and adduct (CPU, 23:15)

The five exact kernels of the sub 18 diagnosis on the 500-molecule E180 replay (`outputs/experiments/encoder-audit/e180-five`):

| E180, MRR@25 ↑ | n | A sub 16 | B sub 18 | C v5 de novo only | D v4 retrieval (≈ sub 21) | E sub 18 with v10 union |
|---|---|---|---|---|---|---|
| all | 500 | .139 | .161 | .134 | .144 | .163 |
| class 2 | 440 | .152 | .181 | .150 | .159 | .183 |
| class 3 | 60 | .040 | .015 | .015 | .038 | .015 |
| class 2 novel undocumented | 279 | .136 | .173 | .137 | .142 | .174 |
| has `[M+H]+` | 101 | .547 | .653 | .549 | .566 | .661 |
| has `[M-H]-` | 19 | .648 | .654 | .493 | .588 | .654 |
| has `[M+NH4]+` | 67 | .000 | .001 | .000 | .000 | .001 |
| has `[M-H2O+H]+` | 214 | .049 | .055 | .044 | .055 | .055 |
| board-like (.17/.45/.38) | — | .097 | .102 | .083 | .099 | .103 |

Against the board (16 .409, 18 .373, 22 = C .395, 21 = A-diag .431):
- **C below A, as on the board:** the loss is in class 3 (.015 against .040), so v5's de novo model costs class 3.
- **D above A, as on the board** (sub 21 against 16).
- **B above A, unlike the board.**

### Topology-target oracle (CPU, 00:25)

`scripts/adhoc/probe_topology_oracle.py` on the 1,925 held-out class-2 lists with the truth listed
(`outputs/experiments/cross-encoder/tier-a`). The incumbent score is the head scored without atoms
(`scores-ablation-atoms.parquet`, world 1). Report: `outputs/experiments/topology-oracle/report.json`.

| Of the candidates at or above the truth | all (1,925 lists, 10,408 candidates) | novel (1,120 lists) |
|---|---|---|
| differ in ring-system multiset | 68.7% | 74.4% |
| differ in counts (rings, aromatic rings, hydroxyls, carbonyls, sugar-like rings) | 48.4% | 50.1% |
| differ in either | 73.9% | 78.4% |
| MRR@25 now | .569 | .477 |
| MRR@25, perfect ring-system predictor | .734 | .698 |
| MRR@25, perfect ring systems and counts | .746 | .710 |

**Signal: yes.** It removes three quarters of the competitors, against the bar of half (ranker ideas, item 3). Ring
systems carry most of it. This is a perfect-predictor ceiling; MIST's real accuracy on these targets decides the
gain. Queue item 6 (the MIST fine-tune with topology targets) is on.

### E1, timsTOF flag (00:40-01:30): keep today's setup

Today's setup is the joint v4 encoder (sub 21). Arms, as agreed with the Research session:
- **A, today:** the spectral query's flag at 0; prior, votes and bits use the flag as given.
- **B:** the query's flag at 0 everywhere, the bank as embedded.
- **C:** B with the bank re-embedded at flag 0, run only if B beats A.

Same-molecule match (`probe_class1_timstof.py`, now with `--molecules`): queries are the molecules' timsTOF spectra;
references are every other bank spectrum, with the queries' own spectra removed by peak hash.

| Same-molecule, MRR / hit@1 ↑ | query flag as given | query flag 0 (today's spectral search) |
|---|---|---|
| 332 held-out | .535 / .512 | .543 / .524 |
| 60 held-out natural products | .967 / .933 | .947 / .900 |
| 250 `enveda-np-examples` against public spectra | .937 / .892 | .940 / .900 |

Fingerprint match, A against B:

| ↑ | A | B |
|---|---|---|
| validation, class-2 structure-fingerprint cosine hit@10 (502 / novel 240), `probe_same_molecule --timstof-off` | .432 / .242 | .422 / .233 |
| 332 held-out, truth MRR by fingerprint cosine (295 listed; kernel dump, `TIMSTOF_OFF` in the blend kernel copy) | .572 | .579 (41 better / 39 worse) |
| 332 held-out, truth MRR by Bernoulli | .551 | .551 (44 / 55) |
| 332 held-out, truth MRR by the candidate scorer | .832 | .827 (6 / 14) |

**B does not beat A, so C did not run.** The only consistent signal is spectral search on the natural products, where
the flag as given finds 2 more of 60 at hit@1 than today's flag 0, and 4 fewer of the 332. Too small and split to act
on without a board read.

### Night submission (row 23)

Submitted 00:22: sub 19's kernel with joint v6 (carrier-aware MIST, merged-64 recipe) and the v6-table refit
(`casmi-glacier-v15`). **Public .423, .008 below sub 19 (.431)**, below the ~.02 the board resolves and confounded with the v15 refit:
carrier MIST plus refit, no gain. The v4 recipe (the shipped parent) stays the base: E2's joint fine-tune uses it
(merged-64 MIST without the carrier rule).

### E4, kNN prior reads (00:20-)

`probe_same_molecule.py` on the 502 fold-0 validation molecules (240 novel), joint v4 encoder
(`joint-retrieval/v4bits/as-finetune.ckpt`), code copy `outputs/experiments/e4-prior/code` with the prior clamp and a
prior-free switch read from the environment. Bit recall and precision count logits above 0; ranks are the truth's
rank among the 268,643 structure fingerprints by Bernoulli likelihood (lik) and by Tanimoto of the top bits (tan).
Table: `outputs/experiments/e4-prior/summary.csv` (`analyse.py`).

Today's clamp is already ±4.6 (`PRIOR_RANGE = (.01, .99)`); "looser" is ±6.9 (.001-.999); ±3.5 and ±2.9 were read too.

| ↑ unless ↓ | today ±4.6 | looser ±6.9 | ±3.5 | ±2.9 | no prior |
|---|---|---|---|---|---|
| novel bit recall | .341 | .341 | .341 | .341 | .310 |
| novel bit precision | .757 | .757 | .757 | .757 | .199 |
| novel lik hit@10 | .075 | .075 | .067 | .071 | .008 |
| novel lik median rank ↓ | 1,768 | 1,401 | 1,901 | 1,875 | 12,401 |
| novel tan hit@10 | .242 | .217 | .208 | .192 | .000 |
| nearest < .4 (22) recall | .226 | .226 | .226 | .226 | .270 |
| nearest < .4 lik median ↓ | 65,499 | 52,451 | 78,908 | 85,126 | 108,328 |
| all lik median ↓ | 131 | 123 | 163 | 187 | 9,642 |
| all tan hit@10 | .428 | .394 | .396 | .380 | .002 |

- **Clamp:** recall cannot move (the clamp only touches saturated bits). Looser lifts likelihood ranks (novel median
  1,768 → 1,401) but costs Tanimoto hit@10 2.5 points novel and 3.4 points overall, and tighter loses on both. No
  survivor.
- **Prior-free reading of a model trained with the prior** collapses (precision .2). The prior-free read belongs to
  the prior-dropout screen, below.

### GPU chain (from 00:41)

In order, each gated on the one before and watched: I1 export (v4) → v6 refinement-depth exports (256, 512, 1,024,
4,096 candidates) → prior-dropout reads → E2 profile and screen → E3 profile and screen → MIST topology profile and
20,000-step fine-tune. Logs: `outputs/experiments/e4-prior/queue.log` and each experiment's `launch.log`.

- **v6 refinement depth:** `probe_same_molecule.py` cannot read the v6 layout (its per-spectrum path calls the
  predictor without spectrum tokens), so the read moved to `export_fusion_inputs.py --bit-candidates N`, which runs
  the full encoder on the 2,016 validation molecules.
- **Screen code and control:** a first copy from commit 2227ec1 failed (its batch bounds loop forever on a zero
  step, and its 256-wide model does not load the 512 encoder; `encoder-screen-512-gems-3p` ran on an uncommitted
  tree). Both screens now run, as the repo's screens do, on the control code copy
  `outputs/experiments/attention-head/control/code` on `PYTHONPATH` with `just train`, against
  `encoder-screen-512-gems-3p-control-current-code` (same recipe, that code; `regression-hunt-current` is its repeat).
- **E2 code** (`outputs/experiments/identity-cross/code`): identity head (Linear-GELU-Linear to 128) on the
  precursor token, an InfoNCE term with the molecule's other spectra in the batch as positives (sharpness 20), added
  to the retrieval loss (so `val/retrieval` is not comparable); a sampler that puts up to half of each batch in pairs
  of two library sets of one structure. Sampler check: 9.4% of structures have more than one library set; 35.8% of
  batch items come in cross-library pairs, all pairs cross libraries.
- **E3 code** (`outputs/experiments/augment-cap/code`), design agreed with the
  Research session: training batches only, per spectrum a ±3 ppm m/z offset (peaks and precursor), 1 ppm per-peak
  jitter, 15% peak drop keeping the base peak, log-normal intensity noise σ .2, 0-5 added peaks below 2% of the base
  peak between 50 Da and the precursor; 150-peak cap for training, validation, bank and queries
  (`data/prepared/spectra-v3-1088fcc5c072`; 40.6% of training spectra have more than 100 peaks).
- **MIST topology** (`finetune_mist.py --topology .1 --topology-targets outputs/experiments/mist-topology/targets`,
  merged-64 carrier recipe): three heads on the pooled embedding: BCE over 512 ring-system labels (511 most frequent
  fused ring systems of structures-v2 plus 738,793 COCONUT structures, 94.2% of occurrences covered, and "other"),
  Poisson NLL on twelve counts (rings, aromatic rings, OH, C=O, sugar-like rings, heavy atoms, C, N, O, S, P,
  halogens), cross-entropy on the COCONUT NPClassifier pathway (7 classes, 22,842 structures known). Used tonight
  only through the fingerprint; afterwards an offline, unfitted candidate read (score + w · log p(topology), w .5
  and 1) as a diagnostic, not wired into the kernel.

### E4, prior dropout by distance band (00:55)

`encoder-screen-512-gems-3p-simulated-prior-dropout` (prior dropout .3, simulated stage; its code copy
`e4-prior/code-pd` needed `fingerprint_weight` and the probe's extra argument), read with and without the prior.
Thresholded recall is meaningless without the prior (precision falls to .15-.23: the head alone puts many bits above
0), so the band read is the threshold-free Bernoulli rank of the truth among 268,643 fingerprints.

| nearest training Tanimoto (n) | lik median rank ↓, prior | no prior | lik hit@10 ↑, prior | no prior |
|---|---|---|---|---|
| < .4 (22) | 19,157 | **6,941** | .045 | .045 |
| .4-.6 (114) | 1,375 | **768** | .079 | .079 |
| .6-.7 (104) | **75** | 364 | **.202** | .135 |
| ≥ .7 (262) | **11** | 142 | **.492** | .179 |
| novel (240) | **580** | 673 | **.129** | .100 |

**The prior-free reading wins below .6, the prior above.** Far from the library the neighbours' fingerprint misleads
the ranking; near it the prior carries it. Using this needs a gate on a quantity known at inference (the best
neighbour cosine, as I1 conditions on), and a prior-dropout encoder that is not on the simulated line: the existing
one is, so it is a read, not a candidate.

### E4, v6 refinement depth (rerun 01:30-01:38)

The first read (00:51) was void: the v6 retrieval checkpoint (`v6blend/as-finetune.ckpt`, like the kernel's BUILD
conversion) has no `predictor.residual`, so nothing was refined and all four depths matched. Rerun on
`as-finetune-residual.ckpt` (the same checkpoint plus the joint model's residual), `export_fusion_inputs.py
--bit-candidates N` on the 2,016 validation molecules (965 novel); `outputs/experiments/e4-prior/refine-residual.json`.

| novel | no residual (as shipped) | 256 (trained) | 512 | 1,024 | 4,096 |
|---|---|---|---|---|---|
| R-precision ↑ | **.494** | .490 | .490 | .489 | .489 |
| recall at .5 ↑ | **.346** | .319 | .318 | .317 | .316 |
| precision at .5 ↑ | .721 | **.737** | .735 | .733 | .732 |
| Tanimoto at .5 ↑ | **.307** | .288 | .286 | .285 | .285 |

**Refining more bits does not help; each step down is slightly worse.** The joint-trained residual itself trades
recall for precision and loses .4 point of R-precision, so the kernel's retrieval without it (sub 23) loses nothing.
No survivor.

### I1, learned per-bit fusion (01:00)

`fit_bit_fusion.py` on `export_fusion_inputs.py` outputs of the joint v4 encoder (2,016 validation molecules, 965
novel) and its MIST (`v4blend/validation-mist.npz`); 5-fold out-of-fold over structures. The fusion is a logit-space
linear mix of encoder bits, MIST, the kNN prior and the prior-free head, its weights shifted by adduct, best-neighbour
cosine and log bit frequency; "+free" adds per-bit weights. Report: `outputs/experiments/i1-fusion/fit-v4/report.json`.

| novel (965) | BCE ↓ | R-precision ↑ | recall at .5 ↑ | precision at .5 ↑ | Tanimoto at .5 ↑ |
|---|---|---|---|---|---|
| encoder | .0323 | .497 | .342 | .739 | .308 |
| MIST | .0370 | .605 | .527 | .738 | .466 |
| .5 blend (today) | .0268 | .606 | .438 | **.818** | .409 |
| I1 conditioned | **.0259** | **.610** | **.482** | .798 | **.440** |
| I1 conditioned + per-bit | .0259 | .610 | .482 | .798 | .441 |

All 2,016: R-precision .711 → .717, Tanimoto .541 → .577, precision .866 → .842. Fold-0 base weights: encoder .41,
MIST .39, prior .07, head −.18, bias .65. Per-bit weights add nothing. The ranking gain is small (+.5 point
R-precision); most of the thresholded gain is calibration. **A survivor for step 5:** its decision read is queued
(below).

### Step 5, decision reads in sub 21's recipe

`refit_coconut_class2.py` now has a `shipped` arm (`REFIT_SHIPPED`=a `rerank.json`): the base scorer of
`REFIT_BASE` on every row and that file's union weights, with nothing fitted. On sub 21's own tables
(`v4blend`, copied work folder `outputs/experiments/step5/sub21-shipped`) with v10 as shipped: **validation
board-like .420** (the refitted-union `old` arm read .422).

I1 runs the whole chain from the unified list (`outputs/experiments/step5/i1/chain.sh`), with a hook that replaces
the encoder's probabilities by the out-of-fold fused ones (retrieval only; the de novo samples are v4blend's),
then the joint tables, the rerank, the scorer and union features, and the `shipped` read.

### E2, same-molecule identity head (screen 01:02-01:30)

`encoder-screen-512-gems-3p-identity-cross` (5 epochs from `pre-512-gems-3p-cool`, lr 4e-4, 2,048 validation
molecules; profile 200 batches in 170 s, then 9 it/s at 92% GPU). Fingerprint match at the final epoch, paired by
molecule (`compare_screens.py`):

| epoch 4 | control-current-code | regression-hunt-current (repeat) | identity-cross | vs repeat |
|---|---|---|---|---|
| true mass ↑ | .481 | .500 | .496 | −.004 |
| true mass, novel ↑ | .355 | .368 | .366 | −.002 |
| bit recall, novel ↑ | .580 | .590 | .591 | +.001 |
| bit precision, novel ↑ | .362 | .369 | .370 | +.001 |
| formula top-1 ↑ | .856 | .895 | .887 | −.008 |

The two controls of the same recipe differ by 1 point; identity-cross sits on the better one. **No fingerprint-match
gain.** Embedding match (same-molecule, class-1 on the 332 and the 60 natural products) runs after E3.

### E3, augmentation and the 150-peak cap (screen 01:41-02:12)

`encoder-screen-512-gems-3p-augment-cap150` (the agreed augmentation, training only; 150 peaks everywhere, so its
validation reads 150-peak spectra), 7.6 it/s at 91% GPU (the 1.5× peak tokens), 6 min an epoch. Final epoch, paired
by molecule:

| epoch 4 | regression-hunt-current (repeat) | augment-cap150 | vs repeat | vs control-current-code |
|---|---|---|---|---|
| true mass ↑ | .500 | .501 | +.001 | +.020 |
| true mass, novel ↑ | .368 | .371 | +.003 | +.016 |
| bit recall, novel ↑ | .590 | .596 | +.006 | +.016 |
| bit precision, novel ↑ | .369 | .372 | +.003 | +.010 |
| false-token strength, novel ↓ | .260 | .260 | .000 | +.006 |
| formula top-1 ↑ | .895 | .895 | .000 | +.039 |

**A small lean up, inside the two controls' 1-point spread.** Better than E2 on the stronger control by half a
point of novel recall. Embedding match follows.

### E2 and E3, embedding match (reads 02:12-02:25)

Same-molecule (`probe_same_molecule.py`, 502 validation molecules, leave one spectrum out against the 2.19M-row
bank; hit@1 / MRR) and class 1 at test conditions (`probe_class1_timstof.py --molecules`: the 332 held-out
molecules and the 60 held-out natural products, timsTOF queries against all public spectra; MRR@25 / hit@1). Class 1
is read with the query's timsTOF flag at 0, as the kernel's spectral search runs (E1). The E2 identity head is read by
putting its output in place of the memory query (class 1) or of the peak-token mean (same-molecule),
`identity-cross/identity_probe.py`. The isomer-rank read did not run: `validate_rank_baseline.py` needs the rank-loss
code line, which has diverged from the control code; fingerprint match rests on bit recall and true mass above.

| ↑ | control-current-code | E2 backbone | E3 | E2 identity head |
|---|---|---|---|---|
| same-molecule, any reference, all | .831 / .859 | **.852** / .876 | .841 / .866 | .884 / .907 |
| same-molecule, novel | .860 / .884 | .873 / .895 | .869 / .889 | .898 / .917 |
| same-molecule, other adduct, same polarity | .035 / .055 | .077 / .106 | .051 / .080 | .130 / .196 |
| same-molecule, opposite polarity | .002 / .014 | .011 / .027 | .005 / .019 | .252 / .307 |
| class 1, 332 held-out (flag 0) | .533 / .512 | **.548 / .533** | .537 / .515 | .537 / .512 |
| class 1, 60 natural products (flag 0) | .956 / .917 | **.975 / .950** | .944 / .900 | .939 / .883 |
| class 1, 332 held-out (flag as given) | .530 / .509 | .533 / .509 | .525 / .500 | .493 / .458 |

- **E2's backbone gains on embedding match:** +2.1 points of hit@1 on the 332 (7 molecules), +2 of 60 natural
  products, +2 points in validation same-molecule and +4 across adducts, with fingerprint match tied. It is the one
  screen that clears an embedding read on the test-condition sets.
- **The identity head itself** wins where the training positives point (other adduct +9.5, opposite polarity +25
  points of hit@1 in validation) but not on timsTOF class 1, where the memory query is better. Its value is through
  the shared backbone.
- **E3** gains a little on same-molecule and on fingerprint match, loses 1 of 60 natural products and ties the 332.
- One control: the embedding reads have no repeat, so a ±1-point spread is likely, as for fingerprint match.
- **Decision reads:** screens have no sub-21-recipe read without a joint model (one-encoder rule). E2's path to a
  board-like read is a joint fine-tune from its encoder (the v4 recipe), after the queue.

### After the queue: E2 promoted to a joint fine-tune (queued)

E2 is the one screen that clears an embedding read, so it goes to the joint model, the only route to a board-like
read under the one-encoder rule. `joint-finetune-e2e-merged-64-identity-cross`: the v4 recipe (sub 19/21's parent:
`joint-annotations-64`, `finetune-merged-64-20k` MIST, `pretrain-full-t512-cool` decoder, 16 spectra a molecule,
10,515 steps at the v4 run's 1.45 steps/s, about 2 h). Warm start: E2's checkpoint without the identity head
(`identity-cross/warm-start.ckpt`). Then `identity-cross/decision.sh`: export, the retrieval bundle with the
kernel's predictor conversion, validation MIST, 64 de novo samples, the sub-21 tables and the `shipped` read.
Starts after topology MIST and I1's last GPU steps, about 05:00; the read lands around 09:30.

### MIST topology fine-tune, training read (02:42-)

`finetune-merged-64-carrier-topology-20k`: profile 400 steps at 3.07 steps/s (the carrier recipe's speed), so 20,000
steps take about 1 h 50 min. Paired with `finetune-merged-64-carrier-20k` at equal steps (same seed, same batches),
the fingerprint part of the loss runs higher throughout:

| steps | fingerprint loss, carrier | with topology heads | gap | ring BCE | pathway CE |
|---|---|---|---|---|---|
| 0-999 | .875 | .904 | +.029 | .588 | .562 |
| 1,000-1,999 | .778 | .816 | +.039 | .424 | .273 |
| 2,000-2,999 | .724 | .768 | +.044 | .388 | .263 |
| 3,000-3,999 | .689 | .726 | +.038 | .372 | .120 |

The heads take capacity from the fingerprint (about 5% of the loss). The Poisson count term has the largest
gradient (rates up to heavy-atom counts). The isomer readout against carrier MIST and the topology-term diagnostic
decide.

### MIST topology fine-tune, results (04:31-04:50): no go

Done in 1 h 48 min (3.3 steps/s). Through the end the fingerprint part of the loss stayed above carrier MIST's at
equal steps (+.04 to +.06 from step 1,000).

**Heads on the 2,016 validation molecules** (`topology_head_outputs.py`, the joint v4 pipeline's MIST path;
`outputs/experiments/mist-topology/heads/report.json`):

| ↑ unless ↓ | heads | baseline |
|---|---|---|
| ring-system recall at 1 / 5 / 10 (1,502 with a named ring system) | .254 / .282 / .339 | — |
| count MAE ↓: rings, aromatic rings, OH, C=O | .39, .25, .48, .33 | 1.51, 1.13, 1.73, .90 (training mean) |
| count MAE ↓: heavy atoms, C, N, O | 1.88, 1.56, .22, .51 | 9.29, 7.36, 1.97, 2.94 |
| NPClassifier pathway accuracy (958 known) | .889 | .280 (majority) |

- **The ring-system head is underfit:** it started at zero bias (p = .5 on 512 labels whose density is .0026) and
  MIST's learning rate of 1e-4 moved the biases too little in 20,000 steps; its training BCE ended at .36 against
  .018 for a constant prior. A prior-initialised bias was missing. Counts and pathway did learn.

**Isomer readout** (`probe_mist_isomers.py`, validation-300; reciprocal rank with the true formula), against carrier
MIST:

| adduct (n) | carrier | topology |
|---|---|---|
| `[M+H]+` (140) | .758 | .745 |
| `[M+H]+` novel (77) | .660 | .655 |
| `[M-H]-` (18) | .569 | .476 |
| `[M+Na]+` (26) | .579 | .598 |

The guard (`[M+H]+` must not fall) fails: the heads cost bits.

**Candidate diagnostic, unfitted** (sub 21's tables with v10 as shipped, plus w × log p(candidate topology), union
rows only; `outputs/experiments/step5/topology`):

| term | w | board-like ↑ | class 2 novel undocumented ↑ | class 3 novel ↑ |
|---|---|---|---|---|
| none | — | .4204 | .5375 | .2093 |
| rings + counts | .5 | .4131 | .5177 | .2074 |
| rings + counts | 1 | .4019 | .4896 | .2029 |
| counts only | .1 | .4207 | .5385 | .2093 |
| counts only | .3 | .4191 | .5334 | .2093 |
| counts only | 1 | .4096 | .5061 | .2079 |

**No go as built:** the multitask costs fingerprint quality, and the topology term does not separate the truth at
any weight. The oracle's ceiling needs ring-system prediction far above recall@1 .25. The remaining lever is a
properly initialised ring head, read on its own before any multitask (backlog).

### Step 5: I1 decision read (05:15): survivor

Sub 21's recipe rebuilt from the unified list with the fused probabilities in retrieval (de novo samples unchanged),
read with v10's scorer and union as shipped (`outputs/experiments/step5/i1/work/report.json`; baseline
`step5/sub21-shipped`). Paired by row, bootstrap over structures (2,000 draws):

| ↑ | sub 21 tables (.5 blend) | I1 fused | gap ± sd | better / worse |
|---|---|---|---|---|
| validation board-like | .4204 | **.4306** | — | — |
| all eligible rows (1,620) | — | — | +.007 ± .002 | 89 / 61 |
| class 2, novel undocumented (206) | .5375 | **.5631** | +.026 ± .011 | 29 / 21 |
| class 2, novel undocumented, COCONUT | .4880 | .5111 | | |
| class 3, novel (349) | .2093 | .2118 | +.002 ± .002 | 8 / 1 |
| class 1, novel (24) | .6840 | .6877 | +.004 ± .007 | 2 / 2 |
| validation COCONUT metric | .4154 | .4274 | | |

Depth-100 truth coverage of the fingerprint list .967 → .970. **I1 is the night's one decision-read survivor:**
+1.0 point board-like, from undocumented class 2, with the ranker untouched. Local reads mispredict the board, so its
test is a board diagnostic (sub 21's kernel with the fusion in the joint pipeline's retrieval probabilities); that
needs the user's approval. Kernel work: compute the fusion inputs (head-only logits, prior, best-neighbour cosine,
adduct) in the joint pipeline and apply the fitted weights (`fit_bit_fusion.py`, conditioned, refitted on all 2,016
molecules).

**Kernel ready, not pushed (05:30):** `outputs/kaggle/submission-gate-512-joint-v4-fusion` (`build.py`) is sub 21's
notebook with the .5 blend replaced by the fusion refitted on all 2,016 molecules (`fit-v4/weights.npz`, fold-0
weights in `report.json`). The encoder pass stashes the head-only logits, prior, best-neighbour cosine and majority
adduct and restores the memory and predictor afterwards. On CPU, the kernel function reproduces the fitted model to
1e-6 on the validation inputs. Not yet run end to end (the GPU is on E2's joint); an np59 smoke run comes before
any push.

### E2 joint fine-tune, decoder representation (05:14-07:45)

`joint-finetune-e2e-merged-64-identity-cross` (v4 recipe, 10,515 steps at 1.29 steps/s, 2 h 16 min; peak 12.7 GiB).
Built-in evaluation on 480 of the 503 validation molecules, 16 samples, against the v4 joint
(`joint-finetune-e2e-merged-64-mist`, sub 19/21's parent):

| all (480) | v4 joint | E2 joint |
|---|---|---|
| found@16 ↑ | .300 | .273 |
| p̂ ↑ | .141 | .117 |
| MRR ↑ | .230 | .200 |
| formula top-1 ↑ | .917 | .785 |
| p̂ with the true formula ↑ | .149 | .145 |

**Decoder representation: worse, through the formula.** With the true formula, p̂ is level (.145 against .149); the
predicted formula falls 13 points. Caveat: E2 starts from the current-code encoder line
(`control-current-code`), v4 from `encoder-screen-512-gems-3p`. Without a current-code joint control the drop
cannot be pinned on the identity head. The board-like read of its retrieval follows.

### I1 kernel, exact replay (07:43-08:05)

`np_replay.py run` on the fusion notebook's code (`np-replay/variants/fusion`: sub 21's kernel code with the fused
`pipeline.py`), joint v4 de novo lists reused, truth excluded as usual:

| MRR@25 ↑ | n | .5 blend (sub 21) | fusion | better / worse |
|---|---|---|---|---|
| np59 | 59 | .909 | .913 (top-1 .848 → .864) | 3 / 4 |
| 332 held-out | 332 | .781 | .782 | 8 / 9 |
| GNPS | 244 | .748 | .750 | 6 / 6 |
| `enveda-np-examples` | 42 | .879 | .877 | 2 / 3 |
| Enveda-180 | 28 | .817 | .817 | 0 / 0 |

The kernel runs end to end and holds level on the timsTOF sets. Its validation gain is in undocumented class 2,
which these sets barely contain, so the board is the read. **A board diagnostic is ready:**
`outputs/kaggle/submission-gate-512-joint-v4-fusion` (one change against sub 21: the retrieval probabilities).
It is not pushed and needs the user's approval.

### E2 joint, decision read (08:05-09:05): no go

The chain reached the rerank, which stopped at its own guard at 09:04: the union needed 43,421 GLACIER
structure-condition pairs against `--limit 30000`. Its own
per-version read on the joint tables (`probe_joint_novo_rerank.py`, "version 2", the same read on the v4 tables) is
enough to decide:

| "version 2" read ↑ | v4 joint (sub 21's tables) | E2 joint |
|---|---|---|
| board-like | .445 | .393 |
| board class 1 | .747 | .789 |
| board class 2 | .601 | .496 |
| board class 3 | .187 | .129 |
| class-2 truth within depth 100 | .967 | .944 |

E2's embedding gain shows up in class 1 (+4 points), but the joint model loses 10 points in class 2 and 6 in class 3,
in line with its formula top-1 drop (.917 → .785).

**Confounded, not a clean no go.** The joint ran on `src` (`joint-variant-2.sh` defaults `CODE_PATH` to `src`): the
residual predictor layout of v6. The v4 joint has the old gate layout of `attention-head/control/code` (checked from
the `predictor.*` keys of each checkpoint). So this read mixes three changes: the identity head, the current-code
encoder line and the predictor code line. Sub 23's v6 shares the code-line change too.

## Morning: learned fusion inside the joint model (from 09:21)

The user's design: instead of patching retrieval after the fact (I1), put the fusion in the joint model, so one
learned module produces the fingerprint the decoder reads and retrieval uses. It replaces the fixed
`blend(bits, mist, .5)`.

- **Code:** `outputs/experiments/joint-fusion/code` = the v4 code line (`attention-head/control/code`: old gate
  predictor layout, checked against v4's `joint.pt`) plus `BitFusion` in `modular/joint.py`. It is a logit-space mix
  of encoder logits, MIST and the kNN prior plus a bias; the weights shift with majority adduct, best-neighbour cosine
  (now stashed by `neighbour_prior`) and log bit frequency. It is initialised from I1's held-out fit
  (`JOINT_FUSION_INIT`; I1's head term folded into the encoder and prior terms). `formula()` packs the fusion's
  inputs, and `blend()` applies the module wherever the pipeline blended before (training, de novo sampling, the
  kernel's joint step).
- **Training signal:** the decoder loss through the fused fingerprint, plus a fingerprint BCE on the fusion with
  detached inputs (`train/fusion`), so the encoder and MIST objectives stay as in v4.
  `train_joint_pipeline.py` adds the term when the model returns it.
- **Run:** `joint-finetune-e2e-merged-64-fusion`, the v4 recipe (`joint-annotations-64`, `finetune-merged-64-20k`
  MIST, `encoder-screen-512-gems-3p`), 10,515 steps at about 1.4 steps/s. Smoke test: 30 steps, peak 10.8 GiB, the
  fusion saved in the checkpoint.
- **Decision read:** `joint-fusion/decision.sh` exports with the copy and writes the joint's fused validation
  fingerprints (`joint_validation_fused.py`), which drive the sub-21 tables through the I1 hook. Rerank `--limit`
  60,000: E2's rerank stopped at the 30,000-pair guard, not a crash. The `shipped` read compares against .420.
- **Kernel, if it passes:** the joint step writes a `fused` column (`joint-fusion/joint_novo.py`), and retrieval
  reads it in place of the .5 blend.

### Fusion joint, decoder read (11:25)

`joint-finetune-e2e-merged-64-fusion`, built-in evaluation on 480 molecules, 16 samples, against the v4 joint:

| all (480) ↑ | v4 joint | fusion joint |
|---|---|---|
| found@16 | .300 | .298 |
| p̂ | .141 | .131 |
| MRR | .230 | .217 |
| formula top-1 | .917 | .896 |
| p̂ with the true formula | .149 | .145 |

**The fusion never trained.** `configure_optimizers` in `train_joint_pipeline.py` builds its groups from
`joint.model`, `joint.fragments` and `joint.fingerprint`, so `joint.fusion` got gradients but no updates. Its
weights ended exactly at I1's initialisation (encoder .238, MIST .396, prior .239, bias .653). So this run is v4 with
the .5 blend replaced by I1's frozen held-out fusion. On de novo that reads 1 point of p̂ and 2 of formula top-1
below v4; one run each, so within joint-run spread is unknown. The retrieval decision read continues.

### Trainable fusion joint (12:02-14:11)

`joint-finetune-e2e-merged-64-fusion-trained`: the same run with the fusion in the optimizer (its own group, learning
rate 1e-3, no weight decay; the 60-step smoke test showed the weights move). Stable through steps 3,000-6,000, where
the frozen run's formula and retrieval losses blew up. Built-in evaluation, 480 molecules, 16 samples:

| ↑ | v4 joint | frozen fusion | trained fusion |
|---|---|---|---|
| found@16 | .300 | .298 | **.329** |
| p̂ | .141 | .131 | **.145** |
| MRR | .230 | .217 | **.245** |
| formula top-1 | .917 | .896 | .917 |
| p̂ with the true formula | .149 | .145 | .149 |

Learned base weights, from I1's held-out start to the end of training: encoder .24 → .34, MIST .40 → .48, prior
.24 → .11, bias .65 → 1.17. **De novo improves over v4** (found +2.9 points, MRR +1.5). The retrieval decision read
and the submission (`outputs/kaggle/fusion-ship`) follow.

### Trainable fusion joint, decision read (15:50)

Sub 21's recipe on this joint's own tables, v10 as shipped (`outputs/experiments/joint-fusion/decision-trained`),
paired by row with sub 21's tables (2,000-draw bootstrap over structures):

| ↑ | sub 21 tables | trained-fusion joint | gap ± sd | better / worse |
|---|---|---|---|---|
| validation board-like | .420 | **.435** | — | — |
| all eligible rows (1,620) | — | — | +.008 ± .007 | 210 / 185 |
| class 1, novel (24) | .684 | .712 | +.028 ± .029 | 3 / 2 |
| class 2, novel undocumented (206) | .538 | .538 | +.001 ± .018 | 46 / 48 |
| class 3, novel (349) | .209 | .228 | +.018 ± .015 | 41 / 22 |
| COCONUT metric | .415 | .413 | | |

The gain is in class 3 (de novo, in line with the decoder reads) and class 1; class 2 is level. It differs from
the rerank probe's "version 2" line (.429 against .445), which uses a 5-fold refitted scorer, not the shipped one.
Submitted at 14:50 (`outputs/kaggle/fusion-ship`); the board decides.
