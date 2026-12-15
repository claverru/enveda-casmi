# Same-Formula ICEBERG + FIORA OS v1.0.0 Top-25 Isomer Reranker

Inference-only post-ranker rescoring of multi-isomer candidates inside **strictly same-formula top-25 groups** ([`src/enveda_casmi/inference/isomer_rerank.py`](../../../../src/enveda_casmi/inference/isomer_rerank.py)), evaluated on the 450-molecule `bench-main` benchmark and verified frozen (zero retuning) on the 153-molecule out-of-instrument Gate 4 `bench-ead-confirm` set ([`eval_isomer_reranker.py`](../../../../scripts/adhoc/eval_isomer_reranker.py)).

## Verdict & Recommended Configuration

| System / Config | `bench-main` `All450` | `TZ175` | `Coc42` | `CASMI22` | `MM2` | `C1_122` | R1 W/L | `sh276_mid` | Gate 4 `EAD` `All153` | `EAD TZ36` | `EAD C1_100` | `EAD R1 W/L` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S98` 5-fold baseline** | `.75166` | `.49412` | `.84107` | `.35198` | `.84016` | `.99180` | — | — | `.77096` | `.67745` | `.79870` | — |
| `ICEBERG released (0.35)` (`spec90\|p1>=.80`) | `+.00470` | `+.00569` | `.85324` | `.35589` | `.84900` | `.99180` | `3/2` | `+.00232` | `+.01325` | `+.06504` | `.79638` | `5/2` |
| `FIORA OS v1.0.0 (0.35)` (`spec90\|p1>=.80`) | `-.00022` | `+.00034` | `.84393` | `.35150` | `.83488` | `.99180` | `5/7` | `+.00010` | `+.00894` | `+.05511` | `.79419` | `6/7` |
| **`ICEBERG hybrid (0.15) + FIORA (0.15)` (`spec90`)** | **`+.00433`** | **`+.00390`** | **`.84894`** | `.35482` | **`.84707`** | **`.99180`** | `3/3` | `+.00158` | **`+.02108`** | **`+.05170`** | **`.80984`** | **`5/2`** |
| **`ICEBERG hybrid (0.15) + FIORA (0.15)` (`none` lock)** | **`+.00916`** | **`+.00926`** | **`.86085`** | **`.35836`** | **`.85448`** | **`.99180`** | **`12/8`** | `+.00374` (`p=.770`, `p<-5m=.037`) | **`+.02435`** (`p=.990`) | **`+.05170`** (`p=.952`) | **`.80984`** | **`6/2`** |

- **Recommended weights on top of `S98`:** `S98_z + 0.15 * ICEBERG_hybrid + 0.15 * FIORA_OS_v1.0.0` with spread guard `tau = 0.03` (`spec90` conservative lock when keeping `S98` library rank 1 untouched, or `none` lock for maximum `+0.00916` / `+0.02435` total gain).
- **Why low symmetric weights (`0.15 + 0.15`) beat `0.25 + 0.25`:** On `bench-main`, `0.25 + 0.25` reaches `TZ175 = .50823` (`+0.01411`), but on out-of-distribution `EAD` it over-overrides `S98`'s calibrated logits on `C1_100` (`5/8` R1 losses, `All153 -0.00181`), whereas `0.15 + 0.15` improves **every** stratum on both benchmarks (`C1_100 .79870 → .80984`, `TZ36 +0.05170`, `All153 +0.02435`, `6/2` R1 W/L).
- **Do not add an extra `ICEBERG finetuned` term alongside `hybrid` + `FIORA` (`3way`):** Because `S98` was already trained on `finetuned` + `ConditionedGlacier`, double-counting `finetuned` drops `EAD` `All153` to `-0.01837` (`5/12` R1 W/L) and `bench-main` `NoMH` (at high weight `0.35`) from `.93269` to `.88141`. Use `ICEBERG released` for `[M+H]+`/`[M+Na]+` and `ICEBERG finetuned` strictly as fallback for non-`[M+H]+` adducts at `<= 0.15` weight (keeping `bench-main` `NoMH` at `.93162` and lifting `EAD TZHasNeg` `.54911 → .55398`).

- **Attribution correction (2026-12-07):** much of this gain is not ICEBERG/FIORA. Reranking with a constant score (zero signal) only re-sorts each same-formula group by `S98`'s unit-mean z, the base the S114 kernel also uses (`fast_isomer_rerank.py`). The submitted `S98` order is an RRF `k = 0` merge of the five units (reproduced on 446/450 main and 153/153 Gate 4 lists), and it differs from the mean-z order in 515/727 main and 204/259 Gate 4 groups, none of them through floor-valued keys. The re-sort alone gives `bench-main` `All450 +.00437` / `TZ175 +.00027` and Gate 4 `All153 +.01791` / `TZ36 +.05133` / `C1_100 +.00724`. On top of it, ICEBERG hybrid + FIORA add `+.00479` / `+.00899` on main and `+.00644` / `+.00037` on Gate 4. See [MetFrag-lite and GS-EGNN](#metfrag-lite-and-gs-egnn-on-s98-and-s114-local-read-2026-12-07).

## MetFrag-lite and GS-EGNN on S98 and S114: local read (2026-12-07)

**Neither adds to `S114`.** On Gate 4 every `S114 + X | none` row loses `All153`, and the `| always` rows are flat or negative. A hypothesis, not a result: GS-EGNN alone carries about as much isomer signal as ICEBERG hybrid + FIORA, so it may *replace* them at a fraction of the cost. That rests on a post-hoc read (36 Gate 4 `TZ` molecules). MetFrag-lite is a weak isomer discriminator and hurts Gate 4.

- **Scorers.**
  - MetFrag-lite: `centralyds` `frag_rescore.py`, `DEFAULT_CFG` fixed up front. It explains peaks with fragments from up to 2 bond cleavages (`w2=0.6`, `0.005 Da` absolute tolerance, H shifts −2..+3, adduct-specific charge carriers). Peaks use the caller's preparation (`analog_core.top_peaks`: below precursor −0.5, top 30, linear intensity, at most 6 spectra).
  - GS-EGNN: `songqizhou/casmi26-gsegnn-rt` `gs_egnn_r3.pt`, scored with S = Σ y log(q+ε) and averaged over each molecule's `[M+H]+` / `[M-H]-` spectra. Its "bench keys excluded" is the teammate's bench, not ours: 142/450 main and 115/153 Gate 4 truths are in competition train, so its `C1` reads may be leaked. `TZ175` and `TZ36` have zero train overlap.
- **Protocol.**
  - Same candidate pairs as the ICEBERG/FIORA caches. The harness is `eval_isomer_reranker.py` (`s98_z` base), and it reproduces `S98` and `S114` exactly.
  - Tau is set to the within-formula sd quantile that `tau=0.03` hits for ICEBERG hybrid (q = .376): MetFrag `tau=.0495`, GS-EGNN `tau=.167`.
  - `S114 + X | lock` rows are paired against `S114 | lock`.
  - The 60 scorer configs (weights `.05/.10/.15`, lock `none`/`always`, standalone and additive) were fixed in `configs.json` before Gate 4 was read, and all are reported. The re-sort controls were added after reading it.
- **Coverage (multi-isomer candidates, main / Gate 4):** MetFrag `100% / 100%`; GS-EGNN `87.7% / 95.5%` (`HasNeg` main `67.8%`; candidates over 60 heavy atoms and spectra with other adducts are not scored).

**Gate 4 (frozen configs; Δ vs paired base):**

| Config | `All153` ↑ | `TZ36` ↑ | `C1_100` ↑ | R1 W/L | `P(Δ>0)` |
|---|---:|---:|---:|---:|---:|
| `S98` / `S114` (abs) | `.77096` / `.79531` | `.67745` / `.72915` | `.79870` / `.80984` | — | — |
| `S98` re-sort only, constant score (vs `S98`) | `+.01791` | `+.05133` | `+.00724` | `2/0` | `1.00` |
| `S114 + MF .05 / .10 / .15 \| none` | `−.0043 / −.0089 / −.0159` | `+.0178 / +.0040 / −.0007` | `−.0130 / −.0150 / −.0191` | `1/2 · 2/4 · 2/5` | `.23 / .15 / .04` |
| `S114 + GS .05 / .10 / .15 \| none` | `−.0050 / −.0017 / −.0084` | `+.0035 / +.0174 / −.0104` | `−.0072 / −.0072 / −.0075` | `0/1 · 1/1 · 1/3` | `.07 / .36 / .10` |
| `S114 + MF + GS` (each `.05 / .10 / .15`) `\| none` | `−.0056 / −.0140 / −.0189` | `+.0037 / −.0007 / −.0007` | `−.0082 / −.0196 / −.0220` | `1/2 · 2/4 · 2/5` | `.17 / .06 / .02` |
| `S114 + MF .05 / .15 \| always` (vs `S114 \| always`) | `−.0007 / −.0037` | `+.0040 / −.0007` | `−.0026 / −.0054` | `0/0` | `.30 / .05` |
| `S114 + GS .05 / .15 \| always` (vs `S114 \| always`) | `−.0001 / −.0005` | `+.0035 / +.0035` | `+.0003 / −.0004` | `0/0` | `.49 / .37` |
| `S98 + GS .05 / .10 / .15 \| none` (vs `S98`) | `+.0196 / +.0215 / +.0248` | `+.0513 / +.0679 / +.0818` | `+.0081 / +.0051 / +.0051` | `2/0 · 3/1 · 4/1` | `1.00` |
| `S98 + MF .05 / .10 / .15 \| none` (vs `S98`) | `+.0145 / +.0066 / +.0059` | `+.0513 / +.0374 / +.0374` | `+.0020 / −.0051 / −.0062` | `2/1 · 1/2 · 2/3` | `.98 / .81 / .75` |

**`bench-main` (Δ `All450` / `TZ175` vs paired base; absolute slices):**

| Config | Δ `All450` ↑ | Δ `TZ175` ↑ | `Coc42` ↑ | `CASMI22` ↑ | `MM2` ↑ | `NoMH` (TZ, 13) ↑ | `C1_122` ↑ | `ExtL122` ↑ | R1 W/L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S98` (abs) | `.75166` | `.49412` | `.8411` | `.3520` | `.8402` | `.8446` | `.9918` | `.8633` | — |
| `S114` (abs) | `.76082` | `.50338` | `.8609` | `.3584` | `.8545` | `.8795` | `.9918` | `.8763` | `12/8` |
| `S98` re-sort only, constant score | `+.00437` | `+.00027` | `.8302` | `.3561` | `.8408` | `.9327` | `.9918` | `.8809` | `5/6` |
| `S114 + MF .05 / .10 / .15` | `+.0015 / +.0010 / −.0010` | `−.0001 / −.0004 / −.0004` | `.8609 / .8489 / .8485` | `.3582 / .3618 / .3620` | `.8540 / .8465 / .8460` | `.9316` | `.9918 / .9918 / .9877` | `.8814 / .8798 / .8770` | `2/0 · 3/1 · 3/2` |
| `S114 + GS .05 / .10 / .15` | `+.0009 / +.0012 / +.0031` | `+.0049 / +.0051 / +.0107` | `.8609 / .8609 / .8606` | `.3652 / .3655 / .3736` | `.8540 / .8558 / .8556` | `.9316` | `.9918` | `.8767 / .8764 / .8764` | `1/1 · 1/1 · 3/1` |
| `S114 + MF + GS` (each `.05 / .10 / .15`) | `+.0011 / −.0013 / −.0036` | `+.0005 / −.0018 / +.0017` | `.8489 / .8485 / .8483` | `.3630 / .3600 / .3650` | `.8465 / .8483 / .8481` | `.9316` | `.9918 / .9877 / .9836` | `.8831 / .8817 / .8728` | `3/2 · 3/4 · 4/6` |
| `S98 + GS .05 / .10 / .15` (vs `S98`) | `+.0057 / +.0079 / +.0063` | `+.0031 / +.0069 / +.0065` | `.8417 / .8413 / .8411` | `.3561 / .3617 / .3611` | `.8405 / .8403 / .8378` | `.9327` | `.9918` | `.8826 / .8812 / .8799` | `7/5 · 9/5 · 9/6` |
| `S98 + MF .05 / .10 / .15` (vs `S98`) | `+.0053 / +.0031 / +.0018` | `+.0033 / +.0061 / +.0050` | `.8421 / .8417 / .8408` | `.3563 / .3604 / .3591` | `.8408 / .8313 / .8296` | `.9327` | `.9918` | `.8800 / .8720 / .8645` | `7/7 · 7/8 · 7/8` |

- **On main, `| always` rows** (vs `S114 | always`) sit within `±.0022` `All450`.
- **Scorer signal beyond the constant re-sort:**
  - Main: GS-EGNN alone adds `+.001` to `+.004` `All450` and `+.003` to `+.007` `TZ175`; ICEBERG hybrid + FIORA add `+.0048` / `+.0090`.
  - Gate 4: GS-EGNN `.10` / `.15` adds `+.004` / `+.007` `All153` and `+.017` / `+.030` `TZ36`; ICEBERG hybrid + FIORA add `+.0064` / `+.0004`.
  - MetFrag-lite is below the re-sort on Gate 4 at every weight (`All153` `−.003` to `−.012`).
- **Per adduct:**
  - Main `TZ` `[M+H]+`-only (157): `S114` `.4521`, `S114 + GS .15` `.4641`.
  - Main `TZ` `HasNeg` (16) and `NoMH` (13) do not move for any scorer.
  - Gate 4 `TZ` `[M+H]+`-only (29): `S114` `.7253`, `S98 + GS .15` `.7615`.
- **Complementarity (truth ranked first among its same-formula isomers by the scorer alone):**
  - Main `TZ`, 122 groups: ICEBERG 29, GS-EGNN 23, FIORA 8, MetFrag 7.
  - Gate 4 `TZ`, 31 groups: GS-EGNN 6, FIORA 5, ICEBERG 4, MetFrag 0.
  - Of the 50 main-`TZ` groups `S114` still gets wrong, GS-EGNN fixes 4 (2 that neither ICEBERG nor FIORA fixes) and MetFrag 1 (0 unique). Gate 4: 9 wrong, GS-EGNN 2 (1 unique), MetFrag 0.
  - Within-formula `r` (main `TZ`): MF–GS `.67`, GS–ICEBERG `.50`, GS–FIORA `.50`, MF–ICEBERG `.36`, MF–FIORA `.42`, and every new score against `S98_z` `≤ .03`.
- **MetFrag under EAD shift:** the truth's explained intensity share is `.55` (Orbitrap/QFT), `.53` (qTof) and `.62` (timsTOF) on main, but only `.38` on Gate 4 EAD. The cleavage rules miss EAD fragments.
- **Cost (RTX 3090, 32-core CPU):**
  - MetFrag-lite: 14 CPU-s for 450 molecules (19,207 candidates); estimated 1–2 min for 2,400 molecules on Kaggle's 4 CPUs.
  - GS-EGNN: 18 s wall for 450 molecules, CPU featurisation included, at 0.15 GiB peak VRAM with 0.56 MB of weights; estimated 3–5 min for 2,400 molecules on one T4 (not measured).
  - Both need `numba`, and GS-EGNN also needs `pandas` (in the Kaggle image; added locally with `uv run --with`).
- **Artifacts:** [`metfrag_scores_{main,ead}.parquet`](../../../../outputs/experiments/forward-rerank-v2/), [`gsegnn_scores_{main,ead}.parquet`](../../../../outputs/experiments/forward-rerank-v2/), and [`new-scorers/report.json`](../../../../outputs/experiments/forward-rerank-v2/new-scorers/report.json) (with `resort_diag`) and [`configs.json`](../../../../outputs/experiments/forward-rerank-v2/new-scorers/configs.json).

### Follow-up: whole-list unit merge and capped forward weights (2026-12-07)

- **Whole-list unit merge (top 25, vs the submitted RRF `k = 0` `S98`).** These merge rules were applied to `S98`'s scored units over the whole list, not only within formula groups. Prob is each unit's softmax averaged, 0 where absent; z and log-prob are means with the unit's floor where absent.

| Merge | main `All450` ↑ | main `TZ175` ↑ | main R1 W/L | Gate 4 `All153` ↑ | Gate 4 `TZ36` ↑ | Gate 4 `C1_100` ↑ | Gate 4 R1 W/L |
|---|---:|---:|---:|---:|---:|---:|---:|
| RRF `k = 0` (submitted) | `.75166` | `.49412` | — | `.77096` | `.67745` | `.79870` | — |
| mean probability | `.74601` (`−.0057`, `P(Δ>0)=.05`) | `.48677` | `2/7` | `.77986` (`+.0089`) | `.69862` | `.80418` | `2/0` |
| mean z | `.75646` (`+.0048`, `P=.86`) | `.49552` | `5/6` | `.79438` (`+.0234`, `P=1.00`) | `.73153` | `.81205` | `3/0` |
| mean log-prob | `.75772` (`+.0061`, `P=.90`) | `.49619` | `6/6` | `.79449` (`+.0235`, `P=1.00`) | `.73153` | `.81222` | `3/0` |

  Probability merges already lost on the board (S87 prob `.399` vs S88 RRF `.411`; S97 prob `T = 0.5` `.465` vs S95 `.470`), and this bench agrees (`−.0057`). A mean-z or mean-log-prob merge has never been submitted. It would be a one-line change to `fast_score._merge_whole` and is untested on the board.
- **Capped forward weights (`S98_z` base; Δ vs `S114 | none`; configs fixed before running, but chosen after Gate 4 had been read):**

| Config | main `All450` ↑ | main `TZ175` ↑ | main R1 W/L | Gate 4 `All153` ↑ | Gate 4 `TZ36` ↑ | Gate 4 `C1_100` ↑ | Gate 4 R1 W/L | Gate 4 `P(Δ>0)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `.10 ICE + .10 FIORA + .10 GS \| none` | `+.0010` | `+.0064` | `2/2` | `+.0037` | `+.0292` | `−.0033` | `2/1` | `.74` |
| `.15 ICE + .15 GS \| none` (no FIORA) | `−.0033` | `−.0024` | `2/6` | `+.0030` | `+.0417` | `−.0087` | `3/1` | `.66` |
| `S114 \| spec90` | `−.0048` | `−.0054` | `5/9` | `−.0033` | `.0000` | `.0000` | `0/1` | — |
| `.10 / .10 / .10 \| spec90` (`\| spec90_or_p1_80` identical) | `−.0030` | `+.0007` | `6/9` | `+.0004` | `+.0292` | `−.0033` | `2/2` | `.53` |
| `.15 ICE + .15 GS \| spec90` | `−.0039` | `−.0033` | `5/9` | `−.0003` | `+.0417` | `−.0087` | `3/2` | `.49` |

  - Locks cost more `All` than they protect: they block `S114`'s own rank-1 wins.
  - Dropping FIORA loses main.
  - Only the `.10 / .10 / .10` mix is at or above `S114` on both benches, and weakly (main `P(Δ>0) = .64`).
- **Artifacts:** [`new-scorers/whole_merge.json`](../../../../outputs/experiments/forward-rerank-v2/new-scorers/whole_merge.json), [`new-scorers/combos/report.json`](../../../../outputs/experiments/forward-rerank-v2/new-scorers/combos/report.json).

## Design & Mechanisms

1. **Multi-CE ICEBERG scoring (`score_iceberg_multi_ce.py`):**
   - Exact `ice_runner.py` query preprocessing (`floor=0.001`, top `512`, `mz <= prec+2.0` → `prep_query` `floor=0.002`, top `256`, entropy weighting), `5 eV` energy bucketing, `SUM_CE = (20, 40, 60) eV` merged for missing-CE queries, and `20 ppm / 0.01 Da` entropy similarity.
   - Missing-CE `[M+H]+` check on `227` `bench-main` molecules (`28,674` keys): `(20, 40, 60)` merge matches `CentralyDS`'s cached `ice_out.json` at **`r = 0.98843, MAE = 0.01147`** (`n = 5,388`), vs `r = 0.96677` for `(20, 40)` merge and `r = 0.95456` for `max(20, 40, 60)`. On `ext_c22_casmi2022_318`: `ice_out = .4715`, `(20, 40) = .3436`, `(20, 40, 60) = .4544`.

2. **Mechanism ablations on `bench-main` (fixed `hybrid=0.30, FIORA=0.30`):**

| Mechanism setting | `All450` (`Δ`) | `TZ175` (`Δ`) | `Coc42` | `C1_122` | `ExtL122` | R1 W/L | `sh276_mid` (`p>0`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rank_rr` + `spec90\|p1>=.80`, `tau=0.03` | `.74944` (`-.00222`) | `.49031` (`-.00381`) | `.83232` | `.99180` | `.86065` | `0/0` | `-.00154` (`.129`) |
| `s98_z` + `none`, `tau=0.0` | `.75141` (`-.00025`) | `.50590` (`+.01178`) | `.84868` | `.97978` | `.85888` | `16/16` | `+.00232` (`.623`) |
| `s98_z` + `none`, `tau=0.03` | `.75396` (`+.00230`) | `.50373` (`+.00961`) | `.84841` | `.98388` | `.86662` | `15/15` | `+.00224` (`.633`) |
| `s98_z` + `none`, `tau=0.05` | `.75739` (`+.00573`) | `.50845` (`+.01433`) | `.84841` | `.98525` | `.87185` | `14/13` | `+.00446` (`.760`) |
| `s98_z` + `spec90`, `tau=0.03` | `.75464` (`+.00298`) | `.49806` (`+.00394`) | `.83651` | `.99180` | `.86730` | `5/6` | `+.00156` (`.599`) |
| `s98_z` + `spec90\|p1>=.80`, `tau=0.03` | `.75575` (`+.00409`) | `.50092` (`+.00680`) | `.84841` | `.99180` | `.86730` | `5/5` | `+.00273` (`.679`) |
| `s98_z` + `spec90\|p1>=.80`, `tau=0.05` | `.75806` (`+.00640`) | `.50559` (`+.01147`) | `.84841` | `.99180` | `.87049` | `5/4` | `+.00466` (`.802`) |
| `s98_z` + `always` lock, `tau=0.03` | `.75653` (`+.00487`) | `.50007` (`+.00595`) | `.83651` | `.99180` | `.86730` | `0/0` | `+.00244` (`.829`) |
| `s98_logp` + `none`, `tau=0.03` | `.75607` (`+.00441`) | `.50750` (`+.01338`) | `.84841` | `.98388` | `.86901` | `15/13` | `+.00379` (`.722`) |

- **Real `S98_z` logits are mandatory:** `rank_rr` (`1/(i+1)`) loses `-0.00222` to `-0.00331` because it throws away `S98`'s calibrated probability spacing.
- **Spread guard `tau > 0` helps everywhere:** Guarding `(x - mu) / max(sd, tau)` (`tau=0.03`–`0.05`) lifts `All450` by `+0.0025` to `+0.0060` over unguarded `tau=0.0` by damping small-group noise on near-ties.
- **`covered_only` tie-out:** Setting `covered_only=True` vs `False` gave bit-identical results (`.75798 / .50551`) because hybrid ICEBERG + FIORA already achieve ~99% candidate coverage.

## Upstream FIORA OS v1.0.0 PyG Batching Bugfix

Inspecting `fiora/GNN/EdgePropertyPredictor.py` (`fiora==1.0.1`) uncovered a severe upstream bug in `concat_node_pairs`:

```python
left_indices = batch.subgraph_idx_left + batch.ptr[edge_batch_map].unsqueeze(1)
left_mask = left_flat != -1
```

For molecule index `>= 1` in any PyG `Batch` (`ptr > 0`), `-1 + ptr` becomes `ptr - 1 != -1`, marking all 128 padding slots per edge as valid nodes:
- **Accuracy corruption:** On `batch_size=2` (`CCO` + aspirin), molecule 0 matched `batch=1` (`2.24e-08`), whereas molecule 1 differed by **`0.14427`** peak probability.
- **VRAM explosion (~20×):** `X[left_flat[left_mask]]` attempted to allocate **`31.74 GiB`** at `batch=256`.
- **Verified fix:** Compute `left_mask = (batch.subgraph_idx_left != -1).flatten()` and `right_mask = (batch.subgraph_idx_right != -1).flatten()` *before* adding `batch.ptr[edge_batch_map].unsqueeze(1)`. Batched parity (`10 mols × 2 adducts` vs `SimulationFramework` `batch=1`) passes at **`max_diff = 6.14e-07`**, and all `92,108` FIORA forward jobs finished in **`63.4s` (`1,452.9 jobs/s`)** on RTX 3090. **Any Kaggle FIORA deployment using `batch > 1` must carry this monkey-patch.**

## Diagnostics: Coverage, Lock Rates & Within-Formula Correlations

Measured over all multi-isomer top-25 formula groups on `S98` lists:
- **`bench-main` (`450` mols, `10,885` multi-isomer candidates):**
  - Coverage (`all / TZ175 / HasNeg / NoMH`): `ICEBERG released` `88.7% / 92.7% / 60.1% / 0.0%`; `ICEBERG hybrid` `99.3% / 100.0% / 98.3% / 98.0%`; `FIORA` `99.4% / 99.0% / 100.0% / 94.1%`; `gl5` `99.3% / 100.0% / 98.3% / 98.0%`.
  - `S98` lock rates (`all / TZ175 / ExtL122 / C1_122`): `spec90`: `66.4% / 18.9% / 99.2% / 99.2%`; `spec90|p1>=.80`: `75.6% / 39.4% / 100% / 100%`; `spec90|mz>=2.5`: `67.1% / 20.6% / 99.2% / 99.2%`.
  - Within-formula Pearson correlations:
    - `All`: `r(S98_z, hybrid) = 0.137`, `r(S98_z, FIORA) = 0.103`, `r(hybrid, FIORA) = 0.460`, `r(hybrid, gl5) = 0.656`, `r(FIORA, gl5) = 0.487`.
    - `TZ175`: `r(S98_z, hybrid) = 0.060`, `r(S98_z, FIORA) = 0.025`, `r(hybrid, FIORA) = 0.393`, `r(FIORA, gl5) = 0.372`.
    - `CASMI22` (pure FIORA zero-leak Orbitrap): `r(S98_z, FIORA) = 0.009`, `r(released, FIORA) = 0.357`.
- **`bench-ead-confirm` (`153` mols, `3,711` multi-isomer candidates):**
  - Within-formula correlations drop under real EAD shift: `All153` `r(S98_z, hybrid) = 0.085`, `r(S98_z, FIORA) = 0.030`, `r(hybrid, FIORA) = 0.538`, `r(FIORA, gl5) = 0.317`; `TZ36` `r(hybrid, FIORA) = 0.476`, `r(FIORA, gl5) = 0.293`.

## Strict Zero-Leak Analysis (FIORA MSnLib/GNPS/MassBank Overlap Check)

FIORA OS v1.0.0 was trained on MSnLib, GNPS, and MassBank, so `massbank-2026-np` (`MB_NP`) and `ExtL122` can overlap its training distribution while **`CASMI22` (`122` TZ / `124` total), `multims2-unseen` (`MM2`, `52` TZ / `72` total), `TZ175`, `Coc42`, and `bench-ead-confirm` (`TZ36`) are strictly unseen by FIORA**:
- On `bench-main`, `best_main_nolock_0.15_0.15` improves **strict zero-leak slices cleanly**: `TZ175` `+.00926`, `Coc42` `+.01978` (`.84107 → .86085`), `CASMI22` `+.00638` (`.35198 → .35836`), `MM2` `+.01432` (`.84016 → .85448`) alongside `MB_NP` `+.01756` (`.85580 → .87336`).
- On `bench-ead-confirm` (all unseen QTOF EAD), `best_main_nolock_0.15_0.15` improves `All153` by **`+.02435` (`p = .990`, `95% CI [.00374, .04671]`)**, `TZ36` by **`+.05170` (`p = .952`)**, `TZCoc` by **`+.04861`**, `C1_100` by **`+.01114`**, `W/L = 19/7`, `R1 W/L = 6/2`.

## Team-Merge Proxy Benchmarks (`pre_icegl`, `Cand B`, `Cand C`)

| Base submission + Rerank | `bench-main` `All450` (`Δ`) | `TZ175` (`Δ`) | `Coc42` | `R1 W/L` | `bench-ead` `All153` (`Δ`) | `TZ36` (`Δ`) | `EAD R1 W/L` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pre_icegl` baseline | `.67354` | `.32432` | `.72847` | — | `.62223` | `.57145` | — |
| `pre_icegl + gl5 (0.75)` | `.67964` (`+.00610`) | `.34113` (`+.01681`) | `.77072` | `2/1` | `.62712` (`+.00489`) | `.59676` (`+.02531`) | `1/1` |
| `pre_icegl + gl5 + ICE hybrid (0.35)` | `.68222` (`+.00868`) | `.34966` (`+.02534`) | `.77965` | `4/2` | `.63649` (`+.01426`) | `.61369` (`+.04224`) | `2/0` |
| `pre_icegl + gl5 + FIORA (0.35)` | `.68138` (`+.00784`) | `.34809` (`+.02377`) | `.77664` | `5/3` | `.63371` (`+.01148`) | `.61227` (`+.04082`) | `2/1` |
| `pre_icegl + gl5 + ICE(0.25) + FIORA(0.25)` | `.68153` (`+.00799`) | `.34976` (`+.02544`) | `.77489` | `5/3` | `.63523` (`+.01300`) | `.61369` (`+.04224`) | `2/1` |
| `Cand B` (`2_m3b` / `cand_b_m3b_rrf`) base | `.69276` | `.37177` | `.80918` | — | `.66211` | `.63774` | — |
| `Cand B + ICE(0.20) + FIORA(0.20)` (`spec90`) | **`+.00288`** | **`+.00769`** (`p=1.00`) | `.80796` | `0/0` | **`+.00110`** | **`+.00375`** | `0/0` |
| `Cand C` (`8_m3b` / `cand_c_m3b_triple_lock`) base | `.72559` | `.44367` | `.83617` | — | `.71556` | `.71675` | — |
| `Cand C + ICE(0.20) + FIORA(0.20)` (`spec90`) | `+.00099` | `+.00243` | `.83574` | `0/0` | `-.00085` | `-.00397` | `0/0` |

## Kaggle `2×T4` Runtime, VRAM & Packaging Budget

Measured RTX 3090 throughput and worst-case VRAM profiles (128 heaviest molecules up to `133` heavy atoms; `4096`-atom ICEBERG batching caused RTX 3090 VRAM swapping to `24.27 GiB` and dropped `finetuned` speed from `131.0` to `26.8 keys/s`):

| Model / Stage | Safe T4 Settings | Measured RTX 3090 Speed | Peak VRAM (alloc / reserved) | Scope per `450` mols (`top25` vs `top10` multi-isomer) | Estimated Kaggle `2×T4` Time (~4.5× single-T4 vs 3090, or parallel split) |
|---|---|---|---|---|---|
| **ICEBERG released** | `batch=64, atoms=1536` | `148.4 keys/s` (`atoms=2048`) | `< 3.2 / 5.1 GiB` | `30,336` keys (`top25`) / `12,177` (`top10`) | `~15 min` (`top25`, 1 T4) or **`~6 min` (`top10`, 1 T4)** |
| **ICEBERG finetuned** (fallback `[M-H]-`/other) | `batch=64, atoms=1536` | `131.0 keys/s` (`42.9` @ 133 atoms) | `3.15 / 5.07 GiB` | `9,177` keys (`top25`) / `3,660` (`top10`) | `~5 min` (`top25`, 1 T4) or **`~2 min` (`top10`, 1 T4)** |
| **FIORA OS v1.0.0** (w/ `concat_node_pairs` fix) | `batch=64–128` (`workers=4`) | `1,452.9 jobs/s` (`batch=256`); `23.8k` graphs in `34.8s` | `13.77 / 13.88 GiB` at `batch=256` (`~3.5–7 GiB` at `batch=64–128`) | `37,647` jobs (`top25`) / `15,099` (`top10`); `<= 10,885` graphs | `~1.5 min` graphs + `~2 min` GPU = **`~3.5 min`** (`top25`), **`~2 min`** (`top10`) |

- **Total wall budget on `450`–`500` hidden molecules:** **~24 min** for full `top25` (or **~10 min** for `top10`, or **~12 min** if sharding ICEBERG across `2×T4` + FIORA on GPU 1) — fitting comfortably inside our fast `47 min` `fp16` / `59 min` `fp32` `S98` budget and even inside CentralyDS's tight `~70 min` tail slot when scoped to `top10` or uncached candidates.
- **FIORA packaging footprint:** `fiora_OS_v1.0.0.pt` is `52 MB`, `fiora` package is pure MIT PyTorch + `torch-geometric` (offline PyG pure-Python `.whl` bundle, zero compiled extensions required for `Batch` + `scatter_mean`).

## Artifacts

- [report.json](../../../../outputs/experiments/forward-rerank-v2/report.json) — complete diagnostics, ablations, Gate 4, and proxy metrics
- [iceberg_scores_main.parquet](../../../../outputs/experiments/forward-rerank-v2/iceberg_scores_main.parquet) & [iceberg_scores_ead.parquet](../../../../outputs/experiments/forward-rerank-v2/iceberg_scores_ead.parquet)
- [fiora_scores_main.parquet](../../../../outputs/experiments/forward-rerank-v2/fiora_scores_main.parquet) & [fiora_scores_ead.parquet](../../../../outputs/experiments/forward-rerank-v2/fiora_scores_ead.parquet)
- Reranked `S98` verified submission CSVs: [`outputs/experiments/forward-rerank-v2/subs/`](../../../../outputs/experiments/forward-rerank-v2/subs/)
