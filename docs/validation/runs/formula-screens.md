# Formula screens (2026-11-14)

Two encoder-only screens against the reference `encoder-screen-512-gems-3p` (formula top-1 .902, novel .873,
`val/retrieval` .0947), same config (`pre-512-gems-3p-cool` warm start, 2,048 validation molecules, LR 4e-4, 5
epochs). Plan and decision tree: [MIST in training](../../research/encoder/mist-in-training.md).

| Run | Change | State |
|---|---|---|
| `encoder-screen-512-gems-3p-formula-only` | `trainer.fingerprint_weight 0` (new field, default 1): no fingerprint loss; formula and retrieval losses kept | running since 13:57, about 22 min, 9.3 it/s |
| `encoder-screen-512-gems-3p-full-formula-list` | Formula loss over every candidate within 10 ppm instead of 512 random ones drawn once per structure and cached (`MAX_FORMULA_CANDIDATES` and the cache removed); code copy `outputs/experiments/full-formula-list/code` | queued after the formula-only screen (`queue.sh`); rows per batch of 128: median about 216k, p99 about 1.2M (today at most 66k); enumeration up to 50 ms per heavy molecule in 12 workers; step speed checked at start |

| `mist-formula-judge` (experiment 5) | MIST fine-tune from the released weights (as `finetune-all-adducts`: 22,000 steps, batch 256, seed 20261101) plus a linear judge head on MIST's precursor token: each spectrum also runs under one wrong formula drawn from the screen encoder's three best others, two-way cross-entropy at weight .1 beside the fingerprint loss. Rows: the full joint cache `outputs/experiments/modular-pipeline/joint-annotations` (fold-0 training spectra whose structure has a graph), built first by the job if absent (about 11 min). Code copy `outputs/experiments/mist-formula-judge/code`. Readout: encoder top 4 (with and without votes) + mean judge logit over the molecule's spectra, 2,016 validation molecules | queued: `queue-research.d/50-mist-formula-judge.sh`, about 40 min (cache 11, fine-tune about 23 at an estimated 16.5 steps/s, readout 3); log `outputs/experiments/mist-formula-judge/job.log` |
| `mist-memory-offset` (experiment 6) | MIST fine-tune from the released weights (same settings) whose final fingerprint is sigmoid(MIST logit + a × prior logit + b), a and b per adduct from zero; the prior is the screen encoder's kNN prior per structure, own structure excluded (`build_mist_priors.py`, cache `outputs/experiments/mist-memory-offset/priors`, GPU, about 6 min). Code copy `outputs/experiments/mist-memory-offset/code`. Readout: probe 1 (validation-300 outside MassSpecGym training, all adducts, 201 rows); the fixed mean reproduces .753 / .678 / novel .569 in the CPU check | queued: `queue-research.d/60-mist-memory-offset.sh`, about 22 min (priors 6, fine-tune about 13 at an estimated 30 steps/s, readout 1); log `outputs/experiments/mist-memory-offset/job.log`. Its gate in the design (step 0 pays on board-like) is not read yet |
| Multiplex formula labels (experiment 7) | Not built: Multiplex is not downloaded (no download in `data/external`), and the spectra cache, ¹³C filter and masked-retrieval dataset change could not be built and checked before the queue reached its job folder | left out |

Every job guards itself: steps per second written every 500 steps after warm-up; the job kills its training by PID and stops if a window falls under 70% of the estimate, if GPU use over a 30 s sample after the first window is under 80%, if no speed arrives within 15 min or none for 5 min after. Cache builds run under a timeout (40 and 30 min).

Bars: experiment 5 formula top-1 ≥ .925 and novel ≥ .90 (encoder plus judge, votes); without votes ≥ .90 means the formula step no longer needs the memory. Experiment 6 beats the fixed mean: recall .753, isomer RR .678 (novel .569).

Bars (experiment 1): formula top-1 ≥ .915, and ≥ .80 on molecules with more than 512 candidates (.768 today).

## Results (2026-11-14 evening)

- **MIST as formula judge** (`outputs/experiments/mist-formula-judge`, rerun 18:21-18:42 after a speed-guard kill):
  formula top-1 on 1,860 validation molecules, encoder alone .902, judge alone .905, **encoder + judge .930**; novel
  .875 / .867 / **.905**; more than 512 candidates .776 / .805 / **.822**. Passes its bars (≥ .925, novel ≥ .90).
- **Formula-only and full formula list, final epoch** (read 2026-11-23, 2,016 molecules, with votes): formula top-1
  reference .902, formula-only .885, full list .887; more than 512 candidates (491) .768 / .727 / .743; top-5 .959 /
  .958 / .958. The full list misses its bars (≥ .915, ≥ .80 above 512); its ≤ 512-candidate molecules, whose loss
  was unchanged, moved 1.1 points too, so read it as no gain. Table and the error anatomy in
  [formula decoding head](../../research/encoder/formula-decoding-head.md#the-full-list-softmax-did-not-help). These reads predate the 2026-11-24
  measured-adduct fix for validation queries ([data rules](../../data/data-rules.md#rules)).
- **Memory prior inside MIST** (`outputs/experiments/mist-memory-offset`, rerun 20:56-21:08 after a speed-guard
  kill): 201 rows, recall / isomer RR / novel RR: fixed mean of MIST and encoder .753 / .678 / .569; offset MIST .751 /
  .675 / .561; mean with offset MIST .764 / .668 / .562. Does not beat the fixed mean on rank; closed.
