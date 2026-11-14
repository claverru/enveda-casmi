# Overnight plan, 2026-11-10/11: decoder pretraining and fine-tune at 512

Finished 2026-11-11 09:50. Durable findings: [Encoder width 512](../../research/encoder/width-512.md), [full cache against 5M](../full-pretraining.md#full-cache-against-5m-at-matched-encoders-2026-11-11), [E1 result](../../research/encoder/pool-memory-retrieval.md#e1-result-2026-11-11-gate-1-fails), [QK norm at width 512](../../research/encoder/qk-norm-width.md), [night artifacts](../../research/review/2026-11-11-night-artifacts.md). This page keeps the plan and the run-by-run log.

## Morning summary (written 08:25)

**Best configuration against the incumbent:** unchanged. The incumbent stays `ft-fixed-h` (p̂ .0634 at 503; its
same-code twin `ft-gate-h` .0667), both on the full-cache decoder. No run tonight beat it, because every stage-3 run
used a 5M decoder, which costs p̂ −.0214 ± .0042 at 256 (`ft-wsd-5m-h` − `ft-gate-h`), the largest effect of the
night.

**Most promising for adoption: the 512-wide encoder with QK norm and two GeMS passes** (`ft-wide512-qk-lr2-h`, code
copy `qknorm`, peak 2e-4). At matched 5M decoders and the same rate it leads the 256 encoder on novel p̂ +.0060 ±
.0047 (all +.0027 ± .0034), true mass +.0182 ± .0029 at 503. **Re-validated at 2,008 × 32: p̂ +.0051 ± .0015
(3.4 SE; .0474 against .0422), relatives +.0075 ± .0023, novel +.0024 ± .0018, true mass +.0144 ± .0016.** This is
the first architecture change since the gate whose bit gain reaches p̂. Against the matched 2-pass 256 control
(`ft-wsd2p-5m-lr2-h`, 2,008 × 32 p̂ .0404) the lead is p̂ +.0070 ± .0015 (relatives +.0104 ± .0023, novel +.0029 ±
.0017): the second GeMS pass does not help at 256, so the gain is width. Adopting it needs a full-cache decoder
pretraining at token width 512 (about 12.6 h at 58 ms a step), a 512 encoder pretrained for two GeMS passes with QK
norm (2 h), and the fine-tune at a 2e-4 peak; the QK-norm code lives in the copy
`outputs/experiments/encoder-screen/qknorm` and would move into `src/`.

**What the night established:**

| Question | Answer | Evidence |
|---|---|---|
| Why did every 512 encoder collapse? | GeMS pretraining at 512 drives layer-0 attention logits to ~5.8M; fine-tunes from it collapse | attention statistics; clipping the logits at 50 did not stop it |
| Does QK norm fix it? | In the encoder-only screen yes; in stage 3 only at a 2e-4 peak (4e-4 collapsed at step ~3,450) | `encoder-screen-pre-wide512-qk-cool`, `ft-wide512-qk-h`, `ft-wide512-qk-lr2-h` |
| Is one GeMS pass enough at 512? | No: the 2-pass encoder beats the 1-pass one on every bit metric (rare recall +.020 ± .004, formula +.039 ± .009) | `encoder-screen-pre-wide512-qk-2p-cool` (user's hypothesis) |
| What does QK norm cost? | About .02 of formula top-1 at either width; not worth it at 256 | `encoder-screen-pre-256-qk-cool` |
| Does the decoder at 4e-4 help the 512 run? | No: backbone at .5× with the rest at 4e-4 is worse (p̂ −.0052 ± .0032, formula −.020) | `ft-wide512-qk-enc-h` |
| Does token width help decoder pretraining? | No: 5M decoder losses at token widths 256 and 512 are the same | `pretrain-5m-t256`, `pretrain-5m-t512` |
| Pool memory E1 (frozen query + structure tower)? | Fails gate 1 decisively (novel weighted Tanimoto .181 against .249 for training) | `pool-tower` |
| Code artefacts? | None behind the 512 results; the infinite formula loss is a compile artefact on single-molecule batches (low impact) | [night artifacts](../../research/review/2026-11-11-night-artifacts.md) |

**Reminder:** discuss contrastive encoder pretraining using spectra conditions (user, 04:45).

Plan written 22:30 CET; the user chose the full plan with E1. Code in place by 22:40: change 1 (both trees, checked against `nn.MultiheadAttention` at token widths 256 and 512), change 2 (`scripts/adhoc/build_warm_start.py`, reproduces `deep6-warm-start.pt` key for key), change 3 (`scripts/adhoc/probe_pool_tower.py`, CPU smoke test of the tower and the pool stream), change 4 (`qkcos` copy, logits bounded at ±20); the 5M cache collates and a 512 decoder-pretraining loss runs on CPU. Lines are appended after the gate. Window: from the end of the decoder checks (about 23:25)
to 09:30 CET 2026-11-11, 10 h 05 min, one GPU job at a time. Front, by the user's decision: a small 5M decoder
pretraining with 512-wide condition tokens, then stage 3 at 512 from the QK-normalised 512 encoder.

## Blocking finding: the decoder crashes at `model.dim` 512

`GraphLayer.cross` is `nn.MultiheadAttention(dim, kdim=token_dim, vdim=token_dim)`
(`src/enveda_casmi/modeling/graph.py:167-174`). With `token_dim` (`model.dim`) equal to `graph_dim` (512 = 512)
PyTorch registers one `in_proj_weight` and sets `q_proj_weight`, `k_proj_weight` and `v_proj_weight` to `None`, and
`graph.py:266-286` reads those three directly. Every 512 run so far was encoder-only, so the denoiser never ran at
this width. Decoder pretraining and the fine-tune at 512 fail at their first step until this is fixed (code change 1).

## Code needed before the night

| # | Change | Size | Needed for |
|---|---|---|---|
| 1 | `graph.py`: take the cross-attention q, k, v weights from `in_proj_weight.chunk(3)` when the widths are equal, else from the separate weights (256 checkpoints keep their keys). Apply to `src/` and to the copy `outputs/experiments/encoder-screen/qknorm/enveda_casmi/modeling/graph.py` (the copy shadows the whole package). CPU check: one pretraining batch through `pretraining_losses` at `model.dim` 512, and `decoder-pass-1.pt` still loads at 256 | about 8 lines, twice | every 512 decoder job (mandatory) |
| 2 | `scripts/adhoc/build_warm_start.py` (`--checkpoint`, `--decoder`, `--output`, plus the runner's config and `--run-id`): screen checkpoint `state_dict` without the `model.` prefix, minus `diffusion.*`, `encoder.predictor.detector.*` and `encoder.predictor.detection.*`, then the decoder file's keys on top. This reproduces `deep6-warm-start.pt` (checked tonight: 522 − 41 = 481 keys, all 372 decoder keys equal `decoder-pass-1.pt`, gate slope and centre kept). CPU only | about 35 lines + index row | chaining the fine-tunes through the runner without a hand step |
| 3 | `scripts/adhoc/probe_pool_tower.py`: experiment E1 of [pool memory](../../research/encoder/pool-memory-retrieval.md#smallest-decisive-experiment-e1-frozen-query-with-a-new-structure-tower-no-encoder-training), reusing `probe_pool_prior.py`; gate 1 applied inside the script so gate 2 samples only on a pass | about 160 lines | optional job 7 |
| 4 | Code copy `qkcos` from `qknorm`: L2-normalised queries and keys with a fixed scale replacing the two LayerNorms (a hard bound on the logits) | about 10 lines | fallback A only |

Without change 2 the supervising session runs the same three steps by hand after each pretraining
(`torch.load(..., mmap=True)`, CPU, about 2 min) and appends the fine-tune line afterwards.

## Gate (about 23:15, after `encoder-screen-pre-wide512-qk-cool`)

Control `encoder-screen-pre-wsd-cool1` (3 × 256, no QK norm): 11,369 steps, warmup ends at step 2,274; training
fingerprint loss .023-.026 and formula .001-.004 over steps 2,400-2,570; final epoch, novel: precision .369, rare
recall .334, true mass .363, false strength .252 (`outputs/training/encoder-screen-pre-wsd-cool1/fold-0/metrics/metrics.csv`).

- **Pass:** training fingerprint loss stays under .035 and formula under .006 from step 1,500 to the end (the
  collapsed runs sat at .045-.054 and .010-.013), and final-epoch novel precision and rare recall, paired by molecule
  on `validation/epoch-4.parquet`, are each no lower than −1 standard error against the control.
- **Fail A:** collapse (losses at the degraded level at any point after step 1,500).
- **Fail B:** no collapse, but novel precision or rare recall below −1 standard error.

Two constraints on queuing:

- The runner has no conditions, so the lines below are appended by the supervising session after the gate.
- `decoder_checks.sh` (session scratchpad, running) launches `eqv-gate` 20 s after the screen exits, outside the
  runner. A line already waiting in `jobs.txt` would start at the same moment and share the GPU. Append nothing until
  `eqv-gate-rv` has exited (about 23:25).

## Pass branch: ordered jobs

Paths abbreviated: `$R` = `.`, `$T` = `$R/outputs/training`,
`$E` = `$R/outputs/experiments/encoder-screen`; write them out in `jobs.txt`.

| # | Runner line | Start → end | Depends on |
|---|---|---|---|
| 1 | `pretrain-5m-t512\|outputs/experiments/encoder-screen/qknorm\|--model.dim 512 --pretraining.pubchem-molecules 5000000 --pretraining.epochs 3\|scripts.pipeline.pretrain` | 23:25 → 01:30 | gate pass, change 1 |
| 2 | `ws-wide512-qk\|\|--checkpoint $T/encoder-screen-pre-wide512-qk-cool/fold-0/checkpoints/last.ckpt --decoder $T/pretrain-5m-t512/decoder.pt --output $E/wide512-qk-warm-start.pt\|scripts.adhoc.build_warm_start` | 01:30 → 01:33 | job 1, change 2 |
| 3 | `ft-wide512-qk-h\|outputs/experiments/encoder-screen/qknorm\|--model.dim 512 --paths.decoder-weights $E/wide512-qk-warm-start.pt\|` | 01:33 → 02:18 | job 2 |
| 4 | `pretrain-5m-t256\|\|--pretraining.pubchem-molecules 5000000 --pretraining.epochs 3\|scripts.pipeline.pretrain` | 02:18 → 04:23 | job 3 finished without collapse |
| 5 | `ws-wsd-5m\|\|--checkpoint $T/encoder-screen-pre-wsd-cool1/fold-0/checkpoints/last.ckpt --decoder $T/pretrain-5m-t256/decoder.pt --output $E/wsd-5m-warm-start.pt\|scripts.adhoc.build_warm_start` | 04:23 → 04:26 | job 4 |
| 6 | `ft-wsd-5m-h\|\|--paths.decoder-weights $E/wsd-5m-warm-start.pt\|` | 04:26 → 05:03 | job 5 |
| 7 | `pool-tower\|\|--checkpoint $T/ft-fixed-h/fold-0/checkpoints/last.ckpt --generation.sample-batch 256\|scripts.adhoc.probe_pool_tower` | 05:03 → 05:50 | change 3 only |
| 8 | `rv-ft-wide512-qk-h\|outputs/experiments/encoder-screen/qknorm\|--model.dim 512 --checkpoint $T/ft-wide512-qk-h/fold-0/checkpoints/last.ckpt --validation.molecules 2048 --generation.validation-samples 32 --generation.sample-batch 256\|scripts.adhoc.validate_checkpoint`, then `rv-ft-wsd-5m-h` (same without the code copy and `--model.dim`) | 05:50 → 07:00 | only if job 3 − job 6 is at or above +1 standard error on p̂ or novel p̂ at 503 |
| 9 | `pre-256-qk\|outputs/experiments/encoder-screen/qknorm\|--encoder-pretraining.epochs 1 --encoder-pretraining.pass-decay 1.0\|scripts.pipeline.pretrain_encoder`, `pre-256-qk-cool` (`--cooldown-from $T/pre-256-qk/checkpoints/pass-1.ckpt --cooldown-steps 8192 --cooldown-rate 0.0004`), `encoder-screen-pre-256-qk-cool` (`--trainer.encoder-only --validation.molecules 2048 --paths.encoder-weights $T/pre-256-qk-cool/encoder.pt`), all on the `qknorm` copy | 07:00 → 07:50 | only if the 512 screen beat the control by 2 standard errors on novel precision or rare recall |

GPU time: unconditional jobs 1-7 6 h 25 min (end 05:50); with both conditional blocks 8 h 25 min (end 07:50) of the
10 h 05 min window. Nothing is added to fill the remaining 1 h 40 min.

### Job 1: the 5M recipe at 512

- **Earlier recipe:** `pretrain-5m-clean` (`outputs/training/pretrain-5m-clean/config.yaml`, `manifest.json`;
  [Bit pretraining](bit-pretraining.md)): cache `data/prepared/pretraining-v1.1-4a732d200b2c` (4,381,818
  structures, COCONUT plus the seeded 5M PubChem sample), clean top-64 bit tokens, 3 passes, 122,070 steps, 20%
  warmup then cosine, 8e-4, 256-wide denoiser, 1 h 14 min. Its decoder no longer loads (hydrogen classes changed on
  2026-11-07, [full pretraining](../full-pretraining.md#setup)).
- **Tonight:** the same cache and passes on the current code. `--pretraining.pubchem-molecules 5000000` resolves to
  `pretraining-v1.1-4a732d200b2c` (`config.py` `pretraining_settings`; hash checked), which is the old on-bit format and
  still read by `OnBitGraphs` (`data/dataset.py:456`). Schedule is the code's only one: 25,000 warmup steps (20% of
  the run, as before), then 4e-4 × .5 per pass, ending at 5e-5. 4e-4 is the 512-wide denoiser's rate
  ([Decoder size](../../research/decoder/decoder-size.md), option B); 8e-4 belonged to the 256-wide denoiser.
- **Duration:** about 110 molecules a step, so 119-122k steps × 58.4 ms
  ([training speed](../training-speed.md#optimisation-pass-2026-11-10)) = 1 h 56 min to 1 h 59 min, plus start-up and
  four 2 GB checkpoints: 2 h 05 min. `--resume` continues from `checkpoints/last.ckpt` (every 100k steps and each pass).
- **Code copy:** the decoder weights are the same from either code (the peak encoder is not in the pretraining
  graph, `training/pretraining.py` `DECODER_PREFIXES`). Run it from `qknorm` anyway so every 512 artefact, including
  the full pass checkpoints, has one code identity. Jobs 3 and 8 must use `qknorm`: the screen checkpoint carries
  `query_norms` and `key_norms`, which the source model rejects as unknown weights (`training/lightning.py:193`).
  Jobs 4-6 run on the source.

### Stage 2 and stage 3 at 512

Stage 2 is the gate screen itself (5 encoder-only epochs with its kNN memory), as `encoder-screen-pre-clean` was for
`clean-warm-start.pt`. Stage 3 is job 3, the `ft-gate-h` / `ft-deep6-h` recipe (`detection_weight` .1, 503
molecules × 16), about 45 min against 35 for `ft-deep6-h`.

### Controls

| Result | Paired against | Reads |
|---|---|---|
| `ft-wide512-qk-h` (job 3) | `ft-wsd-5m-h` (job 6): same 5M decoder recipe at 256 tokens, encoder from `encoder-screen-pre-wsd-cool1`, the screen's own control | width plus QK norm on p̂ and novel p̂, final epoch, 503 |
| `ft-wsd-5m-h` | `ft-gate-h` (p̂ .0667; decoder `decoder-pass-1.pt`, 775,898 steps) | what the 5M decoder costs against the full-cache one; the encoders differ (`pre-clean` against `pre-wsd-cool1`, level in the screens) |
| `pool-tower` | the `base`, `pool` and `both` rows of `outputs/training/pool-prior/summary.md` | gates 1 and 2 of E1 |

Job 3 cannot be read against `ft-gate-h` alone: full-cache against 5M pretraining was worth p̂ +.0094 ± .0031
(`full-d512-e5`, [full pretraining](../full-pretraining.md#fine-tune-from-pass-1)), the size of the effect being
tested. Jobs 4-6 are therefore part of the decision, not an extra.

## Fallback branches

- **Fail A (collapse again).** No 512 decoder, no 512 fine-tune. First run the session's `attention_stats.py` on the
  collapsed checkpoint (2 GPU min). If layer-0 logits are still unbounded and change 4 is in place: `pre-wide512-cos`,
  `pre-wide512-cos-cool`, `encoder-screen-pre-wide512-cos-cool` on `qkcos` with the `pre-wide512-qk` arguments
  (1 h 35 min, to about 01:00), same gate; on a pass the whole pass branch still fits (ends about 07:30 without
  blocks 8-9). If the logits were bounded and it collapsed anyway, the layer-0 explanation is wrong: run job 7 only
  and stop.
- **Fail B (stable but below the control).** Width does not pay at stage 2; skip jobs 1-6 and 8. Run block 9
  (QK norm at 256, 50 min) to tell whether QK norm or width cost the bits, then job 7.
- **Job 3 collapses or ends below `ft-gate-h` by more than 3 standard errors.** Skip jobs 4-6 and 8; job 7 runs next.
- **Job 1 crashes.** Fix and relaunch at once (`--resume` if a checkpoint exists); jobs 2-3 wait on its `decoder.pt`.

## What else is worth running, ranked

1. **The matched 256 control (jobs 4-6), 2 h 45 min.** Required to read job 3, see above.
2. **E1 pool tower (job 7), 45 min, new code.** The largest measured ceiling: oracle pool neighbours take p̂ .0603 →
   .2606 and novel .0232 → .2985 with a frozen model, and a crude bit lookup averaged with the training prior already
   gives +.0087 ± .0031 ([pool prior result](../encoder-pretraining.md#pass-count-and-annealing-2026-11-10),
   `outputs/training/pool-prior/summary.md`). It trains only a small tower, needs no gate from the 512 line and is
   the one job that runs in every branch. It is a second front; drop it if the night should stay on 512 alone. E2
   (the end-to-end fine-tune) is not for tonight: it needs E1's signal and per-epoch pool refreshes.
3. **Re-validation at 2,008 × 32 (block 8), conditional.** Adopting 512 commits a full-cache pass (775,898 steps ×
   58.4 ms = 12.6 h), so a positive 503 result is re-validated before that decision.
4. **QK norm at 256 (block 9), conditional.** Separates QK norm from width, as the
   [width entry](../encoder-pretraining.md#pass-count-and-annealing-2026-11-10) already planned.

Not proposed: a second GeMS pass, 6 layers or a longer cooldown (all level), a full-cache 512 decoder pass (longer
than the window, and premature before job 3), reruns of any finished run.

## Risks

- **Decoder at 512 (blocking):** the crash above. Also new at this width: the cross-attention uses the fused
  `in_proj_weight` initialisation, and compilation sees new shapes; watch the first 2,000 steps of job 1 for the loss
  falling as in `pretrain-full-d512` (graph .123 at 10-20k).
- **Memory:** low. The bank stays 2.54M × 256 in bf16 at any width (`MEMORY_DIM`, `modeling/memory.py:41-43`); a 512
  encoder searches it through `memory.query`, a frozen random 512 → 256 projection. Decoder pretraining peaks at
  6.7 GiB at `graph_dim` 512 and the 256 fine-tune at about 7 GiB; the 512 encoder adds well under 2 GiB on the 24 GB
  card. Sample batches are pair-capped.
- **Bank and warm start:** the warm start must keep `encoder.memory.*` including `encoder.memory.query.*` from the
  screen checkpoint; a fresh projection would make the stored embeddings meaningless until the first refresh. The
  recipe in change 2 keeps them. Each warm start is 1.65 GB; 578 GB free.
- **Collapse in stage 3:** job 3 warms up to 4e-4 again over its first 2,274 steps, the window where every unnormalised
  512 screen collapsed. Watch fingerprint and formula losses there against `ft-gate-h`; stop on the degraded level.
- **5M cache on today's code:** not run since the 2026-11-07 format change; collate one batch on the CPU before queuing.
- **Machine restart:** Windows Update killed `pretrain-full-d512` on 2026-11-08; the runner does not restart itself.

## Log

- **22:35 `pre-wide512-qk`** (one GeMS-A pass, 512, QK norm): detection accuracy .9739, loss .0735 at the end of the
  pass (3 × 256 .9691 / .0863; 512 without QK norm .9706 / .0821; 6 × 256 .9728 / .0763). **22:42 cooldown:** .9760 /
  .0678 (3 × 256 .9717 / .0790; 512 without QK norm .9738 / .0737). The best GeMS fit so far: bounding the layer-0
  logits also helps pretraining.
- **22:40 bank width (user decision):** `EmbeddingMemory` now stores `model.dim`-wide rows with no projection
  (`MEMORY_DIM` and the frozen random `memory.query` removed in `src/` and both copies; 256 runs unchanged). Every
  earlier 512 run searched the bank through a frozen random 512 → 256 projection. Fused search at depth 512: same
  values as the plain search, 16.5 against 20.3 ms per 256-query chunk; its kernel (12.4 ms) is near the bare matmul
  (10.1 ms), so the blocks stay as tuned for 256.
- **23:10 gate screen `encoder-screen-pre-wide512-qk-cool`** (512, QK norm, 512-wide bank, 4e-4): no collapse (training
  losses smooth through the end of warmup), but behind at every epoch. Final epoch, novel, paired against
  `encoder-screen-pre-wsd-cool1` (3 × 256): precision −.0057 ± .0015, true mass −.0076 ± .0016, rare recall
  −.0136 ± .0037, false strength +.0018 ± .0014, formula top-1 −.0599 ± .0091 (.840 against .903); against the
  6 × 256 screen: precision −.0061 ± .0017, true mass −.0118 ± .0018. **Gate: fail B** (stable, below the control).
  The formula head is the largest gap: training formula loss stayed near .008 from step 900 where the 256 screen
  reached .004, while the unnormalised 512 screens matched the 256 formula loss until they collapsed, which points at
  QK norm (bounded logits cannot form the near-exact mass matches the formula head uses) rather than width.
- **Decision (23:12):** the user's decided 512 decoder pretraining and 512 fine-tune run anyway (stage 2 is not
  decisive for p̂: depth moved bits but not p̂), with the matched 256 control and E1 as planned; block 9 (QK norm at
  256) becomes unconditional after E1, to separate QK norm from width. A subagent diagnoses the formula deficit and
  proposes a stability fix that keeps sharp attention.
- **23:22 decoder-path checks pass.** `eqv-gate` (the `ft-gate-h` recipe on today's code, 700 steps): graph .443 against
  .442 and hydrogens .2238 against .2238 at steps 0-99, later windows within run-to-run drift and no worse.
  `eqv-gate-rv` (re-validation of `ft-gate-h` on today's code) against the original-code re-validation: p̂ +.0012 ±
  .0009, found +.006 ± .006, bit precision +.0002 ± .0002. So `ft-deep6-h`'s slow epoch 0 came from the 6-layer warm
  start, and its verdict (level on p̂) stands.
- **23:22 queued:** `pretrain-5m-t512` → `ws-wide512-qk` → `ft-wide512-qk-h` → `pretrain-5m-t256` → `ws-wsd-5m` →
  `ft-wsd-5m-h` → `pool-tower` → `pre-256-qk` → `pre-256-qk-cool` → `encoder-screen-pre-256-qk-cool`.
- **23:35 second GeMS pass at 512 (user idea: the 4× larger encoder may be underfit after one pass).** New option
  `pretrain_encoder --continue-from` (resumes a pass checkpoint with its optimizer and schedule). Queued after the 512
  decoder pretraining: `pre-wide512-qk-2p` (continues `pre-wide512-qk/checkpoints/pass-1.ckpt` for pass 2 at the
  constant 4e-4), `pre-wide512-qk-2p-cool`, `encoder-screen-pre-wide512-qk-2p-cool`. The 512 warm start and fine-tune
  are held until that screen, then built from whichever 512 screen is better; the 256 control, E1 and QK norm at 256
  follow. At 256 a second annealed pass was level (`pre-wsd-cool2`).
- **00:00 QK-norm diagnosis** ([QK norm at width 512](../../research/encoder/qk-norm-width.md)): the formula deficit is
  in the encoder (head-only top-1 .848 against .920, −.072 ± .007, worst on isobaric candidates above 700 Da with mDa
  swaps) but **not** a loss of attention sharpness: the 256 checkpoint keeps its top-1 with layer-0 logits capped at
  5 or layer-0 attention made uniform; the pretrained QK encoder probes as well as the others (linear probe .685
  against .690); the QK fine-tune reached a different solution (weak per-token path, mixing-layer max logit 129,
  pretrained residual stream 3× larger). Recommended: clip q and k norms (logits bounded at ±50, no parameters,
  varlen kept) instead of normalising them. Code copy `outputs/experiments/encoder-screen/qkclip` (from today's
  `src/`, 512-wide bank; CPU check: bound exact, `pre-wide512-cool` loads). Queued its stage-1 screen
  `encoder-screen-pre-wide512-cool-clip` from the unnormalised 512 encoder, before the second-pass chain. Pass: no
  collapse past step 2,300, training formula loss ≤ .005 over steps 1,200-1,800, novel formula top-1 near .903; then
  the clip pretraining (95 min) is the candidate for the slack.
- **01:17 `pretrain-5m-t512`** (5M cache `pretraining-v1.1-4a732d200b2c`, token width 512, 3 passes, 122,190 steps, 2 h at
  16 steps a second): graph loss .158 (steps 0-10k) → .121 (10-20k, the full-cache 512 run had .123 there) → .103
  (end of pass 1) → .101 (pass 2); `decoder.pt` written.
- **01:21 clip screen `encoder-screen-pre-wide512-cool-clip`** (q/k norms clipped to a logit bound of 50, from the
  unnormalised `pre-wide512-cool` encoder, code `qkclip`): **collapsed** at about step 1,950 with the unnormalised
  signature (fingerprint .033 → .045, formula .006 → .009 over steps 1,800-2,100), so stopped at step ~2,300. The
  clip does not prevent the collapse from that encoder: bounding layer-0 logits is not enough, and the stage-2
  failure belongs to the unnormalised pretraining's geometry, which QK-norm pretraining avoids. Stage 2 of the clip
  plan (clip pretraining) is dropped.
- **01:22 `pre-wide512-qk-2p`** launched with `--continue-from`: resumes at step 81,929, rate 4e-4, loss .0738 and
  accuracy .9738 (end of pass 1: .0735 / .9739), so the continuation is exact. Pass 2 ends about 02:22.
- **02:27 `pre-wide512-qk-2p` and cooldown:** end of pass 2 (before cooldown) detection accuracy .9759, loss .0682
  (pass 1 .9739 / .0735); screen `encoder-screen-pre-wide512-qk-2p-cool` launched.
- **02:50 `encoder-screen-pre-wide512-qk-2p-cool`** (512, QK norm, two GeMS passes): ahead of 3 × 256 from epoch 0.
  Final epoch, novel, paired against `encoder-screen-pre-wsd-cool1`: precision +.0013 ± .0016, true mass +.0102 ±
  .0018, rare recall +.0068 ± .0038, false strength +.0065 ± .0016, formula top-1 −.021 ± .008; against the 1-pass
  512 screen: precision +.0070 ± .0016, true mass +.0178 ± .0019, rare recall +.0204 ± .0039, formula +.039 ± .009.
  **The 512 encoder was underfit after one pass** (the user's hypothesis); with two it matches or beats 256 on the
  bits, with the sharpening pattern (true mass with false strength, precision level) seen for depth. Chosen for the
  512 fine-tune: `ws-wide512-qk` now builds from this screen. Released the rest of the queue at 02:51.
- **03:11 `ft-wide512-qk-h`** (stage 3 at 512: 2-pass QK encoder screen + `pretrain-5m-t512` decoder, peak 4e-4):
  the 512 decoder starts far ahead (training graph loss .10 against .31-.32 for the 256-token fine-tunes), epoch 0
  p̂ .0288 (`ft-gate-h` .0542, `ft-deep6-h` .0056), formula top-1 .845 against .932 after a formula-loss jump at step
  1,600 (.002 → .008-.013). It then **collapsed at about step 3,450**, just after the rate reached its 4e-4 peak:
  fingerprint .022 → .048, formula .005 → .011; epoch 1 bit precision .270, true mass .194, formula top-1 .636, p̂
  .0029; one infinite formula loss at step 4,599. Stopped. QK norm keeps the encoder-only screen stable at 4e-4 but
  not the full fine-tune, where the decoder's losses also reach the 512 encoder.
- **03:12 queued `ft-wide512-qk-lr2-h`**: the same warm start at a 2e-4 peak (stability for the larger encoder, not
  budget compensation); against the 256 control at 4e-4 this carries a learning-rate confound.

## Follow-up proposals (03:30)

Proposal only: nothing below is queued or built. Evidence is from metrics on disk (CPU, Polars); no job was awaited.
Clock times assume `ft-wide512-qk-lr2-h` starts at 03:25 and ends 04:12; shift them by its real start.

### Found while reading the logs

1. **The queue is stalled.** At 03:19 the stopped `ft-wide512-qk-h` main process (pid 1309109) was still alive at
   115% CPU holding 12 GB of GPU memory, 8 min after the stop (its loader workers are dead, `metrics.csv` last written
   03:11:35). `runner.sh` waits while `scripts.pipeline.train` is in `ps` or GPU memory is above 2 GB, so
   `ft-wide512-qk-lr2-h` has not started. Kill the pid.
2. **The infinite formula loss is not part of the collapse.** The batch logged at step 4,599 gives `train/formula` =
   inf in all three QK-512 runs (`encoder-screen-pre-wide512-qk-cool`, `-qk-2p-cool`, `ft-wide512-qk-h`) and in none
   of the 256 runs on the same seed and batch order (`encoder-screen-pre-wsd-cool1`, `-pre-deep6-cool`, `ft-gate-h`,
   `ft-deep6-h`, `ft-fixed-h`: .0016-.0029 there). Both screens trained on healthily after it. So it is one input on
   which the QK-512 formula path overflows, a separate defect; do not use it as a stop rule. Cause not found by
   reading `chosen_nll`; a daytime CPU replay of that batch from a screen checkpoint would find it.
3. **The formula loss is the early warning, 1,860 steps ahead.** In `ft-wide512-qk-h` the formula loss jumped within
   60 steps at step 1,590 (rate 2.8e-4): 300-step means .0015 → .0069 → .0098, against .0014-.0018 throughout in
   `ft-gate-h`. Fingerprint and retrieval stayed healthy (.022, .096) until step 3,450-3,480, about 1,200 steps after
   the peak, then went to the collapsed level within 30 steps. The 2-pass screen has the same event in a milder,
   recovered form at the 4e-4 peak (formula .0026 → .0042 → .0091 → .0047 over steps 3,000-4,200; control .0021-.0026).
   The formula head reads the mean of the mixing layer's output, the one unnormalised attention left between the
   backbone and the decoder (max logit 129 in the 1-pass screen,
   [QK norm](../../research/encoder/qk-norm-width.md#attention-statistics-2-validation-batches-fp32)).
4. **A 2e-4 run under-reads 512 on the decoder side.** The decoder at .25× the rate cost p̂ −.0116 ± .0031 and at 2×
   gave +.0024 ± .0030 ([summary](../encoder-pretraining.md#overnight-2026-11-0910-summary-for-the-morning)).
   `ft-wide512-qk-lr2-h` halves the decoder's rate as well as the encoder's, so against the 256 control at 4e-4 it is
   biased against 512 by an amount of the size of the effect under test.
5. **The decoder head start is not a width effect yet.** Graph loss .10 against .31 holds for steps 0-900 only;
   `ft-gate-h` is at .098 by step 1,200 (512: .092). Hydrogens (.023 against .157) and valence (.002 against .128)
   start matched too, which points at the 5M pretraining on today's code matching the fine-tune's inputs. Expect
   `ft-wsd-5m-h` to start at about .10 as well; check its first 300 steps before crediting token width.
6. **Prior for the 512 encoder on p̂ is level.** The 2-pass screen's gain is the sharpening pattern (true mass
   +.0102 with false strength +.0065, precision +.0013 ± .0016), which for depth did not reach p̂ (`ft-deep6-h`
   −.0024 ± .0040). Formula top-1 is still −.021 and caps p̂ directly.

### Stop rule for any 512 fine-tune

Stop when the 300-step mean of `train/fingerprint` is at or above .035 in two consecutive windows after step 1,500
(healthy .020-.024, collapsed .045-.054). A formula mean above .005 is a warning to record, not a stop. Ignore the
inf at step 4,599. With parameter groups the rate column becomes `lr-AdamW/pg1` and `/pg2`.

### Code copies to prepare during `ft-wide512-qk-lr2-h` (CPU, all from `qknorm`)

| Copy | Change | Size | Check |
|---|---|---|---|
| `encrate` | `training/lightning.py` `configure_optimizers`: two AdamW groups. Names starting `model.encoder.peaks.`, `model.encoder.context.`, `model.encoder.adduct.` (the GeMS-pretrained backbone, the part whose losses collapse) at `BACKBONE_RATE` × the rate, everything else (mixing, heads, detector, denoiser) at the rate. `cosine_schedule` scales both groups. `BACKBONE_RATE = 0.5`; a second copy `encrate4` with `0.25` only in branch C | about 10 lines | group sizes sum to the model; step-0 and peak rates of both groups |
| `sgdec` | `modeling/encoder.py` `SpectrumEncoder.forward`: the decoder and the detector read `spectrum.values.detach()`; `ConditionedTokens.spectrum` (the formula head's input) stays attached. The backbone and mixing layer then receive exactly the encoder-only screen's gradients (fingerprint, formula, retrieval), which were stable at 4e-4 in both QK-512 screens | 3 lines | backward on one CPU batch: graph and detection losses give zero gradient on `encoder.peaks` and `encoder.mixing` |
| `qkmix` | per-head `LayerNorm(head_dim)` on queries and keys (key norm `bias=False`) in `attend` for the mixing layer and for the detector's self- and cross-attention (`SpectrumEncoder.mixing_norms`, `BitPredictor` norms; `encoder_layer`, `decoder_layer`, `self_attention`, `cross_attention` pass them) | about 25 lines in `attention.py`, `encoder.py`, `bits.py` | the warm start loads (new norm keys missing is allowed, unexpected keys are not); mixing logits bounded on one batch |

`qkmix` runs straight from `wide512-qk-warm-start.pt`, with no new stage 2: the detector is fresh in every warm
start, the decoder was pretrained on bit tokens only and has never read the mixing output, so only the formula head
depends on the mixing layer's current (unnormalised) attention, and the warmup epoch re-fits it.

### Candidates for stage-3 stability, weighed

| Rank | Candidate | Evidence for | Evidence against | Cost |
|---|---|---|---|---|
| 1 (lr2 stable) | Lower rate for the backbone only (`encrate`, .5×) | Removes finding 4 with no change on the 256 side; stage 2 already trained the backbone, and stage 3's own bit gain is small (+.015 true mass, most of it by epoch 1) | Untested with the decoder at 4e-4 | 10 lines, 47 min |
| 1 (lr2 collapses) | Stop-gradient from decoder and detector into the encoder (`sgdec`), at 4e-4 | The only difference between the stable 2-pass screen and the collapsed fine-tune is the graph and detection gradient entering through the mixing layer; this removes it by construction, has no rate to tune and keeps the control's rates. Decisive either way: stable means the decoder gradient is the trigger, collapse means the re-warmed stage-2 encoder is | The decoder's gradient is worth bits at 256: `ft-nopeak-h` true mass −.008, `ft-frozen-h` −.019 and p̂ −.0061 ± .0032 | 3 lines, 47 min |
| 2 (lr2 collapses) | QK norm on the mixing layer and the detector (`qkmix`) | Finding 3; QK norm is what stabilised the three backbone layers; keeps the decoder's gradient | The clip screen showed that bounding logits alone did not stop a collapse; step-0 change of a trained mixing layer | 25 lines, 47 min |
| 3 | Backbone at .25× (`encrate4`) | Between frozen (stable, −.006) and full rate | If 2e-4 collapsed like 4e-4 the failure is not rate-sensitive, as for the unnormalised 512 (same collapse window at 2e-4 and 4e-4) | 1 constant, 47 min |
| not proposed | Tighter gradient clipping | | The norm is global and AdamW rescales a uniformly smaller gradient; no gradient norms are logged, so a threshold would be blind | |
| not proposed | Longer warmup | | The collapse came 1,200 steps after the peak and the formula event at 70% of the ramp; a longer ramp reaches the same rates and changes the decoder's schedule against the control | |
| not proposed | Freeze the peak encoder for epoch 0 | | It thaws at the 4e-4 peak with no warmup and an empty AdamW state, the riskiest point; stage 3's bit gain is made in epochs 0-1; freezing cost p̂ | |

### Job lines

Insert before `pretrain-5m-t256` in `jobs.txt` unless the branch table says otherwise.

```
ft-wide512-qk-enc-h|outputs/experiments/encoder-screen/encrate|--model.dim 512 --paths.decoder-weights outputs/experiments/encoder-screen/wide512-qk-warm-start.pt|
rv-ft-wide512-qk-enc-h|outputs/experiments/encoder-screen/encrate|--model.dim 512 --checkpoint outputs/training/ft-wide512-qk-enc-h/fold-0/checkpoints/last.ckpt --validation.molecules 2048 --generation.validation-samples 32 --generation.sample-batch 256|scripts.adhoc.validate_checkpoint
rv-ft-wsd-5m-h||--checkpoint outputs/training/ft-wsd-5m-h/fold-0/checkpoints/last.ckpt --validation.molecules 2048 --generation.validation-samples 32 --generation.sample-batch 256|scripts.adhoc.validate_checkpoint
ft-wide512-qk-sg-h|outputs/experiments/encoder-screen/sgdec|--model.dim 512 --paths.decoder-weights outputs/experiments/encoder-screen/wide512-qk-warm-start.pt|
ft-wide512-qkmix-h|outputs/experiments/encoder-screen/qkmix|--model.dim 512 --paths.decoder-weights outputs/experiments/encoder-screen/wide512-qk-warm-start.pt|
ft-wide512-qk-enc4-h|outputs/experiments/encoder-screen/encrate4|--model.dim 512 --paths.decoder-weights outputs/experiments/encoder-screen/wide512-qk-warm-start.pt|
```

### Branch S: `ft-wide512-qk-lr2-h` finishes without collapse (04:12)

| # | Job | Start → end | Condition |
|---|---|---|---|
| S1 | `ft-wide512-qk-enc-h` | 04:12 → 05:00 | copy checked by 04:12; insert before `pretrain-5m-t256`. If not ready, run it after `ft-wsd-5m-h` |
| | `pretrain-5m-t256`, `ws-wsd-5m`, `ft-wsd-5m-h` (queued lines, unchanged) | 05:00 → 07:48 | keep: the control stays at 4e-4, its own recipe |
| S2 | `rv-ft-wide512-qk-enc-h` then `rv-ft-wsd-5m-h` | 07:48 → 08:58 | gate G below passes (use the `lr2` run and the `qknorm` copy if it is the better 512 run) |
| | `pool-tower` (queued line) | 07:48 → 08:35 | gate G fails |
| | `pre-256-qk`, `pre-256-qk-cool`, `encoder-screen-pre-256-qk-cool` (queued lines) | 08:35 → 09:25 | gate G fails; first block to drop if anything slips |

- **Gate G (07:48, 503 molecules, final epoch, paired by molecule):** best 512 run − `ft-wsd-5m-h` at or above +1
  standard error on p̂ or novel p̂, and neither below −1. Pass: the morning's decision is a 12.6 h full-cache 512
  pass, so re-validate (S2); `pool-tower` and the 256 QK block do not fit after it and wait. Fail: 512 is not adopted
  on tonight's evidence; run E1 and the 256 QK block.
- **Reads:** `enc-h` − `lr2-h` is the decoder-rate handicap at 512 (finding 4). If `enc-h` collapses, the decoder's
  rate drives the instability; `lr2-h` then stands as the 512 result with its confound stated, and nothing replaces S1.
- **Not a 256 run at 2e-4:** it would handicap the control the same way and says nothing about adoption.

### Branch C: `ft-wide512-qk-lr2-h` collapses (stop it by about 03:55)

Record first whether the formula mean over steps 1,500-2,100 exceeded .005 and at which step the fingerprint went.

| # | Job | Start → end | Condition |
|---|---|---|---|
| C1 | `ft-wide512-qk-sg-h` | 03:55 → 04:42 | insert before `pretrain-5m-t256`; hold the queued lines behind it |
| C2a | queued control chain, then `pool-tower`, then the 256 QK block; or S2 with `ft-wide512-qk-sg-h` and the `sgdec` copy in place of `pool-tower` and the QK block if gate G passes | 04:42 → 07:30 → 08:17 → 09:07 | C1 passes step 4,800 healthy (about 04:17) and finishes |
| C2b | `ft-wide512-qkmix-h` | 04:20 → 05:07 | C1 collapses with the formula warning first (finding 3 pattern) |
| C2c | `ft-wide512-qk-enc4-h` | 04:20 → 05:07 | C1 collapses with fingerprint and formula together (the encoder-only pattern: the re-warm, not the decoder) |
| C3 | queued control chain, `pool-tower` | 05:07 → 07:55 → 08:42 | C2b or C2c finishes stable; the 256 QK block (ends 09:32) only if nothing slipped |
| C4 | `pool-tower`, then the 256 QK block; drop `pretrain-5m-t256`, `ws-wsd-5m`, `ft-wsd-5m-h` | 04:45 → 05:32 → 06:22 | C2 collapses too: stage 3 at 512 is closed for tonight and the control has nothing to pair with. Leave the GPU idle after 06:22 |

- **C1 stable but below the control by more than 1 standard error:** the decoder's gradient is both needed and the
  trigger; `qkmix` is then the next 512 run (morning), since it keeps that gradient and bounds its path.
- In C4 the 256 QK block becomes the main read: it says whether QK norm or width cost the formula head.

### Answers on the queued items

- **256 control (`pretrain-5m-t256` → `ft-wsd-5m-h`):** keep at 4e-4 in branches S, C2a and C3. The confound is
  fixed on the 512 side (`encrate` or `sgdec`, both with the decoder at 4e-4).
- **QK norm at 256:** keep, last. After the 2-pass result its question is narrower (is the remaining −.021 formula
  top-1 QK norm or width, and does QK norm's better GeMS fit, .9760 against .9738 at 512, carry to 256), but it is a
  single-factor 50 min test against an existing control. A second GeMS pass at 256 with QK norm is not proposed (a
  second pass was level at 256, `pre-wsd-cool2`, and it would move two things); a 2-pass unnormalised 512 control is
  not proposed (4 of 5 unnormalised 512 screens collapsed).
- **`pool-tower`:** unchanged; it yields only to the re-validation pair when gate G passes.

## Log, continued

- **03:21 queue stall fixed:** the stopped `ft-wide512-qk-h` had survived SIGTERM (its RDKit spawn pool keeps a
  fine-tune alive) and held 12 GB from 03:11 to 03:21, so the runner idled 10 min; killed with SIGKILL, which is how
  fine-tunes are stopped from now on. `ft-wide512-qk-lr2-h` launched at 03:21.
- **03:30 follow-up copies ready** (from `qknorm`): `encrate` (backbone `peaks`/`context`/`adduct`, 9.88M parameters,
  at .5× the rate; the remaining 60.96M at the rate) for branch S, and `sgdec` (decoder and detector read detached
  spectrum tokens; the formula head stays attached) for branch C.
- **03:45 `ft-wide512-qk-lr2-h` epochs 0-1** (peak 2e-4): stable; training fingerprint .018-.022 and formula
  .0007-.0015 through step 4,800 (the 4e-4 run collapsed at 3,450). Epoch 0 p̂ .0363 (novel .0195), formula top-1 .917
  (4e-4 run .845); epoch 1 p̂ .0338, true mass .523. **Branch S:** queued `ft-wide512-qk-enc-h` (copy `encrate`)
  before `pretrain-5m-t256`.
- **04:03 `ft-wide512-qk-lr2-h` final epoch** (503 × 16): p̂ .0483, novel .0269, found .169, true mass .527, formula
  top-1 above `ft-gate-h`. Paired against `ft-gate-h` (full-cache decoder, 256 tokens, 4e-4): p̂ −.0184 ± .0046,
  novel p̂ −.0063 ± .0045, found −.030 ± .014, true mass +.0145 ± .0030, false strength +.0078 ± .0043, formula top-1
  +.0099 ± .0082. Not the fair pair (decoder data and rate differ); read against `ft-wsd-5m-h` at 07:45.
  `ft-wide512-qk-enc-h` (decoder at 4e-4, backbone at 2e-4) launched at 04:03.
- **04:44 `ft-wide512-qk-enc-h`** (backbone at 2e-4, mixing, heads, detector and decoder at 4e-4): stable (training
  fingerprint .020-.021 through the 4e-4 run's collapse window), final epoch p̂ .0431, novel .0255, found .149,
  formula top-1 below. Paired against `ft-wide512-qk-lr2-h`: p̂ −.0052 ± .0032, novel p̂ −.0014 ± .0043, found
  −.020 ± .012, bit precision +.0021 ± .0014, formula top-1 −.020 ± .008 (novel −.046 ± .014). The full rate on the
  non-backbone part costs the formula head again, as in the 4e-4 run: the fragile part at 512 is the formula path
  (mixing layer and formula head), not only the backbone. **`ft-wide512-qk-lr2-h` stays the 512 result** for gate G.
  `pretrain-5m-t256` launched at 04:44 (ends about 06:50; the control fine-tune about 07:30).
- **Reminder for the morning (user, 04:45):** discuss contrastive encoder pretraining using spectra conditions.
- **05:35 artifact audit** ([night artifacts](../../research/review/2026-11-11-night-artifacts.md)): **no code bug explains
  the 512 results**; warm starts, the 512 bank, decoder keys, the q/k/v split, the 5M cache, `formula_votes` and the
  code-copy diffs check out. The infinite formula loss is a single-molecule batch (an 80-atom pool remainder) and
  occurs at 256 too, at other steps (81 earlier runs); gradients stay finite, so it does not drive the collapse; it
  comes from the compiled CUDA loss (eager gives 0), a one-minute GPU check for the day. The 256 and 512 runs do not
  share a batch order (model initialisation draws from the RNG first), so same-step comparisons across widths were
  not same-batch. The p̂ gap of `ft-wide512-qk-lr2-h` sits in sampling (validity .953 against .967, formula kept
  .922 against .946) with bits and formula top-1 ahead, which points at the 5M decoder; `ft-wsd-5m-h` separates it.
- **07:09 `ft-wsd-5m-h`** (256 control: `encoder-screen-pre-wsd-cool1` + `pretrain-5m-t256`, 4e-4): p̂ .0454, novel
  .0232, found .167. **Gate G (fail):** `ft-wide512-qk-lr2-h` − control: p̂ +.0030 ± .0038, novel p̂ +.0037 ±
  .0044, found +.002 ± .011, true mass +.0137 ± .0030, false strength +.0024 ± .0041, formula top-1 +.004 ± .009;
  `ft-wide512-qk-enc-h` − control: p̂ −.0022 ± .0036, novel +.0023 ± .0038, true mass +.0104 ± .0030. At matched
  5M decoders the 512 encoder is level on p̂ with better bits (the depth pattern again), with a learning-rate confound
  (512 at 2e-4, control at 4e-4). **Decoder data is the big lever:** `ft-wsd-5m-h` − `ft-gate-h` (5M against the
  full-cache decoder, both 256): p̂ −.0214 ± .0042, novel −.0100 ± .0043, found −.032 ± .013, bits level. No
  re-validation; `pool-tower` (E1) launched at 07:09, then the QK-at-256 block.
- **07:10 `pool-tower` (E1)** ran in 1.5 min (tower 3,000 steps; pool search 0.3 min): tower in-batch top-1 .67
  train, .55 on held-out structures. **Gate 1 fails, decisively:** tower-pool neighbours weighted Tanimoto to truth
  .242 (novel .181), best .483 (novel .369), all below the training memory (.405 / .249 / .654 / .474); the union
  equals the training memory (tower keys never outscore memory rows); the truth's own key reaches the top 32 for
  12.7% of molecules (top 1: 3.2%). By the stop rule (novel weighted ≤ .315) the frozen-query tower route is closed;
  only E2 (end-to-end with pool candidates in `retrieval_loss`) is left.
- **07:12 queued `ft-wsd-5m-lr2-h`** (the 256 control at a 2e-4 peak) after the QK-256 block, to pair 512 and 256 at
  the same rate.
- **07:52 QK norm at 256** (`pre-256-qk`, cooldown, `encoder-screen-pre-256-qk-cool`): GeMS end of pass .9697 /
  .0844 (256 without QK .9691 / .0863). Screen, final epoch, novel, against `encoder-screen-pre-wsd-cool1`:
  precision −.0036 ± .0016, true mass −.0025 ± .0017, rare recall −.0054 ± .0037, formula top-1 −.018 ± .007.
  **QK norm costs about .02 of formula top-1 at either width**, the size of the 2-pass 512 screen's formula gap
  (−.021), so that gap is QK norm's, not width's; QK norm pays only where it buys stability (512). Not adopted at 256.
  `ft-wsd-5m-lr2-h` launched at 07:52.
- **08:21 `ft-wsd-5m-lr2-h`** (256 control at a 2e-4 peak): p̂ .0456, novel .0209. **Same-rate width comparison**,
  `ft-wide512-qk-lr2-h` − `ft-wsd-5m-lr2-h`: p̂ +.0027 ± .0034, **novel p̂ +.0060 ± .0047**, novel found +.023 ±
  .018, bit precision +.0039 ± .0025 (novel +.0078 ± .0034), true mass +.0182 ± .0029, false strength +.0090 ±
  .0046, formula top-1 +.012 ± .008 (novel +.037 ± .014). The rate does not move p̂ at 256 (`ft-wsd-5m-lr2-h` −
  `ft-wsd-5m-h`: +.0002 ± .0025), so the confound is gone. Novel p̂ meets gate G's +1 SE, and adopting 512 would
  commit a 12.6 h full-cache decoder pass, so both runs are re-validated at 2,008 × 32 (queued 08:22).
- **08:23 infinite formula loss, confirmed as a compile artefact:** on the single-molecule batch (dataset index
  260,534) from `encoder-screen-pre-wide512-qk-2p-cool`, eager `losses` gives formula 0.0 and `compiled_losses` gives
  inf; a two-molecule batch gives 0.0 both ways, and fingerprint and retrieval agree. `torch.compile(dynamic=True)`
  mis-handles the batch-size-1 case of the formula loss (`training/lightning.py` `losses`, `chosen_nll`); about 6 steps
  a run lose their formula gradient. Fix in the day (e.g. keep single-molecule batches out of the sampler, or
  compute `chosen_nll` outside the compiled graph).
- **08:43 re-validations at 2,008 × 32** (`rv-ft-wide512-qk-lr2-h`, `rv-ft-wsd-5m-lr2-h`): p̂ .0474 against .0422
  (novel .0231 against .0207). Paired, 512 − 256: **p̂ +.0051 ± .0015** (3.4 SE), novel +.0024 ± .0018, relatives
  +.0075 ± .0023, found +.010 ± .007, true mass +.0144 ± .0016, false strength +.0062 ± .0020, bit precision +.0003 ±
  .0013, formula top-1 −.007 ± .005. **Width at 512 (QK norm, two GeMS passes, fine-tune at 2e-4) raises p̂**, mostly on
  relatives; unlike depth, its true-mass gain reaches p̂.
- **Morning: matched 2-pass 256 control (user).** The 512 result above compares a 2-pass 512 encoder with a 1-pass
  256 one; at 256 a second pass was level only in stage 2 (`encoder-screen-pre-wsd-cool2`). Queued
  `ws-wsd2p-5m` (warm start from `encoder-screen-pre-wsd-cool2` + `pretrain-5m-t256`), `ft-wsd2p-5m-lr2-h` (2e-4) and
  `rv-ft-wsd2p-5m-lr2-h` (2,008 × 32), to pair with `rv-ft-wide512-qk-lr2-h`.
- **09:45 matched 2-pass 256 control** (`ft-wsd2p-5m-lr2-h`, from `encoder-screen-pre-wsd-cool2`, 5M decoder, 2e-4):
  503 p̂ .0466, novel .0226; 2,008 × 32 p̂ .0404 (1-pass control .0422). `rv-ft-wide512-qk-lr2-h` − it: **p̂ +.0070 ±
  .0015**, novel +.0029 ± .0017, relatives +.0104 ± .0023, true mass +.0136 ± .0016. The second GeMS pass does not
  help at 256 in stage 3 either, so the 512 gain is width.
