# Full-cache decoder pretraining

Decoder pretraining on the full PubChem cache (85.8M structures): `pretrain-full-d512` at condition-token width 256,
then `pretrain-full-t512` and its cooldown at token width 512, the decoder the 512 line uses
(`pretrain-full-t512-cool/decoder.pt`). The full-cache decoder is worth p̂ +.0214 ± .0042 over a 5M decoder at matched
encoders, the largest decoder lever measured.

## Setup

- Data: the full-PubChem cache `data/prepared/pretraining-v1.1-da70167cce11`, 85,762,833 structures
  (`pretraining.pubchem_molecules` 124,859,499, compact format; [pretraining caches](../../data/pretraining-caches.md)).
  PubChem samples are nested, so it contains every smaller cache; 775,898 steps per pass.
- Decoder: 512-wide denoiser (`model.graph_dim`), 5 layers, 44.8M parameters; hydrogen classes 7 (iodine valences 1,
  3, 5), so decoders pretrained before 2026-11-07 no longer load.
- Size choice ([Decoder size](../../research/decoder/decoder-size.md), profiled on this cache): d256 L5 26.6 steps/s,
  d512 L5 16.6, d512 L6 14.2; live d512 L5 runs at 17.4-18.0 steps/s, about 12 h per pass, 6.7 GiB peak.
- Schedule: linear warmup over 25k steps to 4e-4, then a smooth exponential decay by `pretraining.pass_decay` (.5)
  per pass, 4e-4 × .5^(step / steps per pass): 2e-4 at the end of pass 1, 1e-4 at the end of pass 2. The rate
  depends only on the step, so `--resume` and `--resume --pretraining.epochs N` continue it.
- Outputs: `checkpoints/last.ckpt` every 100k steps and at each pass end (overwritten; 2 GB, of which 1.5 GB is the
  unused encoder and its kNN memory buffers), `decoder-pass-N.pt` per pass (179 MB), `decoder.pt` at the end.

## `pretrain-full-d512` (token width 256)

One pass, 2026-11-07/08, log `outputs/training/logs/pretrain-full-d512.log`. Steps 0-500k ran a constant 4e-4 after
warmup under the code of the time. A Windows Update restart (not an OOM) stopped it at step 513.8k; it resumed from
the 500k checkpoint with `scripts/adhoc/resume_smooth_decay.py --resume --pretraining.epochs 1` (log
`pretrain-full-d512-resume2.log`): the rate decays from 4e-4 at 500k to 2e-4 at the pass end, 4e-4 ×
.5^((step − 500k) / 275,898). Lightning resumes mid-pass by restarting the sampler, so the launcher reseeds it once
(seed 20261108) to draw fresh structures instead of replaying the first 276k batches.

Training losses to step 389k at the constant rate: stable, no NaNs; graph .123 at 10-20k, .104 at 90-100k, just under
.10 by 390k, flattening; valence and hydrogens kept falling, the hydrogen total flat from about 200k. Plot:
`outputs/tasks/pretrain-full-d512-losses.png`.

### Fine-tune from pass 1

`full-d512-e5` (champion recipe from `decoder-pass-1.pt`, fold 0, 503 molecules, 16 samples): final epoch against the
champion `clean-fade2k3-dedup-peaks-e5` (decoder `pretrain-5m-clean`), paired by molecule.

| Metric | full-d512-e5 | Champion |
|---|---|---|
| p̂ ↑ | **.0449** | .0354 (paired difference +.0094, standard error .0031) |
| p̂, relatives ↑ | **.0658** | .0479 |
| p̂, novel ↑ | .0173 | **.0190** (−.0017, standard error .0027) |
| p̂, novel small / medium / large ↑ | .0455 / .0006 / 0 | .0432 / .0061 / 0 |
| Found ↑ | **.155** | .149 |
| Found, novel ↑ | .097 | **.124** |
| Bit precision ↑ | .482 | .483 |
| Rare-bit recall ↑ | .504 | .508 |
| Formula top-1 ↑ | .899 | **.907** |
| Formula top-1, novel ↑ | .871 | **.885** |
| Valid ↑ | **.964** | .951 |
| Formula kept ↑ | **.942** | .923 |

The bits are level, so the gain is the decoder's, and it lands on relatives. Novel p̂ did not improve (medium novel
molecules fell), and formula top-1 is about .01 lower. Epoch 3 had p̂ .0468 and novel .0184; the champion's novel
p̂ rose from .0124 to .0190 in its last epoch, so single-epoch novel values move by about the size of the gap.

## Full cache against 5M at matched encoders

`ft-wsd-5m-h` (decoder `pretrain-5m-t256`: 5M cache `pretraining-v1.1-4a732d200b2c`, 3 passes, 122,190 steps) against
`ft-gate-h` (decoder `pretrain-full-d512` pass 1), same encoder recipe at 256, 503 × 16, final epoch: **p̂ −.0214 ±
.0042**, novel −.0100 ± .0043, found −.032 ± .013, bits level. The full-cache decoder is worth about twice the
estimate from `full-d512-e5`. Decoder pretraining at token width 512 learns the same as at 256 on the 5M cache (graph
loss .108 at 30-40k steps in both), so the decoder data, not its condition width, carries this
([width-512 night](width-512-night.md)).

## `pretrain-full-t512` and cooldown (token width 512)

The [512 encoder](../../research/encoder/width-512.md) needs a decoder pretrained on 512-wide condition tokens. One
pass, then a cooldown branch from its pass-end checkpoint, finished 2026-11-12: pass `pretrain-full-t512/decoder-pass-1.pt`
(last-10k loss .116, graph .094; graph .0957 → .0935 over the last 175k steps, still falling), cooldown
`pretrain-full-t512-cool/decoder.pt` (.0919 graph, loss level with the pass end, no bump). 17.5 steps a second,
about 12.6 h for the pass and 1.3 h for the cooldown.

```
uv run --locked just pretrain configs/baseline.yaml --run-id pretrain-full-t512 --model.dim 512 --pretraining.epochs 1
uv run --locked just pretrain configs/baseline.yaml --run-id pretrain-full-t512-cool --model.dim 512 --pretraining.epochs 1 --cooldown-from outputs/training/pretrain-full-t512/checkpoints/pass-1.ckpt
```

- Cooldown (`scripts/pipeline/pretrain.py --cooldown-from`): weights from `pass-1.ckpt`, a fresh AdamW, a 256-step
  warmup to 2e-4 and a linear anneal to zero over 80,000 steps (about 10% of a pass), with the sampler seed shifted by
  one so it draws fresh structures. The same schedule as the encoder cooldown (`linear_cooldown` in
  `training/runs.py`).
- The decoder keys do not depend on the encoder's QK norm; the decoder cross-attention at token width 512 uses
  `projection_weights`, checked against `nn.MultiheadAttention`.
- `just` sets `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR` and `PYTORCH_CUDA_ALLOC_CONF`. `--resume` continues a pass from
  `checkpoints/last.ckpt` after a machine restart.
- Resuming a checkpoint from before later encoder changes works: `DecoderPretraining.on_load_checkpoint` takes only
  the decoder's weights (`DECODER_PREFIXES`); the encoder is unused in decoder pretraining.

## Earlier evidence for scaling

- `pretrain-5m` (4,381,818 structures) raised MRR .0579 to .0739 and found 7.6% to 9.5% over the 1.2M decoder
  (`pretrained5m-e5`, [decoder pretraining at 5M](decoder-pretraining-5m.md)).
- DiffMS top-1 by pretraining size: 0.2M 3.61%, 1.2M 7.22%, 2.8M 8.34%; MS-GPT-Base 9.16 to 15.51 and FRIGID
  5.25 to 14.16 with pretraining (literature check, 2026-11-02, not rechecked).
