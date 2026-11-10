# Full-cache decoder pretraining

Run `pretrain-full-d512`, one pass, launched 2026-11-07 17:33 CET with
`uv run --locked python -m scripts.pipeline.pretrain configs/baseline.yaml --run-id pretrain-full-d512`
(log `outputs/training/logs/pretrain-full-d512.log`). Steps 0-500k ran a constant 4e-4 after warmup under the
code of the time. Windows Update restarted the machine at 2026-11-08 01:29 (`MoUsoCoreWorker.exe`, KB5127648; not
an OOM) at step 513.8k. It resumed at 08:44 from the 500k checkpoint with
`python -m scripts.adhoc.resume_smooth_decay configs/baseline.yaml --run-id pretrain-full-d512 --resume --pretraining.epochs 1`
(log `outputs/training/logs/pretrain-full-d512-resume2.log`): the rate decays smoothly from 4e-4 at 500k to 2e-4 at
the pass end, 4e-4 × .5^((step − 500k) / 275,898), so the pass-1 decoder comes from a decaying rate; later passes
follow the standard schedule below. Lightning resumes mid-pass by restarting the sampler and counting from 500k, so
the launcher reseeds the sampler once (seed 20261108) to draw fresh structures instead of replaying the first
276k batches. Fine-tune `full-d512-e5` (champion recipe, `paths.decoder_weights` = `decoder-pass-1.pt`) starts
when the pass ends, followed by the [encoder-only screen](encoder-screen.md), both run by
`outputs/experiments/encoder-screen/queue.sh` (log `outputs/training/logs/full-d512-e5-watcher.log`).

## Setup

- Data: the full-PubChem cache `data/prepared/pretraining-da70167cce11`, 85,762,833 structures
  (`pretraining.pubchem_molecules` 124,859,499, compact format). PubChem samples are nested, so it contains every
  smaller cache; 775,898 steps per pass.
- Decoder: 512-wide denoiser (`model.graph_dim`, condition tokens kept at `model.dim` 256), 5 layers, 44.8M
  parameters; hydrogen classes 7 (iodine valences 1, 3, 5), so decoders pretrained before 2026-11-07 no longer load.
- Size choice ([Decoder size](../research/decoder/decoder-size.md), profiled on this cache): d256 L5 26.6 steps/s, d512 L5 16.6,
  d512 L6 14.2; live d512 L5 runs at 17.4-18.0 steps/s, about 12 h per pass, 6.7 GiB peak.
- Schedule: linear warmup over 25k steps to 4e-4, then a smooth exponential decay by `pretraining.pass_decay` (.5)
  per pass, 4e-4 × .5^(step / steps per pass): 2e-4 at the end of pass 1, 1e-4 at the end of pass 2. The rate
  depends only on the step, so `--resume` and `--resume --pretraining.epochs N` continue it, and every pass-end
  decoder comes from a decaying rate.
- Outputs: `checkpoints/last.ckpt` every 100k steps and at each pass end (overwritten; 2 GB, of which 1.5 GB is
  the unused encoder and its kNN memory buffers), `decoder-pass-N.pt` per pass (179 MB), `decoder.pt` at the end.
- Plan: fine-tune from a pass decoder with the champion recipe, then extend pretraining by a pass and fine-tune
  again while it keeps paying.

## Fine-tune from pass 1

`full-d512-e5` (2026-11-08 12:59-13:54, champion recipe from `decoder-pass-1.pt`, fold 0, 503 molecules, 16
samples): final epoch against the champion `clean-fade2k3-dedup-peaks-e5` (decoder `pretrain-5m-clean`), paired by
molecule.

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

## Training losses

To step 389k at the constant rate: stable, no NaNs; graph .123 at 10-20k, .104 at 90-100k, just under .10 by 390k,
flattening; valence and hydrogens kept falling, the hydrogen total was flat from about 200k. Plot:
`outputs/tasks/pretrain-full-d512-losses.png`. A from-scratch restart under the smooth schedule
(`pretrain-full-d512-decay`, 41k steps) was stopped in favour of the resume.

## Earlier evidence for scaling

- `pretrain-5m` (4,381,818 structures) raised MRR .0579 to .0739 and found 7.6% to 9.5% over the 1.2M decoder
  (`pretrained5m-e5`, 2026-11-04).
- DiffMS top-1 by pretraining size: 0.2M 3.61%, 1.2M 7.22%, 2.8M 8.34%; MS-GPT-Base 9.16 to 15.51 and FRIGID
  5.25 to 14.16 with pretraining (research agent, 2026-11-02, not rechecked).
