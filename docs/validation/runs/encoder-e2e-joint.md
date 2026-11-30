# Encoder E2E `BitFusion` and joint pipeline (2026-11-24/25)

Status: history. The joint run below was superseded by the definitive joint of the [upstream rebuild](upstream-rebuild-reads.md#definitive-joint-recipe); `--mist-weight` no longer exists.

## Settled encoder pick (2026-11-25)

- **Root cause found:** replacing 3-pass ELECTRA (`pre-512-gems-3p-cool/encoder.pt`) from scratch with 1-pass MIST-teacher
  distillation (`encoder-mist-distill-dca-v1-cooldown/encoder.pt`) degraded kNN retrieval (`PRIOR only iso_rr`
  `.3875` vs `.4103`, `timsTOF ret` `4.058` vs `4.034`), even though `OwnBitHead` + E2E Dirichlet `BitFusion` + exact
  8-step hetero-only `FormulaChain` + Student-t(3) was a large win (`+0.020` `iso_rr` on a cross-swap with `e5-11-bank`'s
  prior).
- **Control & final encoder (`encoder-screen-roles-electra-e2e-diag`):** `pre-512-gems-3p-cool/encoder.pt` +
  `--no-model.cross-residuals` + live `OwnBitHead` + E2E Dirichlet `BitFusion` + `listfree` 8-step chain, `lr=2e-4`,
  Epochs 0–9, followed by single `0.5`-epoch linear cooldowns from `epoch-7` and `epoch-8` (no weight averaging).
- **Picked checkpoint:** `outputs/training/encoder-screen-roles-electra-e2e-diag/cooldown/epoch-epoch=7/final.ckpt`
  (all 1,985,928 bank rows populated). Paired vs 7-epoch averaged `e5-11-bank` across 2,145 structures:
  - `formula_top1` `.9164` (`+.0032 ± .0045`), `formula_head_top1` `.9154` (`+.0012 ± .0045`), `formula_top5` `.9716`,
    `formula_nll4` `.3784` (`-.0057`), `timsTOF f_head` `.8790` vs `.8514` (`+2.76%`), `np_59 f_head` `.9650` vs `.9510`.
  - `isomer_rr` `.4543` (`+.0270 ± .0051`, `+5.3σ`), `rare_recall` `.3507` (`+.0123 ± .0024`, `+5.1σ`), `bit_recall`
    `.5932`, `true_mass` `.3975`, `timsTOF retrieval` `3.968` vs `4.034` (`-.066`).
  - MIST blend (`0.5 encoder + 0.5 fine-tuned roles MIST`, oracle formula): `iso_rr(ps)` `.6026` vs `.6000`, `rare`
    `.5055` vs `.5013`. (MIST alone reaches `.6087` vs encoder `.454`, so MIST stays at the 0.5 blend; `--mist-weight` was removed on 2026-11-29 and the 0.5/0.5 blend is now fixed.)

## Active joint run (`joint-roles-electra-e2e-dca`)

- **Annotations:** `outputs/experiments/modular-pipeline/joint-annotations-64-roles-e2e` (built 2026-11-25 in 7.8 min:
  1,533,186 spectra, 217,737 structures, 4 candidates, 64 fragments).
- **Controller (detached):** `outputs/training/logs/joint-e2e-chain.py joint-roles-electra-e2e-dca 0.5`, log
  `outputs/training/logs/joint-e2e.log` and `outputs/training/logs/joint-roles-electra-e2e-dca.log`.
- **Recipe:** `--encoder e7+0.5c/final.ckpt`, `--decoder pretrain-full-t512-cool2-s1500000/decoder.pt`,
  `--fingerprint finetune-merged-64-roles/cooldown/step-15792/checkpoints/final.ckpt`, `--learning-rate 0.0001`,
  `--spectra-per-molecule 16`, `--cross-residuals`, `--mist-weight 0.5` (flag removed on 2026-11-29; the blend is now fixed at 0.5). Stop rule: min 6 epochs, stop on 2 reads
  below best `p̂` from epoch 2, cap 12 (+6 if still improving), then 1-epoch cooldowns from top 2 epochs and 2,016 × 16
  deciding read vs `joint-roles-1e-4` (`found@16 .235, p̂ .101, MRR .179, formula .893`).
