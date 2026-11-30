# Refactor review, 2026-11-10

Behaviour-preserving cleanup of `src/`, `scripts/pipeline/` and `scripts/tools/`. Model module names, parameter keys,
the adopted training paths and every number they produce are unchanged (see [Validation](#validation)). The one
intended interface change is the removal of the closed encoder-pretraining objectives and their four config fields.

Line counts (`.py`, adhoc excluded): `src` 5,987 → 6,122 (+135, after taking in about 750 lines moved out of the
scripts), `scripts/pipeline` + `scripts/tools` 2,098 → 1,284 (−814). Net −679.

## Merge first: commit the live tree

The live repository has no commit. Commit it before merging this copy, so the removed objectives stay recoverable;
`docs/ongoing/encoder-pretraining.md` now refers to "the last revision before that refactor" for their code.

## Changes by theme

### 1. Closed encoder-pretraining objectives removed

- **Files:** `src/enveda_casmi/training/encoder_pretraining.py` (740 → 140 lines), `modeling/peaks.py`,
  `modeling/encoder.py`, `data/gems.py`, `config.py`, `configs/baseline.yaml`, `scripts/pipeline/pretrain_encoder.py`.
- **What:** only `replaced` (donor ELECTRA with the clean draw, the adopted `pre-clean` objective) remains. Removed:
  `generator`, `masked`, `latent`, `intensity`, `heldout`, `rescan`, `samerun`, `dino`, `sinkhorn`, `mixed`, `gauge`,
  `graded`, with `Generator`, `MassHead`, `PrototypeHead`, Sinkhorn and isotope helpers, the EMA teacher and centre
  updates (`on_train_batch_end`), the `hidden`/`blank`/`quiet`/`hush` arguments of `LightPeakEncoder.forward` and
  `SpectrumBackbone.backbone_tokens`, GeMS `rt.npy` times, `WindowSampler` and the `windows` flag of `gems_loader`.
  Config fields removed: `encoder_pretraining.objective`, `mask_fraction`, `generator_dim`, `generator_layers`.
- **Why:** every other objective is closed in `docs/ongoing/encoder-pretraining.md` (generator lines, `samerun`,
  `mixed`, `graded`, `gauge`, DINO and Sinkhorn all "line closed"; B, C, E, F below vanilla; `rescan` never run).
  AGENTS.md: no options for rejected approaches.
- **Validated:** losses, every gradient and `encoder_state()` on a 64-spectrum `gems-rand50k` batch are bit-identical;
  state-dict keys unchanged (`backbone.*`, `detector.*`).

### 2. Structure-cache code moved from scripts into `src`

- **New:** `src/enveda_casmi/data/structures.py` (describe, the structure and compact caches, the described store,
  `write_from_store`; bodies moved unchanged from `scripts/pipeline/prepare.py`) and `src/enveda_casmi/data/sources.py`
  (`coconut_smiles`, `pubchem_batches`, `pretraining_batches`, `labelled_keys`, from `scripts/pipeline/pretrain.py`).
- **Cache identity in the config:** `ExperimentConfig.structure_settings`, `pretraining_settings` and `described_dir`
  replace `prepare.store_dir` and `stage_pretraining_shards.identity`; `structures_dir` and `pretraining_dir` use them
  (same hashes).
- **Callers:** `prepare.py` keeps only its CLI, `build_structures` and `build_spectra`; `pretrain.py`,
  `describe_shard.py`, `merge_pretraining_shards.py` and `stage_pretraining_shards.py` import from `src`. No script
  imports another pipeline script any more; the Kaggle shard bundle's `CODE` shrinks to `scripts/__init__.py` and
  `describe_shard.py`.
- **Why:** the scripts-maintainer rule (logic used by more than one script belongs in `src`); four scripts imported
  `scripts.pipeline.prepare` or `scripts.pipeline.pretrain`.
- **Validated:** a 200-SMILES labelled structure cache and a 302-SMILES store plus compact cache (with exclusions and
  rejected inputs) written by both trees are byte-identical, file by file. A rebuilt shard-code folder runs
  `scripts.tools.describe_shard --help` from an empty directory.

### 3. Kaggle bundling helpers in `kaggle.py`

- **Files:** `src/enveda_casmi/kaggle.py`, `scripts/pipeline/export.py`, `scripts/tools/stage_pretraining_shards.py`.
- `download_wheels` (was in `export.py`, imported by the stage tool) and `copy_package` (the package copy both
  scripts repeated) now live beside `OFFLINE_WHEELS`.
- **Validated:** `copy_code` builds the same `code/` layout and `scripts.pipeline.predict --help` runs from it.

### 4. Shared Lightning helpers

- **Files:** `training/runs.py`, `training/lightning.py`, `training/pretraining.py`, `training/encoder_pretraining.py`.
- `ClippedModule` holds the gradient-clipping override the three modules repeated (`clip_gradients` removed);
  `configure_compiler` the five compiler flags of the fine-tune and encoder pretraining; `step_schedule` the
  optimizer/scheduler dict (replaces `scheduled`); `save_pass` the per-pass `last.ckpt` plus `<name>-pass-N.pt`.
- `DecoderPretraining` still calls `warmed_pass_decay` from its own module, so
  `scripts/adhoc/resume_smooth_decay.py`'s patch of `pretraining.warmed_pass_decay` keeps working, and it keeps its
  own two compiler flags (it never set the other three).

### 5. Validation rows

- **File:** `training/lightning.py`. `formula_rank`, `formula_fields`, `MoleculeModule.molecule_fields` and
  `row_mean` replace the row and masked-mean code duplicated between `validation_step` and `encoder_rows`; column
  order is kept.
- **Validated:** rows, logged epoch metrics and the written `epoch-0.parquet` (byte-identical) in both modes.

### 6. Small cleanups

- `training/losses.py`: unused `first_choice_loss` removed.
- `data/dataset.py`: `OnBits` reuses `run_positions` instead of a copy of it.
- CLI descriptions: `config.ConfigOptions` and the nine maintained `ConfigOptions` scripts use `cli.describe(...)`
  like the other scripts; help texts unchanged.
- `pretrain.py`: one-line `pretraining_smiles` inlined into `build_cache`.

### Docs and indexes

- `docs/ongoing/encoder-pretraining.md`: current module name, the removal note and where the code lives.
- Code paths repaired: `docs/research/external-spectra.md`, `docs/research/evaluation/decoder-metric.md`,
  `docs/ongoing/training-speed.md`, `docs/ongoing/autoresearch/pretraining-caches.md`.
- `scripts/pipeline/INDEX.md` regenerated (new `pretrain_encoder.py` description); `script_index check` passes.

## Validation

Reference outputs came from a pristine snapshot of `src/`, `scripts/` and `configs/` taken before any edit; both trees
ran the same capture script on CPU (4 threads, nice 19), with `enveda_casmi` resolved from each tree. All comparisons
are exact (`torch.equal`, `np.array_equal`, `==`; 0 differences).

| Check | Data | Result |
|---|---|---|
| State-dict keys and shapes of `MoleculeModule`, `DecoderPretraining`, `EncoderPretrainingModule` | baseline config | identical |
| Fine-tune train step: batch, losses, tokens (values, padding, logits, retrieval, detection, chosen), summary, 461 gradients | 4 training molecules from `MoleculeDataModule`, warm start `clean-warm-start.pt`, teacher .5 | identical |
| Validation step, full: rows, 42 logged metrics, `epoch-0.parquet` | 2 validation molecules, 6 samples | identical |
| Validation step, encoder-only: rows, 30 logged metrics | same | identical |
| Generation with a fixed seed: candidates, counts, sources, formulas, valid, matched; kNN votes | same 2 molecules | identical |
| Encoder pretraining: losses, all gradients, `encoder_state()` | 64 spectra of `gems-rand50k` | identical |
| Decoder pretraining: compact-cache batch, on-bit-cache batch, losses, all gradients, `decoder_state()` keys | 7 structures of the 85.8M cache, 5 of `pretraining-4d3304373b54` | identical |
| Structure caches | 200 + 302 SMILES from `train.parquet` | byte-identical files and manifests |
| `--help` of every pipeline and tools script | | identical except the four removed config flags and the new `pretrain_encoder` description |
| `python -m enveda_casmi.config configs/baseline.yaml` | | identical except the four removed fields |
| Ad-hoc script imports | `import scripts.adhoc.*` | same outcome for every script |
| `uvx ruff check .`, `uvx ruff format` | | clean (Python) |

## Compatibility and risks

- **Saved configs with the removed fields fail validation** (`extra="forbid"`): `hyper_parameters.config` of
  checkpoints and run `config.yaml` files. This was already the case for 246 of 248 saved run configs before the
  refactor (for example `warmup_fraction` → `warmup_steps`), including `ft-fixed-h`; only `pre-clean-2p` and
  `probe-hydrogen-ceiling` validated. Weights and warm starts (`encoder.pt`, `encoder-pass-N.pt`, `decoder-pass-N.pt`,
  `clean-warm-start.pt`) load unchanged.
- **Queue lines** that pass `--encoder-pretraining.objective replaced` (for example `pre-clean-2p`, running now from the
  live tree) must drop that flag once this is merged; the pending `encoder-screen-pre-clean-2p-pass*` lines do not
  use it.
- **Live docs and queue:** merge after the running jobs have launched, as the live runner imports `src` at launch.

## Ad-hoc scripts affected

- `scripts/adhoc/probe_pool_coverage.py`: its function-level imports pointed at `store_dir` and `store_parts` in
  `scripts.pipeline.prepare` and `coconut_smiles` and `labelled_keys` in `scripts.pipeline.pretrain`. Fixed: it now
  imports `enveda_casmi.data.sources` and `enveda_casmi.data.structures.store_parts` and uses `config.described_dir`,
  which resolves to the same store (`described-8b38dd6ea23b`, 136 parts); imports and `--help` checked.
- Unchanged: `resume_smooth_decay.py` still works; the scripts that already failed to import before the refactor
  (`diagnose_formula_bottleneck`, `diagnose_frigid`, `diagnose_molecules`) fail the same way.

## Considered and left alone

- **`OnBitGraphs` and `OnBits`** (the on-bit pretraining format): `pretraining-4a732d200b2c` (5M) and
  `pretraining-4d3304373b54` (1M) are still in that format and readable only through it; `prepare` now writes only
  the compact format, so retire the reader together with those caches.
- **FRIGID** (`modeling/frigid.py`, `representations/safe.py`, `sample_frigid`): off (`frigid_samples: 0`) but kept by
  backlog items; the vendored model's unused accessors were left as ported.
- **`DecoderPretraining` compiler flags:** setting the other three flags there would change compiled behaviour.
- **`ConditionedTokens.select` dropping fields** and the other review findings that would change behaviour.
- **Epoch-end metric logging** in `lightning.py`: the encoder-only and full paths log different metric sets; merging
  them adds branching without removing code.
- **`Collector` and `GraphReader`** in `inference/generation.py`: the parallel and direct paths overlap a little, but
  unifying them touches the hot validation path for few lines.
- **Adhoc scripts and Markdown code blocks** (`ruff format` would reformat Python snippets inside 8 docs).

## Files

Changed: `configs/baseline.yaml`; `src/enveda_casmi/{config,kaggle}.py`; `src/enveda_casmi/data/{dataset,gems}.py`;
`src/enveda_casmi/modeling/{encoder,peaks}.py`;
`src/enveda_casmi/training/{encoder_pretraining,lightning,losses,pretraining,runs}.py`;
`scripts/pipeline/{export,novelty,prepare,prepare_gems,pretrain,pretrain_encoder,refresh_memory,train}.py`;
`scripts/pipeline/INDEX.md`; `scripts/tools/{describe_shard,merge_pretraining_shards,stage_pretraining_shards}.py`;
`docs/ongoing/{encoder-pretraining,training-speed}.md`; `docs/ongoing/autoresearch/pretraining-caches.md`;
`docs/research/external-spectra.md`; `docs/research/evaluation/decoder-metric.md`.

Added: `src/enveda_casmi/data/structures.py`, `src/enveda_casmi/data/sources.py`, `REFACTOR.md`. No file removed.

Review with:

```bash
cd ../enveda-CASMI-refactor
diff -ru -x __pycache__ -x '*.egg-info' ../enveda-CASMI/src src
diff -ru -x __pycache__ ../enveda-CASMI/scripts scripts
diff -ru ../enveda-CASMI/configs configs
diff -ru ../enveda-CASMI/docs docs
```
