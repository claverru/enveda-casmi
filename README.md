# Enveda CASMI 2026

Workspace for the [Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
identify a molecule's 2D structure from its MS/MS spectra, as up to 25 ranked SMILES per
molecule, scored by MRR@25. The final submission deadline is 2026-12-14.

## Current Best System (`S98`, `0.470` public LB)

- **Upstream retrieval & de novo (`5` fold units):** Peak Transformer encoder + fine-tuned MIST (`0.5 / 0.5` fingerprint probability blend), kNN bank memory (`train` + `bank-extra-v2`), formula-constrained DiGress graph decoder (64 samples/unit = 320 draws across 5 units).
- **Forward model (`5` folds):** Fine-tuned 10-adduct, 20/40/60 eV `ConditionedGlacier` producing wide predicted-peak tokens across positive and negative modes.
- **Ranker (`25` models = `5` units × `5` inner folds):** Instrument-blind wide-token cross-encoder (`S94` recipe) fused across units with reciprocal-rank fusion (`rrf k = 0`, `S98`).
- **Active branches:**
  - `main`: training, caches, data registry, validation logs, and competition docs.
  - `idea/fast-inference`: 5-unit `S95`/`S98` fast Kaggle T4 inference pipeline (`fast_code/`, ~50 min on 2×T4; documented in `docs/engineering/kaggle-inference-speed/s95-fast-pipeline.md` on that branch).
  - `idea/team-merge`: leak-free merge benchmarks, standalone 5-fold `ConditionedGlacier` drop-in (`M3b`), bit-exact `M6` kernel deduplication, and `S98` fusion (`Safe RRF` / `Triple-Lock`); see [Team merge](docs/merge/INDEX.md).

## Development

From the repository root:

```bash
uv sync --locked
uv run --locked just download
uv run --locked just prepare configs/baseline.yaml
uv run --locked just train configs/baseline.yaml --run-id RUN_ID
uv run --locked just export --checkpoint CHECKPOINT --output OUTPUT
uv run --locked just infer OUTPUT data/raw outputs/submission/submission.csv
```

Shared Python code lives in `src/enveda_casmi/` (`data/`, `modeling/`, `mist/`, `glacier/`, `iceberg/`, `crossencoder/`, `modular/`, `training/`, `evaluation/`, and `inference/`). `uv sync` installs it in editable mode so scripts and notebooks import `enveda_casmi` directly.

`prepare` builds structure and spectrum caches under `data/prepared/`, keyed on settings and `RULE_VERSIONS`. Each `just` recipe passes arguments straight to its module (`just RECIPE --help`), and `just data-check` verifies `docs/data/registry.md` against local `outputs/` and `data/`.

## Navigation

- [Documentation index](docs/INDEX.md): evidence, procedures, and decisions.
- [Team merge](docs/merge/INDEX.md): teammate solution audits ([CentralyDS](docs/merge/teammate-centralyds.md), [BarryZhou](docs/merge/teammate-barryzhou.md)), leak-free merge validation ([team-merge.md](docs/merge/team-merge.md)), and merge slot proposals ([merge-proposal.md](docs/merge/merge-proposal.md)).
- [Submissions log](docs/validation/submissions.yaml): full public LB history (`S1`–`S113`).
- [Data & Kaggle dataset registry](docs/data/registry.md): local caches, Kaggle dataset slugs, and provenance.
- [Competition facts](docs/metadata/competition.md): rules, data, metric, and limits.
- [Script index](scripts/INDEX.md): runnable pipeline, tool, and adhoc scripts.
- [Ongoing work](docs/ongoing/INDEX.md) and [Backlog](docs/backlog/INDEX.md).

Data, credentials, weights, and generated run artifacts stay outside version control.
