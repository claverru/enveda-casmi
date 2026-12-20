# Enveda CASMI 2026

Workspace for the [Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
identify a molecule's 2D structure from its MS/MS spectra, as up to 25 ranked SMILES per
molecule, scored by MRR@25. The competition has ended; team **CCB** (`claverru`, `centralyds`, `songqizhou`) finished **21st of 7,276 teams (top 0.3%, gold medal)** at **`0.434` private LB** (`0.562` public LB).

## Final System & Key Components on `main`

- **Selected final pair (`0.434` private LB):** `E-328` (`0.562` public / `0.424` private) paired with uncapped `E-327` (`0.556` public / **`0.434` private**), hedging the Common25 Path-A seat-2 cap and 5-fold `CleavageRanker v2` against private shakeup.
- **Solo backbone (`S98` / `S94++`, up to `0.450` solo private LB):** 5-unit Peak Transformer + fine-tuned MIST (`0.5 / 0.5` fingerprint blend), kNN bank memory (`train` + `bank-extra-v2`), formula-constrained DiGress graph decoder, 5-fold 10-adduct 20/40/60 eV `ConditionedGlacier`, and 25 instrument-blind wide-token cross-encoder rankers fused with RRF (`rrf k = 0`), plus the fast `2 × T4` Kaggle inference runner (`scripts/pipeline/fast_{joint,prep,glacier,score}.py`, `run_s98.py`).
- **Merged-team `claverru` modules (`E-288` through `E-326`, `+0.047` private lift on top of `E-285`):**
  - **5-fold `FP-Max v4` (`mist-np-v4` + OOF `BitRefiner`)** feeding 5-fold **`MS-GPT` (SAFE)** and 5-fold **`DiGress-128`** Class-3 de novo generators (`E-305`, `E-288`).
  - **5-fold `CleavageRanker v2`** same-formula cleavage reranker (`S117` `0.445` solo private, `E-298`).
  - **5-fold `SpecFlux` Wave-4** fast forward spectral predictor (`E-297`) and **`SpecSearch v15`** spectrum-guided graph edit search with tiered R1/R2/R3 promotion (`E-309`).
  - **5-fold `PointwiseCleavage v7`** (`E-310`, `E-315`) for Common25 blending and Phase-4 candidate guarding (`E-317` `0.444` merged private), plus **`CleavageRL`** (`E-316`, `E-324`).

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

Shared Python code lives in `src/enveda_casmi/` (`data/`, `modeling/`, `mist/`, `glacier/`, `iceberg/`, `crossencoder/`, `modular/`, `ranking/`, `specflux/`, `specsearch/`, `msgpt/`, `rl/`, `training/`, `evaluation/`, and `inference/`). `uv sync` installs it in editable mode so scripts and notebooks import `enveda_casmi` directly.

`prepare` builds structure and spectrum caches under `data/prepared/`, keyed on settings and `RULE_VERSIONS`. Each `just` recipe passes arguments straight to its module (`just RECIPE --help`), and `just data-check` verifies `docs/data/registry.md` against local `outputs/` and `data/`.

## Navigation

- [Documentation index](docs/INDEX.md): evidence, procedures, and decisions.
- [Team merge](docs/merge/INDEX.md): teammate solution audits ([CentralyDS](docs/merge/teammate-centralyds.md), [BarryZhou](docs/merge/teammate-barryzhou.md)), leak-free merge validation ([team-merge.md](docs/merge/team-merge.md)), and merge slot proposals ([merge-proposal.md](docs/merge/merge-proposal.md)).
- [Submissions log](docs/validation/submissions.yaml): submission history and notes.
- [Data & Kaggle dataset registry](docs/data/registry.md): local caches, Kaggle dataset slugs, and provenance.
- [Competition facts](docs/metadata/competition.md): rules, data, metric, and limits.
- [Script index](scripts/INDEX.md): runnable pipeline, tool, and adhoc scripts.
- [Ongoing work](docs/ongoing/INDEX.md) and [Backlog](docs/backlog/INDEX.md).

Data, credentials, weights, and generated run artifacts stay outside version control.
