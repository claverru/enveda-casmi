# Enveda CASMI 2026

Workspace for the [Enveda CASMI 2026 competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
identify a molecule's 2D structure from its MS/MS spectra, as up to 25 ranked SMILES per
molecule, scored by MRR@25. The final submission deadline is 2026-12-14.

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

Shared Python code lives in `src/enveda_casmi/` (`data/`, `modeling/`,
`representations/`, `training/`, `evaluation/` and `inference/` subpackages). `uv sync` installs it in editable mode, so
scripts and notebooks can import `enveda_casmi` while source edits take effect immediately.

The model encodes a molecule's spectra with a peak transformer, predicts its formula and
structural fingerprint bits, helped by a live table of nearest training spectra, then generates
structures by denoising bonds and hydrogen counts between that formula's atoms with a Graph
Transformer, optionally adding FRIGID drafts repaired by the same denoiser. Candidates are checked
with RDKit, deduplicated on the metric key and ranked by a learned spectrum-to-fingerprint score.

`src/enveda_casmi/representations/safe.py`, the SAFE encoding and decoding FRIGID needs, is adapted
from [SAFE](https://github.com/datamol-io/safe) under the Apache-2.0 licence in `SAFE_LICENSE`.

`prepare` builds a structure cache (graphs, formulas, fingerprints, metric keys) and a spectrum
cache (peak arrays and metadata) under `data/prepared/`. Each is keyed on its own settings, so
changing one does not rebuild the other. `train` runs the YAML's folds into a fresh named run. `export` packages a
checkpoint into a self-contained bundle, and `infer` runs that bundle exactly as the Kaggle
notebook does.
Each recipe passes its arguments to the module it names, so `just RECIPE --help` documents
it. A dotted flag overrides any YAML field, such as `--trainer.epochs 5`, and
`just config configs/baseline.yaml` prints the effective configuration.

- [Documentation index](docs/INDEX.md): evidence, procedures and decisions.
- [Competition facts](docs/metadata/competition.md): rules, data, metric and limits.
- [Script index](scripts/INDEX.md): find existing commands and place new scripts.
- [Ongoing work](docs/ongoing/INDEX.md): work in progress, empty when nothing is.
- [Backlog](docs/backlog/INDEX.md): ideas not started, with their evidence.

Data, credentials, weights and generated run artifacts stay outside version control.
