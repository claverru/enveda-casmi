# Project guidance

Workspace for the [Enveda CASMI 2026 competition on Kaggle](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

## Competition rules

- Consult [docs/metadata/competition.md](docs/metadata/competition.md) for the rules, data, evaluation and submission requirements; the competition page is the authority.
- Keep this repository private: the rules forbid sharing competition code privately outside a team and redistributing the data. Public sharing goes through the competition's Kaggle forums or notebooks.
- Keep datasets, model weights, and credentials out of version control.
- Update [docs/data/registry.md](docs/data/registry.md) in the same change that adds, rebuilds, uploads, supersedes or deletes a data directory, bundle or Kaggle dataset, and run `just data-check`.
- Raise a cache kind's entry in `RULE_VERSIONS` (`src/enveda_casmi/config.py`) in the same change that alters what its builder writes for the same settings.
- Package joint checkpoints for Kaggle only with `scripts/pipeline/export_joint.py`, which builds the bank memory the kernel loads; never swap `joint.pt` in an existing folder.
- Use only open-source code under an OSI-approved licence that does not limit commercial use, and only external data and models that are freely and publicly available.

## Documentation and scripts

- Use the repository's [$docs-maintainer](.agents/skills/docs-maintainer/SKILL.md) to consult, create, update, or audit repository documentation. Open known paths or sections directly, use `rg` for specific terms, and use the relevant folder index for broad topics; start with `docs/INDEX.md` when the destination is unclear.
- Keep indexes navigation-only, with distinctive "read when" descriptions and section links for common lookups. Update entries when documents are added, moved, removed, change purpose, or their navigation needs repair; a changed result inside a document does not require an index update.
- Use the repository's [$scripts-maintainer](.agents/skills/scripts-maintainer/SKILL.md) to find, create, update, move, or retire scripts. Open known paths directly or start at `scripts/INDEX.md`; keep the script indexes current in the same change.

## Tooling

- Prefer Polars for tabular data processing.
- Use Lightning for the training framework.
- Use `pydantic-settings` for CLIs.
- Pin dependencies to the Kaggle GPU image, currently v173, using the pip-freeze diffs in the [docker-python releases](https://github.com/Kaggle/docker-python/releases): direct pins in `pyproject.toml`, transitive ones in `constraint-dependencies`. Packages outside the image are `rdkit` (the metric's pin), `pydantic-settings` (bundled as a wheel), `ruff` and `rust-just`.

## Code style

- Make focused changes.
- No comments, no docstrings.
- Do not write or run tests.
- Treat accepted implementation decisions as fixed behavior, not configurable alternatives. Replace superseded implementations and remove their branches, flags, and configuration fields; update affected callers and documentation. Do not retain legacy behavior, compatibility fallbacks, or aliases for old configs, checkpoints, or APIs. Keep options only for parameters or alternatives we actually intend to vary, never for rejected approaches or speculative future use.
- Keep logs per step light - they make training slower.
- No body in commits.

## Experiments

- Keep experiments reproducible: record configurations, random seeds, and validation results.
- The user launches training, detached from agent sessions.
- Check GPU usage before launching anything in GPU.
- Before running any expected long process (training, probe, simulation, cache build, etc.), profile and accelerate it first.
- Do not launch or leave running GPU jobs with low GPU utilization. Before any long GPU run, profile `nvidia-smi` utilization/power and per-phase wall time, eliminate CPU starvation, small batches, redundant work, and hidden GPU-CPU syncs, and saturate GPU compute/VRAM while keeping results exact or equivalent.
- Always give an ETA when running anything.
- Before proposing experiments or changes, check [docs/validation/submissions.yaml](docs/validation/submissions.yaml), [docs/backlog/closed-ideas.md](docs/backlog/closed-ideas.md), [docs/ongoing/](docs/ongoing/INDEX.md) and the latest runs in `outputs/`, and answer with the top 1-3 focused, highest-impact options.
- Never add a component that overlaps one already in the model; replace it, or find one idea that does both jobs.

## Work tracking

- Keep active work in [docs/ongoing/](docs/ongoing/INDEX.md), empty when nothing is in progress. Update it in the same change when something starts or finishes.
- Record new ideas that are not started in [docs/backlog/untried-ideas.md](docs/backlog/untried-ideas.md), with the evidence behind each.
- Before deleting a finished entry, preserve its durable findings in the relevant topic documentation.
