# Fix pass 4

Fixes review-3.md. ruff check, ruff format and an import check pass on the four changed modules. Nothing was run on data.

1. `read_glacier_ood.py`: `e180_molecules`, `seed`, `batch`, `workers` passed by keyword. Other construction sites checked: `train_glacier_clean.py` (3 sites) and `finetune_glacier.py` pass only `roles`, optionally `pack` positionally (second parameter, correct), then keywords.
2. `build_joint_annotations.py`: `run` guards `--annotations` and `--shortlist` before `cli.output.mkdir`; the guards in `joint_rows` and the shortlist branch are removed.
3. All 12 tracked `__pycache__` / `.pyc` files untracked with `git rm --cached`; `.gitignore` adds `__pycache__/` and `*.pyc`.
4. `RULE_VERSIONS` gains `mist-annotations: 2` and `joint-annotations: 2`. `write_manifest` already records `RULE_VERSIONS[kind]` and both builders pass their `KIND`, so new manifests carry `rule_version` 2. `require_inputs` raises when the manifest `rule_version` differs from the kind's current version (null on every cache on disk). Folder names are unchanged: these caches live in `--output` folders, and only config-derived folders (structures, spectra, roles, multiplex) embed the version. `check_data.py` reads a fixed list of kinds and is unaffected.
