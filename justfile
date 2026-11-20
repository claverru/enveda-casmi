set shell := ["bash", "-euo", "pipefail", "-c"]
set positional-arguments

export ENVEDA_PROJECT_ROOT := justfile_directory()
export PYTORCH_CUDA_ALLOC_CONF := "expandable_segments:True"
export _RJEM_MALLOC_CONF := "background_thread:true,dirty_decay_ms:0,muzzy_decay_ms:0"
export TMPDIR := env("HOME") / ".cache/enveda-tmp"
export TORCHINDUCTOR_CACHE_DIR := env("HOME") / ".cache/torchinductor"

python := "uv run --locked python -m"

[private]
default:
    @uv run --locked just --list

setup:
    uv sync --locked

config *args:
    {{python}} enveda_casmi.config "$@"

download *args:
    {{python}} scripts.tools.download_data "$@"

prepare *args:
    {{python}} scripts.pipeline.prepare "$@"

refresh-memory *args:
    {{python}} scripts.pipeline.refresh_memory "$@"

novelty *args:
    {{python}} scripts.pipeline.novelty "$@"

pretrain *args:
    {{python}} scripts.pipeline.pretrain "$@"

train *args:
    {{python}} scripts.pipeline.train "$@"

export *args:
    {{python}} scripts.pipeline.export "$@"

infer bundle data_root="data/raw" output="outputs/submission/submission.csv" *args:
    bundle_path="$(realpath -e -- "$1")"; \
    data_path="$(realpath -e -- "$2")"; \
    output_path="$(realpath -m -- "$3")"; \
    cd "$bundle_path"; \
    env PYTHONPATH="$bundle_path/code" "$ENVEDA_PROJECT_ROOT/.venv/bin/python" -m scripts.pipeline.predict --bundle "$bundle_path" --data-root "$data_path" --output "$output_path" "${@:4}"

data-check *args:
    {{python}} scripts.tools.check_data "$@"

score *args:
    {{python}} scripts.tools.score_submission "$@"

submissions:
    uv run --locked kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra -v

dashboard *args:
    {{python}} scripts.tools.serve_dashboard "$@"
