import json
from pathlib import Path

import polars as pl
from pydantic import ConfigDict, Field

from enveda_casmi.config import ConfigOptions, load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import MANIFEST
from scripts.pipeline.prepare import (
    add_described,
    rejected_rows,
    store_dir,
    stored_keys,
    unknown,
    write_from_store,
)
from scripts.pipeline.pretrain import labelled_keys
from scripts.tools.describe_shard import SETTINGS, SMILES
from scripts.tools.stage_pretraining_shards import INPUTS, identity, shard_name

ATTEMPTED_ROWS = 5_000_000


class MergeOptions(ConfigOptions):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Add the shards of stage_pretraining_shards.py to the "
            "described store and write this config's pretraining cache from it, "
            "excluding labelled structures"
        }
    )
    staged: Path = Field(description="Staging directory with downloaded shards")


def add_shards(store: Path, staged: Path, shards: int) -> None:
    known = stored_keys(store, public=False)
    for shard in range(shards):
        rows = pl.read_parquet(staged / "shards" / shard_name(shard))
        known = add_described(store, rows, True, known)
    attempted = pl.scan_parquet(staged / "dataset" / SMILES)
    total = attempted.select(pl.len()).collect().item()
    for start in range(0, total, ATTEMPTED_ROWS):
        smiles = attempted.slice(start, ATTEMPTED_ROWS).collect()["smiles"]
        known = add_described(store, rejected_rows(unknown(smiles, known)), True, known)


def main() -> None:
    args, overrides = parse_experiment_arguments(MergeOptions)
    config = load_config(args.config, overrides=overrides)
    settings = json.loads((args.staged / "dataset" / SETTINGS).read_text())
    expected = identity(config)
    if {key: settings[key] for key in expected} != expected:
        raise ValueError(f"Staged settings {settings} do not match {expected}")
    if (config.pretraining_dir / MANIFEST).exists():
        return
    store = store_dir(config)
    add_shards(store, args.staged, settings["shards"])
    write_from_store(
        store,
        pl.scan_parquet(args.staged / INPUTS),
        config.pretraining_dir,
        config,
        labelled_keys(config),
    )
    print(config.pretraining_dir)


if __name__ == "__main__":
    main()
