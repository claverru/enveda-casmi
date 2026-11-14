import json
from pathlib import Path

import polars as pl
from pydantic import Field

from enveda_casmi.cli import describe
from enveda_casmi.config import (
    RULE_VERSIONS,
    ConfigOptions,
    load_config,
    parse_experiment_arguments,
)
from enveda_casmi.data.dataset import MANIFEST
from enveda_casmi.data.sources import labelled_keys
from enveda_casmi.data.structures import (
    add_described,
    rejected_rows,
    stored_keys,
    unknown,
    write_from_store,
)
from scripts.tools.describe_shard import SETTINGS, SMILES
from scripts.tools.stage_pretraining_shards import INPUTS, shard_name

ATTEMPTED_ROWS = 5_000_000


class MergeOptions(ConfigOptions):
    model_config = describe(
        "Add the shards of stage_pretraining_shards.py to the "
        "described store and write this config's pretraining cache from it, "
        "excluding labelled structures"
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
    if RULE_VERSIONS["described"] != RULE_VERSIONS["structures"]:
        raise ValueError(
            "the described store is at structure rule "
            f"{RULE_VERSIONS['described']}, the code at {RULE_VERSIONS['structures']}; "
            "re-describe the store before adding shards"
        )
    settings = json.loads((args.staged / "dataset" / SETTINGS).read_text())
    expected = config.pretraining_settings
    if {key: settings[key] for key in expected} != expected:
        raise ValueError(f"Staged settings {settings} do not match {expected}")
    if (config.pretraining_dir / MANIFEST).exists():
        return
    store = config.described_dir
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
