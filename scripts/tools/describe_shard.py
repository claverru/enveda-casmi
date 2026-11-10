import json
import os
from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import FingerprintConfig, GraphConfig
from enveda_casmi.data.structures import STEREO_MARKS, describe_smiles

SMILES = "smiles.parquet"
SETTINGS = "settings.json"


class DescribeShardCLI(CLISettings):
    model_config = describe(
        "Describe one shard of a staged pretraining SMILES list, grouped by the "
        "stereo-free SMILES hash, into a parquet of structure rows for "
        "merge_pretraining_shards.py"
    )

    source: Path = Field(
        description="Directory holding smiles.parquet and settings.json"
    )
    shard: int = Field(ge=0, description="Shard number, the hash remainder it takes")
    shards: int = Field(gt=0, description="Shard count, the hash modulus")
    output: Path = Field(description="Parquet file to write")
    processes: int = Field(
        default_factory=os.cpu_count, gt=0, description="Worker processes"
    )

    def cli_cmd(self) -> None:
        settings = json.loads((self.source / SETTINGS).read_text())
        smiles = (
            pl.read_parquet(self.source / SMILES)
            .with_row_index("row")
            .filter(
                pl.col("smiles").str.replace_all(STEREO_MARKS.pattern, "").hash()
                % self.shards
                == self.shard
            )
        )
        table = describe_smiles(
            smiles["smiles"].to_list(),
            FingerprintConfig.model_validate(settings["fingerprint"]),
            GraphConfig.model_validate(settings["graph"]),
            self.processes,
        )
        table.with_columns(
            index=smiles["row"].cast(pl.Int64).gather(table["index"])
        ).write_parquet(self.output)


def main() -> None:
    CliApp.run(DescribeShardCLI)


if __name__ == "__main__":
    main()
