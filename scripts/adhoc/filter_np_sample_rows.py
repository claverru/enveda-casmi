import hashlib
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.data.dataset import KEYS, SAMPLE_ROWS
from enveda_casmi.data.structures import STRUCTURES, excluded_mask

BENCHES = ("bench-main", "bench-ead-confirm")
BENCH_KEYS = ("metric_key", "metric_key_rdkit26", "raw_ik14")
KEY = re.compile(r"[A-Z]{14}")


def collect_excluded(
    structures: Path,
    roles_dir: Path,
    team_dir: Path,
    benchmark_keys: Path,
) -> set[str]:
    keys = set(
        pl.read_parquet(structures / STRUCTURES, columns=["metric_key"])[
            "metric_key"
        ].drop_nulls()
    )
    keys |= set(
        pl.read_parquet(roles_dir / "roles.parquet", columns=["metric_key", "source"])
        .filter(pl.col("source") == "labelled")["metric_key"]
        .drop_nulls()
    )
    for bench in BENCHES:
        table = pl.read_parquet(
            team_dir / bench / "metadata.parquet", columns=BENCH_KEYS
        )
        for column in BENCH_KEYS:
            keys |= set(table[column].drop_nulls())
    keys |= set(json.loads(benchmark_keys.read_text()))
    return {key for key in keys if KEY.fullmatch(key)}


class FilterNpSampleRows(CLISettings):
    model_config = describe(
        "Filter pretraining-np sample_rows.npy to exclude all 5 folds' labelled structures, "
        "bench-main, bench-ead-confirm, and the 133 benchmark keys"
    )
    cache: Path = Field(
        default=Path("data/prepared/pretraining-np-v1.1-4bb029008fa3"),
        description="Compact NP pretraining cache directory",
    )
    structures: Path = Field(
        default=Path("data/prepared/structures-v2-8b38dd6ea23b"),
        description="Structures directory covering all 5 folds",
    )
    roles_dir: Path = Field(
        default=Path("data/prepared/roles-v2-b3578b55c159"),
        description="Roles directory containing roles.parquet",
    )
    team_dir: Path = Field(
        default=Path("outputs/experiments/team-merge"),
        description="Folder containing bench-main and bench-ead-confirm",
    )
    benchmark_keys: Path = Field(
        default=Path("outputs/experiments/decoder-inpaint/reference/excluded.json"),
        description="133-molecule gate exclusion keys",
    )
    output: Path = Field(
        default=Path("outputs/experiments/digress-128-fpmax/sample_rows_all5clean.npy"),
        description="Output filtered sample_rows.npy path",
    )

    def cli_cmd(self) -> None:
        excluded = collect_excluded(
            self.structures, self.roles_dir, self.team_dir, self.benchmark_keys
        )
        keys = pl.read_parquet(self.cache / KEYS)
        rows = np.load(self.cache / SAMPLE_ROWS)
        bad = excluded_mask(keys, excluded).to_numpy()
        kept = rows[~bad[rows]].astype(rows.dtype, copy=False)
        unique_kept = np.unique(kept)
        overlap = int(excluded_mask(keys[unique_kept.tolist()], excluded).sum())
        if overlap:
            raise ValueError(f"{overlap} excluded keys remain in kept rows")
        if len(kept) <= 10_000_000:
            raise ValueError(f"unexpectedly few kept sample rows: {len(kept)}")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.output, kept)
        sha256 = hashlib.sha256(self.output.read_bytes()).hexdigest()
        stats = {
            "cache": str(self.cache),
            "excluded_keys": len(excluded),
            "dropped_structures": int(bad.sum()),
            "original_sample_rows": len(rows),
            "kept_sample_rows": len(kept),
            "dropped_sample_rows": len(rows) - len(kept),
            "overlap": overlap,
            "sha256": sha256,
        }
        self.output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
        print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    CliApp.run(FilterNpSampleRows)
