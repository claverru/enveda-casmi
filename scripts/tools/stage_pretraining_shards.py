import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import ConfigDict, Field

from enveda_casmi.config import (
    ConfigOptions,
    ExperimentConfig,
    load_config,
    parse_experiment_arguments,
)
from scripts.pipeline.export import download_wheels
from scripts.pipeline.prepare import smiles_keys, store_dir, stored_keys, unknown
from scripts.pipeline.pretrain import pretraining_batches
from scripts.tools.describe_shard import SETTINGS, SMILES

ROOT = Path(__file__).resolve().parents[2]
KERNEL_CODE = "shard.py"
SHARD = "shard-{shard:03d}.parquet"
INPUTS = "inputs.parquet"
FAST_HOSTS = ("AMD EPYC",)
CODE = (
    "scripts/__init__.py",
    "scripts/pipeline/__init__.py",
    "scripts/pipeline/prepare.py",
    "scripts/tools/describe_shard.py",
)
KERNEL = """import os
import subprocess
import sys
from pathlib import Path

HOSTS = {hosts}
cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
model = next(line for line in cpuinfo if line.startswith("model name"))
if HOSTS and not any(host in model for host in HOSTS):
    print("rejected host:", model)
    sys.exit()
source = next(Path("/kaggle/input").glob("**/{settings}")).parent
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--no-deps",
        *map(str, sorted((source / "wheels").glob("*.whl"))),
    ],
    check=True,
)
subprocess.run(
    [
        sys.executable,
        "-m",
        "{module}",
        "--source",
        str(source),
        "--shard",
        "{shard}",
        "--shards",
        "{shards}",
        "--output",
        "/kaggle/working/{output}",
    ],
    check=True,
    env=os.environ | {{"PYTHONPATH": str(source / "code"), "TQDM_MININTERVAL": "600"}},
)
"""


class StageOptions(ConfigOptions):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Stage this config's pretraining SMILES missing from the "
            "described store, with code and wheels, as a private Kaggle dataset, with "
            "one CPU kernel per shard"
        }
    )
    output: Path = Field(description="New staging directory")
    shards: int = Field(gt=0, description="Shard count, one Kaggle kernel each")
    owner: str = Field(description="Kaggle user owning the dataset and kernels")
    name: str = Field(
        pattern=r"^[a-z0-9]+(-[a-z0-9]+)+$",
        description="Dataset slug, also the prefix of the kernel slugs",
    )
    hosts: list[str] = Field(
        default=list(FAST_HOSTS),
        description="CPU model substrings a kernel accepts; others exit at once "
        "so the launcher can re-roll the host. Empty accepts any host",
    )


def identity(config: ExperimentConfig) -> dict:
    return {
        "fingerprint": config.fingerprint.model_dump(),
        "graph": config.graph.model_dump(),
        "pubchem_molecules": config.pretraining.pubchem_molecules,
        "seed": config.seed,
    }


def shard_name(shard: int) -> str:
    return SHARD.format(shard=shard)


def write_code(directory: Path, files: tuple[str, ...], owner: str, name: str) -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info")
    shutil.copytree(
        ROOT / "src" / "enveda_casmi",
        directory / "code" / "enveda_casmi",
        ignore=ignore,
    )
    for file in files:
        (directory / "code" / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / file, directory / "code" / file)
    download_wheels(directory / "wheels")
    (directory / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": name.replace("-", " "),
                "id": f"{owner}/{name}",
                "licenses": [{"name": "other"}],
            },
            indent=2,
        )
        + "\n"
    )


def write_dataset(directory: Path, config: ExperimentConfig, args: StageOptions):
    directory.mkdir(parents=True)
    known = stored_keys(store_dir(config), public=True)
    parts = directory.parent / "parts"
    parts.mkdir()
    for number, smiles in enumerate(pretraining_batches(config)):
        smiles.to_frame().write_parquet(parts / f"inputs-{number:05d}.parquet")
        unknown(smiles, known).to_frame().write_parquet(
            parts / f"fresh-{number:05d}.parquet"
        )
    del known
    pl.scan_parquet(parts / "inputs-*.parquet").sink_parquet(directory.parent / INPUTS)
    fresh = sorted(parts.glob("fresh-*.parquet"))
    keys = np.concatenate(
        [smiles_keys(pl.read_parquet(part)["smiles"]).to_numpy() for part in fresh]
    )
    first = np.zeros(len(keys), dtype=bool)
    first[np.unique(keys, return_index=True)[1]] = True
    del keys
    start = 0
    for part in fresh:
        frame = pl.read_parquet(part)
        frame.filter(pl.Series(first[start : start + len(frame)])).write_parquet(part)
        start += len(frame)
    pl.scan_parquet(fresh).sink_parquet(directory / SMILES)
    shutil.rmtree(parts)
    (directory / SETTINGS).write_text(
        json.dumps(identity(config) | {"shards": args.shards}, indent=2) + "\n"
    )
    write_code(directory, CODE, args.owner, args.name)


def write_kernels(
    directory: Path,
    module: str,
    output: str,
    shards: int,
    owner: str,
    name: str,
    hosts: list[str],
) -> None:
    for shard in range(shards):
        write_kernel(
            directory / f"shard-{shard:03d}",
            module,
            output.format(shard=shard),
            shard,
            shards,
            owner,
            name,
            hosts,
        )
    (directory.parent / "shards").mkdir()


def write_kernel(
    directory: Path,
    module: str,
    output: str,
    shard: int,
    shards: int,
    owner: str,
    name: str,
    hosts: list[str],
) -> None:
    directory.mkdir(parents=True)
    slug = f"{name}-shard-{shard:03d}"
    (directory / KERNEL_CODE).write_text(
        KERNEL.format(
            settings=SETTINGS,
            hosts=json.dumps(hosts),
            module=module,
            shard=shard,
            shards=shards,
            output=output,
        )
    )
    (directory / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{owner}/{slug}",
                "title": slug.replace("-", " "),
                "code_file": KERNEL_CODE,
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": False,
                "enable_tpu": False,
                "enable_internet": False,
                "dataset_sources": [f"{owner}/{name}"],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    args, overrides = parse_experiment_arguments(StageOptions)
    config = load_config(args.config, overrides=overrides)
    args.output.mkdir(parents=True)
    write_dataset(args.output / "dataset", config, args)
    write_kernels(
        args.output / "kernels",
        "scripts.tools.describe_shard",
        SHARD,
        args.shards,
        args.owner,
        args.name,
        args.hosts,
    )


if __name__ == "__main__":
    main()
