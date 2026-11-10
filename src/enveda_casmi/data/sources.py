import gzip
import zipfile
from collections.abc import Iterator

import numpy as np
import polars as pl

from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import STRUCTURES

SAMPLE_BATCH = 5_000_000


def coconut_smiles(config: ExperimentConfig) -> list[str]:
    path = config.paths.coconut
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as file:
        table = pl.read_csv(file.read(), columns=["canonical_smiles"])
    return table["canonical_smiles"].drop_nulls().to_list()


def pubchem_batches(config: ExperimentConfig) -> Iterator[pl.Series]:
    with gzip.open(config.paths.pubchem, "rt") as lines:
        total = sum(1 for _ in lines)
    wanted = min(config.pretraining.pubchem_molecules, total)
    random = np.random.default_rng(config.seed)
    chosen = np.zeros(total, dtype=bool)
    order = random.choice(total, total, replace=False, shuffle=False)
    chosen[order[total - wanted :]] = True
    del order
    batch = []
    with gzip.open(config.paths.pubchem, "rt") as lines:
        for index, line in enumerate(lines):
            if chosen[index]:
                batch.append(line.rstrip("\n").split("\t", 1)[1])
                if len(batch) == SAMPLE_BATCH:
                    yield pl.Series("smiles", batch, dtype=pl.String)
                    batch = []
    yield pl.Series("smiles", batch, dtype=pl.String)


def pretraining_batches(config: ExperimentConfig) -> Iterator[pl.Series]:
    yield pl.Series("smiles", coconut_smiles(config), dtype=pl.String)
    yield from pubchem_batches(config)


def labelled_keys(config: ExperimentConfig) -> set[str]:
    labelled = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["metric_key"]
    )
    return set(labelled["metric_key"].to_list())
