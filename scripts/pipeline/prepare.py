import numpy as np
import polars as pl
from pydantic import Field
from tqdm import tqdm

from enveda_casmi.cli import describe
from enveda_casmi.config import (
    ConfigOptions,
    ExperimentConfig,
    load_config,
    parse_experiment_arguments,
)
from enveda_casmi.data.dataset import INTENSITIES, MANIFEST, MZS, SPECTRA
from enveda_casmi.data.spectra import PEAK_COLUMNS, clean_peaks, spectrum_features
from enveda_casmi.data.structures import write_structures
from enveda_casmi.provenance import write_manifest

BATCH_ROWS = 100_000
METADATA_COLUMNS = ("normalized_smiles", "ingest_lib", "precursor_error_ppm")


class PrepareOptions(ConfigOptions):
    model_config = describe(
        "Build whichever of the structure and spectrum caches are "
        "missing for this config"
    )

    processes: int = Field(default=30, gt=0, description="Structure worker processes")


def build_structures(
    lazy: pl.LazyFrame, config: ExperimentConfig, processes: int
) -> None:
    smiles = (
        lazy.select("normalized_smiles")
        .unique()
        .sort("normalized_smiles")
        .collect()["normalized_smiles"]
        .to_list()
    )
    write_structures(smiles, config.structures_dir, config, processes, set())


def build_spectra(lazy: pl.LazyFrame, config: ExperimentConfig) -> None:
    directory = config.spectra_dir
    if (directory / MANIFEST).exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    total = lazy.select(pl.len()).collect().item()
    shape = (total, config.spectra.max_peaks)
    mzs = np.lib.format.open_memmap(
        directory / MZS, mode="w+", dtype=np.float32, shape=shape
    )
    intensities = np.lib.format.open_memmap(
        directory / INTENSITIES, mode="w+", dtype=np.float32, shape=shape
    )
    tables = []
    for offset in tqdm(range(0, total, BATCH_ROWS)):
        frame = spectrum_features(
            lazy.slice(offset, BATCH_ROWS)
            .select(*PEAK_COLUMNS, *METADATA_COLUMNS)
            .collect()
        )
        stop = offset + frame.height
        mzs[offset:stop], intensities[offset:stop], counts = clean_peaks(
            frame, config.spectra
        )
        tables.append(
            frame.select(
                pl.int_range(offset, stop, dtype=pl.Int32).alias("row"),
                pl.Series("count", counts),
                "normalized_smiles",
                "ingest_lib",
                "precursor_error_ppm",
                pl.col("precursor_mz").cast(pl.Float32),
                "neutral_mass",
                "energy",
                "energy_span",
                "signal_level",
                "timstof",
                "adduct_id",
            )
        )
    mzs.flush()
    intensities.flush()
    pl.concat(tables).write_parquet(directory / SPECTRA)
    write_manifest(
        directory,
        "spectra",
        {"spectra": config.spectra.model_dump(), "source_spectra": total},
        [str(config.raw_dir / "train.parquet")],
    )


def main() -> None:
    args, overrides = parse_experiment_arguments(PrepareOptions)
    config = load_config(args.config, overrides=overrides)
    lazy = pl.scan_parquet(config.raw_dir / "train.parquet")
    build_structures(lazy, config, args.processes)
    build_spectra(lazy, config)


if __name__ == "__main__":
    main()
