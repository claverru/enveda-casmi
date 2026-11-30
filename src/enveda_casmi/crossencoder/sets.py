from pathlib import Path

import polars as pl

from enveda_casmi.chemistry import MULTIPLES, OTHER_ADDUCT, TEST_ADDUCT_IDS
from enveda_casmi.data.spectra import (
    ADDUCT_IDS,
    NEGATIVE_ADDUCT_IDS,
    PEAK_COLUMNS,
    POSITIVE_ADDUCT_IDS,
    mass_corrections,
    spectrum_features,
)
from enveda_casmi.training.lightning import measured_spectra

PROTONATED = ("[M+H]+", "[M-H]-")
LOCAL_CONFIG = Path("configs/baseline.yaml")
HOLD_OUT_SPLIT = "heldout"
RAW_COLUMNS = (
    "ionization_mode",
    "collision_energy_orig",
    "collision_energy_orig_units",
)
ROLE_COLUMNS = (
    "inner_fold",
    "read",
    "read_order",
    "nearest",
    "novel",
    "documented",
    "coconut",
    "enamine",
    "np_examples",
    "heldout_332",
    "np_59",
    "massspecgym_train",
)


def eligible_spectra(config) -> pl.DataFrame:
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    multiples = pl.col("adduct_id").replace_strict(
        {ADDUCT_IDS[name]: float(MULTIPLES[name]) for name in ADDUCT_IDS},
        default=1.0,
        return_dtype=pl.Float64,
    )
    return (
        mass_corrections(measured_spectra(config))
        .with_columns(
            neutral_mass=pl.col("neutral_mass")
            + pl.col("precursor_shift").cast(pl.Float64) / multiples
        )
        .filter(
            pl.col("adduct_id") != OTHER_ADDUCT,
            pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
            error <= config.spectra.max_precursor_error_ppm,
            error <= config.generation.mass_tolerance_ppm,
        )
    )


def spectrum_polarity(spectra: pl.DataFrame) -> pl.DataFrame:
    return (
        spectrum_features(spectra)
        .group_by("molecule_id")
        .agg(
            positive=pl.col("adduct_id").is_in(POSITIVE_ADDUCT_IDS).any(),
            negative=pl.col("adduct_id").is_in(NEGATIVE_ADDUCT_IDS).any(),
        )
        .select(
            "molecule_id",
            polarity=(
                pl.col("positive").cast(pl.Int8) + 2 * pl.col("negative").cast(pl.Int8)
            ),
        )
    )


def molecule_table(spectra: pl.DataFrame) -> pl.DataFrame:
    protonated = [ADDUCT_IDS[name] for name in PROTONATED]
    return (
        spectra.group_by("structure", "ingest_lib")
        .agg(
            pl.col("metric_key").first(),
            pl.len().alias("spectra"),
            (pl.col("timstof") > 0.5).mean().alias("timstof_share"),
            (~pl.col("adduct_id").is_in(protonated)).mean().alias("non_protonated"),
            pl.col("neutral_mass").median().alias("mass"),
            pl.col("adduct_id")
            .is_in(POSITIVE_ADDUCT_IDS)
            .any()
            .cast(pl.Int8)
            .alias("positive"),
            pl.col("adduct_id")
            .is_in(NEGATIVE_ADDUCT_IDS)
            .any()
            .cast(pl.Int8)
            .alias("negative"),
        )
        .sort("structure", "ingest_lib")
        .with_columns(
            molecule_id=pl.format("m{}-{}", "structure", "ingest_lib"),
            polarity=pl.col("positive") + 2 * pl.col("negative"),
        )
        .drop("positive", "negative")
    )


def write_set(
    config, spectra: pl.DataFrame, molecules: pl.DataFrame, output: Path
) -> None:
    wanted = spectra.join(
        molecules.select("structure", "ingest_lib", "molecule_id"),
        on=["structure", "ingest_lib"],
    ).select(
        pl.col("row").cast(pl.Int64),
        "molecule_id",
        pl.col("peak_shift").cast(pl.Float64),
        pl.col("precursor_shift").cast(pl.Float64),
    )
    output.mkdir(parents=True, exist_ok=True)
    (
        pl.scan_parquet(config.raw_dir / "train.parquet")
        .with_row_index("row")
        .select(pl.col("row").cast(pl.Int64), *PEAK_COLUMNS, *RAW_COLUMNS)
        .join(wanted.lazy(), on="row")
        .with_columns(
            precursor_mz=pl.col("precursor_mz") + pl.col("precursor_shift"),
            ms2_mzs=pl.col("ms2_mzs") + pl.col("peak_shift"),
        )
        .select(
            pl.col("row").alias("source_row"),
            "molecule_id",
            *PEAK_COLUMNS,
            *RAW_COLUMNS,
            spectrum_id=pl.format("s{}", "row"),
        )
        .sort("molecule_id", "source_row")
        .sink_parquet(output / "test.parquet")
    )
    molecules.rename({"ingest_lib": "library"}).write_parquet(
        output / "molecules.parquet"
    )
