from pathlib import Path

import numpy as np
import polars as pl

from enveda_casmi.chemistry import OTHER_ADDUCT, TEST_ADDUCT_IDS
from enveda_casmi.data.spectra import (
    ADDUCT_IDS,
    NEGATIVE_ADDUCT_IDS,
    PEAK_COLUMNS,
    POSITIVE_ADDUCT_IDS,
)
from enveda_casmi.training.lightning import (
    LABELLED_SOURCE,
    labelled_spectra,
    role_table,
)

PROTONATED = ("[M+H]+", "[M-H]-")
LOCAL_CONFIG = Path("outputs/kaggle/joint-list-refits/dataset/inputs/config.yaml")
VALIDATION_ROWS = Path("outputs/experiments/gbdt-plain-final/final-rows-plain.parquet")
LABELLED = Path("data/prepared/retrieval-v1-62af54aa18f0/labelled")
RAW_COLUMNS = (
    "ionization_mode",
    "collision_energy_orig",
    "collision_energy_orig_units",
)


def blocked_structures(config, spectra: pl.DataFrame) -> pl.Series:
    flagged = role_table(config).filter(
        pl.col("source") == LABELLED_SOURCE, "massspecgym_train"
    )["structure"]
    return spectra.filter(pl.col("structure").is_in(flagged.implode()))[
        "structure"
    ].unique()


def eligible_spectra(config) -> pl.DataFrame:
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    return labelled_spectra(config).filter(
        pl.col("adduct_id") != OTHER_ADDUCT,
        pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
        error <= config.spectra.max_precursor_error_ppm,
        error <= config.generation.mass_tolerance_ppm,
    )


def chosen_spectra(eligible: pl.DataFrame, chosen: pl.DataFrame) -> pl.DataFrame:
    return eligible.join(chosen, on=["structure", "ingest_lib"]).sort("row")


def molecule_table(spectra: pl.DataFrame) -> pl.DataFrame:
    coconut = np.load(LABELLED / "coconut.npy")
    articles = np.load(LABELLED / "articles.npy")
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
            documented=pl.col("structure").map_batches(
                lambda s: pl.Series(articles[s] > 0)
            ),
            coconut=pl.col("structure").map_batches(
                lambda s: pl.Series(coconut[s] > 0)
            ),
        )
        .drop("positive", "negative")
    )


def write_set(
    config, spectra: pl.DataFrame, molecules: pl.DataFrame, output: Path
) -> None:
    wanted = spectra.join(
        molecules.select("structure", "ingest_lib", "molecule_id"),
        on=["structure", "ingest_lib"],
    ).select("row", "molecule_id")
    raw = (
        pl.scan_parquet(config.raw_dir / "train.parquet")
        .with_row_index("row")
        .filter(pl.col("row").is_in(wanted["row"].to_list()))
        .select("row", *PEAK_COLUMNS, *RAW_COLUMNS)
        .collect(engine="streaming")
    )
    test = (
        wanted.join(raw.with_columns(pl.col("row").cast(pl.Int64)), on="row")
        .sort("molecule_id", "row")
        .rename({"row": "source_row"})
        .with_columns(spectrum_id=pl.format("s{}", "source_row"))
    )
    output.mkdir(parents=True, exist_ok=True)
    test.write_parquet(output / "test.parquet")
    molecules.rename({"ingest_lib": "library"}).write_parquet(
        output / "molecules.parquet"
    )
