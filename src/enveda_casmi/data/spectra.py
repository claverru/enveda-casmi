from dataclasses import dataclass

import numpy as np
import polars as pl

from enveda_casmi.chemistry import ADDUCTS, MULTIPLES, OTHER_ADDUCT, SHIFTS
from enveda_casmi.config import SpectraConfig

PEAK_COLUMNS = (
    "ms2_mzs",
    "ms2_normalized_intensities",
    "precursor_mz",
    "adduct",
    "collision_energy_ev",
    "base_peak_intensity",
    "instrument_type",
)
MISSING_VALUE = -1.0
GNPS_TIMSTOF = "ToF"
ELECTRON_MASS = 0.000548579909
POSITIVE_UNCORRECTED = ("enveda-180", "enveda-np-examples")
NEGATIVE_UNCORRECTED = ("mona", "msdial", "pluskal_ms2", "riken", "spectraverse")
ADDUCT_IDS = {adduct: index for index, adduct in enumerate(ADDUCTS)}
POSITIVE_ADDUCT_IDS = [ADDUCT_IDS[item] for item in ADDUCTS if item.endswith("+")]
NEGATIVE_ADDUCT_IDS = [ADDUCT_IDS[item] for item in ADDUCTS if item.endswith("-")]


@dataclass(frozen=True)
class SpectrumArrays:
    mzs: np.ndarray
    intensities: np.ndarray
    counts: np.ndarray
    precursors: np.ndarray
    energies: np.ndarray
    energy_spans: np.ndarray
    signal_levels: np.ndarray
    timstof: np.ndarray
    adducts: np.ndarray
    peak_shifts: np.ndarray


def spectrum_features(frame: pl.DataFrame) -> pl.DataFrame:
    energies = pl.col("collision_energy_ev")
    instrument = pl.col("instrument_type").fill_null("")
    return frame.with_columns(
        adduct_id=pl.col("adduct")
        .replace_strict(ADDUCT_IDS, default=OTHER_ADDUCT, return_dtype=pl.Int8)
        .fill_null(OTHER_ADDUCT),
        neutral_mass=(
            pl.col("precursor_mz")
            - pl.col("adduct").replace_strict(
                SHIFTS, default=None, return_dtype=pl.Float64
            )
        )
        / pl.col("adduct").replace_strict(
            MULTIPLES, default=None, return_dtype=pl.Float64
        ),
        energy=energies.list.mean().fill_null(MISSING_VALUE).cast(pl.Float32),
        energy_span=(energies.list.max() - energies.list.min())
        .fill_null(0.0)
        .cast(pl.Float32),
        signal_level=pl.col("base_peak_intensity")
        .log10()
        .fill_null(MISSING_VALUE)
        .cast(pl.Float32),
        timstof=(
            instrument.str.contains("(?i)tims") | (instrument == GNPS_TIMSTOF)
        ).cast(pl.Float32),
    )


def mass_corrections(rows: pl.DataFrame) -> pl.DataFrame:
    positive = pl.col("ingest_lib").is_in(POSITIVE_UNCORRECTED) & pl.col(
        "adduct_id"
    ).is_in(POSITIVE_ADDUCT_IDS)
    negative = pl.col("ingest_lib").is_in(NEGATIVE_UNCORRECTED) & pl.col(
        "adduct_id"
    ).is_in(NEGATIVE_ADDUCT_IDS)
    return rows.with_columns(
        pl.when(positive)
        .then(-ELECTRON_MASS)
        .when(negative)
        .then(ELECTRON_MASS)
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("peak_shift"),
        pl.when(positive)
        .then(-ELECTRON_MASS)
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("precursor_shift"),
    )


def clean_peaks(
    frame: pl.DataFrame, config: SpectraConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    peaks = (
        frame.select(
            pl.int_range(pl.len()).alias("row"),
            "precursor_mz",
            pl.col("ms2_mzs").alias("mz"),
            pl.col("ms2_normalized_intensities").alias("intensity"),
        )
        .explode("mz", "intensity")
        .filter(
            (pl.col("mz") > 0)
            & (pl.col("mz") <= pl.col("precursor_mz") + config.precursor_margin),
        )
        .sort("row", "intensity", descending=[False, True])
        .with_columns(position=pl.col("row").cum_count().over("row") - 1)
        .filter(pl.col("position") < config.max_peaks)
    )
    rows = peaks["row"].to_numpy()
    positions = peaks["position"].to_numpy()
    mzs = np.zeros((frame.height, config.max_peaks), dtype=np.float32)
    intensities = np.zeros_like(mzs)
    mzs[rows, positions] = peaks["mz"].to_numpy()
    intensities[rows, positions] = peaks["intensity"].to_numpy()
    counts = np.bincount(rows, minlength=frame.height).astype(np.int16)
    return mzs, intensities, counts


def spectrum_arrays(frame: pl.DataFrame, config: SpectraConfig) -> SpectrumArrays:
    mzs, intensities, counts = clean_peaks(frame, config)
    return SpectrumArrays(
        mzs=mzs,
        intensities=intensities,
        counts=counts,
        precursors=frame["precursor_mz"].to_numpy().astype(np.float32),
        energies=frame["energy"].to_numpy(),
        energy_spans=frame["energy_span"].to_numpy(),
        signal_levels=frame["signal_level"].to_numpy(),
        timstof=frame["timstof"].to_numpy(),
        adducts=frame["adduct_id"].to_numpy(),
        peak_shifts=np.zeros(frame.height, dtype=np.float32),
    )
