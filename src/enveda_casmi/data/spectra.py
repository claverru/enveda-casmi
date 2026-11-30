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
ADDUCT_POSITIVE = np.array(
    [item.endswith("+") for item in ADDUCTS] + [True], dtype=bool
)
POSITIVE_MODES = ("positive", "pos", "+")
NEGATIVE_MODES = ("negative", "neg", "-")


def spectrum_polarity(adducts: np.ndarray, ionization_mode=None) -> np.ndarray:
    adduct_arr = np.asarray(adducts, dtype=np.int64)
    fallback = ADDUCT_POSITIVE[np.clip(adduct_arr, 0, len(ADDUCT_POSITIVE) - 1)]
    if ionization_mode is None:
        return fallback
    if isinstance(ionization_mode, pl.Series):
        mode = ionization_mode.cast(pl.String).str.strip_chars().str.to_lowercase()
    else:
        values = [
            None
            if item is None or (isinstance(item, float) and np.isnan(item))
            else str(item)
            for item in ionization_mode
        ]
        mode = pl.Series(values, dtype=pl.String).str.strip_chars().str.to_lowercase()
    is_pos = mode.is_in(POSITIVE_MODES).fill_null(False).to_numpy()
    is_neg = mode.is_in(NEGATIVE_MODES).fill_null(False).to_numpy()
    moded = np.where(is_pos, True, np.where(is_neg, False, fallback))
    return np.where(
        (adduct_arr < 0) | (adduct_arr >= OTHER_ADDUCT), moded, fallback
    ).astype(bool)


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


def finite_or(value: pl.Expr, fallback: float) -> pl.Expr:
    return pl.when(value.is_finite()).then(value).otherwise(fallback)


def spectrum_features(frame: pl.DataFrame) -> pl.DataFrame:
    energies = pl.col("collision_energy_ev").cast(pl.List(pl.Float64))
    adduct = pl.col("adduct").cast(pl.String)
    precursor = pl.col("precursor_mz")
    instrument = pl.col("instrument_type").fill_null("")
    return frame.with_columns(
        adduct_id=adduct.replace_strict(
            ADDUCT_IDS, default=OTHER_ADDUCT, return_dtype=pl.Int8
        ).fill_null(OTHER_ADDUCT),
        neutral_mass=(
            pl.when(precursor.is_finite()).then(precursor)
            - adduct.replace_strict(SHIFTS, default=None, return_dtype=pl.Float64)
        )
        / adduct.replace_strict(MULTIPLES, default=None, return_dtype=pl.Float64),
        energy=finite_or(energies.list.mean(), MISSING_VALUE).cast(pl.Float32),
        energy_span=finite_or(energies.list.max() - energies.list.min(), 0.0).cast(
            pl.Float32
        ),
        signal_level=pl.when(
            pl.col("base_peak_intensity").is_finite()
            & (pl.col("base_peak_intensity") > 0)
        )
        .then(pl.col("base_peak_intensity").log10())
        .otherwise(MISSING_VALUE)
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
            pl.col("mz").is_finite()
            & (pl.col("mz") > 0)
            & (pl.col("mz") <= pl.col("precursor_mz") + config.precursor_margin)
            & pl.col("intensity").is_finite()
            & (pl.col("intensity") > 0),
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
        precursors=np.nan_to_num(
            frame["precursor_mz"].to_numpy().astype(np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ),
        energies=frame["energy"].to_numpy(),
        energy_spans=frame["energy_span"].to_numpy(),
        signal_levels=frame["signal_level"].to_numpy(),
        timstof=frame["timstof"].to_numpy(),
        adducts=frame["adduct_id"].to_numpy(),
        peak_shifts=np.zeros(frame.height, dtype=np.float32),
    )
