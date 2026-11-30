from pathlib import Path

import numpy as np
import polars as pl

from enveda_casmi.chemistry import (
    ADDUCTS,
    MULTIPLES,
    OTHER_ADDUCT,
    SHIFTS,
    TEST_ADDUCT_IDS,
)
from enveda_casmi.config import ExperimentConfig
from enveda_casmi.data.dataset import (
    LABELS,
    MZS,
    SPECTRA,
    STRUCTURES,
    peak_hashes,
)

ROLES = "roles.parquet"
LABELLED_SOURCE = "labelled"
HOLD_OUT_ROLE = "hold-out"
TRAINING_ROLE = "training"
ROLE_FLAGS = (
    "nearest",
    "novel",
    "enamine",
    "timstof",
    "np_examples",
    "coconut",
    "documented",
    "massspecgym_train",
    "heldout_332",
    "np_59",
)
ENCODER_DECIDING = pl.col("novel") & ~pl.col("enamine")
DECIDING = ENCODER_DECIDING & ~pl.col("massspecgym_train")
SUBSETS = {"encoder": ENCODER_DECIDING, "deciding": DECIDING}
TIMSTOF_QUERIES = 2048
LOOSE_PRECURSOR = 0.02
RELATIVE_SIMILARITY = 0.7


def corrected_adducts(rows: pl.DataFrame, tolerance: float) -> pl.DataFrame:
    shifts = np.array([SHIFTS[name] for name in ADDUCTS])
    multiples = np.array([MULTIPLES[name] for name in ADDUCTS], dtype=np.float64)
    polarities = np.array([1 if name.endswith("+") else -1 for name in ADDUCTS])
    adducts = rows["adduct_id"].to_numpy().astype(np.int64)
    precursors = rows["precursor_mz"].to_numpy().astype(np.float64)
    masses = rows["mass"].to_numpy()
    known = adducts < OTHER_ADDUCT
    labelled = np.where(known, adducts, 0)
    implied = (precursors[:, None] - shifts[None]) / multiples[None]
    errors = np.abs(implied - masses[:, None]) / masses[:, None] * 1e6
    errors[polarities[None] != polarities[labelled][:, None]] = np.inf
    current = errors[np.arange(len(rows)), labelled]
    best = errors.argmin(axis=1)
    relabel = known & (current > tolerance) & (errors.min(axis=1) <= tolerance)
    adducts = np.where(relabel, best, adducts)
    chosen = np.where(known, adducts, 0)
    neutral = np.where(
        known, implied[np.arange(len(rows)), chosen], rows["neutral_mass"].to_numpy()
    )
    label = multiples[chosen] * masses + shifts[chosen]
    loose = (
        known
        & (np.abs(neutral - masses) / masses * 1e6 > tolerance)
        & (np.abs(precursors - label) <= LOOSE_PRECURSOR)
    )
    return rows.with_columns(
        adduct_id=pl.Series(adducts).cast(rows["adduct_id"].dtype),
        neutral_mass=pl.Series(np.where(loose, masses, neutral)),
        precursor_mz=pl.Series(np.where(loose, label, precursors)).cast(
            rows["precursor_mz"].dtype
        ),
    )


def measured_spectra(config: ExperimentConfig) -> pl.DataFrame:
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "metric_key", "mass"]
    )
    return (
        pl.read_parquet(config.spectra_dir / SPECTRA)
        .join(pl.read_parquet(config.structures_dir / LABELS), on="normalized_smiles")
        .join(structures, on="structure")
    )


def labelled_spectra(config: ExperimentConfig) -> pl.DataFrame:
    return corrected_adducts(
        measured_spectra(config), config.spectra.max_precursor_error_ppm
    )


def unique_peaks(rows: pl.DataFrame, config: ExperimentConfig) -> pl.DataFrame:
    hashes = peak_hashes(config.spectra_dir)[rows["row"].to_numpy()]
    return (
        rows.with_columns(pl.Series("peaks", hashes))
        .unique(["structure", "peaks"], keep="first", maintain_order=True)
        .drop("peaks")
    )


def bank_rows(config: ExperimentConfig, held: pl.DataFrame) -> pl.DataFrame:
    rows = (
        labelled_spectra(config)
        .join(held.select("structure"), on="structure", how="anti")
        .filter(pl.col("count") > 0)
        .sort("row")
    )
    return unique_peaks(rows, config)


def role_table(config: ExperimentConfig) -> pl.DataFrame:
    return pl.read_parquet(config.roles_dir / ROLES)


def fold_roles_dir(config: ExperimentConfig, fold: int) -> Path:
    return config.roles_dir / f"fold-{fold}"


def fold_role_table(config: ExperimentConfig, fold: int) -> pl.DataFrame:
    if not 0 <= fold < config.validation.fold_count:
        raise ValueError(f"fold {fold} outside 0..{config.validation.fold_count - 1}")
    if fold == 0:
        return role_table(config)
    path = fold_roles_dir(config, fold) / ROLES
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run scripts.tools.build_fold_roles --folds {fold}"
        )
    return pl.read_parquet(path)


def natural_product_structures(config: ExperimentConfig) -> pl.Series:
    return role_table(config).filter(
        pl.col("source") == LABELLED_SOURCE,
        pl.col("coconut") | pl.col("np_examples"),
    )["structure"]


def fold_blocks(frame: pl.DataFrame) -> pl.Series:
    return (
        frame.select(
            block=pl.concat_list(pl.col("metric_key").str.slice(0, 14), "raw_keys")
        )
        .explode("block")
        .drop_nulls("block")["block"]
        .unique()
    )


def fold_roles(config: ExperimentConfig, fold: int | None = None) -> pl.DataFrame:
    target = config.validation.fold if fold is None else fold
    if not 0 <= target < config.validation.fold_count:
        raise ValueError(f"fold {target} outside 0..{config.validation.fold_count - 1}")
    roles = role_table(config)
    if target == 0:
        return roles
    is_labelled = pl.col("source") == LABELLED_SOURCE
    roles = roles.with_columns(
        role=pl.when(is_labelled)
        .then(
            pl.when(pl.col("hash_fold") == target)
            .then(pl.lit(HOLD_OUT_ROLE))
            .otherwise(pl.lit(TRAINING_ROLE))
        )
        .otherwise("role")
    )
    blocks = pl.concat_list(pl.col("metric_key").str.slice(0, 14), "raw_keys")
    while True:
        train_blocks = fold_blocks(
            roles.filter(is_labelled, pl.col("role") == TRAINING_ROLE)
        ).implode()
        moved = (
            is_labelled
            & (pl.col("role") == HOLD_OUT_ROLE)
            & blocks.list.eval(pl.element().is_in(train_blocks)).list.any()
        )
        if not roles.filter(moved).height:
            break
        roles = roles.with_columns(
            role=pl.when(moved).then(pl.lit(TRAINING_ROLE)).otherwise("role")
        )
    held_blocks = fold_blocks(roles.filter(pl.col("role") == HOLD_OUT_ROLE)).implode()
    cut_side = (
        (~is_labelled)
        & (pl.col("role") == TRAINING_ROLE)
        & blocks.list.eval(pl.element().is_in(held_blocks)).list.any()
    )
    roles = roles.with_columns(
        role=pl.when(cut_side).then(pl.lit("cut")).otherwise("role")
    )
    overlap = (
        roles.filter(pl.col("role") != "cut")
        .select("role", block=blocks)
        .explode("block")
        .drop_nulls("block")
        .unique(["role", "block"])
        .group_by("block")
        .agg(pl.col("role").n_unique())
        .filter(pl.col("role") > 1)
        .height
    )
    if overlap:
        raise ValueError(f"{overlap} InChIKey first blocks span roles on fold {target}")
    read = (pl.col("role") == HOLD_OUT_ROLE) & is_labelled & (pl.col("inner_fold") == 0)
    ranked = (
        roles.filter(read)
        .with_columns(
            priority=pl.when("np_examples")
            .then(0)
            .when(~pl.col("enamine"))
            .then(1)
            .otherwise(2)
        )
        .sort("priority", "split_hash")
        .select("structure", read_order=pl.int_range(pl.len(), dtype=pl.Int32))
    )
    return (
        roles.drop("read_order")
        .with_columns(read=read, novel=pl.col("novel").fill_null(False))
        .join(ranked, on="structure", how="left")
    )


def role_rows(
    config: ExperimentConfig,
    fold: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    target = config.validation.fold if fold is None else fold
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    measured = measured_spectra(config)
    spectra = corrected_adducts(
        measured, config.spectra.max_precursor_error_ppm
    ).filter(
        pl.col("adduct_id") != OTHER_ADDUCT,
        error <= config.spectra.max_precursor_error_ppm,
    )
    roles = fold_roles(config, target).filter(pl.col("source") == LABELLED_SOURCE)
    structure = pl.col("structure").cast(spectra["structure"].dtype)
    held = roles.filter(pl.col("role") == HOLD_OUT_ROLE).select(structure, "metric_key")
    train = (
        spectra.join(
            roles.filter(pl.col("role") == TRAINING_ROLE).select(structure),
            on="structure",
        )
        .filter(pl.col("count") >= config.spectra.min_peaks)
        .sort("row")
    )
    subset = (
        SUBSETS[config.validation.subset]
        if target == 0
        else (
            ~pl.col("enamine")
            if config.validation.subset == "encoder"
            else ~pl.col("enamine") & ~pl.col("massspecgym_train")
        )
    )
    read = (
        roles.filter("read", subset)
        .sort("read_order")
        .head(config.validation.molecules)
        .select(structure)
    )
    validation = (
        measured.join(read, on="structure")
        .filter(
            pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
            error <= config.spectra.max_precursor_error_ppm,
            error <= config.generation.mass_tolerance_ppm,
        )
        .sort("row")
    )
    return unique_peaks(train, config), validation, held


def timstof_queries(config: ExperimentConfig, fold: int | None = None) -> pl.DataFrame:
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    roles = fold_roles(config, fold).filter(
        pl.col("source") == LABELLED_SOURCE, "read", "timstof"
    )
    spectra = measured_spectra(config).filter(
        pl.col("adduct_id").is_in(TEST_ADDUCT_IDS),
        pl.col("timstof") > 0.5,
        error <= config.generation.mass_tolerance_ppm,
    )
    chosen = (
        roles.sort("read_order")
        .select(pl.col("structure").cast(spectra["structure"].dtype))
        .join(
            spectra.select("structure").unique(), on="structure", maintain_order="left"
        )
        .head(TIMSTOF_QUERIES)
    )
    return spectra.join(chosen, on="structure").sort("row")


def spare_row(validation: pl.DataFrame) -> int:
    return int(validation["row"].min())


def multiplex_rows(
    config: ExperimentConfig, certain_only: bool, fold: int | None = None
) -> pl.DataFrame:
    target = config.validation.fold if fold is None else fold
    offset = np.load(config.spectra_dir / MZS, mmap_mode="r").shape[0]
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    rows = pl.read_parquet(config.multiplex_dir / SPECTRA).filter(
        pl.col("adduct_id") != OTHER_ADDUCT,
        error <= config.spectra.max_precursor_error_ppm,
        pl.col("count") >= config.spectra.min_peaks,
    )
    if certain_only:
        rows = rows.filter("isomer_free")
    if target > 0:
        held_blocks = fold_blocks(
            fold_roles(config, target).filter(pl.col("role") == HOLD_OUT_ROLE)
        ).implode()
        rows = rows.filter(~pl.col("metric_key").str.slice(0, 14).is_in(held_blocks))
    return rows.select(
        pl.col("row").cast(pl.Int64) + offset,
        "count",
        "ingest_lib",
        "precursor_mz",
        "neutral_mass",
        "energy",
        "energy_span",
        "signal_level",
        "timstof",
        "adduct_id",
        "structure",
        "metric_key",
        "mass",
        certain="isomer_free",
    )


def training_rows(config: ExperimentConfig, train: pl.DataFrame) -> pl.DataFrame:
    side = multiplex_rows(config, certain_only=not config.trainer.encoder_only)
    return pl.concat(
        [
            train.with_columns(certain=pl.lit(True)),
            side.select(
                *(
                    pl.col(name).cast(train.schema[name])
                    for name in side.columns
                    if name in train.schema
                ),
                "certain",
            ),
        ],
        how="diagonal_relaxed",
    )
