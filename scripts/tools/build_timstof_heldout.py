from pathlib import Path

import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.chemistry import ADDUCT_SHIFTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import LABELS, STRUCTURES
from enveda_casmi.data.spectra import (
    ELECTRON_MASS,
    GNPS_TIMSTOF,
    POSITIVE_UNCORRECTED,
)
from scripts.tools.build_timstof_eval import ADDUCT_TOLERANCE_PPM

LIBRARIES = ("gnps", "enveda-np-examples", "enveda-180")
MIN_PEAKS = 5
MAX_SPECTRA = 16
SEED = 0
SAMPLE_GUESS = ";".join(["CCO"] * 25)
TEST_COLUMNS = (
    "molecule_id",
    "spectrum_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_orig",
    "collision_energy_ev",
    "collision_energy_orig_units",
)


class BuildCLI(CLISettings):
    model_config = describe(
        "Build the held-out timsTOF set in the competition's test.parquet format: every "
        "structure of the role table's hold-out that "
        "has timsTOF spectra in train (GNPS, enveda-np-examples, Enveda-180), queried by "
        "those timsTOF spectra only; test adducts, at least 5 peaks, at most 16 spectra "
        "a molecule, positive-mode Enveda m/z corrected for the electron mass as the "
        "hidden test is, precursors within the adduct tolerance of the molecule's mass; molecules.parquet keeps the library and metric key so replays "
        "can exclude each molecule's own structure"
    )

    config: Path = Field(description="Experiment YAML file, for the role table")
    output: Path = Field(description="Directory to write the set")

    def cli_cmd(self) -> None:
        build(self)


def build(cli: BuildCLI) -> None:
    from enveda_casmi.training.lightning import role_rows

    config = load_config(cli.config)
    _, _, held = role_rows(config)
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "metric_key", "mass"]
    )
    smiles = (
        pl.read_parquet(config.structures_dir / LABELS)
        .join(held.select("structure").unique(), on="structure")
        .join(structures, on="structure")
    )
    instrument = pl.col("instrument_type").fill_null("")
    positive = pl.col("adduct").str.ends_with("+")
    shift = pl.when(positive & pl.col("ingest_lib").is_in(POSITIVE_UNCORRECTED))
    frame = (
        pl.scan_parquet("data/raw/train.parquet")
        .filter(
            pl.col("ingest_lib").is_in(LIBRARIES),
            instrument.str.contains("(?i)tims") | (instrument == GNPS_TIMSTOF),
            pl.col("adduct").is_in(list(ADDUCT_SHIFTS)),
            pl.col("ms2_mzs").list.len() >= MIN_PEAKS,
            pl.col("normalized_smiles").is_in(smiles["normalized_smiles"].implode()),
        )
        .collect()
        .join(smiles, on="normalized_smiles")
        .with_columns(
            molecule_id=pl.format("h_{}", pl.col("structure").rank("dense")),
            ionization_mode=pl.when(positive)
            .then(pl.lit("positive"))
            .otherwise(pl.lit("negative")),
            precursor_mz=pl.col("precursor_mz")
            - shift.then(ELECTRON_MASS).otherwise(0.0),
            ms2_mzs=shift.then(
                pl.col("ms2_mzs").list.eval(pl.element() - ELECTRON_MASS)
            ).otherwise(pl.col("ms2_mzs")),
        )
        .filter(
            (
                pl.col("precursor_mz")
                - pl.col("mass")
                - pl.col("adduct").replace_strict(
                    ADDUCT_SHIFTS, return_dtype=pl.Float64
                )
            ).abs()
            / pl.col("precursor_mz")
            * 1e6
            <= ADDUCT_TOLERANCE_PPM
        )
        .with_columns(
            draw=pl.int_range(pl.len()).shuffle(SEED).over("structure"),
            libraries=pl.col("ingest_lib")
            .unique()
            .sort()
            .str.join(", ")
            .over("structure"),
        )
        .filter(pl.col("draw") < MAX_SPECTRA)
        .sort("structure", "draw")
        .with_columns(
            spectrum_id=pl.format("hs_{}", pl.int_range(pl.len())),
        )
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    frame.select(TEST_COLUMNS).write_parquet(cli.output / "test.parquet")
    molecules = frame.group_by("molecule_id", maintain_order=True).agg(
        pl.col(
            "structure",
            "libraries",
            "inchikey14",
            "normalized_smiles",
            "metric_key",
            "mass",
        ).first(),
        spectra=pl.len(),
    )
    molecules.select("molecule_id", smiles="normalized_smiles").write_csv(
        cli.output / "solution.csv"
    )
    molecules.select("molecule_id", smiles=pl.lit(SAMPLE_GUESS)).write_csv(
        cli.output / "sample_submission.csv"
    )
    molecules.write_parquet(cli.output / "molecules.parquet")
    print(
        molecules.group_by("libraries")
        .agg(pl.len().alias("molecules"), pl.col("spectra").sum())
        .sort("molecules", descending=True),
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(BuildCLI)
