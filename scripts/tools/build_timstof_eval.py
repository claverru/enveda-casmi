from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from enveda_casmi.chemistry import ADDUCT_SHIFTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import LABELS, STRUCTURES

TIMS_DIR = Path("data/external/tims-bench")
SPIKE_INS = {
    "plasma_spikein_internal_lib": "plasma spike-in",
    "plant_natural_products_spikein_extracted": "plant spike-in",
}
GROUPS = {
    "A train timsTOF": "timsTOF reference in train",
    "B train non-timsTOF only": "non-timsTOF references only",
}
NATURAL = "enveda-np-examples"
ELECTRON_MASS = 0.000548
ADDUCT_TOLERANCE_PPM = 15.0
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
        "Build a test-like timsTOF evaluation set in the competition's test.parquet "
        "and sample_submission.csv format, with a molecule_id,smiles solution: the TIMS-Bench plasma and plant "
        "spike-in spectra whose structures train holds (all non-timsTOF, or also "
        "timsTOF), and the enveda-np-examples molecules of the role table's hold-out; "
        "test adducts only, at least 5 peaks, at "
        "most 16 spectra per molecule, positive-mode m/z corrected for the electron mass "
        "as the hidden test is"
    )

    config: Path = Field(description="Experiment YAML file, for the role table")
    output: Path = Field(
        description="Directory to write test.parquet, solution.csv and molecules.parquet"
    )

    def cli_cmd(self) -> None:
        config = load_config(self.config)
        frame = pl.concat(
            [spike_ins(train_smiles()), natural_products(config)],
            how="vertical_relaxed",
        )
        frame = corrected(
            frame.filter(
                pl.col("adduct").is_in(list(ADDUCT_SHIFTS)),
                pl.col("ms2_mzs").list.len() >= MIN_PEAKS,
            )
        )
        frame = (
            frame.with_columns(
                draw=pl.int_range(pl.len()).shuffle(SEED).over("source", "inchikey14")
            )
            .filter(pl.col("draw") < MAX_SPECTRA)
            .sort("source", "inchikey14", "draw")
            .with_columns(
                molecule_id=pl.format(
                    "t_{}", pl.struct("source", "inchikey14").rank("dense")
                ),
                spectrum_id=pl.format("ts_{}", pl.int_range(pl.len())),
            )
        )
        self.output.mkdir(parents=True, exist_ok=True)
        frame.select(TEST_COLUMNS).write_parquet(self.output / "test.parquet")
        molecules = frame.group_by("molecule_id", maintain_order=True).agg(
            pl.col(
                "source", "group", "inchikey14", "normalized_smiles", "mass"
            ).first(),
            spectra=pl.len(),
        )
        molecules.select("molecule_id", smiles="normalized_smiles").write_csv(
            self.output / "solution.csv"
        )
        molecules.select("molecule_id", smiles=pl.lit(SAMPLE_GUESS)).write_csv(
            self.output / "sample_submission.csv"
        )
        molecules.write_parquet(self.output / "molecules.parquet")
        print(
            molecules.group_by("source", "group").agg(
                pl.len().alias("molecules"), pl.col("spectra").sum()
            )
        )


def exact_masses(smiles: pl.Series) -> pl.Series:
    return pl.Series(
        [ExactMolWt(Chem.MolFromSmiles(item)) for item in smiles.to_list()]
    )


def inferred_adducts(frame: pl.DataFrame) -> pl.DataFrame:
    names = list(ADDUCT_SHIFTS)
    shifts = np.array(
        [
            ADDUCT_SHIFTS[name] + (ELECTRON_MASS if name.endswith("+") else 0.0)
            for name in names
        ]
    )
    expected = frame["mass"].to_numpy()[:, None] + shifts[None]
    error = (
        np.abs(frame["precursor_mz"].to_numpy()[:, None] - expected) / expected * 1e6
    )
    best = error.argmin(axis=1)
    found = np.where(
        error[np.arange(len(best)), best] <= ADDUCT_TOLERANCE_PPM, best, -1
    )
    return frame.with_columns(
        adduct=pl.Series(
            [names[item] if item >= 0 else None for item in found], dtype=pl.String
        )
    )


def train_smiles() -> pl.DataFrame:
    return (
        pl.scan_parquet("data/raw/train.parquet")
        .select("inchikey14", "normalized_smiles")
        .unique("inchikey14", keep="first")
        .collect()
    )


def spike_ins(smiles: pl.DataFrame) -> pl.DataFrame:
    spectra = pl.read_parquet(TIMS_DIR / "tims_subset.parquet")
    groups = pl.read_parquet(
        TIMS_DIR / "work/tims_annotated.parquet",
        columns=["ingest_lib", "__index_level_0__", "group"],
    )
    frame = (
        spectra.filter(pl.col("ingest_lib").is_in(list(SPIKE_INS)))
        .join(groups, on=["ingest_lib", "__index_level_0__"])
        .filter(pl.col("group").is_in(list(GROUPS)))
        .with_columns(inchikey14=pl.col("inchikey_2d").str.slice(0, 14))
        .join(smiles, on="inchikey14")
    )
    masses = frame.select("normalized_smiles").unique()
    masses = masses.with_columns(mass=exact_masses(masses["normalized_smiles"]))
    frame = inferred_adducts(frame.join(masses, on="normalized_smiles"))
    return frame.select(
        source=pl.col("ingest_lib").replace_strict(SPIKE_INS),
        group=pl.col("group").replace_strict(GROUPS),
        inchikey14="inchikey14",
        normalized_smiles="normalized_smiles",
        mass="mass",
        ms2_mzs="normalized_mzs",
        ms2_normalized_intensities="normalized_intensities",
        base_peak_intensity=pl.lit(None, dtype=pl.Float64),
        adduct="adduct",
        instrument_type=pl.lit("timsTOF"),
        precursor_mz="precursor_mz",
        collision_energy_orig=pl.lit(None, dtype=pl.String),
        collision_energy_ev=pl.lit(None, dtype=pl.List(pl.Float64)),
        collision_energy_orig_units=pl.lit(None, dtype=pl.String),
    )


def natural_products(config) -> pl.DataFrame:
    from enveda_casmi.training.lightning import role_rows

    held = role_rows(config)[2].select("structure")
    structures = pl.read_parquet(
        config.structures_dir / STRUCTURES, columns=["structure", "mass"]
    ).join(held, on="structure")
    held = pl.read_parquet(config.structures_dir / LABELS).join(
        structures.select("structure", "mass"), on="structure"
    )
    return (
        pl.scan_parquet("data/raw/train.parquet")
        .filter(pl.col("ingest_lib") == NATURAL)
        .collect()
        .join(held, on="normalized_smiles")
        .select(
            source=pl.lit(f"{NATURAL}, fold {config.validation.fold}"),
            group=pl.lit("held out of the fold's training"),
            inchikey14="inchikey14",
            normalized_smiles="normalized_smiles",
            mass="mass",
            ms2_mzs="ms2_mzs",
            ms2_normalized_intensities="ms2_normalized_intensities",
            base_peak_intensity="base_peak_intensity",
            adduct="adduct",
            instrument_type="instrument_type",
            precursor_mz="precursor_mz",
            collision_energy_orig="collision_energy_orig",
            collision_energy_ev="collision_energy_ev",
            collision_energy_orig_units="collision_energy_orig_units",
        )
    )


def ionized(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        ionization_mode=pl.when(pl.col("adduct").str.ends_with("+"))
        .then(pl.lit("positive"))
        .otherwise(pl.lit("negative"))
    )


def corrected(frame: pl.DataFrame) -> pl.DataFrame:
    positive = pl.col("adduct").str.ends_with("+")
    shift = pl.when(positive).then(ELECTRON_MASS).otherwise(0.0)
    return ionized(frame).with_columns(
        precursor_mz=pl.col("precursor_mz") - shift,
        ms2_mzs=pl.when(positive)
        .then(pl.col("ms2_mzs").list.eval(pl.element() - ELECTRON_MASS))
        .otherwise(pl.col("ms2_mzs")),
    )


if __name__ == "__main__":
    CliApp.run(BuildCLI)
