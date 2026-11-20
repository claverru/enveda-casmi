from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger
from tqdm import tqdm

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import STRUCTURES
from enveda_casmi.provenance import write_manifest
from scripts.tools.build_e180_replay import (
    WORKERS,
    classes,
    pool_rows,
    report,
    spectra,
    structure_table,
)
from scripts.tools.build_timstof_eval import (
    MAX_SPECTRA,
    SAMPLE_GUESS,
    SEED,
    TEST_COLUMNS,
)

SOURCE = Path("data/external/multiplex")
INSTRUMENT = "LC-ESI-Orbitrap"
ADDUCTS = {
    "M+H": "[M+H]+",
    "M+NH4": "[M+NH4]+",
    "M+Na": "[M+Na]+",
    "M+K": "[M+K]+",
    "M+H-H2O": "[M-H2O+H]+",
    "M+H-2H2O": "[M-2H2O+H]+",
}


class MultiplexCLI(CLISettings):
    model_config = describe(
        "Build the Multiplex replay set: Multiplex Synthesis Library spectra (GNPS, "
        "Orbitrap, positive) of structures that are in the structure pool and not in "
        "the labelled set (board class 2), in the E180 replay's layout (test.parquet, "
        "sample_submission.csv, solution.csv, molecules.parquet) with the same rules: "
        "test adducts mass-checked within 15 ppm, at least 5 peaks, at most 16 spectra "
        "per molecule, m/z as published (already electron-mass correct). Spectra carry no "
        "collision energy. These are class-2-world truths for a second training set of the ranker"
    )

    config: Path = Field(description="Experiment YAML file, for the caches")
    output: Path = Field(description="Directory to write the replay set")

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        torch.set_num_threads(WORKERS)
        config = load_config(self.config)
        labelled = pl.read_parquet(
            config.structures_dir / STRUCTURES, columns=["metric_key"]
        )["metric_key"]
        records = multiplex_spectra(sorted(SOURCE.glob("*.mgf")))
        records = records.unique("spectrum_key", keep="first", maintain_order=True)
        print("records", records.height, "structures", records["smiles"].n_unique())
        structures = structure_table(records["smiles"].unique(), config.fingerprint)
        structures = structures.filter(~pl.col("metric_key").is_in(labelled.implode()))
        frame = spectra(
            records.join(structures, on="smiles"), electron_shifted=False
        ).with_columns(instrument_type=pl.lit(INSTRUMENT))
        frame = frame.sort("spectrum_key").with_columns(
            draw=pl.int_range(pl.len()).shuffle(SEED).over("metric_key")
        )
        molecules = frame.group_by("metric_key", maintain_order=True).agg(
            pl.col("smiles", "mass").first(),
            spectra=pl.len(),
            adducts=pl.col("adduct").unique().sort(),
            polarity=pl.col("ionization_mode").unique().sort().str.join("+"),
        )
        pooled = pool_rows(config, molecules["metric_key"])["metric_key"]
        molecules = molecules.filter(pl.col("metric_key").is_in(pooled.implode()))
        molecules = (
            classes(config, molecules, labelled, structures)
            .filter(pl.col("class") == "class 2")
            .sort("metric_key")
            .with_columns(
                molecule_id=pl.format("m_{}", pl.int_range(pl.len())),
                pubchem_cid=pl.lit(None, pl.String),
            )
        )
        frame = (
            frame.join(molecules.select("metric_key", "molecule_id"), on="metric_key")
            .filter(pl.col("draw") < MAX_SPECTRA)
            .sort("molecule_id", "draw")
            .with_columns(spectrum_id=pl.format("ms_{}", pl.int_range(pl.len())))
        )
        molecules = (
            molecules.join(
                frame.group_by("molecule_id").agg(spectra=pl.len()),
                on="molecule_id",
                suffix="_kept",
            )
            .drop("spectra")
            .rename({"spectra_kept": "spectra"})
        )
        self.output.mkdir(parents=True, exist_ok=True)
        frame.select(TEST_COLUMNS).write_parquet(self.output / "test.parquet")
        molecules.select("molecule_id", "smiles").write_csv(
            self.output / "solution.csv"
        )
        molecules.select("molecule_id", smiles=pl.lit(SAMPLE_GUESS)).write_csv(
            self.output / "sample_submission.csv"
        )
        molecules.write_parquet(self.output / "molecules.parquet")
        write_manifest(
            self.output,
            "multiplex-replay",
            {
                "molecules": molecules.height,
                "spectra": frame.height,
                "structures": config.structures_dir.name,
                "pool": config.pretraining_dir.name,
                "retrieval": config.retrieval_dir.name,
            },
            [str(path) for path in sorted(SOURCE.glob("*.mgf"))],
            rule_version=2,
        )
        report(frame, molecules)


def multiplex_spectra(paths: list[Path]) -> pl.DataFrame:
    rows = []
    for path in paths:
        current = {}
        peaks = []
        with path.open(encoding="utf-8", errors="replace") as file:
            for line in tqdm(file, desc=path.stem[-11:], mininterval=30):
                if line.startswith("BEGIN IONS"):
                    current, peaks = {}, []
                elif line.startswith("PEPMASS="):
                    current["pepmass"] = float(line[8:].split()[0])
                elif line.startswith("SMILES="):
                    current["smiles"] = line[7:].strip()
                elif line.startswith("NAME="):
                    current["adduct"] = ADDUCTS.get(line.strip().rsplit(" ", 1)[-1])
                elif line.startswith("SPECTRUMID="):
                    current["spectrum_key"] = line[11:].strip()
                elif line.startswith("END IONS"):
                    if (
                        current.get("adduct") is None
                        or current.get("smiles") in (None, "")
                        or len(peaks) < 5
                    ):
                        continue
                    values = np.array(peaks, np.float64)
                    rows.append(
                        current
                        | {
                            "num_peaks": len(peaks),
                            "mzs": values[:, 0],
                            "intensities": values[:, 1],
                        }
                    )
                elif line[:1].isdigit():
                    mz, intensity = line.split()[:2]
                    peaks.append((float(mz), float(intensity)))
    return pl.DataFrame(
        rows,
        schema={
            "pepmass": pl.Float64,
            "smiles": pl.String,
            "adduct": pl.String,
            "spectrum_key": pl.String,
            "num_peaks": pl.Int64,
            "mzs": pl.List(pl.Float64),
            "intensities": pl.List(pl.Float64),
        },
    ).with_columns(
        collision_energies=pl.lit(None, pl.String),
        rtinseconds=pl.lit(None, pl.String),
    )


if __name__ == "__main__":
    CliApp.run(MultiplexCLI)
