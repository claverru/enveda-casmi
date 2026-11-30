from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from rdkit import RDLogger
from tqdm import tqdm

from enveda_casmi.chemistry import metric_key
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import (
    INTENSITIES,
    LABELS,
    MZS,
    SIDE_STRUCTURES,
    SPECTRA,
    STRUCTURES,
)
from enveda_casmi.data.spectra import clean_peaks, spectrum_features
from enveda_casmi.data.structures import write_structures
from enveda_casmi.provenance import write_manifest
from enveda_casmi.training.lightning import (
    LABELLED_SOURCE,
    TRAINING_ROLE,
    role_table,
)
from scripts.tools.build_multiplex_replay import ADDUCTS, INSTRUMENT, SOURCE

LIBRARY = "multiplex"
MIN_PEAKS = 5
CHUNK = 20_000
WORKERS = 16


class MultiplexTrainingCLI(CLISettings):
    model_config = describe(
        "Build the Multiplex training side source: every Multiplex Synthesis Library "
        "spectrum (GNPS MGF, Orbitrap positive, at least 5 peaks, one per spectrum id) "
        "whose structure the role table puts in training, in the spectra-cache layout "
        "(mzs.npy, intensities.npy and spectra.parquet with the spectra cache's "
        "columns, library multiplex, no collision energy). Labelled structures keep "
        "their structure id; the others get a side structure cache (structures/, the "
        "labelled cache's layout) and ids after the labelled ones. isomer_free marks "
        "structures with 'known isomers: 0' in every record"
    )

    config: Path = Field(description="Experiment YAML file")
    processes: int = Field(default=WORKERS, description="Structure worker processes")

    def cli_cmd(self) -> None:
        RDLogger.DisableLog("rdApp.*")
        config = load_config(self.config)
        output = config.multiplex_dir
        output.mkdir(parents=True, exist_ok=True)
        frames = list(records(sorted(SOURCE.glob("*.mgf"))))
        meta = pl.concat(
            [frame.drop("ms2_mzs", "ms2_normalized_intensities") for frame in frames]
        )
        unique = meta["smiles"].unique().sort()
        with Pool(self.processes) as pool:
            keys = pool.map(metric_key, unique.to_list(), chunksize=64)
        keyed = pl.DataFrame({"smiles": unique, "metric_key": keys}).drop_nulls()
        roles = role_table(config)
        isomer_free = (
            meta.join(keyed, on="smiles")
            .group_by("metric_key")
            .agg(isomer_free=(pl.col("isomers") == 0).fill_null(False).all())
        )
        labelled = pl.read_parquet(
            config.structures_dir / STRUCTURES,
            columns=["structure", "metric_key", "mass"],
        )
        trained = roles.filter(pl.col("role") == TRAINING_ROLE)
        known = labelled.join(
            trained.filter(pl.col("source") == LABELLED_SOURCE).select("metric_key"),
            on="metric_key",
        )
        side_keys = trained.filter(pl.col("source") == LIBRARY)["metric_key"]
        side_smiles = keyed.filter(pl.col("metric_key").is_in(side_keys.implode()))
        side_dir = output / SIDE_STRUCTURES
        write_structures(
            side_smiles["smiles"].to_list(), side_dir, config, self.processes, set()
        )
        offset = labelled.height
        side = (
            pl.read_parquet(side_dir / LABELS)
            .rename({"normalized_smiles": "smiles"})
            .join(
                pl.read_parquet(side_dir / STRUCTURES, columns=["structure", "mass"]),
                on="structure",
            )
            .join(keyed, on="smiles")
            .select(
                "smiles", "metric_key", "mass", structure=pl.col("structure") + offset
            )
        )
        mapping = pl.concat(
            [
                keyed.join(known, on="metric_key").select(
                    "smiles", "metric_key", "mass", pl.col("structure").cast(pl.Int64)
                ),
                side.with_columns(pl.col("structure").cast(pl.Int64)),
            ]
        ).join(isomer_free, on="metric_key")
        write_spectra(frames, mapping, config, output)
        written = pl.read_parquet(output / SPECTRA)
        counts = {
            "records": meta.height,
            "spectra": written.height,
            "structures": written["structure"].n_unique(),
            "labelled_structures": written.filter(pl.col("structure") < offset)[
                "structure"
            ].n_unique(),
            "side_structures": pl.read_parquet(side_dir / STRUCTURES).height,
            "side_keys_in_roles": side_keys.len(),
            "isomer_free_structures": written.filter("isomer_free")[
                "structure"
            ].n_unique(),
            "isomer_free_spectra": written.filter("isomer_free").height,
            "structure_offset": offset,
        }
        for name, value in counts.items():
            print(f"{name:28} {value:>9,}")
        write_manifest(
            output,
            "multiplex",
            counts
            | {
                "roles": config.roles_dir.name,
                "structures": config.structures_dir.name,
            },
            [str(path) for path in sorted(SOURCE.glob("*.mgf"))],
        )


def records(paths: list[Path]):
    rows, seen = [], set()
    for path in paths:
        current, mzs, heights = {}, [], []
        with path.open(encoding="utf-8", errors="replace") as file:
            for line in tqdm(file, desc=path.stem[-11:], mininterval=30):
                if line.startswith("BEGIN IONS"):
                    current, mzs, heights = {}, [], []
                elif line.startswith("PEPMASS="):
                    current["precursor_mz"] = float(line[8:].split()[0])
                elif line.startswith("SMILES="):
                    current["smiles"] = line[7:].strip()
                elif line.startswith("NAME="):
                    name = line.strip()
                    current["adduct"] = ADDUCTS.get(name.rsplit(" ", 1)[-1])
                    marker = name.find("known isomers: ")
                    current["isomers"] = (
                        int(name[marker + 15 :].split(";")[0].split(")")[0])
                        if marker >= 0
                        else None
                    )
                elif line.startswith("SPECTRUMID="):
                    current["spectrum_key"] = line[11:].strip()
                elif line.startswith("END IONS"):
                    key = current.get("spectrum_key")
                    if (
                        current.get("adduct") is None
                        or not current.get("smiles")
                        or len(mzs) < MIN_PEAKS
                        or key in seen
                        or current.get("precursor_mz") is None
                        or max(heights) <= 0
                    ):
                        continue
                    seen.add(key)
                    peaks = np.asarray(heights, np.float64)
                    rows.append(
                        current
                        | {
                            "ms2_mzs": mzs,
                            "ms2_normalized_intensities": (
                                peaks / peaks.max()
                            ).tolist(),
                            "base_peak_intensity": float(peaks.max()),
                        }
                    )
                    if len(rows) == CHUNK:
                        yield frame_of(rows)
                        rows = []
                elif line[:1].isdigit():
                    mz, height = line.split()[:2]
                    mzs.append(float(mz))
                    heights.append(float(height))
    if rows:
        yield frame_of(rows)


def frame_of(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "precursor_mz": pl.Float64,
            "smiles": pl.String,
            "adduct": pl.String,
            "isomers": pl.Int32,
            "spectrum_key": pl.String,
            "ms2_mzs": pl.List(pl.Float64),
            "ms2_normalized_intensities": pl.List(pl.Float64),
            "base_peak_intensity": pl.Float64,
        },
    ).with_columns(
        collision_energy_ev=pl.lit(None, pl.List(pl.Float64)),
        instrument_type=pl.lit(INSTRUMENT),
        ingest_lib=pl.lit(LIBRARY),
    )


def write_spectra(
    frames: list[pl.DataFrame], mapping: pl.DataFrame, config, output: Path
) -> None:
    kept = [frame.join(mapping, on="smiles") for frame in frames]
    total = sum(frame.height for frame in kept)
    shape = (total, config.spectra.max_peaks)
    mzs = np.lib.format.open_memmap(
        output / MZS, mode="w+", dtype=np.float32, shape=shape
    )
    intensities = np.lib.format.open_memmap(
        output / INTENSITIES, mode="w+", dtype=np.float32, shape=shape
    )
    tables, offset = [], 0
    for frame in kept:
        frame = spectrum_features(frame)
        stop = offset + frame.height
        mzs[offset:stop], intensities[offset:stop], counts = clean_peaks(
            frame, config.spectra
        )
        tables.append(
            frame.select(
                pl.int_range(offset, stop, dtype=pl.Int32).alias("row"),
                pl.Series("count", counts),
                "structure",
                "metric_key",
                "ingest_lib",
                precursor_error_ppm=(
                    (pl.col("neutral_mass") - pl.col("mass")) / pl.col("mass") * 1e6
                ).cast(pl.Float32),
                precursor_mz=pl.col("precursor_mz").cast(pl.Float32),
                neutral_mass="neutral_mass",
                mass="mass",
                energy="energy",
                energy_span="energy_span",
                signal_level="signal_level",
                timstof="timstof",
                adduct_id="adduct_id",
                isomer_free="isomer_free",
            )
        )
        offset = stop
    mzs.flush()
    intensities.flush()
    pl.concat(tables).write_parquet(output / SPECTRA)


if __name__ == "__main__":
    CliApp.run(MultiplexTrainingCLI)
