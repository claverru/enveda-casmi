import time
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp
from tqdm import tqdm

from enveda_casmi.chemistry import ADDUCTS, FORMULA_ELEMENTS, TEST_ADDUCT_IDS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.data.dataset import (
    FINGERPRINTS,
    FORMULAS,
    INTENSITIES,
    MZS,
    SIDE_STRUCTURES,
    Stacked,
)
from enveda_casmi.data.spectra import mass_corrections
from enveda_casmi.mist.annotation import FRAGMENTS, annotate
from enveda_casmi.provenance import write_manifest
from enveda_casmi.training.lightning import multiplex_rows, role_rows

MISSING_ENERGY = -1.0
BAND_WIDTH = 10.0
TOP_BAND = 8
KIND = "mist-annotations"
SIMULATED_LIBRARY = "glacier-simulated"


class AnnotationCLI(CLISettings):
    model_config = describe(
        "Builds the MIST fine-tune cache once, CPU: the role table's training rows of "
        "the spectra cache plus the isomer-free rows of the Multiplex side source "
        "(build_multiplex_training.py), with a test adduct, each "
        "spectrum annotated with its structure's formula by enveda_casmi.mist "
        "(MIST's 20 ppm subformula rule, the precursor CLS token plus the "
        "--fragments strongest assigned peaks, ten by default). Writes tokens.npy (rows x "
        "1 + --fragments x 10 element counts, uint8), intensities.npy (rows x 1 + "
        "--fragments, float16, zero for padding), "
        "adducts.npy, rows.parquet (position, spectra row, structure, adduct_id, "
        "energy band, library), fingerprints.npy (the labelled then the side structures' "
        "packed bits, indexed by rows.parquet's structure) and manifest.json. --limit "
        "keeps that many random "
        "structures, for profiling. With --simulated, reads the shards of "
        "simulate_glacier_pool.py instead (each spectrum annotated under its "
        "structure's formula), drops every structure whose metric key is in the "
        "role table's hold-out, and adds fingerprints.npy (packed "
        "Morgan bits per simulated structure, rows.parquet's structure indexes it)"
    )

    config: Path = Field(description="Experiment YAML file")
    output: Path = Field(description="Directory to write")
    chunk: int = Field(default=65536, description="Spectra annotated per call")
    limit: int | None = Field(default=None, description="Random structures to keep")
    simulated: Path | None = Field(
        default=None, description="Folder of simulate_glacier_pool.py shards"
    )
    seed: int = Field(default=20261101, description="Seed of --limit")
    fragments: int = Field(
        default=FRAGMENTS, description="Strongest assigned peaks kept a spectrum"
    )
    fold: int = Field(
        default=0, ge=0, description="Validation fold held out (0..fold_count-1)"
    )

    def cli_cmd(self) -> None:
        run(self)


def training_rows(cli: AnnotationCLI, config) -> tuple[pl.DataFrame, dict]:
    train, _, _ = role_rows(config, fold=cli.fold)
    side = multiplex_rows(config, certain_only=True, fold=cli.fold).drop("certain")
    rows = (
        pl.concat([train.select(side.columns), side], how="vertical_relaxed")
        .filter(pl.col("adduct_id").is_in(TEST_ADDUCT_IDS))
        .with_columns(pl.col("structure").cast(pl.Int64))
    )
    total = rows.height
    if cli.limit is not None:
        kept = rows["structure"].unique().sample(cli.limit, seed=cli.seed)
        rows = rows.filter(pl.col("structure").is_in(kept.implode()))
    rows = (
        mass_corrections(rows)
        .with_columns(
            band=pl.when(pl.col("energy") == MISSING_ENERGY)
            .then(-1)
            .otherwise((pl.col("energy") / BAND_WIDTH).floor().clip(0, TOP_BAND))
            .cast(pl.Int32)
        )
        .sort("structure", "row")
        .with_row_index("position")
    )
    stats = {
        "test_adduct_rows": total,
        "rows": rows.height,
        "structures": rows["structure"].n_unique(),
    }
    return rows, stats


def validation_keys(config, fold: int | None = None) -> pl.Series:
    return role_rows(config, fold=fold)[2]["metric_key"].unique()


def simulated_rows(cli: AnnotationCLI, config) -> tuple:
    held = validation_keys(config, fold=cli.fold)
    shards, frames, fingerprints, formulas = [], [], [], []
    offset = 0
    total = 0
    for shard in sorted(cli.simulated.glob("shard-*")):
        rows = pl.read_parquet(shard / "rows.parquet").with_row_index("shard_row")
        total += rows.height
        kept_structures = (
            rows.group_by("structure")
            .agg(pl.col("metric_key").first())
            .filter(~pl.col("metric_key").is_in(held.implode()))["structure"]
            .sort()
            .to_numpy()
        )
        renumber = np.full(rows["structure"].max() + 1, -1, np.int64)
        renumber[kept_structures] = offset + np.arange(len(kept_structures))
        rows = rows.with_columns(
            structure=pl.Series(renumber[rows["structure"].to_numpy()])
        ).filter(pl.col("structure") >= 0)
        fingerprints.append(np.load(shard / FINGERPRINTS)[kept_structures])
        formulas.append(np.load(shard / FORMULAS)[kept_structures])
        shards.append((shard, rows))
        frames.append(rows.select("structure", "adduct", "energy", "metric_key"))
        offset += len(kept_structures)
    adduct_ids = {name: index for index, name in enumerate(ADDUCTS)}
    rows = (
        pl.concat(frames)
        .with_columns(
            adduct_id=pl.col("adduct").replace_strict(
                adduct_ids, return_dtype=pl.Int64
            ),
            band=(pl.col("energy") / BAND_WIDTH)
            .floor()
            .clip(0, TOP_BAND)
            .cast(pl.Int32),
            ingest_lib=pl.lit(SIMULATED_LIBRARY),
            row=pl.lit(-1, pl.Int64),
        )
        .with_row_index("position")
    )
    stats = {
        "simulated_rows_before_exclusion": total,
        "held_metric_keys": held.len(),
        "rows": rows.height,
        "structures": offset,
    }
    return shards, rows, stats, np.concatenate(fingerprints), np.concatenate(formulas)


def run(cli: AnnotationCLI) -> None:
    config = load_config(cli.config)
    if cli.simulated is not None:
        run_simulated(cli, config)
        return
    rows, stats = training_rows(cli, config)
    cli.output.mkdir(parents=True, exist_ok=False)
    width = len(FORMULA_ELEMENTS)
    tokens = np.lib.format.open_memmap(
        cli.output / "tokens.npy",
        "w+",
        np.uint8,
        (rows.height, cli.fragments + 1, width),
    )
    intensities = np.lib.format.open_memmap(
        cli.output / "intensities.npy",
        "w+",
        np.float16,
        (rows.height, cli.fragments + 1),
    )
    np.save(cli.output / "adducts.npy", rows["adduct_id"].to_numpy().astype(np.uint8))
    side = config.multiplex_dir
    formulas = Stacked(
        np.load(config.structures_dir / FORMULAS, mmap_mode="r"),
        np.load(side / SIDE_STRUCTURES / FORMULAS, mmap_mode="r"),
    )
    np.save(
        cli.output / FINGERPRINTS,
        np.concatenate(
            [
                np.load(config.structures_dir / FINGERPRINTS),
                np.load(side / SIDE_STRUCTURES / FINGERPRINTS),
            ]
        ),
    )
    peaks = [
        Stacked(
            np.load(config.spectra_dir / name, mmap_mode="r"),
            np.load(side / name, mmap_mode="r"),
        )
        for name in (MZS, INTENSITIES)
    ]
    started = time.time()
    for start in tqdm(range(0, rows.height, cli.chunk), desc="annotate"):
        part = rows.slice(start, cli.chunk)
        mzs, heights = (array[part["row"].to_numpy()] for array in peaks)
        mzs = mzs + part["peak_shift"].to_numpy()[:, None]
        found, values = annotate(
            np.asarray(formulas[part["structure"].to_numpy()]),
            part["adduct_id"].to_numpy(),
            mzs,
            heights,
            part["count"].to_numpy(),
            (part["precursor_mz"] + part["precursor_shift"]).to_numpy(),
            cli.fragments,
        )
        tokens[start : start + part.height] = found
        intensities[start : start + part.height] = values
    elapsed = time.time() - started
    tokens.flush()
    intensities.flush()
    rows.select(
        "position", "row", "structure", "adduct_id", "band", "ingest_lib"
    ).write_parquet(cli.output / "rows.parquet")
    fragments = (np.asarray(intensities[:, 1:]) > 0).sum(axis=1)
    stats |= {
        "seconds": round(elapsed, 1),
        "spectra_per_second": round(rows.height / elapsed),
        "mean_fragments": float(fragments.mean()),
        "share_without_fragments": float((fragments == 0).mean()),
        "settings": cli.model_dump(mode="json"),
    }
    write_manifest(
        cli.output,
        KIND,
        stats,
        inputs=[
            str(config.spectra_dir),
            str(config.structures_dir),
            str(config.roles_dir),
            str(config.multiplex_dir),
        ],
    )
    print({key: value for key, value in stats.items() if key != "settings"})


def run_simulated(cli: AnnotationCLI, config) -> None:
    shards, rows, stats, fingerprints, formulas = simulated_rows(cli, config)
    cli.output.mkdir(parents=True, exist_ok=False)
    width = len(FORMULA_ELEMENTS)
    tokens = np.lib.format.open_memmap(
        cli.output / "tokens.npy",
        "w+",
        np.uint8,
        (rows.height, cli.fragments + 1, width),
    )
    intensities = np.lib.format.open_memmap(
        cli.output / "intensities.npy",
        "w+",
        np.float16,
        (rows.height, cli.fragments + 1),
    )
    np.save(cli.output / "adducts.npy", rows["adduct_id"].to_numpy().astype(np.uint8))
    np.save(cli.output / FINGERPRINTS, fingerprints)
    adducts = rows["adduct_id"].to_numpy()
    started = time.time()
    start = 0
    for shard, part in tqdm(shards, desc="annotate"):
        local = part["shard_row"].to_numpy()
        mzs = np.load(shard / "mzs.npy")[local]
        heights = np.load(shard / "intensities.npy")[local]
        for begin in range(0, part.height, cli.chunk):
            stop = min(begin + cli.chunk, part.height)
            chunk = part.slice(begin, stop - begin)
            found, values = annotate(
                formulas[chunk["structure"].to_numpy()],
                adducts[start + begin : start + stop],
                mzs[begin:stop],
                heights[begin:stop],
                chunk["count"].to_numpy(),
                chunk["precursor_mz"].to_numpy(),
                cli.fragments,
            )
            tokens[start + begin : start + stop] = found
            intensities[start + begin : start + stop] = values
        start += part.height
    elapsed = time.time() - started
    tokens.flush()
    intensities.flush()
    rows.select(
        "position", "row", "structure", "adduct_id", "band", "ingest_lib", "metric_key"
    ).write_parquet(cli.output / "rows.parquet")
    fragments = (np.asarray(intensities[:, 1:]) > 0).sum(axis=1)
    stats |= {
        "seconds": round(elapsed, 1),
        "spectra_per_second": round(rows.height / elapsed),
        "mean_fragments": float(fragments.mean()),
        "share_without_fragments": float((fragments == 0).mean()),
        "settings": cli.model_dump(mode="json"),
    }
    write_manifest(
        cli.output,
        KIND,
        stats,
        inputs=[str(cli.simulated), str(config.structures_dir), str(config.roles_dir)],
    )
    print({key: value for key, value in stats.items() if key != "settings"})


if __name__ == "__main__":
    CliApp.run(AnnotationCLI)
