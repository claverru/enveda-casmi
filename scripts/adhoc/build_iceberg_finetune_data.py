import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.chemistry import ADDUCTS
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.glacier.training import instrument_class

sys.path.insert(0, str(Path(__file__).parent))
from finetune_glacier import capped, labelled_rows_of, training_rows

ICEBERG_ADDUCTS = ("[M+H]+", "[M+Na]+")
INSTRUMENTS = {
    "QTOF": "QTOF",
    "Orbitrap": "Orbitrap",
    "IT-FT": "Orbitrap",
    "Unknown": "Orbitrap",
}
MISSING_ENERGY = -1.0
PEAKS = 100


class BuildCLI(CLISettings):
    model_config = describe(
        "Builds the ICEBERG intensity fine-tune set from GLACIER bet 1's data rules: "
        "the fold-0 training rows of finetune_glacier.training_rows (same held-out "
        "structures, metric keys and raw InChIKey blocks), kept for [M+H]+ and "
        "[M+Na]+ with a collision energy (rounded to 1 eV), instrument class QTOF "
        "(timsTOF included) or Orbitrap (IT-FT and Unknown as Orbitrap), one capped "
        "draw of --per-group spectra per structure x adduct x 10 eV band; the "
        "validation fold is --validation spectra (one a structure) of the held-out "
        "probe-isomer-negatives-20k structures outside enveda-180. Writes "
        "labels.tsv and splits/split.tsv in ms-pred's layout, rows.parquet, the "
        "rows' peaks (mzs.npy, intensities.npy, rows x 100) and data.json"
    )

    config: Path = Field(description="Experiment YAML file")
    held_out: Path = Field(
        description="molecules.parquet of probe-isomer-negatives-20k (library column)"
    )
    output: Path = Field(description="Dataset directory to write")
    per_group: int = Field(
        default=4, description="Spectra per structure x adduct x energy band"
    )
    validation: int = Field(default=4000, description="Validation spectra")
    workers: int = Field(default=12, description="Featurization workers")
    seed: int = Field(default=20261101, description="Draw seed (GLACIER bet 1's)")

    def cli_cmd(self) -> None:
        run(self)


def conditioned(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.filter(
        pl.col("adduct").is_in(ICEBERG_ADDUCTS), pl.col("energy").is_not_null()
    ).with_columns(
        instrument=pl.col("instrument").replace_strict(INSTRUMENTS),
        ce=pl.col("energy").round(0).clip(1).cast(pl.Int32),
    )


def validation_rows(cli: BuildCLI, config, held: pl.DataFrame) -> pl.DataFrame:
    libraries = pl.read_parquet(cli.held_out).select(
        pl.col("structure").cast(pl.Int64), "library"
    )
    chosen = held.join(libraries, on="structure").filter(
        pl.col("library") != "enveda-180"
    )
    rows = pl.Series(labelled_rows_of(config, chosen["structure"]))
    spectra = pl.read_parquet(
        config.spectra_dir / "spectra.parquet",
        columns=["row", "normalized_smiles", "energy", "adduct_id", "timstof", "count"],
    ).filter(pl.col("row").is_in(rows.implode()))
    labels = pl.read_parquet(config.structures_dir / "labels.parquet").with_columns(
        pl.col("structure").cast(pl.Int64)
    )
    raw = pl.read_parquet(config.raw_dir / "train.parquet", columns=["instrument_type"])
    spectra = (
        spectra.filter(
            pl.col("adduct_id").is_in([ADDUCTS.index(name) for name in ICEBERG_ADDUCTS])
        )
        .join(labels, on="normalized_smiles")
        .join(chosen.select("structure"), on="structure")
    )
    spectra = spectra.with_columns(
        adduct=pl.col("adduct_id").replace_strict(
            dict(enumerate(ADDUCTS)), return_dtype=pl.String
        ),
        energy=pl.when(pl.col("energy") == MISSING_ENERGY)
        .then(None)
        .otherwise(pl.col("energy")),
        instrument=pl.Series(
            [
                instrument_class(text, flag > 0)
                for text, flag in zip(
                    raw["instrument_type"].gather(spectra["row"]).to_list(),
                    spectra["timstof"].to_list(),
                )
            ]
        ),
        ingest_lib=pl.lit("held-out"),
        smiles=pl.col("normalized_smiles"),
    )
    spectra = conditioned(spectra.filter(pl.col("count") >= 1))
    return (
        spectra.sort("row")
        .group_by("structure", maintain_order=True)
        .agg(pl.all().sample(1, seed=cli.seed).first())
        .sample(cli.validation, seed=cli.seed)
        .sort("row")
    )


def run(cli: BuildCLI) -> None:
    config = load_config(cli.config)
    rows, held, stats = training_rows(
        SimpleNamespace(workers=cli.workers, fold=0, exclude_keys=None), config
    )
    rows = rows.filter(pl.col("ingest_lib") != "multiplex")
    stats["training_rows_all_adducts"] = rows.height
    two = rows.filter(pl.col("adduct").is_in(ICEBERG_ADDUCTS))
    stats["training_rows_iceberg_adducts"] = two.height
    stats["training_rows_missing_energy_dropped"] = two.filter(
        pl.col("energy").is_null()
    ).height
    train = capped(conditioned(two), cli.per_group, cli.seed).with_columns(
        fold=pl.lit("train")
    )
    validation = validation_rows(cli, config, held).with_columns(fold=pl.lit("val"))
    columns = [
        "row",
        "structure",
        "smiles",
        "adduct",
        "ce",
        "instrument",
        "ingest_lib",
        "fold",
    ]
    chosen = pl.concat([train.select(columns), validation.select(columns)])
    spectra = pl.read_parquet(
        config.spectra_dir / "spectra.parquet", columns=["row", "precursor_mz", "count"]
    )
    chosen = (
        chosen.join(spectra, on="row")
        .sort("fold", "row")
        .with_columns(spec=pl.format("casmi{}", pl.col("row")))
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    (cli.output / "splits").mkdir(exist_ok=True)
    chosen.write_parquet(cli.output / "rows.parquet")
    chosen.select(
        "spec",
        dataset=pl.lit("casmi"),
        smiles="smiles",
        ionization="adduct",
        precursor="precursor_mz",
        instrument="instrument",
        collision_energies=pl.format("['{}']", pl.col("ce")),
    ).write_csv(cli.output / "labels.tsv", separator="\t")
    chosen.select("spec", Fold="fold").write_csv(
        cli.output / "splits" / "split.tsv", separator="\t"
    )
    indices = chosen["row"].to_numpy()
    order = np.argsort(indices)
    for name in ("mzs.npy", "intensities.npy"):
        source = np.load(config.spectra_dir / name, mmap_mode="r")
        values = np.empty((len(indices), PEAKS), dtype=np.float32)
        values[order] = source[indices[order]]
        np.save(cli.output / name, values)
    conditions = chosen.select("structure", "ce", "adduct", "instrument").n_unique()
    stats |= {
        "fold_rows": dict(chosen.group_by("fold").len().iter_rows()),
        "fold_structures": dict(
            chosen.group_by("fold").agg(pl.col("structure").n_unique()).iter_rows()
        ),
        "rows_per_adduct": dict(
            chosen.group_by("fold", "adduct")
            .len()
            .select(pl.format("{} {}", "fold", "adduct"), "len")
            .iter_rows()
        ),
        "rows_per_instrument": dict(
            chosen.group_by("fold", "instrument")
            .len()
            .select(pl.format("{} {}", "fold", "instrument"), "len")
            .iter_rows()
        ),
        "train_rows_enveda_180": train.filter(
            pl.col("ingest_lib") == "enveda-180"
        ).height,
        "unique_conditions": conditions,
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    CliApp.run(BuildCLI)
