import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config

sys.path.insert(0, str(Path(__file__).parent))
from build_iceberg_finetune_data import INSTRUMENTS, PEAKS
from finetune_glacier import capped, labelled_rows_of, training_rows

MANIFEST = "__predspec_manifest__"
TOP_PEAKS = 50
MIN_INTENSITY = 0.001


class BuildCLI(CLISettings):
    model_config = describe(
        "Builds the ICEBERG generator fine-tune set: the fold-0 training rows of "
        "finetune_glacier.training_rows (every test adduct, rows with an energy) that "
        "have a MAGMa tree in --labels, instrument QTOF (timsTOF included) or "
        "Orbitrap, one capped draw of --per-group spectra per structure x adduct x "
        "10 eV band; the validation fold is one spectrum with an energy per "
        "structure x adduct of --validation held-out probe-isomer-negatives-20k "
        "structures outside enveda-180. Writes rows.parquet (spec, shard, tree key, "
        "adduct in ms-pred's name, instrument, precursor, fold), read.parquet (the "
        "coverage read: up to --read-spectra validation spectra per adduct, each with "
        "its truth and first --decoys same-formula negatives of "
        "probe-isomer-negatives-20k and its peaks as ms-pred processes them: up to "
        "precursor + 1, max-normalised, square root, top 50 above .001, and raw), "
        "inten/ (the same rows in the intensity fine-tune's layout: rows.parquet, "
        "labels.tsv, splits/split.tsv, 100-peak mzs.npy and intensities.npy) and "
        "data.json"
    )

    config: Path = Field(description="Experiment YAML file")
    held_out: Path = Field(
        description="molecules.parquet of probe-isomer-negatives-20k (library column)"
    )
    labels: Path = Field(description="claverru/casmi-magma-labels dataset folder")
    output: Path = Field(description="Dataset directory to write")
    per_group: int = Field(
        default=4, description="Spectra per structure x adduct x energy band"
    )
    validation: int = Field(default=4000, description="Validation structures")
    read_spectra: int = Field(
        default=150, description="Coverage-read spectra per adduct (validation fold)"
    )
    decoys: int = Field(
        default=15, description="Same-formula decoys a coverage-read spectrum"
    )
    workers: int = Field(default=12, description="Featurization workers")
    seed: int = Field(default=20261101, description="Draw seed (GLACIER bet 1's)")

    def cli_cmd(self) -> None:
        run(self)


def trees(folder: Path) -> pl.DataFrame:
    parts = []
    for shard in sorted(folder.glob("shard-*")):
        index = int(shard.name.split("-")[1])
        with h5py.File(shard / "magma_outputs" / "magma_tree.hdf5", "r") as handle:
            manifest = handle[MANIFEST]
            frame = pl.DataFrame(
                {
                    "spec": [value.decode() for value in manifest["name"][:]],
                    "ce_key": [value.decode() for value in manifest["ce_key"][:]],
                    "remark": [value.decode() for value in manifest["remark"][:]],
                }
            )
        labels = pl.read_csv(
            shard / "labels.tsv",
            separator="\t",
            columns=["spec", "ionization", "precursor", "smiles"],
            schema_overrides={"precursor": pl.Float64},
        ).rename({"smiles": "tree_smiles"})
        parts.append(frame.join(labels, on="spec").with_columns(shard=pl.lit(index)))
    found = pl.concat(parts)
    assert found["spec"].is_unique().all()
    return found.with_columns(
        row=pl.col("spec").str.strip_prefix("casmi").cast(pl.Int64)
    )


def validation_rows(cli: BuildCLI, config, held: pl.DataFrame) -> pl.DataFrame:
    libraries = pl.read_parquet(cli.held_out).select(
        pl.col("structure").cast(pl.Int64), "library"
    )
    chosen = (
        held.join(libraries, on="structure")
        .filter(pl.col("library") != "enveda-180")
        .select("structure")
        .unique()
        .sort("structure")
        .sample(cli.validation, seed=cli.seed)
    )
    spectra = pl.read_parquet(
        config.spectra_dir / "spectra.parquet", columns=["row", "normalized_smiles"]
    ).filter(pl.col("row").is_in(labelled_rows_of(config, chosen["structure"])))
    labels = pl.read_parquet(config.structures_dir / "labels.parquet").select(
        pl.col("structure").cast(pl.Int64), "normalized_smiles"
    )
    raw = pl.read_parquet(config.raw_dir / "train.parquet", columns=["instrument_type"])
    spectra = spectra.join(labels, on="normalized_smiles").join(chosen, on="structure")
    return spectra.with_columns(
        instrument_text=raw["instrument_type"].gather(spectra["row"]),
        ingest_lib=pl.lit("held-out"),
    )


def processed(mzs: np.ndarray, heights: np.ndarray, count: int, precursor: float):
    keep = (mzs[:count] > 0) & (mzs[:count] <= precursor + 1)
    mzs, heights = mzs[:count][keep], heights[:count][keep].astype(np.float64)
    if len(mzs) == 0 or heights.max() <= 0:
        return [], []
    heights = np.sqrt(heights / heights.max())
    order = np.argsort(-heights)[:TOP_PEAKS]
    order = order[heights[order] > MIN_INTENSITY]
    order = order[np.argsort(mzs[order])]
    return mzs[order].tolist(), heights[order].tolist()


def read_set(cli: BuildCLI, config, validation: pl.DataFrame) -> pl.DataFrame:
    negatives = pl.read_parquet(cli.held_out.parent / "negatives.parquet")
    truths = negatives.filter(pl.col("kind") == "truth").select("structure", "smiles")
    decoys = (
        negatives.filter(pl.col("kind").is_in(["nearest", "random"]))
        .sort("structure", "slot")
        .group_by("structure", maintain_order=True)
        .agg(pl.col("smiles").head(cli.decoys).alias("decoys"))
    )
    chosen = (
        validation.join(truths, on="structure")
        .join(decoys, on="structure")
        .sort("row")
        .filter(
            pl.int_range(pl.len()).shuffle(seed=cli.seed).over("ionization")
            < cli.read_spectra
        )
    )
    spectra = pl.read_parquet(
        config.spectra_dir / "spectra.parquet", columns=["row", "count"]
    )
    chosen = chosen.join(spectra, on="row").sort("row")
    rows = chosen["row"].to_numpy()
    mzs = np.load(config.spectra_dir / "mzs.npy", mmap_mode="r")[rows]
    heights = np.load(config.spectra_dir / "intensities.npy", mmap_mode="r")[rows]
    peaks = [
        processed(mzs[index], heights[index], count, precursor)
        for index, (count, precursor) in enumerate(
            zip(chosen["count"].to_list(), chosen["precursor"].to_list())
        )
    ]
    raw = [
        np.argsort(mzs[index][:count]) for index, count in enumerate(chosen["count"])
    ]
    return chosen.with_columns(
        raw_mzs=pl.Series(
            [mzs[index][:count][order].tolist() for index, (count, order) in enumerate(zip(chosen["count"], raw))],
            dtype=pl.List(pl.Float64),
        ),
        raw_heights=pl.Series(
            [heights[index][:count][order].tolist() for index, (count, order) in enumerate(zip(chosen["count"], raw))],
            dtype=pl.List(pl.Float64),
        ),
        candidates=pl.concat_list(pl.col("smiles"), pl.col("decoys")),
        peak_mzs=pl.Series([item[0] for item in peaks], dtype=pl.List(pl.Float64)),
        peak_heights=pl.Series([item[1] for item in peaks], dtype=pl.List(pl.Float64)),
        ce=pl.col("ce_key").str.strip_prefix("collision ").cast(pl.Float64),
    ).filter(pl.col("peak_mzs").list.len() > 0).select(
        "row",
        "structure",
        "ionization",
        "instrument",
        "ce",
        "precursor",
        "candidates",
        "peak_mzs",
        "peak_heights",
        "raw_mzs",
        "raw_heights",
    )


def intensity_layout(cli: BuildCLI, config, chosen: pl.DataFrame) -> None:
    folder = cli.output / "inten"
    (folder / "splits").mkdir(parents=True, exist_ok=True)
    spectra = pl.read_parquet(
        config.spectra_dir / "spectra.parquet", columns=["row", "precursor_mz", "count"]
    )
    rows = (
        chosen.join(spectra, on="row")
        .sort("fold", "row")
        .select(
            pl.col("row").cast(pl.Int32),
            "structure",
            smiles="tree_smiles",
            adduct="ionization",
            ce=pl.col("ce_key").str.strip_prefix("collision ").cast(pl.Int32),
            instrument="instrument",
            ingest_lib="ingest_lib",
            fold="fold",
            precursor_mz="precursor_mz",
            count="count",
            spec="spec",
        )
    )
    rows.write_parquet(folder / "rows.parquet")
    rows.select(
        "spec",
        dataset=pl.lit("casmi"),
        smiles="smiles",
        ionization="adduct",
        precursor="precursor_mz",
        instrument="instrument",
        collision_energies=pl.format("['{}']", pl.col("ce")),
    ).write_csv(folder / "labels.tsv", separator="\t")
    rows.select("spec", Fold="fold").write_csv(
        folder / "splits" / "split.tsv", separator="\t"
    )
    indices = rows["row"].to_numpy()
    order = np.argsort(indices)
    for name in ("mzs.npy", "intensities.npy"):
        source = np.load(config.spectra_dir / name, mmap_mode="r")
        values = np.empty((len(indices), PEAKS), dtype=np.float32)
        values[order] = source[indices[order]]
        np.save(folder / name, values)


def run(cli: BuildCLI) -> None:
    config = load_config(cli.config)
    found = trees(cli.labels)
    rows, held, stats = training_rows(
        SimpleNamespace(workers=cli.workers, fold=0, exclude_keys=None), config
    )
    rows = rows.filter(pl.col("ingest_lib") != "multiplex")
    stats["training_rows_all_adducts"] = rows.height
    stats["training_rows_missing_energy_dropped"] = rows.filter(
        pl.col("energy").is_null()
    ).height
    rows = (
        rows.filter(pl.col("energy").is_not_null())
        .join(found, on="row")
        .with_columns(instrument=pl.col("instrument").replace_strict(INSTRUMENTS))
    )
    stats["training_rows_with_tree"] = rows.height
    train = capped(rows, cli.per_group, cli.seed).with_columns(fold=pl.lit("train"))
    validation = (
        validation_rows(cli, config, held)
        .join(found, on="row")
        .filter(pl.col("ce_key") != "collision nan")
    )
    timstof = pl.read_parquet(
        config.spectra_dir / "spectra.parquet", columns=["row", "timstof"]
    )
    from enveda_casmi.glacier.training import instrument_class

    validation = validation.join(timstof, on="row")
    validation = (
        validation.with_columns(
            instrument=pl.Series(
                [
                    INSTRUMENTS[instrument_class(text, flag > 0)]
                    for text, flag in zip(
                        validation["instrument_text"].to_list(),
                        validation["timstof"].to_list(),
                    )
                ]
            )
        )
        .filter(pl.col("ionization").is_in(train["ionization"].unique().implode()))
        .sort("row")
        .group_by("structure", "ionization", maintain_order=True)
        .agg(pl.all().sample(1, seed=cli.seed).first())
        .with_columns(fold=pl.lit("val"))
    )
    columns = [
        "row",
        "spec",
        "shard",
        "ce_key",
        "remark",
        "structure",
        "ionization",
        "instrument",
        "precursor",
        "ingest_lib",
        "fold",
        "tree_smiles",
    ]
    chosen = pl.concat([train.select(columns), validation.select(columns)]).sort(
        "fold", "row"
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    chosen.write_parquet(cli.output / "rows.parquet")
    read = read_set(cli, config, validation)
    read.write_parquet(cli.output / "read.parquet")
    intensity_layout(cli, config, chosen)
    stats |= {
        "fold_rows": dict(chosen.group_by("fold").len().iter_rows()),
        "fold_structures": dict(
            chosen.group_by("fold").agg(pl.col("structure").n_unique()).iter_rows()
        ),
        "rows_per_adduct": dict(
            chosen.group_by("fold", "ionization")
            .len()
            .select(pl.format("{} {}", "fold", "ionization"), "len")
            .sort("len", descending=True)
            .iter_rows()
        ),
        "read_spectra_per_adduct": dict(read.group_by("ionization").len().iter_rows()),
        "read_candidates_mean": read["candidates"].list.len().mean(),
        "rows_per_instrument": dict(
            chosen.group_by("fold", "instrument")
            .len()
            .select(pl.format("{} {}", "fold", "instrument"), "len")
            .iter_rows()
        ),
        "settings": cli.model_dump(mode="json"),
    }
    (cli.output / "data.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    CliApp.run(BuildCLI)
