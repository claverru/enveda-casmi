from pathlib import Path

import numpy as np
import polars as pl
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.chemistry import ADDUCTS, canonical_molecule, graph_of
from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.config import load_config
from enveda_casmi.training.lightning import fold_rows

SUPPORTED = ("[M+H]+", "[M+Na]+")


class ExportCLI(CLISettings):
    model_config = describe(
        "Exports the inputs of probe_forward_model_isomers.py, CPU only, project "
        "environment: a seeded sample of fold-0 validation molecules that have mined "
        "same-formula candidates, a baseline fingerprint_rr and at least one [M+H]+ "
        "spectrum; their [M+H]+ and [M+Na]+ spectra (peaks read by row from the "
        "memory-mapped arrays) and their candidates' SMILES (truth at slot 0, the "
        "candidates that build_rank_candidates.py keeps). Writes molecules.parquet, "
        "spectra.parquet and candidates.parquet"
    )

    config: Path = Field(description="Experiment YAML file")
    negatives: Path = Field(description="negatives.parquet of the validation molecules")
    baseline: Path = Field(description="Validation parquet with fingerprint_rr")
    output: Path = Field(description="Directory to write")
    molecules: int = Field(default=300, description="Molecules to sample")
    seed: int = Field(default=0, description="Sampling seed")

    def cli_cmd(self) -> None:
        run(self)


def run(cli: ExportCLI) -> None:
    config = load_config(cli.config, overrides={"validation": {"molecules": 2048}})
    _, validation, _ = fold_rows(config, 0)
    rows = validation.with_columns(
        adduct=pl.col("adduct_id").replace_strict(
            dict(enumerate(ADDUCTS)), return_dtype=pl.String
        )
    )
    baseline = (
        pl.read_parquet(cli.baseline)
        .filter(pl.col("fingerprint_rr").is_not_nan())
        .group_by("structure")
        .agg(
            pl.col("library").first(),
            pl.col("nearest").first(),
            pl.col("fingerprint_rr").mean(),
            pl.col("rank_candidates").first(),
        )
    )
    counts = rows.group_by("structure").agg(
        spectra=pl.len(),
        protonated=(pl.col("adduct") == "[M+H]+").sum(),
        sodiated=(pl.col("adduct") == "[M+Na]+").sum(),
    )
    eligible = baseline.join(counts, on="structure").sort("structure")
    print(
        f"molecules with candidates {eligible.height}, with [M+H]+ "
        f"{eligible.filter(pl.col('protonated') > 0).height}, with [M+Na]+ "
        f"{eligible.filter(pl.col('sodiated') > 0).height}, with either "
        f"{eligible.filter(pl.col('protonated') + pl.col('sodiated') > 0).height}",
        flush=True,
    )
    print(
        rows.group_by("adduct").agg(spectra=pl.len()).sort("spectra", descending=True)
    )
    sample = (
        eligible.filter(pl.col("protonated") > 0)
        .sample(cli.molecules, seed=cli.seed)
        .sort("structure")
    )
    structures = pl.read_parquet(
        config.structures_dir / "structures.parquet",
        columns=["structure", "metric_key", "smiles"],
    ).with_columns(pl.col("structure").cast(pl.Int64))
    selected = rows.join(sample.select("structure"), on="structure")
    raw_keys = pl.read_parquet(
        config.raw_dir / "train.parquet", columns=["inchikey14"]
    )["inchikey14"]
    keys = (
        selected.with_columns(key=raw_keys.gather(selected["row"]))
        .group_by("structure")
        .agg(raw_keys=pl.col("key").unique())
    )
    sample = sample.join(structures, on="structure").join(keys, on="structure")
    spectra = (
        rows.filter(pl.col("adduct").is_in(SUPPORTED))
        .join(sample.select("structure"), on="structure")
        .select(
            "row",
            "structure",
            "ingest_lib",
            "adduct",
            "energy",
            "precursor_mz",
            "count",
        )
        .sort("row")
    )
    index = spectra["row"].to_numpy()
    mzs = np.load(config.spectra_dir / "mzs.npy", mmap_mode="r")[index]
    intensities = np.load(config.spectra_dir / "intensities.npy", mmap_mode="r")[index]
    spectra = spectra.with_columns(
        pl.Series("mzs", mzs, dtype=pl.Array(pl.Float32, mzs.shape[1])),
        pl.Series("intensities", intensities, dtype=pl.Array(pl.Float32, mzs.shape[1])),
    )
    candidates = (
        pl.read_parquet(cli.negatives)
        .unique(["structure", "slot"])
        .join(sample.select("structure"), on="structure")
        .sort("structure", "slot")
    )
    kept = []
    for text in candidates["smiles"].to_list():
        molecule = canonical_molecule(text)
        kept.append(
            molecule is not None and graph_of(molecule, config.graph) is not None
        )
    candidates = candidates.filter(pl.Series(kept)).select(
        "structure", "slot", "kind", "source", "smiles", "tanimoto"
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    sample.write_parquet(cli.output / "molecules.parquet")
    spectra.write_parquet(cli.output / "spectra.parquet")
    candidates.write_parquet(cli.output / "candidates.parquet")
    print(
        f"molecules {sample.height}, spectra {spectra.height}, "
        f"candidates {candidates.height}",
        flush=True,
    )


if __name__ == "__main__":
    CliApp.run(ExportCLI)
