from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments
from enveda_casmi.data.dataset import HASH_SEED, MZS, peak_hashes
from enveda_casmi.data.spectra import PEAK_COLUMNS, spectrum_arrays, spectrum_features


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Solution for the visible test.parquet, which the competition "
            "draws from the training data: hashes each test spectrum's cleaned peaks the "
            "way the prepared spectra are hashed, matches them to training rows, and "
            "takes each molecule's majority structure; writes solution.csv, "
            "sample_submission.csv and test.parquet into the output directory, for "
            "`just infer` and `just score` as a class-1 regression check"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    test: Path = Field(description="Competition test.parquet")
    output: Path = Field(description="Directory to write the evaluation set into")


def main() -> None:
    from enveda_casmi.training.runs import write_run

    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_run(run_dir, args.config, overrides, config.model_dump(mode="json"))
    test = pl.read_parquet(args.test)
    spectra = spectrum_features(test.select("molecule_id", *PEAK_COLUMNS))
    arrays = spectrum_arrays(spectra, config.spectra)
    width = np.load(config.spectra_dir / MZS, mmap_mode="r").shape[1]
    mzs = np.zeros((len(arrays.counts), width), dtype=np.float32)
    intensities = np.zeros_like(mzs)
    mzs[:, : arrays.mzs.shape[1]] = arrays.mzs
    intensities[:, : arrays.intensities.shape[1]] = arrays.intensities
    random = np.random.default_rng(HASH_SEED)
    weights = random.integers(1, 2**64, 2 * width, dtype=np.uint64) | 1
    words = np.hstack([mzs, intensities]).view(np.uint32).astype(np.uint64)
    hashes = (words * weights).sum(axis=1)
    train_hashes = peak_hashes(config.spectra_dir)
    order = np.argsort(train_hashes)
    places = np.searchsorted(train_hashes[order], hashes)
    places = np.clip(places, 0, len(order) - 1)
    matched = train_hashes[order][places] == hashes
    rows = np.where(matched, order[places], -1)
    smiles = pl.read_parquet(
        config.spectra_dir / "spectra.parquet", columns=["row", "normalized_smiles"]
    )
    found = (
        spectra.select("molecule_id")
        .with_columns(row=pl.Series(rows).cast(pl.Int32))
        .join(smiles, on="row", how="left")
    )
    molecules = (
        found.group_by("molecule_id")
        .agg(
            pl.col("normalized_smiles").drop_nulls().mode().first().alias("smiles"),
            pl.col("normalized_smiles").is_not_null().mean().alias("matched"),
        )
        .sort("molecule_id")
    )
    args.output.mkdir(parents=True, exist_ok=True)
    known = molecules.filter(pl.col("smiles").is_not_null())
    known.select("molecule_id", "smiles").write_csv(args.output / "solution.csv")
    known.select("molecule_id", smiles=pl.lit(";".join(["CCO"] * 25))).write_csv(
        args.output / "sample_submission.csv"
    )
    test.join(known.select("molecule_id"), on="molecule_id").write_parquet(
        args.output / "test.parquet"
    )
    print(
        f"spectra matched {matched.mean():.3f}; molecules {molecules.height}, "
        f"with a structure {known.height}",
        flush=True,
    )


if __name__ == "__main__":
    main()
