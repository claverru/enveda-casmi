from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import CliPositionalArg

from enveda_casmi.config import load_config, parse_experiment_arguments

OLD_OTHER_ADDUCT = 10
NATURAL = "enveda-np-examples"


class ProbeOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Rebuild the validation hold-out of runs trained before "
            "2026-11-12 (id-ordered sample over the rule-1 structures cache and the "
            "rule-2 spectra cache, the old fold_rows filters), check it against a run's "
            "saved validation molecules, and write held.parquet (metric_key, ingest_lib)"
        }
    )

    config: CliPositionalArg[Path] = Field(description="Experiment YAML file")
    run_id: str = Field(description="Run name under the output root")
    old_structures: Path = Field(description="Rule-1 structures cache")
    old_spectra: Path = Field(description="Rule-2 spectra cache")
    saved_rows: Path = Field(description="A run's validation epoch parquet to check")


def main() -> None:
    args, overrides = parse_experiment_arguments(ProbeOptions)
    config = load_config(args.config, overrides=overrides)
    run_dir = config.paths.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    structures = pl.read_parquet(
        args.old_structures / "structures.parquet",
        columns=["structure", "metric_key", "split_hash", "mass"],
    ).with_columns(fold=pl.col("split_hash") % config.validation.fold_count)
    error = (pl.col("neutral_mass") - pl.col("mass")).abs() / pl.col("mass") * 1e6
    spectra = (
        pl.read_parquet(args.old_spectra / "spectra.parquet")
        .join(
            pl.read_parquet(args.old_structures / "labels.parquet"),
            on="normalized_smiles",
        )
        .join(structures.select("structure", "fold", "mass"), on="structure")
        .filter(
            pl.col("adduct_id") != OLD_OTHER_ADDUCT,
            error <= config.spectra.max_precursor_error_ppm,
        )
    )
    settings = config.validation
    validation = spectra.filter(
        pl.col("fold") == 0, pl.col("ingest_lib").is_in(settings.libraries)
    )
    molecules = validation.select("structure", "ingest_lib").unique()
    natural = pl.col("ingest_lib") == NATURAL
    closest = molecules.filter(natural).sort("structure", "ingest_lib")
    others = molecules.filter(~natural).sort("structure", "ingest_lib")
    held = pl.concat(
        [
            closest,
            others.sample(max(settings.held_out - closest.height, 0), seed=config.seed),
        ]
    ).join(structures.select("structure", "metric_key"), on="structure")
    saved = pl.read_parquet(args.saved_rows, columns=["structure", "library"])
    found = saved.join(
        held, left_on=["structure", "library"], right_on=["structure", "ingest_lib"]
    ).height
    print(
        f"held {held.height}; saved validation molecules found {found} of {saved.height}"
    )
    held.select("metric_key", "ingest_lib").write_parquet(run_dir / "held.parquet")


if __name__ == "__main__":
    main()
